"""Resuming a run from the bucket, with an in-memory S3 and a fake generator."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sdg import run, storage
from sdg.scene import REGIMES

GEN = {"num_frames": 40, "seed": 3, "checkpoint_every": 10}


def make_cfg(**upload):
    return {"run_name": "r", "generator": dict(GEN), "expect_gate": "pass",
            "upload": {"enabled": True, "bucket": "b", "endpoint_url": "e", "region": "x",
                       "prefix": "p", **upload}}


class FakeS3:
    """The calls `sdg.storage` makes, against a dict of key -> bytes."""

    class NoSuchKey(Exception):
        pass

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.log: list[tuple[str, str]] = []
        self.exceptions = SimpleNamespace(NoSuchKey=self.NoSuchKey)

    def upload_file(self, src, bucket, key):
        self.objects[key] = Path(src).read_bytes()
        self.log.append(("put", key))

    def put_object(self, Bucket, Key, Body):
        self.objects[Key] = Body
        self.log.append(("put", Key))

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[Key])}

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)
        self.log.append(("delete", Key))

    def download_file(self, bucket, key, dest):
        Path(dest).write_bytes(self.objects[key])

    def get_paginator(self, _):
        return SimpleNamespace(paginate=lambda Bucket, Prefix: [
            {"Contents": [{"Key": k} for k in sorted(self.objects) if k.startswith(Prefix)]}])


@pytest.fixture
def s3(monkeypatch):
    fake = FakeS3()
    monkeypatch.setattr(storage, "client", lambda cfg: fake)
    return fake


def fake_generator(monkeypatch, stop_at=None):
    """Replace the Isaac generator: write every frame from `start_frame`, and a
    checkpoint like the real one, but stop after `stop_at` frames as a
    preempted VM would."""
    rendered = []

    def generate(cmd, log_path, on_checkpoint=None):
        gen = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text())
        out = Path(cmd[cmd.index("--output-dir") + 1])
        start, n, every = gen["start_frame"], gen["num_frames"], gen["checkpoint_every"]
        last = n if stop_at is None else min(n, stop_at)
        saved = start
        for i in range(start, last):
            for regime in REGIMES:
                cam = out / regime / regime
                for kind, ext in (("rgb", "png"), ("object_detection", "txt")):
                    (cam / kind).mkdir(parents=True, exist_ok=True)
                    (cam / kind / f"{i}.{ext}").write_text(f"{regime} {i}")
            rendered.append(i)
            if (i + 1 - start) % every == 0 or i + 1 == n:
                (out / "sim_params").mkdir(exist_ok=True)
                (out / "sim_params" / f"{saved}-{i}.json").write_text(json.dumps(
                    {"frames": {str(k): {"k": k} for k in range(saved, i + 1)}}))
                saved = i + 1
                on_checkpoint and on_checkpoint(saved)
        return {"returncode": 0 if last == n else 1, "wall_s": 1.0, "startup_s": 0.1, "render_s": 0.9}

    monkeypatch.setattr(run, "generate", generate)
    monkeypatch.setattr(run, "run_gate", lambda out_dir: (True, "GATE PASSED\n"))
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: None)
    return rendered


def test_generator_hash_ignores_where_to_start():
    assert run.generator_hash(GEN) == run.generator_hash({**GEN, "start_frame": 30,
                                                            "checkpoint_every": 5})
    assert run.generator_hash(GEN) != run.generator_hash({**GEN, "seed": 4})


def test_frame_of():
    assert run.frame_of("elevated_fixed/elevated_fixed/rgb/12.png") == 12
    assert run.frame_of("sim_params/10-19.json") == 19
    assert run.frame_of("run_summary.json") is None
    assert run.frame_of("logs/run.1.log") is None
    assert run.frame_of("elevated_fixed/elevated_fixed/rgb/notes.png") is None


def test_preempted_run_resumes_and_completes(s3, monkeypatch, tmp_path):
    rendered = fake_generator(monkeypatch, stop_at=25)
    assert run.run(make_cfg(), tmp_path / "vm1") == 3  # cut off: fewer frames than asked
    assert "p/r/_SUCCESS" not in s3.objects
    progress = json.loads(s3.objects["p/r/_progress.json"])
    assert progress["frames_done"] == 20  # frames 20-24 never reached a checkpoint
    assert "p/r/logs/run.1.log" in s3.objects

    rendered = fake_generator(monkeypatch)
    assert run.run(make_cfg(), tmp_path / "vm2") == 0
    assert rendered[0] == 20 and rendered[-1] == 39
    summary = json.loads(s3.objects["p/r/_SUCCESS"])
    assert summary["frames"] == summary["expected_frames"] == 80
    assert [a["start_frame"] for a in summary["attempts"]] == [0, 20]
    merged = json.loads((tmp_path / "vm2" / "r" / "sim_params.json").read_text())
    assert sorted(map(int, merged["frames"])) == list(range(40))
    assert "start_frame" not in merged["config"]
    assert s3.log[-1] == ("put", "p/r/_SUCCESS")


def test_progress_is_written_after_its_files(s3, monkeypatch, tmp_path):
    fake_generator(monkeypatch, stop_at=10)
    run.run(make_cfg(), tmp_path)
    keys = [k for op, k in s3.log if op == "put"]
    at = keys.index("p/r/_progress.json")
    assert {f"p/r/{r}/{r}/rgb/{i}.png" for r in REGIMES for i in range(10)} <= set(keys[:at])


def test_complete_run_is_left_alone(s3, monkeypatch, tmp_path):
    fake_generator(monkeypatch)
    s3.objects["p/r/_SUCCESS"] = b"{}"
    assert run.run(make_cfg(), tmp_path) == 4
    assert s3.objects == {"p/r/_SUCCESS": b"{}"}


def test_other_settings_are_refused_unless_overwriting(s3, monkeypatch, tmp_path):
    rendered = fake_generator(monkeypatch, stop_at=10)
    run.run(make_cfg(), tmp_path)
    changed = make_cfg()
    changed["generator"]["seed"] = 4
    assert run.run(changed, tmp_path) == 4

    changed["upload"]["overwrite"] = True
    rendered.clear()
    run.run(changed, tmp_path)
    assert rendered[0] == 0  # started again
    assert json.loads(s3.objects["p/r/_progress.json"])["generator_hash"] == \
        run.generator_hash(changed["generator"])


def test_nothing_left_to_render(s3, monkeypatch, tmp_path):
    """Preempted after the last checkpoint but before `_SUCCESS`."""
    fake_generator(monkeypatch)
    run.run(make_cfg(), tmp_path / "vm1")
    del s3.objects["p/r/_SUCCESS"]
    assert json.loads(s3.objects["p/r/_progress.json"])["frames_done"] == 40
    rendered = fake_generator(monkeypatch)
    assert run.run(make_cfg(), tmp_path / "vm2") == 0
    assert rendered == []
    assert "p/r/_SUCCESS" in s3.objects
