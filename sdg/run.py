"""The job's entrypoint: one run, from config to bucket.

    /isaac-sim/python.sh -m sdg.run --config <config.json>

Steps: refuse early if the run is already in the bucket, link Isaac's caches,
generate, check the frame count, run the gate, upload. `_SUCCESS` is written
last and is the only sign a run is complete. A config with `"smoke_test": true`
runs `sdg.smoke_test` instead.

Resuming. While the generator renders, each of its checkpoints is uploaded in
the background, then `_progress.json` records how many frames are in the
bucket. A job that finds that file continues from there, so relaunching the
same config after a preemption loses only the frames since the last
checkpoint. The file holds a hash of the `generator` block, and a job with
different settings refuses to continue it (unless `upload.overwrite` is set,
which starts the run again). The last job downloads the earlier frames, runs
the gate on the whole run, and writes `_SUCCESS`.

Exit codes, so that a job ending in FAILED always means something went wrong:
    0  the gate's result was the one expected (`expect_gate`, default "pass")
    1  the gate's result was not the one expected, or the smoke test failed
    2  the generator wrote no frames (it aborts early on a failed scene check)
    3  the generator wrote fewer frames than asked for
    4  the upload was refused or failed

Environment:
    SDG_WORK_DIR      scratch for run output (default: runs/work)
    SDG_CACHE_ROOT    if set, Isaac's caches are linked under it
    SDG_ISAAC_PYTHON  interpreter for the generator (see `isaac.python`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path, PurePosixPath

from sdg import isaac, smoke_test, storage
from sdg.config import load_config
from sdg.gate import frames, regime_dirs, run_gate
from sdg.scene import REGIMES

ROOT = Path(__file__).resolve().parents[1]

# Generator log lines that bracket the render loop, for timing.
_LOOP_START = re.compile(r"^\[sdg\] rendering ")
_LOOP_END = re.compile(r"^\[sdg\] placed ")
_CHECKPOINT = re.compile(r"^\[sdg\] checkpoint (\d+)")
# Generator keys that say where to start, not what to render.
RESUME_KEYS = ("start_frame", "checkpoint_every")


def generator_hash(gen: dict) -> str:
    """What a resumed run must match: every generator setting that changes a frame."""
    g = {k: v for k, v in gen.items() if k not in RESUME_KEYS}
    return hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()[:16]


def frame_of(rel_path: str) -> int | None:
    """The frame a run file belongs to: `<regime>/<regime>/<kind>/<frame>.<ext>`,
    or the last frame of a `sim_params/<first>-<last>.json` chunk. None for
    files that belong to the whole run."""
    parts = PurePosixPath(rel_path).parts
    stem = PurePosixPath(rel_path).stem
    if len(parts) == 2 and parts[0] == "sim_params" and re.fullmatch(r"\d+-\d+", stem):
        return int(stem.split("-")[1])
    if len(parts) == 4 and parts[0] in REGIMES and stem.isdigit():
        return int(stem)
    return None


def resume_point(cfg: dict, prefix: str, gen_hash: str) -> dict | None:
    """The run's `_progress.json` if this job should continue it, a fresh one
    if it should start from frame 0, or None if it must not run at all."""
    keys = set(storage.list_keys(cfg, prefix))
    overwrite = cfg["upload"].get("overwrite")
    fresh = {"generator_hash": gen_hash, "frames_done": 0, "attempts": []}
    progress = storage.get_json(cfg, f"{prefix}/{storage.PROGRESS}") if storage.PROGRESS in keys else None
    if storage.MARKER in keys:
        if not overwrite:
            print(f"{storage.url(cfg, prefix)} is already complete; "
                  "set upload.overwrite to replace it", file=sys.stderr)
            return None
        print(f"==> replacing the complete run at {storage.url(cfg, prefix)}")
        progress = None
    elif progress and progress["generator_hash"] != gen_hash:
        if not overwrite:
            print(f"{storage.url(cfg, prefix)} was started with other generator settings; "
                  "set upload.overwrite to start it again", file=sys.stderr)
            return None
        print("==> the run in the bucket has other generator settings; starting again")
        progress = None
    if progress is None:
        # Earlier poses would be merged into this run's, and old progress
        # would claim frames this run hasn't rendered.
        stale = [k for k in keys if k.startswith("sim_params/") or k in (storage.MARKER, storage.PROGRESS)]
        for key in stale:
            storage.delete(cfg, f"{prefix}/{key}")
        return fresh
    print(f"==> resuming at frame {progress['frames_done']}, "
          f"attempt {len(progress['attempts']) + 1}")
    return progress


class Saver:
    """Uploads each checkpoint's frames in a background thread, then records
    the progress, so `_progress.json` never claims a frame the bucket lacks."""

    def __init__(self, cfg: dict, prefix: str, out_dir: Path, progress: dict,
                 log_path: Path, log_copy: Path):
        self.cfg, self.prefix, self.out_dir, self.progress = cfg, prefix, out_dir, progress
        self.log_path, self.log_copy = log_path, log_copy
        self.done = progress["frames_done"]
        self.uploaded: set[str] = set()
        self.error: Exception | None = None
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def __call__(self, frames_done: int) -> None:
        self._queue.put(frames_done)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()

    def _work(self) -> None:
        while (n := self._queue.get()) is not None:
            if self.error is None:
                try:
                    self.save(n)
                except Exception as e:  # noqa: BLE001
                    self.error = e
                    print(f"checkpoint {n} upload failed: {e}", file=sys.stderr)

    def save(self, n: int) -> None:
        files = []
        for path in self.out_dir.rglob("*"):
            rel = path.relative_to(self.out_dir).as_posix()
            frame = frame_of(rel)
            if path.is_file() and frame is not None and self.done <= frame < n and rel not in self.uploaded:
                files.append(path)
        # A copy of the log so far: the bucket has it even if the VM is lost.
        self.log_copy.parent.mkdir(exist_ok=True)
        shutil.copyfile(self.log_path, self.log_copy)
        storage.upload_files(self.cfg, self.out_dir, self.prefix, files + [self.log_copy], quiet=True)
        self.uploaded.update(p.relative_to(self.out_dir).as_posix() for p in files)
        self.done = self.progress["frames_done"] = self.progress["attempts"][-1]["frames_done"] = n
        storage.put_json(self.cfg, f"{self.prefix}/{storage.PROGRESS}", self.progress)
        print(f"==> checkpoint {n}: {len(files)} files saved to the bucket", flush=True)


def fetch_earlier(cfg: dict, prefix: str, out_dir: Path, stop: int) -> set[str]:
    """Download the frames below `stop`, which earlier jobs rendered."""
    keys = [k for k in storage.list_keys(cfg, prefix)
            if (f := frame_of(k)) is not None and f < stop]
    storage.download(cfg, prefix, out_dir, keys=keys)
    return set(keys)


def merge_sim_params(out_dir: Path, gen: dict) -> None:
    """Join the generator's per-checkpoint poses into one `sim_params.json`."""
    frames = {}
    chunks = sorted((out_dir / "sim_params").glob("*.json"), key=lambda p: int(p.stem.split("-")[0]))
    for chunk in chunks:
        frames.update(json.loads(chunk.read_text())["frames"])
    config = {k: v for k, v in gen.items() if k not in RESUME_KEYS}
    (out_dir / "sim_params.json").write_text(json.dumps({"config": config, "frames": frames}, indent=1))


def generate(cmd: list[str], log_path: Path, on_checkpoint=None) -> dict:
    """Run the generator, keeping its full log but echoing only its own
    `[sdg]` lines (Kit logs thousands). Calls `on_checkpoint(frames_done)` for
    each checkpoint it reports. Returns the exit code and timings."""
    t0 = time.time()
    t_loop = t_end = None
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, cwd=ROOT)
        for line in proc.stdout:
            log.write(line)
            if line.startswith("[sdg]"):
                sys.stdout.write(line)
            if t_loop is None and _LOOP_START.match(line):
                t_loop = time.time()
            elif _LOOP_END.match(line):
                t_end = time.time()
            elif on_checkpoint and (m := _CHECKPOINT.match(line)):
                on_checkpoint(int(m.group(1)))
        returncode = proc.wait()
    if returncode != 0 or t_end is None:
        print(f"==> generator exit {returncode}; last 40 lines of {log_path.name}:")
        sys.stdout.writelines(log_path.read_text(errors="ignore").splitlines(True)[-40:])
    return {
        "returncode": returncode,
        "wall_s": round(time.time() - t0, 1),
        "startup_s": round(t_loop - t0, 1) if t_loop else None,
        "render_s": round(t_end - t_loop, 1) if t_loop and t_end else None,
    }


def run(cfg: dict, work_dir: Path) -> int:
    gen, name, upload = cfg["generator"], cfg["run_name"], cfg["upload"]
    prefix = storage.run_prefix(cfg)
    out_dir = work_dir / name
    print(f"==> {name}: {cfg.get('description', '')}")
    print(f"    {gen['num_frames']} frames x {len(REGIMES)} regimes, output {out_dir}")

    progress = {"generator_hash": generator_hash(gen), "frames_done": 0, "attempts": []}
    if upload["enabled"]:
        try:
            progress = resume_point(cfg, prefix, progress["generator_hash"])
        except Exception as e:  # noqa: BLE001
            print(f"cannot reach the bucket: {e}", file=sys.stderr)
            return 4
        if progress is None:
            return 4
    start = progress["frames_done"]
    attempt = len(progress["attempts"]) + 1
    progress["attempts"].append({"attempt": attempt, "start_frame": start, "frames_done": start,
                                 "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")})

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    generator_config = work_dir / f"{name}.generator.json"
    generator_config.write_text(json.dumps({**gen, "start_frame": start}, indent=1))
    if os.environ.get("SDG_CACHE_ROOT"):
        isaac.link_caches(Path(os.environ["SDG_CACHE_ROOT"]))
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader"], check=False)

    # The live log stays outside the run; `logs/` gets a copy per attempt.
    log_path = work_dir / f"{name}.run.{attempt}.log"
    log_copy = out_dir / "logs" / f"run.{attempt}.log"
    log_path.touch()
    saver = Saver(cfg, prefix, out_dir, progress, log_path, log_copy) if upload["enabled"] else None
    if start < gen["num_frames"]:
        timing = generate(isaac.python() + ["-m", "sdg.generate", "--config", str(generator_config),
                                            "--output-dir", str(out_dir)],
                          log_path, on_checkpoint=saver)
    else:
        print(f"==> all {start} frames are already in the bucket")
        timing = {"returncode": 0, "wall_s": 0.0, "startup_s": None, "render_s": None}
    in_bucket: set[str] = set()
    if saver:
        saver.close()
        in_bucket |= saver.uploaded
    log_copy.parent.mkdir(exist_ok=True)
    shutil.copyfile(log_path, log_copy)
    summary = {"run_name": name, "config": cfg, "attempts": progress["attempts"], **timing}

    def finish(code: int) -> int:
        summary["exit_code"] = code
        (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=1))
        return code

    if saver and saver.error:
        return finish(4)
    if upload["enabled"] and start > 0:
        try:
            in_bucket |= fetch_earlier(cfg, prefix, out_dir, start)
        except Exception as e:  # noqa: BLE001
            print(f"cannot download the earlier frames: {e}", file=sys.stderr)
            return finish(4)
    merge_sim_params(out_dir, gen)
    n_frames = sum(len(frames(d)) for d in regime_dirs(out_dir).values())
    expected = gen["num_frames"] * len(REGIMES)
    summary.update(frames=n_frames, expected_frames=expected)
    print(f"==> {n_frames}/{expected} frames, startup {timing['startup_s']} s, "
          f"render {timing['render_s']} s")

    if n_frames == 0:
        return finish(2)
    if n_frames != expected:
        return finish(3)

    passed, report = run_gate(out_dir)
    print(report, end="")
    (out_dir / "validation.txt").write_text(report)
    summary["gate"] = "pass" if passed else "fail"
    summary["gate_expected"] = cfg.get("expect_gate", "pass")
    code = 0 if summary["gate"] == summary["gate_expected"] else 1
    print(f"==> gate {summary['gate']} (expected {summary['gate_expected']})")

    if upload["enabled"]:
        summary["uploaded_to"] = storage.url(cfg, prefix)
        finish(code)
        try:
            storage.upload_dir(cfg, out_dir, prefix, marker=json.dumps(summary, indent=1),
                               skip=in_bucket)
        except Exception as e:  # noqa: BLE001
            print(f"upload failed: {e}", file=sys.stderr)
            del summary["uploaded_to"]
            return finish(4)
    return finish(code)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, type=Path)
    cfg = load_config(ap.parse_args().config)
    work_dir = Path(os.environ.get("SDG_WORK_DIR", ROOT / "runs" / "work")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("smoke_test"):
        return smoke_test.main(cfg, work_dir)
    return run(cfg, work_dir)


if __name__ == "__main__":
    sys.exit(main())
