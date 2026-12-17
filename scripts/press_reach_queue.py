"""Run the press-reach training runs from a jobs file, at most --slots at once, in the file's order.

The jobs file has one JSON object per line: {"script": ..., "reward": ..., "seed": ..., "out_dir": ...}.
It is read again every minute, so jobs appended later are picked up. For each job:
  * a run folder <out_dir>/<reward>_seed<seed>_* that has summary.json is finished: skipped;
  * one without summary.json was interrupted: resumed with --resume (the training script continues from
    its last validation);
  * otherwise a new run starts.
So after a reboot the same command picks everything up again. Each job's output is appended to
<out_dir>/logs/<reward>_seed<seed>.log, and this runner's own events to <jobs file>.events.

Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts nohup python scripts/press_reach_queue.py <jobs file> --slots 4 &
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def job_name(job: dict) -> str:
    return f"{job['reward']}_seed{job['seed']}"


def run_folder(job: dict) -> Path | None:
    found = sorted(Path(job["out_dir"]).glob(f"{job_name(job)}_*/config.json"))
    return found[-1].parent if found else None


def command(job: dict) -> list[str] | None:
    """The command for this job, or None if it is finished."""
    folder = run_folder(job)
    if folder is not None and (folder / "summary.json").exists():
        return None
    base = [sys.executable, job["script"]]
    if folder is not None and (folder / "progress.json").exists():
        return base + ["--resume", str(folder)]
    if folder is not None:                      # interrupted before its first validation: start over, keep the folder
        (folder / "config.json").rename(folder / "config.abandoned.json")
    return base + ["--seed", str(job["seed"]), "--reward", job["reward"], "--out-dir", job["out_dir"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--slots", type=int, default=4)
    args = ap.parse_args()
    events = args.jobs.with_suffix(args.jobs.suffix + ".events")

    def note(text: str) -> None:
        with events.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")

    note(f"queue started, pid {os.getpid()}, {args.slots} slots")
    running: dict[str, subprocess.Popen] = {}
    while True:
        jobs = [json.loads(line) for line in args.jobs.read_text().splitlines() if line.strip()]
        for name, proc in list(running.items()):
            if proc.poll() is not None:
                note(f"exited {name}: code {proc.returncode}")
                del running[name]
        pending = [j for j in jobs if f"{j['out_dir']}/{job_name(j)}" not in running and command(j) is not None]
        for job in pending[:max(0, args.slots - len(running))]:
            cmd = command(job)
            log = Path(job["out_dir"]) / "logs" / f"{job_name(job)}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as out:
                running[f"{job['out_dir']}/{job_name(job)}"] = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
            note(f"started {job['out_dir']}/{job_name(job)}: {' '.join(cmd[1:])}")
        if not running and not pending:
            note("queue empty: every job has finished")
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
