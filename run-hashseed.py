"""Paper 3: SoftIso under several string-hash seeds.

Runs SoftIso alone on the paired instances (INSTANCES=paired, undirected
workflows) once per value of PYTHONHASHSEED, so that the spread of its waiting
time over hash seeds can be measured. Everything else is as in run-paired.py.

Set the CONFIG block and run from the repository root:

    python run-hashseed.py

Results land in hashseed/<scenario>/seed-<n>/. The script refuses to write
into a folder that already holds files. Analyse with analyse-hashseed.py.

Time: SoftIso takes about 0.7 s of decision time per episode at LP-LR and
about 46 s at LP-MR, so one seed at LP-MR is roughly 40 minutes and the full
default run several hours. Set SCENARIOS_TO_RUN = ["LP-LR"] for a short run.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ===================== CONFIG =====================

SCENARIOS_TO_RUN = ["LP-LR", "LP-MR"]

# Hash seeds. Seed 0 repeats the main paired run and is checked against it.
SEEDS = list(range(10))

EPISODES = 50

# Set True to print the plan and exit without running anything.
DRY_RUN = False

# ===================================================

ROOT = Path(__file__).resolve().parent
EVALUATOR = "evaluator_networked.py"
OUT = ROOT / "hashseed"
SCENARIOS = {"LP-LR": (10, 4, 0.3, 500), "LP-MR": (20, 4, 0.9, 500)}
CELL_GLOBS = ("agg_*.jsonl", "rngcheck_*.csv", "sweep_manifest_*.csv")


def root_results():
    return [f for g in CELL_GLOBS for f in ROOT.glob(g)]


def main():
    if not (ROOT / EVALUATOR).exists():
        raise SystemExit(f"{EVALUATOR} not found next to this script")
    for s in SCENARIOS_TO_RUN:
        if s not in SCENARIOS:
            raise SystemExit(f"unknown scenario {s!r}; choose from {sorted(SCENARIOS)}")
    plan = [(s, seed) for s in SCENARIOS_TO_RUN for seed in SEEDS]
    print(f"SoftIso, undirected, paired instances, {EPISODES} episodes per cell, "
          f"{len(plan)} cell(s), output {OUT}")
    for s, seed in plan:
        print(f"  {s}  PYTHONHASHSEED={seed}")
    if DRY_RUN:
        print("\nDRY_RUN is True, nothing was run.")
        return 0

    stale = root_results()
    if stale:
        raise SystemExit("result files are already in the repository root; move them first: "
                         + ", ".join(f.name for f in stale))
    for s, seed in plan:
        dest = OUT / s / f"seed-{seed}"
        if dest.exists() and any(dest.iterdir()):
            raise SystemExit(f"{dest} already holds files; move them first")

    start = time.time()
    log_path = OUT / f"run-{time.strftime('%Y%m%d-%H%M%S')}.log"
    OUT.mkdir(parents=True, exist_ok=True)
    for s, seed in plan:
        n, k, p, d = SCENARIOS[s]
        env = os.environ.copy()
        env.update({
            "ALGOS": "SoftIso", "BEAM_WIDTH": "8", "QUEUE_WEIGHT": "0",
            "SCENARIOS": f"{n},{k},{p},{d}", "EPISODES": str(EPISODES),
            "INSTANCES": "paired", "WORKFLOW_GRAPH": "undirected",
            "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": str(seed),
        })
        print(f"\n=== {s}: PYTHONHASHSEED={seed} ===", flush=True)
        t0 = time.time()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n### {s} seed {seed}\n")
            proc = subprocess.Popen(
                [sys.executable, "-u", EVALUATOR], cwd=str(ROOT), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            proc.wait()
        dest = OUT / s / f"seed-{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        produced = root_results()
        for f in produced:
            shutil.move(str(f), str(dest / f.name))
        print(f"--- {s} seed {seed}: exit {proc.returncode}, {(time.time() - t0) / 60:.1f} min, "
              f"{len(produced)} file(s) to {dest}", flush=True)
        if proc.returncode != 0:
            print(f"\nStopping: {s} seed {seed} exited {proc.returncode}. See {log_path}.",
                  file=sys.stderr)
            return 1
    print(f"\nfinished in {(time.time() - start) / 60:.1f} min; log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
