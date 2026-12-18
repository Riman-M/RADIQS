"""Paper 3: paired comparison driver.

Runs the published comparison scenarios with every policy on identical
instances (INSTANCES=paired), once for each workflow model, then checks the
pairing of each run with check-pairing.py.

Set the CONFIG block and run from the repository root:

    python run-paired.py

Start with EPISODES = 2. Both pairing checks must PASS before the full run is
worth starting.

Results land in paired/<model>/. Anything already there, and any result files
left in the repository root, are moved to paired/archive/<timestamp>/ first,
never deleted.
"""

import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ===================== CONFIG =====================

# Workflow models to run. undirected is the model SoftIso was published with;
# directed is the model the three baselines were published with.
MODELS = ["undirected", "directed"]

# (N nodes, tasks per set, edge probability, batch size)
SCENARIOS = [(10, 4, 0.3, 500),    # LP-LR
             (20, 4, 0.9, 500)]    # LP-MR

EPISODES = 50

BASELINES = "SoftIso,CloudQC,GreedyDfs,Random"

# BeamVNE (beam width, queue weight), the same grid as run_all.py, so every
# paired cell has an as-published counterpart.
BEAM = [("4", "0.0"), ("4", "0.5"),
        ("8", "0.0"), ("8", "0.5"),
        ("16", "0.0"), ("16", "0.5")]

# Set True to print the plan and exit without running anything.
DRY_RUN = False

# ===================================================

ROOT = Path(__file__).resolve().parent
EVALUATOR = "evaluator_networked.py"
CHECK = "check-pairing.py"
RESULT_GLOBS = ("agg_*.jsonl", "rngcheck_*.csv", "sweep_manifest_*.csv")
# Written once per cell, so moved after every job.
CELL_GLOBS = ("agg_*.jsonl", "rngcheck_*.csv")
# One manifest per tag, appended to by every job of a model, so moved once the
# model's last job has finished.
MANIFEST_GLOB = "sweep_manifest_*.csv"


def jobs():
    out = [("baselines", {"ALGOS": BASELINES,
                          "BEAM_WIDTH": "8", "QUEUE_WEIGHT": "0"})]
    for w, q in BEAM:
        out.append((f"BeamVNE B{w} Q{q}", {"ALGOS": "BeamVNE",
                                           "BEAM_WIDTH": w, "QUEUE_WEIGHT": q}))
    return out


def move_all(src_files, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for f in src_files:
        target = dest / f.name
        if target.exists():
            raise SystemExit(f"refusing to overwrite {target}")
        shutil.move(str(f), str(target))


def root_results(globs=RESULT_GLOBS):
    return [f for g in globs for f in ROOT.glob(g)]


def main():
    for m in MODELS:
        if m not in ("undirected", "directed"):
            raise SystemExit(f"MODELS may hold only undirected or directed, got {m!r}")
    for name in (EVALUATOR, CHECK):
        if not (ROOT / name).exists():
            raise SystemExit(f"{name} not found next to this script")

    scen = ";".join(f"{n},{k},{p},{d}" for n, k, p, d in SCENARIOS)
    plan = jobs()
    print(f"{len(MODELS)} model(s) x {len(plan)} job(s), {EPISODES} episode(s) "
          f"per cell, scenarios {scen}")
    for m in MODELS:
        for label, extra in plan:
            print(f"  {m:10s} {label:18s} {extra}")
    if DRY_RUN:
        print("\nDRY_RUN is True, nothing was run.")
        return 0

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = ROOT / "paired" / "archive" / stamp

    stale = root_results()
    if stale:
        move_all(stale, archive / "root")
        print(f"moved {len(stale)} result file(s) from the repository root to "
              f"{archive / 'root'}")

    log_path = ROOT / "paired" / f"run-{stamp}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    verdicts = {}
    start = time.time()

    for model in MODELS:
        outdir = ROOT / "paired" / model
        old = [f for f in outdir.glob("*") if f.is_file()] if outdir.exists() else []
        if old:
            move_all(old, archive / model)
            print(f"moved {len(old)} earlier file(s) from {outdir} to {archive / model}")
        outdir.mkdir(parents=True, exist_ok=True)

        for label, extra in plan:
            env = os.environ.copy()
            env.update(extra)
            env.update({
                "SCENARIOS": scen,
                "EPISODES": str(EPISODES),
                "INSTANCES": "paired",
                "WORKFLOW_GRAPH": model,
                "PYTHONIOENCODING": "utf-8",
                # Python randomises the hash of strings per process, which
                # changes the iteration order of any set of task ids. Fixing it
                # makes a rerun follow the same order.
                "PYTHONHASHSEED": "0",
            })

            print(f"\n=== {model}: {label} ===", flush=True)
            t0 = time.time()
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n### {model}: {label}\n")
                proc = subprocess.Popen(
                    [sys.executable, "-u", EVALUATOR], cwd=str(ROOT), env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace")
                for line in proc.stdout:
                    sys.stdout.write(line)
                    log.write(line)
                proc.wait()

            produced = root_results(CELL_GLOBS)
            move_all(produced, outdir)
            mins = (time.time() - t0) / 60
            print(f"--- {model}: {label}: exit {proc.returncode}, {mins:.1f} min, "
                  f"{len(produced)} file(s) to {outdir}", flush=True)
            if proc.returncode != 0:
                print(f"\nStopping: {label} under {model} exited "
                      f"{proc.returncode}. See {log_path}.", file=sys.stderr)
                return 1

        move_all(root_results((MANIFEST_GLOB,)), outdir)

        print(f"\n=== pairing check: {outdir} ===", flush=True)
        chk = subprocess.run([sys.executable, CHECK, str(outdir)], cwd=str(ROOT),
                             capture_output=True, text=True, encoding="utf-8")
        sys.stdout.write(chk.stdout)
        sys.stdout.write(chk.stderr)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n### pairing check {model}\n{chk.stdout}{chk.stderr}")
        verdicts[model] = "PASS" if chk.returncode == 0 else "FAIL"

    print(f"\nfinished in {(time.time() - start) / 60:.1f} min")
    for model, v in verdicts.items():
        print(f"  {v}  {model}")
    print(f"log: {log_path}")
    return 0 if all(v == "PASS" for v in verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
