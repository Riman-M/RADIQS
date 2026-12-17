"""Paper 3: regression check for INSTANCES=published.

The paired-instance change must leave the published behaviour untouched: with
INSTANCES=published every random draw has to happen in the same order as
before. This reruns a few episodes of one published scenario and compares them
with the records in OLD, episode by episode.

    python check-published.py

Two comparisons per file:
  substrate  node_hash per episode. It depends only on the order of random
             draws, so any change to that order shows here first.
  metrics    every recorded field except decision_time, which is measured
             wall-clock time, and except the fields this change adds.

If the substrate matches but one policy's metrics differ, run again: Python
randomises the order of sets of strings per process, and a policy that breaks
ties by such an order can differ from run to run whatever this change does.

Outputs go to regression/<timestamp>/. Exits 0 when everything matches.
"""

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ===================== CONFIG =====================

OLD = "results_final"                # as-published records to compare against
SCENARIO = (10, 4, 0.3, 500)         # LP-LR
EPISODES = 3

# The settings run_all.py used when it wrote OLD.
JOBS = [("SoftIso,CloudQC,GreedyDfs,Random", "16", "0.0"),
        ("BeamVNE", "16", "0.0")]

# ===================================================

ROOT = Path(__file__).resolve().parent
RESULT_GLOBS = ("agg_*.jsonl", "rngcheck_*.csv", "sweep_manifest_*.csv")
SKIP = {"decision_time", "instance_hash", "instances", "workflow_graph"}


def records(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                r = json.loads(line)
                if r["episode"] in out:
                    raise SystemExit(f"{path}:{n}: episode {r['episode']} repeats")
                out[r["episode"]] = r
    return out


def main():
    old_dir = ROOT / OLD
    if not old_dir.is_dir():
        raise SystemExit(f"{old_dir} not found")
    stale = [f for g in RESULT_GLOBS for f in ROOT.glob(g)]
    if stale:
        raise SystemExit(f"{len(stale)} result file(s) in the repository root, "
                         f"e.g. {stale[0].name}; move them before running this")

    out_dir = ROOT / "regression" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True)
    n, k, p, d = SCENARIO

    for algos, width, weight in JOBS:
        env = os.environ.copy()
        env.update({"SCENARIOS": f"{n},{k},{p},{d}", "ALGOS": algos,
                    "EPISODES": str(EPISODES), "BEAM_WIDTH": width,
                    "QUEUE_WEIGHT": weight, "DIRECTED": "0",
                    "INSTANCES": "published", "PYTHONIOENCODING": "utf-8"})
        print(f"=== {algos} B{width} Q{weight} ===", flush=True)
        proc = subprocess.run([sys.executable, "-u", "evaluator_networked.py"],
                              cwd=str(ROOT), env=env)
        for g in RESULT_GLOBS:
            for f in ROOT.glob(g):
                shutil.move(str(f), str(out_dir / f.name))
        if proc.returncode != 0:
            raise SystemExit(f"evaluator exited {proc.returncode} for {algos}")

    mismatches = 0
    new_files = sorted(out_dir.glob("agg_*.jsonl"))
    if not new_files:
        raise SystemExit(f"no agg files written to {out_dir}")
    print()
    for new in new_files:
        old = old_dir / new.name
        if not old.exists():
            print(f"MISSING  {new.name}: no counterpart in {OLD}")
            mismatches += 1
            continue
        a, b = records(old), records(new)
        sub_bad, met_bad = [], []
        for ep in sorted(b):
            if ep not in a:
                raise SystemExit(f"{old.name} has no episode {ep}")
            if a[ep].get("node_hash") != b[ep].get("node_hash"):
                sub_bad.append(ep)
            fields = (set(a[ep]) | set(b[ep])) - SKIP
            diff = sorted(f for f in fields if a[ep].get(f) != b[ep].get(f))
            if diff:
                met_bad.append((ep, diff))
        ok = not sub_bad and not met_bad
        mismatches += not ok
        print(f"{'MATCH   ' if ok else 'DIFFERS '} {new.name}: {len(b)} episode(s)")
        if sub_bad:
            print(f"      substrate differs in episode(s) {sub_bad}")
        for ep, diff in met_bad:
            print(f"      episode {ep}: {', '.join(diff)}")

    print()
    if mismatches:
        print(f"{mismatches} file(s) differ from {OLD}. Records in {out_dir}.")
        return 1
    print(f"All {len(new_files)} file(s) match {OLD} on substrate and metrics.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
