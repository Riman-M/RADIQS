"""Check whether every policy saw the same sequence of problem instances.

    python check-pairing.py <folder>

Reads every rngcheck_*.csv in the folder. The evaluator names them

    rngcheck_<algo>_<tag>_<n>n_<k>t_<p>p_<d>b_B<w>_Q<q>.csv

where tag is reset or asis (INSTANCES=published) or paired-undirected or
paired-directed (INSTANCES=paired). Files are grouped into configurations by
tag and scenario. The B and Q suffix is not part of the configuration: it
distinguishes BeamVNE settings, which are reported as separate policies.
Older names without a scenario part are read too.

Each line is "episode,instance[,qpu_types,substrate,arrivals,workflows]".
Older files carry only the substrate hash in the second column.

PASS for a configuration means one group: every policy saw an identical
sequence, so per-episode differences between any two policies are paired.

FAIL means more than one group. Policies in different groups were run on
different instances, so a difference between them confounds the policy with
the instance, and no per-episode statistic is meaningful across the split.
Where the files carry part hashes, the report names the parts that differ.

Exits 0 when every configuration passes and 1 otherwise.
"""

import glob
import hashlib
import os
import re
import sys
from collections import defaultdict

PARTS = ["qpu_types", "substrate", "arrivals", "workflows"]

NAME = re.compile(r"^rngcheck_(?P<algo>[A-Za-z]+)(?:_(?P<rest>.+))?\.csv$")
BEAM = re.compile(r"^(?P<cfg>.*?)_?B(?P<w>\d+)_Q(?P<q>[\d.]+)$")


def parse_name(base):
    m = NAME.match(base)
    if not m:
        raise SystemExit(f"cannot parse file name {base!r}")
    algo, rest = m.group("algo"), m.group("rest") or ""
    beam = BEAM.match(rest)
    if beam:
        config = beam.group("cfg") or "(untagged)"
        if algo == "BeamVNE":
            algo = f"BeamVNE-B{beam.group('w')}-Q{beam.group('q')}"
    else:
        config = rest or "(untagged)"
    return algo, config


def read_rows(path):
    rows = []
    with open(path) as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            cols = line.split(",")
            if len(cols) not in (2, 2 + len(PARTS)):
                raise SystemExit(f"{path}:{n}: expected 2 or {2 + len(PARTS)} "
                                 f"columns, got {len(cols)}: {line!r}")
            rows.append((int(cols[0]), cols[1], cols[2:]))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    episodes = [r[0] for r in rows]
    if len(set(episodes)) != len(episodes):
        raise SystemExit(f"{path}: episode numbers repeat, so more than one run "
                         f"appended to this file; archive it and rerun")
    return rows


def digest(seq):
    return hashlib.sha256(repr(tuple(seq)).encode()).hexdigest()[:10]


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "rngcheck_*.csv")))
    if not files:
        raise SystemExit(f"no rngcheck_*.csv in {folder}")

    by_config = defaultdict(dict)
    for f in files:
        policy, config = parse_name(os.path.basename(f))
        if policy in by_config[config]:
            raise SystemExit(f"two files for {policy} in {config}: "
                             f"{by_config[config][policy]} and {f}")
        by_config[config][policy] = f

    failures = 0
    for config in sorted(by_config):
        policies = by_config[config]
        rows = {p: read_rows(path) for p, path in sorted(policies.items())}

        groups = defaultdict(list)
        for p, r in rows.items():
            groups[digest(h for _, h, _ in r)].append(p)

        n = len(groups)
        verdict = "PASS" if n == 1 else "FAIL"
        failures += n != 1
        print(f"{verdict}  {config}: {len(policies)} policies, "
              f"{n} distinct instance sequence(s)")

        lengths = {p: len(r) for p, r in rows.items()}
        if len(set(lengths.values())) != 1:
            print(f"      episode counts differ: {lengths}")
        if len(policies) == 1:
            print("      only one policy here, so there is nothing to pair")

        for key, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            print(f"      group {key}: {', '.join(members)}")

        if n != 1:
            alone = sorted(m[0] for m in groups.values() if len(m) == 1)
            if alone:
                print(f"      on instances shared with no other policy: "
                      f"{', '.join(alone)}")
            if all(len(r[0][2]) == len(PARTS) for r in rows.values()):
                differ = [name for i, name in enumerate(PARTS)
                          if len({digest(x[2][i] for x in r)
                                  for r in rows.values()}) > 1]
                print(f"      parts that differ: {', '.join(differ) or 'none'}")

    print()
    if failures:
        print(f"{failures} configuration(s) not paired. Do not report "
              f"per-episode differences across groups.")
        sys.exit(1)
    print("All configurations paired. Per-episode comparison is valid.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
