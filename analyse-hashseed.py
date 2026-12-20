"""Paper 3: spread of SoftIso's results over string-hash seeds.

Reads hashseed/<scenario>/seed-<n>/ from run-hashseed.py and, for comparison,
paired/undirected from the main paired run. Run from the repository root:

    python analyse-hashseed.py

Gates, in order; a failure is written to gates.txt and stops the script:
  H1  every seed's cell holds episodes 0 to EPISODES-1 once each, stamped
      instances = paired and workflow_graph = undirected
  H2  every seed saw the same instance in every episode as SoftIso in the
      main paired run (same instance_hash)
  H3  seed 0 matches the main paired run's SoftIso on every field except
      decision_time

Then, per scenario: which fields differ between seeds; per seed, the means of
completion, waiting time, communication overhead, fidelity, execution time and
processors used; the range of mean waiting time over seeds; and, for BeamVNE
(B = 4, lambda = 0.5) from the main paired run, the mean difference in waiting
time against SoftIso and the number of episodes on which BeamVNE waits less,
for every seed.

Writes hashseed-analysis/gates.txt, per-seed.csv and against-beamvne.csv.
"""

import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IN = ROOT / "hashseed"
REF = ROOT / "paired" / "undirected"
OUT = ROOT / "hashseed-analysis"
EPISODES = 50
SCENARIOS = {"LP-LR": "10n_4t_0.3p_500b", "LP-MR": "20n_4t_0.9p_500b"}
FIELDS = ["completion", "wait_time", "communication_overhead", "fidelity",
          "execution_time", "qpus_used"]


def fail(msg, gates):
    gates.append(f"FAIL  {msg}")
    write_gates(gates)
    sys.exit(f"analyse-hashseed: {msg}")


def write_gates(gates):
    OUT.mkdir(exist_ok=True)
    (OUT / "gates.txt").write_text("\n".join(gates) + "\n", encoding="utf-8")


def load(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return {r["episode"]: r for r in recs}


def one(pattern, gates):
    files = glob.glob(str(pattern))
    if len(files) != 1:
        fail(f"expected one file for {pattern}, found {len(files)}", gates)
    return files[0]


def derived(r):
    return {"completion": 100.0 * (1.0 - r["sla_count"]),
            "wait_time": r["wait_time"],
            "communication_overhead": r["communication_overhead"],
            "fidelity": r["fidelity"],
            "execution_time": r["execution_time"],
            "qpus_used": sum(1 for v in r["workload_distribution_task"].values() if v > 0)}


def main():
    gates, per_seed, against = [], [], []
    for scen, tag in SCENARIOS.items():
        seed_dirs = sorted(IN.glob(f"{scen}/seed-*"), key=lambda p: int(p.name.split("-")[1]))
        if not seed_dirs:
            gates.append(f"SKIP  {scen}: no seed folders under {IN / scen}")
            continue
        ref = load(one(REF / f"agg_SoftIso_paired-undirected_{tag}_*.jsonl", gates))
        beam = load(one(REF / f"agg_BeamVNE_paired-undirected_{tag}_B4_Q0.5.jsonl", gates))
        runs = {}
        for d in seed_dirs:
            seed = int(d.name.split("-")[1])
            recs = load(one(d / f"agg_SoftIso_paired-undirected_{tag}_*.jsonl", gates))
            if sorted(recs) != list(range(EPISODES)):
                fail(f"H1 {scen} seed {seed}: episodes are not 0 to {EPISODES - 1}", gates)
            bad = [e for e, r in recs.items()
                   if r.get("instances") != "paired" or r.get("workflow_graph") != "undirected"]
            if bad:
                fail(f"H1 {scen} seed {seed}: wrong stamps in episodes {bad[:5]}", gates)
            diff = [e for e in range(EPISODES) if recs[e]["instance_hash"] != ref[e]["instance_hash"]]
            if diff:
                fail(f"H2 {scen} seed {seed}: instance differs from the main run in episodes {diff[:5]}", gates)
            runs[seed] = recs
        gates.append(f"PASS  H1, H2  {scen}: {len(runs)} seed(s), {EPISODES} episodes each, "
                     f"same instances as the main paired run")
        if 0 in runs:
            mism = sorted({k for e in range(EPISODES) for k in ref[e]
                           if k != "decision_time" and ref[e][k] != runs[0][e].get(k)})
            if mism:
                fail(f"H3 {scen}: seed 0 differs from the main run in {mism}", gates)
            gates.append(f"PASS  H3  {scen}: seed 0 matches the main run on every field "
                         f"except decision_time")
        else:
            gates.append(f"SKIP  H3  {scen}: no seed 0")

        seeds = sorted(runs)
        keys = sorted({k for r in runs[seeds[0]].values() for k in r})
        varying = sorted({k for k in keys if k not in ("decision_time",)
                          for e in range(EPISODES)
                          if len({json.dumps(runs[s][e].get(k), sort_keys=True) for s in seeds}) > 1})
        print(f"\n== {scen}: {len(seeds)} seed(s)")
        print(f"  fields that differ between seeds (decision_time aside): {varying or 'none'}")
        waits = []
        for s in seeds:
            d = [derived(runs[s][e]) for e in range(EPISODES)]
            row = {"scenario": scen, "seed": s}
            row.update({f"mean_{f}": st.mean(x[f] for x in d) for f in FIELDS})
            per_seed.append(row)
            waits.append(row["mean_wait_time"])
            bw = [beam[e]["wait_time"] - runs[s][e]["wait_time"] for e in range(EPISODES)]
            against.append({"scenario": scen, "seed": s,
                            "mean_diff_beamvne_minus_softiso": st.mean(bw),
                            "episodes_beamvne_lower": sum(1 for x in bw if x < 0),
                            "episodes": EPISODES})
            print(f"  seed {s:2d}: completion {row['mean_completion']:6.2f}  "
                  f"wait {row['mean_wait_time'] / 1e6:7.3f} M  "
                  f"comm {row['mean_communication_overhead']:7.3f}  "
                  f"processors {row['mean_qpus_used']:5.2f}  "
                  f"BeamVNE minus SoftIso wait {st.mean(bw) / 1e6:7.3f} M, "
                  f"lower in {sum(1 for x in bw if x < 0)}/{EPISODES}")
        lo, hi = min(waits), max(waits)
        print(f"  mean waiting time over seeds: {lo / 1e6:.3f} to {hi / 1e6:.3f} M, "
              f"range {(hi - lo) / 1e6:.3f} M, {100 * (hi - lo) / st.mean(waits):.1f} per cent of the mean")
        worst = min(a["episodes_beamvne_lower"] for a in against if a["scenario"] == scen)
        print(f"  fewest episodes on which BeamVNE waits less, over seeds: {worst}/{EPISODES}")

    write_gates(gates)
    OUT.mkdir(exist_ok=True)
    for name, rows in (("per-seed.csv", per_seed), ("against-beamvne.csv", against)):
        if rows:
            with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print("\n" + "\n".join(gates))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
