"""Compare the outputs of iQuantumCheckRunner and write one row per source.

Expects, under ROOT/checks/ (ROOT is this script's folder):
    order/              forward and reverse passes from one JVM
    single/             forward pass from a second JVM
    lottery-seeded-a/   seeded Lottery, seeds 0 to 4, first JVM
    lottery-seeded-b/   the same, second JVM
    lottery-unseeded/   released Lottery, five runs

Writes ROOT/iquantum-analysis/:
    gates.txt     structural checks (the script stops if one fails)
    order.csv     forward against reverse, one row per experiment
    process.csv   second JVM against first, one row per experiment
    lottery.csv   Lottery spread per cell, seeded and unseeded
    ties.csv      pairs of deterministic policies with equal results
    sources.csv   one row per source of variation
    reproduce.csv check runner against the released aggregate, per experiment

Also expects ROOT/iQuantumAggregate-20-08-2026_18-06-10.csv, the aggregate
released with the QCFAR code at commit e841db7 (present in the work folder).
"""
import csv
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKS = ROOT / "checks"
OUT = ROOT / "iquantum-analysis"

SCENARIOS = ["no_stress", "stress"]
SETS = ["Set01", "Set02", "Set03", "Set04"]
DETERMINISTIC = ["FCFS", "LoadAware", "QCLAR", "QCLAAR", "QCFAR", "QCFAR20", "QCFARF"]
SEEDS = [0, 1, 2, 3, 4]
UNSEEDED_RUNS = [1, 2, 3, 4, 5]
METRICS = ["makespan", "avg_waiting_time"]
REL_TIE = 1e-9
AGGREGATE = ROOT / "iQuantumAggregate-20-08-2026_18-06-10.csv"
REPRO_TOL = 1e-9

gate_lines = []


def fail(msg):
    raise SystemExit("GATE FAILED: " + msg)


def gate(ok, msg):
    if not ok:
        fail(msg)
    gate_lines.append("PASS " + msg)


def read_summary(pass_dir, policies, n_expected_policies):
    path = pass_dir / "summary.csv"
    if not path.is_file():
        fail(f"missing {path}")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    gate(len(rows) == len(SCENARIOS) * len(SETS) * n_expected_policies,
         f"{path.relative_to(ROOT)} has {len(rows)} rows")
    out = {}
    for r in rows:
        key = (r["scenario"], r["dataset"], r["policy"])
        if key in out:
            fail(f"duplicate row {key} in {path}")
        if r["policy"] not in policies:
            fail(f"unexpected policy {r['policy']} in {path}")
        out[key] = r
    for s in SCENARIOS:
        for d in SETS:
            for p in policies:
                if (s, d, p) not in out:
                    fail(f"{path} lacks {(s, d, p)}")
    return out


def task_file(pass_dir, s, d, p):
    path = pass_dir / f"{s}-{d}-{p}.csv"
    if not path.is_file():
        fail(f"missing {path}")
    return path.read_text()


def equal_files(dir_a, dir_b, policies):
    rows = []
    for s in SCENARIOS:
        for d in SETS:
            for p in policies:
                same = task_file(dir_a, s, d, p) == task_file(dir_b, s, d, p)
                rows.append({"scenario": s, "dataset": d, "policy": p, "identical": int(same)})
    return rows


def write_csv(name, rows):
    if not rows:
        fail(f"no rows for {name}")
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def tie(a, b):
    return abs(a - b) <= REL_TIE * max(abs(a), abs(b), 1.0)


def main():
    if OUT.exists():
        fail(f"{OUT} exists; remove it or rename it first")
    for sub in ["order", "single", "lottery-seeded-a", "lottery-seeded-b", "lottery-unseeded"]:
        if not (CHECKS / sub).is_dir():
            fail(f"missing {CHECKS / sub}")

    fwd = read_summary(CHECKS / "order" / "forward", DETERMINISTIC, len(DETERMINISTIC))
    rev = read_summary(CHECKS / "order" / "reverse", DETERMINISTIC, len(DETERMINISTIC))
    sgl = read_summary(CHECKS / "single" / "forward", DETERMINISTIC, len(DETERMINISTIC))
    seeded = {}
    for tag in ["a", "b"]:
        for seed in SEEDS:
            seeded[(tag, seed)] = read_summary(CHECKS / f"lottery-seeded-{tag}" / f"seed-{seed}",
                                               ["LotterySeeded"], 1)
    unseeded = {r: read_summary(CHECKS / "lottery-unseeded" / f"run-{r}", ["Lottery"], 1)
                for r in UNSEEDED_RUNS}
    OUT.mkdir()

    # Gate: the check runner reproduces the released records of the deterministic policies.
    if not AGGREGATE.is_file():
        fail(f"missing {AGGREGATE}")
    with open(AGGREGATE, newline="") as f:
        agg = {}
        for r in csv.DictReader(f):
            agg[(r["scenario"], r["dataset"].split("-")[1], r["algorithm"])] = r
    repro_rows = []
    for (s, d, p), r in fwd.items():
        a = agg.get((s, d, p))
        if a is None:
            fail(f"aggregate lacks {(s, d, p)}")
        row = {"scenario": s, "dataset": d, "policy": p,
               "completed_check": int(r["total_completed"]), "completed_released": int(a["total_completed"])}
        for ours, theirs in [("makespan", "makespan_mean"), ("avg_waiting_time", "avg_waiting_time_mean")]:
            x, y = float(r[ours]), float(a[theirs])
            row[f"{ours}_rel_diff"] = abs(x - y) / max(abs(y), 1.0)
        repro_rows.append(row)
    write_csv("reproduce.csv", repro_rows)
    worst = max(max(r["makespan_rel_diff"], r["avg_waiting_time_rel_diff"]) for r in repro_rows)
    gate(all(r["completed_check"] == r["completed_released"] for r in repro_rows) and worst <= REPRO_TOL,
         f"check runner reproduces the released aggregate in {len(repro_rows)} experiments "
         f"(largest relative difference {worst:.2e})")

    # Source 1, instances: one fingerprint per (scenario, dataset) across every pass and policy.
    hashes = {}
    every = [fwd, rev, sgl] + list(seeded.values()) + list(unseeded.values())
    for summary in every:
        for (s, d, _), r in summary.items():
            hashes.setdefault((s, d), set()).add(r["instance_hash"])
    n_cells = len(hashes)
    n_equal = sum(1 for v in hashes.values() if len(v) == 1)

    # Source 1, state between experiments: forward against reverse in one JVM.
    order_rows = equal_files(CHECKS / "order" / "forward", CHECKS / "order" / "reverse", DETERMINISTIC)
    write_csv("order.csv", order_rows)
    order_same = sum(r["identical"] for r in order_rows)

    # Source 5, process: second JVM against first.
    process_rows = equal_files(CHECKS / "order" / "forward", CHECKS / "single" / "forward", DETERMINISTIC)
    write_csv("process.csv", process_rows)
    process_same = sum(r["identical"] for r in process_rows)

    # Lottery: seeded repeat across JVMs, and spread with and without a seed.
    seeded_same = 0
    seeded_total = 0
    for seed in SEEDS:
        for row in equal_files(CHECKS / "lottery-seeded-a" / f"seed-{seed}",
                               CHECKS / "lottery-seeded-b" / f"seed-{seed}", ["LotterySeeded"]):
            seeded_same += row["identical"]
            seeded_total += 1

    lottery_rows = []
    sep_rows = []
    for s in SCENARIOS:
        for d in SETS:
            for m in METRICS:
                unseeded_vals = [float(unseeded[r][(s, d, "Lottery")][m]) for r in UNSEEDED_RUNS]
                seeded_vals = [float(seeded[("a", k)][(s, d, "LotterySeeded")][m]) for k in SEEDS]
                det_vals = {p: float(fwd[(s, d, p)][m]) for p in DETERMINISTIC}
                lo, hi = min(unseeded_vals), max(unseeded_vals)
                mean_u = sum(unseeded_vals) / len(unseeded_vals)
                nearest = min(DETERMINISTIC, key=lambda p: abs(det_vals[p] - mean_u))
                gap = abs(det_vals[nearest] - mean_u)
                lottery_rows.append({
                    "scenario": s, "dataset": d, "metric": m,
                    "unseeded_min": lo, "unseeded_max": hi, "unseeded_range": hi - lo,
                    "seeded_min": min(seeded_vals), "seeded_max": max(seeded_vals),
                    "seeded_range": max(seeded_vals) - min(seeded_vals),
                    "nearest_policy": nearest, "gap_to_nearest": gap,
                    "nearest_inside_unseeded_range": int(lo <= det_vals[nearest] <= hi),
                })
                for a, b in itertools.combinations(DETERMINISTIC, 2):
                    if tie(det_vals[a], det_vals[b]):
                        sep_rows.append({"scenario": s, "dataset": d, "metric": m,
                                         "policy_a": a, "policy_b": b, "value": det_vals[a]})
    write_csv("lottery.csv", lottery_rows)
    if sep_rows:
        write_csv("ties.csv", sep_rows)
    else:
        with open(OUT / "ties.csv", "w", newline="") as f:
            f.write("scenario,dataset,metric,policy_a,policy_b,value\n")

    n_pairs = len(SCENARIOS) * len(SETS) * len(METRICS) * len(list(itertools.combinations(DETERMINISTIC, 2)))
    n_lottery_cells = len(lottery_rows)
    n_overlap = sum(r["nearest_inside_unseeded_range"] for r in lottery_rows)
    n_experiments = len(order_rows)

    sources = [
        {"source": "1 shared streams and state",
         "check": "instance fingerprint per (condition, dataset) across all passes",
         "result": f"{n_equal} of {n_cells} cells have one fingerprint"},
        {"source": "1 shared streams and state",
         "check": "forward against reverse policy order in one JVM",
         "result": f"{order_same} of {n_experiments} experiments identical task by task"},
        {"source": "1 shared streams and state",
         "check": "seeded Lottery repeated in a second JVM",
         "result": f"{seeded_same} of {seeded_total} experiments identical task by task"},
        {"source": "4 scenarios too small to separate",
         "check": "deterministic policy pairs with equal makespan or mean wait",
         "result": f"{len(sep_rows)} of {n_pairs} pairs tie"},
        {"source": "4 scenarios too small to separate",
         "check": "nearest deterministic policy inside the unseeded Lottery range",
         "result": f"{n_overlap} of {n_lottery_cells} cells"},
        {"source": "5 process-dependent tie-breaking",
         "check": "second JVM against first",
         "result": f"{process_same} of {n_experiments} experiments identical task by task"},
    ]
    write_csv("sources.csv", sources)
    (OUT / "gates.txt").write_text("\n".join(gate_lines) + "\n")

    for r in sources:
        print(f"{r['source']:36s} | {r['check']:62s} | {r['result']}")
    print(f"gates passed: {len(gate_lines)}; outputs in {OUT}")


if __name__ == "__main__":
    sys.exit(main())
