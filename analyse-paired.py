"""Paired analysis of the records written by run-paired.py.

Follows the analysis plan fixed before the 50-episode run:

  gates   four checks that must all pass before any number is used
  Q1      does pairing change the ranking of the four published policies?
  Q2      how much does workflow direction matter for each policy?
  Q3      how much of SoftIso's published advantage comes from the
          workflow asymmetry?
  Q4      BeamVNE against every policy on shared instances

Run from the repository root:

    python analyse-paired.py

RUN picks the scenario set: "lp" reads paired/ and writes paired-analysis/;
"sp" reads paired-sp/ and writes paired-sp-analysis/. The analysis is the same
for both. The SP scenarios were added after the LP results were known, so
their results are reported as an extension of the plan, not part of it.

Reads PAIRED_DIR/undirected, PAIRED_DIR/directed and the as-published records
in REF_DIR, and writes CSV tables and gates.txt to OUT_DIR. Stops with a
message if any gate fails.
"""

import csv
import glob
import json
import os
import re
import sys

import numpy as np
from scipy import stats

# ---------------------------------------------------------------- settings
RUN = "sp"                     # "lp" or "sp"
PRESETS = {
    "lp": ("paired", "paired-analysis",
           {"LP-LR": "10n_4t_0.3p_500b", "LP-MR": "20n_4t_0.9p_500b"}),
    "sp": ("paired-sp", "paired-sp-analysis",
           {"SP-LR": "10n_2t_0.3p_10b", "SP-MR": "20n_2t_0.9p_10b"}),
}
if RUN not in PRESETS:
    raise SystemExit(f"analyse-paired: RUN must be one of {sorted(PRESETS)}, got {RUN!r}")
PAIRED_DIR, OUT_DIR, SCENARIOS = PRESETS[RUN]   # PAIRED_DIR holds undirected/ and directed/
REF_DIR = "results_final"      # as-published records (reset, 50 episodes)
EPISODES = 50
N_BOOT = 10000                 # paired bootstrap resamples over episodes
BOOT_SEED = 22
ALPHA = 0.05
CONFOUND_POINTS = 1.0          # completion gap, in points, above which totals
                               # are flagged as confounded with completion
MODELS = ["undirected", "directed"]
PUBLISHED = ["SoftIso", "CloudQC", "GreedyDfs", "Random"]
BEAMVNE = [f"BeamVNE-B{b}-Q{q}" for b in (4, 8, 16) for q in ("0.0", "0.5")]
POLICIES = PUBLISHED + BEAMVNE
HEADLINE = "BeamVNE-B4-Q0.5"   # fixed in the plan, not chosen from results
TABLE4 = ["BeamVNE-B4-Q0.5", "BeamVNE-B8-Q0.5", "BeamVNE-B16-Q0.5"]

# metric: (role, higher is better)
METRICS = {
    "completion": ("primary", True),
    "wait_time": ("secondary", False),
    "communication_overhead": ("secondary", False),
    "fidelity": ("secondary", True),
    "decision_time": ("secondary", False),
    "sla_qubit": ("secondary", False),
    "qpus_used": ("descriptive", None),
    "execution_time": ("descriptive", None),
    "wall_time": ("descriptive", None),
}
TOTALS = {"wait_time", "communication_overhead"}
HASH_SEED_FIELDS = {"wait_time", "wall_time", "qpus_used"}

AGG_RE = re.compile(
    r"^agg_(?P<algo>[A-Za-z]+)_(?P<tag>.+?)_(?P<cfg>\d+n_\d+t_[\d.]+p_\d+b)"
    r"_B(?P<w>\d+)_Q(?P<q>[\d.]+)\.jsonl$")
RNG_RE = re.compile(
    r"^rngcheck_(?P<algo>[A-Za-z]+)_(?P<tag>.+?)_(?P<cfg>\d+n_\d+t_[\d.]+p_\d+b)"
    r"_B(?P<w>\d+)_Q(?P<q>[\d.]+)\.csv$")


def fail(msg):
    raise SystemExit(f"analyse-paired: {msg}")


def label(algo, w, q):
    return f"BeamVNE-B{int(w)}-Q{float(q):.1f}" if algo == "BeamVNE" else algo


def metric_values(rec):
    out = {}
    for k in ("wait_time", "communication_overhead", "fidelity",
              "decision_time", "sla_qubit", "execution_time", "wall_time"):
        if k not in rec:
            fail(f"record lacks field {k!r}")
        out[k] = float(rec[k])
    out["completion"] = 100.0 * (1.0 - float(rec["sla_count"]))
    out["qpus_used"] = float(sum(1 for v in rec["workload_distribution_task"].values()
                                 if v > 0))
    return out


def load_agg(folder, cfg, tag_must=None):
    """Return {policy: list of records ordered by episode}."""
    found = {}
    for path in sorted(glob.glob(os.path.join(folder, "agg_*.jsonl"))):
        m = AGG_RE.match(os.path.basename(path))
        if not m:
            fail(f"cannot parse file name {path}")
        if m["cfg"] != cfg or (tag_must and m["tag"] != tag_must):
            continue
        pol = label(m["algo"], m["w"], m["q"])
        if pol in found:
            fail(f"two files for {pol} {cfg} in {folder}")
        with open(path, encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
        found[pol] = (path, recs)
    return found


def load_rng(folder, cfg):
    found = {}
    for path in sorted(glob.glob(os.path.join(folder, "rngcheck_*.csv"))):
        m = RNG_RE.match(os.path.basename(path))
        if not m:
            fail(f"cannot parse file name {path}")
        if m["cfg"] != cfg:
            continue
        pol = label(m["algo"], m["w"], m["q"])
        with open(path, encoding="utf-8") as fh:
            rows = [r for r in csv.reader(fh) if r]
        found[pol] = (path, rows)
    return found


# ------------------------------------------------------------------- gates
def run_gates(lines):
    data = {}      # (model, scenario) -> {policy: {metric: np.array}}
    parts = {}     # (model, scenario) -> list of (qpu, substrate, arrivals, workflows)
    ok = True

    def note(gate, passed, text):
        nonlocal ok
        ok = ok and passed
        lines.append(f"{'PASS' if passed else 'FAIL'}  {gate}  {text}")

    for model in MODELS:
        folder = os.path.join(PAIRED_DIR, model)
        if not os.path.isdir(folder):
            fail(f"missing folder {folder}")
        tag = f"paired-{model}"

        # Gate 2a: manifest
        mans = glob.glob(os.path.join(folder, "sweep_manifest_*.csv"))
        if len(mans) != 1:
            fail(f"expected one manifest in {folder}, found {len(mans)}")
        with open(mans[0], encoding="utf-8") as fh:
            rows = [r for r in csv.reader(fh) if r]
        bad = [r for r in rows if len(r) < 4 or r[3] != "ok" or int(r[1]) != EPISODES]
        note("G2 manifest", len(rows) == 2 * len(POLICIES) and not bad,
             f"{model}: {len(rows)} cells, {len(bad)} not ok with {EPISODES} episodes")

        for scen, cfg in SCENARIOS.items():
            agg = load_agg(folder, cfg, tag)
            rng = load_rng(folder, cfg)
            missing = [p for p in POLICIES if p not in agg or p not in rng]
            if missing:
                fail(f"{model} {scen}: no records for {missing}")

            seqs = {}
            table = {}
            for pol in POLICIES:
                apath, recs = agg[pol]
                rpath, rrows = rng[pol]
                eps = [r["episode"] for r in recs]
                reps = [int(r[0]) for r in rrows]
                g2 = (sorted(eps) == list(range(EPISODES)) and len(set(eps)) == EPISODES
                      and sorted(reps) == list(range(EPISODES)) and len(set(reps)) == EPISODES)
                if not g2:
                    note("G2 episodes", False, f"{model} {scen} {pol}")
                    continue
                recs = sorted(recs, key=lambda r: r["episode"])
                rmap = {int(r[0]): r[1:] for r in rrows}
                if any(len(v) != 5 for v in rmap.values()):
                    fail(f"{rpath}: expected 6 columns per row")
                g3 = all(r.get("instances") == "paired"
                         and r.get("workflow_graph") == model
                         and r.get("instance_hash") == rmap[r["episode"]][0]
                         for r in recs)
                if not g3:
                    note("G3 stamps", False, f"{model} {scen} {pol}")
                seqs[pol] = tuple(rmap[e][0] for e in range(EPISODES))
                if pol == POLICIES[0]:
                    parts[(model, scen)] = [tuple(rmap[e][1:]) for e in range(EPISODES)]
                vals = [metric_values(r) for r in recs]
                table[pol] = {k: np.array([v[k] for v in vals]) for k in METRICS}
            note("G1 pairing", len(set(seqs.values())) == 1 and len(seqs) == len(POLICIES),
                 f"{model} {scen}: {len(set(seqs.values()))} instance sequence(s) "
                 f"over {len(seqs)} policies")
            data[(model, scen)] = table
        lines.append(f"PASS  G2 episodes / G3 stamps  {model}: checked for every "
                     f"file not listed above as FAIL")

    for scen in SCENARIOS:
        u, d = parts[("undirected", scen)], parts[("directed", scen)]
        shared = all(a[:3] == b[:3] for a, b in zip(u, d))
        differ = sum(a[3] != b[3] for a, b in zip(u, d))
        note("G4 models", shared and differ == EPISODES,
             f"{scen}: qpu_types, substrate, arrivals identical in "
             f"{sum(a[:3] == b[:3] for a, b in zip(u, d))}/{EPISODES} episodes; "
             f"workflows differ in {differ}/{EPISODES}")
    return ok, data


# -------------------------------------------------------------- statistics
def boot_index(n):
    return np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n))


IDX = None


def paired(a, b, higher_better):
    d = a - b
    n = len(d)
    means = d[IDX].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    if higher_better is None:
        better = tied = worse = ""
    else:
        s = np.sign(d) if higher_better else -np.sign(d)
        better, tied, worse = int((s > 0).sum()), int((s == 0).sum()), int((s < 0).sum())
    # Zero differences are dropped first, then the normal approximation is
    # used. Naming the method keeps p the same across scipy versions: older
    # versions pick the exact test when no zeros remain, newer ones do not.
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        p, note = float("nan"), "identical in all episodes"
    else:
        p, note = float(stats.wilcoxon(nonzero, method="approx",
                                       alternative="two-sided").pvalue), ""
    return dict(n=n, n_nonzero=len(nonzero), mean_a=a.mean(), mean_b=b.mean(),
                mean_diff=d.mean(), ci_low=lo, ci_high=hi, a_better=better,
                tied=tied, a_worse=worse, p=p, note=note)


def holm(rows):
    tested = [r for r in rows if not np.isnan(r["p"])]
    order = sorted(tested, key=lambda r: r["p"])
    m = len(order)
    running = 0.0
    for i, r in enumerate(order):
        running = max(running, min(1.0, (m - i) * r["p"]))
        r["p_holm"] = running
    for r in rows:
        r.setdefault("p_holm", float("nan"))
        r["holm_m"] = m
        r["significant"] = (not np.isnan(r["p_holm"])) and r["p_holm"] < ALPHA


def compare(question, data, model, scen, a, b, metrics=None):
    out = []
    ta, tb = data[(model, scen)][a], data[(model, scen)][b]
    gap = abs(ta["completion"].mean() - tb["completion"].mean())
    for met in (metrics or METRICS):
        role, hb = METRICS[met]
        r = paired(ta[met], tb[met], hb)
        notes = [r["note"]] if r["note"] else []
        if met in TOTALS and gap >= CONFOUND_POINTS:
            notes.append("confounded with completion")
        if "SoftIso" in (a, b) and met in HASH_SEED_FIELDS:
            notes.append("SoftIso value conditional on PYTHONHASHSEED=0")
        r.update(question=question, scenario=scen, model=model, a=a, b=b,
                 metric=met, role=role, note="; ".join(notes))
        out.append(r)
    return out


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                        for k, v in r.items()})


# -------------------------------------------------------------------- main
def main():
    global IDX
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []
    ok, data = run_gates(lines)
    with open(os.path.join(OUT_DIR, "gates.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not ok:
        fail("a gate failed; nothing else is computed. See gates.txt.")
    IDX = boot_index(EPISODES)

    # Reference (as-published) records
    ref = {}
    for scen, cfg in SCENARIOS.items():
        agg = load_agg(REF_DIR, cfg)
        for pol in PUBLISHED:
            if pol not in agg:
                fail(f"{REF_DIR}: no record for {pol} {scen}")
            recs = sorted(agg[pol][1], key=lambda r: r["episode"])
            if [r["episode"] for r in recs] != list(range(EPISODES)):
                fail(f"{agg[pol][0]}: episodes are not 0 to {EPISODES - 1}")
            ref[(scen, pol)] = np.array([metric_values(r)["completion"] for r in recs])

    # Per-policy means, descriptive
    means = []
    for (model, scen), table in data.items():
        for pol in POLICIES:
            t = table[pol]
            row = dict(model=model, scenario=scen, policy=pol,
                       zero_failure_episodes=int((t["completion"] == 100.0).sum()))
            for met in METRICS:
                row[f"mean_{met}"] = t[met].mean()
                row[f"sd_{met}"] = t[met].std(ddof=1)
            means.append(row)
    for scen in SCENARIOS:
        for pol in PUBLISHED:
            c = ref[(scen, pol)]
            means.append(dict(model="as-published", scenario=scen, policy=pol,
                              zero_failure_episodes=int((c == 100.0).sum()),
                              mean_completion=c.mean(), sd_completion=c.std(ddof=1)))
    mcols = ["model", "scenario", "policy", "zero_failure_episodes"] + \
        [f"{p}_{m}" for m in METRICS for p in ("mean", "sd")]
    write_csv(os.path.join(OUT_DIR, "policy-means.csv"), means, mcols)

    cols = ["question", "scenario", "model", "a", "b", "metric", "role", "n",
            "n_nonzero", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "a_better",
            "tied", "a_worse", "p", "p_holm", "holm_m", "significant", "note"]
    allrows = []

    # Q1: six pairs per scenario, paired-undirected, oriented by reference order
    q1, ranking = [], []
    for scen in SCENARIOS:
        order = sorted(PUBLISHED, key=lambda p: -ref[(scen, p)].mean())
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                q1 += compare("Q1", data, "undirected", scen, order[i], order[j])
        for i in range(len(order) - 1):
            ranking.append(dict(scenario=scen, higher=order[i], lower=order[i + 1],
                                ref_higher=ref[(scen, order[i])].mean(),
                                ref_lower=ref[(scen, order[i + 1])].mean()))
    holm([r for r in q1 if r["role"] == "primary"])
    allrows += q1

    # Q1 verdicts on adjacent pairs
    for rk in ranking:
        r = next(x for x in q1 if x["scenario"] == rk["scenario"] and x["metric"] == "completion"
                 and x["a"] == rk["higher"] and x["b"] == rk["lower"])
        ref_tie = rk["ref_higher"] == rk["ref_lower"]
        if ref_tie:
            if r["note"].startswith("identical"):
                v = "tie holds"
            elif r["significant"]:
                v = "tie broken"
            else:
                v = "not resolved"
        elif r["significant"]:
            v = "holds" if r["mean_diff"] > 0 else "reverses"
        else:
            v = "not resolved"
        rk.update(paired_higher=r["mean_a"], paired_lower=r["mean_b"],
                  mean_diff=r["mean_diff"], ci_low=r["ci_low"], ci_high=r["ci_high"],
                  p_holm=r["p_holm"], verdict=v)
    write_csv(os.path.join(OUT_DIR, "ranking.csv"), ranking,
              ["scenario", "higher", "lower", "ref_higher", "ref_lower",
               "paired_higher", "paired_lower", "mean_diff", "ci_low", "ci_high",
               "p_holm", "verdict"])

    # Q1 side table: as-published against paired-undirected, unpaired (Welch)
    welch = []
    for scen in SCENARIOS:
        for pol in PUBLISHED:
            x = data[("undirected", scen)][pol]["completion"]
            y = ref[(scen, pol)]
            d = x.mean() - y.mean()
            vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
            se = np.sqrt(vx + vy)
            if se == 0:
                lo = hi = d
            else:
                df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
                t = stats.t.ppf(0.975, df)
                lo, hi = d - t * se, d + t * se
            welch.append(dict(scenario=scen, policy=pol, as_published=y.mean(),
                              paired_undirected=x.mean(), diff=d, ci_low=lo, ci_high=hi))
    write_csv(os.path.join(OUT_DIR, "published-vs-paired.csv"), welch,
              ["scenario", "policy", "as_published", "paired_undirected", "diff",
               "ci_low", "ci_high"])

    # Q2: undirected against directed, per policy
    q2 = []
    for scen in SCENARIOS:
        for pol in PUBLISHED + [HEADLINE]:
            for met in METRICS:
                role, hb = METRICS[met]
                r = paired(data[("undirected", scen)][pol][met],
                           data[("directed", scen)][pol][met], hb)
                r.update(question="Q2", scenario=scen, model="undirected-directed",
                         a=f"{pol} undirected", b=f"{pol} directed", metric=met, role=role)
                q2.append(r)
    holm([r for r in q2 if r["role"] == "primary"])
    allrows += q2

    # Q3: share of SoftIso's published gap that comes from the asymmetry
    q3 = []
    for scen in SCENARIOS:
        su = data[("undirected", scen)]["SoftIso"]["completion"]
        sd = data[("directed", scen)]["SoftIso"]["completion"]
        for b in PUBLISHED[1:]:
            bu = data[("undirected", scen)][b]["completion"]
            bd = data[("directed", scen)][b]["completion"]
            gpub, geq, gdir = su - bd, su - bu, sd - bd
            pub_b = gpub[IDX].mean(axis=1)
            eq_b = geq[IDX].mean(axis=1)
            row = dict(scenario=scen, baseline=b,
                       gap_as_published=gpub.mean(),
                       gap_pub_low=np.percentile(pub_b, 2.5),
                       gap_pub_high=np.percentile(pub_b, 97.5),
                       gap_equal_undirected=geq.mean(),
                       gap_eq_low=np.percentile(eq_b, 2.5),
                       gap_eq_high=np.percentile(eq_b, 97.5),
                       gap_equal_directed=gdir.mean(),
                       gap_dir_low=np.percentile(gdir[IDX].mean(axis=1), 2.5),
                       gap_dir_high=np.percentile(gdir[IDX].mean(axis=1), 97.5))
            if row["gap_pub_low"] > 0 or row["gap_pub_high"] < 0:
                share_b = (pub_b - eq_b) / pub_b
                share_b = share_b[np.isfinite(share_b)]
                row.update(share_from_asymmetry=(gpub.mean() - geq.mean()) / gpub.mean(),
                           share_low=np.percentile(share_b, 2.5),
                           share_high=np.percentile(share_b, 97.5), note="")
            else:
                row.update(share_from_asymmetry="", share_low="", share_high="",
                           note="undefined: gap as published has an interval "
                                "that includes zero")
            q3.append(row)
    write_csv(os.path.join(OUT_DIR, "asymmetry.csv"), q3, list(q3[0].keys()))

    # Q4: BeamVNE against every policy
    q4 = []
    for model in MODELS:
        for scen in SCENARIOS:
            for b in PUBLISHED:
                q4 += compare("Q4", data, model, scen, HEADLINE, b)
    for scen in SCENARIOS:
        for a in TABLE4:
            if a != HEADLINE:
                q4 += compare("Q4", data, "undirected", scen, a, "SoftIso")
    holm([r for r in q4 if r["role"] == "primary"])
    allrows += q4

    # Decision-time ratio for Q4 pairs, descriptive
    ratio = []
    for r in q4:
        if r["metric"] == "decision_time":
            ta = data[(r["model"], r["scenario"])][r["a"]]["decision_time"]
            tb = data[(r["model"], r["scenario"])][r["b"]]["decision_time"]
            ratio.append(dict(scenario=r["scenario"], model=r["model"], a=r["a"], b=r["b"],
                              time_ratio_b_over_a=tb.mean() / ta.mean(),
                              episodes_a_faster=int((ta < tb).sum())))
    write_csv(os.path.join(OUT_DIR, "decision-time-ratio.csv"), ratio,
              ["scenario", "model", "a", "b", "time_ratio_b_over_a", "episodes_a_faster"])

    write_csv(os.path.join(OUT_DIR, "paired-differences.csv"), allrows, cols)
    print(f"\nwrote {OUT_DIR}: gates.txt, policy-means.csv, ranking.csv, "
          f"published-vs-paired.csv, asymmetry.csv, decision-time-ratio.csv, "
          f"paired-differences.csv")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"analyse-paired: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
