"""Paired analysis of the size and density sweeps written by run_sweep.py.

Follows claude/paper3-paired-extension-plan.md, fixed before the sweeps ran:

  gates   every cell ok with the expected episodes, one instance sequence per
          cell, every record stamped paired and undirected, and the size cell
          at k = 4 identical to the density cell at p = 0.9
  cells   per cell and policy: completion, waiting time, communication
          overhead, decision time, episodes with full completion
  pairs   BeamVNE B4 Q0.5 and B16 Q0.5 against every other policy in each cell,
          paired over episodes; Holm within each sweep on completion
  before  each cell against its published-mode counterpart in sweeps/,
          descriptive only

Run from the repository root:

    python analyse-sweeps-paired.py

Reads PAIRED_DIR/size, PAIRED_DIR/density and REF_DIR/size, REF_DIR/density,
and writes CSV tables and gates.txt to OUT_DIR. Stops with a message if any
gate fails.
"""

import csv
import glob
import json
import os
import re

import numpy as np
from scipy import stats

# ---------------------------------------------------------------- settings
PAIRED_DIR = "sweeps-paired"
REF_DIR = "sweeps"                 # published-mode sweeps, for comparison only
OUT_DIR = "sweeps-paired-analysis"
SWEEPS = {"size": "k", "density": "p"}
EPISODES = 20
WORKFLOW_GRAPH = "undirected"
N_BOOT = 10000
BOOT_SEED = 22
ALPHA = 0.05
CONFOUND_POINTS = 1.0
FOCUS = ["BeamVNE-B4-Q0.5", "BeamVNE-B16-Q0.5"]
SAME_INSTANCES = (("size", "20n_4t_0.9p_500b"), ("density", "20n_4t_0.9p_500b"))

METRICS = {                       # metric: (role, higher is better)
    "completion": ("primary", True),
    "wait_time": ("secondary", False),
    "communication_overhead": ("secondary", False),
    "decision_time": ("secondary", False),
}
TOTALS = {"wait_time", "communication_overhead"}

AGG_RE = re.compile(
    r"^agg_(?P<algo>[A-Za-z]+)_(?P<tag>.+?)_(?P<cfg>\d+n_\d+t_[\d.]+p_\d+b)"
    r"_B(?P<w>\d+)_Q(?P<q>[\d.]+)\.jsonl$")
RNG_RE = re.compile(
    r"^rngcheck_(?P<algo>[A-Za-z]+)_(?P<tag>.+?)_(?P<cfg>\d+n_\d+t_[\d.]+p_\d+b)"
    r"_B(?P<w>\d+)_Q(?P<q>[\d.]+)\.csv$")
CFG_RE = re.compile(r"^(?P<n>\d+)n_(?P<k>\d+)t_(?P<p>[\d.]+)p_(?P<b>\d+)b$")


def fail(msg):
    raise SystemExit(f"analyse-sweeps-paired: {msg}")


def label(algo, w, q):
    return f"BeamVNE-B{int(w)}-Q{float(q):.1f}" if algo == "BeamVNE" else algo


def cell_value(sweep, cfg):
    m = CFG_RE.match(cfg)
    if not m:
        fail(f"cannot parse configuration {cfg}")
    return int(m["k"]) if SWEEPS[sweep] == "k" else float(m["p"])


def values(rec):
    for k in ("sla_count", "wait_time", "communication_overhead", "decision_time"):
        if k not in rec:
            fail(f"record lacks field {k!r}")
    return {"completion": 100.0 * (1.0 - float(rec["sla_count"])),
            "wait_time": float(rec["wait_time"]),
            "communication_overhead": float(rec["communication_overhead"]),
            "decision_time": float(rec["decision_time"])}


def load(folder):
    """{cfg: {policy: (path, records sorted by episode)}}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "agg_*.jsonl"))):
        m = AGG_RE.match(os.path.basename(path))
        if not m:
            fail(f"cannot parse file name {path}")
        pol = label(m["algo"], m["w"], m["q"])
        with open(path, encoding="utf-8") as fh:
            recs = sorted((json.loads(l) for l in fh if l.strip()),
                          key=lambda r: r["episode"])
        if pol in out.setdefault(m["cfg"], {}):
            fail(f"two files for {pol} {m['cfg']} in {folder}")
        out[m["cfg"]][pol] = (path, recs)
    return out


def load_rng(folder):
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "rngcheck_*.csv"))):
        m = RNG_RE.match(os.path.basename(path))
        if not m:
            fail(f"cannot parse file name {path}")
        with open(path, encoding="utf-8") as fh:
            rows = [r for r in csv.reader(fh) if r]
        out.setdefault(m["cfg"], {})[label(m["algo"], m["w"], m["q"])] = (path, rows)
    return out


# ------------------------------------------------------------------- gates
def gates(lines):
    ok = True

    def note(gate, passed, text):
        nonlocal ok
        ok = ok and passed
        lines.append(f"{'PASS' if passed else 'FAIL'}  {gate}  {text}")

    data = {}
    for sweep in SWEEPS:
        folder = os.path.join(PAIRED_DIR, sweep)
        if not os.path.isdir(folder):
            fail(f"missing folder {folder}")
        mans = glob.glob(os.path.join(folder, "sweep_manifest_*.csv"))
        if len(mans) != 1:
            fail(f"expected one manifest in {folder}, found {len(mans)}")
        with open(mans[0], encoding="utf-8") as fh:
            rows = [r for r in csv.reader(fh) if r]
        bad = [r for r in rows if len(r) < 4 or r[3] != "ok" or int(r[1]) != EPISODES]
        note("G1 manifest", not bad, f"{sweep}: {len(rows)} entries, {len(bad)} not ok "
             f"with {EPISODES} episodes")

        agg, rng = load(folder), load_rng(folder)
        if set(agg) != set(rng):
            fail(f"{sweep}: agg and rngcheck cover different cells")
        data[sweep] = {}
        for cfg in sorted(agg, key=lambda c: cell_value(sweep, c)):
            pols = sorted(agg[cfg])
            if sorted(rng[cfg]) != pols:
                fail(f"{sweep} {cfg}: agg and rngcheck cover different policies")
            seqs, table = set(), {}
            for pol in pols:
                apath, recs = agg[cfg][pol]
                rmap = {int(r[0]): r[1] for r in rng[cfg][pol][1]}
                eps = [r["episode"] for r in recs]
                if eps != list(range(EPISODES)) or sorted(rmap) != list(range(EPISODES)):
                    note("G2 episodes", False, f"{sweep} {cfg} {pol}")
                    continue
                stamped = all(r.get("instances") == "paired"
                              and r.get("workflow_graph") == WORKFLOW_GRAPH
                              and r.get("instance_hash") == rmap[r["episode"]]
                              for r in recs)
                if not stamped:
                    note("G3 stamps", False, f"{sweep} {cfg} {pol}")
                seqs.add(tuple(rmap[e] for e in range(EPISODES)))
                vals = [values(r) for r in recs]
                table[pol] = {k: np.array([v[k] for v in vals]) for k in METRICS}
            note("G2 pairing", len(seqs) == 1,
                 f"{sweep} {cfg}: {len(seqs)} instance sequence(s) over {len(pols)} policies")
            data[sweep][cfg] = table
        lines.append(f"PASS  G2 episodes / G3 stamps  {sweep}: every file not listed "
                     f"above as FAIL")

    (s1, c1), (s2, c2) = SAME_INSTANCES
    a, b = load(os.path.join(PAIRED_DIR, s1)), load(os.path.join(PAIRED_DIR, s2))
    common = sorted(set(a.get(c1, {})) & set(b.get(c2, {})))
    differ = []
    for pol in common:
        for ra, rb in zip(a[c1][pol][1], b[c2][pol][1]):
            keys = {k for k in ra if k != "decision_time"} | {k for k in rb if k != "decision_time"}
            if any(ra.get(k) != rb.get(k) for k in keys):
                differ.append(pol)
                break
    note("G4 repeat", bool(common) and not differ,
         f"{s1} {c1} against {s2} {c2}: {len(common)} common policies, "
         f"{len(differ)} differ outside decision_time {differ}")
    return ok, data


# -------------------------------------------------------------- statistics
IDX = None


def paired(a, b, hb):
    d = a - b
    means = d[IDX].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    s = np.sign(d) if hb else -np.sign(d)
    nz = d[d != 0]
    if len(nz) == 0:
        p, note = float("nan"), "identical in all episodes"
    else:
        p, note = float(stats.wilcoxon(nz, method="approx",
                                       alternative="two-sided").pvalue), ""
    return dict(n=len(d), n_nonzero=len(nz), mean_a=a.mean(), mean_b=b.mean(),
                mean_diff=d.mean(), ci_low=lo, ci_high=hi,
                a_better=int((s > 0).sum()), tied=int((s == 0).sum()),
                a_worse=int((s < 0).sum()), p=p, note=note)


def holm(rows):
    tested = sorted((r for r in rows if not np.isnan(r["p"])), key=lambda r: r["p"])
    m, run = len(tested), 0.0
    for i, r in enumerate(tested):
        run = max(run, min(1.0, (m - i) * r["p"]))
        r["p_holm"] = run
    for r in rows:
        r.setdefault("p_holm", float("nan"))
        r["holm_m"] = m
        r["significant"] = (not np.isnan(r["p_holm"])) and r["p_holm"] < ALPHA


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    global IDX
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []
    ok, data = gates(lines)
    with open(os.path.join(OUT_DIR, "gates.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not ok:
        fail("a gate failed; nothing else is computed. See gates.txt.")
    IDX = np.random.default_rng(BOOT_SEED).integers(0, EPISODES, size=(N_BOOT, EPISODES))

    means, pairs, before = [], [], []
    for sweep, axis in SWEEPS.items():
        ref = load(os.path.join(REF_DIR, sweep)) if os.path.isdir(os.path.join(REF_DIR, sweep)) else {}
        rows = []
        for cfg, table in data[sweep].items():
            x = cell_value(sweep, cfg)
            for pol, t in sorted(table.items()):
                row = dict(sweep=sweep, axis=axis, value=x, policy=pol,
                           full_completion_episodes=int((t["completion"] == 100.0).sum()))
                for met in METRICS:
                    row[f"mean_{met}"] = t[met].mean()
                    row[f"sd_{met}"] = t[met].std(ddof=1)
                means.append(row)

                if pol in ref.get(cfg, {}):
                    r = np.array([values(v)["completion"] for v in ref[cfg][pol][1]])
                    c = t["completion"]
                    vx, vy = c.var(ddof=1) / len(c), r.var(ddof=1) / len(r)
                    se, dd = np.sqrt(vx + vy), c.mean() - r.mean()
                    if se == 0:
                        lo = hi = dd
                    else:
                        df = (vx + vy) ** 2 / (vx ** 2 / (len(c) - 1) + vy ** 2 / (len(r) - 1))
                        tq = stats.t.ppf(0.975, df)
                        lo, hi = dd - tq * se, dd + tq * se
                    before.append(dict(sweep=sweep, axis=axis, value=x, policy=pol,
                                       published_mode=r.mean(), paired=c.mean(),
                                       diff=dd, ci_low=lo, ci_high=hi,
                                       published_episodes=len(r)))

            for a in FOCUS:
                if a not in table:
                    continue
                for b in sorted(table):
                    if b == a or (b in FOCUS and FOCUS.index(b) < FOCUS.index(a)):
                        continue
                    gap = abs(table[a]["completion"].mean() - table[b]["completion"].mean())
                    for met, (role, hb) in METRICS.items():
                        r = paired(table[a][met], table[b][met], hb)
                        notes = [r["note"]] if r["note"] else []
                        if met in TOTALS and gap >= CONFOUND_POINTS:
                            notes.append("confounded with completion")
                        if "SoftIso" in (a, b) and met == "wait_time":
                            notes.append("SoftIso value conditional on PYTHONHASHSEED=0")
                        r.update(sweep=sweep, axis=axis, value=x, a=a, b=b, metric=met,
                                 role=role, note="; ".join(notes))
                        rows.append(r)
        holm([r for r in rows if r["role"] == "primary"])
        pairs += rows

    mcols = ["sweep", "axis", "value", "policy", "full_completion_episodes"] + \
        [f"{s}_{m}" for m in METRICS for s in ("mean", "sd")]
    write_csv(os.path.join(OUT_DIR, "cell-means.csv"), means, mcols)
    write_csv(os.path.join(OUT_DIR, "paired-differences.csv"), pairs,
              ["sweep", "axis", "value", "a", "b", "metric", "role", "n", "n_nonzero",
               "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "a_better", "tied",
               "a_worse", "p", "p_holm", "holm_m", "significant", "note"])
    write_csv(os.path.join(OUT_DIR, "published-vs-paired.csv"), before,
              ["sweep", "axis", "value", "policy", "published_mode", "paired", "diff",
               "ci_low", "ci_high", "published_episodes"])
    print(f"\nwrote {OUT_DIR}: gates.txt, cell-means.csv, paired-differences.csv, "
          f"published-vs-paired.csv")


if __name__ == "__main__":
    main()
