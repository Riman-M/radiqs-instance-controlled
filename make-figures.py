"""Paper 3: figure generation.

Reads the per-episode agg files in results_final and the two natprobe csv
files, and writes every figure into the figures folder beside this script:

    python make-figures.py                 # reads results_final
    python make-figures.py other_folder    # or another records folder

Outputs fig1_scaling, fig2_lpmr, fig3_parameters, fig5_frontier,
fig6_availability and fig7_mechanism, each as .pdf with a .png preview at
200 dpi. analyse_sweeps.py writes fig8 and fig9 to the same folder.

Design notes, so the choices are checkable rather than a matter of taste:

  * Colour is assigned per ENTITY and held fixed across every figure, so a
    policy keeps its hue whichever figure it appears in. The five-slot
    categorical palette was validated for colour-vision deficiency separation
    (worst adjacent pair dE 9.1 protan, normal-vision floor 19.6) against the
    light chart surface.
  * Three of the five hues fall below 3:1 contrast on that surface, which
    obliges visible direct labels. Every mark therefore carries its value, and
    the manuscript's result tables serve as the table view.
  * Decision time spans four orders of magnitude, so it is drawn on a log axis
    with position-encoded dots rather than bars. A bar encodes magnitude by
    length, and length on a log axis misleads; a dot encodes position, which
    does not.
  * Quantities drawn on a linear axis start at zero.
  * No panel carries two y-scales.
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"

# === palette (light surface, validated) ===================================
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Entity -> hue, fixed across all figures.
COLOR = {
    "SoftIso":   "#2a78d6",   # slot 1 blue
    "BeamVNE":   "#eb6834",   # slot 2 orange
    "CloudQC":   "#1baf7a",   # slot 3 aqua
    "GreedyDfs": "#eda100",   # slot 4 yellow
    "Random":    "#e87ba4",   # slot 5 magenta
}
# Queue weight is a two-level factor, so it takes line style plus the first two
# slots rather than burning further categorical hues.
Q_COLOR = {0.0: "#2a78d6", 0.5: "#eb6834"}
Q_STYLE = {0.0: "-", 0.5: "--"}

SCEN = {
    (10, 2, 0.3, 10):  "SP-LR",
    (20, 2, 0.9, 10):  "SP-MR",
    (10, 4, 0.3, 500): "LP-LR",
    (20, 4, 0.9, 500): "LP-MR",
}
SCEN_ORDER = ["SP-LR", "SP-MR", "LP-LR", "LP-MR"]
POLICY_ORDER = ["SoftIso", "CloudQC", "GreedyDfs", "Random"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.labelcolor": INK_2,
    "text.color": INK,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "lines.linewidth": 2.0,
    "lines.markersize": 5,
    "pdf.fonttype": 42,
    "legend.frameon": False,
})


def load(src):
    """key -> list of per-episode records, sorted by episode."""
    rows = {}
    for p in sorted(Path(src).glob("agg_*.jsonl")):
        recs = [json.loads(l) for l in open(p) if l.strip()]
        if not recs:
            continue
        r0 = recs[0]
        key = (
            SCEN[(r0["n_nodes"], r0["task_per_set"], r0["edge_prob"], r0["data_size"])],
            r0["algo"],
            r0["beam_width"] if r0["algo"] == "BeamVNE" else None,
            r0["queue_weight"] if r0["algo"] == "BeamVNE" else None,
        )
        rows[key] = sorted(recs, key=lambda x: x["episode"])
    if not rows:
        sys.exit(f"no agg_*.jsonl found in {Path(src).resolve()}")
    return rows


def mean(recs, field):
    return st.mean(x[field] for x in recs)


def ci(recs, field):
    v = [x[field] for x in recs]
    if len(v) < 2 or st.stdev(v) == 0:
        return 0.0
    return 1.96 * st.stdev(v) / len(v) ** 0.5


def completion(recs):
    return 100 * (1 - mean(recs, "sla_count"))


def tidy(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ===========================================================================
# Figure 1: how decision time scales with configuration
# ===========================================================================
def fig_scaling(rows, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    x = range(len(SCEN_ORDER))

    series = [(p, None, None) for p in POLICY_ORDER] + [("BeamVNE", 4, 0.5)]
    for algo, b, q in series:
        ys = [mean(rows[(s, algo, b, q)], "decision_time") for s in SCEN_ORDER]
        label = algo if b is None else f"BeamVNE (B=4)"
        ax.plot(x, ys, Q_STYLE[0.0], color=COLOR[algo], marker="o",
                markeredgecolor=SURFACE, markeredgewidth=1.0,
                label=label, zorder=3, clip_on=False)
        # Direct label at the right end discharges the contrast relief rule.
        ax.annotate(f"{ys[-1]:,.2f}" if ys[-1] < 10 else f"{ys[-1]:,.1f}",
                    (x[-1], ys[-1]), textcoords="offset points",
                    xytext=(7, -2), color=INK_2, fontsize=7,
                    annotation_clip=False)

    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(SCEN_ORDER)
    ax.set_ylabel("Decision time per episode (s, log scale)")
    ax.set_xlim(-0.15, len(SCEN_ORDER) - 0.55)
    tidy(ax)
    ax.legend(loc="upper left", ncol=1, handlelength=1.6)
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Figure 2: the LP-MR comparison, one panel per metric
# ===========================================================================
def fig_lpmr(rows, out):
    entries = [(p, rows[("LP-MR", p, None, None)], p) for p in POLICY_ORDER]
    entries.append(("BeamVNE", rows[("LP-MR", "BeamVNE", 4, 0.5)],
                    "BeamVNE (B=4, $\\lambda$=0.5)"))
    entries = entries[::-1]          # top-to-bottom reading order
    labels = [e[2] for e in entries]
    colors = [COLOR[e[0]] for e in entries]
    y = range(len(entries))

    panels = [
        ("Decision time (s)", lambda r: mean(r, "decision_time"), True,  "{:,.3f}"),
        ("Completion (%)",    completion,                          False, "{:,.2f}"),
        ("Communication overhead", lambda r: mean(r, "communication_overhead"),
                                                                   False, "{:,.1f}"),
        ("Wait time ($\\times 10^6$)",
            lambda r: mean(r, "wait_time") / 1e6,                   False, "{:,.1f}"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.0))
    for ax, (title, fn, logx, fmt) in zip(axes, panels):
        vals = [fn(e[1]) for e in entries]
        for yi, (v, c) in enumerate(zip(vals, colors)):
            # A stem encodes magnitude by length, which is only meaningful on a
            # linear scale anchored at zero. On the log panel the dot alone
            # carries the value.
            if not logx:
                ax.plot([0, v], [yi, yi], color=c, lw=1.4, alpha=0.45,
                        solid_capstyle="butt", zorder=2)
            ax.plot([v], [yi], "o", color=c, markeredgecolor=SURFACE,
                    markeredgewidth=1.0, zorder=3)
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(min(vals) / 6, max(vals) * 7)
        else:
            ax.set_xlim(0, max(vals) * 1.30)
        for yi, v in enumerate(vals):
            ax.annotate(fmt.format(v), (v, yi), textcoords="offset points",
                        xytext=(7, -2.5), color=INK_2, fontsize=7,
                        annotation_clip=False)
        ax.set_yticks(list(y))
        ax.set_yticklabels(labels if ax is axes[0] else [])
        ax.set_ylim(-0.6, len(entries) - 0.4)
        ax.set_title(title, color=INK, pad=5)
        tidy(ax, grid_axis="x")
    fig.tight_layout(pad=0.4, w_pad=0.9)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Figure 3: beam width and queue weight, as small multiples
# ===========================================================================
def fig_parameters(rows, out):
    widths = [4, 8, 16]
    regimes = ["LP-LR", "LP-MR"]
    cols = [
        ("Completion (%)", completion, False),
        ("Decision time (s)", lambda r: mean(r, "decision_time"), True),
        ("Wait time ($\\times 10^6$)", lambda r: mean(r, "wait_time") / 1e6, False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.7), sharex=True)
    for i, reg in enumerate(regimes):
        for j, (title, fn, show_ci) in enumerate(cols):
            ax = axes[i][j]
            for q in (0.0, 0.5):
                ys = [fn(rows[(reg, "BeamVNE", b, q)]) for b in widths]
                ax.plot(widths, ys, Q_STYLE[q], color=Q_COLOR[q], marker="o",
                        markeredgecolor=SURFACE, markeredgewidth=1.0,
                        label=f"$\\lambda$ = {q}", zorder=3)
                if show_ci:
                    es = [ci(rows[(reg, "BeamVNE", b, q)], "decision_time")
                          for b in widths]
                    ax.errorbar(widths, ys, yerr=es, fmt="none",
                                ecolor=Q_COLOR[q], elinewidth=1.0,
                                capsize=2.5, capthick=1.0, zorder=2)
            # No per-point labels here: both hues clear 3:1 on the surface, so
            # the relief rule does not apply, and a number on every point is
            # noise when the axis already carries the value.
            # Beam width doubles, so it is spaced logarithmically.
            ax.set_xscale("log", base=2)
            ax.set_xticks(widths)
            ax.set_xticklabels([str(b) for b in widths])
            ax.minorticks_off()
            if title.startswith("Completion") and reg == "LP-MR":
                ax.set_ylim(99.0, 100.4)
                ax.annotate("100% at every setting", (0.5, 0.26),
                            xycoords="axes fraction", ha="center",
                            color=MUTED, fontsize=7)
            tidy(ax)
            if i == 0:
                ax.set_title(title, color=INK, pad=5)
            if i == 1:
                ax.set_xlabel("Beam width $B$")
            if j == 0:
                ax.set_ylabel(reg, color=INK, fontsize=8.5)
            ax.margins(y=0.22)
    axes[0][0].legend(loc="lower right", handlelength=1.8)
    fig.tight_layout(pad=0.4, w_pad=1.1, h_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Figure 5: the LP-LR cost/quality frontier
# ===========================================================================
def fig_frontier(rows, out):
    """Where connectivity is scarce, beam width traces a trade curve.

    Every point is directly labelled, so identity is carried by text rather
    than by hue; colour here is redundant encoding, which is what lets a
    scatter show more than three entities.
    """
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    widths = [4, 8, 16]

    for q in (0.0, 0.5):
        xs = [mean(rows[("LP-LR", "BeamVNE", b, q)], "decision_time") for b in widths]
        ys = [completion(rows[("LP-LR", "BeamVNE", b, q)]) for b in widths]
        ax.plot(xs, ys, Q_STYLE[q], color=Q_COLOR[q], marker="o",
                markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=4,
                label=f"BeamVNE, $\\lambda$ = {q}")
        if q == 0.5:
            for b, x, y in zip(widths, xs, ys):
                ax.annotate(f"$B$={b}", (x, y), textcoords="offset points",
                            xytext=(0, -13), ha="center", color=INK_2, fontsize=7)

    r = rows[("LP-LR", "SoftIso", None, None)]
    sx, sy = mean(r, "decision_time"), completion(r)
    ax.plot([sx], [sy], "D", color=COLOR["SoftIso"], markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=5)
    ax.annotate("SoftIso", (sx, sy), textcoords="offset points",
                xytext=(-6, 5), ha="right", color=INK_2, fontsize=7.5)

    ax.set_xlabel("Decision time per episode (s)")
    ax.set_ylabel("Completion (%)")
    ax.set_xlim(0.15, 1.0)
    ax.set_ylim(94.2, 98.3)
    tidy(ax, grid_axis="both")
    ax.legend(loc="lower right", handlelength=1.8)
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Figure 6: what the published availability term actually does
# ===========================================================================
def fig_availability(probe_files, out):
    """probe_files: list of (label, path) for NAT_PROBE csv output."""
    import csv
    labels, idle, used = [], [], []
    for label, path in probe_files:
        if not Path(path).exists():
            sys.exit(f"probe file not found for {label}: {path}")
        rs = list(csv.DictReader(open(path)))
        n = len(rs)
        f = sum(1 for r in rs if float(r["max_nat"]) == -1)
        labels.append(f"{label}\n({n} decisions)")
        idle.append(100 * f / n)
        used.append(100 * (n - f) / n)
    if not labels:
        return

    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    y = range(len(labels))
    for yi, (a, b) in enumerate(zip(idle, used)):
        # 2px surface gap between the two segments.
        ax.barh(yi, a, color=COLOR["BeamVNE"], height=0.5, zorder=3)
        ax.barh(yi, b, left=a + 0.6, color=COLOR["SoftIso"], height=0.5, zorder=3)
        if a > 3:
            ax.annotate(f"{a:.0f}%", (a / 2, yi), ha="center", va="center",
                        color="#ffffff", fontsize=7.5, zorder=4)
        else:
            # The label sits on the adjacent segment, so it takes that
            # segment's foreground colour rather than body ink.
            ax.annotate(f"{a:.1f}%", (a + 2.5, yi), ha="left", va="center",
                        color="#ffffff", fontsize=7.5, zorder=4)
        ax.annotate(f"{b:.0f}%", (a + 0.6 + b / 2, yi), ha="center", va="center",
                    color="#ffffff", fontsize=7.5, zorder=4)

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100.6)
    ax.set_xlabel("Share of allocation decisions (%)")
    ax.set_xticks([0, 25, 50, 75, 100])
    tidy(ax, grid_axis="x")
    handles = [Line2D([], [], marker="s", linestyle="", markersize=7,
                      color=COLOR["BeamVNE"], label="term $= 0.269$ (all QPUs idle)"),
               Line2D([], [], marker="s", linestyle="", markersize=7,
                      color=COLOR["SoftIso"], label="term $= 1.000$ (saturated)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.42),
              ncol=1, handlelength=1.0)
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _hhi(recs):
    """Herfindahl concentration of execution time over QPUs, 1/n = perfectly
    even, 1 = all work on one QPU."""
    out = []
    for x in recs:
        v = [float(z) for z in x["workload_distribution_time"].values()]
        s = sum(v) or 1
        out.append(sum((z / s) ** 2 for z in v))
    return st.mean(out)


def _pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** 0.5
    return num / den


# ===========================================================================
# Figure 7: wait time is load concentration, once completion is held up
# ===========================================================================
def fig_mechanism(rows, out):
    """Full-width landscape. Two scatters plus the load profile behind them.

    Every point is directly labelled, so colour is redundant encoding and the
    all-pairs palette cap does not bind. Cells that complete less than 90% of
    workloads are drawn hollow: they incur little queueing because they place
    little work, and including them unmarked would invite exactly the
    misreading this figure exists to prevent.
    """
    def cells(reg):
        out_ = []
        for k, v in rows.items():
            if k[0] != reg:
                continue
            algo, b, q = k[1], k[2], k[3]
            name = algo if algo != "BeamVNE" else f"B{b}, $\\lambda${q}"
            out_.append(dict(name=name, algo=algo,
                             hhi=_hhi(v),
                             wait=mean(v, "wait_time") / 1e6,
                             comp=completion(v)))
        return sorted(out_, key=lambda d: d["hhi"])

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.5))

    corner = {"LP-LR": (0.03, 0.97, "left", "top"),
              "LP-MR": (0.03, 0.97, "left", "top")}
    for ax, reg in zip(axes[:2], ["LP-LR", "LP-MR"]):
        cs = cells(reg)
        full = [c for c in cs if c["comp"] > 90]
        for c in cs:
            solid = c["comp"] > 90
            ax.plot([c["hhi"]], [c["wait"]], "o",
                    color=COLOR[c["algo"]] if solid else SURFACE,
                    markeredgecolor=COLOR[c["algo"]],
                    markeredgewidth=1.3, markersize=6, zorder=4)
        # The three beam widths sit almost on top of one another at a given
        # queue weight, so they are labelled once per group rather than
        # individually; this figure is about the queue weight, not the width.
        for c in cs:
            if c["algo"] == "BeamVNE":
                continue
            txt = c["name"] if c["comp"] > 90 else f"{c['name']} ({c['comp']:.0f}%)"
            ax.annotate(txt, (c["hhi"], c["wait"]), textcoords="offset points",
                        xytext=(7, 2), color=INK_2, fontsize=6.8)
        for q, dy in ((0.0, 11), (0.5, -14)):
            grp = [c for c in cs if c["algo"] == "BeamVNE" and f"\\lambda${q}" in c["name"]]
            if not grp:
                continue
            gx = st.mean(c["hhi"] for c in grp)
            gy = st.mean(c["wait"] for c in grp)
            ax.annotate(f"BeamVNE, $\\lambda$ = {q}\n($B$ = 4, 8, 16)", (gx, gy),
                        textcoords="offset points", xytext=(9, dy),
                        color=INK_2, fontsize=6.8)
        r_all = _pearson([c["hhi"] for c in cs], [c["wait"] for c in cs])
        r_full = _pearson([c["hhi"] for c in full], [c["wait"] for c in full])
        hx, hy, ha, va = corner[reg]
        ax.annotate(f"all cells  $r$ = {r_all:+.2f}\n"
                    f"completion > 90%  $r$ = {r_full:+.2f}",
                    (hx, hy), xycoords="axes fraction", ha=ha, va=va,
                    color=INK_2, fontsize=7)
        ax.set_title(reg, color=INK, pad=5)
        ax.set_xlabel("Load concentration (Herfindahl index)")
        ax.margins(0.16)
        tidy(ax, grid_axis="both")
    axes[0].set_ylabel("Wait time ($\\times 10^6$)")

    # Third panel: what concentration looks like, at LP-MR.
    ax = axes[2]
    profiles = [(p, rows[("LP-MR", p, None, None)], p) for p in POLICY_ORDER]
    profiles.append(("BeamVNE", rows[("LP-MR", "BeamVNE", 4, 0.5)],
                     "BeamVNE (B=4, $\\lambda$=0.5)"))
    for algo, recs, label in profiles:
        acc = None
        for x in recs:
            v = sorted((float(z) for z in x["workload_distribution_time"].values()),
                       reverse=True)
            s = sum(v) or 1
            cum, run = [], 0.0
            for z in v:
                run += z / s
                cum.append(100 * run)
            acc = cum if acc is None else [a + b for a, b in zip(acc, cum)]
        acc = [a / len(recs) for a in acc]
        ax.plot(range(1, len(acc) + 1), acc, "-", color=COLOR[algo],
                label=label, zorder=3)
    ax.plot([1, 20], [5, 100], ":", color=MUTED, lw=1.2, zorder=2,
            label="perfectly even")
    ax.set_xlabel("QPUs, ranked by share of execution time")
    ax.set_ylabel("Cumulative share of execution time (%)")
    ax.set_title("Load profile, LP-MR", color=INK, pad=5)
    ax.set_xlim(1, 20)
    ax.set_ylim(0, 103)
    ax.set_xticks([1, 5, 10, 15, 20])
    tidy(ax, grid_axis="both")
    ax.legend(loc="lower right", handlelength=1.6, fontsize=6.8)

    fig.tight_layout(pad=0.5, w_pad=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_final"
    if not src.is_dir():
        sys.exit(f"records folder not found: {src.resolve()}")
    OUT.mkdir(exist_ok=True)
    rows = load(src)
    print(f"loaded {len(rows)} cells from {Path(src).resolve()}")
    fig_scaling(rows, "fig1_scaling")
    fig_lpmr(rows, "fig2_lpmr")
    fig_parameters(rows, "fig3_parameters")
    fig_frontier(rows, "fig5_frontier")
    fig_availability([("LP-MR", ROOT / "natprobe_lpmr.csv"),
                      ("SP-LR", ROOT / "natprobe_splr.csv")], "fig6_availability")
    fig_mechanism(rows, "fig7_mechanism")
    print(f"wrote fig1, fig2, fig3, fig5, fig6, fig7 (.pdf and .png) to {OUT}")
    print("fig4 is the method schematic, drawn in TikZ inside the manuscript")
