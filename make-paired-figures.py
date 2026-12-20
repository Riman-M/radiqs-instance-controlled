"""Paper 3: figures from the instance-controlled (paired) records.

Run from the repository root, with no arguments:

    python make-paired-figures.py

Reads paired/undirected, paired/directed and sweeps-paired/{size,density}.
Writes into figures/, each as .pdf with a .png preview at 400 dpi:

    fig-frontier-paired   LP-LR, completion against decision time, both models
    fig-size-paired       workflow-size sweep, completion and decision time
    fig-density-paired    density sweep, completion and decision time
    fig-parameters-paired beam width and queue weight, LP-LR and LP-MR
    fig-wait-paired       waiting time against processors used, LP-LR and LP-MR
    fig-share-paired      SoftIso's lead as published and on equal terms

The last one reads paired-analysis/asymmetry.csv, written by analyse-paired.py.

Every plotted value is printed first, so it can be checked against the
records and the analysis tables rather than read off a chart. A missing file
or a cell with the wrong episode count stops the script with a message.
"""

import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"

# Entity colours, the same as make-figures.py and analyse_sweeps.py.
COLOR = {"SoftIso": "#2a78d6", "BeamVNE": "#eb6834", "CloudQC": "#1baf7a",
         "GreedyDfs": "#eda100", "Random": "#e87ba4"}
# Darker shades of the same hues for text, so labels reach 4.5:1 on white.
TEXT = {"SoftIso": "#1d5aa3", "BeamVNE": "#b2461b", "CloudQC": "#127a55",
        "GreedyDfs": "#8a5d00", "Random": "#b0406b"}
MARKER = {"SoftIso": "s", "CloudQC": "^", "GreedyDfs": "v", "Random": "D"}
BEAM_MARKER = {4: "o", 8: "P", 16: "X"}
Q_STYLE = {0.0: ":", 0.5: "-"}
MUTED = "#6b6b6b"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "regular",
    "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 400, "savefig.bbox": "tight",
})


def fail(msg):
    sys.exit(f"make-paired-figures: {msg}")


def load_cell(folder, pattern, episodes):
    files = sorted(glob.glob(str(ROOT / folder / pattern)))
    if len(files) != 1:
        fail(f"expected one file for {folder}/{pattern}, found {len(files)}")
    recs = [json.loads(l) for l in open(files[0]) if l.strip()]
    eps = sorted(r["episode"] for r in recs)
    if eps != list(range(episodes)):
        fail(f"{files[0]} holds episodes {eps[:3]}...{eps[-3:]}, expected 0 to {episodes - 1}")
    return recs


def completion(recs):
    return st.mean(100.0 * (1.0 - r["sla_count"]) for r in recs)


def dtime(recs):
    return st.mean(r["decision_time"] for r in recs)


def wait(recs):
    return st.mean(r["wait_time"] for r in recs) / 1e6


def qpus(recs):
    return st.mean(sum(1 for v in r["workload_distribution_task"].values() if v > 0)
                   for r in recs)


def seconds(x, _):
    return f"{x:g}"


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf and .png")


SCEN = {"LP-LR": "10n_4t_0.3p_500b", "LP-MR": "20n_4t_0.9p_500b"}
BASELINES = ["CloudQC", "GreedyDfs", "Random"]


def paired_cell(model, scen, policy, beam=None, q=None):
    tag = f"paired-{model}_{SCEN[scen]}"
    if policy == "BeamVNE":
        pat = f"agg_BeamVNE_{tag}_B{beam}_Q{q}.jsonl"
    else:
        pat = f"agg_{policy}_{tag}_*.jsonl"
    return load_cell(f"paired/{model}", pat, 50)


# ===========================================================================
# Frontier at LP-LR: completion against decision time, both workflow models
# ===========================================================================
def fig_frontier():
    print("\n== fig-frontier-paired: LP-LR, 50 episodes per cell")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, model in zip(axes, ["undirected", "directed"]):
        soft = paired_cell(model, "LP-LR", "SoftIso")
        sx, sy = dtime(soft), completion(soft)
        print(f"  {model:10s} SoftIso            time {sx:7.3f} s  completion {sy:6.2f}")
        for q in (0.0, 0.5):
            xs, ys = [], []
            for b in (4, 8, 16):
                r = paired_cell(model, "LP-LR", "BeamVNE", b, q)
                xs.append(dtime(r)); ys.append(completion(r))
                print(f"  {model:10s} BeamVNE B{b:<2d} Q{q}  time {xs[-1]:7.3f} s  completion {ys[-1]:6.2f}")
            ax.plot(xs, ys, Q_STYLE[q], color=COLOR["BeamVNE"], zorder=2)
            for x, y, b in zip(xs, ys, (4, 8, 16)):
                ax.plot(x, y, BEAM_MARKER[b], color=COLOR["BeamVNE"],
                        markerfacecolor="white" if q == 0.0 else COLOR["BeamVNE"], zorder=3)
        ax.plot(sx, sy, MARKER["SoftIso"], color=COLOR["SoftIso"], markersize=6, zorder=3)
        ax.annotate("SoftIso", (sx, sy), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT["SoftIso"])
        ax.set_xscale("log")
        ax.set_xticks([0.2, 0.3, 0.5])
        ax.xaxis.set_major_formatter(FuncFormatter(seconds))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Decision time per episode (s, log scale)")
        ax.set_title(f"{model.capitalize()} workflows")
        ax.margins(0.08)
    axes[0].set_ylabel("Completion (%)")
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], color=COLOR["BeamVNE"], ls=Q_STYLE[0.5], marker="o",
                   label=r"BeamVNE, $\lambda$ = 0.5"),
            Line2D([], [], color=COLOR["BeamVNE"], ls=Q_STYLE[0.0], marker="o",
                   markerfacecolor="white", label=r"BeamVNE, $\lambda$ = 0"),
            Line2D([], [], ls="none", marker=BEAM_MARKER[4], color=MUTED, label="B = 4"),
            Line2D([], [], ls="none", marker=BEAM_MARKER[8], color=MUTED, label="B = 8"),
            Line2D([], [], ls="none", marker=BEAM_MARKER[16], color=MUTED, label="B = 16")]
    axes[1].legend(handles=keys, loc="lower right", fontsize=7, handlelength=2.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig-frontier-paired")


# ===========================================================================
# Sweeps: completion and decision time across k or rho
# ===========================================================================
def sweep_cells(sweep, values, cell_tag, policies):
    out = {}
    for pol, beam in policies:
        for v in values:
            tag = cell_tag(v)
            if pol == "BeamVNE":
                pat = f"agg_BeamVNE_paired-undirected_{tag}_B{beam}_Q0.5.jsonl"
            else:
                pat = f"agg_{pol}_paired-undirected_{tag}_*.jsonl"
            out[(pol, beam, v)] = load_cell(f"sweeps-paired/{sweep}", pat, 20)
    return out


def sweep_figure(sweep, values, cell_tag, policies, xlabel, xticks, name, title_left):
    print(f"\n== {name}: 20 episodes per cell, undirected workflows for every policy")
    cells = sweep_cells(sweep, values, cell_tag, policies)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for pol, beam in policies:
        c = [completion(cells[(pol, beam, v)]) for v in values]
        t = [dtime(cells[(pol, beam, v)]) for v in values]
        lab = f"BeamVNE B = {beam}" if pol == "BeamVNE" else pol
        print(f"  {lab:16s} completion " + "  ".join(f"{x:6.2f}" for x in c)
              + "   time " + "  ".join(f"{x:7.3f}" for x in t))
        mk = BEAM_MARKER[beam] if pol == "BeamVNE" else MARKER[pol]
        ls = "-" if pol == "BeamVNE" and beam == 4 else ("--" if pol == "BeamVNE" else "-")
        for ax, y in ((a1, c), (a2, t)):
            ax.plot(values, y, ls, marker=mk, color=COLOR[pol], label=lab)
    a1.set_ylabel("Completion (%)")
    a1.set_ylim(0, 105)
    a1.set_title(title_left)
    a2.set_yscale("log")
    a2.yaxis.set_major_formatter(FuncFormatter(seconds))
    a2.set_ylabel("Decision time per episode (s)")
    a2.set_title("Decision time")
    for ax in (a1, a2):
        ax.set_xlabel(xlabel)
        ax.set_xticks(xticks)
        ax.margins(x=0.06)
    a2.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)
    fig.tight_layout(w_pad=1.2)
    save(fig, name)


def fig_size():
    sweep_figure("size", [4, 8, 12, 16], lambda k: f"20n_{k}t_0.9p_500b",
                 [("BeamVNE", 4), ("BeamVNE", 16), ("CloudQC", None),
                  ("GreedyDfs", None), ("Random", None)],
                 "Circuits per workflow (k)", [4, 8, 12, 16], "fig-size-paired",
                 "Completion falls with workflow size")


def fig_density():
    sweep_figure("density", [0.3, 0.5, 0.7, 0.9], lambda p: f"20n_4t_{p}p_500b",
                 [("SoftIso", None), ("BeamVNE", 4), ("BeamVNE", 16),
                  ("CloudQC", None), ("GreedyDfs", None), ("Random", None)],
                 r"Network edge probability ($\varrho$)", [0.3, 0.5, 0.7, 0.9],
                 "fig-density-paired", "Completion rises with network density")


# ===========================================================================
# Beam width and queue weight, undirected workflows
# ===========================================================================
def fig_parameters():
    print("\n== fig-parameters-paired: undirected workflows, 50 episodes per cell")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    lowest = 100.0
    for col, scen in enumerate(["LP-LR", "LP-MR"]):
        soft = paired_cell("undirected", scen, "SoftIso")
        print(f"  {scen} SoftIso            completion {completion(soft):6.2f}  wait {wait(soft):6.2f} M")
        for q in (0.0, 0.5):
            c, w = [], []
            for b in (4, 8, 16):
                r = paired_cell("undirected", scen, "BeamVNE", b, q)
                c.append(completion(r)); w.append(wait(r))
                lowest = min(lowest, c[-1])
                print(f"  {scen} BeamVNE B{b:<2d} Q{q}  completion {c[-1]:6.2f}  wait {w[-1]:6.2f} M")
            lab = rf"$\lambda$ = {q:g}"
            mfc = "white" if q == 0.0 else COLOR["BeamVNE"]
            axes[0, col].plot([4, 8, 16], c, Q_STYLE[q], marker="o", color=COLOR["BeamVNE"],
                              markerfacecolor=mfc, label=lab)
            axes[1, col].plot([4, 8, 16], w, Q_STYLE[q], marker="o", color=COLOR["BeamVNE"],
                              markerfacecolor=mfc, label=lab)
        for row, val in ((0, completion(soft)), (1, wait(soft))):
            axes[row, col].axhline(val, color=COLOR["SoftIso"], lw=1.0, ls="--")
            axes[row, col].annotate("SoftIso", (16, val), xytext=(2, 3),
                                    textcoords="offset points", fontsize=7,
                                    color=TEXT["SoftIso"], ha="right")
        axes[0, col].set_title(scen)
        axes[1, col].set_xscale("log", base=2)
        axes[1, col].set_xticks([4, 8, 16])
        axes[1, col].xaxis.set_major_formatter(FuncFormatter(seconds))
        axes[1, col].set_xlabel("Beam width (B)")
        for row in (0, 1):
            axes[row, col].margins(x=0.08, y=0.15)
    # Completion cannot pass 100, so both completion panels share one range
    # that stops just above it.
    for col in (0, 1):
        axes[0, col].set_ylim(math.floor(lowest) - 1, 100.5)
    axes[0, 0].set_ylabel("Completion (%)")
    axes[1, 0].set_ylabel(r"Waiting time ($10^6$)")
    axes[0, 1].legend(loc="lower right", fontsize=7)
    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    save(fig, "fig-parameters-paired")


# ===========================================================================
# Waiting time against the number of processors a policy uses
# ===========================================================================
def fig_wait():
    print("\n== fig-wait-paired: undirected workflows, 50 episodes per cell")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, scen in zip(axes, ["LP-LR", "LP-MR"]):
        pts = []
        for pol in ["SoftIso"] + BASELINES:
            r = paired_cell("undirected", scen, pol)
            pts.append((pol, None, None, qpus(r), wait(r), completion(r)))
        for b in (4, 8, 16):
            for q in (0.0, 0.5):
                r = paired_cell("undirected", scen, "BeamVNE", b, q)
                pts.append(("BeamVNE", b, q, qpus(r), wait(r), completion(r)))
        for pol, b, q, x, y, c in pts:
            name = pol if pol != "BeamVNE" else f"BeamVNE B{b} Q{q}"
            print(f"  {scen} {name:20s} processors used {x:5.2f}  wait {y:6.2f} M  completion {c:6.2f}")
            if pol == "BeamVNE":
                ax.plot(x, y, BEAM_MARKER[b], color=COLOR["BeamVNE"],
                        markerfacecolor="white" if q == 0.0 else COLOR["BeamVNE"])
            else:
                ax.plot(x, y, MARKER[pol], color=COLOR[pol], markersize=6)
                ax.annotate(pol, (x, y), xytext=(4, 4), textcoords="offset points",
                            fontsize=7, color=TEXT[pol])
        ax.set_title(scen)
        ax.set_xlabel("Processors used per episode")
        ax.margins(0.12)
    axes[0].set_ylabel(r"Waiting time ($10^6$)")
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], ls="none", marker="o", color=COLOR["BeamVNE"], label=r"BeamVNE, $\lambda$ = 0.5"),
            Line2D([], [], ls="none", marker="o", color=COLOR["BeamVNE"], markerfacecolor="white",
                   label=r"BeamVNE, $\lambda$ = 0"),
            Line2D([], [], ls="none", marker=BEAM_MARKER[4], color=MUTED, label="B = 4"),
            Line2D([], [], ls="none", marker=BEAM_MARKER[8], color=MUTED, label="B = 8"),
            Line2D([], [], ls="none", marker=BEAM_MARKER[16], color=MUTED, label="B = 16")]
    axes[1].legend(handles=keys, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig-wait-paired")


# ===========================================================================
# SoftIso's lead over each baseline, as published and on equal terms
# ===========================================================================
def fig_share():
    path = ROOT / "paired-analysis" / "asymmetry.csv"
    if not path.is_file():
        fail(f"not found: {path} (run analyse-paired.py with RUN = 'lp' first)")
    rows = {(r["scenario"], r["baseline"]): r for r in csv.DictReader(open(path))}
    print("\n== fig-share-paired: from paired-analysis/asymmetry.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, scen in zip(axes, ["LP-LR", "LP-MR"]):
        for y, base in enumerate(reversed(BASELINES)):
            key = (scen, base)
            if key not in rows:
                fail(f"no row for {scen} {base} in {path}")
            r = rows[key]
            pub, pl, ph = float(r["gap_as_published"]), float(r["gap_pub_low"]), float(r["gap_pub_high"])
            eq, el, eh = float(r["gap_equal_undirected"]), float(r["gap_eq_low"]), float(r["gap_eq_high"])
            share = r["share_from_asymmetry"]
            print(f"  {scen} {base:10s} as published {pub:6.2f} [{pl:.2f}, {ph:.2f}]"
                  f"  equal terms {eq:6.2f} [{el:.2f}, {eh:.2f}]  share {share or 'undefined'}")
            ax.plot([eq, pub], [y, y], color="#c3c2b7", lw=2.0, zorder=1)
            ax.errorbar(pub, y, xerr=[[pub - pl], [ph - pub]], fmt="o", color=COLOR[base],
                        markerfacecolor="white", markersize=6, capsize=2, zorder=3)
            ax.errorbar(eq, y, xerr=[[eq - el], [eh - eq]], fmt="o", color=COLOR[base],
                        markersize=6, capsize=2, zorder=3)
            label = f"{100 * float(share):.0f}%" if share else "no gap"
            ax.annotate(label, (max(ph, eh), y), xytext=(6, -3), textcoords="offset points",
                        fontsize=7, color=TEXT[base])
        ax.set_title(scen)
        ax.set_xlabel("SoftIso's lead in completion (points)")
        ax.set_xlim(left=-3)
        ax.margins(x=0.15)
    axes[0].set_yticks(range(len(BASELINES)))
    axes[0].set_yticklabels(list(reversed(BASELINES)))
    axes[0].set_ylim(-0.6, len(BASELINES) - 0.4)
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], ls="none", marker="o", color=MUTED, markerfacecolor="white",
                   label="As published"),
            Line2D([], [], ls="none", marker="o", color=MUTED, label="Equal terms")]
    axes[1].legend(handles=keys, loc="lower right", fontsize=7)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig-share-paired")


if __name__ == "__main__":
    for d in ("paired/undirected", "paired/directed", "sweeps-paired/size", "sweeps-paired/density"):
        if not (ROOT / d).is_dir():
            fail(f"folder not found: {ROOT / d}")
    fig_frontier()
    fig_size()
    fig_density()
    fig_parameters()
    fig_wait()
    fig_share()
