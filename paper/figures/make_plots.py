"""Make the data figures for the paper.

Outputs (next to this script):
  results_bar.pdf      capped time and detection rate for every method (fig:results)
  learning_curves.pdf  training-rollout capped time vs update, B4 and G1 (fig:curves)

Numbers for results_bar come verbatim from paper/FACTS.md (EXP-001, EXP-002;
validation split, sampled actions, seeds 0-3, mean +- SD over seeds).
Learning curves are read from runs/exp002/{b4,g1}/seed{0..3}/log.jsonl.

Run:  .venv\\Scripts\\python.exe paper\\figures\\make_plots.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # repository root
RUNS = ROOT / "runs" / "exp002"

# Okabe-Ito colours, chosen so the three groups also differ in grey value.
C_SCRIPTED = "#DDDDDD"  # light grey (grey value ~0.87)
C_LEARNED = "#0072B2"   # blue        (grey value ~0.38)
C_G1 = "#E69F00"        # orange      (grey value ~0.65) + hatching

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.6,
})

# ---------------------------------------------------------------------------
# Figure: results_bar.pdf (values copied from paper/FACTS.md)
# (label, group, capped time mean, SD or None, detection mean, SD or None)
METHODS = [
    ("B1 Sweep", "scripted", 27.59, None, 0.811, None),
    ("B2 Greedy", "scripted", 21.72, None, 0.780, None),
    ("B2r Radio-greedy", "scripted", 21.81, None, 0.772, None),
    ("B3 CEM-t. transit", "scripted", 14.07, None, 0.953, None),
    ("B3 CEM-t. lookahead", "scripted", 14.01, None, 0.949, None),
    ("B3 CEM-t. miss-lik.", "scripted", 14.93, None, 0.950, None),
    ("B4 MAPPO", "learned", 22.37, 1.31, 0.749, 0.025),
    ("B5 IPPO", "learned", 22.55, 0.42, 0.734, 0.015),
    ("B6 Entropy shaping", "learned", 23.10, 0.78, 0.735, 0.013),
    ("B7 COMA baseline", "learned", 22.20, 0.84, 0.748, 0.023),
    ("G1 Exp.-detection", "g1", 13.05, 0.11, 0.957, 0.003),
    ("G2 Per-drone .5", "g2", 12.96, 0.18, 0.958, 0.005),
    ("G2 Per-drone 1.0", "g2", 13.37, 0.28, 0.954, 0.003),
    ("G1-T Time-aligned", "g1", 12.56, 0.23, 0.954, 0.003),
]


def _style(group):
    if group == "scripted":
        return dict(color=C_SCRIPTED, edgecolor="black", hatch=None)
    if group == "learned":
        return dict(color=C_LEARNED, edgecolor="black", hatch=None)
    if group == "g2":
        return dict(color="#F5D58A", edgecolor="black", hatch="....")
    return dict(color=C_G1, edgecolor="black", hatch="////")


def results_bar(out: Path) -> None:
    n = len(METHODS)
    y = np.arange(n)[::-1]  # first method on top
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 3.0), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    panels = [
        (axes[0], 2, 3, "Capped time (s)\nlower is better", (0, 35), "{:.2f}"),
        (axes[1], 4, 5, "Detection rate\nhigher is better", (0, 1.3), "{:.3f}"),
    ]
    for ax, im, isd, xlabel, xlim, fmt in panels:
        for yi, m in zip(y, METHODS):
            st = _style(m[1])
            ax.barh(yi, m[im], height=0.68, color=st["color"],
                    edgecolor=st["edgecolor"], linewidth=0.5,
                    hatch=st["hatch"], zorder=2)
            if m[isd] is not None:
                ax.errorbar(m[im], yi, xerr=m[isd], fmt="none",
                            ecolor="black", elinewidth=0.7, capsize=1.6,
                            capthick=0.7, zorder=3)
            x_text = m[im] + (m[isd] or 0) + xlim[1] * 0.015
            ax.text(x_text, yi, fmt.format(m[im]), va="center", ha="left",
                    fontsize=7)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="0.85", linewidth=0.4, zorder=0)
        # separator between scripted and learned methods
        ax.axhline(y[5] - 0.5, color="0.4", linewidth=0.5, linestyle=(0, (2, 2)))
    axes[1].set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[1].set_xticklabels(["0", ".25", ".5", ".75", "1"])
    axes[0].set_xticks([0, 10, 20, 30])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([m[0] for m in METHODS])
    for lbl, m in zip(axes[0].get_yticklabels(), METHODS):
        if m[1] in ("g1", "g2"):
            lbl.set_fontweight("bold")
    # legend for groups
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=C_SCRIPTED, edgecolor="black", linewidth=0.5,
              label="scripted"),
        Patch(facecolor=C_LEARNED, edgecolor="black", linewidth=0.5,
              label="learned baseline"),
        Patch(facecolor=C_G1, edgecolor="black", linewidth=0.5, hatch="////",
              label="G1 (ours)"),
        Patch(facecolor="#F5D58A", edgecolor="black", linewidth=0.5, hatch="....",
              label="G2 (ours)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.62, 1.02), handlelength=1.0,
               columnspacing=0.5, handletextpad=0.4)
    fig.subplots_adjust(left=0.35, right=0.97, top=0.88, bottom=0.17)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: learning_curves.pdf
WINDOW = 10  # moving-average window, in updates


def _load(method: str, seed: int):
    upd, t = [], []
    with open(RUNS / method / f"seed{seed}" / "log.jsonl", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "update" in rec and "time_s" in rec:
                upd.append(int(rec["update"]))
                t.append(float(rec["time_s"]))
    order = np.argsort(upd)
    return np.asarray(upd)[order], np.asarray(t)[order]


def _moving_average(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing moving average; the first w-1 points use the available history."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x, dtype=float)
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def curve_stats(method: str):
    """Mean and min-max over seeds 0-3 of the 10-update moving average,
    on the updates that every seed has."""
    series = []
    for s in range(4):
        u, t = _load(method, s)
        series.append((u, _moving_average(t, WINDOW)))
    n = min(len(u) for u, _ in series)
    u0 = series[0][0][:n]
    for u, _ in series:
        assert np.array_equal(u[:n], u0), "update indices differ across seeds"
    m = np.stack([ma[:n] for _, ma in series])
    lengths = [len(u) for u, _ in series]
    return u0, m.mean(0), m.min(0), m.max(0), lengths


def learning_curves(out: Path) -> dict:
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    info = {}
    specs = [
        ("b4", "B4 MAPPO", C_LEARNED, "-"),
        ("g1", "G1 (ours)", C_G1, "--"),
    ]
    for key, label, colour, ls in specs:
        u, mean, lo, hi, lengths = curve_stats(key)
        info[key] = dict(updates=lengths, final_mean=float(mean[-1]))
        ax.fill_between(u, lo, hi, color=colour, alpha=0.28, linewidth=0)
        ax.plot(u, mean, color=colour, linestyle=ls, linewidth=1.3,
                label=f"{label} (mean, min–max of 4 seeds)")
    ax.set_xlabel("PPO update")
    ax.set_ylabel("Capped time (s)")
    ax.set_ylim(10, 50)
    ax.set_xlim(left=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="0.88", linewidth=0.4)
    ax.legend(frameon=False, loc="upper right", handlelength=2.2)
    ax.text(0.99, 0.62, "training rollouts, not evaluation\n"
            f"{WINDOW}-update moving average",
            transform=ax.transAxes, ha="right", va="top", fontsize=7,
            color="0.25", style="italic")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.18)
    fig.savefig(out)
    plt.close(fig)
    return info


if __name__ == "__main__":
    results_bar(HERE / "results_bar.pdf")
    info = learning_curves(HERE / "learning_curves.pdf")
    for k, v in info.items():
        print(k, "updates per seed:", v["updates"],
              "final 10-update MA (seed mean): %.2f s" % v["final_mean"])
    print("wrote results_bar.pdf, learning_curves.pdf")
