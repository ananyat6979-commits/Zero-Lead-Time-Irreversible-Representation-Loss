import json
from pathlib import Path

import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1b1f24", "#5b6470", "#e4e7eb"
CURVES = {"unconstrained": ("No cutoff", "#2b6cb0"), "constrained": ("With cutoff", "#c2410c")}


def draw_recovery(result):
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    styles = {"cutoff_removed": ("Cutoff removed", "#2b6cb0"), "cutoff_kept": ("Cutoff kept", "#c2410c")}
    for name, (label, color) in styles.items():
        rows = result["recovery"][name]
        gaps = [row["js_gap"]["mean"] for row in rows]
        ax.plot(range(len(rows)), gaps, color=color, lw=2.2, marker="o", ms=6)
        ax.text(1.08, gaps[1] + 0.0002, label, color=color, va="bottom", weight="bold")
    ax.set(xlim=(-0.15, len(rows) - 0.85), ylim=(0, 0.0115), xlabel="Copies of the original text added", ylabel="Gap to a clean model (JS, bits)")
    ax.set_xticks(range(len(rows)), [row["clean_copies"] for row in rows])
    style_axes(ax)
    fig.text(0.02, 0.965, "Enough clean text repairs the model, even with the cutoff in place", fontsize=13.5, weight="bold", va="top")
    fig.text(0.02, 0.9, f"alpha = {result['alpha']}, mean of {result['seeds']} seeds. The control saw as many words and was never contaminated.", color=MUTED, fontsize=9.5, va="top")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.12)
    fig.savefig("figures/recovery.png", dpi=200)


def style_axes(ax):
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def main():
    result = json.loads(Path("results/matched_comparison.json").read_text(encoding="utf-8"))[0]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED})
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    end = len(result["curves"]["constrained"]["js_divergence"]) - 1

    for name, (label, color) in CURVES.items():
        points = result["curves"][name]["js_divergence"]
        ax.fill_between(range(end + 1), [p["ci95"][0] for p in points], [p["ci95"][1] for p in points], color=color, alpha=0.2, lw=0)
        ax.plot([p["mean"] for p in points], color=color, lw=2.2)
        ax.text(end + 0.15, points[-1]["mean"], label, color=color, va="center", weight="bold")

    levels = {"Rare words dropped,\nno self-training": result["cutoff_only"]["js_divergence"],
              "One sample of the\nclean model": result["points"]["clean_unconstrained"]["js_divergence"]["mean"]}
    for (label, level), (x, side) in zip(levels.items(), ((0.1, "left"), (9.9, "right"))):
        ax.axhline(level, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
        ax.text(x, level - 0.0008, label, color=MUTED, fontsize=8.5, va="top", ha=side)

    ax.set(xlim=(0, end), ylim=(0, 0.056), xlabel="Self-training iteration", ylabel="JS divergence from the original text (bits)")
    ax.set_xticks(range(0, end + 1, 2))
    style_axes(ax)
    fig.text(0.02, 0.965, "At equal mixing, the cutoff has added no drift by iteration 10", fontsize=13.5, weight="bold", va="top")
    fig.text(0.02, 0.905, f"alpha = {result['alpha']}, mean of {result['seeds']} seeds. The bands are 95% intervals.", color=MUTED, fontsize=9.5, va="top")
    fig.subplots_adjust(left=0.085, right=0.86, top=0.83, bottom=0.11)
    fig.savefig("figures/matched_comparison.png", dpi=200)
    draw_recovery(result)


if __name__ == "__main__":
    main()
