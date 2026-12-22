import json
from pathlib import Path

import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1b1f24", "#5b6470", "#e4e7eb"
CURVES = {"unconstrained": ("No cutoff", "#2b6cb0"), "constrained": ("With cutoff", "#c2410c")}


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
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.text(0.02, 0.965, "At equal mixing, the cutoff has added no drift by iteration 10", fontsize=13.5, weight="bold", va="top")
    fig.text(0.02, 0.905, f"alpha = {result['alpha']}, mean of {result['seeds']} seeds. The bands are 95% intervals.", color=MUTED, fontsize=9.5, va="top")
    fig.subplots_adjust(left=0.085, right=0.86, top=0.83, bottom=0.11)
    fig.savefig("figures/matched_comparison.png", dpi=200)


if __name__ == "__main__":
    main()
