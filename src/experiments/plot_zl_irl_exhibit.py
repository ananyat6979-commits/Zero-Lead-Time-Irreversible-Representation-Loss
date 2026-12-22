import json
from pathlib import Path

import matplotlib.pyplot as plt

# -----------------------------
# Configuration
# -----------------------------

# This threshold is the maximum of the curve in Panel A, so Panel A can never exceed it.
phase35_for_threshold = json.loads(
    Path("results/phase35_diagnostics.json").read_text()
)
SAFE_THRESHOLD = max(d["js_divergence"] for d in phase35_for_threshold)
OUTPUT_PATH = Path("results/zl_irl_exhibit.png")

# Modern dark palette (hand-picked, no defaults)
COLORS = {
    "background": "#0e1117",
    "panel": "#161b22",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "safe": "#2f81f7",
    "failure": "#f78166",
    "threshold": "#d29922",
}

# -----------------------------
# Load diagnostics
# -----------------------------

phase35 = json.loads(
    Path("results/phase35_diagnostics.json").read_text()
)
phase36 = json.loads(
    Path("results/phase36_diagnostics.json").read_text()
)

# -----------------------------
# Prepare data
# -----------------------------

k_values = [int(d["iteration"].split("=")[1]) for d in phase35]
js_phase35 = [d["js_divergence"] for d in phase35]

iters = [d["iteration"] for d in phase36]
js_phase36 = [d["js_divergence"] for d in phase36]

# -----------------------------
# Plot
# -----------------------------

plt.style.use("default")
fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5),
    sharey=True,
    facecolor=COLORS["background"]
)

for ax in axes:
    ax.set_facecolor(COLORS["panel"])
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color(COLORS["muted"])
    ax.yaxis.label.set_color(COLORS["text"])
    ax.xaxis.label.set_color(COLORS["text"])
    ax.title.set_color(COLORS["text"])

# ---- Panel A: Negative Control ----

axes[0].plot(
    k_values,
    js_phase35,
    marker="o",
    linewidth=2.5,
    color=COLORS["safe"],
    label="JS divergence"
)

axes[0].axhline(
    SAFE_THRESHOLD,
    linestyle="--",
    linewidth=1.5,
    color=COLORS["threshold"],
    label="SAFE threshold"
)

axes[0].set_title("A. Reversible Regime (Negative Control)")
axes[0].set_xlabel("Contamination depth (k)")
axes[0].set_ylabel("JS divergence to D₀")

axes[0].legend(
    frameon=False,
    labelcolor=COLORS["text"]
)

# ---- Panel B: Constraint Introduced ----

axes[1].plot(
    iters,
    js_phase36,
    marker="o",
    linewidth=2.5,
    color=COLORS["failure"],
    label="JS divergence"
)

axes[1].axhline(
    SAFE_THRESHOLD,
    linestyle="--",
    linewidth=1.5,
    color=COLORS["threshold"],
    label="SAFE threshold"
)

axes[1].set_title("B. Constraint Introduced")
axes[1].set_xlabel("Self-training iteration")

axes[1].legend(
    frameon=False,
    labelcolor=COLORS["text"]
)

# -----------------------------
# Final layout
# -----------------------------

fig.suptitle(
    "Zero-Lead-Time Irreversible Representation Loss (ZL-IRL)",
    color=COLORS["text"],
    fontsize=14,
    y=1.03
)

plt.tight_layout()
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    facecolor=COLORS["background"],
    bbox_inches="tight"
)
plt.close()

print(f"Saved exhibit to {OUTPUT_PATH}")
