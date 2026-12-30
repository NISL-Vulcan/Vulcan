from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures" / "llm_reproducibility.pdf"

TEMPERATURES = np.array([0.0, 0.5, 1.0])
ZERO_SHOT = {
    "qwen": np.array([0.004, 0.059, 0.105]),
    "codestral": np.array([0.004, 0.110, 0.283]),
    # DeepSeek returns constant NO under the short zero-shot prompt (F1 = 0).
    "deepseek": np.array([0.0, 0.0, 0.0]),
}
CHAIN_OF_THOUGHT = {
    # T = 0 CoT flip rates are real (measured, non-degenerate) and sit inside the
    # reproducible band, like the zero-shot T = 0 point: reproducibility is a
    # temperature effect, not a prompt effect. Plotting them makes the CoT curve
    # start at T = 0 instead of appearing from T = 0.5.
    "qwen": np.array([0.0295, 0.49, 0.49]),
    "codestral": np.array([0.0549, 0.59, 0.65]),
    "deepseek": np.array([0.0169, 0.66, 0.66]),
}

QWEN_DEVIGN_ZERO_SHOT = np.array([0.02, 0.09, 0.16])

AGENT_LABELS = ["base LLM", "ReAct\n(JitVul)", "5-agent\n(SecVulEval)"]
AGENT_BIG_VUL = np.array([0.004, 0.29, 0.28])
AGENT_DEVIGN = np.array([0.02, 0.20, 0.29])

COLORS = {
    "qwen": "#51407f",
    "codestral": "#9b63b5",
    "deepseek": "#c78bc8",
}
MARKERS = {"qwen": "o", "codestral": "s", "deepseek": "D"}


def add_threshold(ax):
    ax.axhspan(0.0, 0.1, color="#eee7f2", zorder=0)
    ax.axhline(0.1, color="#5c5361", linewidth=0.8, linestyle=":", zorder=1)


def style_axis(ax, upper=0.72):
    ax.set_ylim(0.0, upper)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.grid(axis="y", color="#d8d4da", linewidth=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7.2, width=0.7, length=2.5)


def plot_temperature(ax):
    add_threshold(ax)
    for model, values in ZERO_SHOT.items():
        ax.plot(
            TEMPERATURES,
            values,
            color=COLORS[model],
            marker=MARKERS[model],
            markersize=3.2,
            linewidth=1.4,
            zorder=3,
        )
    for model, values in CHAIN_OF_THOUGHT.items():
        ax.plot(
            TEMPERATURES,
            values,
            color=COLORS[model],
            marker=MARKERS[model],
            markerfacecolor="white",
            markeredgewidth=0.9,
            markersize=3.6,
            linewidth=1.3,
            linestyle="--",
            zorder=3,
        )
    ax.plot(
        TEMPERATURES,
        QWEN_DEVIGN_ZERO_SHOT,
        color=COLORS["qwen"],
        marker="o",
        markersize=3.0,
        linewidth=1.3,
        linestyle=":",
        zorder=3,
    )

    model_handles = [
        Line2D([0], [0], color=COLORS[name], marker=MARKERS[name], linewidth=1.4,
               markersize=3.2, label=name)
        for name in ("qwen", "codestral", "deepseek")
    ]
    style_handles = [
        Line2D([0], [0], color="#554f58", linewidth=1.4, label="zero-shot"),
        Line2D([0], [0], color="#554f58", linewidth=1.3, linestyle="--",
               marker="o", markerfacecolor="white", markersize=3.2, label="CoT"),
        Line2D([0], [0], color=COLORS["qwen"], linewidth=1.3, linestyle=":",
               marker="o", markersize=3.0, label="zero-shot, Devign"),
    ]
    first_legend = ax.legend(
        handles=model_handles,
        loc="upper left",
        frameon=False,
        fontsize=6.3,
        ncol=3,
        columnspacing=0.8,
        handletextpad=0.35,
        borderaxespad=0.15,
    )
    ax.add_artist(first_legend)
    ax.legend(
        handles=style_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.91),
        frameon=False,
        fontsize=6.2,
        ncol=3,
        columnspacing=0.8,
        handlelength=2.2,
        borderaxespad=0.15,
    )
    ax.text(
        0.99, 0.33,
        "deepseek zero-shot: constant NO, F1 = 0",
        fontsize=5.8,
        color="#6e526f",
        ha="right",
        va="center",
    )
    ax.set_title("(a) Temperature study (Big-Vul $n=237$; Devign $n=300$)", fontsize=8.2, pad=5)
    ax.set_xlabel("decoding temperature $T$", fontsize=7.5, labelpad=2)
    ax.set_ylabel("prediction instability rate", fontsize=7.5)
    ax.set_xticks(TEMPERATURES)
    style_axis(ax, upper=0.94)


def plot_agents(ax):
    add_threshold(ax)
    positions = np.arange(len(AGENT_LABELS))
    width = 0.34
    bars_big = ax.bar(
        positions - width / 2,
        AGENT_BIG_VUL,
        width,
        color="#51407f",
        label="Big-Vul",
        zorder=3,
    )
    bars_devign = ax.bar(
        positions + width / 2,
        AGENT_DEVIGN,
        width,
        color="#a66cbb",
        hatch="///",
        edgecolor="white",
        linewidth=0.35,
        label="Devign",
        zorder=3,
    )
    for bars in (bars_big, bars_devign):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.016,
                f"{value:.3f}" if value < 0.01 else f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color="#4f4852",
            )
    ax.legend(loc="upper left", frameon=False, fontsize=6.5, ncol=2,
              columnspacing=0.9, handletextpad=0.4, borderaxespad=0.2)
    ax.set_title("(b) Agent workflows (Big-Vul $n=237$; Devign $n=300$)", fontsize=8.2, pad=5)
    ax.set_ylabel("prediction instability rate", fontsize=7.5)
    ax.set_xticks(positions, AGENT_LABELS, fontsize=6.8)
    style_axis(ax)


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 1, figsize=(3.25, 3.2), constrained_layout=False)
    plot_temperature(axes[0])
    plot_agents(axes[1])
    fig.subplots_adjust(left=0.16, right=0.985, top=0.96, bottom=0.12, hspace=0.55)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
