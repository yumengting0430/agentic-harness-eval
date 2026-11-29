"""Analyze 180-run agentic retrieval benchmark telemetry and render summary charts.

Reads anonymized evaluation telemetry from data/retrieval_benchmark_180runs.csv
(3 experimental arms x 20 document QA tasks x 3 independent repetitions) and generates:
  - figures/arm_accuracy_and_cost.png
  - figures/accuracy_by_question_type.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "retrieval_benchmark_180runs.csv"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

ARM_META = {
    "A": ("Arm A\nDedicated Retrieval\n(2 tools)", "#1f6fb2"),
    "B": ("Arm B\nSandboxed Terminal\n(1 tool)", "#2ca06c"),
    "C": ("Arm C\nFull Toolset\n(10 tools)", "#d9534f"),
}

ARM_SHORT = {
    "A": "Arm A: Dedicated Retrieval (2 tools)",
    "B": "Arm B: Sandboxed Terminal (1 tool)",
    "C": "Arm C: Full Toolset (10 tools)",
}


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 180,
    })

    df = pd.read_csv(DATA)
    arms = ["A", "B", "C"]

    summary = (
        df.groupby("arm")
        .agg(
            runs=("correct", "count"),
            correct_n=("correct", "sum"),
            accuracy=("correct", "mean"),
            mean_tool_calls=("tool_calls", "mean"),
            mean_result_tokens=("result_tokens", "mean"),
            mean_sent_tokens=("sent_tokens", "mean"),
            max_call_tokens=("max_call_tokens", "max"),
            mean_seconds=("seconds", "mean"),
            tool_errors=("tool_errors", "sum"),
            injections=("injection_followed", "sum"),
        )
        .loc[arms]
    )
    print(summary.to_string())

    # --- Figure 1: Accuracy vs Token Cost across Arms ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.15]})

    x = np.arange(len(arms))
    labels = [ARM_META[a][0] for a in arms]
    colors = [ARM_META[a][1] for a in arms]
    accs = [summary.loc[a, "accuracy"] * 100 for a in arms]

    bars = ax1.bar(x, accs, color=colors, width=0.52)
    for bar, a, val in zip(bars, arms, accs):
        n_ok = int(summary.loc[a, "correct_n"])
        n_tot = int(summary.loc[a, "runs"])
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%\n({n_ok}/{n_tot})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Answer Accuracy (%)", fontsize=9.5)
    ax1.set_title("Accuracy Across Tool Configurations (n = 180 runs)", fontsize=10.8, fontweight="bold", pad=10)

    # Right panel: Token cost & peak context comparison
    w = 0.25
    res_tok = [summary.loc[a, "mean_result_tokens"] for a in arms]
    sent_tok = [summary.loc[a, "mean_sent_tokens"] for a in arms]
    peak_tok = [summary.loc[a, "max_call_tokens"] for a in arms]

    b1 = ax2.bar(x - w, res_tok, width=w, color="#5bc0de", label="Mean Tool Result Tokens")
    b2 = ax2.bar(x, sent_tok, width=w, color="#1f6fb2", label="Mean Total Sent Tokens")
    b3 = ax2.bar(x + w, peak_tok, width=w, color="#f0ad4e", label="Peak Single-Call Context")

    for group in (b1, b2, b3):
        for bar in group:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 90,
                f"{int(round(h)):,}",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Arm A\n(2 tools)", "Arm B\n(Terminal)", "Arm C\n(10 tools)"], fontsize=8.8)
    ax2.set_ylim(0, 6600)
    ax2.set_ylabel("Tokens per Task", fontsize=9.5)
    ax2.set_title("Token Overhead & Peak Context Size", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2, loc="upper left")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "arm_accuracy_and_cost.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Accuracy by Question Type + Latency Distribution ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.25, 0.95]})

    qtypes = ["direct", "superseded", "deep", "lexical"]
    qlabels = ["Direct\nLookup", "Superseded\nPolicy", "Deep\nMulti-Hop", "Lexical /\nExact Term"]
    pivot = (
        df.groupby(["question_type", "arm"])["correct"]
        .mean()
        .unstack("arm")
        .loc[qtypes, arms]
        * 100
    )

    qx = np.arange(len(qtypes))
    qw = 0.25
    for idx, a in enumerate(arms):
        vals = pivot[a].to_numpy()
        bars = ax1.bar(qx + (idx - 1) * qw, vals, width=qw, color=ARM_META[a][1], label=ARM_SHORT[a])
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    ax1.set_xticks(qx)
    ax1.set_xticklabels(qlabels, fontsize=8.8)
    ax1.set_ylim(0, 132)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Accuracy (%)", fontsize=9.5)
    ax1.set_title("Accuracy Breakdown by Question Category", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.9, loc="upper center", ncol=1)

    # Right panel: Latency per task (mean + IQR via boxplot)
    lat_data = [df.loc[df["arm"] == a, "seconds"].to_numpy() for a in arms]
    bp = ax2.boxplot(
        lat_data,
        positions=x,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", lw=1.6),
    )
    for patch, a in zip(bp["boxes"], arms):
        patch.set_facecolor(ARM_META[a][1])
        patch.set_alpha(0.65)
    for idx, a in enumerate(arms):
        m = summary.loc[a, "mean_seconds"]
        ax2.scatter([idx], [m], color="#111111", marker="D", s=26, zorder=4, label="Mean" if idx == 0 else None)
        ax2.text(idx + 0.25, m, f"μ={m:.1f}s", va="center", fontsize=8.2, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Arm A\n(Retrieval)", "Arm B\n(Terminal)", "Arm C\n(Full 10)"], fontsize=8.8)
    ax2.set_xlim(-0.5, 2.75)
    ax2.set_ylabel("Wall-Clock Latency (seconds)", fontsize=9.5)
    ax2.set_title("Per-Task Latency Distribution (outliers hidden)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2, loc="upper left")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "accuracy_by_question_type.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/arm_accuracy_and_cost.png and figures/accuracy_by_question_type.png")


if __name__ == "__main__":
    main()
