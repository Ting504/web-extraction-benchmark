from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties


EXPERIMENTS_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = EXPERIMENTS_ROOT / "runs"
RESULTS_PATH = RESULTS_ROOT / "experiment_results.json"
OUTPUT_PATH = RESULTS_ROOT / "real_100_results_bar_chart.png"

METHOD_ORDER = ["direct_outline", "keyword_chunk", "recursive_dom"]
DISPLAY_NAMES = {
    "direct_outline": "Direct Outline",
    "keyword_chunk": "Keyword Chunk",
    "recursive_dom": "Paper Method",
}

TITLE_FONT = None
BODY_FONT = None


def pick_chinese_font() -> str | None:
    candidates = [
        "Songti SC",
        "Hiragino Sans GB",
        "PingFang SC",
        "Arial Unicode MS",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def pick_body_font() -> str | None:
    candidates = [
        "Avenir Next",
        "Helvetica Neue",
        "Arial Unicode MS",
        "Hiragino Sans GB",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def configure_style() -> None:
    global TITLE_FONT, BODY_FONT

    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.dpi"] = 240
    plt.rcParams["axes.facecolor"] = "#FCFBF7"
    plt.rcParams["figure.facecolor"] = "#F5F1E8"
    plt.rcParams["grid.color"] = "#D7DFE6"
    plt.rcParams["grid.alpha"] = 0.7
    plt.rcParams["axes.edgecolor"] = "#B6C2CC"
    plt.rcParams["axes.labelcolor"] = "#22313F"
    plt.rcParams["text.color"] = "#1F2A33"
    plt.rcParams["xtick.color"] = "#34495A"
    plt.rcParams["ytick.color"] = "#34495A"
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.unicode_minus"] = False

    chinese_font = pick_chinese_font()
    body_font = pick_body_font()
    font_stack = [font for font in [body_font, chinese_font, "DejaVu Sans"] if font]
    if font_stack:
        plt.rcParams["font.sans-serif"] = font_stack

    TITLE_FONT = FontProperties(family=chinese_font) if chinese_font else None
    BODY_FONT = FontProperties(family=body_font) if body_font else None


def add_bar_labels(ax: plt.Axes, bars, dy: float) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + dy,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=12,
            color="#22313F",
            fontweight="semibold",
        )


def load_summary() -> list[dict]:
    payload = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    summary = payload["summary"]
    summary_map = {row["method"]: row for row in summary}
    return [summary_map[method_name] for method_name in METHOD_ORDER]


def build_chart() -> Path:
    configure_style()
    summary_rows = load_summary()

    avg_f1 = [row["avg_f1"] for row in summary_rows]
    avg_em = [row["avg_exact_match"] for row in summary_rows]
    x = np.arange(len(summary_rows))
    width = 0.34
    method_labels = [DISPLAY_NAMES[row["method"]] for row in summary_rows]

    fig = plt.figure(figsize=(12.2, 8.2))
    ax_metrics = fig.add_subplot(111)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.79, bottom=0.15)

    bars_f1 = ax_metrics.bar(
        x - width / 2,
        avg_f1,
        width,
        label="Average F1",
        color="#3E6D8C",
        edgecolor="#F7F4ED",
        linewidth=2.6,
        zorder=3,
    )
    bars_em = ax_metrics.bar(
        x + width / 2,
        avg_em,
        width,
        label="Average Exact Match",
        color="#D88C4A",
        edgecolor="#F7F4ED",
        linewidth=2.6,
        zorder=3,
    )

    best_index = max(range(len(summary_rows)), key=lambda idx: avg_f1[idx] + avg_em[idx])
    ax_metrics.axvspan(best_index - 0.47, best_index + 0.47, color="#EAF1F5", alpha=0.65, zorder=0)
    ax_metrics.text(
        best_index,
        max(max(avg_f1), max(avg_em)) + 0.0150,
        "Best overall",
        ha="center",
        va="top",
        fontsize=12,
        color="#4D6A7F",
        fontweight="bold",
    )

    ax_metrics.set_ylabel("Score", fontsize=16, fontproperties=BODY_FONT)
    ax_metrics.set_xticks(x)
    ax_metrics.set_xticklabels(method_labels, rotation=0, fontweight="semibold", fontsize=17)
    ymin = max(0.0, min(min(avg_f1), min(avg_em)) - 0.05)
    ymax = min(1.0, max(max(avg_f1), max(avg_em)) + 0.03)
    ax_metrics.set_ylim(ymin, ymax)
    ax_metrics.tick_params(axis="y", labelsize=15)
    ax_metrics.tick_params(axis="x", length=0, pad=14)
    ax_metrics.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        facecolor="#FAF7F0",
        edgecolor="#E2D8C9",
        fontsize=13,
    )

    add_bar_labels(ax_metrics, bars_f1, 0.004)
    add_bar_labels(ax_metrics, bars_em, 0.004)
    ax_metrics.grid(axis="y", linestyle=(0, (3, 4)), linewidth=0.9)
    ax_metrics.grid(axis="x", visible=False)
    ax_metrics.spines["left"].set_linewidth(1.2)
    ax_metrics.spines["bottom"].set_linewidth(1.2)


    fig.savefig(OUTPUT_PATH, bbox_inches="tight")
    plt.close(fig)
    return OUTPUT_PATH


def main() -> None:
    if not RESULTS_PATH.exists():
        raise SystemExit(f"missing results file: {RESULTS_PATH}")
    output_path = build_chart()
    print(output_path)


if __name__ == "__main__":
    main()
