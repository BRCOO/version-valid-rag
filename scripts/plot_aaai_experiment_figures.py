from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = ROOT / "runs" / "version_rag"
TASK_PATH = ROOT / "data" / "version_rag" / "tasks.stage2-150.jsonl"
FIG_DIR = ROOT / "paper" / "aaai2026" / "figures"
DATA_DIR = FIG_DIR / "source_data"

DIRECT = "direct-llm"
PLAIN = "plain-rag-no-warning-llm"
LATEST = "latest-doc-only-rag-llm"
DOCPROMPT = "docprompting-style-rag-llm"
ORACLE = "oracle-current-doc-rag-llm"
FILTERED = "version-filtered-rag-llm"
SELF_DEBUG = "version-filtered-rag-self-debug-repair-llm"
FINAL = "version-filtered-rag-classified-repair-select-llm"

STRATEGY_LABELS = {
    DIRECT: "Direct",
    PLAIN: "Plain RAG",
    LATEST: "Latest-doc",
    DOCPROMPT: "DocPrompting",
    ORACLE: "Oracle-doc",
    FILTERED: "Filtered",
    SELF_DEBUG: "Self-debug",
    FINAL: "Final select",
}

STRATEGY_ORDER = [
    DIRECT,
    PLAIN,
    LATEST,
    DOCPROMPT,
    ORACLE,
    FILTERED,
    SELF_DEBUG,
    FINAL,
]

CORE_ORDER = [DIRECT, PLAIN, FILTERED, SELF_DEBUG, FINAL]
DOC_ORDER = [DOCPROMPT, LATEST, ORACLE, FINAL]

PALETTE = {
    FINAL: "#1F7A6D",
    SELF_DEBUG: "#6FA89D",
    FILTERED: "#9CBFB4",
    ORACLE: "#8AA99E",
    LATEST: "#C8D9D2",
    DOCPROMPT: "#D8E5DE",
    PLAIN: "#B8BFB9",
    DIRECT: "#555F5A",
    "stale": "#365F59",
    "warn": "#B2CEC3",
    "grid": "#E1E9E5",
    "fail": "#8B938E",
    "pale": "#F0F6F3",
}

SINGLE_COL = (3.35, 3.25)
SINGLE_COL_TALL = (3.35, 3.55)
TEAL_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "nature_teal", ["#F7FBF9", "#E5F0EB", "#BFD9D0", "#7FB5A8", "#2B7A6E"]
)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    rows = load_rows()
    tasks = load_tasks()
    summaries = summarize_strategies(rows)
    selection = summarize_selection(rows)
    migration = summarize_migration(rows, tasks)
    failures = summarize_failures(rows, tasks)
    case_rows = summarize_case(rows, "qwen/qwen-2.5-7b-instruct", "fastapi-new-lifespan")

    write_source_csv("intro_challenge_evidence.csv", intro_evidence_rows_for_csv(summaries))
    write_source_csv("intro_challenge_repair.csv", intro_repair_rows_for_csv(summaries))
    write_source_csv("rq1_main_results.csv", strategy_rows_for_csv(summaries))
    write_source_csv("rq2_selection_behavior.csv", selection_rows_for_csv(selection, summaries))
    write_source_csv("rq3_doc_grounding.csv", doc_rows_for_csv(summaries, case_rows))
    write_source_csv("rq4_cost.csv", cost_rows_for_csv(summaries))
    write_source_csv("rq5_breakdown.csv", breakdown_rows_for_csv(migration, failures))

    plot_intro_evidence_challenge(summaries)
    plot_intro_repair_challenge(summaries)
    plot_rq1(summaries)
    plot_rq2(summaries, selection)
    plot_rq3(summaries, case_rows)
    plot_rq4(summaries)
    plot_rq5(migration, failures)
    write_qa_notes()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_rows() -> list[dict[str, Any]]:
    paths = sorted(TRACE_DIR.glob("llm_generation_045_*stage2_150_panel.jsonl"))
    paths.extend(sorted(TRACE_DIR.glob("llm_generation_050_*stage2_extra_baselines.jsonl")))
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                response = item.get("response") or {}
                item["model"] = response.get("model") or model_from_path(path)
                rows.append(item)
    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        deduped[(str(row["model"]), str(row["strategy"]), str(row["task_id"]))] = row
    return list(deduped.values())


def load_tasks() -> dict[str, dict[str, str]]:
    tasks: dict[str, dict[str, str]] = {}
    with TASK_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            metadata = item.get("metadata") or {}
            tasks[str(item["task_id"])] = {
                "package": str(item.get("package", "")),
                "migration_type": str(metadata.get("migration_type", "missing")),
                "source_type": str(metadata.get("source_type", "missing")),
            }
    return tasks


def model_from_path(path: Path) -> str:
    name = path.stem
    marker = "openrouter_"
    suffix = "_stage2_150_panel"
    if marker in name:
        return name.split(marker, 1)[1].removesuffix(suffix)
    return name


def summarize_strategies(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for strategy in STRATEGY_ORDER:
        group = [row for row in rows if row["strategy"] == strategy]
        n = len(group)
        pass_sf = sum(bool(row.get("pass_and_stale_free")) for row in group)
        stale = sum(bool(row.get("stale_or_near_api_used")) for row in group)
        repairs = sum(bool(row.get("repair_attempted")) for row in group)
        tokens = sum(float(row.get("total_tokens") or 0.0) for row in group) / n
        latency = sum(float(row.get("latency_ms") or 0.0) for row in group) / n / 1000.0
        summary[strategy] = {
            "n": n,
            "pass_sf": pass_sf,
            "pass_pct": 100.0 * pass_sf / n,
            "stale": stale,
            "stale_pct": 100.0 * stale / n,
            "repairs": repairs,
            "tokens": tokens,
            "latency_s": latency,
        }

    ci_by_strategy = {
        DIRECT: (67.0, 74.3),
        PLAIN: (64.7, 72.3),
        LATEST: (68.7, 75.7),
        DOCPROMPT: (68.8, 76.3),
        ORACLE: (70.3, 77.2),
        FILTERED: (67.2, 74.5),
        SELF_DEBUG: (81.7, 87.5),
        FINAL: (79.2, 85.3),
    }
    delta_sf = {
        DIRECT: 11.7,
        PLAIN: 13.8,
        LATEST: 10.2,
        DOCPROMPT: 9.7,
        ORACLE: 8.5,
        FILTERED: 11.7,
        SELF_DEBUG: -2.2,
        FINAL: 0.0,
    }
    delta_stale = {
        DIRECT: -5.8,
        PLAIN: -4.8,
        LATEST: -4.0,
        DOCPROMPT: -5.2,
        ORACLE: -4.2,
        FILTERED: -4.7,
        SELF_DEBUG: -2.3,
        FINAL: 0.0,
    }
    for strategy in STRATEGY_ORDER:
        lo, hi = ci_by_strategy[strategy]
        summary[strategy]["ci_low"] = lo
        summary[strategy]["ci_high"] = hi
        summary[strategy]["delta_sf"] = delta_sf[strategy]
        summary[strategy]["delta_stale"] = delta_stale[strategy]
    return summary


def summarize_selection(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    final_rows = [row for row in rows if row["strategy"] == FINAL]
    out: dict[str, dict[str, int]] = {}
    for candidate in ["initial", "repair", "stale_guard", "rejected"]:
        group = [row for row in final_rows if (row.get("selected_candidate") or "missing") == candidate]
        out[candidate] = {
            "rows": len(group),
            "pass_sf": sum(bool(row.get("pass_and_stale_free")) for row in group),
            "stale": sum(bool(row.get("stale_or_near_api_used")) for row in group),
        }
        out[candidate]["non_sf"] = out[candidate]["rows"] - out[candidate]["pass_sf"]
    return out


def summarize_migration(
    rows: list[dict[str, Any]], tasks: dict[str, dict[str, str]]
) -> dict[str, dict[str, dict[str, int]]]:
    migration_types = sorted({task["migration_type"] for task in tasks.values()})
    strategies = [DIRECT, SELF_DEBUG, FINAL]
    out: dict[str, dict[str, dict[str, int]]] = {migration: {} for migration in migration_types}
    for migration in migration_types:
        task_ids = {task_id for task_id, task in tasks.items() if task["migration_type"] == migration}
        for strategy in strategies:
            group = [
                row
                for row in rows
                if row["strategy"] == strategy and str(row["task_id"]) in task_ids
            ]
            out[migration][strategy] = {
                "rows": len(group),
                "pass_sf": sum(bool(row.get("pass_and_stale_free")) for row in group),
                "stale": sum(bool(row.get("stale_or_near_api_used")) for row in group),
            }
    return out


def summarize_failures(rows: list[dict[str, Any]], tasks: dict[str, dict[str, str]]) -> Counter[str]:
    failures = [
        row
        for row in rows
        if row["strategy"] == FINAL and not bool(row.get("pass_and_stale_free"))
    ]
    return Counter(tasks[str(row["task_id"])]["package"] for row in failures)


def summarize_case(
    rows: list[dict[str, Any]], model: str, task_id: str
) -> list[dict[str, Any]]:
    out = []
    for strategy in [DIRECT, PLAIN, DOCPROMPT, ORACLE, FILTERED, SELF_DEBUG, FINAL]:
        matches = [
            row
            for row in rows
            if row["model"] == model and row["task_id"] == task_id and row["strategy"] == strategy
        ]
        if not matches:
            continue
        row = matches[0]
        out.append(
            {
                "strategy": strategy,
                "passed": int(bool(row.get("passed"))),
                "stale": int(bool(row.get("stale_or_near_api_used"))),
                "pass_sf": int(bool(row.get("pass_and_stale_free"))),
            }
        )
    return out


def plot_intro_evidence_challenge(summary: dict[str, dict[str, float]]) -> None:
    fig = plt.figure(figsize=(3.35, 1.75))
    gs = fig.add_gridspec(1, 2, wspace=0.72)

    ax = fig.add_subplot(gs[0, 0])
    evidence_strategies = [PLAIN, LATEST, ORACLE, FILTERED]
    ordered = sorted(evidence_strategies, key=lambda s: summary[s]["pass_pct"])
    y = np.arange(len(ordered))
    for idx, strategy in enumerate(ordered):
        value = summary[strategy]["pass_pct"]
        ax.hlines(idx, 66, value, color=PALETTE[strategy], lw=1.8)
        ax.plot(value, idx, "o", ms=4.5, color=PALETTE[strategy], markeredgecolor="#222222", markeredgewidth=0.45)
        ax.text(value + 0.5, idx, f"{value:.1f}", va="center", fontsize=5.4)
    ax.set_yticks(y)
    ax.set_yticklabels([STRATEGY_LABELS[s].replace("-", "\n") for s in ordered], fontsize=5.0)
    ax.set_xlim(66, 76)
    ax.set_xlabel("Pass+SF (%)")
    ax.set_title("Evidence accuracy")
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.42, alpha=0.8)
    ax.invert_yaxis()
    panel_label(ax, "a", x=-0.28, y=1.12)

    ax = fig.add_subplot(gs[0, 1])
    stale_counts = np.array([summary[strategy]["stale"] for strategy in evidence_strategies], dtype=float)
    stale_heat = stale_counts.reshape(-1, 1) / float(summary[FINAL]["n"])
    im = ax.imshow(stale_heat, cmap=TEAL_CMAP, aspect="auto", vmin=0, vmax=0.06)
    max_stale = float(stale_counts.max())
    for yi, strategy in enumerate(evidence_strategies):
        count = stale_counts[yi]
        ax.scatter(
            0,
            yi,
            s=30.0 + 180.0 * (count / max_stale),
            facecolors="none",
            edgecolors="#2B3431",
            linewidth=0.75,
            zorder=3,
        )
        ax.text(0, yi, str(int(count)), ha="center", va="center", fontsize=5.3, color="#151B19", zorder=4)
    ax.set_xticks([0])
    ax.set_xticklabels(["Stale"], fontsize=5.4)
    ax.set_yticks(np.arange(len(evidence_strategies)))
    ax.set_yticklabels([STRATEGY_LABELS[s].replace("-", "\n") for s in evidence_strategies], fontsize=5.0)
    ax.set_xticks(np.arange(-0.5, 1, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(evidence_strategies), 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", lw=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_title("Evidence stale")
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.08, pad=0.04)
    cbar.set_label("Rate", fontsize=5.0)
    cbar.ax.tick_params(labelsize=4.6, length=2)
    panel_label(ax, "b", x=-0.34, y=1.12)
    save_figure(fig, "intro_challenge_evidence")


def plot_intro_repair_challenge(summary: dict[str, dict[str, float]]) -> None:
    fig = plt.figure(figsize=(3.35, 2.14))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.56, wspace=0.68)

    controls = [FILTERED, SELF_DEBUG, FINAL]
    control_labels = ["Filtered", "Self-debug", "Final"]
    x = np.arange(len(controls))
    pass_counts = np.array([summary[strategy]["pass_sf"] for strategy in controls], dtype=float)
    stale_counts = np.array([summary[strategy]["stale"] for strategy in controls], dtype=float)

    top_gs = gs[0, :].subgridspec(2, 1, height_ratios=[1.0, 0.72], hspace=0.06)
    ax = fig.add_subplot(top_gs[0, 0])
    ax_stale = fig.add_subplot(top_gs[1, 0], sharex=ax)
    ax.plot(
        x,
        pass_counts,
        color=PALETTE[FINAL],
        lw=1.55,
        marker="o",
        ms=4.0,
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=3,
    )
    for xi, value in enumerate(pass_counts):
        ax.text(xi, value + 5.4, f"{int(value)}", ha="center", va="bottom", fontsize=5.3, color=PALETTE[FINAL])
    ax.text(2.17, pass_counts[-1], "Pass+SF", ha="left", va="center", fontsize=5.4, color=PALETTE[FINAL])
    ax.set_ylim(405, 526)
    ax.set_ylabel("Pass+SF", color=PALETTE[FINAL], labelpad=2)
    ax.tick_params(axis="y", colors=PALETTE[FINAL], length=2.5, pad=1.5)
    ax.tick_params(axis="x", labelbottom=False, bottom=False)
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.42, alpha=0.75)
    ax.set_title("Control-stack trajectory", pad=2.2)
    ax.spines["bottom"].set_visible(False)
    panel_label(ax, "a", x=-0.08, y=1.22)

    ax_stale.plot(
        x,
        stale_counts,
        color=PALETTE["stale"],
        lw=1.35,
        marker="s",
        ms=3.8,
        markeredgecolor="white",
        markeredgewidth=0.55,
        zorder=3,
    )
    for xi, value in enumerate(stale_counts):
        ax_stale.text(
            xi,
            value + 1.35,
            f"{int(value)}",
            ha="center",
            va="bottom",
            fontsize=5.3,
            color=PALETTE["stale"],
        )
    ax_stale.text(2.17, stale_counts[-1] + 0.7, "Stale", ha="left", va="center", fontsize=5.4, color=PALETTE["stale"])
    ax_stale.set_xticks(x)
    ax_stale.set_xticklabels(control_labels, fontsize=5.6)
    ax_stale.set_xlim(-0.16, 2.42)
    ax_stale.set_ylim(-2.0, 32)
    ax_stale.set_ylabel("Stale", color=PALETTE["stale"], labelpad=2)
    ax_stale.tick_params(axis="y", colors=PALETTE["stale"], length=2.5, pad=1.5)
    ax_stale.grid(axis="y", color=PALETTE["grid"], lw=0.42, alpha=0.75)
    ax_stale.spines["top"].set_visible(False)

    ax = fig.add_subplot(gs[1, 0])
    tile_cols = 20
    tile_rows = 5
    methods = [(SELF_DEBUG, "Self-debug", 6.05), (FINAL, "Final", 0.0)]
    tile_colors = {"Pass+SF": PALETTE[FINAL], "Stale": PALETTE["stale"], "Other": "#D7DEDA"}
    for strategy, label, y_base in methods:
        n = float(summary[strategy]["n"])
        scale = n / float(tile_cols * tile_rows)
        pass_tiles = int(np.floor(summary[strategy]["pass_sf"] / scale + 0.5))
        stale_tiles = int(np.floor(summary[strategy]["stale"] / scale + 0.5))
        stale_tiles = min(stale_tiles, tile_cols * tile_rows - pass_tiles)
        other_tiles = tile_cols * tile_rows - pass_tiles - stale_tiles
        tile_sequence = (
            ["Pass+SF"] * pass_tiles
            + ["Stale"] * stale_tiles
            + ["Other"] * max(0, other_tiles)
        )
        for tile_idx, kind in enumerate(tile_sequence[: tile_cols * tile_rows]):
            col = tile_idx % tile_cols
            row = tile_rows - 1 - (tile_idx // tile_cols)
            rect = mpl.patches.Rectangle(
                (col, y_base + row),
                0.78,
                0.78,
                facecolor=tile_colors[kind],
                edgecolor="white",
                linewidth=0.22,
            )
            ax.add_patch(rect)
        pass_sf = int(summary[strategy]["pass_sf"])
        stale = int(summary[strategy]["stale"])
        other = int(summary[strategy]["n"] - summary[strategy]["pass_sf"] - summary[strategy]["stale"])
        ax.text(-0.9, y_base + 2.35, label, ha="right", va="center", fontsize=5.2)
        ax.text(20.45, y_base + 2.35, f"{pass_sf}/{stale}/{other}", ha="left", va="center", fontsize=4.9, color="#2B3431")
    legend_items = [("Pass+SF", tile_colors["Pass+SF"]), ("Stale", tile_colors["Stale"]), ("Other", tile_colors["Other"])]
    for legend_idx, (legend_label, legend_color) in enumerate(legend_items):
        x0 = 0.2 + legend_idx * 6.2
        y0 = 11.1
        ax.add_patch(
            mpl.patches.Rectangle((x0, y0), 0.58, 0.58, facecolor=legend_color, edgecolor="white", linewidth=0.22)
        )
        ax.text(x0 + 0.78, y0 + 0.29, legend_label, ha="left", va="center", fontsize=4.7, color="#2B3431")
    ax.set_xlim(-2.7, 26.6)
    ax.set_ylim(-0.35, 12.45)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Output mix", pad=2.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, "b", x=-0.12, y=1.12)

    ax = fig.add_subplot(gs[1, 1])
    comparisons = [
        ("Pass+SF", int(summary[SELF_DEBUG]["pass_sf"]), int(summary[FINAL]["pass_sf"]), PALETTE[FINAL], -13),
        ("Stale", int(summary[SELF_DEBUG]["stale"]), int(summary[FINAL]["stale"]), PALETTE["stale"], -14),
    ]
    for yi, (metric, start, end, color, delta) in enumerate(comparisons):
        y_pos = 1 - yi
        ax.plot([0, 1], [y_pos, y_pos], color=color, lw=1.1, alpha=0.9, zorder=1)
        ax.scatter([0], [y_pos], s=24, color=PALETTE[SELF_DEBUG], edgecolor="white", linewidth=0.55, zorder=3)
        ax.scatter([1], [y_pos], s=24, color=color, edgecolor="white", linewidth=0.55, zorder=3)
        ax.text(0, y_pos + 0.16, str(start), ha="center", va="bottom", fontsize=5.4, color="#1A211E")
        ax.text(1, y_pos + 0.16, str(end), ha="center", va="bottom", fontsize=5.4, color="#1A211E")
        ax.text(0.5, y_pos - 0.17, f"{delta:+d}", ha="center", va="top", fontsize=5.4, color=color)
        ax.text(-0.18, y_pos, metric, ha="right", va="center", fontsize=5.5, color="#1A211E")
    ax.set_xlim(-0.34, 1.18)
    ax.set_ylim(-0.42, 1.42)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Self-debug", "Final"], fontsize=5.2)
    ax.set_yticks([])
    ax.set_title("Paired-dot tradeoff", pad=2.5)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.42, alpha=0.65)
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, "c", x=-0.12, y=1.12)
    save_figure(fig, "intro_challenge_repair")


def plot_rq1(summary: dict[str, dict[str, float]]) -> None:
    fig = plt.figure(figsize=SINGLE_COL_TALL)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.75, wspace=0.7)
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax = axes[0]
    y = np.arange(len(STRATEGY_ORDER))
    pass_pct = [summary[s]["pass_pct"] for s in STRATEGY_ORDER]
    colors = [PALETTE[s] for s in STRATEGY_ORDER]
    for idx, (value, color) in enumerate(zip(pass_pct, colors)):
        ax.hlines(idx, 60, value, color=color, lw=2.0, alpha=0.9)
        edge = "black" if STRATEGY_ORDER[idx] == FINAL else "white"
        ax.plot(value, idx, "o", ms=5.2, color=color, markeredgecolor=edge, markeredgewidth=0.8)
        ax.text(value + 0.6, idx, f"{value:.1f}", va="center", fontsize=5.6)
    ax.set_yticks(y)
    ax.set_yticklabels([STRATEGY_LABELS[s] for s in STRATEGY_ORDER], fontsize=5.7)
    ax.set_xlim(60, 88)
    ax.set_xlabel("Pass+SF (%)")
    ax.set_title("Accuracy ranking")
    ax.invert_yaxis()
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.4, alpha=0.7)
    panel_label(ax, "a")

    ax = axes[1]
    heat_strategies = [DIRECT, FILTERED, SELF_DEBUG, FINAL]
    columns = ["Pass+SF", "Stale", "Delta SF", "Delta stale"]
    data = np.array(
        [
            [
                summary[s]["pass_pct"],
                summary[s]["stale_pct"],
                summary[s]["delta_sf"],
                summary[s]["delta_stale"],
            ]
            for s in heat_strategies
        ],
        dtype=float,
    )
    normed = np.zeros_like(data)
    for col in range(data.shape[1]):
        vals = data[:, col]
        span = vals.max() - vals.min()
        normed[:, col] = 0.5 if span == 0 else (vals - vals.min()) / span
    ax.imshow(normed, cmap=TEAL_CMAP, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels(["SF", "Stale", "dSF", "dStale"], rotation=28, ha="right")
    ax.set_yticks(np.arange(len(heat_strategies)))
    ax.set_yticklabels([STRATEGY_LABELS[s].replace(" ", "\n") for s in heat_strategies], fontsize=5.6)
    for i in range(len(heat_strategies)):
        for j, value in enumerate(data[i]):
            suffix = "" if j < 2 else "p"
            ax.text(j, i, f"{value:.1f}{suffix}", ha="center", va="center", fontsize=5.2)
    ax.set_title("Metric matrix")
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, "b")

    ax = axes[2]
    for strategy in STRATEGY_ORDER:
        ax.scatter(
            summary[strategy]["pass_pct"],
            summary[strategy]["stale_pct"],
            s=30 if strategy == FINAL else 18,
            color=PALETTE[strategy],
            edgecolor="black" if strategy in {FINAL, SELF_DEBUG} else "white",
            linewidth=0.7,
            zorder=3,
        )
    for strategy in [DIRECT, SELF_DEBUG, FINAL]:
        ax.annotate(
            STRATEGY_LABELS[strategy],
            (summary[strategy]["pass_pct"], summary[strategy]["stale_pct"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=5.4,
        )
    ax.set_xlabel("Pass+SF (%)")
    ax.set_ylabel("Stale (%)")
    ax.set_xlim(66, 87)
    ax.set_ylim(-0.3, 6.5)
    ax.grid(color=PALETTE["grid"], lw=0.4, alpha=0.75)
    ax.set_title("Safety frontier")
    panel_label(ax, "c")
    save_figure(fig, "rq1_main_objective")


def plot_rq2(summary: dict[str, dict[str, float]], selection: dict[str, dict[str, int]]) -> None:
    fig = plt.figure(figsize=(3.35, 3.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.08], hspace=0.82, wspace=0.62)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    candidates = ["initial", "repair", "stale_guard", "rejected"]
    labels = ["Initial", "Repair", "Guard", "Reject"]
    values = [selection[c]["rows"] for c in candidates]
    colors = [PALETTE[FINAL], PALETTE[SELF_DEBUG], PALETTE["warn"], PALETTE["fail"]]
    ax = axes[0]
    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 0.8},
    )
    ax.text(0, 0, "600\nrows", ha="center", va="center", fontsize=7)
    ax.legend(wedges, [f"{label} {value}" for label, value in zip(labels, values)], loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=0.9)
    ax.set_title("Selection actions")
    panel_label(ax, "a", x=-0.05, y=1.02)

    ax = axes[1]
    y = np.arange(len(candidates))
    pass_sf = np.array([selection[c]["pass_sf"] for c in candidates])
    non_sf = np.array([selection[c]["non_sf"] for c in candidates])
    ax.barh(y, pass_sf, color=PALETTE[FINAL], label="Pass+SF")
    ax.barh(y, non_sf, left=pass_sf, color="#C8C8C8", label="Not Pass+SF")
    for idx, total in enumerate(values):
        ax.text(total + 5, idx, str(total), va="center", fontsize=6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 540)
    ax.set_xlabel("Selected rows")
    ax.set_title("Outcome stack")
    ax.legend(loc="lower right", handlelength=1.0)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.4, alpha=0.7)
    ax.invert_yaxis()
    panel_label(ax, "b")

    ax = axes[2]
    matrix_rows = [
        ("Initial", selection["initial"]),
        ("Repair", selection["repair"]),
        ("Guard", selection["stale_guard"]),
        ("Reject", selection["rejected"]),
        (
            "Self-debug",
            {
                "rows": int(summary[SELF_DEBUG]["n"]),
                "pass_sf": int(summary[SELF_DEBUG]["pass_sf"]),
                "stale": int(summary[SELF_DEBUG]["stale"]),
                "non_sf": int(summary[SELF_DEBUG]["n"] - summary[SELF_DEBUG]["pass_sf"]),
            },
        ),
    ]
    matrix_cols = [
        ("Rows", "rows"),
        ("Pass+SF", "pass_sf"),
        ("Stale", "stale"),
        ("Non-SF", "non_sf"),
    ]
    counts = np.array(
        [[values_by_metric[key] for _, key in matrix_cols] for _, values_by_metric in matrix_rows],
        dtype=float,
    )
    total_eval = float(summary[FINAL]["n"])
    heat = counts / total_eval
    im = ax.imshow(heat, cmap=TEAL_CMAP, aspect="auto", vmin=0, vmax=1.0)
    max_count = float(counts.max())
    for yi in range(counts.shape[0]):
        for xi in range(counts.shape[1]):
            count = counts[yi, xi]
            size = 22.0 + 205.0 * (count / max_count)
            ax.scatter(
                xi,
                yi,
                s=size,
                facecolors="none",
                edgecolors="#2B3431",
                linewidth=0.75,
                zorder=3,
            )
            text_color = "white" if heat[yi, xi] > 0.62 else "#151B19"
            ax.text(xi, yi, str(int(count)), ha="center", va="center", fontsize=5.3, color=text_color, zorder=4)
    ax.set_xticks(np.arange(len(matrix_cols)))
    ax.set_xticklabels([label for label, _ in matrix_cols], fontsize=5.4)
    ax.set_yticks(np.arange(len(matrix_rows)))
    ax.set_yticklabels([label for label, _ in matrix_rows], fontsize=5.4)
    ax.set_xticks(np.arange(-0.5, len(matrix_cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(matrix_rows), 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", lw=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlim(-0.5, len(matrix_cols) - 0.5)
    ax.set_ylim(len(matrix_rows) - 0.5, -0.5)
    ax.set_title("Decision matrix", pad=16)
    legend_counts = [1, 84, 600]
    ax.text(0.02, 1.13, "Count (bubble)", transform=ax.transAxes, ha="left", va="center", fontsize=5.1)
    for idx, value in enumerate(legend_counts):
        x_pos = 0.36 + idx * 0.19
        size = 22.0 + 205.0 * (value / max_count)
        ax.scatter(
            x_pos,
            1.13,
            s=size,
            facecolors="none",
            edgecolors="#2B3431",
            linewidth=0.75,
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.text(x_pos + 0.045, 1.13, str(value), transform=ax.transAxes, ha="left", va="center", fontsize=5.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Share of 600", fontsize=5.3)
    cbar.ax.tick_params(labelsize=4.8, length=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, "c")
    save_figure(fig, "rq2_repair_safety")


def plot_rq3(summary: dict[str, dict[str, float]], case_rows: list[dict[str, Any]]) -> None:
    fig = plt.figure(figsize=SINGLE_COL_TALL)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.78, wspace=0.68)
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax = axes[0]
    x = np.arange(len(DOC_ORDER))
    width = 0.35
    ax.bar(x - width / 2, [summary[s]["pass_pct"] for s in DOC_ORDER], width, color=[PALETTE[s] for s in DOC_ORDER], label="Pass+SF")
    ax.bar(x + width / 2, [summary[s]["stale_pct"] for s in DOC_ORDER], width, color=PALETTE["stale"], hatch="///", alpha=0.8, label="Stale")
    ax.set_xticks(x)
    ax.set_xticklabels([STRATEGY_LABELS[s] for s in DOC_ORDER], rotation=20, ha="right")
    ax.set_ylim(0, 90)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Documentation baselines")
    ax.legend(loc="upper left", ncol=2, handlelength=1.0)
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.4, alpha=0.7)
    panel_label(ax, "a")

    ax = axes[1]
    baselines = [DOCPROMPT, LATEST, ORACLE]
    base = np.array([summary[s]["pass_pct"] for s in baselines])
    gains = np.array([summary[s]["delta_sf"] for s in baselines])
    y = np.arange(len(baselines))
    ax.barh(y, base, color=PALETTE["pale"], edgecolor="white", label="Baseline")
    ax.barh(y, gains, left=base, color=PALETTE[FINAL], edgecolor="white", label="Gain to final")
    for idx, gain in enumerate(gains):
        ax.text(base[idx] + gain + 0.5, idx, f"+{gain:.1f}", va="center", fontsize=5.8)
    ax.set_yticks(y)
    ax.set_yticklabels([STRATEGY_LABELS[s].replace("-", "\n") for s in baselines], fontsize=5.6)
    ax.set_xlim(65, 86)
    ax.set_xlabel("Pass+SF (%)")
    ax.set_title("Final gain bridge")
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.4, alpha=0.7)
    ax.invert_yaxis()
    panel_label(ax, "b")

    ax = axes[2]
    metrics = ["Passed", "Stale", "Pass+SF"]
    strategy_subset = [DIRECT, PLAIN, DOCPROMPT, ORACLE, FILTERED, FINAL]
    lookup = {row["strategy"]: row for row in case_rows}
    for yi, strategy in enumerate(strategy_subset):
        row = lookup.get(strategy, {})
        vals = [row.get("passed", 0), row.get("stale", 0), row.get("pass_sf", 0)]
        for xi, val in enumerate(vals):
            if metrics[xi] == "Stale":
                color = PALETTE["stale"] if val else "#D6D6D6"
                marker = "X" if val else "o"
            else:
                color = PALETTE[FINAL] if val else "#D6D6D6"
                marker = "o" if val else "x"
            if marker == "x":
                ax.scatter(xi, yi, s=38, color=color, marker=marker, linewidth=1.0)
            else:
                ax.scatter(xi, yi, s=38, color=color, marker=marker, edgecolor="white", linewidth=0.7)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["Pass", "Stale", "SF"], fontsize=5.8)
    ax.set_yticks(np.arange(len(strategy_subset)))
    ax.set_yticklabels([STRATEGY_LABELS[s].replace(" ", "\n") for s in strategy_subset], fontsize=5.2)
    ax.set_xlim(-0.5, len(metrics) - 0.5)
    ax.set_ylim(-0.5, len(strategy_subset) - 0.5)
    ax.invert_yaxis()
    ax.grid(color=PALETTE["grid"], lw=0.4, alpha=0.6)
    ax.set_title("FastAPI lifespan trace")
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, "c")
    save_figure(fig, "rq3_documentation")


def plot_rq4(summary: dict[str, dict[str, float]]) -> None:
    fig = plt.figure(figsize=SINGLE_COL)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.72, wspace=0.65)
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax = axes[0]
    for strategy in CORE_ORDER:
        repairs = summary[strategy]["repairs"]
        size = 30 + 0.35 * repairs
        ax.scatter(
            summary[strategy]["tokens"],
            summary[strategy]["latency_s"],
            s=size,
            color=PALETTE[strategy],
            edgecolor="black" if strategy in {SELF_DEBUG, FINAL} else "white",
            linewidth=0.7,
            alpha=0.95,
        )
        ax.annotate(STRATEGY_LABELS[strategy], (summary[strategy]["tokens"], summary[strategy]["latency_s"]), xytext=(4, 3), textcoords="offset points", fontsize=5.6)
    ax.set_xlabel("Tokens / row")
    ax.set_ylabel("Latency (s)")
    ax.set_title("Cost bubble map")
    ax.grid(color=PALETTE["grid"], lw=0.4, alpha=0.7)
    panel_label(ax, "a")

    ax = axes[1]
    x = np.arange(len(CORE_ORDER))
    ax.plot(x, [summary[s]["pass_pct"] for s in CORE_ORDER], color=PALETTE[FINAL], marker="o", lw=1.8, label="Pass+SF")
    ax.plot(x, [summary[s]["stale_pct"] for s in CORE_ORDER], color=PALETTE["stale"], marker="s", lw=1.5, label="Stale")
    ax.set_xticks(x)
    ax.set_xticklabels(["Dir.", "Plain", "Filt.", "Self", "Final"], rotation=0, ha="center", fontsize=5.4)
    ax.set_ylim(-2, 90)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Control-stack trend")
    ax.legend(loc="center left", handlelength=1.0)
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.4, alpha=0.7)
    panel_label(ax, "b")

    ax = axes[2]
    deltas = [
        ("Tokens", summary[FINAL]["tokens"] - summary[SELF_DEBUG]["tokens"], 140, PALETTE["warn"], "+91.5"),
        ("Latency", summary[FINAL]["latency_s"] - summary[SELF_DEBUG]["latency_s"], 1.0, PALETTE["warn"], "+0.5 s"),
        ("Stale removed", summary[SELF_DEBUG]["stale"] - summary[FINAL]["stale"], 20, PALETTE[FINAL], "14"),
    ]
    y = np.arange(len(deltas))
    for idx, (label, value, scale, color, text) in enumerate(deltas):
        ax.barh(idx, 100 * value / scale, color=color, height=0.42)
        ax.text(100 * value / scale + 2, idx, text, va="center", fontsize=6)
    ax.set_yticks(y)
    ax.set_yticklabels(["Tok.", "Lat.", "Stale\nremoved"], fontsize=5.6)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Norm. delta")
    ax.set_title("Final vs self-debug")
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.4, alpha=0.7)
    ax.invert_yaxis()
    panel_label(ax, "c")
    save_figure(fig, "rq4_overhead")


def plot_rq5(migration: dict[str, dict[str, dict[str, int]]], failures: Counter[str]) -> None:
    fig = plt.figure(figsize=SINGLE_COL_TALL)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.82, wspace=0.62)
    ax = fig.add_subplot(gs[0, :])
    migration_types = list(migration.keys())
    labels = [pretty_migration(name) for name in migration_types]
    rates = [
        100.0 * migration[m][FINAL]["pass_sf"] / migration[m][FINAL]["rows"]
        for m in migration_types
    ]
    order = np.argsort(rates)
    y = np.arange(len(labels))
    for rank, idx in enumerate(order):
        ax.hlines(rank, 70, rates[idx], color=PALETTE[FINAL], lw=1.8)
        ax.plot(rates[idx], rank, "o", color=PALETTE[FINAL], markeredgecolor="black", markeredgewidth=0.5, ms=4.5)
        ax.text(rates[idx] + 0.8, rank, f"{rates[idx]:.1f}", va="center", fontsize=5.8)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[idx] for idx in order], fontsize=5.8)
    ax.set_xlim(70, 100)
    ax.set_xlabel("Pass+SF (%)")
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.4)
    ax.set_title("Final Pass+SF by migration", pad=10)
    panel_label(ax, "a")

    ax = fig.add_subplot(gs[1, 0])
    heat_strategies = [DIRECT, SELF_DEBUG, FINAL]
    data = np.array([[migration[m][s]["stale"] for s in heat_strategies] for m in migration_types])
    im = ax.imshow(data, cmap=TEAL_CMAP, aspect="auto", vmin=0, vmax=max(1, data.max()))
    ax.set_xticks(np.arange(len(heat_strategies)))
    ax.set_xticklabels(["Direct", "Self\n-debug", "Final"], rotation=0, ha="center", fontsize=5.5)
    ax.set_yticks(np.arange(len(migration_types)))
    ax.set_yticklabels(labels, fontsize=5.5)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, str(int(data[i, j])), ha="center", va="center", fontsize=5.5, color="black")
    ax.set_title("Stale counts")
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.03)
    cbar.ax.tick_params(labelsize=4.8, length=2)
    panel_label(ax, "b")

    ax = fig.add_subplot(gs[1, 1])
    top_failures = failures.most_common(6)
    packages = [item[0] for item in top_failures]
    counts = np.array([item[1] for item in top_failures])
    cumulative = np.cumsum(counts) / sum(failures.values()) * 100
    x = np.arange(len(packages))
    ax.bar(x, counts, color=PALETTE["warn"], edgecolor="white")
    ax.set_ylabel("Failures")
    ax.set_xticks(x)
    ax.set_xticklabels(packages, rotation=45, ha="right", fontsize=5.5)
    ax2 = ax.twinx()
    ax2.plot(x, cumulative, color=PALETTE["stale"], marker="o", lw=1.4)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Cumulative (%)")
    ax.set_title("Residual failure Pareto")
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.4, alpha=0.7)
    ax2.spines["top"].set_visible(False)
    panel_label(ax, "c")
    save_figure(fig, "rq5_breakdown")


def panel_label(ax: mpl.axes.Axes, label: str, x: float = -0.16, y: float = 1.08) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_figure(fig: mpl.figure.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_source_csv(filename: str, rows: list[dict[str, Any]]) -> None:
    path = DATA_DIR / filename
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def strategy_rows_for_csv(summary: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    return [
        {
            "strategy": strategy,
            "label": STRATEGY_LABELS[strategy],
            **{key: round(value, 4) for key, value in summary[strategy].items()},
        }
        for strategy in STRATEGY_ORDER
    ]


def intro_evidence_rows_for_csv(summary: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strategy in [PLAIN, LATEST, ORACLE, FILTERED]:
        rows.append(
            {
                "kind": "strategy_count",
                "strategy": strategy,
                "label": STRATEGY_LABELS[strategy],
                "n": int(summary[strategy]["n"]),
                "pass_sf": int(summary[strategy]["pass_sf"]),
                "stale": int(summary[strategy]["stale"]),
                "other": int(summary[strategy]["n"] - summary[strategy]["pass_sf"] - summary[strategy]["stale"]),
                "pass_pct": round(summary[strategy]["pass_pct"], 4),
                "stale_pct": round(summary[strategy]["stale_pct"], 4),
            }
        )
    return rows


def intro_repair_rows_for_csv(summary: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strategy in [FILTERED, SELF_DEBUG, FINAL]:
        rows.append(
            {
                "kind": "frontier_strategy",
                "strategy": strategy,
                "label": STRATEGY_LABELS[strategy],
                "n": int(summary[strategy]["n"]),
                "pass_sf": int(summary[strategy]["pass_sf"]),
                "stale": int(summary[strategy]["stale"]),
                "other": int(summary[strategy]["n"] - summary[strategy]["pass_sf"] - summary[strategy]["stale"]),
                "pass_pct": round(summary[strategy]["pass_pct"], 4),
                "stale_pct": round(summary[strategy]["stale_pct"], 4),
            }
        )
    rows.extend(
        [
            {
                "kind": "repair_vs_final_delta",
                "metric": "pass_sf_lost",
                "self_debug": int(summary[SELF_DEBUG]["pass_sf"]),
                "final": int(summary[FINAL]["pass_sf"]),
                "delta_final_minus_self_debug": int(summary[FINAL]["pass_sf"] - summary[SELF_DEBUG]["pass_sf"]),
            },
            {
                "kind": "repair_vs_final_delta",
                "metric": "stale_removed",
                "self_debug": int(summary[SELF_DEBUG]["stale"]),
                "final": int(summary[FINAL]["stale"]),
                "delta_final_minus_self_debug": int(summary[FINAL]["stale"] - summary[SELF_DEBUG]["stale"]),
            },
        ]
    )
    return rows


def selection_rows_for_csv(
    selection: dict[str, dict[str, int]], summary: dict[str, dict[str, float]]
) -> list[dict[str, Any]]:
    rows = []
    for candidate, values in selection.items():
        rows.append({"candidate": candidate, **values})
    rows.append(
        {
            "candidate": "self_debug_reference",
            "rows": int(summary[SELF_DEBUG]["n"]),
            "pass_sf": int(summary[SELF_DEBUG]["pass_sf"]),
            "stale": int(summary[SELF_DEBUG]["stale"]),
            "non_sf": int(summary[SELF_DEBUG]["n"] - summary[SELF_DEBUG]["pass_sf"]),
        }
    )
    return rows


def doc_rows_for_csv(
    summary: dict[str, dict[str, float]], case_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = [
        {
            "kind": "aggregate",
            "strategy": strategy,
            "label": STRATEGY_LABELS[strategy],
            "pass_sf": int(summary[strategy]["pass_sf"]),
            "stale": int(summary[strategy]["stale"]),
            "pass_pct": round(summary[strategy]["pass_pct"], 4),
            "stale_pct": round(summary[strategy]["stale_pct"], 4),
            "delta_sf": round(summary[strategy]["delta_sf"], 4),
        }
        for strategy in DOC_ORDER
    ]
    for row in case_rows:
        rows.append({"kind": "case", "label": STRATEGY_LABELS[row["strategy"]], **row})
    return rows


def cost_rows_for_csv(summary: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    return [
        {
            "strategy": strategy,
            "label": STRATEGY_LABELS[strategy],
            "pass_pct": round(summary[strategy]["pass_pct"], 4),
            "stale_pct": round(summary[strategy]["stale_pct"], 4),
            "tokens": round(summary[strategy]["tokens"], 4),
            "latency_s": round(summary[strategy]["latency_s"], 4),
            "repairs": int(summary[strategy]["repairs"]),
        }
        for strategy in CORE_ORDER
    ]


def breakdown_rows_for_csv(
    migration: dict[str, dict[str, dict[str, int]]], failures: Counter[str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for migration_type, by_strategy in migration.items():
        for strategy, values in by_strategy.items():
            rows.append(
                {
                    "kind": "migration",
                    "migration_type": migration_type,
                    "strategy": strategy,
                    "label": STRATEGY_LABELS[strategy],
                    **values,
                }
            )
    for package, count in failures.items():
        rows.append({"kind": "failure", "package": package, "failures": count})
    return rows


def pretty_migration(name: str) -> str:
    return {
        "client_migration": "Client",
        "cross_library": "Cross-lib",
        "deprecated_shim": "Shim",
        "package_split": "Split",
        "removed_api": "Removed",
        "semantic_change": "Semantic",
    }.get(name, name.replace("_", " ").title())


def write_qa_notes() -> None:
    notes = """# AAAI Experiment Figure QA

Backend: Python / matplotlib only.

Source data:
- intro_challenge_evidence.csv: aggregate evidence-strategy counts used by the Challenge I figure.
- intro_challenge_repair.csv: repair-frontier and final-versus-self-debug counts used by the Challenge II figure.
- rq1_main_results.csv: aggregate strategy counts and paper-facing confidence intervals.
- rq2_selection_behavior.csv: final selector action counts and self-debug reference row.
- rq3_doc_grounding.csv: documentation baseline aggregates and FastAPI lifespan trace case.
- rq4_cost.csv: token, latency, repair, Pass+SF, and stale aggregates for the core control stack.
- rq5_breakdown.csv: migration-type counts and final-method package failure counts.

Figure contract:
- Intro Challenge I: evidence strategies have meaningful Pass+SF but still select stale outputs.
- Intro Challenge II: repair improves Pass+SF but final selection is needed to remove stale outputs.
- RQ1: final selection is competitive in Pass+SF and uniquely zero-stale.
- RQ2: execution repair improves raw accuracy, while selection defines the stale-safety boundary.
- RQ3: target-version documentation does not eliminate stale outputs by itself.
- RQ4: the stale-safe control adds modest inference-time overhead over self-debug repair.
- RQ5: zero stale holds across migration types, and remaining errors are stale-free execution failures.

Visual QA:
- Each RQ figure has three panels with distinct chart types.
- All figures are exported as PDF, SVG, and PNG.
- Strategy colors are consistent across panels.
- Quantitative values are traceable to Stage2-150 traces or the tables already present in main.tex.
"""
    (FIG_DIR / "figure_qa_notes.md").write_text(notes, encoding="utf-8")


if __name__ == "__main__":
    main()
