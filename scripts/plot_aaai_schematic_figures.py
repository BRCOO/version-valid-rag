from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "aaai2026" / "figures"
DATA_DIR = FIG_DIR / "source_data"

COLORS = {
    "final": "#1F7A6D",
    "mid": "#6FA89D",
    "light": "#BFD9D0",
    "pale": "#F0F6F3",
    "paler": "#F7FBF9",
    "line": "#2B3431",
    "muted": "#69756F",
    "grid": "#E1E9E5",
    "warn": "#A7C8BD",
    "reject": "#8B938E",
}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    write_source_data()
    plot_method_architecture()
    plot_benchmark_protocol()
    update_qa_notes()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    )


def plot_method_architecture() -> None:
    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    setup_axis(ax)

    section_label(ax, 0.02, 0.93, "Inputs", w=0.14)
    box(ax, 0.03, 0.73, 0.18, 0.13, "Task x", "q, p, v, E, F", fill=COLORS["pale"])
    box(ax, 0.03, 0.52, 0.18, 0.13, "Evidence D", "versioned docs", fill=COLORS["paler"])

    section_label(ax, 0.25, 0.93, "Evidence", w=0.16)
    big_box(ax, 0.25, 0.55, 0.22, 0.27, "Version-valid\nselection", fill=COLORS["pale"])
    mini(ax, 0.275, 0.705, "retrieve")
    mini(ax, 0.275, 0.635, "filter p,v")
    mini(ax, 0.275, 0.565, "top-k Rv")

    section_label(ax, 0.52, 0.93, "Generate/check", w=0.19)
    box(ax, 0.52, 0.72, 0.19, 0.13, "Generator G", "initial c0", fill="#FFFFFF")
    box(ax, 0.52, 0.47, 0.19, 0.15, "Validate", "V pass?  S stale?", fill=COLORS["paler"])
    box(ax, 0.52, 0.20, 0.19, 0.15, "Typed repair", "failure class", fill=COLORS["pale"])

    section_label(ax, 0.76, 0.93, "Select", w=0.11)
    big_box(ax, 0.77, 0.42, 0.20, 0.39, "Stale-safe\nselector", fill="#FFFFFF", edge=COLORS["final"], lw=1.1)
    rank_item(ax, 0.79, 0.69, "1", "pass + SF")
    rank_item(ax, 0.79, 0.59, "2", "SF failure")
    rank_item(ax, 0.79, 0.49, "3", "reject stale")
    box(ax, 0.78, 0.19, 0.18, 0.12, "Output", "code or rejection", fill=COLORS["final"], text="white")

    arrow(ax, (0.21, 0.79), (0.25, 0.73))
    arrow(ax, (0.21, 0.58), (0.25, 0.63))
    arrow(ax, (0.47, 0.69), (0.52, 0.78), label="$R_v$")
    arrow(ax, (0.62, 0.72), (0.62, 0.62))
    arrow(ax, (0.62, 0.47), (0.62, 0.35))
    arrow(ax, (0.71, 0.28), (0.77, 0.54), label="$C$")
    arrow(ax, (0.71, 0.55), (0.77, 0.64))
    arrow(ax, (0.87, 0.42), (0.87, 0.31))
    curved_arrow(ax, (0.71, 0.28), (0.71, 0.73), rad=-0.42, label="repair / guard")

    ax.text(
        0.50,
        0.05,
        "Key idea: version-valid evidence constrains inputs; stale-safe selection constrains delivery.",
        ha="center",
        va="center",
        fontsize=5.7,
        color=COLORS["muted"],
    )
    save_figure(fig, "method_architecture")


def plot_benchmark_protocol() -> None:
    fig, ax = plt.subplots(figsize=(3.35, 2.72))
    setup_axis(ax)

    section_label(ax, 0.03, 0.93, "Task record", w=0.15)
    big_box(ax, 0.04, 0.52, 0.25, 0.33, "Stage2-150\nrecord", fill=COLORS["pale"], title_y=0.76)
    pill(ax, 0.065, 0.705, "request q")
    pill(ax, 0.065, 0.64, "package p, version v")
    pill(ax, 0.065, 0.575, "expected E")
    pill(ax, 0.065, 0.51, "forbidden F")
    badge(ax, 0.06, 0.39, "150 tasks")
    badge(ax, 0.18, 0.39, "12 APIs")

    section_label(ax, 0.36, 0.93, "Construction audit", w=0.25)
    box(ax, 0.37, 0.72, 0.20, 0.11, "Current oracle C", "target API", fill="#FFFFFF")
    box(ax, 0.37, 0.49, 0.20, 0.11, "Stale contrast C-", "old API", fill="#FFFFFF")
    box(ax, 0.64, 0.61, 0.16, 0.13, "Target env", "10s run", fill=COLORS["paler"])
    status(ax, 0.83, 0.75, "PASS", COLORS["final"])
    status(ax, 0.83, 0.50, "REJECT", COLORS["reject"])
    badge(ax, 0.42, 0.31, "150 sep.", w=0.115)

    section_label(ax, 0.38, 0.29, "Model evaluation", w=0.22)
    box(ax, 0.08, 0.105, 0.20, 0.11, "Model output", "generated code", fill="#FFFFFF")
    box(ax, 0.39, 0.095, 0.23, 0.13, "Dual checks", "$V$ + $S$ checks", fill=COLORS["pale"])
    box(ax, 0.72, 0.095, 0.22, 0.13, "Metrics", "Pass, Stale\nPass+SF", fill="#FFFFFF")

    arrow(ax, (0.295, 0.68), (0.365, 0.77))
    arrow(ax, (0.295, 0.60), (0.365, 0.54))
    arrow(ax, (0.57, 0.77), (0.64, 0.68))
    arrow(ax, (0.57, 0.54), (0.64, 0.64))
    arrow(ax, (0.80, 0.68), (0.83, 0.76))
    arrow(ax, (0.80, 0.64), (0.83, 0.52))
    arrow(ax, (0.28, 0.16), (0.39, 0.16))
    arrow(ax, (0.62, 0.16), (0.72, 0.16))

    ax.text(
        0.50,
        0.035,
        "The benchmark separates executable correctness from wrong-version API use.",
        ha="center",
        va="center",
        fontsize=5.7,
        color=COLORS["muted"],
    )
    save_figure(fig, "benchmark_protocol")


def setup_axis(ax: mpl.axes.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def section_label(ax: mpl.axes.Axes, x: float, y: float, text: str, *, w: float = 0.18) -> None:
    ax.text(x, y, text, ha="left", va="center", fontsize=5.85, fontweight="bold", color=COLORS["line"])
    ax.plot([x, min(x + w, 0.98)], [y - 0.025, y - 0.025], color=COLORS["grid"], lw=0.7)


def box(
    ax: mpl.axes.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    fill: str,
    edge: str = COLORS["line"],
    text: str = COLORS["line"],
    lw: float = 0.7,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=5.7, fontweight="bold", color=text)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=5.1, color=text)


def big_box(
    ax: mpl.axes.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    *,
    fill: str,
    edge: str = COLORS["line"],
    lw: float = 0.7,
    title_y: float = 0.80,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.014,rounding_size=0.025",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=5.45, fontweight="bold", color=COLORS["line"])


def mini(ax: mpl.axes.Axes, x: float, y: float, text: str) -> None:
    rect = Rectangle((x, y), 0.16, 0.045, facecolor="white", edgecolor=COLORS["grid"], linewidth=0.55)
    ax.add_patch(rect)
    ax.text(x + 0.08, y + 0.022, text, ha="center", va="center", fontsize=4.9, color=COLORS["line"])


def rank_item(ax: mpl.axes.Axes, x: float, y: float, rank: str, text: str) -> None:
    ax.text(x, y, rank, ha="center", va="center", fontsize=5.2, fontweight="bold", color="white", bbox=dict(boxstyle="circle,pad=0.18", fc=COLORS["final"], ec="none"))
    ax.text(x + 0.04, y, text, ha="left", va="center", fontsize=5.2, color=COLORS["line"])


def pill(ax: mpl.axes.Axes, x: float, y: float, text: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        0.18,
        0.045,
        boxstyle="round,pad=0.006,rounding_size=0.025",
        facecolor="white",
        edgecolor=COLORS["grid"],
        linewidth=0.55,
    )
    ax.add_patch(patch)
    ax.text(x + 0.09, y + 0.022, text, ha="center", va="center", fontsize=4.85, color=COLORS["line"])


def badge(ax: mpl.axes.Axes, x: float, y: float, text: str, *, w: float = 0.10) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        0.052,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor=COLORS["final"],
        edgecolor="none",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + 0.026, text, ha="center", va="center", fontsize=4.65, color="white", fontweight="bold")


def status(ax: mpl.axes.Axes, x: float, y: float, text: str, color: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        0.12,
        0.055,
        boxstyle="round,pad=0.007,rounding_size=0.018",
        facecolor=color,
        edgecolor="none",
    )
    ax.add_patch(patch)
    ax.text(x + 0.06, y + 0.027, text, ha="center", va="center", fontsize=4.9, color="white", fontweight="bold")


def arrow(
    ax: mpl.axes.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    label: str | None = None,
    color: str = COLORS["line"],
) -> None:
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7.0, linewidth=0.75, color=color, shrinkA=2, shrinkB=2)
    ax.add_patch(patch)
    if label:
        mx = (start[0] + end[0]) / 2
        my = (start[1] + end[1]) / 2
        ax.text(mx, my + 0.035, label, ha="center", va="center", fontsize=4.5, color=COLORS["muted"], bbox=dict(fc="white", ec="none", pad=0.6))


def curved_arrow(
    ax: mpl.axes.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    rad: float,
    label: str,
) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        connectionstyle=f"arc3,rad={rad}",
        mutation_scale=7.0,
        linewidth=0.75,
        linestyle="--",
        color=COLORS["mid"],
        shrinkA=3,
        shrinkB=3,
    )
    ax.add_patch(patch)
    ax.text(0.735, 0.83, label, ha="center", va="center", fontsize=4.75, color=COLORS["mid"], bbox=dict(fc="white", ec="none", pad=0.4))


def save_figure(fig: mpl.figure.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_source_data() -> None:
    rows = [
        {"figure": "method_architecture", "type": "node", "label": "Task x", "role": "input"},
        {"figure": "method_architecture", "type": "node", "label": "Evidence D", "role": "input"},
        {"figure": "method_architecture", "type": "node", "label": "Version-valid selection", "role": "evidence control"},
        {"figure": "method_architecture", "type": "node", "label": "Generator G", "role": "candidate generation"},
        {"figure": "method_architecture", "type": "node", "label": "Validator V + detector S", "role": "candidate check"},
        {"figure": "method_architecture", "type": "node", "label": "Typed repair", "role": "repair"},
        {"figure": "method_architecture", "type": "node", "label": "Stale-safe selector", "role": "acceptance boundary"},
        {"figure": "benchmark_protocol", "type": "count", "label": "tasks", "role": "150"},
        {"figure": "benchmark_protocol", "type": "count", "label": "api_ecosystems", "role": "12"},
        {"figure": "benchmark_protocol", "type": "count", "label": "external_provenance", "role": "80/150"},
        {"figure": "benchmark_protocol", "type": "count", "label": "compatible_oracles_passing", "role": "150/150"},
        {"figure": "benchmark_protocol", "type": "count", "label": "stale_contrasts_rejected", "role": "150/150"},
    ]
    path = DATA_DIR / "schematic_figures.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["figure", "type", "label", "role"])
        writer.writeheader()
        writer.writerows(rows)


def update_qa_notes() -> None:
    path = FIG_DIR / "figure_qa_notes.md"
    text = path.read_text(encoding="utf-8") if path.exists() else "# AAAI Experiment Figure QA\n"
    if "schematic_figures.csv" not in text:
        text = text.replace(
            "Source data:\n",
            "Source data:\n- schematic_figures.csv: node, edge, and count anchors for the Method and Benchmark schematics.\n",
        )
    if "Method architecture" not in text:
        text = text.rstrip() + "\n- Method architecture: shows version-valid evidence, repair, validation, and stale-safe selection as separate controls.\n"
    if "Benchmark protocol" not in text:
        text = text.rstrip() + "\n- Benchmark protocol: shows task records, oracle/stale-contrast validation, and evaluation checks.\n"
    path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
