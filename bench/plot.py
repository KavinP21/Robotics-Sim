"""Throughput vs batch size from throughput.py / mjx_baseline.py JSON files.

    python bench/plot.py results/<job>/*.json --out docs/throughput.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# fixed categorical order (blue, orange, aqua, yellow, ...), assigned per backend name so a
# backend keeps its color when others are added or removed
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORDER = ["cuda", "mjx-native", "mjx-matched", "mjx-native-it2", "torch", "cpu-kernel", "torch-cpu"]
LABELS = {"cuda": "ours (CUDA kernel)", "mjx-native": "MJX, file settings (4 ms x 5)",
          "mjx-matched": "MJX, our settings (1 ms x 20)", "torch": "ours (torch backend)",
          "mjx-native-it2": "MJX, 2 solver iterations", "cpu-kernel": "ours (CPU build)"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def color_for(name, seen):
    if name in ORDER:
        return SERIES[ORDER.index(name) % len(SERIES)]
    seen.setdefault(name, SERIES[(len(ORDER) + len(seen)) % len(SERIES)])
    return seen[name]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="throughput.png")
    ap.add_argument("--title", default="Unitree G1, physics-only throughput on one GPU")
    args = ap.parse_args(argv)

    runs = [json.loads(Path(f).read_text()) for f in args.files]
    runs.sort(key=lambda r: ORDER.index(r["backend"]) if r["backend"] in ORDER else 99)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    extra = {}
    for run in runs:
        rows = [r for r in run["rows"] if "median" in r]
        if not rows:
            continue
        x = [r["batch"] for r in rows]
        y = [r["median"] for r in rows]
        lo = [r["median"] - r["min"] for r in rows]
        hi = [r["max"] - r["median"] for r in rows]
        c = color_for(run["backend"], extra)
        label = LABELS.get(run["backend"], run["backend"])
        ax.errorbar(x, y, yerr=[lo, hi], color=c, lw=2, marker="o", ms=5, capsize=0,
                    elinewidth=1, label=label)
        ax.annotate(f"{y[-1] / 1e6:.2f}M" if y[-1] >= 1e5 else f"{y[-1] / 1e3:.0f}k",
                    (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("parallel environments", color=MUTED)
    ax.set_ylabel("env steps / s (50 Hz control steps)", color=MUTED)
    ax.set_title(args.title, color=INK, fontsize=11, loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(False, which="minor")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
