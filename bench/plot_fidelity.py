"""Simulator cost vs transfer quality from fidelity_sweep.py's fidelity.json.

x: physics throughput of the setting (env steps/s, higher = cheaper physics)
y: velocity-tracking error of the policy replayed in MuJoCo (lower = transfers better)
One series per timestep; points labeled with contact stiffness.

    python bench/plot_fidelity.py results/<job>/fidelity/fidelity.json --out docs/fidelity.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # one per dt, fixed order
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--out", default="fidelity.png")
    ap.add_argument("--y", default="mujoco", choices=["mujoco", "ratio"])
    args = ap.parse_args(argv)

    rows = [r for r in json.loads(Path(args.table).read_text()) if "mujoco" in r]
    dts = sorted({r["dt"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for i, dt in enumerate(dts):
        pts = sorted((r for r in rows if r["dt"] == dt), key=lambda r: r["physics_steps_per_s"])
        x = [r["physics_steps_per_s"] for r in pts]
        y = [r["mujoco"]["tracking_error"] if args.y == "mujoco" else r["error_ratio"] for r in pts]
        c = SERIES[i % len(SERIES)]
        ax.plot(x, y, color=c, lw=2, marker="o", ms=6, label=f"dt {dt * 1e3:g} ms x {pts[0]['substeps']}")
        for r, xi, yi in zip(pts, x, y):
            ax.annotate(f"k={r['contact_stiffness'] / 1e3:g}k", (xi, yi), xytext=(5, 4),
                        textcoords="offset points", fontsize=7, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlabel("physics throughput, G1 env steps / s", color=MUTED)
    ax.set_ylabel("tracking error in MuJoCo (m/s + rad/s)" if args.y == "mujoco"
                  else "tracking error ratio, MuJoCo / ours", color=MUTED)
    ax.set_title("Cheaper contact physics vs sim-to-sim transfer", color=INK, fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
