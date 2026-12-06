"""Plot the best output found so far for each function, round by round.

Reads the latest cumulative data folder and saves figures/best_so_far.png.
Round 0 is the best of the initial data; round N is the best after the round N result.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "week_14"
INITIAL_POINTS = (10, 10, 15, 30, 20, 20, 30, 40)
LOG_SCALE = {1}  # Function 1's best rises by orders of magnitude
BLUE, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def best_so_far(function_id):
    y = np.load(DATA / f"function_{function_id}" / "outputs.npy").reshape(-1)
    n = INITIAL_POINTS[function_id - 1]
    return np.array([y[: n + r].max() for r in range(len(y) - n + 1)])


def main():
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for function_id, ax in enumerate(axes.flat, 1):
        best = best_so_far(function_id)
        rounds = np.arange(len(best))
        ax.plot(rounds, best, color=BLUE, linewidth=2, marker="o", markersize=4)
        if function_id in LOG_SCALE:
            ax.set_yscale("log")
        ax.set_title(f"Function {function_id}  (best {best[-1]:.6g})", color=TEXT,
                     fontsize=11, loc="left")
        ax.set_xticks(range(0, len(best), 2))
        ax.grid(color=GRID, linewidth=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    fig.supxlabel("Round (0 = best of the initial data)", color=MUTED, fontsize=10)
    fig.supylabel("Best output so far", color=MUTED, fontsize=10)
    fig.suptitle("Best output found so far, by function and round", color=TEXT, fontsize=13)
    out = ROOT / "figures" / "best_so_far.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
