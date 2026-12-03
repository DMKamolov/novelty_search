"""Summarise results and draw the figures.

    python -m nsmaze.plots --results results --figures figures

Prints a table to compare with Lehman & Stanley (2011) and saves, per maze:
  success_<maze>.png   share of runs solved by each number of evaluations
  endpoints_<maze>.png where robots ended up, one panel per method (their Figure 4)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np

from .maze import load_maze

COLOURS = {"novelty": "#0072B2", "fitness": "#D55E00", "random": "#7F7F7F", "blend": "#009E73"}
ORDER = ["novelty", "blend", "fitness", "random"]

# Published numbers, for the comparison column (Lehman & Stanley 2011, Section 6)
PAPER = {
    ("medium", "novelty"): "40/40, mean 18,274",
    ("medium", "fitness"): "40/40, mean 56,334",
    ("medium", "random"): "21/40",
    ("hard", "novelty"): "39/40, mean 35,109",
    ("hard", "fitness"): "3/40",
    ("hard", "random"): "4/40",
}


def load(results_dir):
    runs = defaultdict(list)
    for f in sorted(Path(results_dir).glob("*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        runs[(c["maze"], c["method"])].append((r, f.with_suffix(".npz")))
    return runs


def summary_markdown(runs):
    lines = ["| Maze | Method | Runs solved | Mean evaluations to solve | Paper |",
             "| --- | --- | --- | --- | --- |"]
    for (maze, method) in sorted(runs, key=lambda k: (k[0], ORDER.index(k[1]))):
        rs = [r for r, _ in runs[(maze, method)]]
        hits = [r["evals_to_solve"] for r in rs if r["solved"]]
        mean = f"{np.mean(hits):,.0f}" if hits else "–"
        lines.append(f"| {maze} | {method} | {len(hits)} of {len(rs)} | {mean} | {PAPER.get((maze, method), '')} |")
    budget = next(iter(runs.values()))[0][0]["config"]["max_evals"]
    lines.append("")
    lines.append(f"Each run had up to {budget:,} evaluations. Paper figures are from Lehman and Stanley (2011), "
                 "who allowed up to 250,000.")
    return "\n".join(lines) + "\n"


def summary(runs):
    print(f"{'maze':7} {'method':8} {'solved':>8} {'mean evals':>11} {'sd':>8} {'budget':>8}   paper")
    for (maze, method) in sorted(runs, key=lambda k: (k[0], ORDER.index(k[1]))):
        rs = [r for r, _ in runs[(maze, method)]]
        hits = [r["evals_to_solve"] for r in rs if r["solved"]]
        mean = f"{np.mean(hits):,.0f}" if hits else "-"
        sd = f"{np.std(hits, ddof=1):,.0f}" if len(hits) > 1 else "-"
        budget = rs[0]["config"]["max_evals"]
        print(f"{maze:7} {method:8} {len(hits):>3}/{len(rs):<4} {mean:>11} {sd:>8} {budget:>8,}   "
              f"{PAPER.get((maze, method), '')}")


FLOOR, FLOOR_GRID = "#EDF1F4", "#DCE3E9"
WALL_TOP, WALL_SIDE, WALL_HI = "#2A3440", "#0B1016", "#56636F"
EXIT = "#7A4FD0"


def hull(points):
    """Convex hull of the wall end points (monotone chain), used as the floor outline."""
    pts = sorted(map(tuple, points))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def draw_walls(ax, maze):
    """Floor, raised walls and a glowing exit. Purely visual: in the simulation walls are thin lines.
    Layers (zorder): floor 0, grid 0.5, robots' dots 2, walls 3-4, markers 5."""
    outline = hull(maze.walls.reshape(-1, 2))
    floor = plt.Polygon(outline, closed=True, facecolor=FLOOR, edgecolor="none", zorder=0)
    ax.add_patch(floor)
    x0, x1, y0, y1 = maze.bounds
    for g in np.arange(np.ceil(x0 / 20) * 20, x1, 20):
        ax.plot([g, g], [y0, y1], color=FLOOR_GRID, lw=0.6, zorder=0.5, clip_path=floor)
    for g in np.arange(np.ceil(y0 / 20) * 20, y1, 20):
        ax.plot([x0, x1], [g, g], color=FLOOR_GRID, lw=0.6, zorder=0.5, clip_path=floor)

    shadow = [patheffects.SimpleLineShadow(offset=(0.8, -1.8), shadow_color="#101820", alpha=0.35, rho=1),
              patheffects.Normal()]
    for ax_, ay, bx, by in maze.walls:
        ax.plot([ax_, bx], [ay, by], color=WALL_TOP, lw=4.5, solid_capstyle="round", zorder=3,
                path_effects=[patheffects.Stroke(linewidth=4.5, foreground=WALL_SIDE, offset=(0, -1.2))] + shadow)
        ax.plot([ax_, bx], [ay, by], color=WALL_HI, lw=0.8, solid_capstyle="round", zorder=4)

    for r, a in ((22, 0.06), (15, 0.1), (9, 0.16)):
        ax.add_patch(plt.Circle(maze.goal, r, color=EXIT, alpha=a, lw=0, zorder=1))
    ax.add_patch(plt.Circle(maze.goal, 5, color=EXIT, lw=0, zorder=5))
    ax.add_patch(plt.Circle(maze.start, 8, fill=False, lw=1.2, ls=(0, (2, 2)), color="#5B6672", zorder=5))
    ax.set_aspect("equal")
    ax.set_xlim(x0 - 6, x1 + 6)
    ax.set_ylim(y1 + 6, y0 - 6)   # inverted: the maze files use screen coordinates
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def success_plot(maze_name, runs, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in ORDER:
        rs = [r for r, _ in runs.get((maze_name, method), [])]
        if not rs:
            continue
        budget = rs[0]["config"]["max_evals"]
        grid = np.linspace(0, budget, 200)
        hits = np.array([r["evals_to_solve"] for r in rs if r["solved"]])
        share = [(hits <= g).sum() / len(rs) for g in grid]
        ax.plot(grid, share, color=COLOURS[method], lw=2.2, label=f"{method} ({len(hits)}/{len(rs)})")
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k"))
    ax.set_xlabel("Evaluations")
    ax.set_ylabel("Runs that have found the exit")
    ax.set_title(f"{maze_name.capitalize()} maze: share of runs solved over time", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(out / f"success_{maze_name}.png", dpi=150)
    plt.close(fig)


def endpoint_plot(maze_name, runs, out):
    maze = load_maze(maze_name)
    panels = []
    for method in ORDER:
        for r, npz in runs.get((maze_name, method), []):
            if npz.exists():
                panels.append((method, r, np.load(npz)["ends"]))
                break
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), squeeze=False)
    for ax, (method, r, ends) in zip(axes[0], panels):
        ax.scatter(ends[:, 0], ends[:, 1], s=1.5, alpha=0.25, color=COLOURS[method], lw=0, zorder=2)
        draw_walls(ax, maze)
        status = f"solved at {r['evals_to_solve']:,}" if r["solved"] else "not solved"
        ax.set_title(f"{method}\n{len(ends):,} robots, {status}", fontsize=10)
    fig.suptitle(f"Where robots ended up: {maze_name} maze (seed {panels[0][1]['config']['seed']})",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / f"endpoints_{maze_name}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()
    runs = load(args.results)
    if not runs:
        print("no results found")
        return
    out = Path(args.figures)
    out.mkdir(parents=True, exist_ok=True)
    summary(runs)
    (out / "summary.md").write_text(summary_markdown(runs))
    for maze_name in sorted({m for m, _ in runs}):
        success_plot(maze_name, runs, out)
        endpoint_plot(maze_name, runs, out)
    print(f"figures saved to {out}/")


if __name__ == "__main__":
    main()
