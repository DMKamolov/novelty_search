"""Figures explaining the robot's sensors and its momentum.

Everything is computed from nsmaze.maze, so the pictures cannot drift away from
the simulator: the rays are drawn at the angles the code uses and stop at the
distances the code returns.

The maze files use screen coordinates (y increases downward), so these axes are
inverted to match plots.draw_walls, and a negative relative angle renders as the
robot's left.

    python -m nsmaze.figures_robot --out docs/figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import numpy as np

from .maze import (RADIUS, RF_RANGE, RF_ANGLES, RADAR_START, RADAR_END,
                   MAX_SPEED, MAX_ANG_VEL, load_maze, _rangefinders, _radar)
from .plots import draw_walls

BODY, RAY, RAY_DIM, LIT, DIM, TEXT = "#0072B2", "#D55E00", "#B9C0C7", "#009E73", "#EDF0F2", "#263238"
RF_NAMES = ["left", "front-left", "front", "front-right", "right", "behind"]
RADAR_NAMES = ["front", "right", "behind", "left"]


def sensor_figure(maze, pos, heading, out):
    x, y, h = np.array([pos[0]]), np.array([pos[1]]), np.array([float(heading)])
    dist = _rangefinders(x, y, h, maze.walls)[0]
    radar = _radar(x, y, h, maze.goal, "fixed")[0]
    fa = np.deg2rad(heading)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))

    # ---------------- Panel A: rangefinders, in the maze ----------------
    ax = axes[0]
    draw_walls(ax, maze)
    rays = []
    for ang, d, name in zip(RF_ANGLES, dist, RF_NAMES):
        a = np.deg2rad(heading + ang)
        ux, uy = float(np.cos(a)), float(np.sin(a))
        hit = d < RF_RANGE - 1e-9
        ax.plot([pos[0], pos[0] + ux * d], [pos[1], pos[1] + uy * d],
                color=RAY if hit else RAY_DIM, lw=2.0 if hit else 1.3,
                ls="-" if hit else (0, (4, 3)), zorder=6)
        if hit:
            ax.plot([pos[0] + ux * d], [pos[1] + uy * d], "o", ms=5, color=RAY, zorder=7)
        rays.append([ux, uy, float(d), max(float(d) + 17.0, 42.0), name, float(ang), hit])

    # Push labels outward until no two sit closer than MIN_GAP units apart.
    MIN_GAP = 64.0
    for _ in range(80):
        moved = False
        for i in range(len(rays)):
            for j in range(i + 1, len(rays)):
                ui, vi, _, ri, *_ = rays[i]
                uj, vj, _, rj, *_ = rays[j]
                if np.hypot(ui * ri - uj * rj, vi * ri - vj * rj) < MIN_GAP:
                    rays[max(i, j, key=lambda k: rays[k][3])][3] += 6.0
                    moved = True
        if not moved:
            break

    for ux, uy, d, lr, name, ang, hit in rays:
        lx, ly = pos[0] + ux * lr, pos[1] + uy * lr
        ax.plot([pos[0] + ux * d, lx], [pos[1] + uy * d, ly],
                color="#C9CFD6", lw=0.7, zorder=7)
        ax.annotate(f"{name} ({ang:+.0f}\u00b0)\n{d / RF_RANGE:.2f}", (lx, ly),
                    ha="center", va="center", fontsize=8.2, color=TEXT, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DDE2E6", lw=0.7, alpha=0.96))

    gl = float(np.hypot(maze.goal[0] - pos[0], maze.goal[1] - pos[1]))

    ax.add_patch(plt.Circle(pos, RADIUS, facecolor=BODY, edgecolor="white", lw=1.6, zorder=9))
    ax.annotate("", xy=(pos[0] + np.cos(fa) * 30, pos[1] + np.sin(fa) * 30), xytext=pos,
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2.2), zorder=10)

    pad = RF_RANGE * 1.30
    ax.set_xlim(pos[0] - pad, pos[0] + pad)
    ax.set_ylim(pos[1] + pad, pos[1] - pad)          # inverted, as in plots.draw_walls
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Six rangefinders\ndistance to the nearest wall, divided by 100",
                 fontsize=10.5, color=TEXT)

    # ---------------- Panel B: radar quadrants ----------------
    ax = axes[1]
    R = 100.0
    for i, (s, e) in enumerate(zip(RADAR_START, RADAR_END)):
        lit = radar[i] > 0.5
        ax.add_patch(Wedge((0, 0), R, heading + s, heading + e,
                           facecolor=LIT if lit else DIM, edgecolor="white", lw=2.0, zorder=1))
        mid = np.deg2rad(heading + (s + e) / 2)
        ax.text(np.cos(mid) * R * 0.60, np.sin(mid) * R * 0.60,
                f"{RADAR_NAMES[i]}\n{radar[i]:.0f}", ha="center", va="center",
                fontsize=10, color="white" if lit else TEXT,
                fontweight="bold" if lit else "normal", zorder=3)
    ax.add_patch(plt.Circle((0, 0), RADIUS, facecolor=BODY, edgecolor="white", lw=1.6, zorder=4))
    ax.annotate("", xy=(np.cos(fa) * 32, np.sin(fa) * 32), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2.2), zorder=5)
    ax.text(np.cos(fa) * R * 1.12, np.sin(fa) * R * 1.12, "facing",
            ha="center", va="center", fontsize=8.5, color=TEXT)
    ax.text(0, R * 1.3,
            f"the exit is {gl:.0f} units away, inside the lit slice\n"
            "the robot is told the slice, never the distance",
            ha="center", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(-R * 1.32, R * 1.42); ax.set_ylim(R * 1.56, -R * 1.3)   # inverted
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Four radar slices\nthe one holding the exit reads 1, the rest read 0",
                 fontsize=10.5, color=TEXT)

    fig.tight_layout()
    fig.savefig(Path(out) / "robot_sensors.png", dpi=150, facecolor="white")
    plt.close(fig)
    return dist, radar


def momentum_figure(out, on_steps=12, steps=26):
    """Speed under a constant full output, then a constant zero output.

    Turning follows exactly the same curve: both start at 0, both move by
    (output - 0.5) per step, and both caps happen to be 3.
    """
    v, series = 0.0, []
    for t in range(steps):
        v = float(np.clip(v + ((1.0 if t < on_steps else 0.0) - 0.5), -MAX_SPEED, MAX_SPEED))
        series.append(v)
    ts = np.arange(1, steps + 1)

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.axhspan(0, MAX_SPEED, color="#F3F7FA", zorder=0)
    ax.axhspan(-MAX_SPEED, 0, color="#FBF3EE", zorder=0)
    ax.plot(ts, series, lw=2.6, color=BODY, zorder=3)

    reach = int(np.argmax(np.array(series) >= MAX_SPEED)) + 1
    ax.plot([reach], [MAX_SPEED], "o", ms=7, color=BODY, zorder=4)
    ax.annotate(f"{reach} steps at full output\nto reach the cap of {MAX_SPEED:g}",
                (reach, MAX_SPEED), textcoords="offset points", xytext=(10, -34),
                fontsize=8.5, color=TEXT,
                arrowprops=dict(arrowstyle="-", color="#9AA3AB", lw=0.9))

    zero = next(i for i in range(on_steps, steps) if series[i] <= 0) + 1
    ax.plot([zero], [0], "o", ms=7, color=RAY, zorder=4)
    ax.annotate("passes zero and\nstarts reversing", (zero, 0),
                textcoords="offset points", xytext=(18, 30), fontsize=8.5, color=RAY,
                arrowprops=dict(arrowstyle="-", color="#9AA3AB", lw=0.9))

    ax.axhline(MAX_SPEED, color=TEXT, lw=0.9, ls=(0, (4, 3)), zorder=2)
    ax.axhline(0, color="#AEB6BD", lw=1.0, zorder=2)
    ax.axvline(on_steps + 0.5, color="#9AA3AB", lw=0.9, ls=(0, (2, 2)), zorder=2)
    ax.text(on_steps / 2 + 0.5, 3.35, "output 1.0  (full on)", ha="center", fontsize=9, color=TEXT)
    ax.text((on_steps + steps) / 2 + 0.5, 3.35, "output 0.0  (full off)", ha="center", fontsize=9, color=TEXT)

    ax.set_xlabel("timestep")
    ax.set_ylabel("speed (units/step)")
    ax.set_xlim(1, steps); ax.set_ylim(-3.4, 3.9)
    ax.set_title("An output does not set the speed, it changes it by (output - 0.5)\n"
                 "turning behaves identically: same start, same step, same cap of 3",
                 fontsize=10.5, color=TEXT)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(out) / "robot_momentum.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maze", default="hard")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--at", nargs=2, type=float, default=None)
    ap.add_argument("--heading", type=float, default=None)
    a = ap.parse_args()

    maze = load_maze(a.maze)
    pos = tuple(a.at) if a.at else tuple(float(v) for v in maze.start)
    heading = a.heading if a.heading is not None else float(maze.heading)
    Path(a.out).mkdir(parents=True, exist_ok=True)

    dist, radar = sensor_figure(maze, pos, heading, a.out)
    momentum_figure(a.out)
    print(f"maze={a.maze} pos={pos} heading={heading}")
    for name, ang, d in zip(RF_NAMES, RF_ANGLES, dist):
        print(f"  {name:>12} {ang:+7.1f}deg  dist {d:6.2f}  input {d / RF_RANGE:.2f}")
    print("  radar:", {n: int(v) for n, v in zip(RADAR_NAMES, radar)})


if __name__ == "__main__":
    main()
