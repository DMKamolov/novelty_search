"""Draw a maze file so you can check it before running any robots.

    python -m nsmaze.show_maze trap            # opens a window
    python -m nsmaze.show_maze trap --save trap.png

Draws the walls, the start (circle, robot-sized), the starting heading (arrow),
the exit (star) and the 5-unit circle a robot must reach. Also warns about gaps
too narrow for the robot (diameter 16) to fit through.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from .maze import GOAL_RADIUS, RADIUS, _wall_distance, load_maze


def check(maze):
    """Simple sanity checks; returns a list of warnings."""
    warnings = []
    for name, p in (("start", maze.start), ("exit", maze.goal)):
        d = _wall_distance(np.array([p[0]]), np.array([p[1]]), maze.walls).min()
        if d < RADIUS:
            warnings.append(f"the {name} is only {d:.1f} units from a wall; the robot (radius {RADIUS:g}) "
                            "would overlap it" + (" and could never move" if name == "start" else ""))
    return warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("maze", help="a name like 'trap' (reads mazes/trap_maze.txt) or a path")
    ap.add_argument("--save", help="save to this image file instead of opening a window")
    args = ap.parse_args()

    maze = load_maze(args.maze)
    fig, ax = plt.subplots(figsize=(6, 6))
    for x1, y1, x2, y2 in maze.walls:
        ax.plot([x1, x2], [y1, y2], color="black", lw=2.5, solid_capstyle="round")
    ax.add_patch(plt.Circle(maze.start, RADIUS, fill=False, lw=1.5))
    h = np.deg2rad(maze.heading)
    ax.annotate("", xy=maze.start + 20 * np.array([np.cos(h), np.sin(h)]), xytext=maze.start,
                arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.add_patch(plt.Circle(maze.goal, GOAL_RADIUS, color="gold", alpha=0.5))
    ax.plot(*maze.goal, marker="*", ms=16, color="gold", mec="black")
    ax.set_aspect("equal")
    ax.invert_yaxis()                     # screen coordinates: y grows downward
    ax.grid(alpha=0.3)
    ax.set_title(f"{maze.name}: {len(maze.walls)} walls, start ({maze.start[0]:g}, {maze.start[1]:g}), exit ({maze.goal[0]:g}, {maze.goal[1]:g})")

    for w in check(maze):
        print("warning:", w)
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print("saved", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
