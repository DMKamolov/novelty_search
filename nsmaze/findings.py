"""The numbers behind the Results section: how far each method got, and how far apart
its robots ended up.

The summary table says which methods solved the maze. This says *why*, by asking two
questions of the saved runs:

  How close did each method ever get?   max best-fitness over a run, turned back into
                                        a distance (300 - fitness). Its spread across
                                        runs says whether the method keeps finding the
                                        same place or different ones.
  Where did the robots end up?          median distance from an end point to the goal,
                                        and the spread of end points, read from the
                                        .npz files saved for the first few seeds.

    python -m nsmaze.findings
    python -m nsmaze.findings --results results --maze hard
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .maze import load_maze
from .search import METHODS

FITNESS_BIAS = 300.0      # fitness = FITNESS_BIAS - distance to goal; see search.py
GOAL_RADIUS = 5.0


def per_method(results, maze, method):
    """Read every saved run of one method on one maze."""
    runs = [json.loads(p.read_text()) for p in sorted(results.glob(f"{maze}_{method}_seed*.json"))]
    if not runs:
        return None
    peak = np.array([max(r["history"]["best_fitness"]) for r in runs])
    return {
        "runs": len(runs),
        "solved": sum(r["solved"] for r in runs),
        "closest": FITNESS_BIAS - peak.max(),      # best any run ever managed
        "typical_closest": FITNESS_BIAS - peak.mean(),
        "spread": peak.std(),                      # ~0 means every run ended up the same place
        "archive": runs[0]["history"]["archive_size"][-1],
        "threshold": runs[0]["history"]["threshold"][-1],
    }


def endpoints(results, maze, method, goal):
    """End points of every robot evaluated, for the seeds saved with --keep-points."""
    files = sorted(results.glob(f"{maze}_{method}_seed*.npz"))
    if not files:
        return None
    ends = np.concatenate([np.load(f)["ends"] for f in files])
    return {
        "n": len(ends),
        "median_to_goal": float(np.median(np.hypot(*(ends - goal).T))),
        "sd_x": float(ends[:, 0].std()),
        "sd_y": float(ends[:, 1].std()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--maze", nargs="+", default=["hard", "medium"])
    args = ap.parse_args()
    results = Path(args.results)

    for maze in args.maze:
        goal = load_maze(maze).goal
        print(f"\n{maze} maze, goal at ({goal[0]:.0f}, {goal[1]:.0f}), "
              f"solved means ending within {GOAL_RADIUS:.0f} units\n")
        print(f"  {'method':9s} {'solved':>7s} {'closest ever':>13s} {'spread':>8s} "
              f"{'median end':>11s} {'end spread':>12s}")
        for method in METHODS:
            s = per_method(results, maze, method)
            if s is None:
                continue
            e = endpoints(results, maze, method, goal)
            end = f"{e['median_to_goal']:9.1f}  " if e else f"{'-':>9s}  "
            spread = f"{e['sd_x']:5.1f},{e['sd_y']:5.1f}" if e else f"{'-':>11s}"
            print(f"  {method:9s} {s['solved']:3d}/{s['runs']:<3d} {s['closest']:12.1f} "
                  f"{s['spread']:8.1f} {end}{spread}")
        n = per_method(results, maze, "novelty")
        if n:
            print(f"\n  novelty archive after one run: {n['archive']} points, "
                  f"threshold {n['threshold']:.2f} (started at 6.0)")

    print("\n  closest ever  how near the goal the single best robot of any run got, in units")
    print("  spread        standard deviation of each run's best result; near zero means every")
    print("                run converged on the same place")
    print("  median end    half of all robots ended further from the goal than this")
    print("  end spread    standard deviation of end points, x and y\n")


if __name__ == "__main__":
    main()
