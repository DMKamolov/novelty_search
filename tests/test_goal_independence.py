"""Novelty search's selection signal never reads the exit's coordinates.

This is the central claim of the method, so it is worth demonstrating rather than
asserting. Each test runs a short search twice with the exit in two different places
and compares every end point, generation for generation.

  test_novelty_ignores_the_goal      radar off, novelty  -> identical runs
  test_fitness_depends_on_the_goal   radar off, fitness  -> different runs
  test_radar_leaks_the_goal          radar on,  novelty  -> different runs

The second shows the comparison can detect a difference at all. The third shows where
the goal still gets into a novelty run: four of the robot's ten inputs point at it.

Run directly:  python tests/test_goal_independence.py
Or with pytest: pytest tests/
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nsmaze import search
from nsmaze.maze import load_maze
from nsmaze.search import Config

MAZE = "hard"
MOVED_GOAL = (170.0, 30.0)   # a different corner of the same maze
POP = 30
EVALS = 300                  # 10 generations: enough to diverge, fast enough for a test


def end_points(method, sensors, goal=None, seed=0):
    """Run a short search, optionally with the exit moved, and return every end point."""
    maze = load_maze(MAZE)
    if goal is not None:
        maze = replace(maze, goal=np.asarray(goal, dtype=float))

    cfg = Config(method=method, maze=MAZE, seed=seed, pop_size=POP,
                 max_evals=EVALS, sensors=sensors, keep_points=True)

    original = search.load_maze           # run() loads by name; hand it our modified maze
    search.load_maze = lambda name: maze
    try:
        result, points = search.run(cfg)
    finally:
        search.load_maze = original

    if result["solved"]:
        raise AssertionError(
            f"a {method}/{sensors} run solved the maze inside {EVALS} evaluations, so the "
            "two runs stopped at different generations and cannot be compared; "
            "pick another seed or move MOVED_GOAL"
        )
    return points


def identical(a, b):
    return a.shape == b.shape and np.array_equal(a, b)


def test_novelty_ignores_the_goal():
    """Nothing a novelty run does depends on where the exit is."""
    here = end_points("novelty", "noradar")
    there = end_points("novelty", "noradar", goal=MOVED_GOAL)
    assert identical(here, there), (
        "moving the exit changed a novelty run: the selection signal is reading the goal"
    )


def test_fitness_depends_on_the_goal():
    """The same move changes a fitness run, so the comparison above is not vacuous."""
    here = end_points("fitness", "noradar")
    there = end_points("fitness", "noradar", goal=MOVED_GOAL)
    assert not identical(here, there), (
        "moving the exit left a fitness run unchanged, which cannot be right"
    )


def test_radar_leaks_the_goal_into_a_novelty_run():
    """The score never reads the goal, but the robot's radar sensors do."""
    here = end_points("novelty", "fixed")
    there = end_points("novelty", "fixed", goal=MOVED_GOAL)
    assert not identical(here, there), (
        "with the radar on, the robot should still notice the exit moved"
    )


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print(f"ok   {name}")
    print("\nNovelty's selection signal is blind to the exit. The robot's radar is not.")
