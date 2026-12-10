"""One evolutionary run: a generational GA (Gomes et al. 2015 design) where only the
score changes between methods.

  fitness : 300 - distance from end point to goal              (Lehman & Stanley)
  novelty : mean distance to the k=15 nearest end points in population + archive
  random  : a fresh random number per robot, so parents are picked by chance
  blend   : (1 - w) * fitness + w * novelty, both min-max scaled within the population
            (Cuccu & Gomez 2011; called w here because L&S use rho for novelty)
"""
from dataclasses import dataclass, field, asdict

import numpy as np

from .maze import load_maze, simulate
from .network import ElmanPopulation, n_weights

METHODS = ("fitness", "novelty", "random", "blend")


@dataclass
class Config:
    method: str = "novelty"
    maze: str = "medium"
    seed: int = 0
    pop_size: int = 250             # Lehman & Stanley; Gomes et al. used 200
    max_evals: int = 100_000        # paper went to 250,000
    sensors: str = "fixed"          # "fixed" (as described), "noradar" (no exit sense) or "original" (C++ quirks)
    distance: str = "original"      # "original" = mean |dx|,|dy| as in the C++; or "euclidean"
    # GA (Gomes et al.: tournament, elite of 5, per-gene Gaussian mutation, no crossover)
    elite: int = 5
    tournament: int = 3
    mutation_rate: float = 0.05     # their best range was 0.025-0.1
    mutation_sigma: float = 0.5     # not reported; our assumption
    crossover_rate: float = 0.0     # 0 = Gomes et al.; raise to use uniform crossover
    init_range: float = 1.0
    weight_limit: float = 10.0
    # Novelty (values from the original C++)
    k: int = 15
    archive_threshold: float = 6.0
    archive_floor: float = 0.25
    blend_weight: float = 0.5
    fitness_bias: float = 300.0
    keep_points: bool = False       # store every end point (for the maps); large


def behaviour_distance(a, b, kind):
    """Pairwise distances between end points a (N, 2) and b (M, 2)."""
    diff = a[:, None, :] - b[None, :, :]
    if kind == "euclidean":
        return np.sqrt((diff ** 2).sum(-1))
    return np.abs(diff).mean(-1)          # hist_diff() in the original code


class Archive:
    """Threshold archive exactly as in the released code: once per generation, each robot
    joins if its distance to the single nearest archive point beats the threshold.
    Threshold: x0.95 after 10 generations with no additions (floor 0.25),
    x1.2 if more than four join in one generation."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.threshold = cfg.archive_threshold
        self.points = np.empty((0, 2))
        self.time_out = 0

    def update(self, ends):
        added = 0
        for p in ends:
            if len(self.points) == 0:
                self.points = p[None].copy()
                added += 1
                continue
            nearest = behaviour_distance(p[None], self.points, self.cfg.distance).min()
            if nearest > self.threshold:
                self.points = np.vstack([self.points, p])
                added += 1
        self.time_out = self.time_out + 1 if added == 0 else 0
        if self.time_out == 10:
            self.threshold = max(self.threshold * 0.95, self.cfg.archive_floor)
            self.time_out = 0
        if added > 4:
            self.threshold *= 1.2
        return added


def novelty_scores(ends, archive_points, cfg):
    pool = np.vstack([ends, archive_points]) if len(archive_points) else ends
    d = behaviour_distance(ends, pool, cfg.distance)
    d[np.arange(len(ends)), np.arange(len(ends))] = np.inf   # ignore yourself
    k = min(cfg.k, pool.shape[0] - 1)
    return np.sort(d, axis=1)[:, :k].mean(axis=1)


def minmax(v):
    span = v.max() - v.min()
    return (v - v.min()) / span if span > 0 else np.zeros_like(v)


def run(cfg: Config):
    if cfg.method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    rng = np.random.default_rng(cfg.seed)
    maze = load_maze(cfg.maze)
    n_w = n_weights()
    pop = rng.uniform(-cfg.init_range, cfg.init_range, (cfg.pop_size, n_w))
    archive = Archive(cfg)
    generations = cfg.max_evals // cfg.pop_size

    history = {"evals": [], "best_fitness": [], "archive_size": [], "threshold": []}
    all_ends = []
    solved_at, solution = None, None

    for gen in range(generations):
        ends, reached, _ = simulate(ElmanPopulation(pop), maze, cfg.sensors)

        # `fit` is the objective yardstick, not necessarily the selection signal. It is
        # computed every generation in every method (for the log, and to pick `best`),
        # but it only becomes `score` in the fitness method. `score`, below, is the one
        # number that decides who reproduces, and varying it is the whole experiment.
        # Novelty never reads maze.goal. The goal still reaches a novelty run twice over:
        # through the robot's radar sensors, and through the `reached` stopping check.
        # See tests/test_goal_independence.py.
        dist_goal = np.hypot(*(ends - maze.goal).T)
        fit = np.maximum(cfg.fitness_bias - dist_goal, 0.1)    # floor as in the C++
        evals = (gen + 1) * cfg.pop_size

        if cfg.method in ("novelty", "blend"):
            nov = novelty_scores(ends, archive.points, cfg)
            archive.update(ends)
        if cfg.method == "fitness":
            score = fit
        elif cfg.method == "novelty":
            score = nov
        elif cfg.method == "random":
            score = rng.random(cfg.pop_size)
        else:
            score = (1 - cfg.blend_weight) * minmax(fit) + cfg.blend_weight * minmax(nov)

        history["evals"].append(evals)
        history["best_fitness"].append(float(fit.max()))
        history["archive_size"].append(len(archive.points))
        history["threshold"].append(float(archive.threshold))
        if cfg.keep_points:
            all_ends.append(ends.astype(np.float32))

        best = pop[int(np.argmax(fit))].tolist()   # closest to the goal this generation
        if reached.any():
            first = int(np.argmax(reached))
            solved_at = gen * cfg.pop_size + first + 1
            solution = pop[first].tolist()
            best = solution
            break

        pop = next_generation(pop, score, cfg, rng)

    result = {
        "config": asdict(cfg),
        "solved": solved_at is not None,
        "evals_to_solve": solved_at,
        "evals_used": history["evals"][-1],
        "history": history,
        "solution": solution,
        "best": best,          # solver if solved, else closest robot in the last generation
    }
    points = np.concatenate(all_ends) if all_ends else None
    return result, points


def next_generation(pop, score, cfg, rng):
    n, n_w = pop.shape
    order = np.argsort(-score)
    children = [pop[order[:cfg.elite]]]

    def pick(count):
        contenders = rng.integers(0, n, (count, cfg.tournament))
        winners = contenders[np.arange(count), np.argmax(score[contenders], axis=1)]
        return pop[winners]

    m = n - cfg.elite
    kids = pick(m).copy()
    if cfg.crossover_rate > 0:
        mates = pick(m)
        do = rng.random(m) < cfg.crossover_rate
        mask = (rng.random((m, n_w)) < 0.5) & do[:, None]
        kids = np.where(mask, mates, kids)
    mutate = rng.random((m, n_w)) < cfg.mutation_rate
    kids = kids + mutate * rng.normal(0, cfg.mutation_sigma, (m, n_w))
    children.append(np.clip(kids, -cfg.weight_limit, cfg.weight_limit))
    return np.concatenate(children)
