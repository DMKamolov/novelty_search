"""Build the network viewer: replay saved robots and write one self-contained web page.

    python -m nsmaze.replay --results results --maze hard --out docs/viewer/index.html

By default this picks a novelty run that solved the maze (the median one, so it is
typical, not the luckiest) and a fitness run that did not. Choose runs yourself with
    --robot results/hard_novelty_seed07.json --robot results/hard_fitness_seed03.json

The page has the data built in, so it works opened straight from disk or on GitHub Pages.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .maze import RF_RANGE, load_maze, simulate
from .network import ElmanPopulation
from .search import Config, run

TEMPLATE = Path(__file__).with_name("viewer_template.html")
LABELS = {"novelty": "Novelty search", "fitness": "Fitness-based search",
          "random": "Random selection", "blend": "Blend of fitness and novelty"}


def genome_of(result):
    """The robot to show: the solver if the run solved, else the closest robot at the end."""
    if result.get("best"):
        return result["best"]
    if result.get("solution"):
        return result["solution"]
    # Results from before 'best' was saved: re-run the same settings to recover it.
    print(f"  re-running {result['config']['method']} seed {result['config']['seed']} to recover its best robot...")
    cfg = dict(result["config"], keep_points=False)
    return run(Config(**cfg))[0]["best"]


def record(genome, cfg):
    maze = load_maze(cfg["maze"])
    net = ElmanPopulation(np.array([genome]))
    trace = []
    _, reached, _ = simulate(net, maze, cfg.get("sensors", "fixed"), trace=trace)
    r = lambda v: [round(float(a), 3) for a in v]
    frames = {"x": [], "y": [], "h": [], "inp": [], "hid": [], "out": []}
    solved_step = None
    for i, t in enumerate(trace):
        frames["x"].append(round(float(t["x"][0]), 2))
        frames["y"].append(round(float(t["y"][0]), 2))
        frames["h"].append(round(float(t["heading"][0]), 2))
        if t["done"][0] and solved_step is None:
            solved_step = i
        # The last entry is the final position only; repeat the last network state for it.
        src = t if t["inputs"] is not None else trace[i - 1]
        frames["inp"].append(r(src["inputs"][0]))
        frames["hid"].append(r(src["hidden"][0]))
        frames["out"].append(r(src["outputs"][0]))
    return frames, bool(reached[0]), solved_step, maze


def weights_of(genome):
    net = ElmanPopulation(np.array([genome]))
    r2 = lambda m: [[round(float(v), 3) for v in row] for row in m]
    return {"w_in": r2(net.w_in[0]), "w_ctx": r2(net.w_ctx[0]), "w_out": r2(net.w_out[0]),
            "b_h": [round(float(v), 3) for v in net.b_h[0]], "b_out": [round(float(v), 3) for v in net.b_out[0]]}


def pick(results_dir, maze):
    runs = [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob(f"{maze}_*.json"))]
    novelty = sorted([r for r in runs if r["config"]["method"] == "novelty" and r["solved"]],
                     key=lambda r: r["evals_to_solve"])
    fitness = [r for r in runs if r["config"]["method"] == "fitness" and not r["solved"]]
    if not novelty:
        raise SystemExit("No solved novelty run found for this maze yet.")
    chosen = [novelty[len(novelty) // 2]]
    if fitness:
        chosen.append(fitness[0])
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--maze", default="hard")
    ap.add_argument("--robot", action="append", help="a results JSON to show (use once or twice)")
    ap.add_argument("--out", default="docs/viewer/index.html")
    args = ap.parse_args()

    runs = [json.loads(Path(p).read_text()) for p in args.robot] if args.robot else pick(args.results, args.maze)
    robots, maze = [], None
    for res in runs[:2]:
        cfg = res["config"]
        g = genome_of(res)
        frames, reached, solved_step, maze = record(g, cfg)
        robots.append({
            "method": cfg["method"], "label": LABELS.get(cfg["method"], cfg["method"]),
            "seed": cfg["seed"], "run_solved": res["solved"], "evals_to_solve": res["evals_to_solve"],
            "reached": reached, "solved_step": solved_step, "frames": frames, "weights": weights_of(g),
        })
        status = f"reached the exit at step {solved_step}" if reached else "did not reach the exit"
        print(f"{cfg['method']} seed {cfg['seed']}: replayed robot {status}")
        if res["solved"] and not reached:
            print("  warning: this run was solved, but the replay did not reach the exit "
                  "(tiny floating-point differences); try another run with --robot")

    data = {"maze": {"name": maze.name, "walls": maze.walls.round(2).tolist(),
                     "start": maze.start.tolist(), "goal": maze.goal.tolist()},
            "rf_range": RF_RANGE, "robots": robots}
    html = TEMPLATE.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
