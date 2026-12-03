"""Run many seeds of each method on a maze and save one JSON per run.

Example (the main experiment):
    python -m nsmaze.experiment --maze medium --methods novelty fitness random --runs 40
    python -m nsmaze.experiment --maze hard   --methods novelty fitness random --runs 40

Runs that already have a results file are skipped, so you can stop and restart.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields
from pathlib import Path

import numpy as np

from .search import METHODS, Config, run


def one(cfg_dict, out_dir):
    cfg = Config(**cfg_dict)
    t = time.time()
    result, points = run(cfg)
    result["seconds"] = round(time.time() - t, 1)
    stem = Path(out_dir) / f"{cfg.maze}_{cfg.method}_seed{cfg.seed:02d}"
    stem.with_suffix(".json").write_text(json.dumps(result))
    if points is not None:
        np.savez_compressed(stem.with_suffix(".npz"), ends=points)
    return cfg.method, cfg.seed, result["solved"], result["evals_to_solve"], result["seconds"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maze", default="medium")
    ap.add_argument("--methods", nargs="+", default=["novelty", "fitness", "random"], choices=METHODS)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--evals", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all cores)")
    ap.add_argument("--keep-points", type=int, default=3,
                    help="save every end point for this many seeds per method (for the maps)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any Config field, e.g. --set sensors=original distance=euclidean")
    args = ap.parse_args()

    overrides = {}
    types = {f.name: f.type for f in fields(Config)}
    for kv in args.set:
        key, value = kv.split("=", 1)
        t = types[key]
        overrides[key] = value.lower() in ("1", "true", "yes") if t is bool else t(value)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for method in args.methods:
        for seed in range(args.first_seed, args.first_seed + args.runs):
            if (out / f"{args.maze}_{method}_seed{seed:02d}.json").exists():
                continue
            cfg = dict(method=method, maze=args.maze, seed=seed, max_evals=args.evals,
                       keep_points=seed < args.first_seed + args.keep_points, **overrides)
            jobs.append(cfg)
    print(f"{len(jobs)} runs to do, writing to {out}/")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, cfg, str(out)) for cfg in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            method, seed, solved, evals, secs = f.result()
            status = f"solved at {evals:,}" if solved else "not solved"
            print(f"[{i}/{len(jobs)}] {method} seed {seed}: {status} ({secs}s)", flush=True)


if __name__ == "__main__":
    main()
