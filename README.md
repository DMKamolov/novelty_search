# Searching without a goal: novelty search in deceptive mazes

A replication of the maze experiment in Lehman & Stanley (2011), *Abandoning Objectives*.
A simulated robot must reach the exit of a maze. Its neural network is evolved by a
genetic algorithm that picks parents in one of four ways:

| Method | What gets rewarded |
|---|---|
| `fitness` | Ending close to the exit: 300 − straight-line distance to the goal |
| `novelty` | Ending somewhere new: mean distance to the 15 nearest end points in the population and archive |
| `random`  | Nothing: every robot gets a random score, so parents are chosen by chance |
| `blend`   | 0.5 × fitness + 0.5 × novelty, both rescaled to 0–1 in the population (Cuccu & Gomez 2011) |

## Setup

Python 3.9+ with numpy and matplotlib:

```
pip install -r requirements.txt
```

## Quick check (a few minutes)

```
python -m nsmaze.experiment --maze hard --methods novelty fitness --runs 3 --evals 40000 --out smoke
python -m nsmaze.plots --results smoke --figures smoke_figures
```

Novelty search usually finds the exit in most of these runs, often within 5,000 to 25,000
evaluations; fitness-based search usually doesn't. A single short run is not a reliable test:
how long novelty search takes varies a lot from run to run, and results for the same seed can
differ slightly between computers.

## The main experiment

```
python -m nsmaze.experiment --maze medium --runs 40
python -m nsmaze.experiment --maze hard   --runs 40
python -m nsmaze.plots
```

This runs novelty, fitness and random, 40 seeds each, 100,000 evaluations per run,
on all CPU cores. Runs stop early once a robot reaches the exit. Each run writes
`results/<maze>_<method>_seedNN.json`; finished runs are skipped if you restart.
Every end point is saved for the first 3 seeds of each method (for the maps).

`plots` prints a table next to the paper's numbers and writes, per maze:

- `figures/success_<maze>.png`: share of runs that have found the exit, by evaluations
- `figures/endpoints_<maze>.png`: where robots ended up (the paper's Figure 4)

Stretch goal, the blend: `python -m nsmaze.experiment --maze hard --methods blend --runs 40`

**Timing.** One generation of 250 robots takes about 0.4 s on one core, so a run that
never solves uses about 3 minutes. Fitness and random runs mostly use the full budget;
novelty runs usually finish much sooner. Expect roughly 4 core-hours per maze.

## Make your own maze

A maze is a plain text file in `mazes/`, named `<name>_maze.txt`:

```
9          <- number of walls
100 100    <- start x y
270        <- starting heading in degrees (0 = right, 90 = down, 270 = up)
100 30     <- exit x y
0 0 200 0  <- one wall per line: x1 y1 x2 y2
...
```

Coordinates are screen-style: x grows to the right, y grows downward. Keep gaps
wider than 16 units so the robot (radius 8) fits through.

Check the drawing, then run it like any other maze:

```
python -m nsmaze.show_maze trap
python -m nsmaze.experiment --maze trap --runs 10 --evals 20000 --out results_trap
python -m nsmaze.plots --results results_trap --figures figures_trap
python -m nsmaze.replay --results results_trap --maze trap --out figures_trap/viewer.html
```

`mazes/trap_maze.txt` is an example: the robot starts inside a box facing the exit,
and the only way out is a small gap at the bottom, pointing away from it.

## Maze playground (in the browser)

`docs/playground/index.html` lets visitors move, draw and erase walls, then race two
methods live in the browser. It contains a JavaScript copy of the simulator, network,
GA and novelty archive, so it works on GitHub Pages with no Python. "Copy maze file" exports
a maze in the same format as `mazes/*.txt`, and "Load maze file" imports one.

The JavaScript copy was checked against the Python code: given the same robots, end
positions agree to about 12 decimal places for most robots (wilder ones drift apart late in
their run from tiny rounding differences). It uses its own random numbers, so a seed in the
browser does not give the same run as that seed in Python. Fitness there is 400 minus the
distance (not 300) so scores stay positive in bigger home-made mazes; selection only uses
the ranking, so this makes no difference to the search.

## Network viewer (for the website)

After the main runs, build a page that replays two evolved robots side by side, with a live
drawing of each robot's network:

```
python -m nsmaze.replay --results results --maze hard --out docs/viewer/index.html
```

By default it shows a typical novelty run that solved the maze (the median one) next to a
fitness run that did not. Pick runs yourself with `--robot results/hard_novelty_seed07.json
--robot results/hard_fitness_seed03.json`. The page has its data built in, so it opens
straight from disk and works on GitHub Pages from the `docs/` folder.

## Project page (GitHub Pages)

The `docs/` folder is the project's website, built by GitHub Pages with Jekyll:

- `docs/index.md`: the write-up page
- `docs/viewer/index.html`: the network viewer (made by `nsmaze.replay`)
- `docs/figures/`: figures and the results table (made by `nsmaze.plots --figures docs/figures`)

To publish: Settings → Pages → Deploy from a branch → `main`, folder `/docs`.

## Changing settings

Any setting in `Config` (in `nsmaze/search.py`) can be changed from the command line.
Use a different `--out` folder for each variant so results don't mix:

```
python -m nsmaze.experiment --maze hard --out results_euclid --set distance=euclidean
python -m nsmaze.experiment --maze hard --out results_orig   --set sensors=original
python -m nsmaze.experiment --maze hard --out results_xover  --set crossover_rate=0.5
```

## Design choices and where they come from

| Setting | Value | Source |
|---|---|---|
| Mazes | `mazes/medium_maze.txt`, `mazes/hard_maze.txt` | Original files from Lehman's Novelty Search C++ |
| Time limit | 400 timesteps | L&S 2008; original code |
| Success | ending within 5 units of the goal | L&S 2011; original code |
| Fitness | 300 − distance to goal (minimum 0.1) | L&S 2008; original code |
| Behaviour | final (x, y) position | L&S 2011 |
| Behaviour distance | mean of \|dx\| and \|dy\| (default) or Euclidean | Original code (the 2011 paper says squared Euclidean) |
| k nearest neighbours | 15 | L&S 2008, 2011; original code |
| Archive | once per generation, a robot joins if its distance to the nearest archive point > threshold; threshold starts at 6.0, ×0.95 after 10 generations with no additions (floor 0.25), ×1.2 if more than 4 join | Original code (L&S 2011 Table 1 gives 6.0) |
| Robot | radius 8; rangefinders reach 100 at −90°, −45°, 0°, 45°, 90°, 180°; four 90° radar slices towards the goal | Original code |
| Movement | each step the two outputs change turning rate and speed by (output − 0.5); both capped at ±3 | Original code |
| Network | Elman recurrent net, 10 inputs, 10 hidden (tanh), 2 sigmoid outputs, 232 weights | Gomes et al. 2015 (activation functions are our choice) |
| GA | generational; tournament of 3; elite of 5; per-gene Gaussian mutation at rate 0.05; no crossover | Gomes et al. 2015 (tournament size and mutation σ = 0.5 are not reported; our choice) |
| Population | 250 | L&S 2011 (Gomes et al. used 200) |
| Budget | 100,000 evaluations (paper: 250,000) | Reduced for time; reported as a difference |

### Two differences from the original code worth knowing about

The papers describe six rangefinders and four radar sensors. The released C++ code
does something slightly different, and `--set sensors=original` reproduces it:

1. The radar values are written over the rear rangefinder, so the robot only has five
   working rangefinders, and one network input is never set.
2. The angle function returns values between −90° and 270°, but the front radar slice
   is defined as 315°–405°, so the front radar never fires. In total, for 134° of the
   360° around the robot (including straight ahead) no radar responds.

The default (`sensors=fixed`) follows the papers. Comparing the two is a small
replication finding in its own right.

The original evolved networks with NEAT (rtNEAT, steady-state). This project evolves
only the weights of a fixed network, following Gomes et al. (2015), who found no
significant difference between the two for novelty search.

## Credits

The maze files come from Joel Lehman's Novelty Search C++
(https://github.com/jal278/novelty-search-cpp), released under GPL v2. The simulator
here is a Python port of its maze code.

Lehman, J. & Stanley, K. O. (2008). Exploiting open-endedness to solve problems through the search for novelty. ALIFE XI.
Lehman, J. & Stanley, K. O. (2011). Abandoning objectives: Evolution through the search for novelty alone. Evolutionary Computation 19(2).
Gomes, J., Mariano, P. & Christensen, A. L. (2015). Devising effective novelty search algorithms: A comprehensive empirical study. GECCO.
Cuccu, G. & Gomez, F. (2011). When novelty is not enough. EvoApplications.
