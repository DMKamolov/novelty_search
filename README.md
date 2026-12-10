# Searching without a goal

Here I aim to explore Lehman and Stanley's (2011) novelty search experiment. In the experiement, a simulated robot has to find the exit of a maze. Its brain is a small neural network that turns sensor readings into steering, and the network's weights are evolved, where each generation
some robots are picked as parents and copied, with small random changes, to make the next generation. All three methods run that same loop and differ only in which robots get picked:

  1. the ones that end closest to the exit
  2. the ones that end somewhere no robot has ended before
  3. ones picked at random

The challenge is to test which one escapes the traps, meaning finds the exit of a maze.

To try the robots out please refer to the two links below. However, I highly suggest that you read through this file before to understand what I am recreating with a different approach and how I am stress-testing the conclusions of researchers.

   1. **[Maze playground](https://diyor.me/novelty_search/playground/)** (edit the walls and race the methods in your browser)
   2. **[Network viewer](https://diyor.me/novelty_search/viewer/)** (check out the moves of a robot and where its network decide to where to go)

## Evolutionary computing in brief

A **genetic algorithm (GA)** is a way of finding a good
solution to a problem by trial and error, repeated on a large scale. Rather than working out
the right answer in advance, you keep a big batch of possible answers, test every one of them,
discard the worst, make fresh copies of the best with small random changes, and test again.
Repeat a few hundred times and the batch drifts towards answers that score well, although
nothing in the method understands the problem it is solving.

Many of the behaviours derived from GA comes directly from the process of evolution in nature. Taken from our own way of life, this process boils  down  to different  individuals  competing  for the same resources in the environment. Obviously, some are better than others. Those that are better, therefore, are more likely to survive and propagate their genetic material.

For reference please check out the following materials, which I personally found useful when learning about GAs: 

   1. [What is a Genetic Algorithm?](https://www.cs.cmu.edu/Groups/AI/util/html/faqs/ai/genetic/part2/faq-doc-2.html)
   2. [Free MIT course on GAs](https://learn.mit.edu/video/10806/lecture-13-learning-genetic-algorithms?playlist=10792)

### The vocabulary

Vocabulary list you can refer to while exploring the file. 

| Term | Where it comes from | In this project |
|---|---|---|
| Evolution | how living things change over many generations | The outer loop: score a population of robots, then build the next one from the best scorers |
| Individual | one living thing | One robot |
| Genome | the genetic instructions carried inside a living thing | The 232 numbers that are the weights of that robot's network |
| Population | all the living things of one kind alive at one time | The 250 robots scored in one generation |
| Generation | one round of parents producing offspring | One cycle: score all 250 robots, then build 250 replacements |
| Fitness | how well a living thing survives and reproduces | The objective score: 300 − the distance from a robot's end point to the exit. Computed in every run, but it only decides parents in the fitness method (`fit` in `search.py`) |
| Selection signal |the thing this project varies | The number that actually decides which robots become parents: fitness, novelty, a random number or a blend (`score` in `search.py`) |
| Selection | choosing which ones are allowed to reproduce | Tournament of 3: pick three robots at random, the best scorer becomes a parent |
| Parent | a living thing that reproduces | A robot chosen to be copied into the next generation |
| Child | offspring | A copy of a parent with small random changes |
| Mutation | a random change in the genetic instructions | Each weight has a 5% chance of a small Gaussian change |
| Crossover | how two parents' genetic instructions combine in their offspring | Not used here, following Gomes et al. (2015); tested as an extra condition if time allows |
| Elitism | an engineering addition | The 5 best robots carry over to the next generation unchanged |


## Motivation

In an earlier project I evolved Prisoner's Dilemma strategies, where each individual was a 70-letter string of C's and D's — a lookup table giving the strategy's move for every possible history of the last three games. I scored each strategy by its average points per round against eight fixed opponents, and built each new generation by copying the best scorers with small random changes. The evolved strategies beat TIT FOR TAT in 38 of 40 runs, but only by exploiting quirks of those eight opponents. Dropped into a new environment, they beat it in just 3 of 40.


That project taught me to question a fitness function. This is where I discovered Lehman and Stanley. When I went through their article I thought that they are after something sharper. **Deception**, where even a reasonable, correctly specified objective actively points away from the solution, as in a maze whose exit can only be reached by first walking away from it.

A quote from their paper explains that "sometimes pursuing what appears to be a reasonable objective produces an unreasonable objective function." Novelty search is the most interesting proposed response to that. It stops rewarding progress towards the goal and rewards doing something new instead.

So the question I am testing is not whether novelty search is better than fitness-based search. The authors explicitly disown that quote (Section 9.1: "we would be remiss if the reader infers a message that novelty search is 'better' than objective-based search"). The question is **when** abandoning the objective helps, and where it stops helping.


### Where each part lives in the code

| GA part | In this project | Code |
|---|---|---|
| Individual | The 232 weights of one robot's neural network | `nsmaze/network.py` |
| Population | 250 robots per generation | `nsmaze/search.py` (`run`) |
| Evaluation | Drive each robot through the maze for 400 steps and record where it stops | `nsmaze/maze.py` (`simulate`) |
| Score | Fitness, novelty, a random number, or a blend (see below) | `nsmaze/search.py` (`run`, `novelty_scores`) |
| Selection | Tournament of 3: pick three robots at random, the best scorer becomes a parent | `nsmaze/search.py` (`next_generation`) |
| Variation | Each weight has a 5% chance of a small random (Gaussian) change | `nsmaze/search.py` (`next_generation`) |
| Replacement | The 5 best robots carry over unchanged (elitism); children fill the rest | `nsmaze/search.py` (`next_generation`) |
| Stopping | A robot reaches the exit, or the budget of 100,000 robots runs out | `nsmaze/search.py` (`run`) |

The only thing that changes between the methods compared here is the score. 

## Area of application and technique

**Area:** robot control in a deceptive environment. A simulated robot must find the exit of a maze using only its sensors.

**Technique:** neuroevolution, meaning evolving the weights of a small neural network that drives the robot. Only the way parents are chosen changes between methods:

| Method | What gets rewarded | Why it is in the project |
|---|---|---|
| Fitness-based search | Ending close to the exit | The standard GA I already know |
| Novelty search | Ending somewhere few robots have ended before | The new technique I am testing: can it escape the dead ends? |
| Random selection | Nothing: every robot gets a random score, so parents are picked by chance | If novelty search only wins by adding randomness, this would do just as well |
| Blend (stretch) | Half fitness, half novelty | Cuccu and Gomez (2011) found a mix can beat both pure methods |

This combines a technique I have worked with (a genetic algorithm with selection and mutation) with a new one (novelty search, including its archive of past behaviours). If time allows, I will add a fourth, hybrid method from Cuccu and Gomez (2011): each robot's score is a blend, (1 − w) × fitness + w × novelty, with both scores first rescaled to 0–1 within the population. They found blends between w = 0.4 and 0.9 beat both pure methods on their task. Gomes et al. (2015) found an equal 50/50 blend among the best ways to combine the two in mazes, so I will use w = 0.5.

## The task: mazes and robot

I use the two mazes from the original study, taken directly from [Lehman's released code](https://github.com/jal278/novelty-search-cpp), which is permissible to reproduce under its General Public Licence (GPL 2.0).

![The medium and hard mazes, with the start and the exit marked](docs/figures/mazes.png)

| Maze | Size (units) | Start → goal | Why it is deceptive |
|---|---|---|---|
| Medium | about 290 × 130 | (30, 22) → (270, 100) | Dead ends lead close to the goal; to beat them the robot must weave through a harder path |
| Hard | about 190 × 200 | (36, 184) → (31, 20) | A dead end sits just below the goal; the real route first leads away from it |

The hard maze is reused by later studies such as Gomes et al. (2015), who add five more mazes (Zigzag, Star, Subset, Multi and Open), so these are the standard starting point for this kind of experiment.

**The robot** is a circle of radius 8 with two kinds of sensor:

- Six rangefinders measure the distance to the nearest wall, up to 100 units, pointing left, front-left, front, front-right, right and behind.
- Four radar sensors split the space around the robot into 90° slices and fire in the slice facing the goal. They act as a compass: direction only, not distance.

Every reading is scaled to a number between 0 and 1 before it reaches the network. A
rangefinder reports its distance divided by 100, so a wall 30 units away reads 0.30 and a ray
that finds nothing within 100 units reads exactly 1.00: high means clear, low means close. A
radar sensor reports 1 if the exit lies in its slice and 0 if it does not, so exactly one of
the four is ever lit.

Here is the robot standing at the start of the hard maze, facing right, with the ten numbers
its network receives. The rays are drawn at the angles the simulator uses and stop
where the simulator says they stop.

![The robot's ten sensor inputs at the start of the hard maze](docs/figures/robot_sensors.png)

Notice what the robot is not told. It does not know how far away the exit is, that the
corridor it is in might be a dead end, or that the wall on its left is the one standing
between it and the exit. The radar says "leftish" and nothing more, which is what makes these
mazes deceptive: a robot can drive toward that signal all the way into a trap.


**What "ending close to the exit" means.** Each robot gets 400 timesteps. Only where it is at the end counts. "Close" is the straight-line distance from that final point to the goal, ignoring walls. A robot that comes within 5 units of the goal counts as solving the maze; it then freezes in place for its remaining timesteps, so its end point is also the point where it solved. The run stops at the end of that generation.

Ignoring walls is exactly what makes the maze deceptive. A robot stuck in the dead end below the goal in the hard maze is close as the crow flies, so fitness rewards it, even though it can never get out that way.

### How each method scores a robot

Fitness and novelty read the same raw measurement — the robot's final position — and differ only in what they compare it against. Fitness rewards being close to the goal:

```math
\text{fitness} = 300 - d(\text{end point}, \text{goal})
```

The constant 300 keeps every score positive (the code also sets a minimum of 0.1). A robot that ends 40 units from the goal scores 260; one that reaches the goal scores about 295.

**Novelty** rewards ending somewhere new, and never looks at the goal. A robot's behaviour is its end point (x, y). Its novelty is the average distance to the 15 nearest end points among the current population and an archive of earlier robots:

```math
\text{novelty}(x) = \frac{1}{15} \sum_{i=1}^{15} \text{dist}(x, \mu_i)
```

where μ<sub>i</sub> is the i-th nearest end point. A small example: if 249 robots end in the same dead end and one ends in an unexplored corridor, that one gets by far the highest novelty score, even if it is further from the exit. The goal is only checked to see whether a run has succeeded.

**The archive** is the memory of where search has already been. Once per generation, each robot joins it if its end point is further than a threshold from the nearest point already stored. The threshold starts at 6.0 and adjusts itself so the archive grows steadily. It drops 5% after 10 generations with no additions (never below 0.25) and rises 20% if more than four robots join in one generation.

<!-- DRAFT (prepared with AI help): rewrite in your own words before submitting. -->
**Where the goal still gets in.** "Novelty ignores the objective" is a claim about the *selection signal*, not about the whole experiment. The exit reaches a novelty run in three other places:

1. **The stopping check.** Something has to notice when a robot has reached the exit, or the run never ends. It reads the population; it never changes who reproduces.
2. **The radar sensors.** Four of the network's ten inputs fire in the slice facing the exit, so the robot is told roughly where the goal lies even though its score never is. `--set sensors=noradar` removes it.
3. **The choice of behaviour.** Using the final (x, y) is a decision made by someone who knew this was a navigation task. But it says *position matters*, not *position (31, 20) matters*: the algorithm gets the vocabulary, not the answer.

`tests/test_goal_independence.py` measures the first two. With the radar off a novelty run is identical wherever the exit is placed and a fitness run is not; with the radar on, the novelty run changes too.

**Random selection** gives every robot a fresh random score, so parents are chosen by chance.

**The blend** (stretch) rescales fitness and novelty to 0–1 within each generation and adds them: score = (1 − w) × fitness + w × novelty, with w = 0.5. I call the weight w because Lehman and Stanley already use ρ for the novelty score.

## Type of adventure

Research computing, as a replication study, I take a published experiment, rebuild it, and check whether its main finding holds in my version. Where my results differ from the paper, I will explain the likely reasons, such as my simpler network, a smaller budget or plain randomness.

The website adds an applied and creative side, by making it something testable for the audience.

## Research questions and hypotheses

1. **Under what conditions does novelty search beat fitness-based search in a deceptive maze?** Not whether it is the better method in general, which the authors disown, but how large the gap is here and what it costs.
2. **Is the advantage smaller when the maze is less deceptive?**
3. **Where do the robots actually go?**
4. **Is novelty search just random search?**
   - The paper's random baseline solved the medium maze in 21 of 40 runs and the hard maze in only 4 of 40. If novelty search clearly beats random selection, its advantage is not just added randomness.
5. **If time allows, I will also test if blending novelty and fitness do better than either alone.**
   - Cuccu and Gomez (2011) found that novelty alone can fail when there are too many possible behaviours, and that blends with 40–90% novelty worked best. Gomes et al. (2015) found the 50/50 blend among the best methods in mazes, while 75% novelty did worse. I will test a 50/50 blend on the hard maze.
6. **Where does novelty search stop working?**
   - <!-- DRAFT (prepared with AI help): rewrite in your own words before submitting. --> In the original study it fails as soon as the behaviour space stops being constrained. With two walls of the hard maze removed so robots can drive off into open space, novelty search solved only 5 of 100 runs, no better than fitness-based search at 2 of 100 (Section 6.3). The authors propose minimal criteria as a remedy but never test it on that map, so this is a gap I can actually reach: `mazes/trap_maze.txt` and the playground let me build an unenclosed maze and check it.

## Method

I will recreate the paper's main maze experiment (Sections 5–6): novelty search, fitness-based search and random selection on the medium and hard mazes, plus the maps of where robots end up (Section 6.1). The biped walking experiment (Sections 7–8) is now part two of the project. It needs a 3D physics simulator, which I will run with a free Python library (PyBullet). The extra maze tests in Sections 6.2–6.4 are stretch goals.

Each robot is driven by a small neural network. Lehman's paper evolves both the network's shape and its weights with NEAT. I use a fixed recurrent (Elman) network with 10 inputs, 10 hidden neurons and 2 outputs, 232 weights in all, and evolve only the weights. Gomes et al. (2015) used this exact network and found their best GA and best NEAT setups did not differ significantly for novelty search.

I follow Gomes et al.'s design: tournament selection, an elite of 5, and Gaussian mutation of each weight, with no crossover. Since crossover is part of the GA I know from class, I will run one extra condition with crossover on the hard maze if time allows.

Population 250 and 40 runs per method and maze, as in the paper. Each run gets 100,000 evaluations (400 generations) instead of the paper's 250,000, and stops as soon as a robot reaches the exit. I will report the number of runs solved and the average evaluations to solve, next to the paper's numbers.

## Results

<!-- After the full 40-run experiment:
     1. python -m nsmaze.plots --figures docs/figures
     2. Paste the table from docs/figures/summary.md here.
     3. Uncomment the figures below and write, in your own words, what you found for each research question.

![Share of hard-maze runs that found the exit over time](docs/figures/success_hard.png)
![Where robots ended up in the hard maze](docs/figures/endpoints_hard.png)
![Share of medium-maze runs that found the exit over time](docs/figures/success_medium.png)
-->

*Results from the full 40-run experiment will go here.*

## Running the code

Everything below runs from the project folder. You need Python 3.9 or newer.

**1. Set up.** Create a virtual environment and install the two packages the code uses:

```
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Quick check (a few minutes).** Run 3 short races on the hard maze and draw them:

```
python -m nsmaze.experiment --maze hard --methods novelty fitness --runs 3 --evals 40000 --out smoke
python -m nsmaze.plots --results smoke --figures smoke_figures
```

Novelty search usually finds the exit in most of these runs; fitness-based search usually doesn't. One short run on its own is not a reliable test, because the time novelty search needs varies a lot from run to run.

**2b. Check that novelty really is blind to the exit (a few seconds).**

```
python tests/test_goal_independence.py
```

This runs short searches with the exit in two different places and compares every end
point. With the radar off, a novelty run is identical either way; a fitness run is not;
and with the radar on, the novelty run changes too, because the exit's direction is one
of the robot's sensor inputs.

**3. The main experiment (a few hours).** 40 runs each of novelty, fitness and random, on both mazes, using all CPU cores. Runs stop early once a robot reaches the exit, and finished runs are skipped if you restart:

```
python -m nsmaze.experiment --maze medium --runs 40
python -m nsmaze.experiment --maze hard --runs 40
```

Each run is saved as `results/<maze>_<method>_seedNN.json`. The seed is the starting point for the run's random choices, so seed 7 always gives the same run.

**4. The table and figures:**

```
python -m nsmaze.plots --figures docs/figures
```

This prints a table next to the paper's numbers, saves it as `docs/figures/summary.md`, and draws, for each maze, the share of runs solved over time (`success_<maze>.png`) and where the robots ended up (`endpoints_<maze>.png`).

The two figures explaining the robot redraw separately, and take their angles and distances
straight from the simulator rather than from a drawing:

```
python -m nsmaze.figures_robot --maze hard --out docs/figures
```

Add `--at X Y` and `--heading DEG` to place the robot somewhere else.

**5. Watch two evolved robots:**

```
python -m nsmaze.replay --results results --maze hard --out docs/viewer/index.html
```

This builds a page that replays a typical novelty robot that solved the maze next to a fitness robot that didn't, with a live drawing of each robot's network.

**6. Try a different setting.** Any setting in `Config` (in `nsmaze/search.py`) can be changed from the command line. Use a separate `--out` folder for each variant:

```
python -m nsmaze.experiment --maze hard --methods blend --runs 40 --out results_blend
python -m nsmaze.experiment --maze hard --out results_xover --set crossover_rate=0.5
python -m nsmaze.experiment --maze hard --out results_orig  --set sensors=original
```

**7. Make your own maze.** A maze is a text file in `mazes/` named `<name>_maze.txt`:

```
9          <- number of walls
100 100    <- start x y
270        <- starting direction in degrees (0 = right, 90 = down, 270 = up)
100 30     <- exit x y
0 0 200 0  <- one wall per line: x1 y1 x2 y2
...
```

Coordinates work like a screen: x grows to the right and y grows downward. Keep gaps wider than 16 units so the robot fits. Check the drawing, then run it like any other maze:

```
python -m nsmaze.show_maze trap
python -m nsmaze.experiment --maze trap --runs 10 --evals 20000 --out results_trap
```

`mazes/trap_maze.txt` is an example: the robot starts inside a box facing the exit, and the only way out is a small gap at the bottom, pointing away from it. A maze only tests deception if it is tight enough that wandering doesn't find the exit by luck.

**8. The maze playground.** `docs/playground/index.html` runs in any browser, with no Python needed. You can move, draw and erase walls, then race two methods live. It contains a JavaScript copy of the simulator, network, GA and novelty archive. Given the same robots, it agrees with the Python code to about 12 decimal places for most robots. It uses its own random numbers, so a seed there is not the same run as that seed in Python. "Copy maze file" exports a maze in the same format as `mazes/*.txt`.

## What's in this repository

<!-- DRAFT (prepared with AI help): rewrite in your own words before submitting. -->
| Path | What it is |
|---|---|
| `nsmaze/maze.py` | The world: reads maze files, the robot's sensors, movement and collisions (`simulate`) |
| `nsmaze/network.py` | The robot's brain: an Elman network with 10 inputs, 10 hidden neurons and 2 outputs |
| `nsmaze/search.py` | One evolutionary run: the four scores, the novelty archive and the GA |
| `nsmaze/experiment.py` | Runs many seeds in parallel and saves one result file per run |
| `nsmaze/plots.py` | The results table and figures |
| `nsmaze/figures_robot.py` | The sensor and momentum figures, computed from `maze.py` so they cannot go stale |
| `nsmaze/replay.py`, `nsmaze/viewer_template.html` | Build the network viewer page |
| `nsmaze/show_maze.py` | Draws a maze file so you can check it |
| `tests/test_goal_independence.py` | Checks that novelty's selection signal never reads the exit, and that the radar sensors do |
| `mazes/` | `medium` and `hard` from Lehman's code; `trap` is my own test maze |
| `docs/` | The project website (GitHub Pages): `index.md`, `figures/`, `viewer/`, `playground/` |
| `requirements.txt` | The Python packages needed (NumPy, Matplotlib) |
| `LICENSE` | GNU GPL version 2 |

## Settings and where they come from

<!-- DRAFT (prepared with AI help): rewrite in your own words before submitting. -->
| Setting | Value | Source |
|---|---|---|
| Mazes | `mazes/medium_maze.txt`, `mazes/hard_maze.txt` | Lehman's Novelty Search C++ |
| Time per robot | 400 timesteps | Lehman and Stanley (2008); original code |
| Solved | ending within 5 units of the goal | Lehman and Stanley (2011); original code |
| Fitness | 300 − distance to goal (minimum 0.1) | Lehman and Stanley (2008); original code |
| Behaviour | final (x, y) position | Lehman and Stanley (2011) |
| Behaviour distance | mean of \|dx\| and \|dy\| | Original code (the 2011 paper says squared Euclidean) |
| Nearest neighbours (k) | 15 | Lehman and Stanley (2008, 2011); original code |
| Archive threshold | starts at 6.0, self-adjusting as described above | Lehman and Stanley (2011); original code |
| Robot | radius 8; rangefinders reach 100 units; four 90° radar slices | Original code |
| Movement | outputs change turning and speed by (output − 0.5) each step; both capped at ±3 | Original code |
| Network | Elman, 10 hidden neurons (tanh), 2 sigmoid outputs, 232 weights | Gomes et al. (2015); activation functions are my choice |
| GA | generational; tournament of 3; elite of 5; 5% per-weight Gaussian mutation (size 0.5); no crossover | Gomes et al. (2015); tournament size and mutation size are my choice |
| Population | 250 | Lehman and Stanley (2011) |
| Budget | 100,000 robots per run | Reduced from the paper's 250,000 for time |

## Differences from the original study

<!-- DRAFT (prepared with AI help): rewrite in your own words before submitting. -->
| Area | Original study | My version | Why |
|---|---|---|---|
| Network | NEAT grows the network's shape and weights | Fixed Elman network, weights only | Simpler; Gomes et al. found no significant difference for novelty search |
| Evolution | Steady-state (one robot replaced at a time) | Generational GA | Follows Gomes et al.'s design |
| Budget | 250,000 robots per run | 100,000 robots per run | Time; the paper's average times to solve are under 60,000 |
| Distance between end points | Paper: squared Euclidean. Code: mean of \|dx\| and \|dy\| | Mean of \|dx\| and \|dy\| | Matches the code, so the 6.0 threshold means the same thing |
| Sensors | The paper describes 6 rangefinders and 4 radar slices | As the paper describes | See below |

While porting Lehman's code I found that its sensors don't quite match the paper. The radar values are written over the rear rangefinder, so only five rangefinders work, and the front radar slice can never fire, leaving 134° around the robot (including straight ahead) with no exit signal. My code follows the paper by default; `--set sensors=original` reproduces the original behaviour.

## Reflections

<!-- Write this section yourself (no AI): what surprised you, what you would do differently,
     how this connects to class discussions and your earlier projects, and the small
     investigations you tried on your own (for example the trap maze, or comparing one
     playground race with one Python run). -->

## Tools, packages and AI assistance

<!-- DRAFT (prepared with AI help) for the package list; write the AI paragraph yourself. -->
- [Python 3](https://www.python.org/) with [NumPy](https://numpy.org/) for the simulation and [Matplotlib](https://matplotlib.org/) for the figures
- JavaScript for the maze playground and network viewer, which run in the browser
- [GitHub Pages](https://pages.github.com/) with Jekyll for the project website
- PyBullet for the walking robot (part two, planned)

## Sources

| Source | What I take from it |
|---|---|
| Lehman and Stanley (2011), [Abandoning Objectives: Evolution through the Search for Novelty Alone](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/lehman_ecj11.pdf), *Evolutionary Computation* 19(2) | The experiment where I am recreating mazes, robot, novelty measure and the results to compare against |
| Lehman and Stanley (2008), [Exploiting Open-Endedness to Solve Problems Through the Search for Novelty](https://gwern.net/doc/reinforcement-learning/exploration/2008-lehman.pdf), ALIFE XI | Settings I recreate that includes 400 timesteps, the fitness constant of 300, the archive threshold rules |
| Lehman, [Novelty Search C++](https://github.com/jal278/novelty-search-cpp) (GPL v2) | The original maze files and robot code my simulator is ported from |
| Gomes, Mariano and Christensen (2015), [Devising Effective Novelty Search Algorithms: A Comprehensive Empirical Study](https://repositorio.iscte-iul.pt/entities/publication/b147956f-1a14-4260-8ca7-cba09af72f91/full), GECCO | The GA and network design, evidence that a fixed network works as well as NEAT, and the 50/50 blend result |
| Cuccu and Gomez (2011), [When Novelty Is Not Enough](https://link.springer.com/chapter/10.1007/978-3-642-20525-5_24), EvoApplications | A critical response where novelty alone failed on a task with a much larger behaviour space. Its blend is my hybrid method |
| Mouret and Clune (2015), Illuminating Search Spaces by Mapping Elites | A related method (MAP-Elites) for a possible extension |
| Mitchell (1996), An Introduction to Genetic Algorithms | The GA basics from my presentation: selection, crossover, mutation, deception |

## Licence and credits

<!-- DRAFT (prepared with AI help): rewrite in your own words before submitting. -->
This project is released under the [GNU General Public License version 2](LICENSE). The maze files come from Joel Lehman's [Novelty Search C++](https://github.com/jal278/novelty-search-cpp), also GPL v2, and the simulator in `nsmaze/maze.py` is a Python port of its maze code.
