"""Maze world and robot, ported from Lehman's Novelty Search C++ (maze.h, noveltyexp.cpp).

The whole population is simulated at once with numpy, one timestep for all robots
together, so a generation of 250 robots runs in a fraction of a second.

Three sensor modes:
  "fixed"    - what the papers describe: 6 rangefinders + 4 radar quadrants.
  "noradar"  - same as "fixed" but the four radar inputs always read 0, so the robot
               has no sense of where the exit is (only the walls).
  "original" - what the released C++ actually does: the radar values overwrite the
               rear rangefinder, the 10th input is never set (we use 0), and the
               radar angle range means the front radar never fires.
Everything else (physics, limits, sensor ranges, goal radius) is identical in all three.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAZE_DIR = Path(__file__).resolve().parent.parent / "mazes"

# Robot constants from maze.h
RADIUS = 8.0
RF_RANGE = 100.0
RF_ANGLES = np.array([-90.0, -45.0, 0.0, 45.0, 90.0, -180.0])
RADAR_START = np.array([315.0, 45.0, 135.0, 225.0])
RADAR_END = np.array([405.0, 135.0, 225.0, 315.0])
MAX_SPEED = 3.0      # units per step
MAX_ANG_VEL = 3.0    # degrees per step
GOAL_RADIUS = 5.0
TIMESTEPS = 400
N_INPUTS = 10
N_OUTPUTS = 2


@dataclass
class Maze:
    name: str
    walls: np.ndarray   # (W, 4): ax, ay, bx, by
    start: np.ndarray   # (2,)
    heading: float      # degrees
    goal: np.ndarray    # (2,)

    @property
    def bounds(self):
        xs = np.concatenate([self.walls[:, 0], self.walls[:, 2]])
        ys = np.concatenate([self.walls[:, 1], self.walls[:, 3]])
        return xs.min(), xs.max(), ys.min(), ys.max()


def load_maze(name_or_path):
    """Read the original file format: n_walls / start x y / heading / goal x y / walls."""
    p = Path(name_or_path)
    if not p.exists():
        p = MAZE_DIR / f"{name_or_path}_maze.txt"
    nums = [float(t) for t in p.read_text().split()]
    n = int(nums[0])
    start = np.array(nums[1:3])
    heading = nums[3]
    goal = np.array(nums[4:6])
    walls = np.array(nums[6:6 + 4 * n]).reshape(n, 4)
    return Maze(p.stem.replace("_maze", ""), walls, start, heading, goal)


def _rangefinders(x, y, heading, walls):
    """Distance along each ray to the nearest wall, capped at RF_RANGE. Shape (N, 6)."""
    ang = np.deg2rad(heading[:, None] + RF_ANGLES[None, :])            # (N, 6)
    cx, cy = x[:, None], y[:, None]                                     # ray start C
    dx, dy = np.cos(ang) * RF_RANGE, np.sin(ang) * RF_RANGE             # D - C
    ax, ay, bx, by = (walls[:, i][None, None, :] for i in range(4))     # (1, 1, W)
    ex, ey = bx - ax, by - ay                                           # B - A
    cx, cy, dx, dy = cx[..., None], cy[..., None], dx[..., None], dy[..., None]
    bot = ex * dy - ey * dx
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ((ay - cy) * dx - (ax - cx) * dy) / bot     # position along the wall
        s = ((ay - cy) * ex - (ax - cx) * ey) / bot     # position along the ray
    hit = (bot != 0) & (r > 0) & (r < 1) & (s > 0) & (s < 1)
    dist = np.where(hit, s * RF_RANGE, RF_RANGE)
    return dist.min(axis=2)


def _radar(x, y, heading, goal, mode):
    """Which 90-degree slice (relative to heading) the goal is in. Shape (N, 4)."""
    rel_x, rel_y = goal[0] - x, goal[1] - y
    if mode == "original":
        # Point::angle() in maze.h: atan(y/x) shifted, giving angles in (-90, 270].
        h = np.deg2rad(-heading)
        tx = np.cos(h) * rel_x - np.sin(h) * rel_y
        ty = np.sin(h) * rel_x + np.cos(h) * rel_y
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.degrees(np.arctan(ty / tx))
        a = np.where(tx > 0, a, a + 180.0)
        a = np.where(tx == 0, np.where(ty > 0, 90.0, 270.0), a)
    else:
        a = (np.degrees(np.arctan2(rel_y, rel_x)) - heading) % 360.0
        a = np.where(a < 45.0, a + 360.0, a)  # put the front slice at [315, 405)
    return ((a[:, None] >= RADAR_START) & (a[:, None] < RADAR_END)).astype(float)


def _wall_distance(px, py, walls):
    """Shortest distance from each point to each wall segment. Shape (N, W)."""
    ax, ay, bx, by = (walls[:, i][None, :] for i in range(4))
    px, py = px[:, None], py[:, None]
    ex, ey = bx - ax, by - ay
    u = ((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey)
    d_end = np.minimum(np.hypot(px - ax, py - ay), np.hypot(px - bx, py - by))
    d_mid = np.hypot(ax + u * ex - px, ay + u * ey - py)
    return np.where((u < 0) | (u > 1), d_end, d_mid)


def sensor_inputs(x, y, heading, maze, mode):
    rf = _rangefinders(x, y, heading, maze.walls) / RF_RANGE
    radar = _radar(x, y, heading, maze.goal, mode)
    if mode == "noradar":
        radar = np.zeros_like(radar)      # the robot is blind to the exit's direction
    if mode == "original":
        # inputs[1..6] = rangefinders, then radar written to inputs[6..9]
        # (overwriting the rear rangefinder); inputs[10] is never set.
        return np.concatenate([rf[:, :5], radar, np.zeros((len(x), 1))], axis=1)
    return np.concatenate([rf, radar], axis=1)


def simulate(controller, maze, mode="fixed", timesteps=TIMESTEPS, record_paths=False, trace=None):
    """Run every robot in `controller` through `maze`.

    controller: object with reset(n) and step(inputs) -> outputs in [0, 1], shape (N, 2).
    Returns final positions (N, 2), whether each reached the goal (N,), and optionally paths.
    trace: optional list; if given, one dict per step is appended with the position,
    heading, sensor inputs, hidden activations and outputs (used by the replay viewer).
    """
    n = controller.n
    x = np.full(n, maze.start[0])
    y = np.full(n, maze.start[1])
    heading = np.full(n, maze.heading)
    speed = np.zeros(n)
    ang_vel = np.zeros(n)
    done = np.zeros(n, dtype=bool)
    controller.reset()
    paths = [np.stack([x, y], 1)] if record_paths else None

    for _ in range(timesteps):
        inputs = sensor_inputs(x, y, heading, maze, mode)
        out = controller.step(inputs)
        if trace is not None:
            trace.append({"x": x.copy(), "y": y.copy(), "heading": heading.copy(), "done": done.copy(),
                          "inputs": inputs, "hidden": controller.context.copy(), "outputs": out})
        # Outputs nudge the turning rate and speed, then both are clamped.
        ang_vel = np.clip(ang_vel + (out[:, 0] - 0.5), -MAX_ANG_VEL, MAX_ANG_VEL)
        speed = np.clip(speed + (out[:, 1] - 0.5), -MAX_SPEED, MAX_SPEED)

        rad = np.deg2rad(heading)                     # velocity uses the old heading
        nx, ny = x + np.cos(rad) * speed, y + np.sin(rad) * speed
        heading = np.where(done, heading, (heading + ang_vel) % 360.0)
        free = (_wall_distance(nx, ny, maze.walls) >= RADIUS).all(axis=1)
        move = free & ~done                          # blocked robots stay put
        x, y = np.where(move, nx, x), np.where(move, ny, y)
        done |= np.hypot(x - maze.goal[0], y - maze.goal[1]) < GOAL_RADIUS
        if record_paths:
            paths.append(np.stack([x, y], 1))

    if trace is not None:
        trace.append({"x": x.copy(), "y": y.copy(), "heading": heading.copy(), "done": done.copy(),
                      "inputs": None, "hidden": None, "outputs": None})
    final = np.stack([x, y], 1)
    return final, done, (np.stack(paths, 1) if record_paths else None)
