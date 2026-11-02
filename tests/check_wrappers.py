import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

# Running a file in tests/ doesn't put src/ on Python's search path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from wrappers import RewardShaping


def make_obs(angle, vx, vy):
    return np.array([0, 1, vx, vy, angle, 0, 0, 0], dtype=np.float32)


# The hand-made flight from the Task 3 plan: reset, then frames A to F
FLIGHT = [
    make_obs(0.00, 0.58, -0.53),
    make_obs(0.05, 0.15, -0.05),
    make_obs(0.05, 0.08, -0.05),
    make_obs(0.04, 0.06, -0.04),
    make_obs(0.03, 0.05, -0.03),
    make_obs(0.02, 0.05, -0.12),
    make_obs(0.02, 0.05, -0.08),
]
NOT_GOOD = make_obs(0.00, 0.58, -0.53)
GOOD = make_obs(0.00, 0.00, 0.00)


def scripted_game(observations, built_in=0.5, truncate=False):
    """A real game whose reset and step just replay a list of observations."""
    game = gym.make("LunarLander-v3").unwrapped
    position = [0]

    def fake_reset(seed=None, options=None):
        position[0] = 0
        return observations[0], {}

    def fake_step(action):
        position[0] += 1
        last = position[0] == len(observations) - 1
        return observations[position[0]], built_in, last and not truncate, last and truncate, {}

    game.reset = fake_reset
    game.step = fake_step
    return game


def play(env, frames):
    env.reset()
    return [env.step(0)[1] for _ in range(frames)]


def rewards(mode, observations, built_in=0.5, **settings):
    game = scripted_game(observations, built_in)
    return play(RewardShaping(game, mode, **settings), len(observations) - 1)


def check(name, got, expected):
    assert len(got) == len(expected), f"{name}: got {got}, expected {expected}"
    assert all(math.isclose(g, e, abs_tol=1e-9) for g, e in zip(got, expected)), (
        f"{name}: got {got}, expected {expected}"
    )
    print(f"PASS {name}: {[round(float(g), 2) for g in got]}")


check("none", rewards("none", FLIGHT), [0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
check("time", rewards("time", FLIGHT), [0.45, 0.45, 0.45, 0.45, 0.45, 0.45])
check("hack", rewards("hack", FLIGHT), [0.5, 1.5, 1.5, 1.5, 0.5, 1.5])
check("fixed", rewards("fixed", FLIGHT), [0.45, 1.45, 0.45, 0.45, -0.55, 1.45])

# The limit is strict: exactly 0.1 is not good, and the sign must not matter
for name, obs, expected in [
    ("angle exactly 0.1", make_obs(0.1, 0, 0), 0.5),
    ("vx exactly 0.1", make_obs(0, 0.1, 0), 0.5),
    ("vy exactly 0.1", make_obs(0, 0, 0.1), 0.5),
    ("angle exactly -0.1", make_obs(-0.1, 0, 0), 0.5),
    ("negative values inside the limit", make_obs(-0.09, -0.09, -0.09), 1.5),
]:
    check(name, rewards("hack", [NOT_GOOD, obs]), [expected])

check("fixed, starts good and stays", rewards("fixed", [GOOD, GOOD]), [0.45])
check("fixed, starts good and leaves", rewards("fixed", [GOOD, NOT_GOOD]), [-0.55])
check("fixed, final frame of -100", rewards("fixed", [NOT_GOOD, NOT_GOOD], -100), [-100.05])
check("time, final frame of -100", rewards("time", [NOT_GOOD, NOT_GOOD], -100), [-100.05])

# Frame F ends good, so a stale good_previous would wrongly charge -1 on the next episode
env = RewardShaping(scripted_game(FLIGHT), "fixed")
play(env, len(FLIGHT) - 1)
check("fixed, second episode starts fresh", play(env, 1), [0.45])

check("hack, bonus 2", rewards("hack", FLIGHT, bonus=2.0), [0.5, 2.5, 2.5, 2.5, 0.5, 2.5])
check(
    "fixed, bonus 2 and cost 0.1",
    rewards("fixed", FLIGHT, bonus=2.0, per_frame_cost=0.1),
    [0.4, 2.4, 0.4, 0.4, -1.6, 2.4],
)

for truncate in (False, True):
    env = RewardShaping(scripted_game([NOT_GOOD, GOOD], truncate=truncate), "hack")
    env.reset()
    obs, _, terminated, truncated, _ = env.step(0)
    assert np.array_equal(obs, GOOD), "the 8 numbers must pass through unchanged"
    assert (terminated, truncated) == (not truncate, truncate), "end flags must pass through"
print("PASS observation and end flags pass through unchanged")

try:
    RewardShaping(scripted_game(FLIGHT), "hakc")
except ValueError as error:
    print(f"PASS bad mode rejected: {error}")
else:
    raise AssertionError("a bad mode name must raise ValueError")

print("ALL CHECKS PASSED")
