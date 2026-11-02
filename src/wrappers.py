import gymnasium as gym

MODES = ("none", "time", "hack", "fixed")
GOOD_LIMIT = 0.1


def is_good(obs):
    """Return 1 if the rocket is upright and slow, else 0."""
    _, _, vx, vy, angle, *_ = obs
    return int(abs(angle) < GOOD_LIMIT and abs(vx) < GOOD_LIMIT and abs(vy) < GOOD_LIMIT)


class RewardShaping(gym.Wrapper):
    """Changes only the reward PPO learns from. The game itself is untouched."""

    def __init__(self, env, mode, bonus=1.0, per_frame_cost=0.05):
        # A typo here would silently train the wrong thing, so fail right away
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        super().__init__(env)
        self.mode = mode
        self.bonus = bonus
        self.per_frame_cost = per_frame_cost
        self.good_previous = 0

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        # Frame 1 needs a previous value, and this gives no free bonus at the start
        self.good_previous = is_good(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        good_now = is_good(obs)

        if self.mode == "time":
            reward -= self.per_frame_cost
        elif self.mode == "hack":
            reward += self.bonus * good_now
        elif self.mode == "fixed":
            reward += self.bonus * (good_now - self.good_previous) - self.per_frame_cost

        self.good_previous = good_now
        return obs, reward, terminated, truncated, info
