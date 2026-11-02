import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

ENV_ID = "LunarLander-v3"
MIN_EPISODES = 10
LABELS = ("landed", "crashed", "timeout on legs", "timeout in air")


def parse_args():
    parser = argparse.ArgumentParser(description="Score a saved model on the plain game.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", type=int, default=MIN_EPISODES)
    parser.add_argument("--eval-seed", type=int, default=1000, help="episode i uses this + i")
    args = parser.parse_args()
    if args.episodes < MIN_EPISODES:
        parser.error(f"--episodes must be at least {MIN_EPISODES}, per blueprint.md")
    return args


def end_label(obs, reward, terminated):
    # The game sets the final reward to exactly +100 (came to rest) or -100 (crash)
    if terminated:
        return "landed" if reward == 100 else "crashed"
    both_legs_down = obs[6] == 1 and obs[7] == 1
    return "timeout on legs" if both_legs_down else "timeout in air"


def play_episode(model, env, seed):
    obs, _ = env.reset(seed=seed)
    score, length = 0.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        # deterministic defaults to False in SB3, which would keep rolling dice
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(action))
        score += reward
        length += 1
    return score, length, end_label(obs, reward, terminated)


def main():
    args = parse_args()
    if not Path(args.model).exists():
        sys.exit(f"No model at {args.model}")

    model = PPO.load(args.model)
    env = gym.make(ENV_ID)  # plain game: no RewardShaping, so no bonus can reach the score

    print("episode  seed    score  length  ended")
    results = []
    for i in range(args.episodes):
        seed = args.eval_seed + i
        score, length, label = play_episode(model, env, seed)
        results.append((score, length, label))
        print(f"{i + 1:7d} {seed:5d} {score:8.2f} {length:7d}  {label}")
    env.close()

    scores = np.array([score for score, _, _ in results])
    lengths = np.array([length for _, length, _ in results])
    counts = {label: sum(1 for *_, ended in results if ended == label) for label in LABELS}
    hit_limit = counts["timeout on legs"] + counts["timeout in air"]

    print(f"mean score: {scores.mean():.2f}")
    print(f"std: {scores.std():.2f}")
    print(f"average episode length: {lengths.mean():.1f}")
    print(f"hit 1,000-frame limit: {hit_limit} of {args.episodes}")
    print("ended: " + ", ".join(f"{label} {counts[label]}" for label in LABELS))
    print(f"solved (mean 200+): {'yes' if scores.mean() >= 200 else 'no'}")


if __name__ == "__main__":
    main()
