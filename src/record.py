import argparse
import sys
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

# Same episode code as evaluate.py, so a clip shows exactly one evaluation row
from evaluate import ENV_ID, play_episode

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Record one evaluation episode as a video.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=1000, help="which evaluation episode to record")
    parser.add_argument("--smoke", action="store_true", help="save under videos/smoke/ instead of videos/runs/")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        sys.exit(f"No model at {model_path}")

    # Raw clips stay local; only README picks become GIFs in media/
    folder = PROJECT_ROOT / "videos" / ("smoke" if args.smoke else "runs")
    prefix = f"{model_path.stem}_eval{args.seed}"
    # RecordVideo adds "-episode-0" to the name of the first episode it records
    video_path = folder / f"{prefix}-episode-0.mp4"
    if video_path.exists():
        sys.exit(f"Refusing to overwrite {video_path}.")

    model = PPO.load(model_path)
    # rgb_array draws each frame as a picture in memory instead of opening a window
    env = RecordVideo(
        gym.make(ENV_ID, render_mode="rgb_array"),
        video_folder=str(folder),
        name_prefix=prefix,
        episode_trigger=lambda episode: True,
    )
    score, length, label = play_episode(model, env, args.seed)
    env.close()

    print(f"seed {args.seed}: score {score:.2f}, length {length}, ended {label}")
    print(f"video: {video_path}")


if __name__ == "__main__":
    main()
