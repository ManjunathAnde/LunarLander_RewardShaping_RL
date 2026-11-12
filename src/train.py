import argparse
import sys
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from wrappers import MODES, RewardShaping

ENV_ID = "LunarLander-v3"
N_ENVS = 16
PPO_SETTINGS = dict(
    n_steps=1024,
    batch_size=64,
    n_epochs=4,
    gamma=0.999,
    gae_lambda=0.98,
    ent_coef=0.01,
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO for one reward mode and seed.")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--bonus", type=float, default=1.0, help="wrapper bonus (hack and fixed modes)")
    parser.add_argument("--suffix", default="", help="variant name, added to the model name")
    parser.add_argument("--smoke", action="store_true", help="save under the smoke test folders")
    return parser.parse_args()


def main():
    args = parse_args()

    run_name = f"ppo_{args.mode}_seed{args.seed}"
    if args.suffix:
        run_name += f"_{args.suffix}"
    subfolder = "smoke" if args.smoke else ""
    model_path = PROJECT_ROOT / "models" / subfolder / f"{run_name}.zip"
    log_dir = PROJECT_ROOT / "logs" / subfolder / run_name

    # Check before building anything: Monitor would silently overwrite old logs
    for path in (model_path, log_dir):
        if path.exists():
            sys.exit(f"Refusing to overwrite {path}. Use --suffix or a different seed.")

    # make_vec_env puts Monitor inside the wrapper, so ep_rew_mean and the logs
    # report the built-in score while PPO learns from the shaped reward
    env = make_vec_env(
        ENV_ID,
        n_envs=N_ENVS,
        seed=args.seed,
        monitor_dir=str(log_dir),
        wrapper_class=RewardShaping,
        wrapper_kwargs=dict(mode=args.mode, bonus=args.bonus),
    )
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=1, **PPO_SETTINGS)

    start = time.perf_counter()
    model.learn(total_timesteps=args.timesteps)
    minutes = (time.perf_counter() - start) / 60

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    env.close()

    print(f"model: {model_path}")
    print(f"logs: {log_dir}")
    # The suffix is typed by hand, so the log records the bonus that was really used
    print(f"bonus: {args.bonus}")
    print(f"actual timesteps: {model.num_timesteps}")
    print(f"training time: {minutes:.1f} minutes")


if __name__ == "__main__":
    main()
