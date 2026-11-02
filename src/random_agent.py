import gymnasium as gym

SEED = 0

env = gym.make("LunarLander-v3", render_mode="human")
obs, info = env.reset(seed=SEED)
# The action picker has its own random generator, separate from the game's
env.action_space.seed(SEED)

print("frame      x      y     vx     vy  angle   spin  L  R  action   reward")

frame = 0
total_score = 0.0
terminated = truncated = False

while not (terminated or truncated):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    frame += 1
    total_score += reward

    x, y, vx, vy, angle, spin, left_leg, right_leg = obs
    print(
        f"{frame:5d} {x:6.2f} {y:6.2f} {vx:6.2f} {vy:6.2f} {angle:6.2f} {spin:6.2f} "
        f"{left_leg:2.0f} {right_leg:2.0f} {action:7d} {reward:8.2f}"
    )

env.close()

print(f"frames: {frame}")
print(f"total score: {total_score:.2f}")
print(f"terminated {terminated}, truncated {truncated}")
