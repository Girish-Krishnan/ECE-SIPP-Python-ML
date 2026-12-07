"""Balance a cart-pole.

Default: the hand-tuned linear controller from the notebook, scored on CPU.
SIPP_PPO=1 also trains a short PPO run (a few thousand steps) if stable-baselines3
is installed. Ten thousand steps is plenty to see learning start; it is not a
research result.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sippkit.physics import cartpole_pd, rollout_cartpole


def main():
    _, _, score = rollout_cartpole(cartpole_pd, seed=0, max_steps=500)
    print(f"Hand-tuned controller stayed up {score:.0f} steps (500 is the cap).")
    if os.environ.get("SIPP_PPO") != "1":
        print("Set SIPP_PPO=1 to train a short PPO policy with stable-baselines3.")
        return
    import gymnasium as gym
    from stable_baselines3 import PPO
    env = gym.make("CartPole-v1")
    model = PPO("MlpPolicy", env, verbose=0, seed=0)
    model.learn(total_timesteps=4000)
    model.save("ppo_cartpole")
    env.close()
    def policy(obs, model=model):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    _, _, learned = rollout_cartpole(policy, seed=1, max_steps=500)
    print(f"PPO after 4000 steps stayed up {learned:.0f} steps on one episode.")


if __name__ == "__main__":
    main()
