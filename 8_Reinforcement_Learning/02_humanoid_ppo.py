"""Humanoid walking is not a 10_000-step demo.

Gymnasium's current env is Humanoid-v5 (v4 still exists). Either one needs
MuJoCo, and a short PPO run will not produce a walk. This script explains that
and exits 0. Set SIPP_FULL=1 only if you have the time and the install.
"""
import os
import sys


def main():
    print("Humanoid-v5 is the current Gymnasium humanoid. Humanoid-v4 still runs.")
    print("A 10,000-step PPO update will not make it walk. This script does not start that run.")
    if os.environ.get("SIPP_FULL") != "1":
        print("Set SIPP_FULL=1 to try 10,000 steps anyway. Expect a fallen robot and a MuJoCo install.")
        return
    import gymnasium as gym
    from stable_baselines3 import PPO
    env = gym.make("Humanoid-v5")
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=10_000)
    model.save("ppo_humanoid")
    env.close()
    print("Saved ppo_humanoid. Do not expect a walking gait from this budget.")


if __name__ == "__main__":
    main()
