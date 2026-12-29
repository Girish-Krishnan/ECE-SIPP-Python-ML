"""Reach the flag by pumping the valley. Optionally try a short DQN.

A 50_000-step DQN often never reaches the flag. The pump controller does,
because going backwards first is the whole trick. SIPP_DQN=1 trains 3000 steps
and reports the best height honestly.
"""
import os

import gymnasium as gym


def pump(obs):
    position, velocity = float(obs[0]), float(obs[1])
    if abs(velocity) < 1e-3:
        return 0 if position < -0.5 else 2
    return 2 if velocity > 0 else 0


def rollout(policy, seed=0, steps=400):
    env = gym.make("MountainCar-v0")
    obs, _ = env.reset(seed=seed)
    best = float(obs[0])
    total = 0.0
    for _ in range(steps):
        obs, reward, terminated, truncated, _ = env.step(int(policy(obs)))
        best = max(best, float(obs[0]))
        total += float(reward)
        if terminated or truncated:
            break
    env.close()
    return best, total


def main():
    best, total = rollout(pump)
    print(f"Pump controller: max height {best:.2f} (flag is 0.50), return {total:.0f}")
    if os.environ.get("SIPP_DQN") != "1":
        print("Set SIPP_DQN=1 for a short DQN attempt. It may not reach the flag.")
        return
    from stable_baselines3 import DQN
    env = gym.make("MountainCar-v0")
    model = DQN("MlpPolicy", env, verbose=0, seed=0, learning_starts=200)
    model.learn(total_timesteps=3000)
    env.close()
    def policy(obs, model=model):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    best, total = rollout(policy)
    print(f"DQN after 3000 steps: max height {best:.2f}, return {total:.0f}")
    if best < 0.5:
        print("It did not reach the flag. That is a normal outcome for a short DQN on this env.")


if __name__ == "__main__":
    main()
