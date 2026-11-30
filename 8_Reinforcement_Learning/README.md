# 8 · Learning by trying

<img src="assets/hero.gif" alt="Random pushes beside a controller that holds the pole" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/8_Reinforcement_Learning/reinforcement_learning_tutorials.ipynb)

| | |
| --- | --- |
| Difficulty | core. The humanoid is an honest skip. |
| Time | about 45 minutes |
| Notebook | [reinforcement_learning_tutorials.ipynb](reinforcement_learning_tutorials.ipynb) |

**You will be able to**

- State the loop: act, score, keep what lasted longer.
- Watch a random policy drop the pole and a linear controller hold it.
- Reach the mountain-car flag by pumping the valley, and know a short DQN may not.

`00_train_cartpole.py` scores the hand-tuned controller. `SIPP_PPO=1` adds a 4000-step PPO run if stable-baselines3 is installed.

`01_train_mountaincar.py` uses a pump controller that reaches the flag. `SIPP_DQN=1` tries 3000 DQN steps and says so if the flag is missed.

`02_humanoid_ppo.py` exits immediately. Humanoid-v5 (v4 still exists) plus 10,000 steps does not walk. `SIPP_FULL=1` opts into that run anyway.

## Try this

- `warm-up` — Set the tilt gain to 0. Count the steps until the pole falls.
- `stretch` — Compare the pump controller with `SIPP_DQN=1`.
