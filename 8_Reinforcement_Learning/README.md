# 8. Learning by trying

<img src="assets/hero.gif" alt="Random pushes beside a controller that holds the pole" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/8_Reinforcement_Learning/reinforcement_learning_tutorials.ipynb)

About 45 minutes. Do [Section 2](../2_Supervised_ML/README.md) first. Notebook: [reinforcement_learning_tutorials.ipynb](reinforcement_learning_tutorials.ipynb).

You will state the loop, act, score, keep what lasted longer. You will watch a random policy drop the pole and a linear controller hold it, and reach the mountain-car flag by pumping the valley.

`00_train_cartpole.py` scores the hand-tuned controller. `SIPP_PPO=1` adds a 4000-step PPO run if stable-baselines3 is installed. `01_train_mountaincar.py` uses a pump controller that reaches the flag. `SIPP_DQN=1` tries 3000 DQN steps and says so if the flag is missed. `02_humanoid_ppo.py` exits immediately. Humanoid-v5 plus 10,000 steps does not walk. `SIPP_FULL=1` opts into that run anyway.

<img src="assets/rl_loop.png" alt="See the state, push, the world moves, a reward comes back" width="420"/>

Try this after the notebook. Warm-up: set the tilt gain to 0 and count the steps until the pole falls. Stretch: compare the pump controller with `SIPP_DQN=1`.

Next: [Section 9](../9_Robotics/README.md).
