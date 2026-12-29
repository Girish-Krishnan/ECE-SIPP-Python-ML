# 9. Robotics, the arm after the sort

<img src="assets/hero.gif" alt="A two-link arm reaching toward a bin" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/9_Robotics/robotics.ipynb)

About 75 minutes. Do [Section 0](../0_Introduction/README.md) and [Section 8](../8_Reinforcement_Learning/README.md) first. Notebook: [robotics.ipynb](robotics.ipynb).

You will balance a cart-pole with four gains and break it by making the pole heavier, hold a pendulum that starts near the top and fail from the bottom with the same PD law, and reach a bin with two-link trigonometry, then copy that motion from demonstrations.

Physics is Gymnasium's cart-pole and pendulum. The pictures are drawn with matplotlib, so there is no game window and no MuJoCo install. The arm is numpy, law of cosines, then a PD loop on the joints.

This is the Level 2 lesson again. The same gains hold through 4.5 kg and fall at 4.6 kg, step 74, about 1.5 s. Eight kilograms is the far end of that sweep, not a separate demo. The eyes from Section 0 pick the bin. This arm can go there.

<img src="assets/feedback.png" alt="Want the pole upright, measure the error, push the cart, measure the tilt" width="420"/>

Also in `assets/`: `cartpole.gif`, `mass.gif`, `learning_curve.png`.

Try this after the notebook. Warm-up: drag the pole-mass slider from 4.4 kg to 4.6 kg. Stretch: ask the copycat arm for a target outside the demonstrations.

Next: [Section 10](../10_Applications/README.md).
