# 9 · Robotics — the arm that moves the candy

<img src="assets/hero.gif" alt="A two-link arm reaching toward a bin" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/9_Robotics/robotics.ipynb)

| | |
| --- | --- |
| Difficulty | warm-up if Section 0 made sense, stretch if you rewrite the arm |
| Time | about 75 minutes |
| Notebook | [robotics.ipynb](robotics.ipynb) |

**You will be able to**

- Balance a cart-pole with four gains, and break it by making the pole heavier.
- Hold a pendulum that starts near the top, and fail from the bottom with the same PD law.
- Reach a bin with two-link trigonometry, then copy that motion from demonstrations.

Physics is Gymnasium's cart-pole and pendulum. The pictures are drawn with matplotlib, so there is no game window and no MuJoCo install. The arm is numpy: law of cosines, then a PD loop on the joints.

This is the Level 2 lesson again. The same gains hold a 0.1 kg pole from a 10 degree lean and drop an 8 kg pole. The pushes were sized for one machine. The eyes from Section 0 pick the bin. This arm can go there.

Also in `assets/`: `cartpole.gif`, `learning_curve.png`.

## Try this

- `warm-up` — Drag the tilt-gain slider to 0.
- `stretch` — Ask the copycat arm for a target outside the demonstrations.
