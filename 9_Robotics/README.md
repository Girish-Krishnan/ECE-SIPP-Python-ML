# 9 · Robotics — the arm after the sort

<img src="assets/hero.gif" alt="A two-link arm reaching toward a bin" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/9_Robotics/robotics.ipynb)

| | |
| --- | --- |
| Difficulty | core if Section 0 made sense. Rewriting the arm is a stretch. |
| Time | about 75 minutes |
| Notebook | [robotics.ipynb](robotics.ipynb) |

**You will be able to**

- Balance a cart-pole with four gains, and break it by making the pole heavier.
- Hold a pendulum that starts near the top, and fail from the bottom with the same PD law.
- Reach a bin with two-link trigonometry, then copy that motion from demonstrations.

Physics is Gymnasium's cart-pole and pendulum. The pictures are drawn with matplotlib, so there is no game window and no MuJoCo install. The arm is numpy: law of cosines, then a PD loop on the joints.

This is the Level 2 lesson again. The same gains hold through 4.5 kg and fall at 4.6 kg (step 74, about 1.5 s). Eight kilograms is the far end of that sweep, not a separate demo. The eyes from Section 0 pick the bin. This arm can go there.

Also in `assets/`: `cartpole.gif`, `mass.gif`, `learning_curve.png`.

## Try this

- `warm-up` — Drag the pole-mass slider from 4.4 kg to 4.6 kg.
- `stretch` — Ask the copycat arm for a target outside the demonstrations.
