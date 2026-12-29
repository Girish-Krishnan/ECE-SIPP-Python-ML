# 2. Supervised learning

<img src="assets/hero.gif" alt="A classification boundary growing" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/2_Supervised_ML/supervised_ml_tutorials.ipynb)

About 90 minutes. Do [Section 0](../0_Introduction/README.md) and [Section 1](../1_Foundations/README.md) first. Notebook: [supervised_ml_tutorials.ipynb](supervised_ml_tutorials.ipynb).

You will see training as moving a line until the misses shrink, watch k change a neighbor vote from jumpy to blurry, and draw the cut a logistic regression makes through two iris species.

Scripts: `00_linear_regression.py`, `02_knn_digits.py`, `03_perceptron.py`, `04_logistic_regression.py`. The boundary picture lives in the notebook.

<img src="assets/fit_loop.png" alt="Guess, measure the miss, nudge, guess again" width="420"/>

Try this after the notebook. Warm-up: set k to 1 and to 50 on the moons. Which border memorized the noise? Stretch: add the third iris species. A single straight cut is no longer the whole story.

Next: [Section 3](../3_Unsupervised_ML/README.md).
