# 3. Unsupervised learning

<img src="assets/hero.gif" alt="k-means centers walking toward three groups" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/3_Unsupervised_ML/unsupervised_ml_tutorials.ipynb)

About 60 minutes. Do [Section 1](../1_Foundations/README.md) and [Section 2](../2_Supervised_ML/README.md) first. Notebook: [unsupervised_ml_tutorials.ipynb](unsupervised_ml_tutorials.ipynb).

You will watch centers walk to the middle of their groups, use an elbow plot when you have to choose k, and say what PCA does in one sentence before you look at the digits.

PCA finds the directions the cloud is longest in, and keeps those. The eigen-decomposition is in a folded cell.

<img src="assets/kmeans_step.png" alt="Assign points, move the center, repeat" width="480"/>

Try this after the notebook. Warm-up: refit with k=2 and k=4. Which picture would you trust? Stretch: plot `explained_variance_ratio_` for 10 components of the digits.

Next: [Section 4](../4_Deep_Learning/README.md).
