# 3 · Unsupervised learning

<img src="assets/hero.gif" alt="k-means centers walking toward three groups" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/3_Unsupervised_ML/unsupervised_ml_tutorials.ipynb)

| | |
| --- | --- |
| Difficulty | warm-up, eigenvectors are stretch |
| Time | about 60 minutes |
| Notebook | [unsupervised_ml_tutorials.ipynb](unsupervised_ml_tutorials.ipynb) |

**You will be able to**

- Watch centers walk to the middle of their groups.
- Use an elbow plot when someone asks for k.
- Say what PCA does in one sentence, then look at the digits.

One sentence for PCA: it finds the directions the cloud is longest in, and keeps those. The eigen-decomposition is in a folded cell.

## Try this

- `warm-up` — Refit with k=2 and k=4. Which picture would you show a teammate?
- `stretch` — Plot `explained_variance_ratio_` for 10 components of the digits.
