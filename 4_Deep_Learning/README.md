# 4 · Deep learning

<img src="assets/hero.gif" alt="A small network lighting up layer by layer" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/4_Deep_Learning/deep_learning_tutorials.ipynb)

| | |
| --- | --- |
| Difficulty | core is warm-up, autoencoder is stretch |
| Time | about 90 minutes on the CPU subsets |
| Notebook | [deep_learning_tutorials.ipynb](deep_learning_tutorials.ipynb) |

**You will be able to**

- Train a small MLP and a small CNN on a few thousand digits.
- See a convolution as a flashlight for edges.
- Build CIFAR with a 3-channel transform defined *before* the dataset.

The old notebook built CIFAR-10 with the MNIST transform, then defined the real transform too late. That is fixed.

`03_transfer_learning.py` freezes ResNet-18 and trains the last layer on 200 synthetic color photos at 96px. `SIPP_CIFAR=1` switches to real CIFAR-10. `SIPP_FULL=1` is the longer run. `04_object_detection.py` draws blobs by default. `SIPP_DETECT=1` runs Faster R-CNN and plots the original photo, not the normalized tensor.

Feature maps: `assets/feature_maps.png`.

## Try this

- `warm-up` — Shrink the MLP hidden layer from 64 to 8.
- `stretch` — Set the autoencoder hallway to 2 numbers and look at the reconstructions.
