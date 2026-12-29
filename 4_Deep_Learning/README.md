# 4. Deep learning

<img src="assets/hero.gif" alt="A small network lighting up layer by layer" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/4_Deep_Learning/deep_learning_tutorials.ipynb)

About 90 minutes on the CPU subsets. Do [Section 2](../2_Supervised_ML/README.md) and [Section 3](../3_Unsupervised_ML/README.md) first. Notebook: [deep_learning_tutorials.ipynb](deep_learning_tutorials.ipynb).

You will train a small MLP and a small CNN on a few thousand digits, see a convolution as a flashlight for edges, and build CIFAR with a 3-channel transform defined before the dataset.

The color photos use a 3-channel transform, defined before the dataset is built. `03_transfer_learning.py` freezes ResNet-18 and trains the last layer on 200 CIFAR photos at 96 px. `SIPP_FULL=1` is the longer run. `04_object_detection.py` draws blobs by default. `SIPP_DETECT=1` runs Faster R-CNN and plots the original photo, not the normalized tensor.

<img src="assets/layer.png" alt="Three inputs, a weighted sum, a ReLU bend, and a score" width="520"/>

<img src="assets/convolution.png" alt="A 3 by 3 window on a grid, beside one edge kernel" width="520"/>

Feature maps: `assets/feature_maps.png`.

Try this after the notebook. Warm-up: shrink the MLP hidden layer from 64 to 8. Stretch: set the autoencoder hallway to 2 numbers and look at the reconstructions.

Next: [Section 5](../5_NLP/README.md).
