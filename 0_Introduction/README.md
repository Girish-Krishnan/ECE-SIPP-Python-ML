# 0. The recycling-sorting robot

<img src="assets/hero.gif" alt="Cardboard, metal, and plastic sliding into bins" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/0_Introduction/workshop.ipynb)

About an hour if you work straight through. You can stop and come back. This is the first section. Nothing earlier is required.

You will explain a photo as three grids of numbers, write a color rule that sorts cardboard, metal, and plastic, and watch that rule fail on the messy photos. Then you will fit a logistic regression that recovers some of the gap, and name what it still cannot see. The saved trailer shows a neural net, a CNN, and a pretrained ResNet. You do not train them yourself. Leave `REGENERATE` set to False.

Work through [workshop.ipynb](workshop.ipynb) in order. The part that matters most is Level 2, where the handmade rule drops, and the scatter plot that shows why. The softmax bars and the optional math can wait.

## The dataset

`recycling/photos/` is a subset of [TrashNet](https://github.com/garythung/trashnet) (Gary Thung and Mindy Yang, Stanford CS 229, 2016, also on [Hugging Face](https://huggingface.co/datasets/garythung/trashnet)). The original repository is MIT licensed. Please cite it if you use the photos. The copyright notice is in `recycling/LICENSE.txt`.

120 photos each of cardboard, metal, and plastic, resized to 128 by 128, about 1 MB. A clone runs with no Kaggle account and no download.

- Level 1 has 87 obvious photos, brown boxes, silver cans, and colored bottles. The handmade rule gets every one.
- Level 2, on all 360 photos, the handmade rule is 45.8%. Guessing three equal classes is 33%.
- Level 2, on the held-out third, the photos the model never saw, the rule is 47.2%, logistic regression is 62.0%, a small CNN is 75.0%, and a frozen ResNet-18 with only the last layer trained is 87.0%.

The full TrashNet has six classes and 2,527 photos at 512 by 384. Glass, paper, and trash were left out so this section has three bins you can tell apart at a glance.

## Pictures worth a second look

The ruler's view on the obvious photos, then on every photo.

<p>
<img src="assets/scatter_level1.png" alt="Level 1, cardboard, metal, and plastic in three clouds a threshold can separate" width="420"/>
<img src="assets/scatter_level2.png" alt="Level 2, the same thresholds, and the three clouds overlap" width="420"/>
</p>

<img src="assets/pipeline.png" alt="A photo becomes three numbers, then a rule, then a bin" width="520"/>

<img src="assets/train_test.png" alt="Photos split into a training pile and a test pile" width="520"/>

A line snapping onto points, while a dot walks downhill on the error bowl.

<img src="assets/gradient_descent.gif" alt="A line fitting points, and a dot walking down an error bowl" width="520"/>

Three kinds of confidence, right, unsure, and confidently wrong.

<img src="assets/softmax.png" alt="Three softmax bar charts, confident and right, unsure, confident and wrong" width="520"/>

A boundary growing around cardboard, metal, and plastic. Squares, circles, and triangles, not color alone.

<img src="assets/decision_regions.gif" alt="Three recycling classes, squares circles and triangles, and a growing decision region" width="520"/>

Sliders in the notebook use `ipywidgets` and always draw a static figure first, so GitHub, Colab, and Jupyter all show the idea.

## Try this after the notebook

Warm-up. Move `REDNESS_MIN` until Level 1 breaks. Which bin do you misname first?

Stretch. Average every pixel, including the white board. Level 2 logistic accuracy should fall.

Next: [Section 1, Foundations](../1_Foundations/README.md).
