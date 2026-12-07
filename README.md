<h1 align="center">UCSD ECE Summer Internship Prep Program</h1>
<h2 align="center">Python, machine learning, and a robot that sorts recycling</h2>
<p align="center">Girish Krishnan · <a href="https://www.linkedin.com/in/girk">LinkedIn</a> · <a href="https://github.com/Girish-Krishnan">GitHub</a></p>

<p align="center">
  <img src="0_Introduction/assets/hero.gif" alt="Cardboard, metal, and plastic riding a belt into three bins" width="520"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%20%E2%80%93%203.12-blue.svg" alt="Python 3.11–3.12"/>
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License"/>
  <img src="https://img.shields.io/badge/hardware-CPU%20is%20enough-orange.svg" alt="CPU is enough"/>
</p>

This is a workshop for incoming ECE freshmen and transfer students. Many of you have not taken linear algebra or a probability course yet. The pictures come first. The formulas are optional and folded out of the way.

**Section 0 is live, about 60 minutes.** Girish drives. You run the short cells. Everything after that is yours to explore.

## Learning path

```mermaid
flowchart TD
  live["0 · Live hour<br/>recycling-sorting robot"] --> found["1 · Foundations<br/>tables and plots"]
  found --> sup["2 · Supervised<br/>lines and boundaries"]
  sup --> unsup["3 · Unsupervised<br/>groups and squashing"]
  sup --> deep["4 · Deep learning<br/>layers and filters"]
  deep --> vision["6 · Computer vision<br/>filters you can see"]
  deep --> lang["5 · Language<br/>words as numbers"]
  unsup --> deep
  found --> time["7 · Signals over time"]
  sup --> rl["8 · Learning by trying"]
  rl --> arm["9 · Robotics<br/>the arm after the sort"]
  vision --> apps["10 · Applications<br/>this afternoon vs needs a GPU"]
  arm --> projects["Projects"]
  apps --> projects
```

## Sections

| | Section | What it feels like | Time | Start |
| --- | --- | --- | --- | --- |
| 0 | [The recycling robot](0_Introduction/README.md) | Live, together. A rule you write, then one the computer writes. | 60 min | [notebook](0_Introduction/workshop.ipynb) |
| 1 | [Foundations](1_Foundations/README.md) | Tables, flowers, tiny digit photos, missing numbers. | 45 min | [notebook](1_Foundations/foundations.ipynb) |
| 2 | [Supervised](2_Supervised_ML/README.md) | Fit a line. Watch a border move. | 90 min | [notebook](2_Supervised_ML/supervised_ml_tutorials.ipynb) |
| 3 | [Unsupervised](3_Unsupervised_ML/README.md) | Groups with no answer key. Squash a cloud. | 60 min | [notebook](3_Unsupervised_ML/unsupervised_ml_tutorials.ipynb) |
| 4 | [Deep learning](4_Deep_Learning/README.md) | Layers, filters, a compressor for digits. | 90 min | [notebook](4_Deep_Learning/deep_learning_tutorials.ipynb) |
| 5 | [Language](5_NLP/README.md) | Counts of words, a feelings ruler. | 60 min | [notebook](5_NLP/nlp_tutorials.ipynb) |
| 6 | [Computer vision](6_OpenCV/README.md) | Gray, edges, cartoon. No webcam required. | 45 min | [notebook](6_OpenCV/vision.ipynb) |
| 7 | [Signals over time](7_Time_Series/README.md) | CO₂, seasons, a forecast that did not peek. | 60 min | [notebook](7_Time_Series/time_series_tutorials.ipynb) |
| 8 | [Learning by trying](8_Reinforcement_Learning/README.md) | A pole, a valley, an honest humanoid note. | 45 min | [notebook](8_Reinforcement_Learning/reinforcement_learning_tutorials.ipynb) |
| 9 | [Robotics](9_Robotics/README.md) | PD control, a heavier pole, a two-link arm. | 75 min | [notebook](9_Robotics/robotics.ipynb) |
| 10 | [Applications](10_Applications/README.md) | OCR, a waveform, GrabCut, a toy denoiser. | 40 min | [notebook](10_Applications/applications.ipynb) |
| | [Projects](Projects/README.md) | Starters, including the robot, and a page on LLMs. | a week | [ideas](Projects/dataset_projects.ipynb) |

## Setup

**Colab, which is the path to use during the live hour.** Open this notebook, run the first cell, and stay on a CPU runtime. The first cell clones the repo so the pictures resolve.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/0_Introduction/workshop.ipynb)

**Your laptop, lite.** Section 0 and the robotics section. Python 3.11 or 3.12.

```bash
git clone https://github.com/Girish-Krishnan/ECE-SIPP-Python-ML.git
cd ECE-SIPP-Python-ML
pip install -r requirements-lite.txt
```

That file pins the versions this workshop was last run with, including a CPU build of PyTorch.

**Your laptop, the rest of the sections:**

```bash
pip install -r requirements.txt
```

Exercises tagged `warm-up` change one number. Exercises tagged `stretch` ask for a new idea. Those two words are the difficulty labels on the try-this lists.

**Optional and heavy** (YOLO, Whisper, a local LLM, real diffusion): read `requirements-full.txt` and uncomment one line at a time. The scripts run without those packages and tell you what they skipped.

## The recycling photos

Section 0 uses a small subset of [TrashNet](https://github.com/garythung/trashnet) (Gary Thung and Mindy Yang, MIT license). 120 photos each of cardboard, metal, and plastic, at 128 px, committed in the repo. A handmade color rule works on the obvious photos and fails on the rest. Logistic regression on those same numbers recovers part of the gap. A CNN, and especially a frozen ResNet, recover more, because they see shape. Details and the citation are in [0_Introduction/README.md](0_Introduction/README.md).

## A year or two from now

These are Girish's own projects, past the scope of this workshop. Fun to browse after you have built the recycling robot, not before.

- [Neural net from scratch in C++ and CUDA](https://github.com/Girish-Krishnan/CUDA-CPP-NeuralNet)
- [Q-learning on a maze, in CUDA](https://github.com/Girish-Krishnan/Multi-Agent-Q-Learning-CUDA)
- [Introductory RL assignments](https://github.com/Girish-Krishnan/AI-Algorithms)
- [GAN for video prediction](https://github.com/Girish-Krishnan/FutureGAN-HMDB-Video-Prediction)
- [Deepfake detection](https://github.com/Girish-Krishnan/Deepfake-Detection)
- [Galaxy images](https://github.com/Girish-Krishnan/Computer-Vision-Galaxy-Classification)
- [Mobile robot manipulation](https://github.com/Girish-Krishnan/MPC-and-RL-Mobile-Manipulator)
- [Physics-informed waveform inversion](https://github.com/Girish-Krishnan/ECE-228-Final-Project)
- [Story generation](https://github.com/Girish-Krishnan/Visual-Textual-Story-Generation)
- [Laser line segmentation](https://github.com/Girish-Krishnan/Semantic-Segmentation-Laser-Line-Detection)
- [X-ray GAN and VAE](https://github.com/Girish-Krishnan/X-Ray-Image-GAN-VAE)
- [Music transformers](https://github.com/sdubnov/ML4Music-HW/blob/main/Assignment%2010%20PyTorch.ipynb)
