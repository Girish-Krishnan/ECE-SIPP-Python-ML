# 6 · Computer vision

<img src="assets/hero.gif" alt="A photo becoming gray, blurred, edged, and cartooned" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/6_OpenCV/vision.ipynb)

| | |
| --- | --- |
| Difficulty | an afternoon of filters |
| Time | about 45 minutes |
| Notebook | [vision.ipynb](vision.ipynb) |

**You will be able to**

- Run gray, blur, edges, and a cartoon on one still photo.
- Use every script in this folder without a webcam.
- Say what a Haar cascade is, and that newer face detectors look different.

Pass `--camera` to the scripts only when a webcam exists. The default reads `assets/sample.png`, which the script draws if it is missing, and writes `assets/out_*.png`.

`03_face_detection.py` can report zero faces. That is a result. Haar was built for a certain kind of portrait, not for a drawing of a candy.

## Try this

- `warm-up` — Change the Canny thresholds and see which edges survive.
- `stretch` — Point `03_face_detection.py --image` at a portrait you are allowed to use.
