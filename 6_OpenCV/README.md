# 6. Computer vision

<img src="assets/hero.gif" alt="A photo becoming gray, blurred, edged, and cartooned" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/6_OpenCV/vision.ipynb)

About 45 minutes. Do [Section 0](../0_Introduction/README.md) first. Notebook: [vision.ipynb](vision.ipynb).

You will run gray, blur, edges, and a cartoon on one still photo, use every script in this folder without a webcam, and say what a Haar cascade is.

Pass `--camera` to the scripts only when a webcam exists. The default reads `assets/sample.png`, which the script draws if it is missing, and writes `assets/out_*.png`.

`03_face_detection.py` can report zero faces. That is a result. Haar was built for a certain kind of portrait, not for a photo of a bottle.

<img src="assets/filter_pipeline.png" alt="A photo becomes gray, then blur, then edges" width="520"/>

Try this after the notebook. Warm-up: change the Canny thresholds and see which edges survive. Stretch: point `03_face_detection.py --image` at a portrait you are allowed to use.

Next: [Section 7](../7_Time_Series/README.md).
