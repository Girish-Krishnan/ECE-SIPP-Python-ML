# 10. Applications

<img src="assets/hero.gif" alt="A photo gaining noise, then being pulled back" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/10_Applications/applications.ipynb)

About 40 minutes, or an afternoon if you chase the optional scripts. Do [Section 6](../6_OpenCV/README.md) first. Notebook: [applications.ipynb](applications.ipynb).

You will read a sign, plot a waveform, and cut out a foreground on CPU. You will see a toy of denoising before anyone mentions a 4 GB model, and know which script needs a webcam, a GPU, or a checkpoint you do not have yet.

| Script | Default | Opt in |
| --- | --- | --- |
| `00_pose_estimation_mediapipe.py` | Stick figure. | Uses a pose-model file when one is next to the script. |
| `01_face_mesh_mediapipe.py` | A drawn outline. | A model file, or the drawing. |
| `02_yolov8_webcam.py` | Bright blobs, or YOLO11 nano if ultralytics is installed. | `--camera`, `--weights yolov8n.pt` |
| `03_segment_anything.py` | GrabCut. | `--sam` plus a ViT-B checkpoint you download. |
| `04_text_to_image_diffusion.py` | Noise, then a blur. | `--full` loads `stable-diffusion-v1-5/stable-diffusion-v1-5`. |
| `05_ocr_tesseract.py` | Writes `assets/ocr_sample.png` and reads it if Tesseract is installed. | |
| `06_llama_cpp_demo.py` | Prints a prompt and exits. | `--model something.gguf` |
| `07_whisper_transcription.py` | Saves a waveform. | `SIPP_WHISPER=1` loads the tiny model. |

<img src="assets/denoise_idea.png" alt="A photo gets noise, then a blur pulls it back" width="480"/>

The denoising animation at the top of this page is `assets/hero.gif`.

Try this after the notebook. Warm-up: move the GrabCut box off the items. Stretch: install ultralytics and rerun the detector on `assets/sample.png`.

Next: [Projects](../Projects/README.md).
