# 10 · Applications

<img src="assets/hero.gif" alt="A photo gaining noise, then being pulled back" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/10_Applications/applications.ipynb)

| | |
| --- | --- |
| Difficulty | notebook is warm-up. YOLO, SAM, diffusion, and a local LLM are stretch. |
| Time | about 40 minutes, or an afternoon |
| Notebook | [applications.ipynb](applications.ipynb) |

**You will be able to**

- Read a sign, plot a waveform, and cut out a foreground on CPU.
- See a toy of denoising before anyone mentions a 4 GB model.
- Know which script needs a webcam, a GPU, or a checkpoint you do not have yet.

| Script | Default | Opt in |
| --- | --- | --- |
| `00_pose_estimation_mediapipe.py` | Stick figure. Tasks API if `pose_landmarker_lite.task` is present. | The old `mp.solutions` API is gone as of 0.10.31. |
| `01_face_mesh_mediapipe.py` | A drawn outline. | Same Tasks note. |
| `02_yolov8_webcam.py` | Bright blobs, or YOLO11 nano if ultralytics is installed. | `--camera`, `--weights yolov8n.pt` |
| `03_segment_anything.py` | GrabCut. | `--sam` plus a ViT-B checkpoint you download. Not ViT-H. |
| `04_text_to_image_diffusion.py` | Noise, then a blur. | `--full` loads `stable-diffusion-v1-5/stable-diffusion-v1-5`. The old `runwayml/stable-diffusion-v1-5` id 404s. |
| `05_ocr_tesseract.py` | Writes `assets/ocr_sample.png` and reads it if Tesseract is installed. | |
| `06_llama_cpp_demo.py` | Prints a prompt and exits. | `--model something.gguf` |
| `07_whisper_transcription.py` | Saves a waveform. | `SIPP_WHISPER=1` loads the tiny model. |

The hero gif of denoising is written when you run the notebook (`assets/hero.gif`).

## Try this

- `warm-up` — Move the GrabCut box off the candies.
- `stretch` — Install ultralytics and rerun the detector on `assets/sample.png`.
