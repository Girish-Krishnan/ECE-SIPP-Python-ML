"""Applications notebook, project starters, and the responsible-AI notebook."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.build_explore import setup
from tools.nbutil import write_notebook


def applications():
    return [
        ("md", """
# Applications — things you can run this afternoon

**You will be able to**

- Read text out of a picture, or see exactly why that step was skipped.
- Watch a waveform and know what a transcription model would receive.
- Segment a foreground with GrabCut, and watch a toy "diffusion" denoise a photo.
- Know which scripts need a GPU, a webcam, or a multi-gigabyte download.

| | |
| --- | --- |
| Difficulty | mixed. This notebook is warm-up. SAM, real diffusion, and a local LLM are stretch. |
| Time | about 40 minutes for the notebook, an afternoon if you chase the stretch scripts |
| Needs | opencv, pillow, numpy. Tesseract, Whisper, YOLO, and MediaPipe are optional. |

The `.py` files default to a still image and exit 0 when a heavy weight is missing. Pass `--camera` only on a machine with a webcam.
"""),
        ("code", setup("10_Applications") + """
import wave
from PIL import Image as PILImage, ImageDraw, ImageFont
import cv2
from sippkit.anim import save_gif
from sippkit.candy import render_scene

scene = render_scene(np.random.default_rng(2))
scene.save("assets/sample.png")
scene.convert("RGB").save("assets/sample.jpg", quality=90)
print("Wrote assets/sample.png for the scripts in this folder.")
"""),
        ("md", """
## Read a sign

We draw a clean sign so there is always an image named `ocr_sample.png`. If the Tesseract program is installed, we read it. If not, the picture is still here and the script tells you the one package to install.
"""),
        ("code", """
sign = PILImage.new("RGB", (640, 160), "white")
pen = ImageDraw.Draw(sign)
pen.rectangle((8, 8, 632, 152), outline="black", width=3)
pen.text((30, 55), "SIPP ROBOTS READ THIS", fill="black")
sign.save("assets/ocr_sample.png")
display(sign)
text = None
try:
    import pytesseract
    text = pytesseract.image_to_string(np.asarray(sign))
except Exception as exc:
    print("Tesseract is not available in this environment:", type(exc).__name__)
    print("Install the program (apt install tesseract-ocr) and pip install pytesseract, then rerun.")
if text:
    print("Read:", text.strip())
"""),
        ("md", """
## A sound, before a speech model

`assets/sample.wav` is a short clip already in the repo. Plotting it needs only the standard library. Transcription (`07_whisper_transcription.py`) downloads a model and is off unless you set `SIPP_WHISPER=1`.
"""),
        ("code", """
wav_path = Path("assets/sample.wav")
if not wav_path.exists():
    wav_path = Path("../9_Applications/assets/sample.wav")  # safety if a checkout is mid-move
with wave.open(str(wav_path)) as handle:
    rate = handle.getframerate()
    channels = handle.getnchannels()
    frames = handle.readframes(handle.getnframes())
audio = np.frombuffer(frames, dtype=np.int16)
if channels > 1:
    audio = audio.reshape(-1, channels).mean(axis=1)
seconds = np.arange(len(audio)) / rate
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.plot(seconds, audio, color="#1F6F8B", lw=0.6)
ax.set_xlabel("seconds"); ax.set_ylabel("amplitude")
ax.set_title(f"sample.wav  ({len(audio)/rate:.1f} s, {rate} Hz)")
fig.tight_layout(); plt.show()
print("To transcribe: SIPP_WHISPER=1 python 07_whisper_transcription.py")
"""),
        ("md", """
## Cut out the foreground

GrabCut is a 2000s algorithm that is still a great way to *see* segmentation: you draw a box, it decides what is object and what is background. Segment Anything is the modern version and lives in `03_segment_anything.py`. The default there is GrabCut. `--sam` is the optional heavy checkpoint, and the script does not download a 2 GB file unless you ask.
"""),
        ("code", """
bgr = cv2.cvtColor(np.asarray(scene), cv2.COLOR_RGB2BGR)
mask = np.zeros(bgr.shape[:2], np.uint8)
h, w = mask.shape
rect = (w // 5, h // 5, 3 * w // 5, 3 * h // 5)
bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64)
cv2.grabCut(bgr, mask, rect, bg, fg, 3, cv2.GC_INIT_WITH_RECT)
keep = np.where((mask == 1) | (mask == 3), 255, 0).astype("uint8")
cut = bgr.copy(); cut[keep == 0] = (245, 240, 232)
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, image, title in zip(
    axes,
    [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), keep, cv2.cvtColor(cut, cv2.COLOR_BGR2RGB)],
    ["photo", "mask", "foreground"],
):
    ax.imshow(image if image.ndim == 3 else image, cmap=None if image.ndim == 3 else "gray")
    ax.set_title(title); ax.axis("off")
fig.suptitle("GrabCut: a box is enough to start a mask")
fig.tight_layout(); plt.show()
cv2.imwrite("assets/out_grabcut.png", cut)
"""),
        ("md", """
## Diffusion, the toy version

Real Stable Diffusion is a huge model. The id `runwayml/stable-diffusion-v1-5` was removed from Hugging Face; the script now points at `stable-diffusion-v1-5/stable-diffusion-v1-5` and only loads it with `--full`.

What you can see on a CPU in a second: add noise to a photo, then pull it back with a blur. That is not the trained model. It is the sentence "denoising, repeatedly" drawn so you can remember it.
"""),
        ("code", """
rng = np.random.default_rng(0)
clean = np.asarray(scene.resize((160, 90))).astype(np.float32)
frames = []
noisy = clean.copy()
for step in range(8):
    noisy = noisy + rng.normal(0, 18, noisy.shape)
    frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
for step in range(8):
    blur = cv2.GaussianBlur(np.clip(noisy, 0, 255).astype(np.uint8), (5, 5), 0).astype(np.float32)
    noisy = noisy * 0.45 + blur * 0.40 + clean * 0.15
    frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
save_gif(frames, "assets/hero.gif", fps=6)
display(Image(filename="assets/hero.gif"))
print("Left half of the gif adds noise. Right half pulls the photo back. A real diffusion model learned the second half.")
"""),
        ("md", """
## A pose, even with no webcam

MediaPipe's old `mp.solutions` API was removed in 0.10.31. The scripts use the Tasks API when the model file is present, and otherwise draw the stick figure a pose model would return, so you can see the output shape without a camera.

## Try this

- `warm-up` — Change the GrabCut rectangle so it misses the candies. What does the mask do?
- `stretch` — `python 02_yolov8_webcam.py` on the still image (no `--camera`). The first run downloads a small YOLO weight.
- `stretch, GPU` — `python 04_text_to_image_diffusion.py --full` only if you have a GPU and the disk space. Read the warning in the script first.
"""),
        ("code", """
# The 33 landmarks of a standing person, drawn by hand so the picture exists offline.
# Coordinates are roughly a front view in a unit box.
joints = {
    "nose": (0.50, 0.18), "l_shoulder": (0.38, 0.32), "r_shoulder": (0.62, 0.32),
    "l_elbow": (0.30, 0.48), "r_elbow": (0.70, 0.48), "l_wrist": (0.26, 0.62), "r_wrist": (0.74, 0.62),
    "l_hip": (0.42, 0.58), "r_hip": (0.58, 0.58), "l_knee": (0.40, 0.75), "r_knee": (0.60, 0.75),
    "l_ankle": (0.38, 0.92), "r_ankle": (0.62, 0.92),
}
bones = [("nose","l_shoulder"),("nose","r_shoulder"),("l_shoulder","r_shoulder"),
         ("l_shoulder","l_elbow"),("l_elbow","l_wrist"),("r_shoulder","r_elbow"),("r_elbow","r_wrist"),
         ("l_shoulder","l_hip"),("r_shoulder","r_hip"),("l_hip","r_hip"),
         ("l_hip","l_knee"),("l_knee","l_ankle"),("r_hip","r_knee"),("r_knee","r_ankle")]
fig, ax = plt.subplots(figsize=(3.4, 4.6))
for a, b in bones:
    ax.plot([joints[a][0], joints[b][0]], [1-joints[a][1], 1-joints[b][1]], color="#1F6F8B", lw=2)
ax.scatter([p[0] for p in joints.values()], [1-p[1] for p in joints.values()], color="#E0A106", zorder=3)
ax.set_aspect("equal"); ax.axis("off")
ax.set_title("What a pose model returns: joints and bones")
fig.tight_layout(); plt.show()
"""),
    ]


def projects():
    return [
        ("md", """
# Project starters

Bring a question from lab, a robot, or a dataset you care about. The tables below are classic practice. The list under them is closer to what an ECE internship actually looks like.

**You will be able to** load three real tables, and leave with a project you could finish in a week.

| | |
| --- | --- |
| Difficulty | your choice |
| Time | an afternoon to explore, a week for a project |
"""),
        ("code", setup("Projects") + """
import pandas as pd
URLS = {
    "titanic": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
    "wine": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    "penguins": "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/master/inst/extdata/penguins.csv",
}
frames = {}
for name, url in URLS.items():
    try:
        kwargs = {"sep": ";"} if name == "wine" else {}
        frames[name] = pd.read_csv(url, **kwargs)
        print(f"{name:10s} {frames[name].shape}")
    except Exception as exc:
        print(f"{name:10s} could not be downloaded ({type(exc).__name__}). Try again on a network.")
if "penguins" in frames:
    fig, ax = plt.subplots(figsize=(5.4, 4))
    for species, part in frames["penguins"].dropna(subset=["bill_length_mm", "bill_depth_mm"]).groupby("species"):
        ax.scatter(part["bill_length_mm"], part["bill_depth_mm"], s=18, label=species)
    ax.set_xlabel("bill length (mm)"); ax.set_ylabel("bill depth (mm)")
    ax.set_title("Palmer penguins — a scatter before a model")
    ax.legend(); fig.tight_layout(); plt.show()
"""),
        ("md", """
## Ideas that fit this program

**Tables (warm-up)**

- Titanic: who survived? Handle missing ages, and do not trust accuracy alone (most passengers did not survive).
- Wine quality: predict the score from chemistry. Look at which measurement the model relies on.
- Penguins: classify the species from the bill. Then remove one measurement and see what breaks.

**Eyes (from Section 0 and OpenCV)**

- Photograph three objects on your desk and beat a color rule with logistic regression, on purpose, the way the candy lab did.
- Resistor stripe reader, or "is this solder joint shiny?" from a phone photo. Start with color features. A CNN is the stretch.
- Line follower from a camera: threshold the tape, estimate its angle, and that angle is already a control signal.

**Arms and controllers (from the robotics section)**

- Balance the cart-pole after you change the pole mass. Retune the four gains by hand, then let guess-and-check do it.
- Two-link arm that drops a candy in a bin chosen by the Section 0 classifier. The eyes pick the bin. The arm already knows how to reach.
- Pendulum swing-up: pump at the bottom, catch with PD at the top. Plot energy over time.

**Signals**

- A lab sensor log (temperature, a motor current, an EEG snippet from an open dataset). Moving average, then a forecast, then one sentence on what the model got wrong.

**Language, carefully**

- Sort lab notes into "setup" and "result" with a bag of words. Then read `responsible_ai.md` before you ask an LLM to write the report.

## Try this

- `warm-up` — For penguins, drop rows with missing measurements and print how many you lost.
- `stretch` — Pick one idea above and write a half-page plan: what is the input, what is the output, what picture would convince you it works, what would a distribution shift look like.
"""),
    ]


def responsible():
    return [
        ("md", """
# Using an LLM without lying to yourself

This notebook does not call a paid API. It shows the shape of a careful call, and a checklist you can run with no key.

Read `responsible_ai.md` next to this file. It is the short version your writeup should survive.
"""),
        ("code", setup("Projects") + """
import os
checklist = [
    "I did not paste private data, student records, or unpublished lab measurements.",
    "I can point at which sentences the model drafted and which ones I wrote.",
    "Every number in the draft was recomputed by my code, not copied from the chat.",
    "I know the course policy on assistance, and this use fits it.",
    "I asked for an explanation or a critique, not for the finished assignment.",
]
print("Before you send a prompt, all five should be true:")
for item in checklist:
    print(" [ ]", item)

def draft_plan(goal: str) -> str:
    # A stand-in assistant: a template, no network, no key.
    return (
        f"Plan sketch for: {goal}\\n"
        "1. What is the input (a photo, a sensor log, a table)?\\n"
        "2. What is the output (a class, a torque, a forecast)?\\n"
        "3. What picture would show it working?\\n"
        "4. What change in the world would break it (light, mass, a new population)?\\n"
        "5. Which numbers will you compute yourself?\\n"
    )

print(draft_plan("sort candies, then move the arm to the right bin"))

key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not key:
    print("No API key in the environment. That is the default, and this notebook is done.")
    print("If a course gives you a key later, send the checklist, not the whole dataset.")
else:
    print("A key is set. This notebook still does not send your project text anywhere.")
"""),
        ("md", """
## The shape of a real call, left unsent

```python
# Do not paste private data into `goal`.
# Prefer the provider your course names. Check the price. Log what you sent.
# response = client.responses.create(model="...", input=draft_plan(goal))
```

If a teammate (or a model) labels ten examples for you, you still open every label. A wrong label teaches the next model the wrong rule. That is the candy lab with the names swapped.
"""),
    ]


if __name__ == "__main__":
    write_notebook(ROOT / "10_Applications/applications.ipynb", applications())
    write_notebook(ROOT / "Projects/dataset_projects.ipynb", projects())
    write_notebook(ROOT / "Projects/responsible_llm.ipynb", responsible())
