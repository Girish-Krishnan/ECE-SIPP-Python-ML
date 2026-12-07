"""Section landing pages. Same shape, different story."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Girish-Krishnan/ECE-SIPP-Python-ML"
BADGE = "https://colab.research.google.com/assets/colab-badge.svg"

PAGES = {
"1_Foundations/README.md": dict(
    title="1 · Foundations",
    hero="assets/hero.png",
    alt="A row of handwritten digits",
    notebook="foundations.ipynb",
    difficulty="warm-up",
    time="about 45 minutes",
    goals=[
        "Put rows in a table and ask the table a question.",
        "Look at iris flowers and digit photos before trusting a summary.",
        "Treat a missing number as a decision, not as a zero.",
    ],
    body="The scripts `00`–`03` match the notebook. The notebook draws the pair plot the old script had and the notebook used to skip.",
    tries=[
        "`warm-up` — `students.query(\"score > 80\")`. How many rows?",
        "`stretch` — Load a CSV from a lab class and make one labeled scatter.",
    ],
),
"2_Supervised_ML/README.md": dict(
    title="2 · Supervised learning",
    hero="assets/hero.gif",
    alt="A classification boundary growing",
    notebook="supervised_ml_tutorials.ipynb",
    difficulty="warm-up, from-scratch math is stretch",
    time="about 90 minutes",
    goals=[
        "See training as moving a line until the misses shrink.",
        "Watch k change a neighbor vote from jumpy to blurry.",
        "Draw the cut a logistic regression makes through two iris species.",
    ],
    body="Scripts: `00_linear_regression.py`, `02_knn_digits.py`, `03_perceptron.py`, `04_logistic_regression.py`. The boundary picture lives in the notebook.",
    tries=[
        "`warm-up` — Set k to 1 and to 50 on the moons. Which border memorized the noise?",
        "`stretch` — Add the third iris species. A single straight cut is no longer the whole story.",
    ],
),
"3_Unsupervised_ML/README.md": dict(
    title="3 · Unsupervised learning",
    hero="assets/hero.gif",
    alt="k-means centers walking toward three groups",
    notebook="unsupervised_ml_tutorials.ipynb",
    difficulty="warm-up, eigenvectors are stretch",
    time="about 60 minutes",
    goals=[
        "Watch centers walk to the middle of their groups.",
        "Use an elbow plot when someone asks for k.",
        "Say what PCA does in one sentence, then look at the digits.",
    ],
    body="One sentence for PCA: it finds the directions the cloud is longest in, and keeps those. The eigen-decomposition is in a folded cell.",
    tries=[
        "`warm-up` — Refit with k=2 and k=4. Which picture would you show a teammate?",
        "`stretch` — Plot `explained_variance_ratio_` for 10 components of the digits.",
    ],
),
"4_Deep_Learning/README.md": dict(
    title="4 · Deep learning",
    hero="assets/hero.gif",
    alt="A small network lighting up layer by layer",
    notebook="deep_learning_tutorials.ipynb",
    difficulty="core is warm-up, autoencoder is stretch",
    time="about 90 minutes on the CPU subsets",
    goals=[
        "Train a small MLP and a small CNN on a few thousand digits.",
        "See a convolution as a flashlight for edges.",
        "Build CIFAR with a 3-channel transform defined *before* the dataset.",
    ],
    body="""The color photos use a 3-channel transform, defined before the dataset is built.

`03_transfer_learning.py` freezes ResNet-18 and trains the last layer on 200 CIFAR photos at 96px. `SIPP_FULL=1` is the longer run. `04_object_detection.py` draws blobs by default. `SIPP_DETECT=1` runs Faster R-CNN and plots the original photo, not the normalized tensor.

Feature maps: `assets/feature_maps.png`.
""",
    tries=[
        "`warm-up` — Shrink the MLP hidden layer from 64 to 8.",
        "`stretch` — Set the autoencoder hallway to 2 numbers and look at the reconstructions.",
    ],
),
"5_NLP/README.md": dict(
    title="5 · Language",
    hero="assets/hero.png",
    alt="A bar chart of hand-scored words",
    notebook="nlp_tutorials.ipynb",
    difficulty="warm-up",
    time="about 60 minutes",
    goals=[
        "Tokenize a sentence. The notebook fetches the tokenizer data it needs.",
        "Turn sentences into word counts and classify a sentence you write.",
        "Know the difference between a feelings ruler and a downloaded sentiment model.",
    ],
    body="`03_sentiment_transformers.py` pins `distilbert-base-uncased-finetuned-sst-2-english` and skips cleanly if transformers is not installed. spaCy's `en_core_web_md` is not downloaded by default. `05_word_embeddings.py` uses a three-number toy until you install it.",
    tries=[
        "`warm-up` — Add a sentence of your own to the bag-of-words cell.",
        "`stretch` — `python -m spacy download en_core_web_sm` and rerun the name tagger.",
    ],
),
"6_OpenCV/README.md": dict(
    title="6 · Computer vision",
    hero="assets/hero.gif",
    alt="A photo becoming gray, blurred, edged, and cartooned",
    notebook="vision.ipynb",
    difficulty="warm-up",
    time="about 45 minutes",
    goals=[
        "Run gray, blur, edges, and a cartoon on one still photo.",
        "Use every script in this folder without a webcam.",
        "Say what a Haar cascade is, and that newer face detectors look different.",
    ],
    body="""Pass `--camera` to the scripts only when a webcam exists. The default reads `assets/sample.png`, which the script draws if it is missing, and writes `assets/out_*.png`.

`03_face_detection.py` can report zero faces. That is a result. Haar was built for a certain kind of portrait, not for a photo of a bottle.
""",
    tries=[
        "`warm-up` — Change the Canny thresholds and see which edges survive.",
        "`stretch` — Point `03_face_detection.py --image` at a portrait you are allowed to use.",
    ],
),
"7_Time_Series/README.md": dict(
    title="7 · Signals over time",
    hero="assets/hero.gif",
    alt="A forecast extending a seasonal wave",
    notebook="time_series_tutorials.ipynb",
    difficulty="warm-up",
    time="about 60 minutes",
    goals=[
        "Smooth CO₂ with a 12-month average and say why that is a low-pass filter.",
        "Split trend, season, and leftover.",
        "Forecast two held-out years and only then look at the error.",
    ],
    body="The series ships inside statsmodels (`datasets.co2`). No download. A spike in the autocorrelation at 12 months is the season.",
    tries=[
        "`warm-up` — Rolling window 3 versus 36. Which one still shows the year?",
        "`stretch` — Holt-Winters with `seasonal=None`. How much does the holdout error grow?",
    ],
),
"8_Reinforcement_Learning/README.md": dict(
    title="8 · Learning by trying",
    hero="assets/hero.gif",
    alt="Random pushes beside a controller that holds the pole",
    notebook="reinforcement_learning_tutorials.ipynb",
    difficulty="warm-up. Humanoid is an honest skip.",
    time="about 45 minutes",
    goals=[
        "State the loop: act, score, keep what lasted longer.",
        "Watch a random policy drop the pole and a linear controller hold it.",
        "Reach the mountain-car flag by pumping the valley, and know a short DQN may not.",
    ],
    body="""`00_train_cartpole.py` scores the hand-tuned controller. `SIPP_PPO=1` adds a 4000-step PPO run if stable-baselines3 is installed.

`01_train_mountaincar.py` uses a pump controller that reaches the flag. `SIPP_DQN=1` tries 3000 DQN steps and says so if the flag is missed.

`02_humanoid_ppo.py` exits immediately. Humanoid-v5 (v4 still exists) plus 10,000 steps does not walk. `SIPP_FULL=1` opts into that run anyway.
""",
    tries=[
        "`warm-up` — Set the tilt gain to 0. Count the steps until the pole falls.",
        "`stretch` — Compare the pump controller with `SIPP_DQN=1`.",
    ],
),
"9_Robotics/README.md": dict(
    title="9 · Robotics — the arm after the sort",
    hero="assets/hero.gif",
    alt="A two-link arm reaching toward a bin",
    notebook="robotics.ipynb",
    difficulty="warm-up if Section 0 made sense, stretch if you rewrite the arm",
    time="about 75 minutes",
    goals=[
        "Balance a cart-pole with four gains, and break it by making the pole heavier.",
        "Hold a pendulum that starts near the top, and fail from the bottom with the same PD law.",
        "Reach a bin with two-link trigonometry, then copy that motion from demonstrations.",
    ],
    body="""Physics is Gymnasium's cart-pole and pendulum. The pictures are drawn with matplotlib, so there is no game window and no MuJoCo install. The arm is numpy: law of cosines, then a PD loop on the joints.

This is the Level 2 lesson again. The same gains hold through 4.5 kg and fall at 4.6 kg (step 74, about 1.5 s). Eight kilograms is the far end of that sweep, not a separate demo. The eyes from Section 0 pick the bin. This arm can go there.

Also in `assets/`: `cartpole.gif`, `mass.gif`, `learning_curve.png`.
""",
    tries=[
        "`warm-up` — Drag the pole-mass slider from 4.4 kg to 4.6 kg.",
        "`stretch` — Ask the copycat arm for a target outside the demonstrations.",
    ],
),
"10_Applications/README.md": dict(
    title="10 · Applications",
    hero="assets/hero.gif",
    alt="A photo gaining noise, then being pulled back",
    notebook="applications.ipynb",
    difficulty="the notebook is an afternoon. YOLO, SAM, diffusion, and a local LLM are optional.",
    time="about 40 minutes, or an afternoon",
    goals=[
        "Read a sign, plot a waveform, and cut out a foreground on CPU.",
        "See a toy of denoising before anyone mentions a 4 GB model.",
        "Know which script needs a webcam, a GPU, or a checkpoint you do not have yet.",
    ],
    body="""| Script | Default | Opt in |
| --- | --- | --- |
| `00_pose_estimation_mediapipe.py` | Stick figure. | Uses a pose-model file when one is next to the script. |
| `01_face_mesh_mediapipe.py` | A drawn outline. | Same idea: a model file, or the drawing. |
| `02_yolov8_webcam.py` | Bright blobs, or YOLO11 nano if ultralytics is installed. | `--camera`, `--weights yolov8n.pt` |
| `03_segment_anything.py` | GrabCut. | `--sam` plus a ViT-B checkpoint you download. Not ViT-H. |
| `04_text_to_image_diffusion.py` | Noise, then a blur. | `--full` loads `stable-diffusion-v1-5/stable-diffusion-v1-5`. |
| `05_ocr_tesseract.py` | Writes `assets/ocr_sample.png` and reads it if Tesseract is installed. | |
| `06_llama_cpp_demo.py` | Prints a prompt and exits. | `--model something.gguf` |
| `07_whisper_transcription.py` | Saves a waveform. | `SIPP_WHISPER=1` loads the tiny model. |

The denoising animation at the top of this page is `assets/hero.gif`.
""",
    tries=[
        "`warm-up` — Move the GrabCut box off the items.",
        "`stretch` — Install ultralytics and rerun the detector on `assets/sample.png`.",
    ],
),
"Projects/README.md": dict(
    title="Projects",
    hero="../0_Introduction/assets/hero.gif",
    alt="Three project cards: a camera, a robot, a sensor log",
    notebook="dataset_projects.ipynb",
    difficulty="you pick",
    time="an afternoon to explore, a week for a real attempt",
    goals=[
        "Load Titanic, wine quality, and Palmer penguins.",
        "Leave with one ECE-shaped project: a camera, a sensor log, or a controller.",
        "Read the one-page note on using an LLM without lying to yourself.",
    ],
    body="""Also open [responsible_llm.ipynb](responsible_llm.ipynb) and [responsible_ai.md](responsible_ai.md).

Robotics-shaped starters, written out in the notebook:

- Retune the cart-pole after the pole mass changes.
- Eyes from Section 0 choose a bin, the two-link arm goes there.
- Pendulum swing-up: pump at the bottom, PD at the top, plot the energy.
""",
    tries=[
        "`warm-up` — Count the penguin rows you drop because of missing measurements.",
        "`stretch` — Write a half-page plan: input, output, the picture that would convince you, and the distribution shift that would break it.",
    ],
),
}


def badge(notebook_path: str) -> str:
    url = f"https://colab.research.google.com/github/{REPO}/blob/main/{notebook_path}"
    return f"[![Open In Colab]({BADGE})]({url})"


def main():
    for rel, page in PAGES.items():
        folder, name = rel.split("/", 1)
        notebook = f"{folder}/{page['notebook']}"
        goals = "\n".join(f"- {g}" for g in page["goals"])
        tries = "\n".join(f"- {t}" for t in page["tries"])
        text = f"""# {page['title']}

<img src="{page['hero']}" alt="{page['alt']}" width="520"/>

{badge(notebook)}

| | |
| --- | --- |
| Difficulty | {page['difficulty']} |
| Time | {page['time']} |
| Notebook | [{page['notebook']}]({page['notebook']}) |

**You will be able to**

{goals}

{page['body'].strip()}

## Try this

{tries}
"""
        path = ROOT / rel
        path.write_text(text)
        print("wrote", rel)


if __name__ == "__main__":
    main()
