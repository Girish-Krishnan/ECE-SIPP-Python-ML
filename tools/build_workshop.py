"""Author the live Section 0 notebook."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.nbutil import write_notebook

SETUP = r'''
import importlib, os, subprocess, sys
from pathlib import Path

def find_root():
    here = Path.cwd().resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "sippkit" / "__init__.py").exists():
            return candidate
    return None

ROOT = find_root()
if ROOT is None:
    dest = Path("/content/ECE-SIPP-Python-ML")
    if not dest.exists():
        subprocess.check_call([
            "git", "clone", "--depth", "1",
            "https://github.com/Girish-Krishnan/ECE-SIPP-Python-ML.git",
            str(dest),
        ])
    os.chdir(dest / "0_Introduction")
    ROOT = find_root()
os.chdir(ROOT / "0_Introduction")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

needed = [
    ("numpy", "numpy"), ("matplotlib", "matplotlib"), ("pillow", "PIL"),
    ("scikit-learn", "sklearn"), ("torch", "torch"), ("torchvision", "torchvision"),
    ("ipywidgets", "ipywidgets"),
]
missing = []
for pip_name, module in needed:
    try:
        importlib.import_module(module)
    except Exception:
        missing.append(pip_name)
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
print("Project root:", ROOT)
'''

CELLS = [
("md", r'''
# The recycling-sorting robot

One hour. A conveyor belt. Three bins: cardboard, metal, and plastic. We will build the robot's eyes, starting with the dumbest idea that could work.

| Minutes | What we do |
| --- | --- |
| 0–4 | The warehouse story |
| 4–16 | Pictures are grids of numbers. Invent a rule together. |
| 16–32 | The rule nails the obvious photos, then the messy ones arrive |
| 32–50 | Let the computer write the rule (logistic regression) |
| 50–60 | Trailer: a small net, a CNN, a pretrained ResNet. We *watch* these. We do not retrain them live. |

> **Speaker note.** You drive. Students run the short cells with you. Do not retrain the CNN during the hour. If you are behind, cut the slider contest and the softmax bars. Do not cut the Level 2 surprise or the scatter plot.

> **How to follow along.** Colab: run the setup cell (it clones this repo). Laptop: open this notebook from a clone of the repo. CPU is enough.
'''),
("code", SETUP + r'''
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
from PIL import Image as PILImage
from sippkit.recycle import (
    CLASSES, ensure_dataset, extract_features, hand_rule, load_level, object_mask, render_scene,
)
from sippkit.style import CLASS_COLORS, apply_style

apply_style()
ensure_dataset()
print("Dataset is ready. Level 1 and Level 2 photos are in this folder.")
'''),
("md", r'''
## The story

A warehouse robot watches a belt and pushes each item into the right bin. Real plants, such as AMP Robotics, already do this with bottles, cans, and boxes.

The photos are a small subset of **TrashNet** (Gary Thung and Mindy Yang, Stanford CS 229, 2016): real phone pictures of objects on a white posterboard. The original repository is MIT licensed. Please cite it: <https://github.com/garythung/trashnet>. The full set is also on <https://huggingface.co/datasets/garythung/trashnet>. We kept 120 photos each of cardboard, metal, and plastic, resized to 128 px, so a fresh clone runs with no download.

> **Speaker note.** Point at the belt. "Today we only build the eyes. Section 9 is what happens when the machine itself changes."
'''),
("code", r'''
display(Markdown("**Three items on the belt. The robot has to say which bin.**"))
display(render_scene().resize((640, 320)))
display(Markdown("**A close look. Cardboard is brown. Metal glints. Plastic is the rest, and that is already a guess.**"))
from sippkit.recycle import representative
fig, axes = plt.subplots(1, 3, figsize=(8, 2.8))
for ax, kind in zip(axes, CLASSES):
    ax.imshow(PILImage.open(representative(kind)))
    ax.set_title(kind, color=CLASS_COLORS[kind])
    ax.axis("off")
fig.tight_layout()
plt.show()
'''),
("md", r'''
## Step 1 — Look before you code

> **Think-pair-share, 2 minutes.** Look at nine photos. What would make this easy? What would make it hard? A crushed can, a clear bottle, a printed box, the white board showing through? Write one sentence. No machine learning yet.
'''),
("code", r'''
paths, labels = load_level(1)
picked = []
for kind in CLASSES:
    picked.extend([path for path in paths if labels[path.name] == kind][:3])
fig, axes = plt.subplots(3, 3, figsize=(6.2, 6.2))
for ax, path in zip(axes.ravel(), picked):
    ax.imshow(PILImage.open(path))
    ax.set_title(labels[path.name], color=CLASS_COLORS[labels[path.name]])
    ax.axis("off")
fig.suptitle("Level 1 — the obvious photos")
fig.tight_layout()
plt.show()
'''),
("md", r'''
## Step 2 — A picture is a grid of numbers

Every pixel has three numbers: red, green, and blue, each from 0 to 255. That is the whole camera. There is no "cardboard" in the file until we decide how to measure one.

> **Speaker note.** Open one channel and say the word "number" out loud. This is the bridge from ECE signals to machine learning.
'''),
("code", r'''
img = np.asarray(PILImage.open(paths[0]).convert("RGB"))
print("shape (height, width, channels):", img.shape, "dtype", img.dtype)
fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
axes[0].imshow(img)
axes[0].set_title("all three")
for ax, channel, name, cmap in zip(axes[1:], range(3), ["red", "green", "blue"], ["Reds", "Greens", "Blues"]):
    shown = ax.imshow(img[:, :, channel], cmap=cmap, vmin=0, vmax=255)
    ax.set_title(name)
    fig.colorbar(shown, ax=ax, fraction=0.046)
for ax in axes:
    ax.axis("off")
fig.tight_layout()
plt.show()
'''),
("md", r'''
## Step 3 — Invent a rule together

> **Think-pair-share, 3 minutes.** You may not use a library. You may look at the photos. Write a rule in plain English that a robot could follow.

The white posterboard is not the object. The **ruler** is the measurement that ignores those near-white pixels and keeps three numbers from what is left:

- **Redness:** average red minus average blue. Cardboard is brown, so this is high.
- **Saturation:** how far the color is from gray.
- **Shininess:** the fraction of object pixels in the brightest tail. Cans glint.

The rule we will score:

- If it is brown and saturated, call it cardboard.
- Otherwise, if it is gray and glinty, call it metal.
- Otherwise call it plastic.

`REDNESS_MIN` and `SAT_CARDBOARD` are the two knobs.
'''),
("code", r'''
REDNESS_MIN = 22
SAT_CARDBOARD = 15

def classify(img, redness_min=REDNESS_MIN, sat_cardboard=SAT_CARDBOARD):
    return hand_rule(extract_features(img), redness_min=redness_min, sat_cardboard=sat_cardboard)

sample = np.asarray(PILImage.open(paths[0]).convert("RGB"))
mask = object_mask(sample)
redness, saturation, shininess = extract_features(sample)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2))
axes[0].imshow(sample)
axes[0].set_title(labels[paths[0].name])
axes[1].imshow(mask, cmap="gray")
axes[1].set_title(f"ruler  redness {redness:.0f}  sat {saturation:.0f}")
for ax in axes:
    ax.axis("off")
fig.tight_layout()
plt.show()
print("The bright mask is the ruler: it throws away the white board.")
print("Rule says:", classify(sample), "  label is:", labels[paths[0].name])
'''),
("md", r'''
## Step 4 — Does the rule work?

A **confusion matrix** is a tally. Rows are the truth. Columns are the robot's guess. The diagonal is "got it right." Off the diagonal is a mix-up.

> **Speaker note.** Read one cell of the matrix in a sentence: "truth was metal, robot said plastic, this many times."
'''),
("code", r'''
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score

def score_rule(level, redness_min=REDNESS_MIN, sat_cardboard=SAT_CARDBOARD):
    paths, labels = load_level(level)
    truth, pred = [], []
    for path in paths:
        img = np.asarray(PILImage.open(path).convert("RGB"))
        truth.append(labels[path.name])
        pred.append(classify(img, redness_min, sat_cardboard))
    return paths, labels, truth, pred

paths, labels, truth, pred = score_rule(1)
print(f"Level 1 accuracy: {accuracy_score(truth, pred):.1%}")
fig, ax = plt.subplots(figsize=(4.4, 4))
ConfusionMatrixDisplay.from_predictions(truth, pred, labels=list(CLASSES), ax=ax, cmap="Blues")
ax.set_title("Level 1 — handmade rule")
plt.show()
'''),
("md", r'''
## Step 5 — Every photo, not just the obvious ones

Same rule. Level 2 is all 360 photos, including the crushed cans and the clear bottles. Level 1 was the ones we picked because they looked easy.

> **Speaker note.** Run the next cell before you explain it. Let the accuracy land. Then ask: "Which quiet assumption just died?"

> **Class contest, 4 minutes.** In pairs, change `REDNESS_MIN` or `SAT_CARDBOARD` in the rule cell and rerun the scorer. Highest Level 2 accuracy wins. You will feel why hand-tuning hurts.
'''),
("code", r'''
# Rerun this after you edit REDNESS_MIN / SAT_CARDBOARD above. This cell reads those globals.
paths2, labels2, truth2, pred2 = score_rule(2)
level2_all = accuracy_score(truth2, pred2)
print(f"Handmade rule on all {len(truth2)} photos: {level2_all:.1%}")
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.bar(["handmade rule\non all photos"], [level2_all * 100], color="#1F6F8B")
ax.axhline(100 / 3, color="#1C2430", ls="--", lw=1.5, label="guessing, 33%")
ax.set_ylim(0, 105)
ax.set_ylabel("accuracy (%)")
ax.set_title("Level 2 — every photo, not a picked subset")
ax.legend()
fig.tight_layout()
plt.show()
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
ConfusionMatrixDisplay.from_predictions(truth2, pred2, labels=list(CLASSES), ax=axes[0], cmap="Oranges")
axes[0].set_title("Level 2 — same handmade rule")
wrong = [p for p, t, g in zip(paths2, truth2, pred2) if t != g]
right = [p for p, t, g in zip(paths2, truth2, pred2) if t == g]
thumbs = [np.asarray(PILImage.open(p).resize((96, 96))) for p in (wrong[:3] + right[:1])]
axes[1].imshow(np.concatenate(thumbs, axis=1))
axes[1].axis("off")
axes[1].set_title("3 mistakes, then 1 success")
fig.tight_layout()
plt.show()
'''),
("md", r'''
## Step 6 — The same three numbers, drawn

Random guessing gets 1 in 3, about 33%. Our rule beats that, but not by much. The bar above is the rule on all 360 photos. The number on the photos it never saw is in the logistic-regression cell, and it is close to this one.

The ruler did not fail because we measured the wrong pixel in the middle. It failed because brown / gray / everything-else is too small a story for real photos. A blue bottle and a blue can can share a color. The shape is still in the picture, and three numbers throw it away.

Those three numbers are the **features**. Machine learning, for the rest of the hour, means: keep the features, and let an algorithm set the thresholds.
'''),
("code", r'''
example = np.asarray(PILImage.open(paths2[0]).convert("RGB"))
features = extract_features(example)
names = ["redness", "saturation", "shininess"]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
axes[0].imshow(example)
axes[0].set_title(labels2[paths2[0].name])
axes[0].axis("off")
axes[1].barh(names[::-1], features[::-1], color="#1F6F8B")
axes[1].set_xlim(0, 100)
axes[1].set_xlabel("score, 0-100")
axes[1].set_title("three numbers from the object")
fig.tight_layout()
plt.show()

def table(level):
    paths, labels = load_level(level)
    X, y = [], []
    for path in paths:
        img = np.asarray(PILImage.open(path).convert("RGB"))
        X.append(extract_features(img))
        y.append(labels[path.name])
    return np.asarray(X), np.asarray(y)

from sippkit.show import recycle_scatter_figure
display(recycle_scatter_figure(1))
plt.show()
display(Markdown("Level 1: the obvious photos sit where the rule expects them. Squares, circles, and triangles are the three classes."))
display(recycle_scatter_figure(2))
plt.show()
display(Markdown("Level 2: the same lines, and the clouds overlap. Color was never the whole object."))
'''),
("md", r'''
### Drag the thresholds

The sliders are the class contest, in widget form. On GitHub, and anywhere widgets are unavailable, you still get the static figure from the cell above. In Colab or Jupyter, drag the two thresholds and watch Level 2.

> **Speaker note.** Ask someone to drag the redness line through the cardboard cloud on Level 1 and say what breaks.
'''),
("code", r'''
def show_thresholds(redness_min=22, sat_cardboard=15, level=1):
    fig = recycle_scatter_figure(level, redness_min=redness_min, sat_cardboard=sat_cardboard)
    display(fig)
    plt.close(fig)

show_thresholds()
try:
    import ipywidgets as widgets
    live = widgets.interactive(
        show_thresholds,
        redness_min=widgets.IntSlider(min=0, max=60, step=1, value=22, description="redness"),
        sat_cardboard=widgets.IntSlider(min=0, max=40, step=1, value=15, description="saturation"),
        level=widgets.RadioButtons(options=[1, 2], description="level"),
    )
    display(live)
except Exception as exc:
    print("Sliders need a live Jupyter or Colab kernel. The static figure above is the fallback.")
    print(type(exc).__name__, exc)
'''),
("md", r'''
## Step 7 — Practice exam, then the real exam

We show the algorithm some photos (**training**) and hide the rest (**testing**). Training is studying last year's exam. Testing is sitting a new one. If you study the new exam ahead of time, the score is a lie.

> **Speaker note.** One sentence. Move on. We will not tune anything on the test set.
'''),
("code", r'''
from sklearn.model_selection import train_test_split

X, y = table(2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=0, stratify=y
)
print("train", len(y_train), "test", len(y_test))
print("A training row:", np.round(X_train[0], 1), "→", y_train[0])
'''),
("md", r'''
## A 90-second aside — what "training" means

Before the recycling model, here is the whole idea on a line. We have points. We guess a slope and an intercept. **Error** is how far the line misses. **Training** is walking downhill on that error.

Drag the slope on the next cell. Then watch the animation: the line snaps into place while a dot rolls downhill on the bowl.

<details>
<summary>Optional math</summary>

Mean squared error for a line \(y \approx wx + b\) is the average of \((wx_i + b - y_i)^2\). Gradient descent nudges \(w\) and \(b\) in the direction that reduces that average. You do not need this formula today.
</details>
'''),
("code", r'''
rng = np.random.default_rng(0)
x_line = np.linspace(-2, 2, 40)
y_line = 2 * x_line + 1 + rng.normal(0, 0.4, size=x_line.shape)

def show_line(slope=0.0, intercept=0.0):
    guess = slope * x_line + intercept
    mse = float(np.mean((guess - y_line) ** 2))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.scatter(x_line, y_line, s=16, color="#1F6F8B")
    xs = np.linspace(-2.2, 2.2, 40)
    ax.plot(xs, slope * xs + intercept, color="#1F6F8B", lw=2.2, label=f"MSE {mse:.2f}")
    ax.plot(xs, 2 * xs + 1, color="#1C2430", ls="--", lw=1.3, label="true line")
    ax.set_title("Drag the line. Watch the error.")
    ax.legend()
    fig.tight_layout()
    display(fig)
    plt.close(fig)
    return mse

show_line(-0.5, 3.0)
try:
    import ipywidgets as widgets
    display(widgets.interactive(
        show_line,
        slope=widgets.FloatSlider(min=-1, max=4, step=0.05, value=-0.5, description="slope"),
        intercept=widgets.FloatSlider(min=-1, max=4, step=0.05, value=3.0, description="intercept"),
    ))
except Exception as exc:
    print("Static figure only:", type(exc).__name__)

from sippkit.anim import save_gif
from sippkit.show import gradient_descent_frames, loss_surface_figure, softmax_figure
gif_path = Path("assets/gradient_descent.gif")
save_gif(gradient_descent_frames(n=16), gif_path)
display(loss_surface_figure())
plt.show()
'''),
("md", r'''
![A line walking downhill onto the points, then resting on the fit](assets/gradient_descent.gif)

The animation plays for about five seconds, then rests.
'''),
("md", r'''
## Step 8 — Let the computer write the rule

**Logistic regression** looks at the three numbers and learns a score for each bin. The biggest score wins.

We first put every feature on a similar scale (subtract the average, divide by the spread). Otherwise redness, which can be tens of points, would shout louder than shininess.

> **Speaker note.** Do not derive softmax on the board. Show the bar chart. The optional math is in the fold for anyone who wants it tonight.

<details>
<summary>Optional math</summary>

Three inputs go in, three scores come out: \(\mathbf{z} = W\mathbf{x} + \mathbf{b}\). Softmax turns scores into percentages that add up to 100%. Cross-entropy is small when the true bin gets a high percentage and large when the model is confidently wrong. Training moves \(W\) and \(\mathbf{b}\) downhill on that penalty. The pictures are the idea. The symbols can wait.
</details>
'''),
("code", r'''
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800))
model.fit(X_train, y_train)
test_pred = model.predict(X_test)
rule_on_test = [hand_rule(row) for row in X_test]
rule_unseen = accuracy_score(y_test, rule_on_test)
logistic_unseen = accuracy_score(y_test, test_pred)
print(f"Handmade rule on the {len(y_test)} photos it never saw: {rule_unseen:.1%}")
print(f"Logistic regression on those same unseen photos: {logistic_unseen:.1%}")
fig, ax = plt.subplots(figsize=(5.8, 3.5))
ax.bar(
    ["handmade rule\nunseen photos", "logistic regression\nunseen photos"],
    [rule_unseen * 100, logistic_unseen * 100],
    color=["#6B3E26", "#1F6F8B"],
)
ax.axhline(100 / 3, color="#1C2430", ls="--", lw=1.5, label="guessing, 33%")
ax.set_ylim(0, 105)
ax.set_ylabel("accuracy (%)")
ax.set_title("Photos the model did not train on")
ax.legend()
fig.tight_layout()
plt.show()
fig, ax = plt.subplots(figsize=(4.4, 4))
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, labels=list(CLASSES), ax=ax, cmap="Greens")
ax.set_title("Level 2 — logistic regression")
plt.show()
display(softmax_figure())
plt.show()
'''),
("md", r'''
The handmade rule was a couple of straight cuts. Logistic regression moves those cuts, and it recovers some of the photos. It does not recover the ones whose color is a lie (a silver-looking bottle, a painted can). The shape never entered the three numbers.

> **Thirty seconds.** Say, in one sentence, why the learned rule recovered as much as it did, and what it still cannot see.
>
> **Speaker note.** Take one answer. The sentence you want: it used all three numbers at once, so the cuts fit the clouds better, but a bottle and a can can share a color.

---

# Trailer — saved results, not a live training run

> **Speaker note.** Do not flip `REGENERATE` to True in class. Talk over the pictures. Six minutes:

> 1. A neural net on the **same three numbers** does not magically do better. The measurements were the bottleneck.
> 2. A CNN looks at pixels with tiny flashlights (kernels). On these photos it beats the three-number models, because shape is in the pixels.
> 3. A network that has already seen a million ordinary photos can be retargeted at cardboard, metal, and plastic by teaching only the last layer. That gap is the large one.

![Same three numbers, small neural net](assets/trailer_mlp.png)

![Filters are tiny flashlights](assets/feature_maps.png)

![A kernel is a tiny flashlight sliding across one photo](assets/cnn.gif)

Links for tonight, no install: [Teachable Machine](https://teachablemachine.withgoogle.com/), [TensorFlow Playground](https://playground.tensorflow.org/), [CNN Explainer](https://poloclub.github.io/cnn-explainer/).
'''),
("code", r'''
# Leave this False during the live hour.
# True retrains all three and reprints their test accuracies:
#   MLP on the three numbers, and writes assets/trailer_mlp.png
#   a small CNN, 30 epochs on 96x96 photos
#   frozen ResNet-18, last layer only (downloads ImageNet weights the first time)
# It also redraws assets/feature_maps.png and assets/cnn.gif.
REGENERATE = False

SAVED = {
    "mlp_test": 0.648,
    "cnn_epochs": 30,
    "cnn_test": 0.750,
    "resnet_test": 0.870,
}
print("Saved trailer. Not training right now.")
print(f"MLP on the three numbers: {SAVED['mlp_test']:.1%} test.")
print(f"CNN, {SAVED['cnn_epochs']} epochs on 96x96 photos: {SAVED['cnn_test']:.1%} test.")
print(f"Frozen ResNet-18, last layer only, 12 epochs: {SAVED['resnet_test']:.1%} test.")
fig, ax = plt.subplots(figsize=(6.6, 3.5))
trailer_names = ["rule\nunseen", "logistic", "MLP", "CNN", "ResNet"]
trailer_scores = [rule_unseen * 100, logistic_unseen * 100, SAVED["mlp_test"] * 100, SAVED["cnn_test"] * 100, SAVED["resnet_test"] * 100]
ax.bar(trailer_names, trailer_scores, color=["#6B3E26", "#1F6F8B", "#3D5A80", "#E07B2A", "#E0A106"])
ax.axhline(100 / 3, color="#1C2430", ls="--", lw=1.5, label="guessing, 33%")
ax.set_ylim(0, 105)
ax.set_ylabel("accuracy (%)")
ax.set_title("Unseen photos. Guessing is the dashed line.")
ax.legend()
fig.tight_layout()
plt.show()
print("Pictures are in assets/trailer_mlp.png, assets/feature_maps.png, and assets/cnn.gif.")

if REGENERATE:
    import torch
    from torch import nn
    from torchvision import models, transforms
    from sippkit.anim import save_gif
    from sippkit.show import feature_map_figure, kernel_frames

    feature_map_figure().savefig("assets/feature_maps.png", bbox_inches="tight", pad_inches=0.25)
    plt.close()
    save_gif(kernel_frames(), "assets/cnn.gif")
    print("Rewrote assets/feature_maps.png and assets/cnn.gif.")

    torch.manual_seed(0)
    encoder = {name: i for i, name in enumerate(CLASSES)}
    decoder = {i: name for name, i in encoder.items()}

    def to_xy(features, labels):
        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor([encoder[name] for name in labels], dtype=torch.long),
        )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=0, stratify=y_train
    )
    Xt, yt = to_xy(X_tr, y_tr)
    Xv, yv = to_xy(X_val, y_val)
    # Same recipe as the saved numbers: scale the three features with the training split,
    # then 80 full-batch steps. A deeper net on these numbers is not the win.
    mu = Xt.mean(0); sd = Xt.std(0).clamp(min=1e-3)
    def nrm(t):
        return (t - mu) / sd
    loss_fn = nn.CrossEntropyLoss()
    net = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    train_acc, val_acc = [], []
    Xte, yte = to_xy(X_test, y_test)
    for _epoch in range(80):
        net.train(); opt.zero_grad()
        loss = loss_fn(net(nrm(Xt)), yt); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            train_acc.append(float((net(nrm(Xt)).argmax(1) == yt).float().mean()))
            val_acc.append(float((net(nrm(Xv)).argmax(1) == yv).float().mean()))
    with torch.no_grad():
        mlp_pred = [decoder[i] for i in net(nrm(Xte)).argmax(1).tolist()]
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.plot(train_acc, label="train accuracy"); ax.plot(val_acc, label="validation accuracy")
    ax.axhline(1 / 3, color="#1C2430", ls="--", lw=1.2, label="guessing, 33%")
    ax.set_ylim(0, 1.05)
    ax.set_title("Same three numbers. Not a miracle.")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.legend()
    fig.tight_layout(); fig.savefig("assets/trailer_mlp.png"); plt.close(fig)
    print(f"MLP test accuracy: {accuracy_score(y_test, mlp_pred):.1%}")

    paths_all, labels_all = load_level(2)
    order = sorted(paths_all)
    images = torch.tensor(np.stack([
        np.asarray(PILImage.open(p).convert("RGB").resize((96, 96)), dtype=np.float32).transpose(2, 0, 1) / 255
        for p in order
    ]))
    names = [labels_all[p.name] for p in order]
    name_idx = torch.tensor([encoder[n] for n in names])
    tr, te = train_test_split(np.arange(len(names)), test_size=0.3, random_state=0, stratify=names)
    cnn = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 24 * 24, 64), nn.ReLU(),
        nn.Linear(64, 3),
    )
    opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    torch.manual_seed(0)
    for _epoch in range(30):
        cnn.train(); perm = torch.randperm(len(tr))
        for start in range(0, len(tr), 32):
            batch = tr[perm[start:start + 32].numpy()]
            opt.zero_grad()
            loss = loss_fn(cnn(images[batch]), name_idx[batch]); loss.backward(); opt.step()
    cnn.eval()
    with torch.no_grad():
        cnn_acc = (cnn(images[te]).argmax(1) == name_idx[te]).float().mean()
    print(f"CNN test accuracy after 30 epochs: {float(cnn_acc):.1%}")

    torch.manual_seed(0)
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.fc = nn.Linear(backbone.fc.in_features, 3)
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    opt = torch.optim.Adam(backbone.fc.parameters(), lr=1e-2)
    for _epoch in range(12):
        backbone.train(); perm = torch.randperm(len(tr))
        for start in range(0, len(tr), 32):
            batch = tr[perm[start:start + 32].numpy()]
            opt.zero_grad()
            loss = loss_fn(backbone((images[batch] - mean) / std), name_idx[batch])
            loss.backward(); opt.step()
    backbone.eval()
    with torch.no_grad():
        resnet_acc = (backbone((images[te] - mean) / std).argmax(1) == name_idx[te]).float().mean()
    print(f"Frozen ResNet-18, 12 epochs on the last layer. Test accuracy: {float(resnet_acc):.1%}")
    print("Update SAVED above if any of those three accuracies moved.")
'''),
("md", r'''
## What those saved numbers mean

A neural net is stacked weighted sums, with a bend (ReLU) after each one so it can curve. On the **same three numbers**, it is about the same as logistic regression (64.8% versus 62.0%). Three numbers, not a new kind of eye. The flashlight picture is a kernel: a 3×3 pattern slid across the photo. The CNN's gain comes from seeing pixels. ResNet-18 already learned flashlights from everyday photos; the saved run only taught the last layer these three bins.

> **Speaker note.** "We did not teach it edges. Someone else did. We taught it cardboard."
'''),
("md", r'''
## Where you go tonight

The robot's eyes, in order: a rule a person wrote, a line the computer fit, a small net on handmade numbers, a net that looks at pixels, a net that already knew what edges were.

<table>
<tr><td><img src="assets/level3.png" width="480" alt="Five recycling items on a belt, each inside its own box with a label above the box"/></td>
<td>

The next job looks like this: many items, not one, and then a pusher. Real belt photos are messier: overlap, glare, half-hidden wrappers. That is detection plus a controller. Section 9 asks what happens when the machine itself changes. `Projects/` has starters.

**Try this**

- `warm-up` — Move `REDNESS_MIN` until Level 1 breaks. Which bin do you start calling the wrong name?
- `warm-up` — In `extract_features` (see `sippkit/recycle.py`), average every pixel, including the white board. What happens to Level 2 logistic accuracy?
- `stretch` — Set `REGENERATE = True` once, after class, and see whether a flip of each photo moves the CNN number.
- `stretch` — Open [Teachable Machine](https://teachablemachine.withgoogle.com/) and train on three objects from your desk.

</td></tr>
</table>

Next on your own: `1_Foundations` (tables and plots), then `2_Supervised_ML` (the line and the boundary, slowly). The map is on the repo front page.
'''),
]

if __name__ == "__main__":
    write_notebook(ROOT / "0_Introduction" / "workshop.ipynb", CELLS)
