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
# The candy-sorting robot

One hour. A conveyor belt. Three candies. We will build the robot's eyes, starting with the dumbest idea that could work.

| Minutes | What we do |
| --- | --- |
| 0–4 | The warehouse story |
| 4–16 | Pictures are grids of numbers. Invent a rule together. |
| 16–32 | The rule nails the easy photos, then the lights change |
| 32–50 | Let the computer write the rule (logistic regression) |
| 50–60 | Trailer: neural nets, a CNN, a pretrained ResNet. We *watch* these. We do not retrain them live. |

> **Speaker note.** You drive. Students run the short cells with you. Do not retrain the CNN during the hour. If you are behind, cut the slider contest and the softmax bars. Do not cut the Level 2 surprise or the red-versus-green picture.

> **How to follow along.** Colab: run the setup cell (it clones this repo). Laptop: open this notebook from a clone of the repo. CPU is enough.
'''),
("code", SETUP + r'''
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
from PIL import Image as PILImage
from sippkit.candy import (
    BOX_H, BOX_W, CLASSES, ensure_dataset, extract_features, load_level, render_scene,
)
from sippkit.style import CLASS_COLORS, apply_style

apply_style()
ensure_dataset()
print("Dataset is ready. Box the ruler looks at:", BOX_W, "by", BOX_H)
'''),
("md", r'''
## The story

A warehouse robot watches a belt and pushes each candy into the right bin: Snickers, Reese's, or Skittles.

These are real photos from the original lesson. The training set below is a **synthetic stand-in**: the real Kaggle set is 2.74 GB and needs an account. The drawings keep the same lesson and fit in the git repo. The full photos, if you want them later, are at <https://www.kaggle.com/datasets/girishkrishnan1/candy-image-classification> (MIT).

> **Speaker note.** Point at the belt. "Today we only build the eyes. Section 9 builds the arm."
'''),
("code", r'''
def show_asset(name, width=680):
    image = PILImage.open(f"assets/{name}").convert("RGB")
    image.thumbnail((width, width))
    display(Markdown(f"**{name.split('.')[0].replace('_', ' ')}**"))
    display(image)

for name in ["conveyor_belt.png", "snickers.png", "reeses.png", "skittles.png"]:
    show_asset(name)
display(Markdown("**Several candies on one belt, drawn for this repo. The real 'level 3' photo is at the end.**"))
display(render_scene())
'''),
("md", r'''
## Step 1 — Look before you code

> **Think-pair-share, 2 minutes.** Look at nine photos. What would make this easy? What would make it hard? Lighting, position, wrappers, more than one candy in the frame? Write one sentence. No machine learning yet.
'''),
("code", r'''
paths, labels = load_level(1)
fig, axes = plt.subplots(3, 3, figsize=(6.2, 6.2))
for ax, path in zip(axes.ravel(), paths[::4]):
    ax.imshow(PILImage.open(path))
    ax.set_title(labels[path.name], color=CLASS_COLORS[labels[path.name]])
    ax.axis("off")
fig.suptitle("Level 1 — clean light, candy in the middle")
fig.tight_layout()
plt.show()
'''),
("md", r'''
## Step 2 — A picture is a grid of numbers

Every pixel has three numbers: red, green, and blue, each from 0 to 255. That is the whole camera. There is no "candy" in the file until we decide how to measure one.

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
## Step 3 — Invent a rule, as a class

> **Think-pair-share, 3 minutes.** You may not use a library. You may look at the photos. Write a rule in plain English that a robot could follow.

We are going to measure the **middle** of the photo, because on Level 1 the candy sits there.

- If the middle has very little red, call it a Snickers.
- Otherwise, if the middle is quite green, call it Skittles.
- Otherwise call it Reese's.

The two numbers `RED_MAX` and `GREEN_MIN` are the whole "program."
'''),
("code", r'''
RED_MAX = 100
GREEN_MIN = 80

def center_rgb(img, box_w=BOX_W, box_h=BOX_H):
    h, w = img.shape[:2]
    x0, y0 = w // 2 - box_w // 2, h // 2 - box_h // 2
    region = img[y0:y0 + box_h, x0:x0 + box_w]
    return region.reshape(-1, 3).mean(axis=0), (x0, y0, box_w, box_h)

def classify(img, red_max=RED_MAX, green_min=GREEN_MIN):
    (red, green, blue), _ = center_rgb(img)
    if red < red_max:
        return "snickers"
    if green > green_min:
        return "skittles"
    return "reeses"

sample = np.asarray(PILImage.open(paths[0]).convert("RGB"))
(red, green, blue), (x0, y0, bw, bh) = center_rgb(sample)
fig, ax = plt.subplots(figsize=(3.4, 3.4))
ax.imshow(sample)
ax.add_patch(plt.Rectangle((x0, y0), bw, bh, fill=False, edgecolor="#1F6F8B", lw=2))
ax.set_title(f"R {red:.0f}   G {green:.0f}   B {blue:.0f}")
ax.axis("off")
plt.show()
print("Rule says:", classify(sample), "  label is:", labels[paths[0].name])
'''),
("md", r'''
## Step 4 — Does the rule work?

A **confusion matrix** is a tally. Rows are the truth. Columns are the robot's guess. The diagonal is "got it right." Off the diagonal is a mix-up.

> **Speaker note.** Read one cell of the matrix in a sentence: "truth was Reese's, robot said Skittles, this many times."
'''),
("code", r'''
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score

def score_rule(level, red_max=RED_MAX, green_min=GREEN_MIN):
    paths, labels = load_level(level)
    truth, pred = [], []
    for path in paths:
        img = np.asarray(PILImage.open(path).convert("RGB"))
        truth.append(labels[path.name])
        pred.append(classify(img, red_max, green_min))
    return paths, labels, truth, pred

paths, labels, truth, pred = score_rule(1)
print(f"Level 1 accuracy: {accuracy_score(truth, pred):.1%}")
fig, ax = plt.subplots(figsize=(4.4, 4))
ConfusionMatrixDisplay.from_predictions(truth, pred, labels=list(CLASSES), ax=ax, cmap="Blues")
ax.set_title("Level 1 — handmade rule")
plt.show()
'''),
("md", r'''
## Step 5 — The world moved

Same rule. New photos. The candy is not in the middle, and the bulbs changed.

> **Speaker note.** Run the next cell before you explain it. Let the accuracy land. Then ask: "Which quiet assumption just died?"

> **Class contest, 4 minutes.** In pairs, change `RED_MAX`, `GREEN_MIN`, `BOX_W`, or `BOX_H` in the rule cell and rerun the scorer. Highest Level 2 accuracy wins. You will feel why hand-tuning hurts.
'''),
("code", r'''
# Rerun this after you edit RED_MAX / GREEN_MIN above. This cell reads those globals.
paths2, labels2, truth2, pred2 = score_rule(2)
print(f"Level 2 accuracy with the same rule: {accuracy_score(truth2, pred2):.1%}")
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
## Step 6 — Measure the candy, not the empty middle

The ruler failed because it stared at the center. The candy's color is often still in the photo, just not in that box.

New measurement, still only six numbers:

1. Find pixels that are far from gray (the wrapper, not the belt).
2. Record their average red, green, and blue.
3. Record how much those three vary.

That is a **feature**. Machine learning, for the rest of the hour, means: pick features, then let an algorithm set the thresholds.
'''),
("code", r'''
example = np.asarray(PILImage.open(paths2[0]).convert("RGB"))
features = extract_features(example)
names = ["mean R", "mean G", "mean B", "spread R", "spread G", "spread B"]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
axes[0].imshow(example)
axes[0].set_title(labels2[paths2[0].name])
axes[0].axis("off")
axes[1].barh(names[::-1], features[::-1], color="#1F6F8B")
axes[1].set_title("six numbers from the colorful pixels")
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

from sippkit.show import candy_scatter_figure
display(candy_scatter_figure(1))
plt.show()
display(candy_scatter_figure(2))
plt.show()
display(Markdown(
    "Level 1: three tight clouds, and the thresholds separate them. "
    "Level 2: the center box mostly sees belt and dust, so the clouds fall apart."
))
display(candy_scatter_figure(2, source="colorful"))
plt.show()
display(Markdown("Same Level 2 photos, measured on the colorful pixels instead of the empty middle."))
'''),
("md", r'''
### Drag the thresholds

The sliders are the class contest, in widget form. On GitHub, and anywhere widgets are unavailable, you still get the static figure from the cell above. In Colab or Jupyter, drag `red_max` and `green_min` and watch Level 2.

> **Speaker note.** Ask someone to drag the red line through the Snickers cloud on Level 1 and say what breaks.
'''),
("code", r'''
def show_thresholds(red_max=100, green_min=80, level=1):
    fig = candy_scatter_figure(level, red_max=red_max, green_min=green_min)
    display(fig)
    plt.close(fig)

show_thresholds()
try:
    import ipywidgets as widgets
    live = widgets.interactive(
        show_thresholds,
        red_max=widgets.IntSlider(min=40, max=180, step=2, value=100, description="red max"),
        green_min=widgets.IntSlider(min=20, max=180, step=2, value=80, description="green min"),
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

Before the candy model, here is the whole idea on a line. We have points. We guess a slope and an intercept. **Error** is how far the line misses. **Training** is walking downhill on that error.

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
    ax.plot(xs, slope * xs + intercept, color="#C44536", lw=2.2, label=f"MSE {mse:.2f}")
    ax.plot(xs, 2 * xs + 1, color="#2E9B4F", ls="--", lw=1.3, label="true line")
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
save_gif(gradient_descent_frames(n=16), gif_path, fps=8)
display(Image(filename=str(gif_path)))
display(loss_surface_figure())
plt.show()
'''),
("md", r'''
## Step 8 — Let the computer write the rule

**Logistic regression** looks at the six numbers and learns a score for each candy. The biggest score wins.

We first put every feature on a similar scale (subtract the average, divide by the spread). Otherwise "red," which lives near 0–255, would shout louder than "spread," which is smaller.

> **Speaker note.** Do not derive softmax on the board. Show the bar chart. The optional math is in the fold for anyone who wants it tonight.

<details>
<summary>Optional math</summary>

Six inputs go in, three scores come out: \(\mathbf{z} = W\mathbf{x} + \mathbf{b}\). Softmax turns scores into percentages that add up to 100%. Cross-entropy is small when the true candy gets a high percentage and large when the model is confidently wrong. Training moves \(W\) and \(\mathbf{b}\) downhill on that penalty. The pictures are the idea. The symbols can wait.
</details>
'''),
("code", r'''
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800))
model.fit(X_train, y_train)
test_pred = model.predict(X_test)
print(f"Level 2 logistic regression, test accuracy: {accuracy_score(y_test, test_pred):.1%}")
print(f"Level 2 handmade rule was: {accuracy_score(truth2, pred2):.1%}")
fig, ax = plt.subplots(figsize=(4.4, 4))
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, labels=list(CLASSES), ax=ax, cmap="Greens")
ax.set_title("Level 2 — logistic regression")
plt.show()
display(softmax_figure())
plt.show()
'''),
("md", r'''
The handmade rule was stuck guessing from the empty middle of the photo. The learned rule looks at the wrapper's color, wherever it sits. That is the whole pitch for machine learning.

---

# Trailer — do not train this live

> **Speaker note.** From here, talk over saved figures. The cells are short on purpose so a TA can regenerate them, but you will not wait on them in the hour. Story to tell in six minutes:

> 1. A neural net on the **same six numbers** does not magically do better. The measurements were the bottleneck, not the algorithm.
> 2. A CNN looks at the pixels themselves and can do better, because it is allowed to invent its own measurements.
> 3. A network that has already seen a million ordinary photos (ImageNet) can be retargeted at candy in one pass. Standing on someone else's features.

Links for tonight, no install: [Teachable Machine](https://teachablemachine.withgoogle.com/) (train a webcam classifier in a minute), [TensorFlow Playground](https://playground.tensorflow.org/) (drag neurons, watch a boundary move), [CNN Explainer](https://poloclub.github.io/cnn-explainer/).
'''),
("md", r'''
## Same six numbers, now a small neural net

A neural net is stacked weighted sums, with a bend (ReLU) after each one so it can curve. Three layers here: 6 → 32 → 32 → 3.

We watch a **validation** slice of the training photos while we learn. The test photos stay in the drawer until the end. (An earlier version of this notebook scored the test set every epoch and trained for 10,000 steps. That was slow, and it peeked.)
'''),
("code", r'''
import torch
from torch import nn

torch.manual_seed(0)
encoder = {name: i for i, name in enumerate(CLASSES)}
decoder = {i: name for name, i in encoder.items()}

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=0, stratify=y_train
)
def to_xy(X, y):
    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor([encoder[name] for name in y], dtype=torch.long),
    )
Xt, yt = to_xy(X_tr, y_tr)
Xv, yv = to_xy(X_val, y_val)

net = nn.Sequential(
    nn.Linear(6, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 3),
)
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()
train_loss, val_loss = [], []
for epoch in range(80):
    net.train()
    opt.zero_grad()
    loss = loss_fn(net(Xt), yt)
    loss.backward()
    opt.step()
    net.eval()
    with torch.no_grad():
        vloss = loss_fn(net(Xv), yv)
    train_loss.append(float(loss.detach()))
    val_loss.append(float(vloss))
    if epoch % 20 == 0:
        acc = (net(Xv).argmax(1) == yv).float().mean()
        print(f"epoch {epoch:3d}  train loss {loss.item():.3f}  val loss {vloss.item():.3f}  val acc {acc:.1%}")

with torch.no_grad():
    Xte, yte = to_xy(X_test, y_test)
    mlp_pred = [decoder[i] for i in net(Xte).argmax(1).tolist()]
print(f"MLP test accuracy: {accuracy_score(y_test, mlp_pred):.1%}")
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.plot(train_loss, label="train")
ax.plot(val_loss, label="validation")
ax.set_xlabel("epoch")
ax.set_ylabel("cross-entropy")
ax.set_title("Same six features. A deeper model. Not a miracle.")
ax.legend()
fig.tight_layout()
plt.show()
'''),
("md", r'''
## Now give the network the pixels

A **convolution** is a tiny flashlight (a 3×3 pattern) slid across the photo. The net learns which flashlights to use. Pooling shrinks the photo so the next flashlight sees a wider neighborhood.

Below: two epochs, photos shrunk to 48×48, on CPU. This is a sketch of the real training run, not a leaderboard entry.
'''),
("code", r'''
from sippkit.show import feature_map_figure
display(feature_map_figure())
plt.show()

torch.manual_seed(0)
paths_all, labels_all = load_level(2)
images, names = [], []
for path in paths_all:
    img = PILImage.open(path).convert("RGB").resize((48, 48))
    arr = np.asarray(img).astype("float32") / 255.0
    images.append(arr.transpose(2, 0, 1))
    names.append(labels_all[path.name])
images = torch.tensor(np.stack(images))
name_idx = torch.tensor([encoder[n] for n in names])
idx = np.arange(len(names))
tr, te = train_test_split(idx, test_size=0.3, random_state=0, stratify=names)
cnn = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 12 * 12, 64), nn.ReLU(),
    nn.Linear(64, 3),
)
opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
for epoch in range(40):
    cnn.train()
    opt.zero_grad()
    loss = loss_fn(cnn(images[tr]), name_idx[tr])
    loss.backward()
    opt.step()
    if epoch % 10 == 0:
        print(f"epoch {epoch:2d}  train loss {float(loss.detach()):.3f}")
cnn.eval()
with torch.no_grad():
    acc = (cnn(images[te]).argmax(1) == name_idx[te]).float().mean()
print(f"CNN test accuracy after 40 epochs: {float(acc):.1%}")
print("Forty small steps. On the real photos you would train longer, with augmentation.")
display(Image(filename="assets/cnn.gif", width=420))
'''),
("md", r'''
## Standing on a network that has already seen the world

ResNet-18 was trained on ImageNet, about a million everyday photos. We freeze those eyes and only teach the last layer the three candies. One pass, a couple dozen photos, on CPU.

> **Speaker note.** "We did not teach it edges. Someone else did. We taught it Snickers." Mention data augmentation (flips, color jitter) as the thing to try tonight if the real photos ever show up.
'''),
("code", r'''
from torchvision import models, transforms

torch.manual_seed(0)
backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in backbone.parameters():
    p.requires_grad = False
backbone.fc = nn.Linear(backbone.fc.in_features, 3)
prep = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
def resnet_batch(ix):
    tensors = []
    ys = []
    for i in ix:
        img = PILImage.open(paths_all[i]).convert("RGB")
        tensors.append(prep(img))
        ys.append(encoder[names[i]])
    return torch.stack(tensors), torch.tensor(ys)

# The frozen trunk stays as ImageNet left it. Only the last layer moves.
opt = torch.optim.Adam(backbone.fc.parameters(), lr=1e-2)
xb, yb = resnet_batch(tr)
xte, yte = resnet_batch(te)
for step in range(12):
    backbone.train()
    opt.zero_grad()
    loss = loss_fn(backbone(xb), yb)
    loss.backward()
    opt.step()
backbone.eval()
with torch.no_grad():
    acc = (backbone(xte).argmax(1) == yte).float().mean()
print(f"Frozen ResNet-18, 12 updates on the last layer. Test accuracy: {float(acc):.1%}")
print("The eyes were already built. We only taught them the three candies.")
'''),
("md", r'''
## Where you go tonight

The robot's eyes, in order: a rule a person wrote, a line the computer fit, a small net on handmade numbers, a net that looks at pixels, a net that already knew what edges were.

<table>
<tr><td><img src="assets/level3.png" width="360"/></td>
<td>

The real next job looks like this: many candies, not one, and then a pusher. That is detection plus a controller. Section 9 is the arm. `Projects/` has starters.

**Try this**

- `warm-up` — Change `RED_MAX` until Level 1 breaks. Which candy do you start calling the wrong name?
- `warm-up` — In `extract_features` (see `sippkit/candy.py`), average *all* pixels instead of the colorful ones. What happens to Level 2 logistic accuracy?
- `stretch` — Add a flip or a brightness jitter before the CNN and see if the test accuracy moves.
- `stretch` — Open [Teachable Machine](https://teachablemachine.withgoogle.com/) and train on three objects from your desk.

</td></tr>
</table>

Next on your own: `1_Foundations` (tables and plots), then `2_Supervised_ML` (the line and the boundary, slowly). The map is on the repo front page.
'''),
]

if __name__ == "__main__":
    write_notebook(ROOT / "0_Introduction" / "workshop.ipynb", CELLS)
