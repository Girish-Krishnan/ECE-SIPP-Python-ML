"""Author the explore-on-your-own notebooks (sections 1–8 and 10, plus Projects)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.nbutil import write_notebook


def setup(section: str) -> str:
    return f'''
import importlib, os, subprocess, sys
from pathlib import Path

SECTION = {section!r}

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
        subprocess.check_call(["git", "clone", "--depth", "1",
            "https://github.com/Girish-Krishnan/ECE-SIPP-Python-ML.git", str(dest)])
    os.chdir(dest / SECTION)
    ROOT = find_root()
os.chdir(ROOT / SECTION)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
%matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display, Image, Markdown
from sippkit.style import apply_style
apply_style()
print("Ready:", Path.cwd())
'''


def foundations():
    return [
        ("md", """
# Foundations — tables, pictures, and missing numbers

**You will be able to**

- Put rows and columns in a table and ask it a question.
- See a dataset as a picture before you trust a number.
- Notice holes in the data instead of pretending they are zeros.

| | |
| --- | --- |
| Difficulty | warm-up |
| Time | about 45 minutes |
| Needs | numpy, pandas, matplotlib, seaborn, scikit-learn |

> **What can go wrong.** A chart with no axis labels is a decoration. If a column is half empty, an average that skips those rows is a different question than an average that fills them in.
"""),
        ("code", setup("1_Foundations")),
        ("md", """
## A table is just labeled columns

Five students, three facts. The picture is the same information as the average, and it is harder to lie with.
"""),
        ("code", """
import pandas as pd
import seaborn as sns

students = pd.DataFrame({
    "name": ["Ari", "Bo", "Cy", "Dia", "Ez"],
    "major": ["EE", "CE", "CS", "EE", "CE"],
    "score": [71, 88, 64, 91, 77],
})
print(students)
print("Average score:", round(students["score"].mean(), 1))
print("EE only:\\n", students.query("major == 'EE'"))
fig, ax = plt.subplots(figsize=(5.2, 3.2))
colors = {"EE": "#1F6F8B", "CE": "#E07B2A", "CS": "#3CAA55"}
ax.bar(students["name"], students["score"], color=[colors[m] for m in students["major"]])
ax.set_ylabel("score")
ax.set_title("Same numbers. The bar chart makes the spread obvious.")
fig.tight_layout()
plt.show()
"""),
        ("md", """
## Flowers, four measurements

The iris dataset is the "hello world" of tables that come from the physical world: petal and sepal sizes for three species. Look at the picture before you read the correlation.
"""),
        ("code", """
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
df = iris.frame.rename(columns={"target": "species"})
df["species"] = df["species"].map(dict(enumerate(iris.target_names)))
print(df.head())
fig, ax = plt.subplots(figsize=(5.4, 4.2))
for name, part in df.groupby("species"):
    ax.scatter(part["petal length (cm)"], part["petal width (cm)"], s=22, label=name)
ax.set_xlabel("petal length (cm)")
ax.set_ylabel("petal width (cm)")
ax.set_title("Two measurements already separate the species")
ax.legend()
fig.tight_layout()
plt.show()
sns.pairplot(df, hue="species", corner=True, height=1.5)
plt.show()
"""),
        ("md", """
## Digits are tiny photos

Each handwritten digit is an 8×8 grid of ink. That is the same idea as the candy photos, just grayscale and very small.
"""),
        ("code", """
from sklearn.datasets import load_digits
digits = load_digits()
fig, axes = plt.subplots(2, 8, figsize=(8, 2.6))
for ax, image, label in zip(axes.ravel(), digits.images, digits.target):
    ax.imshow(image, cmap="copper")
    ax.set_title(str(label), fontsize=12)
    ax.axis("off")
fig.suptitle("The first sixteen digits, as the computer stores them")
fig.tight_layout()
plt.show()
counts = pd.Series(digits.target).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5.5, 2.8))
ax.bar(counts.index.astype(str), counts.values, color="#1F6F8B")
ax.set_xlabel("digit")
ax.set_ylabel("how many")
ax.set_title("Are the classes balanced?")
fig.tight_layout()
plt.show()
"""),
        ("md", """
## Missing numbers are a decision

Filling a hole with the column average says "this row was probably typical." Dropping the row says "I refuse to guess." Those are different robots.
"""),
        ("code", """
holey = pd.DataFrame({"voltage": [1.2, 1.1, np.nan, 1.4], "current": [0.3, np.nan, np.nan, 0.5]})
print("with holes")
print(holey)
print("\\nfilled with the column average")
print(holey.fillna(holey.mean(numeric_only=True)).round(2))
print("\\ndropped any row with a hole")
print(holey.dropna())
fig, ax = plt.subplots(figsize=(4.2, 2.4))
sns.heatmap(holey.isna(), cbar=False, cmap="Oranges", ax=ax, linewidths=1, linecolor="white")
ax.set_title("Orange means missing")
fig.tight_layout()
plt.show()
"""),
        ("md", """
## Try this

- `warm-up` — `students.query("score > 80")`. How many rows come back?
- `warm-up` — Fill only the `current` column, and leave `voltage` missing. What does `dropna()` do then?
- `stretch` — Bring a CSV of your own (a lab log, a grade sheet) and make one scatter plot with labeled axes.
"""),
    ]


def supervised():
    return [
        ("md", """
# Supervised learning — the computer fits a rule to examples

**You will be able to**

- See training as "nudge the line until the misses get smaller."
- Watch a boundary cut a cloud of points in two.
- Tell a from-scratch loop apart from the three-line scikit-learn version.

| | |
| --- | --- |
| Difficulty | warm-up, with a stretch from-scratch section |
| Time | about 90 minutes |
| Needs | numpy, matplotlib, scikit-learn |

The candy hour already fit a logistic regression. This folder slows that idea down.
"""),
        ("code", setup("2_Supervised_ML") + """
from sippkit.anim import save_gif
from sippkit.show import gradient_descent_frames
save_gif(gradient_descent_frames(n=14), "assets/gradient_descent.gif", fps=8)
display(Image(filename="assets/gradient_descent.gif"))
"""),
        ("md", """
## A line through noisy points

The closed form below is the "stretch." The picture is the point: pick the slope and intercept that miss the points by as little as possible, squared.

<details>
<summary>Optional math — normal equations</summary>

Stack a column of ones next to \(x\) and call that \(X_b\). The slope and intercept that minimize squared error are \(\\hat\\theta = (X_b^\\top X_b)^{-1} X_b^\\top y\). Scikit-learn does this (or something equivalent) inside `LinearRegression`.
</details>
"""),
        ("code", """
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

X, y, true_coef = make_regression(n_samples=80, n_features=1, noise=12.0, coef=True, random_state=0, bias=1.5)
Xb = np.c_[np.ones(len(X)), X]
theta = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y
model = LinearRegression().fit(X, y)
grid = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.scatter(X, y, s=16, color="#1F6F8B")
ax.plot(grid, theta[1] * grid + theta[0], color="#C44536", lw=2, label="from scratch")
ax.plot(grid, model.predict(grid), color="#2E9B4F", ls="--", lw=2, label="scikit-learn")
ax.set_title(f"True slope was {true_coef:.2f}")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
fig.tight_layout()
plt.show()
"""),
        ("md", """
## Neighbors vote

k-nearest neighbors does not learn a formula. To label a new point it finds the k closest old points and copies the majority. Small k memorizes. Large k blurs.
"""),
        ("code", """
from sklearn.datasets import load_digits, make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X, y = make_moons(n_samples=200, noise=0.18, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharex=True, sharey=True)
xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 200), np.linspace(-1.2, 1.6, 200))
for ax, k in zip(axes, [1, 7, 31]):
    knn = KNeighborsClassifier(n_neighbors=k).fit(Xtr, ytr)
    grid = knn.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, grid, alpha=0.35, cmap="coolwarm")
    ax.scatter(Xtr[:, 0], Xtr[:, 1], c=ytr, cmap="coolwarm", s=12)
    acc = accuracy_score(yte, knn.predict(Xte))
    ax.set_title(f"k = {k}   test {acc:.0%}")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("More neighbors, smoother border")
fig.tight_layout()
plt.show()

# The same idea on digits, where "close" means similar ink.
Xd, yd = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.3, random_state=0, stratify=yd)
digit_knn = KNeighborsClassifier(n_neighbors=3).fit(Xtr, ytr)
print("Digits, k=3 accuracy:", round(accuracy_score(yte, digit_knn.predict(Xte)), 3))
"""),
        ("md", """
## A straight cut — perceptron, then logistic regression

Both draw a line (here, in two dimensions) and put one class on each side. The perceptron only cares which side. Logistic regression also says how sure it is.

The update loops are marked **stretch**. The pictures are the lesson.
"""),
        ("code", """
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

iris = load_iris()
# Two species, two measurements, so the cut is something we can draw.
mask = iris.target < 2
X = iris.data[mask][:, 2:4]
y = iris.target[mask]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

# Stretch: a few steps of a perceptron, drawn as a line.
w = np.zeros(2); b = 0.0
for _ in range(25):
    for xi, yi in zip(Xtr, np.where(ytr == 0, -1, 1)):
        if yi * (np.dot(w, xi) + b) <= 0:
            w = w + yi * xi
            b = b + yi

clf = LogisticRegression(max_iter=200).fit(Xtr, ytr)
print("Logistic test accuracy:", round(accuracy_score(yte, clf.predict(Xte)), 3))
xx, yy = np.meshgrid(np.linspace(X[:, 0].min()-0.4, X[:, 0].max()+0.4, 250),
                      np.linspace(X[:, 1].min()-0.4, X[:, 1].max()+0.4, 250))
prob = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
fig, ax = plt.subplots(figsize=(5.2, 4.2))
ax.contourf(xx, yy, prob, levels=12, cmap="RdYlGn", alpha=0.9)
ax.scatter(X[:, 0], X[:, 1], c=np.where(y == 0, "#E07B2A", "#3CAA55"), s=22, edgecolor="white", linewidths=0.4)
# Perceptron line: w·x + b = 0
if abs(w[1]) > 1e-6:
    xs = np.linspace(X[:, 0].min()-0.3, X[:, 0].max()+0.3, 20)
    ax.plot(xs, -(w[0] * xs + b) / w[1], color="#1C2430", lw=1.4, label="perceptron")
ax.set_xlabel("petal length (cm)")
ax.set_ylabel("petal width (cm)")
ax.set_title("Green means the model leans 'versicolor'")
ax.legend(loc="upper left")
fig.tight_layout()
plt.show()
"""),
        ("md", """
## Try this

- `warm-up` — Set k to 1 and to 50 on the moons. Which border looks memorized?
- `stretch` — Add the third iris species back. A single straight cut is no longer enough. What does logistic regression do? (It can still try; look at the accuracy.)
- `stretch` — Replace the perceptron loop with `sklearn.linear_model.Perceptron` and check that the picture is similar.
"""),
    ]


def unsupervised():
    return [
        ("md", """
# Unsupervised learning — no answer key

**You will be able to**

- Watch groups pull their centers in until the picture stops changing.
- See why "how many groups?" is a choice, using an elbow plot.
- Squash a cloud onto the two directions that spread it out the most (PCA).

| | |
| --- | --- |
| Difficulty | warm-up, eigen-math is stretch |
| Time | about 60 minutes |

Nobody hands you the species. You only have the measurements.
"""),
        ("code", setup("3_Unsupervised_ML") + """
from sippkit.anim import save_gif
from sippkit.show import kmeans_frames, pca_frames
save_gif(kmeans_frames(), "assets/hero.gif", fps=6)
save_gif(pca_frames(n=12), "assets/pca.gif", fps=7)
display(Markdown("**Groups finding their centers**"))
display(Image(filename="assets/hero.gif"))
display(Markdown("**Turning a cloud until the digits separate**"))
display(Image(filename="assets/pca.gif"))
"""),
        ("md", """
## k-means, and the elbow

Each step: assign every point to the nearest center, then move each center to the middle of its points. Stop when the centers barely move.

The **inertia** is the leftover scatter inside groups. It always drops as you add groups. The elbow is where new groups stop helping much.
"""),
        ("code", """
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, load_digits

X, _ = load_iris(return_X_y=True)
fig, ax = plt.subplots(figsize=(5, 3.2))
inertias = []
for k in range(1, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    inertias.append(km.inertia_)
ax.plot(range(1, 8), inertias, marker="o", color="#1F6F8B")
ax.set_xlabel("number of groups k")
ax.set_ylabel("inertia (leftover scatter)")
ax.set_title("Elbow: where a new group stops paying rent")
fig.tight_layout()
plt.show()

km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
fig, ax = plt.subplots(figsize=(5, 4))
ax.scatter(X[:, 2], X[:, 3], c=km.labels_, cmap="viridis", s=22)
ax.scatter(km.cluster_centers_[:, 2], km.cluster_centers_[:, 3], c="red", marker="X", s=120)
ax.set_xlabel("petal length")
ax.set_ylabel("petal width")
ax.set_title("Three groups, even though we never said 'species'")
fig.tight_layout()
plt.show()
"""),
        ("md", """
## PCA in one sentence

PCA finds the directions along which the cloud is longest, then keeps the first few. It is a way to draw high-dimensional measurements on a page.

<details>
<summary>Optional math</summary>

Subtract the average of each column. The longest directions are the top eigenvectors of the covariance matrix. `sklearn.decomposition.PCA` computes them. You do not need to, to use the picture.
</details>
"""),
        ("code", """
from sklearn.decomposition import PCA
digits = load_digits()
flat = PCA(n_components=2).fit_transform(digits.data)
fig, ax = plt.subplots(figsize=(5.6, 4.4))
sc = ax.scatter(flat[:, 0], flat[:, 1], c=digits.target, cmap="tab10", s=8)
fig.colorbar(sc, ax=ax, label="digit")
ax.set_xlabel("longest direction")
ax.set_ylabel("second longest")
ax.set_title("64 numbers per digit, drawn with 2")
fig.tight_layout()
plt.show()
"""),
        ("md", """
## Try this

- `warm-up` — Refit k-means with k=2 and k=4. Which picture would you trust, and why?
- `stretch` — Run PCA with 10 components on the digits and plot `explained_variance_ratio_`. How many directions does it take to keep most of the ink?
"""),
    ]


def deep():
    return [
        ("md", """
# Deep learning — layers that learn their own measurements

**You will be able to**

- Watch a tiny network light up, layer by layer.
- Train a small MLP and a small CNN on handwritten digits, on CPU, on a subset.
- See a convolutional filter as a flashlight, and an autoencoder as a compressor.

| | |
| --- | --- |
| Difficulty | core is warm-up, the autoencoder is stretch |
| Time | about 90 minutes on CPU with the subsets below |
| Needs | torch, torchvision |

The defaults are small on purpose. A laptop CPU finishes them. The scripts in this folder have a `SIPP_FULL=1` switch for the longer version.

> **What can go wrong.** Scoring the test set every epoch, and then tweaking the model because of that score, is peeking. We look at a validation slice, and at the test photos once.
"""),
        ("code", setup("4_Deep_Learning") + """
import torch
from torch import nn
from sippkit.anim import save_gif
from sippkit.show import feature_map_figure, network_frames
save_gif(network_frames(), "assets/hero.gif", fps=4)
display(Image(filename="assets/hero.gif"))
display(feature_map_figure())
plt.show()
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
torch.manual_seed(0)
"""),
        ("md", """
## Tensors remember how they were built

A tensor is an array that can remember which knobs affected it. That memory is what `loss.backward()` walks.
"""),
        ("code", """
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2 + 3 * x + 1
y.backward()
print("y =", float(y), "  dy/dx at x=2 is", float(x.grad), " (formula: 2x+3 = 7)")
"""),
        ("md", """
## MLP on digits

We flatten each 8×8 digit into 64 numbers and push them through two layers. Two thousand training images, three epochs. Enough to see the loss fall and a few guesses.
"""),
        ("code", """
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
tfm = transforms.ToTensor()
train_full = datasets.MNIST(root="data", train=True, download=True, transform=tfm)
test_ds = datasets.MNIST(root="data", train=False, download=True, transform=tfm)
train_ds = Subset(train_full, list(range(2000)))
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader = DataLoader(Subset(test_ds, list(range(500))), batch_size=64)
mlp = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10)).to(device)
opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(3):
    mlp.train(); total = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad(); loss = loss_fn(mlp(xb), yb); loss.backward(); opt.step()
        total += float(loss.detach())
    print(f"epoch {epoch+1}  mean loss {total/len(train_loader):.3f}")
mlp.eval(); correct = seen = 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        correct += int((mlp(xb).argmax(1) == yb).sum()); seen += len(yb)
print(f"MLP accuracy on 500 test digits: {correct/seen:.1%}")
xb, yb = next(iter(test_loader))
with torch.no_grad():
    pred = mlp(xb.to(device)).argmax(1).cpu()
fig, axes = plt.subplots(2, 6, figsize=(8, 3))
for ax, image, guess, truth in zip(axes.ravel(), xb, pred, yb):
    ax.imshow(image.squeeze(), cmap="copper")
    ax.set_title(f"{int(guess)} / {int(truth)}", fontsize=12, color="#2E9B4F" if int(guess)==int(truth) else "#C44536")
    ax.axis("off")
fig.suptitle("Guess / truth. Green title means the net agreed.")
fig.tight_layout(); plt.show()
"""),
        ("md", """
## A small CNN, then a *correct* CIFAR sketch

The bug this folder used to ship: CIFAR-10 was built with the MNIST transform (one channel, and the resize was defined *after* the dataset). Order matters. The transform below is defined first, and it has three channels.

We do **not** fine-tune a full ImageNet ResNet in the default path. That is slow on a laptop and easy to get wrong. The script `03_transfer_learning.py` freezes a ResNet and trains the last layer on a small CIFAR subset. Set `SIPP_FULL=1` there for the long run.
"""),
        ("code", """
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(16*7*7, 10),
        )
    def forward(self, x):
        return self.net(x)

cnn = SmallCNN().to(device)
opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
for epoch in range(2):
    cnn.train(); total = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad(); loss = loss_fn(cnn(xb), yb); loss.backward(); opt.step()
        total += float(loss.detach())
    print(f"CNN epoch {epoch+1}  mean loss {total/len(train_loader):.3f}")

# Color photos, not digits. The transform is defined BEFORE the dataset,
# and it has three channels. (Real CIFAR-10 is a 170 MB download. This sketch
# uses synthetic 32x32 photos so the order is what you practice. The script
# 03_transfer_learning.py can load real CIFAR with SIPP_CIFAR=1.)
cifar_tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
rng = np.random.default_rng(0)
toy_images = rng.integers(0, 255, size=(400, 32, 32, 3), dtype=np.uint8)
toy_labels = rng.integers(0, 10, size=400)

class ToyColor(torch.utils.data.Dataset):
    def __len__(self):
        return len(toy_labels)
    def __getitem__(self, index):
        from PIL import Image as PILImage
        image = PILImage.fromarray(toy_images[index])
        return cifar_tfm(image), int(toy_labels[index])

cifar_loader = DataLoader(ToyColor(), batch_size=32, shuffle=True)
tiny = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
    nn.Flatten(), nn.Linear(32, 10),
).to(device)
opt = torch.optim.Adam(tiny.parameters(), lr=1e-3)
tiny.train()
for xb, yb in cifar_loader:
    xb, yb = xb.to(device), yb.to(device)
    opt.zero_grad(); loss = loss_fn(tiny(xb), yb); loss.backward(); opt.step()
print("CIFAR sketch finished one pass. Loss on the last batch:", round(float(loss.detach()), 3))
print("Channels in the first convolution:", tiny[0].in_channels, "(MNIST above was 1. CIFAR is 3.)")
"""),
        ("md", """
## Autoencoder — squeeze, then rebuild

The net must pass the digit through a narrow hallway of 16 numbers and paint it again. If the painting looks like the digit, those 16 numbers were a useful summary.
"""),
        ("code", """
class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 16))
        self.decoder = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 784), nn.Sigmoid())
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z).view(-1, 1, 28, 28)

ae = AutoEncoder().to(device)
opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
mse = nn.MSELoss()
for epoch in range(3):
    ae.train(); total = 0.0
    for xb, _ in train_loader:
        xb = xb.to(device)
        opt.zero_grad(); recon = ae(xb); loss = mse(recon, xb); loss.backward(); opt.step()
        total += float(loss.detach())
    print(f"autoencoder epoch {epoch+1}  mse {total/len(train_loader):.4f}")
ae.eval()
xb, _ = next(iter(test_loader))
with torch.no_grad():
    recon = ae(xb.to(device)).cpu()
fig, axes = plt.subplots(2, 8, figsize=(8, 2.6))
for i in range(8):
    axes[0, i].imshow(xb[i, 0], cmap="copper"); axes[0, i].axis("off")
    axes[1, i].imshow(recon[i, 0], cmap="copper"); axes[1, i].axis("off")
axes[0, 0].set_ylabel("in")
fig.suptitle("Top: photo. Bottom: rebuilt from 16 numbers.")
fig.tight_layout(); plt.show()
"""),
        ("md", """
## Try this

- `warm-up` — Change the MLP hidden width from 64 to 8. Does the test accuracy drop?
- `stretch` — In the autoencoder, change the hallway from 16 numbers to 2. The paintings should get worse. That is the cost of a shorter summary.
- `stretch` — Run `03_transfer_learning.py`. It freezes ResNet-18 and trains the last layer on a few hundred CIFAR photos.
"""),
    ]


if __name__ == "__main__":
    write_notebook(ROOT / "1_Foundations/foundations.ipynb", foundations())
    write_notebook(ROOT / "2_Supervised_ML/supervised_ml_tutorials.ipynb", supervised())
    write_notebook(ROOT / "3_Unsupervised_ML/unsupervised_ml_tutorials.ipynb", unsupervised())
    write_notebook(ROOT / "4_Deep_Learning/deep_learning_tutorials.ipynb", deep())
