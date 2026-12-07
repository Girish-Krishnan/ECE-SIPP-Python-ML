"""Notebooks for language, vision, time series, RL, robotics, applications, projects."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.build_explore import setup
from tools.nbutil import write_notebook


def nlp():
    return [
        ("md", """
# Language — turning words into numbers a model can add

**You will be able to**

- Split a sentence into tokens.
- Turn a pile of sentences into a table of word counts.
- See a feelings-ruler, then (if the download works) a real sentiment model.

| | |
| --- | --- |
| Difficulty | warm-up |
| Time | about 60 minutes |
| Needs | scikit-learn, nltk. Transformers and spaCy are optional. |

> **What can go wrong.** The first time NLTK runs, it downloads its tokenizer. A sentiment model is a separate download.
"""),
        ("code", setup("5_NLP") + """
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
text = "Natural language processing with Python is fun!"
print(nltk.word_tokenize(text))
"""),
        ("md", """
## A bag of words

Forget order. Count how often each word shows up. Two sentences that share words land near each other, even if a poet would be offended.
"""),
        ("code", """
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

docs = [
    "I love this robot arm lab",
    "The conveyor belt demo was fun and great",
    "Amazing recycling sorter, I love it",
    "This bug is terrible and boring",
    "I hate waiting for the webcam",
    "The homework is boring and terrible",
]
labels = ["pos", "pos", "pos", "neg", "neg", "neg"]
vec = CountVectorizer()
counts = vec.fit_transform(docs)
print("words:", vec.get_feature_names_out().tolist())
fig, ax = plt.subplots(figsize=(7.2, 3.2))
im = ax.imshow(counts.toarray(), cmap="Oranges")
ax.set_xticks(range(len(vec.get_feature_names_out())))
ax.set_xticklabels(vec.get_feature_names_out(), rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(docs)))
ax.set_yticklabels([d[:28] for d in docs], fontsize=8)
ax.set_title("Rows are sentences, columns are words, color is the count")
fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout(); plt.show()

mine = "I love the lab but the bug is boring"
clf = make_pipeline(CountVectorizer(), LogisticRegression(max_iter=200))
clf.fit(docs, labels)
print("A new sentence:", mine)
print("Guess:", clf.predict([mine])[0], "probabilities",
      dict(zip(clf.classes_, clf.predict_proba([mine])[0].round(2))))
"""),
        ("md", """
## Feelings, first with a ruler you can read

Add up a few words we scored by hand. Then, if `transformers` is installed, ask a small downloaded model the same question. If it is not installed, the ruler still ran. That is the point of a fallback.
"""),
        ("code", """
from sippkit.show import sentiment_figure
display(sentiment_figure()); plt.show()
try:
    from transformers import pipeline
    sentiment = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    for sentence in ["I love this lab", "This bug is terrible", "The lab is fine"]:
        result = sentiment(sentence)[0]
        print(f"{sentence:24s} {result['label']:8s} {result['score']:.2f}")
except Exception as exc:
    print("Transformer model not loaded (", type(exc).__name__, "). The bar chart above is the offline version.")
    print("Install later with: pip install transformers")
"""),
        ("md", """
## Names in a sentence

spaCy tags "Apple" as an organization and "California" as a place. The small English model is a download. If it is missing, the cell explains how to get it and moves on.

## Try this

- `warm-up` — Add your own sentence to `docs` and to the feelings cell. Did the guess match what you meant?
- `stretch` — `python -m spacy download en_core_web_sm`, then rerun the name-tagger.
- `stretch` — Order matters and bags of words ignore it. Find two sentences with the same words in a different order that should mean different things.
"""),
        ("code", """
sentence = "Apple was founded by Steve Jobs in California."
try:
    import spacy
    try:
        tagger = spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        tagger = spacy.load("en_core_web_sm")
    doc = tagger(sentence)
    for ent in doc.ents:
        print(f"{ent.text:16s} {ent.label_}")
except Exception as exc:
    print("spaCy model not available:", type(exc).__name__, exc)
    print("The sentence we would have tagged:", sentence)
"""),
    ]


def vision():
    return [
        ("md", """
# Computer vision — filters you can see

**You will be able to**

- Turn one still photo into gray, blurred, edges, and a cartoon.
- Understand a webcam script as "the same function, on every frame."
- Run the whole folder without a camera.

| | |
| --- | --- |
| Difficulty | warm-up |
| Time | about 45 minutes |
| Needs | opencv-python |

The `.py` files open a webcam if you pass `--camera`. By default they read `assets/sample.png` and save a picture, so Colab and a desktop with no camera both work.

Haar cascades are a classic first face detector. Newer detectors (the applications section) look different. Haar is here because you can see the idea: slide a template, vote.
"""),
        ("code", setup("6_OpenCV") + """
import cv2
from sippkit.recycle import render_scene
scene = render_scene(np.random.default_rng(1))
scene.save("assets/sample.png")
bgr = cv2.cvtColor(np.asarray(scene), cv2.COLOR_RGB2BGR)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(bgr, (11, 11), 0)
edges = cv2.Canny(gray, 60, 140)
color = cv2.bilateralFilter(bgr, 7, 50, 50)
cartoon = cv2.bitwise_and(color, cv2.cvtColor(cv2.bitwise_not(edges), cv2.COLOR_GRAY2BGR))
stages = {
    "photo": bgr, "gray": cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
    "blur": blur, "edges": cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), "cartoon": cartoon,
}
fig, axes = plt.subplots(1, 5, figsize=(11, 2.6))
for ax, (name, frame) in zip(axes, stages.items()):
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.set_title(name); ax.axis("off")
    cv2.imwrite(f"assets/out_{name}.png", frame)
fig.suptitle("One photo, five ways of looking")
fig.tight_layout(); plt.show()
"""),
        ("md", """
## Drawing is also computer vision

Before a model, you can measure. A bright blob detector is the recycling rule, wearing an OpenCV hat.
"""),
        ("code", """
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
# Green-ish pixels, the plastic bottle.
mask = cv2.inRange(hsv, (35, 40, 40), (90, 255, 255))
ys, xs = np.where(mask > 0)
fig, axes = plt.subplots(1, 2, figsize=(7, 3))
axes[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); axes[0].set_title("photo"); axes[0].axis("off")
axes[1].imshow(mask, cmap="gray"); axes[1].set_title("pixels the green ruler kept"); axes[1].axis("off")
if len(xs):
    axes[0].scatter([xs.mean()], [ys.mean()], c="red", s=40)
    print(f"Green blob center at x={xs.mean():.0f}, y={ys.mean():.0f}")
fig.tight_layout(); plt.show()
"""),
        ("md", """
## Try this

- `warm-up` — Change the Canny thresholds (`60, 140`) and watch which edges survive.
- `warm-up` — Run `python 01_gray_filter.py` and then `python 01_gray_filter.py --camera` on a laptop with a webcam.
- `stretch` — `python 03_face_detection.py` on the included photo. If Haar finds nothing, say so in a sentence: templates only fire on the kind of face they were built for.
"""),
    ]


def timeseries():
    return [
        ("md", """
# Signals over time — the future as a careful extension of the past

**You will be able to**

- Smooth a wiggly measurement with a moving average.
- Separate a seasonal wiggle from a slow climb.
- Read an autocorrelation plot as "does this month look like last month?"

| | |
| --- | --- |
| Difficulty | warm-up |
| Time | about 60 minutes |
| Needs | pandas, matplotlib, statsmodels |

The series is atmospheric CO₂ from statsmodels' bundled dataset. No download.
"""),
        ("code", setup("7_Time_Series") + """
import pandas as pd
import statsmodels.api as sm
from sippkit.anim import save_gif
from sippkit.show import forecast_frames
save_gif(forecast_frames(), "assets/hero.gif")
display(Image(filename="assets/hero.gif"))
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("ME").mean().ffill()
print(co2.tail())
"""),
        ("md", """
## A moving average is a low-pass filter

An electrical engineer already knows this move: average the last few samples so the noise shrinks and the slow trend stays.
"""),
        ("code", """
smooth = co2.rolling(12).mean()
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.plot(co2.index, co2.values, color="#C9C1B6", lw=1, label="monthly")
ax.plot(smooth.index, smooth.values, color="#1F6F8B", lw=2.2, label="12-month average")
ax.set_title("Mauna Loa CO₂ — the wiggle is the year, the climb is the trend")
ax.set_ylabel("ppm")
ax.legend()
fig.tight_layout(); plt.show()
"""),
        ("md", """
## Take the year out, and forecast the rest

Seasonal decomposition splits the series into trend, repeating season, and leftover. Holt-Winters then continues all three past the last measurement. We hold out the last two years and only then look.
"""),
        ("code", """
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
result = seasonal_decompose(co2, model="additive", period=12)
fig = result.plot()
fig.set_size_inches(8.2, 7.2)
fig.suptitle("Trend, season, and leftover", fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.96))
plt.show()

train, test = co2.iloc[:-24], co2.iloc[-24:]
hw = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit()
forecast = hw.forecast(len(test))
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.plot(train.index[-60:], train.values[-60:], color="#1F6F8B", label="train")
ax.plot(test.index, test.values, color="#1C2430", label="what actually happened")
ax.plot(forecast.index, forecast.values, color="#E0A106", lw=2, label="forecast")
ax.set_title("Held-out two years. The gold line never saw them.")
ax.legend()
fig.tight_layout(); plt.show()
print("Mean absolute error on the holdout:", round(float(np.mean(np.abs(forecast.values - test.values))), 3))
"""),
        ("md", """
## Does this month look like last month?

Autocorrelation is the correlation of the series with a delayed copy of itself. A spike at 12 months means the seasonal wiggle is real.
"""),
        ("code", """
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
fig, axes = plt.subplots(2, 1, figsize=(7, 4.6))
plot_acf(co2, lags=36, ax=axes[0])
plot_pacf(co2, lags=36, ax=axes[1], method="ywm")
axes[0].set_title("Autocorrelation — the spike at 12 months is the season")
fig.tight_layout(); plt.show()
"""),
        ("md", """
## Try this

- `warm-up` — Change the rolling window from 12 to 3 and to 36. Which one still shows the seasons?
- `stretch` — Fit the same Holt-Winters model with `seasonal=None`. How much worse is the holdout error?
"""),
    ]


def rl():
    return [
        ("md", """
# Learning by trying

**You will be able to**

- Describe the loop: act, see what happened, keep what worked.
- Watch a pole fall under random pushes and stand under a tuned controller.
- See a guess-and-check learner improve that controller.

| | |
| --- | --- |
| Difficulty | warm-up for cart-pole, stretch for anything with a humanoid |
| Time | about 45 minutes |
| Needs | gymnasium. `stable-baselines3` is optional, used by the scripts. |

A humanoid will not walk after 10,000 steps, and this notebook does not pretend otherwise. The script `02_humanoid_ppo.py` explains how to try that run, and it exits cleanly if you do not opt in.

> **What can go wrong.** A learning curve that climbs and an animation of a fallen robot can both be "correct." Always watch a rollout, not only the score.
"""),
        ("code", setup("8_Reinforcement_Learning") + """
import gymnasium as gym
from sippkit.anim import save_gif
from sippkit.physics import cartpole_pd, hillclimb_cartpole, rollout_cartpole
from sippkit.show import cartpole_compare_frames, learning_curve_figure
save_gif(cartpole_compare_frames(n=30), "assets/hero.gif")
display(Image(filename="assets/hero.gif"))
"""),
        ("md", """
## The loop, on a stick on a cart

State: where the cart is, how fast, how tilted the pole is, how fast it is tipping. Action: push left or push right. Reward: +1 for every moment the pole is still up.

The hand-tuned rule weights the tilt much more than the cart's position. Angle zero means straight up.
"""),
        ("code", """
def report(name, policy, seed=1):
    _, _, score = rollout_cartpole(policy, seed=seed, max_steps=500)
    print(f"{name:22s} stayed up for {score:.0f} steps")

rng = np.random.default_rng(0)
report("always push left", lambda obs: 0)
report("random pushes", lambda obs: int(rng.integers(0, 2)))
report("hand-tuned", cartpole_pd)
gains, scores = hillclimb_cartpole(generations=14, population=6, seed=7)
report("after guess-and-check", lambda obs, g=gains: cartpole_pd(obs, g))
display(learning_curve_figure(
    scores, "generation", "steps balanced (average of 3 starts)",
    "Guess-and-check keeps a controller only when the pole lasts longer",
))
plt.show()
print("Gains it kept [cart, cart speed, tilt, tilt speed]:", np.round(gains, 2))
"""),
        ("md", """
## Mountain car — a controller you can invent, and one that needs practice

The car is in a valley and the engine is too weak to drive straight up. You have to go backwards first and build speed. A short DQN run often never finds that trick, which used to look like a "successful" training cell with a car that never reaches the flag.

Here is a controller that does the obvious thing: accelerate in the direction you are already moving, so you pump the valley. The script `01_train_mountaincar.py` can also try DQN for a few thousand steps and will tell you honestly if the flag was reached.
"""),
        ("code", """
def pump(obs):
    position, velocity = obs
    if abs(velocity) < 1e-3:
        return 0 if position < -0.5 else 2
    return 2 if velocity > 0 else 0

env = gym.make("MountainCar-v0")
obs, _ = env.reset(seed=0)
positions = []
for _ in range(200):
    obs, reward, terminated, truncated, _ = env.step(pump(obs))
    positions.append(obs[0])
    if terminated or truncated:
        break
env.close()
print(f"Pump controller: max height {max(positions):.2f} (the flag is at 0.5), steps {len(positions)}")
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.plot(positions, color="#1F6F8B")
ax.axhline(0.5, color="#2E9B4F", ls="--", label="flag")
ax.set_xlabel("step"); ax.set_ylabel("position")
ax.set_title("Build speed. Then the hill is easy.")
ax.legend(); fig.tight_layout(); plt.show()
"""),
        ("md", """
## Try this

- `warm-up` — Change the hand-tuned tilt gain from 15 to 0. Does the pole still stand?
- `stretch` — In `01_train_mountaincar.py`, compare the pump controller's episode length with a short DQN run.
- `stretch, and honest` — `SIPP_FULL=1 python 02_humanoid_ppo.py` needs MuJoCo and will not look like walking after a short run. Read the script's note before you spend the afternoon.
"""),
    ]


def robotics():
    return [
        ("md", """
# Robotics — the arm after the sort

Section 0 built the eyes. This section moves something.

**You will be able to**

- Balance a pole with a controller you could write on a whiteboard, and drag the pole's mass until that same controller falls.
- Swing nothing magical: a pendulum holder that works only near the top.
- Steer a two-link arm with trigonometry, then copy that motion from demonstrations.

| | |
| --- | --- |
| Difficulty | core if Section 0 made sense. Rewriting the arm is a stretch. |
| Time | about 75 minutes |
| Needs | numpy, matplotlib, gymnasium. No GPU. No game window. |

Cart-pole and the pendulum use Gymnasium's physics, the same textbook plants from a controls class. We draw the frames ourselves. The arm is two links and a bit of trig. Its joints use PD control: a spring that pulls toward the goal, plus a damper that keeps the motion from oscillating.

> **Speaker note, if you teach this live.** "Level 2 of the recycling lab was the photos we stopped cherry-picking. This is a heavier pole. Same lesson: a rule fit to one situation breaks when that situation changes, and here the change is a mass you would barely notice on a drawing."
"""),
        ("code", setup("9_Robotics") + """
import math
import gymnasium as gym
from sippkit.anim import save_gif
from sippkit.physics import (
    arm_fk, arm_reach, cartpole_pd, hillclimb_cartpole, imitate_arm,
    pendulum_hold_only, rollout_cartpole, rollout_pendulum,
)
from sippkit.physics import mass_sweep, rollout_cartpole_mass
from sippkit.show import arm_frames, cartpole_compare_frames, learning_curve_figure, mass_curve_figure, mass_sweep_frames
save_gif(arm_frames(n=24), "assets/hero.gif")
save_gif(cartpole_compare_frames(n=28), "assets/cartpole.gif")
display(Markdown("**The arm, heading for the green bin**"))
display(Image(filename="assets/hero.gif"))
display(Markdown("**Random pushes versus a tuned controller**"))
display(Image(filename="assets/cartpole.gif"))
"""),
        ("md", """
## Four numbers, one push

Observation: cart position, cart speed, pole angle, pole angular speed. Angle is **zero when the pole is straight up**. The controller is a weighted sum. If the sum is positive, push right.

The big weight is on the angle. A controls student would call this a linear state-feedback law, a cousin of PD control.
"""),
        ("code", """
def episode(policy, masspole=0.1, seed=0, steps=500, start_angle=0.18):
    # Start from a real lean, about 10 degrees. The fail line is 12 degrees.
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    plant = env.unwrapped
    plant.masspole = masspole
    plant.total_mass = plant.masscart + plant.masspole
    plant.polemass_length = plant.masspole * plant.length
    plant.state = np.array([0.0, 0.0, start_angle, 0.0])
    obs = np.array(plant.state, dtype=np.float32)
    total = 0.0
    trace = [np.array(obs, dtype=float)]
    for _ in range(steps):
        obs, reward, terminated, truncated, _ = env.step(int(policy(obs)))
        total += reward
        trace.append(np.array(obs, dtype=float))
        if terminated or truncated:
            break
    env.close()
    return total, trace

masses, survived = mass_sweep()
print("Same gains. Only the pole's mass changes. 400 steps means it held.")
for mass, steps in zip(masses, survived):
    print(f"  {mass:4.1f} kg   {steps:5.0f} steps")
print("Measured on a 0.18 rad lean: it holds through 4.5 kg, falls at step 74 when the pole is 4.6 kg, and falls at step 8 at 8 kg.")
print("Around 4.4 kg it is still up, but the leftover tilt has about doubled. That is the wobble.")
display(mass_curve_figure(masses, survived, current=0.1))
plt.show()
save_gif(mass_sweep_frames(), "assets/mass.gif")
display(Markdown("**Drag is below. This GIF is the same sweep, for GitHub.**"))
display(Image(filename="assets/mass.gif", width=520))
"""),
        ("md", """
## Learning the four gains by trying

Start from zeros, which cannot balance anything. Propose a handful of gain vectors. Keep one only if the pole stays up longer. This is the smallest version of reinforcement learning: search in the space of controllers.
"""),
        ("code", """
gains, scores = hillclimb_cartpole(generations=14, population=6, seed=7)
display(learning_curve_figure(
    scores, "generation", "steps balanced",
    "Keep a guess only when the pole lasts longer",
))
plt.show()
_, _, score = rollout_cartpole(lambda obs, g=gains: cartpole_pd(obs, g), seed=5, max_steps=500)
print("Held-out episode with the learned gains:", score)
"""),
        ("md", """
### Drag the pole's mass

Same controller the whole time. Static curve first, so GitHub still shows the idea. In Colab or Jupyter the slider reruns one episode and marks that mass on the curve.

A hand-tuned controller is brittle to a change you would barely notice. That is the robotics version of the hand rule failing on Level 2.
"""),
        ("code", """
def show_gain(tilt_gain=15):
    policy = lambda obs, k=tilt_gain: cartpole_pd(obs, (1.0, 1.0, k, 3.0))
    score, trace = episode(policy, seed=1, steps=300)
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ax.plot([t[2] for t in trace], color="#1F6F8B")
    ax.set_title(f"tilt gain {tilt_gain:.0f}    balanced {score:.0f} steps")
    ax.set_xlabel("step"); ax.set_ylabel("tilt")
    fig.tight_layout(); display(fig); plt.close(fig)

def show_mass(mass_kg=0.1):
    score, trace = episode(cartpole_pd, masspole=float(mass_kg), steps=400)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    axes[0].plot([t[2] for t in trace], color="#1F6F8B")
    axes[0].axhline(0, color="#1C2430", lw=0.8)
    axes[0].set_title(f"{mass_kg:.2f} kg    survived {score:.0f} steps")
    axes[0].set_xlabel("step"); axes[0].set_ylabel("tilt (radians)")
    held = survived >= 399
    axes[1].plot(masses, survived, color="#1F6F8B", lw=2)
    axes[1].scatter(masses[held], survived[held], marker="o", s=36, color="#1F6F8B", label="still up")
    axes[1].scatter(masses[~held], survived[~held], marker="X", s=46, color="#E07B2A", label="fell")
    axes[1].axvline(mass_kg, color="#1C2430", ls="--", lw=1.1)
    axes[1].set_xlabel("pole mass (kg)"); axes[1].set_ylabel("steps survived")
    axes[1].set_title("where this drag sits")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); display(fig); plt.close(fig)

def _slider_has_a_frontend():
    # nbconvert has no widget frontend, and waiting on one can stall the kernel.
    # Jupyter and Colab still get the slider.
    try:
        import os
        command = open(f"/proc/{os.getppid()}/cmdline", "rb").read()
    except Exception:
        return True
    return b"nbconvert" not in command

show_mass(0.1)
if _slider_has_a_frontend():
    try:
        import ipywidgets as widgets
        display(widgets.interactive(
            show_mass,
            mass_kg=widgets.FloatSlider(value=0.1, min=0.1, max=8.0, step=0.1, description="pole kg"),
        ))
    except Exception as exc:
        print("Slider unavailable, static figure kept.", type(exc).__name__)
else:
    print("Static figure in this run. Open the notebook in Jupyter or Colab to drag the mass.")
"""),
        ("md", """
## A pendulum that can hold, but cannot get up

Near the top, a PD torque (spring plus damper) holds the pendulum. From the bottom, the same law just presses it into the floor. Swing-up — pumping energy until you can catch it at the top — is a classic project. The torque limit is small, which is why it is a project and not a one-liner.
"""),
        ("code", """
def draw_pendulum(states, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")
    # Ghost of the path, then the last pose. Angle 0 is upright: tip = (sin, cos).
    for state in states[:: max(1, len(states)//8)]:
        th = state[0]
        ax.plot([0, math.sin(th)], [0, math.cos(th)], color="#E7DFD4", lw=2)
    th = states[-1][0]
    ax.plot([0, math.sin(th)], [0, math.cos(th)], color="#1F6F8B", lw=3)
    ax.scatter([math.sin(th)], [math.cos(th)], s=40, color="#E0A106", zorder=3)
    ax.scatter([0], [1.0], marker="x", c="#2E9B4F")
    ax.set_title(title)
    fig.tight_layout(); plt.show()

held, _ = rollout_pendulum(pendulum_hold_only, steps=80, reset_angle=0.25)
fallen, _ = rollout_pendulum(pendulum_hold_only, steps=80, reset_angle=math.pi)
draw_pendulum(held, "Started near the top. PD holds.")
draw_pendulum(fallen, "Started at the bottom. Same PD, still down.")
"""),
        ("md", """
## Two links, a bin, and a copycat

Inverse kinematics: given the bin, what joint angles put the hand there? For two links that is the law of cosines. A PD loop on each joint eases the arm from its home pose into that answer.

Imitation: record the PD arm reaching several bins. Later, for a new pose, copy the demonstration that looked most like now. No reward function. Just "do what the careful controller did when the situation looked like this."
"""),
        ("code", """
target = np.array([1.2, 0.7])
history, goal = arm_reach(target, steps=40)
elbow, tip = arm_fk(*history[-1])
print("Hand ended at", np.round(tip, 3), "target was", target)

demos = np.array([[0.4, 0.9], [1.1, 0.5], [0.2, 1.1], [1.4, 0.4], [0.8, 1.0]])
clone = imitate_arm(demos, k=3)
q = np.array([0.4, -0.8])
cloned = [q.copy()]
for _ in range(40):
    q = clone(q, target)
    cloned.append(q.copy())
_, cloned_tip = arm_fk(*cloned[-1])
print("Copycat hand ended at", np.round(cloned_tip, 3))

fig, ax = plt.subplots(figsize=(5.2, 4.2))
for path, color, label in (
    (history, "#1F6F8B", "PD, from trigonometry"),
    (cloned, "#E07B2A", "copycat, from demonstrations"),
):
    tips = np.array([arm_fk(q1, q2)[1] for q1, q2 in path])
    ax.plot(tips[:, 0], tips[:, 1], color=color, lw=2, label=label)
ax.scatter([target[0]], [target[1]], marker="x", s=80, color="#C44536", label="bin")
ax.set_aspect("equal"); ax.legend(fontsize=8)
ax.set_title("Both hands were asked for the same bin")
fig.tight_layout(); plt.show()
"""),
        ("md", """
## Try this

- `warm-up` — Drag the pole-mass slider from 4.4 kg to 4.6 kg. What changed, and what did not?
- `stretch` — Move `target` outside the demonstrations, for example `[-0.5, 1.4]`. Does the copycat still get close? That is distribution shift again.
- `stretch` — Write a swing-up for the pendulum: pump while it is low, and hand over to the PD holder when the angle is small and the speed is not huge. The torque limit is ±2.

The eyes from Section 0 pick the bin. This arm moves the item. `Projects/` has that combined starter written out as a project, not a solved lab.
"""),
    ]


if __name__ == "__main__":
    write_notebook(ROOT / "5_NLP/nlp_tutorials.ipynb", nlp())
    write_notebook(ROOT / "6_OpenCV/vision.ipynb", vision())
    write_notebook(ROOT / "7_Time_Series/time_series_tutorials.ipynb", timeseries())
    write_notebook(ROOT / "8_Reinforcement_Learning/reinforcement_learning_tutorials.ipynb", rl())
    write_notebook(ROOT / "9_Robotics/robotics.ipynb", robotics())
