"""Small NumPy networks for Section 4.

These train on a laptop and in the browser. No PyTorch, and no download.
Digits come from scikit-learn, which ships the 8 by 8 images.
"""

from __future__ import annotations

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class MLP:
    """A two-layer classifier with ReLU and a softmax output."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.w2 = rng.normal(0, np.sqrt(2 / n_hidden), size=(n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def forward(self, x: np.ndarray):
        hidden_raw = x @ self.w1 + self.b1
        hidden = np.maximum(hidden_raw, 0)
        logits = hidden @ self.w2 + self.b2
        return hidden_raw, hidden, logits

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray):
        hidden_raw, hidden, logits = self.forward(x)
        probs = _softmax(logits)
        n = len(y)
        loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())
        dlogits = probs
        dlogits[np.arange(n), y] -= 1
        dlogits /= n
        grads = {
            "w2": hidden.T @ dlogits,
            "b2": dlogits.sum(axis=0),
        }
        dhidden = dlogits @ self.w2.T
        dhidden[hidden_raw <= 0] = 0
        grads["w1"] = x.T @ dhidden
        grads["b1"] = dhidden.sum(axis=0)
        return loss, grads, probs

    def step(self, grads, lr: float) -> None:
        self.w1 -= lr * grads["w1"]
        self.b1 -= lr * grads["b1"]
        self.w2 -= lr * grads["w2"]
        self.b2 -= lr * grads["b2"]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[2].argmax(axis=1)


def train_mlp(x, y, hidden=32, epochs=25, lr=0.2, batch=64, seed=0):
    model = MLP(x.shape[1], hidden, int(y.max()) + 1, seed=seed)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(y))
        losses = []
        for start in range(0, len(y), batch):
            idx = order[start:start + batch]
            loss, grads, _ = model.loss_and_grads(x[idx], y[idx])
            model.step(grads, lr)
            losses.append(loss)
        history.append(float(np.mean(losses)))
    return model, history


def conv_forward(images: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    """Valid convolution. images are (n, h, w), kernels are (k, 3, 3)."""
    n, h, w = images.shape
    k = kernels.shape[0]
    out_h, out_w = h - 2, w - 2
    out = np.zeros((n, k, out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = images[:, i:i + 3, j:j + 3]
            out[:, :, i, j] = np.tensordot(patch, kernels, axes=([1, 2], [1, 2]))
    return out


class TinyCNN:
    """One learned conv layer, a ReLU, and a linear classifier."""

    def __init__(self, n_kernels=4, seed=0):
        rng = np.random.default_rng(seed)
        self.kernels = rng.normal(0, 0.2, size=(n_kernels, 3, 3))
        self.bias = np.zeros(n_kernels)
        flat = n_kernels * 6 * 6
        self.w = rng.normal(0, np.sqrt(2 / flat), size=(flat, 10))
        self.b = np.zeros(10)

    def forward(self, images):
        conv = conv_forward(images, self.kernels) + self.bias[None, :, None, None]
        hidden = np.maximum(conv, 0)
        flat = hidden.reshape(len(images), -1)
        logits = flat @ self.w + self.b
        return conv, hidden, flat, logits

    def loss_and_grads(self, images, y):
        conv, hidden, flat, logits = self.forward(images)
        probs = _softmax(logits)
        n = len(y)
        loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())
        dlogits = probs
        dlogits[np.arange(n), y] -= 1
        dlogits /= n
        grads = {"w": flat.T @ dlogits, "b": dlogits.sum(axis=0)}
        dflat = dlogits @ self.w.T
        dhidden = dflat.reshape(hidden.shape)
        dhidden[conv <= 0] = 0
        dk = np.zeros_like(self.kernels)
        _, h, w = images.shape
        for i in range(h - 2):
            for j in range(w - 2):
                patch = images[:, i:i + 3, j:j + 3]
                dk += np.tensordot(dhidden[:, :, i, j], patch, axes=([0], [0]))
        grads["kernels"] = dk
        grads["bias"] = dhidden.sum(axis=(0, 2, 3))
        return loss, grads

    def step(self, grads, lr):
        self.kernels -= lr * grads["kernels"]
        self.bias -= lr * grads["bias"]
        self.w -= lr * grads["w"]
        self.b -= lr * grads["b"]

    def predict(self, images):
        return self.forward(images)[3].argmax(axis=1)


def train_cnn(images, y, epochs=8, lr=0.15, batch=64, seed=0):
    model = TinyCNN(seed=seed)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(y))
        losses = []
        for start in range(0, len(y), batch):
            idx = order[start:start + batch]
            loss, grads = model.loss_and_grads(images[idx], y[idx])
            model.step(grads, lr)
            losses.append(loss)
        history.append(float(np.mean(losses)))
    return model, history


class AutoEncoder:
    def __init__(self, n_in=64, hidden=32, bottleneck=16, seed=0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / n_in), size=(n_in, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, np.sqrt(2 / hidden), size=(hidden, bottleneck))
        self.b2 = np.zeros(bottleneck)
        self.w3 = rng.normal(0, np.sqrt(2 / bottleneck), size=(bottleneck, hidden))
        self.b3 = np.zeros(hidden)
        self.w4 = rng.normal(0, np.sqrt(2 / hidden), size=(hidden, n_in))
        self.b4 = np.zeros(n_in)

    def forward(self, x):
        h1 = np.maximum(x @ self.w1 + self.b1, 0)
        z = np.maximum(h1 @ self.w2 + self.b2, 0)
        h2 = np.maximum(z @ self.w3 + self.b3, 0)
        recon = 1 / (1 + np.exp(-(h2 @ self.w4 + self.b4)))
        return h1, z, h2, recon

    def loss_and_grads(self, x):
        h1_raw = x @ self.w1 + self.b1
        h1 = np.maximum(h1_raw, 0)
        z_raw = h1 @ self.w2 + self.b2
        z = np.maximum(z_raw, 0)
        h2_raw = z @ self.w3 + self.b3
        h2 = np.maximum(h2_raw, 0)
        recon = 1 / (1 + np.exp(-(h2 @ self.w4 + self.b4)))
        n = len(x)
        loss = float(((recon - x) ** 2).mean())
        drecon = 2 * (recon - x) / (n * x.shape[1])
        dlogit = drecon * recon * (1 - recon)
        grads = {"w4": h2.T @ dlogit, "b4": dlogit.sum(axis=0)}
        dh2 = dlogit @ self.w4.T
        dh2[h2_raw <= 0] = 0
        grads["w3"] = z.T @ dh2
        grads["b3"] = dh2.sum(axis=0)
        dz = dh2 @ self.w3.T
        dz[z_raw <= 0] = 0
        grads["w2"] = h1.T @ dz
        grads["b2"] = dz.sum(axis=0)
        dh1 = dz @ self.w2.T
        dh1[h1_raw <= 0] = 0
        grads["w1"] = x.T @ dh1
        grads["b1"] = dh1.sum(axis=0)
        return loss, grads, recon

    def step(self, grads, lr):
        for name in ("w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4"):
            setattr(self, name, getattr(self, name) - lr * grads[name])


def train_autoencoder(x, bottleneck=16, epochs=20, lr=0.4, batch=64, seed=0):
    model = AutoEncoder(bottleneck=bottleneck, seed=seed)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            loss, grads, _ = model.loss_and_grads(x[idx])
            model.step(grads, lr)
            losses.append(loss)
        history.append(float(np.mean(losses)))
    return model, history
