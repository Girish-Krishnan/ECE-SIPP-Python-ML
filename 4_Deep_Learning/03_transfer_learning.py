"""Freeze ResNet-18 and train the last layer on small color photos.

The transform is defined before any image is loaded, and it has three channels
(the old notebook accidentally reused the one-channel MNIST transform).

Default photos are synthetic 32x32 RGB, so this runs with no CIFAR download.
Set SIPP_CIFAR=1 to use real CIFAR-10. Set SIPP_FULL=1 together with that for
a longer 224px run.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms


class ToyColor(Dataset):
    def __init__(self, n, transform, seed):
        rng = np.random.default_rng(seed)
        self.images = rng.integers(0, 255, size=(n, 32, 32, 3), dtype=np.uint8)
        self.labels = rng.integers(0, 10, size=n)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index])
        return self.transform(image), int(self.labels[index])


def main():
    use_cifar = os.environ.get("SIPP_CIFAR") == "1"
    full = os.environ.get("SIPP_FULL") == "1"
    size = 224 if full else 96
    n_train = 2000 if full else 200
    epochs = 2 if full else 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    if use_cifar:
        train_full = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
        test_full = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)
        from torch.utils.data import Subset
        train_loader = DataLoader(Subset(train_full, range(n_train)), batch_size=32, shuffle=True)
        test_loader = DataLoader(Subset(test_full, range(200)), batch_size=32)
        print("Using real CIFAR-10.")
    else:
        train_loader = DataLoader(ToyColor(n_train, transform, seed=0), batch_size=32, shuffle=True)
        test_loader = DataLoader(ToyColor(200, transform, seed=1), batch_size=32)
        print("Using synthetic RGB photos. Set SIPP_CIFAR=1 for real CIFAR-10.")

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.to(device)
    opt = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            opt.step()
            total += float(loss.detach())
        print(f"epoch {epoch + 1} mean loss {total / len(train_loader):.3f}")

    model.eval()
    correct = seen = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += int((model(images).argmax(1) == labels).sum())
            seen += len(labels)
    print(f"accuracy on 200 test photos: {correct / seen:.1%}")
    print(f"(frozen trunk, {n_train} train photos, {size}px. SIPP_FULL=1 trains longer.)")

    images, labels = next(iter(test_loader))
    with torch.no_grad():
        pred = model(images.to(device)).argmax(1).cpu()
    # Undo the normalization only for the picture. The tensor the model saw stays normalized.
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    show = (images[0] * std + mean).clamp(0, 1).permute(1, 2, 0)
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(show)
    ax.set_title(f"guess {int(pred[0])}  truth {int(labels[0])}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig("transfer_preview.png")
    print("saved transfer_preview.png")


if __name__ == "__main__":
    main()
