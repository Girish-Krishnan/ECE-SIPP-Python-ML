"""Draw boxes on a photo.

Default: a bright-blob detector on assets/sample.jpg, no download.
SIPP_DETECT=1: Faster R-CNN (downloads a COCO weight) and draws boxes on the
original photo, not on the normalized tensor.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image
from sippkit.recycle import render_scene


def ensure_photo() -> Path:
    path = Path(__file__).resolve().parent / "assets" / "sample.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        render_scene(np.random.default_rng(0)).convert("RGB").save(path, quality=90)
    return path


def blobs(path: Path):
    import cv2
    image = cv2.imread(str(path))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 50, 50), (180, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.imshow(rgb)
    kept = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 60:
            continue
        kept += 1
        ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor="#C44536", lw=1.5))
    ax.set_title(f"bright blobs: {kept}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path.parent / "out_blobs.png")
    print("saved", path.parent / "out_blobs.png")
    print("Set SIPP_DETECT=1 to run Faster R-CNN. That downloads a COCO checkpoint.")


def faster_rcnn(path: Path):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights).to(device).eval()
    original = Image.open(path).convert("RGB")
    tensor = weights.transforms()(original).to(device)
    with torch.no_grad():
        prediction = model([tensor])[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(original)  # the photo, not the normalized tensor
    kept = 0
    for box, score in zip(prediction["boxes"], prediction["scores"]):
        if float(score) < 0.7:
            continue
        kept += 1
        x1, y1, x2, y2 = box.cpu()
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", lw=2))
    ax.set_title(f"Faster R-CNN boxes above 0.7: {kept}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path.parent / "out_detection.png")
    print("saved", path.parent / "out_detection.png")


def main():
    path = ensure_photo()
    if os.environ.get("SIPP_DETECT") == "1":
        faster_rcnn(path)
    else:
        blobs(path)


if __name__ == "__main__":
    main()
