"""Build the committed TrashNet subset and print the Section 0 accuracies.

Run from the repo root after the resized TrashNet zip has been unpacked at
``/tmp/trashnet/dataset-resized``. You do not need to run this. The photos are already in the repo.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sippkit.recycle import (  # noqa: E402
    CLASSES,
    extract_features,
    hand_rule,
)

SOURCE = Path("/tmp/trashnet/dataset-resized")
DEST = ROOT / "0_Introduction" / "recycling" / "photos"
PER_CLASS = 120
LEVEL1_CAP = 32


def prototype_score(label: str, features: np.ndarray) -> float:
    redness, saturation, shininess = features
    if label == "cardboard":
        return float(redness + saturation)
    if label == "metal":
        return float((20 - saturation) + shininess)
    return float(saturation - max(redness, 0) * 0.3)


def main():
    if not SOURCE.is_dir():
        raise SystemExit(f"Missing {SOURCE}. Unpack dataset-resized.zip there first.")
    if DEST.exists():
        shutil.rmtree(DEST)
    rng = np.random.default_rng(1)
    chosen = []
    for label in CLASSES:
        paths = sorted((SOURCE / label).glob("*.jpg"))
        take = rng.choice(len(paths), size=PER_CLASS, replace=False)
        for index in sorted(take):
            source = paths[int(index)]
            image = Image.open(source).convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
            folder = DEST / label
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / source.name
            image.save(target, quality=80, optimize=True)
            chosen.append(target)

    features = {}
    labels = {}
    for path in chosen:
        image = np.asarray(Image.open(path).convert("RGB"))
        features[path] = extract_features(image)
        labels[path] = path.parent.name

    level1 = []
    for label in CLASSES:
        pool = [path for path in chosen if labels[path] == label and hand_rule(features[path]) == label]
        pool.sort(key=lambda path: prototype_score(label, features[path]), reverse=True)
        level1.extend(pool[:LEVEL1_CAP])
    list_path = DEST.parent / "level1.txt"
    list_path.write_text("\n".join(str(path.relative_to(DEST)) for path in level1) + "\n")

    rule_level1 = np.mean([hand_rule(features[path]) == labels[path] for path in level1])
    rule_all = np.mean([hand_rule(features[path]) == labels[path] for path in chosen])
    print(f"photos {len(chosen)}  level1 {len(level1)}")
    print(f"rule level1 {rule_level1:.3f}  rule all {rule_all:.3f}")
    print(f"bytes {sum(path.stat().st_size for path in chosen)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
