"""Segment the thing inside a box.

Default: OpenCV GrabCut, which needs no checkpoint.
Optional: python 03_segment_anything.py --sam
That path expects a ViT-B checkpoint (not the old 2.4 GB ViT-H default) at
sam_vit_b_01ec64.pth and does not download it for you.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import cv2
import numpy as np
from sippkit.cli import ensure_scene, script_home

def grabcut(image):
    mask = np.zeros(image.shape[:2], np.uint8)
    h, w = mask.shape
    rect = (w // 5, h // 5, 3 * w // 5, 3 * h // 5)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask, rect, bg, fg, 3, cv2.GC_INIT_WITH_RECT)
    keep = np.where((mask == 1) | (mask == 3), 1, 0).astype(bool)
    out = image.copy()
    out[~keep] = (245, 240, 232)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam", action="store_true")
    parser.add_argument("--image", default="")
    args = parser.parse_args()
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    image = cv2.imread(str(path))
    if image is None:
        print("Could not read", path)
        return
    if args.sam:
        checkpoint = home / "sam_vit_b_01ec64.pth"
        if not checkpoint.exists():
            print("Missing", checkpoint.name)
            print("GrabCut ran instead. ViT-H (sam_vit_h_4b8939.pth, 2.4 GB) is no longer the default.")
        else:
            try:
                from segment_anything import SamPredictor, sam_model_registry
                sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
                predictor = SamPredictor(sam)
                predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                h, w = image.shape[:2]
                box = np.array([w // 4, h // 4, 3 * w // 4, 3 * h // 4])
                masks, _, _ = predictor.predict(box=box, multimask_output=False)
                image[masks[0]] = (0, 255, 0)
                cv2.imwrite(str(home / "assets" / "out_sam.png"), image)
                print("saved SAM overlay")
                return
            except Exception as exc:
                print("SAM did not run:", type(exc).__name__, exc)
    out = grabcut(image)
    dest = home / "assets" / "out_grabcut.png"
    cv2.imwrite(str(dest), out)
    print("saved", dest)

if __name__ == "__main__":
    main()
