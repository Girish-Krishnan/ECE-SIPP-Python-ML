"""Background subtraction needs motion. On a still photo we shift a copy and subtract that."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from sippkit.cli import ensure_scene, image_or_camera, script_home

def main():
    args = image_or_camera("Background subtraction.")
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    frame = cv2.imread(str(path))
    shifted = np.roll(frame, 12, axis=1)
    diff = cv2.absdiff(frame, shifted)
    dest = home / "assets" / "out_motion.png"
    cv2.imwrite(str(dest), diff)
    print("saved", dest, "(still photo, compared with a copy slid 12 pixels)")

if __name__ == "__main__":
    main()
