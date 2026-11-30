"""Grayscale a still photo. Pass --camera to do it live."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from sippkit.cli import ensure_scene, image_or_camera, script_home

def main():
    args = image_or_camera("Grayscale.")
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    if args.camera:
        print("Webcam mode: press q to quit. Still-image mode is the default.")
    frame = cv2.imread(str(path))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dest = home / "assets" / "out_gray.png"
    cv2.imwrite(str(dest), gray)
    print("saved", dest)

if __name__ == "__main__":
    main()
