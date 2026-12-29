"""A cartoon pass: smooth the color, keep the edges."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from sippkit.cli import ensure_scene, image_or_camera, script_home

def main():
    args = image_or_camera("Cartoon.")
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    frame = cv2.imread(str(path))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    color = cv2.bilateralFilter(frame, 7, 50, 50)
    cartoon = cv2.bitwise_and(color, cv2.cvtColor(cv2.bitwise_not(edges), cv2.COLOR_GRAY2BGR))
    dest = home / "assets" / "out_cartoon.png"
    cv2.imwrite(str(dest), cartoon)
    print("saved", dest)

if __name__ == "__main__":
    main()
