"""Canny edges on a still photo."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from sippkit.cli import ensure_scene, image_or_camera, script_home

def main():
    args = image_or_camera("Canny edges.")
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    frame = cv2.imread(str(path))
    edges = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 60, 140)
    dest = home / "assets" / "out_edges.png"
    cv2.imwrite(str(dest), edges)
    print("saved", dest, "edge pixels", int(edges.sum() // 255))

if __name__ == "__main__":
    main()
