"""Draw on a photo. The same calls work on a webcam frame."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from sippkit.cli import ensure_scene, image_or_camera, script_home

def main():
    args = image_or_camera("Draw shapes.")
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    frame = cv2.imread(str(path))
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (8, 8), (w - 8, h - 8), (30, 90, 160), 2)
    cv2.circle(frame, (w // 2, h // 2), 18, (40, 140, 70), 2)
    cv2.putText(frame, "sipp", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2, cv2.LINE_AA)
    dest = home / "assets" / "out_draw.png"
    cv2.imwrite(str(dest), frame)
    print("saved", dest)

if __name__ == "__main__":
    main()
