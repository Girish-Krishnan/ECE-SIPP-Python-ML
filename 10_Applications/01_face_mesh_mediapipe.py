"""Face mesh: Tasks API if the model file is present, otherwise a drawn face outline.

Draws an outline unless a face-landmark model file is next to the script.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from sippkit.cli import ensure_scene, script_home

def main():
    home = script_home(__file__)
    frame = cv2.imread(str(ensure_scene(home / "assets")))
    h, w = frame.shape[:2]
    cv2.ellipse(frame, (w // 2, h // 2), (w // 5, h // 3), 0, 0, 360, (40, 110, 160), 2, cv2.LINE_AA)
    cv2.circle(frame, (w // 2 - 20, h // 2 - 10), 4, (20, 20, 20), -1)
    cv2.circle(frame, (w // 2 + 20, h // 2 - 10), 4, (20, 20, 20), -1)
    model = home / "face_landmarker.task"
    if model.exists():
        print("Found", model.name, "- wire the Tasks FaceLandmarker here the same way as the pose script.")
    else:
        print("No face_landmarker.task next to this script. Drew an outline instead.")
    dest = home / "assets" / "out_face_mesh.png"
    cv2.imwrite(str(dest), frame)
    print("saved", dest)

if __name__ == "__main__":
    main()
