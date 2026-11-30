"""Detect objects in a still photo.

Uses Ultralytics YOLO11 nano when that package is installed (the 2026-era small
model; yolov8n.pt still works if you pass --weights yolov8n.pt). Without the
package, a bright-blob detector runs so the script still finishes.
Pass --camera only when a webcam is actually attached.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import cv2
from sippkit.cli import ensure_scene, script_home

def blobs(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 60, 60), (180, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    drawn = frame.copy()
    kept = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 80:
            continue
        kept += 1
        cv2.rectangle(drawn, (x, y), (x + w, y + h), (40, 120, 200), 2)
    return drawn, kept

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--image", default="")
    args = parser.parse_args()
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    if args.camera:
        print("Webcam requested. If it fails, rerun without --camera.")
    frame = cv2.imread(str(path))
    try:
        from ultralytics import YOLO
        model = YOLO(args.weights)
        result = model(frame, verbose=False)[0]
        drawn = result.plot()
        print("YOLO detections:", len(result.boxes))
    except Exception as exc:
        drawn, kept = blobs(frame)
        print(f"Ultralytics not used ({type(exc).__name__}). Bright-blob boxes: {kept}.")
        print("pip install ultralytics  # then rerun; the nano weight downloads once.")
    dest = home / "assets" / "out_detect.png"
    cv2.imwrite(str(dest), drawn)
    print("saved", dest)

if __name__ == "__main__":
    main()
