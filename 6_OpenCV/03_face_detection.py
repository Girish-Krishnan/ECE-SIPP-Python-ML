"""Haar face detector on a still photo.

Modern detectors look different; this one is here because the template idea is visible.
It often finds nothing on drawings. That is a result, not a crash.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from sippkit.cli import ensure_scene, image_or_camera, script_home

def main():
    args = image_or_camera("Haar faces on a still image.")
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    frame = cv2.imread(str(path))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, 1.2, 4)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 80, 200), 2)
    dest = home / "assets" / "out_faces.png"
    cv2.imwrite(str(dest), frame)
    print(f"faces found: {len(faces)}. saved {dest}")
    if len(faces) == 0:
        print("No face in this photo. Try --image with a portrait. Haar misses a lot, including cartoons.")

if __name__ == "__main__":
    main()
