"""Write a short clip of a still photo sliding, so there is a video without a webcam."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from sippkit.cli import ensure_scene, image_or_camera, script_home

def main():
    args = image_or_camera("Write a short video.")
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    frame = cv2.imread(str(path))
    h, w = frame.shape[:2]
    dest = home / "assets" / "out_clip.avi"
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"MJPG"), 8, (w, h))
    if not writer.isOpened():
        print("This OpenCV build could not open a video writer. Saved a PNG instead.")
        cv2.imwrite(str(home / "assets" / "out_clip_frame.png"), frame)
        return
    for shift in range(16):
        writer.write(np.roll(frame, shift, axis=1))
    writer.release()
    print("saved", dest)

if __name__ == "__main__":
    main()
