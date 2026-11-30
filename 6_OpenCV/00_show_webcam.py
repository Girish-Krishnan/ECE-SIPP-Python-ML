"""Show a photo, or the webcam if you pass --camera."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from sippkit.cli import ensure_scene, image_or_camera, script_home

def process(frame):
    return frame

def main():
    args = image_or_camera("Show a still photo, or a webcam with --camera.")
    home = script_home(__file__)
    if args.camera:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("No camera. Re-run without --camera to use assets/sample.png.")
            return
        print("Press q to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("camera", process(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release(); cv2.destroyAllWindows()
        return
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    frame = cv2.imread(str(path))
    out = process(frame)
    dest = home / "assets" / "out_camera_still.png"
    cv2.imwrite(str(dest), out)
    print("saved", dest, out.shape)

if __name__ == "__main__":
    main()
