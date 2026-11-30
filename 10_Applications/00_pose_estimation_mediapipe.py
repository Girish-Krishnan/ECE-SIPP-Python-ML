"""Pose on a still image.

MediaPipe 0.10.31 removed mp.solutions. This script uses the Tasks API when a
.task model is already on disk, and otherwise draws a standing stick figure so
you can see the output of a pose model without a webcam or a download.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from sippkit.cli import ensure_scene, script_home

BONES = [((160, 60), (120, 110)), ((160, 60), (200, 110)), ((120, 110), (200, 110)),
         ((120, 110), (90, 170)), ((90, 170), (80, 220)), ((200, 110), (230, 170)),
         ((230, 170), (240, 220)), ((130, 200), (190, 200)), ((130, 200), (125, 270)),
         ((125, 270), (120, 330)), ((190, 200), (195, 270)), ((195, 270), (200, 330))]

def draw_stick(frame):
    for a, b in BONES:
        cv2.line(frame, a, b, (40, 110, 140), 2, cv2.LINE_AA)
    for point in {p for bone in BONES for p in bone}:
        cv2.circle(frame, point, 4, (40, 170, 220), -1, cv2.LINE_AA)
    return frame

def try_tasks(frame, home: Path):
    model = home / "pose_landmarker_lite.task"
    if not model.exists():
        return None
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
    )
    detector = vision.PoseLandmarker.create_from_options(options)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    if not result.pose_landmarks:
        return frame
    h, w = frame.shape[:2]
    for pose in result.pose_landmarks:
        for lm in pose:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (40, 170, 220), -1)
    return frame

def main():
    home = script_home(__file__)
    frame = cv2.imread(str(ensure_scene(home / "assets")))
    used = "stick-figure fallback"
    try:
        updated = try_tasks(frame.copy(), home)
        if updated is not None:
            frame = updated
            used = "MediaPipe Tasks"
        else:
            frame = draw_stick(frame)
            print("No pose_landmarker_lite.task next to this script.")
            print("The Tasks API replaced mp.solutions in mediapipe 0.10.31.")
            print("Download the lite model from the MediaPipe model gallery to run it for real.")
    except Exception as exc:
        frame = draw_stick(cv2.imread(str(home / "assets" / "sample.png")))
        print("MediaPipe Tasks was not used:", type(exc).__name__, exc)
        used = "stick-figure fallback"
    dest = home / "assets" / "out_pose.png"
    cv2.imwrite(str(dest), frame)
    print("saved", dest, "via", used)

if __name__ == "__main__":
    main()
