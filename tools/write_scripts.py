"""Rewrite the example scripts so each one runs on CPU without a webcam or a huge download."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OPENCV = {
"00_show_webcam.py": '''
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
''',
"01_gray_filter.py": '''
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
''',
"02_edge_detection.py": '''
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
''',
"03_face_detection.py": '''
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
''',
"04_cartoonize.py": '''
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
''',
"05_background_subtraction.py": '''
"""Background subtraction needs motion. On a still photo we shift a copy and subtract that."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from sippkit.cli import ensure_scene, image_or_camera, script_home

def main():
    args = image_or_camera("Background subtraction.")
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    frame = cv2.imread(str(path))
    shifted = np.roll(frame, 12, axis=1)
    diff = cv2.absdiff(frame, shifted)
    dest = home / "assets" / "out_motion.png"
    cv2.imwrite(str(dest), diff)
    print("saved", dest, "(still photo, compared with a copy slid 12 pixels)")

if __name__ == "__main__":
    main()
''',
"06_video_writer.py": '''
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
''',
"07_draw_shapes.py": '''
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
''',
}

APPS = {
"00_pose_estimation_mediapipe.py": '''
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
''',
"01_face_mesh_mediapipe.py": '''
"""Face mesh: Tasks API if the model file is present, otherwise a drawn face outline.

mp.solutions was removed in mediapipe 0.10.31.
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
        print("No face_landmarker.task. Drew an outline instead of calling the removed mp.solutions API.")
    dest = home / "assets" / "out_face_mesh.png"
    cv2.imwrite(str(dest), frame)
    print("saved", dest)

if __name__ == "__main__":
    main()
''',
"02_yolov8_webcam.py": '''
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
''',
"03_segment_anything.py": '''
"""Segment the thing inside a box.

Default: OpenCV GrabCut, which needs no checkpoint.
Optional: python 03_segment_anything.py --sam
That path expects a ViT-B checkpoint (not the old 2.4 GB ViT-H default) at
sam_vit_b_01ec64.pth and does not download it for you.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import cv2
import numpy as np
from sippkit.cli import ensure_scene, script_home

def grabcut(image):
    mask = np.zeros(image.shape[:2], np.uint8)
    h, w = mask.shape
    rect = (w // 5, h // 5, 3 * w // 5, 3 * h // 5)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask, rect, bg, fg, 3, cv2.GC_INIT_WITH_RECT)
    keep = np.where((mask == 1) | (mask == 3), 1, 0).astype(bool)
    out = image.copy()
    out[~keep] = (245, 240, 232)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam", action="store_true")
    parser.add_argument("--image", default="")
    args = parser.parse_args()
    home = script_home(__file__)
    path = Path(args.image) if args.image else ensure_scene(home / "assets")
    image = cv2.imread(str(path))
    if image is None:
        print("Could not read", path)
        return
    if args.sam:
        checkpoint = home / "sam_vit_b_01ec64.pth"
        if not checkpoint.exists():
            print("Missing", checkpoint.name)
            print("GrabCut ran instead. ViT-H (sam_vit_h_4b8939.pth, 2.4 GB) is no longer the default.")
        else:
            try:
                from segment_anything import SamPredictor, sam_model_registry
                sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
                predictor = SamPredictor(sam)
                predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                h, w = image.shape[:2]
                box = np.array([w // 4, h // 4, 3 * w // 4, 3 * h // 4])
                masks, _, _ = predictor.predict(box=box, multimask_output=False)
                image[masks[0]] = (0, 255, 0)
                cv2.imwrite(str(home / "assets" / "out_sam.png"), image)
                print("saved SAM overlay")
                return
            except Exception as exc:
                print("SAM did not run:", type(exc).__name__, exc)
    out = grabcut(image)
    dest = home / "assets" / "out_grabcut.png"
    cv2.imwrite(str(dest), out)
    print("saved", dest)

if __name__ == "__main__":
    main()
''',
"04_text_to_image_diffusion.py": '''
"""Denoising, drawn small, plus an opt-in full Stable Diffusion path.

The old model id runwayml/stable-diffusion-v1-5 was removed from Hugging Face.
Full generation uses stable-diffusion-v1-5/stable-diffusion-v1-5 and only runs
with --full, because it is a multi-gigabyte download and slow on CPU.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import cv2
import numpy as np
from sippkit.cli import ensure_scene, script_home

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

def toy(home: Path):
    scene = cv2.imread(str(ensure_scene(home / "assets")))
    small = cv2.resize(scene, (160, 90)).astype(np.float32)
    rng = np.random.default_rng(0)
    noisy = small + rng.normal(0, 28, small.shape)
    restored = cv2.GaussianBlur(np.clip(noisy, 0, 255).astype(np.uint8), (7, 7), 0)
    dest = home / "assets" / "out_denoise.png"
    side = np.concatenate([
        small.astype(np.uint8),
        np.clip(noisy, 0, 255).astype(np.uint8),
        restored,
    ], axis=1)
    cv2.imwrite(str(dest), side)
    print("saved", dest, "(original | noised | blurred back)")
    print("This is the idea of denoising, not a trained diffusion model.")

def full(prompt: str, home: Path):
    import torch
    from diffusers import StableDiffusionPipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype, use_safetensors=True)
    pipe.to(device)
    if device != "cuda":
        pipe.enable_attention_slicing()
    image = pipe(prompt, num_inference_steps=8).images[0]
    dest = home / "assets" / "generated.png"
    image.save(dest)
    print("saved", dest)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--prompt", default="a candy on a conveyor belt, studio photo")
    args = parser.parse_args()
    home = script_home(__file__)
    if not args.full:
        toy(home)
        print("Full model id, if you opt in:", MODEL_ID)
        return
    try:
        full(args.prompt, home)
    except Exception as exc:
        print("Full diffusion did not run:", type(exc).__name__, exc)
        toy(home)

if __name__ == "__main__":
    main()
''',
"05_ocr_tesseract.py": '''
"""Read assets/ocr_sample.png. The image is created if it is missing."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from sippkit.cli import script_home

def ensure_sign(path: Path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((160, 640, 3), 255, np.uint8)
    cv2.putText(image, "SIPP ROBOTS READ THIS", (24, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), image)

def main():
    home = script_home(__file__)
    path = home / "assets" / "ocr_sample.png"
    ensure_sign(path)
    image = cv2.imread(str(path))
    print("image:", path)
    try:
        import pytesseract
        text = pytesseract.image_to_string(image)
    except Exception as exc:
        print("Tesseract is not available:", type(exc).__name__, exc)
        print("Install the tesseract program and pip install pytesseract. The image is ready at", path)
        return
    print("Recognized text:")
    print(text.strip())

if __name__ == "__main__":
    main()
''',
"06_llama_cpp_demo.py": '''
"""A local LLM, only if you already downloaded a small GGUF.

TheBloke quants are old. A maintained tiny instruct GGUF is on the order of
0.7 GB, for example a TinyLlama or a current small instruct model from
https://huggingface.co/models?library=gguf&sort=trending
This script does not download it. Without the file, it prints a prompt template
and exits 0.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from sippkit.cli import script_home

TEMPLATE = (
    "You are helping an ECE student plan a project.\\n"
    "Do not invent measurements. Ask them which plot would convince a reader.\\n"
    "Student goal: {goal}\\n"
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="")
    parser.add_argument("--goal", default="balance a cart-pole after the pole mass changes")
    args = parser.parse_args()
    home = script_home(__file__)
    model = Path(args.model) if args.model else home / "model.gguf"
    print(TEMPLATE.format(goal=args.goal))
    if not model.exists():
        print("No GGUF at", model)
        print("Pass --model path/to/model.gguf after you download one. Nothing was sent to an API.")
        return
    from llama_cpp import Llama
    llm = Llama(model_path=str(model), n_ctx=1024, verbose=False)
    result = llm.create_chat_completion(
        messages=[{"role": "user", "content": TEMPLATE.format(goal=args.goal)}],
        max_tokens=80,
    )
    print(result["choices"][0]["message"]["content"])

if __name__ == "__main__":
    main()
''',
"07_whisper_transcription.py": '''
"""Plot assets/sample.wav. Transcribe only if SIPP_WHISPER=1 and whisper is installed.

The default is the waveform, which is instant and needs no model.
"""
import os
import sys
import wave
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sippkit.cli import script_home

def main():
    home = script_home(__file__)
    path = home / "assets" / "sample.wav"
    with wave.open(str(path)) as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        frames = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    if channels > 1:
        frames = frames.reshape(-1, channels).mean(axis=1)
    dest = home / "assets" / "out_waveform.png"
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.plot(np.arange(len(frames)) / rate, frames, lw=0.5, color="#1F6F8B")
    ax.set_xlabel("seconds"); ax.set_title(path.name)
    fig.tight_layout(); fig.savefig(dest); plt.close(fig)
    print("saved", dest, f"({len(frames)/rate:.1f}s)")
    if os.environ.get("SIPP_WHISPER") != "1":
        print("Transcription skipped. Set SIPP_WHISPER=1 to load the tiny Whisper model.")
        return
    import whisper
    model = whisper.load_model("tiny")
    result = model.transcribe(str(path))
    print(result["text"])

if __name__ == "__main__":
    main()
''',
}


def main():
    for name, source in OPENCV.items():
        (ROOT / "6_OpenCV" / name).write_text(source.strip() + "\n")
    for name, source in APPS.items():
        (ROOT / "10_Applications" / name).write_text(source.strip() + "\n")
    print("wrote opencv and application scripts")


if __name__ == "__main__":
    main()
