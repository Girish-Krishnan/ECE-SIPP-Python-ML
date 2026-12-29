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
