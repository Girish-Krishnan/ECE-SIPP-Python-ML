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
