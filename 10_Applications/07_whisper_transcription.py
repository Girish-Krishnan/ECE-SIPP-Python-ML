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
