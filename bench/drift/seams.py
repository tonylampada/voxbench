"""Compare paired 48 kHz board renders with known chunk boundaries.

Run python bench/drift/seams.py DIR. Each VOICE.json records sample offsets
{"bounds": [0, first_chunk_frames, total_frames]} from individually rendered
pieces. Use VOICE.wav and VOICE-after.wav with identical per-piece seeds.
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import welch


def read(path):
    with wave.open(str(path)) as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (48000, 1, 2):
            raise ValueError(f"{path}: expected 48 kHz mono PCM16")
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2") / 32768


def hum(samples):
    # One-Hz bins and low sidelobes keep speech out of the stopband estimate.
    f, power = welch(samples, 48000, window="blackmanharris", nperseg=48000, detrend=False)
    return 10 * np.log10(max(power[(f >= 20) & (f < 70)].sum(), 1e-16))


def report(directory):
    print("| Voice | Chunk (s) | Before start | End | Δ | After start | End | Δ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for meta in sorted(directory.glob("board-*.json")):
        bounds = json.loads(meta.read_text())["bounds"]
        pair = [read(meta.with_suffix(".wav")), read(directory / f"{meta.stem}-after.wav")]
        if bounds[0] != 0 or any(len(x) != bounds[-1] for x in pair):
            raise ValueError(f"{meta}: check alignment before comparing")
        for a, b in zip(bounds, bounds[1:]):
            if b - a < 192000:
                raise ValueError(f"{meta}: overlapping windows")
            row = [meta.stem, f"{a/48000:.2f}–{b/48000:.2f}"]
            for x in pair:
                start, end = hum(x[a:a+96000]), hum(x[b-96000:b])
                row.extend([f"{start:.1f}", f"{end:.1f}", f"{end-start:+.1f}"])
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
