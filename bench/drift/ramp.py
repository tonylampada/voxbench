"""Measure per-piece quality on 48 kHz WAVs with seams.py boundary files."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly, welch

from seams import hum, read

RATE = 48000
WINDOW = 3 * RATE
MODEL_SAMPLES = 144160  # 9.01 s at 16 kHz


def spectrum(samples):
    # Median frame power limits the influence of isolated sibilants.
    freqs, psd = welch(samples, RATE, nperseg=1920, average="median")
    high = psd[(freqs >= 10000) & (freqs < 20000)]
    power = high.sum() * (freqs[1] - freqs[0])
    band = np.maximum(psd[(freqs >= 100) & (freqs < 20000)], 1e-20)
    flatness = np.exp(np.log(band).mean()) / band.mean()
    return 10 * np.log10(max(power, 1e-16)), 10 * np.log10(flatness)


def dnsmos(session, samples):
    # Non-personalized DNSMOS P.835 OVRL, following Microsoft's dnsmos_local.py.
    # Repeat short excerpts to fill the model input without crossing a seam.
    clip = resample_poly(samples, 1, 3).astype(np.float32)
    inputs = np.resize(clip, (1, MODEL_SAMPLES))
    raw = session.run(None, {"input_1": inputs})[0][0, 2]
    return np.polyval([-0.06766283, 1.11546468, 0.04602535], raw)


def measure(session, meta, whole=False):
    audio = read(meta.with_suffix(".wav"))
    bounds = json.loads(meta.read_text())["bounds"]
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != len(audio) or any(np.diff(bounds) <= 0):
        raise ValueError(f"Invalid piece boundaries in {meta}")
    width = MODEL_SAMPLES * 3 if whole else WINDOW
    if whole:
        if len(audio) < width:
            raise ValueError(f"{meta} is shorter than 9.01 s")
        bounds = [0, len(audio)]
    for i, (a, b) in enumerate(zip(bounds, bounds[1:]), 1):
        piece = audio[a:b]
        last = max(0, len(piece) - width)
        for start in [*range(0, last, RATE), last]:
            window = piece[start:start + width]
            hf, flat = spectrum(window)
            yield dict(take=meta.stem, piece=i, seconds=len(piece) / RATE,
                       offset=start / RATE, hf_dbfs=round(hf, 2), flat_db=round(flat, 2),
                       mos=round(float(dnsmos(session, window)), 3),
                       bass_dbfs=round(float(hum(window)), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("metadata", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--whole", action="store_true",
                        help="slide full 9.01 s windows over the entire take, including seams")
    args = parser.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
    with args.out.open("w", newline="") as f:
        writer = None
        for path in args.metadata:
            for row in measure(session, path, args.whole):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
