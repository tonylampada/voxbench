"""Measure speaker cosine in wall-clock windows, including the partial tail."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from resemblyzer import VoiceEncoder, preprocess_wav

from render import VOICE

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("wavs", type=Path, nargs="+")
parser.add_argument("--voice", default=VOICE)
parser.add_argument("--target", type=Path, help="independent voice for the opening comparison only")
args = parser.parse_args()
encoder = VoiceEncoder(device="cpu", verbose=False)
voices = Path(__file__).resolve().parents[2] / "voices"
reference = voices / "library" / (args.voice + ".wav")
if not reference.exists():
    reference = voices / "private" / reference.name
speaker = encoder.embed_utterance(preprocess_wav(reference))


def measure(path):
    samples, rate = sf.read(path, dtype="float32")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    vectors = []
    for start in range(0, len(samples), 20 * rate):
        # Trim silence only after slicing, so times match the player's clock.
        speech = preprocess_wav(samples[start:start + 20 * rate], source_sr=rate)
        vectors.append(encoder.embed_utterance(speech) if speech.size else np.full_like(speaker, np.nan))
    return len(samples) / rate, np.stack(vectors)


def table(title, takes, first=0):
    print(f"\n### {title}\n")
    print("| Seconds |", " | ".join(takes), "|")
    print("|---|" + "---:|" * len(takes))
    for i in range(max(len(s) for _, s in takes.values())):
        print(f"| {20*i}–{20*i+20} |", " | ".join(
            f"{s[i]:.3f}" if i < len(s) else "—" for _, s in takes.values()), "|")
    print("| Duration |", " | ".join(f"{d:.1f}s" for d, _ in takes.values()), "|")
    changes = []
    for duration, scores in takes.values():
        full = scores[:int(duration // 20)]
        # Exclude the trivial self-match in the opening comparison.
        changes.append(f"{full[-3:].mean() - full[first:first+3].mean():+.3f}")
    print("| Change |", " | ".join(changes), "|")


takes = {p.stem: measure(p) for p in args.wavs}
table(f"Against {args.voice}", {n: (d, v @ speaker) for n, (d, v) in takes.items()})
if args.target:
    takes[args.target.stem] = measure(args.target)
table("Against own opening", {n: (d, v @ v[0]) for n, (d, v) in takes.items()}, first=1)
