"""CPU Resemblyzer pass in the voxcpm2-lab image."""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from resemblyzer import VoiceEncoder, preprocess_wav

encoder = VoiceEncoder(device="cpu", verbose=False)


def embed(audio, rate):
    speech = preprocess_wav(audio, source_sr=rate)
    if not speech.size:
        raise ValueError("Empty speaker window")
    return encoder.embed_utterance(speech)


def whole(path):
    x, sr = sf.read(path, dtype="float32")
    return embed(x.mean(axis=1) if x.ndim == 2 else x, sr)


for arg in sys.argv[1:]:
    path = Path(arg)
    voice = path.stem.split("-", 1)[1].rsplit("-", 1)[0]
    clip = whole(Path("voices/private") / (voice + ".wav"))
    original = whole(path.with_name("eleven-" + voice + ".mp3"))
    x, sr = sf.read(path, dtype="float32")
    windows = np.stack([embed(x[i:i+20*sr], sr) for i in range(0, len(x), 20*sr)])
    result = dict(clip=(windows @ clip).tolist(), opening=(windows @ windows[0]).tolist(),
                  eleven=float(embed(x, sr) @ original))
    print(json.dumps([path.stem, result]), flush=True)
