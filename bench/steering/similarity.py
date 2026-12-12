"""CPU only. Run inside voxcpm2-lab with private WAVs mounted at /clips."""
import json
from pathlib import Path

from resemblyzer import VoiceEncoder, preprocess_wav

encoder = VoiceEncoder(device="cpu", verbose=False)
refs = {}
for meta in sorted(Path(".lab/takes").glob("*.json")):
    voice = json.loads(meta.read_text())["voice"]
    if voice not in refs:
        refs[voice] = encoder.embed_utterance(preprocess_wav(Path(f"/clips/board-{voice}.wav")))
    vector = encoder.embed_utterance(preprocess_wav(meta.with_suffix(".wav")))
    print(meta.stem, round(float(vector @ refs[voice]), 4), flush=True)
