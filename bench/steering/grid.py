"""Run from repo root, with the private GGML lab already warm."""
import json
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from longform.render import TEXT

LAB = "http://127.0.0.1:8897/v2/"
CACHE = Path(".lab/takes")
VOICES = "matilda-en bella-en jessica-en george-en callum-en rafael-pt ana-pt".split()
LIFT = {"expressive.expressive": 3, "delivery.loud": 0.8}
PRESETS = {
    "default": ("Default", "No steering", {}),
    "lift": ("Lift", "More animation and projection", dict(controls=LIFT)),
    "warm": ("Warm", "A smile and a conversational tone", dict(controls={
        "emotions.happy": 2, "delivery.conversational": 2})),
    "brisk": ("Brisk", "Lift with a quicker pulse", dict(controls={**LIFT, "delivery.tempo": .6})),
    "bold": ("Bold", "Strong animation and happiness · poor word match", dict(controls={
        "expressive.expressive": 6, "emotions.happy": 3.5, "mood.arousal": 1.5})),
    "chat": ("Chat", "Conversational alone", dict(controls={"delivery.conversational": 2})),
    "sample": ("Temperature", "Looser sampling at 0.95", dict(temperature=.95)),
    "nucleus": ("Top p", "Wider token choice at 0.9", dict(top_p=.9)),
    "guided": ("Guided", "Lift with stronger control guidance", dict(controls=LIFT, controls_cfg_scale=1.4)),
    "anchor": ("Anchor", "More speaker guidance", dict(speaker_cfg_scale=1.4)),
    "vox": ("VoxCPM2", "Live reference", {}),
}


def render(voice, key, speaker):
    path = CACHE / f"{voice}-{key}.wav"
    meta = path.with_suffix(".json")
    if meta.exists():
        return
    lang = voice[-2:]
    if key == "vox":
        url = "http://127.0.0.1:8883/v1/audio/speech"
        body = dict(input=TEXT[lang], voice="board-"+voice, lang=lang, params={"seed": 42})
    else:
        url = LAB + "generate"
        body = dict(text=TEXT[lang], speaker_mode="embedding", speaker_embedding_id=speaker,
                    language={"en": "en_us", "pt": "pt_br"}[lang], seed=42,
                    stream_decode="prefix", **PRESETS[key][2])
    req = urllib.request.Request(url, json.dumps(dict(body, stream=True)).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        first = r.read(4)
        ms = round(1000*(time.perf_counter()-start))
        data = first + r.read()
        if key == "vox":
            sr = int(r.headers["x-sample-rate"])
        else:
            sr = 44100
            data = (np.clip(np.frombuffer(data, "<f4"), -1, 1)*32767).astype("<i2").tobytes()
    if not data:
        raise ValueError(path)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, sr, 0, "NONE", ""))
        w.writeframes(data)
    row = dict(voice=voice, preset=key, ttfa_ms=ms, seconds=round(len(data)/2/sr, 2))
    meta.write_text(json.dumps(row))
    print(row, flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    speakers = json.load(urllib.request.urlopen(LAB+"speakers"))["speakers"]
    ids = {Path(s["original_name"]).stem: s["id"] for s in speakers}
    for voice in VOICES:
        speaker = ids["board-"+voice]
        urllib.request.urlopen(LAB+f"speakers/{speaker}/embedding").read()
        for key in PRESETS:
            render(voice, key, speaker)
