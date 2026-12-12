"""Score completed renders. Inputs are private and stay outside Git."""
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import iirdesign, resample_poly, sosfilt, welch

from render import TEXT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transcribelib import post_file


def words(text):
    return re.findall(r"\w+", text.lower().replace("'", "").replace("’", ""))


def match(expected, heard):
    a, b = words(expected), words(heard)
    row = list(range(len(b)+1))
    for i, word in enumerate(a, 1):
        prev, row = row, [i]
        for j, other in enumerate(b, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(word != other)))
    return 100*(1-row[-1]/len(a))


def spectrum(samples, rate):
    freq, power = welch(samples, rate, nperseg=rate//25, average="median")
    hf = power[(freq >= 10000) & (freq < 20000)].sum() * (freq[1]-freq[0])
    band = power[(freq >= 100) & (freq < 20000)] + 1e-20
    return [round(10*math.log10(hf+1e-20), 2), round(10*math.log10(np.exp(np.log(band).mean())/band.mean()), 2)]


def score(path, output, model):
    row = json.loads(path.read_text())
    engine, rest = path.stem.split("-", 1)
    voice, kind = rest.rsplit("-", 1)
    lang = voice[-2:]
    expected = TEXT[lang] if kind == "short" else Path(__file__).with_name(lang+".txt").read_text()
    x, sr = sf.read(path.with_suffix(".wav"))
    assert len(x) == row["bounds"][-1]
    wav = output / (path.stem + ".wav")
    if engine == "vox":
        # 8899 is the pre-filter image. Apply MNC-335 once across the entire utterance.
        sos = iirdesign(wp=85, ws=70, gpass=.15, gstop=110, fs=sr, output="sos")
        x = sosfilt(sos, x)*10**(-4/20)
    sf.write(wav, x, sr)
    row["chunks"] = []
    for a, b in zip(row["bounds"], row["bounds"][1:]):
        width = min(b-a, 3*sr)
        row["chunks"].append([a/sr, b/sr, *spectrum(x[a:a+width], sr), *spectrum(x[b-width:b], sr)])
    audio = resample_poly(x, 16000, sr).astype("float32")
    mos = []
    for i in range(0, len(audio)-144160+1, 48000):
        raw = model.run(None, {"input_1": audio[None, i:i+144160]})[0][0, 2]
        mos.append(round(float(np.polyval([-.06766283, 1.11546468, .04602535], raw)), 3))
    row["mos"] = mos
    transcript = post_file("http://127.0.0.1:8878", wav, lang)
    wav.with_suffix(".txt").write_text(transcript)
    row["match"] = round(match(expected, transcript), 2)
    wav.with_suffix(".json").write_text(json.dumps(row))
    print(path.stem, row["match"], round(np.mean(mos), 2), flush=True)


if __name__ == "__main__":
    source, output, originals, onnx = map(Path, sys.argv[1:])
    output.mkdir(exist_ok=True, parents=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    model = ort.InferenceSession(str(onnx), opts, providers=["CPUExecutionProvider"])
    for path in sorted(source.glob("*.json")):
        if not (output/path.name).exists():
            voice = path.stem.split("-", 1)[1].rsplit("-", 1)[0]
            shutil.copy(originals / ("eleven-" + voice + ".mp3"), output)
            score(path, output, model)
