"""Score lossless takes, then write the listening copies."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import parselmouth

from grid import CACHE, VOICES, PRESETS, TEXT
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "longform"))
from longform.score import match
from transcribelib import post_file


def prosody(path):
    sound = parselmouth.Sound(str(path))
    f = sound.to_pitch(time_step=.01, pitch_floor=65, pitch_ceiling=500).selected_array["frequency"]
    pitch = 12*np.log2(f[f > 0])
    lo, mid, hi = np.percentile(pitch, [10, 50, 90])
    x = sound.values[0]
    return dict(median_hz=round(2**(mid/12)), span_st=round(hi-lo, 2),
                rms_dbfs=round(10*np.log10(np.mean(x*x)), 2))


def score(voice, key, out, similarities):
    stem = f"{voice}-{key}"
    wav = CACHE / (stem+".wav")
    row = json.loads(wav.with_suffix(".json").read_text())
    transcript = wav.with_suffix(".txt")
    lang = voice[-2:]
    if not transcript.exists():
        transcript.write_text(post_file("http://127.0.0.1:8878", wav, lang))
    row.update(match_pct=round(match(TEXT[lang], transcript.read_text()), 2),
               cosine=similarities[stem], **prosody(wav))
    trim = min(0, -26 - row["rms_dbfs"])
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav),
                    "-af", f"volume={trim:.2f}dB", "-b:a", "128k", str(out/(stem+".mp3"))], check=True)
    print(stem, row["match_pct"], flush=True)
    return row


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    sims = dict(line.split() for line in Path(".lab/sim").read_text().splitlines())
    rows = [score(v, k, out, sims) for v in VOICES for k in PRESETS]
    with Path(__file__).with_name("results.csv").open("w") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
