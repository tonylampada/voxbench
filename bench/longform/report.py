"""Build the private listening pack and the public numeric tables."""
import base64
import csv
import json
import re
import subprocess
import sys
from html import escape
from pathlib import Path
from statistics import mean

from render import TEXT, VOICES

source, embeddings, target = map(Path, sys.argv[1:])
target.mkdir(exist_ok=True, parents=True)
speakers = dict(json.loads(line) for line in embeddings.read_text().splitlines())
names = {"vox": "VoxCPM2", "zonos": "ZONOS3-Mini"}
windows, endpoints, quality, latency = [], [], [], []
report = ["# Long-form measurements", "", "Times include any wait on shared lab port 8899 for VoxCPM2. "
          "See the [protocol](README.md) before comparing latency. Clip Δ uses complete windows only."]
page = ["""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>The mail boat · Voice comparison</title>
<style>
body{background:#f5f3ec;color:#142f36;font:17px/1.5 system-ui;margin:0 auto;max-width:42rem;padding:1rem}
header,section{padding:1rem 0}h1,h2{font:2.5rem/1.1 Georgia;margin:.5rem 0}
h3{margin:1.25rem 0 .5rem}small,summary{color:#36616a}
nav{position:sticky;top:0;background:#f5f3ec;display:flex;gap:.3rem;padding:.6rem 0;z-index:1}
a{color:#145d62}nav a{flex:1;text-align:center;background:#164950;color:white;border-radius:2rem;
font-size:.9rem;padding:.65rem 0;text-decoration:none}
section{border-top:1px solid #adc0bb;scroll-margin-top:4rem}
button{background:#e9f1ed;color:#164950;border:0;border-radius:6px;padding:.7rem;font-size:1rem;float:right}
article{background:white;padding:1rem;border-radius:1rem;margin:.7rem 0}
audio{display:block;margin:.4rem 0 .8rem;width:100%}summary{cursor:pointer}
</style><header><small>VOXBENCH &nbsp; / &nbsp; MNC-336</small><h1>The mail boat</h1>
Compare the bakery paragraph with the original, then listen for voice changes and noise
near the end of the story. Tracks use a fixed gain per recording to match loudness. Starting a player pauses the others.</header>"""]
page.append("<nav>" + "".join(f'<a href="#{v}">{v.split("-")[1].title()}</a>' for v in VOICES) + "</nav>")


def player(stem, label):
    name = stem + ".mp3"
    audio = source/name if stem.startswith("eleven-") else source/(stem+".wav")
    # A constant gain preserves within-take dynamics and audible seams.
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-i", audio, "-af", "ebur128",
                            "-f", "null", "-"], capture_output=True, text=True, check=True)
    loudness = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", probe.stderr)[-1])
    gain = -27 - loudness
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", audio,
                    "-af", f"volume={gain}dB", "-b:a", "192k", target/name], check=True)
    jump = ""
    if not stem.endswith("-short") and not stem.startswith("eleven-"):
        jump = '<button type="button">Last 20 s</button>'
    return f'{jump}<b>{label}</b><audio controls preload="none" aria-label="{label}" src="{name}"></audio>'


for voice in VOICES:
    lang = voice[-2:]
    name = voice.split("-")[1].title()
    page.append(f'<section id="{voice}"><small>{"English" if lang == "en" else "Português · Brasil"}</small>'
                f'<h2>{name}</h2>')
    report += ["", f"## {name}", "",
               "| Read | Engine | s | TTFA ms | RTF | MiB | Match % | DNSMOS | Eleven | Clip Δ | HF Δ dB | Flatness Δ dB |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    kinds = ["short", "long"]
    kinds.extend(sorted(k.split("-")[-1] for k in speakers if k.startswith(f"zonos-{voice}-seed")))
    for kind in kinds:
        short = kind == "short"
        text = TEXT[lang] if short else Path(__file__).with_name(lang+".txt").read_text()
        retry = kind.startswith("seed")
        title = "Bakery" if short else "The mail boat"
        if retry:
            title += " · retry"
        page.append(f'<article><h3>{title}</h3>')
        if short:
            page.append(player("eleven-"+voice, "ElevenLabs original"))
        for key, label in names.items():
            if retry and key == "vox":
                continue
            stem = f"{key}-{voice}-{kind}"
            row = json.loads((source/(stem+".json")).read_text())
            spk = speakers[stem]
            duration = row["seconds"]
            if retry:
                page.append(f'<p>New take with seed {row["seed"]}. Whisper word match {row["match"]:.1f}%.</p>')
            elif voice == "board-bella-en" and kind == "long" and key == "zonos":
                page.append("<p>Seed 42 stopped after the first minute. Seed 43 missed the ending. Seed 44 reached the final sentence.</p>")
            page.append(player(stem, f"{label} · {int(duration//60)}∶{int(duration%60):02d}"))
            for i, (ref, first) in enumerate(zip(spk["clip"], spk["opening"])):
                windows.append([stem, i*20, round(min(duration, (i+1)*20), 3), round(ref, 4), round(first, 4)])
            for i, mos in enumerate(row["mos"]):
                quality.append([stem, i*3, mos])
            for i, chunk in enumerate(row["chunks"]):
                endpoints.append([stem, i+1, *chunk])
                latency.append([stem, i+1, row["waits"][i]])
            full = spk["clip"][:int(duration//20)]
            drift = f"{mean(full[-3:])-mean(full[:3]):+.3f}" if len(full) >= 6 else "—"
            use = [c for c in row["chunks"] if c[1]-c[0] >= 6]
            hf = mean(c[4]-c[2] for c in use)
            flat = mean(c[5]-c[3] for c in use)
            report.append(f"| {kind} | {label} | {duration:.1f} | {row['ttfa_ms']} | {row['rtf']:.3f} | "
                          f"{row['peak_mib']} | {row['match']:.2f} | {mean(row['mos']):.2f} | "
                          f"{spk['eleven']:.3f} | {drift} | {hf:+.2f} | {flat:+.2f} |")
        page.append(f'<details><summary>Read along</summary><p lang="{lang}">{escape(text)}</p></details></article>')
    page.append("</section>")
page.append("""<script>document.addEventListener('play',e=>{
for(const a of document.querySelectorAll('audio')) if(a!==e.target)a.pause()
},true)
for(const button of document.querySelectorAll('button')) button.onclick=()=>{
 const a=button.nextElementSibling.nextElementSibling
 const jump=()=>{a.currentTime=Math.max(0,a.duration-20)}
 if(a.readyState)jump()
 else a.addEventListener('loadedmetadata',jump,{once:true})
 a.play()
}
</script></html>""")
html = "\n".join(page)
(target/"index.html").write_text(html)


def inline(match):
    data = base64.b64encode((target/match[1]).read_bytes()).decode()
    return f'src="data:audio/mpeg;base64,{data}"'


# A board attachment may be served without its sibling files.
(target/"listen.html").write_text(re.sub(r'src="([\w-]+\.mp3)"', inline, html))
(target/"measurements.md").write_text("\n".join(report)+"\n")
for name, fields, rows in [
    ("drift", "take start_s end_s clip opening", windows),
    ("endpoints", "take chunk start_s end_s hf_start_dbfs flat_start_db hf_end_dbfs flat_end_db", endpoints),
    ("dnsmos", "take start_s overall", quality),
    ("latency", "take chunk first_pcm_ms", latency),
]:
    with (target/(name+".csv")).open("w") as f:
        csv.writer(f, lineterminator="\n").writerows([fields.split(), *rows])
