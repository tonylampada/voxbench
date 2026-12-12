"""Build a static mobile player beside the MP3s."""
import csv
import sys
from pathlib import Path

from grid import PRESETS, VOICES, TEXT

OUT = Path(sys.argv[1])
rows = {(r["voice"], r["preset"]): r for r in csv.DictReader(
    Path(__file__).with_name("results.csv").open())}
html = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Behind the bakery counter · ZONOS3</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;max-width:640px;padding:0 16px 60px;background:#fbf7ef;color:#262324;
font:16px/1.45 system-ui,sans-serif}
header{padding:36px 4px 8px}h1,h2{font: bold 36px/1.05 Georgia,serif;margin:12px 0}
small,summary{color:#80512e;font-weight:600}summary{cursor:pointer;padding:10px 0}
nav{position:sticky;top:0;background:#fbf7ef;padding:8px 0;z-index:2}
select{color:white;background:#18483e;border:0;border-radius:12px;width:100%;padding:14px;font:inherit}
section{scroll-margin-top:68px;margin:24px 0 50px}
article{background:white;border:1px solid #dfd8ca;border-radius:16px;padding:14px;margin:10px 0}
article.playing{outline:2px solid #b34d15}
.vox{background:#e2efe8}.default{background:#fae9d7}
b{font-size:18px}span{float:right;color:#64594f;font-variant-numeric:tabular-nums}
p{margin:5px 0 12px}audio{width:100%;display:block;height:46px}
</style>
<header><small>ZONOS3-MINI &nbsp; / &nbsp; 07 VOICES</small>
<h1>Behind the bakery counter</h1>
<p>Who sounds like they want to tell you a story?</p>
<p>Start with VoxCPM2 and ZONOS default, then try Lift and Anchor. Compare the turn at “He laughed” or “Ele riu”. Playing a new take pauses the last one. Louder takes have been turned down for comparison.</p></header>
<nav><select aria-label="Jump to voice" onchange="location.hash=this.value;this.selectedIndex=0">
<option disabled selected>Jump to a voice ↓</option>"""


def label(voice):
    name, lang = voice.split("-")
    return name.title() + " · " + ("English" if lang == "en" else "Português BR")


for voice in VOICES:
    html += f'<option value="{voice}">{label(voice)}</option>'
html += '</select></nav>'
for i, voice in enumerate(VOICES, 1):
    lang = voice[-2:]
    html += f'''<section id="{voice}"><small>0{i} / 07</small><h2>{label(voice)}</h2>
    <details><summary>Read the paragraph</summary><p lang="{lang}">{TEXT[lang]}</p></details>'''
    for key in ["vox"] + [k for k in PRESETS if k != "vox"]:
        title, hint, _ = PRESETS[key]
        if key == "default":
            title = "ZONOS default"
        seconds = float(rows[voice, key]["seconds"])
        src = f"{voice}-{key}.mp3"
        assert (OUT/src).stat().st_size > 0
        html += f'''<article class="{key}"><span>{seconds:.1f} s</span><b>{title}</b>
        <p>{hint}</p><audio controls preload="none" aria-label="{label(voice)} {title}"
        src="{src}"></audio></article>'''
    html += '</section>'
html += """<script>
let last
for(const a of document.querySelectorAll('audio')){
  a.onplay=()=>{
    if(last && last!==a) last.pause()
    last=a
    a.parentElement.classList.add('playing')
  }
  a.onpause=()=>a.parentElement.classList.remove('playing')
}
</script></html>"""
(OUT/"index.html").write_text(html)
