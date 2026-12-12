"""Pick board voices by ear: each ElevenLabs voice beside our VoxCPM2 clone of it.

SRC is a directory with voices.json, ref-<slug>.mp3 and sample-<slug>.mp3.

    python3 bench/compare/build.py pack SRC... [--voices voices/private]
    engines/tts down voxcpm2 && engines/tts up voxcpm2   # the manifest is read at startup
    python3 bench/compare/build.py page SRC... --out DIR [--url http://board:4780/api/tts]

`pack` turns every ref into a 48 kHz WAV plus a manifest entry and has Whisper
read it back. `page` streams the comparison text for every voice, scores it
against the ElevenLabs sample and writes DIR/index.html with the MP3s beside it.
Renders already in DIR/rows.json are kept, so a rerun only does what is new.
None of the audio belongs in Git.
"""
import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "bench" / "drift")]

TEXT = {
    "en": "Every morning at six, the baker on our street rolls up the metal shutter and props the "
          "door open with a sack of flour. By half past, there is a line. Nobody talks much. People "
          "hold their coffee, check the sky, and wait for the smell of the first loaves to reach the "
          "sidewalk. I asked him once why he never opens earlier. He laughed and said the bread "
          "decides when it is ready, not him. Then he handed me a roll that was still too hot to "
          "hold, and told me to come back tomorrow.",
    "pt": "Todo dia às seis, o padeiro da minha rua levanta a porta de ferro e segura a entrada "
          "aberta com um saco de farinha. Às seis e meia já tem fila. Ninguém fala muito. As pessoas "
          "seguram o café, olham o céu e esperam o cheiro dos primeiros pães chegar na calçada. Uma "
          "vez perguntei por que ele nunca abre mais cedo. Ele riu e disse que quem decide a hora é "
          "o pão, não ele. Depois me deu um pãozinho ainda quente demais para segurar e mandou eu "
          "voltar no dia seguinte.",
}
# The board's current voices. They have no ElevenLabs original to sit beside.
LIBRARY = ["xtts-v2-nova-hogarth-pt", "xtts-v2-maja-ruoho-en", "xtts-v2-luis-moray-en",
           "xtts-v2-daisy-studious-pt", "xtts-v2-royston-min-en"]


def words(text):
    return re.findall(r"\w+", text.lower().replace("'", "").replace("’", ""))


def sources(dirs):
    for d in dirs:
        for v in json.loads((d / "voices.json").read_text()):
            lang = v.get("lang", "en")[:2].lower()
            slug = v["slug"].removesuffix("-" + lang)
            about = v.get("description", "")
            name, _, tagline = v["name"].partition(" - ")
            yield dict(
                id=f"board-{slug}-{lang}", lang=lang, name=slug.title() if v.get("designed") else name,
                tagline=about if v.get("designed") else tagline, accent=v.get("accent", ""),
                gender=v.get("gender") or ("female" if "woman" in about else
                                           "male" if re.search(r"\bman\b", about) else "neutral"),
                group="Designed for the board" if v.get("designed") else "ElevenLabs premade",
                ref=d / v["ref"], sample=d / v["sample"], ref_text=v["ref_text"])


def merge(manifest, entries):
    """Listed clips keep their entry and their place, so existing ids keep working."""
    have = {e["file"] for e in manifest}
    return manifest + [e for e in entries if e["file"] not in have]


def ffmpeg(src, dst, *opts):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", *opts, str(dst)],
                   check=True)


def pack(args):
    from transcribelib import post_file
    args.voices.mkdir(parents=True, exist_ok=True)
    path = args.voices / "manifest.json"
    entries, wrong = [], 0
    for v in sources(args.src):
        wav = args.voices / f"{v['id']}.wav"
        if not wav.exists():
            ffmpeg(v["ref"], wav, "-ar", "48000")
        heard = post_file(args.whisper, wav, v["lang"])
        match = words(heard) == words(v["ref_text"])
        wrong += not match
        print(v["id"], "ok" if match else f"MISMATCH, Whisper heard: {heard}", flush=True)
        with wave.open(str(wav)) as w:
            seconds = round(w.getnframes() / w.getframerate(), 2)
        entries.append(dict(file=wav.name, voice=v["name"], engine="private", lang=v["lang"],
                            gender=v["gender"], seconds=seconds, text=v["ref_text"]))
    manifest = merge(json.loads(path.read_text()) if path.exists() else [], entries)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(manifest)} voices in {path}, {wrong} transcript mismatches")
    return wrong


def sim(args):
    """Runs in voxcpm2-lab:gpu (see page). Cosine of what he hears on each side."""
    import soundfile as sf
    from resemblyzer import VoiceEncoder, preprocess_wav
    encoder = VoiceEncoder(device="cpu", verbose=False)

    def embed(path):
        samples, rate = sf.read(path, dtype="float32")
        return encoder.embed_utterance(preprocess_wav(samples, source_sr=rate))

    print(json.dumps({p.stem[4:]: round(float(embed(p) @ embed(p.with_name("eleven-" + p.name[4:]))), 3)
                      for p in sorted(args.out.glob("vox-*.mp3"))
                      if p.with_name("eleven-" + p.name[4:]).exists()}))


def page(args):
    import render
    render.URL = args.url.rstrip("/") + "/v1/audio/speech"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    store = out / "rows.json"
    rows = json.loads(store.read_text()) if store.exists() else {}
    library = {Path(e["file"]).stem: e
               for e in json.loads((ROOT / "voices/library/manifest.json").read_text()) if e.get("file")}
    voices = list(sources(args.src)) + [
        dict(id=i, lang=library[i]["lang"], name=library[i]["voice"], tagline="", accent="",
             gender=library[i].get("gender", ""), group="On the board today (xtts-v2 clips)")
        for i in LIBRARY]
    for v in voices:
        if v.get("sample") and not (out / f"eleven-{v['id']}.mp3").exists():
            ffmpeg(v["sample"], out / f"eleven-{v['id']}.mp3", "-b:a", "96k")
        if v["id"] in rows and (out / f"vox-{v['id']}.mp3").exists():
            continue
        with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
            row = render.render(wav.name, v["id"], False, False, text=TEXT[v["lang"]])
            ffmpeg(wav.name, out / f"vox-{v['id']}.mp3", "-b:a", "96k")
        rows[v["id"]] = {k: row[k] for k in ("seconds", "ttfa_ms", "rtf", "peak_mib", "idle_mib")}
        store.write_text(json.dumps(rows, indent=1))
        print(v["id"], rows[v["id"]], flush=True)
    scores = json.loads(subprocess.check_output(
        ["docker", "run", "--rm", "-e", "OMP_NUM_THREADS=2", "-v", f"{out.resolve()}:/w:ro",
         "-v", f"{Path(__file__).resolve()}:/repo/bench/compare/build.py:ro", "voxcpm2-lab:gpu",
         "python", "/repo/bench/compare/build.py", "sim", "--out", "/w"], text=True).splitlines()[-1])
    for i, score in scores.items():
        rows[i]["similarity"] = score
    store.write_text(json.dumps(rows, indent=1))
    (out / "index.html").write_text(document(voices, rows))
    print(f"wrote {out / 'index.html'}: {len(voices)} voices")


def document(voices, rows):
    e, parts, group = html.escape, [], None
    for v in voices:
        if v["group"] != group:
            group = v["group"]
            parts.append(f"<h2>{e(group)}</h2>")
        r, i = rows[v["id"]], e(v["id"])
        who = " · ".join(e(x) for x in (v["gender"], v["accent"], v["lang"].upper()) if x)
        similarity = f"similarity <b>{r['similarity']:.2f}</b> · " if "similarity" in r else ""
        eleven = (f'<div><span>ElevenLabs original</span><audio controls preload="none" '
                  f'src="eleven-{i}.mp3"></audio></div>' if "sample" in v else "")
        parts.append(
            f'<section><label><input type="checkbox" value="{i}"><b>{e(v["name"])}</b>'
            f'<small>{who}</small></label>'
            + (f'<p>{e(v["tagline"])}</p>' if v["tagline"] else "") + eleven +
            f'<div><span>VoxCPM2 on the board</span><audio controls preload="none" '
            f'src="vox-{i}.mp3"></audio></div>'
            f'<code>{similarity}first audio {r["ttfa_ms"]} ms · RTF {r["rtf"]:.2f} · '
            f'peak {r["peak_mib"] / 1024:.1f} GB</code><code>{i}</code></section>')
    return PAGE.replace("<!--voices-->", "\n".join(parts))


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pick your voices</title>
<style>
:root{--bg:#fff;--fg:#1b1f24;--mut:#667;--card:#f4f5f7;--acc:#2f6fdf}
@media (prefers-color-scheme:dark){:root{--bg:#0f1318;--fg:#e6e8eb;--mut:#8a94a3;--card:#1a2029;--acc:#6aa0ff}}
body{margin:0 auto;padding:16px 16px 120px;background:var(--bg);color:var(--fg);max-width:720px;
  font:16px/1.45 system-ui,-apple-system,sans-serif}
h1{font-size:22px;margin:4px 0}h2{font-size:15px;margin:24px 0 0;color:var(--mut)}p{color:var(--mut);margin:6px 0}
section{background:var(--card);border-radius:12px;padding:12px 14px;margin:12px 0;border:2px solid transparent}
section:has(:checked){border-color:var(--acc)}
label{display:flex;align-items:center;gap:10px;font-size:18px;min-height:44px}
label small{color:var(--mut);font-size:13px;margin-left:auto;text-align:right}
input[type=checkbox]{width:26px;height:26px;flex:none;accent-color:var(--acc)}
section span{display:block;font-size:13px;color:var(--mut);margin-top:8px}audio{width:100%;margin-top:4px}
code{display:block;color:var(--mut);font-size:12px;margin-top:8px}code b{color:var(--fg)}
footer{position:fixed;left:0;right:0;bottom:0;background:var(--bg);border-top:1px solid var(--card);
  padding:10px 16px calc(10px + env(safe-area-inset-bottom))}
footer div{display:flex;gap:10px;align-items:center;max-width:720px;margin:auto}
footer output{flex:1;font-weight:600}
button{font:inherit;padding:10px 16px;border:0;border-radius:10px;background:var(--acc);color:#fff}
textarea{display:block;width:100%;max-width:720px;margin:8px auto 0;box-sizing:border-box;font:12px ui-monospace,monospace;
  color:var(--mut);background:var(--card);border:0;border-radius:8px;padding:6px;resize:none}
</style></head><body>
<h1>Pick your voices</h1>
<p>Same 30-second story on both sides: the ElevenLabs original, then our VoxCPM2 clone of it as the
board speaks it (guidance 3, 14 steps, seed 42). Tick about ten, then copy the list.</p>
<p>Similarity is the speaker-embedding cosine between the two recordings, 1.00 being the same person.
It says nothing about whether the voice is pleasant; your ears decide that.</p>
<!--voices-->
<footer><div><output id="count"></output><button id="copy">Copy list</button></div>
<textarea id="list" rows="2" readonly aria-label="Picked voice ids"></textarea></footer>
<script>
const KEY = 'mnc-332-picks', boxes = [...document.querySelectorAll('input[type=checkbox]')];
const list = document.getElementById('list'), copy = document.getElementById('copy');
let saved = [];
try { saved = JSON.parse(localStorage.getItem(KEY)) || []; } catch {}
function sync() {
  const picks = boxes.filter(b => b.checked).map(b => b.value);
  try { localStorage.setItem(KEY, JSON.stringify(picks)); } catch {}
  list.value = picks.join(',');
  document.getElementById('count').textContent = picks.length + ' picked';
}
boxes.forEach(b => { b.checked = saved.includes(b.value); b.onchange = sync; });
sync();
copy.onclick = async () => {
  try { await navigator.clipboard.writeText(list.value); }
  catch { list.select(); document.execCommand('copy'); }
  copy.textContent = 'Copied';
  setTimeout(() => copy.textContent = 'Copy list', 1500);
};
// One player at a time: starting a clip stops the one before it.
document.addEventListener('play', e =>
  document.querySelectorAll('audio').forEach(a => a === e.target || a.pause()), true);
</script></body></html>
"""

if __name__ == "__main__":
    # The one check: a second pack must not move or replace a listed voice.
    old = [{"file": "board-bella-en.wav", "text": "kept"}]
    assert merge(old, [{"file": "board-bella-en.wav"}, {"file": "board-adam-en.wav"}]) == \
        old + [{"file": "board-adam-en.wav"}]
    assert words("It’s six, o pão!") == ["its", "six", "o", "pão"]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("step", choices=["pack", "page", "sim"])
    parser.add_argument("src", type=Path, nargs="*")
    parser.add_argument("--voices", type=Path, default=ROOT / "voices" / "private")
    parser.add_argument("--whisper", default="http://127.0.0.1:8878")
    parser.add_argument("--url", default="http://localhost:8883", help="engine, or the board's /api/tts")
    parser.add_argument("--out", type=Path, default=Path("compare"))
    args = parser.parse_args()
    sys.exit({"pack": pack, "page": page, "sim": sim}[args.step](args))
