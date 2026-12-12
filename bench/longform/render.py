"""Render matched takes on isolated lab ports, preserving exact decode boundaries."""
import argparse
import json
import re
import subprocess
import threading
import time
import urllib.request
import wave
from pathlib import Path

VOICES = ["board-matilda-en", "board-george-en", "board-bella-en", "board-rafael-pt"]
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


def pieces(text):
    # MNC-332 VoxCPM2 resets seed and uses the same transcript anchor each time.
    chunk = ""
    for sentence in re.split(r"(?<=[.!?…])\s+", text.strip()):
        while len(sentence) > 200:
            head = sentence[:200]
            cut = max(head.rfind(mark) for mark in (", ", "; ", ": "))
            if cut < 100:
                cut = head.rfind(" ")
            if cut <= 0:
                cut = 199
            if chunk:
                yield chunk
                chunk = ""
            yield head[:cut+1].strip()
            sentence = sentence[cut+1:].strip()
        if chunk and len(chunk) + len(sentence) + 1 > 200:
            yield chunk
            chunk = ""
        chunk = (chunk + " " + sentence).strip()
    if chunk:
        yield chunk


def render(engine, pid, voice, kind, directory, seed=42):
    base = directory / f"{engine}-{voice}-{kind}"
    if base.with_suffix(".json").exists():
        return
    lang = voice[-2:]
    text = TEXT[lang] if kind == "short" else Path(__file__).with_name(lang + ".txt").read_text()
    params = {"seed": seed}
    port, chunks = 8897, [text]
    if engine == "vox":
        port, chunks = 8899, list(pieces(text))
        params.update(cfg_value=2, inference_timesteps=14)
    bounds, memory, waits = [0], [], []
    done = threading.Event()

    def sample():
        while True:
            rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                            "--format=csv,noheader,nounits"], text=True)
            memory.extend(int(row.split(",")[1]) for row in rows.splitlines()
                          if row.split(",")[0].strip() == pid)
            if done.wait(.25):
                break

    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        with wave.open(str(base.with_suffix(".wav")), "wb") as out:
            start = time.monotonic()
            for i, part in enumerate(chunks):
                body = dict(input=part, voice=voice, stream=True, params=params)
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech",
                                             json.dumps(body).encode(), {"Content-Type": "application/json"})
                sent = time.monotonic()
                with urllib.request.urlopen(req, timeout=900) as r:
                    first = r.read(2)
                    waits.append(round((time.monotonic() - sent)*1000))
                    if i == 0:
                        ttfa = time.monotonic() - start
                        out.setparams((1, 2, int(r.headers["x-sample-rate"]), 0, "NONE", ""))
                    if len(first) != 2:
                        raise ValueError("empty audio")
                    out.writeframesraw(first)
                    while block := r.read(65536):
                        out.writeframesraw(block)
                    bounds.append(out.getnframes())
            elapsed = time.monotonic() - start
            seconds = bounds[-1] / out.getframerate()
    finally:
        done.set()
        monitor.join()
    result = dict(seed=seed, bounds=bounds, waits=waits, seconds=seconds, ttfa_ms=round(ttfa*1000),
                  rtf=round(elapsed/seconds, 3), peak_mib=max(memory))
    print(base, result, flush=True)
    base.with_suffix(".json").write_text(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["vox", "zonos"])
    parser.add_argument("pid", help="host PID owning the CUDA context")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kind", choices=["short", "long"])
    parser.add_argument("--voices", nargs="+", choices=VOICES, default=VOICES)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    for kind in ([args.kind] if args.kind else ["short", "long"]):
        for voice in args.voices:
            render(args.engine, args.pid, voice, kind, args.directory, args.seed)
