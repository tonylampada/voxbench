"""Render one board stream and measure time to first sample, RTF and GPU use."""
import argparse
import json
import subprocess
import threading
import time
import urllib.request
import wave
from pathlib import Path

VOICE = "xtts-v2-nova-hogarth-pt"
URL = "http://localhost:8883/v1/audio/speech"


def gpu_mib(pid):
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True)
    return next(int(mib) for process, mib in (row.split(",") for row in rows.splitlines())
                if process.strip() == pid)


def render(output, voice, legacy, extended, text=None, cfg=3):
    params = {"seed": 42, "cfg_value": cfg, "inference_timesteps": 14}
    if legacy:
        params["continuity"] = False
    text = text or Path(__file__).with_name("english.txt").read_text()
    if extended:
        text += "\n" + Path(__file__).with_name("epilogue.txt").read_text()
    body = dict(input=text, voice=voice, stream=True, params=params)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    pid = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Pid}}", "tts-voxcpm2"],
                                  text=True).strip()
    memory = [gpu_mib(pid)]
    finished = threading.Event()

    def sample():
        while not finished.wait(0.25):
            memory.append(gpu_mib(pid))

    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=900) as response, wave.open(output, "wb") as wav:
            wav.setparams((1, 2, int(response.headers["x-sample-rate"]), 0, "NONE", ""))
            first = response.read(2)
            ttfa = time.perf_counter() - start
            wav.writeframesraw(first)
            while data := response.read(65536):
                wav.writeframesraw(data)
            elapsed = time.perf_counter() - start
            duration = wav.getnframes() / wav.getframerate()
    finally:
        finished.set()
        monitor.join()
    memory.append(gpu_mib(pid))
    row = dict(output=output, seconds=duration, ttfa_ms=round(ttfa * 1000),
               rtf=round(elapsed / duration, 3), peak_mib=max(memory), idle_mib=memory[-1])
    print(json.dumps(row))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--voice", default=VOICE)
    parser.add_argument("--cfg", type=float, default=3, help="guidance scale for the diffusion head")
    parser.add_argument("--legacy", action="store_true", help="clip only, as in the old deployment")
    parser.add_argument("--extended", action="store_true", help="include the epilogue for fast speakers")
    args = parser.parse_args()
    render(args.output, args.voice, args.legacy, args.extended, cfg=args.cfg)
