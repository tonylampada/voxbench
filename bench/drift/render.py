"""Render one complete English passage through the board's streaming endpoint."""
import argparse
import json
import urllib.request
import wave
from pathlib import Path

VOICE = "xtts-v2-nova-hogarth-pt"
URL = "http://localhost:8883/v1/audio/speech"


def render(output, voice, legacy, extended):
    params = {"seed": 42, "cfg_value": 3, "inference_timesteps": 14}
    if legacy:
        params["continuity"] = False
    text = Path(__file__).with_name("english.txt").read_text()
    if extended:
        text += "\n" + Path(__file__).with_name("epilogue.txt").read_text()
    body = dict(input=text, voice=voice, stream=True, params=params)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as response, wave.open(output, "wb") as wav:
        wav.setparams((1, 2, int(response.headers["x-sample-rate"]), 0, "NONE", ""))
        while data := response.read(65536):
            wav.writeframesraw(data)
        print(output, wav.getnframes() / wav.getframerate(), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--voice", default=VOICE)
    parser.add_argument("--legacy", action="store_true", help="clip only, as in the old deployment")
    parser.add_argument("--extended", action="store_true", help="include the epilogue for fast speakers")
    args = parser.parse_args()
    render(args.output, args.voice, args.legacy, args.extended)
