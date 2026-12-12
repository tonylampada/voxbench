#!/bin/bash
set -eu
mkdir -p .lab
if [ ! -f .lab/steer.gguf ]; then
  curl -fLsS https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/2921b8821772b0bd10a04456863d21abf9d2f283/gguf/steer.gguf -o .lab/steer.gguf
fi
echo '6e8e3f86e89a09801ce083b9286f43263ec696acfaff72e25aca537aa9efa90c  .lab/steer.gguf' | sha256sum -c -
docker run --rm -d --name steering337 --gpus all -p 127.0.0.1:8897:1919 \
  -v "$PWD/.lab/steer.gguf:/models/steer.gguf:ro" -v "${1:?private voice directory}:/clips:ro" \
  tts-zonos3-mini:gpu zonos3-server /models/backbone-ptq.gguf --gpu --host 0.0.0.0 \
  --port 1919 --batch 2 --zac-threads 1 --max 1500 --tts-default-voices-dir /clips
