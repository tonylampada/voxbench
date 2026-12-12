# VoxCPM2 long-form check

Send the entire English story in one streaming request. Nova Hogarth's Portuguese
clip is the primary board case. The optional language field only validates the clip.
VoxCPM2 infers the spoken language from the story. Maja Ruoho
provides a same-language check. Both use guidance 3, 14 steps and seed 42.

Run from the repository root with the current adapter on localhost port 8883.
The original deployment (server.py from 631f3ec) predates the continuity switch.
On that image, use the normal request for the baseline. On newer images,
`--legacy` selects the same clip-only conditioning. Check for `continuity` in
`GET /v1/params` after deploying. The server is baked into the Docker image,
so restarting a stale image alone leaves the old conditioning in place.

```sh
cd bench/drift
python3 render.py nova-before.wav --legacy
python3 render.py nova-after.wav
python3 render.py maja-before.wav --voice xtts-v2-maja-ruoho-en --legacy
python3 render.py maja-after.wav --voice xtts-v2-maja-ruoho-en
cd ../..

docker build -t voxcpm2-lab:gpu -f engines/voxcpm2/Dockerfile.lab .
docker run --rm -e OMP_NUM_THREADS=2 -v "$PWD:/repo:ro" -w /repo/bench/drift \
  voxcpm2-lab:gpu python score.py nova-before.wav nova-after.wav --target elevenlabs_ref.mp3
docker run --rm -e OMP_NUM_THREADS=2 -v "$PWD:/repo:ro" -w /repo/bench/drift \
  voxcpm2-lab:gpu python score.py --voice xtts-v2-maja-ruoho-en maja-before.wav maja-after.wav
```

Omit `--target elevenlabs_ref.mp3` without the Bella recording from MNC-332.
The lab container runs only the CPU speaker encoder. The WAVs are for
non-commercial evaluation under the reference clips' [terms](../../NOTICE).

## Reading the tables

Resemblyzer produces unit speaker embeddings. Each score is the cosine to
the source clip or to that render's first 20 seconds. Bella has a different
speaker, so compare her only to her own opening. Windows follow playback time,
with silence trimmed within each window. The last row of audio stops at the
reported duration. A short tail can be noisy.

Change is the mean of the last three complete windows minus the mean of the
first three, excluding the opening self-match in the second table. The drift
tolerance is ±0.030. Inspect individual windows too, since a recovery can hide
a mid-story excursion. Speaker similarity alone cannot establish naturalness,
intelligibility or freedom from metallic artifacts.

For faster readers, add `--extended` to include the 150-word epilogue in
the same HTTP request. Its first sentence starts a new chunk at the 400-character
limit. The Bella recording covers only the original 619 words.

To evaluate a local voice, install its WAV and manifest as described in
[local voices](../../engines/voxcpm2/README.md#local-voices). Pass the same
`--voice` to both scripts. The score container needs read access to the local
prompt. None of the audio belongs in Git.

With the Whisper service on localhost port 8878, run
`python3 bench/drift/wer.py bench/drift/nova-*.wav` as an additional whole-story
check. It compares words after ignoring punctuation and case. ASR can introduce
errors of its own, particularly repetitions at the end. Check suspicious scores
against the audio.

## Performance

Run each render on the Docker host with a warm, idle VoxCPM2 server. The script
prints a JSON row. TTFA is wall time from starting the HTTP request to reading
two PCM bytes. RTF is total streaming time divided by audio duration, so smaller
is faster. The host samples `nvidia-smi` by the container's main PID before,
roughly every 250 ms during, and immediately after the request. This excludes
Whisper. Peak is the highest sample and can miss shorter spikes. The last sample
includes memory held by the CUDA allocator. The board limits are 1000 ms to
first audio and 8192 MiB steady state.

## Board shortlist from MNC-332

The following eight voices met the ±0.030 drift tolerance on the extended story.
The first five ship in the library. The last three require the private prompt
pack. The API retains the full catalog.

| Voice ID | Seconds | Reference change | First audio (ms) | RTF | Peak MiB | End MiB |
|---|---:|---:|---:|---:|---:|---:|
| `xtts-v2-nova-hogarth-pt` | 216.0 | +0.005 | 106 | 0.414 | 7846 | 7036 |
| `xtts-v2-maja-ruoho-en` | 201.4 | +0.004 | 96 | 0.414 | 7764 | 7144 |
| `xtts-v2-luis-moray-en` | 206.4 | +0.003 | 93 | 0.413 | 7674 | 6954 |
| `xtts-v2-daisy-studious-pt` | 197.4 | -0.006 | 103 | 0.414 | 7664 | 7170 |
| `xtts-v2-royston-min-en` | 199.5 | +0.003 | 93 | 0.413 | 7738 | 6948 |
| `board-bella-en` | 218.4 | -0.014 | 97 | 0.413 | 7742 | 6946 |
| `board-matilda-en` | 220.8 | -0.010 | 97 | 0.413 | 7702 | 6944 |
| `board-brian-en` | 206.4 | -0.003 | 94 | 0.415 | 7714 | 7006 |
