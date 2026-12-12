# Steering listening grid

See [findings](findings.md), [control map](controls.md) and [raw results](results.csv).
Run from the repository root with port 8897 free, the ZONOS GPU image built as
[documented](../../engines/zonos3-mini/README.md), voxcpm2-lab:gpu with Resemblyzer,
Whisper on 8878, live VoxCPM2 on 8883 and ffmpeg. Set CLIPS to the absolute
private WAV directory and OUT to a private artifact directory outside Git.
The native lab exposes local speaker previews. Stop it after rendering.

```sh
uv venv .venv  # only if absent
uv pip install numpy scipy soundfile onnxruntime praat-parselmouth
bash bench/steering/start.sh "$CLIPS"
# Wait for startup and inspect this build
curl -fsS http://127.0.0.1:8897/v2/controls > .lab/controls
curl -fsS http://127.0.0.1:8897/v2/capabilities > .lab/capabilities
.venv/bin/python bench/steering/grid.py
docker stop steering337
bash bench/steering/score.sh "$CLIPS" "$OUT"
.venv/bin/python bench/steering/page.py "$OUT"
.venv/bin/python bench/steering/tables.py > .lab/tables
{ cat bench/steering/findings.md; echo; cat .lab/tables; echo; cat bench/steering/controls.md; } > "$OUT/notes.md"
```

Completed WAVs and transcripts resume from ignored .lab/takes. Move that directory
aside before changing the text, settings or clips. The original run added Top p,
Guided and Anchor in a second pass after all seven live requests. Update the
written findings before publishing a new experiment.
