# VoxCPM2 chunk-end hum · MNC-335

Listen to Matilda and George near the first cut. Bella is a quieter control.
Rafael reads the Portuguese version. The English takes use the same bakery
paragraph from `bench/compare/build.py`. The phone MP3s lower the originals
by 4 dB to match speech levels. All measurements use the unmodified PCM WAVs.

## Diagnosis

The decoder emits rising sub-bass within a text chunk. Matilda's strongest
low peak moves from about 40 Hz to 44 Hz and George develops a 55 Hz peak.
The next chunk starts clean. The 20–69 Hz measurement excludes DC. The same
reference plus transcript is already passed to every piece. The generated
tail exceeds the reference level in that band (Matilda −50.5 dBFS and
George −55.3 dBFS in the source clips).

A prior lab run with high-passed prompts alone still showed a rise on George
(−69.6 to −39.0 dBFS, 70 Hz prompt cutoff) and Rafael (−64.7 to −36.7,
100 Hz cutoff). The reference influences the rumble. The measurements locate
it in generated audio without isolating a specific model layer or CFG effect.

The fix keeps guidance 3, 14 steps, seed 42 and the existing text boundaries.
A causal elliptic high-pass keeps state across packets and pieces within each
request. Its stopband ends at 70 Hz and its passband starts at 85 Hz with
0.15 dB ripple. Very low fundamentals below 85 Hz can lose weight. A first
test without headroom triggered per-packet normalization on loud peaks and
left Rafael's tail at −64.5 dBFS. Reserving 4 dB lowers output volume uniformly
and avoids these gain changes on the test material.

## First and last two seconds of every chunk

Run `python bench/drift/seams.py DIR` with NumPy and SciPy on the listening
directory. WAVs without a suffix are MNC-332 baseline streams rendered one
piece at a time with the seed reset per piece. The JSON files give the text
and exact sample boundaries. The afters are whole requests through the board
proxy. Durations match sample for sample. Each value sums Welch power from
20 through 69 Hz in dBFS (1 s Blackman-Harris windows, 50% overlap, 1 Hz
bins). Changes are in dB. Read small differences near the 16-bit noise floor
in light of the absolute level.

| Voice | Chunk (s) | Before start | End | Δ | After start | End | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| board-bella-en | 0.00–24.16 | -74.5 | -63.4 | +11.1 | -119.7 | -117.5 | +2.2 |
| board-bella-en | 24.16–29.44 | -65.9 | -64.9 | +1.0 | -121.1 | -120.6 | +0.5 |
| board-george-en | 0.00–24.64 | -49.0 | -26.0 | +23.0 | -119.0 | -116.6 | +2.4 |
| board-george-en | 24.64–30.24 | -63.3 | -41.5 | +21.8 | -119.8 | -118.5 | +1.2 |
| board-matilda-en | 0.00–24.16 | -53.4 | -22.2 | +31.2 | -120.0 | -116.7 | +3.3 |
| board-matilda-en | 24.16–29.60 | -62.9 | -37.6 | +25.3 | -121.5 | -118.2 | +3.3 |
| board-rafael-pt | 0.00–20.16 | -29.1 | -19.9 | +9.2 | -116.4 | -115.7 | +0.8 |
| board-rafael-pt | 20.16–25.76 | -29.8 | -33.6 | -3.8 | -118.5 | -115.1 | +3.4 |

All eight final tails measured at or below −115.1 dBFS. A sliding check
(2 s every 0.5 s) across all four takes peaked at −113.3 dBFS. Even the
loudest residual is below one PCM16 quantization step in this band.

## Deployment

The container built from 703e4b6 uses the persistent read-only voice mount.
Both catalogs returned the exact 15 picks and all 15 proxy requests returned
non-silent PCM with 78–94 ms to first audio. The old Nova ID returned HTTP
400. Without the allowlist the same image and manifests yielded 236 IDs.
To recreate the restricted container, export VOXCPM_VOICES as the
comma-separated list of the 15 private manifest stems before running
`engines/tts up voxcpm2`. The image contains the adapter, so rebuild from
the PR revision before recreating if the image is missing.

## Streaming performance and speaker stability

Times include HTTP through the board proxy. Peak memory is the engine PID
sampled every 250 ms with nvidia-smi. RTF is synthesis time divided by audio
duration. The long reads use `bench/drift/render.py --extended`. For the
speaker change, `score.py` compares the mean Resemblyzer cosine against the
private prompt in the last three complete 20 s windows with the first three.
The baseline is MNC-332's transcript-conditioned long take for each voice.

| Voice | Seconds | First PCM (ms) | RTF | Peak (MiB) | Baseline change | Final change |
|---|---:|---:|---:|---:|---:|---:|
| board-matilda-en | 29.60 | 99 | 0.417 | 7750 | — | — |
| board-george-en | 30.24 | 85 | 0.416 | 7714 | — | — |
| board-bella-en | 29.44 | 87 | 0.416 | 7722 | — | — |
| board-rafael-pt | 25.76 | 90 | 0.416 | 7722 | — | — |
| board-matilda-en | 220.80 | 88 | 0.416 | 7748 | -0.010 | -0.002 |
| board-bella-en | 218.40 | 86 | 0.415 | 7728 | -0.014 | +0.000 |

Neither long read showed increased drift. Mean similarity to the unfiltered
prompt over complete windows fell slightly, from 0.929 to 0.914 for Matilda
and 0.927 to 0.924 for Bella. These two reads only cover English.
