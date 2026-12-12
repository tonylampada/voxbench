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

## Round 4 · Quality within a piece

The 36 takes use the bakery text in `bench/compare/build.py`, Portuguese
for Rafael and English for the others. Each decode starts with the same
voice's transcript and clip, seed 42 and 14 steps. Each take has seven
sentences, three pieces at 200 or two at 400. One seed and one paragraph
per language cannot establish a general preference.

[Piece measurements](ramp.csv) include all 144 pieces. The first and last
three seconds overlap for pieces under six seconds. Below three seconds
both columns describe the entire piece. Only pieces at least six seconds
long count toward endpoint comparisons. This excludes most one-sentence
decodes. The table averages pieces within voice, then the four voices
equally. N counts eligible pieces. Deltas are end minus start.

- HF is 10–20 kHz power in dBFS from median Welch spectra (40 ms Hann
  frames, 50% overlap). Flatness is 10 log10 of the geometric to arithmetic
  power ratio over 100 Hz–20 kHz. Both depend on phonemes and pauses.
  Neither consistently increased during the reported degradation.
- End and Δ MOS use the non-personalized
  [DNSMOS P.835 OVRL model](https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/dnsmos_local.py)
  on 3 s windows every second plus the exact endpoint. Each window repeats
  to fill 9.01 s after resampling to 16 kHz. Full MOS uses uninterrupted
  9.01 s windows every second including seams and the last possible window.
  These are estimates. Repetition can affect short-window scores.
- ID is Resemblyzer cosine to the private reference over the full take.
  Δ ID compares the last ten seconds to the first ten against that reference.
- All final grid takes use unfiltered PCM16 from the lab on 8899. We
  applied the production high-pass and 4 dB headroom across each entire
  take. This adds a PCM16 conversion before filtering compared with the
  server, which filters floating-point samples. The lab served each piece
  as a separate request with the same seed and conditioning.

| CFG | Limit | N | Δ HF dB | Δ flatness dB | Δ MOS | End MOS | Full MOS | ID | Δ ID |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.6 | sentence | 8 | -2.850 | -6.176 | -0.005 | 3.187 | 3.427 | 0.932 | 0.011 |
| 1.6 | 200 | 12 | -4.553 | -7.306 | 0.014 | 3.260 | 3.402 | 0.933 | 0.010 |
| 1.6 | 400 | 5 | -3.988 | -9.376 | 0.003 | 3.174 | 3.439 | 0.932 | 0.004 |
| 2.0 | sentence | 10 | -2.978 | -7.874 | -0.090 | 3.138 | 3.396 | 0.938 | 0.006 |
| 2.0 | 200 | 12 | -5.516 | -8.116 | 0.047 | 3.208 | 3.396 | 0.937 | -0.005 |
| 2.0 | 400 | 6 | -4.413 | -8.006 | 0.005 | 3.196 | 3.389 | 0.932 | 0.002 |
| 3.0 | sentence | 7 | -2.147 | -8.746 | -0.043 | 3.140 | 3.404 | 0.937 | 0.004 |
| 3.0 | 200 | 12 | -5.150 | -9.303 | -0.078 | 3.109 | 3.339 | 0.934 | 0.006 |
| 3.0 | 400 | 4 | -1.667 | -13.800 | -0.276 | 2.895 | 3.316 | 0.920 | 0.007 |

### Listening decision and remaining variation

The captain preferred **CFG 2.0 with 200-character pieces** to CFG 3.0
with 400 characters. Keep 14 steps. The board sends its own `cfg_value`,
so set that explicitly to 2.0. The engine default was already 2.0.
Only reference voices use the new limit. A designed voice retains the
400-character budget including its description.

| Voice | Previous Δ MOS | Winner Δ MOS | Previous ID | Winner ID |
|---|---:|---:|---:|---:|
| Matilda | −0.439 | +0.030 | 0.925 | 0.938 |
| George | −0.432 | +0.012 | 0.905 | 0.932 |
| Bella | +0.098 | +0.137 | 0.936 | 0.957 |
| Rafael | −0.331 | +0.007 | 0.915 | 0.922 |

The winner has no average endpoint loss for any of the four voices.
Individual pieces still vary. Rafael's second piece dropped from 3.318
to 2.785. CFG 1.6 at 200 had a higher mean end score but still lost
0.063 for George and 0.120 for Rafael. No reference-feedback or prompt
changes were used.

Keep the high-pass. At CFG 2.0/200 the loudest unfiltered final three
seconds in the 20–69 Hz band reached −31.4 dBFS on Rafael. With the
filter the loudest of all twelve ends was −115.6 dBFS. The previous
and winning takes on the phone page both include the filter. The page
retains the original filtered baseline heard by the captain.

### Long reads and operating budget

The previous column uses the filtered board takes above. The lab rendered
the same extended story in 23 pieces per voice with the winning settings.
The filter carried state across all 23 pieces. As above, mean ID uses
complete 20 s windows only and drift compares the last three complete
windows with the first three. Mean ID is rounded from the window scores.

| Voice | Seconds | Previous ID | Winner ID | Previous drift | Winner drift | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Matilda | 237.92 | 0.914 | 0.923 | −0.002 | +0.002 | 7752 |
| Bella | 231.04 | 0.924 | 0.946 | +0.000 | +0.004 | 7750 |

The lab process was sampled every 250 ms. Idle time to first PCM was
122 ms for Matilda, 83 ms for George, 82 ms for Bella and 85 ms for Rafael.
Each first piece started after lab GPU memory stayed below 7100 MiB
for two samples 400 ms apart.
This measures the warm lab engine. It excludes queueing, proxy overhead
and the offline filter. Both the live engine and board proxy returned
the same 15 IDs after deployment from the persistent voice mount.
