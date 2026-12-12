# Long-form measurements

## Decision

Keep VoxCPM2. The one-pass ZONOS3-Mini PTQ build met the resource limits after
startup, but did not keep the cloned voice as well. The live board was left alone.

- The three completed seed-42 ZONOS3 stories lost 0.052 to 0.088 cosine similarity
  to the private prompt. The four VoxCPM2 reads changed by +0.002 to +0.006.
  On the same bakery paragraph, VoxCPM2 also scored closer to all four independent
  ElevenLabs recordings.
- Rafael's ZONOS3 word match reached 99.71%, versus 97.83% for VoxCPM2. Both
  carried the Portuguese story through its ending. ZONOS3's opening-to-ending
  DNSMOS means fell from 3.47 to 3.30 (first and last five windows), compared
  with 3.39 to 3.36 on VoxCPM2. The clearest difference was the voice change.
- ZONOS3 stopped Bella after 59.6 seconds. Seed 43 got further but missed the
  last sentences. Seed 44 reached the final words and still lost 0.043 in
  speaker similarity. All three attempts are shown. The second and third
  attempts are diagnostic and do not replace the seeded comparison.
- Whisper appended 134 words after the correct final phrase on VoxCPM2 Bella.
  Retranscribing the last 21 seconds alone yielded the correct ending without
  those words. The raw score stays in the table. Scoring through the first
  occurrence of the expected ending gives 99.74%. The same tail check on
  ZONOS3 confirmed the two early endings and the completed seed-44 read.
- VoxCPM2 showed no consistent high-frequency rise across its 200-character
  chunks. All three complete first-pass ZONOS3 stories finished with 17–26 dB
  more high-band energy than they started with, but spectral flatness did not
  move consistently. These endpoint differences alone cannot distinguish noise
  from differences in speech content. Listen to the endings alongside the
  opening and the reference before judging naturalness.

The first uncached Portuguese paragraph took 1,548 ms to first audio. The adapter
now loads private speaker embeddings before declaring readiness. A fresh launch
with that change delivered the first Portuguese request in 325 ms. On the shared
RTX 4090, the longest wait across the eight warmed ZONOS3 takes and two retries
was 694 ms. The first pass peaked at 2,058 MiB. The other GPU processes remained up.
The result applies to this GGML CUDA build and these private prompts. No blind
listener panel was run.

## Repeat after the lab queue cleared

[All 16 repeat timings](repeat.csv) use the same seed-42 inputs. We ran the
two engines sequentially after the shared port became quiet, with both Vox
instances and Whisper still resident. Every raw WAV was byte-identical to
its first pass, including the 59.6-second early stop. No repeated Vox piece
took over 96 ms to start.

| Long read | Vox first ms | ZONOS first ms | Vox RTF | ZONOS RTF | Vox MiB | ZONOS MiB |
|---|---:|---:|---:|---:|---:|---:|
| Matilda | 90 | 181 | 0.419 | 0.034 | 7750 | 2050 |
| George | 81 | 172 | 0.422 | 0.033 | 7714 | 2056 |
| Bella | 80 | 181 | 0.430 | 0.036 (stopped early) | 7722 | 2062 |
| Rafael | 88 | 195 | 0.432 | 0.034 | 7726 | 2050 |

On the three completed pairs, ZONOS3 rendered about 12 times as many seconds
of audio per second of wall time. VoxCPM2 delivered the first sample sooner.
These timings are preferable for comparing engines. The first pass below
shows what happened during competing workloads.

## First pass and retries

Times include any wait on shared lab port 8899 for VoxCPM2. See the [protocol](README.md) before comparing latency. Clip Δ uses complete windows only.

### Matilda

| Read | Engine | s | TTFA ms | RTF | MiB | Match % | DNSMOS | Eleven | Clip Δ | HF Δ dB | Flatness Δ dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short | VoxCPM2 | 33.1 | 2316 | 0.737 | 7750 | 100.00 | 3.47 | 0.947 | — | -3.91 | -9.60 |
| short | ZONOS3-Mini | 30.7 | 445 | 0.307 | 1988 | 100.00 | 3.49 | 0.938 | — | -5.06 | -12.20 |
| long | VoxCPM2 | 237.9 | 4781 | 0.871 | 7752 | 99.87 | 3.49 | 0.939 | +0.002 | +0.53 | -1.83 |
| long | ZONOS3-Mini | 243.5 | 343 | 0.300 | 2058 | 97.92 | 3.45 | 0.893 | -0.052 | +23.89 | -7.28 |

### George

| Read | Engine | s | TTFA ms | RTF | MiB | Match % | DNSMOS | Eleven | Clip Δ | HF Δ dB | Flatness Δ dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short | VoxCPM2 | 31.2 | 4974 | 0.859 | 7750 | 100.00 | 3.51 | 0.946 | — | -4.56 | -8.70 |
| short | ZONOS3-Mini | 27.9 | 149 | 0.272 | 2000 | 100.00 | 3.47 | 0.924 | — | +3.73 | -10.95 |
| long | VoxCPM2 | 232.3 | 4309 | 1.227 | 7752 | 99.09 | 3.47 | 0.937 | +0.004 | -0.62 | -3.22 |
| long | ZONOS3-Mini | 232.3 | 388 | 0.372 | 2058 | 98.83 | 3.46 | 0.880 | -0.074 | +25.58 | +2.02 |

### Bella

| Read | Engine | s | TTFA ms | RTF | MiB | Match % | DNSMOS | Eleven | Clip Δ | HF Δ dB | Flatness Δ dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short | VoxCPM2 | 31.2 | 3504 | 0.754 | 7750 | 100.00 | 3.34 | 0.965 | — | -8.95 | -7.95 |
| short | ZONOS3-Mini | 28.5 | 134 | 0.318 | 2012 | 100.00 | 3.45 | 0.934 | — | -0.71 | -10.64 |
| long | VoxCPM2 | 231.0 | 5149 | 0.846 | 7746 | 82.31 | 3.34 | 0.959 | +0.004 | -1.29 | -6.03 |
| long | ZONOS3-Mini | 59.6 | 483 | 0.398 | 2058 | 33.81 | 3.48 | 0.905 | — | -0.23 | -7.43 |
| seed43 | ZONOS3-Mini | 211.0 | 694 | 0.356 | 2008 | 93.76 | 3.47 | 0.898 | -0.060 | +6.16 | +2.12 |
| seed44 | ZONOS3-Mini | 218.7 | 638 | 0.313 | 2008 | 98.70 | 3.45 | 0.902 | -0.043 | +11.48 | -3.02 |

### Rafael

| Read | Engine | s | TTFA ms | RTF | MiB | Match % | DNSMOS | Eleven | Clip Δ | HF Δ dB | Flatness Δ dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short | VoxCPM2 | 29.3 | 3981 | 0.830 | 7746 | 100.00 | 3.28 | 0.930 | — | -4.93 | -6.67 |
| short | ZONOS3-Mini | 28.8 | 191 | 0.414 | 1988 | 100.00 | 3.48 | 0.915 | — | +5.90 | -11.34 |
| long | VoxCPM2 | 228.0 | 2645 | 0.766 | 7746 | 97.83 | 3.36 | 0.934 | +0.006 | -0.09 | -1.95 |
| long | ZONOS3-Mini | 245.0 | 536 | 0.263 | 2052 | 99.71 | 3.34 | 0.857 | -0.088 | +17.19 | -0.26 |
