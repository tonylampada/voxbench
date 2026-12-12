# Long-form A/B protocol

See [measurements](measurements.md) for per-voice results. This is a single seeded
take per condition. Keep the listening pack private.

## Material

- The English mail boat story includes the epilogue from
  [MNC-332](https://github.com/tonylampada/voxbench/tree/2fc097893d2bcc91b95d7cba8ab0a6988b3fb2d2/bench/drift).
  The Portuguese adaptation covers the same events. The bakery paragraphs are
  from that revision's `bench/compare/build.py`.
- Use only the four named private prompts from `render.py`. The originals directory
  contains the corresponding `eleven-board-*.mp3` bakery samples from MNC-332.
- On port 8899 use the unfiltered MNC-332 VoxCPM2 lab adapter with transcript
  conditioning. The client applies the board's 200-character sentence packing,
  seed 42, guidance 2 and 14 diffusion steps. It requests each piece separately
  to record exact boundaries. Each decode starts from the same reference and seed.
  The scoring step applies the MNC-335 high-pass once over concatenated PCM
  (70 Hz stopband, 85 Hz passband, −4 dB headroom). Its input has already been
  quantized to PCM16. The board filters before quantization.
- On port 8897 use [ZONOS3-Mini](../../engines/zonos3-mini/) with cached speaker
  embeddings, seed 42, one continuous decode per take. All tools run locally.

## Reproduce

Run from the repo root. Use a fresh output directory for changed settings.
The render and scoring scripts resume completed JSON rows. The GPU PID must
be the host PID of the process holding the model. Use `docker top` to identify
the native child for ZONOS3. The Whisper server runs on loopback port 8878.

```sh
mkdir -p syn_out/longform
D=syn_out/longform
python3 bench/longform/render.py vox "$VOX_PID" "$D/raw"
python3 bench/longform/render.py zonos "$ZONOS_PID" "$D/raw" --voices board-rafael-pt board-matilda-en board-george-en board-bella-en
# Keep Bella's incomplete first take. Score both retries against the full text.

# Scoring needs numpy, scipy, soundfile, onnxruntime and ffmpeg.
curl -fsSL https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx -o "$D/mos.onnx"
echo "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd  $D/mos.onnx" | sha256sum -c -
python3 bench/longform/score.py "$D/raw" "$D/scored" "$ORIGINALS" "$D/mos.onnx"
for seed in 43 44; do
  python3 bench/longform/render.py zonos "$ZONOS_PID" "$D/raw$seed" --voices board-bella-en --kind long --seed "$seed"
  python3 bench/longform/score.py "$D/raw$seed" "$D/score$seed" "$ORIGINALS" "$D/mos.onnx"
  for ext in json wav; do
    cp "$D/score$seed/zonos-board-bella-en-long.$ext" "$D/scored/zonos-board-bella-en-seed$seed.$ext"
  done
done
docker build -t voxcpm2-lab:gpu -f engines/voxcpm2/Dockerfile.lab .
docker run --rm --network none -e OMP_NUM_THREADS=2 -v "$PWD:/repo:ro" -w /repo voxcpm2-lab:gpu \
  python bench/longform/speaker.py "$D"/scored/*.wav > "$D/speakers"
python3 bench/longform/report.py "$D/scored" "$D/speakers" "$D/listen"
```

## Reading the tables

- TTFA runs from request start to two PCM bytes. RTF divides elapsed streaming
  time by audio duration, including queueing between Vox pieces. The shared
  lab was serving another benchmark. These times describe observed waits,
  not isolated throughput. [Request latencies](latency.csv) include every piece.
  Peak MiB samples the model PID via nvidia-smi every 250 ms and can miss transients.
- Match is 100 × (1 − Whisper word error rate) after case and punctuation
  normalization, retaining diacritics. Numerals and spelling variants can score
  as errors. A good match cannot establish accent or naturalness.
- [Speaker windows](drift.csv) give CPU Resemblyzer cosines to the prompt
  and the opening in 20-second playback windows, including a partial tail.
  Clip Δ compares last three complete windows to first three. MNC-332 used
  ±0.030 as a drift tolerance. Eleven compares each entire take to the independent
  ElevenLabs bakery recording. Only the short comparison has matching text.
- [Endpoints](endpoints.csv) compare the first and last three seconds of
  each decode. Median Welch spectra use 40 ms frames. HF integrates 10–20 kHz.
  Flatness is 10 log10 of geometric over arithmetic mean power from 100 Hz to
  20 kHz. The summary averages end minus start over chunks at least six seconds
  long. Shorter chunks have overlapping or clipped windows in the CSV.
  ZONOS3 contributes one pair per read. Sibilants and pauses affect both metrics.
- [DNSMOS](dnsmos.csv) is Microsoft's non-personalized P.835 overall estimate,
  calibrated with the reference quadratic, on 9.01-second windows every three
  seconds across the take at 16 kHz. The table reports the mean. This is a
  noise-quality proxy, not a human preference score. All analysis uses PCM.

The listening page uses one constant gain per MP3 targeting −27 LUFS integrated
loudness. This preserves volume changes within each read. The last-20-second
buttons make it easier to compare endings on a phone.
