# VoxCPM2 engine

Wraps [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0, ~2B params,
MiniCPM-4 backbone, tokenizer-free continuous-latent diffusion-AR) behind the shared TTS
contract (`/health`, `/v1/voices`, `/v1/params`, `/v1/audio/speech`).

**Output is 48 kHz** — higher than the other engines in this bench (22–24 kHz). Not
downsampled on purpose; keep that in mind when comparing.

## Build from the repo root

```
docker build -f engines/voxcpm2/Dockerfile -t tts-voxcpm2:gpu .
```

## Run

```
engines/tts up voxcpm2        # port 8883
```

(GPU device/driver flags and mounts live in `engines/tts`; see `engines/README.md`.)

Model weights come from the mounted HF cache (`openbmb/VoxCPM2`, public, ~5 GB); first run
downloads them into the cache.

## What it loads

- `openbmb/VoxCPM2` via `voxcpm==2.0.3` (`VoxCPM.from_pretrained`), device auto → CUDA.
- Denoiser disabled (`load_denoiser=False`): it would drag in modelscope + an extra
  ModelScope model just to denoise reference clips, and ours are clean.
- `optimize=True` by default: voxcpm runs torch.compile + a warmup generate at load, so
  startup takes a few minutes but RTF is much better. With a reference available,
  startup also drains one short streaming clone before the server answers
  health checks. This warms the reference encoder and the streaming decoder.
  Set `-e VOXCPM_OPTIMIZE=0` to skip.
  `/health` only answers once loading (incl. warmup) is done.

## Pins and why

- `voxcpm==2.0.3` installed `--no-deps`: its declared dependencies include torchcodec,
  funasr, modelscope, gradio and datasets, which are only used by its training code,
  denoiser and demo UI. The Dockerfile installs the actual inference-path imports
  (verified against the 2.0.3 sources): einops, librosa, soundfile, transformers,
  huggingface_hub, regex, tqdm, inflect, wetext.
- `transformers<5`: voxcpm imports `LlamaTokenizerFast` from the 4.x API.
- Base image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`: voxcpm needs torch>=2.5,
  CUDA>=12. gcc/g++ added for torch.compile (inductor needs a host compiler).

## Local voices

`engines/tts` mounts the host's `voices/` directory read-only. To add a local
voice, put a clean WAV and a UTF-8 `manifest.json` in `voices/private/`. List
only clips you want clients to be able to use. The file uses the same format
as the public library. For example, a recording of these exact words could use

```json
[
  {
    "file": "board-example-en.wav",
    "voice": "Example",
    "engine": "private",
    "lang": "en",
    "gender": "unknown",
    "seconds": 9.2,
    "text": "The harbor was quiet that morning, and the light came in sideways across the water. Nothing much happened, which was exactly what everyone had hoped for."
  }
]
```

Restart after manifest changes. The ID is the filename without `.wav`.
Public IDs take precedence. Git and Docker builds exclude the private directory.
The running engine advertises listed voices at `/v1/voices` and allows clients
to synthesize with them. Keep a copy of the clips and manifest on the deployment
host, since they do not travel with the repository.

`python3 bench/compare/build.py pack SRC` builds that pack from a folder of
`ref-<slug>.mp3` clips and a `voices.json` holding each clip's text. Whisper
reads every clip back. Its `page` step renders one paragraph per voice and
writes a listening page for choosing among them.

## Contract mapping

- A library or local `voice` uses the original clip and its transcript on every
  piece. The same cached prompt serves the whole request. With no transcript
  or with `params.continuity=false`, the engine uses the clip alone. See the
  [long-form benchmark](../../bench/drift/README.md).
- Without a clip, `params.voice_prompt` can describe a voice. With continuity
  enabled the first generated piece anchors subsequent pieces in this mode.
- `lang` must match the selected clip. The model infers speech language from text.
- `POST /v1/audio/speech` returns WAV or, with `stream=true`, raw mono int16 PCM
  with the rate in `x-sample-rate`. Both paths split text at sentence boundaries
  with a 200-character limit for reference voices. Without a reference the
  limit is 400 characters including any voice description.
- Defaults are `cfg_value=2`, `inference_timesteps=10` and `seed=42`.
- `seed` is spent on torch's global RNG right before each decode, because voxcpm takes
  neither a seed nor a generator and its samplers (the flow-matching head's initial noise,
  the vocoder's noise blocks) draw from the global one. Unlike the other two knobs the
  default is applied by the server, not by voxcpm: unseeded means fresh randomness per
  request, so the chunks of one message drift in pitch and energy at the seams. Reseeded
  per piece, not per request, so a paragraph the engine splits itself sounds like the same
  paragraph a client split and sent chunk by chunk.

## Observed

- The server returns unused CUDA allocator blocks after each completed message.
  For process-level VRAM, first audio and RTF measurements see the
  [long-form check](../../bench/drift/README.md).
- Startup: ~15 min on first ever run (5 GB weight download) + ~3 min torch.compile warmup;
  subsequent starts skip the download.
- Warts: text normalization (`normalize=True`) is off — numbers/abbreviations are spoken
  as the model reads them; enabling it needs the `wetext` normalizer per language.
  With no `voice`, the model picks an arbitrary voice per request (no fixed default
  speaker) — pass a voice for stable output. The load-time log warns the checkpoint's
  tokenizer class is `VoxCPM2Tokenizer` while voxcpm loads it as `LlamaTokenizerFast`;
  that is upstream's own loading path, not something we changed.

### Restrict the voice catalog

Set `VOXCPM_VOICES` to comma-separated reference IDs when creating the container.
For example, run `VOXCPM_VOICES=board-bella-en,board-ana-pt engines/tts up voxcpm2`.
Only matching manifest entries appear in `/v1/voices` or resolve by ID for speech.
An unset or empty value exposes the full catalog. Recreate the container to
change the selection. A restart retains the existing container environment.
