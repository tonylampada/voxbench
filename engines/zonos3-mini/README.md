# ZONOS3-Mini

[Zyphra's model](https://huggingface.co/Zyphra/ZONOS3-Mini) uses Apache 2.0 weights.
This adapter builds the [MIT GGML server](https://github.com/Zyphra/ZONOS3-Mini/tree/77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74/servers/ggml)
with CUDA and embeds the checksummed PTQ backbone, keep2 decoder and MECT-B2 speaker encoder.
The image build downloads about 1.1 GiB of weights. It targets the RTX 4090 by default.
For a different compute capability, build with the corresponding CUDA architecture number.

```sh
docker build -f engines/zonos3-mini/Dockerfile --build-arg CUDA_ARCH=89 -t tts-zonos3-mini:gpu .
engines/tts up zonos3-mini
engines/tts voices zonos3-mini
engines/tts say zonos3-mini "O barco acaba de chegar." --lang pt --voice board-rafael-pt
python3 bench/conform.py zonos3-mini
engines/tts down zonos3-mini
```

The example needs Rafael installed locally. Place private WAVs and their manifest in
`voices/private/` before startup. Both manifests use the [library schema](../../voices/library/).
Only installed clips are available. Keep private audio out of Git. The adapter caches
private speaker embeddings before reporting ready. No reference transcript is needed.
With no voice specified, generation is unconditioned. English maps to US English and
Portuguese to Brazilian Portuguese.

The [contract](../../docs/contract.md) runs on 127.0.0.1 port 8897. Only the adapter
can reach the container's internal port 1919. Each utterance is a single request.
The seed defaults to 42. Prefix decoding yields 44.1 kHz float audio, converted here
to mono PCM16 for streaming or wrapped in a WAV for buffered requests. A background
task owns the decode lock until completion even if the listener disconnects.

## Memory and latency

GGML sizes the KV cache by slot count and frame budget. The SGLang setting
`memory_ratio` does not apply here. One slot, one decoder lane and 9,000 frames
at 15 Hz allow roughly ten minutes, with 4,096 additional prompt rows reserved.
This allocation is independent of GPU size. Check free memory with `nvidia-smi`
before sharing the GPU. See [long-form results](../../bench/longform/measurements.md)
for sampled process peaks and time to first audio on the shared 4090.
