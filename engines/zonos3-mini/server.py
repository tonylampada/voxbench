"""Contract v2 adapter for the loopback-only Zyphra GGML server."""
import asyncio
import io
import json
import os
import re
import subprocess
import tempfile
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

RATE = 44100
ROOT = Path(os.getenv("VOICE_ROOT", "/app/voices"))
MODEL = Path(os.getenv("MODEL_DIR", "/models")) / "backbone-ptq.gguf"
LANGS = {k: k for k in "de es it ja ko ru ar bn bg cs da nl fi ka el gu he hi hu id kn ms ml mr no or pl pa ro sk sv tl ta te th tr uk ur vi".split()}
LANGS.update(en="en_us", pt="pt_br", fr="fr_fr", zh="cmn")
SEED = dict(type="integer", min=0, max=2147483647, default=42, description="Sampling seed.")
voices = {}
ids = None
lock = asyncio.Lock()
tasks = set()


def catalogue(directory):
    for group in ("private", "library"):
        manifest = ROOT / group / "manifest.json"
        if not manifest.exists():
            continue
        for entry in json.loads(manifest.read_text()):
            name = entry.get("file")
            if not name or Path(name).name != name:
                continue
            path = manifest.parent / name
            if not path.is_file():
                continue
            (directory / name).symlink_to(path.resolve())
            voices[path.stem] = dict(id=path.stem, name=entry["voice"], kind="reference",
                                     origin=entry["engine"], langs=[entry["lang"]],
                                     gender=entry.get("gender", "unknown"), seconds=entry["seconds"])


@asynccontextmanager
async def lifespan(app):
    global backend, client, ids
    ids = None
    voices.clear()
    with tempfile.TemporaryDirectory() as clips:
        catalogue(Path(clips))
        backend = subprocess.Popen(["zonos3-server", str(MODEL), "--gpu", "--host", "127.0.0.1",
                                    "--port", "1919", "--batch", "1", "--zac-threads", "1",
                                    "--max", "9000", "--tts-default-voices-dir", clips])
        try:
            async with httpx.AsyncClient(base_url="http://127.0.0.1:1919", timeout=900,
                                         trust_env=False) as client:
                loading = asyncio.create_task(load_ids())
                try:
                    yield
                finally:
                    loading.cancel()
                    await asyncio.gather(loading, return_exceptions=True)
        finally:
            backend.terminate()
            backend.wait()


async def load_ids():
    global ids
    while backend.poll() is None:
        try:
            result = await client.get("/v2/speakers")
            result.raise_for_status()
            mapping = {Path(s["original_name"]).stem: s["id"] for s in result.json()["speakers"]}
            if not voices.keys() <= mapping.keys():
                raise RuntimeError("ZONOS3 could not index the reference clips")
            # Pay the first speaker encoder load before the board sees a ready engine.
            for key, voice in voices.items():
                if voice["origin"] == "private":
                    response = await client.get(f"/v2/speakers/{mapping[key]}/embedding")
                    response.raise_for_status()
            ids = mapping
            return
        except httpx.ConnectError:
            await asyncio.sleep(.25)
        except Exception:
            backend.terminate()
            raise


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
origins = os.getenv("TTS_CORS_ORIGINS", "http://127.0.0.1:*,http://localhost:*")
app.add_middleware(CORSMiddleware, allow_methods=["GET", "POST", "OPTIONS"],
                   allow_headers=["content-type"], expose_headers=["x-sample-rate"],
                   allow_origin_regex="|".join(re.escape(x.strip()).replace(r"\*", ".*")
                                               for x in origins.split(",") if x.strip()))


class Speech(BaseModel):
    input: str
    voice: str | None = None
    lang: str | None = None
    stream: bool = False
    response_format: str | None = None
    speed: float = 1
    params: dict = {}


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.get("/health")
async def health():
    if backend.poll() is not None:
        return JSONResponse({"status": "unusable", "detail": "ZONOS3 exited. Restart the container."}, 503)
    if ids is None:
        return JSONResponse({"status": "loading"}, 503)
    return {"status": "ok", "engine": "zonos3-mini"}


@app.get("/v1/voices")
async def list_voices():
    return {"voices": list(voices.values())}


@app.get("/v1/params")
async def params():
    return {"params": {"seed": SEED}}


def plan(req):
    if not req.input.strip():
        raise HTTPException(400, "input cannot be blank")
    fmt = "pcm" if req.stream else "wav"
    if req.response_format not in (None, fmt):
        raise HTTPException(400, f"Use response_format {fmt} with stream={req.stream}")
    if req.speed != 1 or req.params.keys() - {"seed"}:
        raise HTTPException(400, "Only speed 1 and params.seed are supported")
    seed = req.params.get("seed", SEED["default"])
    if type(seed) is not int or not 0 <= seed <= SEED["max"]:
        raise HTTPException(400, "seed must be an integer from 0 to 2147483647")
    body = dict(text=req.input, stream=True, stream_decode="prefix", seed=seed)
    lang = req.lang if req.lang is not None else "en"
    if req.voice is not None:
        if req.voice not in voices:
            raise HTTPException(400, "Unknown voice. Choose an id from /v1/voices")
        lang = voices[req.voice]["langs"][0]
        if req.lang is not None and req.lang != lang:
            raise HTTPException(400, f"This voice requires lang={lang}")
        body.update(speaker_mode="embedding", speaker_embedding_id=ids[req.voice])
    if lang not in LANGS:
        raise HTTPException(400, f"Unsupported lang {lang}")
    return dict(body, language=LANGS[lang])


async def produce(body, queue):
    # Keep draining the upstream decode under the lock even after a client hangs up.
    async with lock:
        try:
            async with client.stream("POST", "/v2/generate", json=body) as response:
                if response.status_code != 200:
                    message = (await response.aread()).decode(errors="replace")
                    raise HTTPException(400 if response.status_code in (400, 422) else 502, message)
                tail = b""
                async for block in response.aiter_bytes():
                    data = tail + block
                    end = len(data) // 4 * 4
                    tail = data[end:]
                    if end:
                        samples = np.frombuffer(data[:end], "<f4")
                        queue.put_nowait((np.clip(samples, -1, 1)*32767).astype("<i2").tobytes())
                if tail:
                    raise ValueError("Incomplete float32 sample")
        except HTTPException as exc:
            queue.put_nowait(exc)
        except Exception as exc:
            queue.put_nowait(HTTPException(502, str(exc)))
        finally:
            queue.put_nowait(None)


@app.post("/v1/audio/speech")
async def speech(req: Speech):
    if ids is None or backend.poll() is not None:
        raise HTTPException(503, "ZONOS3 is not ready")
    queue = asyncio.Queue()
    task = asyncio.create_task(produce(plan(req), queue))
    tasks.add(task)
    task.add_done_callback(tasks.discard)

    async def chunks():
        while (item := await queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item

    stream = chunks()
    first = await anext(stream, None)
    if not first:
        raise HTTPException(502, "ZONOS3 returned no audio")

    async def pcm():
        yield first
        async for chunk in stream:
            yield chunk

    if req.stream:
        return StreamingResponse(pcm(), media_type="application/octet-stream",
                                 headers={"x-sample-rate": str(RATE)})
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        async for chunk in pcm():
            wav.writeframesraw(chunk)
    return Response(buf.getvalue(), media_type="audio/wav")
