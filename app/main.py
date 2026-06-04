import asyncio
import json
import logging
import logging.config
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from scipy import signal as sig

from .asr import ASREngine
from .audio import TARGET_SR
from .config import settings
from .vad import VAD

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.config.dictConfig(
    {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {
                "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                "datefmt": "%Y-%m-%dT%H:%M:%S",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "default",
            }
        },
        "root": {"handlers": ["console"], "level": settings.log_level.upper()},
    }
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------------------------

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-worker")
_engine: ASREngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    _engine = ASREngine(settings.model_repo)
    try:
        yield
    finally:
        _executor.shutdown(wait=False)


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.model_repo}


# ---------------------------------------------------------------------------
# WebSocket — streaming ASR
# ---------------------------------------------------------------------------


async def _transcribe(audio: np.ndarray) -> dict:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, _engine.transcribe, audio)


@app.websocket("/ws/transcribe")
async def transcribe_ws(ws: WebSocket):
    await ws.accept()
    client = ws.client
    logger.info("connected  %s", client)

    vad = VAD(sample_rate=TARGET_SR)
    client_sr: int | None = None

    try:
        while True:
            msg = await ws.receive()

            # ── control messages ────────────────────────────────────────
            if "text" in msg:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue

                kind = data.get("type")

                if kind == "config":
                    client_sr = int(data["sample_rate"])
                    logger.debug("sample_rate=%d  %s", client_sr, client)

                elif kind == "stop":
                    utterance = vad.flush()
                    if utterance is not None:
                        result = await _transcribe(utterance)
                        if result["text"]:
                            await ws.send_json(
                                {"type": "transcript", **result, "is_final": True}
                            )
                    await ws.send_json({"type": "stopped"})
                    break

            # ── audio data ──────────────────────────────────────────────
            elif "bytes" in msg:
                if client_sr is None:
                    continue  # wait for config

                raw: bytes = msg["bytes"]
                if not raw:
                    continue

                chunk = np.frombuffer(raw, dtype=np.float32).copy()

                if client_sr != TARGET_SR:
                    n = int(round(len(chunk) * TARGET_SR / client_sr))
                    chunk = sig.resample(chunk, n).astype(np.float32)

                utterance = vad.feed(chunk)
                if utterance is not None:
                    result = await _transcribe(utterance)
                    if result["text"]:
                        await ws.send_json(
                            {"type": "transcript", **result, "is_final": True}
                        )

    except WebSocketDisconnect:
        logger.info("disconnected  %s", client)
    except Exception:
        logger.exception("error  %s", client)
        try:
            await ws.close(code=1011)
        except Exception:
            pass
