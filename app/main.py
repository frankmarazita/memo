import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app import wyoming_server
from app.config import get_settings
from app.routers import openai, stt, tts
from app.services import stt as stt_service
from app.services import tts as tts_service

log = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Send memo's own logs (the "app" package) to stderr alongside uvicorn's."""
    app_log = logging.getLogger("app")
    if app_log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    app_log.addHandler(handler)
    app_log.setLevel(logging.INFO)
    app_log.propagate = False


def _warmup() -> None:
    # Sequential, on one thread: concurrent first imports of the model
    # packages can trip Python's import deadlock detection.
    for name, service in (("tts", tts_service), ("stt", stt_service)):
        try:
            service.warmup()
            log.info("%s model ready", name)
        except Exception:
            log.exception("%s warmup failed; will retry on first request", name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    wyoming = None
    if settings.wyoming_port:
        wyoming = await wyoming_server.start(settings.wyoming_host, settings.wyoming_port)
    if not settings.lazy_load:
        threading.Thread(target=_warmup, name="memo-warmup", daemon=True).start()
    yield
    if wyoming:
        await wyoming.stop()


_configure_logging()
app = FastAPI(title="memo", version="0.1.0", lifespan=lifespan)
app.include_router(stt.router)
app.include_router(tts.router)
app.include_router(openai.router)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "models": {"stt": stt_service.is_loaded(), "tts": tts_service.is_loaded()},
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
