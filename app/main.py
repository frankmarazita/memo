import asyncio
import contextlib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app import wyoming_server
from app.config import get_settings
from app.routers import openai, stt, tts
from app.services import stt as stt_service
from app.services import tts as tts_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if not settings.lazy_load:
        stt_service.warmup()
        tts_service.warmup()

    wyoming_task = None
    if settings.wyoming_port:
        wyoming_task = asyncio.create_task(
            wyoming_server.serve(settings.wyoming_host, settings.wyoming_port)
        )
    yield
    if wyoming_task:
        wyoming_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await wyoming_task


app = FastAPI(title="memo", version="0.1.0", lifespan=lifespan)
app.include_router(stt.router)
app.include_router(tts.router)
app.include_router(openai.router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
