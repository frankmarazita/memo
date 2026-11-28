"""Wyoming protocol server so Home Assistant Assist can use memo for STT and TTS.

Runs alongside the HTTP API in the same process (started from the FastAPI
lifespan) and calls the same model services directly.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import aclosing
from functools import partial

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeVoice,
)

from app import audio
from app.config import get_settings
from app.services import stt, tts
from app.streaming import iterate_in_thread

log = logging.getLogger(__name__)

STT_RATE = stt.STT_RATE
TTS_CHUNK_SAMPLES = 4096


def build_info() -> Info:
    settings = get_settings()
    model_url = f"https://huggingface.co/{settings.stt_model}"
    return Info(
        asr=[
            AsrProgram(
                name="memo",
                description="memo speech-to-text",
                attribution=Attribution(name="NVIDIA NeMo", url=model_url),
                installed=True,
                version=None,
                models=[
                    AsrModel(
                        name=settings.stt_model,
                        description=settings.stt_model.rsplit("/", 1)[-1],
                        attribution=Attribution(name="NVIDIA", url=model_url),
                        installed=True,
                        version=None,
                        languages=list(settings.stt_languages),
                    )
                ],
            )
        ],
        tts=[
            TtsProgram(
                name="memo",
                description="memo text-to-speech",
                attribution=Attribution(
                    name="Kyutai Pocket TTS", url="https://github.com/kyutai-labs/pocket-tts"
                ),
                installed=True,
                version=None,
                supports_synthesize_streaming=True,
                voices=[
                    TtsVoice(
                        name=name,
                        description=name,
                        attribution=Attribution(
                            name="Kyutai", url="https://github.com/kyutai-labs/pocket-tts"
                        ),
                        installed=True,
                        version=None,
                        languages=["en"],
                    )
                    for name in tts.voices()
                ],
            )
        ],
    )


_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*\s+|\n+")


def _pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


class SentenceBuffer:
    """Accumulates streamed text and releases it a sentence at a time.

    A boundary needs trailing whitespace, so "3.5" or a chunk ending in "."
    isn't split until more text confirms it.
    """

    def __init__(self) -> None:
        self._text = ""

    def add(self, chunk: str) -> list[str]:
        self._text += chunk
        sentences, start = [], 0
        for match in _SENTENCE_END.finditer(self._text):
            if sentence := self._text[start : match.end()].strip():
                sentences.append(sentence)
            start = match.end()
        self._text = self._text[start:]
        return sentences

    def flush(self) -> str:
        rest, self._text = self._text.strip(), ""
        return rest


class MemoEventHandler(AsyncEventHandler):
    def __init__(self, info: Info, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.info = info
        self.converter = AudioChunkConverter(rate=STT_RATE, width=2, channels=1)
        self._live: stt.LiveTranscriber | None = None
        self._live_samples = 0
        self._audio_rate: int | None = None
        self._stream: SentenceBuffer | None = None
        self._stream_voice: str | None = None

    async def handle_event(self, event: Event) -> bool:
        try:
            return await self._handle(event)
        except Exception:
            log.exception("wyoming %s failed", event.type)
            raise

    async def _handle(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
            return True

        if Transcribe.is_type(event.type) or AudioStart.is_type(event.type):
            self._reset_live()
            return True

        if AudioChunk.is_type(event.type):
            chunk = self.converter.convert(AudioChunk.from_event(event))
            if self._live is None:
                self._live = await asyncio.to_thread(stt.live_transcriber)
            pcm = _pcm16_to_float(chunk.audio)
            self._live_samples += pcm.size
            await asyncio.to_thread(self._live.feed, pcm)
            return True

        if AudioStop.is_type(event.type):
            started = time.perf_counter()
            text = await asyncio.to_thread(self._live.finish) if self._live else ""
            log.info(
                "stt: %.1fs audio -> %d chars, %.0fms after audio-stop",
                self._live_samples / STT_RATE,
                len(text),
                (time.perf_counter() - started) * 1000,
            )
            self._reset_live()
            await self.write_event(Transcript(text=text).event())
            return False

        if Synthesize.is_type(event.type):
            if self._stream is not None:
                return True  # compat copy of the text already being streamed
            request = Synthesize.from_event(event)
            log.info("tts: %d chars", len(request.text))
            await self._speak(request.text, self._voice(request.voice))
            await self._end_audio()
            return True

        if SynthesizeStart.is_type(event.type):
            self._stream = SentenceBuffer()
            self._stream_voice = self._voice(SynthesizeStart.from_event(event).voice)
            return True

        if SynthesizeChunk.is_type(event.type):
            if self._stream is not None:
                for sentence in self._stream.add(SynthesizeChunk.from_event(event).text):
                    await self._speak(sentence, self._stream_voice)
            return True

        if SynthesizeStop.is_type(event.type):
            if self._stream is not None:
                log.info("tts: streamed request finished")
                if rest := self._stream.flush():
                    await self._speak(rest, self._stream_voice)
                self._stream = None
                await self._end_audio()
                await self.write_event(SynthesizeStopped().event())
            return True

        return True

    def _reset_live(self) -> None:
        if self._live is not None:
            self._live.close()
        self._live = None
        self._live_samples = 0

    @staticmethod
    def _voice(voice: SynthesizeVoice | None) -> str | None:
        return voice.name if voice and voice.name in tts.voices() else None

    async def _speak(self, text: str, voice: str | None) -> None:
        chunks = iterate_in_thread(lambda: tts.synthesize_stream(text, voice))
        async with aclosing(chunks):
            async for pcm in chunks:
                await self._write_pcm(audio.to_int16(pcm).tobytes())

    async def _ensure_audio_started(self) -> int:
        if self._audio_rate is None:
            self._audio_rate = await asyncio.to_thread(tts.sample_rate)
            await self.write_event(AudioStart(rate=self._audio_rate, width=2, channels=1).event())
        return self._audio_rate

    async def _write_pcm(self, data: bytes) -> None:
        rate = await self._ensure_audio_started()
        step = TTS_CHUNK_SAMPLES * 2
        for offset in range(0, len(data), step):
            chunk = AudioChunk(rate=rate, width=2, channels=1, audio=data[offset : offset + step])
            await self.write_event(chunk.event())

    async def _end_audio(self) -> None:
        await self._ensure_audio_started()
        await self.write_event(AudioStop().event())
        self._audio_rate = None


async def start(host: str, port: int) -> AsyncServer:
    """Start serving without blocking.

    Uses start() rather than run(): run() installs its own SIGTERM handler on
    the event loop, replacing uvicorn's, so the process would ignore SIGTERM.
    """
    server = AsyncServer.from_uri(f"tcp://{host}:{port}")
    await server.start(partial(MemoEventHandler, build_info()))
    log.info("Wyoming server listening on %s:%s", host, port)
    return server
