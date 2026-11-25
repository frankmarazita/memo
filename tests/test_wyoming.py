import asyncio
import signal
import socket

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe, Info
from wyoming.tts import Synthesize, SynthesizeVoice

from app import wyoming_server


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _with_server(fn):
    port = _free_port()
    server = await wyoming_server.start("127.0.0.1", port)
    try:
        return await fn(port)
    finally:
        await server.stop()


def test_start_leaves_sigterm_to_uvicorn():
    async def run():
        server = await wyoming_server.start("127.0.0.1", _free_port())
        try:
            return asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM)
        finally:
            await server.stop()

    assert asyncio.run(run()) is False


def test_describe_advertises_stt_and_tts():
    async def run(port):
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(Describe().event())
            return Info.from_event(await client.read_event())

    info = asyncio.run(_with_server(run))
    assert info.asr[0].models[0].languages[:1] == ["bg"] and "en" in info.asr[0].models[0].languages
    assert [v.name for v in info.tts[0].voices] == ["alba", "marius"]


def test_transcribe_resamples_to_16k(fake_models):
    async def run(port):
        audio = np.zeros(48_000, dtype="<i2").tobytes()  # 1s at 48kHz
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(Transcribe(language="en").event())
            await client.write_event(AudioStart(rate=48_000, width=2, channels=1).event())
            await client.write_event(
                AudioChunk(rate=48_000, width=2, channels=1, audio=audio).event()
            )
            await client.write_event(AudioStop().event())
            return Transcript.from_event(await client.read_event())

    transcript = asyncio.run(_with_server(run))
    assert transcript.text == "hello world"
    pcm, rate = fake_models["transcribe_pcm"][0]
    assert rate == 16_000
    assert abs(pcm.size - 16_000) <= 1


def test_synthesize_streams_audio(fake_models):
    async def run(port):
        events = []
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(
                Synthesize(text="hi", voice=SynthesizeVoice(name="marius")).event()
            )
            while True:
                event = await client.read_event()
                events.append(event)
                if AudioStop.is_type(event.type):
                    return events

    events = asyncio.run(_with_server(run))
    start = AudioStart.from_event(events[0])
    chunks = [AudioChunk.from_event(e) for e in events if AudioChunk.is_type(e.type)]
    assert (start.rate, start.width, start.channels) == (24_000, 2, 1)
    assert sum(len(c.audio) for c in chunks) == 12_000 * 2
    assert fake_models["synthesize_pcm"] == [("hi", "marius", 1.0)]
