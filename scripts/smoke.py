"""Smoke test for all four memo endpoints: HTTP + WebSocket, STT + TTS.

Run against a running server (default http://localhost:8000):

    uv run python scripts/smoke.py
    uv run python scripts/smoke.py --base http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json

import httpx
import websockets

TEXT = "The quick brown fox jumps over the lazy dog."


def ok(msg: str) -> None:
    print(f"  \033[32m✓\033[0m {msg}")


def info(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m")


async def http_tts(base: str) -> bytes:
    info("POST /tts  (HTTP text -> WAV)")
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(f"{base}/tts", json={"text": TEXT})
        r.raise_for_status()
        assert r.content[:4] == b"RIFF", "not a WAV"
        ok(f"got {len(r.content)} bytes of WAV")
        return r.content


async def http_stt(base: str, wav: bytes) -> str:
    info("POST /stt  (HTTP WAV -> text)")
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(f"{base}/stt", files={"file": ("clip.wav", wav, "audio/wav")})
        r.raise_for_status()
        text = r.json()["text"]
        ok(f"transcript: {text!r}")
        return text


async def ws_tts(base: str) -> tuple[list[bytes], int]:
    info("WS /tts/stream  (streamed PCM)")
    url = base.replace("http", "ws", 1) + "/tts/stream"
    chunks: list[bytes] = []
    sample_rate = 0
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"text": TEXT}))
        async for msg in ws:
            if isinstance(msg, bytes):
                chunks.append(msg)
            else:
                event = json.loads(msg)
                if event["event"] == "start":
                    sample_rate = event["sample_rate"]
                elif event["event"] == "end":
                    break
    total = sum(len(c) for c in chunks)
    ok(f"{len(chunks)} chunks, {total} bytes PCM @ {sample_rate}Hz")
    return chunks, sample_rate


async def ws_stt(base: str, pcm_chunks: list[bytes], sample_rate: int) -> str:
    info("WS /stt/stream  (streamed PCM -> live text)")
    url = base.replace("http", "ws", 1) + "/stt/stream"
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"sample_rate": sample_rate}))
        half = len(pcm_chunks) // 2
        for c in pcm_chunks[:half]:
            await ws.send(c)
        await ws.send("partial")
        partial = json.loads(await ws.recv())
        assert partial["final"] is False
        ok(f"partial: {partial['text']!r}")
        for c in pcm_chunks[half:]:
            await ws.send(c)
        await ws.send("done")
        final = json.loads(await ws.recv())
        assert final["final"] is True
    ok(f"final:   {final['text']!r}")
    return final["text"]


async def main(base: str) -> None:
    wav = await http_tts(base)
    await http_stt(base, wav)
    pcm_chunks, sr = await ws_tts(base)
    await ws_stt(base, pcm_chunks, sr)
    print("\n\033[32mAll four endpoints responded.\033[0m")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://localhost:8000")
    args = p.parse_args()
    asyncio.run(main(args.base))
