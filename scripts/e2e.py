# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx", "numpy", "soundfile", "websockets", "wyoming"]
# ///
"""End-to-end check of a running memo: every HTTP, WebSocket and Wyoming flow.

    uv run scripts/e2e.py http://localhost:8000 10300
"""
import asyncio, io, json, sys, time
import httpx, numpy as np, soundfile as sf, websockets
from wyoming.client import AsyncTcpClient
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.asr import Transcribe, Transcript
from wyoming.info import Describe, Info
from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop, SynthesizeStopped, SynthesizeVoice
HTTP, WY = sys.argv[1], int(sys.argv[2])
WS = HTTP.replace("http", "ws")
TEXT = "Turn on the kitchen lights. It is twenty two degrees inside."
results = []
def check(name, ok, detail=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
async def main():
    async with httpx.AsyncClient(timeout=180) as h:
        r = await h.get(f"{HTTP}/health"); check("GET /health", r.json() == {"status": "ok", "models": {"stt": True, "tts": True}}, r.text)
        r = await h.get(f"{HTTP}/"); check("GET / playground", r.status_code == 200 and "<html" in r.text.lower())
        # memo-bot's calls
        t = time.perf_counter(); r = await h.post(f"{HTTP}/tts", json={"text": TEXT, "voice": None, "speed": 1.0})
        wav = r.content; pcm, rate = sf.read(io.BytesIO(wav), dtype="float32")
        check("POST /tts (memo-bot)", r.headers["content-type"] == "audio/wav" and pcm.size / rate > 2, f"{pcm.size/rate:.1f}s @ {rate}Hz in {time.perf_counter()-t:.1f}s")
        # Separate generations vary in length, so only check it's clearly faster.
        r = await h.post(f"{HTTP}/tts", json={"text": TEXT, "speed": 1.5}); fast = sf.info(io.BytesIO(r.content)).duration
        check("POST /tts speed 1.5", 0.45 < fast / (pcm.size / rate) < 0.9, f"{fast:.1f}s vs {pcm.size/rate:.1f}s")
        r = await h.post(f"{HTTP}/tts", json={"text": "hi", "voice": "nobody"}); check("POST /tts unknown voice -> 400", r.status_code == 400 and "detail" in r.json(), r.text)
        r = await h.post(f"{HTTP}/stt", files={"file": ("utterance.wav", wav, "audio/wav")}); text = r.json().get("text", "")
        check("POST /stt (memo-bot)", "kitchen" in text.lower(), text)
        r = await h.post(f"{HTTP}/stt", files={"file": ("a.wav", b"not audio", "audio/wav")}); check("POST /stt garbage -> 400", r.status_code == 400 and r.json() == {"detail": "Could not decode the uploaded audio file."}, r.text)
        # OpenAI
        r = await h.get(f"{HTTP}/v1/models"); ids = [m["id"] for m in r.json()["data"]]; check("GET /v1/models", len(ids) == 2 and ids[0] == "nemotron-speech-streaming-en-0.6b", str(ids))
        for fmt, media in [("mp3", "audio/mpeg"), ("flac", "audio/flac"), ("wav", "audio/wav"), ("pcm", "audio/pcm"), ("opus", "audio/ogg")]:
            r = await h.post(f"{HTTP}/v1/audio/speech", json={"model": "tts-1", "input": "Hello there.", "voice": "nova", "response_format": fmt})
            ok = r.status_code == 200 and r.headers["content-type"] == media and len(r.content) > 100
            if ok and fmt not in ("pcm",): ok = sf.info(io.BytesIO(r.content)).duration > 0.3
            check(f"POST /v1/audio/speech {fmt}", ok, f"{r.status_code} {len(r.content)}B")
        r = await h.post(f"{HTTP}/v1/audio/speech", json={"input": "hi"}); check("speech defaults to mp3", r.headers.get("content-type") == "audio/mpeg")
        for body, param in [({"input": ""}, "input"), ({"input": "hi", "voice": "nobody"}, "voice"), ({"input": "hi", "response_format": "aac"}, "response_format"), ({"input": "hi", "speed": 9}, "speed")]:
            r = await h.post(f"{HTTP}/v1/audio/speech", json=body); e = r.json().get("error", {})
            check(f"speech rejects bad {param}", r.status_code == 400 and e.get("param") == param and e.get("type") == "invalid_request_error", r.text[:120])
        for fmt in ("json", "text", "verbose_json"):
            r = await h.post(f"{HTTP}/v1/audio/transcriptions", files={"file": ("a.wav", wav, "audio/wav")}, data={"model": "whisper-1", "response_format": fmt})
            body = r.text if fmt == "text" else r.json()
            ok = r.status_code == 200 and "kitchen" in (body if fmt == "text" else body["text"]).lower()
            if fmt == "verbose_json": ok = ok and abs(body["duration"] - pcm.size / rate) < 0.1 and body["segments"] == []
            check(f"POST /v1/audio/transcriptions {fmt}", ok, (body if fmt == "text" else json.dumps(body))[:90])
        r = await h.post(f"{HTTP}/v1/audio/transcriptions", files={"file": ("a.wav", wav, "audio/wav")}, data={"response_format": "srt"})
        check("transcriptions rejects srt", r.status_code == 400 and r.json()["error"]["param"] == "response_format")
        r = await h.post(f"{HTTP}/v1/audio/transcriptions", files={"file": ("a.wav", b"junk", "audio/wav")})
        check("transcriptions rejects garbage", r.status_code == 400 and r.json()["error"]["param"] == "file")
    # /stt/live at the TTS rate, paced in real time
    pcm16 = (np.clip(pcm, -1, 1) * 32767).astype("<i2")
    async with websockets.connect(f"{WS}/stt/live", max_size=None) as ws:
        await ws.send(json.dumps({"sample_rate": rate})); partials = []; prev = ""; non_append = 0
        async def send():
            t0 = time.perf_counter(); step = rate // 50
            for i in range(0, pcm16.size, step):
                await ws.send(pcm16[i:i+step].tobytes()); await asyncio.sleep(max(0, t0 + (i + step) / rate - time.perf_counter()))
            send.done = time.perf_counter(); await ws.send("done")
        task = asyncio.create_task(send()); final = None
        async for m in ws:
            e = json.loads(m)
            if e["type"] == "partial":
                partials.append(e["text"]); non_append += not e["text"].startswith(prev); prev = e["text"]
            elif e["type"] == "final": final = e["text"]; lag = time.perf_counter() - send.done; break
        await task
    check("WS /stt/live", final and "kitchen" in final.lower() and non_append == 0 and len(partials) > 3, f"{len(partials)} partials, final {lag*1000:.0f}ms after done")
    async with websockets.connect(f"{WS}/stt/live") as ws:
        await ws.send(b"\x00"); e = json.loads(await ws.recv()); check("WS /stt/live odd frame -> error", e == {"type": "error", "message": "frames must be PCM16"})
    # /tts/stream (smoke.py protocol)
    async with websockets.connect(f"{WS}/tts/stream", max_size=None) as ws:
        await ws.send(json.dumps({"text": TEXT})); start = json.loads(await ws.recv()); n = 0; total = 0
        t0 = time.perf_counter(); first = None
        async for m in ws:
            if isinstance(m, bytes): n += 1; total += len(m); first = first or time.perf_counter() - t0
            elif json.loads(m)["event"] == "end": break
        check("WS /tts/stream", start["event"] == "start" and n > 0 and total % 4 == 0, f"{n} chunks, {total/4/start['sample_rate']:.1f}s, first chunk {first*1000:.0f}ms")
    # Wyoming
    async with AsyncTcpClient("127.0.0.1", WY) as c:
        await c.write_event(Describe().event()); info = Info.from_event(await c.read_event())
        check("wyoming describe", info.asr[0].models[0].name == "nvidia/nemotron-speech-streaming-en-0.6b" and len(info.tts[0].voices) > 0 and info.tts[0].supports_synthesize_streaming, f"{len(info.tts[0].voices)} voices")
    pcm16k = pcm16
    async with AsyncTcpClient("127.0.0.1", WY) as c:
        await c.write_event(Transcribe(language="en").event()); await c.write_event(AudioStart(rate=rate, width=2, channels=1).event())
        t0 = time.perf_counter()
        for i in range(0, pcm16k.size, 1024):
            await c.write_event(AudioChunk(rate=rate, width=2, channels=1, audio=pcm16k[i:i+1024].tobytes()).event())
            await asyncio.sleep(max(0, t0 + (i + 1024) / rate - time.perf_counter()))
        t = time.perf_counter(); await c.write_event(AudioStop().event()); tr = Transcript.from_event(await c.read_event())
        check("wyoming stt", "kitchen" in tr.text.lower(), f"{(time.perf_counter()-t)*1000:.0f}ms after stop: {tr.text}")
    async with AsyncTcpClient("127.0.0.1", WY) as c:
        await c.write_event(Synthesize(text="Lights on.", voice=SynthesizeVoice(name=info.tts[0].voices[-1].name)).event()); kinds = []
        while True:
            ev = await c.read_event(); kinds.append(ev.type)
            if AudioStop.is_type(ev.type): break
        check("wyoming tts", kinds[0] == "audio-start" and kinds.count("audio-chunk") > 0, f"{kinds.count('audio-chunk')} chunks")
    async with AsyncTcpClient("127.0.0.1", WY) as c:
        await c.write_event(SynthesizeStart().event())
        for part in ["Hello there. How ", "are you? I am", " fine"]: await c.write_event(SynthesizeChunk(text=part).event())
        await c.write_event(Synthesize(text="Hello there. How are you? I am fine").event()); await c.write_event(SynthesizeStop().event()); kinds = []
        while True:
            ev = await c.read_event(); kinds.append(ev.type)
            if SynthesizeStopped.is_type(ev.type): break
        check("wyoming streaming tts", kinds.count("audio-start") == 1 and kinds[-2:] == ["audio-stop", "synthesize-stopped"] and kinds.count("audio-chunk") > 0, f"{kinds.count('audio-chunk')} chunks")
    print(f"\n{sum(results)}/{len(results)} passed")
asyncio.run(main())
