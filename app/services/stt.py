"""Speech-to-text via NVIDIA NeMo-Speech.cpp (default: Nemotron Speech Streaming 0.6B, 8-bit).

The engine's C library is loaded in-process with ctypes. The pinned release
for this platform and the model are downloaded (and checksum-verified) on
first use. Runs on the GPU (Metal on Apple Silicon, CUDA on Linux) unless
stt_device is "cpu".

LiveTranscriber streams audio in small chunks (160 ms by default) and keeps
an append-only transcript; transcribe_pcm handles complete recordings.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import platform
import shutil
import tarfile
import tempfile
import threading
import urllib.request
import weakref
from ctypes import POINTER, byref, c_bool, c_char_p, c_float, c_int32, c_size_t, c_void_p
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.config import get_settings

STT_RATE = 16_000

RUNTIME_VERSION = "0.3.0"
RUNTIME_SHA256 = {
    "macos-aarch64-metal": "2b972ed8b5dba07492212acf8cb75cbf34ecb141198ffa1997febe84b7c4d9ed",
    "macos-aarch64-cpu": "2c3a7a719b778daeb14f147e011891f16e4b2ac62388d8b8d8b365cc2eebdf15",
    "linux-x86_64-cpu": "255f12b722ab15b2a38a51cf125d56e3fa97058b528f7e895b39d6a473deb06e",
    "linux-x86_64-cuda": "eca00a1f67d3ca200ddba11dd71c4f3d67e044cc0939d17d073978e40b995917",
    "linux-aarch64-cpu": "56858eaf50d19b05902c043f65d0057352bdc107ae380c41053bfbddfc204bf1",
}
_RELEASES = "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download"

_OK = 0
_load_lock = threading.Lock()
_open_streams: weakref.WeakSet[LiveTranscriber] = weakref.WeakSet()


class _Backend(ctypes.Structure):
    _fields_ = [("size", c_size_t), ("gpu", c_int32)]


class _Model(ctypes.Structure):
    _fields_ = [("size", c_size_t), ("path", c_char_p), ("name", c_char_p)]


class _Streaming(ctypes.Structure):
    _fields_ = [
        ("size", c_size_t),
        ("chunk_size", c_float),
        ("ctc_left_padding", c_float),
        ("ctc_right_padding", c_float),
        ("rnnt_right_context", c_int32),
    ]


class _Endpointing(ctypes.Structure):
    _fields_ = [
        ("size", c_size_t),
        ("enable", c_bool),
        ("vad_based", c_bool),
        ("stop_history_eou_ms", c_int32),
    ]


class _RecognizerConfig(ctypes.Structure):
    _fields_ = [
        ("size", c_size_t),
        ("backend", POINTER(_Backend)),
        ("model", POINTER(_Model)),
        ("streaming", POINTER(_Streaming)),
        ("decoder", c_void_p),
        ("vad", c_void_p),
        ("endpointing", POINTER(_Endpointing)),
        ("postproc", c_void_p),
        ("diar", c_void_p),
        ("batching", c_void_p),
        ("salm", c_void_p),
    ]


class _Options(ctypes.Structure):
    _fields_ = [
        ("size", c_size_t),
        ("request_id", c_char_p),
        ("language_code", c_char_p),
        ("interim_results", c_bool),
        ("enable_word_time_offsets", c_bool),
        ("enable_automatic_punctuation", c_bool),
        ("verbatim_transcripts", c_bool),
        ("profanity_filter", c_bool),
        ("stop_history_eou_ms", c_int32),
        ("speech_contexts", c_void_p),
        ("speech_context_count", c_size_t),
        ("max_alternatives", c_int32),
        ("enable_speaker_diarization", c_bool),
        ("max_speaker_count", c_int32),
    ]


def _sized(struct_type, **fields):
    value = struct_type(**fields)
    value.size = ctypes.sizeof(struct_type)
    return value


def _runtime_flavour() -> str:
    gpu = get_settings().stt_device != "cpu"
    system, machine = platform.system(), platform.machine().lower()
    if system == "Darwin" and machine == "arm64":
        return "macos-aarch64-metal" if gpu else "macos-aarch64-cpu"
    if system == "Linux" and machine in ("x86_64", "amd64"):
        return "linux-x86_64-cuda" if gpu and shutil.which("nvidia-smi") else "linux-x86_64-cpu"
    if system == "Linux" and machine in ("aarch64", "arm64"):
        return "linux-aarch64-cpu"
    raise RuntimeError(f"no speech runtime for {system} {machine}")


def _download(url: str, dest: Path, sha256: str) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as resp, dest.open("wb") as out:
        while chunk := resp.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"checksum mismatch for {url}")


def _runtime_dir(flavour: str) -> Path:
    name = f"nemo-speech-{RUNTIME_VERSION}-{flavour}"
    root = Path(get_settings().stt_runtime_dir).expanduser()
    target = root / name
    if (target / "lib").is_dir():
        return target
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / f"{name}.tar.gz"
        _download(f"{_RELEASES}/v{RUNTIME_VERSION}/{name}.tar.gz", archive, RUNTIME_SHA256[flavour])
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        Path(tmp, name).rename(target)
    return target


def _model_path() -> str:
    from huggingface_hub import hf_hub_download

    settings = get_settings()
    return hf_hub_download(settings.stt_model, settings.stt_model_file)


def _bind(lib: ctypes.CDLL) -> None:
    status, ptr = c_int32, c_void_p
    signatures = {
        "nemo_speech_asr_recognition_options_default": ([], _Options),
        "nemo_speech_asr_create": ([POINTER(_RecognizerConfig), POINTER(ptr)], status),
        "nemo_speech_asr_destroy": ([ptr], None),
        "nemo_speech_asr_recognize_f32": (
            [ptr, POINTER(_Options), POINTER(c_float), c_size_t, c_int32, POINTER(ptr)],
            status,
        ),
        "nemo_speech_asr_streaming_recognize": ([ptr, POINTER(_Options), POINTER(ptr)], status),
        "nemo_speech_asr_stream_push_f32": ([ptr, POINTER(c_float), c_size_t, c_int32], status),
        "nemo_speech_asr_stream_finish": ([ptr], status),
        "nemo_speech_asr_stream_next": ([ptr, POINTER(ptr)], status),
        "nemo_speech_asr_stream_close": ([ptr], None),
        "nemo_speech_asr_result_is_final": ([ptr], c_bool),
        "nemo_speech_asr_result_alternative_count": ([ptr], c_size_t),
        "nemo_speech_asr_result_transcript": ([ptr, c_size_t], c_char_p),
        "nemo_speech_asr_result_destroy": ([ptr], None),
        "nemo_speech_asr_last_error": ([], c_char_p),
    }
    for name, (args, restype) in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = restype


class _Engine:
    def __init__(self) -> None:
        settings = get_settings()
        flavour = _runtime_flavour()
        runtime = _runtime_dir(flavour)
        suffix = "dylib" if platform.system() == "Darwin" else "so"
        self.lib = ctypes.CDLL(str(runtime / "lib" / f"libnemo_speech_asr_c.{suffix}"))
        _bind(self.lib)
        self._model_path = _model_path().encode()
        backend = _sized(_Backend, gpu=-1 if flavour.endswith("-cpu") else 0)
        model = _sized(_Model, path=self._model_path, name=None)
        streaming = _sized(
            _Streaming,
            chunk_size=0.16,
            ctc_left_padding=1.92,
            ctc_right_padding=1.92,
            rnnt_right_context=settings.stt_right_context,
        )
        endpointing = _sized(_Endpointing, enable=False)
        config = _sized(
            _RecognizerConfig,
            backend=ctypes.pointer(backend),
            model=ctypes.pointer(model),
            streaming=ctypes.pointer(streaming),
            endpointing=ctypes.pointer(endpointing),
        )
        handle = c_void_p()
        self.check(self.lib.nemo_speech_asr_create(byref(config), byref(handle)))
        self.recognizer: c_void_p | None = handle
        # The Metal backend asserts if its device is torn down at process exit
        # while a recognizer still exists, so release everything first.
        atexit.register(self.shutdown)

    def shutdown(self) -> None:
        for stream in list(_open_streams):
            stream.close()
        if self.recognizer is not None:
            self.lib.nemo_speech_asr_destroy(self.recognizer)
            self.recognizer = None

    def check(self, status: int) -> None:
        if status != _OK:
            message = self.lib.nemo_speech_asr_last_error() or b"unknown error"
            raise RuntimeError(f"speech engine error {status}: {message.decode(errors='replace')}")

    def options(self, interim: bool) -> _Options:
        options = self.lib.nemo_speech_asr_recognition_options_default()
        options.interim_results = interim
        options.enable_automatic_punctuation = True
        # No inverse text normalisation: it can rewrite already-streamed words
        # ("twenty two" -> "22") in the final transcript.
        options.verbatim_transcripts = True
        return options

    def take(self, result: c_void_p) -> tuple[str, bool]:
        """Read and free a result: (transcript, is_final)."""
        try:
            text = ""
            if self.lib.nemo_speech_asr_result_alternative_count(result):
                raw = self.lib.nemo_speech_asr_result_transcript(result, 0)
                text = raw.decode() if raw else ""
            return text, bool(self.lib.nemo_speech_asr_result_is_final(result))
        finally:
            self.lib.nemo_speech_asr_result_destroy(result)


@lru_cache(maxsize=1)
def _load() -> _Engine:
    return _Engine()


def _engine() -> _Engine:
    with _load_lock:
        return _load()


def is_loaded() -> bool:
    return _load.cache_info().currsize > 0


def warmup() -> None:
    _engine()


def _as_f32(pcm: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(pcm, dtype=np.float32)


def transcribe_pcm(pcm: np.ndarray, sample_rate: int) -> str:
    """Transcribe a complete mono float32 recording at any rate from 8-96 kHz."""
    engine = _engine()
    samples = _as_f32(pcm)
    options = engine.options(interim=False)
    result = c_void_p()
    engine.check(
        engine.lib.nemo_speech_asr_recognize_f32(
            engine.recognizer,
            byref(options),
            samples.ctypes.data_as(POINTER(c_float)),
            samples.size,
            sample_rate,
            byref(result),
        )
    )
    return engine.take(result)[0].strip() if result else ""


class LiveTranscriber:
    """Incremental transcription of one mono stream at a fixed rate (8-96 kHz).

    Drive each instance from one caller at a time; the engine itself is
    shared and safe to use from several streams at once.
    """

    def __init__(self, sample_rate: int = STT_RATE) -> None:
        self._engine = _engine()
        self._rate = sample_rate
        stream = c_void_p()
        options = self._engine.options(interim=True)
        self._engine.check(
            self._engine.lib.nemo_speech_asr_streaming_recognize(
                self._engine.recognizer, byref(options), byref(stream)
            )
        )
        self._stream: c_void_p | None = stream
        _open_streams.add(self)
        self._finals: list[str] = []
        self._interim = ""
        self.text = ""

    def feed(self, pcm: np.ndarray) -> str:
        """Add mono float32 PCM; returns the transcript so far."""
        samples = _as_f32(pcm)
        if samples.size and self._stream is not None:
            self._engine.check(
                self._engine.lib.nemo_speech_asr_stream_push_f32(
                    self._stream, samples.ctypes.data_as(POINTER(c_float)), samples.size, self._rate
                )
            )
            self._drain()
        return self.text

    def finish(self) -> str:
        """Flush the remaining audio; returns the final transcript."""
        if self._stream is not None:
            try:
                self._engine.check(self._engine.lib.nemo_speech_asr_stream_finish(self._stream))
                self._drain()
            finally:
                self.close()
        return self.text

    def close(self) -> None:
        if self._stream is not None:
            self._engine.lib.nemo_speech_asr_stream_close(self._stream)
            self._stream = None

    def __del__(self) -> None:
        self.close()

    def _drain(self) -> None:
        lib = self._engine.lib
        while True:
            result = c_void_p()
            self._engine.check(lib.nemo_speech_asr_stream_next(self._stream, byref(result)))
            if not result:
                break
            text, final = self._engine.take(result)
            if final:
                self._finals.append(text.strip())
                self._interim = ""
            else:
                self._interim = text.strip()
        self.text = " ".join(part for part in [*self._finals, self._interim] if part)
