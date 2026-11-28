"""Speech-to-text via NVIDIA Parakeet TDT 0.6B v3 (NeMo).

Loaded once and shared process-wide. Expects an NVIDIA GPU when
stt_device == "cuda"; falls back cleanly to CPU (much slower).
Inference is serialised with a lock because concurrent transcribe calls
on one model instance aren't safe and would multiply peak VRAM.
"""

from __future__ import annotations

import tempfile
import threading
from functools import lru_cache

import numpy as np
import soundfile as sf

from app.config import get_settings

_DTYPES = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}

_load_lock = threading.Lock()
_infer_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load():
    import nemo.collections.asr as nemo_asr
    import torch

    settings = get_settings()
    # Load to CPU first, downcast, then move to GPU so peak VRAM stays low.
    model = nemo_asr.models.ASRModel.from_pretrained(
        model_name=settings.stt_model, map_location="cpu"
    )
    dtype = getattr(torch, _DTYPES[settings.stt_precision])
    if dtype != torch.float32:
        model = model.to(dtype)
    model = model.to(settings.stt_device)
    model.eval()
    return model


def _model():
    with _load_lock:
        return _load()


def is_loaded() -> bool:
    return _load.cache_info().currsize > 0


def warmup() -> None:
    _model()


def transcribe_file(path: str) -> str:
    """Transcribe an audio file already on disk. Returns text."""
    model = _model()
    with _infer_lock:
        result = model.transcribe([path])
    return _first_text(result)


def transcribe_pcm(pcm: np.ndarray, sample_rate: int) -> str:
    """Transcribe a mono float32 PCM buffer."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        sf.write(tmp.name, pcm, sample_rate, subtype="PCM_16")
        return transcribe_file(tmp.name)


def _first_text(result) -> str:
    # NeMo returns either a list[str] or list[Hypothesis] depending on version.
    item = result[0] if result else ""
    return getattr(item, "text", item) or ""
