"""Speech-to-text via NVIDIA NeMo (default: Nemotron Speech Streaming 0.6B).

Loaded once and shared process-wide. Expects an NVIDIA GPU when
stt_device == "cuda"; falls back cleanly to CPU (much slower).
Inference is serialised with a lock because concurrent calls on one model
instance aren't safe and would multiply peak memory.

Cache-aware streaming models also support LiveTranscriber, which turns
audio into text incrementally as it arrives. Whole-file transcription
uses the same attention context, so both paths give the same result.
"""

from __future__ import annotations

import copy
import inspect
import tempfile
import threading
from functools import lru_cache

import numpy as np
import soundfile as sf

from app.config import get_settings

STT_RATE = 16_000

_DTYPES = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}

# Frames recomputed before the first new frame when extending features, so the
# STFT's zero padding and pre-emphasis at the window start never leak into
# frames we keep.
_FEATURE_MARGIN = 10

_load_lock = threading.Lock()
_infer_lock = threading.Lock()


def _is_cache_aware(model) -> bool:
    return model.cfg.encoder.get("att_context_style") == "chunked_limited"


@lru_cache(maxsize=1)
def _load():
    import nemo.collections.asr as nemo_asr
    import torch

    settings = get_settings()
    # Load to CPU first, downcast, then move to GPU so peak VRAM stays low.
    model = nemo_asr.models.ASRModel.from_pretrained(
        model_name=settings.stt_model, map_location="cpu"
    )
    if _is_cache_aware(model):
        model.encoder.set_default_att_context_size(list(settings.stt_att_context_size))
        model.encoder.setup_streaming_params()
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


def supports_live() -> bool:
    return _is_cache_aware(_model())


def live_transcriber() -> LiveTranscriber | None:
    """A new LiveTranscriber, or None if the loaded model can't stream."""
    return LiveTranscriber() if supports_live() else None


def transcribe_file(path: str) -> str:
    """Transcribe an audio file already on disk. Returns text."""
    model = _model()
    with _infer_lock:
        try:
            result = model.transcribe([path])
        finally:
            # NeMo's transcribe() returns with the model in training mode, which
            # would enable dropout and batch-norm updates for later streaming steps.
            model.eval()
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


def _pick(value, first: bool):
    """Streaming config values are either ints or [first_chunk, later_chunks]."""
    if isinstance(value, (list, tuple)):
        return value[0 if first else 1]
    return value


@lru_cache(maxsize=1)
def _live_preprocessor():
    from omegaconf import OmegaConf

    model = _model()
    cfg = copy.deepcopy(model._cfg.preprocessor)
    if cfg.get("normalize") not in (None, "NA", "None"):
        raise RuntimeError("live transcription needs a model without per-utterance normalisation")
    OmegaConf.set_struct(cfg, False)
    cfg.dither = 0.0
    cfg.pad_to = 0
    return model.from_config_dict(cfg).to(next(model.parameters()).device).eval()


class LiveTranscriber:
    """Incremental transcription of one 16 kHz mono stream with a cache-aware model.

    Not thread-safe: drive each instance from one caller at a time. Model steps
    take the shared inference lock, so instances can interleave safely.
    """

    def __init__(self) -> None:
        import torch

        self._torch = torch
        self._model = _model()
        if not _is_cache_aware(self._model):
            raise RuntimeError(f"{get_settings().stt_model} doesn't support live transcription")
        self._pre = _live_preprocessor()
        featurizer = self._pre.featurizer
        self._hop = featurizer.hop_length
        self._half_window = featurizer.n_fft // 2
        encoder = self._model.encoder
        self._cfg = encoder.streaming_cfg
        sampling = getattr(encoder.pre_encode, "get_sampling_frames", None)
        self._sampling_frames = sampling() if sampling else None
        param = next(self._model.parameters())
        self._device, self._dtype = param.device, param.dtype

        self._audio = np.zeros(0, dtype=np.float32)
        self._audio_offset = 0
        self._feats = torch.zeros((1, encoder._feat_in, 0), device=self._device)
        self._idx = 0
        self._step = 0
        cache_kwargs = {"batch_size": 1}
        if "dtype" in inspect.signature(encoder.get_initial_cache_state).parameters:
            cache_kwargs["dtype"] = self._dtype
        self._cache = encoder.get_initial_cache_state(**cache_kwargs)
        self._hyp = None
        self._pred_out = None
        self.text = ""

    def feed(self, pcm: np.ndarray) -> str:
        """Add mono float32 PCM at 16 kHz; returns the transcript so far."""
        self._audio = np.concatenate([self._audio, pcm.astype(np.float32, copy=False)])
        self._extend_features(final=False)
        while self._feats.size(-1) >= self._idx + self._chunk_size():
            self._run_chunk(last=False)
        return self.text

    def finish(self) -> str:
        """Flush the remaining audio; returns the final transcript."""
        self._extend_features(final=True)
        while self._idx < self._feats.size(-1):
            last = self._idx + _pick(self._cfg.shift_size, self._idx == 0) >= self._feats.size(-1)
            if not self._run_chunk(last=last):
                break
        return self.text

    def _chunk_size(self) -> int:
        return _pick(self._cfg.chunk_size, self._idx == 0)

    def _extend_features(self, final: bool) -> None:
        total = self._audio_offset + self._audio.size
        if final:
            target = total // self._hop + 1
        elif total >= self._half_window:
            target = (total - self._half_window) // self._hop + 1
        else:
            return
        have = self._feats.size(-1)
        if target <= have or (not final and target < self._idx + self._chunk_size()):
            return

        start_frame = max(0, have - _FEATURE_MARGIN)
        window = self._audio[start_frame * self._hop - self._audio_offset :]
        torch = self._torch
        with torch.inference_mode():
            signal = torch.from_numpy(window).unsqueeze(0).to(self._device)
            length = torch.tensor([window.size], device=self._device)
            feats, _ = self._pre(input_signal=signal, length=length)
        new = feats[:, :, have - start_frame : target - start_frame].float()
        self._feats = torch.cat([self._feats, new], dim=-1)

        keep_from = max(0, target - _FEATURE_MARGIN) * self._hop
        if (drop := keep_from - self._audio_offset) > 0:
            self._audio = self._audio[drop:]
            self._audio_offset += drop

    def _run_chunk(self, last: bool) -> bool:
        torch = self._torch
        first = self._idx == 0
        chunk = self._feats[:, :, self._idx : self._idx + _pick(self._cfg.chunk_size, first)]
        min_frames = _pick(self._sampling_frames, first) if self._sampling_frames else 0
        if chunk.size(-1) < min_frames:
            self._idx = self._feats.size(-1)
            return False

        pre_size = _pick(self._cfg.pre_encode_cache_size, first)
        if first:
            cache_pre = self._feats.new_zeros((1, self._feats.size(1), pre_size))
        else:
            cache_pre = self._feats[:, :, max(0, self._idx - pre_size) : self._idx]
            if (missing := pre_size - cache_pre.size(-1)) > 0:
                pad = self._feats.new_zeros((1, self._feats.size(1), missing))
                cache_pre = torch.cat([pad, cache_pre], dim=-1)
        signal = torch.cat([cache_pre, chunk], dim=-1).to(self._dtype)
        length = torch.tensor([signal.size(-1)], device=self._device)

        with _infer_lock, torch.inference_mode():
            if self._model.training:
                self._model.eval()
            self._pred_out, texts, c1, c2, c3, self._hyp = self._model.conformer_stream_step(
                processed_signal=signal,
                processed_signal_length=length,
                cache_last_channel=self._cache[0],
                cache_last_time=self._cache[1],
                cache_last_channel_len=self._cache[2],
                keep_all_outputs=last,
                previous_hypotheses=self._hyp,
                previous_pred_out=self._pred_out,
                drop_extra_pre_encoded=0 if self._step == 0 else self._cfg.drop_extra_pre_encoded,
                return_transcription=True,
            )
        self._cache = (c1, c2, c3)
        self.text = _first_text(texts)
        self._idx += _pick(self._cfg.shift_size, first)
        self._step += 1
        return True
