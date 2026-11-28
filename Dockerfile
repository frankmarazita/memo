# Slim Python base, no CUDA image needed: TTS uses CPU-only torch, and the STT
# engine downloads its own CUDA build on first start (the NVIDIA driver is
# injected at runtime by nvidia-container-toolkit).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    MEMO_STT_DEVICE=gpu \
    MEMO_TTS_DEVICE=cpu

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 libgomp1 ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Cache mount keeps the uv cache OUT of the image layer (was ~5.8GB of bloat).
COPY pyproject.toml README.md uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project --locked

COPY app ./app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --locked

# Run the venv directly so container start doesn't re-sync / pull dev deps.
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000 10300
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
