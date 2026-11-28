# Build the memo binary, then ship it alone on a slim base. The speech engine
# runtime and models download on first start (cache them in volumes); the
# runtime's model downloader needs curl.
FROM rust:1-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p memo && cp target/release/memo /usr/local/bin/memo

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libssl3 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/bin/memo /usr/local/bin/memo
ENV MEMO_STT_DEVICE=gpu
EXPOSE 8000 10300
CMD ["memo"]
