mod config;

use std::io::IsTerminal;
use std::sync::Arc;

use anyhow::{Context, Result};
use config::Config;
use memo_core::{Engines, Lazy, SpeechToText, TextToSpeech};
use memo_engines::nemo::{NemoStt, Runtime};
use memo_engines::pocket::PocketTts;
use memo_http::AppState;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;

const HELP: &str = concat!(
    "memo ",
    env!("CARGO_PKG_VERSION"),
    " - self-hosted voice server: live speech-to-text and text-to-speech\n\n",
    "Usage: memo [--help | --version]\n\n",
    "Serves HTTP/WebSocket (incl. an OpenAI-compatible API) and Wyoming for Home Assistant.\n",
    "Configure with environment variables:\n",
    "  MEMO_HOST, MEMO_PORT                  HTTP listener (0.0.0.0, 8000)\n",
    "  MEMO_WYOMING_HOST, MEMO_WYOMING_PORT  Wyoming listener (0.0.0.0, 10300; port 0 disables)\n",
    "  MEMO_STT_DEVICE                       gpu or cpu (gpu; falls back to cpu)\n",
    "  MEMO_STT_MODEL                        speech-to-text model (nvidia/nemotron-speech-streaming-en-0.6b)\n",
    "  MEMO_STT_RIGHT_CONTEXT                live chunk size in 80 ms frames (1 = 160 ms)\n",
    "  MEMO_STT_MAX_SECONDS                  longest live stream (300)\n",
    "  MEMO_STT_RUNTIME_DIR                  speech engine download dir (~/.cache/memo)\n",
    "  MEMO_TTS_QUANTIZE                     8-bit text-to-speech weights, faster (true)\n",
    "  MEMO_LAZY_LOAD                        load models on first request (false)\n",
    "  RUST_LOG                              log filter (info)\n",
);

#[tokio::main]
async fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        None => {}
        Some("-h" | "--help") => {
            print!("{HELP}");
            return Ok(());
        }
        Some("-V" | "--version") => {
            println!("memo {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some(other) => anyhow::bail!("unknown argument {other:?}; see memo --help"),
    }
    #[cfg(target_arch = "x86_64")]
    if !has_avx2_fma() {
        anyhow::bail!(
            "this CPU lacks AVX2/FMA, which memo needs \
             (on a virtual machine, expose the host CPU, e.g. CPU type `host`)"
        );
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                EnvFilter::new("info,symphonia_core=off,symphonia_bundle_mp3=off")
            }),
        )
        .with_ansi(std::io::stderr().is_terminal())
        .init();
    let config = Config::from_env()?;
    let engines = Arc::new(engines(&config));

    let warmup = (!config.lazy_load).then(|| {
        let engines = engines.clone();
        std::thread::spawn(move || warm_up(&engines))
    });

    let (stop, stopped) = watch::channel(false);
    tokio::spawn(async move {
        shutdown_signal().await;
        let _ = stop.send(true);
    });
    let until_stopped = |mut rx: watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|&stop| stop).await;
    };

    let wyoming = if config.wyoming_port == 0 {
        None
    } else {
        let addr = (config.wyoming_host.as_str(), config.wyoming_port);
        let listener = TcpListener::bind(addr)
            .await
            .with_context(|| format!("binding Wyoming {addr:?}"))?;
        tracing::info!("Wyoming server listening on {}", listener.local_addr()?);
        Some(tokio::spawn(memo_wyoming::serve(
            listener,
            engines.clone(),
            until_stopped(stopped.clone()),
        )))
    };

    let addr = (config.host.as_str(), config.port);
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("binding HTTP {addr:?}"))?;
    tracing::info!("HTTP server listening on {}", listener.local_addr()?);
    let state = AppState {
        engines: engines.clone(),
        max_live_seconds: config.stt_max_seconds,
    };
    axum::serve(listener, memo_http::router(state))
        .with_graceful_shutdown(until_stopped(stopped))
        .await?;

    if let Some(wyoming) = wyoming {
        let _ = wyoming.await;
    }
    if let Some(warmup) = warmup {
        let _ = warmup.join();
    }
    // The Metal backend asserts if its device is torn down at process exit while
    // an engine still exists, so release the engines before main returns.
    match Arc::try_unwrap(engines) {
        Ok(engines) => drop(engines),
        Err(_) => tracing::warn!("engines still in use at shutdown"),
    }
    Ok(())
}

fn engines(config: &Config) -> Engines {
    let runtime_dir = config.runtime_dir.clone();
    let gpu = config.stt_gpu;
    let runtime = Arc::new(Lazy::new(move || {
        Ok(Arc::new(Runtime::ensure(&runtime_dir, gpu)?))
    }));

    let (stt_runtime, model, right_context) = (
        runtime.clone(),
        config.stt_model.clone(),
        config.stt_right_context,
    );
    let languages = config.stt_languages.clone();
    let stt = Lazy::new(move || {
        let runtime = stt_runtime.get()?;
        let stt = NemoStt::new(&runtime, &model, right_context, languages.clone())?;
        Ok(Arc::new(stt) as Arc<dyn SpeechToText>)
    });

    let quantize = config.tts_quantize;
    let tts = Lazy::new(move || Ok(Arc::new(PocketTts::new(quantize)?) as Arc<dyn TextToSpeech>));
    Engines { stt, tts }
}

/// Load both engines in the background. Sequential: they share a first-time
/// runtime download.
fn warm_up(engines: &Engines) {
    for (name, result) in [
        ("stt", engines.stt.get().map(drop)),
        ("tts", engines.tts.get().map(drop)),
    ] {
        match result {
            Ok(()) => tracing::info!("{name} model ready"),
            Err(e) => tracing::error!("{name} warmup failed; will retry on first request: {e:#}"),
        }
    }
}

/// Asks CPUID directly: `is_x86_feature_detected!` is always true in builds that
/// enable AVX2, which is exactly when an unsupported CPU would crash instead.
#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    if __cpuid(0).eax < 7 {
        return false;
    }
    let fma = __cpuid(1).ecx & (1 << 12) != 0;
    let avx2 = __cpuid_count(7, 0).ebx & (1 << 5) != 0;
    fma && avx2
}

async fn shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("SIGTERM handler");
        tokio::select! {
            _ = ctrl_c => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    let _ = ctrl_c.await;
}
