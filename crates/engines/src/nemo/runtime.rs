use std::collections::HashMap;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

const VERSION: &str = "0.3.0";
const RELEASES: &str = "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download";
const SHA256: &[(&str, &str)] = &[
    (
        "macos-aarch64-metal",
        "2b972ed8b5dba07492212acf8cb75cbf34ecb141198ffa1997febe84b7c4d9ed",
    ),
    (
        "macos-aarch64-cpu",
        "2c3a7a719b778daeb14f147e011891f16e4b2ac62388d8b8d8b365cc2eebdf15",
    ),
    (
        "linux-x86_64-cpu",
        "255f12b722ab15b2a38a51cf125d56e3fa97058b528f7e895b39d6a473deb06e",
    ),
    (
        "linux-x86_64-cuda",
        "eca00a1f67d3ca200ddba11dd71c4f3d67e044cc0939d17d073978e40b995917",
    ),
    (
        "linux-aarch64-cpu",
        "56858eaf50d19b05902c043f65d0057352bdc107ae380c41053bfbddfc204bf1",
    ),
];

/// A model file downloaded by the runtime.
pub struct ModelFile {
    /// Hugging Face repo, e.g. "nvidia/nemotron-speech-streaming-en-0.6b".
    pub repo: String,
    pub path: PathBuf,
}

/// A pinned NeMo-Speech.cpp release for this platform, downloaded and
/// checksum-verified on first use.
pub struct Runtime {
    dir: PathBuf,
    flavour: &'static str,
}

impl Runtime {
    pub fn ensure(root: &Path, want_gpu: bool) -> Result<Self> {
        let flavour = flavour(want_gpu)?;
        let name = format!("nemo-speech-{VERSION}-{flavour}");
        let dir = root.join(&name);
        if !dir.join("lib").is_dir() {
            fs::create_dir_all(root)?;
            install(root, &name, flavour).with_context(|| format!("installing {name}"))?;
        }
        Ok(Self { dir, flavour })
    }

    pub fn uses_gpu(&self) -> bool {
        !self.flavour.ends_with("-cpu")
    }

    pub fn library(&self, name: &str) -> PathBuf {
        let suffix = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        self.dir.join("lib").join(format!("lib{name}.{suffix}"))
    }

    /// Download a model with the runtime's CLI (cached after the first time)
    /// and return its files by role ("asr", "tts", "tokenizer", "codec").
    pub fn pull(&self, model: &str) -> Result<HashMap<String, ModelFile>> {
        let output = Command::new(self.dir.join("bin").join("nemo-speech"))
            .args(["pull", model])
            .output()
            .context("running nemo-speech pull")?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "pulling {model} failed ({}): {}",
                output.status,
                stderr.trim()
            );
        }
        let files: HashMap<_, _> = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| {
                let mut parts = line.split('\t');
                let (repo, role, path) = (parts.next()?, parts.next()?, parts.next()?);
                Some((
                    role.to_owned(),
                    ModelFile {
                        repo: repo.to_owned(),
                        path: PathBuf::from(path),
                    },
                ))
            })
            .collect();
        if files.is_empty() {
            bail!("nemo-speech pull {model} reported no files");
        }
        Ok(files)
    }
}

fn flavour(want_gpu: bool) -> Result<&'static str> {
    // The prebuilt x86 runtime uses AVX2/FMA and would crash with "illegal instruction".
    #[cfg(target_arch = "x86_64")]
    if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"))
    {
        bail!(
            "this CPU lacks AVX2/FMA, which the speech-to-text engine needs \
             (on a virtual machine, expose the host CPU, e.g. CPU type `host`)"
        );
    }
    Ok(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") if want_gpu => "macos-aarch64-metal",
        ("macos", "aarch64") => "macos-aarch64-cpu",
        ("linux", "x86_64") if want_gpu && on_path("nvidia-smi") => "linux-x86_64-cuda",
        ("linux", "x86_64") => "linux-x86_64-cpu",
        ("linux", "aarch64") => "linux-aarch64-cpu",
        (os, arch) => bail!("no speech runtime for {os} {arch}"),
    })
}

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(program).is_file()))
}

fn install(root: &Path, name: &str, flavour: &str) -> Result<()> {
    let expected = SHA256
        .iter()
        .find(|(f, _)| *f == flavour)
        .map(|(_, sha)| *sha)
        .context("no checksum")?;
    let url = format!("{RELEASES}/v{VERSION}/{name}.tar.gz");
    tracing::info!("downloading speech runtime {url}");
    let mut body = Vec::new();
    ureq::get(&url)
        .call()?
        .into_body()
        .into_reader()
        .read_to_end(&mut body)?;
    if hex::encode(Sha256::digest(&body)) != expected {
        bail!("checksum mismatch for {url}");
    }
    let staging = tempfile::tempdir_in(root)?;
    tar::Archive::new(flate2::read::GzDecoder::new(io::Cursor::new(body)))
        .unpack(staging.path())?;
    fs::rename(staging.path().join(name), root.join(name))?;
    Ok(())
}
