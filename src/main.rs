//! Pure-Rust local speech enhancement CLI powered by Candle (Metal / CUDA / Accelerate / CPU).

pub mod audio;
pub mod master;
pub mod model;
pub mod runtime;
pub mod settings;
pub mod weights;

use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, ValueEnum, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Full,
    Resemble,
}

#[derive(Clone, Debug, Parser)]
#[command(
    name = "crisp",
    version,
    about = "Pure-Rust local speech enhancement powered by Candle (Metal/CUDA/Accelerate/CPU)"
)]
pub struct Cli {
    #[arg(required_unless_present_any = ["doctor", "batch"])]
    pub input: Option<PathBuf>,
    pub output: Option<PathBuf>,
    /// Full (enhancement + pure-Rust mastering, default) or Resemble (isolated timing-preserving restoration)
    #[arg(long, value_enum)]
    pub mode: Option<Mode>,
    /// Read-only path/config inspection; never loads models or creates config
    #[arg(long)]
    pub doctor: bool,
    /// Versioned crisp/v1 JSON stdout; live status stays on stderr
    #[arg(long)]
    pub json: bool,
    /// Suppress live status progress on stderr
    #[arg(long, short = 'q')]
    pub quiet: bool,
    /// Explicit TOML profile (above environment/local/global config)
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Model home directory (defaults to ~/tools/CrispVoice; looks for models/enhancer_stage2)
    #[arg(long)]
    pub home: Option<PathBuf>,
    /// Official enhancer_stage2 weights directory
    #[arg(long)]
    pub weights: Option<PathBuf>,
    /// Batch manifest: JSON array or {"files": [...]} of {input, output?}; one model load, streaming NDJSON
    #[arg(long)]
    pub batch: Option<PathBuf>,
    /// Compute device: auto (metal > single cuda > cpu), cpu, metal/mps, cuda, cuda:N
    #[arg(long)]
    pub device: Option<String>,
    /// CFM solver evaluations (1..128, default 64)
    #[arg(long)]
    pub nfe: Option<u32>,
    /// Denoiser conditioning strength (0..1; default 0.5 resemble, 0.4 full)
    #[arg(long)]
    pub strength: Option<f64>,
    /// CFM prior temperature (0..1, default 0.5; lower = less generative drift)
    #[arg(long)]
    pub tau: Option<f64>,
    /// Deterministic RNG seed (default 4931)
    #[arg(long)]
    pub seed: Option<u32>,
    /// CPU thread hint (default 4)
    #[arg(long)]
    pub threads: Option<u32>,
    /// Chunk duration in seconds (default 30)
    #[arg(long)]
    pub chunk_seconds: Option<f64>,
    /// Non-generative UNet denoiser only (skips CFM; recommended for archival/narrowband audio)
    #[arg(long)]
    pub denoise_only: bool,
    /// Process only the first N seconds for quick A/B checks
    #[arg(long)]
    pub preview: Option<u32>,
    /// Blend ratio of non-generative denoised voice in full mode (0..1, default 0.25)
    #[arg(long)]
    pub blend: Option<f64>,
    /// Skip broadcast EQ/compression/loudness mastering in full mode
    #[arg(long)]
    pub no_master: bool,
    /// Mastering preset in full mode: podcast (default) or natural
    #[arg(long)]
    pub preset: Option<String>,
}

#[derive(Debug)]
pub struct Error {
    pub code: String,
    pub message: String,
}

impl Error {
    pub fn new(code: &str, message: impl ToString) -> Self {
        Self {
            code: code.to_owned(),
            message: message.to_string(),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

fn execute(cli: &Cli) -> Result<Value> {
    let settings = settings::Settings::load(cli)?;
    if cli.doctor {
        return Ok(settings.inspect());
    }
    runtime::validate(cli, &settings)?;
    settings::initialize_if_missing(cli)?;
    runtime::run(cli, &settings)
}

fn main() -> std::process::ExitCode {
    let machine = std::env::args_os().any(|a| a == "--json");
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) if !e.use_stderr() => {
            let _ = e.print();
            return std::process::ExitCode::SUCCESS;
        }
        Err(e) => return failure(Error::new("invalid_arguments", e), machine),
    };
    if cli.batch.is_some() && !cli.doctor {
        return batch_flow(&cli);
    }
    match execute(&cli) {
        Ok(value) => {
            if cli.json || cli.doctor {
                println!("{value}");
            } else {
                println!("wrote: {}", value["output"].as_str().unwrap_or(""));
            }
            std::process::ExitCode::SUCCESS
        }
        Err(e) => failure(e, cli.json),
    }
}

fn batch_flow(cli: &Cli) -> std::process::ExitCode {
    let mut cli = cli.clone();
    if cli.mode.is_none() {
        cli.mode = Some(Mode::Resemble);
    }
    let run = |cli: &Cli| -> crate::Result<bool> {
        let settings = settings::Settings::load(cli)?;
        runtime::validate(cli, &settings)?;
        settings::initialize_if_missing(cli)?;
        runtime::run_batch(cli, &settings)
    };
    match run(&cli) {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::from(2),
        Err(e) => failure(e, cli.json),
    }
}

fn failure(error: Error, machine: bool) -> std::process::ExitCode {
    if machine {
        println!(
            "{}",
            json!({
                "schema": "crisp/v1",
                "ok": false,
                "error": { "code": error.code, "message": error.message }
            })
        );
    } else {
        eprintln!("error [{}]: {}", error.code, error.message);
    }
    std::process::ExitCode::from(2)
}
