use crate::{master::MasterPreset, model::resolve_device, weights, Cli, Error, Mode, Result};
use config::{Config, File};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{env, fs, path::PathBuf};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Profile {
    mode: Mode,
    home: Option<String>,
    // Retained as optional config fields for backwards compatibility with existing config.toml files.
    #[allow(dead_code)]
    python: Option<String>,
    #[allow(dead_code)]
    source: Option<String>,
    weights: Option<String>,
    device: Option<String>,
    nfe: Option<u32>,
    strength: Option<f64>,
    tau: Option<f64>,
    seed: Option<u32>,
    threads: Option<u32>,
}

pub struct Settings {
    pub mode: Mode,
    pub home: PathBuf,
    pub weights: PathBuf,
    pub weights_source: &'static str,
    pub device: String,
    pub nfe: u32,
    pub strength: f64,
    pub tau: f64,
    pub seed: u32,
    pub threads: u32,
    pub chunk_seconds: f64,
    pub blend: f64,
    pub preset: MasterPreset,
}

fn root() -> PathBuf {
    env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| user_home().join(".config"))
        .join("crisp")
}

fn user_home() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn expand_home(value: impl AsRef<str>) -> PathBuf {
    let value = value.as_ref();
    value
        .strip_prefix("~/")
        .map(|s| user_home().join(s))
        .unwrap_or_else(|| PathBuf::from(value))
}

fn explicit(cli: &Cli) -> Option<PathBuf> {
    cli.config
        .clone()
        .or_else(|| env::var_os("CRISP_CONFIG").map(PathBuf::from))
}

fn profile(cli: &Cli) -> Result<Profile> {
    let mut builder = Config::builder()
        .add_source(File::from(root().join("config.toml")).required(false))
        .add_source(File::from(PathBuf::from("crisp.toml")).required(false));
    for key in ["HOME", "WEIGHTS", "DEVICE", "MODE"] {
        if let Ok(value) = env::var(format!("CRISP_{key}")) {
            builder = builder
                .set_override(key.to_lowercase(), value)
                .map_err(|e| Error::new("invalid_config", e))?;
        }
    }
    if let Some(path) = explicit(cli) {
        let lower = builder
            .build()
            .map_err(|e| Error::new("invalid_config", e))?;
        builder = Config::builder()
            .add_source(lower)
            .add_source(File::from(path).required(true));
    }
    builder
        .build()
        .and_then(Config::try_deserialize)
        .map_err(|e| Error::new("invalid_config", e))
}

impl Settings {
    pub fn load(cli: &Cli) -> Result<Self> {
        let p = profile(cli)?;
        let mode = cli.mode.unwrap_or(p.mode);
        let home = cli
            .home
            .clone()
            .unwrap_or_else(|| expand_home(p.home.unwrap_or_else(|| "~/tools/CrispVoice".into())));
        let preset_name = cli.preset.as_deref().unwrap_or("podcast");
        let preset = MasterPreset::parse(preset_name).ok_or_else(|| {
            Error::new(
                "invalid_parameters",
                "preset must be 'podcast' or 'natural'",
            )
        })?;
        let (weights, weights_source) =
            match cli.weights.clone().or_else(|| p.weights.map(expand_home)) {
                Some(path) => (path, "explicit"),
                None => match weights::hf_cached_run_dir() {
                    Some(path) => (path, "hf_cache"),
                    None => (home.join("models/enhancer_stage2"), "home_default"),
                },
            };
        let result = Self {
            mode,
            weights,
            weights_source,
            home,
            device: cli
                .device
                .clone()
                .or(p.device)
                .unwrap_or_else(|| "auto".into()),
            nfe: cli.nfe.or(p.nfe).unwrap_or(64),
            strength: cli
                .strength
                .or(p.strength)
                .unwrap_or(if mode == Mode::Resemble { 0.5 } else { 0.4 }),
            tau: cli.tau.or(p.tau).unwrap_or(0.5),
            seed: cli.seed.or(p.seed).unwrap_or(4931),
            threads: cli.threads.or(p.threads).unwrap_or(4),
            chunk_seconds: cli.chunk_seconds.unwrap_or(30.0),
            blend: cli.blend.unwrap_or(0.25),
            preset,
        };
        result.validate()?;
        Ok(result)
    }

    fn validate(&self) -> Result<()> {
        if !(1..=128).contains(&self.nfe)
            || self.threads == 0
            || !self.strength.is_finite()
            || !(0.0..=1.0).contains(&self.strength)
            || !self.tau.is_finite()
            || !(0.0..=1.0).contains(&self.tau)
            || !self.chunk_seconds.is_finite()
            || self.chunk_seconds <= 1.0
            || !self.blend.is_finite()
            || !(0.0..=1.0).contains(&self.blend)
        {
            return Err(Error::new(
                "invalid_parameters",
                "nfe:1..128; strength/tau/blend:0..1; chunk_seconds:>1; threads:positive",
            ));
        }
        Ok(())
    }

    pub fn inspect(&self) -> Value {
        let device_probe = resolve_device(&self.device);
        let resolved_device = device_probe
            .as_ref()
            .map(|d| d.resolved_name.as_str())
            .unwrap_or("unavailable");
        json!({
            "schema": "crisp/v1",
            "ok": true,
            "operation": "doctor",
            "engine": "candle-rust",
            "mode": self.mode,
            "home": self.home,
            "weights": self.weights,
            "weights_source": self.weights_source,
            "model_files_present": weights::is_run_dir(&self.weights),
            "hf_cache_roots": weights::hf_hub_roots(),
            "device": self.device,
            "resolved_device": resolved_device,
            "nfe": self.nfe,
            "strength": self.strength,
            "tau": self.tau,
            "seed": self.seed,
            "runtime_verified": false,
            "notice": "Read-only paths/config inspection; pure-Rust Candle engine, no Python required"
        })
    }
}

pub fn initialize_if_missing(cli: &Cli) -> Result<()> {
    if explicit(cli).is_some() || PathBuf::from("crisp.toml").exists() {
        return Ok(());
    }
    fs::create_dir_all(root()).map_err(|e| Error::new("config_write_failed", e))?;
    create_once(
        root().join("config.toml"),
        include_bytes!("../assets/config.example.toml"),
    )?;
    create_once(
        root().join("config.schema.json"),
        include_bytes!("../assets/config.schema.json"),
    )
}

fn create_once(path: PathBuf, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(mut file) => file
            .write_all(bytes)
            .map_err(|e| Error::new("config_write_failed", e)),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(Error::new("config_write_failed", e)),
    }
}
