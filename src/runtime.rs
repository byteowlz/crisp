use crate::{
    audio::{decode_mono, write_audio_exclusive},
    master::apply_mastering,
    model::{resolve_device, EnhanceParams, Enhancer},
    settings::{expand_home, Settings},
    weights::{self, OFFICIAL_SHA},
    Cli, Error, Mode, Result,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchEntry {
    input: String,
    #[serde(default)]
    output: Option<String>,
}

fn derive_output(input: &Path, mode: Mode) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    input.with_file_name(if mode == Mode::Resemble {
        format!("{stem}_resemble.wav")
    } else {
        format!("{stem}_studio.wav")
    })
}

fn output(cli: &Cli, s: &Settings) -> PathBuf {
    cli.output.clone().unwrap_or_else(|| {
        let input = cli.input.as_ref().expect("validated by clap");
        derive_output(input, s.mode)
    })
}

fn has_lossless_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("wav" | "flac")
    )
}

fn parse_manifest_entries(path: &Path) -> Result<Vec<BatchEntry>> {
    let text = fs::read_to_string(path).map_err(|e| Error::new("invalid_manifest", e))?;
    let value: Value =
        serde_json::from_str(&text).map_err(|e| Error::new("invalid_manifest", e))?;
    let files = match value.get("files").cloned().unwrap_or(value) {
        Value::Array(files) => files,
        _ => {
            return Err(Error::new(
                "invalid_manifest",
                "manifest needs a files array",
            ))
        }
    };
    if files.is_empty() {
        return Err(Error::new("invalid_manifest", "manifest is empty"));
    }
    let mut entries = Vec::with_capacity(files.len());
    for file in files {
        let entry: BatchEntry =
            serde_json::from_value(file).map_err(|e| Error::new("invalid_manifest", e))?;
        if entry.input.trim().is_empty() {
            return Err(Error::new(
                "invalid_manifest",
                "input paths must be non-empty",
            ));
        }
        if entry.output.as_ref().is_some_and(|o| o.trim().is_empty()) {
            return Err(Error::new(
                "invalid_manifest",
                "output paths must be non-empty",
            ));
        }
        if !expand_home(&entry.input).is_file() {
            return Err(Error::new(
                "input_missing",
                format!(
                    "Input must be an existing speech recording: {}",
                    entry.input
                ),
            ));
        }
        entries.push(entry);
    }
    Ok(entries)
}

pub fn validate(cli: &Cli, s: &Settings) -> Result<()> {
    if cli.preview == Some(0) {
        return Err(Error::new("invalid_parameters", "preview must be positive"));
    }
    // Validate device upfront before any file/model work.
    resolve_device(&s.device)?;

    if let Some(manifest) = &cli.batch {
        if cli.input.is_some() || cli.output.is_some() {
            return Err(Error::new(
                "invalid_arguments",
                "--batch takes a manifest file, not positional input/output",
            ));
        }
        if s.mode == Mode::Resemble
            && (cli.preview.is_some()
                || cli.blend.is_some()
                || cli.no_master
                || cli.preset.is_some())
        {
            return Err(Error::new(
                "mode_option_conflict",
                "Full-pipeline flags do not apply to Resemble-only mode",
            ));
        }
        parse_manifest_entries(manifest)?;
        return Ok(());
    }

    if !cli.input.as_ref().is_some_and(|p| p.is_file()) {
        return Err(Error::new(
            "input_missing",
            "Input must be an existing speech recording",
        ));
    }
    let out = output(cli, s);
    if out.symlink_metadata().is_ok() {
        return Err(Error::new(
            "output_exists",
            "Choose a new output path; no overwrite",
        ));
    }
    if !has_lossless_ext(&out) {
        return Err(Error::new(
            "invalid_output",
            "Pure-Rust crisp writes lossless WAV (.wav) or FLAC (.flac)",
        ));
    }
    if s.mode == Mode::Resemble
        && (cli.preview.is_some() || cli.blend.is_some() || cli.no_master || cli.preset.is_some())
    {
        return Err(Error::new(
            "mode_option_conflict",
            "Full-pipeline flags do not apply to Resemble-only mode",
        ));
    }
    Ok(())
}

fn log_status(quiet: bool, msg: &str) {
    if !quiet {
        let _ = writeln!(io::stderr(), "[crisp] {msg}");
        let _ = io::stderr().flush();
    }
}

fn process_one(
    enhancer: &Enhancer,
    cli: &Cli,
    s: &Settings,
    inp: &Path,
    out: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<Value> {
    if out.symlink_metadata().is_ok() {
        return Err(Error::new(
            "output_exists",
            format!("Refusing to replace an existing output: {}", out.display()),
        ));
    }
    if !has_lossless_ext(out) {
        return Err(Error::new(
            "invalid_output",
            "Pure-Rust crisp writes lossless WAV (.wav) or FLAC (.flac)",
        ));
    }

    progress(&format!("decoding {}...", inp.display()));
    let mut decoded = decode_mono(inp)?;
    if let Some(secs) = cli.preview {
        let max_samples = (secs as usize).saturating_mul(decoded.sample_rate as usize);
        if decoded.samples.len() > max_samples {
            decoded.samples.truncate(max_samples);
            progress(&format!("preview: trimmed to first {secs}s"));
        }
    }

    let duration_s = decoded.samples.len() as f64 / decoded.sample_rate as f64;
    progress(&format!(
        "input: {:.2}s @ {} Hz ({}ch -> mono)",
        duration_s, decoded.sample_rate, decoded.input_channels
    ));

    let params = EnhanceParams {
        nfe: s.nfe,
        strength: s.strength,
        tau: s.tau,
        seed: s.seed,
        denoise_only: cli.denoise_only,
        chunk_seconds: s.chunk_seconds,
        overlap_seconds: 1.0,
    };

    let mut enhanced =
        enhancer.enhance_audio(&decoded.samples, decoded.sample_rate, &params, progress)?;

    // OOD scramble / timing-drift warning
    let ood_warning = if !cli.denoise_only
        && (enhanced.alignment.corr_at_zero < 0.60 || enhanced.alignment.best_lag_ms.abs() > 30)
    {
        let msg = format!(
            "WARNING: low envelope alignment (corr={:.2}, lag={}ms); generative CFM may be hallucinating on out-of-distribution/archival audio. Try --denoise-only or lower --tau.",
            enhanced.alignment.corr_at_zero, enhanced.alignment.best_lag_ms
        );
        progress(&msg);
        Some(msg)
    } else {
        None
    };

    // Full mode: optional non-generative denoised blend (only when aligned!) + broadcast mastering
    let mut mastered = false;
    if s.mode == Mode::Full {
        if !cli.denoise_only && s.blend > 0.0 && ood_warning.is_none() {
            progress(&format!(
                "blending {:.0}% non-generative denoised voice for natural grain...",
                s.blend * 100.0
            ));
            let den_params = EnhanceParams {
                denoise_only: true,
                ..params
            };
            let den = enhancer.enhance_audio(
                &decoded.samples,
                decoded.sample_rate,
                &den_params,
                &mut |_| {},
            )?;
            let b = s.blend as f32;
            let n = enhanced.samples.len().min(den.samples.len());
            for i in 0..n {
                enhanced.samples[i] = (1.0 - b) * enhanced.samples[i] + b * den.samples[i];
            }
        }
        if !cli.no_master {
            progress(&format!(
                "applying pure-Rust {:?} mastering (EQ, de-esser, compressor, -19 LUFS)...",
                s.preset
            ));
            apply_mastering(&mut enhanced.samples, enhanced.sample_rate, s.preset);
            mastered = true;
        }
    }

    progress(&format!("writing {}...", out.display()));
    let stats = write_audio_exclusive(out, &enhanced.samples, enhanced.sample_rate)?;
    let input_sha = weights::sha256_file(inp)?;
    let rtf = if enhanced.infer_seconds > 0.0 {
        duration_s / enhanced.infer_seconds
    } else {
        0.0
    };
    progress(&format!(
        "done in {:.2}s ({:.2}x realtime) | peak {:.1} dBFS | env_corr {:.2} (lag {}ms)",
        enhanced.infer_seconds,
        rtf,
        stats.peak_dbfs,
        enhanced.alignment.corr_at_zero,
        enhanced.alignment.best_lag_ms
    ));

    let mut result = json!({
        "schema": "crisp/v1",
        "ok": true,
        "engine": "candle-rust",
        "mode": s.mode,
        "input": inp.to_string_lossy(),
        "output": out.to_string_lossy(),
        "input_sha256": input_sha,
        "checkpoint_sha256": OFFICIAL_SHA,
        "sample_rate": enhanced.sample_rate,
        "samples": enhanced.samples.len(),
        "channels": 1,
        "input_channels": decoded.input_channels,
        "duration": duration_s,
        "duration_preserved": cli.preview.is_none(),
        "nfe": s.nfe,
        "solver": if s.nfe == 1 { "euler" } else { "midpoint" },
        "strength": s.strength,
        "tau": s.tau,
        "seed": s.seed,
        "denoise_only": cli.denoise_only,
        "mastered": mastered,
        "device": enhancer.resolved_device,
        "requested_device": s.device,
        "load_seconds": enhancer.load_seconds,
        "infer_seconds": enhanced.infer_seconds,
        "peak_dbfs": stats.peak_dbfs,
        "rms_dbfs": stats.rms_dbfs,
        "clipped_samples": stats.clipped_samples,
        "envelope_corr": enhanced.alignment.corr_at_zero,
        "envelope_lag_ms": enhanced.alignment.best_lag_ms,
        "listening_approval": "required; not implied by successful inference"
    });
    if let Some(w) = ood_warning {
        result["warning"] = json!(w);
    }
    Ok(result)
}

pub fn run(cli: &Cli, s: &Settings) -> Result<Value> {
    let inp = cli.input.as_ref().expect("validated by clap");
    let out = output(cli, s);
    let quiet = cli.quiet;
    let mut progress = |msg: &str| log_status(quiet, msg);
    let enhancer = Enhancer::load(&s.weights, &s.device, cli.denoise_only, &mut progress)?;
    process_one(&enhancer, cli, s, inp, &out, &mut progress)
}

pub fn run_batch(cli: &Cli, s: &Settings) -> Result<bool> {
    let manifest_path = cli.batch.as_ref().expect("batch mode");
    let entries = parse_manifest_entries(manifest_path)?;
    let quiet = cli.quiet;
    let mut progress = |msg: &str| log_status(quiet, msg);

    // Pre-plan per-file output checks before loading the model so empty/all-existing batches don't waste load time.
    let mut planned: Vec<std::result::Result<(PathBuf, PathBuf), Error>> =
        Vec::with_capacity(entries.len());
    let mut seen_outputs: HashSet<PathBuf> = HashSet::new();
    let mut any_valid = false;

    for entry in entries {
        let inp = expand_home(&entry.input);
        let out = entry
            .output
            .as_deref()
            .map(expand_home)
            .unwrap_or_else(|| derive_output(&inp, s.mode));
        let norm_out = out
            .parent()
            .and_then(|p| {
                if p.as_os_str().is_empty() {
                    fs::canonicalize(".").ok()
                } else {
                    fs::canonicalize(p).ok()
                }
            })
            .map(|p| p.join(out.file_name().unwrap_or_default()))
            .unwrap_or_else(|| out.clone());

        if out.symlink_metadata().is_ok() {
            planned.push(Err(Error::new(
                "output_exists",
                format!("Refusing to replace an existing output: {}", out.display()),
            )));
        } else if !seen_outputs.insert(norm_out) {
            planned.push(Err(Error::new(
                "output_exists",
                format!("Duplicate output path in manifest: {}", out.display()),
            )));
        } else if !has_lossless_ext(&out) {
            planned.push(Err(Error::new(
                "invalid_output",
                "Pure-Rust crisp writes lossless WAV (.wav) or FLAC (.flac)",
            )));
        } else {
            any_valid = true;
            planned.push(Ok((inp, out)));
        }
    }

    let enhancer = if any_valid {
        Some(Enhancer::load(
            &s.weights,
            &s.device,
            cli.denoise_only,
            &mut progress,
        )?)
    } else {
        None
    };

    let mut all_ok = true;
    let total = planned.len();
    for (idx, item) in planned.into_iter().enumerate() {
        let line = match item {
            Err(e) => {
                all_ok = false;
                json!({
                    "schema": "crisp/v1",
                    "ok": false,
                    "index": idx,
                    "error": { "code": e.code, "message": e.message }
                })
            }
            Ok((inp, out)) => {
                progress(&format!("[batch {}/{}] {}", idx + 1, total, inp.display()));
                let enh = enhancer.as_ref().unwrap();
                match process_one(enh, cli, s, &inp, &out, &mut progress) {
                    Ok(mut val) => {
                        val["index"] = json!(idx);
                        val
                    }
                    Err(e) => {
                        all_ok = false;
                        json!({
                            "schema": "crisp/v1",
                            "ok": false,
                            "index": idx,
                            "input": inp.to_string_lossy(),
                            "error": { "code": e.code, "message": e.message }
                        })
                    }
                }
            }
        };

        // Stream each result immediately as it finishes!
        if cli.json {
            println!("{line}");
            let _ = io::stdout().flush();
        } else if line["ok"] == true {
            println!("wrote: {}", line["output"].as_str().unwrap_or(""));
            let _ = io::stdout().flush();
        } else {
            eprintln!(
                "error [{}]: {}",
                line["error"]["code"]
                    .as_str()
                    .unwrap_or("enhancement_failed"),
                line["error"]["message"].as_str().unwrap_or("failed")
            );
        }
    }

    Ok(all_ok)
}
