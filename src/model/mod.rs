//! Pure-Rust Resemble Enhance inference engine on Candle (Metal / CUDA / Accelerate / CPU).

pub mod cfm;
pub mod denoiser;
pub mod irmae;
pub mod mel;
pub mod ops;
pub mod univnet;

use crate::{
    audio::{envelope_alignment, resample_kaiser, AlignmentMetrics},
    model::{
        cfm::Cfm,
        denoiser::Denoiser,
        irmae::Irmae,
        mel::{MelSpectrogram, Normalizer},
        ops::map_candle,
        univnet::UnivNet,
    },
    weights::WeightStore,
    Error, Result,
};
use candle_core::{DType, Device, Tensor};
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use std::{env, path::Path, time::Instant};

pub const MODEL_SR: u32 = 44_100;

#[derive(Clone, Debug)]
pub struct DeviceSelection {
    pub device: Device,
    pub resolved_name: String,
}

/// Validate and resolve `--device` (`auto`, `cpu`, `metal`, `mps`, `cuda`, `cuda:N`).
/// Mirrors crisp's strict multi-GPU safety contract: never guesses on ambiguous multi-GPU hosts.
pub fn resolve_device(requested: &str) -> Result<DeviceSelection> {
    match requested {
        "cpu" => Ok(DeviceSelection {
            device: Device::Cpu,
            resolved_name: "cpu".into(),
        }),
        "metal" | "mps" => {
            #[cfg(feature = "metal")]
            {
                let d = Device::new_metal(0).map_err(|e| {
                    Error::new("device_unavailable", format!("Metal unavailable: {e}"))
                })?;
                Ok(DeviceSelection {
                    device: d,
                    resolved_name: "metal".into(),
                })
            }
            #[cfg(not(feature = "metal"))]
            {
                // Also support macOS target dependency feature transparently
                #[cfg(target_os = "macos")]
                {
                    let d = Device::new_metal(0).map_err(|e| {
                        Error::new("device_unavailable", format!("Metal unavailable: {e}"))
                    })?;
                    Ok(DeviceSelection {
                        device: d,
                        resolved_name: "metal".into(),
                    })
                }
                #[cfg(not(target_os = "macos"))]
                Err(Error::new(
                    "device_unavailable",
                    "Metal is only available on macOS",
                ))
            }
        }
        "cuda" => {
            let visible = env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
            let visible = visible.trim();
            if visible.is_empty() || visible.contains(',') {
                return Err(Error::new(
                    "placement_required",
                    "Select one allocated CUDA device explicitly (cuda:N or single CUDA_VISIBLE_DEVICES)",
                ));
            }
            open_cuda(0, "cuda:0")
        }
        other if other.starts_with("cuda:") => {
            let idx_str = &other[5..];
            let idx: usize = idx_str.parse().map_err(|_| {
                Error::new(
                    "invalid_device",
                    "Use auto, cpu, metal/mps, or an explicitly allocated cuda:N device",
                )
            })?;
            open_cuda(idx, other)
        }
        "auto" => {
            #[cfg(any(feature = "metal", target_os = "macos"))]
            {
                if let Ok(d) = Device::new_metal(0) {
                    return Ok(DeviceSelection {
                        device: d,
                        resolved_name: "metal".into(),
                    });
                }
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(count) =
                    candle_core::cuda_backend::cudarc::driver::CudaContext::device_count()
                {
                    if count == 1 {
                        if let Ok(sel) = open_cuda(0, "cuda:0") {
                            return Ok(sel);
                        }
                    }
                }
            }
            Ok(DeviceSelection {
                device: Device::Cpu,
                resolved_name: "cpu".into(),
            })
        }
        _ => Err(Error::new(
            "invalid_device",
            "Use auto, cpu, metal/mps, or an explicitly allocated cuda:N device",
        )),
    }
}

#[cfg(feature = "cuda")]
fn open_cuda(ordinal: usize, label: &str) -> Result<DeviceSelection> {
    let d = Device::new_cuda(ordinal)
        .map_err(|e| Error::new("device_unavailable", format!("{label} unavailable: {e}")))?;
    Ok(DeviceSelection {
        device: d,
        resolved_name: label.to_owned(),
    })
}

#[cfg(not(feature = "cuda"))]
fn open_cuda(_ordinal: usize, label: &str) -> Result<DeviceSelection> {
    Err(Error::new(
        "device_unavailable",
        format!("{label} requested, but crisp was built without `--features cuda`"),
    ))
}

pub struct EnhanceParams {
    pub nfe: u32,
    pub strength: f64,
    pub tau: f64,
    pub seed: u32,
    pub denoise_only: bool,
    pub chunk_seconds: f64,
    pub overlap_seconds: f64,
}

pub struct EnhanceOutput {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub alignment: AlignmentMetrics,
    pub infer_seconds: f64,
}

pub struct Enhancer {
    mel: Option<MelSpectrogram>,
    normalizer: Option<Normalizer>,
    denoiser: Denoiser,
    irmae: Option<Irmae>,
    cfm: Option<Cfm>,
    vocoder: Option<UnivNet>,
    z_scale: f64,
    device: Device,
    dtype: DType,
    pub resolved_device: String,
    pub load_seconds: f64,
}

impl Enhancer {
    pub fn load(
        run_dir: &Path,
        requested_device: &str,
        denoiser_only: bool,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let t0 = Instant::now();
        let sel = resolve_device(requested_device)?;
        let dtype = match env::var("CRISP_DTYPE").ok().as_deref() {
            Some("f16") => DType::F16,
            Some("bf16") => DType::BF16,
            Some("f32") => DType::F32,
            _ => DType::F32,
        };
        progress(&format!("device: {} ({dtype:?})", sel.resolved_name));
        let ws = WeightStore::load(run_dir, &sel.device, dtype, denoiser_only, progress)?;

        let denoiser = Denoiser::load(&ws)?;
        let (mel, normalizer, irmae, cfm, vocoder) = if denoiser_only {
            (None, None, None, None, None)
        } else {
            (
                Some(MelSpectrogram::load(&ws)?),
                Some(Normalizer::load(&ws)?),
                Some(Irmae::load(&ws)?),
                Some(Cfm::load(&ws)?),
                Some(UnivNet::load(&ws)?),
            )
        };

        let load_seconds = t0.elapsed().as_secs_f64();
        progress(&format!(
            "model ready on {} in {:.2}s",
            sel.resolved_name, load_seconds
        ));

        Ok(Self {
            mel,
            normalizer,
            denoiser,
            irmae,
            cfm,
            vocoder,
            z_scale: 6.0,
            device: sel.device,
            dtype,
            resolved_device: sel.resolved_name,
            load_seconds,
        })
    }

    /// Enhance a single 44.1 kHz chunk (1D mono slice), preserving exact sample count.
    pub fn enhance_chunk(
        &self,
        chunk: &[f32],
        params: &EnhanceParams,
        chunk_idx: usize,
        chunk_total: usize,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Vec<f32>> {
        let orig_len = chunk.len();
        let abs_max = chunk.iter().fold(0.0f32, |m, &s| m.max(s.abs())).max(1e-7);

        let npad = 441usize;
        let mut padded = Vec::with_capacity(orig_len + npad);
        for &s in chunk {
            padded.push(s / abs_max);
        }
        padded.resize(orig_len + npad, 0.0);

        if params.denoise_only {
            progress(&format!(
                "[chunk {chunk_idx}/{chunk_total}] denoising (UNet, non-generative)..."
            ));
            let mut den = self.denoiser.forward(&padded)?;
            den.truncate(orig_len);
            for s in &mut den {
                *s *= abs_max;
            }
            return Ok(den);
        }

        let mel = self.mel.as_ref().expect("full model loaded");
        let normalizer = self.normalizer.as_ref().expect("full model loaded");
        let irmae = self.irmae.as_ref().expect("full model loaded");
        let cfm = self.cfm.as_ref().expect("full model loaded");
        let vocoder = self.vocoder.as_ref().expect("full model loaded");

        // 1. Original mel
        let x_mel_orig = normalizer
            .forward(&mel.forward(&padded, true, &self.device, self.dtype)?)
            .map_err(map_candle)?;

        // 2. Denoised mel blend (lambd = strength)
        let x_mel_cond = if params.strength <= 0.0 {
            x_mel_orig.clone()
        } else {
            progress(&format!(
                "[chunk {chunk_idx}/{chunk_total}] stage 1/3: UNet denoiser..."
            ));
            let denoised = self.denoiser.forward(&padded)?;
            let x_mel_den = normalizer
                .forward(&mel.forward(&denoised, true, &self.device, self.dtype)?)
                .map_err(map_candle)?;
            let l = params.strength;
            ((x_mel_den * l).map_err(map_candle)?
                + (&x_mel_orig * (1.0 - l)).map_err(map_candle)?)
            .map_err(map_candle)?
        };

        // 3. IRMAE encode -> noisy prior -> CFM ODE -> IRMAE decode
        let z0_clean =
            (irmae.encode(&x_mel_orig).map_err(map_candle)? * self.z_scale).map_err(map_candle)?;
        let z_shape = z0_clean.dims().to_vec();
        let n_el: usize = z_shape.iter().product();

        let seed_chunk = (params.seed as u64).wrapping_add((chunk_idx as u64).wrapping_mul(10007));
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed_chunk);
        let noise_vec: Vec<f32> = (0..n_el)
            .map(|_| rng.sample::<f32, _>(StandardNormal))
            .collect();
        let noise = Tensor::from_vec(noise_vec, z_shape.as_slice(), &Device::Cpu)
            .and_then(|t| t.to_dtype(self.dtype))
            .and_then(|t| t.to_device(&self.device))
            .map_err(map_candle)?;

        let tau = params.tau;
        let psi0 = ((noise * tau).map_err(map_candle)?
            + (&z0_clean * (1.0 - tau)).map_err(map_candle)?)
        .map_err(map_candle)?;

        let mut last_pct = 0usize;
        let z1 = cfm.sample(&x_mel_cond, &psi0, params.nfe, &mut |step, total| {
            let pct = (step * 100) / total.max(1);
            if step == 1 || step == total || pct >= last_pct + 25 {
                last_pct = pct;
                progress(&format!(
                    "[chunk {chunk_idx}/{chunk_total}] stage 2/3: CFM ODE {step}/{total} ({pct}%)"
                ));
            }
        })?;

        let z_unscaled = (z1 * (1.0 / self.z_scale)).map_err(map_candle)?;
        let decoded = irmae.decode(&z_unscaled).map_err(map_candle)?;

        // 4. UnivNet vocoder
        progress(&format!(
            "[chunk {chunk_idx}/{chunk_total}] stage 3/3: UnivNet vocoder..."
        ));
        let voc_seed = seed_chunk.wrapping_add(7919);
        let hwav_t = vocoder.forward(&decoded, voc_seed).map_err(map_candle)?;
        let mut hwav = hwav_t
            .to_device(&Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(map_candle)?;

        if hwav.len() < orig_len {
            hwav.resize(orig_len, 0.0);
        } else {
            hwav.truncate(orig_len);
        }
        for s in &mut hwav {
            *s *= abs_max;
        }
        Ok(hwav)
    }

    /// Full timing-preserving enhancement pipeline: Kaiser resample -> chunked inference ->
    /// bounded overlap-add -> Kaiser resample back to exact input sample rate and sample count.
    pub fn enhance_audio(
        &self,
        input: &[f32],
        input_sr: u32,
        params: &EnhanceParams,
        progress: &mut dyn FnMut(&str),
    ) -> Result<EnhanceOutput> {
        let t0 = Instant::now();
        let orig_samples = input.len();

        let dwav = if input_sr != MODEL_SR {
            progress(&format!(
                "resampling {input_sr} Hz -> {MODEL_SR} Hz (Kaiser sinc)..."
            ));
            resample_kaiser(input, input_sr, MODEL_SR)
        } else {
            input.to_vec()
        };

        let chunk_len = ((MODEL_SR as f64) * params.chunk_seconds).round() as usize;
        let overlap_len = ((MODEL_SR as f64) * params.overlap_seconds)
            .round()
            .min((chunk_len / 4) as f64) as usize;
        let hop_len = chunk_len.saturating_sub(overlap_len).max(1);

        let mut starts = Vec::new();
        let mut s = 0usize;
        while s < dwav.len() {
            starts.push(s);
            if s + chunk_len >= dwav.len() {
                break;
            }
            s += hop_len;
        }
        let total_chunks = starts.len();
        let mut chunks = Vec::with_capacity(total_chunks);
        for (i, &start) in starts.iter().enumerate() {
            let end = (start + chunk_len).min(dwav.len());
            let out_chunk =
                self.enhance_chunk(&dwav[start..end], params, i + 1, total_chunks, progress)?;
            chunks.push(out_chunk);
        }

        let merged_44k = merge_chunks_safe(&chunks, chunk_len, hop_len, dwav.len());

        let mut out = if input_sr != MODEL_SR {
            progress(&format!(
                "resampling {MODEL_SR} Hz -> {input_sr} Hz (Kaiser sinc)..."
            ));
            resample_kaiser(&merged_44k, MODEL_SR, input_sr)
        } else {
            merged_44k
        };

        if out.len() < orig_samples {
            out.resize(orig_samples, 0.0);
        } else {
            out.truncate(orig_samples);
        }

        let alignment = envelope_alignment(input, input_sr, &out, input_sr);
        let infer_seconds = t0.elapsed().as_secs_f64();

        Ok(EnhanceOutput {
            samples: out,
            sample_rate: input_sr,
            alignment,
            infer_seconds,
        })
    }
}

/// Linear cross-fade overlap-add with exact timeline placement (no unbounded offset jumps).
fn merge_chunks_safe(
    chunks: &[Vec<f32>],
    chunk_len: usize,
    hop_len: usize,
    total_len: usize,
) -> Vec<f32> {
    if chunks.len() == 1 {
        let mut c = chunks[0].clone();
        c.resize(total_len, 0.0);
        return c;
    }
    let overlap = chunk_len.saturating_sub(hop_len);
    let signal_len = (chunks.len() - 1) * hop_len + chunk_len;
    let mut signal = vec![0.0f32; signal_len.max(total_len)];

    for (i, chunk) in chunks.iter().enumerate() {
        let start = i * hop_len;
        let is_first = i == 0;
        let is_last = i == chunks.len() - 1;
        for (k, &sample) in chunk.iter().enumerate() {
            let mut w = 1.0f32;
            if !is_first && overlap > 0 && k < overlap {
                w *= k as f32 / overlap as f32;
            }
            if !is_last && overlap > 0 && k >= hop_len && k < chunk_len {
                let rem = chunk_len - 1 - k;
                w *= rem as f32 / overlap as f32;
            }
            if start + k < signal.len() {
                signal[start + k] += sample * w;
            }
        }
    }
    signal.truncate(total_len);
    signal
}
