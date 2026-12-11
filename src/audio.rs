//! Pure-Rust audio decoding (symphonia), lossless WAV/FLAC encoding (hound/flacenc),
//! Kaiser-windowed sinc resampling, STFT/ISTFT (rustfft), and envelope alignment checks.

use crate::{Error, Result};
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use rustfft::{num_complex::Complex, FftPlanner};
use std::{
    f64::consts::PI,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};
use symphonia::core::{
    audio::sample::Sample,
    codecs::audio::AudioDecoderOptions,
    errors::Error as SymphoniaError,
    formats::{probe::Hint, FormatOptions, TrackType},
    io::MediaSourceStream,
    meta::MetadataOptions,
};

pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub input_channels: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct AudioStats {
    pub peak: f32,
    pub peak_dbfs: f64,
    pub rms_dbfs: f64,
    pub clipped_samples: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct AlignmentMetrics {
    pub corr_at_zero: f64,
    pub best_corr: f64,
    pub best_lag_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    Zero,
    Reflect,
}

/// Decode any symphonia-supported audio file (WAV, FLAC, MP3, M4A/AAC, OGG, AIFF, CAF, MKV)
/// into mono f32 samples in [-1, 1] at the input's native sample rate.
pub fn decode_mono(path: &Path) -> Result<DecodedAudio> {
    let file = fs::File::open(path)
        .map_err(|e| Error::new("input_missing", format!("cannot open input: {e}")))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| {
            Error::new(
                "invalid_audio",
                format!("unsupported or unreadable audio: {e}"),
            )
        })?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| Error::new("empty_audio", "input contains no audio tracks"))?;
    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|cp| cp.audio())
        .ok_or_else(|| Error::new("invalid_audio", "missing audio codec parameters"))?
        .clone();
    let sample_rate = audio_params
        .sample_rate
        .ok_or_else(|| Error::new("invalid_audio", "input audio missing sample rate"))?;
    let mut input_channels = audio_params
        .channels
        .as_ref()
        .map(|c| c.count())
        .unwrap_or(1);

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .map_err(|e| Error::new("invalid_audio", format!("cannot create audio decoder: {e}")))?;

    let mut mono = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => {
                return Err(Error::new("invalid_audio", format!("decode error: {e}")));
            }
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(e) => return Err(Error::new("invalid_audio", format!("decode error: {e}"))),
        };

        let channels = decoded.spec().channels().count().max(1);
        input_channels = channels;
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }

        interleaved.resize(decoded.samples_interleaved(), f32::MID);
        decoded.copy_to_slice_interleaved(&mut interleaved);
        if channels == 1 {
            mono.extend_from_slice(&interleaved);
        } else {
            let inv = 1.0f32 / channels as f32;
            mono.reserve(frames);
            for frame in interleaved.chunks_exact(channels) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push(sum * inv);
            }
        }
    }

    if mono.is_empty() {
        return Err(Error::new("empty_audio", "Input has no samples"));
    }

    Ok(DecodedAudio {
        samples: mono,
        sample_rate,
        input_channels,
    })
}

pub fn compute_stats(samples: &[f32]) -> Result<AudioStats> {
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut clipped = 0usize;
    for &s in samples {
        if !s.is_finite() {
            return Err(Error::new(
                "non_finite_output",
                "Model produced NaN or infinite audio samples",
            ));
        }
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        if a >= 1.0 {
            clipped += 1;
        }
        sum_sq += (s as f64) * (s as f64);
    }
    let rms = (sum_sq / samples.len().max(1) as f64).sqrt();
    let peak_dbfs = if peak > 1e-9 {
        20.0 * (peak as f64).log10()
    } else {
        -180.0
    };
    let rms_dbfs = if rms > 1e-9 {
        20.0 * rms.log10()
    } else {
        -180.0
    };
    Ok(AudioStats {
        peak,
        peak_dbfs,
        rms_dbfs,
        clipped_samples: clipped,
    })
}

/// Write mono 24-bit lossless WAV or FLAC with exclusive file creation (`create_new(true)`).
pub fn write_audio_exclusive(path: &Path, samples: &[f32], sample_rate: u32) -> Result<AudioStats> {
    let stats = compute_stats(samples)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext != "wav" && ext != "flac" {
        return Err(Error::new(
            "invalid_output",
            "Pure-Rust crisp writes lossless WAV (.wav) or FLAC (.flac)",
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| Error::new("io_error", e))?;
        }
    }

    let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(Error::new(
                "output_exists",
                "Choose a new output path; refusing to replace an existing file",
            ));
        }
        Err(e) => return Err(Error::new("io_error", e)),
    };

    const SCALE_24: f64 = 8_388_607.0; // 2^23 - 1
    if ext == "wav" {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(std::io::BufWriter::new(file), spec)
            .map_err(|e| Error::new("io_error", e))?;
        for &s in samples {
            let clamped = (s as f64).clamp(-1.0, 1.0);
            let v = (clamped * SCALE_24).round() as i32;
            writer
                .write_sample(v)
                .map_err(|e| Error::new("io_error", e))?;
        }
        writer.finalize().map_err(|e| Error::new("io_error", e))?;
    } else {
        let pcm: Vec<i32> = samples
            .iter()
            .map(|&s| ((s as f64).clamp(-1.0, 1.0) * SCALE_24).round() as i32)
            .collect();
        let config = flacenc::config::Encoder::default()
            .into_verified()
            .map_err(|(_, e)| Error::new("io_error", format!("flac config error: {e:?}")))?;
        let source = flacenc::source::MemSource::from_samples(&pcm, 1, 24, sample_rate as usize);
        let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
            .map_err(|e| Error::new("io_error", format!("flac encode failed: {e}")))?;
        let mut sink = flacenc::bitsink::ByteSink::new();
        stream
            .write(&mut sink)
            .map_err(|e| Error::new("io_error", format!("flac write failed: {e}")))?;
        file.write_all(sink.as_slice())
            .map_err(|e| Error::new("io_error", e))?;
    }

    Ok(stats)
}

/// Exact modified Bessel function I_0(x) via series expansion (converges to f64 precision).
fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_x_sq = 0.25 * ax * ax;
    for k in 1..=50 {
        term *= half_x_sq / ((k * k) as f64);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// High-quality Kaiser-windowed sinc resampler matching torchaudio's Resemble settings:
/// `lowpass_filter_width=64, rolloff=0.9475937167399596, beta=14.769656459379492`.
pub fn resample_kaiser(samples: &[f32], orig_sr: u32, new_sr: u32) -> Vec<f32> {
    if orig_sr == new_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let lowpass_filter_width = 64usize;
    let rolloff = 0.947_593_716_739_959_6_f64;
    let beta = 14.769_656_459_379_492_f64;

    let g = gcd_u32(orig_sr, new_sr);
    let orig_f = (orig_sr / g) as usize;
    let new_f = (new_sr / g) as usize;

    let base_freq = (orig_f.min(new_f) as f64) * rolloff;
    let width = ((lowpass_filter_width as f64) * (orig_f as f64) / base_freq).ceil() as isize;
    let taps = (2 * width + 1) as usize;
    let inv_i0_beta = 1.0 / bessel_i0(beta);
    let scale = base_freq / (orig_f as f64);

    // Precompute polyphase kernel table: phase p in 0..new_f
    // For output index j = q * new_f + p, input center is t = j * orig_f / new_f = q * orig_f + p * orig_f / new_f.
    let mut kernels = vec![0.0f32; new_f * taps];
    let mut phase_base_shift = vec![0isize; new_f];
    for p in 0..new_f {
        let exact = (p * orig_f) as f64 / (new_f as f64);
        let center = exact.floor() as isize;
        let frac = exact - (center as f64);
        phase_base_shift[p] = center - width;
        let row = &mut kernels[p * taps..(p + 1) * taps];
        for (ti, slot) in row.iter_mut().enumerate() {
            let offset = (ti as isize - width) as f64 - frac; // input_idx - t
            let t_norm = offset * base_freq / (orig_f as f64);
            let window_arg = t_norm / (lowpass_filter_width as f64);
            if window_arg.abs() >= 1.0 {
                *slot = 0.0;
            } else {
                let win = bessel_i0(beta * (1.0 - window_arg * window_arg).sqrt()) * inv_i0_beta;
                let sinc = if t_norm.abs() < 1e-12 {
                    1.0
                } else {
                    let x = PI * t_norm;
                    x.sin() / x
                };
                *slot = (sinc * win * scale) as f32;
            }
        }
    }

    let in_len = samples.len();
    let out_len = (in_len as u64 * new_sr as u64).div_ceil(orig_sr as u64);
    let out_len = out_len as usize;
    let mut out = vec![0.0f32; out_len];

    for (j, slot) in out.iter_mut().enumerate() {
        let q = (j / new_f) as isize;
        let p = j % new_f;
        let base = q * (orig_f as isize) + phase_base_shift[p];
        let row = &kernels[p * taps..(p + 1) * taps];

        let mut acc = 0.0f32;
        if base >= 0 && (base as usize + taps) <= in_len {
            let slice = &samples[base as usize..base as usize + taps];
            for (&x, &k) in slice.iter().zip(row.iter()) {
                acc += x * k;
            }
        } else {
            for (ti, &k) in row.iter().enumerate() {
                let idx = base + ti as isize;
                if idx >= 0 && (idx as usize) < in_len {
                    acc += samples[idx as usize] * k;
                }
            }
        }
        *slot = acc;
    }

    out
}

/// Periodic Hann window matching `torch.hann_window(n, periodic=True)`.
pub fn hann_window_periodic(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (2.0 * PI * i as f64) / (n as f64);
            (0.5 * (1.0 - x.cos())) as f32
        })
        .collect()
}

/// Reflect-index helper matching PyTorch `F.pad(..., mode="reflect")` for 1D signals.
#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    let last = (len - 1) as isize;
    while i < 0 || i > last {
        if i < 0 {
            i = -i;
        }
        if i > last {
            i = 2 * last - i;
        }
    }
    i as usize
}

/// Centered 1D STFT matching `torch.stft(..., center=True, return_complex=True)`.
/// Returns `(n_freq, n_frames)` flattened in row-major `[freq * n_frames + frame]` order.
pub fn stft_1d(
    signal: &[f32],
    n_fft: usize,
    hop_length: usize,
    window: &[f32],
    pad_mode: PadMode,
) -> (Vec<Complex<f32>>, usize, usize) {
    assert_eq!(window.len(), n_fft);
    let pad = n_fft / 2;
    let padded_len = signal.len() + 2 * pad;
    let n_frames = if padded_len >= n_fft {
        1 + (padded_len - n_fft) / hop_length
    } else {
        0
    };
    let n_freq = n_fft / 2 + 1;

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
    let mut scratch = vec![Complex::new(0.0f32, 0.0f32); fft.get_inplace_scratch_len()];
    let mut out = vec![Complex::new(0.0f32, 0.0f32); n_freq * n_frames];

    for frame in 0..n_frames {
        let start = (frame * hop_length) as isize - pad as isize;
        for (k, slot) in buf.iter_mut().enumerate() {
            let idx = start + k as isize;
            let sample = if idx >= 0 && (idx as usize) < signal.len() {
                signal[idx as usize]
            } else {
                match pad_mode {
                    PadMode::Zero => 0.0,
                    PadMode::Reflect => signal[reflect_index(idx, signal.len())],
                }
            };
            *slot = Complex::new(sample * window[k], 0.0);
        }
        fft.process_with_scratch(&mut buf, &mut scratch);
        for f in 0..n_freq {
            out[f * n_frames + frame] = buf[f];
        }
    }

    (out, n_freq, n_frames)
}

/// Centered 1D ISTFT matching `torch.istft(..., center=True, return_complex=False)`.
/// `spec` is row-major `[n_freq, n_frames]`.
pub fn istft_1d(
    spec: &[Complex<f32>],
    n_freq: usize,
    n_frames: usize,
    n_fft: usize,
    hop_length: usize,
    window: &[f32],
) -> Vec<f32> {
    assert_eq!(n_freq, n_fft / 2 + 1);
    assert_eq!(window.len(), n_fft);
    let out_padded_len = n_fft + (n_frames.saturating_sub(1)) * hop_length;
    let mut y = vec![0.0f32; out_padded_len];
    let mut win_sum = vec![0.0f32; out_padded_len];

    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(n_fft);
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
    let mut scratch = vec![Complex::new(0.0f32, 0.0f32); ifft.get_inplace_scratch_len()];
    let inv_n = 1.0f32 / n_fft as f32;

    for frame in 0..n_frames {
        for f in 0..n_freq {
            buf[f] = spec[f * n_frames + frame];
        }
        // Conjugate-symmetric mirror for real signal
        for f in 1..(n_fft - n_freq + 1) {
            buf[n_fft - f] = buf[f].conj();
        }
        ifft.process_with_scratch(&mut buf, &mut scratch);

        let start = frame * hop_length;
        for k in 0..n_fft {
            let w = window[k];
            y[start + k] += buf[k].re * inv_n * w;
            win_sum[start + k] += w * w;
        }
    }

    let pad = n_fft / 2;
    let end = out_padded_len.saturating_sub(pad);
    if end <= pad {
        return Vec::new();
    }
    let mut trimmed = Vec::with_capacity(end - pad);
    for i in pad..end {
        let denom = win_sum[i];
        let v = if denom > 1e-11 { y[i] / denom } else { 0.0 };
        trimmed.push(if v.is_finite() { v } else { 0.0 });
    }
    trimmed
}

/// Measure 10ms RMS envelope correlation and best lag (ms) between input and output audio.
/// Used both for `crisp/v1` telemetry and as an OOD scramble/drift guard.
pub fn envelope_alignment(
    input: &[f32],
    in_sr: u32,
    output: &[f32],
    out_sr: u32,
) -> AlignmentMetrics {
    let env = |sig: &[f32], sr: u32| -> Vec<f64> {
        let hop = (sr as usize / 100).max(1);
        let n = sig.len() / hop;
        (0..n)
            .map(|i| {
                let s: f64 = sig[i * hop..(i + 1) * hop]
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum();
                (s / hop as f64).sqrt()
            })
            .collect()
    };

    let ex = env(input, in_sr);
    let ey = env(output, out_sr);
    let n = ex.len().min(ey.len());
    if n < 4 {
        return AlignmentMetrics {
            corr_at_zero: 1.0,
            best_corr: 1.0,
            best_lag_ms: 0,
        };
    }

    let mx = ex[..n].iter().sum::<f64>() / n as f64;
    let my = ey[..n].iter().sum::<f64>() / n as f64;
    let ax: Vec<f64> = ex[..n].iter().map(|&v| v - mx).collect();
    let ay: Vec<f64> = ey[..n].iter().map(|&v| v - my).collect();
    let nx = ax.iter().map(|v| v * v).sum::<f64>().sqrt();
    let ny = ay.iter().map(|v| v * v).sum::<f64>().sqrt();
    let denom = nx * ny;
    if denom < 1e-12 {
        return AlignmentMetrics {
            corr_at_zero: 1.0,
            best_corr: 1.0,
            best_lag_ms: 0,
        };
    }

    let corr_at_zero = ax.iter().zip(ay.iter()).map(|(a, b)| a * b).sum::<f64>() / denom;

    // Search lags in [-500ms, +500ms] (50 frames at 10ms/frame).
    let max_lag = 50isize.min((n / 2) as isize);
    let mut best_corr = corr_at_zero;
    let mut best_lag = 0isize;
    for lag in -max_lag..=max_lag {
        let mut dot = 0.0;
        let start = (-lag).max(0) as usize;
        let end = (n as isize - lag).min(n as isize) as usize;
        for i in start..end {
            dot += ax[i] * ay[(i as isize + lag) as usize];
        }
        let c = dot / denom;
        if c > best_corr {
            best_corr = c;
            best_lag = lag;
        }
    }

    AlignmentMetrics {
        corr_at_zero,
        best_corr,
        best_lag_ms: (best_lag * 10) as i64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_istft_roundtrip_is_accurate() {
        let sr = 44_100usize;
        let len = 4410usize;
        let sig: Vec<f32> = (0..len)
            .map(|i| (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32 * 0.5)
            .collect();
        let n_fft = 1680;
        let hop = 420;
        let win = hann_window_periodic(n_fft);
        let (spec, nf, nt) = stft_1d(&sig, n_fft, hop, &win, PadMode::Reflect);
        let recon = istft_1d(&spec, nf, nt, n_fft, hop, &win);
        let n = sig.len().min(recon.len());
        let max_err = sig[..n]
            .iter()
            .zip(&recon[..n])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "STFT/ISTFT max_err={max_err}");
    }

    #[test]
    fn kaiser_resample_preserves_sine_and_length() {
        let in_sr = 48_000u32;
        let out_sr = 44_100u32;
        let sig: Vec<f32> = (0..in_sr as usize)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / in_sr as f64).sin() as f32 * 0.8)
            .collect();
        let down = resample_kaiser(&sig, in_sr, out_sr);
        assert_eq!(down.len(), out_sr as usize);
        let up = resample_kaiser(&down, out_sr, in_sr);
        assert_eq!(up.len(), in_sr as usize);
        // Ignore boundary ringing (first/last 200 samples)
        let max_err = sig[200..sig.len() - 200]
            .iter()
            .zip(&up[200..up.len() - 200])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "resample roundtrip max_err={max_err}");
    }

    #[test]
    fn envelope_alignment_detects_known_lag() {
        let sr = 10_000u32;
        let mut a = vec![0.0f32; sr as usize * 2];
        for s in &mut a[5000..7000] {
            *s = 0.5;
        }
        // Shift right by 100ms (1000 samples)
        let mut b = vec![0.0f32; sr as usize * 2];
        b[6000..8000].fill(0.5);
        let m = envelope_alignment(&a, sr, &b, sr);
        assert_eq!(m.best_lag_ms, 100);
        assert!(m.best_corr > 0.98);
    }
}
