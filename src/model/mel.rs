//! MelSpectrogram and Normalizer matching `resemble_enhance/melspec.py` & `common.py`.

use crate::{
    audio::{stft_1d, PadMode},
    model::ops::map_candle,
    weights::WeightStore,
    Result,
};
use candle_core::{DType, Device, Tensor};

pub struct MelSpectrogram {
    window: Vec<f32>,
    /// Mel filterbank transposed to `[n_mels=128, n_freq=1025]` for fast dot product.
    fb_t: Vec<f32>,
    n_mels: usize,
    n_freq: usize,
    n_fft: usize,
    hop_size: usize,
    preemphasis: f32,
    stft_mag_min: f32,
    min_level_db: f32,
}

impl MelSpectrogram {
    pub fn load(ws: &WeightStore) -> Result<Self> {
        let win_t = ws.get_cpu_f32("mel_fn.melspec.spectrogram.window")?;
        let window: Vec<f32> = win_t.to_vec1().map_err(map_candle)?;
        let fb_tensor = ws.get_cpu_f32("mel_fn.melspec.mel_scale.fb")?; // (1025, 128)
        let (n_freq, n_mels) = fb_tensor.dims2().map_err(map_candle)?;
        let fb_t: Vec<f32> = fb_tensor
            .t()
            .and_then(|t| t.contiguous())
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1())
            .map_err(map_candle)?;
        let mag_min_t = ws.get_cpu_f32("mel_fn.stft_magnitude_min")?;
        let stft_mag_min = mag_min_t
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(map_candle)?[0];
        let min_level_db = 20.0 * stft_mag_min.log10();

        Ok(Self {
            n_fft: window.len(),
            window,
            fb_t,
            n_mels,
            n_freq,
            hop_size: 420,
            preemphasis: 0.97,
            stft_mag_min,
            min_level_db,
        })
    }

    /// Compute mel spectrogram of 1D mono waveform `wav` (at 44.1 kHz).
    /// Returns tensor of shape `(1, 128, T)` on `device` in `dtype`.
    pub fn forward(
        &self,
        wav: &[f32],
        drop_last: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor> {
        // Preemphasis: wav_p[0] = wav[0], wav_p[t] = wav[t] - 0.97 * wav[t-1]
        let mut pre = Vec::with_capacity(wav.len());
        let mut prev = 0.0f32;
        for &s in wav {
            pre.push(s - self.preemphasis * prev);
            prev = s;
        }

        let (spec, n_freq, n_frames) =
            stft_1d(&pre, self.n_fft, self.hop_size, &self.window, PadMode::Zero);
        debug_assert_eq!(n_freq, self.n_freq);

        let out_frames = if drop_last {
            n_frames.saturating_sub(1)
        } else {
            n_frames
        };

        // Magnitude (power=1) in row-major [n_freq, out_frames]
        let mut mag = vec![0.0f32; n_freq * out_frames];
        for f in 0..n_freq {
            let src_row = &spec[f * n_frames..f * n_frames + out_frames];
            let dst_row = &mut mag[f * out_frames..(f + 1) * out_frames];
            for (d, c) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = c.re.hypot(c.im);
            }
        }

        // mel = fb_t [n_mels, n_freq] @ mag [n_freq, out_frames] -> [n_mels, out_frames]
        // Use sparse non-zero range per mel band for ~10x speedup on CPU.
        let mut mel = vec![0.0f32; self.n_mels * out_frames];
        let denom = -self.min_level_db + 15.0; // headroom_db = 15
        for m in 0..self.n_mels {
            let fb_row = &self.fb_t[m * n_freq..(m + 1) * n_freq];
            let out_row = &mut mel[m * out_frames..(m + 1) * out_frames];
            for (f, &w) in fb_row.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let mag_row = &mag[f * out_frames..(f + 1) * out_frames];
                for (o, &v) in out_row.iter_mut().zip(mag_row.iter()) {
                    *o += w * v;
                }
            }
            for o in out_row.iter_mut() {
                let db = 20.0 * o.max(self.stft_mag_min).log10();
                *o = (db - self.min_level_db) / denom;
            }
        }

        Tensor::from_vec(mel, (1, self.n_mels, out_frames), &Device::Cpu)
            .and_then(|t| t.to_dtype(dtype))
            .and_then(|t| t.to_device(device))
            .map_err(map_candle)
    }
}

pub struct Normalizer {
    mean: f64,
    inv_std: f64,
}

impl Normalizer {
    pub fn load(ws: &WeightStore) -> Result<Self> {
        let mean = ws
            .get_cpu_f32("normalizer.running_mean_unsafe")?
            .to_scalar::<f32>()
            .map_err(map_candle)? as f64;
        let var = ws
            .get_cpu_f32("normalizer.running_var_unsafe")?
            .to_scalar::<f32>()
            .map_err(map_candle)? as f64;
        let (mean, inv_std) = if mean.is_nan() || var.is_nan() {
            (0.0, 1.0)
        } else {
            (mean, 1.0 / (var + 1e-9).sqrt())
        };
        Ok(Self { mean, inv_std })
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        (x - self.mean)? * self.inv_std
    }
}
