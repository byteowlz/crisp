//! Resemble Enhance non-generative UNet STFT denoiser (`resemble_enhance/denoiser/`).

use crate::{
    audio::{hann_window_periodic, istft_1d, stft_1d, PadMode},
    model::ops::{
        downsample_nearest_half, forward_group_norm, load_group_norm, map_candle, sigmoid,
        upsample_nearest_2x, Conv2d,
    },
    weights::WeightStore,
    Result,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::GroupNorm;
use rustfft::num_complex::Complex;

struct PreactResBlock {
    gn1: GroupNorm,
    conv1: Conv2d,
    gn2: GroupNorm,
    conv2: Conv2d,
}

impl PreactResBlock {
    fn load(ws: &WeightStore, prefix: &str, dim: usize) -> Result<Self> {
        let groups = dim / 16;
        Ok(Self {
            gn1: load_group_norm(ws, &format!("{prefix}.0"), groups)?,
            conv1: Conv2d::load(ws, &format!("{prefix}.2"), 1)?,
            gn2: load_group_norm(ws, &format!("{prefix}.3"), groups)?,
            conv2: Conv2d::load(ws, &format!("{prefix}.5"), 1)?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = forward_group_norm(&self.gn1, x)?.gelu_erf()?;
        let h = self.conv1.forward(&h)?;
        let h = forward_group_norm(&self.gn2, &h)?.gelu_erf()?;
        let h = self.conv2.forward(&h)?;
        x + h
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScaleOp {
    None,
    DownHalf,
    Up2x,
}

struct UNetBlock {
    pre_conv: Conv2d,
    res1: PreactResBlock,
    res2: PreactResBlock,
    scale: ScaleOp,
}

impl UNetBlock {
    fn load(ws: &WeightStore, prefix: &str, out_dim: usize, scale: ScaleOp) -> Result<Self> {
        Ok(Self {
            pre_conv: Conv2d::load(ws, &format!("{prefix}.pre_conv"), 1)?,
            res1: PreactResBlock::load(ws, &format!("{prefix}.res_block1"), out_dim)?,
            res2: PreactResBlock::load(ws, &format!("{prefix}.res_block2"), out_dim)?,
            scale,
        })
    }

    fn forward(&self, x: &Tensor, skip: Option<&Tensor>) -> candle_core::Result<(Tensor, Tensor)> {
        let mut h = match self.scale {
            ScaleOp::Up2x => upsample_nearest_2x(x)?,
            _ => x.clone(),
        };
        if let Some(s) = skip {
            h = (&h + s)?;
        }
        h = self.pre_conv.forward(&h)?;
        h = self.res1.forward(&h)?;
        h = self.res2.forward(&h)?;
        let out = match self.scale {
            ScaleOp::DownHalf => downsample_nearest_half(&h)?,
            _ => h.clone(),
        };
        Ok((out, h))
    }
}

pub struct Denoiser {
    input_proj: Conv2d,
    encoder_blocks: Vec<UNetBlock>,
    middle_blocks: Vec<UNetBlock>,
    decoder_blocks: Vec<UNetBlock>,
    head_conv1: Conv2d,
    head_conv2: Conv2d,
    window: Vec<f32>,
    n_fft: usize,
    hop_size: usize,
    device: Device,
    dtype: DType,
}

impl Denoiser {
    pub fn load(ws: &WeightStore) -> Result<Self> {
        let hidden = 16usize;
        let num_blocks = 4usize;
        let p = "denoiser.net";

        let input_proj = Conv2d::load(ws, &format!("{p}.input_proj"), 1)?;
        let mut encoder_blocks = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            let out_dim = hidden * (1 << (i + 1));
            encoder_blocks.push(UNetBlock::load(
                ws,
                &format!("{p}.encoder_blocks.{i}"),
                out_dim,
                ScaleOp::DownHalf,
            )?);
        }
        let mid_dim = hidden * (1 << num_blocks);
        let middle_blocks = vec![
            UNetBlock::load(ws, &format!("{p}.middle_blocks.0"), mid_dim, ScaleOp::None)?,
            UNetBlock::load(ws, &format!("{p}.middle_blocks.1"), mid_dim, ScaleOp::None)?,
        ];
        let mut decoder_blocks = Vec::with_capacity(num_blocks);
        for idx in 0..num_blocks {
            let i = num_blocks - 1 - idx;
            let out_dim = hidden * (1 << i);
            decoder_blocks.push(UNetBlock::load(
                ws,
                &format!("{p}.decoder_blocks.{idx}"),
                out_dim,
                ScaleOp::Up2x,
            )?);
        }
        let head_conv1 = Conv2d::load(ws, &format!("{p}.head.0"), 1)?;
        let head_conv2 = Conv2d::load(ws, &format!("{p}.head.2"), 0)?;

        let hop_size = 420usize;
        let n_fft = hop_size * 4; // 1680
        let window = hann_window_periodic(n_fft);

        Ok(Self {
            input_proj,
            encoder_blocks,
            middle_blocks,
            decoder_blocks,
            head_conv1,
            head_conv2,
            window,
            n_fft,
            hop_size,
            device: ws.device().clone(),
            dtype: ws.dtype(),
        })
    }

    /// Denoise a 1D mono waveform (at 44.1 kHz, normalized or raw). Returns denoised mono waveform
    /// with the exact same sample count.
    pub fn forward(&self, wav: &[f32]) -> Result<Vec<f32>> {
        let orig_len = wav.len();
        let abs_max = wav.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        let norm_scale = abs_max + 1e-7;
        let norm_wav: Vec<f32> = wav.iter().map(|&s| s / norm_scale).collect();

        // STFT with reflect padding, drop last frame to match denoiser.py:70
        let (spec, n_freq, n_frames_full) = stft_1d(
            &norm_wav,
            self.n_fft,
            self.hop_size,
            &self.window,
            PadMode::Reflect,
        );
        let t = n_frames_full.saturating_sub(1);
        if t == 0 {
            return Ok(vec![0.0; orig_len]);
        }

        let plane = n_freq * t;
        let mut mag = vec![0.0f32; plane];
        let mut cos = vec![0.0f32; plane];
        let mut sin = vec![0.0f32; plane];
        for f in 0..n_freq {
            for fr in 0..t {
                let c = spec[f * n_frames_full + fr];
                let m = c.re.hypot(c.im);
                let phi = c.im.atan2(c.re);
                let idx = f * t + fr;
                mag[idx] = m;
                cos[idx] = phi.cos();
                sin[idx] = phi.sin();
            }
        }

        let mut stacked = Vec::with_capacity(3 * plane);
        stacked.extend_from_slice(&mag);
        stacked.extend_from_slice(&cos);
        stacked.extend_from_slice(&sin);

        let x = Tensor::from_vec(stacked, (1, 3, n_freq, t), &Device::Cpu)
            .and_then(|v| v.to_dtype(self.dtype))
            .and_then(|v| v.to_device(&self.device))
            .map_err(map_candle)?;

        let pred = self.forward_unet(&x).map_err(map_candle)?;
        let pred_cpu = pred
            .to_device(&Device::Cpu)
            .and_then(|v| v.to_dtype(DType::F32))
            .and_then(|v| v.flatten_all())
            .and_then(|v| v.to_vec1::<f32>())
            .map_err(map_candle)?;

        let mask_p = &pred_cpu[0..plane];
        let real_p = &pred_cpu[plane..2 * plane];
        let imag_p = &pred_cpu[2 * plane..3 * plane];

        // Reconstruct separated complex spectrogram + replicate-pad 1 frame on right
        let t_out = t + 1;
        let mut sep_spec = vec![Complex::new(0.0f32, 0.0f32); n_freq * t_out];
        let eps = 1e-7f32;
        for f in 0..n_freq {
            for fr in 0..t {
                let idx = f * t + fr;
                let sep_mag = (mag[idx] * mask_p[idx]).max(0.0);
                let r = real_p[idx];
                let im = imag_p[idx];
                let rmag = (r * r + im * im + eps).sqrt();
                let cos_res = r / rmag;
                let sin_res = im / rmag;
                let sep_cos = cos[idx] * cos_res - sin[idx] * sin_res;
                let sep_sin = sin[idx] * cos_res + cos[idx] * sin_res;
                sep_spec[f * t_out + fr] = Complex::new(sep_mag * sep_cos, sep_mag * sep_sin);
            }
            // Replicate last frame (denoiser.py:109)
            sep_spec[f * t_out + t] = sep_spec[f * t_out + (t - 1)];
        }

        let mut out = istft_1d(
            &sep_spec,
            n_freq,
            t_out,
            self.n_fft,
            self.hop_size,
            &self.window,
        );
        if out.len() < orig_len {
            out.resize(orig_len, 0.0);
        } else {
            out.truncate(orig_len);
        }
        Ok(out)
    }

    fn forward_unet(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        let sf = 1usize << self.encoder_blocks.len(); // 16
        let hpad = (sf - (h % sf)) % sf;
        let wpad = (sf - (w % sf)) % sf;

        let mut cur = x.clone();
        if hpad > 0 {
            cur = cur.pad_with_zeros(2, 0, hpad)?;
        }
        if wpad > 0 {
            cur = cur.pad_with_zeros(3, 0, wpad)?;
        }

        cur = self.input_proj.forward(&cur)?;
        let mut skips = Vec::with_capacity(self.encoder_blocks.len());
        for blk in &self.encoder_blocks {
            let (next, s) = blk.forward(&cur, None)?;
            cur = next;
            skips.push(s);
        }
        for blk in &self.middle_blocks {
            let (next, _) = blk.forward(&cur, None)?;
            cur = next;
        }
        for (blk, s) in self.decoder_blocks.iter().zip(skips.iter().rev()) {
            let (next, _) = blk.forward(&cur, Some(s))?;
            cur = next;
        }
        cur = self.head_conv1.forward(&cur)?.gelu_erf()?;
        cur = self.head_conv2.forward(&cur)?;
        cur = cur.narrow(2, 0, h)?.narrow(3, 0, w)?.contiguous()?;

        // Apply sigmoid to channel 0 (mag_mask), tanh to channels 1..3 (real, imag)
        let c0 = sigmoid(&cur.narrow(1, 0, 1)?)?;
        let c12 = cur.narrow(1, 1, 2)?.tanh()?;
        Tensor::cat(&[c0, c12], 1)
    }
}
