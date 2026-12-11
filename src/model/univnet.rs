//! UnivNet vocoder with AMPBlock (SnakeBeta + alias-free Kaiser resample) and LVCBlock
//! (`resemble_enhance/enhancer/univnet/`). Uses single-GEMM 3D matmul LVC and reshaped
//! `(B*C, 1, T)` depthwise resampling to avoid per-channel GPU launch overhead.

use crate::{
    model::ops::{
        leaky_relu, map_candle, pad_replicate_1d, pad_zero_1d, sigmoid, Conv1d, ConvPadMode,
        ConvTranspose1d,
    },
    weights::WeightStore,
    Result,
};
use candle_core::{DType, Device, Tensor};
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

struct SnakeBeta {
    alpha: Tensor,    // (1, C, 1)
    inv_beta: Tensor, // (1, C, 1)
}

impl SnakeBeta {
    fn load(ws: &WeightStore, prefix: &str) -> Result<Self> {
        let log_a = ws.get(&format!("{prefix}.log_alpha"))?;
        let log_b = ws.get(&format!("{prefix}.log_beta"))?;
        let c = log_a.dim(0).map_err(map_candle)?;
        let alpha = log_a
            .to_dtype(DType::F32)
            .and_then(|t| t.exp())
            .and_then(|t| t.clamp(1e-2f32, 50.0f32))
            .and_then(|t| t.to_dtype(ws.dtype()))
            .and_then(|t| t.reshape((1, c, 1)))
            .map_err(map_candle)?;
        let inv_beta = log_b
            .to_dtype(DType::F32)
            .and_then(|t| t.exp())
            .and_then(|t| t.clamp(1e-2f32, 50.0f32))
            .and_then(|t| t.recip())
            .and_then(|t| t.to_dtype(ws.dtype()))
            .and_then(|t| t.reshape((1, c, 1)))
            .map_err(map_candle)?;
        Ok(Self { alpha, inv_beta })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let s = x.broadcast_mul(&self.alpha)?.sin()?.sqr()?;
        x + s.broadcast_mul(&self.inv_beta)?
    }
}

struct UpSample1d {
    filter: Tensor, // (1, 1, 12)
    ratio: usize,
    pad: usize,
    pad_left: usize,
    pad_right: usize,
}

impl UpSample1d {
    fn load(ws: &WeightStore, prefix: &str) -> Result<Self> {
        let filter = ws.get(&format!("{prefix}.filter"))?; // (1, 1, 12)
        let k = filter.dim(2).map_err(map_candle)?;
        let ratio = 2usize;
        let pad = k / ratio - 1; // 5
        let pad_left = pad * ratio + (k - ratio) / 2; // 15
        let pad_right = pad * ratio + (k - ratio).div_ceil(2); // 15
        Ok(Self {
            filter,
            ratio,
            pad,
            pad_left,
            pad_right,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, c, _t) = x.dims3()?;
        let xp = pad_replicate_1d(x, self.pad, self.pad)?;
        let t_pad = xp.dim(2)?;
        // All C channels share the identical (1, 1, 12) filter -> flatten (B*C, 1, T_pad) for 1 GPU call!
        let flat = xp.reshape((b * c, 1, t_pad))?;
        let up =
            (flat.conv_transpose1d(&self.filter, 0, 0, self.ratio, 1, 1)? * (self.ratio as f64))?;
        let full_len = up.dim(2)?;
        let out_len = full_len - self.pad_left - self.pad_right;
        up.narrow(2, self.pad_left, out_len)?
            .contiguous()?
            .reshape((b, c, out_len))
    }
}

struct DownSample1d {
    filter: Tensor, // (1, 1, 12)
    stride: usize,
    pad_left: usize,
    pad_right: usize,
}

impl DownSample1d {
    fn load(ws: &WeightStore, prefix: &str) -> Result<Self> {
        let filter = ws.get(&format!("{prefix}.lowpass.filter"))?; // (1, 1, 12)
        let k = filter.dim(2).map_err(map_candle)?;
        let even = k % 2 == 0;
        let pad_left = k / 2 - usize::from(even); // 5
        let pad_right = k / 2; // 6
        Ok(Self {
            filter,
            stride: 2,
            pad_left,
            pad_right,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, c, _t) = x.dims3()?;
        let xp = pad_replicate_1d(x, self.pad_left, self.pad_right)?;
        let t_pad = xp.dim(2)?;
        let flat = xp.reshape((b * c, 1, t_pad))?;
        let down = flat.conv1d(&self.filter, 0, self.stride, 1, 1)?;
        let t_out = down.dim(2)?;
        down.reshape((b, c, t_out))
    }
}

struct AmpLayer {
    conv1: Conv1d,
    upsample: UpSample1d,
    act: SnakeBeta,
    downsample: DownSample1d,
    conv2: Conv1d,
}

impl AmpLayer {
    fn load(ws: &WeightStore, prefix: &str, dilation: usize) -> Result<Self> {
        Ok(Self {
            conv1: Conv1d::load(
                ws,
                &format!("{prefix}.0"),
                dilation,
                1,
                dilation,
                true,
                ConvPadMode::Zero,
            )?,
            upsample: UpSample1d::load(ws, &format!("{prefix}.1.upsample"))?,
            act: SnakeBeta::load(ws, &format!("{prefix}.1.act"))?,
            downsample: DownSample1d::load(ws, &format!("{prefix}.1.downsample"))?,
            conv2: Conv1d::load(ws, &format!("{prefix}.2"), 1, 1, 1, true, ConvPadMode::Zero)?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.conv1.forward(x)?;
        let h = self.upsample.forward(&h)?;
        let h = self.act.forward(&h)?;
        let h = self.downsample.forward(&h)?;
        self.conv2.forward(&h)
    }
}

struct AmpBlock {
    layers: [AmpLayer; 3],
}

impl AmpBlock {
    fn load(ws: &WeightStore, prefix: &str) -> Result<Self> {
        let l0 = AmpLayer::load(ws, &format!("{prefix}.0"), 1)?;
        let l1 = AmpLayer::load(ws, &format!("{prefix}.1"), 3)?;
        let l2 = AmpLayer::load(ws, &format!("{prefix}.2"), 5)?;
        Ok(Self {
            layers: [l0, l1, l2],
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let mut h = x.clone();
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        x + h
    }
}

struct KernelPredictor {
    input_conv: Conv1d,
    residual_convs: [(Conv1d, Conv1d); 3],
    kernel_conv: Conv1d,
    bias_conv: Conv1d,
    conv_layers: usize,
    in_ch: usize,
    out_ch: usize,
    k_size: usize,
}

impl KernelPredictor {
    fn load(ws: &WeightStore, prefix: &str, in_ch: usize) -> Result<Self> {
        let input_conv = Conv1d::load(
            ws,
            &format!("{prefix}.input_conv.0"),
            2,
            1,
            1,
            true,
            ConvPadMode::Zero,
        )?;
        let mut res = Vec::with_capacity(3);
        for i in 0..3 {
            let c1 = Conv1d::load(
                ws,
                &format!("{prefix}.residual_convs.{i}.1"),
                1,
                1,
                1,
                true,
                ConvPadMode::Zero,
            )?;
            let c2 = Conv1d::load(
                ws,
                &format!("{prefix}.residual_convs.{i}.3"),
                1,
                1,
                1,
                true,
                ConvPadMode::Zero,
            )?;
            res.push((c1, c2));
        }
        let kernel_conv = Conv1d::load(
            ws,
            &format!("{prefix}.kernel_conv"),
            1,
            1,
            1,
            true,
            ConvPadMode::Zero,
        )?;
        let bias_conv = Conv1d::load(
            ws,
            &format!("{prefix}.bias_conv"),
            1,
            1,
            1,
            true,
            ConvPadMode::Zero,
        )?;
        Ok(Self {
            input_conv,
            residual_convs: res.try_into().ok().unwrap(),
            kernel_conv,
            bias_conv,
            conv_layers: 4,
            in_ch,
            out_ch: 2 * in_ch,
            k_size: 3,
        })
    }

    fn forward(&self, c: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let (b, _, cond_len) = c.dims3()?;
        let mut h = leaky_relu(&self.input_conv.forward(c)?, 0.2)?;
        for (c1, c2) in &self.residual_convs {
            let r = leaky_relu(&c1.forward(&h)?, 0.2)?;
            let r = leaky_relu(&c2.forward(&r)?, 0.2)?;
            h = (&h + &r)?;
        }
        let k = self.kernel_conv.forward(&h)?.contiguous()?.reshape((
            b,
            self.conv_layers,
            self.in_ch,
            self.out_ch,
            self.k_size,
            cond_len,
        ))?;
        let bias = self.bias_conv.forward(&h)?.contiguous()?.reshape((
            b,
            self.conv_layers,
            self.out_ch,
            cond_len,
        ))?;
        Ok((k, bias))
    }
}

struct LvcBlock {
    convt_pre: ConvTranspose1d,
    amp_block: AmpBlock,
    kernel_predictor: KernelPredictor,
    conv_blocks: [Conv1d; 4],
    cond_hop_length: usize,
    in_ch: usize,
}

impl LvcBlock {
    fn load(
        ws: &WeightStore,
        prefix: &str,
        in_ch: usize,
        stride: usize,
        hop_len: usize,
    ) -> Result<Self> {
        let pad = stride / 2 + (stride % 2);
        let out_pad = stride % 2;
        let convt_pre =
            ConvTranspose1d::load(ws, &format!("{prefix}.convt_pre.1"), stride, pad, out_pad)?;
        let amp_block = AmpBlock::load(ws, &format!("{prefix}.amp_block"))?;
        let kernel_predictor =
            KernelPredictor::load(ws, &format!("{prefix}.kernel_predictor"), in_ch)?;
        let dilations = [1usize, 3, 9, 27];
        let mut convs = Vec::with_capacity(4);
        for (i, &d) in dilations.iter().enumerate() {
            convs.push(Conv1d::load(
                ws,
                &format!("{prefix}.conv_blocks.{i}.1"),
                d,
                1,
                d,
                true,
                ConvPadMode::Zero,
            )?);
        }
        Ok(Self {
            convt_pre,
            amp_block,
            kernel_predictor,
            conv_blocks: convs.try_into().ok().unwrap(),
            cond_hop_length: hop_len,
            in_ch,
        })
    }

    fn forward(&self, x: &Tensor, c: &Tensor) -> candle_core::Result<Tensor> {
        let mut h = self.convt_pre.forward(&leaky_relu(x, 0.2)?)?;
        h = self.amp_block.forward(&h)?;
        let (kernels, biases) = self.kernel_predictor.forward(c)?;

        for (i, conv) in self.conv_blocks.iter().enumerate() {
            let y = leaky_relu(&conv.forward(&leaky_relu(&h, 0.2)?)?, 0.2)?;
            let k_i = kernels.narrow(1, i, 1)?.squeeze(1)?; // (B, I, O, K=3, L)
            let b_i = biases.narrow(1, i, 1)?.squeeze(1)?; // (B, O, L)
            let lvc = location_variable_conv(&y, &k_i, &b_i, self.cond_hop_length)?;
            let gate = sigmoid(&lvc.narrow(1, 0, self.in_ch)?)?;
            let filter = lvc.narrow(1, self.in_ch, self.in_ch)?.tanh()?;
            h = (&h + (gate * filter)?)?;
        }
        Ok(h)
    }
}

/// Fast batched-matmul location-variable convolution (`dilation=1, kernel_size=3`).
/// `x`: `(B, I, L * S)`, `kernel`: `(B, I, O, 3, L)`, `bias`: `(B, O, L)`.
fn location_variable_conv(
    x: &Tensor,
    kernel: &Tensor,
    bias: &Tensor,
    hop_size: usize,
) -> candle_core::Result<Tensor> {
    let (b, i_ch, in_len) = x.dims3()?;
    let (_, _, o_ch, k_sz, l_len) = kernel.dims5()?;
    debug_assert_eq!(k_sz, 3);
    debug_assert_eq!(in_len, l_len * hop_size);

    let x_pad = pad_zero_1d(x, 1, 1)?; // (B, I, L*S + 2)
    let x0 = x_pad
        .narrow(2, 0, in_len)?
        .reshape((b, i_ch, l_len, hop_size))?;
    let x1 = x_pad
        .narrow(2, 1, in_len)?
        .reshape((b, i_ch, l_len, hop_size))?;
    let x2 = x_pad
        .narrow(2, 2, in_len)?
        .reshape((b, i_ch, l_len, hop_size))?;
    // (B, I, L, S, 3) -> permute (0, 2, 3, 1, 4) -> (B*L, S, I*3)
    let xl = Tensor::stack(&[x0, x1, x2], 4)?
        .permute((0, 2, 3, 1, 4))?
        .contiguous()?
        .reshape((b * l_len, hop_size, i_ch * 3))?;

    // kernel: (B, I, O, 3, L) -> permute (0, 4, 1, 3, 2) -> (B*L, I*3, O)
    let kl = kernel
        .permute((0, 4, 1, 3, 2))?
        .contiguous()?
        .reshape((b * l_len, i_ch * 3, o_ch))?;

    // (B*L, S, O) + bias (B*L, 1, O)
    let b_l = bias
        .permute((0, 2, 1))?
        .contiguous()?
        .reshape((b * l_len, 1, o_ch))?;
    let out = xl.matmul(&kl)?.broadcast_add(&b_l)?;

    // (B, L, S, O) -> (B, O, L, S) -> (B, O, L*S)
    out.reshape((b, l_len, hop_size, o_ch))?
        .permute((0, 3, 1, 2))?
        .contiguous()?
        .reshape((b, o_ch, in_len))
}

pub struct UnivNet {
    conv_pre: Conv1d,
    blocks: Vec<LvcBlock>,
    conv_post: Conv1d,
    d_noise: usize,
    scale_factor: usize,
    device: Device,
    dtype: DType,
}

impl UnivNet {
    pub fn load(ws: &WeightStore) -> Result<Self> {
        let nc = 96usize;
        let conv_pre = Conv1d::load(ws, "vocoder.conv_pre", 3, 1, 1, true, ConvPadMode::Reflect)?;
        let strides = [7usize, 5, 4, 3];
        let mut hop = 1usize;
        let mut blocks = Vec::with_capacity(4);
        for (i, &s) in strides.iter().enumerate() {
            hop *= s;
            blocks.push(LvcBlock::load(
                ws,
                &format!("vocoder.blocks.{i}"),
                nc,
                s,
                hop,
            )?);
        }
        let conv_post = Conv1d::load(
            ws,
            "vocoder.conv_post.1",
            3,
            1,
            1,
            true,
            ConvPadMode::Reflect,
        )?;

        Ok(Self {
            conv_pre,
            blocks,
            conv_post,
            d_noise: 128,
            scale_factor: 420,
            device: ws.device().clone(),
            dtype: ws.dtype(),
        })
    }

    pub fn forward(&self, feat: &Tensor, seed: u64) -> candle_core::Result<Tensor> {
        let npad = 10usize;
        let x = pad_zero_1d(feat, 0, npad)?;
        let (b, _, t) = x.dims3()?;

        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let noise_vec: Vec<f32> = (0..(b * self.d_noise * t))
            .map(|_| rng.sample::<f32, _>(StandardNormal))
            .collect();
        let mut z = Tensor::from_vec(noise_vec, (b, self.d_noise, t), &Device::Cpu)?
            .to_dtype(self.dtype)?
            .to_device(&self.device)?;

        z = self.conv_pre.forward(&z)?;
        for blk in &self.blocks {
            z = blk.forward(&z, &x)?;
        }
        z = self.conv_post.forward(&leaky_relu(&z, 0.2)?)?.tanh()?;
        let total = z.dim(2)?;
        let trim = self.scale_factor * npad;
        z.narrow(2, 0, total - trim)?.squeeze(1)
    }
}
