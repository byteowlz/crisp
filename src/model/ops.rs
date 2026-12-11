//! Shared Candle neural network primitives for Resemble Enhance.

use crate::{weights::WeightStore, Error, Result};
use candle_core::{DType, Tensor};
use candle_nn::{GroupNorm, Module};

pub fn map_candle(err: candle_core::Error) -> Error {
    Error::new("inference_failed", err)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvPadMode {
    Zero,
    Reflect,
    Replicate,
}

pub struct Conv1d {
    weight: Tensor,
    /// Pre-squeezed `(C_out, C_in)` weight when `k_size == 1, stride == 1, padding == 0`
    /// so we run a single direct GEMM with zero `im2col1d` copy or output transpose.
    pointwise_w: Option<Tensor>,
    bias: Option<Tensor>,
    padding: usize,
    stride: usize,
    dilation: usize,
    pad_mode: ConvPadMode,
}

impl Conv1d {
    pub fn load(
        ws: &WeightStore,
        prefix: &str,
        padding: usize,
        stride: usize,
        dilation: usize,
        has_bias: bool,
        pad_mode: ConvPadMode,
    ) -> Result<Self> {
        let weight = ws.get(&format!("{prefix}.weight"))?;
        let (_, _, k_size) = weight.dims3().map_err(map_candle)?;
        let pointwise_w = if k_size == 1 && stride == 1 && padding == 0 {
            Some(weight.squeeze(2).map_err(map_candle)?)
        } else {
            None
        };
        let bias = if has_bias {
            let b = ws.get(&format!("{prefix}.bias"))?;
            let c_out = b.dim(0).map_err(map_candle)?;
            Some(b.reshape((1, c_out, 1)).map_err(map_candle)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            pointwise_w,
            bias,
            padding,
            stride,
            dilation,
            pad_mode,
        })
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = if let Some(w2d) = &self.pointwise_w {
            let b = x.dim(0)?;
            if b == 1 {
                w2d.matmul(&x.squeeze(0)?)?.unsqueeze(0)?
            } else {
                w2d.broadcast_left(b)?.matmul(x)?
            }
        } else {
            let (x_in, conv_pad) = match (self.pad_mode, self.padding) {
                (_, 0) => (x.clone(), 0),
                (ConvPadMode::Zero, p) => (x.clone(), p),
                (ConvPadMode::Reflect, p) => (pad_reflect_1d(x, p, p)?, 0),
                (ConvPadMode::Replicate, p) => (pad_replicate_1d(x, p, p)?, 0),
            };
            x_in.conv1d(&self.weight, conv_pad, self.stride, self.dilation, 1)?
        };
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

/// Fast `ConvTranspose1d` that always executes with `padding=0, output_padding=0` so Candle's
/// Metal backend takes the fast `col2im1d` + GEMM path, then crops the exact output window.
pub struct ConvTranspose1d {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: usize,
    padding: usize,
    output_padding: usize,
}

impl ConvTranspose1d {
    pub fn load(
        ws: &WeightStore,
        prefix: &str,
        stride: usize,
        padding: usize,
        output_padding: usize,
    ) -> Result<Self> {
        let weight = ws.get(&format!("{prefix}.weight"))?;
        let bias = ws.get(&format!("{prefix}.bias"))?;
        let c_out = bias.dim(0).map_err(map_candle)?;
        Ok(Self {
            weight,
            bias: Some(bias.reshape((1, c_out, 1)).map_err(map_candle)?),
            stride,
            padding,
            output_padding,
        })
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = x.conv_transpose1d(&self.weight, 0, 0, self.stride, 1, 1)?;
        let full_len = y.dim(2)?;
        let trim_right = self.padding.saturating_sub(self.output_padding);
        let out_len = full_len - self.padding - trim_right;
        let y = if self.padding > 0 || trim_right > 0 {
            y.narrow(2, self.padding, out_len)?.contiguous()?
        } else {
            y
        };
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

pub struct Conv2d {
    weight: Tensor,
    bias: Option<Tensor>,
    padding: usize,
    stride: usize,
    dilation: usize,
}

impl Conv2d {
    pub fn load(ws: &WeightStore, prefix: &str, padding: usize) -> Result<Self> {
        let weight = ws.get(&format!("{prefix}.weight"))?;
        let bias = ws.get(&format!("{prefix}.bias"))?;
        let c_out = bias.dim(0).map_err(map_candle)?;
        Ok(Self {
            weight,
            bias: Some(bias.reshape((1, c_out, 1, 1)).map_err(map_candle)?),
            padding,
            stride: 1,
            dilation: 1,
        })
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = x.conv2d(&self.weight, self.padding, self.stride, self.dilation, 1)?;
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

pub fn load_group_norm(ws: &WeightStore, prefix: &str, num_groups: usize) -> Result<GroupNorm> {
    let w = ws.get(&format!("{prefix}.weight"))?;
    let b = ws.get(&format!("{prefix}.bias"))?;
    let c = w.dim(0).map_err(map_candle)?;
    GroupNorm::new(w, b, c, num_groups, 1e-5).map_err(map_candle)
}

pub fn forward_group_norm(gn: &GroupNorm, x: &Tensor) -> candle_core::Result<Tensor> {
    gn.forward(x)
}

/// Non-affine `nn.InstanceNorm1d(eps=1e-5)` over `(B, C, T)`.
pub fn instance_norm_1d(x: &Tensor, eps: f64) -> candle_core::Result<Tensor> {
    let dtype = x.dtype();
    let xf = if dtype != DType::F32 {
        x.to_dtype(DType::F32)?
    } else {
        x.clone()
    };
    let len = xf.dim(2)? as f64;
    let mean = (xf.sum_keepdim(2)? / len)?;
    let centered = xf.broadcast_sub(&mean)?;
    let var = (centered.sqr()?.sum_keepdim(2)? / len)?;
    let normed = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
    if dtype != DType::F32 {
        normed.to_dtype(dtype)
    } else {
        Ok(normed)
    }
}

pub fn leaky_relu(x: &Tensor, negative_slope: f64) -> candle_core::Result<Tensor> {
    candle_nn::ops::leaky_relu(x, negative_slope)
}

pub fn sigmoid(x: &Tensor) -> candle_core::Result<Tensor> {
    candle_nn::ops::sigmoid(x)
}

/// 1D reflect padding along the last dimension `(B, C, T)`.
pub fn pad_reflect_1d(x: &Tensor, left: usize, right: usize) -> candle_core::Result<Tensor> {
    let t = x.dim(2)?;
    let mut parts = Vec::with_capacity(left + 1 + right);
    for i in (1..=left).rev() {
        let idx = i.min(t - 1);
        parts.push(x.narrow(2, idx, 1)?);
    }
    parts.push(x.clone());
    for i in 1..=right {
        let idx = t.saturating_sub(1 + i);
        parts.push(x.narrow(2, idx, 1)?);
    }
    Tensor::cat(&parts, 2)
}

/// 1D replicate padding along the last dimension `(B, C, T)`.
pub fn pad_replicate_1d(x: &Tensor, left: usize, right: usize) -> candle_core::Result<Tensor> {
    let (b, c, t) = x.dims3()?;
    let mut parts = Vec::with_capacity(3);
    if left > 0 {
        parts.push(
            x.narrow(2, 0, 1)?
                .broadcast_as((b, c, left))?
                .contiguous()?,
        );
    }
    parts.push(x.clone());
    if right > 0 {
        parts.push(
            x.narrow(2, t - 1, 1)?
                .broadcast_as((b, c, right))?
                .contiguous()?,
        );
    }
    Tensor::cat(&parts, 2)
}

/// 1D zero padding along the last dimension `(B, C, T)`.
pub fn pad_zero_1d(x: &Tensor, left: usize, right: usize) -> candle_core::Result<Tensor> {
    if left == 0 && right == 0 {
        return Ok(x.clone());
    }
    x.pad_with_zeros(2, left, right)
}

/// Nearest-neighbor 2x upsample on `(B, C, H, W)` matching `nn.Upsample(scale_factor=2)`.
pub fn upsample_nearest_2x(x: &Tensor) -> candle_core::Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    x.unsqueeze(3)?
        .broadcast_as((b, c, h, 2, w))?
        .contiguous()?
        .reshape((b, c, h * 2, w))?
        .unsqueeze(4)?
        .broadcast_as((b, c, h * 2, w, 2))?
        .contiguous()?
        .reshape((b, c, h * 2, w * 2))
}

/// Nearest-neighbor 0.5x downsample on even `(B, C, H, W)` matching `nn.Upsample(scale_factor=0.5)`.
pub fn downsample_nearest_half(x: &Tensor) -> candle_core::Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    x.reshape((b, c, h / 2, 2, w / 2, 2))?
        .narrow(3, 0, 1)?
        .narrow(5, 0, 1)?
        .contiguous()?
        .reshape((b, c, h / 2, w / 2))
}
