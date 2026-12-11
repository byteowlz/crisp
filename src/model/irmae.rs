//! IRMAE encoder & decoder (`resemble_enhance/enhancer/lcfm/irmae.py`).

use crate::{
    model::ops::{forward_group_norm, load_group_norm, Conv1d, ConvPadMode},
    weights::WeightStore,
    Result,
};
use candle_core::Tensor;
use candle_nn::GroupNorm;

struct ResBlock {
    gns: [GroupNorm; 4],
    convs: [Conv1d; 4],
}

impl ResBlock {
    fn load(ws: &WeightStore, prefix: &str) -> Result<Self> {
        let dilations = [1usize, 2, 4, 8];
        let mut gns = Vec::with_capacity(4);
        let mut convs = Vec::with_capacity(4);
        for (i, &d) in dilations.iter().enumerate() {
            let gn_idx = i * 3;
            let conv_idx = i * 3 + 2;
            gns.push(load_group_norm(ws, &format!("{prefix}.{gn_idx}"), 32)?);
            convs.push(Conv1d::load(
                ws,
                &format!("{prefix}.{conv_idx}"),
                d,
                1,
                d,
                true,
                ConvPadMode::Zero,
            )?);
        }
        Ok(Self {
            gns: gns.try_into().ok().unwrap(),
            convs: convs.try_into().ok().unwrap(),
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let mut h = x.clone();
        for (gn, conv) in self.gns.iter().zip(self.convs.iter()) {
            h = forward_group_norm(gn, &h)?.gelu_erf()?;
            h = conv.forward(&h)?;
        }
        x + h
    }
}

pub struct Irmae {
    enc_in: Conv1d,
    enc_blocks: Vec<ResBlock>,
    enc_irms: Vec<Conv1d>,
    dec_in: Conv1d,
    dec_blocks: Vec<ResBlock>,
    dec_out: Conv1d,
}

impl Irmae {
    pub fn load(ws: &WeightStore) -> Result<Self> {
        let ep = "lcfm.ae.encoder";
        let enc_in = Conv1d::load(ws, &format!("{ep}.0"), 1, 1, 1, true, ConvPadMode::Zero)?;
        let mut enc_blocks = Vec::with_capacity(4);
        for i in 1..=4 {
            enc_blocks.push(ResBlock::load(ws, &format!("{ep}.{i}"))?);
        }
        let mut enc_irms = Vec::with_capacity(4);
        for i in 5..=8 {
            enc_irms.push(Conv1d::load(
                ws,
                &format!("{ep}.{i}"),
                0,
                1,
                1,
                false,
                ConvPadMode::Zero,
            )?);
        }

        let dp = "lcfm.ae.decoder";
        let dec_in = Conv1d::load(ws, &format!("{dp}.0"), 1, 1, 1, true, ConvPadMode::Zero)?;
        let mut dec_blocks = Vec::with_capacity(4);
        for i in 1..=4 {
            dec_blocks.push(ResBlock::load(ws, &format!("{dp}.{i}"))?);
        }
        let dec_out = Conv1d::load(ws, &format!("{dp}.5"), 0, 1, 1, true, ConvPadMode::Zero)?;

        Ok(Self {
            enc_in,
            enc_blocks,
            enc_irms,
            dec_in,
            dec_blocks,
            dec_out,
        })
    }

    pub fn encode(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let mut h = self.enc_in.forward(x)?;
        for blk in &self.enc_blocks {
            h = blk.forward(&h)?;
        }
        for irm in &self.enc_irms {
            h = irm.forward(&h)?;
        }
        h.tanh()
    }

    pub fn decode(&self, z: &Tensor) -> candle_core::Result<Tensor> {
        let mut h = self.dec_in.forward(z)?;
        for blk in &self.dec_blocks {
            h = blk.forward(&h)?;
        }
        self.dec_out.forward(&h)
    }
}
