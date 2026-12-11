//! Pure-Rust broadcast voice mastering chain (RBJ biquad EQ, split-band de-esser,
//! feed-forward compressor, EBU R128 loudness normalization, and soft-clip brickwall limiter).

use ebur128::{EbuR128, Mode as EbuMode};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MasterPreset {
    Podcast,
    Natural,
}

impl MasterPreset {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "podcast" => Some(Self::Podcast),
            "natural" => Some(Self::Natural),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn from_coeffs(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn highpass(sr: f64, freq: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * (freq / sr).min(0.49);
        let c = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        Self::from_coeffs(
            (1.0 + c) * 0.5,
            -(1.0 + c),
            (1.0 + c) * 0.5,
            1.0 + alpha,
            -2.0 * c,
            1.0 - alpha,
        )
    }

    fn peaking(sr: f64, freq: f64, q: f64, gain_db: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr).min(0.49);
        let c = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        Self::from_coeffs(
            1.0 + alpha * a,
            -2.0 * c,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * c,
            1.0 - alpha / a,
        )
    }

    fn low_shelf(sr: f64, freq: f64, slope: f64, gain_db: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr).min(0.49);
        let c = w0.cos();
        let alpha = w0.sin() * 0.5 * ((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0).max(0.0).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        Self::from_coeffs(
            a * ((a + 1.0) - (a - 1.0) * c + two_sqrt_a_alpha),
            2.0 * a * ((a - 1.0) - (a + 1.0) * c),
            a * ((a + 1.0) - (a - 1.0) * c - two_sqrt_a_alpha),
            (a + 1.0) + (a - 1.0) * c + two_sqrt_a_alpha,
            -2.0 * ((a - 1.0) + (a + 1.0) * c),
            (a + 1.0) + (a - 1.0) * c - two_sqrt_a_alpha,
        )
    }

    fn high_shelf(sr: f64, freq: f64, slope: f64, gain_db: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr).min(0.49);
        let c = w0.cos();
        let alpha = w0.sin() * 0.5 * ((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0).max(0.0).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        Self::from_coeffs(
            a * ((a + 1.0) + (a - 1.0) * c + two_sqrt_a_alpha),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
            a * ((a + 1.0) + (a - 1.0) * c - two_sqrt_a_alpha),
            (a + 1.0) - (a - 1.0) * c + two_sqrt_a_alpha,
            2.0 * ((a - 1.0) - (a + 1.0) * c),
            (a + 1.0) - (a - 1.0) * c - two_sqrt_a_alpha,
        )
    }

    fn bandpass(sr: f64, freq: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * (freq / sr).min(0.49);
        let c = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        Self::from_coeffs(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Apply the pure-Rust broadcast mastering chain in-place.
pub fn apply_mastering(samples: &mut [f32], sr: u32, preset: MasterPreset) {
    if samples.is_empty() {
        return;
    }
    let srf = sr as f64;

    // 1. Tone EQ (matches CrispVoice's blind-A/B tuned curve)
    let mut eq = [
        Biquad::highpass(srf, 75.0, 0.707),
        Biquad::low_shelf(srf, 160.0, 0.7, 3.5),
        Biquad::peaking(srf, 280.0, 0.9, -1.5),
        Biquad::peaking(srf, 400.0, 1.2, 1.5),
        Biquad::high_shelf(srf, 9000.0, 0.7, 2.5),
        Biquad::high_shelf(srf, 10000.0, 0.7, 1.0),
    ];

    // 2. Split-band de-esser (7 kHz sibilance detector)
    let mut sib_bp = Biquad::bandpass(srf, 7200.0, 1.5);
    let deess_atk = (-1.0 / (0.002 * srf)).exp();
    let deess_rel = (-1.0 / (0.040 * srf)).exp();
    let mut sib_env = 0.0f64;
    let deess_thresh = 10.0f64.powf(-26.0 / 20.0);

    // 3. Compressor parameters
    let (thresh_db, ratio, atk_ms, rel_ms, makeup_db) = match preset {
        MasterPreset::Podcast => (-22.0, 2.0, 10.0, 180.0, 3.0),
        MasterPreset::Natural => (-20.0, 1.7, 12.0, 220.0, 2.0),
    };
    let comp_atk = (-1.0 / ((atk_ms * 1e-3) * srf)).exp();
    let comp_rel = (-1.0 / ((rel_ms * 1e-3) * srf)).exp();
    let makeup = 10.0f64.powf(makeup_db / 20.0);
    let mut comp_env = 1e-9f64;

    for s in samples.iter_mut() {
        let mut x = *s as f64;
        for f in &mut eq {
            x = f.process(x);
        }

        // Split-band de-esser
        let sib = sib_bp.process(x);
        let sa = sib.abs();
        let coeff = if sa > sib_env { deess_atk } else { deess_rel };
        sib_env = coeff * sib_env + (1.0 - coeff) * sa;
        if sib_env > deess_thresh {
            let over = sib_env / deess_thresh;
            let atten = (1.0 / over.powf(0.55)).max(0.45);
            x = (x - sib) + sib * atten;
        }

        // Feed-forward compressor
        let ax = x.abs().max(1e-9);
        let c = if ax > comp_env { comp_atk } else { comp_rel };
        comp_env = c * comp_env + (1.0 - c) * ax;
        let level_db = 20.0 * comp_env.log10();
        let gain_db = if level_db > thresh_db {
            (thresh_db - level_db) * (1.0 - 1.0 / ratio)
        } else {
            0.0
        };
        let gain = 10.0f64.powf(gain_db / 20.0) * makeup;
        *s = (x * gain) as f32;
    }

    // 4. EBU R128 loudness normalization to -19 LUFS
    if let Ok(mut ebu) = EbuR128::new(1, sr, EbuMode::I | EbuMode::TRUE_PEAK) {
        if ebu.add_frames_f32(samples).is_ok() {
            if let Ok(lufs) = ebu.loudness_global() {
                if lufs.is_finite() && lufs > -60.0 {
                    let target_lufs = -19.0;
                    let delta_db = (target_lufs - lufs).clamp(-18.0, 18.0);
                    let gain = 10.0f64.powf(delta_db / 20.0) as f32;
                    for s in samples.iter_mut() {
                        *s *= gain;
                    }
                }
            }
        }
    }

    // 5. Smooth brickwall peak limiter at -1.5 dBFS (0.841)
    let limit = 0.841f64;
    let lim_rel = (-1.0 / (0.050 * srf)).exp();
    let mut lim_gain = 1.0f64;
    for s in samples.iter_mut() {
        let x = *s as f64;
        let ax = x.abs();
        let desired = if ax > limit { limit / ax } else { 1.0 };
        if desired < lim_gain {
            lim_gain = desired; // instant attack
        } else {
            lim_gain = lim_rel * lim_gain + (1.0 - lim_rel) * desired;
        }
        *s = (x * lim_gain).clamp(-0.98, 0.98) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mastering_is_finite_and_respects_peak_ceiling() {
        let sr = 44_100u32;
        let mut sig: Vec<f32> = (0..sr as usize * 2)
            .map(|i| (2.0 * PI * 300.0 * i as f64 / sr as f64).sin() as f32 * 0.2)
            .collect();
        apply_mastering(&mut sig, sr, MasterPreset::Podcast);
        assert!(sig.iter().all(|s| s.is_finite()));
        let peak = sig.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak <= 0.981 && peak > 0.05, "unexpected peak={peak}");
    }
}
