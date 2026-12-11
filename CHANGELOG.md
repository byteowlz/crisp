# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0]

The Python sidecar is gone: enhancement, Resemble-stage restoration and mastering
now run entirely in Rust on Candle.

### Added

- Pure-Rust engine: UNet STFT denoiser, IRMAE autoencoder, 30-layer WaveNet
  Conditional Flow Matching solver and UnivNet LVC+AMP vocoder, plus pure-Rust
  audio decoding, Kaiser-windowed sinc resampling, EBU R128 mastering and
  24-bit WAV/FLAC output.
- `--batch <manifest.json>`: one hash-verified model load for many files,
  streaming one `crisp/v1` NDJSON result per file with per-file failure isolation.
- `--denoise-only`: non-generative UNet denoiser pass for narrowband/archival
  material (loads only the 21 MB denoiser weights).
- Weights are discovered in the Hugging Face Hub cache
  (`models--ResembleAI--resemble-enhance/snapshots/<rev>/enhancer_stage2` under
  `HF_HUB_CACHE`, `HF_HOME/hub`, `XDG_CACHE_HOME/huggingface/hub`,
  `~/.cache/huggingface/hub`) before the legacy `~/tools/CrispVoice` layout.
  `--doctor --json` reports `weights_source` and `hf_cache_roots`.
- `just download-weights` fetches the official checkpoint into the HF cache;
  `just install-all` installs the binary and provisions the weights.

### Changed

- Device resolution: `auto` selects `metal` (macOS) > one visible `cuda:0` > `cpu`;
  ambiguous multi-GPU hosts stay on `cpu`, and a bare `--device cuda` without a
  pinned `CUDA_VISIBLE_DEVICES` fails with `placement_required`.
- Folded `weight_norm` tensors are cached as `.safetensors` under
  `$XDG_CACHE_HOME/crisp/`, cutting model load to milliseconds on reload.
- UnivNet's LVC einsum is rewritten as an on-device batched matmul (bit-equal on
  CPU, ~4e-5 fp32 noise on GPU), which unblocks Metal and roughly halves MPS time.

### Removed

- The Python sidecar (`python/resemble.py`), its test suite and the Torch
  dependency. Exact waveform parity with the PyTorch pipeline is not claimed, and
  successful inference is not listening approval.

## [0.2.0]

- Offline, timing-preserving Resemble-only mode with hash-pinned weights and
  lossless output.
