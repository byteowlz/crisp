# crisp

100% pure-Rust local speech enhancement powered by Candle (Metal + Accelerate on macOS,
optional CUDA/cuDNN on Linux, CPU everywhere — zero Python, zero C++, zero FFmpeg).

```bash
crisp in.wav restored.wav --mode resemble --json
crisp in.m4a studio.wav --preset podcast
crisp archival.wav clean.wav --denoise-only
crisp --batch manifest.json --json
crisp --doctor --json
```

## Install

Prebuilt binaries for macOS (Apple Silicon, Metal + Accelerate) and Linux x86_64 (CPU)
are attached to the [releases](https://github.com/byteowlz/crisp/releases). Then fetch the
official weights into the Hugging Face cache:

```bash
hf download ResembleAI/resemble-enhance --include "enhancer_stage2/*"
crisp --doctor --json   # weights_source: "hf_cache"
```

From source (macOS gets Metal + Accelerate automatically):

```bash
just install             # cargo install --path . --locked
just install-cuda        # Linux/NVIDIA with CUDA + cuDNN
just install-all         # binary + official weights into the HF cache
```

Weights are licensed separately by their authors (Resemble Enhance); the code is MIT.

## Features

- **Single Rust binary:** decodes WAV/FLAC/MP3/M4A/AAC/OGG (`symphonia`), resamples with
  high-quality Kaiser-windowed sinc, runs full Resemble Enhance inference in `candle`, and
  writes lossless 24-bit WAV (`hound`) or FLAC (`flacenc`) with exclusive file creation.
- **Fast native inference & startup:**
  - Directly reads and SHA-256 verifies the official PyTorch checkpoint (`mp_rank_00_model_states.pt`),
    folds `weight_norm`, and caches a folded `.safetensors` file under `$XDG_CACHE_HOME/crisp/`
    for fast mmap reloads (~0.4–1.1s full model, ~14ms in `--denoise-only` mode).
  - Precomputes WaveNet local conditioning (`lconv`) and all ODE time projections (`gconv`) once
    per chunk, uses direct GEMM for 1x1 convolutions, fast `col2im1d` transposed convolutions,
    reshaped single-call depthwise Kaiser resampling, and single-GEMM 3D batched matmul LVC.
  - Numerically verified against PyTorch CPU reference: UNet denoiser `max_diff = 2e-6` (`corr = 1.000000`),
    full deterministic (`tau=0`) Enhance `env_corr = 0.99999`, `logmel_corr = 0.99952`.
- **Live status & OOD scramble guard:**
  - Streams live phase/chunk/ODE progress to `stderr` (`--quiet` suppresses) while keeping
    `--json` stdout strictly `crisp/v1`.
  - Measures 10ms RMS envelope correlation and lag against the input; warns (and skips
    misaligned blending) if generative CFM drifts on out-of-distribution/archival speech.
- **Pure-Rust broadcast mastering (`--mode full`):**
  - High-pass, warmth/presence/air biquad EQ, split-band de-esser, feed-forward compressor
    (`podcast` or `natural` presets), EBU R128 `-19 LUFS` loudness normalization (`ebur128`),
    and `-1.5 dBFS` brickwall peak limiter. Disable with `--no-master`.
- **Archival / narrowband mode (`--denoise-only`):**
  - Runs only the non-generative UNet STFT denoiser (loads only the 21 MB denoiser weights
    in ~14ms, ~9x realtime on Apple Silicon Metal, zero syllable hallucination).

## Modes

- **full** (default): Resemble enhancement + aligned non-generative grain blend (`--blend`,
  default `0.25`) + pure-Rust broadcast mastering (`--preset podcast|natural`, `--no-master`).
  Supports `--preview N` and `--denoise-only`. Default output: `<stem>_studio.wav`.
- **resemble**: isolated, timing-preserving speech restoration (no blend/mastering). Defaults:
  `nfe=64`, `midpoint`, `strength=0.5`, `tau=0.5`, `seed=4931`, `device=auto`. Preserves exact
  input sample rate and sample count. Default output: `<stem>_resemble.wav`.

## Batch mode

`--batch <manifest.json>` accepts a JSON array or `{"files": [...]}` of `{"input", "output"?}`
entries. Model weights are verified and loaded once; results stream immediately as one `crisp/v1`
NDJSON line per file. Per-file errors (`output_exists`, `invalid_output`, etc.) never abort
remaining entries; exit 0 only when all entries succeed, else 2.

## Weights & configuration

`crisp` never downloads weights. It resolves an official `enhancer_stage2` directory
(`hparams.yaml` + `ds/G/default/mp_rank_00_model_states.pt`, SHA-256
`f9d035f318de3e6d919bc70cf7ad7d32b4fe92ec5cbe0b30029a27f5db07d9d6`) in this order:

1. Explicit `--weights` / `CRISP_WEIGHTS` / `config.toml` `weights = ...` (`weights_source = "explicit"`)
2. The Hugging Face Hub cache (`weights_source = "hf_cache"`), read-only, looking for
   `models--ResembleAI--resemble-enhance/snapshots/<rev>/enhancer_stage2` under
   `HF_HUB_CACHE`, `HF_HOME/hub`, `XDG_CACHE_HOME/huggingface/hub`, then
   `~/.cache/huggingface/hub` (the revision pinned by `refs/main` is preferred)
3. Legacy `~/tools/CrispVoice/models/enhancer_stage2` (`weights_source = "home_default"`)

Provision the cache with `just download-weights` (`hf download ResembleAI/resemble-enhance`),
or `just install-all` for binary + weights. `--doctor --json` reports the resolved `weights`,
`weights_source`, `model_files_present` and `hf_cache_roots`.

Config precedence: CLI > `--config` (`CRISP_CONFIG`) > env (`CRISP_HOME`, `CRISP_WEIGHTS`,
`CRISP_DEVICE`, `CRISP_MODE`) > `./crisp.toml` > `~/.config/crisp/config.toml` > defaults.

Devices: `auto` selects `metal` (macOS) > single visible `cuda:0` > `cpu`. Ambiguous multi-GPU
hosts stay on `cpu`; bare `--device cuda` without a single pinned `CUDA_VISIBLE_DEVICES` fails
with `placement_required`.

## Build & test

```bash
just check-all        # fmt, clippy (-D warnings), unit + CLI contract tests
just install          # macOS: Metal + Accelerate enabled automatically
just install-cuda     # Linux/NVIDIA: CUDA + cuDNN
just download-weights # official weights into the Hugging Face cache
just install-all      # install + download-weights
```

MIT. Models are provisioned separately under their own licences.
