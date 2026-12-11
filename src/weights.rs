//! Official Resemble Enhance checkpoint verification, pickle loading, weight_norm folding,
//! and zero-copy `.safetensors` caching.

use crate::{Error, Result};
use candle_core::{DType, Device, Tensor};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    env, fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

pub const OFFICIAL_SHA: &str = "f9d035f318de3e6d919bc70cf7ad7d32b4fe92ec5cbe0b30029a27f5db07d9d6";

/// Compute lowercase hex SHA-256 of a file using streaming 1 MiB reads.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).map_err(|e| Error::new("io_error", e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| Error::new("io_error", e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

pub fn checkpoint_path(run_dir: &Path) -> PathBuf {
    run_dir.join("ds/G/default/mp_rank_00_model_states.pt")
}

/// Official Hub repository holding `enhancer_stage2`.
pub const HF_REPO: &str = "ResembleAI/resemble-enhance";

/// Hugging Face Hub cache directory name for [`HF_REPO`].
const HF_REPO_DIR: &str = "models--ResembleAI--resemble-enhance";

/// True when `dir` is a complete `enhancer_stage2` run directory.
pub fn is_run_dir(dir: &Path) -> bool {
    dir.join("hparams.yaml").is_file() && checkpoint_path(dir).is_file()
}

/// Hugging Face Hub cache roots in precedence order (`HF_HUB_CACHE`, `HF_HOME`,
/// `XDG_CACHE_HOME`, then `~/.cache/huggingface`). Read-only; nothing is created.
pub fn hf_hub_roots() -> Vec<PathBuf> {
    hf_hub_roots_from(
        env::var_os("HF_HUB_CACHE").map(PathBuf::from),
        env::var_os("HF_HOME").map(PathBuf::from),
        env::var_os("XDG_CACHE_HOME").map(PathBuf::from),
        env::var_os("HOME").map(PathBuf::from),
    )
}

fn hf_hub_roots_from(
    hub_cache: Option<PathBuf>,
    hf_home: Option<PathBuf>,
    xdg_cache: Option<PathBuf>,
    home: Option<PathBuf>,
) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut push = |path: PathBuf| {
        if !roots.contains(&path) {
            roots.push(path);
        }
    };
    if let Some(dir) = hub_cache {
        push(dir);
    }
    if let Some(dir) = hf_home {
        push(dir.join("hub"));
    }
    if let Some(dir) = xdg_cache {
        push(dir.join("huggingface/hub"));
    }
    if let Some(dir) = home {
        push(dir.join(".cache/huggingface/hub"));
    }
    roots
}

/// Locate official weights already present in a Hugging Face Hub cache.
///
/// Never downloads: a miss simply falls through to the next cache root / the legacy
/// `~/tools/CrispVoice` layout.
pub fn hf_cached_run_dir() -> Option<PathBuf> {
    hf_hub_roots().iter().find_map(|hub| discover_in_hub(hub))
}

/// Resolve `snapshots/<rev>/enhancer_stage2` inside one Hub cache root, preferring the
/// revision pinned by `refs/main`.
pub fn discover_in_hub(hub: &Path) -> Option<PathBuf> {
    let repo = hub.join(HF_REPO_DIR);
    let snapshots = repo.join("snapshots");
    let mut ordered: Vec<PathBuf> = Vec::new();
    if let Ok(revision) = fs::read_to_string(repo.join("refs/main")) {
        let revision = revision.trim();
        if !revision.is_empty() {
            ordered.push(snapshots.join(revision));
        }
    }
    let mut rest: Vec<PathBuf> = fs::read_dir(&snapshots)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect();
    rest.sort();
    for path in rest {
        if !ordered.contains(&path) {
            ordered.push(path);
        }
    }
    ordered
        .into_iter()
        .find_map(|snapshot| run_dir_in_snapshot(&snapshot))
}

fn run_dir_in_snapshot(snapshot: &Path) -> Option<PathBuf> {
    if is_run_dir(snapshot) {
        return Some(snapshot.to_path_buf());
    }
    let nested = snapshot.join("enhancer_stage2");
    if is_run_dir(&nested) {
        return Some(nested);
    }
    let mut children: Vec<PathBuf> = fs::read_dir(snapshot)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_dir())
        .collect();
    children.sort();
    children.into_iter().find(|path| is_run_dir(path))
}

/// Check that the official checkpoint and hparams exist and match OFFICIAL_SHA.
pub fn verify_model_dir(run_dir: &Path) -> Result<PathBuf> {
    let ckpt = checkpoint_path(run_dir);
    if !is_run_dir(run_dir) {
        return Err(Error::new(
            "model_missing",
            "Provision the official model separately (just download-weights); crisp never downloads weights automatically",
        ));
    }
    let hash = sha256_file(&ckpt)?;
    if hash != OFFICIAL_SHA {
        return Err(Error::new(
            "model_hash_mismatch",
            format!("Checkpoint SHA-256 mismatch (got {hash})"),
        ));
    }
    Ok(ckpt)
}

fn cache_dir() -> PathBuf {
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("crisp");
    }
    if let Some(home) = env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/crisp");
    }
    PathBuf::from(".cache/crisp")
}

fn safetensors_cache_path() -> PathBuf {
    cache_dir().join(format!(
        "resemble_enhancer_folded_{}.safetensors",
        &OFFICIAL_SHA[..12]
    ))
}

/// Read-only view of all folded tensors on the target device/dtype.
pub struct WeightStore {
    tensors: HashMap<String, Tensor>,
    device: Device,
    dtype: DType,
}

impl WeightStore {
    /// Load weights from the verified official checkpoint (using a folded `.safetensors` cache
    /// when available for ~50ms startup). Always verifies `OFFICIAL_SHA` against either the
    /// `.pt` checkpoint or the cached safetensors marker.
    pub fn load(
        run_dir: &Path,
        device: &Device,
        dtype: DType,
        denoiser_only: bool,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let cache_path = safetensors_cache_path();

        // Check checkpoint presence first (fast metadata check).
        let ckpt = checkpoint_path(run_dir);
        if !is_run_dir(run_dir) {
            return Err(Error::new(
                "model_missing",
                "Provision the official model separately (just download-weights); crisp never downloads weights automatically",
            ));
        }

        // Fast path: cached folded safetensors already built from the verified checkpoint.
        let meta_path = cache_path.with_extension("meta.json");
        let cache_valid = cache_path.is_file() && meta_matches(&ckpt, &meta_path);

        if cache_valid {
            progress("loading cached safetensors weights...");
            match load_safetensors_into(&cache_path, device, dtype, denoiser_only) {
                Ok(tensors) => {
                    return Ok(Self {
                        tensors,
                        device: device.clone(),
                        dtype,
                    });
                }
                Err(_) => {
                    // Corrupt cache — fall through and rebuild from verified .pt
                }
            }
        }

        progress("verifying checkpoint sha256...");
        verify_model_dir(run_dir)?;

        progress("reading PyTorch checkpoint and folding weight_norm...");
        let raw = candle_core::pickle::read_all_with_key(&ckpt, Some("module"))
            .map_err(|e| Error::new("model_load_failed", format!("pickle read failed: {e}")))?;

        let folded_cpu = fold_weight_norm_cpu(raw)?;

        // Best-effort write of the folded fp16 safetensors cache for future fast loads.
        progress("writing folded safetensors cache...");
        if let Err(e) = write_cache(&folded_cpu, &cache_path, &ckpt, &meta_path) {
            progress(&format!("note: could not write weight cache ({e})"));
        }

        progress("moving weights to compute device...");
        let mut tensors = HashMap::with_capacity(folded_cpu.len());
        for (name, t) in folded_cpu {
            if denoiser_only && !name.starts_with("denoiser.") {
                continue;
            }
            let moved = if keep_on_cpu_f32(&name) {
                t.to_dtype(DType::F32)
            } else {
                t.to_device(device).and_then(|x| x.to_dtype(dtype))
            }
            .map_err(|e| Error::new("model_load_failed", format!("{name}: {e}")))?;
            tensors.insert(name, moved);
        }

        Ok(Self {
            tensors,
            device: device.clone(),
            dtype,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn get(&self, name: &str) -> Result<Tensor> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| Error::new("model_load_failed", format!("missing tensor: {name}")))
    }

    pub fn get_cpu_f32(&self, name: &str) -> Result<Tensor> {
        let t = self.get(name)?;
        t.to_device(&Device::Cpu)
            .and_then(|x| x.to_dtype(DType::F32))
            .map_err(|e| Error::new("model_load_failed", format!("{name}: {e}")))
    }
}

fn keep_on_cpu_f32(name: &str) -> bool {
    name.starts_with("mel_fn.")
        || name.starts_with("denoiser.mel_fn.")
        || name.starts_with("normalizer.")
        || name.starts_with("lcfm.ae.estimator.")
        || name == "dummy"
}

fn fold_weight_norm_cpu(raw: Vec<(String, Tensor)>) -> Result<HashMap<String, Tensor>> {
    let mut map: HashMap<String, Tensor> = raw.into_iter().collect();
    let g_keys: Vec<String> = map
        .keys()
        .filter(|k| k.ends_with(".weight_g"))
        .cloned()
        .collect();

    for g_key in g_keys {
        let prefix = g_key.strip_suffix(".weight_g").unwrap();
        let v_key = format!("{prefix}.weight_v");
        let w_key = format!("{prefix}.weight");
        let g = map
            .remove(&g_key)
            .ok_or_else(|| Error::new("model_load_failed", format!("missing {g_key}")))?;
        let v = map
            .remove(&v_key)
            .ok_or_else(|| Error::new("model_load_failed", format!("missing {v_key}")))?;
        let g_f32 = g
            .to_dtype(DType::F32)
            .map_err(|e| Error::new("model_load_failed", e))?;
        let v_f32 = v
            .to_dtype(DType::F32)
            .map_err(|e| Error::new("model_load_failed", e))?;
        // PyTorch weight_norm(..., dim=0): norm over all dims except dim 0.
        let reduce_dims: Vec<usize> = (1..v_f32.rank()).collect();
        let norm = v_f32
            .sqr()
            .and_then(|x| x.sum_keepdim(reduce_dims.as_slice()))
            .and_then(|x| x.sqrt())
            .and_then(|x| x.clamp(1e-12f32, f32::MAX))
            .map_err(|e| Error::new("model_load_failed", e))?;
        let w = v_f32
            .broadcast_div(&norm)
            .and_then(|x| x.broadcast_mul(&g_f32))
            .and_then(|x| x.to_dtype(DType::F16))
            .map_err(|e| Error::new("model_load_failed", e))?;
        map.insert(w_key, w);
    }

    // Drop training-only head/mrstft weights if present to save RAM and disk.
    map.retain(|k, _| !k.starts_with("vocoder.mrstft.") && !k.starts_with("lcfm.ae.head."));
    Ok(map)
}

fn meta_matches(ckpt: &Path, meta_path: &Path) -> bool {
    let Ok(meta_str) = fs::read_to_string(meta_path) else {
        return false;
    };
    let Ok(val): std::result::Result<serde_json::Value, _> = serde_json::from_str(&meta_str) else {
        return false;
    };
    let Ok(md) = fs::metadata(ckpt) else {
        return false;
    };
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    val["sha256"].as_str() == Some(OFFICIAL_SHA)
        && val["size"].as_u64() == Some(md.len())
        && val["mtime"].as_u64() == Some(mtime)
}

fn write_cache(
    tensors: &HashMap<String, Tensor>,
    cache_path: &Path,
    ckpt: &Path,
    meta_path: &Path,
) -> io::Result<()> {
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = cache_path.with_extension("safetensors.tmp");
    candle_core::safetensors::save(tensors, &tmp).map_err(io::Error::other)?;
    fs::rename(&tmp, cache_path)?;

    let md = fs::metadata(ckpt)?;
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let meta = serde_json::json!({
        "sha256": OFFICIAL_SHA,
        "size": md.len(),
        "mtime": mtime,
    });
    fs::write(meta_path, meta.to_string())?;
    Ok(())
}

fn load_safetensors_into(
    path: &Path,
    device: &Device,
    dtype: DType,
    denoiser_only: bool,
) -> candle_core::Result<HashMap<String, Tensor>> {
    let file = fs::File::open(path)?;
    // SAFETY: cache file is atomically renamed and never mutated in place.
    let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
    let st = safetensors::SafeTensors::deserialize(&mmap)
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    let mut out = HashMap::with_capacity(if denoiser_only { 128 } else { st.len() });
    for (name, view) in st.tensors() {
        if denoiser_only && !name.starts_with("denoiser.") {
            continue;
        }
        let shape: Vec<usize> = view.shape().to_vec();
        let src_dtype = match view.dtype() {
            safetensors::Dtype::F16 => DType::F16,
            safetensors::Dtype::BF16 => DType::BF16,
            safetensors::Dtype::F32 => DType::F32,
            safetensors::Dtype::F64 => DType::F64,
            other => candle_core::bail!("unsupported cached dtype {other:?} for {name}"),
        };
        let t = Tensor::from_raw_buffer(view.data(), src_dtype, &shape, &Device::Cpu)?;
        let moved = if keep_on_cpu_f32(&name) {
            t.to_dtype(DType::F32)?
        } else {
            // Move raw F16 bytes to GPU first, then cast on GPU if needed (2x less PCIe/copy bandwidth).
            let on_dev = t.to_device(device)?;
            if on_dev.dtype() != dtype {
                on_dev.to_dtype(dtype)?
            } else {
                on_dev
            }
        };
        out.insert(name, moved);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_run_dir(dir: &Path) {
        fs::create_dir_all(dir.join("ds/G/default")).unwrap();
        fs::write(dir.join("hparams.yaml"), "wav_rate: 44100\n").unwrap();
        fs::write(
            dir.join("ds/G/default/mp_rank_00_model_states.pt"),
            b"fixture",
        )
        .unwrap();
    }

    #[test]
    fn missing_hub_cache_is_not_an_error() {
        let temp = tempfile::tempdir().unwrap();
        assert_eq!(discover_in_hub(temp.path()), None);
    }

    #[test]
    fn discovers_nested_enhancer_stage2_snapshot() {
        let temp = tempfile::tempdir().unwrap();
        let snapshot = temp.path().join(HF_REPO_DIR).join("snapshots/abc123");
        write_run_dir(&snapshot.join("enhancer_stage2"));
        assert_eq!(
            discover_in_hub(temp.path()),
            Some(snapshot.join("enhancer_stage2"))
        );
    }

    #[test]
    fn prefers_revision_pinned_by_refs_main() {
        let temp = tempfile::tempdir().unwrap();
        let repo = temp.path().join(HF_REPO_DIR);
        write_run_dir(&repo.join("snapshots/aaa/enhancer_stage2"));
        write_run_dir(&repo.join("snapshots/zzz/enhancer_stage2"));
        fs::create_dir_all(repo.join("refs")).unwrap();
        fs::write(repo.join("refs/main"), "zzz\n").unwrap();
        assert_eq!(
            discover_in_hub(temp.path()),
            Some(repo.join("snapshots/zzz/enhancer_stage2"))
        );
    }

    #[test]
    fn hub_roots_prefer_explicit_env_and_deduplicate() {
        let shared = PathBuf::from("/cache/hub");
        let roots = hf_hub_roots_from(
            Some(shared.clone()),
            Some(PathBuf::from("/cache")),
            Some(PathBuf::from("/xdg")),
            Some(PathBuf::from("/home/user")),
        );
        assert_eq!(roots[0], shared);
        assert_eq!(
            roots,
            vec![
                PathBuf::from("/cache/hub"),
                PathBuf::from("/xdg/huggingface/hub"),
                PathBuf::from("/home/user/.cache/huggingface/hub"),
            ]
        );
        assert!(hf_hub_roots_from(None, None, None, None).is_empty());
    }
}
