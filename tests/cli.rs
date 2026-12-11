#![cfg(unix)]
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};
use tempfile::TempDir;

struct Fixture {
    root: TempDir,
    home: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("models_home");
        fs::create_dir_all(home.join("models/enhancer_stage2/ds/G/default")).unwrap();
        fs::write(root.path().join("in.wav"), "synthetic fixture").unwrap();
        Self { root, home }
    }

    fn command(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_crisp"));
        c.env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("HOME", self.root.path().join("user"))
            .env("XDG_CONFIG_HOME", self.root.path().join("config"))
            .env("CRISP_HOME", &self.home)
            .current_dir(self.root.path());
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command().args(args).output().unwrap()
    }

    fn json(&self, args: &[&str]) -> Value {
        serde_json::from_slice(&self.run(args).stdout).unwrap()
    }
}

#[test]
fn doctor_is_read_only_and_reports_candle_engine() {
    let f = Fixture::new();
    let v = f.json(&["--doctor", "--mode", "resemble", "--json"]);
    assert_eq!(v["ok"], true);
    assert_eq!(v["engine"], "candle-rust");
    assert_eq!(v["runtime_verified"], false);
    assert_eq!(v["device"], "auto");
    assert!(!f.root.path().join("config").exists());
}

#[test]
fn config_precedence_cli_explicit_environment_local_global() {
    let f = Fixture::new();
    let config_dir = f.root.path().join("config/crisp");
    fs::create_dir_all(&config_dir).unwrap();
    fs::write(config_dir.join("config.toml"), "home = 'global'\n").unwrap();
    fs::write(f.root.path().join("crisp.toml"), "home = 'local'\n").unwrap();
    fs::write(f.root.path().join("selected.toml"), "home = 'explicit'\n").unwrap();

    let v = f.json(&["--doctor", "--json"]);
    assert_eq!(v["home"], f.home.to_string_lossy().as_ref());
    assert_eq!(
        f.json(&["--doctor", "--config", "selected.toml"])["home"],
        "explicit"
    );
    assert_eq!(
        f.json(&["--doctor", "--config", "selected.toml", "--home", "cli"])["home"],
        "cli"
    );

    let mut cmd = f.command();
    cmd.env_remove("CRISP_HOME");
    let v: Value =
        serde_json::from_slice(&cmd.args(["--doctor"]).output().unwrap().stdout).unwrap();
    assert_eq!(v["home"], "local");

    fs::remove_file(f.root.path().join("crisp.toml")).unwrap();
    let mut cmd = f.command();
    cmd.env_remove("CRISP_HOME");
    let v: Value =
        serde_json::from_slice(&cmd.args(["--doctor"]).output().unwrap().stdout).unwrap();
    assert_eq!(v["home"], "global");
}

#[test]
fn missing_and_untrusted_model_weights_are_rejected_cleanly() {
    let f = Fixture::new();
    let v = f.json(&[
        "in.wav", "out.wav", "--mode", "resemble", "--device", "cpu", "--json",
    ]);
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"]["code"], "model_missing");

    let weights = f.home.join("models/enhancer_stage2");
    fs::write(weights.join("hparams.yaml"), "wav_rate: 44100\n").unwrap();
    fs::write(
        weights.join("ds/G/default/mp_rank_00_model_states.pt"),
        b"untrusted checkpoint bytes",
    )
    .unwrap();

    let v = f.json(&[
        "in.wav", "out.wav", "--mode", "resemble", "--device", "cpu", "--json",
    ]);
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"]["code"], "model_hash_mismatch");
}

#[test]
fn batch_conflicts_and_bad_manifests_are_rejected_upfront() {
    let f = Fixture::new();
    fs::write(
        f.root.path().join("m.json"),
        r#"{"files":[{"input":"missing.wav"}]}"#,
    )
    .unwrap();
    fs::write(f.root.path().join("empty.json"), r#"{"files":[]}"#).unwrap();
    fs::write(f.root.path().join("junk.json"), "not json").unwrap();

    for (args, code) in [
        (
            vec!["in.wav", "out.wav", "--batch", "m.json", "--json"],
            "invalid_arguments",
        ),
        (
            vec!["--batch", "m.json", "--preview", "3", "--json"],
            "mode_option_conflict",
        ),
        (
            vec!["--batch", "missing.json", "--json"],
            "invalid_manifest",
        ),
        (vec!["--batch", "m.json", "--json"], "input_missing"),
        (vec!["--batch", "empty.json", "--json"], "invalid_manifest"),
        (vec!["--batch", "junk.json", "--json"], "invalid_manifest"),
    ] {
        let out = f.run(&args);
        assert!(!out.status.success());
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["error"]["code"], code, "args: {args:?}");
    }
}

#[test]
fn batch_all_existing_outputs_fails_per_file_without_loading_model() {
    let f = Fixture::new();
    fs::write(f.root.path().join("dup.wav"), "keep").unwrap();
    fs::write(
        f.root.path().join("batch.json"),
        r#"[{"input":"in.wav","output":"dup.wav"},{"input":"in.wav","output":"lossy.mp3"}]"#,
    )
    .unwrap();
    let out = f.run(&["--batch", "batch.json", "--device", "cpu", "--json"]);
    assert_eq!(out.status.code(), Some(2));
    let lines: Vec<Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["error"]["code"], "output_exists");
    assert_eq!(lines[1]["error"]["code"], "invalid_output");
    assert_eq!(
        fs::read_to_string(f.root.path().join("dup.wav")).unwrap(),
        "keep"
    );
}

#[test]
fn missing_input_bad_config_bad_device_and_bad_parameters_are_json_errors() {
    let f = Fixture::new();
    for (args, code) in [
        (vec!["--json"], "invalid_arguments"),
        (vec!["missing.wav", "--json"], "input_missing"),
        (
            vec!["--doctor", "--config", "missing.toml", "--json"],
            "invalid_config",
        ),
        (
            vec!["in.wav", "--mode", "resemble", "--nfe", "0", "--json"],
            "invalid_parameters",
        ),
        (
            vec!["in.wav", "--mode", "resemble", "--preview", "3", "--json"],
            "mode_option_conflict",
        ),
        (
            vec!["in.wav", "out.mp3", "--mode", "resemble", "--json"],
            "invalid_output",
        ),
        (
            vec!["in.wav", "out.wav", "--device", "bogus", "--json"],
            "invalid_device",
        ),
        (
            vec!["in.wav", "out.wav", "--device", "cuda", "--json"],
            "placement_required",
        ),
    ] {
        let out = f.run(&args);
        assert!(!out.status.success(), "expected failure for {args:?}");
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["error"]["code"], code, "args: {args:?}");
    }
}

#[test]
fn existing_output_and_dangling_symlink_are_not_replaced() {
    let f = Fixture::new();
    fs::write(f.root.path().join("keep.wav"), "keep").unwrap();
    assert_eq!(
        f.json(&["in.wav", "keep.wav", "--mode", "resemble", "--json"])["error"]["code"],
        "output_exists"
    );
    assert_eq!(
        fs::read_to_string(f.root.path().join("keep.wav")).unwrap(),
        "keep"
    );
    assert!(!f.root.path().join("config").exists());

    std::os::unix::fs::symlink(
        f.root.path().join("absent.wav"),
        f.root.path().join("dangling.wav"),
    )
    .unwrap();
    assert_eq!(
        f.json(&["in.wav", "dangling.wav", "--mode", "resemble", "--json"])["error"]["code"],
        "output_exists"
    );
}

#[test]
fn doctor_resolves_weights_from_huggingface_cache() {
    let f = Fixture::new();
    let hf_home = f.root.path().join("hf");
    let run_dir =
        hf_home.join("hub/models--ResembleAI--resemble-enhance/snapshots/abc123/enhancer_stage2");
    fs::create_dir_all(run_dir.join("ds/G/default")).unwrap();
    fs::write(run_dir.join("hparams.yaml"), "wav_rate: 44100\n").unwrap();
    fs::write(
        run_dir.join("ds/G/default/mp_rank_00_model_states.pt"),
        b"fixture",
    )
    .unwrap();

    let mut cmd = f.command();
    cmd.env_remove("CRISP_HOME").env("HF_HOME", &hf_home);
    let v: Value =
        serde_json::from_slice(&cmd.args(["--doctor", "--json"]).output().unwrap().stdout).unwrap();
    assert_eq!(v["weights_source"], "hf_cache");
    assert_eq!(v["weights"], run_dir.to_string_lossy().as_ref());
    assert_eq!(v["model_files_present"], true);
    assert_eq!(
        v["hf_cache_roots"][0],
        hf_home.join("hub").to_string_lossy().as_ref()
    );
}
