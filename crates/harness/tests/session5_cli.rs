use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use mlrescurix_harness::bundler::BUNDLE_SCHEMA_VERSION;
use mlrescurix_harness::db::sha256_hex;
use serde_json::json;
use tempfile::TempDir;

fn harness_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mlrescurix-harness")
}

fn create_cli_bundle(root: &Path) -> PathBuf {
    let bdir = root.join("bundle_v3");
    fs::create_dir_all(bdir.join("model")).unwrap();

    let entries = [
        (
            "eval_receipt.json",
            r#"{"candidate_id":"cand_cli_1","metric":"rmse","oof_evaluation":{"score":0.123},"holdout_evaluation":{"score":0.125}}"#,
        ),
        ("predict.py", "def predict_dataframe(df):\n    return df\n"),
        ("serve.py", "def main():\n    pass\n"),
        ("Dockerfile", "FROM python:3.11-slim\nCMD [\"python\", \"serve.py\"]\n"),
        ("requirements.lock", "numpy>=2.0\npandas>=2.2\n"),
        ("model_card.md", "# Model Card\nCertified.\n"),
        ("model/fold_0.bin", "serialized-artifact-bytes"),
    ];

    let mut digests = BTreeMap::new();
    for (rel, body) in entries {
        let path = bdir.join(rel);
        fs::write(&path, body.as_bytes()).unwrap();
        digests.insert(rel.to_string(), sha256_hex(body.as_bytes()));
    }
    let manifest = json!({
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_id": "bundle-cli-001",
        "project_id": "proj_cli_s5",
        "candidate_id": "cand_cli_1",
        "files": digests,
    });
    fs::write(
        bdir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    bdir
}

#[test]
fn cli_session5_verify_bundle_and_tamper_guards() {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");
    let bdir = create_cli_bundle(dir.path());

    // Valid bundle succeeds and persists to SQLite `bundles`
    let ok = Command::new(harness_bin())
        .args([
            "verify-bundle",
            "--state",
            state.to_str().unwrap(),
            "--bundle-dir",
            bdir.to_str().unwrap(),
            "--project",
            "proj_cli_s5",
        ])
        .output()
        .unwrap();
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
    let ok_json: serde_json::Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(ok_json["verified"], true);
    assert_eq!(ok_json["bundle_id"], "bundle-cli-001");
    assert_eq!(ok_json["file_count"], 7);

    let listed = Command::new(harness_bin())
        .args([
            "list-bundles",
            "--state",
            state.to_str().unwrap(),
            "--project",
            "proj_cli_s5",
        ])
        .output()
        .unwrap();
    assert!(listed.status.success());
    let listed_json: serde_json::Value = serde_json::from_slice(&listed.stdout).unwrap();
    assert_eq!(listed_json["bundles"].as_array().unwrap().len(), 1);
    assert_eq!(listed_json["bundles"][0]["verified"], true);

    // Tampered file fails closed
    fs::write(bdir.join("serve.py"), b"evil()\n").unwrap();
    let bad_tamper = Command::new(harness_bin())
        .args([
            "verify-bundle",
            "--state",
            state.to_str().unwrap(),
            "--bundle-dir",
            bdir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_tamper.status.success());
    let err_txt = String::from_utf8_lossy(&bad_tamper.stderr);
    assert!(err_txt.contains("SHA-256 mismatch"), "{err_txt}");

    // Symlink in bundle fails closed
    let bdir_sym = create_cli_bundle(&dir.path().join("sym"));
    let target = dir.path().join("secret.txt");
    fs::write(&target, b"secret").unwrap();
    symlink(&target, bdir_sym.join("model/leak.txt")).unwrap();
    let bad_sym = Command::new(harness_bin())
        .args([
            "verify-bundle",
            "--state",
            state.to_str().unwrap(),
            "--bundle-dir",
            bdir_sym.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_sym.status.success());
    assert!(String::from_utf8_lossy(&bad_sym.stderr).contains("symlink"));
}
