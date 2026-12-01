use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use tempfile::TempDir;

fn harness_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mlrescurix-harness")
}

#[test]
fn cli_seal_data_panel_and_evaluate_end_to_end() {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");

    let out = Command::new(harness_bin())
        .args(["init-state", "--state", state.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());

    // Panel dataset: 4 entities x 10 time steps = 40 rows
    let csv_path = dir.path().join("panel.csv");
    let mut lines = vec!["entity,ts,f1,f2,target".to_string()];
    for t in 0..10 {
        for e in 0..4 {
            let val = (t * 4 + e) as f64 * 1.3 + 5.0;
            lines.push(format!("ent_{e},2026-02-{:02},{:.2},{},{}", t + 1, val, t * 7 + e, val * 2.0));
        }
    }
    fs::write(&csv_path, lines.join("\n") + "\n").unwrap();

    let out = Command::new(harness_bin())
        .args([
            "seal-data",
            "--state", state.to_str().unwrap(),
            "--project", "proj_panel",
            "--input", csv_path.to_str().unwrap(),
            "--target-column", "target",
            "--group-column", "entity",
            "--time-column", "ts",
            "--strategy", "panel",
            "--n-folds", "3",
            "--holdout-fraction", "0.2",
            "--purge-gap", "2",
            "--fail-on-leakage",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let seal: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(seal["strategy_used"], "panel");
    assert_eq!(seal["leakage_audit"]["passed"], true);
    assert_eq!(seal["leakage_audit"]["temporal_lookahead_violations"], 0);

    // Build OOF predictions for active fold >= 0 rows from dev_labels.csv
    let dev_labels_path = seal["dev_labels_path"].as_str().unwrap();
    let dev_labels_txt = fs::read_to_string(dev_labels_path).unwrap();
    let mut pred_lines = vec!["__mlr_row_id,prediction".to_string()];
    for line in dev_labels_txt.lines().skip(1) {
        let parts: Vec<&str> = line.split(',').collect();
        let rid = parts[0];
        let fold: i64 = parts[1].parse().unwrap();
        let y: f64 = parts[2].parse().unwrap();
        if fold >= 0 {
            pred_lines.push(format!("{rid},{:.4}", y + 0.5));
        }
    }
    let preds_path = dir.path().join("oof_preds.csv");
    fs::write(&preds_path, pred_lines.join("\n") + "\n").unwrap();

    let eval_out = Command::new(harness_bin())
        .args([
            "evaluate",
            "--state", state.to_str().unwrap(),
            "--project", "proj_panel",
            "--candidate-id", "cand_1",
            "--split-kind", "oof",
            "--metric", "mae",
            "--labels", dev_labels_path,
            "--predictions", preds_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(eval_out.status.success(), "{}", String::from_utf8_lossy(&eval_out.stderr));
    let eval_json: serde_json::Value = serde_json::from_slice(&eval_out.stdout).unwrap();
    assert!((eval_json["score"].as_f64().unwrap() - 0.5).abs() < 1e-3);
    assert_eq!(eval_json["fold_scores"].as_array().unwrap().len(), 3);
}

#[test]
fn cli_kaggle_pool_mock_lifecycle_and_security_guards() {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");
    let cfg = dir.path().join("cfg");
    fs::create_dir_all(&cfg).unwrap();
    fs::write(
        cfg.join("kaggle.json"),
        r#"{"username":"anchor_u","key":"k_1","token":"KGAT_1"}"#,
    )
    .unwrap();
    fs::write(cfg.join("kaggle-secondary.token"), "worker_u:KGAT_2\n").unwrap();

    Command::new(harness_bin())
        .args(["init-state", "--state", state.to_str().unwrap()])
        .output()
        .unwrap();

    // 1. Discover anchor + secondary
    let disc = Command::new(harness_bin())
        .args([
            "kaggle-discover",
            "--state", state.to_str().unwrap(),
            "--config-dir", cfg.to_str().unwrap(),
            "--enable-secondary",
        ])
        .output()
        .unwrap();
    assert!(disc.status.success(), "{}", String::from_utf8_lossy(&disc.stderr));
    let disc_json: serde_json::Value = serde_json::from_slice(&disc.stdout).unwrap();
    assert_eq!(disc_json["accounts"].as_array().unwrap().len(), 2);

    // 2. Sync private dataset twice -> 2nd cached
    let dev_dir = dir.path().join("dev");
    fs::create_dir_all(&dev_dir).unwrap();
    fs::write(dev_dir.join("train.csv"), "x,y\n1,0\n2,1\n").unwrap();
    let mock_path = dir.path().join("kaggle_mock.json");
    let mut outputs = BTreeMap::new();
    outputs.insert("oof.csv", "__mlr_row_id,prediction\n0,0.2\n1,0.8\n");
    fs::write(
        &mock_path,
        serde_json::to_vec(&serde_json::json!({
            "status_sequence": [
                {
                    "state": "",
                    "effective_slug": "optimization-job-cli-1",
                    "raw_output": "anchor_u/optimization-job-cli-1 has status \"KernelWorkerStatus.RUNNING\""
                },
                {
                    "state": "",
                    "effective_slug": "optimization-job-cli-1",
                    "raw_output": "anchor_u/optimization-job-cli-1 has status \"KernelWorkerStatus.COMPLETE\""
                }
            ],
            "output_files": outputs,
            "tamper_manifest": false
        }))
        .unwrap(),
    )
    .unwrap();

    let s1 = Command::new(harness_bin())
        .args([
            "kaggle-sync-dataset",
            "--state", state.to_str().unwrap(),
            "--source-dir", dev_dir.to_str().unwrap(),
            "--account", "anchor_u",
            "--mock", mock_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(s1.status.success(), "{}", String::from_utf8_lossy(&s1.stderr));
    let s1_j: serde_json::Value = serde_json::from_slice(&s1.stdout).unwrap();
    assert_eq!(s1_j["cached"], false);

    let s2 = Command::new(harness_bin())
        .args([
            "kaggle-sync-dataset",
            "--state", state.to_str().unwrap(),
            "--source-dir", dev_dir.to_str().unwrap(),
            "--account", "anchor_u",
            "--mock", mock_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(s2.status.success());
    let s2_j: serde_json::Value = serde_json::from_slice(&s2.stdout).unwrap();
    assert_eq!(s2_j["cached"], true);

    // 3. Reject secret in staged script
    let bad_script = dir.path().join("bad.py");
    fs::write(&bad_script, "KEY = 'sk-leak1234'\n").unwrap();
    let bad_sub = Command::new(harness_bin())
        .args([
            "kaggle-submit",
            "--state", state.to_str().unwrap(),
            "--project", "pk1",
            "--script", bad_script.to_str().unwrap(),
            "--mock", mock_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_sub.status.success());

    // 4. Submit -> Poll -> Collect
    let good_script = dir.path().join("train.py");
    fs::write(&good_script, "print('ok')\n").unwrap();
    let sub = Command::new(harness_bin())
        .args([
            "kaggle-submit",
            "--state", state.to_str().unwrap(),
            "--project", "pk1",
            "--job-id", "cli_job_1",
            "--script", good_script.to_str().unwrap(),
            "--dataset", s1_j["dataset_slug"].as_str().unwrap(),
            "--mock", mock_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(sub.status.success(), "{}", String::from_utf8_lossy(&sub.stderr));
    let sub_j: serde_json::Value = serde_json::from_slice(&sub.stdout).unwrap();
    let lease_token = sub_j["lease_token"].as_str().unwrap().to_string();

    let st = Command::new(harness_bin())
        .args([
            "kaggle-status",
            "--state", state.to_str().unwrap(),
            "--job-id", "cli_job_1",
            "--mock", mock_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st.status.success());
    let st_j: serde_json::Value = serde_json::from_slice(&st.stdout).unwrap();
    assert_eq!(st_j["state"], "running");

    let dest = dir.path().join("collected");
    let col = Command::new(harness_bin())
        .args([
            "kaggle-collect",
            "--state", state.to_str().unwrap(),
            "--job-id", "cli_job_1",
            "--dest-dir", dest.to_str().unwrap(),
            "--lease-token", &lease_token,
            "--mock", mock_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(col.status.success(), "{}", String::from_utf8_lossy(&col.stderr));
    let col_j: serde_json::Value = serde_json::from_slice(&col.stdout).unwrap();
    assert_eq!(col_j["state"], "verified");
    assert!(dest.join("oof.csv").is_file());

    // 5. Secondary account blocked from competition submission
    let sub_file = dir.path().join("submission.csv");
    fs::write(&sub_file, "id,target\n0,0.5\n").unwrap();
    let sec_comp = Command::new(harness_bin())
        .args([
            "kaggle-submit-competition",
            "--state", state.to_str().unwrap(),
            "--account", "worker_u",
            "--competition", "test-comp",
            "--file", sub_file.to_str().unwrap(),
            "--message", "test",
            "--mock", mock_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!sec_comp.status.success());
}
