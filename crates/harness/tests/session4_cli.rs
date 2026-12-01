use std::fs;
use std::process::Command;
use serde_json::json;
use tempfile::TempDir;

fn harness_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mlrescurix-harness")
}

#[test]
fn cli_session4_control_plane_crud_and_epoch_fenced_directives() {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");

    let init = Command::new(harness_bin())
        .args(["init-state", "--state", state.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(init.status.success());
    let init_json: serde_json::Value = serde_json::from_slice(&init.stdout).unwrap();
    assert_eq!(init_json["schema_version"], 4);
    assert_eq!(init_json["control_plane_version"], 5);

    let p_dir = dir.path().join("director.json");
    fs::write(
        &p_dir,
        serde_json::to_vec(&json!({
            "director_id": "dir_cli_1",
            "project_id": "proj_cli_s4",
            "track_name": "custom_track",
            "paradigm_focus": "custom_nn",
            "workspace_dir": "/tmp/ws1",
            "status": "running",
            "turn_epoch": 1,
            "budget_json": {"max_turns": 8}
        }))
        .unwrap(),
    )
    .unwrap();
    let up = Command::new(harness_bin())
        .args(["upsert-director", "--state", state.to_str().unwrap(), "--payload", p_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(up.status.success(), "{}", String::from_utf8_lossy(&up.stderr));

    // Enqueue epoch-1 and epoch-3 directives
    let d1 = dir.path().join("d1.json");
    fs::write(
        &d1,
        serde_json::to_vec(&json!({
            "directive_id": "dir_e1",
            "director_id": "dir_cli_1",
            "project_id": "proj_cli_s4",
            "min_epoch": 1,
            "directive_text": "Apply fold-safe target encoding"
        }))
        .unwrap(),
    )
    .unwrap();
    let d3 = dir.path().join("d3.json");
    fs::write(
        &d3,
        serde_json::to_vec(&json!({
            "directive_id": "dir_e3",
            "director_id": "dir_cli_1",
            "project_id": "proj_cli_s4",
            "min_epoch": 3,
            "directive_text": "Switch to huber loss"
        }))
        .unwrap(),
    )
    .unwrap();

    for p in [&d1, &d3] {
        let out = Command::new(harness_bin())
            .args(["enqueue-directive", "--state", state.to_str().unwrap(), "--payload", p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(out.status.success());
    }

    let c2 = Command::new(harness_bin())
        .args(["consume-directives", "--state", state.to_str().unwrap(), "--director-id", "dir_cli_1", "--epoch", "2"])
        .output()
        .unwrap();
    assert!(c2.status.success());
    let c2_json: serde_json::Value = serde_json::from_slice(&c2.stdout).unwrap();
    assert_eq!(c2_json["directives"].as_array().unwrap().len(), 1);
    assert_eq!(c2_json["directives"][0]["directive_id"], "dir_e1");

    // Save checkpoint & recover-state
    let ck = dir.path().join("ckpt.json");
    fs::write(
        &ck,
        serde_json::to_vec(&json!({
            "checkpoint_id": "ckpt_cli_1",
            "project_id": "proj_cli_s4",
            "director_id": "dir_cli_1",
            "turn_epoch": 2,
            "state_json": {"step": "ok"}
        }))
        .unwrap(),
    )
    .unwrap();
    let ck_out = Command::new(harness_bin())
        .args(["save-checkpoint", "--state", state.to_str().unwrap(), "--payload", ck.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ck_out.status.success());

    // Dead PID lease gets reaped during recover-state
    let lease_out = Command::new(harness_bin())
        .args([
            "acquire-lease",
            "--state", state.to_str().unwrap(),
            "--project", "proj_cli_s4",
            "--role", "engineer",
            "--ram-mb", "64",
            "--pid", "999998",
        ])
        .output()
        .unwrap();
    assert!(lease_out.status.success());

    let rec_out = Command::new(harness_bin())
        .args(["recover-state", "--state", state.to_str().unwrap(), "--project", "proj_cli_s4"])
        .output()
        .unwrap();
    assert!(rec_out.status.success());
    let rec_json: serde_json::Value = serde_json::from_slice(&rec_out.stdout).unwrap();
    assert_eq!(rec_json["reaped_leases"], 1);
    assert_eq!(rec_json["directors"].as_array().unwrap().len(), 1);
    assert_eq!(rec_json["checkpoints"].as_array().unwrap().len(), 1);
}
