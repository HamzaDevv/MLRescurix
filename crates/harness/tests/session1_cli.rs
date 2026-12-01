use std::fs;
use std::process::Command;
use tempfile::TempDir;

fn harness_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mlrescurix-harness")
}

#[test]
fn cli_end_to_end_offline_smoke() {
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");

    // 1. init-state
    let out = Command::new(harness_bin())
        .args(["init-state", "--state", state.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["initialized"], true);
    assert_eq!(v["schema_version"], 4);

    // 2. resource-status + acquire/release lease
    let out = Command::new(harness_bin())
        .args(["resource-status", "--state", state.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let res: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(res["total_ram_mb"].as_u64().unwrap() >= 512);

    let out = Command::new(harness_bin())
        .args([
            "acquire-lease",
            "--state", state.to_str().unwrap(),
            "--project", "p1",
            "--role", "engineer",
            "--ram-mb", "128",
            "--threads", "2",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let lease: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let lease_id = lease["lease_id"].as_str().unwrap().to_string();

    let out = Command::new(harness_bin())
        .args([
            "release-lease",
            "--state", state.to_str().unwrap(),
            "--lease-id", &lease_id,
        ])
        .output()
        .unwrap();
    assert!(out.status.success());

    // 3. gateway-chat --mock
    let req_path = dir.path().join("req.json");
    let mock_path = dir.path().join("mock.json");
    fs::write(
        &req_path,
        serde_json::to_string(&serde_json::json!({
            "model": "deepseek-ai/deepseek-v4.1-flash-1017",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 32
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        &mock_path,
        serde_json::to_string(&serde_json::json!([{
            "id": "resp-cli-1",
            "model": "deepseek-ai/deepseek-v4.1-flash-1017",
            "provider": "fixture",
            "content": "pong",
            "tool_calls": [],
            "finish_reason": "stop",
            "truncated": false,
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6, "cached_tokens": 0},
            "latency_ms": 2
        }]))
        .unwrap(),
    )
    .unwrap();

    let out = Command::new(harness_bin())
        .args([
            "gateway-chat",
            "--state", state.to_str().unwrap(),
            "--project", "p1",
            "--request-id", "cli-req-1",
            "--request", req_path.to_str().unwrap(),
            "--mock", mock_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let chat_resp: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(chat_resp["content"], "pong");

    // 4. web-search --mock
    let srch_mock = dir.path().join("srch_mock.json");
    fs::write(
        &srch_mock,
        serde_json::to_string(&serde_json::json!([{
            "title": "DeBERTa v3 Best Practices",
            "url": "https://huggingface.co/microsoft/deberta-v3-base",
            "snippet": "Layer-wise learning rate decay stabilizes fine-tuning.",
            "score": 0.92
        }]))
        .unwrap(),
    )
    .unwrap();

    let out = Command::new(harness_bin())
        .args([
            "web-search",
            "--state", state.to_str().unwrap(),
            "--project", "p1",
            "--query", "deberta fine tuning tabular text",
            "--mock", srch_mock.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let srch_resp: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(srch_resp["status"], "success");
    assert_eq!(srch_resp["results"].as_array().unwrap().len(), 1);
}
