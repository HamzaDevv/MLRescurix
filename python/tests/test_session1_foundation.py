"""Session 1 foundation tests for MLRescurix v4 config and Rust control bridge."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from mlrescurix.config import load_config
from mlrescurix.rust_bridge import RustHarnessBridge


@pytest.fixture(scope="session")
def compiled_harness_binary() -> Path:
    repo_root = load_config().repo_root
    res = subprocess.run(
        ["cargo", "build", "--locked", "--offline", "-p", "mlrescurix-harness"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    bin_path = repo_root / "target" / "debug" / "mlrescurix-harness"
    assert bin_path.is_file()
    return bin_path


def test_config_loads_deploy_and_deepseek_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("M2_PROVIDER", raising=False)
    monkeypatch.delenv("DEPLOY_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    cfg_dir = tmp_path / ".config"
    cfg_dir.mkdir()
    (tmp_path / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    (tmp_path / "crates" / "harness").mkdir(parents=True)
    (cfg_dir / "deploy.env").write_text(
        "M2_PROVIDER=deploy\n"
        "M2_BASE_URL=https://api-cdn.deploy.com/api/v1\n"
        "M2_MODEL_NAME=deepseek-ai/deepseek-v4.1-flash-1017\n"
        "M2_REQUESTS_PER_SECOND=5\n"
        "DEPLOY_API_KEY=sampleBase64Key==\n",
        encoding="utf-8",
    )
    (cfg_dir / "deepseek.key").write_text("ds-test-key\n", encoding="utf-8")

    cfg = load_config(repo_root=tmp_path)
    assert cfg.provider.provider == "deploy"
    assert cfg.provider.base_url == "https://api-cdn.deploy.com/api/v1"
    assert cfg.provider.model == "deepseek-ai/deepseek-v4.1-flash-1017"
    assert cfg.provider.requests_per_second == 5.0
    assert cfg.provider.api_key == "sampleBase64Key=="
    assert cfg.search.api_key == "ds-test-key"
    # Secrets must not leak in repr
    assert "sampleBase64Key==" not in repr(cfg)
    assert "ds-test-key" not in repr(cfg)


def test_rust_bridge_init_resources_chat_and_search(tmp_path: Path, compiled_harness_binary: Path) -> None:
    bridge = RustHarnessBridge(
        state_dir=tmp_path / "state",
        project_id="proj_test",
        binary_path=compiled_harness_binary,
    )
    init_res = bridge.init_state()
    assert init_res["initialized"] is True
    assert init_res["schema_version"] == 4

    res = bridge.resource_status()
    assert res["total_ram_mb"] >= 512
    assert res["recommended_max_workers"] >= 1

    lease = bridge.acquire_lease(role="engineer", ram_mb=128, threads=2)
    assert bridge.resource_status()["active_leases"] == 1
    assert bridge.release_lease(lease["lease_id"])["released"] is True
    assert bridge.resource_status()["active_leases"] == 0

    mock_chat = tmp_path / "mock_chat.json"
    mock_chat.write_text(
        json.dumps([
            {
                "id": "resp-py-1",
                "model": "deepseek-ai/deepseek-v4.1-flash-1017",
                "provider": "fixture",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\": \"README.md\"}"},
                    }
                ],
                "finish_reason": "tool_calls",
                "truncated": False,
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30, "cached_tokens": 0},
                "latency_ms": 4,
            }
        ]),
        encoding="utf-8",
    )
    chat_out = bridge.chat(
        messages=[{"role": "user", "content": "Inspect README"}],
        request_id="py-req-1",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read workspace file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ],
        mock_path=mock_chat,
    )
    assert chat_out["tool_calls"][0]["function"]["name"] == "read_file"

    mock_search = tmp_path / "mock_search.json"
    mock_search.write_text(
        json.dumps([
            {
                "title": "ModernBERT Architecture",
                "url": "https://arxiv.org/abs/2412.13663",
                "snippet": "Long-context encoder with rotary embeddings.",
                "score": 0.94,
            }
        ]),
        encoding="utf-8",
    )
    search_out = bridge.web_search(
        query="ModernBERT tabular text regression",
        forbidden_tokens=["secret_target_col"],
        mock_path=mock_search,
    )
    assert search_out["status"] == "success"
    assert "ModernBERT Architecture" in search_out["summary"]

    with pytest.raises(RuntimeError):
        bridge.web_search(
            query="predict secret_target_col values",
            forbidden_tokens=["secret_target_col"],
            mock_path=mock_search,
        )
