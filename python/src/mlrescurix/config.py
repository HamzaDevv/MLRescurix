"""Central config, .config/ secrets, and env override loader for MLRescurix v4."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


def find_repo_root(start: Optional[Path] = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "Cargo.toml").is_file() and (candidate / "crates" / "harness").is_dir():
            return candidate
    return cur


def _parse_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and val:
            values[key] = val
    return values


def _read_secret_file(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _load_json_dict(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return raw


def _parse_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _parse_int(val: Any, default: int, minimum: Optional[int] = None) -> int:
    try:
        out = int(val)
    except (TypeError, ValueError):
        out = default
    if minimum is not None:
        out = max(minimum, out)
    return out


def _parse_float(
    val: Any,
    default: float,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    try:
        out = float(val)
    except (TypeError, ValueError):
        out = default
    if minimum is not None:
        out = max(minimum, out)
    if maximum is not None:
        out = min(maximum, out)
    return out


@dataclass(frozen=True)
class ProviderSettings:
    provider: str = "deploy"
    base_url: str = "https://api-cdn.deploy.com/api/v1"
    model: str = "deepseek-ai/deepseek-v4.1-flash-1017"
    requests_per_second: float = 5.0
    max_tokens: int = 4096
    temperature: float = 0.2
    api_key: str = field(default="", repr=False)
    access_key_id: str = field(default="", repr=False)


@dataclass(frozen=True)
class SearchSettings:
    provider: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    api_key: str = field(default="", repr=False)


@dataclass(frozen=True)
class OrchestratorSettings:
    max_parallel_directors: int = 3
    max_engineers_per_director: int = 3
    max_director_turns: int = 24
    max_engineer_turns: int = 16
    max_critic_turns: int = 6
    checkpoint_interval_turns: int = 4
    context_compaction_trigger_ratio: float = 0.65
    require_paradigm_diversity: bool = True


@dataclass(frozen=True)
class ComputeSettings:
    host_ram_reserve_fraction: float = 0.30
    max_concurrent_local_workers: int = 2
    default_local_worker_timeout_seconds: int = 600
    default_local_worker_ram_mb: int = 2048
    default_local_worker_threads: int = 2
    kaggle_mode: str = "auto"
    kaggle_gpu_hours_limit: float = 30.0
    kaggle_enable_secondary_accounts: bool = True


@dataclass(frozen=True)
class DataSealerSettings:
    default_n_folds: int = 5
    default_holdout_fraction: float = 0.15
    fail_on_leakage: bool = True
    max_dataset_mb: int = 512


@dataclass(frozen=True)
class ApexAndGcSettings:
    apex_top_k: int = 8
    apex_per_paradigm_k: int = 2
    fold_std_penalty_lambda: float = 0.25
    prune_interval_turns: int = 8
    max_workspace_disk_gb: float = 10.0
    keep_failed_checkpoints: bool = False


@dataclass(frozen=True)
class SkillsAndMemorySettings:
    skills_dir: str = "skills"
    project_memory_filename: str = "MEMORY.md"
    artifacts_index_filename: str = "artifacts/INDEX.md"
    lineage_filename: str = "LINEAGE.md"


@dataclass(frozen=True)
class PrivacySettings:
    redact_raw_tabular_outbound: bool = True
    max_web_search_queries: int = 500


@dataclass(frozen=True)
class MLRescurixConfig:
    repo_root: Path
    state_dir: Path
    provider: ProviderSettings
    search: SearchSettings
    orchestrator: OrchestratorSettings = field(default_factory=OrchestratorSettings)
    compute: ComputeSettings = field(default_factory=ComputeSettings)
    data_sealer: DataSealerSettings = field(default_factory=DataSealerSettings)
    apex_and_gc: ApexAndGcSettings = field(default_factory=ApexAndGcSettings)
    skills_and_memory: SkillsAndMemorySettings = field(default_factory=SkillsAndMemorySettings)
    privacy: PrivacySettings = field(default_factory=PrivacySettings)
    config_path: Optional[Path] = None
    schema_version: str = "mlrescurix.config.v4"


def _provider_defaults(provider_name: str) -> tuple[str, str, str]:
    if provider_name == "deploy":
        return (
            "https://api-cdn.deploy.com/api/v1",
            "deepseek-ai/deepseek-v4.1-flash-1017",
            "DEPLOY_API_KEY",
        )
    if provider_name == "deepseek":
        return ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY")
    if provider_name == "openrouter":
        return (
            "https://openrouter.ai/api/v1",
            "deepseek/deepseek-v4.1-flash-1017",
            "OPENROUTER_API_KEY",
        )
    return (
        "https://api-cdn.deploy.com/api/v1",
        "deepseek-ai/deepseek-v4.1-flash-1017",
        "DEPLOY_API_KEY",
    )


def load_config(
    repo_root: Optional[Path] = None,
    state_dir: Optional[Path] = None,
    config_path: Optional[Path | str] = None,
) -> MLRescurixConfig:
    """Load unified central config (`config/mlrescurix.json`), `.config/` secrets, and env overrides."""
    root = find_repo_root(repo_root)

    env_cfg = os.environ.get("MLRESCURIX_CONFIG_PATH", "").strip()
    resolved_cfg_path: Optional[Path] = None
    if config_path is not None:
        resolved_cfg_path = Path(config_path).resolve()
    elif env_cfg:
        resolved_cfg_path = Path(env_cfg).resolve()
    else:
        default_cfg = root / "config" / "mlrescurix.json"
        if default_cfg.is_file():
            resolved_cfg_path = default_cfg.resolve()

    raw_cfg = _load_json_dict(resolved_cfg_path) if resolved_cfg_path else {}

    env_file_vars: Dict[str, str] = {}
    for candidate in (root / ".config" / "deploy.env", root / ".env"):
        for k, v in _parse_env_file(candidate).items():
            env_file_vars.setdefault(k, v)

    def get_env_or_file(name: str, default: str = "") -> str:
        val = os.environ.get(name, "").strip()
        if val:
            return val
        return env_file_vars.get(name, default).strip()

    llm_cfg = raw_cfg.get("llm") if isinstance(raw_cfg.get("llm"), dict) else {}
    prov_default = str(llm_cfg.get("provider", "deploy")).strip().lower() or "deploy"
    prov = get_env_or_file("M2_PROVIDER", prov_default).lower()
    fallback_url, fallback_model, key_var = _provider_defaults(prov)

    cfg_url = str(llm_cfg.get("base_url", "")).strip() if prov == prov_default else ""
    cfg_model = str(llm_cfg.get("model", "")).strip() if prov == prov_default else ""
    base_url = get_env_or_file("M2_BASE_URL", cfg_url or fallback_url)
    model = get_env_or_file("M2_MODEL_NAME", cfg_model or fallback_model)

    api_key = get_env_or_file(key_var)
    if not api_key and prov == "deepseek":
        api_key = _read_secret_file(root / ".config" / "deepseek.key")
    elif not api_key and prov == "openrouter":
        api_key = _read_secret_file(root / ".config" / "openrouter.key")

    rps_default = str(llm_cfg.get("requests_per_second", 5.0))
    rps = _parse_float(get_env_or_file("M2_REQUESTS_PER_SECOND", rps_default), 5.0, 0.1, 100.0)
    max_tokens = _parse_int(get_env_or_file("M2_MAX_TOKENS", str(llm_cfg.get("max_tokens", 4096))), 4096, 64)
    temperature = _parse_float(get_env_or_file("M2_TEMPERATURE", str(llm_cfg.get("temperature", 0.2))), 0.2, 0.0, 2.0)

    search_key = get_env_or_file("DEEPSEEK_API_KEY") or _read_secret_file(root / ".config" / "deepseek.key")
    search_url = get_env_or_file(
        "DEEPSEEK_SEARCH_BASE_URL",
        str(llm_cfg.get("search_base_url", "https://api.deepseek.com")),
    )

    orch_raw = raw_cfg.get("orchestrator") if isinstance(raw_cfg.get("orchestrator"), dict) else {}
    orchestrator = OrchestratorSettings(
        max_parallel_directors=_parse_int(
            get_env_or_file("MLR_MAX_PARALLEL_DIRECTORS", str(orch_raw.get("max_parallel_directors", 3))),
            3,
            1,
        ),
        max_engineers_per_director=_parse_int(orch_raw.get("max_engineers_per_director", 3), 3, 1),
        max_director_turns=_parse_int(orch_raw.get("max_director_turns", 24), 24, 1),
        max_engineer_turns=_parse_int(orch_raw.get("max_engineer_turns", 16), 16, 1),
        max_critic_turns=_parse_int(orch_raw.get("max_critic_turns", 6), 6, 1),
        checkpoint_interval_turns=_parse_int(orch_raw.get("checkpoint_interval_turns", 4), 4, 1),
        context_compaction_trigger_ratio=_parse_float(
            orch_raw.get("context_compaction_trigger_ratio", 0.65), 0.65, 0.1, 0.95
        ),
        require_paradigm_diversity=_parse_bool(orch_raw.get("require_paradigm_diversity", True), True),
    )

    comp_raw = raw_cfg.get("compute") if isinstance(raw_cfg.get("compute"), dict) else {}
    kaggle_mode = get_env_or_file("MLR_KAGGLE_MODE", str(comp_raw.get("kaggle_mode", "auto"))).lower()
    if kaggle_mode not in ("auto", "local_only", "kaggle_prefer"):
        kaggle_mode = "auto"
    compute = ComputeSettings(
        host_ram_reserve_fraction=_parse_float(
            comp_raw.get("host_ram_reserve_fraction", 0.30), 0.30, 0.05, 0.80
        ),
        max_concurrent_local_workers=_parse_int(
            get_env_or_file(
                "MLR_MAX_CONCURRENT_LOCAL_WORKERS",
                str(comp_raw.get("max_concurrent_local_workers", 2)),
            ),
            2,
            1,
        ),
        default_local_worker_timeout_seconds=_parse_int(
            comp_raw.get("default_local_worker_timeout_seconds", 600), 600, 10
        ),
        default_local_worker_ram_mb=_parse_int(
            comp_raw.get("default_local_worker_ram_mb", 2048), 2048, 128
        ),
        default_local_worker_threads=_parse_int(
            comp_raw.get("default_local_worker_threads", 2), 2, 1
        ),
        kaggle_mode=kaggle_mode,
        kaggle_gpu_hours_limit=_parse_float(comp_raw.get("kaggle_gpu_hours_limit", 30.0), 30.0, 0.0, 500.0),
        kaggle_enable_secondary_accounts=_parse_bool(
            comp_raw.get("kaggle_enable_secondary_accounts", True), True
        ),
    )

    sealer_raw = raw_cfg.get("data_sealer") if isinstance(raw_cfg.get("data_sealer"), dict) else {}
    data_sealer = DataSealerSettings(
        default_n_folds=_parse_int(
            get_env_or_file("MLR_DEFAULT_N_FOLDS", str(sealer_raw.get("default_n_folds", 5))), 5, 2
        ),
        default_holdout_fraction=_parse_float(
            sealer_raw.get("default_holdout_fraction", 0.15), 0.15, 0.0, 0.5
        ),
        fail_on_leakage=_parse_bool(sealer_raw.get("fail_on_leakage", True), True),
        max_dataset_mb=_parse_int(sealer_raw.get("max_dataset_mb", 512), 512, 1),
    )

    apex_raw = raw_cfg.get("apex_and_gc") if isinstance(raw_cfg.get("apex_and_gc"), dict) else {}
    apex_and_gc = ApexAndGcSettings(
        apex_top_k=_parse_int(apex_raw.get("apex_top_k", 8), 8, 1),
        apex_per_paradigm_k=_parse_int(apex_raw.get("apex_per_paradigm_k", 2), 2, 1),
        fold_std_penalty_lambda=_parse_float(apex_raw.get("fold_std_penalty_lambda", 0.25), 0.25, 0.0, 10.0),
        prune_interval_turns=_parse_int(apex_raw.get("prune_interval_turns", 8), 8, 1),
        max_workspace_disk_gb=_parse_float(apex_raw.get("max_workspace_disk_gb", 10.0), 10.0, 0.5, 1000.0),
        keep_failed_checkpoints=_parse_bool(apex_raw.get("keep_failed_checkpoints", False), False),
    )

    skills_raw = raw_cfg.get("skills_and_memory") if isinstance(raw_cfg.get("skills_and_memory"), dict) else {}
    skills_and_memory = SkillsAndMemorySettings(
        skills_dir=str(skills_raw.get("skills_dir", "skills")).strip() or "skills",
        project_memory_filename=str(skills_raw.get("project_memory_filename", "MEMORY.md")).strip() or "MEMORY.md",
        artifacts_index_filename=str(skills_raw.get("artifacts_index_filename", "artifacts/INDEX.md")).strip()
        or "artifacts/INDEX.md",
        lineage_filename=str(skills_raw.get("lineage_filename", "LINEAGE.md")).strip() or "LINEAGE.md",
    )

    priv_raw = raw_cfg.get("privacy") if isinstance(raw_cfg.get("privacy"), dict) else {}
    privacy = PrivacySettings(
        redact_raw_tabular_outbound=_parse_bool(priv_raw.get("redact_raw_tabular_outbound", True), True),
        max_web_search_queries=_parse_int(priv_raw.get("max_web_search_queries", 500), 500, 1),
    )

    resolved_state = Path(state_dir).resolve() if state_dir else (root / ".mlrescurix").resolve()

    return MLRescurixConfig(
        repo_root=root,
        state_dir=resolved_state,
        provider=ProviderSettings(
            provider=prov,
            base_url=base_url,
            model=model,
            requests_per_second=rps,
            max_tokens=max_tokens,
            temperature=temperature,
            api_key=api_key,
            access_key_id=get_env_or_file("DEPLOY_ACCESS_KEY_ID"),
        ),
        search=SearchSettings(
            provider=str(llm_cfg.get("search_provider", "deepseek")).strip() or "deepseek",
            base_url=search_url,
            api_key=search_key,
        ),
        orchestrator=orchestrator,
        compute=compute,
        data_sealer=data_sealer,
        apex_and_gc=apex_and_gc,
        skills_and_memory=skills_and_memory,
        privacy=privacy,
        config_path=resolved_cfg_path,
        schema_version=str(raw_cfg.get("schema_version", "mlrescurix.config.v4")),
    )
