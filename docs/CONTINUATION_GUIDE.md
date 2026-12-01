# Continuation Guide for AI Agents and Developers

> **For Active v4 Engineering**: Always start from [`AGENT.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/AGENT.md), [`docs/ARCHITECTURE_V4.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/ARCHITECTURE_V4.md), and [`docs/REFACTOR_STATUS.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/REFACTOR_STATUS.md).

---

## 1. Standard Session Startup Checks

```sh
# 1. Verify working tree and active branch
git status --short
git log -n 5 --oneline

# 2. Run Rust v4 workspace suite
cargo test --workspace

# 3. Run Python v4 test suite
PYTHONPATH=python/src python3 -m pytest python/tests -q

# 4. Static compilation check
python3 -m compileall python/src python/tests
```

---

## 2. Provider & Credentials Layout (Local `.config/` — Never Commit)

- **Primary LLM (`M2_PROVIDER=deploy`)**: Loaded from environment or `.config/deploy.env` (`M2_BASE_URL=https://api-cdn.deploy.com/api/v1`, `M2_MODEL_NAME=deepseek-ai/deepseek-v4.1-flash-1017`, `M2_REQUESTS_PER_SECOND=5`, `DEPLOY_ACCESS_KEY_ID`, `DEPLOY_API_KEY`).
- **Web Search**: Loaded from `DEEPSEEK_API_KEY` or `.config/deepseek.key`.
- **Kaggle GPU Pool**: Auto-discovers `.config/kaggle.json`, `.config/kaggle-primary.token`, and `.config/kaggle-secondary.token`.
- **Legacy v3 Reference**: Safely preserved on git branch `archive/v3-legacy`.

---

## 3. Preserved Historical Archive (Do Not Mutate)

The following historical Oct–Nov 2026 campaign artifacts are preserved untouched for audit lineage:
- [`docs/evidence/v2/robustness/20261021-robustness/campaign_budget_ledger.json`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/evidence/v2/robustness/20261021-robustness/campaign_budget_ledger.json)
- `docs/evidence/**`
- `docs/v2/**`
- `data/official/**`
