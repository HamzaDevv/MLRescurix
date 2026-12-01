# AGENTS.md

> Canonical cross-session agent instructions live in [`AGENT.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/AGENT.md). Both files are maintained in sync so any coding-agent tool discovers them automatically.

Read [`AGENT.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/AGENT.md), [`docs/REFACTOR_STATUS.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/REFACTOR_STATUS.md), and [`docs/ARCHITECTURE_V4.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/ARCHITECTURE_V4.md) at the start of every session, and update [`docs/REFACTOR_STATUS.md`](file:///Users/hamza/Developer/Imp_Projects/MLRescurix/docs/REFACTOR_STATUS.md) before concluding.

**Authorized Live Verification**: Agents are pre-authorized to run minimal live API and private Kaggle GPU/dataset smoke tests using `.config/` credentials (enforcing `is_private=true`, secret scrubbing, and zero secret printing) without asking first.

**Zero Hardcoding Rule**: Never hardcode model wrappers, modality presets, or domain logic in the spine or Python SDK — agents write custom Python code directly and query web search / `SKILL.md` playbooks on demand.
