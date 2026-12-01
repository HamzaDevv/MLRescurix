"""Unbiased fresh-context IndependentCritic role (strictly zero engineer/director rationale)."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..agent.react_loop import MockPathProvider, ReActResult, ToolRegistry, run_react_loop
from ..rust_bridge import RustHarnessBridge

CRITIC_SYSTEM_PROMPT = """You are MLRescurix's IndependentCritic.
You run in a completely isolated, unbiased fresh context. You do NOT see any engineer or director rationale.
Evaluate the candidate strictly from:
1. DataDossier & CVContract
2. Candidate code / diff
3. Authoritative fold metrics, fold dispersion, train_val_gap, latency, and peak RSS
4. OOF error-slice forensics

Detect data leakage (validation/holdout usage, target leakage in preprocessing, future lookahead),
overfitting (excessive train_val_gap or fold instability), and high-error slices.
Call `submit_verdict` with verdict in {"accept", "revise", "reject"} and concrete failure hypotheses."""


class IndependentCritic:
    """Zero-rationale fresh-context critic persisting verdicts to `evaluations.critic_json`."""

    def __init__(self, bridge: RustHarnessBridge):
        self.bridge = bridge

    async def review(
        self,
        *,
        candidate_id: str,
        eval_id: str,
        data_dossier: Dict[str, Any],
        cv_contract: Dict[str, Any],
        code_diff: str,
        metrics: Dict[str, Any],
        error_forensics: Dict[str, Any],
        max_turns: Optional[int] = None,
        mock_path_provider: Optional[MockPathProvider] = None,
    ) -> Dict[str, Any]:
        """Run unbiased review using ONLY empirical artifacts (zero persuasive rationale)."""
        captured_verdict: Dict[str, Any] = {}
        registry = ToolRegistry()

        def submit_verdict(
            verdict: str,
            leakage_risk: bool = False,
            overfitting_risk: bool = False,
            failure_hypotheses: Optional[List[str]] = None,
            recommended_actions: Optional[List[str]] = None,
            summary: str = "",
        ) -> Dict[str, Any]:
            v = verdict.strip().lower()
            if v not in ("accept", "revise", "reject"):
                raise ValueError("verdict must be 'accept', 'revise', or 'reject'")
            payload = {
                "candidate_id": candidate_id,
                "eval_id": eval_id,
                "verdict": v,
                "leakage_risk": bool(leakage_risk),
                "overfitting_risk": bool(overfitting_risk),
                "failure_hypotheses": list(failure_hypotheses or []),
                "recommended_actions": list(recommended_actions or []),
                "summary": summary.strip(),
            }
            captured_verdict.clear()
            captured_verdict.update(payload)
            return {"recorded": True, "verdict": v}

        registry.add(
            "submit_verdict",
            "Submit final structured critic verdict ('accept', 'revise', or 'reject').",
            {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["accept", "revise", "reject"]},
                    "leakage_risk": {"type": "boolean"},
                    "overfitting_risk": {"type": "boolean"},
                    "failure_hypotheses": {"type": "array", "items": {"type": "string"}},
                    "recommended_actions": {"type": "array", "items": {"type": "string"}},
                    "summary": {"type": "string"},
                },
                "required": ["verdict", "summary"],
            },
            submit_verdict,
        )

        # Strictly empirical prompt payload: ZERO director/engineer rationale or hypotheses!
        evidence_bundle = {
            "candidate_id": candidate_id,
            "eval_id": eval_id,
            "data_dossier": data_dossier,
            "cv_contract": cv_contract,
            "authoritative_metrics": metrics,
            "error_forensics": error_forensics,
            "code_diff": code_diff[:12000],
        }
        user_prompt = (
            "Review the following empirical ML candidate evidence and call `submit_verdict`.\n\n"
            f"```json\n{json.dumps(evidence_bundle, indent=2, default=str)}\n```"
        )

        turns_cap = max_turns or self.bridge.config.orchestrator.max_critic_turns
        react_res: ReActResult = await run_react_loop(
            self.bridge,
            role="critic",
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            registry=registry,
            max_turns=turns_cap,
            mock_path_provider=mock_path_provider,
        )

        if not captured_verdict:
            # Try parsing JSON from final_text or emit conservative fallback
            try:
                parsed = json.loads(react_res.final_text)
                if isinstance(parsed, dict) and parsed.get("verdict") in ("accept", "revise", "reject"):
                    submit_verdict(**{
                        k: parsed[k]
                        for k in ("verdict", "leakage_risk", "overfitting_risk", "failure_hypotheses", "recommended_actions", "summary")
                        if k in parsed
                    })
            except Exception:
                pass
        if not captured_verdict:
            submit_verdict(
                verdict="revise",
                leakage_risk=False,
                overfitting_risk=bool((metrics.get("train_val_gap") or 0.0) > 0.15),
                failure_hypotheses=["Critic reached turn limit without calling submit_verdict"],
                recommended_actions=["Inspect error forensics and verify fold stability"],
                summary=react_res.final_text or "Fallback critic review",
            )

        self.bridge.update_evaluation_critic(
            eval_id=eval_id,
            critic_status=captured_verdict["verdict"],
            critic_json=captured_verdict,
        )
        self.bridge.record_event(
            role="critic",
            event_type="critic_verdict",
            payload_json=captured_verdict,
        )
        return captured_verdict
