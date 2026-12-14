"""Qwen model selection on the shared compatibility prompt and API connection."""
from __future__ import annotations

from api_config import APIClient
from compatibility_decision import CompatibilityDecision
from decision_inference import infer_decision

MODEL = "qwen3.8-flash"
REASONING_EFFORT = "medium"


def infer_qwen_decision(evidence_package: dict, client: APIClient | None = None,
                        *, diagnostics: dict | None = None) -> CompatibilityDecision:
    return infer_decision(evidence_package, client=client, model=MODEL,
                          reasoning_effort=REASONING_EFFORT, diagnostics=diagnostics)
