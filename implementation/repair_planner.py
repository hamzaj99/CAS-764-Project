"""One isolated model call translates a frozen repair description into typed operations."""
from __future__ import annotations

import json

from compatibility_decision import CompatibilityDecision
from api_config import APIClient, APIError, create_client
from decision_inference import MODEL, REASONING_EFFORT, _parse_decision
from repair_plan import RepairPlan, validate_plan_context

PROMPT = """The compatibility decision is frozen as Repairable. Translate its ordered
semantic repair steps into a precise executable RepairPlan. Do not reconsider or
change the compatibility class. A frozen semantic repair step may require one or
more low-level executable operations. Every operation must identify the frozen
repair step it implements with zero-based repair_step_index. Preserve frozen
repair-step order. Do not omit any frozen step and do not introduce a new semantic
repair type. Multiple operations for one frozen step are allowed only when needed
to implement that same semantic transformation safely. Use only
columns and values grounded in the supplied evidence and schemas. Never use gold,
external facts, arbitrary code, SQL, or a guessed taxonomy crosswalk. Taxonomy
entries require explicit source-to-target pair evidence; co-occurrence is not a
crosswalk. Supply
explicit conversion factors and explicit mappings. If the evidence cannot support
safe parameters, do not invent them. A scope_filter may also copy the mapped
source value to the mapped target column using input_column and output_column.
This is required when filtering is the only repair and the mapped column names
differ. Set both fields to null when no copy is needed. It adds no semantic
repair step. Return only the strict RepairPlan JSON.

FROZEN DECISION:\n{decision}\nSOURCE SCHEMA:\n{source_schema}\nTARGET SCHEMA:\n{target_schema}\nEVIDENCE PACKAGE:\n{evidence}"""


class PlanningError(RuntimeError):
    pass


def _strict_schema():
    def transform(node):
        if isinstance(node, list):
            return [transform(item) for item in node]
        if not isinstance(node, dict):
            return node
        result = {("anyOf" if key == "oneOf" else key): transform(value) for key, value in node.items()
                  if key not in ("default", "title", "discriminator")}
        if result.get("type") == "object":
            result["additionalProperties"] = False
            result["required"] = list(result.get("properties", {}))
        return result
    return transform(RepairPlan.model_json_schema())


def plan_repair(decision: CompatibilityDecision, evidence: dict, source_schema: dict, target_schema: dict,
                *, client: APIClient | None = None, timeout: int = 180) -> RepairPlan:
    if decision.compatibility_class != "Repairable" or decision.repair.feasible is not True:
        raise ValueError("Only frozen Repairable decisions can be planned")
    if (evidence.get("mapping", {}).get("source_attribute") != decision.mapping.source_attribute or
            evidence.get("mapping", {}).get("target_attribute") != decision.mapping.target_attribute):
        raise ValueError("Evidence mapping differs from frozen decision")
    source_columns = evidence["source"]["schema_columns"]
    target_columns = evidence["target"]["schema_columns"]
    content = PROMPT.format(
        decision=json.dumps(decision.model_dump(mode="json"), sort_keys=True),
        source_schema=json.dumps(source_schema, sort_keys=True),
        target_schema=json.dumps(target_schema, sort_keys=True),
        evidence=json.dumps(evidence, sort_keys=True),
    )
    try:
        response = (client or create_client()).complete(
            model=MODEL, reasoning_effort=REASONING_EFFORT, prompt=content,
            schema_name="repair_plan", schema=_strict_schema(), timeout=timeout)
    except (APIError, ValueError) as exc:
        raise PlanningError(f"Repair planning invocation failed: {exc}") from exc
    try:
        text = response["choices"][0]["message"]["content"]
        plan = RepairPlan.model_validate(_parse_decision(text))
        validate_plan_context(plan, decision, evidence, source_columns, target_columns)
        return plan
    except Exception as exc:
        raise PlanningError(f"Invalid or ungrounded RepairPlan: {exc}") from exc
