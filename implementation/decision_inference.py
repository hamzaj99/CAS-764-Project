"""Evidence-grounded compatibility decision using the shared API connection."""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError
from api_config import APIClient, APIError, create_client
from compatibility_decision import CompatibilityDecision

MODEL = "gpt-6-astra"
REASONING_EFFORT = "medium"
PROMPT = """You are assessing one established source-to-target attribute mapping.
Return one structured CompatibilityDecision. Make the FINAL semantic compatibility
classification directly from the Evidence Package below. There is no later
semantic classifier or reviewer. Use only supplied evidence; do not invent facts.

First understand source semantics from source evidence and target semantics from
target evidence independently. Then compare the mapped values. Consider units and
scale, population/scope, aggregation and grain, temporal interpretation, datatype
and representation, taxonomy and categorical meaning, contradictions, neighboring
fields, representative values/rows, and whether information needed for repair exists.

Classes:
- Direct: evidence supports that source values already meet target semantics with
  no transformation.
- Repairable: a semantic mismatch exists AND supplied source information supports
  a complete, concrete sequence of safe transformations to target semantics.
  Examples when evidenced: exact unit conversion, available-discriminator filtering,
  aggregation from component rows, straightforward representation normalization,
  or a validated taxonomy/value normalization. An imaginable transform is not enough.
- Incompatible: sufficient evidence establishes irreversible information loss or
  fundamentally incompatible source and target semantics, such as discarded
  components, unavailable discriminator, irrecoverable precision, different
  population/quantity, or target detail no longer present.
- Uncertain: evidence is missing, ambiguous, or contradictory, so none of the above
  decisions can be defended. Insufficient evidence is NOT proof of impossibility.

Grain is semantic, not lexical. Different column names may denote the same entity
or observation level. A source company identifier and a target id can be equivalent
when the evidence supports that. Names such as entity_uri, company_id, and
organization_key may also denote the same entity level; never decide from spelling
alone. Conversely company+region, company+month, or company+channel is genuinely
finer grain when evidenced. Never infer an irreversible aggregation loss solely
from distinct source and target key names.

Representation concerns encoding or surface form of the same semantic information:
URI versus canonical identifier, legal suffix versus normalized company name, or
code versus textual label. A percentage encoded as 0.25 versus 25 is a unit/scale
issue; date granularity is temporal; different category systems are taxonomy.
Do not double-count one issue without evidence for distinct mismatches.
Taxonomy concerns classification systems, category vocabularies and hierarchies.
A taxonomy repair requires an evidenced safe crosswalk or normalization. If a
needed crosswalk is absent or ambiguous, choose Uncertain; if evidence establishes
that target categories cannot be recovered, choose Incompatible.

Emit assessment status and a concise reason for each of unit, scope, aggregation,
temporal, representation, and taxonomy. Use compatible, mismatch, uncertain, or
not_applicable. mismatch_types must contain exactly the dimensions whose assessment
status is mismatch, in this order: unit, scope, aggregation, temporal,
representation, taxonomy. Direct uses []. Repairable and Incompatible identify
at least one mismatch type. Preserve uncertainty when evidence is insufficient.

repair.feasible must be false for Direct and Incompatible, true for Repairable,
and null for Uncertain. For Repairable, provide every transformation required to
safely obtain the target semantics as ordered repair steps in repair.steps. A unit
and scope mismatch may need unit_conversion then scope_filter; representation and
taxonomy may need separate normalization steps. Steps need not correspond one-to-one
with mismatch dimensions, but the entire sequence must be sufficient. All other
classes use repair.steps = []. Do not generate SQL or execute a repair.

Give an overall reason and cite concise evidence-package paths in evidence[].
Each evidence.source must be an actual path under source.* or target.* in the
supplied package; side must agree with the path (or be both). Evidence may refer
to metadata, statistics, values, rows, supporting fields, or contradiction signals.
Do not cite external facts, benchmark labels, gold, or previous predictions.
Copy the established mapping attribute names exactly.

EVIDENCE PACKAGE:
{{EVIDENCE_PACKAGE_JSON}}"""


class InferenceError(RuntimeError):
    def __init__(self, stage: str, message: str, *, stderr: str | None = None):
        super().__init__(f"{stage}: {message}")
        self.stage = stage
        self.stderr = stderr


def make_prompt(evidence_package: dict[str, Any]) -> str:
    if not isinstance(evidence_package, dict) or not all(key in evidence_package for key in ("mapping", "source", "target")):
        raise ValueError("Evidence package must contain mapping, source, and target")
    return PROMPT.replace("{{EVIDENCE_PACKAGE_JSON}}", json.dumps(evidence_package, ensure_ascii=False, sort_keys=True, indent=2))


def _strict_output_schema() -> dict[str, Any]:
    """Adapt the Pydantic schema to strict JSON response requirements."""
    def strict(node):
        if isinstance(node, list):
            return [strict(value) for value in node]
        if not isinstance(node, dict):
            return node
        result = {key: strict(value) for key, value in node.items() if key not in ("default", "title")}
        if result.get("type") == "object":
            result["additionalProperties"] = False
            result["required"] = list(result.get("properties", {}))
        return result
    return strict(CompatibilityDecision.model_json_schema())


def _parse_decision(text: str) -> dict[str, Any]:
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InferenceError("parse", f"Model output is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise InferenceError("parse", "Model output must be a JSON object")
    return value


def _resolve_evidence_path(package: dict[str, Any], path: str) -> Any:
    tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\[\d+\]", path)
    current: Any = package
    for token in tokens:
        if token.startswith("["):
            index = int(token[1:-1])
            if not isinstance(current, list) or index >= len(current):
                raise KeyError(path)
            current = current[index]
        else:
            if not isinstance(current, dict) or token not in current:
                raise KeyError(path)
            current = current[token]
    return current


def infer_decision(evidence_package: dict[str, Any], *, client: APIClient | None = None,
                   model: str = MODEL, reasoning_effort: str = REASONING_EFFORT,
                   timeout: int = 180, diagnostics: dict[str, Any] | None = None) -> CompatibilityDecision:
    """Make one API call and validate its decision without semantic reclassification."""
    prompt = make_prompt(evidence_package)
    mapping = evidence_package["mapping"]
    expected = {key: mapping.get(key) for key in ("source_attribute", "target_attribute")}
    if not all(isinstance(value, str) and value for value in expected.values()):
        raise ValueError("Evidence mapping lacks source_attribute or target_attribute")
    if diagnostics is not None:
        diagnostics.update(model=model, reasoning_effort=reasoning_effort,
                           parse_succeeded=False, validation_succeeded=False,
                           grounding_succeeded=False)
    try:
        response = (client or create_client()).complete(
            model=model, reasoning_effort=reasoning_effort, prompt=prompt,
            schema_name="compatibility_decision", schema=_strict_output_schema(), timeout=timeout)
    except (APIError, ValueError) as exc:
        raise InferenceError("invoke", str(exc)) from exc
    if diagnostics is not None:
        diagnostics["usage"] = response.get("usage")
        diagnostics["provider_request_id"] = response.get("id")
    try:
        content = response["choices"][0]["message"]["content"]
        data = _parse_decision(content)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise InferenceError("parse", "API response has no structured decision") from exc
    if diagnostics is not None:
        diagnostics["parse_succeeded"] = True
    if data.get("mapping") != expected:
        raise InferenceError("mapping", "Model changed or omitted the established mapping")
    try:
        decision = CompatibilityDecision.model_validate(data)
    except ValidationError as exc:
        raise InferenceError("validation", str(exc)) from exc
    if diagnostics is not None:
        diagnostics["validation_succeeded"] = True
    for evidence in decision.evidence:
        try:
            _resolve_evidence_path(evidence_package, evidence.source)
        except KeyError as exc:
            raise InferenceError("grounding", f"Evidence path not in package: {evidence.source}") from exc
    if diagnostics is not None:
        diagnostics["grounding_succeeded"] = True
    return decision
