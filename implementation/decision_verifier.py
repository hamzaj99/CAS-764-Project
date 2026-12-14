"""Conservative, deterministic gate for an existing four-class decision.

This module never infers or changes a compatibility class.  A verified result is a
check of the *specified evidence obligations*, not a proof of every possible
semantic fact.  Anything outside the deliberately narrow checks is sent to review.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from compatibility_decision import CompatibilityDecision
from verification_semantics import check_madi, check_ocsf

GateStatus = Literal["verified", "needs_review", "rejected"]
SCALE = {"thousand": Decimal(1000), "million": Decimal(1000000),
         "billion": Decimal(1000000000)}
STEP_DIMENSION = {"unit_conversion": "unit", "scope_filter": "scope",
                  "aggregation": "aggregation", "representation_normalization": "representation",
                  "taxonomy_normalization": "taxonomy"}
FIELDS = {"unit": ("unit", "unitText"), "scope": ("scope",),
          "aggregation": ("aggregation",), "temporal": ("temporal_interpretation",),
          "representation": ("format",),
          "taxonomy": ("taxonomy", "vocabulary", "classification", "scheme")}


@dataclass(frozen=True)
class Check:
    name: str
    status: Literal["passed", "review", "failed"]
    detail: str


@dataclass(frozen=True)
class VerificationResult:
    compatibility_class: str
    status: GateStatus
    checks: tuple[Check, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"compatibility_class": self.compatibility_class, "status": self.status,
                "checks": [asdict(check) for check in self.checks]}


def _words(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def _path(package: dict, path: str) -> Any:
    current: Any = package
    for token in re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\[\d+\]", path):
        if token.startswith("["):
            if not isinstance(current, list) or int(token[1:-1]) >= len(current):
                raise KeyError(path)
            current = current[int(token[1:-1])]
        else:
            if not isinstance(current, dict) or token not in current:
                raise KeyError(path)
            current = current[token]
    return current


def _declared(meta: dict, dimension: str) -> str:
    return next((str(meta[key]).strip() for key in FIELDS[dimension]
                 if str(meta.get(key, "")).strip()), "")


def _unit(meta: dict) -> tuple[str, Decimal] | None:
    raw = _words(_declared(meta, "unit"))
    if not raw:
        return None
    tokens = set(raw.split())
    allowed = {*SCALE, "usd", "eur", "gbp", "people", "person", "persons",
               "bytes", "byte", "exact", "rounded"}
    if tokens - allowed:
        return None
    bases = {"usd": "USD", "eur": "EUR", "gbp": "GBP", "people": "people",
             "person": "people", "persons": "people", "bytes": "bytes", "byte": "bytes"}
    found = {canonical for token, canonical in bases.items() if token in tokens}
    if len(found) != 1:
        return None
    scales = [factor for token, factor in SCALE.items() if token in tokens]
    if len(scales) > 1:
        return None
    return found.pop(), scales[0] if scales else Decimal(1)


def _concept_without_scale(meta: dict) -> str:
    text = _words(meta.get("description", ""))
    # The only normalization allowed here removes wording about recording and
    # numeric scale; it does not synonymize different business concepts.
    return " ".join(token for token in text.split()
                    if token not in {*SCALE, "reported"})


def _numeric_rows(rows: list[dict[str, str]] | None, field: str) -> bool:
    if not rows or any(field not in row for row in rows):
        return False
    try:
        values = [Decimal(str(row[field])) for row in rows if str(row[field]).strip()]
    except InvalidOperation:
        return False
    return bool(values) and all(value.is_finite() for value in values)


def _direct(source: dict, target: dict, evidence: dict) -> list[Check]:
    checks = []
    su, tu = _unit(source), _unit(target)
    raw_su, raw_tu = _declared(source, "unit"), _declared(target, "unit")
    source_text = _words(source.get("description", "") + " " + raw_su).split()
    target_text = _words(target.get("description", "") + " " + raw_tu).split()
    if "rounded" in source_text and "exact" in target_text:
        checks.append(Check("direct_precision", "failed", "Rounded source values do not directly satisfy an exact target."))
    if su and tu and su != tu:
        checks.append(Check("direct_unit", "failed", f"Declared units/scales differ: {su} versus {tu}."))
    elif (bool(raw_su) != bool(raw_tu) or
          (raw_su and raw_tu and (not su or not tu))):
        checks.append(Check("direct_unit", "review", "Unit metadata is missing or cannot be compared exactly."))
    else:
        checks.append(Check("direct_unit", "passed", "No explicit unit/scale contradiction found."))
    for dimension in ("scope", "aggregation", "temporal", "representation", "taxonomy"):
        left, right = _declared(source, dimension), _declared(target, dimension)
        if left and right and _words(left) != _words(right):
            checks.append(Check(f"direct_{dimension}", "review",
                                f"Different declared {dimension} values require semantic review."))
        elif bool(left) != bool(right):
            checks.append(Check(f"direct_{dimension}", "review",
                                f"{dimension.capitalize()} is explicit on only one side."))
    if evidence["source"].get("contradiction_signals") or evidence["target"].get("contradiction_signals"):
        checks.append(Check("contradiction_signals", "review", "Evidence Builder reported a possible contradiction."))
    a, b = _words(source.get("description", "")), _words(target.get("description", ""))
    if len(a) >= 15 and a == b:
        checks.append(Check("direct_meaning", "passed", "Both focal attributes have the same explicit description."))
    else:
        checks.append(Check("direct_meaning", "review", "Focal descriptions do not explicitly match; meaning needs review."))
    return checks


def _repairable(decision: CompatibilityDecision, source: dict, target: dict,
                evidence: dict, rows: list[dict[str, str]] | None) -> list[Check]:
    checks = []
    step_dimensions = [STEP_DIMENSION[step.type] for step in decision.repair.steps]
    # A step can address more than one assessed dimension (for example,
    # aggregating over regions may fix a scope difference). A type mismatch is
    # therefore a review obligation, not proof that the decision is wrong.
    if set(decision.mismatch_types) != set(step_dimensions):
        checks.append(Check("repair_coverage", "review",
                            "Repair steps do not map one-to-one to mismatch dimensions; semantic coverage needs review."))
        return checks
    mapping = decision.mapping
    if step_dimensions == ["unit"]:
        su, tu = _unit(source), _unit(target)
        if not su or not tu or su[0] != tu[0] or su[1] == tu[1]:
            return [Check("unit_conversion", "review", "An exact scale-only conversion is not established by metadata.")]
        if "round" in _words(source.get("description", "") + " " + _declared(source, "unit")) and "exact" in _words(target.get("description", "") + " " + _declared(target, "unit")):
            return [Check("unit_conversion", "failed", "Rounded source values cannot recover exact target values.")]
        if _concept_without_scale(source) != _concept_without_scale(target):
            return [Check("unit_conversion", "review", "Quantity descriptions differ beyond scale wording.")]
        if not _numeric_rows(rows, mapping.source_attribute):
            return [Check("unit_conversion", "review", "Full numeric source rows were not available for checking.")]
        factor = su[1] / tu[1]
        values = [Decimal(str(row[mapping.source_attribute])) * factor for row in rows
                  if str(row[mapping.source_attribute]).strip()]
        dtype = _words(target.get("datatype") or target.get("type") or "")
        if "integer" in dtype and any(value != value.to_integral_value() for value in values):
            return [Check("unit_conversion", "failed", "Converted values violate the target integer datatype.")]
        return [Check("unit_conversion", "passed", f"Same declared quantity; exact factor {factor}; all source values convert as finite decimals.")]
    if step_dimensions == ["scope"]:
        description = str(target.get("description", ""))
        match = re.search(r"\b([A-Za-z_][A-Za-z_0-9]*)\s*=\s*([A-Za-z_][A-Za-z_0-9]*)\b", description)
        if not match:
            return [Check("scope_filter", "review", "Target does not state a machine-checkable field=value predicate.")]
        field, wanted = match.groups()
        source_description = _words(source.get("description", ""))
        if not rows:
            return [Check("scope_filter", "review", "Full source rows are unavailable for checking the filter.")]
        if (field not in evidence["source"].get("schema_columns", []) or
                field.lower() not in source_description.split()):
            return [Check("scope_filter", "failed", f"Required discriminator {field} is not established in source data/metadata.")]
        selected = [row for row in rows if str(row.get(field, "")).lower() == wanted.lower()]
        if not selected:
            return [Check("scope_filter", "failed", f"No source rows satisfy {field}={wanted}.")]
        source_scope = _words(_declared(source, "scope"))
        target_scope = _words(_declared(target, "scope"))
        source_pattern = f"for the {field.lower()} named in each row"
        common_concepts = {word for word in source_description.split() if len(word) >= 5} & {
            word for word in _words(target.get("description", "")).split() if len(word) >= 5}
        common_concepts -= {"company", "fiscal", "named", "each", "source", "target"}
        if (not _unit(source) or _unit(source) != _unit(target)
                or not _numeric_rows(selected, mapping.source_attribute)
                or source_pattern not in str(source.get("description", "")).lower()
                or source_scope != f"per {field.lower()}" or target_scope != wanted.lower()
                or not common_concepts):
            return [Check("scope_filter", "review", "Predicate exists, but value meaning or datatype needs review.")]
        return [Check("scope_filter", "passed", f"Full source has {field}; {len(selected)} rows satisfy {field}={wanted}; units match.")]
    if "aggregation" in step_dimensions:
        if not _numeric_rows(rows, mapping.source_attribute):
            checks.append(Check("aggregation", "review", "Component values are not available as full numeric rows."))
        else:
            checks.append(Check("aggregation", "review", "Grouping keys and non-overlap require a validated repair plan or human review."))
    for dimension in step_dimensions:
        if dimension not in ("aggregation",):
            checks.append(Check(dimension, "review", f"{dimension.capitalize()} transformation semantics require a checked plan or human review."))
    return checks


def _incompatible(decision: CompatibilityDecision, source: dict, target: dict,
                  evidence: dict) -> list[Check]:
    if decision.mismatch_types == ["unit"]:
        source_text = _words(source.get("description", "") + " " + _declared(source, "unit"))
        target_text = _words(target.get("description", "") + " " + _declared(target, "unit"))
        other_value_fields = [name for name in evidence["source"].get("schema_columns", [])
                              if name != decision.mapping.source_attribute and
                              any(word in _words(name).split() for word in ("revenue", "sales", "amount"))]
        if ("rounded" in source_text.split() and "discarded" in source_text.split()
                and "exact" in target_text.split() and not other_value_fields):
            return [Check("irreversible_precision", "passed", "Source explicitly says rounded underlying values were discarded; target requires exact values.")]
    return [Check("irreversibility", "review", "No narrow, machine-checkable proof of information loss; absence in a sample is insufficient.")]


def _uncertain(decision: CompatibilityDecision, source: dict, target: dict) -> list[Check]:
    if decision.dimension_assessments.unit.status == "uncertain":
        source_description_units = set(re.findall(r"\b(?:usd|eur|gbp)\b",
                                                  str(source.get("description", "")).lower()))
        if _unit(target) and not _unit(source) and not source_description_units:
            return [Check("missing_unit", "passed", "Target unit is explicit while source metadata lacks a concrete unit; abstention is supported.")]
    return [Check("uncertainty", "review", "The cited uncertainty needs semantic inspection of the underlying inputs.")]


def verify_decision(decision: CompatibilityDecision | dict, evidence: dict,
                    *, source_rows: list[dict[str, str]] | None = None,
                    context: dict | None = None) -> VerificationResult:
    """Check one frozen decision. Never use gold, inference, or a second model."""
    decision = CompatibilityDecision.model_validate(decision)
    checks: list[Check] = []
    expected = {"source_attribute": decision.mapping.source_attribute,
                "target_attribute": decision.mapping.target_attribute}
    if any(evidence.get("mapping", {}).get(key) != value for key, value in expected.items()):
        checks.append(Check("mapping_identity", "failed", "Decision mapping differs from the evidence package."))
    else:
        checks.append(Check("mapping_identity", "passed", "Decision mapping matches the evidence package."))
    cited = set()
    for citation in decision.evidence:
        try:
            _path(evidence, citation.source)
            # Empty evidence can itself support an absence claim. The class
            # check decides whether that absence is actually decisive.
            cited.add(citation.source.split(".", 1)[0])
        except KeyError:
            checks.append(Check("evidence_path", "failed", f"Citation {citation.source} does not exist."))
    if cited != {"source", "target"}:
        checks.append(Check("both_sides_cited", "review", "Decision lacks evidence citations from both sides."))
    else:
        checks.append(Check("both_sides_cited", "passed", "Evidence paths exist on both sides; claim support is checked separately."))
    source = evidence.get("source", {}).get("attribute_metadata", {})
    target = evidence.get("target", {}).get("attribute_metadata", {})
    if not isinstance(source, dict) or not isinstance(target, dict):
        checks.append(Check("focal_metadata", "failed", "Focal metadata is absent or malformed."))
    else:
        context = context or {}
        specialized = check_madi(decision, evidence, source_rows, context)
        if specialized is None:
            specialized = check_ocsf(decision, evidence, source_rows, context)
        if specialized is not None:
            checks.extend(Check(*item) for item in specialized)
        elif decision.compatibility_class == "Direct":
            checks.extend(_direct(source, target, evidence))
        elif decision.compatibility_class == "Repairable":
            checks.extend(_repairable(decision, source, target, evidence, source_rows))
        elif decision.compatibility_class == "Incompatible":
            checks.extend(_incompatible(decision, source, target, evidence))
        else:
            checks.extend(_uncertain(decision, source, target))
    status: GateStatus = ("rejected" if any(c.status == "failed" for c in checks) else
                          "needs_review" if any(c.status == "review" for c in checks) else "verified")
    return VerificationResult(decision.compatibility_class, status, tuple(checks))
