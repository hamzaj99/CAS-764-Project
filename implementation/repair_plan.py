"""Strict, executable repair vocabulary, separate from semantic classification."""
from __future__ import annotations

import math
import json
import re
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Mapping(StrictModel):
    source_attribute: str = Field(min_length=1)
    target_attribute: str = Field(min_length=1)


class UnitConversion(StrictModel):
    operation: Literal["unit_conversion"]
    repair_step_index: int = Field(ge=0)
    input_column: str = Field(min_length=1)
    output_column: str = Field(min_length=1)
    factor: float
    source_unit: str = Field(min_length=1)
    target_unit: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    evidence_paths: list[str] = Field(min_length=1)

    @field_validator("factor")
    @classmethod
    def finite_nonzero(cls, value):
        if not math.isfinite(value) or value == 0:
            raise ValueError("factor must be finite and nonzero")
        return value


class ScopeFilter(StrictModel):
    operation: Literal["scope_filter"]
    repair_step_index: int = Field(ge=0)
    column: str = Field(min_length=1)
    operator: Literal["equals", "not_equals", "in", "not_in"]
    values: list[str] = Field(min_length=1)
    input_column: str | None = None
    output_column: str | None = None
    reason: str = Field(min_length=1)
    evidence_paths: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def values_match_operator(self):
        if self.operator in ("equals", "not_equals") and len(self.values) != 1:
            raise ValueError("equality filter requires exactly one value")
        if len(set(self.values)) != len(self.values) or any(not value for value in self.values):
            raise ValueError("filter values must be unique and nonempty")
        if (self.input_column is None) != (self.output_column is None):
            raise ValueError("filter projection needs both input_column and output_column")
        if self.input_column == "" or self.output_column == "":
            raise ValueError("filter projection columns must be nonempty")
        return self


class Aggregation(StrictModel):
    operation: Literal["aggregation"]
    repair_step_index: int = Field(ge=0)
    input_column: str = Field(min_length=1)
    output_column: str = Field(min_length=1)
    group_by: list[str] = Field(min_length=1)
    operator: Literal["sum", "count", "mean", "min", "max"]
    reason: str = Field(min_length=1)
    evidence_paths: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_group_keys(self):
        if len(set(self.group_by)) != len(self.group_by) or self.output_column in self.group_by:
            raise ValueError("group keys must be unique and differ from output column")
        return self


class RepresentationNormalization(StrictModel):
    operation: Literal["representation_normalization"]
    repair_step_index: int = Field(ge=0)
    input_column: str = Field(min_length=1)
    output_column: str = Field(min_length=1)
    method: Literal["trim_whitespace", "lowercase", "uppercase", "remove_prefix", "remove_suffix", "replace_exact", "extract_identifier_from_uri"]
    argument: str | None
    replacement: str | None
    reason: str = Field(min_length=1)
    evidence_paths: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def method_parameters(self):
        if self.method in ("remove_prefix", "remove_suffix", "replace_exact"):
            if not self.argument:
                raise ValueError("method requires nonempty argument")
            if self.method == "replace_exact" and self.replacement is None:
                raise ValueError("replace_exact requires replacement")
        elif self.argument is not None or self.replacement is not None:
            raise ValueError("method takes no argument or replacement")
        if self.method != "replace_exact" and self.replacement is not None:
            raise ValueError("replacement only applies to replace_exact")
        return self


class TaxonomyEntry(StrictModel):
    source: str = Field(min_length=1)
    target: str = Field(min_length=1)


class TaxonomyNormalization(StrictModel):
    operation: Literal["taxonomy_normalization"]
    repair_step_index: int = Field(ge=0)
    input_column: str = Field(min_length=1)
    output_column: str = Field(min_length=1)
    mapping: list[TaxonomyEntry] = Field(min_length=1)
    unmapped_policy: Literal["error", "preserve", "null"] = "error"
    reason: str = Field(min_length=1)
    evidence_paths: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_mapping(self):
        if len({entry.source for entry in self.mapping}) != len(self.mapping):
            raise ValueError("taxonomy mapping sources must be unique")
        return self


Operation = Annotated[Union[UnitConversion, ScopeFilter, Aggregation, RepresentationNormalization, TaxonomyNormalization], Field(discriminator="operation")]


class RepairPlan(StrictModel):
    mapping: Mapping
    operations: list[Operation] = Field(min_length=1)


def _explicit_taxonomy_pairs(value, *, direct_mapping=False):
    """Extract only structured, expressly named crosswalk pairs."""
    found = set()
    if isinstance(value, list):
        for item in value:
            found.update(_explicit_taxonomy_pairs(item))
    elif isinstance(value, dict):
        if direct_mapping:
            found.update((source, target) for source, target in value.items() if isinstance(source, str) and isinstance(target, str))
        for source_key, target_key in (("source_value", "target_value"), ("source_category", "target_category"), ("source", "target")):
            source, target = value.get(source_key), value.get(target_key)
            if isinstance(source, str) and isinstance(target, str) and source and target:
                found.add((source, target))
        for key in ("crosswalk", "crosswalks", "taxonomy_mapping", "taxonomy_mappings", "mapping_table"):
            nested = value.get(key)
            if isinstance(nested, dict):
                found.update((source, target) for source, target in nested.items() if isinstance(source, str) and isinstance(target, str))
            else:
                found.update(_explicit_taxonomy_pairs(nested))
    return found


def validate_plan_context(plan: RepairPlan, decision, evidence: dict, source_columns: list[str], target_columns: list[str]) -> None:
    """Reject identity, ordering, column, and provenance errors before execution."""
    if decision.compatibility_class != "Repairable" or decision.repair.feasible is not True:
        raise ValueError("Only frozen Repairable decisions can be planned")
    if plan.mapping.source_attribute != decision.mapping.source_attribute or plan.mapping.target_attribute != decision.mapping.target_attribute:
        raise ValueError("Repair plan mapping differs from frozen decision")
    steps = decision.repair.steps
    indices = [operation.repair_step_index for operation in plan.operations]
    if indices != sorted(indices) or set(indices) != set(range(len(steps))):
        raise ValueError("Every frozen repair step must have contiguous, ordered operations")
    if any(operation.operation != steps[operation.repair_step_index].type for operation in plan.operations):
        raise ValueError("Operation type differs from its frozen repair step")
    for position, operation in enumerate(plan.operations):
        produced = getattr(operation, "output_column", None)
        if produced and produced != plan.mapping.target_attribute:
            downstream = plan.operations[position + 1:]
            if not any(produced == getattr(later, "input_column", None)
                       or isinstance(later, ScopeFilter) and produced == later.column
                       or isinstance(later, Aggregation) and produced in later.group_by
                       for later in downstream):
                raise ValueError(f"Intermediate repair column is unused: {produced}")
    available = set(source_columns)
    mapped_value_columns = {plan.mapping.source_attribute}
    for operation in plan.operations:
        cited = []
        for path in operation.evidence_paths:
            from decision_inference import _resolve_evidence_path
            if not re.fullmatch(r"(?:source|target)\.[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*|\[\d+\])*", path):
                raise ValueError(f"Unfounded repair evidence path: {path}")
            try:
                cited.append(_resolve_evidence_path(evidence, path))
            except KeyError as exc:
                raise ValueError(f"Unfounded repair evidence path: {path}") from exc
        cited_text = json.dumps(cited, ensure_ascii=False).lower()
        if isinstance(operation, UnitConversion):
            factor = operation.factor
            numeric_forms = {str(factor), format(factor, "g"), str(int(factor)) if factor.is_integer() else ""}
            scale_words = {1000: "thousand", 1000000: "million", 1000000000: "billion"}
            scale_word = scale_words.get(factor)
            if not any(form and re.search(r"(?<![\d.])" + re.escape(form) + r"(?![\d.])", cited_text) for form in numeric_forms) and not (scale_word and scale_word in cited_text):
                raise ValueError("Conversion factor is not grounded in cited evidence")
        if isinstance(operation, ScopeFilter) and any(value.lower() not in cited_text for value in operation.values):
            raise ValueError("Filter value is not grounded in cited evidence")
        if isinstance(operation, RepresentationNormalization) and operation.argument and operation.argument.lower() not in cited_text:
            raise ValueError("Normalization argument is not grounded in cited evidence")
        if isinstance(operation, TaxonomyNormalization):
            mapping_names = ("crosswalk", "crosswalks", "taxonomy_mapping", "taxonomy_mappings", "mapping_table")
            explicit = set().union(*(_explicit_taxonomy_pairs(value, direct_mapping=path.rsplit(".", 1)[-1] in mapping_names)
                                     for path, value in zip(operation.evidence_paths, cited)))
            if any((entry.source, entry.target) not in explicit for entry in operation.mapping):
                raise ValueError("Taxonomy pair lacks explicit crosswalk evidence")
        if isinstance(operation, ScopeFilter):
            if operation.column not in available:
                raise ValueError(f"Missing filter column: {operation.column}")
            if operation.input_column is not None:
                if operation.input_column not in available:
                    raise ValueError(f"Missing filter projection input: {operation.input_column}")
                if operation.input_column not in mapped_value_columns:
                    raise ValueError("Filter projection must use the mapped source value or a prior repair output")
                available.add(operation.output_column)
                mapped_value_columns.add(operation.output_column)
            continue
        if operation.input_column not in available:
            raise ValueError(f"Missing input column: {operation.input_column}")
        if isinstance(operation, Aggregation):
            if any(key not in available for key in operation.group_by):
                raise ValueError("Missing grouping column")
            available = set(operation.group_by) | {operation.output_column}
        else:
            available.add(operation.output_column)
        if operation.input_column in mapped_value_columns:
            mapped_value_columns.add(operation.output_column)
    if plan.mapping.target_attribute not in target_columns:
        raise ValueError("Mapped target column absent from target schema")
    if plan.mapping.target_attribute not in available:
        raise ValueError("Final repair does not produce the mapped target column")
