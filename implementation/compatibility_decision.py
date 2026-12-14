"""Strict structured semantic decision returned directly by the model."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

CompatibilityClass = Literal["Direct", "Repairable", "Incompatible", "Uncertain"]
MismatchType = Literal["unit", "scope", "aggregation", "temporal", "representation", "taxonomy"]
AssessmentStatus = Literal["compatible", "mismatch", "uncertain", "not_applicable"]
RepairType = Literal["unit_conversion", "scope_filter", "aggregation", "representation_normalization", "taxonomy_normalization"]
DIMENSION_ORDER = ("unit", "scope", "aggregation", "temporal", "representation", "taxonomy")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Mapping(StrictModel):
    source_attribute: str = Field(min_length=1)
    target_attribute: str = Field(min_length=1)


class DimensionAssessment(StrictModel):
    status: AssessmentStatus
    reason: str = Field(min_length=1)


class DimensionAssessments(StrictModel):
    unit: DimensionAssessment
    scope: DimensionAssessment
    aggregation: DimensionAssessment
    temporal: DimensionAssessment
    representation: DimensionAssessment
    taxonomy: DimensionAssessment


class RepairStep(StrictModel):
    type: RepairType
    description: str = Field(min_length=1)

    @model_validator(mode="after")
    def nonblank_description(self):
        if not self.description.strip():
            raise ValueError("repair step description must not be blank")
        return self


class Repair(StrictModel):
    feasible: bool | None
    steps: list[RepairStep]


class Evidence(StrictModel):
    side: Literal["source", "target", "both"]
    source: str = Field(pattern=r"^(source|target)\.[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*|\[\d+\])*$")
    detail: str = Field(min_length=1)

    @model_validator(mode="after")
    def side_matches_path(self):
        if self.side != "both" and not self.source.startswith(self.side + "."):
            raise ValueError("evidence side and source path disagree")
        return self


class CompatibilityDecision(StrictModel):
    mapping: Mapping
    compatibility_class: CompatibilityClass
    mismatch_types: list[MismatchType]
    dimension_assessments: DimensionAssessments
    repair: Repair
    reason: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)

    @model_validator(mode="after")
    def internal_consistency(self):
        label = self.compatibility_class
        expected = {"Direct": False, "Repairable": True, "Incompatible": False, "Uncertain": None}[label]
        if self.repair.feasible is not expected:
            raise ValueError(f"repair.feasible must be {expected!r} for {label}")
        if len(set(self.mismatch_types)) != len(self.mismatch_types):
            raise ValueError("mismatch_types must not contain duplicates")
        assessments = self.dimension_assessments
        assessed_mismatches = [name for name in DIMENSION_ORDER if getattr(assessments, name).status == "mismatch"]
        if self.mismatch_types != assessed_mismatches:
            raise ValueError("mismatch_types must exactly match mismatch assessments in canonical order")
        if label in ("Repairable", "Incompatible") and not self.mismatch_types:
            raise ValueError(f"{label} requires a mismatch_type")
        if label == "Direct" and any(
            getattr(assessments, name).status in ("mismatch", "uncertain")
            for name in DimensionAssessments.model_fields
        ):
            raise ValueError("Direct cannot contain mismatch or uncertain assessments")
        if label == "Uncertain" and not any(
            getattr(assessments, name).status == "uncertain"
            for name in DimensionAssessments.model_fields
        ):
            raise ValueError("Uncertain requires an uncertain assessment")
        if label == "Repairable" and any(
            getattr(assessments, name).status == "uncertain" for name in DIMENSION_ORDER
        ):
            raise ValueError("Repairable cannot contain uncertain assessments")
        if label == "Repairable" and not self.repair.steps:
            raise ValueError("Repairable requires at least one repair step")
        if label != "Repairable" and self.repair.steps:
            raise ValueError("Only Repairable may specify repair steps")
        return self
