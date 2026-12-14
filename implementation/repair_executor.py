"""Controlled CSV repair executor; no model text, SQL, or code is executed."""
from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import OrderedDict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import unquote, urlparse

from repair_plan import (Aggregation, RepairPlan, RepresentationNormalization,
                         ScopeFilter, TaxonomyNormalization, UnitConversion)


def _decimal(value: str, column: str) -> Decimal | None:
    if value == "" or value is None:
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Non-numeric value in {column}: {value!r}") from exc
    if not number.is_finite():
        raise ValueError(f"Non-finite value in {column}: {value!r}")
    return number


def _format(number: Decimal | None) -> str:
    if number is None:
        return ""
    return format(number.normalize(), "f")


def _normalize(value: str, operation: RepresentationNormalization) -> str:
    if value == "":
        return ""
    method = operation.method
    if method == "trim_whitespace":
        return value.strip()
    if method == "lowercase":
        return value.lower()
    if method == "uppercase":
        return value.upper()
    if method == "remove_prefix":
        if not value.startswith(operation.argument):
            raise ValueError(f"Expected prefix absent from {value!r}")
        return value[len(operation.argument):]
    if method == "remove_suffix":
        if not value.endswith(operation.argument):
            raise ValueError(f"Expected suffix absent from {value!r}")
        return value[:-len(operation.argument)]
    if method == "replace_exact":
        return operation.replacement if value == operation.argument else value
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.path.strip("/"):
        raise ValueError(f"Not an HTTP identifier URI: {value!r}")
    return unquote(parsed.path.rstrip("/").split("/")[-1])


def apply_operation(rows: list[dict[str, str]], columns: list[str], operation):
    """Return new rows, columns, and any explicit information-loss warnings."""
    columns = list(columns)
    if isinstance(operation, ScopeFilter):
        if operation.column not in columns:
            raise ValueError(f"Missing filter column: {operation.column}")
        wanted = set(operation.values)
        def keep(row):
            value = row[operation.column]
            if value == "":
                return False
            matches = value in wanted
            return matches if operation.operator in ("equals", "in") else not matches
        retained = [dict(row) for row in rows if keep(row)]
        if operation.input_column is not None:
            if operation.input_column not in columns:
                raise ValueError(f"Missing filter projection input: {operation.input_column}")
            if operation.output_column not in columns:
                columns.append(operation.output_column)
            for row in retained:
                row[operation.output_column] = row[operation.input_column]
        return retained, columns, []
    if operation.input_column not in columns:
        raise ValueError(f"Missing input column: {operation.input_column}")
    if isinstance(operation, Aggregation):
        if any(key not in columns for key in operation.group_by):
            raise ValueError("Missing grouping column")
        groups = OrderedDict()
        for row in rows:
            groups.setdefault(tuple(row[key] for key in operation.group_by), []).append(row)
        output = []
        for key, members in groups.items():
            if operation.operator == "count":
                result = Decimal(sum(row[operation.input_column] != "" for row in members))
            else:
                values = [_decimal(row[operation.input_column], operation.input_column) for row in members]
                present = [value for value in values if value is not None]
                result = None
            if operation.operator == "count":
                pass
            elif not present:
                result = None
            elif operation.operator == "sum":
                result = sum(present, Decimal(0))
            elif operation.operator == "mean":
                result = sum(present, Decimal(0)) / Decimal(len(present))
            elif operation.operator == "min":
                result = min(present)
            else:
                result = max(present)
            output.append({**dict(zip(operation.group_by, key)), operation.output_column: _format(result)})
        dropped = sorted(set(columns) - set(operation.group_by) - {operation.output_column})
        warnings = [f"Aggregation discarded columns: {', '.join(dropped)}"] if dropped else []
        return output, [*operation.group_by, operation.output_column], warnings
    result = [dict(row) for row in rows]
    if operation.output_column not in columns:
        columns.append(operation.output_column)
    if isinstance(operation, UnitConversion):
        factor = Decimal(str(operation.factor))
        for row in result:
            value = _decimal(row[operation.input_column], operation.input_column)
            row[operation.output_column] = _format(value * factor) if value is not None else ""
    elif isinstance(operation, RepresentationNormalization):
        for row in result:
            row[operation.output_column] = _normalize(row[operation.input_column], operation)
    elif isinstance(operation, TaxonomyNormalization):
        mapping = {entry.source: entry.target for entry in operation.mapping}
        for row in result:
            value = row[operation.input_column]
            if value == "":
                row[operation.output_column] = ""
            elif value in mapping:
                row[operation.output_column] = mapping[value]
            elif operation.unmapped_policy == "error":
                raise ValueError(f"Unmapped taxonomy value: {value!r}")
            elif operation.unmapped_policy == "preserve":
                row[operation.output_column] = value
            else:
                row[operation.output_column] = ""
    else:
        raise ValueError(f"Unsupported repair operation: {operation.operation}")
    return result, columns, []


def execute_plan(plan: RepairPlan, source_csv: Path, output_csv: Path, *, case_id: str, report_path: Path | None = None) -> dict:
    source_csv, output_csv = Path(source_csv), Path(output_csv)
    if source_csv.resolve() == output_csv.resolve():
        raise ValueError("Repair output must differ from source CSV")
    with source_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Source CSV needs unique headers")
        columns, rows = list(reader.fieldnames), list(reader)
    before = len(rows)
    effects, warnings = [], []
    for operation in plan.operations:
        old_count = len(rows)
        rows, columns, notices = apply_operation(rows, columns, operation)
        warnings.extend(notices)
        effects.append({"operation": operation.operation, "rows_before": old_count, "rows_after": len(rows)})
    if plan.mapping.target_attribute not in columns:
        raise ValueError("Repaired output lacks mapped target column")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".repaired-", dir=output_csv.parent)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader(); writer.writerows(rows)
        os.replace(temporary, output_csv)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    report = {"case_id": case_id, "source_rows_before": before, "source_rows_after": len(rows),
              "operations_executed": effects, "columns_created_or_modified": [getattr(op, "output_column", None) for op in plan.operations if hasattr(op, "output_column")],
              "execution_status": "success", "warnings": warnings, "output_path": str(output_csv)}
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
