"""Independent post-execution checks; optional gold is read only after execution."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import unquote, urlsplit

from repair_plan import Aggregation, RepairPlan, RepresentationNormalization, ScopeFilter, TaxonomyNormalization, UnitConversion


def _csv(path: Path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV header missing: {path}")
        return list(reader.fieldnames), list(reader)


def _equal_value(actual: str, expected: str, tolerance: Decimal) -> bool:
    if actual == expected:
        return True
    try:
        a, b = Decimal(actual), Decimal(expected)
        return a.is_finite() and b.is_finite() and abs(a - b) <= tolerance
    except InvalidOperation:
        return False


def _gold_compare(actual_columns, actual_rows, gold_csv: Path, tolerance: Decimal):
    gold_columns, gold_rows = _csv(gold_csv)
    missing = sorted(set(gold_columns) - set(actual_columns))
    if missing:
        return {"status": "failed", "reason": "Missing gold columns", "missing_columns": missing}
    if len(actual_rows) != len(gold_rows):
        return {"status": "failed", "reason": "Row count differs", "actual_rows": len(actual_rows), "gold_rows": len(gold_rows)}
    # Fast exact multiset check, then deterministic tolerance-aware matching.
    projected = [tuple(row[column] for column in gold_columns) for row in actual_rows]
    expected = [tuple(row[column] for column in gold_columns) for row in gold_rows]
    if Counter(projected) == Counter(expected):
        return {"status": "passed", "exact_match": True, "numeric_tolerance": str(tolerance)}
    remaining = list(projected)
    unmatched = []
    for gold_row in expected:
        index = next((i for i, row in enumerate(remaining) if all(_equal_value(a, b, tolerance) for a, b in zip(row, gold_row))), None)
        if index is None:
            unmatched.append(dict(zip(gold_columns, gold_row)))
        else:
            remaining.pop(index)
    if unmatched:
        return {"status": "failed", "reason": "Values differ", "unmatched_gold_rows": unmatched[:5], "unmatched_actual_rows": [dict(zip(gold_columns, row)) for row in remaining[:5]]}
    return {"status": "passed", "exact_match": False, "numeric_tolerance": str(tolerance)}


def _number(value: str) -> Decimal | None:
    if value == "" or value is None:
        return None
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"Non-finite numeric value: {value!r}")
    return number


def _text(number: Decimal | None) -> str:
    return "" if number is None else format(number.normalize(), "f")


def _representation(value: str, operation: RepresentationNormalization) -> str:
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
            raise ValueError("Declared prefix absent")
        return value.removeprefix(operation.argument)
    if method == "remove_suffix":
        if not value.endswith(operation.argument):
            raise ValueError("Declared suffix absent")
        return value.removesuffix(operation.argument)
    if method == "replace_exact":
        return operation.replacement if value == operation.argument else value
    uri = urlsplit(value)
    if uri.scheme not in ("http", "https") or not uri.path.strip("/"):
        raise ValueError("Invalid identifier URI")
    return unquote(uri.path.rstrip("/").rsplit("/", 1)[-1])


def _expected_step(rows: list[dict[str, str]], columns: list[str], operation):
    """Compute declarative postconditions without calling executor code."""
    if isinstance(operation, ScopeFilter):
        if operation.column not in columns:
            raise ValueError("Missing filter column")
        accepted = set(operation.values)
        positive = operation.operator in ("equals", "in")
        retained = [row.copy() for row in rows if row[operation.column] != "" and ((row[operation.column] in accepted) == positive)]
        output_columns = columns[:]
        if operation.input_column is not None:
            if operation.input_column not in columns:
                raise ValueError("Missing filter projection input")
            if operation.output_column not in output_columns:
                output_columns.append(operation.output_column)
            for row in retained:
                row[operation.output_column] = row[operation.input_column]
        return retained, output_columns
    if operation.input_column not in columns:
        raise ValueError("Missing input column")
    if isinstance(operation, Aggregation):
        if any(key not in columns for key in operation.group_by):
            raise ValueError("Missing group key")
        buckets = defaultdict(list)
        key_order = []
        for row in rows:
            key = tuple(row[name] for name in operation.group_by)
            if key not in buckets:
                key_order.append(key)
            buckets[key].append(row[operation.input_column])
        result = []
        for key in key_order:
            raw = buckets[key]
            if operation.operator == "count":
                aggregate = Decimal(sum(value != "" for value in raw))
            else:
                present = [_number(value) for value in raw if value != ""]
                if not present:
                    aggregate = None
                elif operation.operator == "sum":
                    aggregate = sum(present, Decimal(0))
                elif operation.operator == "mean":
                    aggregate = sum(present, Decimal(0)) / len(present)
                elif operation.operator == "min":
                    aggregate = min(present)
                else:
                    aggregate = max(present)
            result.append({**dict(zip(operation.group_by, key)), operation.output_column: _text(aggregate)})
        return result, [*operation.group_by, operation.output_column]
    next_columns = columns[:] if operation.output_column in columns else [*columns, operation.output_column]
    result = []
    for original in rows:
        row = original.copy()
        value = original[operation.input_column]
        if isinstance(operation, UnitConversion):
            amount = _number(value)
            transformed = _text(amount * Decimal(str(operation.factor))) if amount is not None else ""
        elif isinstance(operation, RepresentationNormalization):
            transformed = _representation(value, operation)
        elif isinstance(operation, TaxonomyNormalization):
            crosswalk = {pair.source: pair.target for pair in operation.mapping}
            if value == "":
                transformed = ""
            elif value in crosswalk:
                transformed = crosswalk[value]
            elif operation.unmapped_policy == "preserve":
                transformed = value
            elif operation.unmapped_policy == "null":
                transformed = ""
            else:
                raise ValueError(f"Unmapped taxonomy value: {value!r}")
        else:
            raise ValueError("Unsupported operation")
        row[operation.output_column] = transformed
        result.append(row)
    return result, next_columns


def validate_repair(plan: RepairPlan, source_csv: Path, repaired_csv: Path, target_schema: dict,
                    *, gold_csv: Path | None = None, numeric_tolerance: str = "0", report_path: Path | None = None) -> dict:
    if not Path(repaired_csv).is_file():
        raise ValueError("Repaired CSV does not exist")
    tolerance = Decimal(numeric_tolerance)
    if not tolerance.is_finite() or tolerance < 0:
        raise ValueError("Numeric tolerance must be finite and nonnegative")
    columns, source = _csv(source_csv)
    repaired_columns, repaired = _csv(repaired_csv)
    checks = []
    expected_rows = source
    expected_columns = columns
    for operation in plan.operations:
        previous_count = len(expected_rows)
        expected_rows, expected_columns = _expected_step(expected_rows, expected_columns, operation)
        check = {"operation": operation.operation, "rows_before": previous_count, "rows_after": len(expected_rows)}
        if isinstance(operation, ScopeFilter):
            check["filter_postcondition"] = all(
                (row[operation.column] in operation.values) == (operation.operator in ("equals", "in"))
                and row[operation.column] != "" for row in expected_rows)
        if isinstance(operation, Aggregation):
            keys = [tuple(row[key] for key in operation.group_by) for row in expected_rows]
            check["unique_group_keys"] = len(keys) == len(set(keys))
        checks.append(check)
    target = plan.mapping.target_attribute
    problems = []
    if target not in repaired_columns:
        problems.append(f"Mapped target column absent: {target}")
    if repaired_columns != expected_columns or repaired != expected_rows:
        problems.append("Repaired rows or columns differ from declared operation postconditions")
    if any(check.get("filter_postcondition") is False or check.get("unique_group_keys") is False for check in checks):
        problems.append("Operation-specific postcondition failed")
    attributes = target_schema.get("attributes", target_schema.get("variableMeasured", []))
    target_attr = next((attribute for attribute in attributes if attribute.get("name") == target), {})
    datatype = str(target_attr.get("datatype") or target_attr.get("type") or "").lower()
    if target in repaired_columns and any(token in datatype for token in ("number", "numeric", "integer", "decimal", "float")):
        for row in repaired:
            value = row[target]
            if value:
                try:
                    if not Decimal(value).is_finite():
                        raise InvalidOperation()
                except InvalidOperation:
                    problems.append(f"Target datatype mismatch: {value!r}")
                    break
    gold = _gold_compare(repaired_columns, repaired, gold_csv, tolerance) if gold_csv is not None else None
    result = {"structural_status": "passed" if not problems else "failed", "problems": problems,
              "source_rows": len(source), "repaired_rows": len(repaired), "operation_checks": checks,
              "gold_output_validation": gold}
    if report_path:
        Path(report_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
