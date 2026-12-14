"""Deterministic DuckDB-compatible SQL rendering from validated plans only."""
from __future__ import annotations

from repair_plan import Aggregation, RepairPlan, RepresentationNormalization, ScopeFilter, TaxonomyNormalization, UnitConversion


class UnsupportedSQL(ValueError):
    pass


def identifier(value: str) -> str:
    if not value or "\x00" in value:
        raise ValueError("Invalid SQL identifier")
    return '"' + value.replace('"', '""') + '"'


def literal(value: str) -> str:
    if "\x00" in value:
        raise ValueError("Invalid SQL literal")
    return "'" + value.replace("'", "''") + "'"


def render_sql(plan: RepairPlan, source_columns: list[str], *, table: str = "source") -> str:
    columns = list(source_columns)
    if len(set(columns)) != len(columns):
        raise ValueError("Source columns must be unique")
    ctes = []
    previous = identifier(table)
    for index, operation in enumerate(plan.operations, 1):
        alias = identifier(f"step_{index}")
        if isinstance(operation, ScopeFilter):
            if operation.column not in columns:
                raise ValueError("Missing filter column")
            field = identifier(operation.column)
            values = ", ".join(literal(value) for value in operation.values)
            predicate = f"{field} = {values}" if operation.operator == "equals" else (
                f"{field} <> {values}" if operation.operator == "not_equals" else
                f"{field} {'IN' if operation.operator == 'in' else 'NOT IN'} ({values})")
            if operation.input_column is not None:
                if operation.input_column not in columns:
                    raise ValueError("Missing filter projection input")
                output = identifier(operation.output_column)
                source = identifier(operation.input_column)
                projection = (f"* REPLACE ({source} AS {output})" if operation.output_column in columns
                              else f"*, {source} AS {output}")
                if operation.output_column not in columns:
                    columns.append(operation.output_column)
            else:
                projection = "*"
            query = f"SELECT {projection} FROM {previous} WHERE {field} IS NOT NULL AND {field} <> '' AND {predicate}"
        elif isinstance(operation, Aggregation):
            if operation.input_column not in columns or any(key not in columns for key in operation.group_by):
                raise ValueError("Missing aggregation column")
            keys = ", ".join(identifier(key) for key in operation.group_by)
            aggregate = {"sum": "SUM", "count": "COUNT", "mean": "AVG", "min": "MIN", "max": "MAX"}[operation.operator]
            value = identifier(operation.input_column)
            expression = f"{aggregate}(NULLIF({value}, '')" + ("" if operation.operator == "count" else "::DECIMAL") + ")"
            query = f"SELECT {keys}, {expression} AS {identifier(operation.output_column)} FROM {previous} GROUP BY {keys}"
            columns = [*operation.group_by, operation.output_column]
        else:
            if operation.input_column not in columns:
                raise ValueError("Missing operation input column")
            field = identifier(operation.input_column)
            if isinstance(operation, UnitConversion):
                expression = f"CAST(NULLIF({field}, '') AS DECIMAL) * {operation.factor}"
            elif isinstance(operation, RepresentationNormalization):
                if operation.method == "trim_whitespace":
                    expression = f"TRIM({field})"
                elif operation.method == "lowercase":
                    expression = f"LOWER({field})"
                elif operation.method == "uppercase":
                    expression = f"UPPER({field})"
                elif operation.method == "replace_exact":
                    expression = f"CASE WHEN {field} = {literal(operation.argument)} THEN {literal(operation.replacement)} ELSE {field} END"
                else:
                    raise UnsupportedSQL(f"SQL renderer does not support {operation.method}")
            elif isinstance(operation, TaxonomyNormalization):
                if operation.unmapped_policy == "error":
                    raise UnsupportedSQL("SQL renderer cannot enforce taxonomy unmapped_policy=error")
                cases = " ".join(f"WHEN {field} = {literal(entry.source)} THEN {literal(entry.target)}" for entry in sorted(operation.mapping, key=lambda entry: entry.source))
                fallback = field if operation.unmapped_policy == "preserve" else "NULL"
                expression = f"CASE {cases} ELSE {fallback} END"
            else:
                raise UnsupportedSQL(f"Unsupported operation: {operation.operation}")
            output = identifier(operation.output_column)
            if operation.output_column in columns:
                query = f"SELECT * REPLACE ({expression} AS {output}) FROM {previous}"
            else:
                query = f"SELECT *, {expression} AS {output} FROM {previous}"
                columns.append(operation.output_column)
        ctes.append(f"{alias} AS (\n  {query}\n)")
        previous = alias
    return "WITH\n" + ",\n".join(ctes) + f"\nSELECT * FROM {previous};\n"
