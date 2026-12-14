"""Deterministic, mapping-centered observations for direct semantic decision.

Only explicit source data/schema, target schema, and an established mapping are read.
No compatibility gold, prior decisions, or repair plans enter this path.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

DIMENSIONS = ("unit", "scope", "aggregation", "temporal", "representation", "taxonomy")
TERMS = {
    "unit": {"unit", "currency", "curr", "denomination", "measure", "measurement", "scale", "multiplier", "percent", "percentage", "rate", "magnitude", "precision", "round", "rounded", "usd", "eur", "gbp"},
    "scope": {"country", "nation", "region", "market", "channel", "division", "segment", "population", "customer", "client", "product", "category", "status", "geography", "territory", "area", "sector", "department"},
    "aggregation": {"id", "identifier", "key", "entity", "company", "organization", "organisation", "transaction", "record", "group", "subtotal", "total", "count", "sum", "year", "quarter", "month", "day", "period", "category"},
    "temporal": {"date", "time", "timestamp", "year", "quarter", "month", "day", "period", "fiscal", "reporting", "effective", "valid", "asof"},
    "representation": {"format", "formatted", "representation", "encoding", "encoded", "prefix", "suffix", "punctuation", "case", "casing", "canonical", "normalized", "display", "raw", "uri", "url", "identifier", "id", "code", "label", "text"},
    "taxonomy": {"taxonomy", "taxonomic", "vocabulary", "classification", "class", "category", "sector", "industry", "country", "nation", "region", "code", "label", "hierarchy", "scheme", "standard", "cldr", "gics"},
}
SYNONYMS = {"geo": "geography", "location": "region", "locale": "region", "nation": "country", "yr": "year", "qtr": "quarter", "mo": "month", "amt": "amount", "pct": "percent", "org": "organization", "firm": "company", "fx": "currency", "ccy": "currency", "dept": "department", "normalised": "normalized"}
TAXONOMY_KEYS = ("taxonomy", "taxonomies", "vocabulary", "classification", "codeSystem", "scheme", "standard")
DATASET_KEYS = ("name", "dataset", "title", "description", "temporalCoverage", "datePublished", "dateModified", "version", "creator", "publisher", "source", "provider", "keywords", "qualifiers", *TAXONOMY_KEYS)
ATTRIBUTE_KEYS = ("name", "title", "description", "datatype", "type", "unit", "unitText", "scope", "aggregation", "temporal_interpretation", "qualifiers", "format", "examples", *TAXONOMY_KEYS)


def _tokens(value):
    words = re.findall(r"[a-z]+|[0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(value)).lower())
    return {SYNONYMS.get(word, word) for word in words}


def _read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header: {path}")
        return list(reader.fieldnames), list(reader)


def _schema(schema):
    if "attributes" in schema:
        attrs = schema["attributes"]
    elif "variableMeasured" in schema:
        attrs = schema["variableMeasured"]
    elif "properties" in schema:
        attrs = [dict(name=name, **definition) for name, definition in schema["properties"].items()]
    else:
        raise ValueError("Unsupported schema format: expected attributes, variableMeasured, or properties")
    by_name = {attr["name"]: {key: attr[key] for key in ATTRIBUTE_KEYS if key in attr} for attr in attrs}
    dataset = {key: schema[key] for key in DATASET_KEYS if key in schema}
    return dataset, by_name


def _number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def _date(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    try:
        if re.fullmatch(r"\d{4}", value):
            return date(int(value), 1, 1), "year"
        if re.fullmatch(r"\d{4}-\d{2}", value):
            return date.fromisoformat(value + "-01"), "month"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value), "day"
        if "T" in value:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).date(), "timestamp"
    except ValueError:
        pass
    return None


def _quantile(values, fraction):
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def _profile(values, hint=""):
    total = len(values)
    present = [str(v).strip() for v in values if v is not None and str(v).strip()]
    counts = Counter(present)
    base = {"row_count": total, "non_null_count": len(present), "null_fraction": round((total - len(present)) / total, 6) if total else None, "distinct_count": len(counts)}
    if not present:
        return {"datatype": "undetermined", "statistics": base, "representative_values": []}
    dates = [_date(v) for v in present]
    nums = [_number(v) for v in present]
    hint_tokens = _tokens(hint)
    is_date = all(d is not None for d in dates) and ("date" in hint_tokens or "time" in hint_tokens or any("-" in v for v in present))
    if is_date:
        ordered = sorted(present, key=lambda v: (_date(v)[0], v))
        base.update(earliest=ordered[0], latest=ordered[-1], observed_formats=sorted({d[1] for d in dates}))
        reps = [ordered[0], ordered[len(ordered)//2], ordered[-1]]
        kind = "date"
    elif all(n is not None for n in nums):
        ordered = sorted(nums)
        base.update(minimum=ordered[0], maximum=ordered[-1], median=statistics.median(ordered), quantiles={"p25": _quantile(ordered, .25), "p75": _quantile(ordered, .75)})
        reps = [ordered[0], ordered[len(ordered)//2], ordered[-1]]
        common = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        reps.extend(float(v) for v, _ in common[:2])
        kind = "numeric"
    else:
        common = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        base["most_frequent"] = [{"value": v, "count": n} for v, n in common[:5]]
        rare = sorted(counts.items(), key=lambda pair: (pair[1], pair[0]))
        reps = [v for v, _ in common[:3]] + [v for v, _ in rare[:2]]
        kind = "categorical"
    return {"datatype": kind, "statistics": base, "representative_values": list(dict.fromkeys(reps))[:5]}


def _score(name, attr, profile, dimension):
    tokens = _tokens(" ".join(str(attr.get(k, "")) for k in ("name", "description", "unit", "unitText", "scope", "aggregation", "temporal_interpretation", "qualifiers", "format", *TAXONOMY_KEYS)))
    name_tokens = _tokens(name)
    hits = tokens & TERMS[dimension]
    name_hits = name_tokens & TERMS[dimension]
    if dimension == "scope" and name_tokens & {"year", "quarter", "month", "day", "date", "time", "timestamp", "period"} and not name_tokens & TERMS["scope"]:
        # A month is a time key, even when described as a "category".
        return None
    if dimension == "aggregation":
        # Generic descriptions such as "total company assets" do not make an
        # unrelated measure a useful grouping field.
        structural_names = {"id", "identifier", "key", "entity", "company", "organization", "transaction", "record", "group", "year", "quarter", "month", "day", "period", "date", "category", "region", "market", "channel", "division", "segment"}
        metadata_hits = _tokens(str(attr.get("aggregation", ""))) & {"key", "identifier", "category", "grouping"}
        name_hits &= structural_names
        hits = name_hits | metadata_hits
    lexical = 3 * len(name_hits) + min(2, len(hits - name_hits))
    if not lexical:
        return None
    kind = profile["datatype"]
    distinct = profile["statistics"]["distinct_count"]
    rows = profile["statistics"]["non_null_count"]
    usefulness = 0
    utility = 0
    if dimension == "scope" and kind == "categorical" and 1 < distinct < max(30, rows):
        usefulness, utility = 2, 2
    if dimension == "aggregation" and (name_tokens & {"id", "identifier", "key", "company", "organization", "transaction", "year", "month", "quarter", "date"}):
        usefulness, utility = 2, 2
    if dimension == "temporal" and (kind == "date" or name_tokens & {"year", "month", "quarter", "date", "period"}):
        usefulness, utility = 2, 1
    if dimension == "unit" and name_tokens & {"unit", "currency", "scale", "multiplier", "precision"}:
        usefulness, utility = 1, 2
    if dimension == "representation" and (name_tokens & {"format", "normalized", "display", "raw", "uri", "url", "identifier", "id", "code", "label"} or attr.get("format")):
        usefulness, utility = 2, 1
    if dimension == "taxonomy" and kind == "categorical" and 1 < distinct:
        usefulness = 2
        if name_tokens & {"code", "label", "category", "country", "region", "sector", "industry"} or any(attr.get(key) for key in TAXONOMY_KEYS):
            utility = 2
    return {"dimension_relevance": lexical, "structural_usefulness": usefulness, "repair_utility": utility, "total": lexical + usefulness + utility}


def _supporting(columns, attrs, profiles, focal, limit):
    candidates = {d: [] for d in DIMENSIONS}
    for name in columns:
        if name == focal:
            continue
        attr = attrs.get(name, {"name": name})
        for dimension in DIMENSIONS:
            score = _score(name, attr, profiles[name], dimension)
            if score:
                candidates[dimension].append((name, score))
    selected = []
    per_dimension = {d: [] for d in DIMENSIONS}
    for dimension in DIMENSIONS:
        ranked = sorted(candidates[dimension], key=lambda item: (-item[1]["total"], item[0]))
        for name, score in ranked:
            if len(per_dimension[dimension]) >= limit:
                break
            # Avoid duplicate detailed fields; the field can serve multiple dimensions.
            if name in selected:
                per_dimension[dimension].append(name)
                continue
            signature = (dimension, profiles[name]["datatype"], tuple(profiles[name]["representative_values"][:3]))
            if any((dimension, profiles[other]["datatype"], tuple(profiles[other]["representative_values"][:3])) == signature for other in per_dimension[dimension]):
                continue
            selected.append(name)
            per_dimension[dimension].append(name)
    details = []
    for name in selected:
        details.append({"name": name, "attribute_metadata": attrs.get(name, {"name": name}), "datatype": profiles[name]["datatype"], "statistics": profiles[name]["statistics"], "representative_values": profiles[name]["representative_values"], "dimensions": [d for d in DIMENSIONS if name in per_dimension[d]], "scores": {d: next(score for candidate, score in candidates[d] if candidate == name) for d in DIMENSIONS if name in per_dimension[d]}})
    return details, per_dimension


def _rows(rows, focal, selected, profiles, limit):
    if not rows or limit <= 0:
        return []
    fields = [focal] + [item["name"] for item in selected]
    chosen = []
    # Cover extrema and median magnitude of the focal attribute.
    numeric = [(_number(row.get(focal)), i) for i, row in enumerate(rows)]
    numeric = sorted((v, i) for v, i in numeric if v is not None)
    if numeric:
        chosen.extend(numeric[j][1] for j in (0, len(numeric)//2, len(numeric)-1))
    else:
        counts = Counter(row.get(focal, "") for row in rows)
        for value, _ in sorted(counts.items(), key=lambda x: (-x[1], str(x[0])))[:2]:
            chosen.append(next(i for i, row in enumerate(rows) if row.get(focal, "") == value))
    # Cover distinct scope, period, representation, and taxonomy values.
    for field in [item["name"] for item in selected if set(item["dimensions"]) & {"scope", "temporal", "representation", "taxonomy"}]:
        values = sorted({row.get(field, "") for row in rows if row.get(field, "")})
        for value in values[: min(3, limit)]:
            chosen.append(next(i for i, row in enumerate(rows) if row.get(field, "") == value))
    # Show repeated entities with differing records when possible.
    identifiers = [item["name"] for item in selected if set(_tokens(item["name"])) & {"company", "organization", "entity", "id", "identifier"}]
    if identifiers:
        key = identifiers[0]
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            if row.get(key):
                groups[row[key]].append(i)
        for _, indices in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
            if len(indices) > 1 and len({tuple(rows[i].get(f, "") for f in fields) for i in indices}) > 1:
                chosen.extend(indices[:2])
                break
    result = []
    for i in chosen:
        if i not in result:
            result.append(i)
        if len(result) == limit:
            break
    # Fill only if structural choices did not fill the budget.
    if len(result) < limit:
        for i in range(len(rows)):
            if i not in result:
                result.append(i)
            if len(result) == limit:
                break
    return [{"row_index": i, "values": {field: rows[i].get(field, "") for field in fields}} for i in result]


def _signals(focal, attr, profile, selected, rows, dataset):
    signals = []
    text = " ".join(str(attr.get(k, "")) for k in ("description", "unit", "unitText", "aggregation", "scope", "temporal_interpretation"))
    stats = profile["statistics"]
    # Large stored magnitudes beside a declared large multiplier merit review, not a conclusion.
    if re.search(r"\b(billion|million|trillion)\b", text, re.I) and profile["datatype"] == "numeric":
        magnitude = abs(stats["median"])
        if magnitude >= 1_000_000_000:
            signals.append({"dimension": "unit", "observation": "Declared large monetary scale and large stored magnitudes coexist; review possible scaling ambiguity.", "evidence": {"declared_text": text.strip(), "observed_median": stats["median"]}})
    temporal_fields = [item["name"] for item in selected if "temporal" in item["dimensions"]]
    if re.search(r"\bannual|yearly\b", text, re.I) and any(_tokens(f) & {"month", "quarter"} for f in temporal_fields):
        signals.append({"dimension": "temporal", "observation": "Annual wording coexists with month/quarter fields.", "evidence": {"temporal_fields": temporal_fields}})
    scope_fields = [item["name"] for item in selected if "scope" in item["dimensions"]]
    entity_fields = [item["name"] for item in selected if _tokens(item["name"]) & {"company", "organization", "entity", "id", "identifier"}]
    if re.search(r"\b(all|global|overall|total)\b", text, re.I) and entity_fields:
        entity = entity_fields[0]
        for field in scope_fields:
            by_entity = defaultdict(set)
            for row in rows:
                if row.get(entity) and row.get(field) and row.get(focal):
                    by_entity[row[entity]].add((row[field], row[focal]))
            examples = [key for key, pairs in sorted(by_entity.items())
                        if len({value for value, _ in pairs}) > 1
                        and len({value for _, value in pairs}) > 1]
            if examples:
                signals.append({"dimension": "scope", "observation": "Broad wording coexists with varying focal values across discriminator values for repeated entities; review possible scope tension.", "evidence": {"entity_field": entity, "discriminator_field": field, "repeated_entities_with_variation": len(examples), "example_entities": examples[:3]}})
    if entity_fields and re.search(r"\b(total|aggregate|summed|annual)\b", text, re.I):
        key = entity_fields[0]
        counts = Counter(row.get(key, "") for row in rows if row.get(key))
        repeated = sum(n > 1 for n in counts.values())
        if repeated:
            signals.append({"dimension": "aggregation", "observation": "Aggregate wording coexists with repeated entity records.", "evidence": {"entity_field": key, "repeated_entity_count": repeated}})
    values = [str(row.get(focal, "")).strip() for row in rows if str(row.get(focal, "")).strip()]
    if profile["datatype"] == "categorical" and len(set(values)) >= 2:
        suffixes = Counter(value.split()[-1] for value in values if len(value.split()) > 1)
        common = sorted(suffixes.items(), key=lambda pair: (-pair[1], pair[0]))
        if common and common[0][1] >= 2:
            signals.append({"dimension": "representation", "observation": "Categorical values share a trailing token; this is a surface pattern only.", "evidence": {"trailing_token": common[0][0], "observed_count": common[0][1]}})
    references = {key: value for key in TAXONOMY_KEYS if (value := attr.get(key, dataset.get(key))) is not None}
    if references:
        signals.append({"dimension": "taxonomy", "observation": "Metadata references a classification resource or scheme; no crosswalk is inferred.", "evidence": {"metadata_references": references}})
    return signals


def build_attribute_evidence(*, side, dataset_name, schema, focal_attribute, columns=None, rows=None, max_supporting_per_dimension=4, max_rows=7):
    """Build one side's JSON-serializable evidence, using only supplied inputs."""
    if side not in ("source", "target"):
        raise ValueError("side must be source or target")
    if max_supporting_per_dimension < 0 or max_rows < 0:
        raise ValueError("limits must be nonnegative")
    dataset, attrs = _schema(schema)
    columns = list(columns) if columns is not None else list(attrs)
    rows = list(rows) if rows is not None else []
    if focal_attribute not in columns:
        raise ValueError(f"Focal field {focal_attribute!r} absent from {side} schema/data")
    profiles = {name: _profile([row.get(name, "") for row in rows], str(attrs.get(name, {}).get("datatype", "")) + " " + name) for name in columns}
    selected, by_dimension = _supporting(columns, attrs, profiles, focal_attribute, max_supporting_per_dimension) if rows else ([], {d: [] for d in DIMENSIONS})
    # A target schema without rows still supplies lexical candidate fields, but no data-backed scores.
    if not rows:
        selected, by_dimension = _supporting(columns, attrs, profiles, focal_attribute, max_supporting_per_dimension)
    attr = attrs.get(focal_attribute, {"name": focal_attribute})
    profile = profiles[focal_attribute]
    names = [item["name"] for item in selected]
    scope_candidates = [n for n in by_dimension["scope"] if n in names]
    group_candidates = [n for n in by_dimension["aggregation"] if n in names]
    entity_candidates = [n for n in group_candidates if _tokens(n) & {"company", "organization", "entity", "id", "identifier"}]
    repeated = False
    if rows and entity_candidates:
        counts = Counter(row.get(entity_candidates[0], "") for row in rows if row.get(entity_candidates[0]))
        repeated = any(n > 1 for n in counts.values())
    return {
        "source_or_target": side,
        "dataset_name": dataset_name,
        "focal_attribute": focal_attribute,
        "dataset_metadata": dataset,
        "schema_columns": columns,
        "attribute_metadata": attr,
        "datatype": attr.get("datatype") or attr.get("type") or profile["datatype"],
        "statistics": profile["statistics"] if rows else None,
        "representative_values": profile["representative_values"] if rows else attr.get("examples", []),
        "selected_supporting_fields": selected,
        "selected_by_dimension": by_dimension,
        "representative_rows": _rows(rows, focal_attribute, selected, profiles, max_rows),
        "contradiction_signals": _signals(focal_attribute, attr, profile, selected, rows, dataset) if rows else [],
        "repair_relevant_observations": {
            "possible_filter_fields": scope_candidates,
            "possible_grouping_fields": group_candidates,
            "possible_representation_fields": by_dimension["representation"],
            "possible_taxonomy_fields": by_dimension["taxonomy"],
            "taxonomy_metadata_references": {key: value for key in TAXONOMY_KEYS if (value := attr.get(key, dataset.get(key))) is not None},
            "component_rows_observed": "observed" if repeated else ("not_observed" if rows else "undetermined"),
            "observed_row_count": len(rows) if rows else None,
        },
    }


def build_mapping_evidence(*, source_csv, source_schema, target_schema, mapping, max_supporting_per_dimension=4, max_rows=7):
    """Build logically separate source and target packages for an established mapping."""
    source_schema = _read_json(source_schema) if isinstance(source_schema, (str, Path)) else source_schema
    target_schema = _read_json(target_schema) if isinstance(target_schema, (str, Path)) else target_schema
    if isinstance(mapping, (str, Path)):
        mapping = _read_json(mapping)
    if "mappings" in mapping:
        if len(mapping["mappings"]) != 1:
            raise ValueError("Choose exactly one mapping before building evidence")
        mapping = mapping["mappings"][0]
    source_field = mapping.get("source_attribute") or mapping.get("source_column")
    target_field = mapping.get("target_attribute") or mapping.get("target_column")
    if not source_field or not target_field:
        raise ValueError("Mapping must specify source and target attributes")
    source_dataset = mapping.get("source_dataset") or source_schema.get("dataset") or source_schema.get("name") or Path(source_csv).stem
    target_dataset = mapping.get("target_dataset") or target_schema.get("dataset") or target_schema.get("title") or "target"
    identity = {"source_dataset": source_dataset, "source_attribute": source_field, "target_dataset": target_dataset, "target_attribute": target_field}
    columns, rows = _read_csv(source_csv)
    kwargs = {"max_supporting_per_dimension": max_supporting_per_dimension, "max_rows": max_rows}
    source = build_attribute_evidence(side="source", dataset_name=source_dataset, schema=source_schema, focal_attribute=source_field, columns=columns, rows=rows, **kwargs)
    target = build_attribute_evidence(side="target", dataset_name=target_dataset, schema=target_schema, focal_attribute=target_field, **kwargs)
    return {"mapping": identity, "source": source, "target": target}


def main():
    parser = argparse.ArgumentParser(description="Inspect deterministic evidence for one established mapping")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--case", type=Path, help="Synthetic case directory")
    mode.add_argument("--real", type=Path, help="Real project directory")
    parser.add_argument("--source-dataset", help="Real dataset stem: dbpedia, forbes, fullcontact")
    parser.add_argument("--source-field", help="Real mapped source field")
    parser.add_argument("--target-field", help="Real mapped target field")
    parser.add_argument("--max-supporting-per-dimension", type=int, default=4)
    parser.add_argument("--max-rows", type=int, default=7)
    args = parser.parse_args()
    if args.case:
        root = args.case
        paths = dict(source_csv=root / "source.csv", source_schema=root / "source_schema.json", target_schema=root / "target_schema.json", mapping=root / "mapping.json")
    else:
        if not (args.source_dataset and args.source_field and args.target_field):
            parser.error("--real requires --source-dataset, --source-field, and --target-field")
        root = args.real
        # The schema-matching file supplies correspondence only; compatibility gold is never read.
        pairs = _read_json(root / "sm_mapping_gold.json")["mappings"]
        pair = next((p for p in pairs if p.get("source_dataset") == args.source_dataset and p.get("source_column") == args.source_field and p.get("target_column") == args.target_field), None)
        if pair is None:
            parser.error("That established mapping was not found")
        paths = dict(source_csv=root / f"{args.source_dataset}.csv", source_schema=root / f"{args.source_dataset}_metadata.json", target_schema=root / "target_schema.json", mapping={"source_dataset": pair["source_dataset"], "source_column": pair["source_column"], "target_dataset": pair["target_dataset"], "target_column": pair["target_column"]})
    result = build_mapping_evidence(**paths, max_supporting_per_dimension=args.max_supporting_per_dimension, max_rows=args.max_rows)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
