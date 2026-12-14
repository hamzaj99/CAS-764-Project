"""Narrow, data-backed checks for MaDI and controlled OCSF evidence.

Rules use target constraints and raw values, never a case ID or gold label.  A
check returns passed only for a complete, explicit witness; otherwise it asks
for review.  A failed check is a concrete contradiction, not a new class label.
"""
from __future__ import annotations

import ipaddress
import re
from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

CheckTuple = tuple[str, str, str]


def _values(rows, field):
    if not rows or any(field not in row for row in rows):
        return []
    return [str(row[field]).strip() for row in rows
            if row[field] is not None and str(row[field]).strip()]


def _nonnegative_numbers(values):
    try:
        converted = [Decimal(value) for value in values]
    except InvalidOperation:
        return False
    return bool(converted) and all(value.is_finite() and value >= 0 for value in converted)


def _property(context, field):
    return context.get("target_schema", {}).get("properties", {}).get(field, {})


def _uncertain_in(decision, dimensions):
    return any(getattr(decision.dimension_assessments, name).status == "uncertain"
               for name in dimensions)


def _ambiguity_check(decision, dimensions, name, detail):
    if _uncertain_in(decision, dimensions):
        return [(name, "passed", detail)]
    return [(name, "review", "Ambiguity exists, but the decision does not mark its relevant dimension uncertain.")]


def check_madi(decision, evidence, rows, context) -> list[CheckTuple] | None:
    if context.get("dataset") != "madi":
        return None
    label = decision.compatibility_class
    source = evidence["source"]["attribute_metadata"]
    target = _property(context, decision.mapping.target_attribute)
    values = _values(rows, decision.mapping.source_attribute)
    target_text = str(target.get("description", "")).lower()
    source_text = str(source.get("description", "")).lower()
    if label == "Direct":
        if "identifier of the company" in target_text:
            if not values:
                return [("identifier", "review", "No source identifiers were available for checking.")]
            if (len(values) != len(rows) or len(set(values)) != len(values) or
                    any(len(v) > target.get("maxLength", 10**9) or
                        len(v) < target.get("minLength", 0) for v in values)):
                return [("identifier", "failed", "Source values are missing, duplicate, or outside target identifier limits.")]
            if ("identif" in source_text or "url" in source_text or "uri" in source_text or
                    all(urlsplit(v).scheme in ("http", "https") for v in values) or
                    all(re.fullmatch(r"[A-Za-z][A-Za-z_]*_\d+", v) for v in values)):
                return [("identifier", "passed", "All source values are unique, nonempty identifiers within target limits.")]
            return [("identifier", "review", "Values are unique, but identifier meaning is not established.")]
        if target.get("format") == "country-name":
            canonical = context.get("country_names")
            if not canonical or not values or not target.get("x-pydi-taxonomy-exhaustive"):
                return [("country_vocabulary", "review", "An exhaustive target country vocabulary or source values are unavailable.")]
            invalid = sorted(set(values) - canonical)
            if invalid:
                return [("country_vocabulary", "failed", f"{len(invalid)} distinct source values are not canonical target country names.")]
            return [("country_vocabulary", "review", "Names are canonical, but headquarters meaning still needs review.")]
        if "without legal-form suffixes" in target_text:
            if not values:
                return [("name_suffix", "review", "No source names were available.")]
            suffix = re.compile(r"(?:\s|\()(?:ltd|inc|corp|llc|se|gmbh|ag|sarl|sas)\.?\)?$", re.I)
            if any(suffix.search(value) for value in values):
                return [("name_suffix", "failed", "At least one source name retains a legal-form suffix forbidden by target.")]
            return [("name_suffix", "review", "No listed suffix found; name semantics still need review.")]
        if target.get("format") == "date":
            if not values:
                return [("founding_date", "review", "No source dates were available.")]
            if any(not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) for value in values):
                return [("founding_date", "failed", "Source has values outside the required full-date format.")]
            jan_first = sum(value.endswith("-01-01") for value in values)
            if "date or year" in source_text or jan_first / len(values) >= 0.9:
                return [("founding_date", "review", "Full-date strings may encode year-only values as January 1.")]
            return [("founding_date", "review", "Date format matches, but exact founding-day meaning needs review.")]
        if target.get("type") == "integer" and "us$" in target_text:
            unit = str(source.get("unitText") or source.get("unit") or "").lower()
            if any(scale in unit for scale in ("thousand", "million", "billion")):
                return [("monetary_scale", "failed", "Source uses a declared monetary scale; target requires raw dollars.")]
            return [("monetary_scale", "review", "Currency, scale, or reporting period is not fully established.")]
    if label == "Uncertain":
        if target.get("type") == "integer" and "us$" in target_text:
            unit = str(source.get("unitText") or source.get("unit") or "").lower()
            if unit in ("monetary amount", "currency", "money", ""):
                return _ambiguity_check(decision, ("unit",), "missing_currency",
                                        "Target requires US dollars; source currency is not specified.")
        if target.get("format") == "date" and values:
            jan_first = sum(value.endswith("-01-01") for value in values)
            if "date or year" in source_text or jan_first / len(values) >= 0.9:
                return _ambiguity_check(decision, ("temporal",), "date_precision",
                                        "Source evidence cannot distinguish exact dates from year-only dates encoded as January 1.")
        if "primary industry" in target_text and ("sector" in source_text or "segment" in source_text):
            return _ambiguity_check(decision, ("scope", "taxonomy"), "industry_scope",
                                    "Source sector/segment metadata does not establish the target primary industry.")
        if ("city where the company is headquartered" in target_text and values and
                "city" not in source_text and
                any("," in value or value.lower() == "null" for value in values)):
            return _ambiguity_check(decision, ("scope", "representation"), "city_extraction",
                                    "Source location values mix forms or contain null markers, and metadata do not guarantee a city field.")
    return None


def _ocsf_units(unit):
    unit = str(unit or "").lower()
    if unit in ("layer 3 bytes", "octets"):
        return "layer3_bytes"
    if unit == "packets":
        return "packets"
    return unit


def _ocsf_direct(case, values):
    source, target = case["source_schema"], case["target_schema"]
    context = case["controlled_context"]["description"].lower()
    unit_s, unit_t = _ocsf_units(source.get("unit")), _ocsf_units(target.get("unit"))
    if any(term in context for term in ("undocumented", "contradict", "discard", "unknown",
                                       "does not", "no exporter", "ambiguous", "removes the")):
        return [("ocsf_direct_context", "review", "Controlled context reports a loss or unresolved interpretation.")]
    source_description = source["description"].lower()
    if (unit_s == unit_t == "layer3_bytes" and _nonnegative_numbers(values) and
            ("byte" in source_description or "octet" in source_description) and
            ("octet" not in str(source.get("unit", "")).lower() or
             ("ip header" in source_description and "ip payload" in source_description)) and
            "byte" in target["description"].lower() and
            any(x in context for x in ("final", "delta"))):
        return [("ocsf_direct_bytes", "passed", "Same Layer-3 byte unit and complete nonnegative counts in the declared reporting context.")]
    if unit_s == unit_t == "packets" and _nonnegative_numbers(values) and (
            "packet" in source["description"].lower() and "packet" in target["description"].lower()) and (
            "final" in context or "completed" in context):
        return [("ocsf_direct_packets", "passed", "Same packet unit and complete nonnegative counts at the declared flow grain.")]
    if unit_s == "ip address" and target.get("datatype") in ("ip_t", "string_t") and "verbatim" in context:
        try:
            if values and all(ipaddress.ip_address(value) for value in values):
                return [("ocsf_direct_ip", "passed", "All source addresses parse and the controlled contract says they are retained verbatim.")]
        except ValueError:
            return [("ocsf_direct_ip", "failed", "A source value is not a valid IP address.")]
    if "same iana number" in context and values and all(v.isdecimal() for v in values):
        return [("ocsf_direct_protocol_number", "passed", "Source and target use the same IANA number; observed values are integers.")]
    if "lowercase iana protocol names" in context and values and all(v in ("tcp", "udp", "icmp") for v in values):
        return [("ocsf_direct_protocol_name", "passed", "Observed protocol names are already lowercase IANA names.")]
    if unit_s == "milliseconds" and unit_t == "epoch milliseconds utc" and (
            "first-packet timestamp" in context and "observation-period start" in context) and _nonnegative_numbers(values):
        return [("ocsf_direct_timestamp", "passed", "Same first-packet instant in epoch milliseconds, with numeric source values.")]
    return None


def _ocsf_repairable(decision, case, values):
    source, target = case["source_schema"], case["target_schema"]
    context = case["controlled_context"]["description"].lower()
    unit_s, unit_t = str(source.get("unit", "")).lower(), str(target.get("unit", "")).lower()
    steps = {step.type for step in decision.repair.steps}
    if ("undocumented" in context or "no crosswalk" in context) and (
            "taxonomy_normalization" in steps or "representation_normalization" in steps):
        return [("ocsf_unknown_code", "failed", "An undocumented source code has no evidenced mapping to the target outcome.")]
    if "unit_conversion" in steps and (unit_s, unit_t) in (("seconds", "milliseconds"),
                                                           ("epoch seconds", "epoch milliseconds utc")):
        if not _nonnegative_numbers(values):
            return [("ocsf_scale", "review", "Source values cannot all be checked as nonnegative numbers.")]
        scaled = [Decimal(value) * 1000 for value in values]
        if target.get("datatype") in ("long_t", "integer_t", "timestamp_t") and any(v != v.to_integral_value() for v in scaled):
            return [("ocsf_scale", "failed", "Converted values violate the integer target datatype.")]
        if "same interval" in context or "first packet" in context:
            return [("ocsf_scale", "passed", "Exact factor 1000 converts every observed value for the same documented interval/instant.")]
        return [("ocsf_scale", "review", "Scale converts, but temporal or measurement meaning needs review.")]
    if "representation_normalization" in steps and unit_s == "iso 8601 timestamp" and unit_t == "epoch milliseconds utc":
        try:
            parsed = [datetime.fromisoformat(value.replace("Z", "+00:00")) for value in values]
        except ValueError:
            return [("ocsf_timestamp_parse", "failed", "A source timestamp cannot be parsed as ISO 8601.")]
        if parsed and all(value.tzinfo is not None for value in parsed) and "explicit utc offset" in context:
            return [("ocsf_timestamp_parse", "passed", "Every timestamp has an explicit offset and converts to a UTC instant.")]
        return [("ocsf_timestamp_parse", "review", "Timezone or source timestamp coverage is unclear.")]
    if ("representation_normalization" in steps and
            ("lowercase iana protocol names" in context or
             ("lowercase" in target["description"].lower() and
              "iana" in target["description"].lower()))):
        if values and all(value.upper() in ("TCP", "UDP", "ICMP") for value in values):
            return [("ocsf_protocol_case", "passed", "All observed labels normalize to documented lowercase IANA names.")]
    if "aggregation" in steps and ("both directions" in target["description"].lower() or
                                   "both directions" in context):
        fields = case["controlled_context"]["available_fields"]
        supporting = case["source_metadata"]["available_supporting_fields"]
        primary = case["source_attribute"]
        numeric_partners = [field for field in fields if field != primary and field in supporting and
                            _ocsf_units(supporting[field].get("unit")) == _ocsf_units(source.get("unit"))]
        records = case["representative_records"]
        if (len(numeric_partners) == 1 and records and
                _nonnegative_numbers(_values(records, primary)) and
                _nonnegative_numbers(_values(records, numeric_partners[0])) and
                len(_values(records, primary)) == len(records) == len(_values(records, numeric_partners[0]))):
            return [("ocsf_bidirectional_sum", "passed", "Both same-unit directional counters exist for every record and can be summed.")]
        return [("ocsf_bidirectional_sum", "review", "A complete complementary counter was not established.")]
    return None


def _ocsf_incompatible(decision, case):
    context = case["controlled_context"]["description"].lower()
    fields = " ".join(case["controlled_context"]["available_fields"]).lower()
    modifications = " ".join(case["controlled_context"].get("modifications_from_base_schema", [])).lower()
    # A missing timezone is ambiguous unless the original timezone is known to
    # have been destroyed. Do not turn an unspecified exporter policy into loss.
    if "timezone" in context or "time zone" in context:
        return [("ocsf_timezone", "review", "Missing timezone policy does not establish irreversible loss.")]
    loss = any(word in context for word in ("discarded", "dropped", "removed", "dropping",
                                            "not retained", "host bits are removed"))
    objects = {"sub-minute": ("round", "precise"), "time of day": ("date-only", "timestamp"),
               "host bits": ("host bits",), "prior deltas": ("prior",),
               "destination address": ("destination",), "point identity": ("point",),
               "start/end timestamps": ("start", "end"), "tcp flags": ("flags",),
               "reason": ("reason",)}
    if loss and any(item in context for item in objects) and any(
            word in modifications for word in ("remove", "drop", "discard", "round",
                                              "collapse", "anonymize", "without retaining")):
        if not any(item in context and any(term in modifications for term in terms)
                   for item, terms in objects.items()):
            return [("ocsf_information_loss", "review", "Controlled modification does not identify the claimed lost component.")]
        if any(item in fields for item in ("original", "prior_delta", "timezone", "tcp_flags")):
            return [("ocsf_information_loss", "review", "A field may retain the supposedly lost information.")]
        if "host bits" in context:
            relevant = {"representation"}
        elif any(item in context for item in ("sub-minute", "time of day", "start/end timestamps")):
            relevant = {"temporal", "unit"}
        elif any(item in context for item in ("tcp flags", "reason")):
            relevant = {"taxonomy"}
        else:
            relevant = {"scope", "aggregation", "temporal"}
        if not relevant.intersection(decision.mismatch_types):
            return [("ocsf_information_loss", "review", "Information loss is explicit, but the decision names a different mismatch dimension.")]
        return [("ocsf_information_loss", "passed", "Controlled export explicitly discards a required component and no retained field is named as its source.")]
    if ("only the /24 network prefix" in context and "host bits" in context and
            "discard host bits" in modifications and "representation" in decision.mismatch_types):
        return [("ocsf_information_loss", "passed", "The controlled export retains only the network prefix, losing host bits.")]
    return None


def _ocsf_uncertain(decision, case):
    context = case["controlled_context"]["description"].lower()
    marker_dimensions = (("contradictory", ("unit",)),
                         ("no network-boundary definition", ("scope",)),
                         ("do not say whether", ("aggregation", "representation")),
                         ("no event-time convention", ("temporal",)),
                         ("does not establish whether", ("taxonomy",)),
                         ("undocumented", ("taxonomy", "representation")),
                         ("does not specify", ("temporal", "representation")),
                         ("unknown", ("temporal", "taxonomy", "representation")))
    for marker, dimensions in marker_dimensions:
        if marker in context:
            return _ambiguity_check(decision, dimensions, "ocsf_explicit_ambiguity",
                                    "Controlled source context explicitly leaves the assessed interpretation unresolved.")
    return None


def check_ocsf(decision, evidence, rows, context) -> list[CheckTuple] | None:
    case = context.get("case")
    if context.get("dataset") != "ocsf" or not case:
        return None
    values = _values(rows, decision.mapping.source_attribute)
    label = decision.compatibility_class
    if label == "Direct":
        return _ocsf_direct(case, values)
    if label == "Repairable":
        return _ocsf_repairable(decision, case, values)
    if label == "Incompatible":
        return _ocsf_incompatible(decision, case)
    return _ocsf_uncertain(decision, case)
