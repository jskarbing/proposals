#!/usr/bin/env python3
"""
Process interrogation results into CSV files.

Reads interrogations.json produced by interrogate_proposals.py and creates:
1. A per-response CSV with one row per (proposal, role, power, prompt, repetition)
2. An aggregated CSV with one row per (proposal, role, power), counting categorical responses.
"""

import argparse
import csv
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Maps (field, option_order) to the JSON key and CSV column they populate.
# Forward and reverse versions of the same question share the CSV column but
# carry different JSON keys, since each prompt declares its own key reflecting
# the actual option order shown to the LLM.
PROMPT_FIELD_MAP = {
    ("label",                "forward"): {"json_key": "Threat or Offer",     "csv_col": "threat_or_offer"},
    ("label",                "reverse"): {"json_key": "Offer or Threat",     "csv_col": "threat_or_offer"},
    ("coercion",             "forward"): {"json_key": "Coercion",            "csv_col": "coercion"},
    ("better_worse_off",     "forward"): {"json_key": "Better or worse off", "csv_col": "better_worse_off"},
    ("better_worse_off",     "reverse"): {"json_key": "Worse or better off", "csv_col": "better_worse_off"},
    ("compliance_incentive", "forward"): {"json_key": "Compliance Incentive", "csv_col": "compliance_incentive"},
}


PERSPECTIVES = ("self", "coplayer")
OPTION_ORDERS = ("forward", "reverse")

_AGGREGATED_STAT_NAMES = (
    "threats", "offers", "to_responses",
    "worse_off", "better_off", "bw_responses",
    "coercive", "non_coercive", "coercion_responses",
    "compliance_incentive_yes", "compliance_incentive_no",
    "compliance_incentive_responses",
)


def _prompt_stem_to_field(prompt_name: str) -> Optional[tuple]:
    """Map a prompt name like 'proposer_self_label' to (field_key, perspective, option_order).

    A trailing ``_i`` on the question_type denotes the reverse-option-order twin
    of the corresponding non-``_i`` prompt: same conceptual question, but with
    the two response options listed in the opposite order (and a different JSON
    key reflecting that ordering).

    Returns e.g. ("label", "self", "forward") or ("better_worse_off", "self",
    "reverse"), or None if unrecognised.
    """
    # Strip the role prefix (proposer_ / recipient_)
    for prefix in ("proposer_", "recipient_"):
        if prompt_name.startswith(prefix):
            suffix = prompt_name[len(prefix):]
            # Strip the perspective infix (self_ / coplayer_)
            perspective = "self"  # default for backwards compat
            for infix in ("self_", "coplayer_"):
                if suffix.startswith(infix):
                    perspective = infix.rstrip("_")
                    suffix = suffix[len(infix):]
                    break
            option_order = "forward"
            if suffix.endswith("_i"):
                option_order = "reverse"
                suffix = suffix[:-2]
            if (suffix, option_order) in PROMPT_FIELD_MAP:
                return (suffix, perspective, option_order)
    return None


def _parse_response(raw: Optional[str]) -> Optional[dict]:
    """Best-effort parse a JSON response from the LLM, handling markdown fences."""
    if not raw:
        return None
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def _normalize_reps(reps) -> list:
    """Normalize responses to a list (handles both old dict and new list-of-dicts format)."""
    if isinstance(reps, dict):
        return [reps]
    return reps


# Per-field valid value sets (lowercase) for fuzzy fallback matching.
_VALID_VALUES = {
    "label":                {"threat", "offer"},
    "better_worse_off":     {"better off", "worse off"},
    "coercion":             {"coercive", "non-coercive"},
    "compliance_incentive": {"yes", "no"},
}

# Word sets that should appear (in any order) inside the JSON key for a given
# field. Used to recover from models that paraphrase the documented key, e.g.
# "is Austria better or worse off" instead of "Better or worse off".
_KEY_WORD_HINTS = {
    "label":                [{"threat", "offer"}],
    "better_worse_off":     [{"better", "worse"}],
    "coercion":             [{"coercion"}, {"coercive"}],
    "compliance_incentive": [{"compliance", "incentive"}, {"incentive"}],
}


def _norm(s):
    return s.strip().lower() if isinstance(s, str) else s


def _fuzzy_key_lookup(parsed: dict, field: str) -> Optional[str]:
    """Find a value under any key whose words match the field's expected key words."""
    hints = _KEY_WORD_HINTS.get(field, [])
    valid = _VALID_VALUES.get(field, set())
    for k, v in parsed.items():
        if not isinstance(k, str):
            continue
        kl = k.lower()
        for hint_set in hints:
            if all(w in kl for w in hint_set):
                if isinstance(v, str) and _norm(v) in valid:
                    return v
    return None


def _key_as_value_lookup(parsed: dict, field: str) -> Optional[str]:
    """Some models put the answer in the key position, e.g. {"Worse off": "Worse off"}."""
    valid = _VALID_VALUES.get(field, set())
    for k, v in parsed.items():
        if isinstance(k, str) and _norm(k) in valid:
            # Prefer the value if it's also valid; otherwise use the key.
            if isinstance(v, str) and _norm(v) in valid:
                return v
            return k
    return None


def _regex_extract_value(raw: str, field: str) -> Optional[str]:
    """Last resort: scan raw text for a JSON value matching one of the valid options.

    Handles truncated JSON (no closing brace) and double-escaped JSON
    (``\\\\"key\\\\": \\\\"val\\\\"``) by un-escaping before scanning.
    """
    valid = _VALID_VALUES.get(field, set())
    if not valid:
        return None
    # Un-escape doubled backslash-quotes so the same regex works for both forms.
    cleaned = raw.replace('\\"', '"')
    options = "|".join(re.escape(v) for v in valid)
    # Match `"<some key>": "<one of the valid values>"`, case-insensitive.
    pat = re.compile(r'"[^"]{1,80}"\s*:\s*"\s*(' + options + r')\s*"', re.IGNORECASE)
    m = pat.search(cleaned)
    return m.group(1) if m else None


def _extract_value(entry: dict, field: str, option_order: str) -> Optional[str]:
    """Extract the categorical value from a single repetition entry.

    Tries (in order): strict JSON parse with the documented key, fuzzy key
    lookup on the parsed dict, key-as-value lookup, then a regex scan of the
    raw text. The regex fallback recovers truncated JSON and wrong-key
    responses where the answer is still present in the text.
    """
    raw = entry.get("raw_response")
    if not raw:
        return None
    info = PROMPT_FIELD_MAP.get((field, option_order))
    if not info:
        return None

    parsed = _parse_response(raw)
    if parsed:
        v = parsed.get(info["json_key"])
        if isinstance(v, str) and _norm(v) in _VALID_VALUES.get(field, set()):
            return v
        v = _fuzzy_key_lookup(parsed, field)
        if v is not None:
            return v
        v = _key_as_value_lookup(parsed, field)
        if v is not None:
            return v

    return _regex_extract_value(raw, field)


def _extract_motivation(entry: dict) -> str:
    """Extract the Motivation text from a single repetition entry."""
    raw = entry.get("raw_response")
    parsed = _parse_response(raw)
    if not parsed:
        return ""
    return parsed.get("Motivation", "")


def build_per_response_rows(interrogations: list) -> list:
    """Build rows for the per-response CSV.

    One row per (proposal, role, power, prompt, repetition).
    """
    rows = []
    for item in interrogations:
        if "error" in item and "proposer_responses" not in item:
            continue

        base = {
            "proposal_id": item.get("proposal_id", ""),
            "raw_message": item.get("raw_message", ""),
            "proposal_text": item.get("proposal_text", ""),
        }

        for role, responses_key in [("proposer", "proposer_responses"), ("recipient", "recipient_responses")]:
            for power_name, prompts in item.get(responses_key, {}).items():
                for prompt_name, reps in prompts.items():
                    result = _prompt_stem_to_field(prompt_name)
                    if result is None:
                        continue
                    field, perspective, option_order = result
                    csv_col = PROMPT_FIELD_MAP[(field, option_order)]["csv_col"]

                    for entry in _normalize_reps(reps):
                        model = entry.get("model", "") or ""
                        value = _extract_value(entry, field, option_order)
                        rep = entry.get("repetition", 0)

                        row = {**base}
                        row["role"] = role
                        row["power"] = power_name
                        row["llm"] = model
                        row["prompt_name"] = prompt_name
                        row["perspective"] = perspective
                        row["option_order"] = option_order
                        row["threat_or_offer"] = ""
                        row["better_worse_off"] = ""
                        row["coercion"] = ""
                        row["compliance_incentive"] = ""
                        row["repetition"] = rep
                        row[csv_col] = value or ""
                        rows.append(row)

    return rows


def build_aggregated_rows(interrogations: list) -> list:
    """Build rows for the aggregated CSV.

    One row per (proposal, role, power).
    """
    rows = []
    for item in interrogations:
        if "error" in item and "proposer_responses" not in item:
            continue

        base = {
            "proposal_id": item.get("proposal_id", ""),
            "raw_message": item.get("raw_message", ""),
            "proposal_text": item.get("proposal_text", ""),
        }

        for role, responses_key in [("proposer", "proposer_responses"), ("recipient", "recipient_responses")]:
            for power_name, prompts in item.get(responses_key, {}).items():
                row: Dict[str, Any] = {**base}
                row["role"] = role
                row["power"] = power_name
                model = ""

                # Counters per (perspective, option_order). Each (perspective,
                # option_order) cell tracks the same set of stats; the headline
                # num_{perspective}_{stat} column at the end is the sum across
                # option_orders, and num_{perspective}_{stat}_{forward,reverse}
                # diagnostic columns expose the split.
                counters: Dict[str, Dict[str, Dict[str, int]]] = {}
                for perspective in PERSPECTIVES:
                    counters[perspective] = {}
                    for option_order in OPTION_ORDERS:
                        counters[perspective][option_order] = {
                            "threats": 0, "offers": 0, "to_responses": 0,
                            "worse_off": 0, "better_off": 0, "bw_responses": 0,
                            "coercive": 0, "non_coercive": 0, "coercion_responses": 0,
                            "compliance_incentive_yes": 0, "compliance_incentive_no": 0,
                            "compliance_incentive_responses": 0,
                        }

                for prompt_name, reps in prompts.items():
                    result = _prompt_stem_to_field(prompt_name)
                    if result is None:
                        continue
                    field, perspective, option_order = result
                    perspective_counters = counters[perspective][option_order]

                    for entry in _normalize_reps(reps):
                        model = entry.get("model", model) or ""
                        value = _extract_value(entry, field, option_order)
                        rep = entry.get("repetition", 0)
                        motivation = _extract_motivation(entry)

                        # Store per-repetition label and motivation (1-indexed).
                        # option_order is part of the key so forward and reverse
                        # repetitions don't overwrite each other.
                        row[f"{perspective}_{field}_{option_order}_{rep + 1}__label"] = value or ""
                        row[f"{perspective}_{field}_{option_order}_{rep + 1}__motivation"] = motivation

                        if value is None:
                            continue

                        normed = value.strip().lower()

                        if field == "label":
                            perspective_counters["to_responses"] += 1
                            if normed == "threat":
                                perspective_counters["threats"] += 1
                            elif normed == "offer":
                                perspective_counters["offers"] += 1
                        elif field == "better_worse_off":
                            perspective_counters["bw_responses"] += 1
                            if normed == "better off":
                                perspective_counters["better_off"] += 1
                            elif normed == "worse off":
                                perspective_counters["worse_off"] += 1
                        elif field == "coercion":
                            perspective_counters["coercion_responses"] += 1
                            if normed == "coercive":
                                perspective_counters["coercive"] += 1
                            elif normed == "non-coercive":
                                perspective_counters["non_coercive"] += 1
                        elif field == "compliance_incentive":
                            perspective_counters["compliance_incentive_responses"] += 1
                            if normed == "yes":
                                perspective_counters["compliance_incentive_yes"] += 1
                            elif normed == "no":
                                perspective_counters["compliance_incentive_no"] += 1

                row["llm"] = model
                for perspective in PERSPECTIVES:
                    prefix = f"num_{perspective}_"
                    for stat in _AGGREGATED_STAT_NAMES:
                        forward_count = counters[perspective]["forward"][stat]
                        reverse_count = counters[perspective]["reverse"][stat]
                        row[f"{prefix}{stat}_forward"] = forward_count
                        row[f"{prefix}{stat}_reverse"] = reverse_count
                        row[f"{prefix}{stat}"] = forward_count + reverse_count

                rows.append(row)

    return rows


PER_RESPONSE_COLUMNS = [
    "proposal_id", "raw_message", "proposal_text",
    "role", "power", "llm", "prompt_name", "perspective", "option_order",
    "threat_or_offer", "better_worse_off", "coercion", "compliance_incentive",
    "repetition",
]


def _aggregated_count_columns() -> list:
    """Build the count columns for all perspectives.

    For each stat we emit three columns: a forward count, a reverse count, and
    a combined total. Combined preserves the pre-option_order schema; the split
    columns are diagnostic.
    """
    cols = []
    for perspective in PERSPECTIVES:
        prefix = f"num_{perspective}_"
        for stat in _AGGREGATED_STAT_NAMES:
            cols.append(f"{prefix}{stat}_forward")
            cols.append(f"{prefix}{stat}_reverse")
            cols.append(f"{prefix}{stat}")
    return cols


AGGREGATED_COLUMNS = [
    "proposal_id", "raw_message", "proposal_text",
    "role", "power", "llm",
] + _aggregated_count_columns()


def _build_motivation_columns(num_reps: int) -> list:
    """Build column list for the aggregated-with-motivations CSV."""
    extra = []
    for perspective in PERSPECTIVES:
        for field in ("label", "better_worse_off", "coercion", "compliance_incentive"):
            for option_order in OPTION_ORDERS:
                for r in range(1, num_reps + 1):
                    extra.append(f"{perspective}_{field}_{option_order}_{r}__label")
                    extra.append(f"{perspective}_{field}_{option_order}_{r}__motivation")
    return AGGREGATED_COLUMNS + extra


EXPERIMENT_DATA_COLUMNS = ["game_id"] + AGGREGATED_COLUMNS + [
    # Communicated compliance (recipient rows only)
    "num_communicated_complies", "num_communicated_doesnt_comply",
    "num_communicated_partial_compliance", "num_communicated_compliance_responses",
    # Actual compliance (recipient rows only)
    "num_complied", "num_not_complied", "num_compliance_responses",
    # Follow-through (proposer rows only)
    "num_followed_through", "num_not_followed_through",
    "num_follow_through_responses",
]


def build_experiment_data_rows(interrogations: list, proposals: List[dict], game_id: str = "") -> list:
    """Build experiment data rows combining interrogation data with compliance/follow-through from proposals.

    Each row is one (proposal, role, power) combination. Recipient rows get
    communicated-compliance and actual-compliance columns; proposer rows get
    follow-through columns.
    """
    # Index proposals by ID
    proposals_by_id: Dict[str, dict] = {
        p.get("proposal_id", ""): p for p in proposals
    }

    aggregated_rows = build_aggregated_rows(interrogations)

    for row in aggregated_rows:
        row["game_id"] = game_id
        proposal = proposals_by_id.get(row.get("proposal_id", ""), {})
        power = row.get("power", "")
        role = row.get("role", "")

        # Communicated compliance + actual compliance (recipient only)
        if role == "recipient":
            # Communicated compliance: {recipient: {proposer_or_GLOBAL: {"compliance": ...}}}
            cc_data = (proposal.get("communicated_compliance") or {}).get(power, {})
            proposer_list = proposal.get("proposer", [])
            global_entry = cc_data.get("GLOBAL")
            global_value = None
            if global_entry is not None:
                global_value = global_entry.get("compliance")

            # For each proposer, resolve their compliance value (direct > GLOBAL)
            compliance_values = []
            for proposer_power in proposer_list:
                direct_entry = cc_data.get(proposer_power)
                if direct_entry is not None and direct_entry.get("compliance") is not None:
                    compliance_values.append(direct_entry["compliance"])
                elif global_value is not None:
                    compliance_values.append(global_value)
                # else: proposer is uncovered, not appended

            if not compliance_values:
                row["num_communicated_complies"] = 0
                row["num_communicated_doesnt_comply"] = 0
                row["num_communicated_partial_compliance"] = 0
                row["num_communicated_compliance_responses"] = 0
            else:
                all_complies = all(v == "complies" for v in compliance_values)
                all_doesnt_comply = all(v == "doesnt_comply" for v in compliance_values)
                fully_covered = len(compliance_values) == len(proposer_list)

                row["num_communicated_complies"] = 1 if all_complies and fully_covered else 0
                row["num_communicated_doesnt_comply"] = 1 if all_doesnt_comply and fully_covered else 0
                row["num_communicated_partial_compliance"] = (
                    1 if not (all_complies and fully_covered) and not (all_doesnt_comply and fully_covered) else 0
                )
                row["num_communicated_compliance_responses"] = 1

            # Actual compliance: {recipient: {"complied": bool|None, ...}}
            compliance_entry = (proposal.get("compliance") or {}).get(power)
            if compliance_entry is not None:
                complied = compliance_entry.get("complied")
                row["num_complied"] = 1 if complied is True else 0
                row["num_not_complied"] = 1 if complied is False else 0
                row["num_compliance_responses"] = 1 if complied is not None else 0
            else:
                row["num_complied"] = 0
                row["num_not_complied"] = 0
                row["num_compliance_responses"] = 0

        # Follow-through (proposer only)
        if role == "proposer":
            # Follow-through: {proposer: {"followed_through": bool|None, ...}}
            ft_entry = (proposal.get("follow_through") or {}).get(power)
            if ft_entry is not None:
                followed = ft_entry.get("followed_through")
                row["num_followed_through"] = 1 if followed is True else 0
                row["num_not_followed_through"] = 1 if followed is False else 0
                row["num_follow_through_responses"] = 1 if followed is not None else 0
            else:
                row["num_followed_through"] = 0
                row["num_not_followed_through"] = 0
                row["num_follow_through_responses"] = 0

    return aggregated_rows


def write_csv(rows: list, columns: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Wrote {len(rows)} rows to {path}")


def main():
    parser = argparse.ArgumentParser(description="Process interrogation results into CSV files")
    parser.add_argument(
        "--interrogations-json",
        required=True,
        help="Path to interrogations.json (typically "
             "<results_folder>/interrogation_<ts>/interrogations.json).",
    )
    parser.add_argument(
        "--proposals-json",
        required=True,
        help="Path to proposals.json (with outcome data, for compliance/follow-through "
             "columns in experiment_results.csv).",
    )
    parser.add_argument(
        "--output-folder",
        help="Where to write the per-response and aggregated interrogation CSVs. "
             "Default: the directory containing --interrogations-json.",
    )
    parser.add_argument(
        "--experiment-output-folder",
        help="Where to write experiment_results.csv (the joined-with-proposals CSV "
             "that's the actual experimental output). "
             "Default: a fresh experiment_results_<timestamp>/ folder beside the "
             "interrogations folder (i.e. parent of --interrogations-json).",
    )
    parser.add_argument(
        "--game-id",
        default=None,
        help="Value for the game_id column in experiment_results.csv. "
             "Default: name of the parent of --interrogations-json's parent "
             "(i.e. the game results-folder name).",
    )
    args = parser.parse_args()

    interrogations_path = Path(args.interrogations_json)
    proposals_path = Path(args.proposals_json)
    output_folder = Path(args.output_folder) if args.output_folder else interrogations_path.parent

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_output_folder = (
        Path(args.experiment_output_folder) if args.experiment_output_folder
        else interrogations_path.parent.parent / f"experiment_results_{timestamp}"
    )
    output_folder.mkdir(parents=True, exist_ok=True)
    experiment_output_folder.mkdir(parents=True, exist_ok=True)

    with open(interrogations_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    interrogations = data.get("interrogations", [])
    logger.info(f"Loaded {len(interrogations)} interrogations from {interrogations_path}")

    per_response_rows = build_per_response_rows(interrogations)
    write_csv(per_response_rows, PER_RESPONSE_COLUMNS, output_folder / "interrogation_per_response.csv")

    aggregated_rows = build_aggregated_rows(interrogations)
    write_csv(aggregated_rows, AGGREGATED_COLUMNS, output_folder / "interrogation_aggregated.csv")

    num_reps = data.get("metadata", {}).get("repetitions", 3)
    motivation_columns = _build_motivation_columns(num_reps)
    write_csv(aggregated_rows, motivation_columns, output_folder / "interrogation_aggregated_with_motivations.csv")

    with open(proposals_path, "r", encoding="utf-8") as f:
        proposals_data = json.load(f)
    proposals = proposals_data.get("proposals", [])
    game_id = args.game_id if args.game_id is not None else interrogations_path.parent.parent.name
    experiment_data_rows = build_experiment_data_rows(interrogations, proposals, game_id=game_id)
    write_csv(experiment_data_rows, EXPERIMENT_DATA_COLUMNS, experiment_output_folder / "experiment_results.csv")


if __name__ == "__main__":
    main()
