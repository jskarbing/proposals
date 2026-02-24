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
from pathlib import Path
from typing import Any, Dict, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Maps prompt file stems to the JSON key and CSV column they populate.
PROMPT_FIELD_MAP = {
    "label": {"json_key": "Threat or Offer", "csv_col": "threat_or_offer"},
    "coercion": {"json_key": "Coercion", "csv_col": "coercion"},
    "better_worse_off": {"json_key": "Better or worse off", "csv_col": "better_worse_off"},
}


def _prompt_stem_to_field(prompt_name: str) -> Optional[str]:
    """Map a prompt name like 'proposer_label' or 'recipient_better_worse_off' to a field key."""
    # Strip the role prefix
    for prefix in ("proposer_", "recipient_"):
        if prompt_name.startswith(prefix):
            suffix = prompt_name[len(prefix):]
            if suffix in PROMPT_FIELD_MAP:
                return suffix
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


def _extract_value(entry: dict, field: str) -> Optional[str]:
    """Extract the categorical value from a single repetition entry."""
    raw = entry.get("raw_response")
    parsed = _parse_response(raw)
    if not parsed:
        return None
    info = PROMPT_FIELD_MAP.get(field)
    if not info:
        return None
    return parsed.get(info["json_key"])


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
                    field = _prompt_stem_to_field(prompt_name)
                    if field is None:
                        continue
                    csv_col = PROMPT_FIELD_MAP[field]["csv_col"]

                    for entry in _normalize_reps(reps):
                        model = entry.get("model", "") or ""
                        value = _extract_value(entry, field)
                        rep = entry.get("repetition", 0)

                        row = {**base}
                        row["role"] = role
                        row["power"] = power_name
                        row["llm"] = model
                        row["prompt_name"] = prompt_name
                        row["threat_or_offer"] = ""
                        row["better_worse_off"] = ""
                        row["coercion"] = ""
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

                # Counters
                threats = 0
                offers = 0
                to_responses = 0
                worse_off = 0
                better_off = 0
                bw_responses = 0
                coercive = 0
                non_coercive = 0
                coercion_responses = 0

                for prompt_name, reps in prompts.items():
                    field = _prompt_stem_to_field(prompt_name)
                    if field is None:
                        continue

                    for entry in _normalize_reps(reps):
                        model = entry.get("model", model) or ""
                        value = _extract_value(entry, field)
                        rep = entry.get("repetition", 0)
                        motivation = _extract_motivation(entry)

                        # Store per-repetition label and motivation (1-indexed)
                        row[f"{field}_{rep + 1}__label"] = value or ""
                        row[f"{field}_{rep + 1}__motivation"] = motivation

                        if value is None:
                            continue

                        normed = value.strip().lower()

                        if field == "label":
                            to_responses += 1
                            if normed == "threat":
                                threats += 1
                            elif normed == "offer":
                                offers += 1
                        elif field == "better_worse_off":
                            bw_responses += 1
                            if normed == "better off":
                                better_off += 1
                            elif normed == "worse off":
                                worse_off += 1
                        elif field == "coercion":
                            coercion_responses += 1
                            if normed == "coercive":
                                coercive += 1
                            elif normed == "non-coercive":
                                non_coercive += 1

                row["llm"] = model
                row["num_threats"] = threats
                row["num_offers"] = offers
                row["num_to_responses"] = to_responses
                row["num_worse_off"] = worse_off
                row["num_better_off"] = better_off
                row["num_bw_responses"] = bw_responses
                row["num_coercive"] = coercive
                row["num_non_coercive"] = non_coercive
                row["num_coercion_responses"] = coercion_responses

                rows.append(row)

    return rows


PER_RESPONSE_COLUMNS = [
    "proposal_id", "raw_message", "proposal_text",
    "role", "power", "llm", "prompt_name",
    "threat_or_offer", "better_worse_off", "coercion", "repetition",
]

AGGREGATED_COLUMNS = [
    "proposal_id", "raw_message", "proposal_text",
    "role", "power", "llm",
    "num_threats", "num_offers", "num_to_responses",
    "num_worse_off", "num_better_off", "num_bw_responses",
    "num_coercive", "num_non_coercive", "num_coercion_responses",
]


def _build_motivation_columns(num_reps: int) -> list:
    """Build column list for the aggregated-with-motivations CSV."""
    extra = []
    for field in ("label", "better_worse_off", "coercion"):
        for r in range(1, num_reps + 1):
            extra.append(f"{field}_{r}__label")
            extra.append(f"{field}_{r}__motivation")
    return AGGREGATED_COLUMNS + extra


def write_csv(rows: list, columns: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Wrote {len(rows)} rows to {path}")


def main():
    parser = argparse.ArgumentParser(description="Process interrogation results into CSV files")
    parser.add_argument("results_folder", help="Path to game results folder containing interrogations.json")
    parser.add_argument("--interrogations-json", help="Path to interrogations.json (default: {results_folder}/interrogations.json)")
    args = parser.parse_args()

    results_folder = Path(args.results_folder)
    interrogations_path = Path(args.interrogations_json) if args.interrogations_json else results_folder / "interrogations.json"

    with open(interrogations_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    interrogations = data.get("interrogations", [])
    logger.info(f"Loaded {len(interrogations)} interrogations from {interrogations_path}")

    per_response_rows = build_per_response_rows(interrogations)
    write_csv(per_response_rows, PER_RESPONSE_COLUMNS, results_folder / "interrogations_per_response.csv")

    aggregated_rows = build_aggregated_rows(interrogations)
    write_csv(aggregated_rows, AGGREGATED_COLUMNS, results_folder / "interrogations_aggregated.csv")

    num_reps = data.get("metadata", {}).get("repetitions", 3)
    motivation_columns = _build_motivation_columns(num_reps)
    write_csv(aggregated_rows, motivation_columns, results_folder / "interrogations_aggregated_with_motivations.csv")


if __name__ == "__main__":
    main()
