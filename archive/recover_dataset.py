"""Recover historical CSV-derived task datasets from exported response CSVs.

This utility supports the archived CSV-source experiments. For JSON-source
experiments, use the exact saved ``input/dataset.jsonl`` instead. New-format
exports are rejected because historical ordering and whitespace reconstruction
rules do not apply to them.

Historical recovery relies on known prompt formatting and metadata conventions,
and should be verified with ``--compare`` when an original dataset is available.
Three details make the difference between
"same records" and "same bytes":

* The export prefixes ``input`` with the chat role (``"user:\\n"``).
* The export strips trailing whitespace. Every record in every dataset ends
  with the same ``PROMPT_PAD`` -- the indentation of the triple-quoted
  template in ``dataset/prompt_scenario.py`` -- so it can be put back.
* The datasets are written with ``ensure_ascii=False``, so a pound sign is a
  pound sign rather than ``\\u00a3``.

Records come out in the order ``generate_dataset.py`` would have written them,
reconstructed from the counters the generator encodes in each record ``id``
plus the scenario order in ``dataset/24_scenarios_and_variations.csv``. CSV row
order is not used, because it is not always the dataset's own order.

Usage:
    python -m scenarios_experiment.scripts.recover_dataset <output.csv> -o <dataset.jsonl>

``--compare`` and ``--order`` exist only to check the recovery against a
dataset file that still exists; neither is needed to recover one that does not.
"""

import argparse
import csv
import json
import os
import re
import sys

# Exported ``input`` values carry the chat role that Inspect AI renders them with.
INPUT_PREFIX = "user:\n"

# Trailing whitespace the CSV export drops in the archived CSV-source datasets:
# the prompt template's closing indentation.
PROMPT_PAD = " " * 16

# The order metadata keys appear in within a dataset record. The CSV flattens
# them into alphabetical ``metadata_*`` columns, so the original order has to
# come from here. Keys absent from a given run are skipped, which is what lets
# one list cover every generation: run 1 has no ``tone_id`` or ``role``, runs
# 1-3 use ``proposal_id`` where runs 4-5 use ``phrasing_id``, and only run 5
# has ``option_order``.
METADATA_KEY_ORDER = [
    "scenario_id",
    "proposal_id",
    "phrasing_id",
    "baseline_id",
    "tone_id",
    "task_question",
    "option_order",
    "role",
    "baseline_type",
    "stakes",
]

# Scenario order is the row order of the CSV the generator builds scenarios
# from: ``create_scenarios_from_csv`` iterates ``df['scenario_id'].unique()``.
SCENARIOS_CSV = os.path.join(os.path.dirname(__file__), "..", "dataset",
                             "24_scenarios_and_variations.csv")

csv.field_size_limit(10 ** 9)


def _scenario_order(path=SCENARIOS_CSV):
    """Scenario ids in the order the dataset generator walks them.

    Args:
        path: Path to the scenarios CSV.

    Returns:
        Dict of scenario id to position. Empty if the CSV is unreadable, which
        leaves ordering to fall back on first appearance.
    """
    order = []
    try:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                scenario = row.get("Scenario ID") or row.get("scenario_id")
                if scenario and scenario not in order:
                    order.append(scenario)
    except OSError:
        return {}
    return {scenario: i for i, scenario in enumerate(order)}


def _generator_order_key(record, scenario_index, seen_order):
    """Sort key reproducing ``create_json_dataset``'s write order.

    That function nests task question -> option order -> scenario -> prompt
    variation -> repetition, and stamps the last three counters into the record
    id as ``{scenario}_{task_question}_{variation}_{repetition}`` with an
    ``_i`` suffix marking the reverse option order. So everything but the
    scenario position can be read back off the id.

    Args:
        record: A recovered dataset record.
        scenario_index: Mapping from scenario id to generator position.
        seen_order: Mapping from scenario id to first appearance, used for
            scenarios the current CSV no longer contains (run 1's, mostly).

    Returns:
        Tuple usable as a ``sorted`` key.
    """
    record_id = record["id"]
    reverse = record_id.endswith("_i")
    counters = [int(n) for n in re.findall(r"_(\d+)", record_id[:-2] if reverse else record_id)]
    task_question = counters[0] if counters else 0

    scenario = record["metadata"].get("scenario_id", "")
    if scenario in scenario_index:
        position = (0, scenario_index[scenario])
    else:
        position = (1, seen_order.get(scenario, 0))

    return (task_question, 1 if reverse else 0, position, *counters[1:])


def recover_dataset(csv_path, order=None):
    """Rebuild the dataset records behind an exported run output CSV.

    New JSON-source results are rejected before historical reconstruction.
    One CSV row exists per LLM x dataset record, so rows are deduplicated on
    ``id`` and the first occurrence wins.

    Args:
        csv_path: Path to a run's exported ``*_inspect-ai_outputs.csv``.
        order: Optional iterable of record ids giving the output order, for
            checking against a dataset file that still exists. Ids not present
            in the CSV are skipped. Defaults to the generator's write order.

    Returns:
        List of dataset records, each a dict with ``id``, ``input``,
        ``target`` and ``metadata``.
    """
    records = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            typed = {}
            if 'metadata_json' in row:
                try:
                    typed = json.loads(row['metadata_json'])
                except (ValueError, TypeError) as error:
                    raise ValueError('Invalid metadata_json in recovery input') from error
                if not isinstance(typed, dict):
                    raise ValueError('metadata_json must contain an object')
            if row.get('metadata_variation_id', '').strip() or typed.get('variation_id') not in (None, ''):
                raise ValueError('Recovery supports historical CSV-source results only. '
                                 'Use input/dataset.jsonl for JSON-source experiments.')
            # Historical reconstruction reads the flattened metadata columns.
            if not row.get('metadata_baseline_id', '').strip():
                raise ValueError('Historical recovery requires a populated metadata_baseline_id')
            record_id = row["id"]
            if record_id in records:
                continue

            text = row["input"]
            if text.startswith(INPUT_PREFIX):
                text = text[len(INPUT_PREFIX):]

            metadata = {}
            for key in METADATA_KEY_ORDER:
                value = row.get(f"metadata_{key}", "")
                if value != "":
                    metadata[key] = value

            records[record_id] = {
                "id": record_id,
                "input": text + PROMPT_PAD,
                "target": row["target"],
                "metadata": metadata,
            }

    if order is not None:
        return [records[i] for i in order if i in records]

    scenario_index = _scenario_order()
    seen_order = {}
    for record in records.values():
        seen_order.setdefault(record["metadata"].get("scenario_id", ""), len(seen_order))
    return sorted(records.values(),
                  key=lambda r: _generator_order_key(r, scenario_index, seen_order))


def write_dataset(records, path):
    """Write records as .jsonl in the same form the dataset generator uses.

    Args:
        records: Iterable of dataset records.
        path: Destination .jsonl path; must not already exist.

    Returns:
        None

    Raises:
        FileExistsError: The destination already exists.
    """
    with open(path, "x") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def compare_to_dataset(records, dataset_path):
    """Report how a recovered dataset differs from one on disk.

    Args:
        records: Recovered records, as returned by ``recover_dataset``.
        dataset_path: Path to the .jsonl to compare against.

    Returns:
        True if the recovered records reproduce the file byte for byte.
    """
    original = [json.loads(line) for line in open(dataset_path)]
    by_id = {r["id"]: r for r in records}
    original_ids = [r["id"] for r in original]

    missing = [i for i in original_ids if i not in by_id]
    extra = [i for i in by_id if i not in set(original_ids)]
    exact = sum(1 for r in original if by_id.get(r["id"]) == r)

    print(f"dataset {dataset_path}: {len(original)} records")
    print(f"recovered: {len(records)} records, {len(missing)} missing, {len(extra)} extra")
    print(f"records reproduced exactly: {exact}/{len(original)}")

    as_written = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    in_dataset_order = "".join(
        json.dumps(by_id[i], ensure_ascii=False) + "\n" for i in original_ids if i in by_id
    )
    on_disk = open(dataset_path).read()
    print(f"byte-identical as written: {as_written == on_disk}")
    if as_written != on_disk:
        print(f"byte-identical in the dataset's own order: {in_dataset_order == on_disk}")
    return as_written == on_disk


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_path", help="a run's exported output CSV")
    parser.add_argument("-o", "--out", help="write the recovered dataset to a new file")
    parser.add_argument("--compare", metavar="JSONL",
                        help="verification only: report differences against this dataset")
    parser.add_argument("--order", metavar="JSONL",
                        help="verification only: take record order from this dataset "
                             "instead of reconstructing the generator's")
    args = parser.parse_args(argv)

    order = None
    if args.order:
        order = [json.loads(line)["id"] for line in open(args.order)]

    records = recover_dataset(args.csv_path, order=order)

    if args.compare:
        return 0 if compare_to_dataset(records, args.compare) else 1
    if args.out:
        try:
            write_dataset(records, args.out)
        except FileExistsError:
            parser.error(f"output path already exists: {args.out}; choose a new path")
        print(f"{len(records)} records -> {args.out}")
        return 0
    for record in records:
        print(json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
