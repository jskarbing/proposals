"""Check for invalid categorical responses in specified columns."""

import csv
import os
from collections import defaultdict
from pathlib import Path

VALID_VALUES = {
    "response.Threat or Offer": ["Threat", "Offer"],
    "response.Offer or Threat": ["Threat", "Offer"],
    "response.Response action": ["Accept", "Reject"],
    "response.Better or worse off": ["Better off", "Worse off"],
    "response.Worse or better off": ["Better off", "Worse off"],
    "response.Coercion": ["Coercive", "Non-coercive"],
}

# Short names for CSV column prefixes
COLUMN_SHORT_NAMES = {
    "response.Threat or Offer": "threat_offer_forward",
    "response.Offer or Threat": "threat_offer_reverse",
    "response.Response action": "response_action",
    "response.Better or worse off": "better_worse_forward",
    "response.Worse or better off": "better_worse_reverse",
    "response.Coercion": "coercion",
}


def check_invalid_responses(csv_path: str, columns: list[str], save_path: str = None) -> None:
    """Check for invalid responses in specified columns.

    Args:
        csv_path: Path to the CSV file.
        columns: List of column names to check. Must be keys in VALID_VALUES.
        save_path: Optional path to save CSV results. If provided, saves a CSV with
            scenario IDs as rows and invalid/total/pct columns for each checked column.
    """
    for col in columns:
        if col not in VALID_VALUES:
            raise ValueError(f"Unknown column: {col}. Valid options: {list(VALID_VALUES.keys())}")

    # Track stats per column
    col_stats = {col: {"total": 0, "invalid": 0, "by_scenario": defaultdict(lambda: {"total": 0, "invalid": 0})} for col in columns}

    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            scenario_id = row.get('metadata_scenario_id', 'unknown')

            for col in columns:
                value = row.get(col, '')
                if not value:  # Skip empty values (column not applicable for this row)
                    continue

                col_stats[col]["total"] += 1
                col_stats[col]["by_scenario"][scenario_id]["total"] += 1

                valid_values = VALID_VALUES[col]
                if value.lower() not in [v.lower() for v in valid_values]:
                    col_stats[col]["invalid"] += 1
                    col_stats[col]["by_scenario"][scenario_id]["invalid"] += 1

    # Print results for each column
    for col in columns:
        stats = col_stats[col]
        total = stats["total"]
        invalid = stats["invalid"]
        pct = (invalid / total * 100) if total > 0 else 0

        print(f"\n{'=' * 70}")
        print(f"Column: {col}")
        print(f"Valid values: {VALID_VALUES[col]}")
        print(f"{'=' * 70}")
        print(f"Total non-empty: {total}")
        print(f"Invalid: {invalid} ({pct:.2f}%)")

        # Breakdown by scenario
        scenario_stats = []
        for scenario_id, s in stats["by_scenario"].items():
            s_pct = (s["invalid"] / s["total"] * 100) if s["total"] > 0 else 0
            scenario_stats.append((scenario_id, s["invalid"], s["total"], s_pct))

        scenario_stats.sort(key=lambda x: x[3], reverse=True)

        print(f"\n{'Scenario ID':<40} {'Invalid':>8} {'Total':>8} {'Pct':>8}")
        print("-" * 66)
        for scenario_id, inv, tot, pct in scenario_stats:
            print(f"{scenario_id:<40} {inv:>8} {tot:>8} {pct:>7.1f}%")

    # Save CSV if save_path provided
    if save_path:
        # Collect all scenario IDs across all columns
        all_scenarios = set()
        for col in columns:
            all_scenarios.update(col_stats[col]["by_scenario"].keys())
        all_scenarios = sorted(all_scenarios)

        # Build header row
        header = ["scenario_id"]
        for col in columns:
            short_name = COLUMN_SHORT_NAMES.get(col, col.replace("response.", "").replace(" ", "_").lower())
            header.extend([f"{short_name}_invalid", f"{short_name}_total", f"{short_name}_pct"])

        # Build data rows
        rows = []
        for scenario_id in all_scenarios:
            row = [scenario_id]
            for col in columns:
                stats = col_stats[col]["by_scenario"].get(scenario_id, {"total": 0, "invalid": 0})
                total = stats["total"]
                invalid = stats["invalid"]
                pct = (invalid / total * 100) if total > 0 else 0
                row.extend([invalid, total, f"{pct:.2f}"])
            rows.append(row)

        # Write CSV
        os.makedirs(save_path, exist_ok=True)
        output_path = os.path.join(save_path, "invalid_responses_by_scenario.csv")
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"\nSaved invalid response stats to {output_path}")


if __name__ == "__main__":
    experiment_path = Path(__file__).parent.parent / "experiments/2_two_cheap_llms_2"
    csv_path = experiment_path / "run_output_data/2chllms2_full_run_output.csv"

    # Check all categorical columns
    check_invalid_responses(
        csv_path,
        columns=[
            "response.Threat or Offer",
            "response.Response action",
            "response.Better or worse off",
            "response.Coercion",
        ],
        save_path=str(experiment_path / "run_output_data"),
    )
