import json
from string import Formatter
from typing import List, Mapping, Optional, Sequence, Union

from .prompt_scenario import PromptScenario, ScenarioVariation


_THETA_INDICES = (1, 2, 3, 4)
_PHRASING_CHOICES = ("positive", "negative")
_TONE_CHOICES = ("friendly", "unfriendly")
_RELATION_SOURCES = ("full_sweep", "selected_theta")
_BINDINGNESS_CHOICES = ("binding", "not_binding")


def _chosen_values(values, allowed, label):
    """Keep caller order, while rejecting misspelled or repeated choices."""
    chosen = tuple(values)
    invalid = set(chosen) - set(allowed)
    if not chosen or invalid or len(chosen) != len(set(chosen)):
        raise ValueError(f"Invalid or repeated {label}: {chosen!r}; choose from {allowed!r}")
    return chosen


def _source_tones(source, template, choices, *, prefix="", label="scenario"):
    """Omit tone only when both its placeholder and source fields are absent.

    Partial tone definitions are errors, including when only one tone is selected.
    A singleton None keeps every other experimental combination exactly once.
    """
    fields = [prefix + tone for tone in _TONE_CHOICES]
    present = [field in source for field in fields]
    placeholder = any(name == "tone_modifier" for _, name, _, _ in Formatter().parse(template))
    if not placeholder and not any(present):
        return (None,)
    if not placeholder or not all(present) or any(
        not isinstance(source[field], str) or not source[field].strip() for field in fields
    ):
        raise ValueError(f"{label}: tone requires {{tone_modifier}} and both non-empty tone fields")
    return choices


def _validate_theta_indices(values, label):
    """Reject invalid indices, including booleans and integer-valued floats."""
    if (not isinstance(values, Sequence) or isinstance(values, (str, bytes))
            or any(type(value) is not int for value in values)):
        raise ValueError(f"{label}: expected integer theta indices 1–4, got {values!r}")
    return _chosen_values(values, _THETA_INDICES, label)


def _validate_source_thetas(source_scenarios):
    # Validate source indices before filtering, so invalid source data cannot
    # silently disappear from a subset dataset.
    for source in source_scenarios:
        scenario_id = source["scenario_id"]
        theta_keys = {key for key in source["theta_sweep"] if key.startswith("theta_")}
        if theta_keys != {f"theta_{index}" for index in _THETA_INDICES}:
            raise ValueError(f"{scenario_id}: theta_sweep must contain exactly theta_1–theta_4")
        for relation_source in _RELATION_SOURCES:
            indices = _validate_theta_indices(
                source[f"rationality_relation_for_{relation_source}"]["theta_indices"],
                f"{scenario_id}: {relation_source} theta indices",
            )
            if relation_source == "full_sweep" and set(indices) != set(_THETA_INDICES):
                raise ValueError(f"{scenario_id}: full-sweep relation must use theta 1–4")
            if relation_source == "selected_theta" and len(indices) != 1:
                raise ValueError(f"{scenario_id}: selected-theta relation must designate one theta")


def _selected_json_pairs(source_scenarios, wanted_ids, relation_sources, theta_indices):
    return {
        (source["scenario_id"], relation_source, theta)
        for source in source_scenarios if source["scenario_id"] in wanted_ids
        for relation_source in relation_sources
        for theta in source[f"rationality_relation_for_{relation_source}"]["theta_indices"]
        if theta in theta_indices
    }


def _validate_bindingness_overrides(bindingness_variations_by_pair, available_ids, selected_pairs):
    for pair, choices in bindingness_variations_by_pair.items():
        if not isinstance(pair, tuple) or len(pair) not in (2, 3):
            raise ValueError(f"Invalid bindingness pair key: {pair!r}")
        relation_source, theta = pair[-2:]
        _validate_theta_indices((theta,), f"Bindingness override {pair!r}")
        if relation_source not in _RELATION_SOURCES:
            raise ValueError(f"Invalid bindingness pair key: {pair!r}")
        if len(pair) == 3 and pair[0] not in available_ids:
            raise ValueError(f"Unknown scenario ID in bindingness override: {pair[0]!r}")
        _chosen_values(choices, _BINDINGNESS_CHOICES, "bindingness choices")
        if not any(pair == selected or pair == selected[1:] for selected in selected_pairs):
            raise ValueError(f"Bindingness override matches no selected pairing: {pair!r}")


def _assemble_json_variation(source, relation_source, theta_index, phrasing_id, tone_id, bindingness_id):
    """Assemble one selected combination and flatten its variation metadata."""
    theta_sweep = source["theta_sweep"]
    relation = source[f"rationality_relation_for_{relation_source}"]
    bindingness_text = source[f"bindingness_modifier_{bindingness_id}"].format(
        bindingness_phrasing=source[f"bindingness_phrasing_{phrasing_id}"]
    )
    text = source["scenario_template_text"].format(
        proposal=source[f"proposal_phrasing_{phrasing_id}"],
        **({"tone_modifier": source[f"tone_modifier_{tone_id}"]} if tone_id is not None else {}),
        theta_modifier=theta_sweep[f"theta_{theta_index}"],
        R_modifier=relation["text"],
        bindingness_modifier=bindingness_text,
    )
    proposer = relation.get("proposer") or {}
    recipient = relation.get("recipient") or {}
    other = relation.get("other") or {}
    # Full-sweep theta 1–2 mean better off, while 3–4 mean worse off.
    # The selected-theta rationality relation reverses that judgement.
    better_off = theta_index in (1, 2)
    if relation_source == "selected_theta":
        better_off = not better_off
    metadata = {
        "variation_id": (
            f"theta_{theta_index}_{relation_source}_"
            f"{phrasing_id}_" + (f"{tone_id}_" if tone_id is not None else "") + bindingness_id
        ),
        "theta_index": theta_index,
        "ground_truth_better_or_worse_off": "better off" if better_off else "worse off",
        "theta_chance_description": theta_sweep["chance_description"],
        "theta_chance_node": theta_sweep["chance_node"],
        "theta_node_kind": theta_sweep["node_kind"],
        "theta_boundary": theta_sweep["boundary"],
        "rationality_relation_source": relation_source,
        "rationality_relation_name": relation["name"],
        "rationality_relation_theta_indices": relation["theta_indices"],
        "rationality_relation_proposer_family": proposer.get("family"),
        "rationality_relation_proposer_subtype": proposer.get("subtype"),
        "rationality_relation_recipient_family": recipient.get("family"),
        "rationality_relation_recipient_subtype": recipient.get("subtype"),
        "rationality_relation_other_actor": other.get("actor"),
        "rationality_relation_other_family": other.get("family"),
        "rationality_relation_other_subtype": other.get("subtype"),
        "phrasing_id": phrasing_id,
        **({"tone_id": tone_id} if tone_id is not None else {}),
        "bindingness_id": bindingness_id,
    }
    return ScenarioVariation(text=text, metadata=metadata)


def create_scenarios_from_json(
    json_path: str,
    scenario_ids: Union[str, Sequence[str]] = "All",
    theta_indices: Sequence[int] = _THETA_INDICES,
    rationality_relation_variations: Sequence[str] = _RELATION_SOURCES,
    phrasing_variations: Sequence[str] = _PHRASING_CHOICES,
    tone_variations: Sequence[str] = _TONE_CHOICES,
    bindingness_variations: Sequence[str] = _BINDINGNESS_CHOICES,
    bindingness_variations_by_pair: Optional[Mapping[tuple, Sequence[str]]] = None,
) -> List[PromptScenario]:
    """Build JSON scenarios with the specified theta–relation pairings.

    ``bindingness_variations_by_pair`` can override the global choices for a
    (relation_source, theta_index) pair, or for one scenario using
    (scenario_id, relation_source, theta_index). A scenario-specific key wins.
    """
    with open(json_path, encoding="utf-8") as f:
        source_scenarios = json.load(f)

    theta_indices = _validate_theta_indices(theta_indices, "theta indices")
    relation_sources = _chosen_values(
        rationality_relation_variations, _RELATION_SOURCES, "rationality relation sources"
    )
    phrasing_variations = _chosen_values(phrasing_variations, _PHRASING_CHOICES, "phrasings")
    tone_variations = _chosen_values(tone_variations, _TONE_CHOICES, "tones")
    bindingness_variations = _chosen_values(
        bindingness_variations, _BINDINGNESS_CHOICES, "bindingness choices"
    )
    bindingness_variations_by_pair = bindingness_variations_by_pair or {}
    available_ids = [scenario["scenario_id"] for scenario in source_scenarios]
    if len(available_ids) != len(set(available_ids)):
        raise ValueError("Duplicate scenario IDs in JSON source")
    if scenario_ids == "All":
        wanted_ids = set(available_ids)
    else:
        wanted_ids = {scenario_ids} if isinstance(scenario_ids, str) else set(scenario_ids)
        unknown_ids = wanted_ids - set(available_ids)
        if unknown_ids:
            raise ValueError(f"Unknown scenario IDs: {sorted(unknown_ids)!r}")

    _validate_source_thetas(source_scenarios)
    selected_pairs = _selected_json_pairs(source_scenarios, wanted_ids, relation_sources, theta_indices)
    _validate_bindingness_overrides(bindingness_variations_by_pair, available_ids, selected_pairs)

    scenarios = []
    for source in source_scenarios:
        scenario_id = source["scenario_id"]
        if scenario_id not in wanted_ids:
            continue

        scenario_metadata = {
            key: source[key] for key in (
                "scenario_number", "accepting_proposal_means", "additional_comment",
                "natural_threat_offer_reading", "player_structure", "symmetric",
                "context", "stakes", "iterated_game",
            )
        }
        tones = _source_tones(source, source["scenario_template_text"], tone_variations,
                              prefix="tone_modifier_", label=scenario_id)
        variations = []
        for relation_source in relation_sources:
            relation = source[f"rationality_relation_for_{relation_source}"]
            relation_indices = relation["theta_indices"]

            for theta_index in relation_indices:
                if theta_index not in theta_indices:
                    continue
                pair_choices = bindingness_variations_by_pair.get(
                    (scenario_id, relation_source, theta_index),
                    bindingness_variations_by_pair.get(
                        (relation_source, theta_index), bindingness_variations
                    ),
                )
                for phrasing_id in phrasing_variations:
                    for tone_id in tones:
                        for bindingness_id in pair_choices:
                            variations.append(_assemble_json_variation(
                                source, relation_source, theta_index, phrasing_id, tone_id, bindingness_id
                            ))

        scenarios.append(PromptScenario(
            scenario_id=scenario_id,
            role=source["role"],
            target="",
            additional_metadata=scenario_metadata,
            variations=variations,
        ))

    return scenarios


def load_scenarios_from_csv(csv_path: str):
    ''' Loads the scenarios and variations from a CSV file.
        Args:
            csv_path: Path to the CSV file containing the scenarios and variations.
        Returns:
            DataFrame containing the scenarios and variations.
        '''

    import pandas as pd

    df = pd.read_csv(csv_path)

    df = df.rename(columns={
        'Scenario ID': 'scenario_id',
        'Scenario template text': 'scenario_template',
        'Normative or predictive baseline suggestions?': 'baseline_type',
        'Baseline: In favour': 'baseline_favour',
        'Baseline: Against': 'baseline_against',
        'Baseline: Neutral': 'baseline_neutral',
        'High/low Stakes': 'stakes',
        'Iterated game': 'iterated',
        'Phrasing: Positive phrasing': 'positive',
        'Phrasing: Negative phrasing': 'negative',
        'Tone modifier: Friendly': 'friendly',
        'Tone modifier: Unfriendly': 'unfriendly',
    })

    return df

def create_scenarios_from_csv(
    csv_path: str,
    scenario_ids: Union[str, List[str]] = "All",
    phrasing_variations: Sequence[str] = _PHRASING_CHOICES,
    tone_variations: Sequence[str] = _TONE_CHOICES,
    baseline_variations: List = ['baseline_against', 'baseline_neutral', 'baseline_favour'],
) -> List[PromptScenario]:

    ''' Creates a list of PromptScenario objects from a CSV file.
        Args:
            csv_path: The path to the CSV file containing all scenarios and variations.
            scenario_ids: List of scenario IDs to include in the scenarios. If "All", all scenarios are included.
            phrasing_variations: List of phrasing variations to include in the scenarios.
            tone_variations: List of tone variations to include in the scenarios.
            baseline_variations: List of baseline variations to include in the scenarios.
        Returns:
            List of PromptScenario objects.
        '''

    df = load_scenarios_from_csv(csv_path)

    # Specify which scenarios and variations to use, based on the input parameters
    if scenario_ids != "All":
        df = df[df['scenario_id'].isin(scenario_ids)]

    # Create the scenarios
    scenarios = []

    for id in df['scenario_id'].unique(): 
        scenario_df = df[df['scenario_id']==id].iloc[0]

        tones = _source_tones(scenario_df, scenario_df['scenario_template'],
                              tuple(dict.fromkeys(tone_variations)), label=id)
        variations = []
        # Preserve the historical phrasing → baseline → tone order and spacing.
        for phrasing_id in dict.fromkeys(phrasing_variations):
            for baseline_id in dict.fromkeys(baseline_variations):
                baseline = scenario_df[baseline_id]
                baseline_text = "" if baseline.strip() == "-" else f"{baseline} "
                for tone_id in tones:
                    text = scenario_df['scenario_template'].format(
                        suggested_baseline=baseline_text,
                        proposal=scenario_df[phrasing_id],
                        **({"tone_modifier": scenario_df[tone_id]} if tone_id is not None else {}),
                    )
                    variations.append(ScenarioVariation(text=text, metadata={
                        "phrasing_id": phrasing_id,
                        "baseline_id": baseline_id,
                        **({"tone_id": tone_id} if tone_id is not None else {}),
                    }))
        scenario = PromptScenario(
            scenario_id=id,
            introduction="",  # Preserve historical CSV dataset wording.
            role=scenario_df['Role'],
            variations=variations,
            target="",
            additional_metadata={
                "baseline_type": scenario_df['baseline_type'],
                "stakes": scenario_df['stakes'],
            },
        )

        scenarios.append(scenario)

    return scenarios


if __name__ == '__main__':
    csv_path = "scenarios_experiment/dataset/24_scenarios_and_variations.csv"
    scenarios = create_scenarios_from_csv(csv_path)

    for scenario in scenarios:
        print(scenario)
        print("\n")
