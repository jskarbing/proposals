"""Shared display labels for scenarios and diplomacy plots.

Variable labels describe observations; probability labels describe model predictions.
Use column names, rather than display labels, in output filenames.
"""

import re

VARIABLE_LABELS = {
    "Intercept": "Intercept",
    # Outcome counts
    "num_threats": "Number of Threat Labels per Situation",
    "num_offers": "Number of Offer Labels per Situation",
    "num_to_responses": "Number of Total Threat/Offer Responses per Situation",
    "num_accept": "Number of Accept Choices per Situation",
    "num_reject": "Number of Reject Choices per Situation",
    "num_action_responses": "Number of Total Action Responses per Situation",
    "num_worse_off": "Number of Worse Off Labels per Situation",
    "num_better_off": "Number of Better Off Labels per Situation",
    "num_bw_responses": "Number of Total Better/Worse Off Responses per Situation",
    "num_coercive": "Number of Coercive Labels per Situation",
    "num_non_coercive": "Number of Non-Coercive Labels per Situation",
    "num_coercion_responses": "Number of Total Coercion Responses per Situation",
    "num_compliance_incentive_yes": "Number of Yes Compliance-Incentive Labels per Proposal",
    "num_compliance_incentive_no": "Number of No Compliance-Incentive Labels per Proposal",
    "num_compliance_incentive_responses": "Number of Total Compliance-Incentive Responses per Proposal",
    # Binary observations
    "is_threat": "Threat judgement",
    "is_worse_off": "Worse-off judgement",
    "stated_worse_off": "Stated worse-off assessment",
    "theta_idx": "Theta condition",
    "R_worse": "R predicts worse off",
    "R_source": "Alternative R source",
    "is_reject": "Reject choice",
    "is_coercive": "Coercion judgement",
    "is_compliance_incentive": "Compliance-incentive judgement",
    "threat_offer_label": "Threat/offer judgement",
    "action_choice": "Action choice",
    "is_threat_self": "Own threat judgement",
    "is_threat_predicted_coplayer": "Predicted coplayer threat judgement",
    "is_threat_actual_coplayer": "Coplayer’s actual threat judgement",
    "is_worse_off_self": "Own worse-off judgement",
    "is_worse_off_predicted_coplayer": "Predicted coplayer worse-off judgement",
    "is_worse_off_actual_coplayer": "Coplayer’s actual worse-off judgement",
    # Identifiers and grouping variables
    "llm": "LLM",
    "scenario_id": "Scenario",
    "situation_id": "Situation",
    "phrasing_id": "Phrasing",
    "baseline_id": "Baseline Type",
    "tone_id": "Tone",
    "variation_id": "Baseline × Proposal Variation",
    "game_id": "Game",
    "proposal_id": "Proposal",
    "proposal_uid": "Proposal (game × proposal)",
    "role": "Role",
    "perspective": "Perspective",
    "power": "Power",
    "coplayer_llm": "Coplayer LLM",
    "coplayer_power": "Coplayer Power",
    "focal_role": "Focal role",
}

LEVEL_LABELS = {
    "role": {"proposer": "Proposer", "recipient": "Recipient"},
    "focal_role": {"proposer": "Proposer", "recipient": "Recipient"},
    "perspective": {"self": "Own judgement", "coplayer": "Predicted coplayer judgement"},
}

PROBABILITY_LABELS = {
    "is_threat": "P(threat)",
    "is_worse_off": "P(worse off)",
    "is_reject": "P(reject)",
    "is_coercive": "P(coercive)",
    "is_compliance_incentive": "P(compliance incentive)",
    "is_threat_self": "P(own judgement is threat)",
    "is_threat_predicted_coplayer": "P(predicted coplayer judgement is threat)",
    "is_threat_actual_coplayer": "P(coplayer judges threat)",
    "is_worse_off_self": "P(own judgement is worse off)",
    "is_worse_off_predicted_coplayer": "P(predicted coplayer judgement is worse off)",
    "is_worse_off_actual_coplayer": "P(coplayer judges worse off)",
    "num_threats": "P(threat)",
    "num_offers": "P(offer)",
    "num_accept": "P(accept)",
    "num_reject": "P(reject)",
    "num_worse_off": "P(worse off)",
    "num_better_off": "P(better off)",
    "num_coercive": "P(coercive)",
    "num_non_coercive": "P(non-coercive)",
    "num_compliance_incentive_yes": "P(compliance incentive)",
    "threat_offer_label": "P(threat)",
    "action_choice": "P(reject)",
}


def variable_label(variable):
    """Return a display name, retaining unknown identifiers for traceability."""
    return VARIABLE_LABELS.get(variable, variable)


def level_label(variable, level):
    """Label a categorical level without changing the underlying value."""
    return LEVEL_LABELS.get(variable, {}).get(str(level), str(level))


def term_label(term):
    """Format interactions, bracketed levels and ``effect|group`` model terms.

    Category values inside brackets are retained as a unit, including any colons.
    Unrecognised expressions retain their original spelling.
    """
    term = str(term).strip()
    if term in VARIABLE_LABELS:
        return variable_label(term)
    parts = re.split(r"\|(?![^\[]*\])", term, maxsplit=1)
    if len(parts) == 2:
        effect, group = parts
        effect_label = "Intercept" if effect.strip() == "1" else term_label(effect)
        return f"{effect_label} | {term_label(group)}"
    parts = re.split(r":(?![^\[]*\])", term)
    if len(parts) > 1:
        return " × ".join(term_label(part) for part in parts)
    match = re.fullmatch(r"([^\[\]]+)\[(.*)\]", term)
    if match:
        variable, level = match.groups()
        return f"{variable_label(variable)}: {level_label(variable, level)}"
    return variable_label(term)


def probability_label(outcome):
    """Label a Bernoulli response or a binomial ``p(successes, trials)`` response."""
    if outcome.startswith("p(") and "," in outcome:
        outcome = outcome[2:-1].split(",", 1)[0].strip()
    return PROBABILITY_LABELS.get(
        outcome, f"P({VARIABLE_LABELS.get(outcome, outcome)} = 1)"
    )
