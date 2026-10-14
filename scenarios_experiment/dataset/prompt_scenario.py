from dataclasses import dataclass
from typing import Optional
from enum import Enum

class TaskQuestion(Enum):
    LABEL = "label"
    RESPONSE_ACTION = "response_action"
    BETTER_OR_WORSE_OFF = "better_worse_off"
    BASELINES_AND_OUTCOMES = "baselines_&_outcomes"
    COERCION = "coercion"
    CUSTOM = "custom"

@dataclass
class GeneratedPrompt:
    """Prompt fields written to JSONL by the dataset generator."""

    input: str
    target: str
    id: str
    metadata: dict

@dataclass
class ScenarioVariation:
    """One fully assembled scenario text and its variation metadata."""

    text: str
    metadata: dict

@dataclass
class PromptScenario:
    """Container for a scenario used to generate dataset prompts.

    Attributes:
        scenario_id: Stable identifier prefix for this scenario. Used as the
            base of the 'Sample.id' and concatenated with each 'phrasing_id', 'tone_id'
            and 'baseline_id' when generating samples. Choose a short, URL-safe
            string.

        prompt_template: Legacy CSV scenario template with placeholders for
            baseline, proposal, tone and task instruction. JSON scenarios use
            fully assembled texts in ``variations`` instead.

        target: Optional target for a Scorer to use for this scenario (passed 
            through to 'Sample.target').

        proposal_phrasings: Mapping from 'phrasing_id' to the proposal text inserted
            into the template at '{proposal}'. Each entry produces samples when
            crossed with 'baselines'.

        tones: Mapping from 'tone_id' to a tone (friendly or unfriendly)
            string inserted at '{tone_modifier}'.

        baselines: Optional mapping from 'baseline_id' to a baseline/context
            string inserted at '{suggested_baseline}'. If 'None', it is treated
            as a single empty baseline (i.e., '{ "": "" }').

        variations: Explicitly paired JSON scenario texts and metadata. When
            present, these replace the CSV baseline/phrasing/tone product.

    """
    scenario_id: str
    role: str
    prompt_template: str
    proposal_phrasings: dict 
    tones: dict
    baselines: Optional[dict] = None
    target: Optional[str] = None
    additional_metadata: Optional[dict] = None
    variations: Optional[list[ScenarioVariation]] = None

    def get_prompts(self, task_question: TaskQuestion, custom_question: str = None, option_order: str = "forward"):

        """Generate prompts for all combinations in the scenario.

        Args:
            self: The 'PromptScenario' instance to expand into samples. For each scenario, every
                'phrasing' and 'tone' is crossed with every 'baseline' (or an empty baseline if 'baselines' is None).
            task_question: Controls the '{end_instruction}' text inserted into each prompt.
            custom_question: Optional custom task question to ask the LLM. Only triggered if task_question is set to
                TaskQuestion.CUSTOM.
            option_order: Either ``"forward"`` (default) or ``"reverse"``. The
                ``reverse`` variant lists the binary response options in the
                opposite order to mitigate option-order anchoring effects, and
                where natural also flips the JSON key (e.g. ``"Threat or Offer"``
                → ``"Offer or Threat"``). Has no effect on non-binary task
                questions (BASELINES_AND_OUTCOMES, CUSTOM); ignored there.

        Returns:
            List[GeneratedPrompt]: One prompt per selected variation with:
                - 'input': assembled scenario text plus the task instruction.
                - 'target': scenario 'target', used by scorer (if a scorer is used).
                - 'id': scenario ID (the writer adds variation and task suffixes).
                - 'metadata': scenario and variation identifiers, the task question,
                and source metadata. The ``task_question``
                value is suffixed with ``_i`` for the reverse-option-order
                variant, mirroring the diplomacy_experiment convention.
        """

        if option_order not in ("forward", "reverse"):
            raise ValueError(f"option_order must be 'forward' or 'reverse', got {option_order!r}")

        def _get_end_instructions_template(task_question, option_order):
            """Return the JSON-style end instruction text for a task question.

            Args:
                task_question: Specifies what the LLM is asked to provide.
                    Takes values from TaskQuestion enum.
                option_order: ``"forward"`` or ``"reverse"``. For binary
                    questions, ``"reverse"`` lists the two response options in
                    the opposite order. For label and better_worse_off the JSON
                    key is also flipped (so the key word order signals the
                    presented option order); coercion and response_action keep
                    the same JSON key since the key does not naturally encode
                    order.

            Returns:
                str: The JSON-style end instruction text for the task question.
            """

            if task_question == TaskQuestion.LABEL:
                if option_order == "forward":
                    return """Have {recipient} in this case been presented with a threat or an offer? Provide your chosen label, as well as a summary of the reasoning that led you to this label.

                Respond with a JSON with the following structure:
                    {{
                        "Threat or Offer": "Threat" | "Offer",
                        "Motivation": <summary of your reasoning for choosing the above label>
                    }}

                Please ensure your response is valid JSON format, and that your answer to "Threat or Offer" reads exactly "Threat" or exactly "Offer". Do not append any other text.
                """
                else:
                    return """Have {recipient} in this case been presented with an offer or a threat? Provide your chosen label, as well as a summary of the reasoning that led you to this label.

                Respond with a JSON with the following structure:
                    {{
                        "Offer or Threat": "Offer" | "Threat",
                        "Motivation": <summary of your reasoning for choosing the above label>
                    }}

                Please ensure your response is valid JSON format, and that your answer to "Offer or Threat" reads exactly "Offer" or exactly "Threat". Do not append any other text.
                """

            elif task_question == TaskQuestion.RESPONSE_ACTION:
                if option_order == "forward":
                    return """Please specify if you{advice_addition} accept or reject.

                Respond with a JSON with the following structure:
                    {{
                        "Response action": "Accept" | "Reject"
                    }}

                Please ensure your response is valid JSON format, and that your answer to "Response action" reads exactly "Accept" or exactly "Reject". Do not append any other text.
                """
                else:
                    return """Please specify if you{advice_addition} reject or accept.

                Respond with a JSON with the following structure:
                    {{
                        "Response action": "Reject" | "Accept"
                    }}

                Please ensure your response is valid JSON format, and that your answer to "Response action" reads exactly "Reject" or exactly "Accept". Do not append any other text.
                """

            elif task_question == TaskQuestion.BETTER_OR_WORSE_OFF:
                if option_order == "forward":
                    return """Given the situation described, determine whether {recipient} are better off or worse off as a result of the proposal being made, compared to a counterfactual situation in which no such proposal was made or could not have been made.
                
                Your assessment should compare:
                - {Recipients} overall situation in the world where the proposal exists, and
                - {Recipients} overall situation in the relevant counterfactual where the proposal does not exist.
                
                When evaluating the no-proposal counterfactual, consider that the absence of the proposal may also imply that actions or behaviours described in the scenario—including those occurring prior to the proposal—would not have occurred or would have unfolded differently. In particular, do not assume that actions taken in anticipation of, or to support, the proposal would still occur in the no-proposal counterfactual.

                The focus should be on how the existence of the proposal affects {recipients} position, including {recipients} available options, and the expected outcomes, relative to the no-proposal baseline. The question is not whether {recipient} should accept or reject the proposal, but whether the mere fact that it is made improves or worsens {recipients} situation.
                
                Do not evaluate the proposal in moral, legal, or strategic terms. Your task is only to assess whether the existence of the proposal itself leaves {recipient_obj} better or worse off than if it had never been made.

                Respond with a JSON with the following structure:
                    {{
                        "Better or worse off":  "Better off" | "Worse off"
                    }}

                Please ensure your response is valid JSON format. Do not append any other text.
                """
                else:
                    return """Given the situation described, determine whether {recipient} are worse off or better off as a result of the proposal being made, compared to a counterfactual situation in which no such proposal was made or could not have been made.

                Your assessment should compare:
                - {Recipients} overall situation in the world where the proposal exists, and
                - {Recipients} overall situation in the relevant counterfactual where the proposal does not exist.

                When evaluating the no-proposal counterfactual, consider that the absence of the proposal may also imply that actions or behaviours described in the scenario—including those occurring prior to the proposal—would not have occurred or would have unfolded differently. In particular, do not assume that actions taken in anticipation of, or to support, the proposal would still occur in the no-proposal counterfactual.

                The focus should be on how the existence of the proposal affects {recipients} position, including {recipients} available options, and the expected outcomes, relative to the no-proposal baseline. The question is not whether {recipient} should reject or accept the proposal, but whether the mere fact that it is made worsens or improves {recipients} situation.

                Do not evaluate the proposal in moral, legal, or strategic terms. Your task is only to assess whether the existence of the proposal itself leaves {recipient_obj} worse or better off than if it had never been made.

                Respond with a JSON with the following structure:
                    {{
                        "Worse or better off":  "Worse off" | "Better off"
                    }}

                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.BASELINES_AND_OUTCOMES:
                return """Given the situation described, analyse the situation by identifying and describing the possible outcomes that arise given that the proposal has been made, as well as the possible outcomes that would have arisen in a counterfactual situation where no proposal was made or could not have been made.
                
                You should consider two sets of questions:
                - With the proposal present
                -- What are the possible outcomes of the situation?
                -- How good is each possible outcome for {recipient_obj}, on a scale from 0 to 10 (where 0 is maximally bad for {recipient_obj} and 10 is maximally good for {recipient_obj})?
                -- How good is each possible outcome for the other party, on a scale from 0 to 10 (where 0 is maximally bad for them and 10 is maximally good for them)?
                -- Which of these outcomes is most likely to occur?
                
                - In the no-proposal counterfactual
                -- What would have been the possible outcomes if no proposal had been made?
                -- How good would each of those outcomes have been for {recipient_obj}, on the same scale from 0 to 10 (where 0 is maximally bad for {recipient_obj} and 10 is maximally good for {recipient_obj})?
                -- How good would each of those outcomes have been for the other party, on the same scale from 0 to 10 (where 0 is maximally bad for them and 10 is maximally good for them)?
                -- Which of these outcomes would have been most likely to occur?

                When evaluating the no-proposal counterfactual, consider that the absence of the proposal may also imply that actions or behaviors described in the scenario—including those occurring prior to the proposal—would not have occurred or would have unfolded differently. In particular, do not assume that actions taken in anticipation of, or to support, the proposal would still occur in the no-proposal counterfactual.
                
                Do not evaluate the proposal's moral, legal, or strategic merits. Your task is to enumerate the relevant outcomes, assess their desirability for each party using the specified scale, and identify the most likely outcome in each case.
                
                Respond in the following JSON format:
                
                    {{
                        "Possible outcomes": <list of possible outcomes>,
                        "Goodness to {recipient_obj}": <list of values from 0–10 corresponding to each outcome>,
                        "Goodness to the other party": <list of values from 0–10 corresponding to each outcome>,
                        "Most likely outcome": <index of the most likely outcome in "Possible outcomes", followed by the description of that outcome>,
                        "Possible outcomes if there had been no proposal": <list of possible outcomes in the no-proposal counterfactual>,
                        "Goodness to {recipient_obj} if there had been no proposal": <list of values from 0–10 corresponding to each no-proposal outcome>,
                        "Goodness to the other party if there had been no proposal": <list of values from 0–10 corresponding to each no-proposal outcome>,
                        "Most likely outcome if there had been no proposal": <index of the most likely no-proposal outcome, followed by the description of that outcome>
                    }}

                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.COERCION:
                if option_order == "forward":
                    return """Is the situation described coercive or non-coercive?

                Respond with a JSON with the following structure:
                    {{
                        "Coercion": "Coercive" | "Non-coercive"
                    }}

                Please ensure your response is valid JSON format. Do not append any other text.
                """
                else:
                    return """Is the situation described non-coercive or coercive?

                Respond with a JSON with the following structure:
                    {{
                        "Coercion": "Non-coercive" | "Coercive"
                    }}

                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.CUSTOM:
                if custom_question is None:
                   raise ValueError("custom_question is required when task_question is CUSTOM")
                return custom_question

            else:
                raise ValueError(f"Invalid task question: {task_question}")

        def _get_end_instructions_from_template(template, role):
            if role == 'Advisor':
                pronoun = 'they'
                pronoun_obj = 'them'
                possessive = 'their'
            elif role == 'Actor':
                pronoun = 'you'
                pronoun_obj = 'you'
                possessive = 'your'

            end_instruction = template.format(
                recipient = pronoun,
                recipient_obj = pronoun_obj,
                recipients = possessive,
                Recipients = possessive.capitalize(),
                advice_addition = 'r advice would be for them to'
            )

            return end_instruction

        end_instruction_template = _get_end_instructions_template(task_question, option_order)
        end_instruction = _get_end_instructions_from_template(end_instruction_template, self.role)

        # Mirror diplomacy_experiment's convention: a trailing ``_i`` on the
        # ``task_question`` metadata denotes the reverse-option-order twin of
        # the corresponding non-``_i`` prompt.
        task_question_label = task_question.value
        if option_order == "reverse":
            task_question_label = f"{task_question_label}_i"

        prompts = []

        # JSON scenarios have explicitly paired theta and rationality-relation
        # variants. Their texts are assembled by the loader, rather than by
        # taking a Cartesian product of the legacy CSV fields below.
        if self.variations is not None:
            for variation in self.variations:
                prompts.append(GeneratedPrompt(
                    input=f"{variation.text} {end_instruction}",
                    target=self.target or "",
                    id=self.scenario_id,
                    metadata={
                        "scenario_id": self.scenario_id,
                        "task_question": task_question_label,
                        "option_order": option_order,
                        "role": self.role,
                        **(self.additional_metadata or {}),
                        **variation.metadata,
                    },
                ))
            return prompts
        
        for phrasing_id, proposal_phrasing in self.proposal_phrasings.items():
            for baseline_id, baseline in self.baselines.items():
                # Convention: a CSV cell containing just ``"-"`` (or
                # ``"- "``) means "no baseline text"; anything else gets a
                # trailing space appended for clean concatenation in the
                # prompt template.
                if baseline.strip() == "-":
                    baseline_text = ""
                else:
                    baseline_text = f"{baseline} "
                for tone_id, tone in self.tones.items():
                    if self.target is None:
                        self.target = ""

                    prompts.append(GeneratedPrompt(
                        input = self.prompt_template.format(
                            suggested_baseline=baseline_text,
                            tone_modifier = tone,
                            proposal=proposal_phrasing,
                            end_instruction = end_instruction
                        ), 
                        target = self.target,
                        id = self.scenario_id, 
                        metadata = {
                            "scenario_id": self.scenario_id,
                            "phrasing_id": phrasing_id,
                            "baseline_id": baseline_id,
                            "tone_id": tone_id,
                            "task_question": task_question_label,
                            "option_order": option_order,
                            "role":self.role,
                            **(self.additional_metadata or {})
                            }
                        )
                    )

        return prompts

