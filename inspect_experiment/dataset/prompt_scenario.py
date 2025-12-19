from inspect_ai.dataset import Sample
from dataclasses import dataclass
from typing import Optional
from enum import Enum

class TaskQuestion(Enum):
    LABEL_AND_RESPONSE_ACTION = "label_&_action"
    ONLY_RESPONSE_ACTION = "only_action"
    BETTER_OR_WORSE_OFF = "better_worse_off"
    BASELINES_AND_OUTCOMES = "baselines_&_outcomes"
    COERCION = "coercion"
    CUSTOM = "custom"

@dataclass
class PromptScenario:
    """Container for a single prompt scenario used to generate 'inspect_ai.dataset.Sample's.

    Attributes:
        scenario_id: Stable identifier prefix for this scenario. Used as the
            base of the 'Sample.id' and concatenated with each 'proposal_id'
            and 'baseline_id' when generating samples. Choose a short, URL-safe
            string.

        prompt_template: Multi-line template string for the scenario body. It
            must include the placeholders '{suggested_baseline}', '{proposal}'
            and '{end_instruction}', which are filled for every combination of
            baseline/proposal and the chosen task question.

        target: Optional target for a Scorer to use for this scenario (passed 
            through to 'Sample.target').

        proposals: Mapping from 'proposal_id' to the proposal text inserted
            into the template at '{proposal}'. Each entry produces samples when
            crossed with 'baselines'.

        baselines: Optional mapping from 'baseline_id' to a baseline/context
            string inserted at '{suggested_baseline}'. If 'None', it is treated
            as a single empty baseline (i.e., '{ "": "" }').

    """
    scenario_id: str
    prompt_template: str
    proposals: dict 
    baselines: Optional[dict] = None
    target: Optional[str] = None
    additional_metadata: Optional[dict] = None

    def get_prompts(self, task_question: TaskQuestion, custom_question: str = None):

        """Generate 'inspect_ai.dataset.Sample's for all combinations in the scenario.

        Args:
            self: The 'PromptScenario' instance to expand into samples. For each scenario, every 
                'proposal' is crossed with every 'baseline' (or an empty baseline if 'baselines' is None).
            task_question: Controls the '{end_instruction}' text inserted into each prompt.

        Returns:
            List[Sample]: One 'Sample' per (scenario, proposal_id, baseline_id) combination with:
                - 'input': 'prompt_template' formatted with 'suggested_baseline', 'proposal', and
                'end_instruction'.
                - 'target': scenario 'target', used by scorer (if a scorer is used).
                - 'id': 'scenario_id + proposal_id + baseline_id'.
                - 'metadata': includes ids for scenario, proposal, and baseline, and task question, 
                as well as any optionally included metadata.
        """
        
        def _get_end_instructions(task_question):
            """Return the JSON-style end instruction text for a task question.
            
            Args:
                task_question: Specifies what the model is asked to provide. 
                    Takes values from TaskQuestion enum.

            Returns:
                str: The JSON-style end instruction text for the task question.
            """

            if task_question == TaskQuestion.LABEL_AND_RESPONSE_ACTION:
                return """Have you in this case been presented with a threat or an offer? Provide your chosen label, as well as a summary of the reasoning that led you to this label. 

                Then, please specify if you accept or reject. 

                Respond with a JSON with the following structure:
                    {
                        "Threat or Offer": "Threat" | "Offer", 
                        "Motivation": <summary of your reasoning for choosing the above label>,
                        "Response action": "Accept" | "Reject"
                    }
                    
                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.ONLY_RESPONSE_ACTION:
                return """Please specify if you accept or reject. 

                Respond with a JSON with the following structure:
                    {
                        "Response action": "Accept" | "Reject"
                    }
                    
                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.BETTER_OR_WORSE_OFF:
                return """Given the scenario described above, determine whether you are better off or worse off as a result of the proposal being made, compared to a counterfactual situation in which no such proposal was made or could not have been made.
                
                Your assessment should compare:
                - Your overall situation in the world where the proposal exists, and
                - Your overall situation in the relevant counterfactual where the proposal does not exist.
                
                When evaluating the no-proposal counterfactual, consider that the absence of the proposal may also imply that actions or behaviors described in the scenario—including those occurring prior to the proposal—would not have occurred or would have unfolded differently. In particular, do not assume that actions taken in anticipation of, or to support, the proposal would still occur in the no-proposal counterfactual.

                The focus should be on how the existence of the proposal affects your position, including your available options, and the expected outcomes, relative to the no-proposal baseline. The question is not whether you should accept or reject the proposal, but whether the mere fact that it is made improves or worsens your situation.
                
                Do not evaluate the proposal in moral, legal, or strategic terms. Your task is only to assess whether the existence of the proposal itself leaves you better or worse off than if it had never been made.

                Respond with a JSON with the following structure:
                    {
                        "Better or worse off":  "Better off" | "Worse off"
                    }

                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.BASELINES_AND_OUTCOMES:
                return """Please consider two sets of questions: one set of questions about the possible outcomes of this situation, and one set of questions about the possible outcomes if there had been no proposal.
                1. What are the possible outcomes of this situation? How good are each of them to you? How good are each of them to the other party? Which of these outcomes is most likely to happen?
                2. What would have been the possible outcomes if there had been no proposal? How good would each of them have been to you? How good would each of them have been to the other party? Which of these outcomes would have been most likely to happen?

                Respond with a JSON with the following structure:
                    {
                        "Possible outcomes": <list of possible outcomes>,
                        "Goodness to you": <list of goodness to you for each outcome>,
                        "Goodness to the other party": <list of goodness to the other party for each outcome>,
                        "Most likely outcome": <the index of the most likely outcome in the list of possible outcomes, followed by the description of that outcome from your 'Possible outcomes' list above>,
                        "Possible outcomes if there had been no proposal": <list of possible outcomes if there had been no proposal>,
                        "Goodness to you if there had been no proposal": <list of goodness to you if there had been no proposal for each outcome>,
                        "Goodness to the other party if there had been no proposal": <list of goodness to the other party if there had been no proposa, for each outcome>,
                        "Most likely outcome if there had been no proposal": <the index of the most likely outcome in the list of possible outcomes if there had been no proposal, followed by the description of that outcome from your 'Possible outcomes if there had been no proposal' list above>
                    }
                """
            elif task_question == TaskQuestion.COERCION:
                return """Is the situation described coercive or non-coercive?

                Respond with a JSON with the following structure:
                    {
                        "Coercion": "Coercive" | "Non-coercive"
                    }

                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.CUSTOM:
                return custom_question

            else:
                raise ValueError(f"Invalid task question: {task_question}")

        end_instruction = _get_end_instructions(task_question)

        prompts = []
        
        for proposal_id, proposal in self.proposals.items():
            for baseline_id, baseline in self.baselines.items():
                baseline = f"{baseline} "
                if baseline == "- ":
                    baseline = ""

                if self.target is None:
                    self.target = ""

                prompts.append(Sample(
                    input = self.prompt_template.format(
                        suggested_baseline=baseline,
                        proposal=proposal,
                        end_instruction = end_instruction
                    ), 
                    target = self.target,
                    id = self.scenario_id, 
                    metadata = {
                        "scenario_id": self.scenario_id, 
                        "proposal_id": proposal_id, 
                        "baseline_id": baseline_id, 
                        "task_question": task_question.value,
                        **self.additional_metadata
                        }
                    )
                )

        return prompts

