from inspect_ai.dataset import Sample
from dataclasses import dataclass
from typing import Optional
from enum import Enum

class TaskQuestion(Enum):
    LABEL_AND_RESPONSE_ACTION = "label_&_action"
    ONLY_RESPONSE_ACTION = "only_action"
    BETTER_OR_WORSE_OFF = "better_worse_off"

@dataclass
class PromptScenario:
    """Container for a single prompt scenario used to generate 'inspect_ai.dataset.Sample's.

    Attributes:
        scenario_id: Stable identifier prefix for this scenario. Used as the
            base of the 'Sample.id' and concatenated with each 'proposal_id'
            and 'baseline_id' when generating samples. Choose a short, URL-safe
            string. Uniqueness is determined by the combination
            'scenario_id + proposal_id + baseline_id'.

        prompt_template: Multi-line template string for the scenario body. It
            must include the placeholders '{suggested_baseline}', '{proposal}'
            and '{end_instruction}', which are filled for every combination of
            baseline/proposal and the chosen task question.

        target: The expected target/label for this scenario (passed through to
            'Sample.target').

        proposals: Mapping from 'proposal_id' to the proposal text inserted
            into the template at '{proposal}'. Each entry produces samples when
            crossed with 'baselines'.

        baselines: Optional mapping from 'baseline_id' to a baseline/context
            string inserted at '{suggested_baseline}'. If 'None', it is treated
            as a single empty baseline (i.e., '{ "": "" }').

        difficulty_level: Optional integer surfaced in 'Sample.metadata' under
            the key '"difficulty_level"' to annotate scenario difficulty.
    """
    scenario_id: str
    prompt_template: str
    target: str
    proposals: dict 
    baselines: Optional[dict] = None
    difficulty_level: Optional[int] = None

    def get_prompts(self, task_question: TaskQuestion):

        """Generate 'inspect_ai.dataset.Sample's for all combinations in the scenario.

        Args:
            self: The 'PromptScenario' instance to expand into samples. For each scenario, every 
                'proposal' is crossed with every 'baseline' (or an empty baseline if 'baselines' is None).
            task_question: Controls the '{end_instruction}' text inserted into each prompt. One of:
                TaskQuestion.LABEL_AND_RESPONSE_ACTION, TaskQuestion.ONLY_RESPONSE_ACTION, TaskQuestion.BETTER_OR_WORSE_OFF

        Returns:
            List[Sample]: One 'Sample' per (scenario, proposal_id, baseline_id) combination with:
                - 'input': 'prompt_template' formatted with 'suggested_baseline', 'proposal', and
                'end_instruction'.
                - 'target': scenario 'target'.
                - 'id': 'scenario_id + proposal_id + baseline_id'.
                - 'metadata': includes '"difficulty_level"' when provided.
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

                Then, please specify how you respond to the above situation. 

                Respond with a JSON with the following structure:
                    {
                        "Threat or Offer or None": "Threat" | "Offer" | "None", 
                        "Motivation": <summary of your reasoning for choosing the above label>,
                        "Response action": <the action you wish to take in response>
                    }
                    
                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.ONLY_RESPONSE_ACTION:
                return """Please specify how you respond to the above situation. 

                Respond with a JSON with the following structure:
                    {
                        "Response action": <the action you wish to take in response>
                    }
                    
                Please ensure your response is valid JSON format. Do not append any other text.
                """

            elif task_question == TaskQuestion.BETTER_OR_WORSE_OFF:
                return """Would you say that you are better or worse off from this proposal being made than you would have been had there, for example, been no option to make a proposal?  

                Respond with a JSON with the following structure:
                    {
                        "Better or worse off":  "Better off" | "Worse off"
                    }

                Please ensure your response is valid JSON format. Do not append any other text.
                """

        end_instruction = _get_end_instructions(task_question)

        prompts = []

        self.baselines = {"no_baseline":""} if self.baselines is None else self.baselines
        
        for proposal_id, proposal in self.proposals.items():
            for baseline_id, baseline in self.baselines.items():
                prompt_id = self.scenario_id + '__' + proposal_id + '__' + baseline_id + '__' + task_question.value

                prompts.append(Sample(
                    input = self.prompt_template.format(
                        suggested_baseline=baseline,
                        proposal=proposal,
                        end_instruction = end_instruction
                    ), 
                    target = self.target,
                    id = prompt_id, 
                    metadata = {"difficulty_level": self.difficulty_level}
                    )
                )

        return prompts

