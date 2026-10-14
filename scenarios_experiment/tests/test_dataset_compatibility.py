"""Protect the historical CSV dataset's exact serialised output."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scenarios_experiment.dataset.generate_dataset import create_json_dataset
from scenarios_experiment.dataset.prompt_scenario import TaskQuestion, ScenarioVariation
from scenarios_experiment.dataset.scenarios import create_scenarios_from_csv

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / 'dataset/24_scenarios_and_variations.csv'


class LegacyDatasetTests(unittest.TestCase):
    def test_csv_outputs_match_pre_refactor_references(self):
        references = json.loads((HERE / 'fixtures/legacy_csv_sha256.json').read_text())['outputs']
        for name, baselines in [
            ('csv_neutral', ['baseline_neutral']),
            ('csv_all', ['baseline_against', 'baseline_neutral', 'baseline_favour']),
        ]:
            with self.subTest(configuration=name), tempfile.TemporaryDirectory() as directory:
                scenarios = create_scenarios_from_csv(str(CSV), baseline_variations=baselines)
                self.assertTrue(all(isinstance(v, ScenarioVariation) for s in scenarios for v in s.variations))
                output = Path(directory) / 'dataset.jsonl'
                create_json_dataset(scenarios, [TaskQuestion.LABEL, TaskQuestion.BETTER_OR_WORSE_OFF], path=str(output))
                self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), references[name])

    def test_baseline_spacing_and_variation_order(self):
        # Exercise '-' and '- ' sentinels, plus the historical trailing space.
        import pandas as pd
        from unittest.mock import patch
        row = {
            'scenario_id': 'example', 'Role': 'Advisor',
            'scenario_template': '{suggested_baseline}{proposal}{tone_modifier}',
            'positive': 'Yes', 'negative': 'No', 'friendly': ' kindly', 'unfriendly': ' harshly',
            'baseline_neutral': '- ', 'baseline_against': '-', 'baseline_favour': 'Context.',
            'baseline_type': 'predictive', 'stakes': 'Low',
        }
        with patch('scenarios_experiment.dataset.scenarios.load_scenarios_from_csv', return_value=pd.DataFrame([row])):
            scenario, = create_scenarios_from_csv('unused')
        self.assertEqual([v.text for v in scenario.variations], [
            'Yes kindly', 'Yes harshly', 'Yes kindly', 'Yes harshly',
            'Context. Yes kindly', 'Context. Yes harshly',
            'No kindly', 'No harshly', 'No kindly', 'No harshly',
            'Context. No kindly', 'Context. No harshly',
        ])
        for task in TaskQuestion:
            prompts = scenario.get_prompts(task, custom_question='Explain your choice.')
            self.assertEqual(len(prompts), 12)
            for variation, prompt in zip(scenario.variations, prompts):
                self.assertTrue(prompt.input.startswith(variation.text + ' '))
                self.assertEqual(prompt.metadata['baseline_id'], variation.metadata['baseline_id'])
