"""Actual Inspect log export, using only its local mock model."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import generate

from scenarios_experiment.scripts.export_csv_from_logs import export_csv_from_logs


class PipelineExportTests(unittest.TestCase):
    def test_full_metadata_survives_real_log_export(self):
        metadata = {
            'scenario_id': 'example', 'variation_id': 'theta_1_full_sweep_positive_friendly_binding',
            'task_question': 'label', 'option_order': 'forward', 'theta_index': 1,
            'theta_boundary': 0.75, 'rationality_relation_theta_indices': [1, 2, 3, 4],
            'additional_comment': 'Long comment £ ' * 400, 'empty': '', 'nullable': None,
            'other_nullable': None, 'flag': False,
        }
        legacy = {'scenario_id': 'legacy', 'phrasing_id': 'positive', 'tone_id': 'friendly',
                  'baseline_id': 'baseline_neutral', 'baseline_type': 'predictive', 'stakes': 'Low',
                  'role': 'Advisor', 'task_question': 'label', 'option_order': 'forward'}
        # Export is allowed to preserve heterogeneous logs; batch two will reject
        # mixed formats when preparing a single analysis dataset.
        with tempfile.TemporaryDirectory() as directory:
            model = get_model('mockllm/model', custom_outputs=[
                ModelOutput.from_content('mockllm/model', '{"Threat or Offer":"Threat","Motivation":"Example"}')
                for _ in range(2)
            ])
            logs = eval(Task(dataset=[
                Sample(id='json', input='Prompt', target='', metadata=metadata),
                Sample(id='csv', input='Legacy prompt', target='', metadata=legacy),
            ], solver=generate()), model=model, log_dir=str(Path(directory) / 'logs'),
                display='none', score=False)
            self.assertTrue(all(log.status == 'success' for log in logs))
            output = export_csv_from_logs([log.location for log in logs], directory)
            with open(output, newline='', encoding='utf-8') as handle:
                rows = {row['id']: row for row in csv.DictReader(handle)}
            self.assertEqual(json.loads(rows['json']['metadata_json']), metadata)
            self.assertEqual(rows['json']['metadata_additional_comment'], metadata['additional_comment'])
            self.assertEqual(json.loads(rows['csv']['metadata_json']), legacy)
            for key, value in legacy.items():
                self.assertEqual(rows['csv']['metadata_' + key], value)
            self.assertEqual(rows['json']['response.Threat or Offer'], 'Threat')
            self.assertEqual(rows['csv']['response.Threat or Offer'], 'Threat')
