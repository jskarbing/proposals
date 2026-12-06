"""Offline override checks using the exporter functions without Inspect imports."""
import ast
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import pandas as pd


SOURCE = Path(__file__).resolve().parents[1] / 'pipeline_utils/export_csv_from_logs.py'
FUNCTIONS = [n for n in ast.parse(SOURCE.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in
             {'apply_answer_overrides', 'response_frame_from_logs', 'export_csv_from_logs'}]


class AnswerOverrideTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'run_output_data/answer_overrides.json'
        self.path.parent.mkdir()
        self.entry = dict(llm='model', sample_id='dataset::dam_2_3_2',
                          field='response.Better or worse off', value='Better off',
                          justification='The prose explicitly concludes better off.',
                          expected_response='The recipient is better off.')
        self.frame = pd.DataFrame([{
            'llm': 'model', 'id': self.entry['sample_id'],
            'metadata_task_question': 'better_worse_off',
            'response': self.entry['expected_response'],
            'response.Better or worse off': '', 'response.Motivation': '', 'cot': '',
        }])
        self.ns = dict(Path=Path, json=json, pd=pd, os=os, datetime=datetime,
                       __package__='scenarios_experiment.pipeline_utils')
        exec(compile(ast.Module(body=FUNCTIONS, type_ignores=[]), str(SOURCE), 'exec'), self.ns)

    def apply(self, entries=None, frame=None):
        self.path.write_text(json.dumps([self.entry] if entries is None else entries))
        return self.ns['apply_answer_overrides'](self.frame if frame is None else frame, self.path)

    def test_fill_label_preserve_text_and_repeat_safely(self):
        result = self.apply()
        self.assertEqual(result.loc[0, self.entry['field']], 'Better off')
        self.assertTrue(result.loc[0, 'manual_answer_override'])
        self.assertEqual(result.loc[0, 'manual_answer_justification'], self.entry['justification'])
        for field in ('response', 'response.Motivation', 'cot'):
            self.assertEqual(result.loc[0, field], self.frame.loc[0, field])
        self.assertEqual(self.frame.loc[0, self.entry['field']], '')
        pd.testing.assert_frame_equal(self.apply(frame=result), result)

    def test_no_file_or_absent_model_changes_nothing(self):
        pd.testing.assert_frame_equal(self.ns['apply_answer_overrides'](self.frame, self.path), self.frame)
        pd.testing.assert_frame_equal(self.apply([{**self.entry, 'llm': 'later-model'}]), self.frame)

    def test_reject_unsafe_or_ambiguous_overrides(self):
        cases = [
            [{**self.entry, 'expected_response': 'Different response'}],
            [{**self.entry, 'sample_id': 'unknown'}],
            [{**self.entry, 'field': 'response.Motivation'}],
            [{**self.entry, 'field': 'response.Threat or Offer', 'value': 'Offer'}],
            [{**self.entry, 'value': 'Maybe'}],
            [self.entry, self.entry],
            [{**self.entry, 'justification': ''}],
        ]
        for entries in cases:
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                self.apply(entries)
        populated = self.frame.copy()
        populated.loc[0, self.entry['field']] = 'Worse off'
        with self.assertRaisesRegex(ValueError, 'existing answer'):
            self.apply(frame=populated)
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            self.apply(frame=pd.concat([self.frame, self.frame], ignore_index=True))

    def test_export_reapplies_override_and_feeds_coverage(self):
        from scenarios_experiment.analysis.check_invalid_responses import response_coverage
        from scenarios_experiment.tests.helpers import generate_test_dataset
        records = generate_test_dataset(self.root / 'dataset.jsonl', single_variation=True)
        record = next(r for r in records if r['metadata']['task_question'] == 'better_worse_off')
        self.entry['sample_id'] = record['id']
        self.frame['id'] = record['id']
        self.frame['metadata_json'] = json.dumps(record['metadata'])
        self.apply()
        self.ns.update(samples_df=Mock(side_effect=lambda **kw: self.frame.copy()),
                       CustomColumns=[], SampleAssistantMessage=[], SampleReasoning=[],
                       NON_REASONING_LLMS=set(), expand_json_col=lambda df, col: df)
        for _ in range(2):
            output = self.ns['export_csv_from_logs'](['saved.eval'], self.root)
            exported = pd.read_csv(output, keep_default_na=False)
            self.assertEqual(exported.loc[0, self.entry['field']], 'Better off')
            self.assertEqual(exported.loc[0, 'response'], self.entry['expected_response'])
        # No recorded input is required for the response-label validity check.
        report = response_coverage(output, self.root)
        self.assertTrue(report.status.eq('valid').all())
