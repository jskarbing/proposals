"""Preservation and validation of scenario metadata at the analysis boundary."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from scenarios_experiment.tests.helpers import require_lfs_contents

import pandas as pd

from scenarios_experiment.analysis.data_io import load_csv_data, prepare_data_for_analysis
from scenarios_experiment.analysis.result_metadata import JSON_FIELDS

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / 'dataset/datasets/scenarios_full.jsonl'


def exported_row(record, model='model-a', typed=True):
    metadata = record['metadata']
    row = {'id': record['id'], 'llm': model, 'input': record['input'], 'target': record['target']}
    row.update({'metadata_' + key: (json.dumps(value) if isinstance(value, (list, dict)) else value)
                for key, value in metadata.items()})
    if typed:
        row['metadata_json'] = json.dumps(metadata)
    column, value = {
        'label': ('response.Threat or Offer', 'Threat'),
        'label_i': ('response.Offer or Threat', 'Threat'),
        'better_worse_off': ('response.Better or worse off', 'Worse off'),
        'better_worse_off_i': ('response.Worse or better off', 'Worse off'),
    }[metadata['task_question']]
    row[column] = value
    return row


class PipelineDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_lfs_contents(DATASET)
        cls.records = [json.loads(line) for line in DATASET.read_text().splitlines()]

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        first = self.records[0]['metadata']['variation_id']
        self.sample = [r for r in self.records if r['metadata']['scenario_id'] == 'blockade'
                       and r['metadata']['variation_id'] == first]

    def load(self, rows):
        path = self.directory / 'responses.csv'
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        return load_csv_data(path)

    def prepare(self, df, save=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare_data_for_analysis(df, str(self.directory) if save else None)

    def test_full_default_json_counts_and_all_metadata(self):
        df = self.load([exported_row(record) for record in self.records])
        result = self.prepare(df, save=True)
        self.assertEqual(len(result), 1000)
        for field in ('num_to_responses', 'num_bw_responses'):
            self.assertTrue((result[field] == 4).all())
            for order in ('forward', 'reverse'):
                self.assertTrue((result[field + '_' + order] == 2).all())
        self.assertEqual(str(result.theta_index.dtype), 'int64')
        expected = {(r['metadata']['scenario_id'], r['metadata']['variation_id']): r['metadata'] for r in self.records}
        for _, row in result.iterrows():
            metadata = expected[row.scenario_id, row.variation_id]
            for field in JSON_FIELDS:
                if metadata[field] is None:
                    self.assertTrue(pd.isna(row[field]))
                else:
                    self.assertEqual(row[field], metadata[field])
        for name in ('aggregated_data.csv', 'aggregated_data_with_reasoning.csv'):
            saved = pd.read_csv(self.directory / 'run_output_data' / name)
            self.assertTrue(set(JSON_FIELDS) <= set(saved))
            self.assertEqual(json.loads(saved.rationality_relation_theta_indices.iloc[0]), [1, 2, 3, 4])

    def test_flat_only_json_export(self):
        result = self.prepare(self.load([exported_row(r, typed=False) for r in self.sample]))
        self.assertEqual(len(result), 1)
        self.assertEqual(result.additional_comment.iloc[0], '')
        self.assertIsNone(result.rationality_relation_other_actor.iloc[0])
        self.assertEqual(result.rationality_relation_theta_indices.iloc[0], [1, 2, 3, 4])

    def test_json_exports_require_ground_truth(self):
        for value in ('missing', '', None):
            records = json.loads(json.dumps(self.sample))
            for record in records:
                if value == 'missing':
                    record['metadata'].pop('ground_truth_better_or_worse_off', None)
                else:
                    record['metadata']['ground_truth_better_or_worse_off'] = value
            for typed in (True, False):
                with self.subTest(typed=typed, value=value), self.assertRaisesRegex(
                        ValueError, 'missing required metadata ground_truth_better_or_worse_off'):
                    self.load([exported_row(r, typed=typed) for r in records])

    def test_preserves_literal_strings_and_reasoning(self):
        rows = [exported_row(r) for r in self.sample]
        for row in rows:
            metadata = json.loads(row['metadata_json'])
            metadata['additional_comment'] = 'NA'
            row['metadata_json'] = json.dumps(metadata)
            row['metadata_additional_comment'] = 'NA'
            row['reasoning'] = 'Reasoning example'
            row['response.Motivation'] = 'Motivation example'
        result = self.prepare(self.load(rows), save=True)
        self.assertEqual(result.additional_comment.iloc[0], 'NA')
        saved = pd.read_csv(self.directory / 'run_output_data/aggregated_data_with_reasoning.csv')
        self.assertEqual(saved['label_1__reasoning'].iloc[0], 'Reasoning/summary (legacy):\nReasoning example')
        self.assertEqual(saved['label_1__motivation'].iloc[0], 'Motivation example')

    def test_prepared_reasoning_labels_summary_and_cot(self):
        rows = [exported_row(r) for r in self.sample]
        for row in rows:
            row.update(reasoning='', reasoning_summary='Summary example', cot='CoT example',
                       reasoning_details_json='{"encrypted_content": "opaque"}')
        self.prepare(self.load(rows), save=True)
        saved = pd.read_csv(self.directory / 'run_output_data/aggregated_data_with_reasoning.csv')
        self.assertEqual(saved['label_1__reasoning'].iloc[0],
                         'Summary:\nSummary example\n\nCoT:\nCoT example')

    def test_flattened_and_typed_disagreement(self):
        for field, value in [('theta_index', 2), ('additional_comment', 'changed'),
                             ('rationality_relation_theta_indices', '[4]')]:
            row = exported_row(self.sample[0])
            row['metadata_' + field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'disagrees.*' + field):
                self.load([row])

    def test_missing_required_metadata(self):
        for field in ('variation_id', 'scenario_id', 'theta_index', 'bindingness_id'):
            for typed in (True, False):
                row = exported_row(self.sample[0], typed=typed)
                row.pop('metadata_' + field)
                if typed:
                    metadata = json.loads(row['metadata_json'])
                    metadata.pop(field)
                    row['metadata_json'] = json.dumps(metadata)
                with self.subTest(field=field, typed=typed), self.assertRaisesRegex(ValueError, field):
                    self.load([row])
        row = exported_row(self.sample[0], typed=False)
        row['metadata_variation_id'] = ''
        with self.assertRaisesRegex(ValueError, 'variation_id'):
            self.load([row])

    def test_malformed_metadata_json(self):
        for value in ('', 'null', '[]', '{broken'):
            row = exported_row(self.sample[0])
            row['metadata_json'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'invalid metadata_json'):
                self.load([row])

    def test_mixed_formats_and_empty_union_columns(self):
        legacy = pd.read_csv(HERE / 'fixtures/experiment5_responses.csv', keep_default_na=False).to_dict('records')
        legacy[0]['metadata_theta_index'] = ''
        legacy[0]['metadata_variation_id'] = ''
        self.assertEqual(len(self.load(legacy)), len(legacy))
        with self.assertRaisesRegex(ValueError, 'Mixed|mixed'):
            self.load([exported_row(self.sample[0], typed=False)] + legacy)
        row = exported_row(self.sample[0], typed=False)
        row['metadata_baseline_id'] = 'baseline_neutral'
        with self.assertRaisesRegex(ValueError, 'mixed'):
            self.load([row])

    def test_duplicates_and_cross_model_metadata_conflicts(self):
        row = exported_row(self.sample[0])
        with self.assertRaisesRegex(ValueError, 'Duplicate model/sample'):
            self.load([row, row])
        other = exported_row(self.sample[0], model='model-b')
        self.assertEqual(len(self.load([row, other])), 2)
        metadata = json.loads(other['metadata_json'])
        metadata['context'] = 'conflicting'
        other['metadata_json'] = json.dumps(metadata)
        other['metadata_context'] = 'conflicting'
        with self.assertRaisesRegex(ValueError, 'Conflicting context'):
            self.load([row, other])

    def test_conflicting_nulls_and_lists_within_situation(self):
        for field, value in [('theta_boundary', None), ('rationality_relation_theta_indices', [1])]:
            rows = [exported_row(r) for r in self.sample]
            metadata = json.loads(rows[1]['metadata_json'])
            metadata[field] = value
            rows[1]['metadata_json'] = json.dumps(metadata)
            rows[1]['metadata_' + field] = json.dumps(value) if isinstance(value, list) else value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Conflicting ' + field):
                self.load(rows)

    def test_preparation_rechecks_conflicts_before_writing(self):
        df = self.load([exported_row(r) for r in self.sample])
        df.loc[df.index[1], 'context'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Conflicting context'):
            self.prepare(df, save=True)
        self.assertFalse((self.directory / 'run_output_data').exists())

    def test_experiment5_reference(self):
        df = load_csv_data(HERE / 'fixtures/experiment5_responses.csv')
        result = self.prepare(df)
        expected = json.loads((HERE / 'fixtures/experiment5_expected.json').read_text())
        self.assertEqual(len(result), len(expected))
        for actual, reference in zip(result.to_dict('records'), expected):
            for key, value in reference.items():
                if value is None:
                    self.assertTrue(pd.isna(actual[key]), key)
                else:
                    self.assertEqual(actual[key], value, key)
        self.assertEqual(set(result) - set(expected[0]), {'role', 'stakes', 'baseline_type'})
