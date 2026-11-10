"""Retrospective annotations, record filtering and historical recovery scope."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from scenarios_experiment.tests.helpers import require_lfs_contents
from unittest.mock import patch

from scenarios_experiment.analysis import result_metadata

from scenarios_experiment.scripts.augment_output import add_scenario_properties_to_output_file
from scenarios_experiment.scripts.sample_records import sample_records
from scenarios_experiment.scripts.recover_dataset import recover_dataset
from scenarios_experiment.tests.test_pipeline_data_io import HERE, DATASET, exported_row


class DataUtilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'scenarios.json'
        self.source.write_text(json.dumps([{'scenario_id': 'example', 'stakes': 'High', 'additional_comment': ''}]))
        self.responses = self.root / 'responses.csv'
        self.output = self.root / 'augmented.csv'
        self.rows = [{'id': 'one', 'metadata_scenario_id': 'example', 'response': 'NA',
                      'metadata_json': json.dumps({'scenario_id': 'example'})}]
        self.write_rows()

    def write_rows(self):
        with self.responses.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in self.rows for k in r)))
            writer.writeheader()
            writer.writerows(self.rows)

    def augment(self, columns=None):
        return add_scenario_properties_to_output_file(self.source, self.responses,
            columns or ['stakes'], augmented_csv_path=self.output)

    def test_json_annotations_preserve_original_and_typed_metadata(self):
        original = self.responses.read_bytes()
        self.augment(['stakes', 'additional_comment'])
        with self.output.open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row['metadata_stakes'], 'High')
        self.assertEqual(row['metadata_additional_comment'], '')
        self.assertEqual(row['response'], 'NA')
        self.assertEqual(json.loads(row['metadata_json']), {
            'scenario_id': 'example', 'stakes': 'High', 'additional_comment': ''})
        self.assertEqual(self.responses.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            self.augment()

    def test_csv_source_and_flat_only_results(self):
        self.rows = [{'metadata_scenario_id': 'blockade', 'id': 'one'}]
        self.write_rows()
        add_scenario_properties_to_output_file(HERE.parent / 'dataset/24_scenarios_and_variations.csv',
            self.responses, ['stakes', 'role', 'baseline_type'], augmented_csv_path=self.output)
        with self.output.open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row['metadata_role'], 'Advisor')
        self.assertEqual(row['metadata_stakes'], 'High')
        self.assertNotIn('metadata_json', row)

    def test_invalid_sources_and_variation_properties_fail_before_writing(self):
        for records, columns in [
            ([{'scenario_id': 'example', 'stakes': 'High'}] * 2, ['stakes']),
            ([{'scenario_id': 'other', 'stakes': 'High'}], ['stakes']),
            ([{'scenario_id': 'example'}], ['stakes']),
            ([{'scenario_id': 'example', 'theta_index': 1}], ['theta_index']),
            ([{'scenario_id': 'example', 'is_threat': True}], ['is_threat']),
            ([{'scenario_id': 'example', 'undeclared_property': 'value'}], ['undeclared_property']),
        ]:
            self.source.write_text(json.dumps(records))
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.augment(columns)
            self.assertFalse(self.output.exists())

    def test_collisions_and_invalid_typed_metadata_fail(self):
        variants = [
            {'metadata_stakes': ''},
            {'metadata_json': json.dumps({'scenario_id': 'example', 'stakes': 'High'})},
            {'metadata_json': json.dumps({'scenario_id': 'other'})},
            {'metadata_json': 'broken'},
        ]
        original = self.rows[0].copy()
        for additions in variants:
            self.rows = [original | additions]
            self.write_rows()
            with self.subTest(additions=additions), self.assertRaises(ValueError):
                self.augment()
            self.assertFalse(self.output.exists())

    def test_sampling_and_missing_columns(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            sample_records(self.responses, {'metadata_scenario_id': 'example'}, ['id'], 10)
        self.assertIn('id: one', output.getvalue())
        for filters, columns in [({'absent': 1}, ['id']), ({'metadata_scenario_id': 'no-match'}, ['absent'])]:
            with self.assertRaisesRegex(ValueError, 'Requested columns not found'):
                sample_records(self.responses, filters, columns, 1)
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            sample_records(self.responses, {}, [], 0)

    def test_new_format_recovery_is_rejected(self):
        require_lfs_contents(DATASET)
        with DATASET.open() as handle:
            record = json.loads(next(handle))
        for typed in (True, False):
            self.rows = [exported_row(record, typed=typed)]
            self.write_rows()
            with self.assertRaisesRegex(ValueError, 'historical CSV-source results only'):
                recover_dataset(self.responses)

    def test_experiment5_recovery_unchanged(self):
        with (HERE / 'fixtures/experiment5_responses.csv').open() as handle:
            self.rows = list(csv.DictReader(handle))
        for row in self.rows:
            row.update(input='user:\nHistorical prompt\n', target='')
        self.write_rows()
        records = recover_dataset(self.responses)
        self.assertEqual(len(records), len(self.rows))
        self.assertEqual({r['input'] for r in records}, {'Historical prompt\n' + ' ' * 16})
        self.assertTrue(all('baseline_id' in r['metadata'] for r in records))

    def test_augmented_json_results_can_be_loaded_for_preparation(self):
        from scenarios_experiment.analysis.data_io import load_csv_data
        require_lfs_contents(DATASET)
        with DATASET.open() as handle:
            record = json.loads(next(handle))
        self.rows = [exported_row(record)]
        self.rows[0].pop('metadata_additional_comment')
        metadata = json.loads(self.rows[0]['metadata_json'])
        metadata.pop('additional_comment')
        self.rows[0]['metadata_json'] = json.dumps(metadata)
        self.write_rows()
        add_scenario_properties_to_output_file(HERE.parent / 'dataset/inspection/scenarios_extracted.json',
            self.responses, ['additional_comment'], augmented_csv_path=self.output)
        loaded = load_csv_data(self.output)
        self.assertEqual(loaded.additional_comment.iloc[0], record['metadata']['additional_comment'])

    def test_recovery_requires_historical_baseline(self):
        base = {'id': 'example_1_1_1', 'input': 'user:\nPrompt\n', 'target': '',
                'metadata_scenario_id': 'example'}
        for baseline in (None, '', '   '):
            self.rows = [base.copy()]
            if baseline is not None:
                self.rows[0]['metadata_baseline_id'] = baseline
            self.write_rows()
            with self.subTest(baseline=baseline), self.assertRaisesRegex(ValueError, 'populated metadata_baseline_id'):
                recover_dataset(self.responses)

    def test_recovery_checks_variation_id_in_either_representation(self):
        base = {'id': 'example_1_1_1', 'input': 'user:\nPrompt\n', 'target': '',
                'metadata_scenario_id': 'example', 'metadata_baseline_id': 'baseline_neutral'}
        for fields in ({'metadata_variation_id': 'new-variation'},
                       {'metadata_json': json.dumps({'variation_id': 'new-variation'})}):
            self.rows = [base | fields]
            self.write_rows()
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, 'historical CSV-source results only'):
                recover_dataset(self.responses)
        self.rows = [base | {'metadata_variation_id': '', 'metadata_json': json.dumps({'variation_id': None})}]
        self.write_rows()
        self.assertEqual(recover_dataset(self.responses)[0]['metadata']['baseline_id'], 'baseline_neutral')

    @patch.object(result_metadata, 'SCENARIO_FIELDS', result_metadata.SCENARIO_FIELDS + ('new_category',))
    def test_declared_property_from_csv_survives_legacy_preparation(self):
        from scenarios_experiment.analysis.data_io import load_csv_data, prepare_data_for_analysis
        self.source = self.root / 'scenarios.csv'
        with (HERE / 'fixtures/experiment5_responses.csv').open() as handle:
            self.rows = list(csv.DictReader(handle))
        self.write_rows()
        with self.source.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['Scenario ID', 'new_category'])
            writer.writeheader()
            writer.writerows({'Scenario ID': row['metadata_scenario_id'], 'new_category': 'strategic'}
                             for row in {r['metadata_scenario_id']: r for r in self.rows}.values())
        self.augment(['new_category'])
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = prepare_data_for_analysis(load_csv_data(self.output))
        self.assertTrue((prepared.new_category == 'strategic').all())
