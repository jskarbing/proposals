"""Task-aware answer quality, snapshot provenance and missing-sample checks."""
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

from scenarios_experiment.analysis.check_invalid_responses import response_coverage
from scenarios_experiment.analysis.prepare_results import prepare_results
from scenarios_experiment.tests.test_pipeline_data_io import exported_row, DATASET, HERE
from scenarios_experiment.scripts.experiment_inputs import preserve_experiment_input


class ResponseCoverageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        require_lfs_contents(DATASET)
        with DATASET.open() as handle:
            records = [json.loads(line) for line in handle]
        first = records[0]['metadata']
        self.records = [r for r in records if r['metadata']['scenario_id'] == first['scenario_id']
                        and r['metadata']['variation_id'] == first['variation_id']]
        self.rows = [exported_row(record) for record in self.records]
        self.source = self.root / 'source.jsonl'
        self.source.write_text(''.join(json.dumps(r) + '\n' for r in self.records))
        self.experiment = self.root / 'experiment'
        self.snapshot = preserve_experiment_input(self.source, self.experiment,
            models=['model-a', 'model-b'], reasoning_args={}, evaluation_settings={})

    def write(self):
        path = self.root / 'responses.csv'
        keys = list(dict.fromkeys(key for row in self.rows for key in row))
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def test_statuses_and_absent_model(self):
        for index, value in [(0, ''), (1, 'Neither'), (2, None)]:
            key = next(k for k in self.rows[index] if k.startswith('response.'))
            self.rows[index][key] = value
        self.rows[2]['response'] = '{malformed'
        self.rows.pop()
        report = response_coverage(self.write(), self.experiment)
        self.assertEqual(report.status.value_counts().to_dict(), {
            'missing_record': 9, 'valid': 4, 'missing_answer': 1,
            'invalid_label': 1, 'unparseable_answer': 1})
        self.assertTrue(report.attrs['coverage_checked'])
        self.assertEqual(set(report.option_order), {'forward', 'reverse'})

    def test_snapshot_conflicts(self):
        path = self.write()
        self.snapshot.write_text(self.snapshot.read_text().replace('blockade', 'changed'))
        with self.assertRaisesRegex(ValueError, 'provenance manifest'):
            response_coverage(path, self.experiment)

    def test_variation_ground_truth_survives_snapshot_validation_and_preparation(self):
        field = 'ground_truth_better_or_worse_off'
        expected = self.records[0]['metadata'][field]
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = prepare_results(self.write(), self.experiment)
        self.assertEqual(prepared[field].tolist(), [expected])
        for name in ('aggregated_data.csv', 'aggregated_data_with_reasoning.csv'):
            with (self.experiment / 'run_output_data' / name).open() as handle:
                saved = list(csv.DictReader(handle))
            self.assertEqual([row[field] for row in saved], [expected])
        # A consistently changed annotation must still fail against the snapshot.
        for row in self.rows:
            metadata = json.loads(row['metadata_json'])
            metadata[field] = 'better off' if expected == 'worse off' else 'worse off'
            row['metadata_json'] = json.dumps(metadata)
            row['metadata_' + field] = metadata[field]
        with self.assertRaisesRegex(ValueError, 'Snapshot metadata conflict'):
            response_coverage(self.write(), self.experiment)

    def test_unexpected_ids_models_and_prompt(self):
        for key, value, message in [('id', 'unknown', 'Unexpected sample'),
                                    ('llm', 'unknown', 'models'),
                                    ('input', 'changed', 'input conflict')]:
            original = self.rows[0][key]
            self.rows[0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                response_coverage(self.write(), self.experiment)
            self.rows[0][key] = original

    def test_snapshot_metadata_conflict_and_duplicate(self):
        # Change every repetition consistently so only the snapshot catches it.
        for row in self.rows:
            metadata = json.loads(row['metadata_json'])
            metadata['additional_comment'] = 'changed'
            row['metadata_json'] = json.dumps(metadata)
            row['metadata_additional_comment'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Snapshot metadata conflict'):
            response_coverage(self.write(), self.experiment)
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, 'Duplicate model/sample'):
            response_coverage(self.write(), self.experiment)

    def test_preparation_writes_reports_without_snapshot(self):
        with contextlib.redirect_stdout(io.StringIO()):
            data = prepare_results(HERE / 'fixtures/experiment5_responses.csv', self.root / 'legacy')
        self.assertFalse(data.empty)
        output = self.root / 'legacy/run_output_data'
        summary = json.loads((output / 'response_coverage.json').read_text())
        self.assertFalse(summary['coverage_checked'])
        self.assertEqual(summary['status_counts'], {'valid': 64})
        self.assertTrue((output / 'aggregated_data_with_reasoning.csv').is_file())

    def test_provenance_failure_does_not_write_prepared_outputs(self):
        self.rows[0]['id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'Unexpected sample'):
            prepare_results(self.write(), self.experiment)
        self.assertFalse((self.experiment / 'run_output_data').exists())

    def test_literal_na_answer_is_invalid_not_missing(self):
        key = next(k for k in self.rows[0] if k.startswith('response.'))
        self.rows[0][key] = 'NA'
        report = response_coverage(self.write(), self.experiment)
        row = report[(report.llm == 'model-a') & (report.id == self.rows[0]['id'])].iloc[0]
        self.assertEqual(row.status, 'invalid_label')
        self.assertEqual(row.answer, 'NA')

    @patch.object(result_metadata, 'SCENARIO_FIELDS', result_metadata.SCENARIO_FIELDS + ('new_category', 'new_flag', 'new_score'))
    @patch.object(result_metadata, 'JSON_FIELDS', result_metadata.JSON_FIELDS + ('new_category', 'new_flag', 'new_score'))
    def test_declared_scenario_properties_survive_preparation_with_snapshot(self):
        from scenarios_experiment.scripts.augment_output import add_scenario_properties_to_output_file
        original_csv = self.write()
        original_bytes = original_csv.read_bytes()
        snapshot_bytes = self.snapshot.read_bytes()
        manifest = self.snapshot.parent / 'manifest.json'
        manifest_bytes = manifest.read_bytes()
        additions = {'new_category': 'strategic', 'new_flag': True, 'new_score': 2.5}
        new_source = self.root / 'updated_scenarios.json'
        new_source.write_text(json.dumps([
            {'scenario_id': scenario, **additions}
            for scenario in {r['metadata']['scenario_id'] for r in self.records}
        ]))
        augmented = self.root / 'augmented.csv'
        add_scenario_properties_to_output_file(new_source, original_csv, list(additions),
                                               augmented_csv_path=augmented)
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = prepare_results(augmented, self.experiment)
        for key, value in additions.items():
            self.assertEqual(prepared[key].iloc[0], value)
        for name in ('aggregated_data.csv', 'aggregated_data_with_reasoning.csv'):
            with (self.experiment / 'run_output_data' / name).open() as handle:
                self.assertTrue(set(additions) <= set(next(csv.reader(handle))))
        report = response_coverage(augmented, self.experiment)
        self.assertTrue(report.attrs['coverage_checked'])
        self.assertEqual(self.snapshot.read_bytes(), snapshot_bytes)
        self.assertEqual(manifest.read_bytes(), manifest_bytes)
        self.assertEqual(original_csv.read_bytes(), original_bytes)

    @patch.object(result_metadata, 'SCENARIO_FIELDS', result_metadata.SCENARIO_FIELDS + ('new_category',))
    @patch.object(result_metadata, 'JSON_FIELDS', result_metadata.JSON_FIELDS + ('new_category',))
    def test_conflicting_declared_metadata_fails(self):
        for i, row in enumerate(self.rows):
            metadata = json.loads(row['metadata_json'])
            metadata['new_category'] = 'a' if i == 0 else 'b'
            row['metadata_json'] = json.dumps(metadata)
            row['metadata_new_category'] = metadata['new_category']
        with self.assertRaisesRegex(ValueError, 'Conflicting new_category for situation_id'):
            response_coverage(self.write(), self.experiment)

    def test_undeclared_metadata_additions_rejected_with_snapshot(self):
        for typed in (True, False):
            self.rows = [exported_row(r, typed=typed) for r in self.records]
            for row in self.rows:
                row['metadata_undeclared_property'] = 'value'
                if typed:
                    metadata = json.loads(row['metadata_json'])
                    metadata['undeclared_property'] = 'value'
                    row['metadata_json'] = json.dumps(metadata)
            with self.subTest(typed=typed), self.assertRaisesRegex(ValueError, 'Undeclared metadata additions'):
                response_coverage(self.write(), self.experiment)
