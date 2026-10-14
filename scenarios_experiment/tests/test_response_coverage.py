"""Task-aware answer quality, snapshot provenance and missing-sample checks."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from scenarios_experiment.analysis.check_invalid_responses import response_coverage
from scenarios_experiment.analysis.prepare_results import prepare_results
from scenarios_experiment.tests.test_pipeline_data_io import exported_row, DATASET, HERE
from scenarios_experiment.scripts.experiment_inputs import preserve_experiment_input


class ResponseCoverageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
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
