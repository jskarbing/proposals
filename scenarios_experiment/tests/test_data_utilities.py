"""Record filtering and column validation."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

from scenarios_experiment.scripts.sample_records import sample_records


class DataUtilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.responses = Path(self.temp.name) / 'responses.csv'
        with self.responses.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['id', 'metadata_scenario_id'])
            writer.writeheader()
            writer.writerow({'id': 'one', 'metadata_scenario_id': 'example'})

    def test_sampling_and_missing_columns(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            sample_records(self.responses, {'metadata_scenario_id': 'example'}, ['id'], 10)
        self.assertIn('id: one', output.getvalue())
        for filters, columns in [({'absent': 1}, ['id']), ({'metadata_scenario_id': 'no-match'}, ['absent'])]:
            with self.assertRaisesRegex(ValueError, 'Requested columns not found'):
                sample_records(self.responses, filters, columns, 1)
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            sample_records(self.responses, {}, [], 0)
