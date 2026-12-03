"""Recovery operates on saved logs only and preserves original payloads."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inspect_ai.model import ModelOutput
from scenarios_experiment.scripts.recover_reasoning import recover_reasoning
from scenarios_experiment.pipeline_utils.export_csv_from_logs import SampleReasoning


class RecoverReasoningTests(unittest.TestCase):
    def test_raw_response_and_identifiers_survive_recovery(self):
        raw = {'output': [{'type': 'reasoning', 'encrypted_content': 'opaque',
                           'unknown_field': [1, 2]}]}
        sample = SimpleNamespace(id='selected', epoch=1, uuid='uuid',
            output=ModelOutput.from_content('openai/gpt-6-astra', 'Original answer'),
            events=[SimpleNamespace(event='model', model='openai/gpt-6-astra',
                                    call=SimpleNamespace(response=raw))])
        log = SimpleNamespace(eval=SimpleNamespace(eval_id='eval', model='model'),
                              samples=[sample])
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'recovered.jsonl'
            with patch('scenarios_experiment.scripts.recover_reasoning.read_eval_log', return_value=log):
                self.assertEqual(recover_reasoning(['example.eval'], output, 'selected'), 1)
                record = json.loads(output.read_text())
                self.assertEqual(record['raw_model_responses'][0]['response'], raw)
                self.assertEqual(record['output']['completion'], 'Original answer')
                self.assertEqual(record['id'], 'selected')
                with self.assertRaises(FileExistsError):
                    recover_reasoning(['example.eval'], output)
                missing = Path(folder) / 'missing.jsonl'
                with self.assertRaises(ValueError):
                    recover_reasoning(['example.eval'], missing, 'absent')
                self.assertFalse(missing.exists())

    def test_standard_export_excludes_raw_details(self):
        self.assertNotIn('reasoning_details_json', [column.name for column in SampleReasoning])
