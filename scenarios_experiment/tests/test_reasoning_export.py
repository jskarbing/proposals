"""Offline regression checks for readable and replayable reasoning exports."""
import json
from types import SimpleNamespace
import unittest

import pandas as pd
from inspect_ai._util.content import ContentReasoning

from scenarios_experiment.pipeline_utils.export_csv_from_logs import (
    get_reasoning_str, get_reasoning_summary, get_reasoning_details_json,
)
from scenarios_experiment.analysis.data_io import combine_readable_reasoning


def sample(model, blocks, response=None):
    return SimpleNamespace(
        output=SimpleNamespace(model=model, choices=[SimpleNamespace(
            message=SimpleNamespace(content=blocks))]),
        events=[SimpleNamespace(event='model', model=model,
                                call=SimpleNamespace(response=response))],
    )


class ReasoningExportTests(unittest.TestCase):
    def test_astra_summary_and_encrypted_item_are_preserved_separately(self):
        item = {'type': 'reasoning', 'id': 'rs_example',
                'encrypted_content': 'opaque-payload',
                'summary': [{'type': 'summary_text', 'text': 'Readable summary'}],
                'future_field': {'keep': True}}
        s = sample('openai/gpt-6-astra', [ContentReasoning(
            reasoning='opaque-payload', redacted=True,
            summary='Readable summary', signature='rs_example')],
            {'id': 'resp_example', 'output': [item]})
        self.assertEqual(get_reasoning_str(s), '')
        self.assertEqual(get_reasoning_summary(s), 'Readable summary')
        details = json.loads(get_reasoning_details_json(s))
        self.assertEqual(details['calls'][0]['output'][0]['item'], item)
        self.assertEqual(details['inspect_blocks'][0]['reasoning'], 'opaque-payload')

    def test_known_summary_models_include_historical_readable_blocks(self):
        for name in ('openai/gpt-6-astra', 'openrouter/openai/gpt-5.4',
                     'openrouter/openai/gpt-5.4-mini',
                     'anthropic/claude-fable-5.1', 'anthropic/claude-haiku-4-5-20251001',
                     'google/gemini-3.1-pro-preview', 'google/gemini-3-flash-preview'):
            with self.subTest(model=name):
                s = sample(name, [ContentReasoning(reasoning='First'),
                                  ContentReasoning(reasoning='Second')])
                self.assertEqual(get_reasoning_str(s), '')
                self.assertEqual(get_reasoning_summary(s), 'First\n\nSecond')

    def test_readable_reasoning_and_empty_encrypted_summary(self):
        s = sample('example/reasoner', [ContentReasoning(reasoning='Readable'),
                   ContentReasoning(reasoning='secret', redacted=True)])
        self.assertEqual(get_reasoning_str(s), 'Readable')
        self.assertEqual(get_reasoning_summary(s), '')

    def test_raw_chat_details_survive_without_normalised_blocks(self):
        message = {'reasoning': None, 'reasoning_details': [
            {'type': 'reasoning.encrypted', 'data': 'opaque', 'id': 'r1', 'index': 0}]}
        s = sample('openai/gpt-6-astra', [], {'choices': [{'index': 0, 'message': message}]})
        details = json.loads(get_reasoning_details_json(s))
        self.assertEqual(details['calls'][0]['choices'][0]['message'], message)

    def test_anthropic_signature_and_missing_raw_response(self):
        block = {'type': 'thinking', 'thinking': 'Summary', 'signature': 'signed'}
        s = sample('anthropic/claude-haiku-4-5', [], {'content': [block]})
        self.assertEqual(json.loads(get_reasoning_details_json(s))['calls'][0]['content'][0]['item'], block)
        s.events[0].call = None
        self.assertFalse(json.loads(get_reasoning_details_json(s))['calls'][0]['raw_response_available'])

    def test_combined_text_labels_all_sections_and_ignores_encrypted_data(self):
        row = {'reasoning': 'R', 'reasoning_summary': 'S', 'cot': 'C',
               'reasoning_details_json': 'opaque'}
        self.assertEqual(combine_readable_reasoning(row),
                         'Reasoning:\nR\n\nSummary:\nS\n\nCoT:\nC')
        self.assertEqual(combine_readable_reasoning({'reasoning': 'Old'}, legacy_reasoning=True),
                         'Reasoning/summary (legacy):\nOld')
        self.assertTrue(pd.isna(combine_readable_reasoning({'reasoning_details_json': 'opaque'})))
