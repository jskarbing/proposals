"""Offline checks for JSON answers surrounded by explanatory text."""
import unittest

import pandas as pd

from scenarios_experiment.scripts.export_csv_from_logs import (
    expand_json_col, expand_non_reasoning_cot,
)


class ResponseJsonExportTests(unittest.TestCase):
    def test_plain_and_fenced_answers_are_cleared(self):
        for text in ['{"Answer":"Offer"}', '```json\n{"Answer":"Offer"}\n```']:
            with self.subTest(text=text):
                result = expand_json_col(pd.DataFrame({'response': [text]}))
                self.assertEqual(result.loc[0, 'response.Answer'], 'Offer')
                self.assertTrue(pd.isna(result.loc[0, 'response']))

    def test_prose_and_original_fences_survive_mixed_model_export(self):
        text = ('Reasoning: £120 is greater than £112.50.\n'
                '```json\n{"Better or worse off":"Better off"}\n```')
        frame = pd.DataFrame({'llm': ['openrouter/anthropic/claude-sonnet-4.6',
                                     'openrouter/openai/gpt-4o'],
                              'response': [text, 'Explanation. {"Answer":"Offer"}']})
        result = expand_json_col(expand_non_reasoning_cot(frame))
        self.assertEqual(result.loc[0, 'response.Better or worse off'], 'Better off')
        self.assertEqual(result.loc[0, 'response'], text)

    def test_braces_in_strings_and_nested_objects(self):
        text = 'Explanation. {"Motivation":"A } and {", "detail":{"x":1}} Afterwards.'
        result = expand_json_col(pd.DataFrame({'response': [text]}))
        self.assertEqual(result.loc[0, 'response.Motivation'], 'A } and {')
        self.assertEqual(result.loc[0, 'response.detail.x'], 1)
        self.assertEqual(result.loc[0, 'response'], text)

    def test_ambiguous_malformed_and_non_object_answers_remain_unparsed(self):
        texts = ['First {"Answer":"Offer"} then {"Answer":"Threat"}',
                 'Explanation {"Answer":"Offer"',
                 '{"outer": {"Answer":"Offer"}',
                 '[{"Answer":"Offer"}]', 'No answer.', None]
        result = expand_json_col(pd.DataFrame({'response': texts}))
        self.assertEqual(list(result.columns), ['response'])
        self.assertEqual(result['response'].tolist()[:-1], texts[:-1])
        self.assertTrue(pd.isna(result['response'].iloc[-1]))
