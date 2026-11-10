"""Offline checks for model routing and raw-call logging compatibility."""

import unittest
from unittest.mock import patch

from scenarios_experiment import run_pipeline


class ModelConfigurationTests(unittest.TestCase):
    def test_only_astra_uses_responses_with_existing_reasoning_settings(self):
        names = ['openrouter/openai/gpt-6-astra',
                 'openrouter/anthropic/claude-fable-5.1',
                 'openrouter/anthropic/claude-haiku-4.5',
                 'openrouter/openai/gpt-4o']
        with patch.object(run_pipeline, 'get_model') as get_model:
            run_pipeline._build_models_with_configs(
                names, {'effort': 'medium', 'summary': 'auto'})
        astra, fable, haiku, non_reasoning = get_model.call_args_list
        self.assertTrue(astra.kwargs['responses_api'])
        self.assertFalse(astra.kwargs['responses_store'])
        self.assertEqual(astra.kwargs['config'].reasoning_summary, 'auto')
        self.assertEqual(astra.kwargs['config'].reasoning_effort, 'medium')
        self.assertNotIn('responses_api', fable.kwargs)
        self.assertEqual(fable.kwargs['config'].reasoning_effort, 'medium')
        self.assertNotIn('responses_api', haiku.kwargs)
        self.assertEqual(haiku.kwargs['config'].reasoning_tokens, 10000)
        self.assertIsNone(haiku.kwargs['config'].reasoning_effort)
        self.assertNotIn('provider', astra.kwargs)
        self.assertEqual(fable.kwargs['provider'], run_pipeline.OPENROUTER_PROVIDER_DEFAULTS)
        self.assertEqual(non_reasoning.kwargs,
                         {'provider': run_pipeline.OPENROUTER_PROVIDER_DEFAULTS})

    def test_direct_provider_models_get_no_openrouter_routing(self):
        with patch.object(run_pipeline, 'get_model') as get_model:
            run_pipeline._build_models_with_configs(
                ['anthropic/claude-sonnet-4-6', 'openai/gpt-4o'],
                {'effort': 'medium', 'summary': 'auto'})
        for call in get_model.call_args_list:
            self.assertNotIn('provider', call.kwargs)

    def test_logging_option_only_passed_when_explicitly_supported(self):
        def old_eval(tasks, **kwargs):
            pass

        def old_retry(tasks, log_dir=None):
            pass

        def new_eval_or_retry(tasks, log_model_api=None):
            pass

        self.assertEqual(run_pipeline._raw_api_logging_options(old_eval), {})
        self.assertEqual(run_pipeline._raw_api_logging_options(old_retry), {})
        self.assertEqual(run_pipeline._raw_api_logging_options(new_eval_or_retry),
                         {'log_model_api': True})
