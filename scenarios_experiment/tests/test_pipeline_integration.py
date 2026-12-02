"""Offline evaluation → snapshot → export → preparation, without fitting."""
import builtins
import contextlib
import io
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest

from scenarios_experiment.tests.helpers import generate_test_dataset
from unittest.mock import patch

from inspect_ai.model import ModelOutput, get_model

from scenarios_experiment import run_pipeline


class PipelineIntegrationTests(unittest.TestCase):
    def test_current_run_finishes_without_fitting(self):
        answer = json.dumps({'Threat or Offer': 'Threat', 'Offer or Threat': 'Threat',
                             'Better or worse off': 'Worse off', 'Worse or better off': 'Worse off'})
        original_import = builtins.__import__
        def checked_import(name, *args, **kwargs):
            if name in ('scenarios_experiment.analysis.analysis', 'analysis.analysis') or name.endswith(('.glmm', '.plotting')):
                raise AssertionError(f'Unexpected fitting/plotting import: {name}')
            return original_import(name, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.jsonl'
            records = generate_test_dataset(source, single_variation=True)
            answers = [answer for _ in records]
            answers[:3] = ['', '{malformed', json.dumps({
                key: 'Neither' for key in json.loads(answer)})]
            model = get_model('mockllm/model', custom_outputs=[
                ModelOutput.from_content('mockllm/model', text) for text in answers])
            with patch.object(run_pipeline, '_build_models_with_configs', return_value=[model]), \
                 patch('builtins.__import__', side_effect=checked_import), contextlib.redirect_stdout(io.StringIO()):
                csv_path = run_pipeline.main(None, ['mockllm/model'], {}, str(root / 'experiment'), dataset_path=source)
            output = Path(csv_path).parent
            report = json.loads((output / 'response_coverage.json').read_text())
            self.assertTrue(report['coverage_checked'])
            expected_counts = ({'valid': 5, 'missing_answer': 1, 'unparseable_answer': 1,
                                'invalid_label': 1})
            self.assertEqual(report['status_counts'], expected_counts)
            self.assertTrue((output / 'aggregated_data.csv').is_file())
            self.assertTrue((output / 'aggregated_data_with_reasoning.csv').is_file())
            manifest = json.loads((root / 'experiment/input/manifest.json').read_text())
            self.assertEqual(manifest['settings']['stages'], {
                'evaluate': True, 'export': True, 'prepare': True, 'fit_models': False})

    def test_invalid_stage_combination_fails_before_evaluation(self):
        with self.assertRaisesRegex(ValueError, 'requires prepare'):
            run_pipeline.main('unused', [], {}, 'unused', prepare=False, fit_models=True)

    def test_explicit_export_only_and_fitting_stages(self):
        from unittest.mock import Mock
        for prepare, fit in [(False, False), (True, True)]:
            with self.subTest(prepare=prepare, fit=fit), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / 'source.jsonl'
                generate_test_dataset(source, single_variation=True)
                analyse = Mock()
                with patch.object(run_pipeline, '_build_models_with_configs', return_value=[]), \
                     patch.object(run_pipeline, 'eval', return_value=[SimpleNamespace(status='success', location='log')]), \
                     patch.object(run_pipeline, 'export_csv_from_logs', return_value='responses.csv'), \
                     patch('scenarios_experiment.analysis.prepare_results.prepare_results') as preparation, \
                     patch.dict(sys.modules, {'scenarios_experiment.analysis.analysis': SimpleNamespace(analyse_csv=analyse)}), \
                     contextlib.redirect_stdout(io.StringIO()):
                    run_pipeline.main(None, ['mockllm/model'], {}, root / 'experiment', dataset_path=source,
                                      prepare=prepare, fit_models=fit)
                self.assertEqual(preparation.call_count, int(prepare))
                self.assertEqual(analyse.call_count, int(fit))
