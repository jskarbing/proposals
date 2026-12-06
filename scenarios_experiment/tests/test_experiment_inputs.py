"""Experiment input provenance and the runner's snapshot boundary."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scenarios_experiment.pipeline_utils.experiment_inputs import preserve_experiment_input
from scenarios_experiment.task import distinguish_threats_and_offers


class ExperimentInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.jsonl'
        self.original = (json.dumps({'id': 'one', 'input': 'Original £ prompt  ', 'target': '',
                                   'metadata': {'scenario_id': 'example', 'task_question': 'label'}}) + '\n').encode()
        self.source.write_bytes(self.original)
        self.experiment = self.root / 'experiment'
        self.settings = dict(models=['mockllm/model'], reasoning_args={'effort': 'medium'},
                             evaluation_settings={'max_retries': 2})

    def preserve(self, **kwargs):
        return preserve_experiment_input(self.source, self.experiment, **self.settings, **kwargs)

    def test_exact_bytes_manifest_and_task_input(self):
        snapshot = self.preserve()
        self.assertEqual(snapshot.read_bytes(), self.original)
        manifest = json.loads((snapshot.parent / 'manifest.json').read_text())
        self.assertEqual(manifest['dataset']['sha256'], hashlib.sha256(self.original).hexdigest())
        self.assertEqual(manifest['dataset']['record_count'], 1)
        self.assertEqual(manifest['dataset']['size_bytes'], len(self.original))
        self.assertEqual(manifest['dataset']['path'], 'input/dataset.jsonl')
        self.assertIsNone(manifest['settings']['generation'])
        self.assertEqual(manifest['observed']['task_question_counts'], {'label': 1})
        self.source.write_text('changed original')
        task = distinguish_threats_and_offers(dataset_path=str(snapshot))
        self.assertEqual(task.dataset[0].input, 'Original £ prompt  ')

    def test_reuse_is_explicit_and_preserves_manifest(self):
        snapshot = self.preserve()
        original_manifest = (snapshot.parent / 'manifest.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.preserve()
        self.assertEqual(self.preserve(reuse_existing=True), snapshot)
        self.assertEqual((snapshot.parent / 'manifest.json').read_bytes(), original_manifest)

    def test_conflicting_input_and_settings_are_rejected(self):
        snapshot = self.preserve()
        self.source.write_bytes(self.original.replace(b'Original', b'Changed'))
        with self.assertRaisesRegex(ValueError, 'Dataset conflict'):
            self.preserve(reuse_existing=True)
        self.source.write_bytes(self.original)
        self.settings['models'] = ['another-model']
        with self.assertRaisesRegex(ValueError, 'settings conflict'):
            self.preserve(reuse_existing=True)
        self.assertEqual(snapshot.read_bytes(), self.original)

    def test_tampered_snapshot_is_rejected(self):
        snapshot = self.preserve()
        snapshot.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Dataset conflict'):
            self.preserve(reuse_existing=True)

    def test_experiment_outputs_are_ignored_without_lfs(self):
        paths = ['scenarios_experiment/experiments/example/input/dataset.jsonl',
                 'scenarios_experiment/experiments/example/input/manifest.json',
                 'scenarios_experiment/experiments/example/results/model.pkl',
                 'diplomacy_experiment/experiments/example/results/posterior.nc']
        source = 'scenarios_experiment/dataset/sources/dto1_scripted_full_binding/prompts.jsonl'
        output = subprocess.check_output(
            ['git', 'check-attr', 'filter', '--', *paths, source], text=True)
        self.assertNotIn(': filter: lfs', output)
        ignored = subprocess.check_output(
            ['git', 'check-ignore', '--no-index', '--', *paths], text=True)
        self.assertEqual(set(ignored.splitlines()), set(paths))

    def test_runner_evaluates_snapshot_before_analysis(self):
        from scenarios_experiment import run_pipeline
        log = SimpleNamespace(status='success', location='mock-log')
        def fake_eval(tasks, **kwargs):
            self.source.write_text('changed after snapshot')
            self.assertEqual(tasks[0].dataset[0].input, 'Original £ prompt  ')
            return [log]
        # Stop after export, keeping model fitting outside this test's scope.
        with patch.object(run_pipeline, '_build_models_with_configs', return_value=['mock']), \
             patch.object(run_pipeline, 'eval', side_effect=fake_eval), \
             patch.object(run_pipeline, 'export_csv_from_logs', side_effect=RuntimeError('stop after evaluation')):
            with self.assertRaisesRegex(RuntimeError, 'stop after evaluation'):
                run_pipeline.main(None, ['mockllm/model'], {'effort': 'medium'}, str(self.experiment), dataset_path=str(self.source))
        self.assertEqual((self.experiment / 'input/dataset.jsonl').read_bytes(), self.original)
