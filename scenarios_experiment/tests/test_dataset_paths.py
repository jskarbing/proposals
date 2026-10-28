"""Dataset layout and legacy lookup checks, without Inspect or model calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scenarios_experiment.dataset import paths
from scenarios_experiment.dataset.generate_dataset import generate_from_export, main
from scenarios_experiment.scripts import experiment_inputs


class DatasetPathTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_new_layout_precedes_legacy_and_explicit_path_wins(self):
        legacy = self.root / 'datasets/example.jsonl'
        legacy.parent.mkdir()
        legacy.write_text('legacy')
        current = self.root / 'generated/example/dataset.jsonl'
        with patch.object(paths, 'GENERATED_ROOT', self.root / 'generated'), \
             patch.object(experiment_inputs, 'DATASET_ROOT', self.root):
            self.assertEqual(experiment_inputs.resolve_dataset_path('example'), legacy)
            current.parent.mkdir(parents=True)
            current.write_text('current')
            self.assertEqual(experiment_inputs.resolve_dataset_path('example'), current)
            self.assertEqual(experiment_inputs.resolve_dataset_path(dataset_path=legacy), legacy)
            with self.assertRaises(FileNotFoundError):
                experiment_inputs.resolve_dataset_path('missing')

    def test_default_generation_and_snapshot_provenance(self):
        name = 'dto4_scripted_reduced_nonbinding'
        with patch.object(paths, 'GENERATED_ROOT', self.root / 'generated'):
            output = generate_from_export(paths.SOURCE_ROOT / name)
            self.assertEqual(output, self.root / 'generated' / name / 'dataset.jsonl')
            self.assertEqual(experiment_inputs.resolve_dataset_path(name), output)
        recipe = json.loads(output.with_suffix('.generation.json').read_text())
        self.assertEqual(recipe['supplier_manifest'], 'dataset.source_manifest.json')
        snapshot = experiment_inputs.preserve_experiment_input(
            output, self.root / 'experiment', models=['test-model'],
            reasoning_args={}, evaluation_settings={})
        self.assertEqual(snapshot.read_bytes(), output.read_bytes())
        self.assertEqual((snapshot.parent / 'source_manifest.json').read_bytes(),
                         (paths.SOURCE_ROOT / name / 'manifest.json').read_bytes())

    def test_cli_output_root_contains_dataset_folders(self):
        with patch('sys.argv', ['generate_dataset', '--all', '--output-dir', str(self.root)]):
            main()
        expected_counts = {
            'dto1_scripted_full_binding': 2000,
            'dto2_stripped_plain': 400,
            'dto3_stripped_stated_welfare': 400,
            'dto4_scripted_reduced_nonbinding': 600,
        }
        for name, count in expected_counts.items():
            folder = self.root / name
            self.assertEqual(len((folder / 'dataset.jsonl').read_text().splitlines()), count)
            self.assertEqual({p.name for p in folder.iterdir()}, {
                'dataset.jsonl', 'dataset.generation.json', 'dataset.source_manifest.json'})
