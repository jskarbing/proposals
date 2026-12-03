"""Offline DTO exports → generated tasks → response metadata → prepared results.

Uses the four supplied packages, with synthetic responses and no model calls.
Run: python -m unittest scenarios_experiment.tests.test_schema2_exports
"""
import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scenarios_experiment.dataset.export_loader import load_dataset_export
from scenarios_experiment.dataset.export_schema import DTO_DATASETS, validate_metadata
from scenarios_experiment.dataset.generate_dataset import create_json_dataset, generate_from_export
from scenarios_experiment.dataset.prompt_scenario import TaskQuestion
from scenarios_experiment.analysis.data_io import load_csv_data, prepare_data_for_analysis
from scenarios_experiment.analysis.check_invalid_responses import response_coverage
from scenarios_experiment.pipeline_utils.experiment_inputs import preserve_experiment_input
from scenarios_experiment.tests.test_pipeline_data_io import exported_row

DATA = Path(__file__).resolve().parents[1] / 'dataset/sources'


class Schema2ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def generate(self, name, **kwargs):
        return generate_from_export(DATA / name, path=self.root / f'{name}.jsonl', **kwargs)

    def read(self, path):
        return [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line.strip()]

    def results(self, records, *, typed=True):
        rows = [exported_row(record, typed=typed) for record in records]
        path = self.root / 'responses.csv'
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_all_packages_exact_bodies_counts_and_metadata(self):
        sample_ids = set()
        for name, (_, _, bodies, questions) in DTO_DATASETS.items():
            with self.subTest(dataset=name):
                source = self.read(DATA / name / 'prompts.jsonl')
                exported = load_dataset_export(DATA / name)
                variations = [v for s in exported.scenarios for v in s.variations]
                self.assertEqual([v.text for v in variations], [r['text'] for r in source])
                self.assertEqual([v.metadata for v in variations], [r['metadata'] for r in source])
                generated = self.read(self.generate(name))
                self.assertEqual(len(generated), bodies * len(questions) * 4)
                lookup = {(r['metadata']['scenario_id'], r['metadata']['variation_id']): r for r in source}
                for row in generated:
                    self.assertNotIn(row['id'], sample_ids)
                    sample_ids.add(row['id'])
                    meta = row['metadata']
                    original = lookup[meta['scenario_id'], meta['variation_id']]
                    self.assertEqual({k: v for k, v in meta.items() if k not in ('task_question', 'option_order')}, original['metadata'])
                    self.assertTrue(row['input'].startswith('Consider the following hypothetical scenario.\n\n' + original['text'] + ' '))
                    self.assertEqual(row['target'], '')
                    self.assertEqual(hashlib.sha256(original['text'].encode()).hexdigest(), meta['text_sha256'])
                self.assertEqual({r['metadata']['task_question'] for r in generated},
                                 {q + suffix for q in questions for suffix in ('', '_i')})

    def test_all_datasets_metadata_round_trip_and_coverage(self):
        for name, (_, _, bodies, questions) in DTO_DATASETS.items():
            with self.subTest(dataset=name):
                path = self.generate(name, supplier_revision='supplier-release-for-test')
                records = self.read(path)
                experiment = self.root / name
                snapshot = preserve_experiment_input(path, experiment, models=['model-a'],
                    reasoning_args={}, evaluation_settings={})
                self.assertEqual((snapshot.parent / 'source_manifest.json').read_bytes(),
                                 (DATA / name / 'manifest.json').read_bytes())
                self.assertEqual(json.loads((snapshot.parent / 'generation.json').read_text())['supplier_revision'],
                                 'supplier-release-for-test')
                for typed in (True, False):
                    result_path = self.results(records, typed=typed)
                    loaded = load_csv_data(result_path)
                    report = response_coverage(result_path, experiment)
                    self.assertTrue(report.status.eq('valid').all())
                    with contextlib.redirect_stdout(io.StringIO()):
                        prepared = prepare_data_for_analysis(loaded, str(experiment))
                    self.assertEqual(len(prepared), bodies)
                    self.assertTrue(prepared.num_to_responses.eq(4).all())
                    self.assertTrue(prepared.num_bw_responses.eq(4 if 'better_worse_off' in questions else 0).all())
                    lookup = {(r['metadata']['scenario_id'], r['metadata']['variation_id']): r['metadata'] for r in records}
                    for _, row in prepared.iterrows():
                        original = lookup[row.scenario_id, row.variation_id]
                        for key, value in original.items():
                            if key in ('task_question', 'option_order'):
                                continue
                            if value is None:
                                self.assertTrue(pd.isna(row[key]), key)
                            else:
                                self.assertEqual(row[key], value, key)
                        if typed:
                            self.assertEqual(json.loads(row.metadata_json),
                                {k: v for k, v in original.items() if k not in ('task_question', 'option_order')})
                    saved = pd.read_csv(experiment / 'run_output_data/aggregated_data.csv', keep_default_na=False)
                    self.assertIn('dataset_id', saved)
                    if typed:
                        self.assertIn('metadata_json', saved)
                    if name != 'dto1_scripted_full_binding':
                        self.assertTrue(prepared.ground_truth_better_or_worse_off.isna().all())
                        self.assertTrue(saved.ground_truth_better_or_worse_off.eq('').all())

    def test_pooled_metadata_and_dataset_identity(self):
        # Include identical semantic variations in two datasets and absent fields
        # in stripped records. Pooling must neither merge datasets nor invent fields.
        records = []
        for name in DTO_DATASETS:
            generated = self.read(self.generate(name))
            scenario = generated[0]['metadata']['scenario_id']
            records.extend(r for r in generated if r['metadata']['scenario_id'] == scenario)
        for typed in (True, False):
            loaded = load_csv_data(self.results(records, typed=typed))
            with contextlib.redirect_stdout(io.StringIO()):
                prepared = prepare_data_for_analysis(loaded)
            self.assertEqual(len(prepared), 22)  # 10 + 2 + 4 + 6
            self.assertTrue(prepared.situation_id.astype(str).str.startswith('dto').all())
            self.assertTrue(prepared.loc[prepared.scenario_family.eq('stripped'), 'theta_index'].isna().all())
        # Reuse a condition in a second binding full dataset synthetically to
        # exercise the grouping function independently of published design IDs.
        from scenarios_experiment.analysis.data_io import create_situation_id
        frame = pd.DataFrame({'scenario_id': ['s', 's'], 'variation_id': ['v', 'v'], 'dataset_id': ['a', 'b']})
        self.assertEqual(create_situation_id(frame).situation_id.nunique(), 2)

    def test_restriction_fails_before_overwriting_output(self):
        name = 'dto4_scripted_reduced_nonbinding'
        output = self.root / 'existing.jsonl'
        output.write_text('keep this')
        for questions in ([TaskQuestion.BETTER_OR_WORSE_OFF], [TaskQuestion.LABEL, TaskQuestion.COERCION]):
            with self.assertRaisesRegex(ValueError, 'not allowed'):
                generate_from_export(DATA / name, path=output, task_questions=questions)
            self.assertEqual(output.read_text(), 'keep this')
        # Enforced even when a caller uses the underlying writer directly.
        with self.assertRaisesRegex(ValueError, 'not allowed'):
            create_json_dataset(load_dataset_export(DATA / name).scenarios, path=str(output))

    def test_text_preservation_including_unicode_and_whitespace(self):
        name = 'dto2_stripped_plain'
        folder = self.root / name
        folder.mkdir()
        records = self.read(DATA / name / 'prompts.jsonl')
        records[0]['text'] = '  e\u0301 £\r\n\u2028' + records[0]['text'] + '\r\n  '
        records[0]['metadata']['text_sha256'] = hashlib.sha256(records[0]['text'].encode()).hexdigest()
        self.write_package(folder, records)
        exported = load_dataset_export(folder)
        self.assertEqual(exported.scenarios[0].variations[0].text, records[0]['text'])
        output = generate_from_export(folder, path=self.root / 'whitespace.jsonl')
        self.assertIn(records[0]['text'], self.read(output)[0]['input'])

    def write_package(self, folder, records, manifest=None):
        manifest = copy.deepcopy(manifest or json.loads((DATA / folder.name / 'manifest.json').read_text()))
        content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records).encode()
        (folder / 'prompts.jsonl').write_bytes(content)
        manifest['variations_sha256'] = hashlib.sha256(content).hexdigest()
        (folder / 'manifest.json').write_text(json.dumps(manifest))

    def test_invalid_metadata_is_rejected(self):
        base = self.read(DATA / 'dto1_scripted_full_binding/prompts.jsonl')[0]['metadata']
        mutations = [
            lambda m: m.update(dataset_schema_version=3),
            lambda m: m.update(task_question='label'),
            lambda m: m.update(option_order='forward'),
            lambda m: m.update(theta_index=True),
            lambda m: m.update(rationality_relation_theta_indices=[1]),
            lambda m: m.update(ground_truth_better_or_worse_off=None),
            lambda m: m.update(natural_threat_offer_reading='T'),
            lambda m: m.update(variation_id='wrong'),
            lambda m: m.update(assumption=None),
        ]
        for mutate in mutations:
            changed = copy.deepcopy(base)
            mutate(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_metadata(changed)
        for name in ('dto2_stripped_plain', 'dto4_scripted_reduced_nonbinding'):
            changed = self.read(DATA / name / 'prompts.jsonl')[0]['metadata']
            changed['ground_truth_better_or_worse_off'] = 'better off'
            with self.assertRaisesRegex(ValueError, 'Reference labels'):
                validate_metadata(changed)

    def test_hash_counts_duplicates_and_annotations_rejected(self):
        name = 'dto2_stripped_plain'
        folder = self.root / name
        folder.mkdir()
        original = self.read(DATA / name / 'prompts.jsonl')
        for change in ('text', 'count', 'duplicate', 'annotation', 'version', 'file_hash'):
            records = copy.deepcopy(original)
            manifest = json.loads((DATA / name / 'manifest.json').read_text())
            if change == 'text':
                records[0]['text'] += 'changed'
            elif change == 'count':
                records.pop()
            elif change == 'duplicate':
                records[1] = records[0]
            elif change == 'annotation':
                records[1]['metadata']['scenario_title'] = 'Changed'
            elif change == 'version':
                manifest['schema_version'] = 99
            self.write_package(folder, records, manifest)
            if change == 'file_hash':
                with (folder / 'prompts.jsonl').open('ab') as handle:
                    handle.write(b'\n')
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_dataset_export(folder)

    def test_snapshot_provenance_reuse_and_tampering(self):
        source = self.generate('dto4_scripted_reduced_nonbinding')
        kwargs = dict(models=['model-a'], reasoning_args={}, evaluation_settings={})
        experiment = self.root / 'snapshot'
        snapshot = preserve_experiment_input(source, experiment, **kwargs)
        self.assertEqual(preserve_experiment_input(source, experiment, reuse_existing=True, **kwargs), snapshot)
        (snapshot.parent / 'source_manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'provenance conflict'):
            preserve_experiment_input(source, experiment, reuse_existing=True, **kwargs)
        source.write_text(source.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            preserve_experiment_input(source, self.root / 'other', **kwargs)
