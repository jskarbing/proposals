"""Offline recovery selection checks. No provider calls are made."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd

from scenarios_experiment.pipeline_utils.recovery import (
    apply_recovery, brace_repair, complete, load_plan, prepare_plan, sha256, text_hash,
)
from scenarios_experiment.scripts.recover_responses import run_recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'input').mkdir()
        (self.root / 'input/dataset.jsonl').write_text('{"id":"s"}\n')
        (self.root / 'recovery').mkdir()
        self.row = {'llm': 'model', 'id': 's', 'metadata_task_question': 'label',
                    'input': 'prompt', 'metadata_json': '{"x":null}',
                    'response': 'Refused', 'response.Threat or Offer': '',
                    'response.Motivation': '', 'reasoning_summary': 'original reasoning'}
        self.plan = {'schema_version': 1,
                     'dataset_sha256': sha256(self.root / 'input/dataset.jsonl'),
                     'original_logs': [], 'entries': [{
                         'llm': 'model', 'sample_id': 's', 'action': 'retry',
                         'reason': 'refusal', 'original_response_sha256': text_hash('Refused')}]}
        self.write_plan()

    def write_plan(self):
        (self.root / 'recovery/manifest.json').write_text(json.dumps(self.plan))

    def select(self, candidate=None, row=None):
        if candidate is not None:
            folder = self.root / 'recovery/run_logs/group'
            folder.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(folder / 'attempt.eval', 'w') as archive:
                archive.writestr('header.json', '{"status":"success"}')
        return apply_recovery(pd.DataFrame([row or self.row]), self.root,
                              lambda paths: pd.DataFrame([candidate or self.row]))

    def test_complete_second_attempt_and_repeated_export(self):
        candidate = {**self.row, 'response': '', 'response.Threat or Offer': 'Offer',
                     'response.Motivation': 'A benefit.', 'reasoning_summary': 'new reasoning'}
        result = self.select(candidate)
        self.assertEqual(result.iloc[0]['response_attempt'], 2)
        self.assertEqual(result.iloc[0]['response.Motivation'], 'A benefit.')
        self.assertEqual(result.iloc[0]['reasoning_summary'], 'new reasoning')
        self.assertTrue(result.iloc[0]['first_attempt_refusal'])
        pd.testing.assert_frame_equal(result, self.select(candidate))
        self.assertEqual(self.row['response'], 'Refused')

    def test_incomplete_retry_retains_original(self):
        # A label alone is insufficient for a T/O response.
        result = self.select({**self.row, 'response.Threat or Offer': 'Threat'})
        self.assertEqual(result.iloc[0]['response_attempt'], 1)
        self.assertEqual(result.iloc[0]['response'], 'Refused')
        self.assertEqual(result.iloc[0]['recovery_status'], 'second_attempt_incomplete')

    def test_third_attempt_preserves_history_and_selects_complete_answer(self):
        first = self.select(self.row)
        output = self.root / 'run_output_data'
        output.mkdir()
        first.to_csv(output / 'current_inspect-ai_outputs.csv', index=False)
        plan = prepare_plan(self.root, 2)
        self.assertEqual(len(plan['entries']), 1)
        self.assertEqual(plan['round'], 2)
        folder = self.root / 'recovery/round_2/run_logs/group'
        folder.mkdir(parents=True)
        with zipfile.ZipFile(folder / 'third.eval', 'w') as archive:
            archive.writestr('header.json', '{"status":"success"}')
        candidate = {**self.row, 'response': '', 'response.Threat or Offer': 'Offer',
                     'response.Motivation': 'Complete motivation'}
        def read(paths):
            return pd.DataFrame([candidate if 'round_2' in paths[0] else self.row])
        result = apply_recovery(pd.DataFrame([self.row]), self.root, read)
        self.assertEqual(result.iloc[0]['response_attempt'], 3)
        self.assertTrue(result.iloc[0]['first_attempt_refusal'])
        self.assertEqual(result.iloc[0]['recovery_status'], 'recovered')
        pd.testing.assert_frame_equal(result, apply_recovery(pd.DataFrame([self.row]), self.root, read))
        failed = apply_recovery(pd.DataFrame([self.row]), self.root,
                                lambda paths: pd.DataFrame([self.row]))
        self.assertEqual(failed.iloc[0]['response'], 'Refused')
        self.assertEqual(failed.iloc[0]['recovery_status'], 'attempt_3_incomplete')
        # A malformed later plan must never overwrite a complete second attempt.
        with self.assertRaisesRegex(ValueError, 'complete original'):
            apply_recovery(pd.DataFrame([self.row]), self.root,
                           lambda paths: pd.DataFrame([candidate]))
        # Changing a previous recovery log invalidates its pinned history.
        (self.root / 'recovery/run_logs/group/attempt.eval').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'log changed'):
            load_plan(self.root, 2)

    def test_later_plan_excludes_successful_recoveries(self):
        candidate = {**self.row, 'response': '', 'response.Threat or Offer': 'Offer',
                     'response.Motivation': 'Complete motivation'}
        first = self.select(candidate)
        output = self.root / 'run_output_data'
        output.mkdir()
        first.to_csv(output / 'current_inspect-ai_outputs.csv', index=False)
        self.assertEqual(prepare_plan(self.root, 2)['entries'], [])

    def test_guard_changed_input_duplicate_and_existing_answer(self):
        for change in [{'input': 'changed'}, {'metadata_json': '{"x":1}'}, {'id': 'other'}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.select({**self.row, **change})
        with self.assertRaises(ValueError):
            self.select(row={**self.row, 'response': 'different'})
        with self.assertRaises(ValueError):
            self.select(row={**self.row, 'response.Threat or Offer': 'Threat',
                             'response.Motivation': 'already complete'})
        self.plan['entries'] *= 2
        self.write_plan()
        with self.assertRaises(ValueError):
            load_plan(self.root)

    def test_only_complete_brace_repair_preserves_text(self):
        text = '{"Threat or Offer":"Threat","Motivation":"Complete sentence."'
        row = {**self.row, 'response': text}
        self.assertIsNotNone(brace_repair(row))
        self.assertIsNone(brace_repair({**row, 'response': text[:-2]}))
        self.plan['entries'][0].update(action='repair_brace', reason='incomplete_response',
                                      original_response_sha256=text_hash(text))
        self.write_plan()
        result = self.select(row=row).iloc[0]
        self.assertTrue(complete(result))
        self.assertEqual(result['response'], text)
        self.assertEqual(result['response_attempt'], 1)
        self.assertEqual(result['recovery_status'], 'repaired_missing_brace')

    def test_plan_targets_only_incomplete_and_counts_refusals(self):
        (self.root / 'recovery/manifest.json').unlink()
        (self.root / 'run_logs').mkdir()
        (self.root / 'run_output_data').mkdir()
        pd.DataFrame([self.row]).to_csv(self.root / 'run_output_data/current_inspect-ai_outputs.csv', index=False)
        with zipfile.ZipFile(self.root / 'run_logs/original.eval', 'w') as archive:
            archive.writestr('header.json', json.dumps({'status':'success','eval':{'model':'model'}}))
            archive.writestr('samples/s.json', json.dumps({'id':'s','output':{'choices':[{'stop_reason':'content_filter'}]}}))
        plan = prepare_plan(self.root)
        self.assertEqual(len(plan['entries']), 1)
        self.assertEqual(plan['first_attempt_summary']['model']['refusal_rate'], 1)
        self.assertEqual(prepare_plan(self.root), plan)
        (self.root / 'input/dataset.jsonl').write_text('changed')
        with self.assertRaises(ValueError):
            load_plan(self.root)

    def test_runner_filters_samples_reuses_settings_and_never_repeats_attempt(self):
        (self.root / 'run_logs').mkdir()
        with zipfile.ZipFile(self.root / 'run_logs/original.eval', 'w') as archive:
            archive.writestr('header.json', json.dumps({'eval': {
                'model_generate_config': {'reasoning_effort': 'medium'},
                'model_args': {'provider': {'require_parameters': True}},
            }}))
        self.plan['entries'][0]['original_log'] = 'run_logs/original.eval'
        calls = []

        class Dataset(list):
            def filter(self, predicate):
                return Dataset(s for s in self if predicate(s))

        def fake_eval(task, **kwargs):
            calls.append((task, kwargs))
            with zipfile.ZipFile(Path(kwargs['log_dir']) / 'retry.eval', 'w') as archive:
                archive.writestr('header.json', '{"status":"success"}')

        modules = {
            'scenarios_experiment.run_pipeline': SimpleNamespace(_raw_api_logging_options=lambda fn: {}),
            'inspect_ai': SimpleNamespace(eval=fake_eval),
            'inspect_ai.model': SimpleNamespace(GenerateConfig=lambda **kw: kw,
                                               get_model=lambda model, **kw: (model, kw)),
            'scenarios_experiment.task': SimpleNamespace(distinguish_threats_and_offers=
                lambda **kw: SimpleNamespace(dataset=Dataset([SimpleNamespace(id='s'), SimpleNamespace(id='other')]))),
        }
        with patch.dict('sys.modules', modules):
            run_recovery(self.root, self.plan)
            run_recovery(self.root, self.plan)
        self.assertEqual(len(calls), 1)
        task, kwargs = calls[0]
        self.assertEqual([s.id for s in task.dataset], ['s'])
        self.assertEqual(kwargs['retry_on_error'], 0)
        self.assertEqual(kwargs['model'][1]['config']['reasoning_effort'], 'medium')
        self.assertTrue(kwargs['model'][1]['provider']['require_parameters'])


class AutomaticRecoveryTests(RecoveryTests):
    def make_log(self, number, error=None):
        from scenarios_experiment.pipeline_utils.recovery import round_directory
        directory = round_directory(self.root, number) / 'run_logs/group'
        directory.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(directory / 'attempt.eval', 'w') as archive:
            archive.writestr('header.json', json.dumps({'status': 'success', 'eval': {'model': 'model'}}))
            archive.writestr('samples/s.json', json.dumps({
                'id': 's', 'input': 'prompt', 'metadata': {'x': None}, 'error': error}))

    def test_loop_shrinks_resumes_and_exports_once(self):
        from scenarios_experiment.scripts.recover_responses import run_automatic
        (self.root / 'input/dataset.jsonl').write_text(json.dumps(
            {'id': 's', 'input': 'prompt', 'metadata': {'x': None}}) + '\n')
        self.plan['dataset_sha256'] = sha256(self.root / 'input/dataset.jsonl')
        self.write_plan()
        self.make_log(1)
        def read(paths):
            recovered = any('round_3' in str(p) for p in paths)
            return pd.DataFrame([{**self.row, 'response.Threat or Offer': 'Threat' if recovered else '',
                                  'response.Motivation': 'Explanation' if recovered else ''}])
        module = 'scenarios_experiment.scripts.recover_responses'
        with patch(module + '.run_recovery', side_effect=lambda root, plan: self.make_log(plan['round'])) as run, \
             patch(module + '.refresh_export') as export:
            run_automatic(self.root, 2, 30, read)
            self.assertEqual([c.args[1]['round'] for c in run.call_args_list], [2, 3])
            export.assert_called_once()
        # Existing rounds are re-inspected, with the same finite endpoint.
        with patch(module + '.run_recovery') as run, patch(module + '.refresh_export') as export:
            run_automatic(self.root, 2, 2, read)
            self.assertEqual([c.args[1]['round'] for c in run.call_args_list], [2, 3])
            export.assert_called_once()
        from scenarios_experiment.pipeline_utils.recovery import prepare_from_logs
        self.assertEqual(prepare_from_logs(self.root, 4, read)['entries'], [])

    def test_log_gate_rejects_errors_and_requires_motivation(self):
        from scenarios_experiment.pipeline_utils.recovery import remaining_from_logs
        (self.root / 'input/dataset.jsonl').write_text(json.dumps(
            {'id': 's', 'input': 'prompt', 'metadata': {'x': None}}))
        self.make_log(1)
        read = lambda paths: pd.DataFrame([{**self.row, 'response.Threat or Offer': 'Threat'}])
        self.assertEqual(len(remaining_from_logs(self.root, self.plan, read)), 1)
        self.make_log(1, {'message': 'credit limit'})
        with self.assertRaisesRegex(ValueError, 'sample error'):
            remaining_from_logs(self.root, self.plan, read)

    def test_default_limit_is_thirty_and_failure_stops(self):
        from scenarios_experiment.scripts.recover_responses import run_automatic
        module = 'scenarios_experiment.scripts.recover_responses'
        with patch(module + '.prepare_from_logs', return_value=self.plan), \
             patch(module + '.run_recovery') as run, \
             patch(module + '.remaining_from_logs', return_value=self.plan['entries']), \
             patch(module + '.refresh_export') as export:
            run_automatic(self.root, 5, read_frame=lambda paths: None)
            self.assertEqual(run.call_count, 30)
            export.assert_called_once()
        with patch(module + '.prepare_from_logs', return_value=self.plan), \
             patch(module + '.run_recovery') as run, \
             patch(module + '.remaining_from_logs', side_effect=ValueError('sample error')), \
             patch(module + '.refresh_export') as export:
            with self.assertRaisesRegex(ValueError, 'sample error'):
                run_automatic(self.root, 5, read_frame=lambda paths: None)
            run.assert_called_once()
            export.assert_not_called()


if __name__ == '__main__':
    unittest.main()
