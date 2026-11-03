"""Offline checks of annotation, resumption and human-label evaluation."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from anthropic import Anthropic

import annotate


class AnnotationTests(unittest.TestCase):
    def test_openrouter_capability_checks_and_strict_routing(self):
        entry = SimpleNamespace(id='openai/example', model_dump=lambda: {
            'supported_parameters': ['structured_outputs', 'reasoning']})
        client = SimpleNamespace(models=SimpleNamespace(list=Mock(return_value=SimpleNamespace(data=[entry]))),
                                 responses=SimpleNamespace(create=Mock()))
        annotate.check_openrouter_model(client, 'openai/example', 'low')
        annotate.call_openrouter(client, model='openai/example', prompt='Classify.',
                                 motivation='Text', schema=annotate.SCHEMA, effort='low', max_tokens=2048)
        request = client.responses.create.call_args.kwargs
        self.assertEqual(request['extra_body'], {'provider': {
            'require_parameters': True, 'only': ['openai'], 'allow_fallbacks': False}})
        self.assertEqual(annotate.openrouter_routing('anthropic/claude-opus-5-5'),
                         {'require_parameters': True})
        self.assertEqual(request['text']['format']['schema'], annotate.SCHEMA)
        self.assertEqual(request['reasoning'], {'effort': 'low'})
        client.responses.create.reset_mock()
        with self.assertRaisesRegex(ValueError, 'not found'):
            annotate.check_openrouter_model(client, 'unknown/model', 'low')
        entry.model_dump = lambda: {'supported_parameters': ['response_format']}
        with self.assertRaisesRegex(ValueError, 'structured JSON'):
            annotate.check_openrouter_model(client, 'openai/example', 'low')
        entry.model_dump = lambda: {'supported_parameters': ['structured_outputs']}
        with self.assertRaisesRegex(ValueError, '--effort omit'):
            annotate.check_openrouter_model(client, 'openai/example', 'low')
        annotate.check_openrouter_model(client, 'openai/example', 'omit')
        client.responses.create.assert_not_called()
        annotate.call_openrouter(client, model='openai/example', prompt='Classify.',
                                 motivation='Text', schema=annotate.SCHEMA, effort='omit', max_tokens=2048)
        self.assertNotIn('reasoning', client.responses.create.call_args.kwargs)

    def test_reported_and_unknown_costs(self):
        self.assertEqual(annotate.cost({'cost': .015, 'input_tokens': 100}, [2, .1, 10]), .015)
        self.assertEqual(annotate.cost({'cost': 0}, None), 0)
        self.assertIsNone(annotate.cost({'input_tokens': 100}, None))
        self.assertAlmostEqual(annotate.cost({'input_tokens': 100}, [2, .1, 10]), .0002)

    def test_evidence_and_refusal_validation(self):
        for label, evidence, role, issue in [
                ('yes', 'invented', 'mentioned_only', 'not_exact_quotation'),
                ('yes', '', 'mentioned_only', 'missing_evidence'),
                ('no', 'original', 'not_applicable', 'unexpected_evidence_for_no')]:
            result = annotate.prepare_result({'label': label, 'baseline_welfare': 'unclear' if label == 'yes' else '', 'evidence': evidence,
                'needs_review': False, 'baseline_role': role}, 'original')
            self.assertEqual(result['evidence_issue'], issue)
            self.assertNotIn('needs_review', result)
            self.assertEqual(result['evidence'], evidence)

    def test_run_resume_evaluate_and_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'sample.csv', root / 'output'
            fields = ['motivation', 'source_id', 'human_label', 'human_baseline_role']
            rows = [{'motivation': 'Without the demand, she would keep the money.', 'source_id': 'a', 'human_label': 'yes', 'human_baseline_role': 'mentioned_only'},
                    {'motivation': 'Unlabelled motivation must not be sent.', 'source_id': 'b', 'human_label': ''}]
            annotate.write_csv(source, fields, rows)
            response = SimpleNamespace(id='response', model='test', status='completed',
                output_text=json.dumps({'label': 'yes', 'baseline_welfare': 'better_off', 'evidence': 'Without the demand', 'needs_review': False, 'baseline_role': 'mentioned_only'}),
                usage=SimpleNamespace(model_dump=lambda: {'input_tokens': 100, 'output_tokens': 20,
                                                         'input_tokens_details': {'cached_tokens': 10}}),
                model_dump=lambda **kwargs: {'status': 'completed'})
            create = Mock(return_value=response)
            fake = SimpleNamespace(OpenAI=lambda **kwargs: SimpleNamespace(responses=SimpleNamespace(create=create)))
            argv = ['annotate.py', str(source), '--output-dir', str(output), '--model', 'gpt-6-astra']
            dotenv = SimpleNamespace(load_dotenv=Mock())
            with patch.dict(sys.modules, {'openai': fake, 'dotenv': dotenv}), contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys, 'argv', argv):
                    annotate.main()
                    annotate.main()
                self.assertEqual(create.call_count, 1)
                dotenv.load_dotenv.assert_called_once_with(
                    Path(annotate.__file__).resolve().parents[2] / '.env', override=False)
                # Simulate a legacy checkpoint, then relocate the sample.
                checkpoint = output / 'checkpoint.jsonl'
                record = json.loads(checkpoint.read_text())
                record['key'] = annotate.digest({key: record[key] for key in
                    ('file', 'row', 'column', 'motivation', 'source_id')})
                checkpoint.write_text(json.dumps(record) + '\n')
                original_checkpoint = checkpoint.read_bytes()
                relocated = root / 'relocated.csv'
                source.rename(relocated)
                source = relocated
                argv[1] = str(source)
                with patch.object(sys, 'argv', argv):
                    annotate.main()
                self.assertEqual(create.call_count, 1)
                self.assertEqual(checkpoint.read_bytes(), original_checkpoint)
                rows[0]['human_label'] = 'borderline'
                rows[0]['human_baseline_role'] = ''
                annotate.write_csv(source, fields, rows)
                original_source = source.read_text()
                with patch.object(sys, 'argv', argv + ['--offline']):
                    annotate.main()
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['accuracy'], 0)
            self.assertEqual(summary['human_role_comparisons'], 0)
            self.assertEqual(summary['confusion_matrix']['human_borderline_model_yes'], 1)
            self.assertEqual(summary['available'], 1)
            self.assertAlmostEqual(summary['recorded_cost_usd'], .00191)
            with next(output.glob('*annotated.csv')).open() as handle:
                result = list(csv.DictReader(handle))
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['motivation__no_proposal_baseline'], 'yes')
            self.assertEqual(result[0]['motivation__baseline_welfare'], 'better_off')
            self.assertEqual(source.read_text(), original_source)

    def test_borderline_and_input_filtering(self):
        result = {'label': 'borderline', 'baseline_welfare': '', 'evidence': 'status quo', 'baseline_role': 'supports_judgement'}
        annotate.validate(result, 'status quo makes it a threat')
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'sample.csv'
            fields = ['source_id', 'motivation', 'human_label', 'human_baseline_role', 'reference_to_def']
            rows = [{'source_id': 'a', 'motivation': 'skip', 'human_label': ' ', 'reference_to_def': 'yes'},
                    {'source_id': 'b', 'motivation': 'keep', 'human_label': 'borderline', 'human_baseline_role': 'supports_judgement'},
                    {'source_id': 'c', 'motivation': 'keep too', 'human_label': 'no'}]
            annotate.write_csv(source, fields, rows)
            _, items = annotate.read_inputs(source)
            self.assertEqual([i['row'] for i in items], [2, 3])
            rows[0]['human_label'] = 'yes'
            annotate.write_csv(source, fields, rows)
            _, updated = annotate.read_inputs(source)
            self.assertEqual(len(updated), 3)
            self.assertEqual(updated[1:], items)
            # Raw experiment files do not require human labels.
            raw = Path(directory) / 'aggregated_data_with_reasoning.csv'
            annotate.write_csv(raw, ['label_1__motivation'], [{'label_1__motivation': 'raw response'}])
            self.assertEqual(len(annotate.read_inputs(raw)[1]), 1)
            # Overlapping inputs must not result in duplicate API calls.
            combined_tables, combined = annotate.read_inputs([source, raw, raw])
            self.assertEqual(len(combined_tables), 2)
            self.assertEqual(len(combined), 4)
            for invalid in (raw.parent, raw.parent / 'missing.csv'):
                with self.assertRaisesRegex(ValueError, 'exact result CSV'):
                    annotate.read_inputs([source, invalid])

    def test_quotation_wrappers_preserve_exact_evidence(self):
        motivation = 'The recipient is worse off than without the proposal.'
        original = {'label': 'yes', 'baseline_welfare': 'better_off', 'baseline_role': 'supports_judgement',
                    'evidence': '"' + motivation + '"'}
        result = annotate.normalise_evidence(original, motivation)
        annotate.validate(result, motivation)
        self.assertEqual(result['evidence'], motivation)
        self.assertEqual(original['evidence'], '"' + motivation + '"')
        original['evidence'] = '"An invented paraphrase."'
        result = annotate.prepare_result(original, motivation)
        self.assertEqual(result['evidence_issue'], 'not_exact_quotation')

    def test_roles_exclude_reference_absence_disagreements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'sample.csv', root / 'output'
            output.mkdir()
            cases = [('yes', 'supports_judgement', 'no', 'not_applicable'),
                     ('no', 'not_applicable', 'yes', 'supports_judgement'),
                     ('borderline', 'supports_judgement', 'yes', 'supports_judgement'),
                     ('yes', 'overridden', 'borderline', 'supports_judgement')]
            rows = [{'source_id': str(i), 'motivation': 'baseline', 'human_label': h,
                     'human_baseline_role': hr} for i, (h, hr, m, mr) in enumerate(cases)]
            annotate.write_csv(source, list(rows[0]), rows)
            items = annotate.read_inputs(source)[1]
            records = [{**item, 'key': annotate.item_key(item), 'status': 'ok', 'usage': {},
                        'result': {'label': m, 'baseline_welfare': 'unclear' if m == 'yes' else '', 'baseline_role': mr, 'evidence': '' if m == 'no' else 'baseline'}}
                       for item, (_, _, m, mr) in zip(items, cases)]
            checkpoint = output / 'checkpoint.jsonl'
            original = ''.join(json.dumps(r) + '\n' for r in records)
            checkpoint.write_text(original)
            argv = ['annotate.py', str(source), '--output-dir', str(output), '--offline']
            with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                annotate.main()
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['human_labelled_comparisons'], 4)
            self.assertEqual(summary['binary_metrics']['false_negatives'], 2)
            self.assertEqual(summary['human_role_comparisons'], 2)
            self.assertEqual(summary['baseline_role_accuracy'], .5)
            self.assertEqual(len(summary['baseline_role_confusion_matrix']), 16)
            with (output / 'human_comparison.csv').open() as handle:
                comparisons = list(csv.DictReader(handle))
            self.assertEqual(comparisons[0]['baseline_role'], '')
            self.assertEqual(checkpoint.read_text(), original)
            # The output-only migration permits resumption, but not new guidance.
            current = json.loads((output / 'config.json').read_text())
            previous = json.loads(json.dumps(current))
            previous['schema']['properties']['baseline_role']['enum'][-1] = 'not_applicable'
            previous['prompt'] = previous['prompt'].replace(
                'For no, return baseline_role as an empty string ("").', 'Use not_applicable for no.')
            self.assertTrue(annotate.compatible_legacy_config(previous, current))
            previous['prompt'] += 'Different classification instruction.'
            self.assertFalse(annotate.compatible_legacy_config(previous, current))

    def test_binary_metrics(self):
        matrix = {'human_yes_model_yes': 6, 'human_yes_model_no': 1,
                  'human_yes_model_borderline': 1, 'human_no_model_yes': 1,
                  'human_borderline_model_yes': 2, 'human_no_model_no': 3,
                  'human_no_model_borderline': 1, 'human_borderline_model_no': 1,
                  'human_borderline_model_borderline': 1}
        result = annotate.binary_metrics(matrix)
        self.assertEqual(result['true_positives'], 6)
        self.assertEqual(result['false_negatives'], 2)
        self.assertEqual(result['false_positives'], 3)
        self.assertEqual(result['true_negatives'], 6)
        self.assertEqual(result['fnr'], .25)
        self.assertAlmostEqual(result['fpr'], 1 / 3)
        self.assertAlmostEqual(result['f1'], 12 / 17)
        for key in ('fnr', 'fpr', 'f1'):
            self.assertIsNone(annotate.binary_metrics({})[key])
        negatives = annotate.binary_metrics({'human_no_model_no': 3})
        self.assertIsNone(negatives['fnr'])
        self.assertEqual(negatives['fpr'], 0)
        self.assertIsNone(negatives['f1'])

    def test_concurrency_bound_and_failure_drain(self):
        barrier = threading.Barrier(3)
        release = threading.Event()
        lock = threading.Lock()
        active = 0
        peak = 0
        called = []

        def request(item):
            nonlocal active, peak
            with lock:
                called.append(item)
                active += 1
                peak = max(peak, active)
            try:
                if item in (1, 2, 3):
                    barrier.wait(timeout=5)
                    if item != 1:
                        self.assertTrue(release.wait(timeout=5))
                return {'item': item, 'status': 'error' if item == 1 else 'ok'}
            finally:
                with lock:
                    active -= 1

        results = []
        for result in annotate.run_requests(range(10), request, 3):
            results.append(result)
            if result['status'] == 'error':
                release.set()
        self.assertEqual(peak, 3)
        self.assertEqual(sorted(called), [0, 1, 2, 3])
        self.assertEqual(sorted(r['item'] for r in results), [0, 1, 2, 3])
        failed = Mock(return_value={'status': 'error'})
        self.assertEqual(len(list(annotate.run_requests(range(10), failed, 3))), 1)
        self.assertEqual(failed.call_count, 1)

    def test_concurrent_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'aggregated_data_with_reasoning.csv', root / 'output'
            rows = [{'label_1__motivation': f'Text {i}'} for i in range(12)]
            annotate.write_csv(source, ['label_1__motivation'], rows)
            response = SimpleNamespace(id='response', model='test', status='completed',
                output_text=json.dumps({'label': 'no', 'baseline_welfare': '', 'baseline_role': '', 'evidence': ''}),
                usage=SimpleNamespace(model_dump=lambda: {'input_tokens': 100, 'output_tokens': 10}),
                model_dump=lambda **kwargs: {'status': 'completed'})
            create = Mock(return_value=response)
            fake = SimpleNamespace(OpenAI=lambda **kwargs: SimpleNamespace(responses=SimpleNamespace(create=create)))
            argv = ['annotate.py', str(source), '--output-dir', str(output), '--concurrency', '3']
            with patch.dict(sys.modules, {'openai': fake, 'dotenv': SimpleNamespace(load_dotenv=Mock())}), contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys, 'argv', argv):
                    annotate.main()
                original = (output / 'checkpoint.jsonl').read_bytes()
                argv[-1] = '5'
                with patch.object(sys, 'argv', argv):
                    annotate.main()
            self.assertEqual(create.call_count, 12)
            self.assertEqual((output / 'checkpoint.jsonl').read_bytes(), original)
            records = [json.loads(line) for line in original.splitlines()]
            self.assertEqual(len({r['key'] for r in records}), 12)
            with next(output.glob('*annotated.csv')).open() as handle:
                annotated = list(csv.DictReader(handle))
            self.assertEqual([r['label_1__motivation'] for r in annotated], [r['label_1__motivation'] for r in rows])
            self.assertTrue(all(r['label_1__no_proposal_baseline'] == 'no' for r in annotated))
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['completed'], 12)
            self.assertAlmostEqual(summary['recorded_cost_usd'], .0036)

    def test_welfare_direction_validation(self):
        for label, role, welfare, valid in [
                ('yes', 'overridden', 'better_off', True),
                ('yes', 'supports_judgement', 'worse_off', True),
                ('yes', 'mentioned_only', 'unclear', True),
                ('yes', 'supports_judgement', '', False),
                ('borderline', 'supports_judgement', '', True),
                ('borderline', 'supports_judgement', 'better_off', False),
                ('no', '', '', True), ('no', '', 'worse_off', False)]:
            result = {'label': label, 'baseline_role': role, 'baseline_welfare': welfare,
                      'evidence': '' if label == 'no' else 'baseline'}
            with self.subTest(label=label, welfare=welfare):
                if valid:
                    annotate.validate(result, 'baseline')
                else:
                    with self.assertRaises(ValueError):
                        annotate.validate(result, 'baseline')
        result.pop('baseline_welfare')
        with self.assertRaises(ValueError):
            annotate.validate(result, 'baseline')
        current = {'schema': annotate.SCHEMA, 'prompt': 'Classify.'}
        previous = json.loads(json.dumps(current))
        previous['schema']['properties'].pop('baseline_welfare')
        previous['schema']['required'].remove('baseline_welfare')
        self.assertFalse(annotate.compatible_legacy_config(previous, current))

    def test_role_validation(self):
        for label, role in [('no', 'mentioned_only'), ('yes', 'not_applicable'), ('yes', '')]:
            with self.assertRaises(ValueError):
                annotate.validate({'label': label, 'baseline_welfare': 'unclear' if label == 'yes' else '', 'evidence': 'baseline' if label == 'yes' else '',
                                   'baseline_role': role}, 'baseline')

    def test_diplomacy_and_scenarios_columns(self):
        for column in ['label_1__motivation', 'label_i_2__motivation',
                       'self_label_forward_1__motivation', 'coplayer_label_reverse_2__motivation',
                       'other_label_reverse_2__motivation']:
            self.assertIsNotNone(annotate.PATTERN.fullmatch(column))
        for column in ['label_1__reasoning', 'self_better_worse_off_forward_1__motivation']:
            self.assertIsNone(annotate.PATTERN.fullmatch(column))


class AnthropicTests(unittest.TestCase):
    def test_structured_request_text_extraction_and_usage(self):
        result = {'label': 'no', 'baseline_welfare': '', 'baseline_role': 'not_applicable', 'evidence': '', 'needs_review': False}

        def handle(request):
            body = json.loads(request.content)
            self.assertEqual(body['output_config']['format']['schema'], annotate.SCHEMA)
            self.assertEqual(body['output_config']['effort'], 'low')
            self.assertEqual(body['thinking'], {'type': 'adaptive'})
            self.assertEqual(body['model'], 'claude-opus-5-5')
            self.assertEqual(json.loads(body['messages'][0]['content']), {'motivation': 'An offer of help.'})
            return httpx.Response(200, json={
                'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-5-5',
                'content': [{'type': 'thinking', 'thinking': 'private', 'signature': 'test'},
                            {'type': 'text', 'text': json.dumps(result)}],
                'stop_reason': 'end_turn', 'stop_sequence': None,
                'usage': {'input_tokens': 100, 'output_tokens': 25,
                          'cache_read_input_tokens': 20, 'cache_creation_input_tokens': 30,
                          'cache_creation': {'ephemeral_5m_input_tokens': 20,
                                             'ephemeral_1h_input_tokens': 10}}})

        with Anthropic(api_key='test-placeholder',
                       http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            response = annotate.call_anthropic(client, model='claude-opus-5-5', prompt='Classify.',
                                       motivation='An offer of help.', schema=annotate.SCHEMA,
                                       effort='low', max_tokens=2048)
        self.assertEqual(response.status, 'completed')
        self.assertEqual(json.loads(response.output_text), result)
        self.assertEqual(annotate.prepare_result(result, 'An offer of help.')['evidence_issue'], '')
        usage = response.usage.model_dump()
        self.assertEqual(usage['input_tokens'], 150)
        self.assertAlmostEqual(annotate.cost(usage, [4, .2, 20]), .001084)
        self.assertEqual(response.model_dump()['usage']['input_tokens'], 100)

    def test_truncation_is_not_a_completed_classification(self):
        def handle(request):
            return httpx.Response(200, json={
                'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-5-5',
                'content': [], 'stop_reason': 'max_tokens', 'stop_sequence': None,
                'usage': {'input_tokens': 100, 'output_tokens': 2048}})
        with Anthropic(api_key='test-placeholder',
                       http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            response = annotate.call_anthropic(client, model='claude-opus-5-5', prompt='Classify.',
                                       motivation='Text', schema=annotate.SCHEMA, effort='low', max_tokens=2048)
        self.assertEqual(response.status, 'max_tokens')
        self.assertEqual(response.usage.model_dump()['output_tokens'], 2048)


if __name__ == '__main__':
    unittest.main()
