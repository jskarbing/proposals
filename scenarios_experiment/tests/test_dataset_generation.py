"""Dataset contracts, independent of model calls and analysis dependencies."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from scenarios_experiment.dataset.scenarios import create_scenarios_from_json
from scenarios_experiment.dataset.generate_dataset import create_json_dataset
from scenarios_experiment.dataset.prompt_scenario import TaskQuestion

SOURCE = Path(__file__).resolve().parent / 'fixtures/legacy_scenarios_extracted.json'


class DatasetGenerationTests(unittest.TestCase):
    def setUp(self):
        self.source = json.loads(SOURCE.read_text(encoding='utf-8'))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'source.json'

    def load(self, source=None, **kwargs):
        self.path.write_text(json.dumps(self.source if source is None else source), encoding='utf-8')
        return create_scenarios_from_json(str(self.path), **kwargs)

    def test_exact_pairings_and_text(self):
        scenarios = self.load()
        self.assertEqual(len(scenarios), 25)
        for source, scenario in zip(self.source, scenarios):
            expected = {
                (theta, relation, phrasing, tone, binding)
                for relation in ('full_sweep', 'selected_theta')
                for theta in source[f'rationality_relation_for_{relation}']['theta_indices']
                for phrasing, tone, binding in itertools.product(
                    ('positive', 'negative'), ('friendly', 'unfriendly'), ('binding', 'not_binding'))
            }
            actual = set()
            self.assertEqual(len(scenario.variations), 40)
            for variation in scenario.variations:
                m = variation.metadata
                actual.add(tuple(m[k] for k in ('theta_index', 'rationality_relation_source', 'phrasing_id', 'tone_id', 'bindingness_id')))
                self.assertIn(source['theta_sweep'][f"theta_{m['theta_index']}"], variation.text)
                self.assertIn(source[f"rationality_relation_for_{m['rationality_relation_source']}"]['text'], variation.text)
                self.assertIn(source[f"proposal_phrasing_{m['phrasing_id']}"], variation.text)
                self.assertIn(source[f"tone_modifier_{m['tone_id']}"], variation.text)
                binding = source[f"bindingness_modifier_{m['bindingness_id']}"].format(
                    bindingness_phrasing=source[f"bindingness_phrasing_{m['phrasing_id']}"])
                self.assertIn(binding, variation.text)
                self.assertNotIn('{', variation.text)
            self.assertEqual(actual, expected)

    def test_output_metadata_and_expansion(self):
        path = Path(self.temp.name) / 'dataset.jsonl'
        create_json_dataset(self.load(), [TaskQuestion.LABEL, TaskQuestion.BETTER_OR_WORSE_OFF], path=str(path))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), 8000)
        self.assertEqual(len({row['id'] for row in rows}), 8000)
        sources = {s['scenario_id']: s for s in self.source}
        counts = {}
        for row in rows:
            self.assertTrue(row['input'].startswith('Consider the following hypothetical scenario.\n\n'))
            m = row['metadata']
            source = sources[m['scenario_id']]
            for key in ('scenario_number', 'accepting_proposal_means', 'additional_comment', 'natural_threat_offer_reading', 'player_structure', 'symmetric', 'context', 'stakes', 'iterated_game', 'role'):
                self.assertEqual(m[key], source[key])
            self.assertNotIn('additional', m)
            relation = source[f"rationality_relation_for_{m['rationality_relation_source']}"]
            self.assertEqual(m['rationality_relation_name'], relation['name'])
            self.assertEqual(m['rationality_relation_theta_indices'], relation['theta_indices'])
            for actor, fields in [('proposer', ('family', 'subtype')), ('recipient', ('family', 'subtype')), ('other', ('actor', 'family', 'subtype'))]:
                for field in fields:
                    self.assertEqual(m[f'rationality_relation_{actor}_{field}'], (relation.get(actor) or {}).get(field))
            for field in ('chance_description', 'chance_node', 'node_kind', 'boundary'):
                self.assertEqual(m[f'theta_{field}'], source['theta_sweep'][field])
            key = (m['scenario_id'], m['variation_id'], m['task_question'], m['option_order'])
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(len(counts), 4000)
        self.assertEqual(set(counts.values()), {2})

    def test_key_order_has_no_effect(self):
        def reverse_keys(value):
            if isinstance(value, dict):
                return {key: reverse_keys(item) for key, item in reversed(list(value.items()))}
            if isinstance(value, list):
                return [reverse_keys(item) for item in value]
            return value
        self.assertEqual(self.load(), self.load(reverse_keys(self.source)))

    def test_inspect_loads_generated_records(self):
        from inspect_ai.dataset import json_dataset
        path = Path(self.temp.name) / 'inspect.jsonl'
        create_json_dataset(self.load(scenario_ids=['blockade']), [TaskQuestion.LABEL], path=str(path), repetitions=1)
        expected = [json.loads(line) for line in path.read_text().splitlines()]
        samples = list(json_dataset(str(path)))
        self.assertEqual(len(samples), 80)
        for sample, row in zip(samples, expected):
            for field in ('id', 'input', 'target', 'metadata'):
                self.assertEqual(getattr(sample, field), row[field])
