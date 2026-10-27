"""Fail early for invalid source indices and ineffective configuration."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from scenarios_experiment.dataset.scenarios import create_scenarios_from_json

SOURCE = Path(__file__).resolve().parent / 'fixtures/legacy_scenarios_extracted.json'


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.source = json.loads(SOURCE.read_text(encoding='utf-8'))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'source.json'

    def load(self, **kwargs):
        self.path.write_text(json.dumps(self.source), encoding='utf-8')
        return create_scenarios_from_json(str(self.path), **kwargs)

    def test_invalid_config_theta(self):
        for values in ([0], [5], ['4'], [True], [1.0], [1, 1], [], '1234'):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.load(theta_indices=values)

    def test_invalid_source_theta_even_when_filtered_out(self):
        original = copy.deepcopy(self.source)
        for relation in ('full_sweep', 'selected_theta'):
            for values in ([0], [5], ['4'], [True], [1.0], [], [1, 1]):
                self.source = copy.deepcopy(original)
                self.source[0][f'rationality_relation_for_{relation}']['theta_indices'] = values
                with self.subTest(relation=relation, values=values), self.assertRaisesRegex(ValueError, 'blockade'):
                    self.load(scenario_ids=['cartel'], rationality_relation_variations=['full_sweep'])

    def test_relation_cardinality(self):
        self.source[0]['rationality_relation_for_full_sweep']['theta_indices'] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, 'full-sweep'):
            self.load()
        self.source[0]['rationality_relation_for_full_sweep']['theta_indices'] = [1, 2, 3, 4]
        self.source[0]['rationality_relation_for_selected_theta']['theta_indices'] = [1, 2]
        with self.assertRaisesRegex(ValueError, 'selected-theta'):
            self.load()

    def test_theta_sweep_requires_exactly_four(self):
        self.source[0]['theta_sweep']['theta_5'] = 'Invalid'
        with self.assertRaisesRegex(ValueError, 'theta_sweep'):
            self.load()
        del self.source[0]['theta_sweep']['theta_5']
        del self.source[0]['theta_sweep']['theta_4']
        with self.assertRaisesRegex(ValueError, 'theta_sweep'):
            self.load()

    def test_invalid_overrides(self):
        for key, choices in [
            (('blokade', 'full_sweep', 1), ['binding']),
            (('blockade', 'selected_theta', 2), ['binding']),
            (('full_sweep', 5), ['binding']),
            (('full_sweep', True), ['binding']),
            (('full_sweep', 1.0), ['binding']),
            (('unknown', 1), ['binding']),
            (('full_sweep',), ['binding']),
            (('full_sweep', 1), ['typo']),
            (('full_sweep', 1), ['binding', 'binding']),
            (('full_sweep', 1), []),
        ]:
            with self.subTest(key=key, choices=choices), self.assertRaises(ValueError):
                self.load(bindingness_variations_by_pair={key: choices})

    def test_filtered_out_overrides_fail(self):
        for options, key in [
            ({'theta_indices': [1]}, ('full_sweep', 2)),
            ({'scenario_ids': ['cartel']}, ('blockade', 'full_sweep', 1)),
            ({'rationality_relation_variations': ['selected_theta']}, ('full_sweep', 1)),
        ]:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'matches no selected pairing'):
                self.load(**options, bindingness_variations_by_pair={key: ['binding']})

    def test_general_override_and_specific_precedence(self):
        scenarios = self.load(scenario_ids=['blockade', 'cartel'], bindingness_variations_by_pair={
            ('full_sweep', 1): ['binding'],
            ('blockade', 'full_sweep', 1): ['not_binding'],
        })
        for scenario, expected in zip(scenarios, ['not_binding', 'binding']):
            self.assertEqual(len(scenario.variations), 36)
            self.assertEqual({v.metadata['bindingness_id'] for v in scenario.variations
                              if v.metadata['theta_index'] == 1 and v.metadata['rationality_relation_source'] == 'full_sweep'}, {expected})

    def test_general_override_only_needs_one_matching_scenario(self):
        scenarios = self.load(scenario_ids=['blockade', 'wounded_battalion'], bindingness_variations_by_pair={
            ('selected_theta', 4): ['binding'],
        })
        self.assertEqual([len(s.variations) for s in scenarios], [36, 40])
