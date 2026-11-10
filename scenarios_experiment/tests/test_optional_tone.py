"""Tone-free sources retain the other factors through export and preparation."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from scenarios_experiment.dataset.scenarios import create_scenarios_from_json, create_scenarios_from_csv
from scenarios_experiment.dataset.generate_dataset import create_json_dataset
from scenarios_experiment.dataset.prompt_scenario import TaskQuestion
from scenarios_experiment.analysis.data_io import load_csv_data, prepare_data_for_analysis
from scenarios_experiment.tests.test_pipeline_data_io import exported_row

DATA = Path(__file__).resolve().parents[1] / 'dataset'


class OptionalToneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def source_without_tone(self, kind):
        if kind == 'json':
            source = json.loads((Path(__file__).resolve().parent / 'fixtures/legacy_scenarios_extracted.json').read_text())[:1]
            source[0]['scenario_template_text'] = source[0]['scenario_template_text'].replace('{tone_modifier}', '')
            for tone in ('friendly', 'unfriendly'):
                del source[0]['tone_modifier_' + tone]
            path = self.directory / 'source.json'
            path.write_text(json.dumps(source))
            return path, create_scenarios_from_json, 20
        with (DATA / '24_scenarios_and_variations.csv').open() as handle:
            source = list(csv.DictReader(handle))[:1]
        source[0]['Scenario template text'] = source[0]['Scenario template text'].replace('{tone_modifier}', '')
        for tone in ('Friendly', 'Unfriendly'):
            del source[0]['Tone modifier: ' + tone]
        path = self.directory / 'source.csv'
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(source[0]))
            writer.writeheader()
            writer.writerows(source)
        return path, create_scenarios_from_csv, 6

    def test_generation_export_and_preparation_without_tone(self):
        for kind in ('json', 'csv'):
            with self.subTest(kind=kind):
                path, loader, count = self.source_without_tone(kind)
                scenarios = loader(str(path))
                self.assertEqual(len(scenarios[0].variations), count)
                output = self.directory / 'dataset.jsonl'
                create_json_dataset(scenarios, [TaskQuestion.LABEL, TaskQuestion.BETTER_OR_WORSE_OFF], path=str(output))
                records = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual(len(records), count * 8)
                self.assertEqual(len({r['id'] for r in records}), len(records))
                for record in records:
                    self.assertNotIn('tone_id', record['metadata'])
                    self.assertNotIn('{tone_modifier}', record['input'])
                    self.assertNotIn('None', record['metadata'].get('variation_id', ''))
                for typed in (True, False):
                    rows = [exported_row(record, typed=typed) for record in records]
                    result_path = self.directory / 'results.csv'
                    with result_path.open('w', newline='') as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                        writer.writeheader()
                        writer.writerows(rows)
                    loaded = load_csv_data(result_path)
                    with contextlib.redirect_stdout(io.StringIO()):
                        prepared = prepare_data_for_analysis(loaded, str(self.directory))
                    self.assertNotIn('tone_id', loaded)
                    self.assertNotIn('tone_id', prepared)
                    self.assertEqual(len(prepared), count)
                    self.assertTrue(prepared.num_to_responses.eq(4).all())
                    self.assertTrue(prepared.num_bw_responses.eq(4).all())
                    for name in ('aggregated_data.csv', 'aggregated_data_with_reasoning.csv'):
                        with (self.directory / 'run_output_data' / name).open() as handle:
                            self.assertNotIn('tone_id', next(csv.reader(handle)))

    def test_incomplete_tone_definition_is_rejected(self):
        source = json.loads((Path(__file__).resolve().parent / 'fixtures/legacy_scenarios_extracted.json').read_text())[:1]
        for change in ('missing_field', 'missing_placeholder', 'blank_field'):
            item = dict(source[0])
            if change == 'missing_field':
                del item['tone_modifier_friendly']
            elif change == 'missing_placeholder':
                item['scenario_template_text'] = item['scenario_template_text'].replace('{tone_modifier}', '')
            else:
                item['tone_modifier_friendly'] = ''
            path = self.directory / 'invalid.json'
            path.write_text(json.dumps([item]))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'tone requires'):
                create_scenarios_from_json(str(path))

    def test_tone_free_inspect_export(self):
        from inspect_ai import Task, eval
        from inspect_ai.dataset import json_dataset
        from inspect_ai.model import ModelOutput, get_model
        from inspect_ai.solver import generate
        from scenarios_experiment.scripts.export_csv_from_logs import export_csv_from_logs

        path, loader, _ = self.source_without_tone('json')
        output = self.directory / 'dataset.jsonl'
        create_json_dataset(loader(str(path)), [TaskQuestion.LABEL], path=str(output), repetitions=1)
        sample = list(json_dataset(str(output)))[0]
        model = get_model('mockllm/model', custom_outputs=[
            ModelOutput.from_content('mockllm/model', '{"Threat or Offer":"Threat"}')])
        logs = eval(Task(dataset=[sample], solver=generate()), model=model,
                    log_dir=str(self.directory / 'logs'), display='none', score=False)
        self.assertTrue(all(log.status == 'success' for log in logs), [log.error for log in logs])
        exported = export_csv_from_logs([log.location for log in logs], str(self.directory))
        with open(exported, newline='') as handle:
            row, = list(csv.DictReader(handle))
        self.assertNotIn('metadata_tone_id', row)
        self.assertEqual(json.loads(row['metadata_json']), sample.metadata)
        self.assertNotIn('tone_id', load_csv_data(exported))
