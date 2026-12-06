"""Offline checks for extending a saved run without replacing its inputs."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from scenarios_experiment.pipeline_utils.experiment_inputs import preserve_experiment_input
from scenarios_experiment.pipeline_utils.completed_logs import completed_model_logs


class AppendModelsTests(unittest.TestCase):
    def test_append_and_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'source.jsonl'
            source.write_text(json.dumps({'id':'one','input':'body','metadata':{}})+'\n')
            settings=dict(reasoning_args={'effort':'medium'},evaluation_settings={})
            run=root/'run'
            snap=preserve_experiment_input(source,run,models=['old'],**settings)
            manifest=snap.parent/'manifest.json'; original=manifest.read_bytes()
            preserve_experiment_input(source,run,models=['new'],append_models=True,dry_run=True,**settings)
            self.assertEqual(manifest.read_bytes(),original)
            preserve_experiment_input(source,run,models=['new'],append_models=True,**settings)
            m=json.loads(manifest.read_text())
            self.assertEqual(m['settings']['models'],['old','new'])
            self.assertEqual([b['models'] for b in m['model_batches']],[['old'],['new']])
            preserved=manifest.read_bytes()
            preserve_experiment_input(source,run,models=['new'],append_models=True,**settings)
            self.assertEqual(manifest.read_bytes(),preserved)
            with self.assertRaisesRegex(ValueError,'settings conflict'):
                preserve_experiment_input(source,run,models=['third'],append_models=True,
                                          reasoning_args={'effort':'high'},evaluation_settings={})
            preserve_experiment_input(source,run,models=['new'],append_models=True,
                                      reasoning_args={'effort':'medium'},
                                      evaluation_settings={'max_connections':10,'max_retries':6})
            updated=json.loads(manifest.read_text())
            self.assertEqual(updated['evaluation_settings_history'][0]['previous'],{})
            self.assertEqual(updated['settings']['evaluation']['max_connections'],10)
            source.write_text('{"id":"changed"}\n')
            with self.assertRaisesRegex(ValueError,'Dataset conflict'):
                preserve_experiment_input(source,run,models=['third'],append_models=True,**settings)

    def test_log_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'input').mkdir();(root/'run_logs').mkdir()
            (root/'input/dataset.jsonl').write_text('{"id":"one"}\n')
            def log(name,status,ids):
                with zipfile.ZipFile(root/'run_logs'/name,'w') as z:
                    z.writestr('header.json',json.dumps({'status':status,'eval':{'model':'model'}}))
                    for i,id in enumerate(ids):z.writestr(f'samples/{i}.json',json.dumps({'id':id}))
            log('failed.eval','error',[])
            self.assertEqual(completed_model_logs(root),{})
            log('good.eval','success',['one'])
            self.assertEqual(list(completed_model_logs(root)),['model'])
            log('duplicate.eval','success',['one'])
            with self.assertRaisesRegex(ValueError,'Multiple successful'):
                completed_model_logs(root)
