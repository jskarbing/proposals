"""Runner orchestration checks with fake providers and no model calls."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from scenarios_experiment.pipeline_utils.experiment_inputs import preserve_experiment_input
from scenarios_experiment.pipeline_utils.completed_logs import completed_model_logs


class RunConfigurationTests(unittest.TestCase):
    def test_runner_only_calls_pending_models_and_exports_all(self):
        # Execute the runner function with fake providers, avoiding Inspect's
        # native imports and all network access in this offline regression test.
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        tree=ast.parse(Path('scenarios_experiment/run_pipeline.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'input').mkdir();(root/'run_output_data').mkdir()
            (root/'input/manifest.json').write_text(json.dumps({'settings':{'models':['old','new']}}))
            old=root/'run_output_data/old_inspect-ai_outputs.csv';old.write_text('old')
            fresh=root/'run_output_data/new_inspect-ai_outputs.csv'
            def export(paths, destination):
                self.assertEqual(paths,['old.eval','new.eval'])
                fresh.write_text('combined')
                return str(fresh)
            evaluate=Mock(return_value=[SimpleNamespace(status='success',location='new.eval',eval=SimpleNamespace(model='new'))])
            build=Mock(return_value=['new-config'])
            ns=dict(Path=Path,json=json,resolve_dataset_path=lambda *a:root/'source',
                    preserve_experiment_input=lambda *a,**k:root/'input/dataset.jsonl',
                    completed_model_logs=lambda p:{'old':'old.eval'},
                    distinguish_threats_and_offers=lambda **k:'task',
                    _raw_api_logging_options=lambda f:{},eval=evaluate,
                    _build_models_with_configs=build,export_csv_from_logs=export)
            exec(compile(ast.Module(body=[node],type_ignores=[]),'runner','exec'),ns)
            ns['main']('dataset',['old','new'],{},str(root),append_models=True,prepare=False)
            build.assert_called_once_with(['new'],{})
            self.assertEqual(evaluate.call_count,1)
            self.assertEqual(evaluate.call_args.kwargs['max_connections'],100)
            self.assertEqual(evaluate.call_args.kwargs['max_retries'],6)
            self.assertTrue((root/'run_output_data/archive'/old.name).exists())
            self.assertTrue(fresh.exists())

            # A later batch can name only a completed model. Export retains
            # both models and neither is evaluated again.
            ns['completed_model_logs'] = lambda p: {'old':'old.eval','new':'new.eval'}
            evaluate.reset_mock()
            build.reset_mock()
            ns['main']('dataset',['new'],{},str(root),append_models=True,prepare=False)
            evaluate.assert_not_called()
            build.assert_called_once_with([], {})

    def test_saved_interruption_is_resumed_without_a_fresh_evaluation(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        tree = ast.parse(Path('scenarios_experiment/run_pipeline.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'input').mkdir()
            (root / 'run_logs').mkdir()
            (root / 'run_output_data').mkdir()
            (root / 'input/manifest.json').write_text(json.dumps({'settings': {'models': ['model']}}))
            failed = root / 'run_logs/failed.eval'
            with zipfile.ZipFile(failed, 'w') as archive:
                archive.writestr('header.json', json.dumps({'status': 'error', 'eval': {'model': 'model'}}))
            saved = SimpleNamespace(eval=SimpleNamespace(task_args={}, task_args_passed={}))
            resumed = SimpleNamespace(status='success', location='resumed.eval', eval=SimpleNamespace(model='model'))
            retry = Mock(return_value=[resumed])
            evaluate = Mock()
            export = Mock(return_value=str(root / 'run_output_data/new_inspect-ai_outputs.csv'))
            ns = dict(Path=Path, json=json, resolve_dataset_path=lambda *a: root / 'source',
                      preserve_experiment_input=lambda *a, **k: root / 'input/dataset.jsonl',
                      completed_model_logs=lambda p: {}, read_eval_log=lambda p: saved,
                      distinguish_threats_and_offers=lambda **k: 'task',
                      _raw_api_logging_options=lambda f: {}, eval=evaluate, eval_retry=retry,
                      _build_models_with_configs=lambda names, args: [], export_csv_from_logs=export)
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'runner', 'exec'), ns)
            ns['main']('dataset', ['model'], {}, str(root), append_models=True, prepare=False)
            retry.assert_called_once()
            evaluate.assert_not_called()
            export.assert_called_once_with(['resumed.eval'], str(root))
            self.assertTrue(failed.exists())

    def test_retry_repairs_both_recorded_task_argument_paths(self):
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        tree=ast.parse(Path('scenarios_experiment/run_pipeline.py').read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        retry=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='retry_saved')
        provider=Mock(return_value=['resumed'])
        snapshot=Path('saved/input/dataset.jsonl')
        ns=dict(snapshot=snapshot,eval_retry=provider,log_dir='/logs',_raw_api_logging_options=lambda f:{})
        exec(compile(ast.Module(body=[retry],type_ignores=[]),'retry','exec'),ns)
        log=SimpleNamespace(eval=SimpleNamespace(task_args={'dataset_path':'relative'},task_args_passed={'dataset_path':'relative'}))
        self.assertEqual(ns['retry_saved'](log),'resumed')
        self.assertEqual(log.eval.task_args_passed['dataset_path'],str(snapshot.resolve()))
        self.assertEqual(log.eval.task_args['dataset_path'],str(snapshot.resolve()))
        self.assertEqual(provider.call_args.kwargs['max_connections'],100)
        self.assertEqual(provider.call_args.kwargs['max_retries'],6)

    def test_explicit_run_configuration_and_destination_protection(self):
        import ast
        from unittest.mock import Mock
        tree=ast.parse(Path('scenarios_experiment/run_pipeline.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_configured_experiments')
        main=Mock()
        ns=dict(Path=Path,main=main)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'configuration','exec'),ns)
        run=ns['run_configured_experiments']
        run(mode=None,experiment_root=None,dataset_names=[],llms=[],reasoning_args={})
        main.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp:
            config=dict(experiment_root=tmp,dataset_names=['one','two'],llms=['model'],reasoning_args={})
            (Path(tmp)/'two').mkdir()
            with self.assertRaises(FileExistsError):run(mode='new',**config)
            main.assert_not_called()
            with self.assertRaises(FileNotFoundError):run(mode='append',**config)
            main.assert_not_called()
            config['dataset_names']=['fresh']
            run(mode='new',**config)
            self.assertEqual(main.call_count,2)
            self.assertTrue(main.call_args_list[0].kwargs['preflight'])
            self.assertFalse(main.call_args_list[1].kwargs['append_models'])
            main.reset_mock()
            for name in ['one','two']:
                p=Path(tmp)/name/'input';p.mkdir(parents=True,exist_ok=True)
                (p/'manifest.json').write_text('{}')
            config['dataset_names']=['one','two']
            run(mode='append',**config)
            self.assertEqual(main.call_count,4)
            self.assertTrue(all(c.kwargs['preflight'] for c in main.call_args_list[:2]))
            self.assertTrue(all(c.kwargs['append_models'] for c in main.call_args_list))

    def test_cli_configuration_and_validation(self):
        import argparse
        import ast
        import contextlib
        import io
        from unittest.mock import Mock
        tree = ast.parse(Path('scenarios_experiment/run_pipeline.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'cli')
        runner = Mock()
        ns = dict(argparse=argparse, Path=Path, DEFAULT_LLMS=['model-a', 'model-b'],
                  EFFORT_TO_REASONING_BUDGET={'medium': 100, 'high': 200},
                  run_configured_experiments=runner)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'cli', 'exec'), ns)
        cli = ns['cli']
        cli(['--mode', 'new', '--datasets', 'one', 'two', '--models', 'default'])
        runner.assert_called_once_with(
            mode='new', experiment_root=None, dataset_names=['one', 'two'],
            llms=['model-a', 'model-b'], reasoning_args={'effort': 'medium', 'summary': 'auto'})
        runner.reset_mock()
        cli(['--mode', 'append', '--experiment-root', 'saved', '--datasets', 'one',
             '--models', 'model-c', '--reasoning-effort', 'high', '--reasoning-summary', 'detailed'])
        runner.assert_called_once_with(
            mode='append', experiment_root=Path('saved'), dataset_names=['one'],
            llms=['model-c'], reasoning_args={'effort': 'high', 'summary': 'detailed'})
        runner.reset_mock()
        for args in [[], ['--mode', 'new'],
                     ['--mode', 'append', '--datasets', 'one', '--models', 'default'],
                     ['--mode', 'new', '--datasets', 'one', '--models', 'default', 'model-c']]:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    cli(args)
                self.assertEqual(error.exception.code, 2)
                runner.assert_not_called()
