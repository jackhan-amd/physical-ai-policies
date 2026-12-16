"""Exercise immutable checkout and preservation of existing user work."""
from pathlib import Path
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from policy_lab.catalog import fetch_source, load_catalog, source_destination, validate_catalog
from policy_lab.__main__ import main


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


class CatalogTests(unittest.TestCase):
    def test_grouped_listing_and_combined_filters(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(['list'])
        self.assertIn('Robotics\n=', output.getvalue())
        self.assertIn('Autonomous driving\n=', output.getvalue())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(['list', '--domain', 'driving', '--kind', 'reasoning_vla'])
        text = output.getvalue()
        self.assertIn('alpamayo-2-edge', text)
        self.assertIn('autovla', text)
        self.assertNotIn('openvla', text)
        self.assertNotIn('diffusiondrive', text)
        self.assertNotIn('Robotics', text)

    def test_catalog_claims_match_reviewed_configurations(self):
        self.assertEqual(validate_catalog(), [])
        models, _ = load_catalog()
        self.assertEqual({m['domain'] for m in models}, {'robotics', 'driving'})
        self.assertTrue(all(set(m['validation']) == {'inference', 'fine_tuning', 'serving'} for m in models))

    def test_unreviewed_success_claim_is_rejected(self):
        models, sources = load_catalog()
        models[0]['validation']['inference'] = {
            'status': 'SMOKE_PASS', 'backend': 'rocm', 'configuration': 'missing-evidence'}
        with patch('policy_lab.catalog.load_catalog', return_value=(models, sources)):
            self.assertTrue(any('missing matching reviewed' in e for e in validate_catalog()))

    def test_training_source_override_requires_model_binding_and_training_workflow(self):
        for workflow, source in [('fine_tuning', 'alpamayo-recipes'),
                                 ('inference', 'alpamayo2-super-training')]:
            with self.subTest(workflow=workflow, source=source):
                models, sources = load_catalog()
                model = next(m for m in models if m['id'] == 'alpamayo-2-super')
                model['validation'][workflow]['source'] = source
                with patch('policy_lab.catalog.load_catalog', return_value=(models, sources)):
                    self.assertTrue(any('invalid independently pinned training source' in e
                                        for e in validate_catalog()))

    def test_plan_keeps_workflows_independent(self):
        output = io.StringIO()
        models, sources = load_catalog()
        model = models[0]
        model['validation'] = {
            'inference': {'status': 'SMOKE_PASS'},
            'serving': {'status': 'NOT_RUN'},
            'fine_tuning': {'status': 'NOT_REVIEWED'}}
        with patch('policy_lab.__main__.load_catalog', return_value=([model], sources)), \
                patch('policy_lab.__main__.validate_catalog', return_value=[]), \
                contextlib.redirect_stdout(output):
            main(['plan', model['id']])
        plan = json.loads(output.getvalue())
        self.assertEqual(set(plan['remaining']), {'inference', 'fine_tuning', 'serving'})
        self.assertFalse(plan['pretraining_in_scope'])
        self.assertEqual(plan['gpu_recipe_ready'], {'inference': True, 'fine_tuning': False, 'serving': False})

    def test_preview_does_not_write_or_run_git(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'uncreated'
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(['fetch', 'alpamayo-2-edge', '--storage-root', str(destination)])
            plan = json.loads(output.getvalue())
            self.assertFalse(plan['execute'])
            self.assertFalse(plan['runs_inference'])
            self.assertFalse(destination.exists())

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            source_destination(Path('.runtime'), '../other')

    def test_mutable_source_ref_rejected(self):
        with self.assertRaises(ValueError):
            fetch_source('demo', {'url': 'https://example.invalid/model.git', 'commit': 'main'}, Path('.runtime'))


class CheckoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.remote = base / 'upstream'
        self.remote.mkdir()
        git(self.remote, 'init', '-b', 'main')
        git(self.remote, 'config', 'user.name', 'Test fixture')
        git(self.remote, 'config', 'user.email', 'fixture@example.invalid')
        (self.remote / 'example.txt').write_text('first\n')
        git(self.remote, 'add', '.')
        git(self.remote, 'commit', '-m', 'First fixture')
        self.first = git(self.remote, 'rev-parse', 'HEAD')
        (self.remote / 'example.txt').write_text('second\n')
        git(self.remote, 'commit', '-am', 'Second fixture')
        self.second = git(self.remote, 'rev-parse', 'HEAD')
        self.source = {'url': str(self.remote), 'commit': self.first}
        self.storage = base / 'runtime'

    def fetch(self, source=None):
        return fetch_source('fixture', source or self.source, self.storage, execute=True)

    def test_checkout_uses_commit_not_moving_branch(self):
        plan = self.fetch()
        path = Path(plan['destination'])
        self.assertEqual(git(path, 'rev-parse', 'HEAD'), self.first)
        self.assertEqual((path / 'example.txt').read_text(), 'first\n')
        self.assertEqual(self.fetch()['verified_commit'], self.first)

    def test_dirty_tree_is_preserved(self):
        path = Path(self.fetch()['destination'])
        (path / 'example.txt').write_text('user work\n')
        with self.assertRaisesRegex(RuntimeError, 'local changes'):
            self.fetch()
        self.assertEqual((path / 'example.txt').read_text(), 'user work\n')

    def test_other_commit_is_preserved(self):
        path = Path(self.fetch()['destination'])
        with self.assertRaisesRegex(RuntimeError, 'different commit'):
            self.fetch(dict(self.source, commit=self.second))
        self.assertEqual(git(path, 'rev-parse', 'HEAD'), self.first)

    def test_foreign_origin_is_preserved(self):
        path = Path(self.fetch()['destination'])
        git(path, 'remote', 'set-url', 'origin', 'https://example.invalid/foreign.git')
        with self.assertRaisesRegex(RuntimeError, 'different origin'):
            self.fetch()
        self.assertEqual(git(path, 'remote', 'get-url', 'origin'), 'https://example.invalid/foreign.git')

    def test_non_repository_is_preserved(self):
        path = self.storage / 'sources/fixture'
        path.mkdir(parents=True)
        (path / 'notes.txt').write_text('keep\n')
        with self.assertRaisesRegex(RuntimeError, 'not a standalone Git checkout'):
            self.fetch()
        self.assertEqual((path / 'notes.txt').read_text(), 'keep\n')


if __name__ == '__main__':
    unittest.main()
