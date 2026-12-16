"""Read the model registry and acquire immutable upstream source checkouts."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
IDENTIFIER = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
DOMAINS = {'robotics': 'Robotics', 'driving': 'Autonomous driving'}
KINDS = {
    'reasoning_vla': 'Reasoning VLAs',
    'vla': 'VLA policies',
    'flow_matching_policy': 'Flow-matching VLAs',
    'generalist_policy': 'Generalist policy baselines',
    'world_action_model': 'World action models',
    'diffusion_planner': 'Planner baselines',
}


def load_catalog(root: Path = ROOT) -> tuple[list[dict], dict]:
    models = json.loads((root / 'configs/models.json').read_text(encoding='utf-8'))['models']
    sources = json.loads((root / 'configs/sources.lock.json').read_text(encoding='utf-8'))['sources']
    return models, sources


def validate_catalog(root: Path = ROOT) -> list[str]:
    models, sources = load_catalog(root)
    errors = []
    registry = json.loads((root / 'configs/models.json').read_text(encoding='utf-8'))
    reviewed = json.loads((root / 'configs/reviewed-smokes.json').read_text(encoding='utf-8'))['cases']
    if registry.get('scope') != {'workflows': ['inference', 'fine_tuning'], 'pretraining': False}:
        errors.append('Catalog scope must be inference and fine-tuning from released checkpoints')
    training_sources = json.loads((root / 'configs/training-sources.lock.json').read_text(encoding='utf-8'))['sources']
    seen = set()
    for name, source in list(sources.items()) + list(training_sources.items()):
        if not IDENTIFIER.fullmatch(name):
            errors.append(f'Invalid source id: {name}')
        if not COMMIT.fullmatch(source.get('commit', '')):
            errors.append(f'{name}: expected a full Git commit')
        if not re.fullmatch(r'https://github\.com/[\w.-]+/[\w.-]+\.git', source.get('url', '')):
            errors.append(f'{name}: expected a public GitHub source URL')
    used = set()
    for model in models:
        name = model['id']
        if name in seen or not IDENTIFIER.fullmatch(name):
            errors.append(f'Duplicate or invalid model id: {name}')
        seen.add(name)
        if model['domain'] not in {'robotics', 'driving'}:
            errors.append(f'{name}: invalid domain')
        if model.get('kind') not in KINDS:
            errors.append(f'{name}: invalid model kind')
        if model['source'] not in sources:
            errors.append(f'{name}: unknown source')
        used.add(model['source'])
        recipe = (root / model['recipe']).resolve()
        if not recipe.is_relative_to((root / 'recipes').resolve()) or not recipe.is_file():
            errors.append(f'{name}: missing or invalid recipe')
        if set(model['validation']) != {'inference', 'fine_tuning', 'serving'}:
            errors.append(f'{name}: inference, serving and fine-tuning validation must be separate')
        for workflow, state in model['validation'].items():
            status = state.get('status')
            if status == 'SMOKE_PASS':
                case = reviewed.get(state.get('configuration'), {})
                source_pin = sources.get(model['source'], {})
                if state.get('source') is not None:
                    override = training_sources.get(state['source'], {})
                    if (workflow != 'fine_tuning' or not COMMIT.fullmatch(override.get('commit', ''))
                            or override.get('model') != name):
                        errors.append(f'{name}/{workflow}: invalid independently pinned training source')
                    source_pin = override
                if (state.get('backend') != 'rocm' or case.get('model') != name
                        or case.get('source_commit') != source_pin.get('commit')
                        or case.get('workflows', {}).get(workflow, {}).get('status') != 'SMOKE_PASS'):
                    errors.append(f'{name}/{workflow}: missing matching reviewed smoke configuration')
                elif case:
                    adapter = (root / case.get('adapter', '')).resolve()
                    if (not adapter.is_relative_to((root / 'recipes').resolve())
                            or not adapter.is_file()
                            or hashlib.sha256(adapter.read_bytes()).hexdigest() != case.get('adapter_sha256')):
                        errors.append(f'{name}/{workflow}: adapter changed since smoke review')
            elif status in {'NOT_RUN', 'NOT_REVIEWED', 'BLOCKED_INPUT_ACCESS'}:
                if state.get('backend') is not None:
                    errors.append(f'{name}/{workflow}: unvalidated workflow cannot claim a backend')
                if status == 'BLOCKED_INPUT_ACCESS' and not state.get('reason'):
                    errors.append(f'{name}/{workflow}: missing input access blocker')
            else:
                errors.append(f'{name}/{workflow}: unknown validation state')
        revision = model.get('checkpoint', {}).get('revision')
        if revision is not None and not COMMIT.fullmatch(revision):
            errors.append(f'{name}: checkpoint revision must be immutable')
        if not model.get('checkpoint', {}).get('reference', '').startswith('https://'):
            errors.append(f'{name}: missing checkpoint reference')
    for name in sources.keys() - used:
        errors.append(f'{name}: unused source lock')
    return errors


def _git(args: list[str], cwd: Path | None = None) -> str:
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1', GIT_TERMINAL_PROMPT='0')
    result = subprocess.run(['git', *args], cwd=cwd, env=env,
                            capture_output=True, text=True, check=True, timeout=180)
    return result.stdout.strip()


def source_destination(storage: Path, source_id: str) -> Path:
    if not IDENTIFIER.fullmatch(source_id):
        raise ValueError('Invalid source identifier')
    base = storage.expanduser().resolve() / 'sources'
    target = base / source_id
    # Existing symlinks/junctions must not redirect a checkout into another tree.
    if target.resolve() != target or base.resolve() != base:
        raise ValueError('Source directory redirects through a symlink or junction')
    return target


def fetch_source(source_id: str, source: dict, storage: Path, *, execute: bool = False) -> dict:
    if not COMMIT.fullmatch(source.get('commit', '')):
        raise ValueError('A full source commit is required')
    target = source_destination(storage, source_id)
    plan = dict(source=source_id, url=source['url'], commit=source['commit'],
                destination=str(target), operation='source_checkout',
                downloads_weights=False, runs_inference=False, execute=execute)
    if not execute:
        return plan
    if target.exists():
        # Refuse non-repositories, a different remote, dirty trees or other commits.
        # Do not reset, clean, pull or move a user's checkout.
        if not (target / '.git').is_dir():
            raise RuntimeError('Destination exists and is not a standalone Git checkout')
        if _git(['remote', 'get-url', 'origin'], target) != source['url']:
            raise RuntimeError('Existing checkout has a different origin')
        if _git(['status', '--porcelain', '--untracked-files=normal'], target):
            raise RuntimeError('Existing checkout has local changes')
        if _git(['rev-parse', 'HEAD'], target) != source['commit']:
            raise RuntimeError('Existing checkout is at a different commit')
    else:
        target.mkdir(parents=True)
        _git(['init'], target)
        _git(['remote', 'add', 'origin', source['url']], target)
        _git(['fetch', '--depth=1', '--no-tags', 'origin', source['commit']], target)
        _git(['-c', 'advice.detachedHead=false', 'checkout', '--detach', source['commit']], target)
    if _git(['rev-parse', 'HEAD'], target) != source['commit']:
        raise RuntimeError('Checkout commit does not match the lock')
    plan['verified_commit'] = source['commit']
    return plan
