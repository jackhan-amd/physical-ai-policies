"""Catalog inspection and source acquisition; no implicit GPU execution."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from .catalog import DOMAINS, KINDS, ROOT, fetch_source, load_catalog, validate_catalog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    listing = sub.add_parser('list', help='List registered candidates and validation state')
    listing.add_argument('--domain', choices=['robotics', 'driving'])
    listing.add_argument('--kind', choices=list(KINDS))
    sub.add_parser('check', help='Check catalog, source pins and recipe references')
    plan = sub.add_parser('plan', help='Show source, checkpoint and remaining run prerequisites')
    plan.add_argument('model')
    fetch = sub.add_parser('fetch', help='Preview or acquire a pinned source checkout')
    fetch.add_argument('model')
    fetch.add_argument('--storage-root', type=Path,
                       default=Path(os.environ.get('POLICY_STORAGE_ROOT', ROOT / '.runtime')))
    fetch.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    errors = validate_catalog()
    if errors:
        parser.exit(1, '\n'.join(errors) + '\n')
    models, sources = load_catalog()
    if args.command == 'check':
        print(f'Catalog checked: {len(models)} candidates, {len(sources)} pinned sources. '
              'GPU validation is not implied.')
        return 0
    if args.command == 'list':
        for domain, title in DOMAINS.items():
            selected = [m for m in models if m['domain'] == domain
                        and (args.domain is None or domain == args.domain)
                        and (args.kind is None or m['kind'] == args.kind)]
            if not selected:
                continue
            print(f'\n{title}\n' + '=' * len(title))
            for kind, label in KINDS.items():
                group = [m for m in selected if m['kind'] == kind]
                if group:
                    print(f'\n  {label}')
                    print(f'    {"MODEL":24} {"INFERENCE":20} {"SERVING":20} {"FINE-TUNING":13} NAME')
                    for model in group:
                        print(f'    {model["id"]:24} '
                              f'{model["validation"]["inference"]["status"]:20} '
                              f'{model["validation"]["serving"]["status"]:20} '
                              f'{model["validation"]["fine_tuning"]["status"]:13} {model["name"]}')
        return 0
    model = next((m for m in models if m['id'] == args.model), None)
    if model is None:
        parser.error(f'Unknown model: {args.model}')
    source = sources[model['source']]
    if args.command == 'plan':
        print(json.dumps(dict(model=model, source=source,
            gpu_recipe_ready={w: s['status'] == 'SMOKE_PASS' for w, s in model['validation'].items()},
            remaining={
                'inference': ['Resolve immutable checkpoint revision and asset hashes',
                              'Prepare an isolated ROCm environment and supplied example inputs',
                              'Record effective parameters and validate a bounded GPU adapter'],
                'serving': ['Exercise the publisher server with real request/response calls',
                            'Assert trained weights, HIP device, output shapes and finite values',
                            'Keep transport timing separate from model-only timing'],
                'fine_tuning': ['Review public fine-tuning code and supported adaptation methods',
                                'Pin the base checkpoint, dataset and held-out split',
                                'Record trainable modules, optimizer and effective batch settings',
                                'Validate updates, checkpoint reload and held-out evaluation']},
            pretraining_in_scope=False), indent=2))
    else:
        try:
            print(json.dumps(fetch_source(model['source'], source, args.storage_root,
                                          execute=args.execute), indent=2))
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            parser.exit(1, f'Source checkout failed: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
