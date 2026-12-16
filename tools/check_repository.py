"""Check local document links and publication inputs without running a model."""
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy_lab.catalog import validate_catalog


def main():
    errors = validate_catalog()
    files = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        cwd=ROOT).decode('utf-8').split('\0')
    for name in sorted(set(files) - {''}):
        path = ROOT / name
        if path.suffix.lower() in {'.safetensors', '.ckpt', '.pt', '.pth', '.mp4', '.zip'}:
            errors.append(f'{name}: runtime payload in publication inputs')
        if path.suffix.lower() not in {'.md', '.py', '.json', '.toml', '.yml', '.yaml'}:
            continue
        text = path.read_text(encoding='utf-8')
        if re.search(r'(?:[A-Za-z]:[\\/]Users[\\/]|/home/[a-z][\w.-]*/|/mnt/hammerspace/[A-Za-z0-9])', text):
            errors.append(f'{name}: machine-specific path')
        if re.search(r'hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}', text):
            errors.append(f'{name}: token-like string')
        if path.suffix == '.md':
            for link in re.findall(r'\]\(([^)]+)\)', text):
                target = link.split('#', 1)[0]
                if not target or re.match(r'[a-zA-Z][\w+.-]*:', target):
                    continue
                resolved = (path.parent / unquote(target)).resolve()
                if not resolved.is_relative_to(ROOT) or not resolved.exists():
                    errors.append(f'{name}: unresolved local link: {link}')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print('Catalog, local document links and publication inputs checked; no GPU execution.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
