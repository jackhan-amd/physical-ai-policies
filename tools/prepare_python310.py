"""Install a checksum-pinned, complete Python 3.10 runtime in disposable storage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import urllib.request
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True)
p.add_argument('--upgrade-environment')
a=p.parse_args()
root=a.work_root.resolve()
url='https://github.com/astral-sh/python-build-standalone/releases/download/20251120/cpython-3.10.19%2B20251120-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
expected='52c76e1cb7f4cb3fbb36ff3ad9f2bbad0396f87e3c6bb43f24e5d0097b01bf35'
archive=root/'cache/python310-20251120.tar.gz'
archive.parent.mkdir(parents=True,exist_ok=True)
if not archive.exists():urllib.request.urlretrieve(url,archive)
with archive.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
assert actual==expected,'Runtime archive checksum mismatch'
target=root/'runtimes/python310-20251120'
python=target/'python/bin/python3.10'
if not python.exists():
    target.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'r:gz') as source:source.extractall(target,filter='data')
process_env=dict(os.environ)
process_env['LD_LIBRARY_PATH']=str(target/'python/lib')+os.pathsep+process_env.get('LD_LIBRARY_PATH','')
if a.upgrade_environment:
    assert re.fullmatch(r'[a-z0-9][a-z0-9-]*',a.upgrade_environment)
    venv=root/'envs'/a.upgrade_environment
    assert venv.resolve().is_relative_to((root/'envs').resolve())
    subprocess.run([str(python),'-m','venv','--upgrade','--symlinks',str(venv)],check=True,env=process_env)
    for name in ['python','python3','python3.10']:
        link=venv/'bin'/name
        if link.exists() or link.is_symlink():link.unlink()
        link.symlink_to(python)
    check_python=venv/'bin/python'
else:check_python=python
subprocess.run([str(check_python),'-c',
 'import bz2,lzma,ssl,sqlite3,sys; value=b"runtime-check"; assert bz2.decompress(bz2.compress(value))==value; assert lzma.decompress(lzma.compress(value))==value; print(sys.version); print("COMPLETE_STDLIB_OK")'],check=True,env=process_env)
receipt=dict(python='3.10.19',distribution='astral-sh/python-build-standalone',release='20251120',
             source=url,sha256=expected,stdlib_check='bz2,lzma,ssl,sqlite3')
(root/'artifacts').mkdir(exist_ok=True)
(root/'artifacts/python310-runtime.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
