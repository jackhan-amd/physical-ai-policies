"""Download the recorded RLDS dataset linked by Octo's ALOHA fine-tuning example."""
import argparse,hashlib,json,urllib.request,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--work-root',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);a=p.parse_args()
url='https://rail.eecs.berkeley.edu/datasets/example_sim_data.zip'
etag='"18fb2614-60c743d51778a"';size=419112468
root=a.data_root/'octo-aloha-example';root.mkdir(parents=True,exist_ok=True)
archive=root/'example_sim_data.zip'
if not archive.exists():
    partial=archive.with_suffix('.partial')
    with urllib.request.urlopen(urllib.request.Request(url,headers={'If-Match':etag}),timeout=120) as response,partial.open('wb') as out:
        assert 'text/html' not in response.headers.get('Content-Type','')
        while block:=response.read(8*1024*1024):out.write(block)
    assert partial.stat().st_size==size;partial.replace(archive)
assert archive.stat().st_size==size
with archive.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
assert digest=='06b33da517490e582be2011d7c12aa3d63aecef9a54dc8cb531ca26ce08b579e'

target=root/'data';target.mkdir(exist_ok=True)
if not (root/'extracted.json').exists():
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            assert (target/member.filename).resolve().is_relative_to(target.resolve())
        source.extractall(target)
    (root/'extracted.json').write_text(json.dumps({'sha256':digest}))
datasets=list(target.rglob('aloha_sim_cube_scripted_dataset'))
assert len(datasets)==1,datasets
result=dict(dataset='aloha_sim_cube_scripted_dataset',uri=url,etag=etag,sha256=digest,bytes=size,
            dataset_root_relative=str(datasets[0].parent.relative_to(a.data_root)),status='DATA_READY',
            publisher_example='examples/02_finetune_new_observation_action.py')
(a.work_root/'artifacts/octo-finetune-assets.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
