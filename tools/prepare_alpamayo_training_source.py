"""Acquire the independently pinned official Alpamayo training recipes."""
import argparse,json,sys
from pathlib import Path
project=Path(__file__).resolve().parents[1];sys.path.insert(0,str(project))
from policy_lab.catalog import fetch_source
p=argparse.ArgumentParser();p.add_argument('--work-root',type=Path,required=True);a=p.parse_args()
source=json.loads((project/'configs/training-sources.lock.json').read_text())['sources']['alpamayo-recipes']
record=fetch_source('alpamayo-recipes',source,a.work_root,execute=True)
(a.work_root/'artifacts').mkdir(parents=True,exist_ok=True)
(a.work_root/'artifacts/alpamayo-training-source.json').write_text(json.dumps(record,indent=2)+chr(10));print('ALPAMAYO_TRAINING_SOURCE_VERIFIED',flush=True)
