"""Extract one released driving log or route for bounded serving preparation."""
import argparse
import json
from pathlib import Path
import tarfile
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True)
p.add_argument('--data-root',type=Path,required=True)
p.add_argument('--only',action='append',choices=['openscene-mini','simlingo'])
a=p.parse_args()
receipts=[]
for name in ['openscene-mini','simlingo']:
    if a.only and name not in a.only:continue
    item=json.loads((a.work_root/'artifacts'/f'{name}-dataset-assets.json').read_text())
    root=a.data_root/item['storage_relative']
    target=root/'selected-case'
    target.mkdir(parents=True,exist_ok=True)
    if name=='openscene-mini':
        archives=[root/'openscene-v1.1/openscene_metadata_mini.tgz',
                  root/'openscene-v1.1/openscene_sensor_mini_camera/openscene_sensor_mini_camera_5.tgz',
                  root/'openscene-v1.1/openscene_sensor_mini_lidar/openscene_sensor_mini_lidar_5.tgz']
        log='2021.06.09.14.58.55_veh-35_01894_02311'
        def selected(member):
            parts=Path(member.name).parts
            return log in parts or member.name.endswith('/'+log+'.pkl')
    else:
        archives=[root/x for x in item['files'] if x.endswith('.tar.gz')]
        log='Town10_Rep0_Town10HD_Scenario4_28_route0_01_12_02_13_38'
        def selected(member):return log in Path(member.name).parts
    count=0
    for path in archives:
        with tarfile.open(path,'r|gz') as archive:
            for member in archive:
                if selected(member):
                    archive.extract(member,path=target,filter='data')
                    count+=member.isfile()
    assert count>0
    receipt=dict(dataset=name,revision=item['revision'],selected_log=log,files=count,
                 case_relative=str(target.relative_to(a.data_root)),status='INPUT_EXTRACTED',
                 quality_evaluation='NOT_RUN',split='mini' if name=='openscene-mini' else 'training')
    receipts.append(receipt)
    (a.work_root/'artifacts'/f'{name}-recorded-case.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)
