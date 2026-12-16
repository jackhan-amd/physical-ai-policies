import argparse,pathlib,site,subprocess,shutil
p=argparse.ArgumentParser()
for name in ["work-root","models-root","data-root"]:p.add_argument("--"+name,type=pathlib.Path,required=True)
p.add_argument("--engine",choices=["unidrive","opendrive"],required=True)
a=p.parse_args();r=a.work_root
if a.engine=="unidrive":
 source=r/"compat-sources/unidrivevla-torch25";expected="9ab5308c8146cd1124d11cbc315144852b56b5bb"
 entries=[source/"third_party/mmcv-1.7.2",source/"third_party/mmdetection3d-1.0.0rc6",source/"nuScenes"]
else:
 source=r/"compat-sources/opendrivevla-torch25";expected="10e8095bc618d508cb70cca37b6956ac4db6e9f3"
 entries=[source,source/"third_party/mmcv_1_7_2",source/"third_party/mmdetection3d_1_0_0rc6"]
assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()==expected
target=pathlib.Path(site.getsitepackages()[0]);(target/(a.engine+"-source.pth")).write_text("\n".join(map(str,entries))+"\n")
if a.engine=="unidrive":
 for child in (source/"qwenvl3/transformers_replace/models").iterdir():
  if child.is_dir():shutil.copytree(child,target/"transformers/models"/child.name,dirs_exist_ok=True)
