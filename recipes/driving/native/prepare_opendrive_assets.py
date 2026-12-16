from portable_common import paths,sha256
from nuscenes_expansions import prepare_nuscenes_expansions
import urllib.request,json
R,M,D=paths();prepare_nuscenes_expansions(R,D);root=D/"opendrive-publisher-assets";root.mkdir(parents=True,exist_ok=True)
specs=[("nuscenes_infos_temporal_val.pkl","https://github.com/OpenDriveLab/UniAD/releases/download/v1.0/nuscenes_infos_temporal_val.pkl",207319503,"bd76d56d0e943f7dbf9b62a2fc1f8f5ab4644e2109737781a995f4b066b30460"),("cached_nuscenes_info.pkl","https://drive.usercontent.google.com/download?id=16X0_-v-iXP9hVLNaDMmIiGhZKj24YOnb&export=download&confirm=t",750641042,"cad0b1950dae4a2095e8a1c43809473a459b110b5ec6f260fac53ad98300776b")]
receipts=[]
for name,url,size,digest in specs:
 path=root/name
 if not path.exists():
  partial=path.with_suffix(".partial")
  with urllib.request.urlopen(url,timeout=60) as response,partial.open("wb") as f:
   assert "text/html" not in response.headers.get("Content-Type","")
   while block:=response.read(8*1024*1024):f.write(block)
  assert partial.stat().st_size==size;partial.replace(path)
 assert path.stat().st_size==size and sha256(path)==digest
 receipts.append(dict(file=name,url=url,bytes=size,sha256=digest))
(R/"artifacts").mkdir(exist_ok=True);(R/"artifacts/opendrive-publisher-assets.json").write_text(json.dumps(receipts,indent=2));print(json.dumps(receipts))
