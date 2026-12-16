"""Official nuScenes CAN/maps acquisition shared by independent model preparations."""
import argparse,json,pathlib,urllib.request,zipfile
from portable_common import sha256
SPECS=[("can_bus.zip",780974697,"3c68b94c001e8bd05a19886ecb2c6854e0cd69d7005ed9a94d13d45d2951e83f","data"),("nuScenes-map-expansion-v1.3.zip",398535531,"9dbc80a095b6b28d9b79fc9a43471a750dc92ca78c6d0db288fd92b34be5a144","data/maps")]
def prepare_nuscenes_expansions(work_root,data_root,verify_only=False):
    work_root=pathlib.Path(work_root);base=pathlib.Path(data_root)/"nuscenes-mini"
    base.mkdir(parents=True,exist_ok=True);receipts=[]
    for name,size,digest,relative in SPECS:
        url="https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/"+name
        path=base/name;extract=base/relative
        if not path.exists() or path.stat().st_size!=size:
            assert not verify_only,"Missing cached archive: "+str(path)
            partial=path.with_suffix(".partial")
            with urllib.request.urlopen(url,timeout=60) as response,partial.open("wb") as stream:
                assert "zip" in response.headers.get("Content-Type","")
                while block:=response.read(8*1024*1024):stream.write(block)
            assert partial.stat().st_size==size;partial.replace(path)
        assert sha256(path)==digest,"Archive checksum mismatch: "+name
        if not verify_only:
            with zipfile.ZipFile(path) as archive:
                for item in archive.infolist():
                    assert (extract/item.filename).resolve().is_relative_to(extract.resolve())
                archive.extractall(extract)
        receipts.append(dict(url=url,bytes=size,sha256=digest,archive=str(path),extraction=str(extract),verify_only=verify_only))
    target=work_root/"artifacts/nuscenes-expansion-assets.json";target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(receipts,indent=2))
    return receipts
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work-root",type=pathlib.Path,required=True)
    p.add_argument("--data-root",type=pathlib.Path,required=True)
    p.add_argument("--models-root",type=pathlib.Path)
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    print(json.dumps(prepare_nuscenes_expansions(a.work_root,a.data_root,a.verify_only)),flush=True)
