from portable_common import paths,sha256
import pathlib,subprocess,sys,zipfile,json
R,M,D=paths();dest=R/"runtimes/unidrive-geos-3.11.4";dest.mkdir(parents=True,exist_ok=True)
wheel_dir=R/"wheels/geos-source";wheel_dir.mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,"-m","pip","download","--only-binary=:all:","--no-deps","shapely==2.0.7","--dest",str(wheel_dir)],check=True)
wheels=list(wheel_dir.glob("shapely-2.0.7-cp312-*.whl"));assert len(wheels)==1
with zipfile.ZipFile(wheels[0]) as z:
 for name in z.namelist():
  base=pathlib.Path(name).name
  if ("/" not in name):continue
  if base.startswith("libgeos") or base=="LICENSE_GEOS":(dest/base).write_bytes(z.read(name))
for alias in ["libgeos_c.so","libgeos_c.so.1"]:
 path=dest/alias
 if path.is_symlink():path.unlink()
 path.symlink_to("libgeos_c-1e72bdae.so.1.17.4")
expected={"libgeos-e4f0e0c1.so.3.11.4":"0740bcd8875d89da579e6e26c4dbf6db3433b3c612c036f94bf095f109f0dfb8","libgeos_c-1e72bdae.so.1.17.4":"8e95999d99584eb610f218d73a9d01cfcede1988363986d35891783754fce068"}
for name,digest in expected.items():assert sha256(dest/name)==digest,name
receipt={"status":"LOCAL_GEOS_READY","source":"shapely2.0.7 official wheel, libraries only; Shapely1.8.5 API unchanged","wheel_sha256":sha256(wheels[0]),"files":expected,"license":"LICENSE_GEOS","global_changes":False}
(dest/"receipt.json").write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
