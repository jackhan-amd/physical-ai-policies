from portable_common import paths,sha256
from nuscenes_expansions import prepare_nuscenes_expansions
import urllib.request,pathlib,zipfile,json,pprint
import torch,numpy as np
from huggingface_hub import snapshot_download
R,M,D=paths();out=R/"artifacts/unidrive-input";out.mkdir(parents=True,exist_ok=True)
receipts=prepare_nuscenes_expansions(R,D)
(out/"expansion-assets.json").write_text(json.dumps(receipts,indent=2))
revision="29d3aa2203c65c42b9931035a171093ca478d79a"
asset=json.loads((R/"artifacts/unidrivevla-checkpoint.json").read_text())
assert asset["revision"]==revision
checkpoint=M/asset["checkpoint_relative"]/"UniDriveVLA_Stage3_Nuscenes_2B.pt"
ck=torch.load(checkpoint,map_location="cpu",weights_only=False,mmap=True);cfg=ck["config"]
if isinstance(cfg,str):text=cfg
else:
 if hasattr(cfg,"to_dict"):cfg=cfg.to_dict()
 text="\n".join(str(k)+" = "+pprint.pformat(v,width=110,sort_dicts=False) for k,v in cfg.items())
(out/"checkpoint-config.py").write_text(text)
weights=ck["module"];anchors=[]
for key,value in weights.items():
 if key.endswith(".anchor") or key.endswith("motion_anchor"):
  path=out/(key.replace(".","_")+".npy");np.save(path,value.detach().float().numpy())
  anchors.append(dict(parameter=key,shape=list(value.shape),checkpoint_dtype=str(value.dtype),constructor_asset=str(path),sha256=sha256(path),use="Constructor only; strict full checkpoint reload required"))
(out/"learned-anchor-assets.json").write_text(json.dumps(anchors,indent=2))
prefix="planning_head.occ_decoder.vae."
vae_state={k[len(prefix):]:v for k,v in weights.items() if k.startswith(prefix)}
assert len(vae_state)==227
vae_path=M/"auxiliary/unidrivevla"/revision/"checkpoint-vae.pt";vae_path.parent.mkdir(parents=True,exist_ok=True)
torch.save(vae_state,vae_path)
vlm_uri="Qwen/Qwen3-VL-2B-Instruct";vlm_revision="89644892e4d85e24eaac8bacfd4f463576704203"
vlm=pathlib.Path(snapshot_download(vlm_uri,revision=vlm_revision,cache_dir=str(M/"huggingface/hub")))
receipt=dict(vlm_uri=vlm_uri,vlm_revision=vlm_revision,vlm_relative=str(vlm.relative_to(M)),vae_relative=str(vae_path.relative_to(M)),vae_sha256=sha256(vae_path),vae_tensor_count=len(vae_state),vae_origin="Exact released full-model checkpoint subset, original dtypes preserved; strict full-model reload required",vae_checkpoint_prefix=prefix,vae_format="Plain227-tensor dictionary, exact full VAE prefix removed; no wrapper",reference_successful_sha256="f9be821cac04cc5524f0207ca5bba302ff90cb7bac25edac38c06088aead7fb8")
(R/"artifacts/unidrive-constructor-assets.json").write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
