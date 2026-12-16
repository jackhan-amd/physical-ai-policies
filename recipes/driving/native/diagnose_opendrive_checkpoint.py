from portable_common import paths
import os,json,struct,collections,torch
from llava.model.language_model.llava_qwen import LlavaQwenConfig,LlavaQwenForCausalLM
R,M,D=paths();os.chdir(R/"compat-sources/opendrivevla-torch25")
asset=json.loads((R/"artifacts/opendrivevla-checkpoint.json").read_text())
assert asset["revision"]=="5b219caae79ae65b7068fc9cf442220b75f07dff"
p=M/asset["checkpoint_relative"]
with (p/"model.safetensors").open("rb") as f:
 n=struct.unpack("<Q",f.read(8))[0];header=json.loads(f.read(n))
keys=[k for k in header if k!="__metadata__"];vision=[k for k in keys if "vision_tower" in k]
cfg=LlavaQwenConfig.from_pretrained(str(p),local_files_only=True)
cfg.image_aspect_ratio="pad";cfg.vision_tower_test_mode=True
model,loading=LlavaQwenForCausalLM.from_pretrained(str(p),config=cfg,torch_dtype=torch.float16,device_map={"":"cpu"},low_cpu_mem_usage=True,attn_implementation="eager",output_loading_info=True,local_files_only=True)
state=model.state_dict();mismatch=[k for k in keys if k in state and header[k]["shape"]!=list(state[k].shape)]
receipt=dict(status="CPU_CHECKPOINT_DIAGNOSTIC",gpu_execution="NOT_RUN",forward_execution="NOT_RUN",checkpoint_tensors=len(keys),vision_checkpoint_tensors=len(vision),loading_info=loading,checkpoint_model_shape_mismatches=mismatch,checkpoint_keys_not_in_model=[k for k in keys if k not in state],model_state_keys_not_in_checkpoint=[k for k in state if k not in header],parameter_devices=sorted({str(x.device) for x in model.parameters()}))
(R/"artifacts").mkdir(exist_ok=True);(R/"artifacts/opendrive-loading-diagnostic.json").write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
