"""Audit a bounded run of the publisher GR00T fine-tuning entry point."""
import argparse,ast,copy,gc,json,os,runpy,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser()
 for key in ['work-root','models-root','data-root','output']:p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 source=a.work_root/'sources/groot';sys.path.insert(0,str(source))
 os.environ.update(GROOT_SKIP_HF_MODEL_WEIGHTS='0',WANDB_MODE='disabled',WANDB_DISABLED='true')
 os.environ.pop('PYTEST_CURRENT_TEST',None)
 import torch,transformers
 from transformers import Trainer,TrainerCallback
 assert torch.version.hip and torch.cuda.device_count()==1
 props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
 torch.backends.cuda.preferred_blas_library('cublas');torch.manual_seed(42)
 import faulthandler
 faulthandler.enable();faulthandler.dump_traceback_later(240,repeat=True)
 asset=json.loads((a.work_root/'artifacts/groot-n1.7-checkpoint.json').read_text())
 data=json.loads((a.work_root/'artifacts/groot-finetune-assets.json').read_text());assert data['status']=='DATA_READY'
 trained=a.models_root/'smoke-checkpoints'/a.output.parent.name/'groot-droid';trained.mkdir(parents=True,exist_ok=True)
 audit=dict(losses=[],updates=[],parameter_changed=False);holder={}
 class Audit(TrainerCallback):
  def on_train_begin(self,args,state,control,model=None,optimizer=None,**kwargs):
   assert all(x.device.type=='cuda' for x in model.parameters())
   audit['training_args']=args.to_dict();audit['trainable_parameters']=sum(x.numel() for x in model.parameters() if x.requires_grad)
   audit['parameter_dtypes']=sorted({str(x.dtype) for x in model.parameters()})
   audit['optimizer_class']=type(optimizer).__name__
   print('NATIVE_TRAINING_ON_GPU',flush=True)
  def on_pre_optimizer_step(self,args,state,control,model=None,**kwargs):
   grads=[(n,x) for n,x in model.named_parameters() if x.requires_grad and x.grad is not None]
   assert grads and all(x.grad.device.type=='cuda' and torch.isfinite(x.grad).all() for _,x in grads)
   candidates=[(n,x) for n,x in grads if x.numel()<=1000000 and torch.count_nonzero(x.grad)]
   assert candidates
   n,x=candidates[0];holder['checked_name']=n;holder['checked_param']=x;holder['previous']=x.detach().clone()
  def on_optimizer_step(self,args,state,control,**kwargs):
   x=holder['checked_param'];assert torch.isfinite(x).all()
   changed=not torch.equal(holder['previous'],x.detach());audit['parameter_changed']|=changed
   audit['updates'].append(dict(step=int(state.global_step)+1,all_gradients_finite=True,checked_parameter=holder['checked_name'],checked_parameter_changed=changed))
   print('NATIVE_OPTIMIZER_UPDATE',int(state.global_step)+1,changed,flush=True)
 original_init=Trainer.__init__
 def init(trainer,*args,**kwargs):
  original_init(trainer,*args,**kwargs);trainer.args.logging_steps=1;trainer.add_callback(Audit());holder['trainer']=trainer
 Trainer.__init__=init
 from gr00t.experiment.trainer import Gr00tTrainer
 original_loss=Gr00tTrainer.compute_loss
 def loss(trainer,model,inputs,*args,**kwargs):
  value=original_loss(trainer,model,inputs,*args,**kwargs);scalar=value[0] if isinstance(value,tuple) else value
  assert scalar.device.type=='cuda' and torch.isfinite(scalar)
  audit['losses'].append(float(scalar.detach()));return value
 Gr00tTrainer.compute_loss=loss
 cmd=['--base_model_path',str(a.models_root/asset['checkpoint_relative']),'--dataset_path',str(a.data_root/data['dataset_relative']),'--embodiment_tag','OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT','--num_gpus','1','--output_dir',str(trained),'--save_steps','3','--save_total_limit','1','--max_steps','3','--warmup_ratio','0.05','--weight_decay','1e-5','--learning_rate','1e-4','--global_batch_size','1','--gradient_accumulation_steps','1','--dataloader_num_workers','2','--shard_size','16','--num_shards_per_epoch','8','--episode_sampling_rate','1.0','--data_loader','stock','--save_only_model']
 audit['native_arguments']=cmd
 import gr00t.experiment.experiment as native_experiment
 original_run=native_experiment.run
 def rocm_run(config):
  config.training.tf32=False
  audit['rocm_overrides']={'training.tf32':False,'reason':'Transformers CUDA-specific TF32 capability gate; native BF16 training retained'}
  return original_run(config)
 native_experiment.run=rocm_run
 sys.argv=[str(source/'gr00t/experiment/launch_finetune.py'),*cmd]
 start=time.perf_counter();runpy.run_path(sys.argv[0],run_name='__main__')
 trainer=holder['trainer'];assert int(trainer.state.global_step)==3 and len(audit['updates'])==3 and audit['parameter_changed']
 assert len(audit['losses'])>=3
 name=holder['checked_name'];reference=holder['checked_param'].detach().cpu().clone()
 saved=trained/'checkpoint-3';assert (saved/'config.json').exists() and (saved/'processor_config.json').exists()
 audit['native_trainer_state']=trainer.state.to_dict() if hasattr(trainer.state,'to_dict') else dict(global_step=int(trainer.state.global_step),log_history=trainer.state.log_history)
 holder.clear();del trainer;gc.collect();torch.cuda.empty_cache()
 from gr00t.policy.gr00t_policy import Gr00tPolicy
 original_loader=transformers.AutoModel.from_pretrained;loading={}
 def checked(*args,**kwargs):
  value,info=original_loader(*args,**kwargs,output_loading_info=True)
  assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
  loading['strict_reload_clean']=True;return value
 transformers.AutoModel.from_pretrained=checked
 policy=Gr00tPolicy(embodiment_tag='OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT',model_path=str(saved),device='cuda:0',strict=True)
 actual=dict(policy.model.named_parameters())[name].detach().cpu();assert torch.equal(reference.to(actual.dtype),actual)
 import numpy as np
 fixture=source/'tests/gr00t/policy/test_gr00t_policy_gpu.py';tree=ast.parse(fixture.read_text())
 factory=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_build_observation');namespace={'np':np}
 exec(compile(ast.Module(body=[factory],type_ignores=[]),str(fixture),'exec'),namespace)
 observation=namespace['_build_observation'](policy,batch_size=1,seed=42)
 torch.manual_seed(42);response=policy.get_action(observation)
 actions=response[0] if isinstance(response,tuple) else response
 assert actions and all(np.isfinite(np.asarray(x)).all() for x in actions.values())
 audit.update(status='FINE_TUNING_SMOKE_PASS',model='groot-n1.7',workflow='Publisher DROID checkpoint fine-tuning',source_commit='83485ee431d67abd90f3d7032e917df368bef05f',device=props.name,architecture=props.gcnArchName,visible_gpus=1,backend='rocm',torch=torch.__version__,hip=torch.version.hip,transformers=transformers.__version__,base_checkpoint_revision=asset['revision'],dataset_source_commit=data['source_commit'],dataset_file_hashes=data['files'],optimizer_steps=3,strict_reload_clean=loading['strict_reload_clean'],checked_parameter_reload_matches=True,reloaded_parameter_dtype=str(actual.dtype),inference_fixture='Publisher _build_observation, synthetic contract input after real-data training',inference_action_shapes={k:list(np.asarray(v).shape) for k,v in actions.items()},inference_actions_finite=True,saved_checkpoint_relative=str(saved.relative_to(a.models_root)),diagnostic_total_wall_s=time.perf_counter()-start,convergence_evaluation='NOT_RUN',held_out_quality_evaluation='NOT_RUN',training_throughput_benchmark='NOT_RUN',optimizer_state_resume_evaluated=False,external_tracking_disabled=True)
 (a.output/'result.json').write_text(json.dumps(audit,indent=2,default=str));print(json.dumps(audit,indent=2,default=str),flush=True)
 faulthandler.cancel_dump_traceback_later()

if __name__=='__main__':main()
