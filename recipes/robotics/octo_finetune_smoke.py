"""Bound the publisher Octo ALOHA fine-tuning example and verify GPU updates."""
import argparse,ast,copy,hashlib,json,os,subprocess,time
from pathlib import Path
from types import SimpleNamespace
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True);p.add_argument('--models-root',type=Path,required=True)
p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--checkpoint-output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
os.environ.update(JAX_PLATFORMS='rocm',XLA_PYTHON_CLIENT_PREALLOCATE='false',WANDB_MODE='offline',
                  WANDB_DIR=str(a.output),HF_HOME=str(a.models_root/'huggingface'),
                  HF_HUB_CACHE=str(a.models_root/'huggingface/hub'))
import sys
source=a.work_root/'sources/octo';sys.path.insert(0,str(source))
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU');tf.random.set_seed(42)
import jax
import jax.numpy as jnp
if not hasattr(jax.random,'KeyArray'):jax.random.KeyArray=jax.Array
import numpy as np
import flax
import optax
from absl import logging
from octo.data.dataset import make_single_dataset
from octo.model.components.action_heads import L1ActionHead
from octo.model.components.tokenizers import LowdimObsTokenizer
from octo.model.octo_model import OctoModel
from octo.utils.spec import ModuleSpec
from octo.utils.train_utils import freeze_weights,merge_params,process_text,TrainState

devices=jax.devices();assert len(devices)==1 and devices[0].platform=='gpu'
assert 'rocm' in devices[0].client.platform_version.lower()
hardware=subprocess.check_output(['rocminfo'],text=True)
import re
assert re.search(r'Marketing Name:\s+AMD Instinct',hardware) and 'gfx942' in hardware
asset=json.loads((a.work_root/'artifacts/octo-checkpoint.json').read_text())
data_asset=json.loads((a.work_root/'artifacts/octo-finetune-assets.json').read_text())
flags=SimpleNamespace(batch_size=1,pretrained_path=str(a.models_root/asset['checkpoint_relative']),
    data_dir=str(a.data_root/data_asset['dataset_root_relative']),save_dir=str(a.checkpoint_output),freeze_transformer=False)
script=source/'examples/02_finetune_new_observation_action.py'
tree=ast.parse(script.read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
body=[]
for node in main.body:
    if isinstance(node,ast.For):break  # Replace only the unbounded 5000-update driver.
    if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
        func=node.value.func
        if isinstance(func,ast.Attribute) and isinstance(func.value,ast.Name) and func.value.id=='wandb':continue
        if isinstance(func,ast.Name) and func.id=='initialize_compilation_cache':continue
    body.append(copy.deepcopy(node))

class BoundedShuffle(ast.NodeTransformer):
    def visit_Call(self,node):
        self.generic_visit(node)
        if isinstance(node.func,ast.Attribute) and node.func.attr=='shuffle':
            node.args=[ast.Constant(128)]
            node.keywords.append(ast.keyword(arg='seed',value=ast.Constant(42)))
        return node

module=BoundedShuffle().visit(ast.Module(body=body,type_ignores=[]))
# Preserve the native loss, gradients and optimizer update; return diagnostic
# reductions from that same backward pass so every update can be checked.
train_step=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='train_step')
assert isinstance(train_step.body[-1],ast.Return)
train_step.body[-1]=ast.parse('''return new_state, dict(metrics=info, loss=loss,
    gradients_finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(grads)])),
    gradient_norm=optax.global_norm(grads))''').body[0]
ast.fix_missing_locations(module)
namespace=dict(FLAGS=flags,logging=logging,tf=tf,jax=jax,jnp=jnp,optax=optax,
 OctoModel=OctoModel,make_single_dataset=make_single_dataset,ModuleSpec=ModuleSpec,
 LowdimObsTokenizer=LowdimObsTokenizer,L1ActionHead=L1ActionHead,merge_params=merge_params,
 process_text=process_text,freeze_weights=freeze_weights,TrainState=TrainState)
exec(compile(module,str(script),'exec'),namespace)
state=jax.device_put(namespace['train_state'],devices[0])
iterator=namespace['train_data_iter'];batch=namespace['example_batch']
print('TRAIN_STATE_ON_GPU',flush=True)
assert all(x.device.platform=='gpu' for x in jax.tree_util.tree_leaves(state.model.params))
initial=state.model.params
stats=state.model.dataset_statistics
normalization=stats['action'] if 'action' in stats else stats[next(iter(stats))]['action']

def infer(model):
    result=model.sample_actions(batch['observation'],batch['task'],rng=jax.random.PRNGKey(42),
                                unnormalization_statistics=normalization)
    result.block_until_ready();value=np.asarray(result)
    assert value.shape==(1,50,14) and np.isfinite(value).all(),value.shape
    return value

before=infer(state.model);updates=[]
print('INFERENCE_BEFORE_FINITE',flush=True)
for index in range(3):
    current=batch if index==0 else next(iterator)
    start=time.perf_counter();state,info=namespace['train_step'](state,current)
    info=jax.device_get(info)
    assert bool(info['gradients_finite']) and np.isfinite(info['loss']) and np.isfinite(info['gradient_norm'])
    finite=jax.tree_util.tree_map(lambda x:jnp.all(jnp.isfinite(x)),state.model.params)
    assert all(bool(x) for x in jax.device_get(jax.tree_util.tree_leaves(finite)))
    print(f'OPTIMIZER_UPDATE {index+1} loss={float(info["loss"])}',flush=True)
    updates.append(dict(step=index+1,loss=float(info['loss']),gradient_norm=float(info['gradient_norm']),
                        diagnostic_update_wall_s=time.perf_counter()-start))
differences=jax.tree_util.tree_map(lambda x,y:jnp.max(jnp.abs(x-y)),state.model.params,initial)
max_change=max(float(x) for x in jax.device_get(jax.tree_util.tree_leaves(differences)))
assert max_change>0 and int(state.step)==3
after=infer(state.model)
state.model.save_pretrained(step=3,checkpoint_path=str(a.checkpoint_output))
reloaded=OctoModel.load_pretrained(str(a.checkpoint_output),step=3)
restored=infer(reloaded)
assert np.allclose(after,restored,rtol=1e-5,atol=1e-5)
record=dict(status='FINE_TUNING_SMOKE_PASS',model='octo',example=script.name,
 example_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),backend='rocm-jax',
 device='AMD Instinct',architecture='gfx942',visible_gpus=1,jax=jax.__version__,
 platform_version=devices[0].client.platform_version,checkpoint_revision=asset['revision'],
 dataset={k:v for k,v in data_asset.items() if k!='dataset_root_relative'},
 workflow='Publisher new-observation/action adaptation: remove wrist camera, add proprio, replace action head',
 batch_size=1,updates=3,shuffle_buffer=128,data_seed=42,state_seed=1234,
 optimizer=dict(name='AdamW',peak_lr=3e-5,warmup_steps=100,after_warmup='constant',
                b1=0.9,b2=0.999,eps=1e-8,eps_root=0.0,weight_decay=1e-4),
 frozen_keys=list(state.model.config['optimizer']['frozen_keys']),freeze_transformer=False,
 loss='Publisher L1ActionHead.loss',action_horizon=50,action_dim=14,
 model_config=state.model.config['model'],input_shapes=jax.tree_util.tree_map(lambda x:list(x.shape),batch),
 update_diagnostics=updates,all_gradients_finite=True,all_updated_parameters_finite=True,
 parameters_changed=True,max_parameter_change=max_change,inference_before_shape=list(before.shape),
 inference_after_shape=list(after.shape),checkpoint_reload_matches=True,
 checkpoint_relative=str(a.checkpoint_output.relative_to(a.models_root)),
 timing_scope='Diagnostic includes first compilation; no training throughput claim',
 convergence_evaluation='NOT_RUN',held_out_quality_evaluation='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2,default=str))
print(json.dumps(record,indent=2,default=str),flush=True)
