# Native nuScenes preparation

These recipes prepare the recorded inputs used by UniDriveVLA and OpenDriveVLA.
Model execution stays in each model's isolated ROCm environment. No model or
dataset payload is bundled with this repository.

Start with [storage and the ROCm Torch base](../../../docs/smoke-recipes.md#storage).
Use `WORK_ROOT` for disposable sources, environments and logs, `MODEL_ROOT` for
persistent checkpoints, and `DATA_ROOT` for persistent datasets. Set
`MODEL_ROOT="$MODELS_ROOT"` if following the initial smoke recipe. Refresh
`$WORK_ROOT/project` from the repository before running scripts. Activate the software versions recorded for the selected recipe.

## Sources and checkpoints

```bash
python3.12 -m policy_lab fetch unidrivevla --storage-root "$WORK_ROOT" --execute
python3.12 -m policy_lab fetch opendrivevla --storage-root "$WORK_ROOT" --execute
# Run with an environment containing huggingface-hub and the host's configured account.
python3.12 tools/catalog_asset_inventory.py --catalog configs/models.json \
  --models-root "$MODEL_ROOT" --output "$WORK_ROOT/artifacts/model-inventory.json"
python3.12 tools/fetch_model_snapshot.py \
  --inventory "$WORK_ROOT/artifacts/model-inventory.json" --models-root "$MODEL_ROOT" \
  --model unidrivevla --output "$WORK_ROOT/artifacts/unidrivevla-checkpoint.json"
python3.12 tools/fetch_model_snapshot.py \
  --inventory "$WORK_ROOT/artifacts/model-inventory.json" --models-root "$MODEL_ROOT" \
  --model opendrivevla --hub-cache --output "$WORK_ROOT/artifacts/opendrivevla-checkpoint.json"
python3.12 tools/prepare_nuscenes_mini.py --work-root "$WORK_ROOT" --data-root "$DATA_ROOT"
```

Use the revisions in [reviewed-smokes.json](../../../configs/reviewed-smokes.json).
A different revision needs another validation. Both input helpers read checkpoint
receipts, so the shared Hub cache and explicit local snapshots are supported.
Download access does not grant redistribution rights.

## UniDriveVLA

Run CPU builds and data conversion in a bounded CPU allocation. The operator
build can take tens of minutes. The native full model uses PyTorch 2.5.1+rocm6.2,
Python 3.12, MMCV 1.7.2 and the publisher's Qwen replacement modules.

```bash
bash recipes/driving/unidrivevla/setup/build_unidrive_ops_compat.sh "$WORK_ROOT"
args=(--work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT")
bash recipes/driving/native/prepare_unidrive_runtime.sh "${args[@]}"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
"$WORK_ROOT/envs/unidrive-torch25/bin/python" \
  recipes/driving/native/prepare_unidrive_assets.py "${args[@]}"
bash recipes/driving/native/prepare_unidrive_input.sh "${args[@]}"
```

The asset helper verifies CAN/map archives, extracts the checkpoint's original
configuration and learned constructor assets, and fetches the pinned Qwen3-VL
base. Constructor assets do not replace full checkpoint restoration: the GPU
adapter requires a strict load of every released model weight. Native converters
and the checkpoint's test pipeline select a real mini sample with CAN and history.

The HIP patches preserve native CARAFE and deformable aggregation operations.
GEOS libraries come from a checksum-verified official Shapely wheel, with its
license retained. The official FlashAttention Triton AMD backend runs evaluation
with zero dropout. It rejects the training configuration's nonzero dropout;
this environment does not establish UniDriveVLA fine-tuning support.

## OpenDriveVLA

This path is independent of UniDriveVLA weights, runtime and constructor assets.
It shares only the mini/CAN/map acquisition helper.

```bash
python3.12 tools/prepare_python310.py --work-root "$WORK_ROOT"
bash recipes/driving/opendrivevla/setup/build_opendrive_ops.sh "$WORK_ROOT"
args=(--work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT")
bash recipes/driving/native/prepare_opendrive_runtime.sh "${args[@]}"
python3.12 recipes/driving/native/prepare_opendrive_assets.py "${args[@]}"
bash recipes/driving/native/prepare_opendrive_input.sh "${args[@]}"
```

The complete local Python 3.10 runtime avoids host-library changes. The publisher
Transformers revision is retained; DeepSpeed 0.14.4 replaces 0.14.2 for the reviewed
Torch 2.5 stack. The original UniAD validation metadata and GPT-Driver cache are
filtered by actual mini tokens. The native dataset and collator prepare six-camera
observations; local disk replaces Ceph. Neither model uses invented camera or
vehicle-state inputs.

## Run serving

After preparing the selected model, inspect GPU allocations. Submit one bounded
job at a time and wait for completion before submitting the next.

```bash
bash recipes/driving/unidrivevla/serving/run_unidrive_serving.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Use run_opendrive_serving.sh for OpenDriveVLA after the first job finishes.
```

Each job checks one visible Instinct, strict trained-weight loading and three
finite native trajectories, then stops its loopback WebSocket adapter. The
adapters invoke native model handlers; they are not publisher-native servers.
The GPU launchers disable the MIOpen persistent program cache and select FAST
find mode. Native GPU convolution and arithmetic remain enabled.

Prepared inputs retain annotations for audit. GPU handlers exclude future
planning targets. OpenDriveVLA retains current map labels/masks for its native
auxiliary IoU calculation; this overhead remains in the executed path. Its
vision tower executes for every request, with cached-feature bypass disabled.
Raw generated text must contain six actual coordinate pairs before the native
parser is accepted; repeating the last point to pad short output is rejected.
Independent requests reset temporal model state.

Input preparation was replayed under separate work/data roots and selected the
same recorded samples. Each preparation retains its serialized input hash.
The [input comparator](../../../tools/compare_native_inputs.py) requires exact
model-tensor shape, dtype and values. Only the named float64 4×4 geometry
metadata fields allow absolute tolerance `1e-12`, with zero relative tolerance.
Observed replay differences were below `1.8e-14`; image/state tensors and prompt
inputs matched exactly. Both models also passed GPU serving again using the
replayed inputs. These GPU checks establish execution, not throughput, closed-loop driving
quality or fine-tuning support. The input replay does not establish a new
clean-machine package build.

Third-party notices under [licenses](licenses) remain verbatim. See the
[project notices](../../../LICENSES.md) for acquisition and license boundaries.

The [OpenDriveVLA fine-tuning recipe](../opendrivevla/README.md#reconstructed-supervised-fine-tuning)
uses this same environment and recorded input setup for a separately reviewed,
reconstructed supervised loop. The publisher's complete training launcher remains
unreleased.
