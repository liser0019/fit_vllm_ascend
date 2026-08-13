# Server Build and Test Order

Use a fresh container/process for each device-error experiment. After a 507035
or vector-core exception, stop and restart the container before continuing.

## 1. Record the environment

```bash
npu-smi info
python3 -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__)'
python3 -c 'import vllm; print(vllm.__version__)'
git -C memfabric-full-npu rev-parse HEAD
git -C vllm-ascend-full-npu rev-parse HEAD
```

Source the same CANN 9.1.0 environment used by the known-good server. Do not
replace `libopapi.so` and do not upgrade CANN.

## 2. Build and install the paired MemFabric package

```bash
cd memfabric-full-npu
export MF_BUILD_JOBS=16
bash script/build_and_pack_run.sh \
  --build_mode RELEASE \
  --build_python ON \
  --xpu_type NPU \
  --build_test OFF

ls -lh output/*.run
bash "$(find output -maxdepth 1 -name 'memfabric_hybrid-*.run' -print -quit)" \
  --install-path=/workspace/opt/memfabric-a5-registered
```

Follow the installer's printed environment setup. Then verify that Python loads
the new package and interfaces:

```bash
python3 - <<'PY'
import inspect
import memfabric_hybrid
from memfabric_hybrid import offload

cfg = offload.OffloadConfig()
print("memfabric:", inspect.getfile(memfabric_hybrid))
print("register_host_memory:", hasattr(cfg, "register_host_memory"))
print("get_device_address:", hasattr(offload, "get_device_address"))
print("three ops:", [
    hasattr(offload, "lru_resident_compact"),
    hasattr(offload, "compute_lru_resident_addrs"),
    hasattr(offload, "sparse_copy"),
])
PY
```

All five interface checks must be `True`.

## 3. Run the registered Host DDR round trip first

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
python3 \
  examples/kv_offload/registered_host_sparse_copy/registered_host_sparse_copy.py \
  --device 0 2>&1 | tee /tmp/registered_host_sparse_copy.log
```

Required terminal marker:

```text
REGISTERED_HOST_SPARSE_COPY_PASS
```

Do not start vLLM if either direction fails.

## 4. Run the three operators without vLLM

```bash
python3 \
  examples/kv_offload/full_three_ops_registered/full_three_ops_registered.py \
  --device 0 2>&1 | tee /tmp/full_three_ops_registered.log
```

Required marker:

```text
FULL_THREE_OPS_REGISTERED_PASS
```

This test submits Compact, Addrs, and SparseCopy on the current stream and
validates the copied K/V bytes. Do not continue if it fails.

## 5. Select this vLLM-Ascend source without reinstalling vLLM

```bash
export VLLM_PLUGINS=ascend
export PYTHONPATH=/workspace/src/full_npu_registered/vllm-ascend-full-npu:${PYTHONPATH}

python3 - <<'PY'
import inspect
import vllm_ascend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager

print("vllm_ascend:", inspect.getfile(vllm_ascend))
print("manager:", inspect.getfile(sparse_kv_offload_manager))
PY
```

Both paths must point into `vllm-ascend-full-npu`.

## 6. Re-run the known-good control

Use the exact command that previously passed, changing only:

```bash
export VLLM_ASCEND_SPARSE_KV_LRU_BACKEND=npu
export VLLM_ASCEND_SPARSE_KV_COPY_BACKEND=cpu
```

Keep TP=1 and `--enforce-eager`. Confirm HTTP 200 before the full-NPU run.

## 7. Run all three MemFabric NPU operators

Start a new EngineCore process, keep every other model and serve argument equal
to the passing control, and set:

```bash
export VLLM_ASCEND_SPARSE_KV_LRU_BACKEND=npu
export VLLM_ASCEND_SPARSE_KV_COPY_BACKEND=sparse_copy
```

The log must contain these one-shot markers:

```text
[KV_RUNTIME_EVIDENCE] host_pool_mapping kind=halHostRegister_dva
[KV_RUNTIME_EVIDENCE] lru_resident_compact
[KV_RUNTIME_EVIDENCE] compute_lru_resident_addrs
[KV_RUNTIME_EVIDENCE] sparse_copy_h2d
[KV_RUNTIME_EVIDENCE] sparse_copy_d2h
```

Extract evidence with:

```bash
grep -E 'KV_RUNTIME_EVIDENCE|registered host pool|507035|vector core' server.log
```

Success requires the same request sequence as the CPU-copy control, HTTP 200,
no 507035/vector-core error, and evidence for both copy directions. A launch
return of zero alone is not success; the request must reach device
synchronization and complete.

## Rollback

Stop the EngineCore, remove the integration source from `PYTHONPATH`, and
restore the previous MemFabric environment/install path. No original source
tree needs to be reverted because this integration is in separate directories.
