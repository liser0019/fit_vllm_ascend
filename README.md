# A5 Registered-Host Full NPU KV Offload

This directory is an isolated integration workspace. The two source trees are
independent clones; the original MemFabric and vLLM-Ascend worktrees were not
modified.

## Baselines

| Tree | Baseline | Integration branch |
| --- | --- | --- |
| `memfabric-full-npu` | `release_kv_miss@f2698786` | `codex/a5-registered-host-full-npu@1690bd54` |
| `vllm-ascend-full-npu` | `f9fd1f5d`, based on `kv_offload_0723@a46a1dab` | `codex/a5-registered-host-full-npu@43fde0fd0` |

## Implemented data path

```text
MemFabric ConnBased Host pool
  -> page-aligned mmap allocation
  -> one halHostRegister per local pool slice
  -> retain CPU VA + returned device-visible address
  -> offload.get_device_address(tensor)

H2D:
  lru_resident_compact (NPU)
  -> compute_lru_resident_addrs (NPU descriptors)
  -> sparse_copy (AIV/MTE, registered Host address -> HBM)

D2H:
  NPU K/V rows
  -> NPU descriptors using the same registered Host address
  -> sparse_copy (AIV/MTE, HBM -> registered Host address)
```

The `dataOpType` remains MTE. This change does not pretend that A5 is using an
SDMA data engine and does not bypass `CheckSdmaReaches`. Host registration is
an explicit, separate pool flag.

## Safety boundary

- The registered-host path is deliberately restricted to `worldSize=1` / TP=1.
- The existing CPU/ACL copy backend is retained.
- Full-NPU descriptors never use a plain CPU `Tensor.data_ptr()` as the Host
  address.
- Registration is performed once at pool allocation and undone before the
  backing mapping is released.
- No CANN, vLLM, torch, torch-npu, model, or system library upgrade is included.

## Validation status

Static checks can be run in this development environment, but CANN compilation
and A5 execution require the target server. Until
`registered_host_sparse_copy.py` and the vLLM request test pass there, this is
an implementation candidate, not a claimed hardware-validated fix.

See [SERVER_BUILD_AND_TEST.md](SERVER_BUILD_AND_TEST.md) for the ordered server
procedure and [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) for the exact
changes and remaining assumptions.
