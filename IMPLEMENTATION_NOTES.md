# Implementation Notes

## MemFabric changes

- Added `HYBM_FLAG_HOST_REGISTER_FOR_DEVICE` and its SMEM counterpart.
- `HybmConnBasedSegment::MapSlice` calls `HalHostRegister` when the explicit
  flag is set and stores the returned DVA in `HybmVaManager`.
- Pool teardown calls `HalHostUnregisterEx` before the backing mapping is
  released.
- Added `offload_config_t::registerHostMemory` / Python
  `OffloadConfig.register_host_memory`.
- Added `offload_get_device_address` / Python
  `offload.get_device_address(tensor)` with pool-range validation.
- Added a ConnBased unit test for Host VA to returned DVA translation.
- Added an A5 server round-trip example at
  `memfabric-full-npu/examples/kv_offload/registered_host_sparse_copy/`.
- Added a standalone three-operator H2D test at
  `memfabric-full-npu/examples/kv_offload/full_three_ops_registered/`.

## vLLM-Ascend changes

- `sparse_copy` startup requires the paired MemFabric registration interfaces.
- Enables `register_host_memory` only for the `sparse_copy` backend.
- Resolves and caches a device-visible address for every Host K/V pool tensor.
- H2D address generation and D2H descriptor generation use the same address
  mapping.
- CPU copy continues to use CPU VA and `swap_blocks_batch`.
- Full NPU experimental mode is restricted to TP=1.
- One-shot `[KV_RUNTIME_EVIDENCE]` records identify Host mapping, both LRU
  operators, and H2D/D2H sparse-copy submission.
- Added unit tests for registered-address selection and CPU fallback.

## What is directly established by source

- The three MemFabric launch wrappers use the current NPU stream, so calls made
  sequentially by the manager are submitted in program order on that stream.
- `sparse_copy` remains an AIV/DataCopyPad kernel.
- The returned `HalHostRegister` address, not an assumed CPU address, is stored
  as the DVA and translated with byte offsets by `HybmVaManager`.
- Full-NPU H2D descriptors stay on NPU; they are not copied to CPU before
  `sparse_copy`.

## NEEDS_SERVER_CONFIRMATION

1. CANN 9.1.0 headers and driver expose the same `halHostRegister` ABI already
   wrapped by this repository.
2. The returned DVA is accepted by the existing `AccOffloadSparseCopy` kernel
   for both directions on Ascend950PR_957b.
3. Registration of the full 1 GiB-aligned ConnBased pool succeeds with the
   server's huge-page/NUMA configuration.
4. The current A5 install script detects PCI device `d806` and compiles the
   three operator translation units for `dav-c310`.
5. The existing scalar LRU kernels produce descriptors visible to the next
   same-stream sparse-copy launch on this CANN build.

## Deliberately not changed

- No global `CheckSdmaReaches()` return value was changed.
- No SDMA option is used as a startup workaround.
- No VMM/device-URMA branch was merged.
- No SIMT LRU rewrite was introduced.
- No MoE or quantization files were copied from another vLLM-Ascend baseline.
- No automatic fallback hides a failed registered-host path.
