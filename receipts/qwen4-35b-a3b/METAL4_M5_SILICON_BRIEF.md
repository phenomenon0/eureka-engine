# Metal 4 & Apple M5 Pro Bare-Metal Engineering Brief (Qwen4-35B-A3B)

> **Verification Basis:** Live hardware & SDK probe on this Apple M5 Pro (macOS `26.7.3` / Build `25G342`, Xcode `27.2` / `MacOSX27.2.sdk`, `metalfe-32023.922.4`) + all 24 Apple Silicon / Metal / AGX / AMX / ANE optimization patterns extracted from `/Users/omen/KernelKnievel/isa_kb/optimizations/optimizations.json`.

---

## 1. Verified Apple M5 Pro Hardware & Toolchain Envelope

| Parameter | Live Measured Value | Engineering Consequence for Qwen4-35B-A3B |
|---|---|---|
| **SoC / CPU / GPU** | Apple M5 Pro · 18 CPU (`6P + 12E`) · **20 GPU cores** | Keep hot decode/prefill on GPU; CPU handles tokenization + command encoding. |
| **Unified Memory / BW** | **48 GB** (`51,539,607,552 B`) @ **307 GB/s** | Batch-1 MoE decode (~3B active params: ~1.5–1.9 GB at Q4, ~3.1 GB at Q8) is strictly BW-bound (theoretical ceiling ~160–200 tok/s Q4, ~95 tok/s Q8). |
| **Working Set / Max Buffer** | `recommendedMaxWorkingSetSize` = **37.44 GB**<br>`maxBufferLength` = **28.08 GB** | **Shard weight files > 28.08 GB** across multiple `MTLBuffer`s. Q4 35B (~18–22 GB) fits in 1 buffer; FP8/Q8 (~35–38 GB) MUST shard and watch the 37.44 GB working-set ceiling. |
| **Page Size** | `hw.pagesize` = **16,384 B (16 KB)** | `newBufferWithBytesNoCopy` requires 16 KB page-aligned base pointer and length. |
| **GPU Family / Execution** | `MTLGPUFamily.apple10` = `true`, `.metal4` = `true`<br>`threadExecutionWidth` = **32** · `maxThreadsPerTG` = **1024** | 32-lane SIMD-group; up to 32 SIMD-groups per threadgroup. |
| **Threadgroup SRAM** | `maxThreadgroupMemoryLength` = **32,768 B (32 KB)** | Hard ceiling per threadgroup (32 banks × 4 B = 128 B/cycle); 2-stage double buffer must stay `<= 16 KB/stage`. |

### CRITICAL Toolchain & OS Runtime Findings (Live-Tested)
1. **Metal Toolchain Selection:** Plain `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun -sdk macosx metal` fails with `missing Metal Toolchain`, even though Xcode 27.2's `MetalToolchain` (`com.apple.dt.toolchain.Metal.32023.922.4`, Build `27B47`, `metalfe-32023.922.4`) IS installed and mounted via cryptex. **Always pass `--toolchain com.apple.dt.toolchain.Metal.32023.922.4`** (or export `TOOLCHAINS=com.apple.dt.toolchain.Metal.32023.922.4`).
2. **macOS 26.7.3 Runtime vs. Xcode 27.2 SDK Split:**
   - **DO USE:** `-std=metal4.0 -mmacosx-version-min=26.4` (sets `__METAL_VERSION__ = 400`, enables macOS 26.2+ unified cooperative tensor ABI and macOS 26.4+ `int4b_format` / `uint4b_format` — **verified live PSO creation on this M5 Pro**).
   - **DO NOT USE:** `-std=metal4.1 -mmacosx-version-min=27.0` (compiles offline against SDK 27.2, but **fails at runtime** on macOS 26.7.3 with `MTLLibraryErrorDomain Code=1: "This library is using language version 4.1 which is not supported on this OS."`).

```bash
# Verified offline Metal 4.0 + MPP compilation command on this M5 Pro:
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export TOOLCHAINS=com.apple.dt.toolchain.Metal.32023.922.4

xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.4 -O2 \
  -c kernel.metal -o kernel.air
xcrun -sdk macosx metallib kernel.air -o kernel.metallib
```

---

## 2. Exact C++20 / MSL 4.0 `mpp::tensor_ops::matmul2d` Specification

Headers verified against `/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h` (macOS 26.7.3 runtime), `MacOSX27.2.sdk/.../MPPTensorOpsMatMul2d.h`, and `GPUCompiler.framework/.../include/metal/{metal_tensor,metal_cooperative_tensor,__exec/units.h}`.

### 2.1 Includes & Namespaces
```cpp
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;
```

### 2.2 `matmul2d_descriptor` & `matmul2d` Template Signatures
```cpp
namespace mpp::tensor_ops {

struct matmul2d_descriptor {
    enum class mode { multiply, multiply_accumulate };

    int  m, n, k;
    bool transpose_left, transpose_right;
    bool relaxed_precision;
    mode matmul_mode;

    constexpr matmul2d_descriptor(
        int  __m,
        int  __n,
        int  __k                 = static_cast<int>(metal::dynamic_extent),
        bool __transpose_left    = false,   // false: NN/NT, true: TN/TT
        bool __transpose_right   = false,   // false: NN/TN, true: NT/TT (PyTorch/GGUF [N,K] weights!)
        bool __relaxed_precision = false,   // true allows reduced precision for higher throughput
        mode __matmul_mode       = mode::multiply
    ) thread;
};

template <matmul2d_descriptor Descriptor, typename Scope, class... Args>
class matmul2d : __tensor_ops_detail::op {
public:
    static constexpr constant matmul2d_descriptor descriptor = Descriptor;
    using scope = Scope;
    matmul2d() thread = default;

    // A, B: tensor (tensor_handle | tensor_offset | tensor_inline) or cooperative_tensor
    // C:    tensor (tensor_handle | tensor_offset | tensor_inline) or cooperative_tensor
    template <typename LeftOperandType, typename RightOperandType, typename DestinationOperandType, ...>
    void run(thread LeftOperandType &left,
             thread RightOperandType &right,
             thread DestinationOperandType &destination) thread const;

    // Cooperative tensor factories (macOS 26.2+ supports left/right/dest + reductions):
    template <typename LeftOp, typename RightOp, typename ElemType, typename CoordType = int, ...>
    auto get_destination_cooperative_tensor() thread const;

    template <typename LeftElem, typename RightElem, typename ElemType, typename CoordType = int, ...>
    auto get_left_input_cooperative_tensor() thread const;

    template <typename LeftElem, typename RightElem, typename ElemType, typename CoordType = int, ...>
    auto get_right_input_cooperative_tensor() thread const;

    // Row/Column reduction destination factories + free functions:
    template <typename LeftOp, typename RightOp, typename ElemType, typename CoordType = int, ...>
    auto get_row_reduction_destination_cooperative_tensor() thread const;
    template <typename LeftOp, typename RightOp, typename ElemType, typename CoordType = int, ...>
    auto get_column_reduction_destination_cooperative_tensor() thread const;
};

// Cooperative reductions (reduction_operation::{sum, max, min}):
void reduce_rows(thread cooperative_tensor<...>& src, thread cooperative_tensor<...>& dst,
                 reduction_operation op = reduction_operation::sum, ...);
void reduce_columns(thread cooperative_tensor<...>& src, thread cooperative_tensor<...>& dst,
                    reduction_operation op = reduction_operation::sum, ...);
bool is_iterator_compatible(const thread cooperative_tensor<...>& src,
                            const thread cooperative_tensor<...>& dst);
}
```

### 2.3 Execution Scopes (`<__exec/units.h>`)
- `metal::execution_thread` (`execution_threads<1>`): single-thread execution (only scope valid in fragment shaders).
- `metal::execution_simdgroup` (`execution_simdgroups<1>`): 1 SIMD-group (32 threads) cooperates; slice per `simdgroup_index_in_threadgroup` for fine-grained tiling or MoE expert splitting.
- `metal::execution_simdgroups<N>`: `N` SIMD-groups (`32 * N` threads) cooperate across the threadgroup (e.g. `execution_simdgroups<4>` -> dispatch `threadsPerThreadgroup = (128, 1, 1)`).
- **Hard Invariants:**
  1. All threads in `Scope` must enter `op.run(...)` uniformly.
  2. Dispatched `threadsPerThreadgroup` **MUST** equal `32 * N` (undefined behavior otherwise).
  3. On `MTL4ComputePipelineDescriptor`, setting `requiredThreadsPerThreadgroup = MTLSizeMake(32 * N, 1, 1)` is **mandatory** whenever the kernel uses `cooperative_tensor`.

### 2.4 Supported Data-Type Matrix (macOS 26.7.3 Live vs. macOS 27.0 SDK)

| Tier | Left (`A`) | Right (`B`) | Destination (`C`) | Live Verified on M5 Pro (macOS 26.7.3) |
|---|---|---|---|---|
| **FP16 / BF16 / FP32** | `half`, `bfloat`, `float` | `half`, `bfloat`, `float` | `half`, `bfloat`, `float` (all combinations where `dst >= max(A,B)` or `half`/`bfloat` mix) | **YES** (`f16×f16→f32`, `bf16×bf16→f32` PSO OK) |
| **Mixed FP × INT8** | `half`, `bfloat`, `float` (or swapped) | `int8_t`, `uint8_t` (or swapped) | `half`, `bfloat`, `float` | **YES** (`half×int8_t→f32` PSO OK) |
| **Pure INT8** | `int8_t` / `uint8_t` | `int8_t` / `uint8_t` | `int32_t` | **YES** (`int8_t×int8_t→int32_t` PSO OK) |
| **Native 4-bit Weights (macOS 26.4+)** | `half`, `bfloat`, `int8_t`, `uint8_t` | `metal::int4b_format`, `metal::uint4b_format` | `half`, `bfloat`, `float`, `int32_t` (matching Left) | **YES** (`half×int4b_format→f32` PSO OK for both `tensor_handle` AND `tensor_inline`!) |
| **Metal 4.1 ONLY (macOS 27.0+)** | `half`, `bfloat`, `int8_t`, `uint8_t`, `metal_fp4_e2m1_format`, `metal_fp8_e4m3_format`, `metal_fp8_e5m2_format` | `int2b_format`, `uint2b_format`, `metal_fp4_e2m1_format`, `metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`, `tensor_blockwise` (`UE8M0` scales) | `half`, `bfloat`, `float`, `int32_t` | **NO on macOS 26.7.3** (`MTLLibraryErrorDomain Code=1` at load time) |

### 2.5 Tensor Coordinates, Slicing, `tensor_inline`, and Cooperative Tensors
- **CRITICAL Coordinate Ordering:** Metal `tensor` dimension `0` is **innermost / contiguous (columns / X)** and dimension `1` is **outer (rows / Y)**:
  - Row-major `A[M, K]`: extents = `(K, M)`, slice = `A.slice(k_off, m_off)`.
  - Row-major `B[K, N]` (`transpose_right=false`): extents = `(N, K)`, slice = `B.slice(n_off, k_off)`.
  - Row-major `B[N, K]` (`transpose_right=true`, standard Linear weight `[out, in]`): extents = `(K, N)`, slice = `B.slice(k_off, n_off)`.
  - Row-major `C[M, N]`: extents = `(N, M)`, slice = `C.slice(n_off, m_off)`.
- **Raw Pointer Wrapping (`tensor_inline`):** Zero host `MTLTensor` boilerplate for `device` OR `threadgroup` pointers:
  ```cpp
  // Standard types:
  auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Ap, dextents<int32_t, 2>(K, M));
  // Threadgroup SRAM tile:
  auto sT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
  // Packed 4-bit weights (2 nibbles/byte): data_handle_type is `device uint8_t*`!
  auto Wq = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(Wp_u8, dextents<int32_t, 2>(K, N));
  ```
- **Static-Extent Interior Fast Path:** Use `A.slice<dynamic_extent, 64>(0, m0)` on in-bounds tiles to eliminate per-element bounds checks, falling back to `A.slice(0, m0)` on edge tiles.
- **Cooperative Tensor Epilogue Pattern (Verified Compiles & Loads on M5 Pro):**
  ```cpp
  constexpr auto desc = matmul2d_descriptor(
      64, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto mA = A.slice(0, tgid.y * 64);
  auto mB = B.slice(0, tgid.x * 32);
  auto mC = C.slice(tgid.x * 32, tgid.y * 64);

  auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }
  op.run(mA, mB, cT);

  // Fuse bias / scale / SwiGLU in-register before a single device store:
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      if (cT.is_valid_element(i)) {
          auto idx = cT.get_multidimensional_index(i); // idx[0]=local_n, idx[1]=local_m
          cT[i] = epilogue_fn(cT[i], idx);
      }
  }
  cT.store(mC); // or cT.load(mBias) on a matching cooperative tensor
  ```

### 2.6 Verified Bugs in Apple's `MPPTensorOpsMatMul2d.h` Doc Comments (Avoid!)
1. `#pragma unroll full` -> **Compile error** (`undeclared identifier 'full'`). Use `#pragma clang loop unroll(full)`.
2. `cT.get_mask(i)` -> **Does not exist**. Use `cT.is_valid_element(i)`.
3. `A.static_slice<...>()` -> **Does not exist**. Use templated `A.slice<Ext0, Ext1>(off0, off1)`.
4. `tensor<device int4b_format, ..., tensor_inline>` constructor takes `device uint8_t*` (`unsigned char*`), **not** `device int4b_format*`.

---

## 3. KernelKnievel Apple AGX / Metal 4 Optimization Playbook for Qwen4-35B-A3B

Mapped from `/Users/omen/KernelKnievel/isa_kb/optimizations/optimizations.json` to M5 Pro's 20 GPU cores, 32-lane SIMD-groups, 32 KB threadgroup SRAM, and 307 GB/s unified memory.

### 3.1 Decode (Batch=1 MoE, Bandwidth-Bound) vs. Prefill (Compute-Bound) Split
- **Batch-1 Decode (`M = 1` or tiny `M <= 8`):** Do **NOT** pad `M = 1` into a `64×32` `matmul2d` tile (wastes 98% of matrix compute + loads extra overhead). Use dedicated **SIMD-group coalesced GEMV / skinny-GEMM** kernels reading 128-bit packed quantized weights (`uint4` / `ushort4` / `float4`), dequantizing in registers, and reducing across the 32-lane SIMD-group via `simd_sum`.
- **Prefill (`M >= 16`) & Batched MoE Expert GEMMs:** Switch to **`mpp::tensor_ops::matmul2d`** (`execution_simdgroups<4>`, `64×32` or `64×64` tiles, `transpose_right = true`, static-extent interior `slice<...>`) or `4×4` `simdgroup_matrix<half, 8, 8>` (32×32/simdgroup) to saturate M5 Pro's matrix units.
  - For group-quantized Q4/Q8 prefill (`group_size = 32/64/128`), either stage dequantized `half` tiles in 32 KB threadgroup SRAM (`tensor_inline` on `threadgroup half*` — **verified PSO OK**) or run `matmul2d` with `k = group_size` on `int4b_format` `tensor_inline` + per-group register scale accumulation inside a `cooperative_tensor`!

### 3.2 Core AGX Silicon Patterns (from KernelKnievel Atlas)
1. **128-Bit Coalesced Loads & Alignment** (`wide-vectorized-coalesced-loads-and-cache-bypass-streaming`):
   - Apple unified memory bursts in **128-byte cache lines** (32 threads × 4 B, or 8 threads × 16 B). Issue 16-byte-aligned `float4` / `uint4` / `ushort4` / `ulong2` loads across contiguous SIMD lanes to saturate 307 GB/s.
   - Note: MSL exposes no explicit non-temporal cache-bypass hint; maximize contiguous vector width and row/stride alignment (128-byte aligned strides on `MTLTensor` and packed weight rows).
2. **Fast Register Dequantization (`W4A16` / `Q4` / `Q8`)** (`lop3-prmt-magic-fp16-int4-dequantization`, `swar-int4-int8-in-int64-fp64-packing`, `lookup-table-lut-gemm-and-sub-4bit-bitplane-compute`):
   - Apple AGX executes **`half2` FMA at 2× FP32 rate** and 32-bit `uint` at **2× 64-bit `ulong` rate**. Avoid 64-bit `ulong` multiplies (emulated via multi-op 32-bit IMAD sequences).
   - For unsigned/signed 4-bit nibbles -> `half2` without int-to-float stalls:
     ```cpp
     // FP16 magic-bit injection (10-bit FP16 mantissa — DO NOT apply verbatim to BF16's 7-bit mantissa!)
     half2 w01 = as_type<half2>((q & 0x000f000fu) | 0x64006400u) - half2(1032.0h); // signed [-8,+7]
     ```
     Or fuse scale/zero-point directly in `half2` FMA (`fma(w_nibble, scale, bias)`), matching MLX `quantized.metal`.
   - For 2–3 bit weights or non-uniform codebooks in tiny-batch decode (`batch <= 8`), hold a 32-entry codebook across the 32 SIMD lanes via `simd_shuffle(lut_val, idx)` (zero threadgroup bank conflicts!).
3. **32 KB Threadgroup SRAM, Bank Conflicts & Async Double-Buffering** (`shared-memory-lds-ub-bank-conflict-free-swizzling`, `async-tma-mte-dma-multistage-double-buffering`, `warp-specialization-producer-consumer`):
   - Threadgroup memory has **32 banks × 4 bytes**. Keep 2-stage ping-pong buffers `<= 16 KB/stage` (`<= 32 KB` total).
   - When feeding `simdgroup_load` (which expects linear strides), pad rows by **`+8` `half`s (`stride = tile_k + 8`)** rather than XOR swizzling.
   - Use **`simdgroup_async_copy` + `simdgroup_wait_events`** symmetrically across all SIMD-groups. **Do NOT port Hopper/Blackwell producer-consumer warp specialization to Metal:** MSL lacks partial-threadgroup named barriers and dynamic register reallocation (`setmaxnreg`), so symmetric async copy beats manual warp splitting.
4. **Register Pressure, Occupancy Cliffs & Scoreboard Scheduling** (`warp-wave-tile-hierarchical-matrix-tiling`, `register-cache-reuse-and-sass-scoreboard-scheduling`):
   - AGX dynamically partitions its register file across resident SIMD-groups and manages hazards via compiler-inserted `wait` scoreboards.
   - Expose 2×2 or 4×2 independent `simdgroup_matrix` accumulators in snake order (or let `mpp::tensor_ops::matmul2d` manage cooperative fragments) to hide latency; keep total threadgroup register footprint below the occupancy cliff so multiple SIMD-groups stay resident to hide 307 GB/s DRAM latency.
5. **Native SIMD-Group Reductions & Online Softmax / FlashAttention** (`warp-wave-subgroup-shuffle-reduction-and-online-softmax`):
   - Always prefer **`simd_sum(x)` / `simd_max(x)`** over 5 manual `simd_shuffle_xor` steps — AGX has dedicated cross-lane reduction hardware.
   - Use **`fast::exp2`** (1-cycle SFU on AGX) for online softmax (`exp2(x * log2e)`), keeping `Q` in registers and streaming `K`/`V` through 32 KB threadgroup SRAM (critical for Qwen4-35B-A3B hybrid GQA / linear-attention layers).
6. **Epilogue Fusion, Branchless MoE Routing & SLC Swizzling** (`kernel-fusion-epilogue-and-tmem-sram-residency`, `branchless-predication-and-integer-fast-modulo-barrett`, `persistent-kernels-stream-k-and-l2-tile-swizzling`):
   - Fuse **SwiGLU** (`silu(gate) * up`), residual add, RMSNorm, and MoE top-k weighted accumulation directly on register/cooperative-tensor accumulators (saves 30–50% total unified memory bandwidth).
   - Replace divergent branches with `select(a, b, cond)` (`CSEL` on AGX) and runtime `%` / `/` with host-precomputed Barrett `mulhi(uint, uint)` (1–2 cycles).
   - Swizzle `threadgroup_position_in_grid` (Group-M = `4..8`) to boost Apple SLC hit rate across all 20 GPU cores. **NEVER** implement cross-threadgroup spinning persistent barriers in Metal (macOS 26 provides no cross-core forward-progress guarantee; deadlock risk).
7. **Zero-Copy Weights & Hardware Subsystems to Avoid**:
   - **Zero-Copy `mmap`:** Align every weight shard to **16 KB** (`hw.pagesize = 16384`), enforce `shard_bytes <= 28.08 GB` (`device.maxBufferLength`), and wrap with `newBufferWithBytesNoCopy:length:options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked) deallocator:`.
   - **Skip ANE (`apple-ane-conv1x1-as-gemm-and-sram-residency`):** Quarantined graph-compiler target (private entitlement `0xe00002e2`, `HAL[0x1b8] = 2 MB` single-operand cap, M5 spill cliff ~4.72 MB, **0.23 ms dispatch floor** — loses decisively to Metal GPU on S=1 MoE decode).
   - **Skip TBDR Imageblock (`mobile-gpu-tbdr-tile-local-compute-and-imageblock`):** Spatial-only (`32–64 B/px`), incompatible with GEMM K-reductions and full-sequence attention.

---

## 4. Metal 4 Host Submission Playbook (`MTL4*` + `MTLResidencySet`)

Verified against `MacOSX27.2.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4*.h` & `MTLResidencySet.h`:

1. **Zero-Per-Dispatch Residency (`MTLResidencySet` on `MTL4CommandQueue`):**
   - Put all static weight `MTLBuffer`s, KV-cache buffers, and scratch/activation buffers into 1–2 `MTLResidencySet`s (`addAllocations:count:` -> `commit` -> `requestResidency`), then attach **once** to the queue: `[mtl4Queue addResidencySet:weightsSet]` (max 32 sets/queue).
   - Avoid per-command-buffer `useResidencySet:` churn (note: `beginCommandBufferWithAllocator:` clears prior per-CB residency bindings).
2. **Zero-Allocation Decode Loop (`MTL4CommandAllocator` + Reusable `MTL4CommandBuffer`):**
   - Maintain a 2–3 slot ring of `(MTL4CommandAllocator, MTL4CommandBuffer)`. Per token: `[cb beginCommandBufferWithAllocator:alloc]` -> encode entire layer stack into ONE `MTL4ComputeCommandEncoder` -> `[cb endCommandBuffer]` -> `[queue commit:&cb count:1]` -> `[queue signalEvent:sharedEvent value:step]`. Call `[alloc reset]` only after `sharedEvent` signals completion.
3. **Raw-Address Binding (`MTL4ArgumentTable`):**
   - Create an `MTL4ArgumentTable` (`maxBufferBindCount <= 31`). Bind buffer slices directly via raw GPU VA: `[argTable setAddress:(buf.gpuAddress + byteOffset) atIndex:slot]` and `MTLTensor` handles via `[argTable setResource:tensor.gpuResourceID atBufferIndex:slot]`. Bind once on the encoder with `[enc setArgumentTable:argTable]`.
   - For `MTLTensor` with `MTLTensorDataTypeInt4` / `UInt4`: align `bufferOffset` and `strides[i >= 1]` to **128 bytes**, `strides[0] = 1`, `dimensions[0] % 32 == 0`.
4. **Unified Compute + Blit & Explicit Barriers (`MTL4ComputeCommandEncoder`):**
   - `MTL4ComputeCommandEncoder` encodes both compute dispatches AND `copyFromBuffer:` / `fillBuffer:` without encoder transitions.
   - **Metal 4 has NO automatic hazard tracking** and may overlap dispatches concurrently! Insert explicit intra-pass barriers ONLY at true RAW/WAW boundaries:
     ```objc
     [enc barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];
     ```
   - **MoE Win:** Launch independent active expert GEMMs *without* barriers between them so all 20 M5 Pro GPU cores overlap freely, then issue a single `MTL4VisibilityOptionDevice` barrier before the MoE reduce/combine kernel!
5. **Pipeline Hints (`MTL4ComputePipelineDescriptor`):**
   - Always set `threadGroupSizeIsMultipleOfThreadExecutionWidth = YES` and (mandatory for `cooperative_tensor`) `requiredThreadsPerThreadgroup = MTLSizeMake(32 * N, 1, 1)`.
   - Use `MTL4CommandBuffer writeTimestampIntoHeap:atIndex:` + `MTL4ComputeCommandEncoder writeTimestampWithGranularity:` for sub-microsecond kernel profiling without CPU-side wait bubbles.
