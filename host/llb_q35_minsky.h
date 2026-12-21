// host/llb_q35_minsky.h — Native CUDA Minsky Stack-Frame Engine (HYBRID_Q8 / FP16 / FP32)
// for Qwen3.5 Hybrid Transformer-SSM (`llb-engine` / `host/llb_host.c`).
//
// Snapshots ONLY the destructive recurrent GDN+Conv state (`pass_S[i]`, `pass_b[i]`, `pass_r[i]`)
// across all GDN layers (24 layers on Qwen3.5-9B: 51.00 MiB FP32 -> 14.25 MiB HYBRID_Q8 = 3.58x
// smaller), while Full-Attention KV layers (`pass_kc`, `pass_vc`) rewind with ZERO bytes copied
// by restoring `pass_pos[i] = saved_pos - 1`.
#ifndef LLB_Q35_MINSKY_H
#define LLB_Q35_MINSKY_H

#include <stddef.h>
#include <stdint.h>

enum {
  Q35_MINSKY_MAX_DEPTH = 16,
  Q35_MINSKY_SNAP_FP32 = 0,
  Q35_MINSKY_SNAP_FP16 = 1,
  Q35_MINSKY_SNAP_Q8_0 = 2
};

typedef int (*Q35GenStopFn)(uint32_t next_tok, uint32_t steps_done, void* ctx);

#ifdef __cplusplus
extern "C" {
#endif

int         q35_minsky_init(int snap_fmt, int max_depth);
void        q35_minsky_free(void);
int         q35_minsky_reset(void);
int         q35_minsky_push(int slot, int saved_pos, int32_t saved_next_tok,
                            int* out_frame_id, uint64_t* out_saved_bytes, double* out_lat_us);
int         q35_minsky_pop(int slot, int* out_pos, int32_t* out_next_tok,
                           uint64_t* out_restored_bytes, double* out_lat_us);
int         q35_minsky_commit(int slot);
int         q35_minsky_depth(void);
int         q35_minsky_slot_at(int idx);
uint64_t    q35_minsky_bytes_per_frame(void);
uint64_t    q35_minsky_kv_bytes(void);
const char* q35_minsky_snap_fmt_name(void);
void        q35_minsky_vram_info(double* free_mib, double* total_mib);
void        q35_gen_set_stop_cb(Q35GenStopFn cb, void* ctx);
int         q35_gen_cb_used(void);

#ifdef __cplusplus
}
#endif

#ifdef LLB_Q35_MINSKY_IMPL

#include <nvrtc.h>
#include <time.h>

// Exact split-plane Q8_0 (34 B / 32 floats) + FP16 pack/unpack CUDA kernels
// matching host/llb_qwen4.cuh (q4_gdn_snap_pack_{f16,q8_0}) and host/llb_minsky_reg.h.
static const char q35_snap_kernels_cu[] =
    "typedef unsigned char u8;\n"
    "typedef signed char i8;\n"
    "typedef unsigned short u16;\n"
    "typedef unsigned int u32;\n"
    "typedef unsigned long long u64;\n"
    "__device__ __forceinline__ float q35_f16(u16 h) {\n"
    "  float f; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h)); return f;\n"
    "}\n"
    "__device__ __forceinline__ u16 q35_f2h(float f) {\n"
    "  u16 h; asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(f)); return h;\n"
    "}\n"
    "__device__ __forceinline__ u32 q35_f2h2(float a, float b) {\n"
    "  u32 r; asm(\"cvt.rn.f16x2.f32 %0, %2, %1;\" : \"=r\"(r) : \"f\"(a), \"f\"(b)); return r;\n"
    "}\n"
    "__device__ __forceinline__ float q35_clamp_f16(float v) {\n"
    "  u32 bits = __float_as_uint(v);\n"
    "  if ((bits & 0x7f800000u) == 0x7f800000u) {\n"
    "    if ((bits & 0x007fffffu) != 0u) return 0.0f;\n"
    "    return (bits & 0x80000000u) ? -65504.0f : 65504.0f;\n"
    "  }\n"
    "  return fminf(65504.0f, fmaxf(-65504.0f, v));\n"
    "}\n"
    "__device__ __forceinline__ float q35_wmax(float v) {\n"
    "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));\n"
    "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));\n"
    "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));\n"
    "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));\n"
    "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));\n"
    "  return v;\n"
    "}\n"
    "extern \"C\" __global__ void __launch_bounds__(256) q35_snap_pack_f16(\n"
    "    const u64* __restrict__ src_ptrs, u16* __restrict__ dst_base,\n"
    "    u32 n_elems, u32 dst_stride_elems, u32 n_layers) {\n"
    "  u32 ly = blockIdx.y; if (ly >= n_layers) return;\n"
    "  u64 idx2 = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;\n"
    "  u64 base = idx2 << 1; if (base >= (u64)n_elems) return;\n"
    "  const float* src = (const float*)src_ptrs[ly];\n"
    "  u16* dst = dst_base + (u64)ly * (u64)dst_stride_elems;\n"
    "  if (base + 2ull <= (u64)n_elems && (((u64)dst & 3ull) == 0ull)) {\n"
    "    float v0 = q35_clamp_f16(src[base]);\n"
    "    float v1 = q35_clamp_f16(src[base + 1ull]);\n"
    "    ((u32*)dst)[idx2] = q35_f2h2(v0, v1);\n"
    "  } else {\n"
    "    for (u64 k = 0ull; k < 2ull && base + k < (u64)n_elems; k++)\n"
    "      dst[base + k] = q35_f2h(q35_clamp_f16(src[base + k]));\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void __launch_bounds__(256) q35_snap_unpack_f16(\n"
    "    const u16* __restrict__ src_base, const u64* __restrict__ dst_ptrs,\n"
    "    u32 n_elems, u32 src_stride_elems, u32 n_layers) {\n"
    "  u32 ly = blockIdx.y; if (ly >= n_layers) return;\n"
    "  u64 idx2 = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;\n"
    "  u64 base = idx2 << 1; if (base >= (u64)n_elems) return;\n"
    "  const u16* src = src_base + (u64)ly * (u64)src_stride_elems;\n"
    "  float* dst = (float*)dst_ptrs[ly];\n"
    "  if (base + 2ull <= (u64)n_elems && (((u64)src & 3ull) == 0ull)) {\n"
    "    u32 h = ((const u32*)src)[idx2];\n"
    "    dst[base] = q35_f16(h & 0xffffu);\n"
    "    dst[base + 1ull] = q35_f16(h >> 16);\n"
    "  } else {\n"
    "    for (u64 k = 0ull; k < 2ull && base + k < (u64)n_elems; k++)\n"
    "      dst[base + k] = q35_f16(src[base + k]);\n"
    "  }\n"
    "}\n"
    "extern \"C\" __global__ void __launch_bounds__(256) q35_snap_pack_q8_0(\n"
    "    const u64* __restrict__ src_ptrs, u8* __restrict__ dst_base,\n"
    "    u32 n_elems, u32 dst_stride_bytes, u32 n_layers) {\n"
    "  u32 ly = blockIdx.y; if (ly >= n_layers) return;\n"
    "  u32 nblk = (n_elems + 31u) >> 5;\n"
    "  u32 warp = threadIdx.x >> 5; u32 lane = threadIdx.x & 31u;\n"
    "  u32 blk = (blockIdx.x << 3) + warp; if (blk >= nblk) return;\n"
    "  const float* src = (const float*)src_ptrs[ly];\n"
    "  u64 elem = ((u64)blk << 5) + (u64)lane;\n"
    "  float v = (elem < (u64)n_elems) ? src[elem] : 0.0f;\n"
    "  u32 bits = __float_as_uint(v);\n"
    "  if ((bits & 0x7f800000u) == 0x7f800000u) {\n"
    "    if ((bits & 0x007fffffu) != 0u) v = 0.0f;\n"
    "    else v = (bits & 0x80000000u) ? -8319008.0f : 8319008.0f;\n"
    "  }\n"
    "  float amax = q35_wmax(fabsf(v));\n"
    "  float d_raw = fminf(65504.0f, amax * (1.0f / 127.0f));\n"
    "  u16 d_h = q35_f2h(d_raw);\n"
    "  float d_eff = q35_f16(d_h);\n"
    "  int q = (d_eff > 0.0f) ? (int)roundf(fminf(127.0f, fmaxf(-127.0f, v / d_eff))) : 0;\n"
    "  u32 qb = (u32)(u8)(i8)q;\n"
    "  u32 q1 = __shfl_down_sync(0xffffffffu, qb, 1);\n"
    "  u32 q2 = __shfl_down_sync(0xffffffffu, qb, 2);\n"
    "  u32 q3 = __shfl_down_sync(0xffffffffu, qb, 3);\n"
    "  u8* layer_dst = dst_base + (u64)ly * (u64)dst_stride_bytes;\n"
    "  if ((lane & 3u) == 0u)\n"
    "    ((u32*)(layer_dst + ((u64)blk << 5)))[lane >> 2] = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);\n"
    "  if (lane == 0u)\n"
    "    ((u16*)(layer_dst + ((u64)nblk << 5)))[blk] = d_h;\n"
    "}\n"
    "extern \"C\" __global__ void __launch_bounds__(256) q35_snap_unpack_q8_0(\n"
    "    const u8* __restrict__ src_base, const u64* __restrict__ dst_ptrs,\n"
    "    u32 n_elems, u32 src_stride_bytes, u32 n_layers) {\n"
    "  u32 ly = blockIdx.y; if (ly >= n_layers) return;\n"
    "  u32 nblk = (n_elems + 31u) >> 5;\n"
    "  u32 warp = threadIdx.x >> 5; u32 lane = threadIdx.x & 31u;\n"
    "  u32 blk = (blockIdx.x << 3) + warp; if (blk >= nblk) return;\n"
    "  const u8* layer_src = src_base + (u64)ly * (u64)src_stride_bytes;\n"
    "  float d = q35_f16(((const u16*)(layer_src + ((u64)nblk << 5)))[blk]);\n"
    "  i8 q = (i8)layer_src[((u64)blk << 5) + lane];\n"
    "  u64 elem = ((u64)blk << 5) + (u64)lane;\n"
    "  if (elem < (u64)n_elems) ((float*)dst_ptrs[ly])[elem] = d * (float)q;\n"
    "}\n";

typedef struct {
  int         active;
  int         slot_id;
  int         frame_id;
  int         saved_pos;
  int32_t     saved_next_tok;
  u32         saved_r[LLB_MAXL];
  CUdeviceptr d_slab;          // [S_part_bytes + b_part_bytes]
  size_t      slab_bytes;
} Q35MinskyFrame;

static struct {
  int            snap_fmt;
  int            max_depth;
  int            depth;
  int            next_frame_id;
  int            n_gdn;
  int            gdn_layers[LLB_MAXL];
  u32            S_elems;
  u32            b_elems;
  size_t         S_layer_bytes;
  size_t         b_layer_bytes;
  size_t         S_total_bytes;
  size_t         b_total_bytes;
  size_t         frame_bytes;
  CUdeviceptr    d_S_ptrs;
  CUdeviceptr    d_b_ptrs;
  CUmodule       mod;
  CUfunction     fn_pack_f16;
  CUfunction     fn_unpack_f16;
  CUfunction     fn_pack_q8;
  CUfunction     fn_unpack_q8;
  int            kernels_ready;
  Q35MinskyFrame frames[Q35_MINSKY_MAX_DEPTH];
} q35m;

static Q35GenStopFn q35_stop_cb = NULL;
static void*        q35_stop_ctx = NULL;
static int          q35_stop_cb_ran = 0;

void q35_gen_set_stop_cb(Q35GenStopFn cb, void* ctx) {
  q35_stop_cb = cb;
  q35_stop_ctx = ctx;
  q35_stop_cb_ran = 0;
}

int q35_gen_cb_used(void) {
  return q35_stop_cb_ran;
}

static CUcontext q35_ctx_cache = NULL;

static int q35_ensure_ctx(void) {
  CUcontext cur = NULL;
  if (cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur != NULL) {
    q35_ctx_cache = cur;
    return 0;
  }
  if (!q35_ctx_cache) {
    if (cuDevicePrimaryCtxRetain(&q35_ctx_cache, gpu_dev) != CUDA_SUCCESS) return -1;
  }
  return (cuCtxSetCurrent(q35_ctx_cache) == CUDA_SUCCESS) ? 0 : -1;
}

static double q35_now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int q35_compile_snap_kernels(void) {
  if (q35m.kernels_ready) return 0;
  nvrtcProgram prog = NULL;
  if (nvrtcCreateProgram(&prog, q35_snap_kernels_cu, "q35_snap.cu", 0, NULL, NULL) != NVRTC_SUCCESS) {
    return -1;
  }
  CUdevice dev = 0;
  int maj = 8, min = 6;
  if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
    cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  }
  char arch[32];
  snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", maj, min);
  const char* opts[2] = { arch, "--std=c++17" };
  nvrtcResult rc = nvrtcCompileProgram(prog, 2, opts);
  if (rc != NVRTC_SUCCESS) {
    size_t lsz = 0;
    nvrtcGetProgramLogSize(prog, &lsz);
    if (lsz > 1) {
      char* log = (char*)malloc(lsz);
      if (log) {
        nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "q35_minsky nvrtc error:\n%s\n", log);
        free(log);
      }
    }
    nvrtcDestroyProgram(&prog);
    return -1;
  }
  size_t bin_sz = 0;
  nvrtcGetCUBINSize(prog, &bin_sz);
  char* bin = (char*)malloc(bin_sz);
  if (!bin || nvrtcGetCUBIN(prog, bin) != NVRTC_SUCCESS) {
    free(bin);
    nvrtcDestroyProgram(&prog);
    return -1;
  }
  nvrtcDestroyProgram(&prog);

  CUresult mr = cuModuleLoadData(&q35m.mod, bin);
  free(bin);
  if (mr != CUDA_SUCCESS) {
    fprintf(stderr, "q35_minsky: cuModuleLoadData failed rc=%d\n", (int)mr);
    return -1;
  }
  if (cuModuleGetFunction(&q35m.fn_pack_f16,   q35m.mod, "q35_snap_pack_f16")   != CUDA_SUCCESS ||
      cuModuleGetFunction(&q35m.fn_unpack_f16, q35m.mod, "q35_snap_unpack_f16") != CUDA_SUCCESS ||
      cuModuleGetFunction(&q35m.fn_pack_q8,    q35m.mod, "q35_snap_pack_q8_0")  != CUDA_SUCCESS ||
      cuModuleGetFunction(&q35m.fn_unpack_q8,  q35m.mod, "q35_snap_unpack_q8_0")!= CUDA_SUCCESS) {
    fprintf(stderr, "q35_minsky: cuModuleGetFunction failed\n");
    cuModuleUnload(q35m.mod);
    q35m.mod = NULL;
    return -1;
  }
  q35m.kernels_ready = 1;
  return 0;
}

static int q35_discover_geometry(void) {
  int ng = 0;
  u64 hs[LLB_MAXL], hb[LLB_MAXL];
  for (int i = 0; i < LLB_MAXL; i++) {
    if (pass_on[i] && pass_S[i] != 0 && pass_b[i] != 0) {
      q35m.gdn_layers[ng] = i;
      hs[ng] = (u64)pass_S[i];
      hb[ng] = (u64)pass_b[i];
      ng++;
    }
  }
  if (ng <= 0) return 0; // no prefill has initialized layer buffers yet
  u32 cv = 2u * llb_sh.lkh * llb_sh.sd + llb_sh.lvh * llb_sh.sd;
  u32 s_el = llb_sh.lvh * llb_sh.sd * llb_sh.sd;
  u32 b_el = 4u * cv;
  if (s_el == 0 || b_el == 0) return -1;

  q35m.n_gdn = ng;
  q35m.S_elems = s_el;
  q35m.b_elems = b_el;

  if (q35m.snap_fmt == Q35_MINSKY_SNAP_Q8_0) {
    size_t nblk = ((size_t)s_el + 31u) / 32u;
    q35m.S_layer_bytes = nblk * 34u;
    q35m.b_layer_bytes = (size_t)b_el * 2u;
  } else if (q35m.snap_fmt == Q35_MINSKY_SNAP_FP16) {
    q35m.S_layer_bytes = (size_t)s_el * 2u;
    q35m.b_layer_bytes = (size_t)b_el * 2u;
  } else {
    q35m.S_layer_bytes = (size_t)s_el * 4u;
    q35m.b_layer_bytes = (size_t)b_el * 4u;
  }
  q35m.S_total_bytes = (size_t)ng * q35m.S_layer_bytes;
  q35m.b_total_bytes = (size_t)ng * q35m.b_layer_bytes;
  q35m.frame_bytes   = q35m.S_total_bytes + q35m.b_total_bytes;

  size_t pt_sz = (size_t)ng * sizeof(u64);
  if (!q35m.d_S_ptrs) {
    if (cuMemAlloc(&q35m.d_S_ptrs, pt_sz) != CUDA_SUCCESS ||
        cuMemAlloc(&q35m.d_b_ptrs, pt_sz) != CUDA_SUCCESS) {
      return -1;
    }
  }
  if (cuMemcpyHtoD(q35m.d_S_ptrs, hs, pt_sz) != CUDA_SUCCESS ||
      cuMemcpyHtoD(q35m.d_b_ptrs, hb, pt_sz) != CUDA_SUCCESS) {
    return -1;
  }
  return 0;
}

int q35_minsky_init(int snap_fmt, int max_depth) {
  memset(&q35m, 0, sizeof q35m);
  if (snap_fmt < Q35_MINSKY_SNAP_FP32 || snap_fmt > Q35_MINSKY_SNAP_Q8_0) return -1;
  if (max_depth < 1 || max_depth > Q35_MINSKY_MAX_DEPTH) max_depth = Q35_MINSKY_MAX_DEPTH;
  q35m.snap_fmt = snap_fmt;
  q35m.max_depth = max_depth;
  return 0;
}

void q35_minsky_free(void) {
  (void)q35_ensure_ctx();
  (void)cuCtxSynchronize();
  for (int i = 0; i < Q35_MINSKY_MAX_DEPTH; i++) {
    if (q35m.frames[i].d_slab) {
      cuMemFree(q35m.frames[i].d_slab);
      q35m.frames[i].d_slab = 0;
    }
    q35m.frames[i].slab_bytes = 0;
    q35m.frames[i].active = 0;
  }
  if (q35m.d_S_ptrs) { cuMemFree(q35m.d_S_ptrs); q35m.d_S_ptrs = 0; }
  if (q35m.d_b_ptrs) { cuMemFree(q35m.d_b_ptrs); q35m.d_b_ptrs = 0; }
  if (q35m.mod) { cuModuleUnload(q35m.mod); q35m.mod = NULL; }
  q35m.kernels_ready = 0;
  q35m.depth = 0;
}

int q35_minsky_reset(void) {
  (void)q35_ensure_ctx();
  (void)cuCtxSynchronize();
  for (int i = 0; i < Q35_MINSKY_MAX_DEPTH; i++) {
    q35m.frames[i].active = 0;
    q35m.frames[i].slot_id = -1;
  }
  q35m.depth = 0;
  for (int i = 0; i < LLB_MAXL; i++) {
    pass_r[i] = 0;
    pass_pos[i] = 0;
  }
#if defined(LLB_COWRIE_INCLUDED) || defined(LLB_COWRIE_H)
  cowrie_on_minsky_rewind();
#endif
  return 0;
}

int q35_minsky_push(int slot, int saved_pos, int32_t saved_next_tok,
                    int* out_frame_id, uint64_t* out_saved_bytes, double* out_lat_us) {
  if (q35m.depth >= q35m.max_depth || slot < 0) return -1;
  for (int i = 0; i < q35m.depth; i++) {
    if (q35m.frames[i].slot_id == slot) return -2;
  }
  if (q35_ensure_ctx() != 0 || cuCtxSynchronize() != CUDA_SUCCESS) return -1;

  int d = q35m.depth;
  Q35MinskyFrame* f = &q35m.frames[d];
  uint64_t saved_b = 0;
  double lat_us = 0.0;

  if (saved_pos > 0) {
    if (q35m.n_gdn == 0 && q35_discover_geometry() != 0) return -1;
    if (q35m.n_gdn > 0) {
      if (q35m.snap_fmt != Q35_MINSKY_SNAP_FP32 && q35_compile_snap_kernels() != 0) return -1;
      if (f->d_slab == 0 || f->slab_bytes < q35m.frame_bytes) {
        if (f->d_slab) { cuMemFree(f->d_slab); f->d_slab = 0; f->slab_bytes = 0; }
        if (cuMemAlloc(&f->d_slab, q35m.frame_bytes) != CUDA_SUCCESS) return -1;
        f->slab_bytes = q35m.frame_bytes;
      }
      double t0 = q35_now_us();
      CUdeviceptr dst_S = f->d_slab;
      CUdeviceptr dst_b = f->d_slab + q35m.S_total_bytes;
      u32 nl = (u32)q35m.n_gdn;
      if (q35m.snap_fmt == Q35_MINSKY_SNAP_Q8_0) {
        u32 nblk = (q35m.S_elems + 31u) >> 5;
        u32 stride_S = (u32)q35m.S_layer_bytes;
        void* as[] = { &q35m.d_S_ptrs, &dst_S, &q35m.S_elems, &stride_S, &nl };
        if (cuLaunchKernel(q35m.fn_pack_q8, (nblk + 7u) / 8u, nl, 1, 256, 1, 1, 0, NULL, as, NULL) != CUDA_SUCCESS) return -1;
        u32 stride_b = q35m.b_elems;
        void* ab[] = { &q35m.d_b_ptrs, &dst_b, &q35m.b_elems, &stride_b, &nl };
        if (cuLaunchKernel(q35m.fn_pack_f16, (q35m.b_elems + 511u) / 512u, nl, 1, 256, 1, 1, 0, NULL, ab, NULL) != CUDA_SUCCESS) return -1;
      } else if (q35m.snap_fmt == Q35_MINSKY_SNAP_FP16) {
        u32 stride_S = q35m.S_elems;
        void* as[] = { &q35m.d_S_ptrs, &dst_S, &q35m.S_elems, &stride_S, &nl };
        if (cuLaunchKernel(q35m.fn_pack_f16, (q35m.S_elems + 511u) / 512u, nl, 1, 256, 1, 1, 0, NULL, as, NULL) != CUDA_SUCCESS) return -1;
        u32 stride_b = q35m.b_elems;
        void* ab[] = { &q35m.d_b_ptrs, &dst_b, &q35m.b_elems, &stride_b, &nl };
        if (cuLaunchKernel(q35m.fn_pack_f16, (q35m.b_elems + 511u) / 512u, nl, 1, 256, 1, 1, 0, NULL, ab, NULL) != CUDA_SUCCESS) return -1;
      } else {
        for (int k = 0; k < q35m.n_gdn; k++) {
          int li = q35m.gdn_layers[k];
          if (cuMemcpyDtoDAsync(dst_S + (size_t)k * q35m.S_layer_bytes, pass_S[li], q35m.S_layer_bytes, NULL) != CUDA_SUCCESS ||
              cuMemcpyDtoDAsync(dst_b + (size_t)k * q35m.b_layer_bytes, pass_b[li], q35m.b_layer_bytes, NULL) != CUDA_SUCCESS) {
            return -1;
          }
        }
      }
      if (cuCtxSynchronize() != CUDA_SUCCESS) return -1;
      lat_us = q35_now_us() - t0;
      saved_b = (uint64_t)q35m.frame_bytes;
    }
  }

  f->active = 1;
  f->slot_id = slot;
  f->frame_id = ++q35m.next_frame_id;
  f->saved_pos = saved_pos;
  f->saved_next_tok = saved_next_tok;
  memcpy(f->saved_r, pass_r, sizeof f->saved_r);
  q35m.depth = d + 1;
  if (out_frame_id) *out_frame_id = f->frame_id;
  if (out_saved_bytes) *out_saved_bytes = saved_b;
  if (out_lat_us) *out_lat_us = lat_us;
  return 0;
}

int q35_minsky_pop(int slot, int* out_pos, int32_t* out_next_tok,
                   uint64_t* out_restored_bytes, double* out_lat_us) {
  if (q35m.depth <= 0) return -1;
  int idx = -1;
  if (slot < 0) {
    idx = q35m.depth - 1;
  } else {
    for (int i = q35m.depth - 1; i >= 0; i--) {
      if (q35m.frames[i].slot_id == slot) { idx = i; break; }
    }
  }
  if (idx < 0) return -2;
  if (q35_ensure_ctx() != 0 || cuCtxSynchronize() != CUDA_SUCCESS) return -1;

  Q35MinskyFrame* f = &q35m.frames[idx];
  uint64_t rest_b = 0;
  double lat_us = 0.0;

  if (f->saved_pos > 0 && q35m.n_gdn > 0 && f->d_slab != 0) {
    double t0 = q35_now_us();
    CUdeviceptr src_S = f->d_slab;
    CUdeviceptr src_b = f->d_slab + q35m.S_total_bytes;
    u32 nl = (u32)q35m.n_gdn;
    if (q35m.snap_fmt == Q35_MINSKY_SNAP_Q8_0) {
      u32 nblk = (q35m.S_elems + 31u) >> 5;
      u32 stride_S = (u32)q35m.S_layer_bytes;
      void* as[] = { &src_S, &q35m.d_S_ptrs, &q35m.S_elems, &stride_S, &nl };
      if (cuLaunchKernel(q35m.fn_unpack_q8, (nblk + 7u) / 8u, nl, 1, 256, 1, 1, 0, NULL, as, NULL) != CUDA_SUCCESS) return -1;
      u32 stride_b = q35m.b_elems;
      void* ab[] = { &src_b, &q35m.d_b_ptrs, &q35m.b_elems, &stride_b, &nl };
      if (cuLaunchKernel(q35m.fn_unpack_f16, (q35m.b_elems + 511u) / 512u, nl, 1, 256, 1, 1, 0, NULL, ab, NULL) != CUDA_SUCCESS) return -1;
    } else if (q35m.snap_fmt == Q35_MINSKY_SNAP_FP16) {
      u32 stride_S = q35m.S_elems;
      void* as[] = { &src_S, &q35m.d_S_ptrs, &q35m.S_elems, &stride_S, &nl };
      if (cuLaunchKernel(q35m.fn_unpack_f16, (q35m.S_elems + 511u) / 512u, nl, 1, 256, 1, 1, 0, NULL, as, NULL) != CUDA_SUCCESS) return -1;
      u32 stride_b = q35m.b_elems;
      void* ab[] = { &src_b, &q35m.d_b_ptrs, &q35m.b_elems, &stride_b, &nl };
      if (cuLaunchKernel(q35m.fn_unpack_f16, (q35m.b_elems + 511u) / 512u, nl, 1, 256, 1, 1, 0, NULL, ab, NULL) != CUDA_SUCCESS) return -1;
    } else {
      for (int k = 0; k < q35m.n_gdn; k++) {
        int li = q35m.gdn_layers[k];
        if (cuMemcpyDtoDAsync(pass_S[li], src_S + (size_t)k * q35m.S_layer_bytes, q35m.S_layer_bytes, NULL) != CUDA_SUCCESS ||
            cuMemcpyDtoDAsync(pass_b[li], src_b + (size_t)k * q35m.b_layer_bytes, q35m.b_layer_bytes, NULL) != CUDA_SUCCESS) {
          return -1;
        }
      }
    }
    if (cuCtxSynchronize() != CUDA_SUCCESS) return -1;
    lat_us = q35_now_us() - t0;
    rest_b = (uint64_t)q35m.frame_bytes;
  }

  // Restore exact per-layer positions (0 B copied for Full-Attention KV!) and GDN conv ring indices.
  memcpy(pass_r, f->saved_r, sizeof pass_r);
  u32 restored_pp = (f->saved_pos > 0) ? (u32)(f->saved_pos - 1) : 0u;
  for (int i = 0; i < LLB_MAXL; i++) {
    if (pass_on[i]) pass_pos[i] = restored_pp;
  }
#if defined(LLB_COWRIE_INCLUDED) || defined(LLB_COWRIE_H)
  cowrie_on_minsky_rewind();
#endif

  int rpos = f->saved_pos;
  int32_t rnext = f->saved_next_tok;
  for (int i = idx; i < q35m.depth; i++) {
    q35m.frames[i].active = 0;
    q35m.frames[i].slot_id = -1;
  }
  q35m.depth = idx;
  if (out_pos) *out_pos = rpos;
  if (out_next_tok) *out_next_tok = rnext;
  if (out_restored_bytes) *out_restored_bytes = rest_b;
  if (out_lat_us) *out_lat_us = lat_us;
  return 0;
}

int q35_minsky_commit(int slot) {
  if (q35m.depth <= 0) return -1;
  int idx = -1;
  if (slot < 0) {
    idx = q35m.depth - 1;
  } else {
    for (int i = q35m.depth - 1; i >= 0; i--) {
      if (q35m.frames[i].slot_id == slot) { idx = i; break; }
    }
  }
  if (idx < 0) return -2;
  for (int i = idx; i < q35m.depth; i++) {
    q35m.frames[i].active = 0;
    q35m.frames[i].slot_id = -1;
  }
  q35m.depth = idx;
  return 0;
}

int q35_minsky_depth(void) { return q35m.depth; }

int q35_minsky_slot_at(int idx) {
  if (idx < 0 || idx >= q35m.depth) return -1;
  return q35m.frames[idx].slot_id;
}

uint64_t q35_minsky_bytes_per_frame(void) {
  if (q35m.n_gdn == 0) (void)q35_discover_geometry();
  return (uint64_t)q35m.frame_bytes;
}

uint64_t q35_minsky_kv_bytes(void) {
  if (llb_sh.nkv == 0 || llb_sh.hd == 0) return 0;
  size_t rbytes = llb_kv_row_bytes((size_t)llb_sh.nkv * (size_t)llb_sh.hd);
  uint64_t total = 0;
  for (int i = 0; i < LLB_MAXL; i++) {
    if (pass_on[i] && pass_kc[i] != 0 && pass_kcap[i] > 0) {
      total += (uint64_t)pass_kcap[i] * (uint64_t)rbytes * 2ull;
    }
  }
  return total;
}

const char* q35_minsky_snap_fmt_name(void) {
  if (q35m.snap_fmt == Q35_MINSKY_SNAP_Q8_0) return "q8_0";
  if (q35m.snap_fmt == Q35_MINSKY_SNAP_FP16) return "fp16";
  return "fp32";
}

void q35_minsky_vram_info(double* free_mib, double* total_mib) {
  size_t vf = 0, vt = 0;
  if (q35_ensure_ctx() == 0 && cuMemGetInfo(&vf, &vt) == CUDA_SUCCESS) {
    if (free_mib) *free_mib = (double)vf / 1048576.0;
    if (total_mib) *total_mib = (double)vt / 1048576.0;
  } else {
    if (free_mib) *free_mib = 0.0;
    if (total_mib) *total_mib = 0.0;
  }
}

#endif // LLB_Q35_MINSKY_IMPL
#endif // LLB_Q35_MINSKY_H
