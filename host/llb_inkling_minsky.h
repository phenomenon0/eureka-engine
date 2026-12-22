// host/llb_inkling_minsky.h — 48-Visit Minsky Register Runtime & Paged-SWA-CoW
// Block Manager for Inkling-2-Mini (`inkling2_loop`).
//
// Zero-dependency header-only C11 + optional CUDA Driver API / NVRTC runtime:
//   - Compiles cleanly with ZERO CUDA headers on CPU (`-std=c11 -Wall -Wextra -Werror`)
//     for ASan/UBSan/LSan/Valgrind/clang-analyze/cppcheck verification.
//   - Automatically enables CUDA Driver API + NVRTC GPU kernels when `<cuda.h>` is
//     included before this header or `-DINK_MINSKY_USE_CUDA=1` is defined (unless
//     `-DINK_MINSKY_CPU_ONLY=1` is set).
//
// Exact Inkling-2-Mini 48-visit state geometry (verified against host/llb_inkling_fmt.h,
// host/llb_inkling.h, host/llb_inkling.cuh, and host/llb_inkling_dspark.h):
//   - 48 visits (`INK_MK_N_VISITS = 48`): default 40 SWA (`win = 1024`) + 8 Global
//     (`visit_is_swa[v] = ((v + 1) % 6) != 0`), with full support for custom `visit_is_swa[48]`.
//   - Per-visit KV: `8` KV heads x `128` head_dim = `1024` dims for K and `1024` dims for V.
//     * `INK_MK_PAGE_TOKENS = 16` tokens/page:
//       - FP16 / BF16 (`2 B/elem`, matching `llb_inkling.h` `u16`): `64 KiB` / visit-page.
//       - FP32 (`4 B/elem`, F32-compatible mode): `128 KiB` / visit-page.
//   - 48 ShortConv4 recurrent states: 3 lag vectors x `6656` channels (`1024 K + 1024 V +
//     2304 Attn + 2304 MLP`) x FP32 = `79,872 B/visit` (`3,833,856 B` across all 48 visits).
//   - DSpark 3-layer context KV (`SWA_RING = 2048`) & Markov state cursor tracking.
//   - CoW prefix sharing (`ink_minsky_fork_slot`), device-resident page tables
//     (`d_page_table[slot][48][pt_stride]`), O(1) LIFO frames (depth 64), SWA ring wrap
//     protection, zero-copy speculative commit, and fail-closed bounds checks.
#ifndef LLB_INKLING_MINSKY_H
#define LLB_INKLING_MINSKY_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(INK_MINSKY_CPU_ONLY) && (defined(INK_MINSKY_USE_CUDA) || defined(CUDA_VERSION))
#define INK_MINSKY_HAVE_CUDA 1
#ifndef CUDA_VERSION
#include <cuda.h>
#endif
#include <nvrtc.h>
#else
#define INK_MINSKY_HAVE_CUDA 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---- Inkling-2-Mini 48-Visit Geometry & Pool Constants ----------------------
#define INK_MK_N_VISITS          48
#define INK_MK_N_KV              8
#define INK_MK_HEAD_DIM          128
#define INK_MK_KV_DIM            (INK_MK_N_KV * INK_MK_HEAD_DIM)   /* 1024 */
#define INK_MK_HIDDEN            2304
#define INK_MK_SWA_WIN           1024

#define INK_MK_PAGE_TOKENS       16
#define INK_MK_PAGE_SHIFT        4
#define INK_MK_PAGE_MASK         15
#define INK_MK_SWA_RING_PAGES    128    /* 128 * 16 = 2048 tokens (power-of-2 ring) */
#define INK_MK_SWA_RING_MASK     127

#define INK_MK_SCONV_LAGS        3
#define INK_MK_SCONV_CHANNELS    (INK_MK_KV_DIM * 2 + INK_MK_HIDDEN * 2)  /* 6656 */
#define INK_MK_SCONV_VISIT_ELEMS (INK_MK_SCONV_LAGS * INK_MK_SCONV_CHANNELS) /* 19,968 */
#define INK_MK_SCONV_VISIT_BYTES ((size_t)INK_MK_SCONV_VISIT_ELEMS * 4u)     /* 79,872 B */
#define INK_MK_SCONV_TOTAL_BYTES ((size_t)INK_MK_N_VISITS * INK_MK_SCONV_VISIT_BYTES) /* 3,833,856 B */

/* Sub-stream byte offsets inside each visit's contiguous 79,872 B ShortConv4 slice */
#define INK_MK_SCONV_OFF_K       0u
#define INK_MK_SCONV_OFF_V       ((size_t)INK_MK_SCONV_LAGS * INK_MK_KV_DIM * 4u) /* 12,288 */
#define INK_MK_SCONV_OFF_A       ((size_t)INK_MK_SCONV_LAGS * INK_MK_KV_DIM * 8u) /* 24,576 */
#define INK_MK_SCONV_OFF_M       (INK_MK_SCONV_OFF_A + (size_t)INK_MK_SCONV_LAGS * INK_MK_HIDDEN * 4u) /* 52,224 */

#define INK_MK_DSPARK_LAYERS     3
#define INK_MK_DSPARK_SWA_RING   2048
#define INK_MK_DSPARK_MARKOV_R   256

#define INK_MK_MAX_SLOTS         256
#define INK_MK_MAX_FRAMES        64
#define INK_MK_MAX_TREE_CAP      16
#define INK_MK_MAX_SLABS         256

/* Push flags */
#define INK_MK_PUSH_DEFAULT      0u  /* Zero-copy CoW pin of KV tail + ShortConv4 */
#define INK_MK_PUSH_EAGER_SCONV  1u  /* Immediately DtoDAsync ShortConv4 into ring buffer */

// ---- Status Codes (Explicit Fail-Closed API) --------------------------------
typedef enum {
  INK_MK_OK                  =  0,
  INK_MK_ERR_ARG             = -1,
  INK_MK_ERR_BAD_SLOT        = -2,
  INK_MK_ERR_SLOT_FULL       = -3,
  INK_MK_ERR_DOUBLE_FREE     = -4,
  INK_MK_ERR_OOM             = -5,
  INK_MK_ERR_OVERFLOW        = -6,
  INK_MK_ERR_STACK_FULL      = -7,
  INK_MK_ERR_STACK_EMPTY     = -8,
  INK_MK_ERR_SWA_OVERWRITTEN = -9,
  INK_MK_ERR_BOUNDS          = -10,
  INK_MK_ERR_CUDA            = -11,
  INK_MK_ERR_STATE           = -12
} InkMinskyStatus;

typedef enum {
  INK_MK_KV_F16  = 0,  /* 2 B/elem -> 64 KiB / visit-page (matches host/llb_inkling.h) */
  INK_MK_KV_BF16 = 1,  /* 2 B/elem -> 64 KiB / visit-page */
  INK_MK_KV_F32  = 2   /* 4 B/elem -> 128 KiB / visit-page (F32-compatible mode) */
} InkMinskyKvDtype;

// ---- Configuration & Public Descriptor Structs ------------------------------
typedef struct {
  int              max_slots;            /* 1 .. INK_MK_MAX_SLOTS (default 64) */
  int32_t          max_ctx;              /* max global sequence length (default 8192) */
  int32_t          swa_win;              /* sliding window tokens (default 1024) */
  InkMinskyKvDtype kv_dtype;             /* default INK_MK_KV_F16 */
  uint32_t         slab_pages;           /* power-of-2 pages per slab (default 512 = 32 MiB F16) */
  uint32_t         initial_pages;        /* pages pre-allocated at init (0 => 1 slab) */
  uint32_t         max_pool_pages;       /* hard cap on total KV pages (default 65536 = 4 GiB F16) */
  uint32_t         initial_sconv_bufs;   /* ShortConv4 buffers pre-allocated at init (default 4) */
  uint32_t         max_sconv_bufs;       /* hard cap on ShortConv4 buffers (default max_slots + 64) */
  size_t           vram_reserve_bytes;   /* GPU VRAM headroom to leave free on slab growth */
  int              use_custom_swa_map;   /* 0 => default 40 SWA + 8 Global; 1 => use visit_is_swa[] */
  uint8_t          visit_is_swa[INK_MK_N_VISITS];
  int              use_cuda;             /* 0 => CPU backing store; 1 => live CUDA GPU VRAM */
#if INK_MINSKY_HAVE_CUDA
  CUcontext        cu_ctx;               /* optional existing CUcontext (NULL => retain dev 0) */
  CUstream         cu_stream;            /* optional existing CUstream (NULL => create private) */
#endif
} InkMinskyConfig;

typedef struct {
  uint32_t frame_id;
  int32_t  saved_pos;
  int32_t  saved_swa_lo_lp;
  int32_t  saved_swa_hi_lp;
  int32_t  saved_glob_n_pages;
  int32_t  saved_dspark_pos;
  int32_t  saved_dspark_markov_step;
  int32_t  saved_sconv_buf_id;
  int32_t  saved_tail_lp;
  uint8_t  has_saved_tail;
  uint8_t  flags;
  int32_t  saved_tail_page[INK_MK_N_VISITS];
} InkMinskyFrame;

typedef struct {
  const void* d_stage_k;       /* optional [48, tree_cap, 1024] staged K (NULL => direct-paged 0-copy!) */
  const void* d_stage_v;       /* optional [48, tree_cap, 1024] staged V */
  const void* d_stage_sconv;   /* optional [48, tree_cap, 6656] F32 staged ShortConv4 raw channels */
  const void* d_n_acc_gpu;     /* optional GPU int32_t* accepted count override */
  int32_t     tree_cap;        /* e.g. 8 or 16 */
  int         stage_kv_is_f32; /* 1 if d_stage_k/v are F32 (converted to F16 on commit), 0 if matching KV dtype */
  int         src_is_device;   /* 1 if pointers are GPU device pointers (CUDA mode), 0 if host pointers */
  int         pop_frame;       /* 1 => pop top LIFO frame if stack non-empty (default 1) */
} InkMinskySpecCommit;

typedef struct {
  int      in_use;
  int      slot_id;
  int      parent_slot;
  uint32_t generation;
  int32_t  pos;
  int32_t  swa_lo_lp;
  int32_t  swa_hi_lp;
  int32_t  glob_n_pages;
  int32_t  dspark_pos;
  int32_t  dspark_markov_step;
  int32_t  sconv_buf_id;
  int      frame_depth;
} InkMinskySlotInfo;

typedef struct {
  uint64_t vram_used_bytes;
  uint64_t vram_allocated_bytes;
  uint64_t kv_live_bytes;
  uint64_t kv_virtual_bytes;
  uint64_t sconv_live_bytes;
  uint64_t sconv_virtual_bytes;
  uint64_t page_table_bytes;
  double   cow_savings_pct;
  uint32_t total_pool_pages;
  uint32_t live_pages;
  uint32_t free_pages;
  uint32_t cow_shared_pages;
  uint32_t active_slots;
  uint32_t max_slots;
  uint32_t live_sconv_bufs;
  uint32_t cow_shared_sconv_bufs;
  uint64_t total_pushes;
  uint64_t total_rollbacks;
  uint64_t total_commits;
  uint64_t total_forks;
  uint64_t total_cow_splits;
  uint64_t total_swa_evictions;
  double   avg_rollback_us;
  double   avg_fork_us;
  double   avg_push_us;
  double   avg_commit_us;
} InkMinskyStats;

// ---- Internal Structures ----------------------------------------------------
typedef struct {
  int32_t visit;
  int32_t lp;
  int32_t phys_page;
} InkMkPinnedSwaEntry;

typedef struct {
  InkMinskyFrame       pub;
  InkMkPinnedSwaEntry* pinned_swa;
  uint32_t             pinned_swa_len;
  uint32_t             pinned_swa_cap;
} InkMkFrameInternal;

typedef struct {
  int                in_use;
  int                parent_slot;
  uint32_t           generation;
  int32_t            pos;
  int32_t            swa_lo_lp;
  int32_t            swa_hi_lp;
  int32_t            glob_n_pages;
  int32_t            dspark_pos;
  int32_t            dspark_markov_step;
  int32_t            sconv_buf_id;
  int                sp;
  InkMkFrameInternal frames[INK_MK_MAX_FRAMES];
} InkMkSlot;

typedef struct {
  int32_t p[INK_MK_N_VISITS];
} InkMkPages48;

typedef struct {
  int32_t src[INK_MK_N_VISITS];
  int32_t dst[INK_MK_N_VISITS];
  int32_t lp_slot[INK_MK_N_VISITS];
} InkMkCowBatch48;

typedef struct {
  int              initialized;
  int              gpu_enabled;
  InkMinskyKvDtype kv_dtype;
  uint32_t         kv_elem_bytes;
  size_t           page_bytes;        /* 65536 (F16/BF16) or 131072 (F32) */
  size_t           page_plane_bytes;  /* page_bytes / 2 (K plane, then V plane) */

  int              max_slots;
  int32_t          max_ctx;
  int32_t          swa_win;
  int32_t          max_glob_pages;
  int32_t          pt_stride;         /* max(max_glob_pages, INK_MK_SWA_RING_PAGES) */
  uint8_t          visit_is_swa[INK_MK_N_VISITS];
  uint64_t         visit_is_swa_mask;
  int              n_swa_visits;
  int              n_global_visits;

  /* KV page slab allocator */
  uint32_t         slab_pages;
  uint32_t         slab_shift;
  uint32_t         slab_mask;
  size_t           slab_bytes;
  uint32_t         n_slabs;
  uint32_t         max_slabs;
  uint32_t         total_pages;
  uint32_t         cap_pages;
  size_t           vram_reserve_bytes;
  uint8_t*         h_slabs[INK_MK_MAX_SLABS];      /* CPU backing slabs when !gpu_enabled */
  uint64_t         slab_addrs[INK_MK_MAX_SLABS];   /* device pointers when gpu_enabled */
  int32_t*         refcnt;
  uint8_t*         page_state;                     /* 0=FREE, 1=LIVE */
  int32_t*         free_stack;
  uint32_t         free_top;
  uint32_t         live_pages;
  uint32_t         cow_shared_pages;
  uint64_t         total_page_refs;

  /* ShortConv4 CoW buffer pool (each buffer = 3,833,856 B contiguous across 48 visits) */
  uint32_t         sconv_cap;
  uint32_t         sconv_allocated;
  uint8_t**        h_sconv_bufs;                   /* CPU backing buffers when !gpu_enabled */
  uint64_t*        d_sconv_bufs;                   /* GPU device pointers when gpu_enabled */
  int32_t*         sconv_refcnt;
  uint8_t*         sconv_state;                    /* 0=FREE, 1=LIVE */
  int32_t*         sconv_free_stack;
  uint32_t         sconv_free_top;
  uint32_t         live_sconv_bufs;
  uint32_t         cow_shared_sconv_bufs;
  uint64_t         total_sconv_refs;

  /* Multi-session slot bank & host/device page tables */
  InkMkSlot*       slots;
  int32_t*         h_page_table;                   /* [max_slots][48][pt_stride] */
  size_t           page_table_bytes;
  uint32_t         active_slots;
  uint32_t         next_frame_id;
  uint32_t         gen_counter;

  /* Telemetry */
  uint64_t         total_pushes;
  uint64_t         total_rollbacks;
  uint64_t         total_commits;
  uint64_t         total_forks;
  uint64_t         total_cow_splits;
  uint64_t         total_swa_evictions;
  double           sum_push_us;
  double           sum_rollback_us;
  double           sum_commit_us;
  double           sum_fork_us;

#if INK_MINSKY_HAVE_CUDA
  CUdevice         cu_dev;
  CUcontext        cu_ctx;
  int              owns_cu_ctx;
  CUstream         cu_stream;
  int              owns_cu_stream;
  CUmodule         cu_mod;
  CUfunction       fn_pt_set_col48;
  CUfunction       fn_cow_split48;
  CUfunction       fn_set_slot_meta;
  CUfunction       fn_write_kv_paged;
  CUfunction       fn_read_kv_paged;
  CUfunction       fn_commit_spec_fused;
  CUdeviceptr      d_slabs;                        /* uint64_t[INK_MK_MAX_SLABS] */
  CUdeviceptr      d_page_table;                   /* int32_t[max_slots][48][pt_stride] */
  CUdeviceptr      d_slot_pos;                     /* int32_t[max_slots] */
  CUdeviceptr      d_slot_dspark_pos;              /* int32_t[max_slots] */
  CUdeviceptr      d_slot_sconv_ptrs;              /* uint64_t[max_slots] */
#endif
} InkMinskyPool;

// ---- Time & Pure-C11 IEEE-754 FP32->FP16 Helpers ----------------------------
static inline uint64_t ink_mk_now_ns(void) {
  struct timespec ts;
  if (timespec_get(&ts, TIME_UTC) != TIME_UTC) return 0u;
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint16_t ink_mk_f32_to_f16_cpu(float f) {
  uint32_t u = 0u;
  memcpy(&u, &f, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t exp  = (u >> 23) & 0xffu;
  uint32_t mant = u & 0x007fffffu;
  if (exp == 0xffu) {
    if (mant != 0u) return (uint16_t)(sign | 0x7e00u | ((mant >> 13) & 0x01ffu));
    return (uint16_t)(sign | 0x7c00u);
  }
  int32_t e = (int32_t)exp - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    uint32_t m        = mant | 0x00800000u;
    uint32_t shift    = (uint32_t)(14 - e);
    uint32_t low_mask = (1u << shift) - 1u;
    uint32_t half_bit = 1u << (shift - 1u);
    uint32_t frac     = m >> shift;
    uint32_t rem      = m & low_mask;
    if (rem > half_bit || (rem == half_bit && (frac & 1u) != 0u)) frac++;
    return (uint16_t)(sign | frac);
  }
  uint32_t frac = mant >> 13;
  uint32_t rem  = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (frac & 1u) != 0u)) {
    frac++;
    if (frac == 0x0400u) {
      frac = 0u;
      e++;
      if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    }
  }
  return (uint16_t)(sign | ((uint32_t)e << 10) | frac);
}

static inline int ink_mk_is_pow2_u32(uint32_t v) {
  return v != 0u && (v & (v - 1u)) == 0u;
}

static inline uint32_t ink_mk_ctz_u32(uint32_t v) {
  uint32_t s = 0u;
  while (v > 1u) {
    v >>= 1u;
    s++;
  }
  return s;
}

// ---- Default 48-Visit Inkling-2-Mini SWA Pattern ----------------------------
static inline void ink_minsky_default_visit_is_swa(uint8_t out[INK_MK_N_VISITS]) {
  if (!out) return;
  /* Exact match for host/llb_inkling_fmt.h (ink_cfg_defaults + ink_cfg_build_visits)
   * and live Inkling-2-Mini-SQ-20.strata manifest:
   *   40 SWA visits (win=1024), 8 Global visits at v in {5, 11, 17, 23, 29, 35, 41, 47}. */
  for (int v = 0; v < INK_MK_N_VISITS; v++) {
    out[v] = (uint8_t)(((v + 1) % 6) != 0);
  }
}

static inline void ink_minsky_config_defaults(InkMinskyConfig* cfg) {
  if (!cfg) return;
  memset(cfg, 0, sizeof(*cfg));
  cfg->max_slots          = 64;
  cfg->max_ctx            = 8192;
  cfg->swa_win            = INK_MK_SWA_WIN;
  cfg->kv_dtype           = INK_MK_KV_F16;
  cfg->slab_pages         = 512u;
  cfg->initial_pages      = 512u;
  cfg->max_pool_pages     = 65536u;
  cfg->initial_sconv_bufs = 4u;
  cfg->max_sconv_bufs     = 128u;
  cfg->vram_reserve_bytes = 256ull << 20;
  cfg->use_custom_swa_map = 0;
  ink_minsky_default_visit_is_swa(cfg->visit_is_swa);
  cfg->use_cuda           = 0;
}

// ---- Page Table Indexing Helpers --------------------------------------------
static inline int32_t ink_mk_lp_slot(const InkMinskyPool* pool, int visit, int32_t lp) {
  if (pool->visit_is_swa[visit]) {
    return lp & INK_MK_SWA_RING_MASK;
  }
  return lp;
}

static inline size_t ink_mk_pt_index(const InkMinskyPool* pool, int slot, int visit, int32_t lp_slot) {
  return ((size_t)slot * (size_t)INK_MK_N_VISITS + (size_t)visit) * (size_t)pool->pt_stride + (size_t)lp_slot;
}

static inline int32_t ink_mk_pt_get(const InkMinskyPool* pool, int slot, int visit, int32_t lp) {
  int32_t ls = ink_mk_lp_slot(pool, visit, lp);
  if (ls < 0 || ls >= pool->pt_stride) return -1;
  return pool->h_page_table[ink_mk_pt_index(pool, slot, visit, ls)];
}

static inline void ink_mk_pt_set_host(InkMinskyPool* pool, int slot, int visit, int32_t lp, int32_t phys) {
  int32_t ls = ink_mk_lp_slot(pool, visit, lp);
  if (ls < 0 || ls >= pool->pt_stride) return;
  pool->h_page_table[ink_mk_pt_index(pool, slot, visit, ls)] = phys;
}

static inline uint8_t* ink_mk_cpu_page_ptr(const InkMinskyPool* pool, int32_t phys) {
  uint32_t p = (uint32_t)phys;
  uint32_t si = p >> pool->slab_shift;
  uint32_t off = p & pool->slab_mask;
  return pool->h_slabs[si] + (size_t)off * pool->page_bytes;
}

// ---- Embedded NVRTC CUDA Kernels (Compiled Once When use_cuda == 1) ---------
#if INK_MINSKY_HAVE_CUDA
static const char ink_mk_cuh_part1[] =
"typedef unsigned char u8;\n"
"typedef unsigned short u16;\n"
"typedef unsigned int u32;\n"
"typedef unsigned long long u64;\n"
"typedef int i32;\n"
"struct InkMkPages48 { i32 p[48]; };\n"
"struct InkMkCowBatch48 { i32 src[48]; i32 dst[48]; i32 lp_slot[48]; };\n"
"static __device__ __forceinline__ u16 mk_f2h(float f) {\n"
"  u16 h; asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(f)); return h;\n"
"}\n"
"static __device__ __forceinline__ u8* mk_page_ptr(\n"
"    const u64* slabs, u32 slab_shift, u32 slab_mask, u64 page_bytes, i32 phys) {\n"
"  u32 up = (u32)phys;\n"
"  return (u8*)(slabs[up >> slab_shift] + (u64)(up & slab_mask) * page_bytes);\n"
"}\n"
"extern \"C\" __global__ void __launch_bounds__(64) ink_mk_pt_set_col48(\n"
"    i32* __restrict__ pt, i32 slot, i32 pt_stride, i32 lp_slot_swa, i32 lp_slot_glob,\n"
"    u64 swa_mask, InkMkPages48 pages) {\n"
"  int v = threadIdx.x;\n"
"  if (v >= 48) return;\n"
"  i32 val = pages.p[v];\n"
"  if (val == (-2147483647 - 1)) return;\n"
"  i32 ls = ((swa_mask >> v) & 1ull) ? lp_slot_swa : lp_slot_glob;\n"
"  if (ls >= 0 && ls < pt_stride) {\n"
"    pt[((u64)slot * 48ull + (u64)v) * (u64)pt_stride + (u64)ls] = val;\n"
"  }\n"
"}\n"
"extern \"C\" __global__ void __launch_bounds__(256) ink_mk_cow_split48(\n"
"    const u64* __restrict__ slabs, u32 slab_shift, u32 slab_mask,\n"
"    u64 page_bytes, u32 copy_plane_bytes,\n"
"    i32* __restrict__ pt, i32 slot, i32 pt_stride, InkMkCowBatch48 batch) {\n"
"  int v = blockIdx.x;\n"
"  int tid = threadIdx.x;\n"
"  if (v >= 48) return;\n"
"  i32 dst_p = batch.dst[v];\n"
"  if (dst_p < 0) return;\n"
"  i32 src_p = batch.src[v];\n"
"  if (src_p >= 0 && src_p != dst_p && copy_plane_bytes > 0u) {\n"
"    u64 half_b = page_bytes >> 1;\n"
"    const u8* sp = mk_page_ptr(slabs, slab_shift, slab_mask, page_bytes, src_p);\n"
"    u8* dp = mk_page_ptr(slabs, slab_shift, slab_mask, page_bytes, dst_p);\n"
"    u32 n_u4 = copy_plane_bytes >> 4;\n"
"    const uint4* sk = (const uint4*)sp;\n"
"    uint4* dk = (uint4*)dp;\n"
"    const uint4* sv = (const uint4*)(sp + half_b);\n"
"    uint4* dv = (uint4*)(dp + half_b);\n"
"    for (u32 i = (u32)tid; i < n_u4; i += 256u) {\n"
"      dk[i] = sk[i];\n"
"      dv[i] = sv[i];\n"
"    }\n"
"  }\n"
"  if (tid == 0) {\n"
"    i32 ls = batch.lp_slot[v];\n"
"    if (ls >= 0 && ls < pt_stride) {\n"
"      pt[((u64)slot * 48ull + (u64)v) * (u64)pt_stride + (u64)ls] = dst_p;\n"
"    }\n"
"  }\n"
"}\n"
"extern \"C\" __global__ void __launch_bounds__(32) ink_mk_set_slot_meta(\n"
"    i32* __restrict__ d_pos, i32* __restrict__ d_ds_pos, u64* __restrict__ d_sconv,\n"
"    i32 slot, i32 pos, i32 ds_pos, u64 sconv_ptr) {\n"
"  if (threadIdx.x == 0) {\n"
"    if (d_pos) d_pos[slot] = pos;\n"
"    if (d_ds_pos) d_ds_pos[slot] = ds_pos;\n"
"    if (d_sconv) d_sconv[slot] = sconv_ptr;\n"
"  }\n"
"}\n";

static const char ink_mk_cuh_part2[] =
"extern \"C\" __global__ void __launch_bounds__(256) ink_mk_write_kv_paged(\n"
"    const u64* __restrict__ slabs, u32 slab_shift, u32 slab_mask,\n"
"    u64 page_bytes, u32 elem_bytes,\n"
"    const i32* __restrict__ pt, i32 slot, i32 pt_stride, u64 swa_mask,\n"
"    const u8* __restrict__ src_k, const u8* __restrict__ src_v,\n"
"    i32 pos0, i32 n_tokens) {\n"
"  int v = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;\n"
"  if (v >= 48 || m >= n_tokens) return;\n"
"  i32 p = pos0 + m;\n"
"  i32 lp = p >> 4;\n"
"  i32 off = p & 15;\n"
"  i32 ls = ((swa_mask >> v) & 1ull) ? (lp & 127) : lp;\n"
"  if (ls < 0 || ls >= pt_stride) return;\n"
"  i32 phys = pt[((u64)slot * 48ull + (u64)v) * (u64)pt_stride + (u64)ls];\n"
"  if (phys < 0) return;\n"
"  u64 row_b = 1024ull * (u64)elem_bytes;\n"
"  u64 half_b = page_bytes >> 1;\n"
"  u8* pg = mk_page_ptr(slabs, slab_shift, slab_mask, page_bytes, phys);\n"
"  u64 s_off = ((u64)v * (u64)n_tokens + (u64)m) * row_b;\n"
"  u64 d_off = (u64)off * row_b;\n"
"  u32 n_u4 = (u32)(row_b >> 4);\n"
"  const uint4* sk = (const uint4*)(src_k + s_off);\n"
"  const uint4* sv = (const uint4*)(src_v + s_off);\n"
"  uint4* dk = (uint4*)(pg + d_off);\n"
"  uint4* dv = (uint4*)(pg + half_b + d_off);\n"
"  for (u32 i = (u32)tid; i < n_u4; i += 256u) {\n"
"    dk[i] = sk[i];\n"
"    dv[i] = sv[i];\n"
"  }\n"
"}\n"
"extern \"C\" __global__ void __launch_bounds__(256) ink_mk_read_kv_paged(\n"
"    const u64* __restrict__ slabs, u32 slab_shift, u32 slab_mask,\n"
"    u64 page_bytes, u32 elem_bytes,\n"
"    const i32* __restrict__ pt, i32 slot, i32 pt_stride, u64 swa_mask,\n"
"    u8* __restrict__ dst_k, u8* __restrict__ dst_v,\n"
"    i32 pos0, i32 n_tokens) {\n"
"  int v = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;\n"
"  if (v >= 48 || m >= n_tokens) return;\n"
"  i32 p = pos0 + m;\n"
"  i32 lp = p >> 4;\n"
"  i32 off = p & 15;\n"
"  i32 ls = ((swa_mask >> v) & 1ull) ? (lp & 127) : lp;\n"
"  if (ls < 0 || ls >= pt_stride) return;\n"
"  i32 phys = pt[((u64)slot * 48ull + (u64)v) * (u64)pt_stride + (u64)ls];\n"
"  if (phys < 0) return;\n"
"  u64 row_b = 1024ull * (u64)elem_bytes;\n"
"  u64 half_b = page_bytes >> 1;\n"
"  const u8* pg = mk_page_ptr(slabs, slab_shift, slab_mask, page_bytes, phys);\n"
"  u64 d_off = ((u64)v * (u64)n_tokens + (u64)m) * row_b;\n"
"  u64 s_off = (u64)off * row_b;\n"
"  u32 n_u4 = (u32)(row_b >> 4);\n"
"  const uint4* sk = (const uint4*)(pg + s_off);\n"
"  const uint4* sv = (const uint4*)(pg + half_b + s_off);\n"
"  uint4* dk = (uint4*)(dst_k + d_off);\n"
"  uint4* dv = (uint4*)(dst_v + d_off);\n"
"  for (u32 i = (u32)tid; i < n_u4; i += 256u) {\n"
"    dk[i] = sk[i];\n"
"    dv[i] = sv[i];\n"
"  }\n"
"}\n";

static const char ink_mk_cuh_part3[] =
"extern \"C\" __global__ void __launch_bounds__(256) ink_mk_commit_spec_fused(\n"
"    const u64* __restrict__ slabs, u32 slab_shift, u32 slab_mask,\n"
"    u64 page_bytes, u32 elem_bytes,\n"
"    const i32* __restrict__ pt, i32 slot, i32 pt_stride, u64 swa_mask,\n"
"    float* __restrict__ sconv_dst,\n"
"    const u8* __restrict__ stage_k, const u8* __restrict__ stage_v,\n"
"    const float* __restrict__ stage_sconv, int stage_kv_is_f32,\n"
"    const i32* __restrict__ acc_path, const i32* __restrict__ n_acc_gpu,\n"
"    i32 n_acc_host, i32 pos0, i32 tree_cap, i32* __restrict__ d_slot_pos) {\n"
"  int v = blockIdx.x, by = blockIdx.y, tid = threadIdx.x;\n"
"  if (v >= 48) return;\n"
"  i32 n_acc = n_acc_gpu ? *n_acc_gpu : n_acc_host;\n"
"  if (n_acc < 0) n_acc = 0;\n"
"  if (n_acc > tree_cap && tree_cap > 0) n_acc = tree_cap;\n"
"  if (by < 8) {\n"
"    if (!stage_k || !stage_v) return;\n"
"    int kh = by;\n"
"    int is_v = (tid >= 128);\n"
"    int d = tid & 127;\n"
"    u64 half_b = page_bytes >> 1;\n"
"    u64 row_b = 1024ull * (u64)elem_bytes;\n"
"    #pragma unroll 1\n"
"    for (i32 k = 0; k < n_acc; k++) {\n"
"      i32 node = acc_path ? acc_path[k] : k;\n"
"      if (node < 0 || node >= tree_cap) continue;\n"
"      i32 p = pos0 + k;\n"
"      i32 lp = p >> 4;\n"
"      i32 off = p & 15;\n"
"      i32 ls = ((swa_mask >> v) & 1ull) ? (lp & 127) : lp;\n"
"      if (ls < 0 || ls >= pt_stride) continue;\n"
"      i32 phys = pt[((u64)slot * 48ull + (u64)v) * (u64)pt_stride + (u64)ls];\n"
"      if (phys < 0) continue;\n"
"      u8* pg = mk_page_ptr(slabs, slab_shift, slab_mask, page_bytes, phys);\n"
"      u8* dst_row = pg + (is_v ? half_b : 0ull) + (u64)off * row_b;\n"
"      u64 s_idx = (((u64)v * (u64)tree_cap + (u64)node) * 8ull + (u64)kh) * 128ull + (u64)d;\n"
"      u64 d_idx = (u64)kh * 128ull + (u64)d;\n"
"      const u8* src_p = is_v ? stage_v : stage_k;\n"
"      if (stage_kv_is_f32 && elem_bytes == 2u) {\n"
"        ((u16*)dst_row)[d_idx] = mk_f2h(((const float*)src_p)[s_idx]);\n"
"      } else if (elem_bytes == 2u) {\n"
"        ((u16*)dst_row)[d_idx] = ((const u16*)src_p)[s_idx];\n"
"      } else {\n"
"        ((float*)dst_row)[d_idx] = ((const float*)src_p)[s_idx];\n"
"      }\n"
"    }\n"
"  } else {\n"
"    int strm = by - 8;\n"
"    if (strm < 0 || strm >= 4 || !sconv_dst || !stage_sconv || n_acc <= 0) {\n"
"      if (v == 0 && by == 8 && tid == 0 && d_slot_pos) d_slot_pos[slot] = pos0 + n_acc;\n"
"      return;\n"
"    }\n"
"    int ch_off = (strm == 0) ? 0 : (strm == 1) ? 1024 : (strm == 2) ? 2048 : 4352;\n"
"    int C = (strm < 2) ? 1024 : 2304;\n"
"    int C4 = C >> 2;\n"
"    float4* hist4 = (float4*)(sconv_dst + (u64)v * (3ull * 6656ull) + (u64)ch_off * 3ull);\n"
"    const float* st_v = stage_sconv + (u64)v * (u64)tree_cap * 6656ull;\n"
"    if (n_acc >= 3) {\n"
"      #pragma unroll 1\n"
"      for (int lg = 0; lg < 3; lg++) {\n"
"        i32 nd = acc_path ? acc_path[n_acc - 3 + lg] : (n_acc - 3 + lg);\n"
"        if (nd >= 0 && nd < tree_cap) {\n"
"          const float4* sp = (const float4*)(st_v + (u64)nd * 6656ull + (u64)ch_off);\n"
"          #pragma unroll 1\n"
"          for (int c4 = tid; c4 < C4; c4 += 256) hist4[lg * C4 + c4] = sp[c4];\n"
"        }\n"
"      }\n"
"    } else if (n_acc == 2) {\n"
"      i32 n0 = acc_path ? acc_path[0] : 0;\n"
"      i32 n1 = acc_path ? acc_path[1] : 1;\n"
"      if (n0 >= 0 && n0 < tree_cap && n1 >= 0 && n1 < tree_cap) {\n"
"        const float4* s0 = (const float4*)(st_v + (u64)n0 * 6656ull + (u64)ch_off);\n"
"        const float4* s1 = (const float4*)(st_v + (u64)n1 * 6656ull + (u64)ch_off);\n"
"        #pragma unroll 1\n"
"        for (int c4 = tid; c4 < C4; c4 += 256) {\n"
"          float4 old2 = hist4[2 * C4 + c4];\n"
"          hist4[0 * C4 + c4] = old2;\n"
"          hist4[1 * C4 + c4] = s0[c4];\n"
"          hist4[2 * C4 + c4] = s1[c4];\n"
"        }\n"
"      }\n"
"    } else {\n"
"      i32 n0 = acc_path ? acc_path[0] : 0;\n"
"      if (n0 >= 0 && n0 < tree_cap) {\n"
"        const float4* s0 = (const float4*)(st_v + (u64)n0 * 6656ull + (u64)ch_off);\n"
"        #pragma unroll 1\n"
"        for (int c4 = tid; c4 < C4; c4 += 256) {\n"
"          float4 old1 = hist4[1 * C4 + c4];\n"
"          float4 old2 = hist4[2 * C4 + c4];\n"
"          hist4[0 * C4 + c4] = old1;\n"
"          hist4[1 * C4 + c4] = old2;\n"
"          hist4[2 * C4 + c4] = s0[c4];\n"
"        }\n"
"      }\n"
"    }\n"
"    if (v == 0 && strm == 0 && tid == 0 && d_slot_pos) d_slot_pos[slot] = pos0 + n_acc;\n"
"  }\n"
"}\n";

static inline int ink_mk_cuda_compile_module(InkMinskyPool* pool) {
  int maj = 0, min = 0;
  if (cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, pool->cu_dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, pool->cu_dev) != CUDA_SUCCESS) {
    return INK_MK_ERR_CUDA;
  }
  size_t l1 = strlen(ink_mk_cuh_part1);
  size_t l2 = strlen(ink_mk_cuh_part2);
  size_t l3 = strlen(ink_mk_cuh_part3);
  char* src = (char*)malloc(l1 + l2 + l3 + 1u);
  if (!src) return INK_MK_ERR_OOM;
  memcpy(src, ink_mk_cuh_part1, l1);
  memcpy(src + l1, ink_mk_cuh_part2, l2);
  memcpy(src + l1 + l2, ink_mk_cuh_part3, l3 + 1u);

  nvrtcProgram prog = NULL;
  if (nvrtcCreateProgram(&prog, src, "llb_inkling_minsky.cu", 0, NULL, NULL) != NVRTC_SUCCESS) {
    free(src);
    return INK_MK_ERR_CUDA;
  }
  free(src);

  char arch[32];
  snprintf(arch, sizeof(arch), "--gpu-architecture=sm_%d%d", maj, min);
  const char* opts[2] = { arch, "--use_fast_math" };
  if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
    size_t log_sz = 0;
    (void)nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1u) {
      char* log = (char*)calloc(log_sz + 1u, 1u);
      if (log) {
        (void)nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "llb_inkling_minsky NVRTC compile error:\n%s\n", log);
        free(log);
      }
    }
    (void)nvrtcDestroyProgram(&prog);
    return INK_MK_ERR_CUDA;
  }

  size_t bin_sz = 0;
  int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0u);
  if (!use_cubin && nvrtcGetPTXSize(prog, &bin_sz) != NVRTC_SUCCESS) {
    (void)nvrtcDestroyProgram(&prog);
    return INK_MK_ERR_CUDA;
  }
  char* bin = (char*)malloc(bin_sz + 1u);
  if (!bin) {
    (void)nvrtcDestroyProgram(&prog);
    return INK_MK_ERR_OOM;
  }
  nvrtcResult gr = use_cubin ? nvrtcGetCUBIN(prog, bin) : nvrtcGetPTX(prog, bin);
  (void)nvrtcDestroyProgram(&prog);
  if (gr != NVRTC_SUCCESS) {
    free(bin);
    return INK_MK_ERR_CUDA;
  }
  bin[bin_sz] = '\0';

  CUresult lr = cuModuleLoadData(&pool->cu_mod, bin);
  free(bin);
  if (lr != CUDA_SUCCESS) {
    pool->cu_mod = NULL;
    return INK_MK_ERR_CUDA;
  }

  if (cuModuleGetFunction(&pool->fn_pt_set_col48, pool->cu_mod, "ink_mk_pt_set_col48") != CUDA_SUCCESS ||
      cuModuleGetFunction(&pool->fn_cow_split48, pool->cu_mod, "ink_mk_cow_split48") != CUDA_SUCCESS ||
      cuModuleGetFunction(&pool->fn_set_slot_meta, pool->cu_mod, "ink_mk_set_slot_meta") != CUDA_SUCCESS ||
      cuModuleGetFunction(&pool->fn_write_kv_paged, pool->cu_mod, "ink_mk_write_kv_paged") != CUDA_SUCCESS ||
      cuModuleGetFunction(&pool->fn_read_kv_paged, pool->cu_mod, "ink_mk_read_kv_paged") != CUDA_SUCCESS ||
      cuModuleGetFunction(&pool->fn_commit_spec_fused, pool->cu_mod, "ink_mk_commit_spec_fused") != CUDA_SUCCESS) {
    (void)cuModuleUnload(pool->cu_mod);
    pool->cu_mod = NULL;
    return INK_MK_ERR_CUDA;
  }
  return INK_MK_OK;
}
#endif /* INK_MINSKY_HAVE_CUDA */

// ---- Internal KV Page & ShortConv4 Pool Operations --------------------------
static inline int ink_mk_kv_grow_slab(InkMinskyPool* pool) {
  if (pool->n_slabs >= pool->max_slabs) return INK_MK_ERR_OOM;
  uint32_t si = pool->n_slabs;
  uint32_t base_p = si * pool->slab_pages;
  if (base_p + pool->slab_pages > pool->cap_pages) return INK_MK_ERR_OOM;

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    size_t fv = 0u, tv = 0u;
    if (cuMemGetInfo(&fv, &tv) == CUDA_SUCCESS) {
      if (fv < pool->slab_bytes || fv - pool->slab_bytes < pool->vram_reserve_bytes) {
        return INK_MK_ERR_OOM;
      }
    }
    CUdeviceptr ptr = 0;
    if (cuMemAlloc(&ptr, pool->slab_bytes) != CUDA_SUCCESS || ptr == 0) {
      return INK_MK_ERR_OOM;
    }
    pool->slab_addrs[si] = (uint64_t)ptr;
    if (cuMemcpyHtoDAsync(pool->d_slabs + (uint64_t)si * sizeof(uint64_t),
                          &pool->slab_addrs[si], sizeof(uint64_t), pool->cu_stream) != CUDA_SUCCESS) {
      (void)cuMemFree(ptr);
      pool->slab_addrs[si] = 0u;
      return INK_MK_ERR_CUDA;
    }
  } else
#endif
  {
    uint8_t* mem = (uint8_t*)calloc(1u, pool->slab_bytes);
    if (!mem) return INK_MK_ERR_OOM;
    pool->h_slabs[si] = mem;
    pool->slab_addrs[si] = (uint64_t)(uintptr_t)mem;
  }

  pool->n_slabs++;
  pool->total_pages = pool->n_slabs * pool->slab_pages;
  for (uint32_t i = pool->slab_pages; i > 0u; i--) {
    uint32_t p = base_p + (i - 1u);
    pool->refcnt[p] = 0;
    pool->page_state[p] = 0u;
    pool->free_stack[pool->free_top++] = (int32_t)p;
  }
  return INK_MK_OK;
}

static inline int ink_mk_page_alloc(InkMinskyPool* pool, int32_t* out_page) {
  if (pool->free_top == 0u) {
    int rc = ink_mk_kv_grow_slab(pool);
    if (rc != INK_MK_OK) return rc;
  }
  int32_t p = pool->free_stack[--pool->free_top];
  pool->page_state[p] = 1u;
  pool->refcnt[p] = 1;
  pool->live_pages++;
  pool->total_page_refs++;
  *out_page = p;
  return INK_MK_OK;
}

static inline void ink_mk_page_incref(InkMinskyPool* pool, int32_t p) {
  if (p < 0 || (uint32_t)p >= pool->total_pages || pool->page_state[p] == 0u) return;
  if (pool->refcnt[p] == 1) pool->cow_shared_pages++;
  pool->refcnt[p]++;
  pool->total_page_refs++;
}

static inline int ink_mk_page_decref(InkMinskyPool* pool, int32_t p) {
  if (p < 0 || (uint32_t)p >= pool->total_pages) return INK_MK_ERR_BOUNDS;
  if (pool->page_state[p] == 0u || pool->refcnt[p] <= 0) return INK_MK_ERR_DOUBLE_FREE;
  if (pool->refcnt[p] == 2 && pool->cow_shared_pages > 0u) pool->cow_shared_pages--;
  pool->refcnt[p]--;
  if (pool->total_page_refs > 0u) pool->total_page_refs--;
  if (pool->refcnt[p] == 0) {
    pool->page_state[p] = 0u;
    if (pool->live_pages > 0u) pool->live_pages--;
    pool->free_stack[pool->free_top++] = p;
  }
  return INK_MK_OK;
}

static inline int ink_mk_sconv_grow_one(InkMinskyPool* pool) {
  if (pool->sconv_allocated >= pool->sconv_cap) return INK_MK_ERR_OOM;
  uint32_t id = pool->sconv_allocated;

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    size_t fv = 0u, tv = 0u;
    if (cuMemGetInfo(&fv, &tv) == CUDA_SUCCESS) {
      if (fv < INK_MK_SCONV_TOTAL_BYTES || fv - INK_MK_SCONV_TOTAL_BYTES < pool->vram_reserve_bytes) {
        return INK_MK_ERR_OOM;
      }
    }
    CUdeviceptr ptr = 0;
    if (cuMemAlloc(&ptr, INK_MK_SCONV_TOTAL_BYTES) != CUDA_SUCCESS || ptr == 0) {
      return INK_MK_ERR_OOM;
    }
    if (cuMemsetD8Async(ptr, 0, INK_MK_SCONV_TOTAL_BYTES, pool->cu_stream) != CUDA_SUCCESS) {
      (void)cuMemFree(ptr);
      return INK_MK_ERR_CUDA;
    }
    pool->d_sconv_bufs[id] = (uint64_t)ptr;
  } else
#endif
  {
    uint8_t* mem = (uint8_t*)calloc(1u, INK_MK_SCONV_TOTAL_BYTES);
    if (!mem) return INK_MK_ERR_OOM;
    pool->h_sconv_bufs[id] = mem;
    pool->d_sconv_bufs[id] = (uint64_t)(uintptr_t)mem;
  }

  pool->sconv_refcnt[id] = 0;
  pool->sconv_state[id] = 0u;
  pool->sconv_free_stack[pool->sconv_free_top++] = (int32_t)id;
  pool->sconv_allocated++;
  return INK_MK_OK;
}

static inline int ink_mk_sconv_alloc(InkMinskyPool* pool, int zero_buf, int32_t* out_id) {
  if (pool->sconv_free_top == 0u) {
    int rc = ink_mk_sconv_grow_one(pool);
    if (rc != INK_MK_OK) return rc;
  }
  int32_t id = pool->sconv_free_stack[--pool->sconv_free_top];
  if (zero_buf) {
#if INK_MINSKY_HAVE_CUDA
    if (pool->gpu_enabled) {
      if (cuMemsetD8Async((CUdeviceptr)pool->d_sconv_bufs[id], 0,
                          INK_MK_SCONV_TOTAL_BYTES, pool->cu_stream) != CUDA_SUCCESS) {
        pool->sconv_free_stack[pool->sconv_free_top++] = id;
        return INK_MK_ERR_CUDA;
      }
    } else
#endif
    {
      memset(pool->h_sconv_bufs[id], 0, INK_MK_SCONV_TOTAL_BYTES);
    }
  }
  pool->sconv_state[id] = 1u;
  pool->sconv_refcnt[id] = 1;
  pool->live_sconv_bufs++;
  pool->total_sconv_refs++;
  *out_id = id;
  return INK_MK_OK;
}

static inline void ink_mk_sconv_incref(InkMinskyPool* pool, int32_t id) {
  if (id < 0 || (uint32_t)id >= pool->sconv_allocated || pool->sconv_state[id] == 0u) return;
  if (pool->sconv_refcnt[id] == 1) pool->cow_shared_sconv_bufs++;
  pool->sconv_refcnt[id]++;
  pool->total_sconv_refs++;
}

static inline int ink_mk_sconv_decref(InkMinskyPool* pool, int32_t id) {
  if (id < 0 || (uint32_t)id >= pool->sconv_allocated) return INK_MK_ERR_BOUNDS;
  if (pool->sconv_state[id] == 0u || pool->sconv_refcnt[id] <= 0) return INK_MK_ERR_DOUBLE_FREE;
  if (pool->sconv_refcnt[id] == 2 && pool->cow_shared_sconv_bufs > 0u) pool->cow_shared_sconv_bufs--;
  pool->sconv_refcnt[id]--;
  if (pool->total_sconv_refs > 0u) pool->total_sconv_refs--;
  if (pool->sconv_refcnt[id] == 0) {
    pool->sconv_state[id] = 0u;
    if (pool->live_sconv_bufs > 0u) pool->live_sconv_bufs--;
    pool->sconv_free_stack[pool->sconv_free_top++] = id;
  }
  return INK_MK_OK;
}

static inline int ink_mk_sync_slot_meta_gpu(InkMinskyPool* pool, int slot) {
#if INK_MINSKY_HAVE_CUDA
  if (!pool->gpu_enabled) return INK_MK_OK;
  const InkMkSlot* s = &pool->slots[slot];
  uint64_t sconv_ptr = (s->sconv_buf_id >= 0) ? pool->d_sconv_bufs[s->sconv_buf_id] : 0u;
  int32_t pos = s->pos;
  int32_t ds_pos = s->dspark_pos;
  void* args[] = { &pool->d_slot_pos, &pool->d_slot_dspark_pos, &pool->d_slot_sconv_ptrs,
                   &slot, &pos, &ds_pos, &sconv_ptr };
  if (cuLaunchKernel(pool->fn_set_slot_meta, 1u, 1u, 1u, 32u, 1u, 1u,
                     0u, pool->cu_stream, args, NULL) != CUDA_SUCCESS) {
    return INK_MK_ERR_CUDA;
  }
#else
  (void)pool;
  (void)slot;
#endif
  return INK_MK_OK;
}

static inline int ink_mk_sync_pt_col48_gpu(InkMinskyPool* pool, int slot, int32_t lp, const InkMkPages48* pages) {
#if INK_MINSKY_HAVE_CUDA
  if (!pool->gpu_enabled) return INK_MK_OK;
  int32_t ls_swa = lp & INK_MK_SWA_RING_MASK;
  int32_t ls_glob = lp;
  int32_t pt_stride = pool->pt_stride;
  uint64_t swa_mask = pool->visit_is_swa_mask;
  InkMkPages48 pval = *pages;
  void* args[] = { &pool->d_page_table, &slot, &pt_stride, &ls_swa, &ls_glob, &swa_mask, &pval };
  if (cuLaunchKernel(pool->fn_pt_set_col48, 1u, 1u, 1u, 64u, 1u, 1u,
                     0u, pool->cu_stream, args, NULL) != CUDA_SUCCESS) {
    return INK_MK_ERR_CUDA;
  }
#else
  (void)pool;
  (void)slot;
  (void)lp;
  (void)pages;
#endif
  return INK_MK_OK;
}

static inline int ink_mk_sync_slot_pt_full_gpu(InkMinskyPool* pool, int slot) {
#if INK_MINSKY_HAVE_CUDA
  if (!pool->gpu_enabled) return INK_MK_OK;
  size_t slot_elems = (size_t)INK_MK_N_VISITS * (size_t)pool->pt_stride;
  size_t slot_bytes = slot_elems * sizeof(int32_t);
  size_t off_bytes  = (size_t)slot * slot_bytes;
  if (cuMemcpyHtoDAsync(pool->d_page_table + (uint64_t)off_bytes,
                        pool->h_page_table + (size_t)slot * slot_elems,
                        slot_bytes, pool->cu_stream) != CUDA_SUCCESS) {
    return INK_MK_ERR_CUDA;
  }
#else
  (void)pool;
  (void)slot;
#endif
  return INK_MK_OK;
}

static inline int ink_mk_sconv_ensure_writable(InkMinskyPool* pool, int slot) {
  InkMkSlot* s = &pool->slots[slot];
  if (s->sconv_buf_id < 0) return INK_MK_ERR_STATE;
  if (pool->sconv_refcnt[s->sconv_buf_id] <= 1) return INK_MK_OK;

  int32_t old_id = s->sconv_buf_id;
  int32_t new_id = -1;
  int rc = ink_mk_sconv_alloc(pool, 0, &new_id);
  if (rc != INK_MK_OK) return rc;

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    if (cuMemcpyDtoDAsync((CUdeviceptr)pool->d_sconv_bufs[new_id],
                          (CUdeviceptr)pool->d_sconv_bufs[old_id],
                          INK_MK_SCONV_TOTAL_BYTES, pool->cu_stream) != CUDA_SUCCESS) {
      (void)ink_mk_sconv_decref(pool, new_id);
      return INK_MK_ERR_CUDA;
    }
  } else
#endif
  {
    memcpy(pool->h_sconv_bufs[new_id], pool->h_sconv_bufs[old_id], INK_MK_SCONV_TOTAL_BYTES);
  }

  (void)ink_mk_sconv_decref(pool, old_id);
  s->sconv_buf_id = new_id;
  pool->total_cow_splits++;
  return ink_mk_sync_slot_meta_gpu(pool, slot);
}

static inline int ink_mk_frame_pin_swa(InkMkFrameInternal* f, int32_t visit, int32_t lp, int32_t phys) {
  for (uint32_t i = 0u; i < f->pinned_swa_len; i++) {
    if (f->pinned_swa[i].visit == visit && f->pinned_swa[i].lp == lp) {
      return 0; /* already pinned for this frame; preserve earliest snapshot & skip duplicate incref */
    }
  }
  if (f->pinned_swa_len == f->pinned_swa_cap) {
    uint32_t ncap = f->pinned_swa_cap ? (f->pinned_swa_cap * 2u) : 64u;
    if (ncap < f->pinned_swa_cap || ncap > (uint32_t)(SIZE_MAX / sizeof(InkMkPinnedSwaEntry))) {
      return INK_MK_ERR_OOM;
    }
    InkMkPinnedSwaEntry* np = (InkMkPinnedSwaEntry*)realloc(
        f->pinned_swa, (size_t)ncap * sizeof(InkMkPinnedSwaEntry));
    if (!np) return INK_MK_ERR_OOM;
    f->pinned_swa = np;
    f->pinned_swa_cap = ncap;
  }
  f->pinned_swa[f->pinned_swa_len].visit = visit;
  f->pinned_swa[f->pinned_swa_len].lp = lp;
  f->pinned_swa[f->pinned_swa_len].phys_page = phys;
  f->pinned_swa_len++;
  return 1;
}

static inline void ink_mk_frame_discard(InkMinskyPool* pool, InkMkFrameInternal* f) {
  if (f->pub.has_saved_tail) {
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      if (f->pub.saved_tail_page[v] >= 0) {
        (void)ink_mk_page_decref(pool, f->pub.saved_tail_page[v]);
        f->pub.saved_tail_page[v] = -1;
      }
    }
  }
  for (uint32_t i = 0u; i < f->pinned_swa_len; i++) {
    if (f->pinned_swa[i].phys_page >= 0) {
      (void)ink_mk_page_decref(pool, f->pinned_swa[i].phys_page);
    }
  }
  free(f->pinned_swa);
  f->pinned_swa = NULL;
  f->pinned_swa_len = 0u;
  f->pinned_swa_cap = 0u;
  if (f->pub.saved_sconv_buf_id >= 0) {
    (void)ink_mk_sconv_decref(pool, f->pub.saved_sconv_buf_id);
    f->pub.saved_sconv_buf_id = -1;
  }
}

static inline int ink_mk_validate_slot(const InkMinskyPool* pool, int slot) {
  if (!pool) return INK_MK_ERR_ARG;
  if (!pool->initialized) return INK_MK_ERR_STATE;
  if (slot < 0 || slot >= pool->max_slots) return INK_MK_ERR_BAD_SLOT;
  if (!pool->slots[slot].in_use) return INK_MK_ERR_BAD_SLOT;
  return INK_MK_OK;
}

// ---- Public Pool Lifecycle --------------------------------------------------
static inline void ink_minsky_pool_free(InkMinskyPool* pool);

static inline int ink_minsky_pool_init(InkMinskyPool* pool, const InkMinskyConfig* cfg_in) {
  if (!pool) return INK_MK_ERR_ARG;
  memset(pool, 0, sizeof(*pool));

  InkMinskyConfig cfg;
  if (cfg_in) {
    cfg = *cfg_in;
  } else {
    ink_minsky_config_defaults(&cfg);
  }

  if (cfg.max_slots <= 0 || cfg.max_slots > INK_MK_MAX_SLOTS) return INK_MK_ERR_ARG;
  if (cfg.max_ctx <= 0 || cfg.max_ctx > (1 << 24)) return INK_MK_ERR_ARG;
  if (cfg.swa_win <= 0 || cfg.swa_win > (INK_MK_SWA_RING_PAGES * INK_MK_PAGE_TOKENS - INK_MK_PAGE_TOKENS)) {
    return INK_MK_ERR_ARG;
  }
  if (cfg.kv_dtype != INK_MK_KV_F16 && cfg.kv_dtype != INK_MK_KV_BF16 && cfg.kv_dtype != INK_MK_KV_F32) {
    return INK_MK_ERR_ARG;
  }
  if (cfg.slab_pages == 0u) cfg.slab_pages = 512u;
  if (!ink_mk_is_pow2_u32(cfg.slab_pages) || cfg.slab_pages < 16u || cfg.slab_pages > 65536u) {
    return INK_MK_ERR_ARG;
  }
  if (cfg.max_pool_pages == 0u) cfg.max_pool_pages = 65536u;
  if (cfg.max_pool_pages < cfg.slab_pages) cfg.max_pool_pages = cfg.slab_pages;

  uint32_t max_slabs = (cfg.max_pool_pages + cfg.slab_pages - 1u) / cfg.slab_pages;
  if (max_slabs > INK_MK_MAX_SLABS) max_slabs = INK_MK_MAX_SLABS;
  uint32_t cap_pages = max_slabs * cfg.slab_pages;

  uint32_t sconv_cap = cfg.max_sconv_bufs ? cfg.max_sconv_bufs : (uint32_t)(cfg.max_slots + INK_MK_MAX_FRAMES);
  if (sconv_cap < 2u) sconv_cap = 2u;
  if (sconv_cap > 1024u) sconv_cap = 1024u;

  pool->kv_dtype         = cfg.kv_dtype;
  pool->kv_elem_bytes    = (cfg.kv_dtype == INK_MK_KV_F32) ? 4u : 2u;
  pool->page_plane_bytes = (size_t)INK_MK_PAGE_TOKENS * (size_t)INK_MK_KV_DIM * (size_t)pool->kv_elem_bytes;
  pool->page_bytes       = pool->page_plane_bytes * 2u;

  pool->max_slots        = cfg.max_slots;
  pool->max_ctx          = cfg.max_ctx;
  pool->swa_win          = cfg.swa_win;
  pool->max_glob_pages   = (cfg.max_ctx + INK_MK_PAGE_TOKENS - 1) >> INK_MK_PAGE_SHIFT;
  pool->pt_stride        = (pool->max_glob_pages > INK_MK_SWA_RING_PAGES)
                               ? pool->max_glob_pages
                               : INK_MK_SWA_RING_PAGES;

  if (cfg.use_custom_swa_map) {
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      pool->visit_is_swa[v] = cfg.visit_is_swa[v] ? 1u : 0u;
    }
  } else {
    ink_minsky_default_visit_is_swa(pool->visit_is_swa);
  }
  pool->visit_is_swa_mask = 0u;
  pool->n_swa_visits = 0;
  pool->n_global_visits = 0;
  for (int v = 0; v < INK_MK_N_VISITS; v++) {
    if (pool->visit_is_swa[v]) {
      pool->visit_is_swa_mask |= (1ull << (unsigned)v);
      pool->n_swa_visits++;
    } else {
      pool->n_global_visits++;
    }
  }

  pool->slab_pages         = cfg.slab_pages;
  pool->slab_shift         = ink_mk_ctz_u32(cfg.slab_pages);
  pool->slab_mask          = cfg.slab_pages - 1u;
  pool->slab_bytes         = (size_t)cfg.slab_pages * pool->page_bytes;
  pool->max_slabs          = max_slabs;
  pool->cap_pages          = cap_pages;
  pool->vram_reserve_bytes = cfg.vram_reserve_bytes;
  pool->sconv_cap          = sconv_cap;
  pool->next_frame_id      = 1u;

  if (cfg.use_cuda) {
#if INK_MINSKY_HAVE_CUDA
    pool->gpu_enabled = 1;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&pool->cu_dev, 0) != CUDA_SUCCESS) {
      ink_minsky_pool_free(pool);
      return INK_MK_ERR_CUDA;
    }
    if (cfg.cu_ctx) {
      pool->cu_ctx = cfg.cu_ctx;
      pool->owns_cu_ctx = 0;
      if (cuCtxSetCurrent(pool->cu_ctx) != CUDA_SUCCESS) {
        ink_minsky_pool_free(pool);
        return INK_MK_ERR_CUDA;
      }
    } else {
      if (cuDevicePrimaryCtxRetain(&pool->cu_ctx, pool->cu_dev) != CUDA_SUCCESS ||
          cuCtxSetCurrent(pool->cu_ctx) != CUDA_SUCCESS) {
        ink_minsky_pool_free(pool);
        return INK_MK_ERR_CUDA;
      }
      pool->owns_cu_ctx = 1;
    }
    if (cfg.cu_stream) {
      pool->cu_stream = cfg.cu_stream;
      pool->owns_cu_stream = 0;
    } else {
      if (cuStreamCreate(&pool->cu_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        ink_minsky_pool_free(pool);
        return INK_MK_ERR_CUDA;
      }
      pool->owns_cu_stream = 1;
    }
    int crc = ink_mk_cuda_compile_module(pool);
    if (crc != INK_MK_OK) {
      ink_minsky_pool_free(pool);
      return crc;
    }
#else
    return INK_MK_ERR_CUDA;
#endif
  }

  /* Overflow-checked host metadata allocations */
  size_t pt_elems = (size_t)pool->max_slots * (size_t)INK_MK_N_VISITS;
  if (pt_elems > SIZE_MAX / (size_t)pool->pt_stride) {
    ink_minsky_pool_free(pool);
    return INK_MK_ERR_OVERFLOW;
  }
  pt_elems *= (size_t)pool->pt_stride;
  if (pt_elems > SIZE_MAX / sizeof(int32_t)) {
    ink_minsky_pool_free(pool);
    return INK_MK_ERR_OVERFLOW;
  }
  pool->page_table_bytes = pt_elems * sizeof(int32_t);

  pool->refcnt           = (int32_t*)calloc((size_t)cap_pages, sizeof(int32_t));
  pool->page_state       = (uint8_t*)calloc((size_t)cap_pages, sizeof(uint8_t));
  pool->free_stack       = (int32_t*)calloc((size_t)cap_pages, sizeof(int32_t));
  pool->h_sconv_bufs     = (uint8_t**)calloc((size_t)sconv_cap, sizeof(uint8_t*));
  pool->d_sconv_bufs     = (uint64_t*)calloc((size_t)sconv_cap, sizeof(uint64_t));
  pool->sconv_refcnt     = (int32_t*)calloc((size_t)sconv_cap, sizeof(int32_t));
  pool->sconv_state      = (uint8_t*)calloc((size_t)sconv_cap, sizeof(uint8_t));
  pool->sconv_free_stack = (int32_t*)calloc((size_t)sconv_cap, sizeof(int32_t));
  pool->slots            = (InkMkSlot*)calloc((size_t)pool->max_slots, sizeof(InkMkSlot));
  pool->h_page_table     = (int32_t*)malloc(pool->page_table_bytes);

  if (!pool->refcnt || !pool->page_state || !pool->free_stack ||
      !pool->h_sconv_bufs || !pool->d_sconv_bufs || !pool->sconv_refcnt ||
      !pool->sconv_state || !pool->sconv_free_stack || !pool->slots || !pool->h_page_table) {
    ink_minsky_pool_free(pool);
    return INK_MK_ERR_OOM;
  }
  for (size_t i = 0u; i < pt_elems; i++) pool->h_page_table[i] = -1;
  for (int i = 0; i < pool->max_slots; i++) {
    pool->slots[i].parent_slot = -1;
    pool->slots[i].sconv_buf_id = -1;
  }

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    size_t slabs_b = (size_t)INK_MK_MAX_SLABS * sizeof(uint64_t);
    size_t pos_b   = (size_t)pool->max_slots * sizeof(int32_t);
    size_t ptr_b   = (size_t)pool->max_slots * sizeof(uint64_t);
    if (cuMemAlloc(&pool->d_slabs, slabs_b) != CUDA_SUCCESS ||
        cuMemAlloc(&pool->d_page_table, pool->page_table_bytes) != CUDA_SUCCESS ||
        cuMemAlloc(&pool->d_slot_pos, pos_b) != CUDA_SUCCESS ||
        cuMemAlloc(&pool->d_slot_dspark_pos, pos_b) != CUDA_SUCCESS ||
        cuMemAlloc(&pool->d_slot_sconv_ptrs, ptr_b) != CUDA_SUCCESS) {
      ink_minsky_pool_free(pool);
      return INK_MK_ERR_OOM;
    }
    if (cuMemsetD8Async(pool->d_slabs, 0, slabs_b, pool->cu_stream) != CUDA_SUCCESS ||
        cuMemsetD32Async(pool->d_page_table, 0xffffffffu, pt_elems, pool->cu_stream) != CUDA_SUCCESS ||
        cuMemsetD8Async(pool->d_slot_pos, 0, pos_b, pool->cu_stream) != CUDA_SUCCESS ||
        cuMemsetD8Async(pool->d_slot_dspark_pos, 0, pos_b, pool->cu_stream) != CUDA_SUCCESS ||
        cuMemsetD8Async(pool->d_slot_sconv_ptrs, 0, ptr_b, pool->cu_stream) != CUDA_SUCCESS) {
      ink_minsky_pool_free(pool);
      return INK_MK_ERR_CUDA;
    }
  }
#endif

  /* Pre-allocate initial KV slabs and ShortConv4 buffers */
  uint32_t init_slabs = cfg.initial_pages
                            ? ((cfg.initial_pages + pool->slab_pages - 1u) / pool->slab_pages)
                            : 1u;
  if (init_slabs > pool->max_slabs) init_slabs = pool->max_slabs;
  for (uint32_t s = 0u; s < init_slabs; s++) {
    int rc = ink_mk_kv_grow_slab(pool);
    if (rc != INK_MK_OK) {
      ink_minsky_pool_free(pool);
      return rc;
    }
  }

  uint32_t init_sc = cfg.initial_sconv_bufs ? cfg.initial_sconv_bufs : 2u;
  if (init_sc > pool->sconv_cap) init_sc = pool->sconv_cap;
  for (uint32_t i = 0u; i < init_sc; i++) {
    int rc = ink_mk_sconv_grow_one(pool);
    if (rc != INK_MK_OK) {
      ink_minsky_pool_free(pool);
      return rc;
    }
  }

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    if (cuStreamSynchronize(pool->cu_stream) != CUDA_SUCCESS) {
      ink_minsky_pool_free(pool);
      return INK_MK_ERR_CUDA;
    }
  }
#endif

  pool->initialized = 1;
  return INK_MK_OK;
}

static inline void ink_minsky_pool_free(InkMinskyPool* pool) {
  if (!pool) return;

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled && pool->cu_stream) {
    (void)cuStreamSynchronize(pool->cu_stream);
  }
#endif

  if (pool->slots) {
    for (int i = 0; i < pool->max_slots; i++) {
      for (int f = 0; f < pool->slots[i].sp; f++) {
        free(pool->slots[i].frames[f].pinned_swa);
        pool->slots[i].frames[f].pinned_swa = NULL;
      }
    }
    free(pool->slots);
    pool->slots = NULL;
  }

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    for (uint32_t i = 0u; i < pool->n_slabs; i++) {
      if (pool->slab_addrs[i]) {
        (void)cuMemFree((CUdeviceptr)pool->slab_addrs[i]);
        pool->slab_addrs[i] = 0u;
      }
    }
    if (pool->d_sconv_bufs) {
      for (uint32_t i = 0u; i < pool->sconv_allocated; i++) {
        if (pool->d_sconv_bufs[i]) {
          (void)cuMemFree((CUdeviceptr)pool->d_sconv_bufs[i]);
          pool->d_sconv_bufs[i] = 0u;
        }
      }
    }
    if (pool->d_slabs)           { (void)cuMemFree(pool->d_slabs); pool->d_slabs = 0; }
    if (pool->d_page_table)      { (void)cuMemFree(pool->d_page_table); pool->d_page_table = 0; }
    if (pool->d_slot_pos)        { (void)cuMemFree(pool->d_slot_pos); pool->d_slot_pos = 0; }
    if (pool->d_slot_dspark_pos) { (void)cuMemFree(pool->d_slot_dspark_pos); pool->d_slot_dspark_pos = 0; }
    if (pool->d_slot_sconv_ptrs) { (void)cuMemFree(pool->d_slot_sconv_ptrs); pool->d_slot_sconv_ptrs = 0; }
    if (pool->cu_mod)            { (void)cuModuleUnload(pool->cu_mod); pool->cu_mod = NULL; }
    if (pool->owns_cu_stream && pool->cu_stream) {
      (void)cuStreamDestroy(pool->cu_stream);
      pool->cu_stream = NULL;
    }
    if (pool->owns_cu_ctx && pool->cu_ctx) {
      CUcontext cur_ctx = NULL;
      if (cuCtxGetCurrent(&cur_ctx) == CUDA_SUCCESS && cur_ctx == pool->cu_ctx) {
        (void)cuCtxSetCurrent(NULL);
      }
      (void)cuDevicePrimaryCtxRelease(pool->cu_dev);
      pool->cu_ctx = NULL;
    }
  } else
#endif
  {
    for (uint32_t i = 0u; i < pool->n_slabs; i++) {
      free(pool->h_slabs[i]);
      pool->h_slabs[i] = NULL;
    }
    if (pool->h_sconv_bufs) {
      for (uint32_t i = 0u; i < pool->sconv_allocated; i++) {
        free(pool->h_sconv_bufs[i]);
        pool->h_sconv_bufs[i] = NULL;
      }
    }
  }

  free(pool->refcnt);
  free(pool->page_state);
  free(pool->free_stack);
  free(pool->h_sconv_bufs);
  free(pool->d_sconv_bufs);
  free(pool->sconv_refcnt);
  free(pool->sconv_state);
  free(pool->sconv_free_stack);
  free(pool->h_page_table);
  memset(pool, 0, sizeof(*pool));
}

// ---- Multi-Session Warm Register Bank API -----------------------------------
static inline int ink_mk_find_free_slot(const InkMinskyPool* pool) {
  for (int i = 0; i < pool->max_slots; i++) {
    if (!pool->slots[i].in_use) return i;
  }
  return -1;
}

static inline void ink_mk_release_slot_pages(InkMinskyPool* pool, int slot) {
  InkMkSlot* s = &pool->slots[slot];
  while (s->sp > 0) {
    s->sp--;
    ink_mk_frame_discard(pool, &s->frames[s->sp]);
  }
  for (int v = 0; v < INK_MK_N_VISITS; v++) {
    if (pool->visit_is_swa[v]) {
      for (int32_t ls = 0; ls < INK_MK_SWA_RING_PAGES; ls++) {
        size_t idx = ink_mk_pt_index(pool, slot, v, ls);
        int32_t p = pool->h_page_table[idx];
        if (p >= 0) {
          (void)ink_mk_page_decref(pool, p);
          pool->h_page_table[idx] = -1;
        }
      }
    } else {
      for (int32_t lp = 0; lp < s->glob_n_pages; lp++) {
        size_t idx = ink_mk_pt_index(pool, slot, v, lp);
        int32_t p = pool->h_page_table[idx];
        if (p >= 0) {
          (void)ink_mk_page_decref(pool, p);
          pool->h_page_table[idx] = -1;
        }
      }
    }
  }
  s->pos = 0;
  s->swa_lo_lp = 0;
  s->swa_hi_lp = 0;
  s->glob_n_pages = 0;
  s->dspark_pos = 0;
  s->dspark_markov_step = 0;
}

static inline int ink_minsky_alloc_slot(InkMinskyPool* pool, int* out_slot) {
  if (!pool || !out_slot) return INK_MK_ERR_ARG;
  if (!pool->initialized) return INK_MK_ERR_STATE;

  int slot = ink_mk_find_free_slot(pool);
  if (slot < 0) return INK_MK_ERR_SLOT_FULL;

  int32_t sc_id = -1;
  int rc = ink_mk_sconv_alloc(pool, 1, &sc_id);
  if (rc != INK_MK_OK) return rc;

  InkMkSlot* s = &pool->slots[slot];
  memset(s, 0, sizeof(*s));
  s->in_use = 1;
  s->parent_slot = -1;
  s->generation = ++pool->gen_counter;
  s->sconv_buf_id = sc_id;
  pool->active_slots++;

  /* Ensure device page table for this slot is clean (-1) and metadata synced */
  rc = ink_mk_sync_slot_meta_gpu(pool, slot);
  if (rc != INK_MK_OK) {
    (void)ink_mk_sconv_decref(pool, sc_id);
    s->sconv_buf_id = -1;
    s->in_use = 0;
    pool->active_slots--;
    return rc;
  }
  *out_slot = slot;
  return INK_MK_OK;
}

/* CoW Prefix Sharing: 0 B KV copied, 0 B ShortConv4 copied! */
static inline int ink_minsky_fork_slot(InkMinskyPool* pool, int src_slot, int* out_dst_slot) {
  if (!pool || !out_dst_slot) return INK_MK_ERR_ARG;
  int vrc = ink_mk_validate_slot(pool, src_slot);
  if (vrc != INK_MK_OK) return vrc;

  uint64_t t0 = ink_mk_now_ns();
  int dst_slot = ink_mk_find_free_slot(pool);
  if (dst_slot < 0) return INK_MK_ERR_SLOT_FULL;

  const InkMkSlot* src = &pool->slots[src_slot];
  InkMkSlot* dst = &pool->slots[dst_slot];
  memset(dst, 0, sizeof(*dst));
  dst->in_use             = 1;
  dst->parent_slot        = src_slot;
  dst->generation         = ++pool->gen_counter;
  dst->pos                = src->pos;
  dst->swa_lo_lp          = src->swa_lo_lp;
  dst->swa_hi_lp          = src->swa_hi_lp;
  dst->glob_n_pages       = src->glob_n_pages;
  dst->dspark_pos         = src->dspark_pos;
  dst->dspark_markov_step = src->dspark_markov_step;
  dst->sconv_buf_id       = src->sconv_buf_id;
  ink_mk_sconv_incref(pool, dst->sconv_buf_id);

  /* Copy page table & increment refcounts across all 48 visits (0 B KV payload copied!) */
  size_t slot_elems = (size_t)INK_MK_N_VISITS * (size_t)pool->pt_stride;
  const int32_t* src_pt = pool->h_page_table + (size_t)src_slot * slot_elems;
  int32_t*       dst_pt = pool->h_page_table + (size_t)dst_slot * slot_elems;
  memcpy(dst_pt, src_pt, slot_elems * sizeof(int32_t));

  for (int v = 0; v < INK_MK_N_VISITS; v++) {
    const int32_t* vpt = dst_pt + (size_t)v * (size_t)pool->pt_stride;
    if (pool->visit_is_swa[v]) {
      for (int32_t lp = src->swa_lo_lp; lp < src->swa_hi_lp; lp++) {
        int32_t p = vpt[lp & INK_MK_SWA_RING_MASK];
        if (p >= 0) ink_mk_page_incref(pool, p);
      }
    } else {
      for (int32_t lp = 0; lp < src->glob_n_pages; lp++) {
        int32_t p = vpt[lp];
        if (p >= 0) ink_mk_page_incref(pool, p);
      }
    }
  }

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    size_t slot_bytes = slot_elems * sizeof(int32_t);
    CUdeviceptr src_d = pool->d_page_table + (uint64_t)((size_t)src_slot * slot_bytes);
    CUdeviceptr dst_d = pool->d_page_table + (uint64_t)((size_t)dst_slot * slot_bytes);
    if (cuMemcpyDtoDAsync(dst_d, src_d, slot_bytes, pool->cu_stream) != CUDA_SUCCESS) {
      ink_mk_release_slot_pages(pool, dst_slot);
      (void)ink_mk_sconv_decref(pool, dst->sconv_buf_id);
      dst->sconv_buf_id = -1;
      dst->in_use = 0;
      return INK_MK_ERR_CUDA;
    }
  }
#endif

  int mrc = ink_mk_sync_slot_meta_gpu(pool, dst_slot);
  if (mrc != INK_MK_OK) {
    ink_mk_release_slot_pages(pool, dst_slot);
    (void)ink_mk_sconv_decref(pool, dst->sconv_buf_id);
    dst->sconv_buf_id = -1;
    dst->in_use = 0;
    return mrc;
  }

  pool->active_slots++;
  pool->total_forks++;
  uint64_t t1 = ink_mk_now_ns();
  if (t1 >= t0) pool->sum_fork_us += (double)(t1 - t0) * 1e-3;
  *out_dst_slot = dst_slot;
  return INK_MK_OK;
}

static inline int ink_minsky_destroy_slot(InkMinskyPool* pool, int slot) {
  if (!pool) return INK_MK_ERR_ARG;
  if (!pool->initialized) return INK_MK_ERR_STATE;
  if (slot < 0 || slot >= pool->max_slots) return INK_MK_ERR_BAD_SLOT;
  InkMkSlot* s = &pool->slots[slot];
  if (!s->in_use) return INK_MK_ERR_DOUBLE_FREE;

  ink_mk_release_slot_pages(pool, slot);
  if (s->sconv_buf_id >= 0) {
    (void)ink_mk_sconv_decref(pool, s->sconv_buf_id);
    s->sconv_buf_id = -1;
  }
  s->in_use = 0;
  s->parent_slot = -1;
  if (pool->active_slots > 0u) pool->active_slots--;

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    size_t slot_elems = (size_t)INK_MK_N_VISITS * (size_t)pool->pt_stride;
    size_t off_bytes  = (size_t)slot * slot_elems * sizeof(int32_t);
    if (cuMemsetD32Async(pool->d_page_table + (uint64_t)off_bytes, 0xffffffffu,
                         slot_elems, pool->cu_stream) != CUDA_SUCCESS) {
      return INK_MK_ERR_CUDA;
    }
    int mrc = ink_mk_sync_slot_meta_gpu(pool, slot);
    if (mrc != INK_MK_OK) return mrc;
  }
#endif
  return INK_MK_OK;
}

static inline int ink_minsky_reset_slot(InkMinskyPool* pool, int slot) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;

  InkMkSlot* s = &pool->slots[slot];
  /* Allocate/prepare fresh ShortConv4 buffer BEFORE releasing slot pages so OOM never desyncs host/GPU PT! */
  int32_t old_sc = s->sconv_buf_id;
  int32_t new_sc = -1;
  int reuse_in_place = 0;
  if (old_sc >= 0) {
    if (pool->sconv_refcnt[old_sc] <= 1) {
      reuse_in_place = 1;
    } else {
      int rc = ink_mk_sconv_alloc(pool, 1, &new_sc);
      if (rc != INK_MK_OK) return rc;
    }
  }
  ink_mk_release_slot_pages(pool, slot);
  if (reuse_in_place) {
#if INK_MINSKY_HAVE_CUDA
    if (pool->gpu_enabled) {
      if (cuMemsetD8Async((CUdeviceptr)pool->d_sconv_bufs[old_sc], 0,
                          INK_MK_SCONV_TOTAL_BYTES, pool->cu_stream) != CUDA_SUCCESS) {
        return INK_MK_ERR_CUDA;
      }
    } else
#endif
    {
      memset(pool->h_sconv_bufs[old_sc], 0, INK_MK_SCONV_TOTAL_BYTES);
    }
  } else if (new_sc >= 0) {
    (void)ink_mk_sconv_decref(pool, old_sc);
    s->sconv_buf_id = new_sc;
  }
  s->generation = ++pool->gen_counter;
#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    size_t slot_elems = (size_t)INK_MK_N_VISITS * (size_t)pool->pt_stride;
    size_t off_bytes  = (size_t)slot * slot_elems * sizeof(int32_t);
    if (cuMemsetD32Async(pool->d_page_table + (uint64_t)off_bytes, 0xffffffffu,
                         slot_elems, pool->cu_stream) != CUDA_SUCCESS) {
      return INK_MK_ERR_CUDA;
    }
  }
#endif
  return ink_mk_sync_slot_meta_gpu(pool, slot);
}

static inline int ink_minsky_get_slot_info(const InkMinskyPool* pool, int slot, InkMinskySlotInfo* out) {
  if (!out) return INK_MK_ERR_ARG;
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;
  const InkMkSlot* s = &pool->slots[slot];
  memset(out, 0, sizeof(*out));
  out->in_use             = s->in_use;
  out->slot_id            = slot;
  out->parent_slot        = s->parent_slot;
  out->generation         = s->generation;
  out->pos                = s->pos;
  out->swa_lo_lp          = s->swa_lo_lp;
  out->swa_hi_lp          = s->swa_hi_lp;
  out->glob_n_pages       = s->glob_n_pages;
  out->dspark_pos         = s->dspark_pos;
  out->dspark_markov_step = s->dspark_markov_step;
  out->sconv_buf_id       = s->sconv_buf_id;
  out->frame_depth        = s->sp;
  return INK_MK_OK;
}

static inline int ink_minsky_get_slot_page(const InkMinskyPool* pool, int slot, int visit,
                                           int32_t logical_page, int32_t* out_phys_page) {
  if (!out_phys_page) return INK_MK_ERR_ARG;
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;
  if (visit < 0 || visit >= INK_MK_N_VISITS || logical_page < 0) return INK_MK_ERR_BOUNDS;
  const InkMkSlot* s = &pool->slots[slot];
  if (pool->visit_is_swa[visit]) {
    if (logical_page < s->swa_lo_lp || logical_page >= s->swa_hi_lp) {
      *out_phys_page = -1;
      return INK_MK_OK;
    }
  } else {
    if (logical_page >= s->glob_n_pages) {
      *out_phys_page = -1;
      return INK_MK_OK;
    }
  }
  *out_phys_page = ink_mk_pt_get(pool, slot, visit, logical_page);
  return INK_MK_OK;
}

static inline int ink_minsky_get_slot_sconv_ptr(const InkMinskyPool* pool, int slot, uint64_t* out_ptr) {
  if (!out_ptr) return INK_MK_ERR_ARG;
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;
  int32_t id = pool->slots[slot].sconv_buf_id;
  if (id < 0 || (uint32_t)id >= pool->sconv_allocated) return INK_MK_ERR_STATE;
  *out_ptr = pool->d_sconv_bufs[id];
  return INK_MK_OK;
}

static inline void* ink_minsky_get_slot_sconv_host(const InkMinskyPool* pool, int slot) {
  if (ink_mk_validate_slot(pool, slot) != INK_MK_OK || pool->gpu_enabled) return NULL;
  int32_t id = pool->slots[slot].sconv_buf_id;
  if (id < 0 || (uint32_t)id >= pool->sconv_allocated) return NULL;
  return (void*)pool->h_sconv_bufs[id];
}

static inline int ink_minsky_set_dspark_cursor(InkMinskyPool* pool, int slot,
                                               int32_t dspark_pos, int32_t markov_step) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;
  if (dspark_pos < 0 || dspark_pos > pool->max_ctx || markov_step < 0) return INK_MK_ERR_BOUNDS;
  pool->slots[slot].dspark_pos = dspark_pos;
  pool->slots[slot].dspark_markov_step = markov_step;
  return ink_mk_sync_slot_meta_gpu(pool, slot);
}

// ---- Paged-SWA-CoW Write Preparation, SWA Eviction & KV Read/Write ----------
static inline int ink_minsky_prepare_write(InkMinskyPool* pool, int slot,
                                           int32_t pos0, int32_t n_tokens) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;
  if (pos0 < 0 || n_tokens <= 0) return INK_MK_ERR_ARG;
  if (pos0 > pool->max_ctx - n_tokens) return INK_MK_ERR_OVERFLOW;

  /* Prevent uninitialized holes and SWA ring wrap collision with still-live SWA window pages */
  InkMkSlot* s = &pool->slots[slot];
  if (pos0 > s->pos) return INK_MK_ERR_BOUNDS;
  int32_t lp0 = pos0 >> INK_MK_PAGE_SHIFT;
  int32_t lp1 = (pos0 + n_tokens - 1) >> INK_MK_PAGE_SHIFT;
  if (lp1 - s->swa_lo_lp >= INK_MK_SWA_RING_PAGES) {
    return INK_MK_ERR_OVERFLOW;
  }

  /* Ensure ShortConv4 buffer is CoW-exclusive before mutation */
  int sc_rc = ink_mk_sconv_ensure_writable(pool, slot);
  if (sc_rc != INK_MK_OK) return sc_rc;

  for (int32_t lp = lp0; lp <= lp1; lp++) {
    InkMkCowBatch48 batch;
    int any_change = 0;
    int any_copy = 0;
    int32_t valid_tail_toks = (lp == (s->pos >> INK_MK_PAGE_SHIFT)) ? (s->pos & INK_MK_PAGE_MASK) : 0;
    if (lp < (s->pos >> INK_MK_PAGE_SHIFT)) valid_tail_toks = INK_MK_PAGE_TOKENS;
    uint32_t copy_plane_bytes = (uint32_t)valid_tail_toks * (uint32_t)INK_MK_KV_DIM * pool->kv_elem_bytes;

    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      batch.src[v] = -1;
      batch.dst[v] = -1;
      batch.lp_slot[v] = ink_mk_lp_slot(pool, v, lp);
      int32_t cur = ink_mk_pt_get(pool, slot, v, lp);
      if (cur < 0) {
        int32_t np = -1;
        int arc = ink_mk_page_alloc(pool, &np);
        if (arc != INK_MK_OK) {
          /* Roll back allocations made in this lp batch on OOM */
          for (int rv = 0; rv < v; rv++) {
            if (batch.dst[rv] >= 0) {
              if (batch.src[rv] >= 0) {
                ink_mk_page_incref(pool, batch.src[rv]);
                ink_mk_pt_set_host(pool, slot, rv, lp, batch.src[rv]);
              } else {
                ink_mk_pt_set_host(pool, slot, rv, lp, -1);
              }
              (void)ink_mk_page_decref(pool, batch.dst[rv]);
            }
          }
          return arc;
        }
        ink_mk_pt_set_host(pool, slot, v, lp, np);
        batch.src[v] = -1;
        batch.dst[v] = np;
        any_change = 1;
      } else if (pool->refcnt[cur] > 1) {
        /* TRUE Copy-on-Write split: never mutate a shared parent/frame page! */
        int32_t np = -1;
        int arc = ink_mk_page_alloc(pool, &np);
        if (arc != INK_MK_OK) {
          for (int rv = 0; rv < v; rv++) {
            if (batch.dst[rv] >= 0) {
              if (batch.src[rv] >= 0) {
                ink_mk_page_incref(pool, batch.src[rv]);
                ink_mk_pt_set_host(pool, slot, rv, lp, batch.src[rv]);
              } else {
                ink_mk_pt_set_host(pool, slot, rv, lp, -1);
              }
              (void)ink_mk_page_decref(pool, batch.dst[rv]);
            }
          }
          return arc;
        }
        if (!pool->gpu_enabled && copy_plane_bytes > 0u) {
          const uint8_t* sp = ink_mk_cpu_page_ptr(pool, cur);
          uint8_t* dp = ink_mk_cpu_page_ptr(pool, np);
          memcpy(dp, sp, (size_t)copy_plane_bytes);
          memcpy(dp + pool->page_plane_bytes, sp + pool->page_plane_bytes, (size_t)copy_plane_bytes);
        }
        (void)ink_mk_page_decref(pool, cur);
        ink_mk_pt_set_host(pool, slot, v, lp, np);
        batch.src[v] = cur;
        batch.dst[v] = np;
        any_change = 1;
        any_copy = 1;
        pool->total_cow_splits++;
      }
    }

    if (any_change) {
      if (lp + 1 > s->swa_hi_lp) s->swa_hi_lp = lp + 1;
      if (lp + 1 > s->glob_n_pages) s->glob_n_pages = lp + 1;

#if INK_MINSKY_HAVE_CUDA
      if (pool->gpu_enabled) {
        if (any_copy) {
          uint32_t sl_shift = pool->slab_shift;
          uint32_t sl_mask  = pool->slab_mask;
          uint64_t pg_bytes = (uint64_t)pool->page_bytes;
          int32_t pt_stride = pool->pt_stride;
          void* args[] = { &pool->d_slabs, &sl_shift, &sl_mask, &pg_bytes, &copy_plane_bytes,
                           &pool->d_page_table, &slot, &pt_stride, &batch };
          if (cuLaunchKernel(pool->fn_cow_split48, INK_MK_N_VISITS, 1u, 1u, 256u, 1u, 1u,
                             0u, pool->cu_stream, args, NULL) != CUDA_SUCCESS) {
            return INK_MK_ERR_CUDA;
          }
        } else {
          InkMkPages48 pcol;
          for (int v = 0; v < INK_MK_N_VISITS; v++) {
            pcol.p[v] = (batch.dst[v] >= 0) ? batch.dst[v] : INT32_MIN;
          }
          int prc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &pcol);
          if (prc != INK_MK_OK) return prc;
        }
      }
#else
      (void)any_copy;
#endif
    }
  }
  return INK_MK_OK;
}

/* Advance pos & recycle expired SWA pages (preserving any pages needed by pushed frames!) */
static inline int ink_minsky_advance_pos(InkMinskyPool* pool, int slot, int32_t new_pos) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;
  if (new_pos < 0 || new_pos > pool->max_ctx) return INK_MK_ERR_OVERFLOW;

  InkMkSlot* s = &pool->slots[slot];
  if (new_pos < s->pos) return INK_MK_ERR_BOUNDS;
  s->pos = new_pos;

  int32_t hi_lp = (new_pos + INK_MK_PAGE_TOKENS - 1) >> INK_MK_PAGE_SHIFT;
  if (hi_lp > s->swa_hi_lp) s->swa_hi_lp = hi_lp;
  if (hi_lp > s->glob_n_pages) s->glob_n_pages = hi_lp;

  /* Automatic SWA ring eviction once SWA visits exceed swa_win (1024 tokens) */
  int32_t new_lo_lp = (new_pos > pool->swa_win)
                          ? ((new_pos - pool->swa_win) >> INK_MK_PAGE_SHIFT)
                          : 0;
  if (new_lo_lp > s->swa_lo_lp && pool->n_swa_visits > 0) {
    for (int32_t lp = s->swa_lo_lp; lp < new_lo_lp; lp++) {
      InkMkPages48 clear_col;
      int any_evicted = 0;
      for (int v = 0; v < INK_MK_N_VISITS; v++) {
        clear_col.p[v] = INT32_MIN;
        if (!pool->visit_is_swa[v]) continue;
        int32_t p = ink_mk_pt_get(pool, slot, v, lp);
        if (p < 0) continue;

        /* Protect any active LIFO frame whose saved SWA window still needs `lp`! */
        for (int fi = 0; fi < s->sp; fi++) {
          InkMkFrameInternal* f = &s->frames[fi];
          if (lp >= f->pub.saved_swa_lo_lp && lp < f->pub.saved_swa_hi_lp) {
            if (f->pub.has_saved_tail && lp == f->pub.saved_tail_lp) {
              continue; /* frame already holds its own ref in saved_tail_page[v] */
            }
            int prc = ink_mk_frame_pin_swa(f, v, lp, p);
            if (prc < 0) return prc;
            if (prc > 0) ink_mk_page_incref(pool, p);
          }
        }
        (void)ink_mk_page_decref(pool, p);
        ink_mk_pt_set_host(pool, slot, v, lp, -1);
        clear_col.p[v] = -1;
        pool->total_swa_evictions++;
        any_evicted = 1;
      }
      if (any_evicted) {
        int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clear_col);
        if (grc != INK_MK_OK) return grc;
      }
    }
    s->swa_lo_lp = new_lo_lp;
  }

  return ink_mk_sync_slot_meta_gpu(pool, slot);
}

/* Convenience paged KV write across all 48 visits: [48, n_tokens, 1024] K & V */
static inline int ink_minsky_write_kv(InkMinskyPool* pool, int slot,
                                      int32_t pos0, int32_t n_tokens,
                                      const void* src_k, const void* src_v,
                                      int src_is_device) {
  if (!src_k || !src_v) return INK_MK_ERR_ARG;
  int prc = ink_minsky_prepare_write(pool, slot, pos0, n_tokens);
  if (prc != INK_MK_OK) return prc;

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    CUdeviceptr dk = 0, dv = 0;
    int temp_alloc = 0;
    size_t tot_bytes = (size_t)INK_MK_N_VISITS * (size_t)n_tokens * (size_t)INK_MK_KV_DIM * (size_t)pool->kv_elem_bytes;
    if (src_is_device) {
      dk = (CUdeviceptr)(uintptr_t)src_k;
      dv = (CUdeviceptr)(uintptr_t)src_v;
    } else {
      if (cuMemAlloc(&dk, tot_bytes) != CUDA_SUCCESS || cuMemAlloc(&dv, tot_bytes) != CUDA_SUCCESS) {
        if (dk) (void)cuMemFree(dk);
        if (dv) (void)cuMemFree(dv);
        return INK_MK_ERR_OOM;
      }
      if (cuMemcpyHtoDAsync(dk, src_k, tot_bytes, pool->cu_stream) != CUDA_SUCCESS ||
          cuMemcpyHtoDAsync(dv, src_v, tot_bytes, pool->cu_stream) != CUDA_SUCCESS) {
        (void)cuMemFree(dk);
        (void)cuMemFree(dv);
        return INK_MK_ERR_CUDA;
      }
      temp_alloc = 1;
    }
    uint32_t sl_shift = pool->slab_shift;
    uint32_t sl_mask  = pool->slab_mask;
    uint64_t pg_bytes = (uint64_t)pool->page_bytes;
    uint32_t eb       = pool->kv_elem_bytes;
    int32_t pt_stride = pool->pt_stride;
    uint64_t swa_mask = pool->visit_is_swa_mask;
    void* args[] = { &pool->d_slabs, &sl_shift, &sl_mask, &pg_bytes, &eb,
                     &pool->d_page_table, &slot, &pt_stride, &swa_mask,
                     &dk, &dv, &pos0, &n_tokens };
    CUresult kr = cuLaunchKernel(pool->fn_write_kv_paged,
                                 INK_MK_N_VISITS, (unsigned)n_tokens, 1u,
                                 256u, 1u, 1u, 0u, pool->cu_stream, args, NULL);
    if (temp_alloc) {
      (void)cuStreamSynchronize(pool->cu_stream);
      (void)cuMemFree(dk);
      (void)cuMemFree(dv);
    }
    if (kr != CUDA_SUCCESS) return INK_MK_ERR_CUDA;
  } else
#endif
  {
    if (src_is_device) return INK_MK_ERR_ARG;
    const uint8_t* sk = (const uint8_t*)src_k;
    const uint8_t* sv = (const uint8_t*)src_v;
    size_t row_b = (size_t)INK_MK_KV_DIM * (size_t)pool->kv_elem_bytes;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      for (int32_t m = 0; m < n_tokens; m++) {
        int32_t p = pos0 + m;
        int32_t lp = p >> INK_MK_PAGE_SHIFT;
        int32_t off = p & INK_MK_PAGE_MASK;
        int32_t phys = ink_mk_pt_get(pool, slot, v, lp);
        if (phys < 0) return INK_MK_ERR_STATE;
        uint8_t* pg = ink_mk_cpu_page_ptr(pool, phys);
        size_t s_off = ((size_t)v * (size_t)n_tokens + (size_t)m) * row_b;
        size_t d_off = (size_t)off * row_b;
        memcpy(pg + d_off, sk + s_off, row_b);
        memcpy(pg + pool->page_plane_bytes + d_off, sv + s_off, row_b);
      }
    }
  }

  int32_t end_pos = pos0 + n_tokens;
  if (end_pos > pool->slots[slot].pos) {
    return ink_minsky_advance_pos(pool, slot, end_pos);
  }
  return INK_MK_OK;
}

/* Convenience paged KV read across all 48 visits: [48, n_tokens, 1024] K & V */
static inline int ink_minsky_read_kv(const InkMinskyPool* pool, int slot,
                                     int32_t pos0, int32_t n_tokens,
                                     void* dst_k, void* dst_v, int dst_is_device) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;
  if (!dst_k || !dst_v || pos0 < 0 || n_tokens <= 0) return INK_MK_ERR_ARG;
  const InkMkSlot* s = &pool->slots[slot];
  if (pos0 > s->pos || n_tokens > s->pos - pos0) return INK_MK_ERR_BOUNDS;
  if (pool->n_swa_visits > 0 && (pos0 >> INK_MK_PAGE_SHIFT) < s->swa_lo_lp) {
    return INK_MK_ERR_SWA_OVERWRITTEN;
  }

#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    CUdeviceptr dk = 0, dv = 0;
    int temp_alloc = 0;
    size_t tot_bytes = (size_t)INK_MK_N_VISITS * (size_t)n_tokens * (size_t)INK_MK_KV_DIM * (size_t)pool->kv_elem_bytes;
    if (dst_is_device) {
      dk = (CUdeviceptr)(uintptr_t)dst_k;
      dv = (CUdeviceptr)(uintptr_t)dst_v;
    } else {
      if (cuMemAlloc(&dk, tot_bytes) != CUDA_SUCCESS || cuMemAlloc(&dv, tot_bytes) != CUDA_SUCCESS) {
        if (dk) (void)cuMemFree(dk);
        if (dv) (void)cuMemFree(dv);
        return INK_MK_ERR_OOM;
      }
      temp_alloc = 1;
    }
    uint32_t sl_shift = pool->slab_shift;
    uint32_t sl_mask  = pool->slab_mask;
    uint64_t pg_bytes = (uint64_t)pool->page_bytes;
    uint32_t eb       = pool->kv_elem_bytes;
    int32_t pt_stride = pool->pt_stride;
    uint64_t swa_mask = pool->visit_is_swa_mask;
    void* args[] = { (void*)&pool->d_slabs, &sl_shift, &sl_mask, &pg_bytes, &eb,
                     (void*)&pool->d_page_table, &slot, &pt_stride, &swa_mask,
                     &dk, &dv, &pos0, &n_tokens };
    CUresult kr = cuLaunchKernel(pool->fn_read_kv_paged,
                                 INK_MK_N_VISITS, (unsigned)n_tokens, 1u,
                                 256u, 1u, 1u, 0u, pool->cu_stream, args, NULL);
    if (temp_alloc) {
      if (kr == CUDA_SUCCESS) {
        if (cuMemcpyDtoHAsync(dst_k, dk, tot_bytes, pool->cu_stream) != CUDA_SUCCESS ||
            cuMemcpyDtoHAsync(dst_v, dv, tot_bytes, pool->cu_stream) != CUDA_SUCCESS ||
            cuStreamSynchronize(pool->cu_stream) != CUDA_SUCCESS) {
          kr = CUDA_ERROR_UNKNOWN;
        }
      }
      (void)cuMemFree(dk);
      (void)cuMemFree(dv);
    }
    return (kr == CUDA_SUCCESS) ? INK_MK_OK : INK_MK_ERR_CUDA;
  } else
#endif
  {
    if (dst_is_device) return INK_MK_ERR_ARG;
    uint8_t* dk = (uint8_t*)dst_k;
    uint8_t* dv = (uint8_t*)dst_v;
    size_t row_b = (size_t)INK_MK_KV_DIM * (size_t)pool->kv_elem_bytes;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      for (int32_t m = 0; m < n_tokens; m++) {
        int32_t p = pos0 + m;
        int32_t lp = p >> INK_MK_PAGE_SHIFT;
        int32_t off = p & INK_MK_PAGE_MASK;
        int32_t phys = ink_mk_pt_get(pool, slot, v, lp);
        if (phys < 0) return INK_MK_ERR_SWA_OVERWRITTEN;
        const uint8_t* pg = ink_mk_cpu_page_ptr(pool, phys);
        size_t s_off = (size_t)off * row_b;
        size_t d_off = ((size_t)v * (size_t)n_tokens + (size_t)m) * row_b;
        memcpy(dk + d_off, pg + s_off, row_b);
        memcpy(dv + d_off, pg + pool->page_plane_bytes + s_off, row_b);
      }
    }
  }
  return INK_MK_OK;
}

// ---- Level-2 Microsecond Speculative & Tree-Branch Rollback (LIFO 64) -------
static inline int ink_minsky_push_frame_ex(InkMinskyPool* pool, int slot, uint32_t flags,
                                           InkMinskyFrame* out_frame) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;

  InkMkSlot* s = &pool->slots[slot];
  if (s->sp < 0 || s->sp >= INK_MK_MAX_FRAMES) return INK_MK_ERR_STACK_FULL;

  uint64_t t0 = ink_mk_now_ns();
  InkMkFrameInternal* fi = &s->frames[s->sp];
  memset(fi, 0, sizeof(*fi));
  fi->pub.frame_id                 = pool->next_frame_id++;
  fi->pub.saved_pos                = s->pos;
  fi->pub.saved_swa_lo_lp          = s->swa_lo_lp;
  fi->pub.saved_swa_hi_lp          = s->swa_hi_lp;
  fi->pub.saved_glob_n_pages       = s->glob_n_pages;
  fi->pub.saved_dspark_pos         = s->dspark_pos;
  fi->pub.saved_dspark_markov_step = s->dspark_markov_step;
  fi->pub.saved_sconv_buf_id       = s->sconv_buf_id;
  fi->pub.flags                    = (uint8_t)flags;

  /* Pin ShortConv4 buffer via refcount++ (O(1), 0 B copied in default CoW mode!) */
  ink_mk_sconv_incref(pool, s->sconv_buf_id);

  /* Pin partial tail page across all 48 visits (O(48), 0 B KV copied!) */
  if ((s->pos & INK_MK_PAGE_MASK) != 0) {
    int32_t tlp = s->pos >> INK_MK_PAGE_SHIFT;
    fi->pub.has_saved_tail = 1u;
    fi->pub.saved_tail_lp  = tlp;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      int32_t p = ink_mk_pt_get(pool, slot, v, tlp);
      fi->pub.saved_tail_page[v] = p;
      if (p >= 0) ink_mk_page_incref(pool, p);
    }
  } else {
    fi->pub.has_saved_tail = 0u;
    fi->pub.saved_tail_lp  = -1;
    for (int v = 0; v < INK_MK_N_VISITS; v++) fi->pub.saved_tail_page[v] = -1;
  }

  s->sp++;

  /* Optional eager ShortConv4 ring-buffer copy (cuMemcpyDtoDAsync on stream, zero host sync) */
  if ((flags & INK_MK_PUSH_EAGER_SCONV) != 0u) {
    int erc = ink_mk_sconv_ensure_writable(pool, slot);
    if (erc != INK_MK_OK) {
      s->sp--;
      ink_mk_frame_discard(pool, fi);
      return erc;
    }
  }

  pool->total_pushes++;
  uint64_t t1 = ink_mk_now_ns();
  if (t1 >= t0) pool->sum_push_us += (double)(t1 - t0) * 1e-3;
  if (out_frame) *out_frame = fi->pub;
  return INK_MK_OK;
}

static inline int ink_minsky_push_frame(InkMinskyPool* pool, int slot, InkMinskyFrame* out_frame) {
  return ink_minsky_push_frame_ex(pool, slot, INK_MK_PUSH_DEFAULT, out_frame);
}

/* Microsecond exact rollback: restores pos, SWA ring bounds (including wrapped pinned pages),
 * ShortConv4 (0-byte pointer swap!), and DSpark cursor, freeing all speculative pages (0 leaks!). */
static inline int ink_minsky_pop_rollback(InkMinskyPool* pool, int slot) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;

  InkMkSlot* s = &pool->slots[slot];
  if (s->sp <= 0 || s->sp > INK_MK_MAX_FRAMES) return INK_MK_ERR_STACK_EMPTY;

  uint64_t t0 = ink_mk_now_ns();
  InkMkFrameInternal* fi = &s->frames[s->sp - 1];
  const InkMinskyFrame* f = &fi->pub;

  /* 1. Release all Global pages allocated strictly after saved_glob_n_pages */
  for (int32_t lp = f->saved_glob_n_pages; lp < s->glob_n_pages; lp++) {
    InkMkPages48 clr;
    int any = 0;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      clr.p[v] = INT32_MIN;
      if (pool->visit_is_swa[v]) continue;
      int32_t p = ink_mk_pt_get(pool, slot, v, lp);
      if (p >= 0) {
        (void)ink_mk_page_decref(pool, p);
        ink_mk_pt_set_host(pool, slot, v, lp, -1);
        clr.p[v] = -1;
        any = 1;
      }
    }
    if (any && fi->pinned_swa_len == 0u) {
      int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clr);
      if (grc != INK_MK_OK) return grc;
    }
  }

  /* 2. Release all SWA pages in [max(s->swa_lo_lp, f->saved_swa_hi_lp) .. s->swa_hi_lp) */
  int32_t swa_free_lo = (s->swa_lo_lp > f->saved_swa_hi_lp) ? s->swa_lo_lp : f->saved_swa_hi_lp;
  for (int32_t lp = swa_free_lo; lp < s->swa_hi_lp; lp++) {
    InkMkPages48 clr;
    int any = 0;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      clr.p[v] = INT32_MIN;
      if (!pool->visit_is_swa[v]) continue;
      int32_t p = ink_mk_pt_get(pool, slot, v, lp);
      if (p >= 0) {
        (void)ink_mk_page_decref(pool, p);
        ink_mk_pt_set_host(pool, slot, v, lp, -1);
        clr.p[v] = -1;
        any = 1;
      }
    }
    if (any && fi->pinned_swa_len == 0u) {
      int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clr);
      if (grc != INK_MK_OK) return grc;
    }
  }

  /* 3. Restore saved partial tail page across all 48 visits (universal refcount transfer!) */
  if (f->has_saved_tail) {
    InkMkPages48 rest;
    int any_gpu = 0;
    int32_t tlp = f->saved_tail_lp;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      rest.p[v] = INT32_MIN;
      int32_t cur = ink_mk_pt_get(pool, slot, v, tlp);
      int32_t saved = f->saved_tail_page[v];
      if (cur == saved) {
        if (saved >= 0) (void)ink_mk_page_decref(pool, saved);
      } else {
        if (cur >= 0) (void)ink_mk_page_decref(pool, cur);
        ink_mk_pt_set_host(pool, slot, v, tlp, saved);
        rest.p[v] = saved;
        any_gpu = 1;
      }
    }
    if (any_gpu && fi->pinned_swa_len == 0u) {
      int grc = ink_mk_sync_pt_col48_gpu(pool, slot, tlp, &rest);
      if (grc != INK_MK_OK) return grc;
    }
  }

  /* 4. Restore any wrapped/evicted SWA pages pinned on this frame (39064cd wrap safety!) */
  int had_pinned_swa = (fi->pinned_swa_len > 0u);
  for (uint32_t i = 0u; i < fi->pinned_swa_len; i++) {
    InkMkPinnedSwaEntry e = fi->pinned_swa[i];
    int32_t cur = ink_mk_pt_get(pool, slot, e.visit, e.lp);
    if (cur == e.phys_page) {
      if (e.phys_page >= 0) (void)ink_mk_page_decref(pool, e.phys_page);
    } else {
      if (cur >= 0) (void)ink_mk_page_decref(pool, cur);
      ink_mk_pt_set_host(pool, slot, e.visit, e.lp, e.phys_page);
    }
  }
  free(fi->pinned_swa);
  fi->pinned_swa = NULL;
  fi->pinned_swa_len = 0u;
  fi->pinned_swa_cap = 0u;

  /* 5. Restore ShortConv4 state via ZERO-COPY O(1) pointer swap! */
  if (s->sconv_buf_id == f->saved_sconv_buf_id) {
    (void)ink_mk_sconv_decref(pool, f->saved_sconv_buf_id);
  } else {
    (void)ink_mk_sconv_decref(pool, s->sconv_buf_id);
    s->sconv_buf_id = f->saved_sconv_buf_id;
  }

  /* 6. Restore cursors & pop LIFO stack */
  s->pos                = f->saved_pos;
  s->swa_lo_lp          = f->saved_swa_lo_lp;
  s->swa_hi_lp          = f->saved_swa_hi_lp;
  s->glob_n_pages       = f->saved_glob_n_pages;
  s->dspark_pos         = f->saved_dspark_pos;
  s->dspark_markov_step = f->saved_dspark_markov_step;
  s->sp--;

  if (had_pinned_swa) {
    int frc = ink_mk_sync_slot_pt_full_gpu(pool, slot);
    if (frc != INK_MK_OK) return frc;
  }
  int mrc = ink_mk_sync_slot_meta_gpu(pool, slot);
  if (mrc != INK_MK_OK) return mrc;

  pool->total_rollbacks++;
  uint64_t t1 = ink_mk_now_ns();
  if (t1 >= t0) pool->sum_rollback_us += (double)(t1 - t0) * 1e-3;
  return INK_MK_OK;
}

/* ZERO-COPY speculative commit (direct-paged OR 1-kernel fused staged Tree/Block-8 commit!) */
static inline int ink_minsky_commit_spec(InkMinskyPool* pool, int slot,
                                         int32_t n_accepted, const void* tree_path_gpu,
                                         const InkMinskySpecCommit* spec_opt) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;
  if (n_accepted < 0) return INK_MK_ERR_ARG;

  uint64_t t0 = ink_mk_now_ns();
  InkMkSlot* s = &pool->slots[slot];
  int pop_frame = spec_opt ? spec_opt->pop_frame : 1;
  int has_stage = (spec_opt && (spec_opt->d_stage_k || spec_opt->d_stage_v || spec_opt->d_stage_sconv));

  /* Mode A: Direct-paged speculative commit (tokens already in CoW pages; recycle rejected tail!) */
  if (!has_stage) {
    if (n_accepted == 0 && s->sp > 0) {
      if (pop_frame) {
        int rrc = ink_minsky_pop_rollback(pool, slot);
        if (rrc != INK_MK_OK) return rrc;
      } else {
        /* Restore exact frame state (KV tail + pinned SWA + ShortConv4 + cursors) while keeping frame on stack! */
        InkMkFrameInternal* fi = &s->frames[s->sp - 1];
        InkMinskyFrame* f = &fi->pub;
        for (int32_t lp = f->saved_glob_n_pages; lp < s->glob_n_pages; lp++) {
          InkMkPages48 clr; int any = 0;
          for (int v = 0; v < INK_MK_N_VISITS; v++) {
            clr.p[v] = INT32_MIN;
            if (!pool->visit_is_swa[v]) {
              int32_t p = ink_mk_pt_get(pool, slot, v, lp);
              if (p >= 0) { (void)ink_mk_page_decref(pool, p); ink_mk_pt_set_host(pool, slot, v, lp, -1); clr.p[v] = -1; any = 1; }
            }
          }
          if (any && fi->pinned_swa_len == 0u) { int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clr); if (grc != INK_MK_OK) return grc; }
        }
        int32_t swa_beg = (f->saved_swa_hi_lp > s->swa_lo_lp) ? f->saved_swa_hi_lp : s->swa_lo_lp;
        for (int32_t lp = swa_beg; lp < s->swa_hi_lp; lp++) {
          InkMkPages48 clr; int any = 0;
          for (int v = 0; v < INK_MK_N_VISITS; v++) {
            clr.p[v] = INT32_MIN;
            if (pool->visit_is_swa[v]) {
              int32_t p = ink_mk_pt_get(pool, slot, v, lp);
              if (p >= 0) { (void)ink_mk_page_decref(pool, p); ink_mk_pt_set_host(pool, slot, v, lp, -1); clr.p[v] = -1; any = 1; }
            }
          }
          if (any && fi->pinned_swa_len == 0u) { int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clr); if (grc != INK_MK_OK) return grc; }
        }
        if (f->has_saved_tail) {
          InkMkPages48 rest; int any_gpu = 0; int32_t tlp = f->saved_tail_lp;
          for (int v = 0; v < INK_MK_N_VISITS; v++) {
            rest.p[v] = INT32_MIN;
            int32_t cur = ink_mk_pt_get(pool, slot, v, tlp), saved = f->saved_tail_page[v];
            if (cur != saved) {
              if (cur >= 0) (void)ink_mk_page_decref(pool, cur);
              if (saved >= 0) ink_mk_page_incref(pool, saved);
              ink_mk_pt_set_host(pool, slot, v, tlp, saved);
              rest.p[v] = saved; any_gpu = 1;
            }
          }
          if (any_gpu && fi->pinned_swa_len == 0u) { int grc = ink_mk_sync_pt_col48_gpu(pool, slot, tlp, &rest); if (grc != INK_MK_OK) return grc; }
        }
        for (uint32_t i = 0u; i < fi->pinned_swa_len; i++) {
          InkMkPinnedSwaEntry e = fi->pinned_swa[i];
          int32_t cur = ink_mk_pt_get(pool, slot, e.visit, e.lp);
          if (cur != e.phys_page) {
            if (cur >= 0) (void)ink_mk_page_decref(pool, cur);
            if (e.phys_page >= 0) ink_mk_page_incref(pool, e.phys_page);
            ink_mk_pt_set_host(pool, slot, e.visit, e.lp, e.phys_page);
          }
        }
        if (s->sconv_buf_id != f->saved_sconv_buf_id) {
          (void)ink_mk_sconv_decref(pool, s->sconv_buf_id);
          ink_mk_sconv_incref(pool, f->saved_sconv_buf_id);
          s->sconv_buf_id = f->saved_sconv_buf_id;
        }
        s->pos                = f->saved_pos;
        s->swa_lo_lp          = f->saved_swa_lo_lp;
        s->swa_hi_lp          = f->saved_swa_hi_lp;
        s->glob_n_pages       = f->saved_glob_n_pages;
        s->dspark_pos         = f->saved_dspark_pos;
        s->dspark_markov_step = f->saved_dspark_markov_step;
        if (fi->pinned_swa_len > 0u) { int frc = ink_mk_sync_slot_pt_full_gpu(pool, slot); if (frc != INK_MK_OK) return frc; }
        int mrc = ink_mk_sync_slot_meta_gpu(pool, slot);
        if (mrc != INK_MK_OK) return mrc;
      }
      pool->total_commits++;
      uint64_t t1 = ink_mk_now_ns();
      if (t1 >= t0) pool->sum_commit_us += (double)(t1 - t0) * 1e-3;
      return INK_MK_OK;
    }
    int32_t base_pos = (s->sp > 0) ? s->frames[s->sp - 1].pub.saved_pos : s->pos;
    if (base_pos > pool->max_ctx - n_accepted) return INK_MK_ERR_OVERFLOW;
    int32_t target_pos = base_pos + n_accepted;

    if (s->sp > 0 && target_pos > s->pos) {
      /* Caller wrote fewer tokens than n_accepted into pages -> prepare missing pages */
      int prc = ink_minsky_prepare_write(pool, slot, s->pos, target_pos - s->pos);
      if (prc != INK_MK_OK) return prc;
    }

    /* Recycle any rejected speculative pages strictly past target_pos in O(1)! */
    if (target_pos < s->pos) {
      int32_t keep_hi_lp = (target_pos + INK_MK_PAGE_TOKENS - 1) >> INK_MK_PAGE_SHIFT;
      int32_t need_lo_lp = (pool->n_swa_visits > 0 && target_pos > pool->swa_win)
                               ? ((target_pos - pool->swa_win) >> INK_MK_PAGE_SHIFT)
                               : 0;
      if (pool->n_swa_visits > 0 && need_lo_lp < s->swa_lo_lp &&
          (s->sp == 0 || s->swa_lo_lp > (base_pos >> INK_MK_PAGE_SHIFT))) {
        return INK_MK_ERR_SWA_OVERWRITTEN;
      }
      int need_full_pt_sync = (pool->n_swa_visits > 0 && need_lo_lp < s->swa_lo_lp && s->sp > 0);

      for (int32_t lp = keep_hi_lp; lp < s->glob_n_pages; lp++) {
        InkMkPages48 clr;
        int any = 0;
        for (int v = 0; v < INK_MK_N_VISITS; v++) {
          clr.p[v] = INT32_MIN;
          if (!pool->visit_is_swa[v]) {
            int32_t p = ink_mk_pt_get(pool, slot, v, lp);
            if (p >= 0) {
              (void)ink_mk_page_decref(pool, p);
              ink_mk_pt_set_host(pool, slot, v, lp, -1);
              clr.p[v] = -1;
              any = 1;
            }
          }
        }
        if (any && !need_full_pt_sync) {
          int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clr);
          if (grc != INK_MK_OK) return grc;
        }
      }
      int32_t swa_free_lo = (keep_hi_lp > s->swa_lo_lp) ? keep_hi_lp : s->swa_lo_lp;
      for (int32_t lp = swa_free_lo; lp < s->swa_hi_lp; lp++) {
        InkMkPages48 clr;
        int any = 0;
        for (int v = 0; v < INK_MK_N_VISITS; v++) {
          clr.p[v] = INT32_MIN;
          if (pool->visit_is_swa[v]) {
            int32_t p = ink_mk_pt_get(pool, slot, v, lp);
            if (p >= 0) {
              (void)ink_mk_page_decref(pool, p);
              ink_mk_pt_set_host(pool, slot, v, lp, -1);
              clr.p[v] = -1;
              any = 1;
            }
          }
        }
        if (any && !need_full_pt_sync) {
          int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clr);
          if (grc != INK_MK_OK) return grc;
        }
      }

      /* If speculation evicted SWA pages still needed by target_pos, recover them from top frame! */
      if (need_full_pt_sync) {
        InkMkFrameInternal* topf = &s->frames[s->sp - 1];
        for (uint32_t i = 0u; i < topf->pinned_swa_len; i++) {
          InkMkPinnedSwaEntry* e = &topf->pinned_swa[i];
          if (e->phys_page >= 0 && e->lp >= need_lo_lp && e->lp < s->swa_lo_lp && e->lp < keep_hi_lp) {
            int32_t cur = ink_mk_pt_get(pool, slot, e->visit, e->lp);
            if (cur >= 0) (void)ink_mk_page_decref(pool, cur);
            ink_mk_pt_set_host(pool, slot, e->visit, e->lp, e->phys_page);
            if (pop_frame) {
              e->phys_page = -1; /* transfer ownership to slot */
            } else {
              ink_mk_page_incref(pool, e->phys_page);
            }
          }
        }
        s->swa_lo_lp = need_lo_lp;
        int frc = ink_mk_sync_slot_pt_full_gpu(pool, slot);
        if (frc != INK_MK_OK) return frc;
      }

      s->glob_n_pages = keep_hi_lp;
      s->swa_hi_lp    = keep_hi_lp;
      s->pos          = target_pos;
    }

    if (pop_frame && s->sp > 0) {
      s->sp--;
      ink_mk_frame_discard(pool, &s->frames[s->sp]);
    }
    int arc = ink_minsky_advance_pos(pool, slot, target_pos);
    if (arc != INK_MK_OK) return arc;
  } else {
    /* Mode B: Staged Tree-16 / Block-8 Fused Commit (1 GPU kernel commits KV + ShortConv4!) */
    int32_t tcap = spec_opt->tree_cap;
    if (tcap <= 0 || tcap > INK_MK_MAX_TREE_CAP || n_accepted > tcap) return INK_MK_ERR_BOUNDS;
    int32_t pos0 = s->pos;
    if (pos0 > pool->max_ctx - n_accepted) return INK_MK_ERR_OVERFLOW;

    /* If a speculative frame is on top and will be committed, drop it first so CoW avoids
     * unnecessary tail/ShortConv4 split when this slot is the sole owner! */
    if (pop_frame && s->sp > 0) {
      s->sp--;
      ink_mk_frame_discard(pool, &s->frames[s->sp]);
    }

    if (n_accepted > 0) {
      int prc = ink_minsky_prepare_write(pool, slot, pos0, n_accepted);
      if (prc != INK_MK_OK) return prc;

#if INK_MINSKY_HAVE_CUDA
      if (pool->gpu_enabled) {
        if (!spec_opt->src_is_device) return INK_MK_ERR_ARG;
        uint32_t sl_shift = pool->slab_shift;
        uint32_t sl_mask  = pool->slab_mask;
        uint64_t pg_bytes = (uint64_t)pool->page_bytes;
        uint32_t eb       = pool->kv_elem_bytes;
        int32_t pt_stride = pool->pt_stride;
        uint64_t swa_mask = pool->visit_is_swa_mask;
        CUdeviceptr sconv_dst = (CUdeviceptr)pool->d_sconv_bufs[s->sconv_buf_id];
        CUdeviceptr sk = (CUdeviceptr)(uintptr_t)spec_opt->d_stage_k;
        CUdeviceptr sv = (CUdeviceptr)(uintptr_t)spec_opt->d_stage_v;
        CUdeviceptr sc = (CUdeviceptr)(uintptr_t)spec_opt->d_stage_sconv;
        CUdeviceptr ap = (CUdeviceptr)(uintptr_t)tree_path_gpu;
        CUdeviceptr ng = (CUdeviceptr)(uintptr_t)spec_opt->d_n_acc_gpu;
        int st_f32     = spec_opt->stage_kv_is_f32 ? 1 : 0;
        void* args[] = { &pool->d_slabs, &sl_shift, &sl_mask, &pg_bytes, &eb,
                         &pool->d_page_table, &slot, &pt_stride, &swa_mask,
                         &sconv_dst, &sk, &sv, &sc, &st_f32,
                         &ap, &ng, &n_accepted, &pos0, &tcap, &pool->d_slot_pos };
        if (cuLaunchKernel(pool->fn_commit_spec_fused, INK_MK_N_VISITS, 12u, 1u,
                           256u, 1u, 1u, 0u, pool->cu_stream, args, NULL) != CUDA_SUCCESS) {
          return INK_MK_ERR_CUDA;
        }
      } else
#endif
      {
        if (spec_opt->src_is_device) return INK_MK_ERR_ARG;
        const int32_t* acc_path = (const int32_t*)tree_path_gpu;
        const uint8_t* st_k = (const uint8_t*)spec_opt->d_stage_k;
        const uint8_t* st_v = (const uint8_t*)spec_opt->d_stage_v;
        const float*   st_sc = (const float*)spec_opt->d_stage_sconv;
        size_t row_b = (size_t)INK_MK_KV_DIM * (size_t)pool->kv_elem_bytes;

        for (int v = 0; v < INK_MK_N_VISITS; v++) {
          if (st_k && st_v) {
            for (int32_t k = 0; k < n_accepted; k++) {
              int32_t node = acc_path ? acc_path[k] : k;
              if (node < 0 || node >= tcap) return INK_MK_ERR_BOUNDS;
              int32_t p = pos0 + k;
              int32_t lp = p >> INK_MK_PAGE_SHIFT;
              int32_t off = p & INK_MK_PAGE_MASK;
              int32_t phys = ink_mk_pt_get(pool, slot, v, lp);
              if (phys < 0) return INK_MK_ERR_STATE;
              uint8_t* pg = ink_mk_cpu_page_ptr(pool, phys);
              uint8_t* dk = pg + (size_t)off * row_b;
              uint8_t* dv = pg + pool->page_plane_bytes + (size_t)off * row_b;
              size_t s_elem = ((size_t)v * (size_t)tcap + (size_t)node) * (size_t)INK_MK_KV_DIM;
              if (spec_opt->stage_kv_is_f32 && pool->kv_elem_bytes == 2u) {
                const float* fk = ((const float*)spec_opt->d_stage_k) + s_elem;
                const float* fv = ((const float*)spec_opt->d_stage_v) + s_elem;
                uint16_t* hk = (uint16_t*)(void*)dk;
                uint16_t* hv = (uint16_t*)(void*)dv;
                for (int d = 0; d < INK_MK_KV_DIM; d++) {
                  hk[d] = ink_mk_f32_to_f16_cpu(fk[d]);
                  hv[d] = ink_mk_f32_to_f16_cpu(fv[d]);
                }
              } else {
                memcpy(dk, st_k + s_elem * (size_t)pool->kv_elem_bytes, row_b);
                memcpy(dv, st_v + s_elem * (size_t)pool->kv_elem_bytes, row_b);
              }
            }
          }
          if (st_sc) {
            float* sconv_dst = (float*)(void*)pool->h_sconv_bufs[s->sconv_buf_id];
            const float* st_v_sc = st_sc + (size_t)v * (size_t)tcap * (size_t)INK_MK_SCONV_CHANNELS;
            static const int ch_offs[4] = { 0, 1024, 2048, 4352 };
            static const int ch_lens[4] = { 1024, 1024, 2304, 2304 };
            for (int strm = 0; strm < 4; strm++) {
              int cho = ch_offs[strm], C = ch_lens[strm];
              float* hist = sconv_dst + (size_t)v * (size_t)INK_MK_SCONV_VISIT_ELEMS + (size_t)cho * 3u;
              for (int32_t k = 0; k < n_accepted; k++) {
                int32_t node = acc_path ? acc_path[k] : k;
                if (node < 0 || node >= tcap) return INK_MK_ERR_BOUNDS;
              }
              if (n_accepted >= 3) {
                int32_t n0 = acc_path ? acc_path[n_accepted - 3] : (n_accepted - 3);
                int32_t n1 = acc_path ? acc_path[n_accepted - 2] : (n_accepted - 2);
                int32_t n2 = acc_path ? acc_path[n_accepted - 1] : (n_accepted - 1);
                memcpy(hist + 0 * C, st_v_sc + (size_t)n0 * INK_MK_SCONV_CHANNELS + cho, (size_t)C * sizeof(float));
                memcpy(hist + 1 * C, st_v_sc + (size_t)n1 * INK_MK_SCONV_CHANNELS + cho, (size_t)C * sizeof(float));
                memcpy(hist + 2 * C, st_v_sc + (size_t)n2 * INK_MK_SCONV_CHANNELS + cho, (size_t)C * sizeof(float));
              } else if (n_accepted == 2) {
                int32_t n0 = acc_path ? acc_path[0] : 0;
                int32_t n1 = acc_path ? acc_path[1] : 1;
                memcpy(hist + 0 * C, hist + 2 * C, (size_t)C * sizeof(float));
                memcpy(hist + 1 * C, st_v_sc + (size_t)n0 * INK_MK_SCONV_CHANNELS + cho, (size_t)C * sizeof(float));
                memcpy(hist + 2 * C, st_v_sc + (size_t)n1 * INK_MK_SCONV_CHANNELS + cho, (size_t)C * sizeof(float));
              } else {
                int32_t n0 = acc_path ? acc_path[0] : 0;
                memmove(hist + 0 * C, hist + 1 * C, (size_t)(2 * C) * sizeof(float));
                memcpy(hist + 2 * C, st_v_sc + (size_t)n0 * INK_MK_SCONV_CHANNELS + cho, (size_t)C * sizeof(float));
              }
            }
          }
        }
      }
      int arc = ink_minsky_advance_pos(pool, slot, pos0 + n_accepted);
      if (arc != INK_MK_OK) return arc;
    }
  }

  pool->total_commits++;
  uint64_t t1 = ink_mk_now_ns();
  if (t1 >= t0) pool->sum_commit_us += (double)(t1 - t0) * 1e-3;
  return INK_MK_OK;
}

/* Direct position rewind: strictly fails closed if target_pos was evicted from SWA ring! */
static inline int ink_minsky_rewind_to_pos(InkMinskyPool* pool, int slot, int32_t target_pos) {
  int vrc = ink_mk_validate_slot(pool, slot);
  if (vrc != INK_MK_OK) return vrc;

  InkMkSlot* s = &pool->slots[slot];
  if (target_pos < 0 || target_pos > pool->max_ctx) return INK_MK_ERR_OVERFLOW;
  if (target_pos > s->pos) return INK_MK_ERR_BOUNDS;
  if (target_pos == s->pos) return INK_MK_OK;

  /* If a pushed frame matches target_pos exactly, unwind cleanly to it via pop_rollback! */
  for (int fi = s->sp - 1; fi >= 0; fi--) {
    if (s->frames[fi].pub.saved_pos == target_pos) {
      while (s->sp - 1 > fi) {
        int prc = ink_minsky_pop_rollback(pool, slot);
        if (prc != INK_MK_OK) return prc;
      }
      return ink_minsky_pop_rollback(pool, slot);
    }
  }

  /* Strict SWA ring overwrite guard (fail-closed — learned from 39064cd!):
   *   1. Reject if target_pos < pos - swa_win.
   *   2. Reject if the oldest SWA page required by target_pos was already evicted (< swa_lo_lp). */
  if (pool->n_swa_visits > 0) {
    if (s->pos > pool->swa_win && target_pos < s->pos - pool->swa_win) {
      return INK_MK_ERR_SWA_OVERWRITTEN;
    }
    int32_t need_lo_lp = (target_pos > pool->swa_win)
                             ? ((target_pos - pool->swa_win) >> INK_MK_PAGE_SHIFT)
                             : 0;
    if (need_lo_lp < s->swa_lo_lp) {
      return INK_MK_ERR_SWA_OVERWRITTEN;
    }
  }

  /* Discard any LIFO frames strictly above target_pos so frame stack stays monotonic */
  while (s->sp > 0 && s->frames[s->sp - 1].pub.saved_pos > target_pos) {
    s->sp--;
    ink_mk_frame_discard(pool, &s->frames[s->sp]);
  }

  int32_t keep_hi_lp = (target_pos + INK_MK_PAGE_TOKENS - 1) >> INK_MK_PAGE_SHIFT;
  for (int32_t lp = keep_hi_lp; lp < s->glob_n_pages; lp++) {
    InkMkPages48 clr;
    int any = 0;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      clr.p[v] = INT32_MIN;
      if (pool->visit_is_swa[v]) continue;
      int32_t p = ink_mk_pt_get(pool, slot, v, lp);
      if (p >= 0) {
        (void)ink_mk_page_decref(pool, p);
        ink_mk_pt_set_host(pool, slot, v, lp, -1);
        clr.p[v] = -1;
        any = 1;
      }
    }
    if (any) {
      int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clr);
      if (grc != INK_MK_OK) return grc;
    }
  }
  for (int32_t lp = keep_hi_lp; lp < s->swa_hi_lp; lp++) {
    InkMkPages48 clr;
    int any = 0;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      clr.p[v] = INT32_MIN;
      if (!pool->visit_is_swa[v]) continue;
      int32_t p = ink_mk_pt_get(pool, slot, v, lp);
      if (p >= 0) {
        (void)ink_mk_page_decref(pool, p);
        ink_mk_pt_set_host(pool, slot, v, lp, -1);
        clr.p[v] = -1;
        any = 1;
      }
    }
    if (any) {
      int grc = ink_mk_sync_pt_col48_gpu(pool, slot, lp, &clr);
      if (grc != INK_MK_OK) return grc;
    }
  }

  s->pos          = target_pos;
  s->swa_hi_lp    = keep_hi_lp;
  s->glob_n_pages = keep_hi_lp;
  if (s->dspark_pos > target_pos) s->dspark_pos = target_pos;
  return ink_mk_sync_slot_meta_gpu(pool, slot);
}

// ---- Sync, Telemetry & Full Invariant Self-Audit ----------------------------
static inline int ink_minsky_sync(InkMinskyPool* pool) {
  if (!pool) return INK_MK_ERR_ARG;
  if (!pool->initialized) return INK_MK_ERR_STATE;
#if INK_MINSKY_HAVE_CUDA
  if (pool->gpu_enabled) {
    if (cuStreamSynchronize(pool->cu_stream) != CUDA_SUCCESS) return INK_MK_ERR_CUDA;
  }
#endif
  return INK_MK_OK;
}

static inline void ink_minsky_get_stats(const InkMinskyPool* pool, InkMinskyStats* out) {
  if (!out) return;
  memset(out, 0, sizeof(*out));
  if (!pool || !pool->initialized) return;

  out->kv_live_bytes         = (uint64_t)pool->live_pages * (uint64_t)pool->page_bytes;
  out->kv_virtual_bytes      = pool->total_page_refs * (uint64_t)pool->page_bytes;
  out->sconv_live_bytes      = (uint64_t)pool->live_sconv_bufs * (uint64_t)INK_MK_SCONV_TOTAL_BYTES;
  out->sconv_virtual_bytes   = pool->total_sconv_refs * (uint64_t)INK_MK_SCONV_TOTAL_BYTES;
  out->page_table_bytes      = (uint64_t)pool->page_table_bytes;
  out->vram_used_bytes       = out->kv_live_bytes + out->sconv_live_bytes + out->page_table_bytes;
  out->vram_allocated_bytes  = (uint64_t)pool->n_slabs * (uint64_t)pool->slab_bytes +
                               (uint64_t)pool->sconv_allocated * (uint64_t)INK_MK_SCONV_TOTAL_BYTES +
                               out->page_table_bytes;
  uint64_t virt_tot = out->kv_virtual_bytes + out->sconv_virtual_bytes;
  uint64_t phys_tot = out->kv_live_bytes + out->sconv_live_bytes;
  if (virt_tot > 0u && virt_tot >= phys_tot) {
    out->cow_savings_pct = 100.0 * (double)(virt_tot - phys_tot) / (double)virt_tot;
  }
  out->total_pool_pages      = pool->total_pages;
  out->live_pages            = pool->live_pages;
  out->free_pages            = pool->free_top;
  out->cow_shared_pages      = pool->cow_shared_pages;
  out->active_slots          = pool->active_slots;
  out->max_slots             = (uint32_t)pool->max_slots;
  out->live_sconv_bufs       = pool->live_sconv_bufs;
  out->cow_shared_sconv_bufs = pool->cow_shared_sconv_bufs;
  out->total_pushes          = pool->total_pushes;
  out->total_rollbacks       = pool->total_rollbacks;
  out->total_commits         = pool->total_commits;
  out->total_forks           = pool->total_forks;
  out->total_cow_splits      = pool->total_cow_splits;
  out->total_swa_evictions   = pool->total_swa_evictions;
  if (pool->total_rollbacks > 0u) out->avg_rollback_us = pool->sum_rollback_us / (double)pool->total_rollbacks;
  if (pool->total_forks > 0u)     out->avg_fork_us     = pool->sum_fork_us / (double)pool->total_forks;
  if (pool->total_pushes > 0u)    out->avg_push_us     = pool->sum_push_us / (double)pool->total_pushes;
  if (pool->total_commits > 0u)   out->avg_commit_us   = pool->sum_commit_us / (double)pool->total_commits;
}

/* Exhaustive refcount & free-list invariant audit (0 == every single invariant holds!) */
static inline int ink_minsky_verify_invariants(const InkMinskyPool* pool) {
  if (!pool || !pool->initialized) return INK_MK_ERR_STATE;
  if (pool->live_pages + pool->free_top != pool->total_pages) return INK_MK_ERR_STATE;
  if (pool->live_sconv_bufs + pool->sconv_free_top != pool->sconv_allocated) return INK_MK_ERR_STATE;

  int32_t* exp_pg = (int32_t*)calloc((size_t)(pool->total_pages ? pool->total_pages : 1u), sizeof(int32_t));
  int32_t* exp_sc = (int32_t*)calloc((size_t)(pool->sconv_allocated ? pool->sconv_allocated : 1u), sizeof(int32_t));
  if (!exp_pg || !exp_sc) {
    free(exp_pg);
    free(exp_sc);
    return INK_MK_ERR_OOM;
  }

  uint32_t seen_slots = 0u;
  int rc = INK_MK_OK;
  for (int slot = 0; slot < pool->max_slots && rc == INK_MK_OK; slot++) {
    const InkMkSlot* s = &pool->slots[slot];
    if (!s->in_use) continue;
    seen_slots++;
    if (s->sconv_buf_id < 0 || (uint32_t)s->sconv_buf_id >= pool->sconv_allocated) {
      rc = INK_MK_ERR_STATE;
      break;
    }
    exp_sc[s->sconv_buf_id]++;
    for (int v = 0; v < INK_MK_N_VISITS; v++) {
      for (int32_t ls = 0; ls < pool->pt_stride; ls++) {
        int32_t p = pool->h_page_table[ink_mk_pt_index(pool, slot, v, ls)];
        if (p >= 0) {
          if ((uint32_t)p >= pool->total_pages) { rc = INK_MK_ERR_STATE; break; }
          exp_pg[p]++;
        }
      }
      if (rc != INK_MK_OK) break;
    }
    for (int fi = 0; fi < s->sp && rc == INK_MK_OK; fi++) {
      const InkMkFrameInternal* f = &s->frames[fi];
      if (f->pub.saved_sconv_buf_id < 0 || (uint32_t)f->pub.saved_sconv_buf_id >= pool->sconv_allocated) {
        rc = INK_MK_ERR_STATE;
        break;
      }
      exp_sc[f->pub.saved_sconv_buf_id]++;
      if (f->pub.has_saved_tail) {
        for (int v = 0; v < INK_MK_N_VISITS; v++) {
          int32_t p = f->pub.saved_tail_page[v];
          if (p >= 0) {
            if ((uint32_t)p >= pool->total_pages) { rc = INK_MK_ERR_STATE; break; }
            exp_pg[p]++;
          }
        }
      }
      for (uint32_t i = 0u; i < f->pinned_swa_len; i++) {
        int32_t p = f->pinned_swa[i].phys_page;
        if (p >= 0) {
          if ((uint32_t)p >= pool->total_pages) { rc = INK_MK_ERR_STATE; break; }
          exp_pg[p]++;
        }
      }
    }
  }

  if (rc == INK_MK_OK && seen_slots != pool->active_slots) rc = INK_MK_ERR_STATE;
  if (rc == INK_MK_OK) {
    uint32_t live = 0u, shared = 0u;
    uint64_t tot_refs = 0u;
    for (uint32_t p = 0u; p < pool->total_pages; p++) {
      if (pool->refcnt[p] != exp_pg[p]) { rc = INK_MK_ERR_STATE; break; }
      if ((exp_pg[p] > 0) != (pool->page_state[p] != 0u)) { rc = INK_MK_ERR_STATE; break; }
      if (exp_pg[p] > 0) live++;
      if (exp_pg[p] > 1) shared++;
      tot_refs += (uint64_t)exp_pg[p];
    }
    if (live != pool->live_pages || shared != pool->cow_shared_pages || tot_refs != pool->total_page_refs) {
      rc = INK_MK_ERR_STATE;
    }
  }
  if (rc == INK_MK_OK) {
    uint32_t live = 0u, shared = 0u;
    uint64_t tot_refs = 0u;
    for (uint32_t id = 0u; id < pool->sconv_allocated; id++) {
      if (pool->sconv_refcnt[id] != exp_sc[id]) { rc = INK_MK_ERR_STATE; break; }
      if ((exp_sc[id] > 0) != (pool->sconv_state[id] != 0u)) { rc = INK_MK_ERR_STATE; break; }
      if (exp_sc[id] > 0) live++;
      if (exp_sc[id] > 1) shared++;
      tot_refs += (uint64_t)exp_sc[id];
    }
    if (live != pool->live_sconv_bufs || shared != pool->cow_shared_sconv_bufs || tot_refs != pool->total_sconv_refs) {
      rc = INK_MK_ERR_STATE;
    }
  }

  free(exp_pg);
  free(exp_sc);
  return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* LLB_INKLING_MINSKY_H */
