// host/llb_gemma4_paged.h — Persistent FrameRoot Paged-SWA-CoW + Cold Q8_0 Compaction for Gemma-4
// Implements Minsky x Gemma-4 Frontier Spec §3.3 / Upgrade #1:
//   - G4_PAGE_TOK = 16 logical subpages packed into 64-token (4-subpage) coalesced superpages
//   - Exact 2 MiB-aligned GPU slab pools (0% CUDA VMM alignment waste!):
//       * SWA pool:    16 pages/slab = 50.0 MiB (25 x 2 MiB; 3.125 MiB per 16-tok SWA page)
//       * Global pool: 64 pages/slab = 10.0 MiB folded K=V (5 x 2 MiB; 160 KiB per 16-tok page)
//   - Persistent FrameRoot page tables (CPU + single contiguous GPU PT arena; 0 VMM waste per frame!)
//   - Zero-copy PUSH / Fork (0 B KV payload copied; refcount++ + true CoW single-16-tok tail copy on write)
//   - Zero-copy POP / Switch (0 B copied; 1-warp GPU active-FrameRoot pointer swap, CUDA-Graph safe!)
//   - SWA window expiration (W - 1 + M live during prefill; expired refcount==0 pages reclaimed via GPU events)
//   - Cold Q8_0 page compaction & unpack + exact IEEE-754 CPU oracle (0-bit diff!)
#ifndef LLB_GEMMA4_PAGED_H
#define LLB_GEMMA4_PAGED_H

#include "llb_gemma4.h"

#define G4_PAGE_TOK            16
#define G4_PAGE_SHIFT          4
#define G4_PAGE_MASK           15
#define G4_SUPERPAGE_PAGES     4      // 64 tokens = 4 x 16-tok subpages
#define G4_SWA_PT_SLOTS        128    // 128 * 16 = 2048 logical tok ring (> W - 1 + M = 1535)
#define G4_SWA_PT_MASK         127
#define G4_SWA_SLAB_PAGES      16     // 16 * 3.125 MiB = 50.0 MiB = exact 25 * 2 MiB
#define G4_SWA_SLAB_SHIFT      4
#define G4_SWA_SLAB_MASK       15
#define G4_GLOB_SLAB_PAGES     64     // 64 * 160 KiB = 10.0 MiB = exact 5 * 2 MiB
#define G4_GLOB_SLAB_SHIFT     6
#define G4_GLOB_SLAB_MASK      63
#define G4_PAGED_MAX_SLABS     512
#define G4_PAGED_MAX_FRAMES    2048
#define G4_PAGED_MAX_STACK     16
#define G4_PAGED_MAX_RETIRE_EV 64
#define G4_PAGED_MAX_EXTENTS   64

enum {
  G4_PG_FREE    = 0,
  G4_PG_IN_USE  = 1,
  G4_PG_RETIRED = 2
};

typedef struct {
  int32_t abs_start;
  int32_t len;
  int32_t phys_page;
  int32_t phys_off;
  int32_t n_subpages;
} G4BranchExtent;

typedef struct {
  int32_t  phys_page;
  uint64_t epoch;
} G4RetirePage;

typedef struct {
  CUevent  ev;
  uint64_t epoch;
  int      pending;
} G4RetireFence;

typedef struct {
  int          pages_per_slab;
  int          slab_shift;
  int          slab_mask;
  size_t       page_bytes;
  int          page_u16s;
  int          layer_page_u16s;
  size_t       slab_bytes;
  int          n_slabs;
  int          max_slabs;
  int          total_pages;       // n_slabs * pages_per_slab
  int          cap_pages;         // max_slabs * pages_per_slab
  CUdeviceptr  slabs[G4_PAGED_MAX_SLABS];
  uint64_t     h_slab_addrs[G4_PAGED_MAX_SLABS];
  CUdeviceptr  d_slabs;           // u64[G4_PAGED_MAX_SLABS]
  int32_t*     refcount;          // [cap_pages]
  uint8_t*     state;             // [cap_pages]
  int32_t*     free_sub;          // free single subpages (not part of a free superpage)
  int          free_sub_n;
  int32_t*     free_super;        // free 4-aligned superpage base indices (p, p+1, p+2, p+3 all free)
  int          free_super_n;
  G4RetirePage* retired;
  int          retired_n;
  int          retired_cap;
  int          live_pages;
  uint64_t     total_sub_allocs;
  uint64_t     total_super_allocs;
  uint64_t     total_reclaimed;
} G4PageAlloc;

typedef struct {
  int            in_use;
  int            frame_id;
  int            parent_slot;
  int            generation;
  int32_t        pos;
  int32_t        swa_lo_lp;
  int32_t        swa_hi_lp;
  int32_t        glob_n_pages;
  int32_t        swa_page_ids[G4_SWA_PT_SLOTS];
  int32_t*       glob_page_ids;
  int            glob_pt_cap;
  CUdeviceptr    d_swa_pt;
  CUdeviceptr    d_glob_pt;
  int32_t        branch_start_pos;
  int            n_extents;
  G4BranchExtent extents[G4_PAGED_MAX_EXTENTS];
  uint64_t       cow_copies;
  uint64_t       cow_bytes;
} G4FrameRoot;

typedef struct {
  G4Runtime*    rt;
  int           max_frames;
  int           glob_pt_cap;
  int           glob_folded;
  size_t        vram_reserve_bytes;
  G4PageAlloc   swa;
  G4PageAlloc   glob;
  G4FrameRoot*  frames;
  int           active_slot;
  int           stack[G4_PAGED_MAX_STACK];
  int           stack_depth;
  int           next_frame_id;
  int           gen_counter;
  int           active_frame_count;
  CUdeviceptr   d_pt_arena;           // single contiguous GPU arena for all frame page tables!
  size_t        pt_arena_bytes;
  CUdeviceptr   d_active_swa_pt_ptr;  // u64[1] fixed GPU ptr for CUDA Graph decode
  CUdeviceptr   d_active_glob_pt_ptr; // u64[1] fixed GPU ptr for CUDA Graph decode
  G4RetireFence fences[G4_PAGED_MAX_RETIRE_EV];
  int           fence_head;
  int           fence_tail;
  int           fence_count;
  uint64_t      cur_epoch;
  uint64_t      completed_epoch;
  uint64_t      total_cow_copies;
  uint64_t      total_cow_bytes;
  uint64_t      total_pushes;
  uint64_t      total_pops;
  uint64_t      total_switches;
} G4PagedPool;

typedef struct {
  int      swa_slabs;
  int      swa_total_pages;
  int      swa_live_pages;
  int      swa_free_pages;
  int      swa_retired_pages;
  size_t   swa_slab_bytes;
  size_t   swa_live_bytes;
  int      glob_slabs;
  int      glob_total_pages;
  int      glob_live_pages;
  int      glob_free_pages;
  int      glob_retired_pages;
  size_t   glob_slab_bytes;
  size_t   glob_live_bytes;
  size_t   pt_arena_bytes;
  int      active_frames;
  int      stack_depth;
  uint64_t total_cow_copies;
  uint64_t total_cow_bytes;
  uint64_t swa_super_allocs;
  uint64_t swa_sub_allocs;
  uint64_t glob_super_allocs;
  uint64_t glob_sub_allocs;
  uint64_t swa_reclaimed;
  uint64_t glob_reclaimed;
} G4PagedStats;

// ---- Exact IEEE-754 FP32 <-> FP16 Helpers & CPU Q8_0 Oracle -----------------
static inline uint16_t g4_host_f2h_ieee(float f) {
  uint32_t u = 0;
  memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t abs_u = u & 0x7fffffffu;
  if (abs_u >= 0x7f800000u) {
    // Inf or NaN
    if (abs_u > 0x7f800000u) return (uint16_t)(sign | 0x7e00u | ((abs_u >> 13) & 0x01ffu));
    return (uint16_t)(sign | 0x7c00u);
  }
  if (abs_u >= 0x477ff000u) {
    // Overflow to Inf (65504=0x477fe000 is max finite fp16; halfway 65520=0x477ff000 rounds to Inf)
    return (uint16_t)(sign | 0x7c00u);
  }
  if (abs_u < 0x38800000u) {
    // Subnormal or underflow to zero (bit 23 -> bit 9 for exp=112 => shift = 126 - exp)
    int shift = 126 - (int)(abs_u >> 23);
    if (shift > 24) return (uint16_t)sign;
    uint32_t mant = (abs_u & 0x007fffffu) | 0x00800000u;
    uint32_t half_bit = 1u << (shift - 1);
    uint32_t mask = (1u << shift) - 1u;
    uint32_t rem = mant & mask;
    uint32_t res = mant >> shift;
    if (rem > half_bit || (rem == half_bit && (res & 1u))) res++;
    return (uint16_t)(sign | res);
  }
  uint32_t exp = ((abs_u >> 23) - 112u) << 10;
  uint32_t mant = abs_u & 0x007fffffu;
  uint32_t round_bias = 0x00000fffu + ((mant >> 13) & 1u);
  uint32_t rounded = (exp | (mant >> 13)) + ((mant + round_bias) >> 13) - (mant >> 13);
  return (uint16_t)(sign | rounded);
}

static inline int g4_host_rni_s32(float x) {
  // Exact IEEE-754 round-to-nearest-even matching PTX cvt.rni.s32.f32
  double d = (double)x;
  double fl = floor(d);
  double frac = d - fl;
  if (frac > 0.5) return (int)(fl + 1.0);
  if (frac < 0.5) return (int)fl;
  int64_t fi = (int64_t)fl;
  return (int)((fi & 1) ? (fi + 1) : fi);
}

static inline void g4_cpu_pack_q8_0_blocks(const uint16_t* src_f16, uint8_t* dst_q8, int n_blocks) {
  for (int b = 0; b < n_blocks; b++) {
    const uint16_t* s = src_f16 + (size_t)b * 32u;
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
      v[i] = g4_host_h2f(s[i]);
      float av = fabsf(v[i]);
      if (av > amax) amax = av;
    }
    float d = amax / 127.0f;
    uint16_t dh = g4_host_f2h_ieee(d);
    float df = g4_host_h2f(dh);
    uint8_t* out = dst_q8 + (size_t)b * 34u;
    out[0] = (uint8_t)(dh & 0xffu);
    out[1] = (uint8_t)(dh >> 8);
    for (int i = 0; i < 32; i++) {
      int q = 0;
      if (df > 0.0f) {
        q = g4_host_rni_s32(v[i] / df);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
      }
      out[2 + i] = (uint8_t)(int8_t)q;
    }
  }
}

static inline void g4_cpu_unpack_q8_0_blocks(const uint8_t* src_q8, uint16_t* dst_f16, int n_blocks) {
  for (int b = 0; b < n_blocks; b++) {
    const uint8_t* in = src_q8 + (size_t)b * 34u;
    uint16_t dh = (uint16_t)in[0] | ((uint16_t)in[1] << 8);
    float df = g4_host_h2f(dh);
    uint16_t* d = dst_f16 + (size_t)b * 32u;
    for (int i = 0; i < 32; i++) {
      int8_t q = (int8_t)in[2 + i];
      d[i] = g4_host_f2h_ieee(df * (float)q);
    }
  }
}

// ---- Low-Level Page Allocator (16-tok Subpages + 64-tok Coalesced Superpages)
static inline int g4_pgalloc_init(G4PageAlloc* a, int pages_per_slab, int slab_shift,
                                  int slab_mask, size_t page_bytes, int page_u16s,
                                  int layer_page_u16s) {
  memset(a, 0, sizeof *a);
  a->pages_per_slab = pages_per_slab;
  a->slab_shift = slab_shift;
  a->slab_mask = slab_mask;
  a->page_bytes = page_bytes;
  a->page_u16s = page_u16s;
  a->layer_page_u16s = layer_page_u16s;
  a->slab_bytes = (size_t)pages_per_slab * page_bytes;
  a->max_slabs = G4_PAGED_MAX_SLABS;
  a->cap_pages = a->max_slabs * pages_per_slab;
  a->retired_cap = a->cap_pages;

  a->refcount   = (int32_t*)calloc((size_t)a->cap_pages, sizeof(int32_t));
  a->state      = (uint8_t*)calloc((size_t)a->cap_pages, sizeof(uint8_t));
  a->free_sub   = (int32_t*)calloc((size_t)a->cap_pages, sizeof(int32_t));
  a->free_super = (int32_t*)calloc((size_t)(a->cap_pages / G4_SUPERPAGE_PAGES + 1), sizeof(int32_t));
  a->retired    = (G4RetirePage*)calloc((size_t)a->retired_cap, sizeof(G4RetirePage));
  if (!a->refcount || !a->state || !a->free_sub || !a->free_super || !a->retired) return -1;
  if (g4_dalloc(&a->d_slabs, (size_t)G4_PAGED_MAX_SLABS * sizeof(uint64_t)) != 0) return -1;
  return 0;
}

static inline void g4_pgalloc_free(G4PageAlloc* a) {
  if (!a) return;
  for (int i = 0; i < a->n_slabs; i++) g4_dfree(&a->slabs[i]);
  g4_dfree(&a->d_slabs);
  free(a->refcount);
  free(a->state);
  free(a->free_sub);
  free(a->free_super);
  free(a->retired);
  memset(a, 0, sizeof *a);
}

static inline int g4_pgalloc_free_count(const G4PageAlloc* a) {
  return a->free_sub_n + a->free_super_n * G4_SUPERPAGE_PAGES;
}

// Push a freed subpage back and coalesce its 4-aligned superpage if all 4 subpages are free!
static inline void g4_pgalloc_return_free(G4PageAlloc* a, int32_t p) {
  if (p < 0 || p >= a->total_pages || a->state[p] == G4_PG_FREE) return;
  a->state[p] = G4_PG_FREE;
  a->refcount[p] = 0;
  int32_t base = p & ~(G4_SUPERPAGE_PAGES - 1);
  if (base + G4_SUPERPAGE_PAGES <= a->total_pages &&
      a->state[base + 0] == G4_PG_FREE && a->state[base + 1] == G4_PG_FREE &&
      a->state[base + 2] == G4_PG_FREE && a->state[base + 3] == G4_PG_FREE) {
    int idx[G4_SUPERPAGE_PAGES];
    int found = 0;
    for (int i = a->free_sub_n - 1; i >= 0 && found < G4_SUPERPAGE_PAGES - 1; i--) {
      int32_t v = a->free_sub[i];
      if (v >= base && v < base + G4_SUPERPAGE_PAGES && v != p) {
        idx[found++] = i;
      }
    }
    if (found == G4_SUPERPAGE_PAGES - 1) {
      // idx[] is strictly descending, so swap-pop preserves remaining indices!
      for (int k = 0; k < found; k++) {
        a->free_sub[idx[k]] = a->free_sub[--a->free_sub_n];
      }
      a->free_super[a->free_super_n++] = base;
      return;
    }
  }
  a->free_sub[a->free_sub_n++] = p;
}

static inline int g4_pgalloc_grow_slab(G4PageAlloc* a, CUstream st, size_t reserve_bytes) {
  if (a->n_slabs >= a->max_slabs) return -1;
  size_t fv = 0, tv = 0;
  if (cuMemGetInfo(&fv, &tv) == CUDA_SUCCESS) {
    if (fv < a->slab_bytes + reserve_bytes) return -1;
  }
  CUdeviceptr ptr = 0;
  if (cuMemAlloc(&ptr, a->slab_bytes) != CUDA_SUCCESS || ptr == 0) return -1;
  int si = a->n_slabs;
  a->slabs[si] = ptr;
  a->h_slab_addrs[si] = (uint64_t)ptr;
  if (cuMemcpyHtoDAsync(a->d_slabs + (uint64_t)si * sizeof(uint64_t),
                        &a->h_slab_addrs[si], sizeof(uint64_t), st) != CUDA_SUCCESS) {
    cuMemFree(ptr);
    a->slabs[si] = 0;
    a->h_slab_addrs[si] = 0;
    return -1;
  }
  int base_p = si * a->pages_per_slab;
  a->n_slabs++;
  a->total_pages = a->n_slabs * a->pages_per_slab;
  for (int off = 0; off < a->pages_per_slab; off += G4_SUPERPAGE_PAGES) {
    int p0 = base_p + off;
    for (int k = 0; k < G4_SUPERPAGE_PAGES; k++) {
      a->state[p0 + k] = G4_PG_FREE;
      a->refcount[p0 + k] = 0;
    }
    a->free_super[a->free_super_n++] = p0;
  }
  return 0;
}

static inline void g4_pgalloc_retire(G4PageAlloc* a, int32_t p, uint64_t epoch) {
  if (p < 0 || p >= a->total_pages) return;
  a->state[p] = G4_PG_RETIRED;
  a->refcount[p] = 0;
  if (a->live_pages > 0) a->live_pages--;
  if (a->retired_n < a->retired_cap) {
    a->retired[a->retired_n].phys_page = p;
    a->retired[a->retired_n].epoch = epoch;
    a->retired_n++;
  }
}

static inline void g4_pgalloc_drain_upto(G4PageAlloc* a, uint64_t done_epoch) {
  int keep = 0;
  for (int i = 0; i < a->retired_n; i++) {
    if (a->retired[i].epoch <= done_epoch) {
      g4_pgalloc_return_free(a, a->retired[i].phys_page);
      a->total_reclaimed++;
    } else {
      a->retired[keep++] = a->retired[i];
    }
  }
  a->retired_n = keep;
}

static inline int g4_paged_arm_fence(G4PagedPool* pool) {
  CUstream st = pool->rt->gc.stream;
  if (pool->fence_count >= G4_PAGED_MAX_RETIRE_EV) {
    G4RetireFence* oldest = &pool->fences[pool->fence_head];
    if (oldest->pending) {
      if (cuEventSynchronize(oldest->ev) != CUDA_SUCCESS) return -1;
      if (oldest->epoch > pool->completed_epoch) pool->completed_epoch = oldest->epoch;
      oldest->pending = 0;
    }
    pool->fence_head = (pool->fence_head + 1) % G4_PAGED_MAX_RETIRE_EV;
    pool->fence_count--;
    g4_pgalloc_drain_upto(&pool->swa, pool->completed_epoch);
    g4_pgalloc_drain_upto(&pool->glob, pool->completed_epoch);
  }
  G4RetireFence* f = &pool->fences[pool->fence_tail];
  if (cuEventRecord(f->ev, st) != CUDA_SUCCESS) return -1;
  f->epoch = pool->cur_epoch;
  f->pending = 1;
  pool->fence_tail = (pool->fence_tail + 1) % G4_PAGED_MAX_RETIRE_EV;
  pool->fence_count++;
  pool->cur_epoch++;
  return 0;
}

static inline int g4_paged_drain_retired(G4PagedPool* pool, int sync_one) {
  while (pool->fence_count > 0) {
    G4RetireFence* f = &pool->fences[pool->fence_head];
    CUresult rc = cuEventQuery(f->ev);
    if (rc == CUDA_SUCCESS) {
      if (f->epoch > pool->completed_epoch) pool->completed_epoch = f->epoch;
      f->pending = 0;
      pool->fence_head = (pool->fence_head + 1) % G4_PAGED_MAX_RETIRE_EV;
      pool->fence_count--;
    } else if (sync_one) {
      if (cuEventSynchronize(f->ev) != CUDA_SUCCESS) return -1;
      if (f->epoch > pool->completed_epoch) pool->completed_epoch = f->epoch;
      f->pending = 0;
      pool->fence_head = (pool->fence_head + 1) % G4_PAGED_MAX_RETIRE_EV;
      pool->fence_count--;
      sync_one = 0;
    } else {
      break;
    }
  }
  g4_pgalloc_drain_upto(&pool->swa, pool->completed_epoch);
  g4_pgalloc_drain_upto(&pool->glob, pool->completed_epoch);
  return 0;
}

static inline int32_t g4_paged_alloc_subpage(G4PagedPool* pool, G4PageAlloc* a) {
  if (a->free_sub_n == 0 && a->free_super_n == 0) {
    (void)g4_paged_drain_retired(pool, 0);
  }
  if (a->free_sub_n == 0 && a->free_super_n == 0 && a->retired_n > 0) {
    if (pool->fence_count == 0) (void)g4_paged_arm_fence(pool);
    (void)g4_paged_drain_retired(pool, 1);
  }
  if (a->free_sub_n == 0 && a->free_super_n == 0) {
    if (g4_pgalloc_grow_slab(a, pool->rt->gc.stream, pool->vram_reserve_bytes) != 0) return -1;
  }
  int32_t p = -1;
  if (a->free_sub_n > 0) {
    p = a->free_sub[--a->free_sub_n];
  } else if (a->free_super_n > 0) {
    // Split 1 free 64-tok superpage into 4 subpages
    int32_t base = a->free_super[--a->free_super_n];
    p = base;
    for (int k = G4_SUPERPAGE_PAGES - 1; k >= 1; k--) {
      a->free_sub[a->free_sub_n++] = base + k;
    }
  } else {
    return -1;
  }
  a->state[p] = G4_PG_IN_USE;
  a->refcount[p] = 1;
  a->live_pages++;
  a->total_sub_allocs++;
  return p;
}

static inline int g4_paged_alloc_superpage(G4PagedPool* pool, G4PageAlloc* a, int32_t out_pages[4]) {
  if (a->free_super_n == 0) (void)g4_paged_drain_retired(pool, 0);
  if (a->free_super_n == 0 && a->retired_n >= G4_SUPERPAGE_PAGES) {
    if (pool->fence_count == 0) (void)g4_paged_arm_fence(pool);
    (void)g4_paged_drain_retired(pool, 1);
  }
  if (a->free_super_n > 0) {
    int32_t base = a->free_super[--a->free_super_n];
    for (int k = 0; k < G4_SUPERPAGE_PAGES; k++) {
      int32_t p = base + k;
      a->state[p] = G4_PG_IN_USE;
      a->refcount[p] = 1;
      a->live_pages++;
      out_pages[k] = p;
    }
    a->total_super_allocs++;
    return 0;
  }
  // Fallback: allocate 4 individual subpages (growing a slab if needed)
  for (int k = 0; k < G4_SUPERPAGE_PAGES; k++) {
    out_pages[k] = g4_paged_alloc_subpage(pool, a);
    if (out_pages[k] < 0) {
      for (int j = 0; j < k; j++) {
        a->live_pages--;
        g4_pgalloc_return_free(a, out_pages[j]);
      }
      return -1;
    }
  }
  return 0;
}

static inline void g4_paged_decref(G4PagedPool* pool, G4PageAlloc* a, int32_t p, int* retired_any) {
  if (p < 0 || p >= a->total_pages) return;
  if (a->refcount[p] > 1) {
    a->refcount[p]--;
  } else if (a->refcount[p] == 1) {
    g4_pgalloc_retire(a, p, pool->cur_epoch);
    if (retired_any) *retired_any = 1;
  }
}

// ---- GPU Active Frame Switch & Callbacks Wired Into G4Runtime ---------------
static inline int g4_paged_set_gpu_active(G4PagedPool* pool, int slot) {
  if (!pool || slot < 0 || slot >= pool->max_frames || !pool->frames[slot].in_use) return -1;
  G4Runtime* rt = pool->rt;
  G4FrameRoot* f = &pool->frames[slot];
  uint64_t swa_pt = (uint64_t)f->d_swa_pt;
  uint64_t glob_pt = (uint64_t)f->d_glob_pt;
  int new_pos = f->pos;
  int fid = f->frame_id;
  int fgen = ++pool->gen_counter;
  void* args[] = { &rt->d_pos, &pool->d_active_swa_pt_ptr, &pool->d_active_glob_pt_ptr,
                   &rt->d_frame_meta, &swa_pt, &glob_pt, &new_pos, &fid, &fgen };
  if (g4_launch(rt->gc.fn_paged_set_active_frame, rt->gc.stream, 1, 1, 1, 32, 1, 1, args) != 0) return -1;
  pool->active_slot = slot;
  rt->pos = f->pos;
  rt->paged.d_cur_swa_pt = f->d_swa_pt;
  rt->paged.d_cur_glob_pt = f->d_glob_pt;
  return 0;
}

static inline int g4_paged_copy_page_gpu(G4PagedPool* pool, const G4PageAlloc* a,
                                         int32_t src_phys, int32_t dst_phys) {
  int page_u4s = (int)(a->page_bytes / 16u);
  unsigned gx = (unsigned)((page_u4s + 255) / 256);
  if (gx > 512u) gx = 512u;
  void* args[] = { (void*)&a->d_slabs, (void*)&a->slab_shift, (void*)&a->slab_mask,
                   &src_phys, &dst_phys, &page_u4s };
  return g4_launch(pool->rt->gc.fn_paged_copy_page_u4, pool->rt->gc.stream, gx, 1, 1, 256, 1, 1, args);
}

static inline int g4_paged_on_pre_write_cb(void* vpool, int pos0, int M) {
  G4PagedPool* pool = (G4PagedPool*)vpool;
  if (!pool || pool->active_slot < 0 || M <= 0) return -1;
  G4FrameRoot* f = &pool->frames[pool->active_slot];
  if (!f->in_use) return -1;
  int lp0 = pos0 >> G4_PAGE_SHIFT;
  int lp1 = (pos0 + M - 1) >> G4_PAGE_SHIFT;
  if (lp1 >= f->glob_pt_cap) return -1;

  int swa_changed = 0;
  int glob_changed_lo = lp1 + 1, glob_changed_hi = -1;
  int retired_any = 0;

  // Allocate/CoW SWA pages for [lp0 .. lp1]
  for (int lp = lp0; lp <= lp1; ) {
    int slot_idx = lp & G4_SWA_PT_MASK;
    int32_t cur = f->swa_page_ids[slot_idx];
    // Try coalesced 64-tok superpage allocation if 4 consecutive empty logical pages are needed!
    if (cur < 0 && lp + G4_SUPERPAGE_PAGES - 1 <= lp1) {
      int all_empty = 1;
      for (int k = 0; k < G4_SUPERPAGE_PAGES; k++) {
        if (f->swa_page_ids[(lp + k) & G4_SWA_PT_MASK] >= 0) { all_empty = 0; break; }
      }
      if (all_empty) {
        int32_t sp[4] = {-1, -1, -1, -1};
        if (g4_paged_alloc_superpage(pool, &pool->swa, sp) != 0) return -1;
        for (int k = 0; k < G4_SUPERPAGE_PAGES; k++) {
          f->swa_page_ids[(lp + k) & G4_SWA_PT_MASK] = sp[k];
        }
        if (f->n_extents < G4_PAGED_MAX_EXTENTS) {
          G4BranchExtent* ex = &f->extents[f->n_extents++];
          ex->abs_start = lp << G4_PAGE_SHIFT;
          ex->len = G4_SUPERPAGE_PAGES * G4_PAGE_TOK;
          ex->phys_page = sp[0];
          ex->phys_off = 0;
          ex->n_subpages = G4_SUPERPAGE_PAGES;
        }
        swa_changed = 1;
        lp += G4_SUPERPAGE_PAGES;
        continue;
      }
    }
    if (cur < 0) {
      int32_t np = g4_paged_alloc_subpage(pool, &pool->swa);
      if (np < 0) return -1;
      f->swa_page_ids[slot_idx] = np;
      swa_changed = 1;
    } else if (pool->swa.refcount[cur] > 1) {
      // TRUE CoW on shared partially-filled tail page (NEVER mutate parent page!)
      int32_t np = g4_paged_alloc_subpage(pool, &pool->swa);
      if (np < 0) return -1;
      if (g4_paged_copy_page_gpu(pool, &pool->swa, cur, np) != 0) {
        pool->swa.live_pages--;
        g4_pgalloc_return_free(&pool->swa, np);
        return -1;
      }
      g4_paged_decref(pool, &pool->swa, cur, &retired_any);
      f->swa_page_ids[slot_idx] = np;
      f->cow_copies++;
      f->cow_bytes += pool->swa.page_bytes;
      pool->total_cow_copies++;
      pool->total_cow_bytes += pool->swa.page_bytes;
      swa_changed = 1;
    }
    lp++;
  }

  // Allocate/CoW Global pages for [lp0 .. lp1]
  for (int lp = lp0; lp <= lp1; ) {
    int32_t cur = f->glob_page_ids[lp];
    if (cur < 0 && lp + G4_SUPERPAGE_PAGES - 1 <= lp1) {
      int all_empty = 1;
      for (int k = 0; k < G4_SUPERPAGE_PAGES; k++) {
        if (f->glob_page_ids[lp + k] >= 0) { all_empty = 0; break; }
      }
      if (all_empty) {
        int32_t sp[4] = {-1, -1, -1, -1};
        if (g4_paged_alloc_superpage(pool, &pool->glob, sp) != 0) return -1;
        for (int k = 0; k < G4_SUPERPAGE_PAGES; k++) f->glob_page_ids[lp + k] = sp[k];
        if (lp < glob_changed_lo) glob_changed_lo = lp;
        if (lp + G4_SUPERPAGE_PAGES - 1 > glob_changed_hi) glob_changed_hi = lp + G4_SUPERPAGE_PAGES - 1;
        lp += G4_SUPERPAGE_PAGES;
        continue;
      }
    }
    if (cur < 0) {
      int32_t np = g4_paged_alloc_subpage(pool, &pool->glob);
      if (np < 0) return -1;
      f->glob_page_ids[lp] = np;
      if (lp < glob_changed_lo) glob_changed_lo = lp;
      if (lp > glob_changed_hi) glob_changed_hi = lp;
    } else if (pool->glob.refcount[cur] > 1) {
      // TRUE CoW on shared global tail page!
      int32_t np = g4_paged_alloc_subpage(pool, &pool->glob);
      if (np < 0) return -1;
      if (g4_paged_copy_page_gpu(pool, &pool->glob, cur, np) != 0) {
        pool->glob.live_pages--;
        g4_pgalloc_return_free(&pool->glob, np);
        return -1;
      }
      g4_paged_decref(pool, &pool->glob, cur, &retired_any);
      f->glob_page_ids[lp] = np;
      f->cow_copies++;
      f->cow_bytes += pool->glob.page_bytes;
      pool->total_cow_copies++;
      pool->total_cow_bytes += pool->glob.page_bytes;
      if (lp < glob_changed_lo) glob_changed_lo = lp;
      if (lp > glob_changed_hi) glob_changed_hi = lp;
    }
    lp++;
  }

  CUstream st = pool->rt->gc.stream;
  if (swa_changed) {
    if (cuMemcpyHtoDAsync(f->d_swa_pt, f->swa_page_ids, sizeof(f->swa_page_ids), st) != CUDA_SUCCESS) {
      return -1;
    }
  }
  if (glob_changed_hi >= glob_changed_lo) {
    size_t off = (size_t)glob_changed_lo * sizeof(int32_t);
    size_t nb  = (size_t)(glob_changed_hi - glob_changed_lo + 1) * sizeof(int32_t);
    if (cuMemcpyHtoDAsync(f->d_glob_pt + off, f->glob_page_ids + glob_changed_lo, nb, st) != CUDA_SUCCESS) {
      return -1;
    }
  }
  if (retired_any) (void)g4_paged_arm_fence(pool);
  return 0;
}

static inline int g4_paged_on_post_write_cb(void* vpool, int new_pos) {
  G4PagedPool* pool = (G4PagedPool*)vpool;
  if (!pool || pool->active_slot < 0) return -1;
  G4FrameRoot* f = &pool->frames[pool->active_slot];
  if (!f->in_use) return -1;
  f->pos = new_pos;
  int hi_lp = (new_pos + G4_PAGE_TOK - 1) >> G4_PAGE_SHIFT;
  if (hi_lp > f->swa_hi_lp) f->swa_hi_lp = hi_lp;
  if (hi_lp > f->glob_n_pages) f->glob_n_pages = hi_lp;

  // Expire SWA pages outside active window [max(0, new_pos - W) .. new_pos)
  int W = pool->rt->meta.hp.sliding_window;
  int new_lo_lp = (W > 0 && new_pos > W) ? ((new_pos - W) >> G4_PAGE_SHIFT) : 0;
  int retired_any = 0;
  if (new_lo_lp > f->swa_lo_lp) {
    for (int lp = f->swa_lo_lp; lp < new_lo_lp; lp++) {
      int slot_idx = lp & G4_SWA_PT_MASK;
      int32_t phys = f->swa_page_ids[slot_idx];
      if (phys >= 0) {
        g4_paged_decref(pool, &pool->swa, phys, &retired_any);
        f->swa_page_ids[slot_idx] = -1;
      }
    }
    f->swa_lo_lp = new_lo_lp;
  }
  if (retired_any) {
    if (g4_paged_arm_fence(pool) != 0) return -1;
    (void)g4_paged_drain_retired(pool, 0);
  }
  return 0;
}

// ---- Public Pool & FrameRoot Lifecycle API ----------------------------------
static inline void g4_paged_pool_free(G4PagedPool* pool);

static inline int g4_paged_pool_init(G4PagedPool* pool, G4Runtime* rt, int max_frames,
                                     int prealloc_swa_slabs, int prealloc_glob_slabs,
                                     size_t vram_reserve_bytes) {
  if (!pool || !rt || rt->n_swa_layers <= 0 || rt->n_glob_layers <= 0) return -1;
  memset(pool, 0, sizeof *pool);
  pool->rt = rt;
  if (max_frames < 4) max_frames = 4;
  if (max_frames > G4_PAGED_MAX_FRAMES) max_frames = G4_PAGED_MAX_FRAMES;
  pool->max_frames = max_frames;
  pool->glob_pt_cap = (rt->ctx_cap + G4_PAGE_TOK - 1) >> G4_PAGE_SHIFT;
  if (pool->glob_pt_cap < 16) pool->glob_pt_cap = 16;
  pool->glob_folded = rt->fold_global_kv ? 1 : 0;
  pool->vram_reserve_bytes = vram_reserve_bytes;
  pool->active_slot = -1;
  pool->cur_epoch = 1;

  int swa_lp_u16s = G4_PAGE_TOK * (rt->swa_row_bytes / 2);
  int swa_pg_u16s = rt->n_swa_layers * 2 * swa_lp_u16s;
  size_t swa_pg_bytes = (size_t)swa_pg_u16s * 2u;

  int glob_bufs = pool->glob_folded ? 1 : 2;
  int glob_lp_u16s = G4_PAGE_TOK * (rt->glob_row_bytes / 2);
  int glob_pg_u16s = rt->n_glob_layers * glob_bufs * glob_lp_u16s;
  size_t glob_pg_bytes = (size_t)glob_pg_u16s * 2u;

  if (g4_pgalloc_init(&pool->swa, G4_SWA_SLAB_PAGES, G4_SWA_SLAB_SHIFT, G4_SWA_SLAB_MASK,
                      swa_pg_bytes, swa_pg_u16s, swa_lp_u16s) != 0 ||
      g4_pgalloc_init(&pool->glob, G4_GLOB_SLAB_PAGES, G4_GLOB_SLAB_SHIFT, G4_GLOB_SLAB_MASK,
                      glob_pg_bytes, glob_pg_u16s, glob_lp_u16s) != 0) {
    g4_paged_pool_free(pool);
    return -1;
  }

  for (int i = 0; i < G4_PAGED_MAX_RETIRE_EV; i++) {
    if (cuEventCreate(&pool->fences[i].ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
      g4_paged_pool_free(pool);
      return -1;
    }
  }

  // Allocate single contiguous GPU page-table arena (0 VMM rounding waste per FrameRoot!)
  size_t per_frame_swa_b  = (size_t)G4_SWA_PT_SLOTS * sizeof(int32_t);
  size_t per_frame_glob_b = ((size_t)pool->glob_pt_cap * sizeof(int32_t) + 15u) & ~15u;
  size_t per_frame_b = per_frame_swa_b + per_frame_glob_b;
  pool->pt_arena_bytes = (size_t)max_frames * per_frame_b;
  if (g4_dalloc(&pool->d_pt_arena, pool->pt_arena_bytes) != 0 ||
      g4_dalloc(&pool->d_active_swa_pt_ptr, 16) != 0 ||
      g4_dalloc(&pool->d_active_glob_pt_ptr, 16) != 0) {
    g4_paged_pool_free(pool);
    return -1;
  }

  pool->frames = (G4FrameRoot*)calloc((size_t)max_frames, sizeof(G4FrameRoot));
  if (!pool->frames) { g4_paged_pool_free(pool); return -1; }
  for (int i = 0; i < max_frames; i++) {
    G4FrameRoot* f = &pool->frames[i];
    f->glob_pt_cap = pool->glob_pt_cap;
    f->glob_page_ids = (int32_t*)malloc((size_t)pool->glob_pt_cap * sizeof(int32_t));
    if (!f->glob_page_ids) { g4_paged_pool_free(pool); return -1; }
    for (int k = 0; k < G4_SWA_PT_SLOTS; k++) f->swa_page_ids[k] = -1;
    for (int k = 0; k < pool->glob_pt_cap; k++) f->glob_page_ids[k] = -1;
    f->d_swa_pt  = pool->d_pt_arena + (uint64_t)i * (uint64_t)per_frame_b;
    f->d_glob_pt = f->d_swa_pt + (uint64_t)per_frame_swa_b;
  }

  for (int i = 0; i < prealloc_swa_slabs; i++) {
    if (g4_pgalloc_grow_slab(&pool->swa, rt->gc.stream, vram_reserve_bytes) != 0) {
      g4_paged_pool_free(pool);
      return -1;
    }
  }
  for (int i = 0; i < prealloc_glob_slabs; i++) {
    if (g4_pgalloc_grow_slab(&pool->glob, rt->gc.stream, vram_reserve_bytes) != 0) {
      g4_paged_pool_free(pool);
      return -1;
    }
  }

  // Attach hook to G4Runtime (invalidate any flat CUDA Graphs first!)
  g4_rt_free_graphs(rt);
  memset(&rt->paged, 0, sizeof rt->paged);
  rt->paged.enabled = 1;
  rt->paged.swa_slab_shift = pool->swa.slab_shift;
  rt->paged.swa_slab_mask  = pool->swa.slab_mask;
  rt->paged.swa_page_u16s  = pool->swa.page_u16s;
  rt->paged.swa_layer_page_u16s = pool->swa.layer_page_u16s;
  rt->paged.swa_pt_mask    = G4_SWA_PT_MASK;
  rt->paged.glob_slab_shift = pool->glob.slab_shift;
  rt->paged.glob_slab_mask  = pool->glob.slab_mask;
  rt->paged.glob_page_u16s  = pool->glob.page_u16s;
  rt->paged.glob_layer_page_u16s = pool->glob.layer_page_u16s;
  rt->paged.glob_folded     = pool->glob_folded;
  rt->paged.d_swa_slabs     = pool->swa.d_slabs;
  rt->paged.d_glob_slabs    = pool->glob.d_slabs;
  rt->paged.d_active_swa_pt_ptr  = pool->d_active_swa_pt_ptr;
  rt->paged.d_active_glob_pt_ptr = pool->d_active_glob_pt_ptr;
  rt->paged.on_pre_write    = g4_paged_on_pre_write_cb;
  rt->paged.on_post_write   = g4_paged_on_post_write_cb;
  rt->paged.pool            = pool;

  // Activate root Frame 0
  G4FrameRoot* f0 = &pool->frames[0];
  f0->in_use = 1;
  f0->frame_id = ++pool->next_frame_id;
  f0->parent_slot = -1;
  f0->generation = ++pool->gen_counter;
  pool->active_frame_count = 1;
  if (g4_paged_set_gpu_active(pool, 0) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    g4_paged_pool_free(pool);
    return -1;
  }
  return 0;
}

static inline void g4_paged_pool_free(G4PagedPool* pool) {
  if (!pool) return;
  if (pool->rt && pool->rt->gc.stream) {
    (void)cuStreamSynchronize(pool->rt->gc.stream);
    if (pool->rt->paged.pool == pool) {
      g4_rt_free_graphs(pool->rt);
      memset(&pool->rt->paged, 0, sizeof pool->rt->paged);
    }
  }
  for (int i = 0; i < G4_PAGED_MAX_RETIRE_EV; i++) {
    if (pool->fences[i].ev) {
      cuEventDestroy(pool->fences[i].ev);
      pool->fences[i].ev = NULL;
    }
  }
  if (pool->frames) {
    for (int i = 0; i < pool->max_frames; i++) free(pool->frames[i].glob_page_ids);
    free(pool->frames);
    pool->frames = NULL;
  }
  g4_dfree(&pool->d_pt_arena);
  g4_dfree(&pool->d_active_swa_pt_ptr);
  g4_dfree(&pool->d_active_glob_pt_ptr);
  g4_pgalloc_free(&pool->swa);
  g4_pgalloc_free(&pool->glob);
  memset(pool, 0, sizeof *pool);
}

static inline int g4_paged_find_free_slot(const G4PagedPool* pool) {
  for (int i = 0; i < pool->max_frames; i++) {
    if (!pool->frames[i].in_use) return i;
  }
  return -1;
}

static inline void g4_paged_release_frame_pages(G4PagedPool* pool, G4FrameRoot* f,
                                                uint64_t* out_recl_swa, uint64_t* out_recl_glob) {
  int retired_any = 0;
  uint64_t rswa = 0, rglob = 0;
  for (int k = 0; k < G4_SWA_PT_SLOTS; k++) {
    int32_t p = f->swa_page_ids[k];
    if (p >= 0) {
      if (pool->swa.refcount[p] == 1) rswa++;
      g4_paged_decref(pool, &pool->swa, p, &retired_any);
      f->swa_page_ids[k] = -1;
    }
  }
  for (int lp = 0; lp < f->glob_n_pages; lp++) {
    int32_t p = f->glob_page_ids[lp];
    if (p >= 0) {
      if (pool->glob.refcount[p] == 1) rglob++;
      g4_paged_decref(pool, &pool->glob, p, &retired_any);
      f->glob_page_ids[lp] = -1;
    }
  }
  f->pos = 0;
  f->swa_lo_lp = 0;
  f->swa_hi_lp = 0;
  f->glob_n_pages = 0;
  f->n_extents = 0;
  f->cow_copies = 0;
  f->cow_bytes = 0;
  if (retired_any) (void)g4_paged_arm_fence(pool);
  if (out_recl_swa) *out_recl_swa = rswa;
  if (out_recl_glob) *out_recl_glob = rglob;
}

static inline int g4_paged_reset(G4PagedPool* pool) {
  if (!pool || !pool->rt) return -1;
  for (int i = 0; i < pool->max_frames; i++) {
    if (pool->frames[i].in_use) {
      g4_paged_release_frame_pages(pool, &pool->frames[i], NULL, NULL);
      pool->frames[i].in_use = 0;
    }
  }
  pool->stack_depth = 0;
  pool->active_frame_count = 1;
  G4FrameRoot* f0 = &pool->frames[0];
  f0->in_use = 1;
  f0->frame_id = ++pool->next_frame_id;
  f0->parent_slot = -1;
  f0->generation = ++pool->gen_counter;
  f0->branch_start_pos = 0;
  if (g4_paged_set_gpu_active(pool, 0) != 0) return -1;
  if (cuStreamSynchronize(pool->rt->gc.stream) != CUDA_SUCCESS) return -1;
  (void)g4_paged_drain_retired(pool, 0);
  return 0;
}

// Zero-Copy Fork (0 B KV payload copied! Clones page table + refcount++!)
static inline int g4_paged_fork(G4PagedPool* pool, int src_slot, int* out_slot) {
  if (!pool || src_slot < 0 || src_slot >= pool->max_frames || !pool->frames[src_slot].in_use) return -1;
  int dst_slot = g4_paged_find_free_slot(pool);
  if (dst_slot < 0) return -1;
  const G4FrameRoot* src = &pool->frames[src_slot];
  G4FrameRoot* dst = &pool->frames[dst_slot];

  dst->in_use = 1;
  dst->frame_id = ++pool->next_frame_id;
  dst->parent_slot = src_slot;
  dst->generation = ++pool->gen_counter;
  dst->pos = src->pos;
  dst->swa_lo_lp = src->swa_lo_lp;
  dst->swa_hi_lp = src->swa_hi_lp;
  dst->glob_n_pages = src->glob_n_pages;
  dst->branch_start_pos = src->pos;
  dst->n_extents = 0;
  dst->cow_copies = 0;
  dst->cow_bytes = 0;

  memcpy(dst->swa_page_ids, src->swa_page_ids, sizeof(dst->swa_page_ids));
  for (int k = 0; k < G4_SWA_PT_SLOTS; k++) {
    int32_t p = dst->swa_page_ids[k];
    if (p >= 0) pool->swa.refcount[p]++;
  }
  if (src->glob_n_pages > 0) {
    memcpy(dst->glob_page_ids, src->glob_page_ids, (size_t)src->glob_n_pages * sizeof(int32_t));
    for (int lp = 0; lp < src->glob_n_pages; lp++) {
      int32_t p = dst->glob_page_ids[lp];
      if (p >= 0) pool->glob.refcount[p]++;
    }
  }
  // Ensure slots beyond glob_n_pages are -1
  for (int lp = src->glob_n_pages; lp < dst->glob_pt_cap; lp++) dst->glob_page_ids[lp] = -1;

  // Device-to-device copy of lightweight page tables (512 B + glob_n_pages*4 B; 0 B of KV payload!)
  CUstream st = pool->rt->gc.stream;
  if (cuMemcpyDtoDAsync(dst->d_swa_pt, src->d_swa_pt, sizeof(dst->swa_page_ids), st) != CUDA_SUCCESS) {
    g4_paged_release_frame_pages(pool, dst, NULL, NULL);
    dst->in_use = 0;
    return -1;
  }
  if (src->glob_n_pages > 0) {
    if (cuMemcpyDtoDAsync(dst->d_glob_pt, src->d_glob_pt,
                          (size_t)src->glob_n_pages * sizeof(int32_t), st) != CUDA_SUCCESS) {
      g4_paged_release_frame_pages(pool, dst, NULL, NULL);
      dst->in_use = 0;
      return -1;
    }
  }
  pool->active_frame_count++;
  if (out_slot) *out_slot = dst_slot;
  return 0;
}

static inline int g4_paged_switch_frame(G4PagedPool* pool, int target_slot) {
  if (!pool || target_slot < 0 || target_slot >= pool->max_frames || !pool->frames[target_slot].in_use) return -1;
  if (g4_paged_set_gpu_active(pool, target_slot) != 0) return -1;
  pool->total_switches++;
  return 0;
}

static inline int g4_paged_destroy_frame(G4PagedPool* pool, int slot,
                                         uint64_t* out_recl_swa, uint64_t* out_recl_glob) {
  if (!pool || slot < 0 || slot >= pool->max_frames || !pool->frames[slot].in_use) return -1;
  if (slot == pool->active_slot) return -1; // cannot destroy currently active frame
  g4_paged_release_frame_pages(pool, &pool->frames[slot], out_recl_swa, out_recl_glob);
  pool->frames[slot].in_use = 0;
  if (pool->active_frame_count > 0) pool->active_frame_count--;
  (void)g4_paged_drain_retired(pool, 0);
  return 0;
}

// Zero-Copy PUSH: freezes current frame on stack, forks & activates child (0 B KV copied!)
static inline int g4_paged_push(G4PagedPool* pool, int* out_child_slot) {
  if (!pool || pool->active_slot < 0 || pool->stack_depth >= G4_PAGED_MAX_STACK) return -1;
  int parent_slot = pool->active_slot;
  int child_slot = -1;
  if (g4_paged_fork(pool, parent_slot, &child_slot) != 0) return -1;
  pool->stack[pool->stack_depth++] = parent_slot;
  if (g4_paged_set_gpu_active(pool, child_slot) != 0) {
    pool->stack_depth--;
    (void)g4_paged_destroy_frame(pool, child_slot, NULL, NULL);
    return -1;
  }
  pool->total_pushes++;
  if (out_child_slot) *out_child_slot = child_slot;
  return 0;
}

// Zero-Copy POP: reclaims child-only pages, restores parent FrameRoot pointer + pos on GPU (0 B copied!)
static inline int g4_paged_pop(G4PagedPool* pool, uint64_t* out_recl_swa, uint64_t* out_recl_glob) {
  if (!pool || pool->stack_depth <= 0) return -1;
  int child_slot = pool->active_slot;
  int parent_slot = pool->stack[--pool->stack_depth];
  if (g4_paged_set_gpu_active(pool, parent_slot) != 0) return -1;
  if (child_slot >= 0 && child_slot != parent_slot) {
    g4_paged_release_frame_pages(pool, &pool->frames[child_slot], out_recl_swa, out_recl_glob);
    pool->frames[child_slot].in_use = 0;
    if (pool->active_frame_count > 0) pool->active_frame_count--;
    (void)g4_paged_drain_retired(pool, 0);
  }
  pool->total_pops++;
  return 0;
}

// COMMIT: discards parent frame on stack (reclaiming parent-only pages), keeps active child!
static inline int g4_paged_commit(G4PagedPool* pool) {
  if (!pool || pool->stack_depth <= 0) return -1;
  int parent_slot = pool->stack[--pool->stack_depth];
  if (parent_slot >= 0 && parent_slot != pool->active_slot && pool->frames[parent_slot].in_use) {
    g4_paged_release_frame_pages(pool, &pool->frames[parent_slot], NULL, NULL);
    pool->frames[parent_slot].in_use = 0;
    if (pool->active_frame_count > 0) pool->active_frame_count--;
    (void)g4_paged_drain_retired(pool, 0);
  }
  return 0;
}

// ---- Cold Q8_0 Compaction Helpers -------------------------------------------
static inline size_t g4_paged_q8_page_bytes(const G4PageAlloc* a) {
  return ((size_t)a->page_u16s / 32u) * 34u;
}

static inline int g4_paged_pack_q8_0(G4PagedPool* pool, const G4PageAlloc* a,
                                     CUdeviceptr d_phys_pages, int n_pages, CUdeviceptr d_dst_q8) {
  if (!pool || !a || n_pages <= 0) return -1;
  int page_blocks = a->page_u16s / 32;
  int tot_blocks = n_pages * page_blocks;
  unsigned gx = (unsigned)((tot_blocks + 7) / 8);
  if (gx > 4096u) gx = 4096u;
  void* args[] = { (void*)&a->d_slabs, (void*)&a->slab_shift, (void*)&a->slab_mask,
                   &d_phys_pages, &n_pages, &page_blocks, &d_dst_q8 };
  return g4_launch(pool->rt->gc.fn_paged_pack_q8_0_pages, pool->rt->gc.stream, gx, 1, 1, 256, 1, 1, args);
}

static inline int g4_paged_unpack_q8_0(G4PagedPool* pool, const G4PageAlloc* a,
                                       CUdeviceptr d_src_q8, CUdeviceptr d_phys_pages, int n_pages) {
  if (!pool || !a || n_pages <= 0) return -1;
  int page_blocks = a->page_u16s / 32;
  int tot_blocks = n_pages * page_blocks;
  unsigned gx = (unsigned)((tot_blocks + 7) / 8);
  if (gx > 4096u) gx = 4096u;
  void* args[] = { &d_src_q8, (void*)&a->d_slabs, (void*)&a->slab_shift, (void*)&a->slab_mask,
                   &d_phys_pages, &n_pages, &page_blocks };
  return g4_launch(pool->rt->gc.fn_paged_unpack_q8_0_pages, pool->rt->gc.stream, gx, 1, 1, 256, 1, 1, args);
}

static inline void g4_paged_get_stats(const G4PagedPool* pool, G4PagedStats* out) {
  memset(out, 0, sizeof *out);
  if (!pool) return;
  out->swa_slabs = pool->swa.n_slabs;
  out->swa_total_pages = pool->swa.total_pages;
  out->swa_live_pages = pool->swa.live_pages;
  out->swa_free_pages = g4_pgalloc_free_count(&pool->swa);
  out->swa_retired_pages = pool->swa.retired_n;
  out->swa_slab_bytes = (size_t)pool->swa.n_slabs * pool->swa.slab_bytes;
  out->swa_live_bytes = (size_t)pool->swa.live_pages * pool->swa.page_bytes;
  out->glob_slabs = pool->glob.n_slabs;
  out->glob_total_pages = pool->glob.total_pages;
  out->glob_live_pages = pool->glob.live_pages;
  out->glob_free_pages = g4_pgalloc_free_count(&pool->glob);
  out->glob_retired_pages = pool->glob.retired_n;
  out->glob_slab_bytes = (size_t)pool->glob.n_slabs * pool->glob.slab_bytes;
  out->glob_live_bytes = (size_t)pool->glob.live_pages * pool->glob.page_bytes;
  out->pt_arena_bytes = pool->pt_arena_bytes;
  out->active_frames = pool->active_frame_count;
  out->stack_depth = pool->stack_depth;
  out->total_cow_copies = pool->total_cow_copies;
  out->total_cow_bytes = pool->total_cow_bytes;
  out->swa_super_allocs = pool->swa.total_super_allocs;
  out->swa_sub_allocs = pool->swa.total_sub_allocs;
  out->glob_super_allocs = pool->glob.total_super_allocs;
  out->glob_sub_allocs = pool->glob.total_sub_allocs;
  out->swa_reclaimed = pool->swa.total_reclaimed;
  out->glob_reclaimed = pool->glob.total_reclaimed;
}

#endif // LLB_GEMMA4_PAGED_H
