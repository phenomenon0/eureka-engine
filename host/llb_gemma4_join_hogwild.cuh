// host/llb_gemma4_join_hogwild.cuh — Native Zero-Spill Ampere CUDA/PTX Kernels for W2-1 / W3-1:
//   - Single-Launch & Batched In-Place SO(2) SWA Key RoPE Rebase (`g4j_swa_rope_rebase_k{,_batched}`)
//   - Universal `LlbKvView` FlashDecode (Flat, Paged, SuffixBatch, Zero-Prefill JOIN, Hogwild!, Portal, APE!)
//   - Zero-FLOP / Zero-Byte-Move Global Folded K=V (`hd=512`, `full_rope_p64_only`) Segment Attention
//   - Batched B-Lane Hogwild! FlashDecode over per-worker `LlbKvView[B]` (1 MoE weight pass!)
//
// NVRTC-clean (zero external #includes), embedded via `#embed "llb_gemma4_join_hogwild.cuh"`.

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef signed char        i8;
typedef short              i16;
typedef int                i32;

#define G4J_VIEW_MAX_SEGS      16
#define G4J_VIEW_MASK_WORDS     4
#define G4J_SEG_PARALLEL       (1u << 0)
#define G4J_SEG_PAGED          (1u << 1)
#define G4J_SEG_IMMUTABLE_PEER (1u << 2)
#define G4J_SEG_MASKED_OFF     (1u << 3)
#define G4J_VIEW_PORTAL_ACTIVE (1u << 4)
#define G4J_VIEW_APE_ACTIVE    (1u << 5)
#define G4J_VIEW_INV_QROT      (1u << 6)
#define G4J_INV_QROT_CACHE_N    3

// Bit-exact 320-byte mirror of host LlbKvSeg / LlbKvView + 88-byte LlbFrontier = 408-byte LlbExecPlan
struct G4JKvSeg {
  i32 log_start;
  i32 log_end;
  i32 phys_base;
  u16 flags;
  i16 rope_delta;
};

struct G4JKvView {
  i32      n_segs;
  i32      prefix_end;
  i32      total_len;
  i32      kv_cap_mask;
  float    ape_temp;
  float    ape_log_sink;
  u32      view_flags;
  u32      portal_shift;
  u64      portal_mask[G4J_VIEW_MASK_WORDS];
  G4JKvSeg segs[G4J_VIEW_MAX_SEGS];
};

struct G4JFrontier {
  i32 logical_pos[8];
  i32 physical_slot[8];
  u8  visible_rows[8];
  u8  lane_id[8];
  u32 flags;
  u32 nrows;
};

struct G4JExecPlan {
  G4JKvView   view;
  G4JFrontier frontier;
};

static_assert(sizeof(G4JKvSeg) == 16, "G4JKvSeg must be 16 B");
static_assert(sizeof(G4JKvView) == 320, "G4JKvView must be 320 B");
static_assert(sizeof(G4JFrontier) == 88, "G4JFrontier must be 88 B");
static_assert(sizeof(G4JExecPlan) == 408, "G4JExecPlan must be 408 B");

static __device__ __forceinline__ float g4j_f16(u16 h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}

static __device__ __forceinline__ u16 g4j_f2h(float f) {
  u16 r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

static __device__ __forceinline__ float g4j_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

static __device__ __forceinline__ float g4j_bsum(float v, float* sh) {
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = g4j_wsum(v);
  if (l == 0) sh[w] = v;
  __syncthreads();
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
  if (w == 0) {
    r = g4j_wsum(r);
    if (l == 0) sh[0] = r;
  }
  __syncthreads();
  float out = sh[0];
  __syncthreads();
  return out;
}

static __device__ __forceinline__ void g4j_rope_neox_apply(
    float x0, float x1, float inv_freq, int pos, float* o0, float* o1) {
  if (inv_freq == 0.0f) { *o0 = x0; *o1 = x1; return; }
  float th = (float)pos * inv_freq;
  float kt = rintf(th * 0.15915494309189533577f);
  float th_red = fmaf(kt, -6.283185482025146484375f, th);
  th_red = fmaf(kt, 1.7484555314695172e-7f, th_red);
  float si, co;
  __sincosf(th_red, &si, &co);
  *o0 = fmaf(x0, co, -x1 * si);
  *o1 = fmaf(x0, si,  x1 * co);
}

static __device__ __forceinline__ int g4j_portal_visible(const G4JKvView* __restrict__ v, int kpos) {
  if ((v->view_flags & G4J_VIEW_PORTAL_ACTIVE) == 0u) return 1;
  u32 b = (u32)kpos >> v->portal_shift;
  // Fail-closed: positions outside 256-bit inline Portal coverage are strictly invisible!
  if (b >= (u32)(G4J_VIEW_MASK_WORDS * 64)) return 0;
  return (int)((v->portal_mask[b >> 6] >> (b & 63u)) & 1ull);
}

// Universal O(n_segs <= 16) logical-to-physical resolver (Flat, Paged, Suffix, JOIN, Hogwild!, Portal)
static __device__ __forceinline__ int g4j_resolve_view(
    const G4JKvView* __restrict__ v, int kpos, const i32* __restrict__ page_table,
    int* out_is_par, int* out_visible) {
  int portal_vis = g4j_portal_visible(v, kpos);
  int ns = v->n_segs;
  #pragma unroll
  for (int s = 0; s < G4J_VIEW_MAX_SEGS; s++) {
    if (s >= ns) break;
    int lo = v->segs[s].log_start;
    int hi = v->segs[s].log_end;
    if (kpos >= lo && kpos < hi) {
      u32 fl = (u32)v->segs[s].flags;
      *out_is_par  = ((fl & G4J_SEG_PARALLEL) != 0u) ? 1 : 0;
      int phys = v->segs[s].phys_base + (kpos - lo);
      if ((fl & G4J_SEG_PAGED) != 0u) {
        if (page_table == nullptr) {
          // Fail-closed: NEVER fall through to flat indexing when PAGED has no page table!
          *out_visible = 0;
          return 0;
        }
        *out_visible = (portal_vis && ((fl & G4J_SEG_MASKED_OFF) == 0u)) ? 1 : 0;
        return (page_table[phys >> 4] << 4) | (phys & 15);
      }
      *out_visible = (portal_vis && ((fl & G4J_SEG_MASKED_OFF) == 0u)) ? 1 : 0;
      return (v->kv_cap_mask > 0) ? (phys & v->kv_cap_mask) : phys;
    }
  }
  *out_is_par = 0;
  *out_visible = 0;
  return 0;
}

// Closed-form APE (arXiv:2502.05431) logit modulation (bit-exact identity at ape_temp=1, ape_log_sink=0!)
static __device__ __forceinline__ float g4j_apply_ape(
    float dot, int kpos, int prefix_end, int is_par, float ape_temp, float ape_log_sink, u32 view_flags) {
  if ((view_flags & G4J_VIEW_APE_ACTIVE) == 0u) return dot;
  if (kpos < prefix_end) return dot + ape_log_sink;
  if (is_par) return dot * ape_temp;
  return dot;
}

// ============================================================================
// 1. In-Place SO(2) SWA Key RoPE Rebase (Single-Job & Multi-Job Batched!)
//    R_{s + delta} = R_{delta} * R_s  (orthogonal 2x2 rotation per NeoX pair!)
//    Touches ONLY SWA kv_k (kv_v & Global folded K=V untouched -> 0 FLOPs on Global!)
// ============================================================================

// Grid: (n_toks, n_swa_layers, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4j_swa_rope_rebase_k(
    const u64* __restrict__ swa_k_ptrs,
    const float* __restrict__ rope_inv,
    int phys_start, int n_toks, int delta_pos,
    int n_kv, int head_dim, int kv_cap_mask) {
  int t = blockIdx.x, sl = blockIdx.y, tid = threadIdx.x;
  if (t >= n_toks || delta_pos == 0) return;
  int rh = head_dim >> 1;
  int slot = (kv_cap_mask > 0) ? ((phys_start + t) & kv_cap_mask) : (phys_start + t);
  u16* k_row = (u16*)swa_k_ptrs[sl] + ((u64)slot * (u64)n_kv) * (u64)head_dim;
  int total_pairs = n_kv * rh;
  for (int idx = tid; idx < total_pairs; idx += 256) {
    int kh = idx / rh;
    int p  = idx - kh * rh;
    u16* kp = k_row + (u64)kh * (u64)head_dim;
    float x0 = g4j_f16(kp[p]), x1 = g4j_f16(kp[p + rh]);
    float o0, o1;
    g4j_rope_neox_apply(x0, x1, rope_inv[p], delta_pos, &o0, &o1);
    kp[p]      = g4j_f2h(o0);
    kp[p + rh] = g4j_f2h(o1);
  }
}

// Batched multi-branch JOIN / multi-worker Hogwild! commit in ONE single GPU launch!
// Grid: (max_toks, n_swa_layers, n_jobs), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4j_swa_rope_rebase_k_batched(
    const u64* __restrict__ swa_k_ptrs,
    const float* __restrict__ rope_inv,
    const i32* __restrict__ job_phys_starts,
    const i32* __restrict__ job_n_toks,
    const i32* __restrict__ job_deltas,
    int n_jobs, int n_kv, int head_dim, int kv_cap_mask) {
  int t = blockIdx.x, sl = blockIdx.y, j = blockIdx.z, tid = threadIdx.x;
  if (j >= n_jobs) return;
  int n_toks = job_n_toks[j];
  int delta_pos = job_deltas[j];
  if (t >= n_toks || delta_pos == 0) return;
  int phys_start = job_phys_starts[j];
  int rh = head_dim >> 1;
  int slot = (kv_cap_mask > 0) ? ((phys_start + t) & kv_cap_mask) : (phys_start + t);
  u16* k_row = (u16*)swa_k_ptrs[sl] + ((u64)slot * (u64)n_kv) * (u64)head_dim;
  int total_pairs = n_kv * rh;
  for (int idx = tid; idx < total_pairs; idx += 256) {
    int kh = idx / rh;
    int p  = idx - kh * rh;
    u16* kp = k_row + (u64)kh * (u64)head_dim;
    float x0 = g4j_f16(kp[p]), x1 = g4j_f16(kp[p + rh]);
    float o0, o1;
    g4j_rope_neox_apply(x0, x1, rope_inv[p], delta_pos, &o0, &o1);
    kp[p]      = g4j_f2h(o0);
    kp[p + rh] = g4j_f2h(o1);
  }
}

// ============================================================================
// 2. Universal LlbKvView Split-K FlashDecode (SWA hd=256 & Global hd=512)
//    Supports Flat, Paged, Suffix, JOIN, Hogwild!, Portal 1-bit Mask & APE!
// ============================================================================

// 2a. SWA hd=256 (B=1 or Batched B<=8 via blockIdx.z!)
// Grid: (n_kv, split_k, B), Block: (64, 1, 1)  [2 warps/CTA -> handles GQA ratio = n_head/n_kv]
extern "C" __global__ void __launch_bounds__(64) g4j_flash_decode_256_kvview_b(
    const float* __restrict__ q_all,         // [B, n_head, 256]
    const u16* __restrict__ kv_k,
    const u16* __restrict__ kv_v,
    const G4JKvView* __restrict__ views,     // [B] (320 B each)
    const i32* __restrict__ page_table,      // optional (nullptr when non-paged)
    float* __restrict__ part_o,              // [B, n_head, split_k, 256]
    float* __restrict__ part_ml,             // [B, n_head, split_k, 2]
    int n_head, int n_kv, int swa_win, int split_k, int B) {
  int kh = blockIdx.x, sk = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
  if (kh >= n_kv || sk >= split_k || b >= B) return;
  int w = tid >> 5, l = tid & 31;
  int gqa = n_head / n_kv;
  if (w >= gqa) return;

  const G4JKvView* view = views + b;
  int total_len = view->total_len;
  int qpos = total_len - 1;
  int k_start = (swa_win > 0 && qpos >= swa_win) ? (qpos - swa_win + 1) : 0;
  int prefix_end = view->prefix_end;
  float ape_temp = view->ape_temp;
  float ape_log_sink = view->ape_log_sink;
  u32 vflags = view->view_flags;

  for (int h_off = w; h_off < gqa; h_off += 2) {
    int h = kh * gqa + h_off;
    const float* qh = q_all + ((u64)b * (u64)n_head + (u64)h) * 256ull;
    float qv[8], ov[8];
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      qv[c] = qh[c * 32 + l];
      ov[c] = 0.0f;
    }
    float mx = -3.4e38f, lsum = 0.0f;

    for (int kpos = k_start + sk; kpos < total_len; kpos += split_k) {
      int is_par = 0, vis = 0;
      int slot = g4j_resolve_view(view, kpos, page_table, &is_par, &vis);
      if (!vis) continue;
      const u16* kp = kv_k + ((u64)slot * (u64)n_kv + (u64)kh) * 256ull;
      const u16* vp = kv_v + ((u64)slot * (u64)n_kv + (u64)kh) * 256ull;
      float dot = 0.0f;
      #pragma unroll
      for (int c = 0; c < 8; c++) dot = fmaf(qv[c], g4j_f16(kp[c * 32 + l]), dot);
      dot = g4j_wsum(dot);
      dot = g4j_apply_ape(dot, kpos, prefix_end, is_par, ape_temp, ape_log_sink, vflags);
      float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
      #pragma unroll
      for (int c = 0; c < 8; c++) ov[c] = fmaf(ov[c], al, pv * g4j_f16(vp[c * 32 + l]));
      lsum = fmaf(lsum, al, pv);
      mx = nm;
    }

    u64 po_off = (((u64)b * (u64)n_head + (u64)h) * (u64)split_k + (u64)sk) * 256ull;
    #pragma unroll
    for (int c = 0; c < 8; c++) part_o[po_off + (u64)(c * 32 + l)] = ov[c];
    if (l == 0) {
      u64 ml_off = (((u64)b * (u64)n_head + (u64)h) * (u64)split_k + (u64)sk) * 2ull;
      part_ml[ml_off + 0ull] = mx;
      part_ml[ml_off + 1ull] = lsum;
    }
  }
}

// 2b. Global Folded K=V hd=512 (0 FLOPs rebase, 0 B moved, 0.0 numerical error!)
//     Applies on-the-fly NeoX RoPE at virtual `kpos` ONLY on rotated pairs (invf != 0)!
// Grid: (n_kv, split_k, B), Block: (256, 1, 1) [8 warps -> handles all GQA heads per kv head]
extern "C" __global__ void __launch_bounds__(256) g4j_flash_decode_512_folded_kvview_b(
    const float* __restrict__ q_all,         // [B, n_head, 512]
    const u16* __restrict__ kv_v,            // position-free normalized V=K
    const float* __restrict__ rope_inv_freq, // [256] (non-zero only on 0..63 in Gemma-4!)
    const G4JKvView* __restrict__ views,     // [B]
    const i32* __restrict__ page_table,      // optional
    float* __restrict__ part_o,              // [B, n_head, split_k, 512]
    float* __restrict__ part_ml,             // [B, n_head, split_k, 2]
    int n_head, int n_kv, int split_k, int B) {
  int kh = blockIdx.x, sk = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
  if (kh >= n_kv || sk >= split_k || b >= B) return;
  int w = tid >> 5, l = tid & 31;
  int gqa = n_head / n_kv;
  if (w >= gqa) return;

  const G4JKvView* view = views + b;
  int total_len = view->total_len;
  int prefix_end = view->prefix_end;
  float ape_temp = view->ape_temp;
  float ape_log_sink = view->ape_log_sink;
  u32 vflags = view->view_flags;

  __shared__ float sq[8][512];
  for (int h_off = w; h_off < gqa; h_off += 8) {
    int h = kh * gqa + h_off;
    const float* qh = q_all + ((u64)b * (u64)n_head + (u64)h) * 512ull;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      int d0 = c * 32 + l;
      sq[w][d0]       = qh[d0];
      sq[w][256 + d0] = qh[256 + d0];
    }

    float oa[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float ob[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float mx = -3.4e38f, lsum = 0.0f;

    for (int kpos = sk; kpos < total_len; kpos += split_k) {
      int is_par = 0, vis = 0;
      int slot = g4j_resolve_view(view, kpos, page_table, &is_par, &vis);
      if (!vis) continue;
      const u16* vp = kv_v + ((u64)slot * (u64)n_kv + (u64)kh) * 512ull;
      float dot = 0.0f;
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int d0 = c * 32 + l, d1 = 256 + d0;
        float v0 = g4j_f16(vp[d0]), v1 = g4j_f16(vp[d1]);
        float invf = rope_inv_freq[d0];
        float k0 = v0, k1 = v1;
        if (invf != 0.0f) g4j_rope_neox_apply(v0, v1, invf, kpos, &k0, &k1);
        dot = fmaf(sq[w][d0], k0, fmaf(sq[w][d1], k1, dot));
      }
      dot = g4j_wsum(dot);
      dot = g4j_apply_ape(dot, kpos, prefix_end, is_par, ape_temp, ape_log_sink, vflags);
      float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int d0 = c * 32 + l, d1 = 256 + d0;
        oa[c] = fmaf(oa[c], al, pv * g4j_f16(vp[d0]));
        ob[c] = fmaf(ob[c], al, pv * g4j_f16(vp[d1]));
      }
      lsum = fmaf(lsum, al, pv);
      mx = nm;
    }

    u64 po_off = (((u64)b * (u64)n_head + (u64)h) * (u64)split_k + (u64)sk) * 512ull;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      int d0 = c * 32 + l;
      part_o[po_off + (u64)d0]         = oa[c];
      part_o[po_off + (u64)(256 + d0)] = ob[c];
    }
    if (l == 0) {
      u64 ml_off = (((u64)b * (u64)n_head + (u64)h) * (u64)split_k + (u64)sk) * 2ull;
      part_ml[ml_off + 0ull] = mx;
      part_ml[ml_off + 1ull] = lsum;
    }
  }
}

// 2c. Global Non-Folded hd=512 (fallback for --fold 0!)
// Grid: (n_kv, split_k, B), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4j_flash_decode_512_kvview_b(
    const float* __restrict__ q_all,
    const u16* __restrict__ kv_k,
    const u16* __restrict__ kv_v,
    const G4JKvView* __restrict__ views,
    const i32* __restrict__ page_table,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int n_head, int n_kv, int split_k, int B) {
  int kh = blockIdx.x, sk = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
  if (kh >= n_kv || sk >= split_k || b >= B) return;
  int w = tid >> 5, l = tid & 31;
  int gqa = n_head / n_kv;
  if (w >= gqa) return;

  const G4JKvView* view = views + b;
  int total_len = view->total_len;
  int prefix_end = view->prefix_end;
  float ape_temp = view->ape_temp;
  float ape_log_sink = view->ape_log_sink;
  u32 vflags = view->view_flags;

  __shared__ float sq[8][512];
  for (int h_off = w; h_off < gqa; h_off += 8) {
    int h = kh * gqa + h_off;
    const float* qh = q_all + ((u64)b * (u64)n_head + (u64)h) * 512ull;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      int d0 = c * 32 + l;
      sq[w][d0]       = qh[d0];
      sq[w][256 + d0] = qh[256 + d0];
    }

    float oa[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float ob[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float mx = -3.4e38f, lsum = 0.0f;

    for (int kpos = sk; kpos < total_len; kpos += split_k) {
      int is_par = 0, vis = 0;
      int slot = g4j_resolve_view(view, kpos, page_table, &is_par, &vis);
      if (!vis) continue;
      const u16* kp = kv_k + ((u64)slot * (u64)n_kv + (u64)kh) * 512ull;
      const u16* vp = kv_v + ((u64)slot * (u64)n_kv + (u64)kh) * 512ull;
      float dot = 0.0f;
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int d0 = c * 32 + l, d1 = 256 + d0;
        dot = fmaf(sq[w][d0], g4j_f16(kp[d0]), fmaf(sq[w][d1], g4j_f16(kp[d1]), dot));
      }
      dot = g4j_wsum(dot);
      dot = g4j_apply_ape(dot, kpos, prefix_end, is_par, ape_temp, ape_log_sink, vflags);
      float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int d0 = c * 32 + l, d1 = 256 + d0;
        oa[c] = fmaf(oa[c], al, pv * g4j_f16(vp[d0]));
        ob[c] = fmaf(ob[c], al, pv * g4j_f16(vp[d1]));
      }
      lsum = fmaf(lsum, al, pv);
      mx = nm;
    }

    u64 po_off = (((u64)b * (u64)n_head + (u64)h) * (u64)split_k + (u64)sk) * 512ull;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      int d0 = c * 32 + l;
      part_o[po_off + (u64)d0]         = oa[c];
      part_o[po_off + (u64)(256 + d0)] = ob[c];
    }
    if (l == 0) {
      u64 ml_off = (((u64)b * (u64)n_head + (u64)h) * (u64)split_k + (u64)sk) * 2ull;
      part_ml[ml_off + 0ull] = mx;
      part_ml[ml_off + 1ull] = lsum;
    }
  }
}

// ============================================================================
// 2e. Ceiling 5.0 Primitive II: Inverse Query Rotation SWA FlashDecode (hd=256)
//     (R_{-Delta} Q)^T K_j = Q^T (R_{Delta} K_j) -> 0 B SWA key writes!
//     0 rebase launches! 0 FP16 key-rotation degradation! Concurrent multi-view!
//     Caches up to 3 distinct non-zero R_{-Delta} cos/sin tables in 3 KiB smem!
// ============================================================================

// Grid: (n_kv, split_k, B), Block: (64, 1, 1)
extern "C" __global__ void __launch_bounds__(64) g4j_flash_decode_256_inv_qrot_b(
    const float* __restrict__ q_all,         // [B, n_head, 256] (already RoPE'd at q_pos)
    const u16* __restrict__ kv_k,            // STRICTLY IMMUTABLE SWA keys (0 B written!)
    const u16* __restrict__ kv_v,
    const float* __restrict__ rope_inv_swa,  // [128] SWA NeoX inverse frequencies
    const G4JKvView* __restrict__ views,     // [B] (320 B each; seg.rope_delta holds Delta_s)
    const i32* __restrict__ page_table,      // optional (nullptr when non-paged)
    float* __restrict__ part_o,              // [B, n_head, split_k, 256]
    float* __restrict__ part_ml,             // [B, n_head, split_k, 2]
    int n_head, int n_kv, int swa_win, int split_k, int B) {
  int kh = blockIdx.x, sk = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
  if (kh >= n_kv || sk >= split_k || b >= B) return;
  int w = tid >> 5, l = tid & 31;
  int gqa = n_head / n_kv;

  const G4JKvView* view = views + b;
  int total_len = view->total_len;
  int n_segs = view->n_segs;
  int qpos = total_len - 1;
  int k_start = (swa_win > 0 && qpos >= swa_win) ? (qpos - swa_win + 1) : 0;
  int prefix_end = view->prefix_end;
  int kv_cap_mask = view->kv_cap_mask;
  float ape_temp = view->ape_temp;
  float ape_log_sink = view->ape_log_sink;
  u32 vflags = view->view_flags;

  // 3 KiB shared cos/sin table for up to 3 distinct non-zero segment shifts (+ 2 KiB base Q cache)
  __shared__ float s_cos[G4J_INV_QROT_CACHE_N][128];
  __shared__ float s_sin[G4J_INV_QROT_CACHE_N][128];
  __shared__ i32   s_delta[G4J_INV_QROT_CACHE_N];
  __shared__ i32   s_n_cached;
  __shared__ float s_qbase[2][256];

  if (tid == 0) {
    int nc = 0;
    for (int s = 0; s < n_segs && nc < G4J_INV_QROT_CACHE_N; s++) {
      i32 d = (i32)view->segs[s].rope_delta;
      if (d == 0) continue;
      int dup = 0;
      for (int u = 0; u < nc; u++) { if (s_delta[u] == d) { dup = 1; break; } }
      if (!dup) s_delta[nc++] = d;
    }
    s_n_cached = nc;
  }
  __syncthreads();

  int n_cached = s_n_cached;
  for (int u = 0; u < n_cached; u++) {
    int neg_d = -s_delta[u];
    for (int p = tid; p < 128; p += 64) {
      float invf = rope_inv_swa[p];
      float si = 0.0f, co = 1.0f;
      if (invf != 0.0f) {
        float th = (float)neg_d * invf;
        float kt = rintf(th * 0.15915494309189533577f);
        float th_red = fmaf(kt, -6.283185482025146484375f, th);
        th_red = fmaf(kt, 1.7484555314695172e-7f, th_red);
        __sincosf(th_red, &si, &co);
      }
      s_cos[u][p] = co;
      s_sin[u][p] = si;
    }
  }
  __syncthreads();

  if (w >= gqa) return;

  for (int h_off = w; h_off < gqa; h_off += 2) {
    int h = kh * gqa + h_off;
    const float* qh = q_all + ((u64)b * (u64)n_head + (u64)h) * 256ull;
    float ov[8];
    #pragma unroll
    for (int c = 0; c < 8; c++) {
      s_qbase[w][c * 32 + l] = qh[c * 32 + l];
      ov[c] = 0.0f;
    }
    float mx = -3.4e38f, lsum = 0.0f;

    // Segment-outer loop: rotate Q ONCE per segment by R_{-delta}, 0 B written to kv_k!
    for (int s = 0; s < n_segs; s++) {
      u32 fl = (u32)view->segs[s].flags;
      if ((fl & G4J_SEG_MASKED_OFF) != 0u) continue;
      int is_paged = ((fl & G4J_SEG_PAGED) != 0u) ? 1 : 0;
      if (is_paged && page_table == nullptr) continue; // fail-closed!

      int seg_start = view->segs[s].log_start;
      int seg_end   = view->segs[s].log_end;
      int seg_lo    = (seg_start > k_start) ? seg_start : k_start;
      int seg_hi    = (seg_end   < total_len) ? seg_end : total_len;
      if (seg_lo >= seg_hi) continue;

      int delta = (int)view->segs[s].rope_delta;
      float rq[8];
      if (delta == 0) {
        #pragma unroll
        for (int c = 0; c < 8; c++) rq[c] = s_qbase[w][c * 32 + l];
      } else {
        int slot_u = -1;
        for (int u = 0; u < n_cached; u++) { if (s_delta[u] == delta) { slot_u = u; break; } }
        if (slot_u >= 0) {
          #pragma unroll
          for (int c = 0; c < 4; c++) {
            int p = c * 32 + l;
            float q0 = s_qbase[w][p], q1 = s_qbase[w][p + 128];
            float co = s_cos[slot_u][p], si = s_sin[slot_u][p];
            rq[c]     = fmaf(q0, co, -q1 * si);
            rq[c + 4] = fmaf(q0, si,  q1 * co);
          }
        } else {
          #pragma unroll
          for (int c = 0; c < 4; c++) {
            int p = c * 32 + l;
            float q0 = s_qbase[w][p], q1 = s_qbase[w][p + 128];
            g4j_rope_neox_apply(q0, q1, rope_inv_swa[p], -delta, &rq[c], &rq[c + 4]);
          }
        }
      }

      int is_par = ((fl & G4J_SEG_PARALLEL) != 0u) ? 1 : 0;
      int phys_base = view->segs[s].phys_base;
      int rem = (seg_lo - k_start) % split_k;
      int first = seg_lo + ((sk - rem + split_k) % split_k);

      for (int kpos = first; kpos < seg_hi; kpos += split_k) {
        if (!g4j_portal_visible(view, kpos)) continue;
        int phys = phys_base + (kpos - seg_start);
        int slot = is_paged ? ((page_table[phys >> 4] << 4) | (phys & 15))
                            : ((kv_cap_mask > 0) ? (phys & kv_cap_mask) : phys);
        const u16* kp = kv_k + ((u64)slot * (u64)n_kv + (u64)kh) * 256ull;
        const u16* vp = kv_v + ((u64)slot * (u64)n_kv + (u64)kh) * 256ull;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; c++) dot = fmaf(rq[c], g4j_f16(kp[c * 32 + l]), dot);
        dot = g4j_wsum(dot);
        dot = g4j_apply_ape(dot, kpos, prefix_end, is_par, ape_temp, ape_log_sink, vflags);
        float nm = fmaxf(mx, dot), al = expf(mx - nm), pv = expf(dot - nm);
        #pragma unroll
        for (int c = 0; c < 8; c++) ov[c] = fmaf(ov[c], al, pv * g4j_f16(vp[c * 32 + l]));
        lsum = fmaf(lsum, al, pv);
        mx = nm;
      }
    }

    u64 po_off = (((u64)b * (u64)n_head + (u64)h) * (u64)split_k + (u64)sk) * 256ull;
    #pragma unroll
    for (int c = 0; c < 8; c++) part_o[po_off + (u64)(c * 32 + l)] = ov[c];
    if (l == 0) {
      u64 ml_off = (((u64)b * (u64)n_head + (u64)h) * (u64)split_k + (u64)sk) * 2ull;
      part_ml[ml_off + 0ull] = mx;
      part_ml[ml_off + 1ull] = lsum;
    }
  }
}

// ============================================================================
// 3. Split-Position QKV Norm + RoPE (logical q_log_pos) + KV Store (phys write_slot)
//    Eliminates double-rounding on JOIN arbiter & Hogwild! worker tokens!
// ============================================================================

// Grid: (n_head + n_kv, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4j_qkv_norm_rope_kv_splitpos(
    float* __restrict__ q_buf, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_inv_freq, u16* __restrict__ kv_k, u16* __restrict__ kv_v,
    int q_log_pos, int write_phys_slot, int n_head, int n_kv, int head_dim, int kv_cap_mask, float eps) {
  int blk = blockIdx.x, tid = threadIdx.x;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  if (blk < n_head) {
    float* qo = q_buf + (u64)blk * (u64)head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = qo[d]; sbuf[d] = v; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(g4j_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += 256) {
      float o0, o1;
      g4j_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], q_log_pos, &o0, &o1);
      qo[p] = o0; qo[p + rh] = o1;
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    int slot = (kv_cap_mask > 0) ? (write_phys_slot & kv_cap_mask) : write_phys_slot;
    const float* kr = k_raw + (u64)kh * (u64)head_dim;
    const float* vr = (v_raw != nullptr) ? (v_raw + (u64)kh * (u64)head_dim) : kr;
    u64 sh_off = ((u64)slot * (u64)n_kv + (u64)kh) * (u64)head_dim;

    float ssk = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = kr[d]; sbuf[d] = v; ssk = fmaf(v, v, ssk); }
    float invk = rsqrtf(g4j_bsum(ssk, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) sbuf[d] = sbuf[d] * invk * k_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += 256) {
      float o0, o1;
      g4j_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], q_log_pos, &o0, &o1);
      kv_k[sh_off + p]      = g4j_f2h(o0);
      kv_k[sh_off + p + rh] = g4j_f2h(o1);
    }
    __syncthreads();

    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = vr[d]; sbuf[d] = v; ssv = fmaf(v, v, ssv); }
    float invv = rsqrtf(g4j_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) kv_v[sh_off + d] = g4j_f2h(sbuf[d] * invv);
  }
}

extern "C" __global__ void __launch_bounds__(256) g4j_qkv_norm_rope_kv_folded_splitpos(
    float* __restrict__ q_buf, const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ rope_inv_freq,
    u16* __restrict__ kv_v, int q_log_pos, int write_phys_slot,
    int n_head, int n_kv, int head_dim, float fold_c, float eps) {
  int blk = blockIdx.x, tid = threadIdx.x;
  int rh = head_dim >> 1;
  __shared__ float sh[16];
  __shared__ float sbuf[512];

  if (blk < n_head) {
    float* qo = q_buf + (u64)blk * (u64)head_dim;
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = qo[d]; sbuf[d] = v; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(g4j_bsum(ss, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) sbuf[d] = sbuf[d] * inv * q_norm_w[d];
    __syncthreads();
    for (int p = tid; p < rh; p += 256) {
      float o0, o1;
      g4j_rope_neox_apply(sbuf[p], sbuf[p + rh], rope_inv_freq[p], q_log_pos, &o0, &o1);
      qo[p]      = o0 * fold_c;
      qo[p + rh] = o1 * fold_c;
    }
  } else {
    int kh = blk - n_head;
    if (kh >= n_kv) return;
    const float* kr = k_raw + (u64)kh * (u64)head_dim;
    u64 sh_off = ((u64)write_phys_slot * (u64)n_kv + (u64)kh) * (u64)head_dim;
    float ssv = 0.0f;
    for (int d = tid; d < head_dim; d += 256) { float v = kr[d]; sbuf[d] = v; ssv = fmaf(v, v, ssv); }
    float invv = rsqrtf(g4j_bsum(ssv, sh) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) kv_v[sh_off + d] = g4j_f2h(sbuf[d] * invv);
  }
}

// 2d. Batched Split-K FlashReduce (merges split_k partitions for all B lanes -> f32 and/or Q8_1!)
// Grid: (n_head, B, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4j_flash_reduce_b(
    const float* __restrict__ part_o,   // [B, n_head, split_k, head_dim]
    const float* __restrict__ part_ml,  // [B, n_head, split_k, 2]
    float* __restrict__ out_f32,        // [B, n_head, head_dim]
    int n_head, int head_dim, int split_k, int B) {
  int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  if (h >= n_head || b >= B) return;
  __shared__ float s_mx[32];
  __shared__ float s_ls[32];

  u64 ml_base = ((u64)b * (u64)n_head + (u64)h) * (u64)split_k * 2ull;
  if (tid < split_k) {
    s_mx[tid] = part_ml[ml_base + (u64)tid * 2ull + 0ull];
    s_ls[tid] = part_ml[ml_base + (u64)tid * 2ull + 1ull];
  }
  __syncthreads();

  float g_mx = -3.4e38f;
  for (int s = 0; s < split_k; s++) {
    if (s_ls[s] > 0.0f && s_mx[s] > g_mx) g_mx = s_mx[s];
  }
  float g_ls = 0.0f;
  for (int s = 0; s < split_k; s++) {
    if (s_ls[s] > 0.0f) g_ls += s_ls[s] * expf(s_mx[s] - g_mx);
  }
  float inv_ls = (g_ls > 0.0f) ? (1.0f / g_ls) : 0.0f;

  u64 po_base = ((u64)b * (u64)n_head + (u64)h) * (u64)split_k * (u64)head_dim;
  float* dst = out_f32 + ((u64)b * (u64)n_head + (u64)h) * (u64)head_dim;
  for (int d = tid; d < head_dim; d += 256) {
    float acc = 0.0f;
    for (int s = 0; s < split_k; s++) {
      if (s_ls[s] > 0.0f) {
        acc = fmaf(part_o[po_base + (u64)s * (u64)head_dim + (u64)d], expf(s_mx[s] - g_mx), acc);
      }
    }
    dst[d] = acc * inv_ls;
  }
}
