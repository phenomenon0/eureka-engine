// tests/test_v21_unb_kernels.cu — Standalone OOM-proof CUDA & 4-tool compute-sanitizer
// certification harness for Engine V2.1 Unbounded Per-Lane Circular SWA Rings.
//
// Directly #includes production host/llb_gemma4_mtp.cuh and tests ALL FOUR V2.1 kernels:
//   1. g4s_qkv_norm_rope_kv_suffix_unb
//   2. g4s_flash_decode_256_suffix_le4_unb  (B = 1, 2, 3, 4)
//   3. g4s_flash_decode_256_suffix_gt4_unb  (B = 5, 6, 7, 8)
//   4. g4s_promote_swa_kv_unb               (winner = 0..7, accepted < W and accepted > W)
//   +  g4s_flash_reduce_q8_batch
//
// Memory footprint: < 160 MiB VRAM / < 180 MiB host RAM -> safe under ALL FOUR NVIDIA
// compute-sanitizer tools (memcheck, initcheck, synccheck, racecheck) on a 30 GiB host!

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../host/llb_gemma4_mtp.cuh"

#define CK(call)                                                                     \
  do {                                                                               \
    cudaError_t _e = (call);                                                         \
    if (_e != cudaSuccess) {                                                         \
      fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e,                      \
              cudaGetErrorString(_e), __FILE__, __LINE__);                           \
      return 1;                                                                      \
    }                                                                                \
  } while (0)

static inline float det_val(uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ULL;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebULL;
  seed = seed ^ (seed >> 31);
  // Bounded small values in [-0.25, +0.25] so FP16 round-trip + exp() stay well-conditioned
  double u = (double)(seed & 0xffffffULL) / (double)0xffffffULL;
  return (float)((u - 0.5) * 0.5);
}

static inline u16 host_f2h(float f) {
  __half h = __float2half_rn(f);
  u16 out;
  memcpy(&out, &h, sizeof(out));
  return out;
}

static inline float host_h2f(u16 bits) {
  __half h;
  memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

static void cpu_swa_oracle_fp64(
    const float* h_q, const u16* h_canon_k, const u16* h_canon_v,
    const u16* h_unb_k, const u16* h_unb_v,
    int B, int n_head, int n_kv, int head_dim,
    int root_pos, int step, int swa_win, int swa_mask, int canon_mask,
    uint32_t live_mask, float* out_ref) {
  int qpos = root_pos + step;
  int k_start = (qpos >= swa_win) ? (qpos - swa_win + 1) : 0;
  for (int m = 0; m < B; m++) {
    int live = (int)((live_mask >> (unsigned)m) & 1u);
    for (int h = 0; h < n_head; h++) {
      float* dst = out_ref + ((size_t)m * n_head + h) * head_dim;
      if (!live) {
        memset(dst, 0, (size_t)head_dim * sizeof(float));
        continue;
      }
      int kh = h / 2;
      const float* qv = h_q + ((size_t)m * n_head + h) * head_dim;
      double mx = -1e300;
      static double scores[1024];
      int n_k = qpos - k_start + 1;
      for (int idx = 0; idx < n_k; idx++) {
        int kpos = k_start + idx;
        const u16* kp = NULL;
        if (kpos < root_pos) {
          int slot = kpos & canon_mask;
          kp = h_canon_k + ((size_t)slot * n_kv + kh) * head_dim;
        } else {
          int slot = m * swa_win + (kpos & swa_mask);
          kp = h_unb_k + ((size_t)slot * n_kv + kh) * head_dim;
        }
        double dot = 0.0;
        for (int d = 0; d < head_dim; d++) dot += (double)qv[d] * (double)host_h2f(kp[d]);
        scores[idx] = dot;
        if (dot > mx) mx = dot;
      }
      double acc[256];
      memset(acc, 0, sizeof(acc));
      double lsum = 0.0;
      for (int idx = 0; idx < n_k; idx++) {
        int kpos = k_start + idx;
        const u16* vp = NULL;
        if (kpos < root_pos) {
          int slot = kpos & canon_mask;
          vp = h_canon_v + ((size_t)slot * n_kv + kh) * head_dim;
        } else {
          int slot = m * swa_win + (kpos & swa_mask);
          vp = h_unb_v + ((size_t)slot * n_kv + kh) * head_dim;
        }
        double w = exp(scores[idx] - mx);
        lsum += w;
        for (int d = 0; d < head_dim; d++) acc[d] += w * (double)host_h2f(vp[d]);
      }
      double inv = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
      for (int d = 0; d < head_dim; d++) dst[d] = (float)(acc[d] * inv);
    }
  }
}

int main(void) {
  const int n_head = 16;
  const int n_kv = 8;
  const int head_dim = 256;
  const int swa_win = 1024;
  const int swa_mask = 1023;
  const int canon_cap = 2048;
  const int canon_mask = 2047;
  const int split_k = 16;
  const int b_max = 8;
  const int root_pos = 1315; // > swa_win, wraps canonical 2048 ring cleanly
  const u16 k_qnan_f16 = 0x7e00u;

  const size_t row_elems = (size_t)n_kv * head_dim;
  const size_t canon_elems = (size_t)canon_cap * row_elems;
  const size_t unb1_elems = (size_t)b_max * swa_win * row_elems;

  float* h_q = (float*)malloc((size_t)b_max * n_head * head_dim * sizeof(float));
  float* h_out = (float*)malloc((size_t)b_max * n_head * head_dim * sizeof(float));
  float* h_ref = (float*)malloc((size_t)b_max * n_head * head_dim * sizeof(float));
  u16* h_canon_k = (u16*)malloc(canon_elems * sizeof(u16));
  u16* h_canon_v = (u16*)malloc(canon_elems * sizeof(u16));
  u16* h_unb_k = (u16*)malloc(unb1_elems * sizeof(u16));
  u16* h_unb_v = (u16*)malloc(unb1_elems * sizeof(u16));
  if (!h_q || !h_out || !h_ref || !h_canon_k || !h_canon_v || !h_unb_k || !h_unb_v) {
    fprintf(stderr, "Host OOM\n");
    return 1;
  }

  float *d_q = NULL, *d_part_o = NULL, *d_part_ml = NULL, *d_out_f32 = NULL;
  float *d_k_raw = NULL, *d_v_raw = NULL, *d_qn = NULL, *d_kn = NULL, *d_rope = NULL;
  u16 *d_canon_k = NULL, *d_canon_v = NULL, *d_unb_k = NULL, *d_unb_v = NULL;
  i32* d_meta = NULL;

  CK(cudaMalloc(&d_q, (size_t)b_max * n_head * head_dim * sizeof(float)));
  CK(cudaMalloc(&d_out_f32, (size_t)b_max * n_head * head_dim * sizeof(float)));
  CK(cudaMalloc(&d_part_o, (size_t)b_max * n_head * split_k * head_dim * sizeof(float)));
  CK(cudaMalloc(&d_part_ml, (size_t)b_max * n_head * split_k * 2u * sizeof(float)));
  CK(cudaMalloc(&d_canon_k, canon_elems * sizeof(u16)));
  CK(cudaMalloc(&d_canon_v, canon_elems * sizeof(u16)));
  CK(cudaMalloc(&d_unb_k, unb1_elems * sizeof(u16)));
  CK(cudaMalloc(&d_unb_v, unb1_elems * sizeof(u16)));
  CK(cudaMalloc(&d_meta, 8u * sizeof(i32)));
  CK(cudaMalloc(&d_k_raw, (size_t)b_max * row_elems * sizeof(float)));
  CK(cudaMalloc(&d_v_raw, (size_t)b_max * row_elems * sizeof(float)));
  CK(cudaMalloc(&d_qn, (size_t)head_dim * sizeof(float)));
  CK(cudaMalloc(&d_kn, (size_t)head_dim * sizeof(float)));
  CK(cudaMalloc(&d_rope, (size_t)(head_dim / 2) * sizeof(float)));

  // 1. Test g4s_qkv_norm_rope_kv_suffix_unb across step=0, 1023, 1024, 1025 with retired lanes!
  {
    float h_qn[256], h_kn[256], h_rope[128];
    for (int d = 0; d < head_dim; d++) { h_qn[d] = 1.0f; h_kn[d] = 1.0f; }
    for (int d = 0; d < head_dim / 2; d++) h_rope[d] = powf(10000.0f, -2.0f * (float)d / (float)head_dim);
    CK(cudaMemcpy(d_qn, h_qn, sizeof(h_qn), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kn, h_kn, sizeof(h_kn), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rope, h_rope, sizeof(h_rope), cudaMemcpyHostToDevice));

    float* h_kr = (float*)malloc((size_t)b_max * row_elems * sizeof(float));
    float* h_vr = (float*)malloc((size_t)b_max * row_elems * sizeof(float));
    for (size_t i = 0; i < (size_t)b_max * n_head * head_dim; i++) h_q[i] = det_val(1000ULL + i);
    for (size_t i = 0; i < (size_t)b_max * row_elems; i++) {
      h_kr[i] = det_val(500000ULL + i);
      h_vr[i] = det_val(900000ULL + i);
    }
    CK(cudaMemcpy(d_q, h_q, (size_t)b_max * n_head * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k_raw, h_kr, (size_t)b_max * row_elems * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v_raw, h_vr, (size_t)b_max * row_elems * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_unb_k, 0, unb1_elems * sizeof(u16)));
    CK(cudaMemset(d_unb_v, 0, unb1_elems * sizeof(u16)));

    const int qkv_steps[4] = {0, 1023, 1024, 1025};
    for (int si = 0; si < 4; si++) {
      int stp = qkv_steps[si];
      i32 meta[5] = {root_pos, 4096, stp, root_pos + stp, (si >= 2) ? 0x55 : 0xff};
      CK(cudaMemcpy(d_meta, meta, 5u * sizeof(i32), cudaMemcpyHostToDevice));
      dim3 grid((unsigned)(n_head + n_kv), (unsigned)b_max, 1);
      g4s_qkv_norm_rope_kv_suffix_unb<<<grid, 256>>>(
          d_q, d_k_raw, d_v_raw, d_qn, d_kn, d_rope, d_unb_k, d_unb_v,
          d_meta, b_max, n_head, n_kv, head_dim, swa_win, swa_mask, 1e-6f);
      CK(cudaGetLastError());
    }
    CK(cudaDeviceSynchronize());
    // Verify slot (root_pos + 1025) & 1023 matches exact Gemma-4 parameter-free V-RMSNorm on live lanes!
    CK(cudaMemcpy(h_unb_v, d_unb_v, unb1_elems * sizeof(u16), cudaMemcpyDeviceToHost));
    int target_slot = (root_pos + 1025) & swa_mask;
    for (int m = 0; m < b_max; m += 2) {
      const float* vr0 = h_vr + (size_t)m * row_elems; // kh = 0
      double ssv = 0.0;
      for (int d = 0; d < head_dim; d++) ssv += (double)vr0[d] * (double)vr0[d];
      double invv = 1.0 / sqrt(ssv / (double)head_dim + 1e-6);
      float got = host_h2f(h_unb_v[((size_t)m * swa_win + target_slot) * row_elems + 17]);
      float exp = (float)(vr0[17] * invv);
      if (fabsf(got - exp) > 2e-3f) {
        fprintf(stderr, "FAIL qkv_unb lane=%d got=%f exp=%f\n", m, got, exp);
        return 1;
      }
    }
    free(h_kr);
    free(h_vr);
  }

  // 2. Test BOTH g4s_flash_decode_256_suffix_le4_unb (B=1..4) AND gt4_unb (B=5..8)
  //    across all wrap boundaries (step=0, 511, 1023, 1024, 1025, 1030) with FP16 qNaN
  //    poisoning of ALL unused canonical slots, unwritten private slots & retired lanes!
  const int test_steps[6] = {0, 511, 1023, 1024, 1025, 1030};
  double worst_err = 0.0;
  int total_cases = 0;

  for (size_t i = 0; i < (size_t)b_max * n_head * head_dim; i++) h_q[i] = det_val(7770000ULL + i);
  CK(cudaMemcpy(d_q, h_q, (size_t)b_max * n_head * head_dim * sizeof(float), cudaMemcpyHostToDevice));

  for (int si = 0; si < 6; si++) {
    int stp = test_steps[si];
    int qpos = root_pos + stp;
    int k_start = (qpos >= swa_win) ? (qpos - swa_win + 1) : 0;

    // Poison ALL canonical & private KV entries with FP16 qNaN first!
    for (size_t i = 0; i < canon_elems; i++) { h_canon_k[i] = k_qnan_f16; h_canon_v[i] = k_qnan_f16; }
    for (size_t i = 0; i < unb1_elems; i++) { h_unb_k[i] = k_qnan_f16; h_unb_v[i] = k_qnan_f16; }

    // Populate strictly the valid causal canonical range [k_start, min(qpos, root_pos-1)]
    int p_end = (qpos + 1 < root_pos) ? (qpos + 1) : root_pos;
    for (int kpos = k_start; kpos < p_end; kpos++) {
      int slot = kpos & canon_mask;
      u16* ck = h_canon_k + (size_t)slot * row_elems;
      u16* cv = h_canon_v + (size_t)slot * row_elems;
      for (size_t j = 0; j < row_elems; j++) {
        ck[j] = host_f2h(det_val(10000000ULL + (uint64_t)kpos * 4099ULL + j));
        cv[j] = host_f2h(det_val(20000000ULL + (uint64_t)kpos * 4099ULL + j));
      }
    }

    // Staggered lane retirement at step >= 1024 (retired lanes stay poisoned with FP16 qNaN!)
    uint32_t full_live_mask = (stp >= 1024) ? 0x5bu : 0xffu; // lanes 2,5,7 retired post-wrap!
    int priv_beg = (k_start > root_pos) ? k_start : root_pos;
    for (int m = 0; m < b_max; m++) {
      if (!((full_live_mask >> (unsigned)m) & 1u)) continue; // keep retired lane 100% NaN-poisoned!
      for (int kpos = priv_beg; kpos <= qpos; kpos++) {
        int slot = m * swa_win + (kpos & swa_mask);
        u16* uk = h_unb_k + (size_t)slot * row_elems;
        u16* uv = h_unb_v + (size_t)slot * row_elems;
        for (size_t j = 0; j < row_elems; j++) {
          uk[j] = host_f2h(det_val(30000000ULL + (uint64_t)m * 1000003ULL + (uint64_t)kpos * 4099ULL + j));
          uv[j] = host_f2h(det_val(40000000ULL + (uint64_t)m * 1000003ULL + (uint64_t)kpos * 4099ULL + j));
        }
      }
    }

    CK(cudaMemcpy(d_canon_k, h_canon_k, canon_elems * sizeof(u16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_canon_v, h_canon_v, canon_elems * sizeof(u16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_unb_k, h_unb_k, unb1_elems * sizeof(u16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_unb_v, h_unb_v, unb1_elems * sizeof(u16), cudaMemcpyHostToDevice));

    for (int B = 1; B <= 8; B++) {
      uint32_t lm = full_live_mask & ((1u << (unsigned)B) - 1u);
      i32 meta[5] = {root_pos, 4096, stp, qpos, (i32)lm};
      CK(cudaMemcpy(d_meta, meta, 5u * sizeof(i32), cudaMemcpyHostToDevice));
      CK(cudaMemset(d_out_f32, 0, (size_t)B * n_head * head_dim * sizeof(float)));

      dim3 grid((unsigned)n_kv, (unsigned)split_k, 1);
      if (B <= 4) {
        g4s_flash_decode_256_suffix_le4_unb<<<grid, (unsigned)(64 * B)>>>(
            d_q, d_canon_k, d_canon_v, d_unb_k, d_unb_v,
            d_part_o, d_part_ml, d_meta, B, n_head, n_kv,
            swa_win, swa_mask, canon_mask, split_k);
      } else {
        g4s_flash_decode_256_suffix_gt4_unb<<<grid, 256>>>(
            d_q, d_canon_k, d_canon_v, d_unb_k, d_unb_v,
            d_part_o, d_part_ml, d_meta, B, n_head, n_kv,
            swa_win, swa_mask, canon_mask, split_k);
      }
      CK(cudaGetLastError());

      dim3 rgrid((unsigned)n_head, (unsigned)B, 1);
      g4s_flash_reduce_q8_batch<<<rgrid, 256>>>(
          d_part_o, d_part_ml, d_out_f32, NULL, B, n_head, head_dim, split_k);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());

      CK(cudaMemcpy(h_out, d_out_f32, (size_t)B * n_head * head_dim * sizeof(float), cudaMemcpyDeviceToHost));
      cpu_swa_oracle_fp64(h_q, h_canon_k, h_canon_v, h_unb_k, h_unb_v,
                          B, n_head, n_kv, head_dim, root_pos, stp, swa_win, swa_mask, canon_mask, lm, h_ref);

      for (int m = 0; m < B; m++) {
        int live = (int)((lm >> (unsigned)m) & 1u);
        for (int i = 0; i < n_head * head_dim; i++) {
          float g = h_out[(size_t)m * n_head * head_dim + i];
          float r = h_ref[(size_t)m * n_head * head_dim + i];
          if (!isfinite(g)) {
            fprintf(stderr, "FAIL non-finite output B=%d step=%d lane=%d live=%d idx=%d g=%f\n",
                    B, stp, m, live, i, g);
            return 1;
          }
          if (live) {
            double err = fabs((double)g - (double)r);
            if (err > worst_err) worst_err = err;
            if (err > 1e-3) {
              fprintf(stderr, "FAIL oracle mismatch B=%d step=%d lane=%d idx=%d got=%f ref=%f err=%.6f\n",
                      B, stp, m, i, g, r, err);
              return 1;
            }
          }
        }
      }
      total_cases++;
    }
  }

  // 3. Test g4s_promote_swa_kv_unb across ALL 8 winners (0..7) for BOTH accepted=37 (< W)
  //    and accepted=1031 (> W), proving exact copy AND preservation of untouched P-W history!
  {
    const int n_swa = 1;
    u64 h_ck_ptrs[1] = {(u64)d_canon_k};
    u64 h_cv_ptrs[1] = {(u64)d_canon_v};
    u64 *d_ck_ptrs = NULL, *d_cv_ptrs = NULL;
    CK(cudaMalloc(&d_ck_ptrs, sizeof(h_ck_ptrs)));
    CK(cudaMalloc(&d_cv_ptrs, sizeof(h_cv_ptrs)));
    CK(cudaMemcpy(d_ck_ptrs, h_ck_ptrs, sizeof(h_ck_ptrs), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cv_ptrs, h_cv_ptrs, sizeof(h_cv_ptrs), cudaMemcpyHostToDevice));

    u16* h_canon_orig_k = (u16*)malloc(canon_elems * sizeof(u16));
    u16* h_canon_orig_v = (u16*)malloc(canon_elems * sizeof(u16));
    for (size_t i = 0; i < canon_elems; i++) {
      h_canon_orig_k[i] = (u16)((i * 131u + 7u) & 0x7bffu);
      h_canon_orig_v[i] = (u16)((i * 257u + 19u) & 0x7bffu);
    }
    for (size_t i = 0; i < unb1_elems; i++) {
      // Full 64-bit SplitMix hash so all 8 lanes carry completely distinct non-aliasing payloads (Astra P0-01)
      uint64_t hk = ((uint64_t)i + 1ULL) * 0x9e3779b97f4a7c15ULL;
      hk = (hk ^ (hk >> 30)) * 0xbf58476d1ce4e5b9ULL;
      uint64_t hv = ((uint64_t)i + 0x517cc1b727220a95ULL) * 0x94d049bb133111ebULL;
      hv = (hv ^ (hv >> 27)) * 0xbf58476d1ce4e5b9ULL;
      h_unb_k[i] = (u16)(((hk >> 32) & 0x3fffu) | 0x4000u);
      h_unb_v[i] = (u16)(((hv >> 32) & 0x3fffu) | 0x4000u);
    }
    // Fail-closed self-check: prove all 8 winner lanes have distinct payloads before launching promote!
    const size_t lane_stride = (size_t)swa_win * row_elems;
    for (int a = 0; a < b_max; a++) {
      for (int b = a + 1; b < b_max; b++) {
        if (memcmp(h_unb_k + (size_t)a * lane_stride, h_unb_k + (size_t)b * lane_stride, row_elems * sizeof(u16)) == 0) {
          fprintf(stderr, "FAIL non-distinct lane payloads a=%d b=%d\n", a, b);
          return 1;
        }
      }
    }
    CK(cudaMemcpy(d_unb_k, h_unb_k, unb1_elems * sizeof(u16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_unb_v, h_unb_v, unb1_elems * sizeof(u16), cudaMemcpyHostToDevice));

    const int acc_cases[2] = {37, 1031};
    int row_u4 = (int)((row_elems * sizeof(u16)) / sizeof(uint4));
    for (int ci = 0; ci < 2; ci++) {
      int acc = acc_cases[ci];
      int n_copy = (acc < swa_win) ? acc : swa_win;
      int start_pos = root_pos + acc - n_copy;
      for (int win = 0; win < b_max; win++) {
        CK(cudaMemcpy(d_canon_k, h_canon_orig_k, canon_elems * sizeof(u16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_canon_v, h_canon_orig_v, canon_elems * sizeof(u16), cudaMemcpyHostToDevice));
        dim3 pgrid((unsigned)n_copy, (unsigned)n_swa, 1);
        g4s_promote_swa_kv_unb<<<pgrid, 256>>>(
            d_ck_ptrs, d_cv_ptrs, d_unb_k, d_unb_v,
            n_swa, b_max, swa_win, swa_mask, win, start_pos, n_copy, canon_mask, row_u4);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_canon_k, d_canon_k, canon_elems * sizeof(u16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_canon_v, d_canon_v, canon_elems * sizeof(u16), cudaMemcpyDeviceToHost));

        // Build touched-slot bitmap to prove ALL untouched P-W slots survived 100% intact!
        unsigned char touched[2048];
        memset(touched, 0, sizeof(touched));
        for (int t = 0; t < n_copy; t++) {
          int kpos = start_pos + t;
          int ds = kpos & canon_mask;
          int ss = win * swa_win + (kpos & swa_mask);
          touched[ds] = 1;
          if (memcmp(h_canon_k + (size_t)ds * row_elems, h_unb_k + (size_t)ss * row_elems, row_elems * sizeof(u16)) != 0 ||
              memcmp(h_canon_v + (size_t)ds * row_elems, h_unb_v + (size_t)ss * row_elems, row_elems * sizeof(u16)) != 0) {
            fprintf(stderr, "FAIL promote copy mismatch acc=%d win=%d t=%d\n", acc, win, t);
            return 1;
          }
        }
        for (int s = 0; s < canon_cap; s++) {
          if (touched[s]) continue;
          if (memcmp(h_canon_k + (size_t)s * row_elems, h_canon_orig_k + (size_t)s * row_elems, row_elems * sizeof(u16)) != 0 ||
              memcmp(h_canon_v + (size_t)s * row_elems, h_canon_orig_v + (size_t)s * row_elems, row_elems * sizeof(u16)) != 0) {
            fprintf(stderr, "FAIL promote clobbered untouched P-W slot s=%d acc=%d win=%d\n", s, acc, win);
            return 1;
          }
        }
      }
    }
    free(h_canon_orig_k);
    free(h_canon_orig_v);
    CK(cudaFree(d_ck_ptrs));
    CK(cudaFree(d_cv_ptrs));
  }

  printf("{\"ok\":true,\"suite\":\"test_v21_unb_kernels\",\"widths\":\"B=1..8\",\"wrap_steps\":[0,511,1023,1024,1025,1030],"
         "\"poisoned_qnan_unused\":true,\"staggered_retirement\":true,\"promote_winners_0_to_7\":true,"
         "\"total_oracle_cases\":%d,\"max_fp64_abs_diff\":%.6e}\n",
         total_cases, worst_err);
  fflush(stdout);

  cudaFree(d_q); cudaFree(d_out_f32); cudaFree(d_part_o); cudaFree(d_part_ml);
  cudaFree(d_canon_k); cudaFree(d_canon_v); cudaFree(d_unb_k); cudaFree(d_unb_v);
  cudaFree(d_meta); cudaFree(d_k_raw); cudaFree(d_v_raw); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_rope);
  free(h_q); free(h_out); free(h_ref); free(h_canon_k); free(h_canon_v); free(h_unb_k); free(h_unb_v);
  return 0;
}
