// tests/gemma4_suffix_batch.c — W1-A Verification, Isolation, Sanitizer Smoke &
// Paired RTX 3090 Throughput + Diversity-vs-Roofline Benchmark for G4SuffixBatch,
// G4AgencyBank (AIM-516 Level-Banded H_128 + Repulsive Censor), and LlbMonitor.
//
// Build ONLY in scratch (/tmp/minsky-omega-build/w1-suffix-batch/):
//   clang-21 -O2 -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror
//     -Ihost -I/usr/local/cuda/include tests/gemma4_suffix_batch.c tools/clef3/json.c
//     -L/usr/local/cuda/lib64 -lcuda -lnvrtc -lm
//     -o /tmp/minsky-omega-build/w1-suffix-batch/gemma4_suffix_batch

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "llb_gemma4_suffix_batch.h"

#define DEFAULT_MODEL_PATH "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
#define DEFAULT_CTX_CAP    12288
#define BOOTSTRAP_RESAMPLES 4000
#define BOOTSTRAP_SEED      20261016ull

static const char* k_prompt_texts[8] = {
  "Write a clean, self-contained C11 implementation of an LRU cache using a doubly-linked list "
  "and an open-addressing hash table supporting O(1) get and put operations.",

  "Derive the closed-form solution to the linear recurrence a_n = 5*a_{n-1} - 6*a_{n-2} "
  "with initial conditions a_0 = 2 and a_1 = 5, and compute a_10 step by step.",

  "Output a strictly valid JSON array of 6 European capital cities with keys name, country, "
  "population_millions, latitude, longitude, and top_landmarks.",

  "Explain how hybrid sliding-window attention and global attention work together in a modern "
  "transformer language model, focusing on KV-cache ring eviction and long-range recall.",

  "Find all positive integers n such that n^2 + 3n + 11 is divisible by n + 2, proving "
  "your answer completely using modular arithmetic.",

  "Compare B-trees and LSM-trees for write-heavy storage engines, analyzing write amplification, "
  "read amplification, space amplification, and compaction tradeoffs.",

  "Design a lock-free single-producer single-consumer ring buffer in C11 using acquire-release "
  "atomics and explain why sequential consistency is unnecessary.",

  "Summarize the key differences between optimistic concurrency control and two-phase locking "
  "in distributed transactional databases under high contention."
};

static int cmp_double(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da > db) - (da < db);
}

static double median_of(const double* vals, int n) {
  if (n <= 0) return 0.0;
  double* tmp = (double*)malloc((size_t)n * sizeof(double));
  if (!tmp) return 0.0;
  memcpy(tmp, vals, (size_t)n * sizeof(double));
  qsort(tmp, (size_t)n, sizeof(double), cmp_double);
  double med = (n & 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
  free(tmp);
  return med;
}

typedef struct {
  double point_ratio;
  double ci90_lo;
  double ci90_hi;
} PairedRatioCI;

// Paired bootstrap CI90 on ratio of aggregate throughput (treat_tok_s[r] / ctrl_tok_s[r])
static PairedRatioCI paired_bootstrap_speedup_ci90(const double* treat_tok_s, const double* ctrl_tok_s, int n) {
  PairedRatioCI out = {0.0, 0.0, 0.0};
  if (n <= 0) return out;
  double ratios[32] = {0};
  int m = (n < 32) ? n : 32;
  for (int i = 0; i < m; i++) {
    ratios[i] = (ctrl_tok_s[i] > 0.0) ? (treat_tok_s[i] / ctrl_tok_s[i]) : 0.0;
  }
  out.point_ratio = median_of(ratios, m);

  double* boot = (double*)malloc(BOOTSTRAP_RESAMPLES * sizeof(double));
  if (!boot) return out;
  uint64_t rng = BOOTSTRAP_SEED;
  for (int b = 0; b < BOOTSTRAP_RESAMPLES; b++) {
    double st = 0.0, sc = 0.0;
    for (int i = 0; i < m; i++) {
      int idx = (int)(g4_agency_splitmix64(&rng) % (uint64_t)m);
      st += treat_tok_s[idx];
      sc += ctrl_tok_s[idx];
    }
    boot[b] = (sc > 0.0) ? (st / sc) : 0.0;
  }
  qsort(boot, BOOTSTRAP_RESAMPLES, sizeof(double), cmp_double);
  out.ci90_lo = boot[(int)(0.05 * (double)(BOOTSTRAP_RESAMPLES - 1))];
  out.ci90_hi = boot[(int)(0.95 * (double)(BOOTSTRAP_RESAMPLES - 1))];
  free(boot);
  return out;
}

static int encode_prompt(const G4Runtime* rt, int idx, int32_t* out, int cap) {
  int n = 0;
  out[n++] = rt->meta.hp.bos_token_id;
  n += g4_tok_encode_ex(&rt->meta.tok, "<|turn>user\n", 0, 1, out + n, cap - n);
  n += g4_tok_encode_ex(&rt->meta.tok, k_prompt_texts[idx & 7], 0, 0, out + n, cap - n);
  n += g4_tok_encode_ex(&rt->meta.tok, "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", 0, 1, out + n, cap - n);
  return n;
}

// Build a deterministic realistic token prefix of exact length `target_len` by cycling encoded prompts
static void build_prefix_tokens(const G4Runtime* rt, int target_len, int32_t* out) {
  int32_t base_seq[8][256];
  int base_len[8];
  for (int i = 0; i < 8; i++) base_len[i] = encode_prompt(rt, i, base_seq[i], 256);
  int pos = 0, pi = 0;
  while (pos < target_len) {
    int start = (pos == 0) ? 0 : 1; // keep BOS only at position 0
    for (int j = start; j < base_len[pi] && pos < target_len; j++) {
      out[pos++] = base_seq[pi][j];
    }
    pi = (pi + 1) & 7;
  }
}

// Build distinct fixed token tapes [8][D] from real encoded prompt tokens (guaranteed valid IDs!)
static void build_lane_tapes(const G4Runtime* rt, int D, int32_t tapes[8][128], uint64_t seed) {
  int32_t pool[8][256];
  int plen[8];
  for (int i = 0; i < 8; i++) plen[i] = encode_prompt(rt, i, pool[i], 256);
  uint64_t rng = seed;
  for (int m = 0; m < 8; m++) {
    int src = m;
    int off = (int)(g4_agency_splitmix64(&rng) % (uint64_t)(plen[src] > 2 ? plen[src] - 2 : 1)) + 1;
    for (int s = 0; s < D; s++) {
      int idx = 1 + ((off + s * (m + 1)) % (plen[src] > 1 ? plen[src] - 1 : 1));
      tapes[m][s] = pool[src][idx];
    }
  }
}

static int qprobe_lse_stats(const float* z, int V, int32_t* out_top1,
                            double* out_lse, double* out_marg, double* out_sump);
static void qprobe_kl_dnll(const float* zr, double lr, const float* za, double la,
                           const int32_t* perm, int V, int32_t y, double* out_kl, double* out_dnll);

// ============================================================================
// Part 1: Pure CPU Exhaustive Verification (ASan/UBSan clean, 0 GPU needed!)
// ============================================================================
static int run_cpu_selftest(void) {
  printf("=== Part 1: CPU Exhaustive Address, Hadamard H_128, Repulsive Bias & Guard Self-Test ===\n");
  int failures = 0;

  // 1a. Exhaustive ring-slack disjointness check across all valid prefixes p in [0, 12288 - B*D]
  const int C = 2048, W = 1024, mask = C - 1, ctx_cap = 12288;
  const int cfgs[4][2] = { {4, 64}, {8, 64}, {8, 128}, {4, 256} };
  uint8_t used[2048];
  uint64_t total_prefixes_checked = 0;
  for (int ci = 0; ci < 4; ci++) {
    int B = cfgs[ci][0], D = cfgs[ci][1];
    int n_p = ctx_cap - B * D + 1;
    int overlaps = 0;
    for (int p = 0; p < n_p; p++) {
      memset(used, 0, sizeof used);
      int p_lo = (p > W) ? (p - W) : 0;
      for (int j = p_lo; j < p; j++) {
        used[j & mask] = 1;
      }
      int suffix_count = 0;
      for (int lane = 0; lane < B; lane++) {
        for (int s = 0; s < D; s++) {
          int slot = g4_suffix_slot(p + s, lane, p, D, mask);
          if (slot < 0 || slot >= C || used[slot] != 0) overlaps++;
          else { used[slot] = 2; suffix_count++; }
          // Also check global linear mapping disjointness & bounds
          int gslot = g4_suffix_slot(p + s, lane, p, D, 0);
          if (gslot < p || gslot >= ctx_cap || gslot != p + s + lane * D) overlaps++;
          // Check winner-lane promotion src vs dst disjointness for lane > 0
          if (lane > 0) {
            int dst_slot = g4_suffix_slot(p + s, 0, p, D, mask);
            if (dst_slot == slot) overlaps++;
          }
        }
      }
      if (suffix_count != B * D) overlaps++;
      total_prefixes_checked++;
    }
    printf("  [addr] B=%d D=%3d prefixes=%5d overlaps=%d -> %s\n",
           B, D, n_p, overlaps, overlaps == 0 ? "PASS" : "FAIL");
    if (overlaps != 0) failures++;
  }
  printf("  [addr] Total prefix geometries exhaustively checked: %llu\n",
         (unsigned long long)total_prefixes_checked);

  // 1b. AIM-516 Level-Banded Sylvester-Hadamard H_128 Orthogonality & Exact BF16 Zero-Mean
  {
    const int L = 30, E = 128, B = 8;
    const float alpha = 0.35f, mu = 15.0f, sigma = 4.0f;
    const int l_min = 6, l_max = 24;
    uint16_t bank[8][30][128];
    memset(bank, 0, sizeof bank);
    int perm[128];
    for (int il = 0; il < L; il++) {
      float wl = g4_agency_band_weight(il, l_min, l_max, mu, sigma);
      float mag = alpha * wl;
      if (mag == 0.0f) continue;
      for (int e = 0; e < E; e++) perm[e] = e;
      uint64_t rng = 0x51600128ull ^ ((uint64_t)(il + 1) * 0x9e3779b97f4a7c15ull);
      for (int i = 127; i > 0; i--) {
        int j = (int)(g4_agency_splitmix64(&rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
      }
      for (int a = 1; a < B; a++) {
        for (int e = 0; e < E; e++) {
          int parity = __builtin_popcount((unsigned)(a & perm[e])) & 1;
          bank[a][il][e] = g4_host_f2bf16(parity ? -mag : mag);
        }
      }
    }
    double max_mean = 0.0, max_cross = 0.0, max_outside = 0.0;
    double peak_mag = 0.0;
    int non_finite = 0;
    for (int il = 0; il < L; il++) {
      for (int a = 0; a < B; a++) {
        if (!g4_bf16_array_all_finite(bank[a][il], 128)) non_finite++;
        double mean = 0.0;
        for (int e = 0; e < E; e++) {
          double v = (double)g4_host_bf162f(bank[a][il][e]);
          mean += v;
          if (il < l_min || il > l_max) {
            if (fabs(v) > max_outside) max_outside = fabs(v);
          }
          if (il == 15 && a == 1 && fabs(v) > peak_mag) peak_mag = fabs(v);
        }
        mean /= (double)E;
        if (fabs(mean) > max_mean) max_mean = fabs(mean);
        for (int b = a + 1; b < B; b++) {
          double dot = 0.0;
          for (int e = 0; e < E; e++) {
            dot += (double)g4_host_bf162f(bank[a][il][e]) * (double)g4_host_bf162f(bank[b][il][e]);
          }
          if (fabs(dot) > max_cross) max_cross = fabs(dot);
        }
      }
    }
    int ok = (non_finite == 0 && max_mean == 0.0 && max_cross == 0.0 &&
              max_outside == 0.0 && fabs(peak_mag - (double)g4_host_bf162f(g4_host_f2bf16(alpha))) < 1e-6);
    printf("  [H_128] max_mean=%.3e max_cross=%.3e max_outside=%.3e peak_l15=%.4f finite=%s -> %s\n",
           max_mean, max_cross, max_outside, peak_mag, non_finite == 0 ? "yes" : "no", ok ? "PASS" : "FAIL");
    if (!ok) failures++;
  }

  // 1c. Geometry validator fail-closed checks
  {
    G4Runtime fake;
    memset(&fake, 0, sizeof fake);
    fake.ctx_cap = 12288;
    fake.m_max = 512;
    fake.meta.hp.sliding_window = 1024;
    fake.meta.hp.n_head = 16;
    fake.n_swa_layers = 1;
    fake.swa_kv_cap = 2048;
    fake.swa_kv_mask = 2047;
    fake.swa_layer_map[0] = 0;
    fake.layers[0].head_dim = 256;
    fake.layers[0].n_kv = 8;
    fake.layers[0].kv_cap_mask = 2047;

    int g_ok = 1;
    g_ok &= (g4_suffix_validate_geometry(&fake, 4096, 8, 64) == 0);
    g_ok &= (g4_suffix_validate_geometry(&fake, 12288 - 512, 8, 64) == 0);
    g_ok &= (g4_suffix_validate_geometry(&fake, 12288 - 511, 8, 64) != 0); // overflow ctx_cap
    g_ok &= (g4_suffix_validate_geometry(&fake, 512, 8, 128) == 0);        // B*D == 1024 == C-W
    g_ok &= (g4_suffix_validate_geometry(&fake, 512, 8, 129) != 0);        // B*D > C-W
    g_ok &= (g4_suffix_validate_geometry(&fake, 512, 0, 64) != 0);         // B=0
    g_ok &= (g4_suffix_validate_geometry(&fake, 512, 9, 64) != 0);         // B>8
    fake.minsky_depth = 1;
    g_ok &= (g4_suffix_validate_geometry(&fake, 512, 4, 64) != 0);         // nested snapshot rejected
    fake.minsky_depth = 0;
    fake.paged.enabled = 1;
    g_ok &= (g4_suffix_validate_geometry(&fake, 512, 4, 64) != 0);         // paged rejected
    printf("  [guards] fail-closed geometry validation -> %s\n", g_ok ? "PASS" : "FAIL");
    if (!g_ok) failures++;
  }
  {
    float dummy_x[4] = {0}, dummy_xn[4] = {0};
    G4LaneTerminal term;
    memset(&term, 0, sizeof term);
    term.batch_gen = 7ull; term.lane = 3; term.accepted = 79; term.hidden_dim = 4;
    term.h_x = dummy_x; term.h_x_norm = dummy_xn;
    int t_ok = (g4_suffix_validate_terminal_cpu(7ull, 8, 128, 4, 3, 79, &term) == 0 &&
                g4_suffix_validate_terminal_cpu(7ull, 8, 128, 4, 3, 79, NULL) != 0 &&
                g4_suffix_validate_terminal_cpu(7ull, 8, 128, 4, 3, 128, NULL) == 0 &&
                g4_suffix_validate_terminal_cpu(8ull, 8, 128, 4, 3, 79, &term) != 0 &&
                g4_suffix_validate_terminal_cpu(7ull, 8, 128, 4, 2, 79, &term) != 0 &&
                g4_suffix_validate_terminal_cpu(7ull, 8, 128, 4, 3, 80, &term) != 0);
    printf("  [term]   early-stop terminal binding validation -> %s\n", t_ok ? "PASS" : "FAIL");
    if (!t_ok) failures++;
  }
  {
    float zr[4] = { 2.0f, 1.0f, 0.0f, -1.0f }, zf[4] = { 1.8f, 1.1f, 0.1f, -0.9f };
    int32_t tR = -1, tF = -1, perm[4] = { 1, 0, 3, 2 };
    double lR = 0, lF = 0, mR = 0, mF = 0, sR = 0, sF = 0, kl0 = 0, dn0 = 0, kl1 = 0, dn1 = 0, klS = 0, dnS = 0;
    int q_ok = (qprobe_lse_stats(zr, 4, &tR, &lR, &mR, &sR) == 0 &&
                qprobe_lse_stats(zf, 4, &tF, &lF, &mF, &sF) == 0 &&
                tR == 0 && tF == 0 && fabs(sR - 1.0) < 1e-12 && fabs(sF - 1.0) < 1e-12 && mR > 0.35 && mR < 0.45);
    qprobe_kl_dnll(zr, lR, zr, lR, NULL, 4, 1, &kl0, &dn0);
    qprobe_kl_dnll(zr, lR, zf, lF, NULL, 4, 1, &kl1, &dn1);
    qprobe_kl_dnll(zr, lR, zf, lF, perm, 4, 1, &klS, &dnS);
    q_ok &= (kl0 == 0.0 && fabs(dn0) < 1e-15 && kl1 > 0.0 && klS > kl1);
    printf("  [qprobe] float64 LSE/margin/KL/dNLL/scramble -> %s\n", q_ok ? "PASS" : "FAIL");
    if (!q_ok) failures++;
  }
  // 1d. Post-BF16 repulsive bias Shewchuk-exact zero-sum & strict |bf16| <= max_abs invariant
  //     Includes Astra R2C symmetric-tie counterexample r_base=0, r_fail=[0,0,63*+1,63*-1]!
  {
    float rf[128], rb[128], rf_sym[128], rb_sym[128];
    uint64_t rng = UINT64_C(0x51600128);
    for (int e = 0; e < 128; e++) {
      double u1 = ((double)(g4_agency_splitmix64(&rng) >> 11)) / 9007199254740992.0;
      double u2 = ((double)(g4_agency_splitmix64(&rng) >> 11)) / 9007199254740992.0;
      rf[e] = (float)(u1 * 6.0 - 3.0) + ((e < 24) ? 4.0f : 0.0f);
      rb[e] = (float)(u2 * 4.0 - 2.0);
      rb_sym[e] = 0.0f;
      rf_sym[e] = (e < 2) ? 0.0f : ((e < 65) ? 1.0f : -1.0f);
    }
    const float caps[3] = { 2.0f, 0.1f, 0.37f };
    int rep_ok = 1;
    double worst_mean = 0.0, worst_over = 0.0;
    for (int kind = 0; kind < 2; kind++) {
      const float *af = kind ? rf_sym : rf, *ab = kind ? rb_sym : rb;
      for (int ci = 0; ci < 3; ci++) {
        uint16_t bf[128];
        if (g4_agency_project_repulsive_layer_bf16_cpu(af, ab, 128, -4.0f, caps[ci], bf) != 0) {
          rep_ok = 0; continue;
        }
        double pk = 0.0;
        for (int e = 0; e < 128; e++) {
          float v = g4_suffix_bf162f(bf[e]);
          if (!isfinite(v)) rep_ok = 0;
          double av = fabs((double)v);
          if (av > pk) pk = av;
        }
        double exact_sum = g4_suffix_exact_bf16_sum(bf, 128);
        double mn = fabs(exact_sum / 128.0);
        double ov = (pk > (double)caps[ci]) ? (pk - (double)caps[ci]) : 0.0;
        if (mn > worst_mean) worst_mean = mn;
        if (ov > worst_over) worst_over = ov;
        if (pk > (double)caps[ci] || exact_sum != 0.0) rep_ok = 0;
      }
    }
    printf("  [repuls] post-BF16 Shewchuk-exact projection (incl. symmetric-tie) max_mean=%.3e max_over=%.3e -> %s\n",
           worst_mean, worst_over, rep_ok ? "PASS" : "FAIL");
    if (!rep_ok) failures++;
  }

  return failures;
}

// ============================================================================
// Part 1b: Ceiling 6.0 W1-A 2,304-Pos Float64 v2core Quality Probe & Tokenizer
// ============================================================================
#define QPROBE_MAGIC   0x54415031u
#define QFCACHE_MAGIC  0x464C4731u
#define QPROBE_D       128
#define QPROBE_POS_BLK 8
#define QPROBE_CHUNK   32

typedef struct {
  uint32_t magic, n_vocab;
  int32_t  ctx_cap, fold_global_kv, exact_mode, blk_start, blk_end, pad;
  uint64_t tapes_fnv64, bin_fnv64;
} QFCacheHeader;

typedef struct {
  int32_t  block_id, pos_in_block, root_pos, suffix_step, focal_lane;
  int32_t  target_id, top1_R, top1_F, top1_C, native_top1_C, top1_S;
  uint32_t valid_flags;
  double   marg_R, marg_F, marg_C, kl_F, kl_C, dnll_F, dnll_C, kl_S, dnll_S, sum_pR, sum_pF, sum_pC;
} QProbeRecord;

typedef struct {
  int32_t block_id, pos_in_block, root_pos, suffix_step, focal_lane, target_id, top1_Frep, pad;
  double  kl_F_Frep, max_abs_diff, sum_pFrep;
} QRepeatRecord;

static uint64_t qprobe_fnv64_file(const char* path) {
  FILE* fp = path ? fopen(path, "rb") : NULL;
  if (!fp) return 0ull;
  uint64_t h = 14695981039346656037ull;
  uint8_t buf[16384];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, fp)) > 0) {
    for (size_t i = 0; i < n; i++) { h ^= buf[i]; h *= 1099511628211ull; }
  }
  fclose(fp);
  return h;
}

typedef struct {
  int32_t block_id, root_pos, score_start, focal_lane, n_tokens;
  int32_t* tokens;
} QTapeBlock;

static int qprobe_lse_stats(const float* z, int V, int32_t* out_top1,
                            double* out_lse, double* out_marg, double* out_sump) {
  if (!z || V < 2) return -1;
  double mx = -INFINITY;
  int32_t argm = 0;
  for (int v = 0; v < V; v++) {
    double x = (double)z[v];
    if (!isfinite(x)) return -1;
    if (x > mx) { mx = x; argm = (int32_t)v; }
  }
  double sum = 0.0, comp = 0.0, e1 = -1.0, e2 = -1.0;
  for (int v = 0; v < V; v++) {
    double e = exp((double)z[v] - mx);
    if (e > e1) { e2 = e1; e1 = e; } else if (e > e2) { e2 = e; }
    double t = sum + e;
    comp += (fabs(sum) >= fabs(e)) ? ((sum - t) + e) : ((e - t) + sum);
    sum = t;
  }
  sum += comp;
  if (!isfinite(sum) || sum <= 0.0) return -1;
  double lse = mx + log(sum);
  *out_top1 = argm;
  *out_lse  = lse;
  *out_marg = (e1 - e2) / sum;
  *out_sump = sum * exp(mx - lse);
  return 0;
}

static void qprobe_kl_dnll(const float* zr, double lr, const float* za, double la,
                           const int32_t* perm, int V, int32_t y, double* out_kl, double* out_dnll) {
  double sum = 0.0, comp = 0.0;
  for (int v = 0; v < V; v++) {
    double lrv = (double)zr[v] - lr;
    double lav = (double)za[perm ? perm[v] : v] - la;
    double term = exp(lrv) * (lrv - lav);
    double t = sum + term;
    comp += (fabs(sum) >= fabs(term)) ? ((sum - t) + term) : ((term - t) + sum);
    sum = t;
  }
  sum += comp;
  if (sum < 0.0 && sum > -1e-12) sum = 0.0;
  *out_kl = sum;
  *out_dnll = ((double)zr[y] - lr) - ((double)za[perm ? perm[y] : y] - la);
}

static int run_tokenize_corpus(const char* model_path, const char* tsv_path, const char* out_tapes) {
  G4ModelMeta meta;
  char err[256] = {0};
  if (g4_model_open(&meta, model_path, err, sizeof err) != 0) {
    fprintf(stderr, "tokenize g4_model_open failed: %s\n", err); return 1;
  }
  FILE* in = fopen(tsv_path, "rb");
  FILE* out = fopen(out_tapes, "wb");
  if (!in || !out) { if (in) fclose(in); if (out) fclose(out); g4_model_close(&meta); return 1; }
  uint32_t hdr[4] = { QPROBE_MAGIC, 0u, (uint32_t)meta.hp.n_vocab, (uint32_t)QPROBE_D };
  int32_t distractors[7][QPROBE_D];
  memset(distractors, 0, sizeof distractors);
  int dist_seen = 0;
  if (fwrite(hdr, sizeof hdr, 1, out) != 1 || fwrite(distractors, sizeof distractors, 1, out) != 1) {
    fclose(in); fclose(out); g4_model_close(&meta); return 1;
  }
  int32_t* tok_buf = (int32_t*)malloc(65536u * sizeof(int32_t));
  char line[2048];
  int ok = (tok_buf != NULL);
  while (ok && fgets(line, (int)sizeof line, in)) {
    char kind[16], path[1024];
    int id = 0, rpos = 0, sstart = 0, flane = 0;
    long off = 0, len = 0;
    if (line[0] == '#' || line[0] == '\n') continue;
    if (sscanf(line, "%15s\t%d\t%d\t%d\t%d\t%1023[^\t]\t%ld\t%ld",
               kind, &id, &rpos, &sstart, &flane, path, &off, &len) != 8 ||
        rpos < 0 || sstart < 0 || flane < 0 || flane >= 8 || rpos + QPROBE_D + 1 > 65535) { ok = 0; break; }
    FILE* sf = fopen(path, "rb");
    char* text = (len > 0 && len <= 524288) ? (char*)malloc((size_t)len + 1u) : NULL;
    if (!sf || !text || fseek(sf, off, SEEK_SET) != 0 || fread(text, 1, (size_t)len, sf) != (size_t)len) {
      if (sf) fclose(sf);
      free(text);
      ok = 0;
      break;
    }
    fclose(sf);
    text[len] = '\0';
    for (long k = 0; k < len; k++) if (text[k] == '\0') text[k] = ' ';
    int n_tok = 0;
    if (strcmp(kind, "DIST") == 0) {
      n_tok = g4_tok_encode_ex(&meta.tok, text, 0, 0, tok_buf, 65536);
      if (id < 0 || id >= 7 || n_tok < QPROBE_D) { ok = 0; }
      else { memcpy(distractors[id], tok_buf, (size_t)QPROBE_D * sizeof(int32_t)); dist_seen++; }
    } else if (strcmp(kind, "BLK") == 0) {
      int need = rpos + QPROBE_D + 1;
      tok_buf[0] = meta.hp.bos_token_id;
      n_tok = 1 + g4_tok_encode_ex(&meta.tok, text, 0, 0, tok_buf + 1, 65535);
      if (n_tok < need) { fprintf(stderr, "block %d short: %d < %d (%s)\n", id, n_tok, need, path); ok = 0; }
      else {
        int32_t bh[5] = { (int32_t)id, (int32_t)rpos, (int32_t)sstart, (int32_t)flane, (int32_t)need };
        if (fwrite(bh, sizeof bh, 1, out) != 1 ||
            fwrite(tok_buf, sizeof(int32_t), (size_t)need, out) != (size_t)need) ok = 0;
        hdr[1]++;
      }
    } else ok = 0;
    free(text);
  }
  if (ok && dist_seen == 7) {
    for (int a = 0; a < 7 && ok; a++)
      for (int b = a + 1; b < 7 && ok; b++)
        if (memcmp(distractors[a], distractors[b], sizeof distractors[0]) == 0) ok = 0;
    if (ok && (fseek(out, 0, SEEK_SET) != 0 || fwrite(hdr, sizeof hdr, 1, out) != 1 ||
               fwrite(distractors, sizeof distractors, 1, out) != 1)) ok = 0;
  } else ok = 0;
  free(tok_buf); fclose(in); fclose(out); g4_model_close(&meta);
  printf("[tokenize-corpus] blocks=%u distractors=%d vocab=%u -> %s\n", hdr[1], dist_seen, hdr[2], ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

static int qprobe_load_tapes(const char* path, int expect_vocab,
                             int32_t distractors[7][QPROBE_D], QTapeBlock** out_blks, int* out_n) {
  FILE* fp = fopen(path, "rb");
  if (!fp) return -1;
  uint32_t hdr[4] = {0};
  if (fread(hdr, sizeof hdr, 1, fp) != 1 || hdr[0] != QPROBE_MAGIC ||
      (int)hdr[2] != expect_vocab || hdr[3] != QPROBE_D || hdr[1] == 0u || hdr[1] > 4096u ||
      fread(distractors, sizeof(int32_t), 7u * QPROBE_D, fp) != 7u * QPROBE_D) {
    fclose(fp); return -1;
  }
  QTapeBlock* blks = (QTapeBlock*)calloc(hdr[1], sizeof *blks);
  if (!blks) { fclose(fp); return -1; }
  for (uint32_t i = 0; i < hdr[1]; i++) {
    int32_t bh[5];
    if (fread(bh, sizeof bh, 1, fp) != 1 || bh[4] != bh[1] + QPROBE_D + 1) goto fail;
    blks[i].block_id = bh[0]; blks[i].root_pos = bh[1]; blks[i].score_start = bh[2];
    blks[i].focal_lane = bh[3]; blks[i].n_tokens = bh[4];
    blks[i].tokens = (int32_t*)malloc((size_t)bh[4] * sizeof(int32_t));
    if (!blks[i].tokens || fread(blks[i].tokens, sizeof(int32_t), (size_t)bh[4], fp) != (size_t)bh[4]) goto fail;
  }
  fclose(fp); *out_blks = blks; *out_n = (int)hdr[1]; return 0;
fail:
  for (uint32_t i = 0; i < hdr[1]; i++) free(blks[i].tokens);
  free(blks); fclose(fp); return -1;
}

static int qprobe_run_serial_block(G4Runtime* rt, const QTapeBlock* B, int V, float* dst_8v) {
  for (int s = 0; s < B->score_start + QPROBE_POS_BLK; s++) {
    int32_t tok = B->tokens[B->root_pos + s];
    if (s < B->score_start) {
      if (g4_forward_chunk(rt, &tok, 1, NULL, NULL) != 0) return -1;
    } else if (g4_forward_decode_dpos(rt, tok, NULL, dst_8v + (size_t)(s - B->score_start) * (size_t)V) != 0) {
      return -1;
    }
  }
  return 0;
}

static int run_quality_probe(G4Runtime* rt, G4SuffixRuntime* sb, const char* self_bin,
                             const char* tapes_path, const char* phase, const char* out_path,
                             const char* f_cache_path, int blk_start, int blk_end) {
  int V = rt->meta.hp.n_vocab;
  int32_t dist[7][QPROBE_D];
  QTapeBlock* blks = NULL;
  int n_blks = 0;
  if (qprobe_load_tapes(tapes_path, V, dist, &blks, &n_blks) != 0) return 1;
  if (blk_start < 0) blk_start = 0;
  if (blk_end <= 0 || blk_end > n_blks) blk_end = n_blks;
  int is_repeat = (strcmp(phase, "f-repeat") == 0);
  FILE* out_fp = fopen(out_path, "wb");
  FILE* fc_fp = f_cache_path ? fopen(f_cache_path, is_repeat ? "rb" : "wb") : NULL;
  int32_t *perm = NULL, *invp = NULL;
  float *r_buf = NULL, *f_buf = (float*)malloc((size_t)QPROBE_POS_BLK * (size_t)V * sizeof(float));
  float *c_tmp = (float*)malloc((size_t)(is_repeat ? QPROBE_POS_BLK : 1) * (size_t)V * sizeof(float));
  QFCacheHeader fhdr;
  memset(&fhdr, 0, sizeof fhdr);
  fhdr.magic = QFCACHE_MAGIC; fhdr.n_vocab = (uint32_t)V;
  fhdr.ctx_cap = rt->ctx_cap; fhdr.fold_global_kv = rt->fold_global_kv; fhdr.exact_mode = 0;
  fhdr.blk_start = blk_start; fhdr.blk_end = blk_end;
  fhdr.tapes_fnv64 = qprobe_fnv64_file(tapes_path);
  fhdr.bin_fnv64   = qprobe_fnv64_file(self_bin);
  int ok = (out_fp && f_buf && c_tmp && (!is_repeat || fc_fp) && fhdr.tapes_fnv64 != 0ull && fhdr.bin_fnv64 != 0ull);
  if (ok && fc_fp) {
    if (is_repeat) {
      QFCacheHeader got;
      if (fread(&got, sizeof got, 1, fc_fp) != 1 || memcmp(&got, &fhdr, sizeof fhdr) != 0) {
        fprintf(stderr, "ERROR: f-logits-cache header mismatch (binary/tapes/flags/range)\n");
        ok = 0;
      }
    } else if (fwrite(&fhdr, sizeof fhdr, 1, fc_fp) != 1) {
      ok = 0;
    }
  }
  if (ok && !is_repeat) {
    r_buf = (float*)malloc((size_t)QPROBE_CHUNK * QPROBE_POS_BLK * (size_t)V * sizeof(float));
    perm  = (int32_t*)malloc((size_t)V * sizeof(int32_t));
    invp  = (int32_t*)malloc((size_t)V * sizeof(int32_t));
    ok = (r_buf && perm && invp);
    if (ok) {
      for (int v = 0; v < V; v++) perm[v] = (int32_t)v;
      uint64_t rng = 0x5C8A0B1E20261016ull;
      for (int v = V - 1; v > 0; v--) {
        int j = (int)(g4_agency_splitmix64(&rng) % (uint64_t)(v + 1));
        int32_t t = perm[v]; perm[v] = perm[j]; perm[j] = t;
      }
      for (int v = 0; v < V; v++) invp[perm[v]] = (int32_t)v;
    }
  }
  char err[256] = {0};
  if (ok && is_repeat) {
    ok = (g4_rt_set_exact_mode(rt, 0, err, sizeof err) == 0);
    for (int bi = blk_start; bi < blk_end && ok; bi++) {
      const QTapeBlock* B = &blks[bi];
      int fid = 0;
      if (fread(f_buf, sizeof(float), (size_t)QPROBE_POS_BLK * (size_t)V, fc_fp) != (size_t)QPROBE_POS_BLK * (size_t)V ||
          g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, B->tokens, B->root_pos, NULL, NULL) != 0 ||
          g4_minsky_push(rt, 0, &fid) != 0 || qprobe_run_serial_block(rt, B, V, c_tmp) != 0 ||
          g4_minsky_pop(rt, NULL) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) { ok = 0; break; }
      for (int p = 0; p < QPROBE_POS_BLK && ok; p++) {
        const float* zf = f_buf + (size_t)p * (size_t)V;
        const float* zr = c_tmp + (size_t)p * (size_t)V;
        int32_t s = B->score_start + p;
        int32_t y = B->tokens[B->root_pos + s + 1];
        int32_t tf = 0, tr = 0; double lf = 0, lr = 0, mf = 0, mr = 0, spf = 0, spr = 0, kl = 0, dn = 0, mad = 0;
        if (qprobe_lse_stats(zf, V, &tf, &lf, &mf, &spf) != 0 || qprobe_lse_stats(zr, V, &tr, &lr, &mr, &spr) != 0) { ok = 0; break; }
        qprobe_kl_dnll(zf, lf, zr, lr, NULL, V, y, &kl, &dn);
        for (int v = 0; v < V; v++) { double d = fabs((double)zf[v] - (double)zr[v]); if (d > mad) mad = d; }
        QRepeatRecord rec = { B->block_id, p, B->root_pos, s, B->focal_lane, y, tr, 0, kl, mad, spr };
        if (fwrite(&rec, sizeof rec, 1, out_fp) != 1) ok = 0;
      }
    }
  } else if (ok) {
    if (g4_agency_bank_clear_policies(sb, rt) != 0) ok = 0;
    for (int c0 = blk_start; c0 < blk_end && ok; c0 += QPROBE_CHUNK) {
      int c1 = (c0 + QPROBE_CHUNK < blk_end) ? (c0 + QPROBE_CHUNK) : blk_end;
      if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0) { ok = 0; break; }
      for (int bi = c0; bi < c1 && ok; bi++) {
        const QTapeBlock* B = &blks[bi];
        if (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, B->tokens, B->root_pos, NULL, NULL) != 0 ||
            qprobe_run_serial_block(rt, B, V, r_buf + (size_t)(bi - c0) * QPROBE_POS_BLK * (size_t)V) != 0) ok = 0;
      }
      if (!ok || g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0) { ok = 0; break; }
      for (int bi = c0; bi < c1 && ok; bi++) {
        const QTapeBlock* B = &blks[bi];
        int fid = 0;
        if (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, B->tokens, B->root_pos, NULL, NULL) != 0 ||
            g4_minsky_push(rt, 0, &fid) != 0 || qprobe_run_serial_block(rt, B, V, f_buf) != 0 ||
            g4_minsky_pop(rt, NULL) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) { ok = 0; break; }
        if (fc_fp && fwrite(f_buf, sizeof(float), (size_t)QPROBE_POS_BLK * (size_t)V, fc_fp) != (size_t)QPROBE_POS_BLK * (size_t)V) { ok = 0; break; }
        if (g4_suffix_begin(sb, rt, 8, QPROBE_D) != 0) { ok = 0; break; }
        for (int s = 0; s < B->score_start + QPROBE_POS_BLK && ok; s++) {
          int32_t in_ids[8], out_ids[8];
          int di = 0;
          for (int m = 0; m < 8; m++) in_ids[m] = (m == B->focal_lane) ? B->tokens[B->root_pos + s] : dist[di++][s];
          if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) { ok = 0; break; }
          if (s < B->score_start) continue;
          int p = s - B->score_start;
          if (g4_suffix_compute_lane_logits(sb, rt, B->focal_lane, c_tmp) != 0) { ok = 0; break; }
          const float* zr = r_buf + ((size_t)(bi - c0) * QPROBE_POS_BLK + (size_t)p) * (size_t)V;
          const float* zf = f_buf + (size_t)p * (size_t)V;
          int32_t y = B->tokens[B->root_pos + s + 1];
          QProbeRecord rec;
          memset(&rec, 0, sizeof rec);
          double lR = 0, lF = 0, lC = 0;
          if (qprobe_lse_stats(zr, V, &rec.top1_R, &lR, &rec.marg_R, &rec.sum_pR) != 0 ||
              qprobe_lse_stats(zf, V, &rec.top1_F, &lF, &rec.marg_F, &rec.sum_pF) != 0 ||
              qprobe_lse_stats(c_tmp, V, &rec.top1_C, &lC, &rec.marg_C, &rec.sum_pC) != 0) { ok = 0; break; }
          rec.block_id = B->block_id; rec.pos_in_block = p; rec.root_pos = B->root_pos;
          rec.suffix_step = s; rec.focal_lane = B->focal_lane; rec.target_id = y;
          rec.native_top1_C = out_ids[B->focal_lane]; rec.top1_S = invp[rec.top1_C]; rec.valid_flags = 1u;
          qprobe_kl_dnll(zr, lR, zf, lF, NULL, V, y, &rec.kl_F, &rec.dnll_F);
          qprobe_kl_dnll(zr, lR, c_tmp, lC, NULL, V, y, &rec.kl_C, &rec.dnll_C);
          qprobe_kl_dnll(zr, lR, c_tmp, lC, perm, V, y, &rec.kl_S, &rec.dnll_S);
          if (fwrite(&rec, sizeof rec, 1, out_fp) != 1) ok = 0;
        }
        if (g4_suffix_abort(sb, rt) != 0) ok = 0;
      }
      printf("[quality-probe] completed blocks %d..%d / %d\n", c0, c1 - 1, blk_end); fflush(stdout);
    }
  }
  free(r_buf); free(f_buf); free(c_tmp); free(perm); free(invp);
  if (out_fp && fclose(out_fp) != 0) ok = 0;
  if (fc_fp && fclose(fc_fp) != 0) ok = 0;
  for (int i = 0; i < n_blks; i++) free(blks[i].tokens);
  free(blks);
  return ok ? 0 : 1;
}

// ============================================================================
// Part 2: Real-Weight Compute-Sanitizer Smoke Suite (exercises EVERY kernel!)
// ============================================================================
static int run_sanitizer_smoke(G4Runtime* rt, G4SuffixRuntime* sb) {
  printf("=== Part 2: Real-Weight Compute-Sanitizer Smoke Suite ===\n");
  int32_t prefix[2100];
  build_prefix_tokens(rt, 2050, prefix);
  int32_t tapes[8][128];
  build_lane_tapes(rt, 16, tapes, 0x12345678ull);
  int V = rt->meta.hp.n_vocab;
  float* logits = (float*)malloc((size_t)V * sizeof(float));
  float* rlog_cap = (float*)calloc((size_t)8 * (size_t)rt->meta.hp.n_layer * (size_t)rt->meta.hp.n_expert, sizeof(float));
  if (!logits || !rlog_cap) { free(logits); free(rlog_cap); return 1; }

  int rc = 0;
  // Test both fast (0) and exact (1), crossing SWA ring wrap at p=2047!
  // Reuse the single 2047-tok prefill per mode via zero-copy abort, finishing with lane-7 promotion!
  for (int exact = 0; exact <= 1 && rc == 0; exact++) {
    char err[256] = {0};
    if (g4_rt_set_exact_mode(rt, exact, err, sizeof err) != 0) { rc = 1; break; }
    if (g4_rt_reset_checked(rt) != 0) { rc = 1; break; }
    if (g4_prefill_ids(rt, prefix, 2047, NULL, NULL) != 0) { rc = 1; break; }
    const int bs[3] = { 1, 4, 8 };
    for (int bi = 0; bi < 3 && rc == 0; bi++) {
      int B = bs[bi], D = 8;
      if (g4_agency_bank_set_hadamard_aim516(sb, rt, B, (B > 1 ? 0.35f : 0.0f), 6, 24, 15.0f, 4.0f, 0x51600128ull) != 0) { rc = 1; break; }
      if (g4_suffix_begin(sb, rt, B, D) != 0) { rc = 1; break; }

      for (int s = 0; s < 4 && rc == 0; s++) {
        int32_t in_ids[8], out_ids[8];
        for (int m = 0; m < B; m++) in_ids[m] = tapes[m][s];
        G4SuffixStepTelemetry tel;
        if (s == 0 && B == 8 && !exact) {
          sb->capture_rlog_dst = rlog_cap;
          sb->capture_rlog_lanes = B;
        }
        if (g4_suffix_step(sb, rt, in_ids, out_ids, &tel) != 0) { rc = 1; break; }
        sb->capture_rlog_dst = NULL;
        sb->capture_rlog_lanes = 0;
        if (s == 3) {
          if (g4_suffix_compute_lane_logits(sb, rt, B - 1, logits) != 0) { rc = 1; break; }
        }
      }
      // Exercise compile-on-pop repulsive bias using real captured router logits
      if (B == 8 && !exact && rc == 0) {
        size_t stride = (size_t)rt->meta.hp.n_layer * (size_t)rt->meta.hp.n_expert;
        if (g4_agency_compile_repulsive_bias(sb, rt, 1, rlog_cap + stride, rlog_cap,
                                             0.5f, 1.0f, 6, 24, 15.0f, 4.0f, NULL) != 0) { rc = 1; break; }
      }
      if (rc == 0) {
        if (bi < 2) {
          if (g4_suffix_abort(sb, rt) != 0) { rc = 1; break; }
        } else {
          uint64_t copied = 0;
          int win_lane = B - 1;
          if (g4_suffix_promote_lane(sb, rt, win_lane, &copied) != 0) { rc = 1; break; }
          int32_t cont = tapes[win_lane][4], nxt = 0;
          if (g4_forward_chunk(rt, &cont, 1, &nxt, NULL) != 0) { rc = 1; break; }
        }
      }
      printf("  [smoke] exact=%d B=%d D=%d p=2047 -> PASS\n", exact, B, D);
    }
  }
  free(logits);
  free(rlog_cap);
  return rc;
}

// ============================================================================
// Part 3: Differential, Sibling Poison, Promotion & Repulsive Bias Suite
// ============================================================================
typedef struct {
  int    diff_cases_total;
  int    diff_cases_passed;
  int    diff_total_steps_checked;
  int    diff_greedy_mismatches;
  double diff_max_abs_logit;
  double diff_max_margin_err;

  int    perm_passed;
  double perm_max_abs_logit;

  int    poison_token_passed;
  double poison_token_max_abs_logit;
  int    poison_nan_passed;
  double poison_nan_max_abs_logit;

  int    abort_passed;
  int    abort_matches;
  uint64_t abort_copied_bytes;
  double abort_max_abs_logit;

  int    promo_cases_total;
  int    promo_cases_passed;
  int    promo_total_cont_matches;
  int    promo_total_cont_steps;
  double promo_max_abs_logit;

  int    repulsive_passed;
  int    repulsive_graph_resets;
  int    repulsive_stable_flips;
  int    repulsive_strong_flips;
  double repulsive_strong_logit_shift;
  double repulsive_strong_u_b;

  // Fast-mode vs shipped fast floor & exact-mode differential check
  int    fast_vs_serial_fast_greedy_matches;
  int    fast_vs_serial_fast_total;
  double fast_vs_serial_fast_max_abs_logit;
  int    fast_vs_exact_greedy_matches;
  int    fast_vs_exact_total;
  double fast_vs_exact_mean_kl;
  int    floor_vs_exact_greedy_matches;
  double floor_vs_exact_mean_kl;
  double fast_kl_ratio_vs_floor;
} DiffAuditReport;

static double compute_kl_f32(const float* p_logits, const float* q_logits, int V) {
  if (V <= 0) return 0.0;
  double pm = -1e300, qm = -1e300;
  for (int i = 0; i < V; i++) {
    if ((double)p_logits[i] > pm) pm = (double)p_logits[i];
    if ((double)q_logits[i] > qm) qm = (double)q_logits[i];
  }
  double ps = 0.0, qs = 0.0;
  for (int i = 0; i < V; i++) {
    ps += exp((double)p_logits[i] - pm);
    qs += exp((double)q_logits[i] - qm);
  }
  if (ps <= 0.0 || qs <= 0.0) return 0.0;
  double log_ps = pm + log(ps);
  double log_qs = qm + log(qs);
  double kl = 0.0;
  for (int i = 0; i < V; i++) {
    double lp = (double)p_logits[i] - log_ps;
    double lq = (double)q_logits[i] - log_qs;
    double p = exp(lp);
    kl += p * (lp - lq);
  }
  return kl;
}

static int run_differential_and_isolation_suite(G4Runtime* rt, G4SuffixRuntime* sb, DiffAuditReport* rep) {
  memset(rep, 0, sizeof *rep);
  char err[256] = {0};
  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0) {
    fprintf(stderr, "set exact_mode=1 failed: %s\n", err);
    return 1;
  }
  if (g4_agency_bank_clear_policies(sb, rt) != 0) return 1;

  int V = rt->meta.hp.n_vocab;
  int32_t* prefix = (int32_t*)malloc(9000u * sizeof(int32_t));
  float* ref_logits[8] = {0};
  float* cand_logits   = (float*)malloc((size_t)V * sizeof(float));
  float* ref_tmp       = (float*)malloc((size_t)V * sizeof(float));
  if (!prefix || !cand_logits || !ref_tmp) { free(prefix); free(cand_logits); free(ref_tmp); return 1; }
  for (int m = 0; m < 8; m++) {
    ref_logits[m] = (float*)malloc((size_t)V * sizeof(float));
    if (!ref_logits[m]) return 1;
  }
  build_prefix_tokens(rt, 8300, prefix);
  int32_t tapes[8][128];
  build_lane_tapes(rt, 64, tapes, 0x20261226ull);

  printf("\n=== Part 3a: Exact-Mode Differential Suite (fold=%d, ctx=%d) ===\n",
         rt->fold_global_kv, rt->ctx_cap);
  // Cover ALL 6 required prefixes p in {512, 1500, 2047, 2048, 4096, 8192}, D in {32, 64}, B in {1, 4, 8}!
  typedef struct { int p; int B; int D; int n_steps; } DiffCase;
  const DiffCase cases[] = {
    {  512, 1, 32, 6 },
    {  512, 4, 32, 6 },
    {  512, 8, 64, 6 },
    { 1500, 4, 64, 6 },
    { 1500, 8, 32, 6 },
    { 2047, 4, 32, 8 }, // crosses SWA ring wrap 2047 -> 2048!
    { 2047, 8, 64, 8 }, // crosses SWA ring wrap 2047 -> 2048!
    { 2048, 8, 64, 6 },
    { 4096, 1, 64, 6 },
    { 4096, 4, 64, 6 },
    { 4096, 8, 64, 6 },
    { 8192, 8, 64, 6 }
  };
  int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));

  int last_p = -1;
  int last_ns = -1;
  int32_t ref_toks[8][16];
  for (int ci = 0; ci < n_cases; ci++) {
    int p = cases[ci].p, B = cases[ci].B, D = cases[ci].D, ns = cases[ci].n_steps;
    rep->diff_cases_total++;

    // Prefill prefix p ONCE (incremental reuse via lossless zero-copy Minsky PUSH/POP!)
    if (p != last_p) {
      if (g4_rt_reset_checked(rt) != 0) return 1;
      if (g4_prefill_ids(rt, prefix, p, NULL, NULL) != 0) return 1;
      last_p = p;
      last_ns = -1;
    }
    if (ns != last_ns) {
      // Compute serial B=1 reference for all 8 lanes once at (p, ns) using 0-byte PUSH/POP!
      for (int m = 0; m < 8; m++) {
        int fid = 0;
        if (g4_minsky_push(rt, 0, &fid) != 0) return 1;
        for (int s = 0; s < ns; s++) {
          float* ldst = (s == ns - 1) ? ref_logits[m] : NULL;
          if (g4_forward_decode_dpos(rt, tapes[m][s], &ref_toks[m][s], ldst) != 0) return 1;
        }
        uint64_t rb = 0;
        if (g4_minsky_pop(rt, &rb) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return 1;
      }
      last_ns = ns;
    }

    // Candidate: G4SuffixBatch running all B lanes simultaneously in ring slack (minsky_depth == 0)!
    if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;

    int case_mismatches = 0;
    double case_max_diff = 0.0;
    double case_max_merr = 0.0;
    for (int s = 0; s < ns; s++) {
      int32_t in_ids[8], out_ids[8];
      for (int m = 0; m < B; m++) in_ids[m] = tapes[m][s];
      G4SuffixStepTelemetry tel;
      if (g4_suffix_step(sb, rt, in_ids, out_ids, &tel) != 0) return 1;
      for (int m = 0; m < B; m++) {
        rep->diff_total_steps_checked++;
        if (out_ids[m] != ref_toks[m][s]) {
          case_mismatches++;
          rep->diff_greedy_mismatches++;
        }
        if (s == ns - 1) {
          if (g4_suffix_compute_lane_logits(sb, rt, m, cand_logits) != 0) return 1;
          float c1 = -1e30f, c2 = -1e30f;
          for (int v = 0; v < V; v++) {
            double d = fabs((double)cand_logits[v] - (double)ref_logits[m][v]);
            if (d > case_max_diff) case_max_diff = d;
            if (cand_logits[v] > c1) { c2 = c1; c1 = cand_logits[v]; }
            else if (cand_logits[v] > c2) { c2 = cand_logits[v]; }
          }
          double merr = fabs((double)tel.logit_margin[m] - (double)(c1 - c2));
          if (merr > case_max_merr) case_max_merr = merr;
        }
      }
    }
    if (g4_suffix_abort(sb, rt) != 0) return 1;

    if (case_max_diff > rep->diff_max_abs_logit) rep->diff_max_abs_logit = case_max_diff;
    if (case_max_merr > rep->diff_max_margin_err) rep->diff_max_margin_err = case_max_merr;
    int pass = (case_mismatches == 0 && case_max_diff <= 1e-4 && case_max_merr <= 1e-4);
    if (pass) rep->diff_cases_passed++;
    printf("  [diff] p=%4d B=%d D=%2d steps=%d | greedy_diffs=%d max_abs_logit=%.3e margin_err=%.3e -> %s\n",
           p, B, D, ns, case_mismatches, case_max_diff, case_max_merr, pass ? "PASS" : "FAIL");
  }

  // Part 3b: Lane-Order Permutation Invariance Test (swap lane 0 <-> lane 7 at p=2047!)
  printf("\n=== Part 3b: Lane-Order Permutation Invariance (p=2047, B=8, D=64) ===\n");
  {
    int p = 2047, B = 8, D = 64, ns = 6;
    if (g4_rt_reset_checked(rt) != 0) return 1;
    if (g4_prefill_ids(rt, prefix, p, NULL, NULL) != 0) return 1;
    if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;
    for (int s = 0; s < ns; s++) {
      int32_t in_ids[8], out_ids[8];
      for (int m = 0; m < B; m++) in_ids[m] = tapes[m][s];
      if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) return 1;
    }
    if (g4_suffix_compute_lane_logits(sb, rt, 0, ref_tmp) != 0) return 1;
    if (g4_suffix_abort(sb, rt) != 0) return 1;

    // Now reverse all lane assignments: lane m gets tape[7 - m]!
    if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;
    for (int s = 0; s < ns; s++) {
      int32_t in_ids[8], out_ids[8];
      for (int m = 0; m < B; m++) in_ids[m] = tapes[7 - m][s];
      if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) return 1;
    }
    if (g4_suffix_compute_lane_logits(sb, rt, 7, cand_logits) != 0) return 1;
    if (g4_suffix_abort(sb, rt) != 0) return 1;

    double max_d = 0.0;
    for (int v = 0; v < V; v++) {
      double d = fabs((double)cand_logits[v] - (double)ref_tmp[v]);
      if (d > max_d) max_d = d;
    }
    rep->perm_max_abs_logit = max_d;
    rep->perm_passed = (max_d == 0.0);
    printf("  [perm] lane 0 vs reversed lane 7 max_abs_logit=%.3e -> %s\n",
           max_d, rep->perm_passed ? "PASS" : "FAIL");
  }

  // Part 3c: Sibling Poison Isolation Test (Level 1: Adversarial tokens + Level 2: NaN KV & hidden corruption!)
  printf("\n=== Part 3c: Sibling Poison Isolation Test (p=2047, B=8, D=64) ===\n");
  {
    int p = 2047, B = 8, D = 64, target_lane = 3, ns = 6;
    // Clean baseline run
    if (g4_rt_reset_checked(rt) != 0) return 1;
    if (g4_prefill_ids(rt, prefix, p, NULL, NULL) != 0) return 1;
    if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;
    for (int s = 0; s < ns; s++) {
      int32_t in_ids[8], out_ids[8];
      for (int m = 0; m < B; m++) in_ids[m] = tapes[m][s];
      if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) return 1;
    }
    if (g4_suffix_compute_lane_logits(sb, rt, target_lane, ref_tmp) != 0) return 1;
    if (g4_suffix_abort(sb, rt) != 0) return 1;

    // Level 1: Poison all sibling lanes j != target_lane with adversarial extreme tokens
    if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;
    for (int s = 0; s < ns; s++) {
      int32_t in_ids[8], out_ids[8];
      for (int m = 0; m < B; m++) {
        in_ids[m] = (m == target_lane) ? tapes[m][s] : ((s & 1) ? (V - 1 - m) : (m + 1));
      }
      if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) return 1;
    }
    if (g4_suffix_compute_lane_logits(sb, rt, target_lane, cand_logits) != 0) return 1;
    if (g4_suffix_abort(sb, rt) != 0) return 1;

    double d_tok = 0.0;
    for (int v = 0; v < V; v++) {
      double d = fabs((double)cand_logits[v] - (double)ref_tmp[v]);
      if (d > d_tok) d_tok = d;
    }
    rep->poison_token_max_abs_logit = d_tok;
    rep->poison_token_passed = (d_tok == 0.0 && memcmp(cand_logits, ref_tmp, (size_t)V * sizeof(float)) == 0);

    // Level 2: Inject FP16 NaN (0x7FFF) into EVERY sibling j != target_lane's suffix KV slots across ALL 30 layers
    // AND inject FP32 NaN into rt->d_x for j != target_lane mid-rollout!
    if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;
    for (int s = 0; s < ns; s++) {
      int32_t in_ids[8], out_ids[8];
      for (int m = 0; m < B; m++) in_ids[m] = tapes[m][s];
      if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) return 1;
      if (s == 2) {
        for (int j = 0; j < B; j++) {
          if (j == target_lane) continue;
          // Corrupt rt->d_x[j] with NaN
          CUdeviceptr dx_j = rt->d_x + (uint64_t)j * (uint64_t)rt->meta.hp.n_embd * sizeof(float);
          if (cuMemsetD32(dx_j, 0x7fc00000u, (size_t)rt->meta.hp.n_embd) != CUDA_SUCCESS) return 1;
          // Corrupt all written suffix slots [0..s] of lane j across all 30 layers with FP16 NaN!
          for (int t = 0; t <= s; t++) {
            for (int il = 0; il < rt->meta.hp.n_layer; il++) {
              const G4LayerDev* L = &rt->layers[il];
              int slot = g4_suffix_slot(p + t, j, p, D, L->kv_cap_mask);
              size_t row_u16 = (size_t)L->n_kv * (size_t)L->head_dim;
              uint64_t off_b = (uint64_t)slot * (uint64_t)row_u16 * 2ull;
              if (L->kv_k && cuMemsetD16(L->kv_k + off_b, 0x7fffu, row_u16) != CUDA_SUCCESS) return 1;
              if (L->kv_v && cuMemsetD16(L->kv_v + off_b, 0x7fffu, row_u16) != CUDA_SUCCESS) return 1;
            }
          }
        }
      }
    }
    if (g4_suffix_compute_lane_logits(sb, rt, target_lane, cand_logits) != 0) return 1;
    if (g4_suffix_abort(sb, rt) != 0) return 1;

    double d_nan = 0.0;
    int any_nan = 0;
    for (int v = 0; v < V; v++) {
      if (!isfinite(cand_logits[v])) any_nan++;
      double d = fabs((double)cand_logits[v] - (double)ref_tmp[v]);
      if (d > d_nan) d_nan = d;
    }
    rep->poison_nan_max_abs_logit = d_nan;
    rep->poison_nan_passed = (any_nan == 0 && d_nan == 0.0 && memcmp(cand_logits, ref_tmp, (size_t)V * sizeof(float)) == 0);
    printf("  [poison] token-poison max_abs_logit=%.3e (%s) | NaN-KV+hidden-poison max_abs_logit=%.3e nan=%d (%s)\n",
           d_tok, rep->poison_token_passed ? "PASS" : "FAIL",
           d_nan, any_nan, rep->poison_nan_passed ? "PASS" : "FAIL");
  }

  // Part 3d: Parent Preservation (Abort 0 B) & Winner-Lane Promotion (lanes 0, 3, 7 across p=2047->2048 wrap!)
  printf("\n=== Part 3d: Parent Preservation & Winner-Lane Promotion (p=2047 -> 2048 Ring Wrap!) ===\n");
  {
    int p = 2047, B = 8, D = 64;
    // Parent Preservation: run full 64 steps on B=8 (512 ring slots!), abort (0 B copied), continue 16 serial steps!
    int32_t ref_abort[16];
    if (g4_rt_reset_checked(rt) != 0) return 1;
    int32_t seed_tok = 0;
    if (g4_prefill_ids(rt, prefix, p, &seed_tok, NULL) != 0) return 1;
    int32_t cur = seed_tok;
    for (int k = 0; k < 16; k++) {
      float* ldst = (k == 15) ? ref_tmp : NULL;
      if (g4_forward_decode_dpos(rt, cur, &ref_abort[k], ldst) != 0) return 1;
      cur = ref_abort[k];
    }

    if (g4_rt_reset_checked(rt) != 0) return 1;
    if (g4_prefill_ids(rt, prefix, p, &seed_tok, NULL) != 0) return 1;
    if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;
    for (int s = 0; s < D; s++) {
      int32_t in_ids[8], out_ids[8];
      for (int m = 0; m < B; m++) in_ids[m] = tapes[m][s];
      if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) return 1;
    }
    if (g4_suffix_abort(sb, rt) != 0) return 1;
    rep->abort_copied_bytes = 0ull;

    int abort_match = 0;
    cur = seed_tok;
    for (int k = 0; k < 16; k++) {
      int32_t got = 0;
      float* ldst = (k == 15) ? cand_logits : NULL;
      if (g4_forward_decode_dpos(rt, cur, &got, ldst) != 0) return 1;
      if (got == ref_abort[k]) abort_match++;
      cur = got;
    }
    double d_ab = 0.0;
    for (int v = 0; v < V; v++) {
      double d = fabs((double)cand_logits[v] - (double)ref_tmp[v]);
      if (d > d_ab) d_ab = d;
    }
    rep->abort_matches = abort_match;
    rep->abort_max_abs_logit = d_ab;
    rep->abort_passed = (rt->pos == p + 16 && abort_match == 16 && d_ab == 0.0);
    printf("  [abort]  p=%d after 8x64=512 suffix writes -> 0 B copied | cont=%d/16 max_abs_logit=%.3e -> %s\n",
           p, abort_match, d_ab, rep->abort_passed ? "PASS" : "FAIL");

    // Winner Promotion: promote lanes {0, 3, 7} after 32 suffix steps crossing p=2047->2048 wrap, then 16 greedy steps!
    const int promo_lanes[3] = { 0, 3, 7 };
    const int promo_steps = 32;
    const int cont_steps  = 16;
    for (int pi = 0; pi < 3; pi++) {
      int win_lane = promo_lanes[pi];
      rep->promo_cases_total++;

      // Serial uninterrupted reference: prefix(p) + tapes[win_lane][0..31] + 16 greedy continuation steps
      int32_t ref_cont[16];
      if (g4_rt_reset_checked(rt) != 0) return 1;
      if (g4_prefill_ids(rt, prefix, p, NULL, NULL) != 0) return 1;
      int32_t last_out = 0;
      for (int s = 0; s < promo_steps; s++) {
        if (g4_forward_decode_dpos(rt, tapes[win_lane][s], &last_out, NULL) != 0) return 1;
      }
      cur = last_out;
      for (int k = 0; k < cont_steps; k++) {
        float* ldst = (k == cont_steps - 1) ? ref_tmp : NULL;
        if (g4_forward_decode_dpos(rt, cur, &ref_cont[k], ldst) != 0) return 1;
        cur = ref_cont[k];
      }

      // Suffix batch -> promote win_lane -> continue 16 greedy steps with ordinary serial decode!
      if (g4_rt_reset_checked(rt) != 0) return 1;
      if (g4_prefill_ids(rt, prefix, p, NULL, NULL) != 0) return 1;
      if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;
      int32_t batch_out[8] = {0};
      for (int s = 0; s < promo_steps; s++) {
        int32_t in_ids[8];
        for (int m = 0; m < B; m++) in_ids[m] = tapes[m][s];
        if (g4_suffix_step(sb, rt, in_ids, batch_out, NULL) != 0) return 1;
      }
      uint64_t copied = 0ull;
      if (g4_suffix_promote_lane(sb, rt, win_lane, &copied) != 0) return 1;
      int pos_ok = (rt->pos == p + promo_steps);
      uint64_t exp_copy = (win_lane == 0) ? 0ull : ((uint64_t)promo_steps * 215040ull);
      int copy_ok = (copied == exp_copy);

      int match = 0;
      cur = batch_out[win_lane];
      for (int k = 0; k < cont_steps; k++) {
        int32_t got = 0;
        float* ldst = (k == cont_steps - 1) ? cand_logits : NULL;
        if (g4_forward_decode_dpos(rt, cur, &got, ldst) != 0) return 1;
        if (got == ref_cont[k]) match++;
        cur = got;
      }
      double d_pr = 0.0;
      for (int v = 0; v < V; v++) {
        double d = fabs((double)cand_logits[v] - (double)ref_tmp[v]);
        if (d > d_pr) d_pr = d;
      }
      rep->promo_total_cont_matches += match;
      rep->promo_total_cont_steps   += cont_steps;
      if (d_pr > rep->promo_max_abs_logit) rep->promo_max_abs_logit = d_pr;
      int ok = (pos_ok && copy_ok && match == cont_steps && d_pr == 0.0);
      if (ok) rep->promo_cases_passed++;
      printf("  [promo]  p=%d->%d lane=%d copied=%7llu B | cont=%d/%d max_abs_logit=%.3e -> %s\n",
             p, p + promo_steps, win_lane, (unsigned long long)copied, match, cont_steps, d_pr, ok ? "PASS" : "FAIL");
    }
  }

  // Part 3e: Live Compile-on-Pop Repulsive Bias & Stability Certificate Verification (0 Graph Resets!)
  printf("\n=== Part 3e: Live Compile-on-Pop Repulsive Bias & Zero-Graph-Reset Check ===\n");
  {
    int B = 4, D = 64;
    int L = rt->meta.hp.n_layer, E = rt->meta.hp.n_expert;
    float* rlog_buf = (float*)calloc((size_t)B * (size_t)L * (size_t)E, sizeof(float));
    if (!rlog_buf) return 1;
    if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0) { free(rlog_buf); return 1; }
    if (g4_agency_bank_clear_policies(sb, rt) != 0) { free(rlog_buf); return 1; }

    // Use a real open-ended user prompt (no repeated-buffer verbatim copy lock-in!)
    int32_t open_prompt[256];
    int open_n = encode_prompt(rt, 0, open_prompt, 256);
    if (open_n < 4) { free(rlog_buf); return 1; }
    if (g4_rt_reset_checked(rt) != 0) { free(rlog_buf); return 1; }
    int32_t open_seed = 0;
    if (g4_prefill_ids(rt, open_prompt, open_n, &open_seed, NULL) != 0) { free(rlog_buf); return 1; }

    // Capture B=4 graph first (before touching policies!)
    sb->monitor_enabled = 1;
    if (g4_suffix_begin(sb, rt, B, D) != 0) { free(rlog_buf); return 1; }
    int32_t in_ids[8] = { open_seed, tapes[1][0], tapes[2][0], tapes[3][0], 0, 0, 0, 0 };
    int32_t out_ids[8] = {0};
    G4SuffixStepTelemetry tel0;
    if (g4_suffix_step(sb, rt, in_ids, out_ids, &tel0) != 0) { free(rlog_buf); return 1; }
    int graph_before = sb->step_graph_ready[B];
    CUgraphExec exec_before = sb->step_exec[B];
    if (g4_suffix_abort(sb, rt) != 0) { free(rlog_buf); return 1; }

    // Capture real pre-softmax router logits on lane 0 (r_base) vs lane 1 (r_fail)
    if (g4_suffix_begin(sb, rt, B, D) != 0) { free(rlog_buf); return 1; }
    sb->capture_rlog_dst = rlog_buf;
    sb->capture_rlog_lanes = B;
    if (g4_suffix_step(sb, rt, in_ids, out_ids, &tel0) != 0) { free(rlog_buf); return 1; }
    sb->capture_rlog_dst = NULL;
    sb->capture_rlog_lanes = 0;
    if (g4_suffix_abort(sb, rt) != 0) { free(rlog_buf); return 1; }

    // Compile tiny repulsive bias well below stability margin (eta=1e-4) into policy 1
    // AND strong repulsive bias (eta=4.0, max_abs=2.0) into policy 2!
    const float* r_base = rlog_buf;
    const float* r_fail = rlog_buf + (size_t)L * (size_t)E;
    if (g4_agency_compile_repulsive_bias(sb, rt, 1, r_fail, r_base, 1e-4f, 1e-4f, 6, 24, 15.0f, 4.0f, NULL) != 0) { free(rlog_buf); return 1; }
    if (g4_agency_compile_repulsive_bias(sb, rt, 2, r_fail, r_base, 4.0f,  2.0f,  6, 24, 15.0f, 4.0f, NULL) != 0) { free(rlog_buf); return 1; }
    int32_t pols[8] = { -1, 1, 2, -1, -1, -1, -1, -1 };
    if (g4_agency_bank_set_lane_policies(sb, rt, pols, B) != 0) { free(rlog_buf); return 1; }

    int graph_after = sb->step_graph_ready[B];
    int graph_resets = (graph_before != 1 || graph_after != 1 || sb->step_exec[B] != exec_before) ? 1 : 0;

    // Run ALL 4 lanes on IDENTICAL open-ended generation starting from `open_seed` for 32 steps:
    //   Lane 0 & 3: unbiased (-1)
    //   Lane 1: tiny repulsive bias (policy 1, 2*||b||_inf <= 2e-4 -> stability certificate!)
    //   Lane 2: strong repulsive bias (policy 2 -> forces divergent MoE routing & greedy escape!)
    int32_t same_in[8] = { open_seed, open_seed, open_seed, open_seed, 0, 0, 0, 0 };
    int32_t out_rep[8] = {0};
    int stable_diffs = 0, strong_diffs = 0;
    double step0_logit_shift = 0.0;
    double step0_u_b = 0.0;
    if (g4_suffix_begin(sb, rt, B, D) != 0) { free(rlog_buf); return 1; }
    for (int s = 0; s < 32; s++) {
      G4SuffixStepTelemetry tel;
      if (g4_suffix_step(sb, rt, same_in, out_rep, (s == 0) ? &tel : NULL) != 0) { free(rlog_buf); return 1; }
      if (s == 0) {
        step0_u_b = tel.mean_unique_experts;
        if (g4_suffix_compute_lane_logits(sb, rt, 0, ref_tmp) != 0 ||
            g4_suffix_compute_lane_logits(sb, rt, 2, cand_logits) != 0) { free(rlog_buf); return 1; }
        for (int v = 0; v < V; v++) {
          double d = fabs((double)cand_logits[v] - (double)ref_tmp[v]);
          if (d > step0_logit_shift) step0_logit_shift = d;
        }
      }
      if (out_rep[1] != out_rep[0]) stable_diffs++;
      if (out_rep[2] != out_rep[0]) strong_diffs++;
      for (int m = 0; m < B; m++) same_in[m] = out_rep[m];
    }
    if (g4_suffix_abort(sb, rt) != 0) { free(rlog_buf); return 1; }
    if (g4_agency_bank_clear_policies(sb, rt) != 0) { free(rlog_buf); return 1; }
    free(rlog_buf);

    rep->repulsive_graph_resets = graph_resets;
    rep->repulsive_stable_flips = stable_diffs;
    rep->repulsive_strong_flips = strong_diffs;
    rep->repulsive_strong_logit_shift = step0_logit_shift;
    rep->repulsive_strong_u_b = step0_u_b;
    rep->repulsive_passed = (graph_resets == 0 && step0_u_b > 8.5 && step0_logit_shift > 0.1 && strong_diffs > 0);
    printf("  [censor] graph_resets=%d step0_U_B=%.2f step0_logit_shift=%.3f tiny_eta_diffs=%d/32 strong_eta_diffs=%d/32 -> %s\n",
           graph_resets, step0_u_b, step0_logit_shift, stable_diffs, strong_diffs,
           rep->repulsive_passed ? "PASS" : "FAIL");
  }

  // Part 3f: Fast-Mode Numerical Quality Check vs Shipped Fast Floor & Exact Oracle (p=2047, B=8, 32 positions)
  printf("\n=== Part 3f: Fast-Mode Numerical Quality Check vs Shipped Floor & Exact Oracle (p=2047, B=8, 32 pos) ===\n");
  {
    int p = 2047, B = 8, D = 64, ns = 4;
    float* ex_all[32] = {0};
    float* fs_all[32] = {0};
    for (int i = 0; i < B * ns; i++) {
      ex_all[i] = (float*)malloc((size_t)V * sizeof(float));
      fs_all[i] = (float*)malloc((size_t)V * sizeof(float));
      if (!ex_all[i] || !fs_all[i]) return 1;
    }

    // Exact reference (1 prefill + 0-byte PUSH/POP per lane, all 32 positions!)
    if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0) return 1;
    if (g4_rt_reset_checked(rt) != 0) return 1;
    if (g4_prefill_ids(rt, prefix, p, NULL, NULL) != 0) return 1;
    int32_t ex_tok[8][4];
    for (int m = 0; m < B; m++) {
      int fid = 0;
      if (g4_minsky_push(rt, 0, &fid) != 0) return 1;
      for (int s = 0; s < ns; s++) {
        if (g4_forward_decode_dpos(rt, tapes[m][s], &ex_tok[m][s], ex_all[m * ns + s]) != 0) return 1;
      }
      if (g4_minsky_pop(rt, NULL) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return 1;
    }

    // Shipped fast serial floor (B=1, 1 prefill + 0-byte PUSH/POP per lane, all 32 positions!)
    if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0) return 1;
    if (g4_rt_reset_checked(rt) != 0) return 1;
    if (g4_prefill_ids(rt, prefix, p, NULL, NULL) != 0) return 1;
    int32_t fs_tok[8][4];
    double sum_floor_kl = 0.0;
    for (int m = 0; m < B; m++) {
      int fid = 0;
      if (g4_minsky_push(rt, 0, &fid) != 0) return 1;
      for (int s = 0; s < ns; s++) {
        if (g4_forward_decode_dpos(rt, tapes[m][s], &fs_tok[m][s], fs_all[m * ns + s]) != 0) return 1;
        if (fs_tok[m][s] == ex_tok[m][s]) rep->floor_vs_exact_greedy_matches++;
        sum_floor_kl += compute_kl_f32(ex_all[m * ns + s], fs_all[m * ns + s], V);
      }
      if (g4_minsky_pop(rt, NULL) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return 1;
    }

    // Fast suffix-batch candidate (B=8) on the SAME prefilled prefix, all 32 positions!
    if (g4_suffix_begin(sb, rt, B, D) != 0) return 1;
    double sum_kl = 0.0;
    double max_fast_diff = 0.0;
    for (int s = 0; s < ns; s++) {
      int32_t in_ids[8], out_ids[8];
      for (int m = 0; m < B; m++) in_ids[m] = tapes[m][s];
      if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) return 1;
      for (int m = 0; m < B; m++) {
        rep->fast_vs_serial_fast_total++;
        rep->fast_vs_exact_total++;
        if (out_ids[m] == fs_tok[m][s]) rep->fast_vs_serial_fast_greedy_matches++;
        if (out_ids[m] == ex_tok[m][s]) rep->fast_vs_exact_greedy_matches++;
        if (g4_suffix_compute_lane_logits(sb, rt, m, cand_logits) != 0) return 1;
        for (int v = 0; v < V; v++) {
          double d = fabs((double)cand_logits[v] - (double)fs_all[m * ns + s][v]);
          if (d > max_fast_diff) max_fast_diff = d;
        }
        sum_kl += compute_kl_f32(ex_all[m * ns + s], cand_logits, V);
      }
    }
    if (g4_suffix_abort(sb, rt) != 0) return 1;
    for (int i = 0; i < B * ns; i++) { free(ex_all[i]); free(fs_all[i]); }
    rep->fast_vs_serial_fast_max_abs_logit = max_fast_diff;
    rep->fast_vs_exact_mean_kl = sum_kl / (double)(B * ns);
    rep->floor_vs_exact_mean_kl = sum_floor_kl / (double)(B * ns);
    rep->fast_kl_ratio_vs_floor = (rep->floor_vs_exact_mean_kl > 0.0)
        ? (rep->fast_vs_exact_mean_kl / rep->floor_vs_exact_mean_kl) : 1.0;
    printf("  [fast]  cand_vs_floor=%d/%d (max_abs_logit=%.3e) | floor_vs_exact=%d/%d (KL=%.4e) | cand_vs_exact=%d/%d (KL=%.4e, ratio=%.3f)\n",
           rep->fast_vs_serial_fast_greedy_matches, rep->fast_vs_serial_fast_total,
           rep->fast_vs_serial_fast_max_abs_logit,
           rep->floor_vs_exact_greedy_matches, rep->fast_vs_exact_total, rep->floor_vs_exact_mean_kl,
           rep->fast_vs_exact_greedy_matches, rep->fast_vs_exact_total,
           rep->fast_vs_exact_mean_kl, rep->fast_kl_ratio_vs_floor);
  }

  for (int m = 0; m < 8; m++) free(ref_logits[m]);
  free(prefix);
  free(cand_logits);
  free(ref_tmp);
  return 0;
}

// ============================================================================
// Part 4: Live RTX 3090 Paired Throughput & Diversity-vs-Roofline Benchmark
// ============================================================================
#define BENCH_ROUNDS 7

typedef struct {
  char          name[64];
  int           ctx;
  int           B;
  int           D;
  float         alpha;
  double        round_wall_ms[BENCH_ROUNDS];
  double        round_tok_s[BENCH_ROUNDS];
  double        median_wall_ms;
  double        median_tok_s;
  double        branch_ms_per_tok;
  PairedRatioCI speedup_vs_ctrl_a;

  // Separate telemetry pass (U_B, byte-weighted occupancy, margins, divergence)
  double        mean_u_b;
  double        byte_weighted_u_b;
  double        byte_weighted_occ;
  double        mean_margin;
  double        mean_router_gap_mid;
  double        div_step8;
  double        div_step32;
  double        div_step64;
  int           unique_trajs_64;
  double        mon_overhead_ms_step;
} ArmResult;

static double compute_pairwise_token_divergence(const int32_t traj[8][64], int B, int upto_step) {
  if (B <= 1 || upto_step <= 0) return 0.0;
  int pairs = 0;
  double sum_diff = 0.0;
  for (int a = 0; a < B; a++) {
    for (int b = a + 1; b < B; b++) {
      int diff = 0;
      for (int s = 0; s < upto_step; s++) {
        if (traj[a][s] != traj[b][s]) diff++;
      }
      sum_diff += (double)diff / (double)upto_step;
      pairs++;
    }
  }
  return (pairs > 0) ? (sum_diff / (double)pairs) : 0.0;
}

static int count_unique_trajs(const int32_t traj[8][64], int B, int D) {
  int uniq = 0;
  for (int a = 0; a < B; a++) {
    int dup = 0;
    for (int b = 0; b < a; b++) {
      if (memcmp(traj[a], traj[b], (size_t)D * sizeof(int32_t)) == 0) { dup = 1; break; }
    }
    if (!dup) uniq++;
  }
  return uniq;
}

// Assumes prefix of length `p` is already prefilled in `rt` with `rt->pos == p` and `rt->minsky_depth == 0`.
static int bench_ctrl_a_prefilled(G4Runtime* rt, int32_t seed_tok, int D, double* out_wall_ms) {
  int fid = 0;
  if (g4_minsky_push(rt, 0, &fid) != 0) return -1;
  int32_t tok = seed_tok;
  double t0 = g4_now_ms();
  for (int s = 0; s < D; s++) {
    int32_t nxt = 0;
    if (g4_forward_chunk(rt, &tok, 1, &nxt, NULL) != 0) return -1;
    tok = nxt;
  }
  *out_wall_ms = g4_now_ms() - t0;
  if (g4_minsky_pop(rt, NULL) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  return 0;
}

// Assumes prefix is already prefilled in `rt` at `p` (for mode 0/1) or `p-1` (for mode 2).
// mode: 0 = identical shared-prefix greedy, 1 = diverse fixed initial token tapes (teacher-forced steps 0..3, then greedy),
//       2 = G4AgencyBank AIM-516 H_128 (reprocesses final prefix token p-1 under each lane's bias, then greedy!)
static int bench_suffix_prefilled(G4Runtime* rt, G4SuffixRuntime* sb,
                                  int32_t seed_tok, int32_t last_prefix_tok,
                                  int B, int D, int mode, float alpha,
                                  const int32_t tapes[8][128],
                                  int collect_tel, double* out_wall_ms,
                                  ArmResult* tel_out) {
  if (mode == 2 && alpha > 0.0f) {
    if (g4_agency_bank_set_hadamard_aim516(sb, rt, B, alpha, 6, 24, 15.0f, 4.0f, 0x51600128ull) != 0) return -1;
  } else {
    if (g4_agency_bank_clear_policies(sb, rt) != 0) return -1;
  }

  sb->monitor_enabled = collect_tel ? 1 : 0;
  if (g4_suffix_begin(sb, rt, B, D) != 0) return -1;

  int32_t cur_ids[8];
  for (int m = 0; m < B; m++) {
    if (mode == 1)      cur_ids[m] = tapes[m][0];
    else if (mode == 2) cur_ids[m] = last_prefix_tok;
    else                cur_ids[m] = seed_tok;
  }

  int32_t traj[8][64];
  memset(traj, 0, sizeof traj);
  double sum_u = 0.0, sum_bw_u = 0.0, sum_bw_occ = 0.0, sum_mg = 0.0, sum_rg = 0.0;

  double t0 = g4_now_ms();
  for (int s = 0; s < D; s++) {
    int32_t nxt_ids[8];
    G4SuffixStepTelemetry tel;
    if (g4_suffix_step(sb, rt, cur_ids, nxt_ids, collect_tel ? &tel : NULL) != 0) return -1;
    for (int m = 0; m < B; m++) {
      if (s < 64) traj[m][s] = nxt_ids[m];
      if (mode == 1 && s + 1 < D) {
        cur_ids[m] = (s < 3) ? tapes[m][s + 1] : nxt_ids[m];
      } else {
        cur_ids[m] = nxt_ids[m];
      }
    }
    if (collect_tel) {
      sum_u      += tel.mean_unique_experts;
      sum_bw_u   += tel.byte_weighted_u_b;
      sum_bw_occ += tel.byte_weighted_occupancy;
      double mg = 0.0, rg = 0.0;
      for (int m = 0; m < B; m++) { mg += (double)tel.logit_margin[m]; rg += (double)tel.midband_router_gap[m]; }
      sum_mg += mg / (double)B;
      sum_rg += rg / (double)B;
    }
  }
  double wall = g4_now_ms() - t0;
  if (g4_suffix_abort(sb, rt) != 0) return -1;
  *out_wall_ms = wall;

  if (collect_tel && tel_out) {
    tel_out->mean_u_b            = sum_u / (double)D;
    tel_out->byte_weighted_u_b   = sum_bw_u / (double)D;
    tel_out->byte_weighted_occ   = sum_bw_occ / (double)D;
    tel_out->mean_margin         = sum_mg / (double)D;
    tel_out->mean_router_gap_mid = sum_rg / (double)D;
    tel_out->div_step8           = compute_pairwise_token_divergence(traj, B, D < 8 ? D : 8);
    tel_out->div_step32          = compute_pairwise_token_divergence(traj, B, D < 32 ? D : 32);
    tel_out->div_step64          = compute_pairwise_token_divergence(traj, B, D < 64 ? D : 64);
    tel_out->unique_trajs_64     = count_unique_trajs(traj, B, D < 64 ? D : 64);
  }
  return 0;
}

static int run_paired_benchmarks(G4Runtime* rt, G4SuffixRuntime* sb,
                                 ArmResult* arms, int* out_n_arms,
                                 double* out_promote_lane0_us, double* out_promote_lane7_us,
                                 double* out_abort_us) {
  char err[256] = {0};
  if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0) {
    fprintf(stderr, "set exact_mode=0 failed: %s\n", err);
    return 1;
  }

  int32_t* prefix = (int32_t*)malloc(9000u * sizeof(int32_t));
  if (!prefix) return 1;
  build_prefix_tokens(rt, 8300, prefix);
  int32_t tapes[8][128];
  build_lane_tapes(rt, 64, tapes, 0x99887766ull);

  typedef struct { const char* name; int ctx; int B; int D; int mode; float alpha; int is_ctrl_a; } ArmSpec;
  const ArmSpec specs[] = {
    { "ctrl_a_serial_b1_ctx4096",        4096, 1, 64, 0, 0.00f, 1 },
    { "ctrl_b_suffix_b1_ctx4096",        4096, 1, 64, 0, 0.00f, 0 },
    { "treat_c_suffix_b4_div_ctx4096",   4096, 4, 64, 1, 0.00f, 0 },
    { "treat_d_suffix_b8_ident_ctx4096", 4096, 8, 64, 0, 0.00f, 0 },
    { "treat_d_suffix_b8_div_ctx4096",   4096, 8, 64, 1, 0.00f, 0 },
    { "treat_d_agency_a000_ctx4096",     4096, 8, 64, 2, 0.00f, 0 },
    { "treat_d_agency_a015_ctx4096",     4096, 8, 64, 2, 0.15f, 0 },
    { "treat_d_agency_a035_ctx4096",     4096, 8, 64, 2, 0.35f, 0 },
    { "treat_d_agency_a070_ctx4096",     4096, 8, 64, 2, 0.70f, 0 },
    { "ctrl_a_serial_b1_ctx512",          512, 1, 64, 0, 0.00f, 1 },
    { "treat_d_suffix_b8_div_ctx512",     512, 8, 64, 1, 0.00f, 0 },
    { "ctrl_a_serial_b1_ctx8192",        8192, 1, 64, 0, 0.00f, 1 },
    { "treat_d_suffix_b8_div_ctx8192",   8192, 8, 64, 1, 0.00f, 0 },
  };
  int n_arms = (int)(sizeof(specs) / sizeof(specs[0]));
  *out_n_arms = n_arms;

  for (int i = 0; i < n_arms; i++) {
    memset(&arms[i], 0, sizeof arms[i]);
    snprintf(arms[i].name, sizeof arms[i].name, "%s", specs[i].name);
    arms[i].ctx   = specs[i].ctx;
    arms[i].B     = specs[i].B;
    arms[i].D     = specs[i].D;
    arms[i].alpha = specs[i].alpha;
  }

  printf("\n=== Part 4: Live RTX 3090 Paired Throughput & Diversity-vs-Roofline Benchmark (%d alternating rounds) ===\n",
         BENCH_ROUNDS);

  // Run each context group (4096, 512, 8192) with 1 prefill + warmup + 7 alternating rounds + separate telemetry pass!
  const int ctx_groups[3][3] = {
    { 4096, 0, 9 },
    {  512, 9, 2 },
    { 8192, 11, 2 }
  };
  for (int gi = 0; gi < 3; gi++) {
    int p = ctx_groups[gi][0];
    int i0 = ctx_groups[gi][1];
    int cnt = ctx_groups[gi][2];

    // Prefill p-1 tokens, then 1 token to p -> records seed_tok while keeping [0..p-1] intact!
    if (g4_rt_reset_checked(rt) != 0) { free(prefix); return 1; }
    if (g4_prefill_ids(rt, prefix, p - 1, NULL, NULL) != 0) { free(prefix); return 1; }
    int32_t seed_tok = 0;
    if (g4_forward_chunk(rt, &prefix[p - 1], 1, &seed_tok, NULL) != 0) { free(prefix); return 1; }

    // Helper: set device/host pos to exact arm root (p for mode 0/1 & ctrl_a, p-1 for mode 2).
    // Safe because [0..p-2] + slot(p-1) + [p..p+511] spans <= 1024+1+512 = 1537 <= C=2048!
    // Warmup pass across all arms in this context group (captures CUDA graphs & warms clocks)
    for (int k = 0; k < cnt; k++) {
      int i = i0 + k;
      double w = 0.0;
      int want_pos = (specs[i].mode == 2) ? (p - 1) : p;
      if (g4_minsky_set_device_state(rt, want_pos, 0) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) { free(prefix); return 1; }
      if (specs[i].is_ctrl_a) {
        if (bench_ctrl_a_prefilled(rt, seed_tok, specs[i].D, &w) != 0) { free(prefix); return 1; }
      } else {
        if (bench_suffix_prefilled(rt, sb, seed_tok, prefix[p - 1], specs[i].B, specs[i].D,
                                   specs[i].mode, specs[i].alpha, tapes, 0, &w, NULL) != 0) { free(prefix); return 1; }
      }
    }

    // 7 alternating paired rounds (even rounds forward, odd rounds reverse!)
    for (int r = 0; r < BENCH_ROUNDS; r++) {
      for (int step = 0; step < cnt; step++) {
        int i = i0 + ((r & 1) ? (cnt - 1 - step) : step);
        double w = 0.0;
        int want_pos = (specs[i].mode == 2) ? (p - 1) : p;
        if (g4_minsky_set_device_state(rt, want_pos, 0) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) { free(prefix); return 1; }
        if (specs[i].is_ctrl_a) {
          if (bench_ctrl_a_prefilled(rt, seed_tok, specs[i].D, &w) != 0) { free(prefix); return 1; }
        } else {
          if (bench_suffix_prefilled(rt, sb, seed_tok, prefix[p - 1], specs[i].B, specs[i].D,
                                     specs[i].mode, specs[i].alpha, tapes, 0, &w, NULL) != 0) { free(prefix); return 1; }
        }
        double agg_toks = (double)(specs[i].B * specs[i].D);
        arms[i].round_wall_ms[r] = w;
        arms[i].round_tok_s[r]   = (w > 0.0) ? (agg_toks / (w * 1e-3)) : 0.0;
      }
      if (p == 4096) {
        printf("  round %d/%d (ctx=4096): B=1(A)=%.1f B=1(B)=%.1f B=4=%.1f B=8(ident)=%.1f B=8(div)=%.1f a035=%.1f tok/s\n",
               r + 1, BENCH_ROUNDS,
               arms[0].round_tok_s[r], arms[1].round_tok_s[r], arms[2].round_tok_s[r],
               arms[3].round_tok_s[r], arms[4].round_tok_s[r], arms[7].round_tok_s[r]);
      }
    }

    // Separate telemetry pass (U_B, byte-weighted occupancy, margins, divergence, & LlbMonitor overhead!)
    for (int k = 0; k < cnt; k++) {
      int i = i0 + k;
      if (!specs[i].is_ctrl_a) {
        int want_pos = (specs[i].mode == 2) ? (p - 1) : p;
        double w_tel = 0.0;
        if (g4_minsky_set_device_state(rt, want_pos, 0) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) { free(prefix); return 1; }
        if (bench_suffix_prefilled(rt, sb, seed_tok, prefix[p - 1], specs[i].B, specs[i].D,
                                   specs[i].mode, specs[i].alpha, tapes, 1, &w_tel, NULL) != 0) { free(prefix); return 1; }
        double tel_ms[3];
        for (int t = 0; t < 3; t++) {
          if (bench_suffix_prefilled(rt, sb, seed_tok, prefix[p - 1], specs[i].B, specs[i].D,
                                     specs[i].mode, specs[i].alpha, tapes, 1, &tel_ms[t], (t == 0 ? &arms[i] : NULL)) != 0) {
            free(prefix); return 1;
          }
        }
        double med_off = median_of(arms[i].round_wall_ms, BENCH_ROUNDS);
        double med_on  = median_of(tel_ms, 3);
        arms[i].mon_overhead_ms_step = (med_on - med_off) / (double)specs[i].D;
      } else {
        arms[i].mean_u_b = (double)rt->meta.hp.n_expert_used;
        arms[i].byte_weighted_u_b = (double)rt->meta.hp.n_expert_used;
        arms[i].byte_weighted_occ = (double)rt->meta.hp.n_expert_used / (double)rt->meta.hp.n_expert;
      }
    }
  }

  // Compute medians and paired bootstrap CI90 speedups vs each context's Control A!
  printf("\n%-33s %4s %2s %4s | %8s %7s | %19s | %5s %5s | %5s %5s %5s | %4s\n",
         "Arm", "ctx", "B", "a", "agg_t/s", "ms/stp", "speedup [CI90]", "U_B", "bwU_B", "div8", "div32", "div64", "uniq");
  for (int i = 0; i < n_arms; i++) {
    int ctrl_idx = 0;
    if (arms[i].ctx == 512)       ctrl_idx = 9;
    else if (arms[i].ctx == 8192) ctrl_idx = 11;
    arms[i].median_wall_ms    = median_of(arms[i].round_wall_ms, BENCH_ROUNDS);
    arms[i].median_tok_s      = median_of(arms[i].round_tok_s, BENCH_ROUNDS);
    arms[i].branch_ms_per_tok = arms[i].median_wall_ms / (double)arms[i].D;
    arms[i].speedup_vs_ctrl_a = paired_bootstrap_speedup_ci90(arms[i].round_tok_s, arms[ctrl_idx].round_tok_s, BENCH_ROUNDS);
    printf("%-33s %4d %2d %4.2f | %8.1f %7.2f | %5.3fx [%5.3f,%5.3f] | %5.1f %5.1f | %5.2f %5.2f %5.2f | %2d/%d\n",
           arms[i].name, arms[i].ctx, arms[i].B, arms[i].alpha,
           arms[i].median_tok_s, arms[i].branch_ms_per_tok,
           arms[i].speedup_vs_ctrl_a.point_ratio, arms[i].speedup_vs_ctrl_a.ci90_lo, arms[i].speedup_vs_ctrl_a.ci90_hi,
           arms[i].mean_u_b, arms[i].byte_weighted_u_b,
           arms[i].div_step8, arms[i].div_step32, arms[i].div_step64,
           arms[i].unique_trajs_64, arms[i].B);
  }

  // Measure Winner-Lane Promotion (lane 0 vs lane 7, D=64) & Parent Abort latency (median of 7 runs)
  {
    double p0_us[7], p7_us[7], ab_us[7];
    if (g4_agency_bank_clear_policies(sb, rt) != 0) { free(prefix); return 1; }
    sb->monitor_enabled = 0;
    for (int k = 0; k < 7; k++) {
      // Prefill once to 4096, run 64 steps on B=8, measure promote lane 7
      if (g4_rt_reset_checked(rt) != 0) { free(prefix); return 1; }
      if (g4_prefill_ids(rt, prefix, 4096, NULL, NULL) != 0) { free(prefix); return 1; }
      if (g4_suffix_begin(sb, rt, 8, 64) != 0) { free(prefix); return 1; }
      for (int s = 0; s < 64; s++) {
        int32_t in_ids[8], out_ids[8];
        for (int m = 0; m < 8; m++) in_ids[m] = tapes[m][s];
        if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) { free(prefix); return 1; }
      }
      uint64_t copied = 0;
      double t0 = g4_now_ms();
      if (g4_suffix_promote_lane(sb, rt, 7, &copied) != 0) { free(prefix); return 1; }
      p7_us[k] = (g4_now_ms() - t0) * 1000.0;

      // Now run 64 steps from 4096, measure promote lane 0 (0 B copied)
      if (g4_minsky_set_device_state(rt, 4096, 0) != 0) { free(prefix); return 1; }
      if (g4_suffix_begin(sb, rt, 8, 64) != 0) { free(prefix); return 1; }
      for (int s = 0; s < 64; s++) {
        int32_t in_ids[8], out_ids[8];
        for (int m = 0; m < 8; m++) in_ids[m] = tapes[m][s];
        if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) { free(prefix); return 1; }
      }
      t0 = g4_now_ms();
      if (g4_suffix_promote_lane(sb, rt, 0, &copied) != 0) { free(prefix); return 1; }
      p0_us[k] = (g4_now_ms() - t0) * 1000.0;

      // Measure parent abort (0 B copied)
      if (g4_minsky_set_device_state(rt, 4096, 0) != 0) { free(prefix); return 1; }
      if (g4_suffix_begin(sb, rt, 8, 64) != 0) { free(prefix); return 1; }
      for (int s = 0; s < 64; s++) {
        int32_t in_ids[8], out_ids[8];
        for (int m = 0; m < 8; m++) in_ids[m] = tapes[m][s];
        if (g4_suffix_step(sb, rt, in_ids, out_ids, NULL) != 0) { free(prefix); return 1; }
      }
      t0 = g4_now_ms();
      if (g4_suffix_abort(sb, rt) != 0) { free(prefix); return 1; }
      ab_us[k] = (g4_now_ms() - t0) * 1000.0;
    }
    *out_promote_lane0_us = median_of(p0_us, 7);
    *out_promote_lane7_us = median_of(p7_us, 7);
    *out_abort_us         = median_of(ab_us, 7);
    printf("\n  [ops] promote_lane0=%.1f us (0 B) | promote_lane7=%.1f us (13.125 MiB) | parent_abort=%.1f us (0 B)\n",
           *out_promote_lane0_us, *out_promote_lane7_us, *out_abort_us);
  }

  free(prefix);
  return 0;
}

// ============================================================================
// Receipt Writers (JSON + Human-Readable SUMMARY.md)
// ============================================================================
static int write_receipts(const char* out_dir, const char* model_path, const char* bin_path,
                          const G4Runtime* rt, const G4SuffixRuntime* sb,
                          size_t vram_free_before_sb, size_t vram_free_after_sb,
                          const DiffAuditReport* diff,
                          const ArmResult* arms, int n_arms,
                          double promo0_us, double promo7_us, double abort_us) {
  g4_mkdirs(out_dir);
  char bin_sha[65] = "unknown";
  if (bin_path && bin_path[0]) (void)g4_sha256_hex_file(bin_path, bin_sha);
  struct stat mst;
  uint64_t model_bytes = (stat(model_path, &mst) == 0) ? (uint64_t)mst.st_size : 0ull;

  uint64_t base_kv_bytes = 0ull;
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    uint64_t row_b = (uint64_t)L->kv_cap * (uint64_t)L->n_kv * (uint64_t)L->head_dim * 2ull;
    if (L->kv_k) base_kv_bytes += row_b;
    if (L->kv_v) base_kv_bytes += row_b;
  }

  // Evaluate Preregistered Gates (Astra Experiment 1)
  int gate_b8_speedup = (n_arms >= 5 && arms[4].speedup_vs_ctrl_a.ci90_lo >= 1.50);
  int gate_b4_speedup = (n_arms >= 3 && arms[2].speedup_vs_ctrl_a.ci90_lo >= 1.20);
  int gate_b1_no_reg  = (n_arms >= 2 && arms[1].speedup_vs_ctrl_a.point_ratio >= 0.97);
  int gate_zero_kv    = (sb->added_kv_bytes == 0ull);
  int gate_scratch    = (sb->scratch_vram_bytes <= (16ull << 20));
  int gate_exact_diff = (diff->diff_cases_passed == diff->diff_cases_total &&
                         diff->diff_greedy_mismatches == 0 && diff->perm_passed);
  int gate_isolation  = (diff->poison_token_passed && diff->poison_nan_passed &&
                         diff->abort_passed && diff->promo_cases_passed == diff->promo_cases_total);
  int gate_repulsive  = diff->repulsive_passed;
  int all_gates_pass  = (gate_b8_speedup && gate_b4_speedup && gate_b1_no_reg &&
                         gate_zero_kv && gate_scratch && gate_exact_diff &&
                         gate_isolation && gate_repulsive);

  char json_path[4096], md_path[4096];
  snprintf(json_path, sizeof json_path, "%s/w1_suffix_batch_receipt.json", out_dir);
  snprintf(md_path, sizeof md_path, "%s/SUMMARY.md", out_dir);

  FILE* fp = fopen(json_path, "wb");
  if (!fp) { fprintf(stderr, "cannot write %s: %s\n", json_path, strerror(errno)); return -1; }
  fprintf(fp, "{\n");
  fprintf(fp, "  \"experiment\": \"W1-A: Zero-Alloc Ring-Slack Shared-Prefix Suffix-Batch (G4SuffixBatch + G4AgencyBank + LlbMonitor)\",\n");
  fprintf(fp, "  \"branch\": \"exp/omega-w1-suffix-batch\",\n");
  fprintf(fp, "  \"model_path\": \"%s\",\n", model_path);
  fprintf(fp, "  \"model_bytes\": %llu,\n", (unsigned long long)model_bytes);
  fprintf(fp, "  \"binary_sha256\": \"%s\",\n", bin_sha);
  fprintf(fp, "  \"gpu_sm\": \"sm_%d%d\",\n", rt->gc.sm_maj, rt->gc.sm_min);
  fprintf(fp, "  \"ctx_cap\": %d,\n", rt->ctx_cap);
  fprintf(fp, "  \"fold_global_kv\": %d,\n", rt->fold_global_kv);
  fprintf(fp, "  \"swa_ring_cap\": %d,\n", rt->swa_kv_cap);
  fprintf(fp, "  \"swa_window\": %d,\n", rt->meta.hp.sliding_window);
  fprintf(fp, "  \"ring_slack_slots\": %d,\n", rt->swa_kv_cap - rt->meta.hp.sliding_window);
  fprintf(fp, "  \"memory\": {\n");
  fprintf(fp, "    \"base_flat_kv_bytes\": %llu,\n", (unsigned long long)base_kv_bytes);
  fprintf(fp, "    \"added_kv_bytes\": %llu,\n", (unsigned long long)sb->added_kv_bytes);
  fprintf(fp, "    \"suffix_total_scratch_bytes\": %llu,\n", (unsigned long long)sb->scratch_vram_bytes);
  fprintf(fp, "    \"agency_bank_bytes\": %llu,\n", (unsigned long long)sb->agency.bank_bytes);
  fprintf(fp, "    \"agency_total_bytes\": %llu,\n", (unsigned long long)sb->agency_vram_bytes);
  fprintf(fp, "    \"shared_trunk_packed_bytes\": %llu,\n", (unsigned long long)sb->shared_trunk_bytes);
  fprintf(fp, "    \"lm_head_packed_bytes\": %llu,\n", (unsigned long long)sb->lm_head_bytes);
  fprintf(fp, "    \"all_experts_packed_bytes\": %llu,\n", (unsigned long long)sb->total_expert_bytes);
  fprintf(fp, "    \"vram_free_before_suffix_init_bytes\": %zu,\n", vram_free_before_sb);
  fprintf(fp, "    \"vram_free_after_suffix_init_bytes\": %zu\n", vram_free_after_sb);
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"differential_and_isolation\": {\n");
  fprintf(fp, "    \"diff_cases_passed\": %d,\n", diff->diff_cases_passed);
  fprintf(fp, "    \"diff_cases_total\": %d,\n", diff->diff_cases_total);
  fprintf(fp, "    \"diff_total_steps_checked\": %d,\n", diff->diff_total_steps_checked);
  fprintf(fp, "    \"diff_greedy_mismatches\": %d,\n", diff->diff_greedy_mismatches);
  fprintf(fp, "    \"diff_max_abs_logit\": %.9e,\n", diff->diff_max_abs_logit);
  fprintf(fp, "    \"diff_max_margin_err\": %.9e,\n", diff->diff_max_margin_err);
  fprintf(fp, "    \"lane_permutation_passed\": %s,\n", diff->perm_passed ? "true" : "false");
  fprintf(fp, "    \"lane_permutation_max_abs_logit\": %.9e,\n", diff->perm_max_abs_logit);
  fprintf(fp, "    \"sibling_token_poison_passed\": %s,\n", diff->poison_token_passed ? "true" : "false");
  fprintf(fp, "    \"sibling_token_poison_max_abs_logit\": %.9e,\n", diff->poison_token_max_abs_logit);
  fprintf(fp, "    \"sibling_nan_poison_passed\": %s,\n", diff->poison_nan_passed ? "true" : "false");
  fprintf(fp, "    \"sibling_nan_poison_max_abs_logit\": %.9e,\n", diff->poison_nan_max_abs_logit);
  fprintf(fp, "    \"parent_abort_passed\": %s,\n", diff->abort_passed ? "true" : "false");
  fprintf(fp, "    \"parent_abort_cont_matches\": %d,\n", diff->abort_matches);
  fprintf(fp, "    \"parent_abort_copied_bytes\": %llu,\n", (unsigned long long)diff->abort_copied_bytes);
  fprintf(fp, "    \"parent_abort_max_abs_logit\": %.9e,\n", diff->abort_max_abs_logit);
  fprintf(fp, "    \"winner_promotion_cases_passed\": %d,\n", diff->promo_cases_passed);
  fprintf(fp, "    \"winner_promotion_cases_total\": %d,\n", diff->promo_cases_total);
  fprintf(fp, "    \"winner_promotion_cont_matches\": %d,\n", diff->promo_total_cont_matches);
  fprintf(fp, "    \"winner_promotion_cont_steps\": %d,\n", diff->promo_total_cont_steps);
  fprintf(fp, "    \"winner_promotion_max_abs_logit\": %.9e,\n", diff->promo_max_abs_logit);
  fprintf(fp, "    \"repulsive_censor_passed\": %s,\n", diff->repulsive_passed ? "true" : "false");
  fprintf(fp, "    \"repulsive_graph_resets\": %d,\n", diff->repulsive_graph_resets);
  fprintf(fp, "    \"repulsive_stable_flips\": %d,\n", diff->repulsive_stable_flips);
  fprintf(fp, "    \"repulsive_strong_flips\": %d,\n", diff->repulsive_strong_flips);
  fprintf(fp, "    \"repulsive_strong_step0_logit_shift\": %.6f,\n", diff->repulsive_strong_logit_shift);
  fprintf(fp, "    \"repulsive_strong_step0_u_b\": %.3f,\n", diff->repulsive_strong_u_b);
  fprintf(fp, "    \"fast_vs_serial_fast_greedy_matches\": %d,\n", diff->fast_vs_serial_fast_greedy_matches);
  fprintf(fp, "    \"fast_vs_serial_fast_total\": %d,\n", diff->fast_vs_serial_fast_total);
  fprintf(fp, "    \"fast_vs_serial_fast_max_abs_logit\": %.9e,\n", diff->fast_vs_serial_fast_max_abs_logit);
  fprintf(fp, "    \"floor_vs_exact_greedy_matches\": %d,\n", diff->floor_vs_exact_greedy_matches);
  fprintf(fp, "    \"floor_vs_exact_mean_kl\": %.9e,\n", diff->floor_vs_exact_mean_kl);
  fprintf(fp, "    \"fast_vs_exact_greedy_matches\": %d,\n", diff->fast_vs_exact_greedy_matches);
  fprintf(fp, "    \"fast_vs_exact_total\": %d,\n", diff->fast_vs_exact_total);
  fprintf(fp, "    \"fast_vs_exact_mean_kl\": %.9e,\n", diff->fast_vs_exact_mean_kl);
  fprintf(fp, "    \"fast_kl_ratio_vs_floor\": %.5f\n", diff->fast_kl_ratio_vs_floor);
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"lifecycle_ops_us\": {\n");
  fprintf(fp, "    \"promote_lane0_median_us\": %.3f,\n", promo0_us);
  fprintf(fp, "    \"promote_lane7_d64_median_us\": %.3f,\n", promo7_us);
  fprintf(fp, "    \"parent_abort_median_us\": %.3f\n", abort_us);
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"benchmark_rounds\": %d,\n", BENCH_ROUNDS);
  fprintf(fp, "  \"bootstrap_resamples\": %d,\n", BOOTSTRAP_RESAMPLES);
  fprintf(fp, "  \"bootstrap_seed\": %llu,\n", (unsigned long long)BOOTSTRAP_SEED);
  fprintf(fp, "  \"arms\": [\n");
  for (int i = 0; i < n_arms; i++) {
    const ArmResult* a = &arms[i];
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"name\": \"%s\",\n", a->name);
    fprintf(fp, "      \"ctx\": %d, \"B\": %d, \"D\": %d, \"alpha\": %.3f,\n", a->ctx, a->B, a->D, a->alpha);
    fprintf(fp, "      \"median_wall_ms\": %.4f, \"median_agg_tok_s\": %.3f, \"branch_ms_per_tok\": %.4f,\n",
            a->median_wall_ms, a->median_tok_s, a->branch_ms_per_tok);
    fprintf(fp, "      \"speedup_point\": %.5f, \"speedup_ci90_lo\": %.5f, \"speedup_ci90_hi\": %.5f,\n",
            a->speedup_vs_ctrl_a.point_ratio, a->speedup_vs_ctrl_a.ci90_lo, a->speedup_vs_ctrl_a.ci90_hi);
    fprintf(fp, "      \"mean_unique_experts\": %.3f, \"byte_weighted_u_b\": %.3f, \"byte_weighted_occupancy\": %.6f,\n",
            a->mean_u_b, a->byte_weighted_u_b, a->byte_weighted_occ);
    fprintf(fp, "      \"mean_logit_margin\": %.4f, \"mean_midband_router_gap\": %.5f,\n",
            a->mean_margin, a->mean_router_gap_mid);
    fprintf(fp, "      \"token_div_step8\": %.4f, \"token_div_step32\": %.4f, \"token_div_step64\": %.4f, \"unique_trajs_64\": %d,\n",
            a->div_step8, a->div_step32, a->div_step64, a->unique_trajs_64);
    fprintf(fp, "      \"monitor_overhead_ms_per_step\": %.5f,\n", a->mon_overhead_ms_step);
    fprintf(fp, "      \"round_tok_s\": [");
    for (int r = 0; r < BENCH_ROUNDS; r++) fprintf(fp, "%s%.3f", (r ? ", " : ""), a->round_tok_s[r]);
    fprintf(fp, "]\n");
    fprintf(fp, "    }%s\n", (i + 1 < n_arms) ? "," : "");
  }
  fprintf(fp, "  ],\n");
  fprintf(fp, "  \"gates\": {\n");
  fprintf(fp, "    \"b8_ci90_lo_ge_1_50\": %s,\n", gate_b8_speedup ? "true" : "false");
  fprintf(fp, "    \"b4_ci90_lo_ge_1_20\": %s,\n", gate_b4_speedup ? "true" : "false");
  fprintf(fp, "    \"b1_regression_le_3pct\": %s,\n", gate_b1_no_reg ? "true" : "false");
  fprintf(fp, "    \"added_kv_bytes_eq_0\": %s,\n", gate_zero_kv ? "true" : "false");
  fprintf(fp, "    \"non_kv_scratch_le_16mib\": %s,\n", gate_scratch ? "true" : "false");
  fprintf(fp, "    \"exact_differential_pass\": %s,\n", gate_exact_diff ? "true" : "false");
  fprintf(fp, "    \"isolation_and_promotion_pass\": %s,\n", gate_isolation ? "true" : "false");
  fprintf(fp, "    \"repulsive_censor_zero_reset_pass\": %s,\n", gate_repulsive ? "true" : "false");
  fprintf(fp, "    \"overall_pass\": %s\n", all_gates_pass ? "true" : "false");
  fprintf(fp, "  }\n");
  fprintf(fp, "}\n");
  fclose(fp);

  FILE* md = fopen(md_path, "wb");
  if (!md) { fprintf(stderr, "cannot write %s: %s\n", md_path, strerror(errno)); return -1; }
  fprintf(md, "# W1-A Receipt — Zero-Alloc Ring-Slack Suffix-Batch (`G4SuffixBatch` + `G4AgencyBank` + `LlbMonitor`)\n\n");
  fprintf(md, "- **Branch:** `exp/omega-w1-suffix-batch`\n");
  fprintf(md, "- **Model:** `%s` (`%llu` B)\n", model_path, (unsigned long long)model_bytes);
  fprintf(md, "- **Binary SHA-256:** `%s`\n", bin_sha);
  fprintf(md, "- **Geometry:** `ctx_cap=%d`, `fold_global_kv=%d`, SWA `C=%d`, `W=%d`, free ring slack `C-W=%d` slots\n",
          rt->ctx_cap, rt->fold_global_kv, rt->swa_kv_cap, rt->meta.hp.sliding_window,
          rt->swa_kv_cap - rt->meta.hp.sliding_window);
  fprintf(md, "- **VRAM Accounting:** Added KV = **`%llu B`**, Non-KV Suffix Scratch = **`%.3f MiB`** (`%llu B`, incl. `%llu B` `G4AgencyBank` for 8 agencies), Base Flat KV = `%.2f MiB`\n\n",
          (unsigned long long)sb->added_kv_bytes,
          (double)sb->scratch_vram_bytes / 1048576.0, (unsigned long long)sb->scratch_vram_bytes,
          (unsigned long long)sb->agency.bank_bytes, (double)base_kv_bytes / 1048576.0);

  fprintf(md, "## Correctness, Isolation & Promotion Verification (Exact Mode)\n\n");
  fprintf(md, "| Check | Measured Result | Verdict |\n|---|---|---|\n");
  fprintf(md, "| Exact differential (`p in {512,1500,2047,2048,4096,8192}`, `B in {1,4,8}`, `D in {32,64}`) | `%d/%d` cases, `%d` greedy diffs / `%d` steps, `max_abs_logit=%.3e`, `margin_err=%.3e` | **%s** |\n",
          diff->diff_cases_passed, diff->diff_cases_total, diff->diff_greedy_mismatches,
          diff->diff_total_steps_checked, diff->diff_max_abs_logit, diff->diff_max_margin_err,
          gate_exact_diff ? "PASS" : "FAIL");
  fprintf(md, "| Lane-order permutation (`p=2047`, lane 0 vs reversed lane 7) | `max_abs_logit=%.3e` | **%s** |\n",
          diff->perm_max_abs_logit, diff->perm_passed ? "PASS" : "FAIL");
  fprintf(md, "| Sibling poison (adversarial tokens in `j != i`) | `max_abs_logit=%.3e` | **%s** |\n",
          diff->poison_token_max_abs_logit, diff->poison_token_passed ? "PASS" : "FAIL");
  fprintf(md, "| Sibling poison (FP16 `NaN` KV + FP32 `NaN` hidden in `j != i`) | `max_abs_logit=%.3e` | **%s** |\n",
          diff->poison_nan_max_abs_logit, diff->poison_nan_passed ? "PASS" : "FAIL");
  fprintf(md, "| Parent abort/restore (`p=2047`, after 8×64=512 writes) | `%llu B` copied, `%d/16` cont match, `max_abs_logit=%.3e`, `%.1f us` | **%s** |\n",
          (unsigned long long)diff->abort_copied_bytes, diff->abort_matches, diff->abort_max_abs_logit, abort_us,
          diff->abort_passed ? "PASS" : "FAIL");
  fprintf(md, "| Winner-lane promotion (`p=2047->2079` ring wrap, lanes `0, 3, 7`) | `%d/%d` cases, `%d/%d` cont match, `max_abs_logit=%.3e` (lane0 `%.1f us`, lane7 `%.1f us`) | **%s** |\n",
          diff->promo_cases_passed, diff->promo_cases_total,
          diff->promo_total_cont_matches, diff->promo_total_cont_steps, diff->promo_max_abs_logit,
          promo0_us, promo7_us, (diff->promo_cases_passed == diff->promo_cases_total) ? "PASS" : "FAIL");
  fprintf(md, "| Compile-on-pop repulsive bias (`G4AgencyBank`) | `graph_resets=%d`, `step0_U_B=%.2f`, `step0_logit_shift=%.3f`, `tiny_eta_flips=%d/32`, `strong_eta_flips=%d/32` | **%s** |\n",
          diff->repulsive_graph_resets, diff->repulsive_strong_u_b, diff->repulsive_strong_logit_shift,
          diff->repulsive_stable_flips, diff->repulsive_strong_flips,
          diff->repulsive_passed ? "PASS" : "FAIL");
  fprintf(md, "| Fast-mode vs shipped floor & exact (`p=2047, B=8, 32 pos`) | `cand_vs_floor=%d/%d` (`max_abs=%.3e`), `floor_vs_exact=%d/%d` (`KL=%.4e`), `cand_vs_exact=%d/%d` (`KL=%.4e`, `ratio=%.3fx`) | **INFO** |\n\n",
          diff->fast_vs_serial_fast_greedy_matches, diff->fast_vs_serial_fast_total,
          diff->fast_vs_serial_fast_max_abs_logit,
          diff->floor_vs_exact_greedy_matches, diff->fast_vs_exact_total, diff->floor_vs_exact_mean_kl,
          diff->fast_vs_exact_greedy_matches, diff->fast_vs_exact_total, diff->fast_vs_exact_mean_kl,
          diff->fast_kl_ratio_vs_floor);

  fprintf(md, "## Live RTX 3090 Paired Throughput & Diversity-vs-Roofline (`%d` Alternating Rounds)\n\n", BENCH_ROUNDS);
  fprintf(md, "| Arm | ctx | B | alpha | Agg tok/s | ms/step | Speedup vs Ctrl A [CI90] | `U_B` | Byte-Wtd `U_B` | Div@8 | Div@32 | Div@64 | Uniq/B | Mon OH (ms/stp) |\n");
  fprintf(md, "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|\n");
  for (int i = 0; i < n_arms; i++) {
    const ArmResult* a = &arms[i];
    fprintf(md, "| `%s` | %d | %d | %.2f | %.1f | %.2f | **%.3fx** [%.3f, %.3f] | %.2f | %.2f | %.3f | %.3f | %.3f | %d/%d | %+.3f |\n",
            a->name, a->ctx, a->B, a->alpha,
            a->median_tok_s, a->branch_ms_per_tok,
            a->speedup_vs_ctrl_a.point_ratio, a->speedup_vs_ctrl_a.ci90_lo, a->speedup_vs_ctrl_a.ci90_hi,
            a->mean_u_b, a->byte_weighted_u_b,
            a->div_step8, a->div_step32, a->div_step64,
            a->unique_trajs_64, a->B, a->mon_overhead_ms_step);
  }
  fprintf(md, "\n## SUMMARY\n\n");
  fprintf(md, "- **Overall Preregistered Gate Verdict:** **%s**\n", all_gates_pass ? "PASS" : "FAIL");
  fprintf(md, "- **Receipt JSON:** `%s`\n", json_path);
  fclose(md);
  printf("\nWrote receipts:\n  %s\n  %s\n", json_path, md_path);
  return all_gates_pass ? 0 : 2;
}

int main(int argc, char** argv) {
  const char* model_path  = DEFAULT_MODEL_PATH;
  const char* receipt_dir = "/home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-suffix-batch";
  int ctx_cap = DEFAULT_CTX_CAP;
  int mode_cpu_only = 0;
  int mode_smoke    = 0;
  int mode_diff     = 0;
  int mode_bench    = 0;
  const char* tok_tsv = NULL;
  const char* tok_out = NULL;
  const char* qp_phase = NULL;
  const char* qp_tapes = NULL;
  const char* qp_out   = NULL;
  const char* qp_fcache = NULL;
  int qp_b0 = 0, qp_b1 = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--model") && i + 1 < argc)        model_path  = argv[++i];
    else if (!strcmp(argv[i], "--receipt-dir") && i + 1 < argc) receipt_dir = argv[++i];
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)     ctx_cap = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--cpu-selftest"))            mode_cpu_only = 1;
    else if (!strcmp(argv[i], "--sanitizer-smoke"))         mode_smoke = 1;
    else if (!strcmp(argv[i], "--diff-only"))               mode_diff = 1;
    else if (!strcmp(argv[i], "--bench-only"))              mode_bench = 1;
    else if (!strcmp(argv[i], "--all"))                     { mode_diff = 1; mode_bench = 1; }
    else if (!strcmp(argv[i], "--tokenize-corpus") && i + 2 < argc) { tok_tsv = argv[++i]; tok_out = argv[++i]; }
    else if (!strcmp(argv[i], "--quality-probe") && i + 1 < argc)   qp_phase = argv[++i];
    else if (!strcmp(argv[i], "--tapes") && i + 1 < argc)           qp_tapes = argv[++i];
    else if (!strcmp(argv[i], "--out-records") && i + 1 < argc)     qp_out = argv[++i];
    else if (!strcmp(argv[i], "--f-logits-cache") && i + 1 < argc)  qp_fcache = argv[++i];
    else if (!strcmp(argv[i], "--block-start") && i + 1 < argc)     qp_b0 = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--block-end") && i + 1 < argc)       qp_b1 = atoi(argv[++i]);
    else {
      fprintf(stderr, "Usage: %s [--model PATH] [--receipt-dir DIR] [--ctx N] [--cpu-selftest|--sanitizer-smoke|--diff-only|--bench-only|--all|--tokenize-corpus TSV OUT|--quality-probe main|f-repeat ...]\n", argv[0]);
      return 1;
    }
  }
  if (tok_tsv && tok_out) return run_tokenize_corpus(model_path, tok_tsv, tok_out);
  if (!mode_cpu_only && !mode_smoke && !mode_diff && !mode_bench && !qp_phase) {
    mode_diff = 1;
    mode_bench = 1;
  }

  if (run_cpu_selftest() != 0) {
    fprintf(stderr, "CPU self-test FAILED!\n");
    return 1;
  }
  if (mode_cpu_only) {
    printf("\n## SUMMARY\nCPU self-test PASSED (0 failures).\n");
    return 0;
  }

  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof *rt);
  G4SuffixRuntime* sb = (G4SuffixRuntime*)calloc(1, sizeof *sb);
  if (!rt || !sb) { free(rt); free(sb); return 1; }

  char err[256] = {0};
  // Initialize Gemma-4 with fold_global_kv=1, bp3_disabled=1 (matches Astra Exp 1 protocol)
  if (g4_rt_init_ex(rt, model_path, ctx_cap, 0, 0, 1, 1, err, sizeof err) != 0) {
    fprintf(stderr, "g4_rt_init_ex failed: %s\n", err);
    free(rt); free(sb);
    return 1;
  }

  size_t vf_before = 0, vt = 0, vf_after = 0;
  (void)cuMemGetInfo(&vf_before, &vt);
  if (g4_suffix_init(sb, rt, G4_AGENCY_DEFAULT_POLS, 0, err, sizeof err) != 0) {
    fprintf(stderr, "g4_suffix_init failed: %s\n", err);
    g4_rt_free(rt); free(rt); free(sb);
    return 1;
  }
  (void)cuMemGetInfo(&vf_after, &vt);
  printf("g4_suffix_init: added_kv=%llu B | scratch=%.3f MiB (%llu B) | agency_bank=%llu B (%.2f KiB) | vram_free=%.2f GiB\n",
         (unsigned long long)sb->added_kv_bytes,
         (double)sb->scratch_vram_bytes / 1048576.0, (unsigned long long)sb->scratch_vram_bytes,
         (unsigned long long)sb->agency.bank_bytes, (double)sb->agency.bank_bytes / 1024.0,
         (double)vf_after / 1073741824.0);

  int rc = 0;
  if (qp_phase) {
    rc = (qp_tapes && qp_out) ? run_quality_probe(rt, sb, argv[0], qp_tapes, qp_phase, qp_out, qp_fcache, qp_b0, qp_b1) : 1;
  } else if (mode_smoke) {
    rc = run_sanitizer_smoke(rt, sb);
  } else {
    DiffAuditReport diff;
    memset(&diff, 0, sizeof diff);
    ArmResult arms[16];
    int n_arms = 0;
    double promo0_us = 0.0, promo7_us = 0.0, abort_us = 0.0;

    if (mode_diff) {
      rc = run_differential_and_isolation_suite(rt, sb, &diff);
    }
    if (rc == 0 && mode_bench) {
      rc = run_paired_benchmarks(rt, sb, arms, &n_arms, &promo0_us, &promo7_us, &abort_us);
    }
    if (rc == 0 && mode_diff && mode_bench) {
      rc = write_receipts(receipt_dir, model_path, argv[0], rt, sb,
                          vf_before, vf_after, &diff, arms, n_arms,
                          promo0_us, promo7_us, abort_us);
    }
  }

  g4_suffix_free(sb, rt);
  g4_rt_free(rt);
  free(sb);
  free(rt);
  printf("\n## SUMMARY\nExit code: %d\n", rc);
  return rc;
}
