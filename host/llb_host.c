#if defined(LLB_LAUNCH) && defined(LLB_WARP_FID)
#include "llb_backend.h"
#include "llb_formats.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#include <stdint.h>
#include <math.h>
// The fbn / linb / fulb chains (tools/payload-fbn, -linb, -fulb.patch) as
// functions of the op, its output y and the GEMV grid: their warp_serve
// branches and the pass bang (tools/payload-pass.patch) run the same launches
// the device's Q8Cat as launch bytes: 4 + 4 device pointers, 4 row ends
typedef struct {
  u64 W[4];
  u64 y[4];
  u32 end[4];
} Q8Cat;

// The shape record (comp.ts LlbShape): the pass bang's, from the manifest
// (pass_mail refuses one outside the kernels' envelope); the 9B's until then,
// so the legacy kinds 17 / 18 / 22 run the 9B
static LlbShape llb_sh = { 4096, 12288, 16, 4, 256, 16, 32, 128 };

// Tolerance Doctrine + Verdict Gates v2:
//   Default = fast tier (FP16 KV + FlashDecoding, fast prefill + SSMQ8, prefix cache, DP4A decode).
//   LLB_EXACT=1 (--exact) or any dump oracle (LLB_DUMP / LLB_DUMP_HIDDEN / LLB_PF_DUMP) = bit-exact FP32 oracle.
static int llb_exact_env = -1;
static int llb_exact_override = -1;
void llb_set_exact(int exact) {
  llb_exact_override = exact ? 1 : 0;
}
static bool llb_exact_mode(void) {
  if (llb_exact_override >= 0) return llb_exact_override != 0;
  if (llb_exact_env < 0) {
    const char* e = getenv("LLB_EXACT");
    llb_exact_env = (e != NULL && atoi(e) == 1)
      || (getenv("LLB_DUMP") != NULL && getenv("LLB_DUMP")[0] != 0)
      || (getenv("LLB_DUMP_HIDDEN") != NULL && getenv("LLB_DUMP_HIDDEN")[0] != 0)
      || (getenv("LLB_PF_DUMP") != NULL && getenv("LLB_PF_DUMP")[0] != 0);
  }
  return llb_exact_env != 0;
}

// tools/payload-anyshape.patch: a full-attention layer is one whose table row holds attn_q
// (Offs word 14), pass_mail's rule, so any full_attention_interval (was (i + 1) % 4 == 0)
#define llb_full(i) (gpu_mail->pt[(i)][14] != 0)

// the engine's cdepth: a Q8 GEMV's column depth, ceil(log2(cols)) - 2
static u32 llb_cdepth(u32 cols) {
  u32 d = 0;
  while ((1u << d) < cols) {
    d += 1;
  }
  return d - 2;
}

// tools/payload-anyshape.patch: whether a tuned GEMV body covers a cols-wide row of format fm
// -- Q8_0 llb_warp_q8's trees at d 7..12 (6 carry slots), F32 llb_warp at d 9..12, Q4_K /
// Q6_K the pair body (whole superblock quads, d 8..13) or the tile body (d 9..11), Q5_K the
// pair body only. Elsewhere llb_gemv_any runs the row (any width; not the fixed tree).
static bool llb_tuned(u32 fm, u32 cols) {
  u32 d = llb_cdepth(cols), cg = cols / 4;
  if (fm == LLB_FM_Q8_0) {
    return d >= 7 && d <= 12;
  }
  if (fm == LLB_FM_F32) {
    return d >= 9 && d <= 12;
  }
  if (fm == LLB_FM_Q4_K || fm == LLB_FM_Q6_K) {
    return (cg % 256 == 0 && d >= 8 && d <= 13) || (d >= 9 && d <= 11);
  }
  return fm == LLB_FM_Q5_K && cg % 256 == 0 && d >= 8 && d <= 13;
}

// y = W x by llb_gemv_any: n rows of cols in format fm (F32, Q8_0, Q4_K, Q6_K, Q5_K, IQ4_XS)
static void llb_gany(u32 fm, u64 w, u32 cols, u64 x, u64 y, u32 n) {
  u32 rb = LLB_FM_RB(fm, cols), cg = cols / 4, g = (n + 3) / 4;
  g = g < 4096 ? g : 4096;
  if (fm != LLB_FM_F32 && fm != LLB_FM_Q8_0 && fm != LLB_FM_Q4_K && fm != LLB_FM_Q6_K && fm != LLB_FM_Q5_K && fm != LLB_FM_IQ4_XS) {
    err_fail("warp pass: no GEMV body for a table format");
  }
  // reports/cuda-catchup: K-quant rows on llb_gemv_anyk (moe_dotn: the same leaf and order, two rows a
  // warp, loads first)
  bool kq = fm == LLB_FM_Q4_K || fm == LLB_FM_Q6_K || fm == LLB_FM_Q5_K;
  if (kq) {
    g = (n + 7) / 8;
    g = g < 4096 ? g : 4096;
  }
  if (!LLB_LAUNCH(kq ? gpu_ganyk : gpu_gany, g, 1, 128, &w, &rb, &fm, &cg, &x, &y, &n)) {
    err_fail("device launch failed");
  }
}

// one GEMV of a pass tensor in its own format (the table's fm): n rows of
// cols, the engine tree at llb_cdepth(cols); Q8_0 / Q4_K / Q6_K / Q5_K bodies.
// LLB_Q4_DP4A bit 32: Q6_K on the two planes (llb_q6dp2, twin ref_q6row2)
// LLB_Q4_DP4A=10 (bit 128): universal q8_1 dp4a GEMV for Q4_K / Q5_K / Q6_K attention & SSM
static u32 llb_q4dp = 0;
static CUfunction gpu_dp4a_gemv, gpu_dp4a_gemv_t;
static bool llb_dp4a_loaded;
static void llb_dp4a_load_kernels(void) {
  if (llb_dp4a_loaded) return;
  if (cuModuleGetFunction(&gpu_dp4a_gemv, gpu_lib, "llb_dp4a_gemv") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_dp4a_gemv_t, gpu_lib, "llb_dp4a_gemv_t") != CUDA_SUCCESS) {
    err_fail("warp pass: cannot load universal dp4a GEMV kernels");
  }
  llb_dp4a_loaded = true;
}
static void llb_kgemv(u32 fm, u64 w, u32 cols, u64 x, u64 y, u32 n, u32 grid) {
  u32 rb = LLB_FM_RB(fm, cols), cg = cols / 4, d = llb_cdepth(cols);
  // pass_mail admits F32 GEMVs only for recurrent ssm_beta / ssm_alpha.
  // llb_warp addresses float4 rows, so its stride is cols / 4, not bytes.
  if (fm == LLB_FM_F32) {
    u32 rq = cols / 4;
    if (!llb_tuned(fm, cols)) {
      llb_gany(fm, w, cols, x, y, n);
      return;
    }
    if (!LLB_LAUNCH(gpu_warp, grid, 1, 128, &w, &rq, &cg, &x, &y, &n, &d)) {
      err_fail("device launch failed");
    }
    return;
  }
  if ((llb_q4dp & 128) && cols % 256 == 0
    && (fm == LLB_FM_Q4_K || fm == LLB_FM_Q5_K || fm == LLB_FM_Q6_K || fm == LLB_FM_Q8_0)) {
    llb_dp4a_load_kernels();
    llb_dptr qx = gpu_q8c, xd = (qx + cols + 15) & ~(llb_dptr)15, nul = 0;
    u32 qg = cols / 256, g4 = (n + 3) / 4;
    if (!LLB_LAUNCH(gpu_pfq8x, qg, 1, 256, &x, &qx, &xd)
      || !LLB_LAUNCH(gpu_dp4a_gemv, g4, 1, 128, &w, &rb, &fm, &cols, &qx, &xd, &y, &n, &nul)) {
      err_fail("device launch failed");
    }
    return;
  }
  if (fm == LLB_FM_Q6_K && (llb_q4dp & 32) && cols % 256 == 0) {
    llb_dptr qx = gpu_q8c, dx = qx + 2 * cols;
    u32 q8G = cols / 256, g6 = (n + 3) / 4;
    if (!LLB_LAUNCH(gpu_q8x2, q8G, 1, 256, &x, &qx, &dx, &cols)
      || !LLB_LAUNCH(gpu_q6dp2, g6, 1, 128, &w, &rb, &qx, &dx, &y, &n)) {
      err_fail("device launch failed");
    }
    return;
  }
  // IQ4_XS has no tuned body here: the generic llb_gemv_any row (iq4xs_w)
  if (fm == LLB_FM_IQ4_XS) {
    llb_gany(fm, w, cols, x, y, n);
    return;
  }
  if (fm != LLB_FM_Q8_0 && fm != LLB_FM_Q4_K && fm != LLB_FM_Q6_K && fm != LLB_FM_Q5_K) {
    err_fail("warp pass: no GEMV body for a table format");
  }
  if (!llb_tuned(fm, cols)) {
    llb_gany(fm, w, cols, x, y, n);
    return;
  }
  // Q4_K / Q6_K at the default grid take 984 = 3 waves of 82 SMs x 4 blocks
  // (Q4B M5; Q5_K is best at 768). The grid moves rows between warps only
  if ((fm == LLB_FM_Q4_K || fm == LLB_FM_Q6_K) && grid == 768) {
    grid = 984;
  }
  if (!LLB_LAUNCH(fm == LLB_FM_Q5_K ? gpu_warp5 : fm == LLB_FM_Q6_K ? gpu_warp6 : fm == LLB_FM_Q4_K ? gpu_warpk : gpu_warpq,
    grid, 1, 128, &w, &rb, &cg, &x, &y, &n, &d)) {
    err_fail("device launch failed");
  }
}

// llb_kgemv with the residual in its store (tools/payload-q4glue.patch):
// y[r] = x1[r] + row, Q4_K / Q6_K pair body; false (nothing launched) where
// only the plain GEMV applies.
// llb_q4glue (env LLB_Q4GLUE, default 3): bit 1 z + beta + alpha, 2 down +
// residual; a cleared bit runs that glue as its own launch (A/B)
static u32 llb_q4glue = 3;
// llb_q4dp (env LLB_Q4_DP4A=1, default 0; tools/payload-dp4a.patch): the
// FFN's Q4_K GEMVs on int8 x and dp4a (llama.cpp's mmvq numerics, the K1 twin
// tools/q4dp/q4dp_ref.h) where cols is whole superblocks and d is 9..13.
// Bits (q27c bisect): 1 gate+up, 2 down; LLB_Q4_DP4A 1 = both, 2 = gate+up
// only, 3 = down only. Bits 4 / 8: that class on two int8 planes (tools/
// payload-dp4b.patch, twin tools/q27c/q4dp2_ref.h); 4 = both two-plane, 5 = down
// two-plane only, 6 = gate+up two-plane only (the other class one plane).
// Bit 16 (q27c stage 3, LLB_Q4_DP4A 7 = 4 + this): the Q8_0 cats and ssm_out
// on the two planes (llb_q8dp2 / _cat, twin ref_q8row2). Bit 32: Q6_K (llb_kgemv);
// LLB_Q4_DP4A 8 = 7 + this
static bool llb_q4dp_ok(u32 cols, u32 bit) {
  u32 d = llb_cdepth(cols);
  return (llb_q4dp & bit) && cols % 256 == 0 && d >= 9 && d <= 13;
}

// LLB_DUMP=dir (q27c diagnosis, default off): per step of prompt k (a new one
// at pos 0) the layer outputs a, x into dir/p<k>_h<pos>.bin (2 d f32 a
// layer), the logits into dir/p<k>_l<pos>.bin; at pos LLB_DUMP_POS each
// layer's FFN I/O x1, h2, g, u, silu, y into dir/p<k>_f<pos>_<i>.bin
static const char* llb_dump;
static int llb_dump_pos = -1, llb_dump_k = -1;
static void llb_dump_put(const char* tag, u32 pos, int i, const char* mode, const llb_dptr* p, const u32* n, u32 m) {
  char path[512];
  snprintf(path, sizeof path, i < 0 ? "%s/p%d_%s%u.bin" : "%s/p%d_%s%u_%d.bin", llb_dump, llb_dump_k, tag, pos, i);
  FILE* f = fopen(path, mode);
  if (!f) {
    err_fail("LLB_DUMP: cannot open a dump file");
  }
  for (u32 j = 0; j < m; j += 1) {
    static float buf[1 << 18];
    if (n[j] > (1u << 18) || !llb_read(buf, p[j], (size_t)n[j] * 4) || fwrite(buf, 4, n[j], f) != n[j]) {
      err_fail("LLB_DUMP: read / write failed");
    }
  }
  fclose(f);
}
// CLEF-3: exact prompt rows, after output RMS norm; no device arithmetic changes.
static const char* llb_hidden_path;
static unsigned char llb_hidden_positions[16384];
static u32 llb_hidden_tokens;
static bool llb_hidden_ready, llb_hidden_written;
static void llb_hidden_init(void) {
  if (llb_hidden_ready) return;
  llb_hidden_ready = true;
  const char* path = getenv("LLB_DUMP_HIDDEN");
  if (!path || !*path) return;
  const char* count = getenv("LLB_DUMP_HIDDEN_TOKENS");
  char* end;
  long n = count ? strtol(count, &end, 10) : 0;
  if (n < 1 || n > 16384 || *end) err_fail("LLB_DUMP_HIDDEN: invalid prompt count");
  const char* pf = getenv("LLB_PREFILL");
  if ((pf && !strcmp(pf, "fast")) || getenv("LLB_SPEC") || getenv("LLB_MTP"))
    err_fail("LLB_DUMP_HIDDEN: exact pass only, no speculation");
  llb_hidden_path = path;
  llb_hidden_tokens = (u32)n;
  const char* list = getenv("LLB_DUMP_HIDDEN_POS");
  if (!list || !*list) memset(llb_hidden_positions, 1, n);
  else while (*list) {
    long pos = strtol(list, &end, 10);
    if (end == list || pos < 0 || pos >= n || (*end && *end != ','))
      err_fail("LLB_DUMP_HIDDEN: invalid position list");
    llb_hidden_positions[pos] = 1;
    if (*end && !end[1]) err_fail("LLB_DUMP_HIDDEN: trailing comma");
    list = *end ? end + 1 : end;
  }
}
static void llb_hidden_put(u32 pos, u32 width, llb_dptr row) {
  if (!llb_hidden_path || pos >= llb_hidden_tokens || !llb_hidden_positions[pos]) return;
  static float buf[32768];
  u32 header[2] = {pos, width};
  if (width > 32768 || !llb_read(buf, row, (size_t)width * 4))
    err_fail("LLB_DUMP_HIDDEN: read failed");
  FILE* f = fopen(llb_hidden_path, llb_hidden_written ? "ab" : "wb");
  if (!f || fwrite(header, 4, 2, f) != 2 || fwrite(buf, 4, width, f) != width)
    err_fail("LLB_DUMP_HIDDEN: write failed");
  if (fclose(f)) err_fail("LLB_DUMP_HIDDEN: close failed");
  llb_hidden_written = true;
}
static bool llb_kgemv_res(u32 fm, u64 w, u32 cols, u64 x, u64 y, u32 n, u32 grid, u64 x1) {
  u32 rb = LLB_FM_RB(fm, cols), cg = cols / 4, d = llb_cdepth(cols);
  // (reports/cuda-catchup: whole superblocks, cg % 64, the pair body's partial quad; was cg % 256.
  // A partial-quad Q6_K row under LLB_Q4_DP4A bit 32 stays llb_kgemv's two-plane dp4a GEMV + vadd,
  // as before: only rows the tile body ran move here)
  if (!(llb_q4glue & 2) || (fm != LLB_FM_Q4_K && fm != LLB_FM_Q6_K) || cg % 64 != 0 || d < 9 || d > 13
    || !llb_tuned(fm, cols) || (cg % 256 != 0 && fm == LLB_FM_Q6_K && (llb_q4dp & 32))) {
    return false;
  }
  if (!LLB_LAUNCH(fm == LLB_FM_Q6_K ? gpu_warp6e : gpu_warpke, grid == 768 ? 984 : grid, 1, 128,
    &w, &rb, &cg, &x, &y, &n, &d, &x1)) {
    err_fail("device launch failed");
  }
  return true;
}

// tw: the pass's table row (tools/payload-table.patch), each tensor's fm in
// bits 28..31; NULL (the legacy kinds) = every GEMV Q8_0
static void llb_fbn_run(volatile WarpOp* o, u64 yp, u32 grid, const volatile u32* tw) {
  // the FFN block bang (tools/payload-fbn.patch): rms(post, x + a), the
  // gate and up GEMVs, silu, the down GEMV, the residual add -- one task
  u64 postp17 = o->w, fgp17 = o->k, fup17 = o->v, fdp17 = o->wn;
  u64 xp17 = o->x, ap17 = o->r;
  u32 rg17 = o->rb, rd17 = o->d;
  u32 cgu = rg17 / 17 * 4, cgd = rd17 / 17 * 4;
  u32 dm = llb_sh.d, df = llb_sh.f;
  llb_dptr x1b = gpu_blk, h2b = x1b + dm * 4;
  llb_dptr ggb = h2b + dm * 4, uub = ggb + df * 4;
  llb_dptr aab = uub + df * 4, ddb = aab + df * 4;
  u32 n4 = dm, ngu = df, dgu = llb_cdepth(dm), dfd = llb_cdepth(df);
  u32 siluG = (df + 255) / 256, vaddG = (dm + 1023) / 1024;
  void* gg17[] = { &fgp17, &rg17, &cgu, &h2b, &ggb, &ngu, &dgu };
  void* uu17[] = { &fup17, &rg17, &cgu, &h2b, &uub, &ngu, &dgu };
  Q8Cat c17 = { { fgp17, fup17, 0, 0 }, { ggb, uub, 0, 0 }, { ngu, 2 * ngu, 2 * ngu, 2 * ngu } };
  (void)gg17; (void)uu17;
  (void)dfd; (void)ddb; (void)vaddG;
  u32 fg = tw ? tw[2] >> 28 : 1, fu = tw ? tw[3] >> 28 : 1, fd = tw ? tw[4] >> 28 : 1;
  // bit 64: the two-plane quantizers in rnadd's / silu's stores (gpu_q8c)
  bool fzg = (llb_q4dp & 68) == 68 && fg == LLB_FM_Q4_K && fu == LLB_FM_Q4_K && llb_q4dp_ok(dm, 1);
  bool fzd = (llb_q4dp & 72) == 72 && fd == LLB_FM_Q4_K && llb_q4dp_ok(df, 2);
  llb_dptr qxz = gpu_q8c, dzg = qxz + 2 * dm, dzd = qxz + 2 * df;
  if (!(fzg ? LLB_LAUNCH(gpu_rnaddq, 1, 1, 1024, &xp17, &ap17, &postp17, &x1b, &h2b, &n4, &qxz, &dzg)
    : LLB_LAUNCH(gpu_rnadd, 1, 1, 1024, &xp17, &ap17, &postp17, &x1b, &h2b, &n4))) {
    err_fail("device launch failed");
  }
  // warpqc is the d 10 cat, warpqc11 the d 11 one: other depths (d 8, the 0.8B,
  // tools/payload-w1024.patch; past 8192 cols) take the GEMVs below (tools/payload-anyshape.patch)
  if (fg == 1 && fu == 1 && (dgu == 10 || dgu == 11)) {
    if (!LLB_LAUNCH(dgu == 11 ? gpu_warpqc11 : gpu_warpqc, grid, 1, 128, &rg17, &cgu, &h2b, &c17)) {
      err_fail("device launch failed");
    }
  } else if (fg == LLB_FM_Q4_K && fu == LLB_FM_Q4_K && llb_q4dp_ok(dm, 1)) {
    // the int8 x in gpu_q8b: dm bytes, then dm / 32 d's
    // (two planes: gpu_q8c, 2 dm bytes, then the e's)
    bool two = llb_q4dp & 4;
    llb_dptr qxg = two ? gpu_q8c : gpu_q8b, dxg = qxg + (two ? 2 : 1) * dm;
    u32 rbk = LLB_FM_RB(fg, dm), q8G = dm / 256;
    if ((!fzg && !LLB_LAUNCH(two ? gpu_q8x2 : gpu_q8x, q8G, 1, 256, &h2b, &qxg, &dxg, &n4))
      || !LLB_LAUNCH(two ? gpu_q4dp2gu : gpu_q4dpgu, ngu, 1, 128, &fgp17, &fup17, &rbk, &qxg, &dxg, &ggb, &uub, &ngu)) {
      err_fail("device launch failed");
    }
  } else {
    llb_kgemv(fg, fgp17, dm, h2b, ggb, ngu, grid);
    llb_kgemv(fu, fup17, dm, h2b, uub, ngu, grid);
  }
  if (!(fzd ? LLB_LAUNCH(gpu_siluq, ngu / 256, 1, 256, &ggb, &uub, &aab, &ngu, &qxz, &dzd)
    : LLB_LAUNCH(gpu_silu, siluG, 1, 256, &ggb, &uub, &aab, &ngu))) {
    err_fail("device launch failed");
  }
  // llb_warp_q8_res is the d 12 body over 24 real vblocks: 8192 < f <= 12288 (the 9B's);
  // other Q8_0 down widths run llb_kgemv + vadd below (tools/payload-anyshape.patch)
  if (fd == 1 && dfd == 12 && df <= 12288) {
    if (!LLB_LAUNCH(gpu_warpqr, 82 * 8, 1, 192, &fdp17, &rd17, &cgd, &aab, &yp, &n4, &x1b)) {
      err_fail("device launch failed");
    }
  } else if (fd == LLB_FM_Q4_K && llb_q4dp_ok(df, 2)) {
    bool two = llb_q4dp & 8;
    llb_dptr qxd = two ? gpu_q8c : gpu_q8b, dxd = qxd + (two ? 2 : 1) * df;
    u32 rbk = LLB_FM_RB(fd, df), q8G = df / 256;
    if ((!fzd && !LLB_LAUNCH(two ? gpu_q8x2 : gpu_q8x, q8G, 1, 256, &aab, &qxd, &dxd, &ngu))
      || !LLB_LAUNCH(two ? gpu_q4dp2re : gpu_q4dpre, n4, 1, 128, &fdp17, &rbk, &qxd, &dxd, &yp, &n4, &x1b)) {
      err_fail("device launch failed");
    }
  } else if (!llb_kgemv_res(fd, fdp17, df, aab, yp, n4, grid, x1b)) {
    // down into ggb (dead after silu; ddb is aab's pad tail at d 12, which
    // the pad vote reads), then y = x1b + ggb as warpqr's residual
    llb_kgemv(fd, fdp17, df, aab, ggb, n4, grid);
    if (!LLB_LAUNCH(gpu_vadd, vaddG, 1, 1024, &x1b, &ggb, &yp, &n4)) {
      err_fail("device launch failed");
    }
  }
}

#include "llb_moe_impl.h"

static void llb_linb_run(volatile WarpOp* o, u64 yp, u32 grid, const volatile u32* tw) {
  // the linear attention block bang (tools/payload-linb.patch): the
  // z/beta/alpha GEMVs, the 32-element middleware, conv1d, the two
  // l2norms, gated_delta (S in place), gated_rmsnorm, the ssm_out GEMV
  u64 base18 = o->w;
  u64 xp18 = o->x, qkvp18 = o->qk, h0p = o->k, h1p = o->v, h2p = o->wn, Sp = o->r;
  u64 anp18 = base18 + o->ban, wqkvp18 = base18 + o->c;
  u64 gtp = base18 + o->bq, bop = base18 + o->bg, aop = base18 + o->bb;
  u64 sap = base18 + o->ba, dtp = base18 + o->bsa, cvp = base18 + o->bdt;
  u64 snp = base18 + o->bcv, sop = base18 + o->bsn;
  // ssm_out's Q8_0 row bytes from its own width lv (o->bro is attn_output's, nh * hd columns:
  // the same on every shape with nh hd = lvh sd; tools/payload-anyshape.patch)
  u32 rg18 = o->brg, cg18 = rg18 / 17 * 4, ro18 = llb_sh.lvh * llb_sh.sd / 32 * 34, co18 = ro18 / 17 * 4;
  // conv's [q lk][k lk][v lv] channels; qt / kt hold lk and its copies, lv in
  // all (lvh = 2 lkh the 9B, 3 the 27B); hb18 past them (39040 the 9B's)
  u32 lk = llb_sh.lkh * llb_sh.sd, lv = llb_sh.lvh * llb_sh.sd, cv = 2 * lk + lv;
  u32 rep = llb_sh.lvh / llb_sh.lkh;
  llb_dptr zz = gpu_blk, bpre = zz + lv * 4, apre = bpre + llb_sh.lvh * 4;
  llb_dptr beta = apre + llb_sh.lvh * 4, dec = beta + llb_sh.lvh * 4;
  llb_dptr cnv = dec + llb_sh.lvh * 4, cnvk = cnv + lk * 4, vn = cnv + 2 * lk * 4;
  llb_dptr gout = cnv + cv * 4, qt = gout + lv * 4;
  llb_dptr qt2 = qt + lk * 4, kt = qt + lv * 4;
  llb_dptr kt2 = kt + lk * 4, normed = kt + lv * 4;
  u32 end18 = 4 * lv + 4 * llb_sh.lvh + cv;
  llb_dptr hb18 = gpu_blk + (end18 > 39040 ? end18 : 39040) * 4;
  // sq = sqrt(sd) for sd 128 (the envelope)
  union { u32 u; float f; } sq = { 0x413504f3u }, one = { 0x3f800000u };
  u32 n4 = llb_sh.d, n8192 = cv, n32 = llb_sh.lvh, d10 = llb_cdepth(llb_sh.d);
  u32 hs16 = llb_sh.lkh, hs32 = llb_sh.lvh, gdy = llb_sh.sd / 4;
  u32 nz = lv, dso = llb_cdepth(lv);
  u32 gconv = (cv + 255) / 256;
  void* q18[] = { &wqkvp18, &rg18, &cg18, &hb18, &qkvp18, &n8192, &d10 };
  void* z18[] = { &gtp, &rg18, &cg18, &hb18, &zz, &nz, &d10 };
  void* ba18[] = { &bop, &aop, &rg18, &cg18, &hb18, &bpre, &apre, &n32 };
  Q8Cat qc18 = { { wqkvp18, gtp, bop, aop }, { qkvp18, zz, bpre, apre },
    { n8192, n8192 + nz, n8192 + nz + n32, n8192 + nz + 2 * n32 } };
  (void)q18; (void)z18; (void)ba18;
  (void)qt2; (void)kt2; (void)one;
  u32 fq = tw ? tw[5] >> 28 : 1, fz = tw ? tw[6] >> 28 : 1;
  u32 fb = tw ? tw[7] >> 28 : 1, fa = tw ? tw[8] >> 28 : 1, fo = tw ? tw[13] >> 28 : 1;
  // the Q8_0 cats are d 10 / 11: d 8 (the 0.8B) runs each GEMV (tools/payload-w1024.patch), as
  // does any depth past 11 (tools/payload-anyshape.patch)
  bool q8 = fq == 1 && fz == 1 && fb == 1 && fa == 1 && (d10 == 10 || d10 == 11);
  // mixed: per tensor, beta + alpha one 2-member cat when both Q8_0
  Q8Cat ba = { { bop, aop, 0, 0 }, { bpre, apre, 0, 0 }, { n32, 2 * n32, 2 * n32, 2 * n32 } };
  bool dp18 = q8 && (llb_q4dp & 16) && n4 % 256 == 0;
  llb_dptr qx18 = gpu_q8c, dx18 = qx18 + 2 * n4;
  u32 q8G18 = n4 / 256, nc18 = qc18.end[3];
  bool fz18 = dp18 && (llb_q4dp & 64);
  if (!(fz18 ? LLB_LAUNCH(gpu_rnormq, 1, 1, 1024, &xp18, &anp18, &hb18, &n4, &qx18, &dx18)
      : LLB_LAUNCH(gpu_rnorm, 1, 1, 1024, &xp18, &anp18, &hb18, &n4))
    || (dp18 && ((!fz18 && !LLB_LAUNCH(gpu_q8x2, q8G18, 1, 256, &hb18, &qx18, &dx18, &n4))
      || !LLB_LAUNCH(gpu_q8dp2c, nc18, 1, 128, &rg18, &qx18, &dx18, &qc18)))
    || (q8 && !dp18 && !LLB_LAUNCH(d10 == 11 ? gpu_warpqc11 : gpu_warpqc, grid, 1, 128, &rg18, &cg18, &hb18, &qc18))) {
    err_fail("device launch failed");
  }
  if (!q8) {
    llb_kgemv(fq, wqkvp18, n4, hb18, qkvp18, n8192, grid);
    // Q4_K z with beta + alpha (Q8_0, d 10) in its launch: 2 n32 blocks a row each first
    u32 rz = LLB_FM_RB(fz, n4), cz = n4 / 4, nba = 2 * n32 + (grid == 768 ? 984 : grid);
    if ((llb_q4glue & 1) && fz == LLB_FM_Q4_K && fb == 1 && fa == 1 && d10 == 10 && cz % 256 == 0) {
      if (!LLB_LAUNCH(gpu_warpkba, nba, 1, 128, &gtp, &rz, &cz, &hb18, &zz, &nz, &d10, &bop, &aop,
        &rg18, &cg18, &bpre, &apre, &n32)) {
        err_fail("device launch failed");
      }
    } else {
      llb_kgemv(fz, gtp, n4, hb18, zz, nz, grid);
      // warpqc's cat is d 10 only; the 0.8B's d 8 (tools/payload-w1024.patch) runs each GEMV
      if (fb == 1 && fa == 1 && (d10 == 10 || d10 == 11)) {
        if (!LLB_LAUNCH(d10 == 11 ? gpu_warpqc11 : gpu_warpqc, grid, 1, 128, &rg18, &cg18, &hb18, &ba)) {
          err_fail("device launch failed");
        }
      } else {
        llb_kgemv(fb, bop, n4, hb18, bpre, n32, grid);
        llb_kgemv(fa, aop, n4, hb18, apre, n32, grid);
      }
    }
  }
  llb_dptr dxo = qx18 + 2 * lv;
  u32 q8Go = lv / 256;
  if (!LLB_LAUNCH(gpu_midconv, 1 + gconv, 1, 256, &bpre, &apre, &dtp, &sap, &beta, &dec, &n32,
    &cvp, &qkvp18, &h0p, &h1p, &h2p, &cnv, &n8192)
    || !LLB_LAUNCH(gpu_l2qk, 2 * hs16, 1, 64, &cnv, &cnvk, &qt, &kt, &sq.f, &hs16, &rep)
    || !LLB_LAUNCH(gpu_gdl, hs32, gdy, 128, &Sp, &qt, &kt, &vn, &dec, &beta, &gout, &hs32)
    || !LLB_LAUNCH(gpu_grn, hs32, 1, 64, &gout, &snp, &zz, &normed, &hs32)
    || (fo == 1 && (llb_q4dp & 16) && lv % 256 == 0
      ? !LLB_LAUNCH(gpu_q8x2, q8Go, 1, 256, &normed, &qx18, &dxo, &nz)
        || !LLB_LAUNCH(gpu_q8dp2, n4, 1, 128, &sop, &ro18, &qx18, &dxo, &yp, &n4)
      : fo == 1 && llb_tuned(fo, lv) && !LLB_LAUNCH(gpu_warpq, grid, 1, 128, &sop, &ro18, &co18, &normed, &yp, &n4, &dso))) {
    err_fail("device launch failed");
  }
  if (fo != 1 || (!((llb_q4dp & 16) && lv % 256 == 0) && !llb_tuned(fo, lv))) {
    llb_kgemv(fo, sop, lv, normed, yp, n4, grid);
  }
}

#include "llb_kv_impl.h"

static void llb_fulb_run(volatile WarpOp* o, u64 yp, u32 grid, const volatile u32* tw) {
  u64 base22 = o->w, xp22 = o->x, kcp22 = o->k, vcp22 = o->v;
  u64 anp22 = base22 + o->ban, wqp22 = base22 + o->bq, wkp22 = base22 + o->bg;
  u64 wvp22 = base22 + o->bb, wqnp22 = base22 + o->ba, wknp22 = base22 + o->bsa;
  u64 wop22 = base22 + o->bdt;
  u32 c22 = o->c, pos22 = c22 >> 5, rg22 = o->brg, cg22 = rg22 / 17 * 4;
  u32 ro22 = o->bro, co22 = ro22 / 17 * 4;
  // q heads then gates (qa each), k and v (kv each)
  u32 qa = llb_sh.nh * llb_sh.hd, kv = llb_sh.nkv * llb_sh.hd;
  u64 kslot22 = kcp22 + (u64)pos22 * kv * 4, vslot22 = vcp22 + (u64)pos22 * kv * 4;
  // the score planes: 2^max(dT, 17) floats a head (llb_attn4; tools/payload-anyshape.patch)
  u32 pl22 = (c22 & 31) > 17 ? (c22 & 31) : 17;
  u64 s22 = gpu_atts, p22 = gpu_atts + ((u64)llb_sh.nh << pl22) * 4;
  llb_dptr attn22 = gpu_blk, gated22 = attn22 + qa * 4;
  llb_dptr h22 = gpu_blk + 2 * qa * 4, qgn22 = h22 + llb_sh.d * 4;
  llb_dptr qg22 = qgn22 + 2 * qa * 4, gate22 = qg22 + qa * 4;
  llb_dptr kb22 = qg22 + 2 * qa * 4, kn22 = kb22 + kv * 4, vb22 = kn22 + kv * 4;
  u32 n4 = llb_sh.d, n8192 = 2 * qa, n1024 = kv, d10 = llb_cdepth(llb_sh.d), one = 1, zero = 0;
  u32 nqa = qa, dqa = llb_cdepth(qa), ah22 = llb_sh.nh;
  u32 rq22 = llb_sh.nh, rk22 = llb_sh.nkv, gog22 = (qa + 1023) / 1024;
  u32 grp22 = llb_sh.nh / llb_sh.nkv;
  void* q22[] = { &wqp22, &rg22, &cg22, &h22, &qgn22, &n8192, &d10 };
  void* k22[] = { &wkp22, &rg22, &cg22, &h22, &kb22, &n1024, &d10 };
  void* v22[] = { &wvp22, &rg22, &cg22, &h22, &vb22, &n1024, &d10 };
  Q8Cat qc22 = { { wqp22, wkp22, wvp22, 0 }, { qgn22, kb22, vb22, 0 },
    { n8192, n8192 + n1024, n8192 + 2 * n1024, n8192 + 2 * n1024 } };
  (void)q22; (void)k22; (void)v22;
  u32 fq = tw ? tw[14] >> 28 : 1, fk = tw ? tw[15] >> 28 : 1;
  u32 fv = tw ? tw[16] >> 28 : 1, fo = tw ? tw[19] >> 28 : 1;
  bool q8 = fq == 1 && fk == 1 && fv == 1 && (d10 == 10 || d10 == 11);
  bool dp22 = q8 && (llb_q4dp & 16) && n4 % 256 == 0;
  llb_dptr qx22 = gpu_q8c, dx22 = qx22 + 2 * n4;
  u32 q8G22 = n4 / 256, nc22 = qc22.end[3];
  bool fz22 = dp22 && (llb_q4dp & 64);
  if (!(fz22 ? LLB_LAUNCH(gpu_rnormq, 1, 1, 1024, &xp22, &anp22, &h22, &n4, &qx22, &dx22)
      : LLB_LAUNCH(gpu_rnorm, 1, 1, 1024, &xp22, &anp22, &h22, &n4))
    || (dp22 && ((!fz22 && !LLB_LAUNCH(gpu_q8x2, q8G22, 1, 256, &h22, &qx22, &dx22, &n4))
      || !LLB_LAUNCH(gpu_q8dp2c, nc22, 1, 128, &rg22, &qx22, &dx22, &qc22)))
    || (q8 && !dp22 && !LLB_LAUNCH(d10 == 11 ? gpu_warpqc11 : gpu_warpqc, grid, 1, 128, &rg22, &cg22, &h22, &qc22))) {
    err_fail("device launch failed");
  }
  if (!q8) {
    llb_kgemv(fq, wqp22, n4, h22, qgn22, n8192, grid);
    llb_kgemv(fk, wkp22, n4, h22, kb22, n1024, grid);
    llb_kgemv(fv, wvp22, n4, h22, vb22, n1024, grid);
  }
  CUfunction qkr_fn = llb_yarn_on ? gpu_pfqkr : gpu_qkr;
  bool use_fd = llb_kv_type != 0 || (c22 & 31) > 17;
  bool slot_ok = llb_kv_type == 0
    ? (LLB_LAUNCH(gpu_slot, kv > 1024 ? kv / 256 : 1, 1, kv > 1024 ? 256 : kv, &kn22, &kslot22)
      && LLB_LAUNCH(gpu_slot, kv > 1024 ? kv / 256 : 1, 1, kv > 1024 ? 256 : kv, &vb22, &vslot22))
    : LLB_LAUNCH(llb_kv_type == 1 ? gpu_pfslot_f16 : gpu_pfslot_q8, 1, 2, 256, &kn22, &vb22, &kcp22, &vcp22, &pos22, &n1024);
  if (!LLB_LAUNCH(qkr_fn, rq22, 1, 256, &qgn22, &wqnp22, &qg22, &n8192, &one, &pos22)
    || !LLB_LAUNCH(qkr_fn, rk22, 1, 256, &kb22, &wknp22, &kn22, &n1024, &zero, &pos22)
    || !slot_ok
    || !(use_fd ? llb_fd_run(ah22, qg22, kcp22, vcp22, attn22, gpu_atts, c22, grp22)
      : (llb_sk8_enabled() && llb_sk8_fits(c22, ah22) ? llb_sk8_launch(qg22, kcp22, vcp22, attn22, c22, grp22, ah22)
        : llb_attn4_run(ah22, qg22, kcp22, vcp22, attn22, s22, p22, c22, grp22)))
    || !LLB_LAUNCH(gpu_og, gog22, 1, 1024, &attn22, &gate22, &gated22, &nqa)
    || (fo == 1 && llb_tuned(fo, qa) && !LLB_LAUNCH(gpu_warpq, grid, 1, 128, &wop22, &ro22, &co22, &gated22, &yp, &n4, &dqa))) {
    err_fail("device launch failed");
  }
  if (fo != 1 || !llb_tuned(fo, qa)) {
    llb_kgemv(fo, wop22, qa, gated22, yp, n4, grid);
  }
}

// The whole-pass bang (tools/payload-pass.patch): layers s..s+k-1 of one
// step, each the linb (SSM) or fulb (full, (i + 1) % 4 == 0) chain into a,
// then the fbn chain (x, a) into the next x; the last into y. The layer state
// lives here, not in the interpreter: per SSM layer a ring of four 8192 conv
// buffers (h0, h1, h2, qkva = b[r .. r + 3 mod 4], r += 1 a step: lin.go's
// (h1, h2, qkva) rotation; qkva's GEMV writes all 8192 rows before conv reads
// it) and S (2^19); per full layer kc, vc (2^(dT + 10)). Zeroed at first use
// as Array.new(F32, _, 0.0) was; each layer must then see pos, pos + 1, ...
// a and the x ping-pong are fully written (4096 rows) before each read.
// tools/payload-anyshape.patch: the caches are allocated by position (pass_kv), up to the
// pass's KV capacity (pass_cap, the config word: prompt + steps), not 2^dT up front; the layer
// arrays hold LLB_MAXL layers (comp.ts, was 64).
static llb_dptr pass_b[LLB_MAXL], pass_S[LLB_MAXL], pass_kc[LLB_MAXL], pass_vc[LLB_MAXL], pass_x[3];
static u32  pass_r[LLB_MAXL], pass_pos[LLB_MAXL], pass_dT;
static size_t pass_kcap[LLB_MAXL];  // slots allocated in pass_kc[i] / pass_vc[i]
static u32  pass_cap;               // the KV capacity in positions (Mail cfg[3])
static bool pass_on[LLB_MAXL];

static llb_dptr pass_zero(size_t n) {
  llb_dptr p = llb_alloc_zero(n * 4);
  if (!p) {
    err_fail("warp pass: cannot allocate the layer state");
  }
  return p;
}

#include "llb_banks_impl.h"

// layer i's state at pos: allocated (pos 0), zeroed (pos 0 again: the next prompt of a
// multi-prompt run, engine ids cut at ","), else pos must follow the last
static void pf_dump(u32 i, bool full, u32 pos, LlbShape sh);  // llb_pf.h: G3's LLB_PF_DUMP
static int spec_k;                 // LLB_SPEC's K (-1 off; defined below), set in warp_serve
static const char* spec_mtp;       // LLB_MTP
int llb_bx_max(void);
// tools/payload-anyshape.patch: full layer i's KV slots by position. A step at pos may write
// slots up to pos + 4096 (a fast prefill chunk) + 64 (spec drafts); the layer grows to
// min(pass_cap, max(that, 2x)) slots, zeroed past the copied ones, one layer's copy in flight
// at a time. LLB_SPEC / LLB_MTP / LLB_BATCH (whose kernels read every slot of the 2^dT tree)
// take all of pass_cap at once.
static void pass_kv(u32 i, u32 pos, LlbShape sh) {
  size_t row = (size_t)sh.nkv * sh.hd, rbytes = llb_kv_row_bytes(row), need = (size_t)pos + 4096 + 64;
  if (spec_k >= 0 || spec_mtp || llb_bx_max() >= 2 || need > pass_cap) {
    need = pass_cap;
  }
  if (pass_kcap[i] >= need) {
    return;
  }
  size_t n = 2 * pass_kcap[i] > need ? 2 * pass_kcap[i] : need;
  n = n < pass_cap ? n : pass_cap;
  // Grow K then free old K, then grow V then free old V to halve transient peak VRAM during resize.
  llb_dptr k = llb_alloc_zero(n * rbytes);
  if (!k) {
    fprintf(stderr, "warp pass: cannot allocate %zu KV slots (%.1f MiB) for layer %u; free VRAM or lower the context\n",
      n, 2.0 * n * rbytes / 1048576.0, i);
    err_fail("warp pass: out of device memory for the KV cache");
  }
  if (pass_kcap[i] != 0) {
    if (!llb_copy(k, pass_kc[i], pass_kcap[i] * rbytes) || !llb_sync() || cuMemFree(pass_kc[i]) != CUDA_SUCCESS) {
      err_fail("warp pass: cannot grow the KV cache");
    }
  }
  pass_kc[i] = k;
  llb_dptr v = llb_alloc_zero(n * rbytes);
  if (!v) {
    fprintf(stderr, "warp pass: cannot allocate %zu KV slots (%.1f MiB) for layer %u; free VRAM or lower the context\n",
      n, 2.0 * n * rbytes / 1048576.0, i);
    err_fail("warp pass: out of device memory for the KV cache");
  }
  if (pass_kcap[i] != 0) {
    if (!llb_copy(v, pass_vc[i], pass_kcap[i] * rbytes) || !llb_sync() || cuMemFree(pass_vc[i]) != CUDA_SUCCESS) {
      err_fail("warp pass: cannot grow the KV cache");
    }
  }
  pass_vc[i] = v;
  pass_kcap[i] = n;
}

#include "llb_cowrie.h"

static void pass_layer(u32 i, bool full, u32 pos, u32 dT, LlbShape sh) {
  u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
  (void)dT;
  pf_dump(i, full, pos, sh);
  pfx_restore(i, full, pos, sh);  // W1-KVPFX
  cowrie_restore_layer(i, full, pos, sh);  // Cowrie v1.2 persistent StatePage restore
  if (i >= LLB_MAXL) {
    err_fail("warp pass: more layers than LLB_MAXL");
  }
  if (full) {
    pass_kv(i, pos, sh);
  }
  if (!pass_on[i]) {
    if (pos != 0) {
      err_fail("warp pass: a layer's state must start at pos 0");
    }
    if (!full) {
      pass_b[i] = pass_zero(4 * (size_t)cv);
      pass_S[i] = pass_zero((size_t)sh.lvh * sh.sd * sh.sd);
    }
    pass_on[i] = true;
  } else if (pos == 0) {
    // the next prompt of a multi-prompt run (engine ids cut at ","): fresh state
    // === S2 twoheads SOURCE-SPEC — UNVERIFIED-BY-REEMIT (bend toolchain down) ===
    // Retention delta to apply with the re-emit: zero the state here only on an
    // explicit reset (a new/absent session); a same-conversation request starts
    // at the retained pos + 1 and skips this branch, passing the guard below
    // unchanged (pass_pos[i] + 1 == pos). Served request-side today in
    // tools/sys1dual/dual.c (retained session record). === end S2 SOURCE-SPEC ===
    bool z = full ? llb_zero(pass_kc[i], pass_kcap[i] * llb_kv_row_bytes((size_t)sh.nkv * sh.hd))
        && llb_zero(pass_vc[i], pass_kcap[i] * llb_kv_row_bytes((size_t)sh.nkv * sh.hd))
      : llb_zero(pass_b[i], 4 * (size_t)cv * 4) && llb_zero(pass_S[i], (size_t)sh.lvh * sh.sd * sh.sd * 4);
    if (!z) {
      err_fail("warp pass: cannot reset the layer state");
    }
  } else if (pass_pos[i] + 1 != pos) {
    err_fail("warp pass: a layer served out of order");
  }
  pass_pos[i] = pos;

  pfx_take(i, full, pos, sh);  // W1-KVPFX
  cowrie_save_layer(i, full, pos, sh);  // Cowrie v1.2 persistent StatePage save
}

#include "llb_sampler_impl.h"
// W1-SAMPLER (host/llb_sampler.h): LLB_SAMPLE="temp=..,top_k=..,top_p=..,min_p=..,seed=..,
// logprobs=n,..." turns the head's device argmax into a host draw from the copied logits
// (one D2H of the vocab row a token). Unset, or argmax-equivalent (greedy, no bias, no
// penalties) with logprobs=0, it never runs: every path stays byte-identical. Under LLB_SPEC
// a served row's token is llb_smp_verify's (Leviathan et al. 2023 Alg. 1 with the drafter's
// deterministic proposal: accept w.p. p(draft), else a draw from p without it), so spec
// decode stays distribution-exact (tools/sampler/README.md, gate S). The penalty window reads
// smp_hist (every position's input token, both prefill tiers). llb_sampler_configure: the
// per-request C ABI (a server swaps params between requests; NULL or "" = back to argmax).
static LlbSmp* smp;
static int smp_env;
static u32* smp_hist;
static u32 smp_cap;
static float* smp_lg;
static u32 smp_nv;
static LlbSmpParams smp_par;

int llb_sampler_configure(const char* spec) {
  char err[160];
  LlbSmpParams p;
  llb_smp_defaults(&p);
  smp_env = 1;
  if (spec && *spec && llb_smp_parse(&p, spec, err, sizeof err) != 0) {
    fprintf(stderr, "%s\n", err);
    return -1;
  }
  llb_smp_free(smp);
  smp = NULL;
  smp_par = p;
  return 0;
}

#include "llb_grammar_impl.h"
// G1 (host/llb_grammar.h): grammar-constrained decoding. LLB_GRAMMAR=<file.gbnf> or
// LLB_JSON_SCHEMA=<file.json>, with LLB_GRAMMAR_AT=<prompt token count> (the first
// generated position: the host never sees the prompt length) and LLB_TOKENIZER=<the pack's
// tokenizer.bin>; or llb_grammar_configure per request. From that position on, smp_pick
// masks a copy of the vocab row before the W1-SAMPLER chain (llama.cpp's grammar-first
// order: a bias stage ahead of it) and advances the match by the picked token; logprobs
// and the written logit stay the raw model's. Unset (the default) gr_on() is false and
// smp_on() is the W1-SAMPLER expression: every path stays byte-identical. Positions before
// LLB_GRAMMAR_AT keep the device argmax untouched when the sampler is argmax-equivalent.
// Refused with LLB_SPEC (a cycle verifies T rows at once; the mask is per accepted token).
static LlbGram* gr;
static LlbGVocab* gr_v;
static LlbGMatch* gr_m;
static int gr_env;
static u32 gr_at;
static uint32_t* gr_bits;
static float* gr_lg;
static u32 gr_nv;

// kind "gbnf" | "json_schema" (text = the grammar / schema), NULL or "" = off; at = the
// first generated position. 0, or -1 with a message on stderr (the grammar is then off).
int llb_grammar_configure(const char* kind, const char* text, u32 at) {
  char err[256];
  gr_env = 1;
  llb_gm_free(gr_m);
  gr_m = NULL;
  llb_gram_free(gr);
  gr = NULL;
  if (!kind || !*kind || !text) {
    return 0;
  }
  const char* sp = getenv("LLB_SPEC");
  if (sp && atoi(sp) > 0) {
    fprintf(stderr, "grammar: not with LLB_SPEC\n");
    return -1;
  }
  char* gb = NULL;
  if (!strcmp(kind, "json_schema")) {
    gb = llb_gram_schema_to_gbnf(text, err, sizeof err);
    if (!gb) {
      fprintf(stderr, "%s\n", err);
      return -1;
    }
  } else if (strcmp(kind, "gbnf")) {
    fprintf(stderr, "grammar: kind must be gbnf or json_schema\n");
    return -1;
  }
  gr = llb_gram_from_gbnf(gb ? gb : text, NULL, err, sizeof err);
  free(gb);
  if (!gr) {
    fprintf(stderr, "%s\n", err);
    return -1;
  }
  if (!gr_v) {
    const char* tp = getenv("LLB_TOKENIZER");
    gr_v = tp ? llb_gv_load(tp, err, sizeof err) : NULL;
    if (!gr_v) {
      fprintf(stderr, "%s\n", tp ? err : "grammar: set LLB_TOKENIZER to the pack's tokenizer.bin");
      llb_gram_free(gr);
      gr = NULL;
      return -1;
    }
  }
  gr_m = llb_gm_new(gr, gr_v);
  gr_at = at;
  return 0;
}

static bool gr_on(void) {
  if (!gr_env) {
    gr_env = 1;
    const char* g = getenv("LLB_GRAMMAR");
    const char* j = getenv("LLB_JSON_SCHEMA");
    if (g || j) {
      const char* at = getenv("LLB_GRAMMAR_AT");
      FILE* f = fopen(g ? g : j, "rb");
      char* t = NULL;
      long n = -1;
      if (f && !fseek(f, 0, SEEK_END) && (n = ftell(f)) >= 0 && !fseek(f, 0, SEEK_SET) && (t = malloc((size_t)n + 1))) {
        n = (long)fread(t, 1, (size_t)n, f);
        t[n] = 0;
      }
      if (f) {
        fclose(f);
      }
      if (!t || !at || llb_grammar_configure(g ? "gbnf" : "json_schema", t, (u32)atoi(at)) != 0) {
        err_fail(!at ? "LLB_GRAMMAR/LLB_JSON_SCHEMA: set LLB_GRAMMAR_AT to the prompt's token count"
                     : "LLB_GRAMMAR/LLB_JSON_SCHEMA: cannot set up the grammar");
      }
      free(t);
    }
  }
  return gr_m != NULL;
}

static bool smp_on(void) {
  if (!smp_env && llb_sampler_configure(getenv("LLB_SAMPLE")) != 0) {
    err_fail("LLB_SAMPLE: bad sampler spec");
  }
  return !(llb_smp_is_argmax(&smp_par) && smp_par.n_logprobs == 0) || gr_on();
}

// GPU-native exact temperature sampling (zero 1MB D2H copy, runs inside CUDA Graph!)
static CUfunction gpu_smp_part, gpu_smp_pick, gpu_smp_vpick;
static llb_dptr gpu_smp_buf, gpu_smp_vout;
static bool gpu_smp_loaded;
static bool smp_gpu_temp_ok(void) {
  return smp_on() && !gr_on() && smp_par.temp > 0.0f
    && smp_par.top_k <= 0 && smp_par.top_p >= 1.0f && smp_par.min_p <= 0.0f
    && smp_par.n_bias == 0 && llb_smp_pen_off(&smp_par) && smp_par.n_logprobs == 0;
}
static double smp_draw_seed(uint64_t seed, uint64_t pos, uint32_t k) {
  uint64_t z = seed ^ 0x6A09E667F3BCC909ull;
  z += (pos * 4 + k + 1) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}
static void smp_gpu_init(void) {
  if (gpu_smp_loaded) return;
  if (cuModuleGetFunction(&gpu_smp_part, gpu_lib, "llb_smp_part") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_smp_pick, gpu_lib, "llb_smp_pick_gpu") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_smp_vpick, gpu_lib, "llb_smp_vpick_gpu") != CUDA_SUCCESS) {
    err_fail("LLB_SAMPLE: cannot load GPU sampling kernels");
  }
  gpu_smp_buf = llb_alloc_zero(256 * sizeof(double));
  gpu_smp_vout = llb_alloc_zero(16 * 16);
  if (!gpu_smp_buf || !gpu_smp_vout) err_fail("LLB_SAMPLE: cannot alloc GPU sampling scratch");
  gpu_smp_loaded = true;
}

// position pos's input token (prompt or generated) into the penalty history
static void smp_note(u32 pos, u32 tok) {
  if (!smp_env) {
    smp_on();
  }
  if (pos == 0 && gr_m) {
    llb_gm_reset(gr_m);   // the next prompt of a multi-prompt run
  }
  if (llb_smp_is_argmax(&smp_par) && smp_par.n_logprobs == 0) {
    return;
  }
  if (pos >= smp_cap) {
    u32 c = smp_cap ? smp_cap : 4096;
    while (c <= pos) c *= 2;
    smp_hist = realloc(smp_hist, (size_t)c * 4);
    if (!smp_hist) err_fail("LLB_SAMPLE: cannot grow the history");
    memset(smp_hist + smp_cap, 0, (size_t)(c - smp_cap) * 4);
    smp_cap = c;
  }
  smp_hist[pos] = tok;
}

// the token for pos + 1 from the nv logits at lg (device): a draw, or (draft >= 0) the spec
// verify of the drafter's token; its id and logit replace words 1 and 0 of the four words at yp
static void smp_pick(u64 yp, llb_dptr lg, u32 nv, u32 pos, int draft) {
  bool gram = gr_on() && pos + 1 >= gr_at;
  if (!gram && llb_smp_is_argmax(&smp_par) && smp_par.n_logprobs == 0) {
    return;   // only the grammar turned the host pick on, and not yet: the device argmax
  }
  if (!smp || nv != smp_nv) {
    llb_smp_free(smp);
    smp = llb_smp_new(&smp_par, (int)nv);
    if (smp_lg) cuMemFreeHost(smp_lg);
    smp_lg = NULL;
    if (cuMemHostAlloc((void**)&smp_lg, (size_t)nv * 4, 0) != CUDA_SUCCESS) smp_lg = NULL;
    smp_nv = nv;
    if (!smp || !smp_lg) err_fail("LLB_SAMPLE: cannot allocate the sampler");
  }
  float y[4];
  if (!llb_read(smp_lg, lg, (size_t)nv * 4) || !llb_read(y, yp, 16)) {
    err_fail("LLB_SAMPLE: cannot read the logits");
  }
  llb_smp_history(smp, (const int*)smp_hist, (int)pos + 1);
  int acc = 0;
  int t;
  if (gram) {
    // greedy fast path: the raw argmax, when the grammar allows it, is the masked argmax
    int fast = -1;
    if (llb_smp_is_argmax(&smp_par)) {
      int a = llb_smp_sample(smp, smp_lg, (uint64_t)pos + 1);
      fast = llb_gm_allows(gr_m, a) ? a : -1;
    }
    if (fast >= 0) {
      t = fast;
    } else {
      if (nv != gr_nv) {
        gr_bits = realloc(gr_bits, (size_t)(nv + 31) / 32 * 4);
        gr_lg = realloc(gr_lg, (size_t)nv * 4);
        gr_nv = nv;
        if (!gr_bits || !gr_lg) err_fail("grammar: cannot allocate the mask");
      }
      if (llb_gm_mask(gr_m, gr_bits, (int)nv) == 0) {
        err_fail("grammar: dead end (no token can continue the grammar)");
      }
      memcpy(gr_lg, smp_lg, (size_t)nv * 4);
      llb_gm_apply(gr_bits, gr_lg, (int)nv);
      t = llb_smp_sample(smp, gr_lg, (uint64_t)pos + 1);
    }
    if (llb_gm_accept(gr_m, t) != 0) {
      err_fail("grammar: the picked token is not allowed");
    }
  } else {
    t = draft >= 0 ? llb_smp_verify(smp, smp_lg, draft, NULL, (uint64_t)pos + 1, &acc)
                   : llb_smp_sample(smp, smp_lg, (uint64_t)pos + 1);
  }
  y[0] = smp_lg[t];
  y[1] = (float)t;
  if (!llb_write(yp, y, 16)) {
    err_fail("LLB_SAMPLE: cannot write the token");
  }
  if (smp_par.n_logprobs > 0) {
    int ids[LLB_SMP_MAX_LOGPROBS];
    float lp[LLB_SMP_MAX_LOGPROBS], lt = 0.0f;
    llb_smp_logprobs(smp_lg, (int)nv, smp_par.n_logprobs, ids, lp, t, &lt);
    fprintf(stderr, "logprobs %u %d %.6f", pos + 1, t, (double)lt);
    for (int i = 0; i < smp_par.n_logprobs && i < (int)nv; i += 1) {
      fprintf(stderr, " %d:%.6f", ids[i], (double)lp[i]);
    }
    fprintf(stderr, "\n");
  }
}

static bool llb_img_is_start(u32 tok);
static bool llb_img_step(u32 tok, u32 pos, llb_dptr x, u32 d);
static void llb_img_seen_row(u32 pos, llb_dptr x, u32 d);
#include "llb_pf.h"
#include "llb_spec_impl.h"
#include "llb_vision_impl.h"
#include "llb_batch_impl.h"
#include "llb_turbo_impl.h"
#include "llb_draft_impl.h"

// tools/payload-anyshape.patch: a device scratch buffer at least n bytes (zeroed when grown:
// the GEMV bodies read x's pad tail to the next power of two, so every pad must be finite)
static void llb_scratch(CUdeviceptr* p, size_t* have, size_t n, const char* what) {
  if (n <= *have) {
    return;
  }
  llb_graph_bail();
  if (*p != 0 && (!llb_sync() || cuMemFree(*p) != CUDA_SUCCESS)) {
    err_fail("warp pass: cannot free a scratch buffer");
  }
  *p = llb_alloc_zero(n);
  if (!*p) {
    fprintf(stderr, "warp pass: cannot allocate %zu bytes of %s scratch\n", n, what);
    err_fail("warp pass: out of device memory for the scratch");
  }
  *have = n;
}

static u64 llb_p2(u64 n) {
  u64 p = 1;
  while (p < n) {
    p <<= 1;
  }
  return p;
}

// Legacy MTP27 shapes (9B / 27B mode-9 + f32 KV + LLB_MTP drafter pack)
static bool llb_legacy(LlbShape sh, u32 dT, u32 nl) {
  u32 qa = sh.nh * sh.hd, lv = sh.lvh * sh.sd;
  bool ok = (sh.d == 4096 || sh.d == 5120) && sh.f > 8192 && sh.f <= 17408 && sh.hd == 256 && sh.sd == 128
    && (sh.nh == 4 * sh.nkv || sh.nh == 6 * sh.nkv) && sh.nkv == 4 && sh.lkh * sh.sd == 2048
    && (sh.lvh == 2 * sh.lkh || sh.lvh == 3 * sh.lkh) && qa == lv && dT <= 17 && nl <= 64;
  for (u32 i = 0; ok && i < nl; i += 1) {
    ok = llb_full(i) == ((i + 1) % 4 == 0) && gpu_mail->pt[i][26] == 0;
  }
  return ok;
}

// Universal dense Qwen3.5 shapes (0.8B, 2B, 4B, 9B, 27B, etc.) — spec / batch / CUDA graphs ALL unlocked!
static bool llb_dense_ready(LlbShape sh, u32 nl) {
  bool ok = sh.d % 256 == 0 && sh.f % 256 == 0 && sh.hd == 256 && sh.sd == 128
    && (sh.lvh * sh.sd) % 256 == 0 && (sh.nh * sh.hd) % 256 == 0 && nl <= LLB_MAXL;
  for (u32 i = 0; ok && i < nl; i += 1) {
    ok = gpu_mail->pt[i][26] == 0;
  }
  return ok;
}

// the first pass: the config words to the device (llb_cfg: eps, rope base, rope dims), the
// scratch sized from the shape, one stderr line naming both
static void llb_pass_init(LlbShape sh, u32 dT, u32 nl) {
  cowrie_nl = nl;
  u32 cf[4] = { gpu_mail->cfg[0], gpu_mail->cfg[1], gpu_mail->cfg[2], gpu_mail->cfg[3] };
  CUdeviceptr cp;
  size_t cz;
  if (cuModuleGetGlobal(&cp, &cz, gpu_lib, "llb_cfg") != CUDA_SUCCESS || cz != 16 || !llb_write(cp, cf, 16)) {
    err_fail("warp pass: cannot set the model config on the device");
  }
  pass_cap = cf[3];
  float yfac = 1.0f, ymscale = 1.0f;
  llb_kv_init(dT, pass_cap, &yfac, &ymscale);
  const char* t_yo = getenv("LLB_YARN_ORIG_CTX");
  u32 t_orig_ctx = t_yo != NULL && atoi(t_yo) >= 4096 ? (u32)atoi(t_yo) : 262144u;
  turbo_upload_rope_invf(cf[1], cf[2], yfac, t_orig_ctx);
  if (llb_turbo_enabled()) turbo_load_kernels();
  u64 d = sh.d, f = sh.f, qa = (u64)sh.nh * sh.hd, kv = (u64)sh.nkv * sh.hd, lv = (u64)sh.lvh * sh.sd;
  u64 lvh = sh.lvh, cv = 2 * (u64)sh.lkh * sh.sd + lv, e18 = 4 * lv + 4 * lvh + cv, hb = e18 > 39040 ? e18 : 39040;
  // gpu_blk (floats): fbn x1 h2 g u silu (+ silu's pad), linb's rows to normed and hb18 (+ pads),
  // fulb's rows (+ h22's and gated22's pads)
  u64 nb = 2 * d + 3 * f;
  nb = nb > 2 * d + 2 * f + llb_p2(f) ? nb : 2 * d + 2 * f + llb_p2(f);
  nb = nb > d + llb_p2(d) ? nb : d + llb_p2(d);
  nb = nb > hb + llb_p2(d) ? nb : hb + llb_p2(d);
  nb = nb > e18 + llb_p2(lv) ? nb : e18 + llb_p2(lv);
  nb = nb > e18 + lv ? nb : e18 + lv;
  nb = nb > 6 * qa + d + 3 * kv ? nb : 6 * qa + d + 3 * kv;
  nb = nb > 2 * qa + llb_p2(d) ? nb : 2 * qa + llb_p2(d);
  nb = nb > qa + llb_p2(qa) ? nb : qa + llb_p2(qa);
  u64 mc = d > f ? d : f;
  mc = mc > qa ? mc : qa;
  mc = mc > lv ? mc : lv;
  static size_t hblk = 81920 * 4, hq8b = 32768, hq8c = 40960, hhead = 8192 * 4, hatts = (size_t)2 * 24 * (1u << 17) * 4;
  llb_scratch(&gpu_blk, &hblk, nb * 4, "gpu_blk");
  llb_scratch(&gpu_q8b, &hq8b, mc + mc / 32 * 8 + 256, "gpu_q8b");
  llb_scratch(&gpu_q8c, &hq8c, 2 * mc + mc / 32 * 8 + 256, "gpu_q8c");
  llb_scratch(&gpu_headh, &hhead, llb_p2(d) * 4, "gpu_headh");
  // FlashDecoding (kv_type != f32 or dT > 17) needs only O(1) scratch: nh * 256 * 260 floats (~4-6 MiB)
  size_t fd_bytes = (size_t)sh.nh * 256 * 260 * 4;
  size_t atts_bytes = (llb_kv_type != 0 || dT > 17) ? fd_bytes : (size_t)2 * sh.nh * ((size_t)1 << (dT > 17 ? dT : 17)) * 4;
  llb_scratch(&gpu_atts, &hatts, atts_bytes, "gpu_atts");
  union { u32 u; float f; } ep = { cf[0] }, rb = { cf[1] };
  static const char* kv_nm[3] = { "f32", "f16", "q8" };
  fprintf(stderr, "shape d_model %u d_ff %u heads %u kv %u layers %u lin %u/%u sd %u eps %g rope %g/%u kv_cap %u (dT %u) kv=%s(%zuB) yarn=%.2f(ms=%.4f) mode=%s turbo=%s spec=%d%s\n",
    sh.d, sh.f, sh.nh, sh.nkv, nl, sh.lkh, sh.lvh, sh.sd, (double)ep.f, (double)rb.f, cf[2], cf[3], dT,
    kv_nm[llb_kv_type], llb_kv_row_bytes(kv), (double)yfac, (double)ymscale,
    llb_exact_mode() ? "exact" : "fast",
    llb_turbo_enabled() ? "on" : "off",
    sa_max_k(),
    llb_dense_ready(sh, nl) ? "" : " [moe]");
}

static void pass_fold(WarpOp* o, u64 yp, u32 grid, LlbShape sh, u32 dT, u32 pos, bool dev);

// Note: 4-bit Cauchy-Schwarz screened unembed was benchmarked on Qwen3.5-4B/9B Q6_K unembeds
// and honestly dropped (18.86 ms vs 6.31 ms on 4B; 32.21 ms vs 12.87 ms on 9B due to 4-bit
// residual candidate overflow on Q6_K). Cauchy-Schwarz INT8 screening is kept exclusively
// for BF16 unembeds (Inkling 2 Mini SQ-20 in host/llb_inkling.cuh), where INT8 halves memory
// bandwidth while keeping residual norm tiny.

// LLB_STEP_US (reports/cuda-moe-speed): `stepus POS US` on stderr, the microseconds since the
// previous folded step began (the whole token period: the Bend loop, the pass and the head);
// timing only, nothing else changes. The decode run's steps print it too (reports/cuda-catchup)
static void step_us(u32 pos) {
  static int on = -1;
  static struct timespec sp;
  if (on < 0) {
    on = getenv("LLB_STEP_US") != NULL;
  }
  if (!on) {
    return;
  }
  struct timespec tn;
  clock_gettime(CLOCK_MONOTONIC, &tn);
  if (sp.tv_sec != 0) {
    fprintf(stderr, "stepus %u %lld\n", pos,
      (long long)(tn.tv_sec - sp.tv_sec) * 1000000 + (tn.tv_nsec - sp.tv_nsec) / 1000);
  }
  sp = tn;
}
static bool gen_ok(volatile WarpOp* o);
static void gen_run(volatile WarpOp* o, u64 yp, u32 grid, LlbShape sh, u32 dT, u32 pos, u32 n);

static void llb_pass_run(volatile WarpOp* o, u64 yp, u32 grid) {
  // reports/cuda-catchup: the decode run (pass_mail: fl word 47 bit 28 with the greedy steps
  // left, o->bsn bit 31 | n); taken off the op first, so every other path sees the plain step
  u32 gen = o->bsn >> 31 ? o->bsn & 0x7fffffffu : 0;
  if (gen != 0) {
    o->bsn = 0;
  }
  u32 c = o->c, dT = c & 31, pos = c >> 5, s = o->n, k = o->d;
  // LLB_STEP_US (reports/cuda-catchup amendment 1): `pfus US` at each prompt's first folded step,
  // the microseconds since the previous prompt's (a multi-prompt run's per-prompt period: its
  // prefill in either tier, the last step and the reset); timing only
  if (o->w != 0 && pos == 0 && getenv("LLB_STEP_US") != NULL) {
    static struct timespec pp;
    struct timespec tn;
    clock_gettime(CLOCK_MONOTONIC, &tn);
    if (pp.tv_sec != 0) {
      fprintf(stderr, "pfus %lld\n", (long long)(tn.tv_sec - pp.tv_sec) * 1000000 + (tn.tv_nsec - pp.tv_nsec) / 1000);
    }
    pp = tn;
  }
  volatile LlbShape* ms = &gpu_mail->sh;
  LlbShape sh = { ms->d, ms->f, ms->nh, ms->nkv, ms->hd, ms->lkh, ms->lvh, ms->sd };
  if (pass_x[0] == 0) {
    llb_sh = sh;
    for (u32 b = 0; b < 3; b += 1) {
      pass_x[b] = pass_zero(sh.d);
    }
    pass_dT = dT;
    llb_pass_init(sh, dT, s + k);
    // reports/cuda-moe-speed: a MoE file records each folded step as a CUDA graph (LLB_GRAPH's
    // replay: the same kernels, args and order) unless LLB_GRAPH is set; dense files unchanged
    for (u32 i = 0; i < s + k && getenv("LLB_GRAPH") == NULL; i += 1) {
      if (llb_moe(i)) {
        setenv("LLB_GRAPH", "1", 0);
      }
    }
  }
  if (dT != pass_dT) {
    err_fail("warp pass: dT changed");
  }
  if (memcmp(&sh, &llb_sh, sizeof sh) != 0) {
    err_fail("warp pass: the shape record changed");
  }
  if (pos >= pass_cap) {
    err_fail("warp pass: the position is past the KV capacity (prompt + steps); raise --steps");
  }
  // Unlock spec & batch across ALL dense Qwen3.5 shapes (0.8B/2B/4B/9B/27B) & all KV types!
  // Only LLB_MTP drafter packs still require legacy 9B/27B mode-9 shapes + f32 KV.
  if (spec_mtp && (!llb_legacy(sh, dT, s + k) || llb_kv_type != 0)) {
    err_fail("LLB_MTP: drafter pack requires 9B / 27B mode-9 shape and f32 KV");
  }
  if (llb_bx_max() >= 2 && !llb_dense_ready(sh, s + k)) {
    err_fail("LLB_BATCH: requires a dense Qwen3.5 shape (non-MoE, widths multiple of 256)");
  }
  if (spec_k >= 0 && !spec_mtp && (!llb_legacy(sh, dT, s + k) || llb_kv_type != 0 || llb_q4dp != 127)) {
    // Route generic shapes / mixed quants / FP16/Q8 KV cleanly to universal LLB_SPEC_AUTO engine!
    if (sa_shape_ok(sh, s + k, o->bb, o->bg)) {
      sa_k = spec_k > 7 ? 7 : (spec_k < 1 ? 0 : spec_k);
      sa_cur_k = sa_k > 5 ? 5u : (u32)sa_k;
      spec_k = -1;
    } else {
      err_fail("LLB_SPEC: unsupported model shape or quant format");
    }
  }
  llb_hidden_init();
  if (llb_hidden_path && !o->w) err_fail("LLB_DUMP_HIDDEN: folded pass required");
  if (spec_k >= 0) {
    if (o->w == 0 || o->n != 0 || llb_dump) {
      err_fail("LLB_SPEC: needs the folded whole-model pass (one op a token) and no LLB_DUMP");
    }
    if (!spec_hist) {
      spec_init(o, sh, dT, o->d);
    }
    if (!pf_take(o, pos, dT, sh, yp)) {
      spec_pass(o, yp, sh, dT, pos);
    }
    return;
  }
  u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
  if (pos == 0 && s == 0) {
    llb_dump_k += 1;
    if (draft_enabled() && sa_shape_ok(sh, o->d, o->bb, o->bg)) {
      draft_init(o->gm, pass_cap);
    }
  }
  u64 cur = o->x;
  bool fold = o->w != 0;
  if (fold && o->bsn < 2) {
    u32 ftok = (u32)((o->w - o->r) / LLB_FM_RB(o->bb, sh.d));
    smp_note(pos, ftok);
    sa_hist_note(pos, ftok);
  }
  if (fold && bx_take(o, pos, dT, sh, yp, grid)) {  // BATCH-NATIVE (LLB_BATCH)
    return;
  }
  if (fold && pf_take(o, pos, dT, sh, yp)) {
    return;
  }
  if (fold) {
    step_us(pos);
  }
  if (fold) {
    if (gen >= 2 && gen_ok(o)) {
      gen_run(o, yp, grid, sh, dT, pos, gen);
    } else {
      WarpOp op = *(WarpOp*)o;
      pass_fold(&op, yp, grid, sh, dT, pos, false);
    }
    return;
  }
  for (u32 j = 0; j < k; j += 1) {
    u32  i = s + j;
    bool full = llb_full(i);
    pass_layer(i, full, pos, dT, sh);
    u64 base = gpu_mail->pw[j];
    u32 p[20];
    for (u32 f = 0; f < 20; f += 1) {
      p[f] = gpu_mail->pt[i][f] & 0x0fffffffu;
    }
    WarpOp at = {0};
    at.w = base; at.x = cur; at.brg = o->brg; at.bro = o->bro; at.ban = p[0];
    if (full) {
      at.k = pass_kc[i]; at.v = pass_vc[i];
      at.bq = p[14]; at.bg = p[15]; at.bb = p[16];
      at.ba = p[17]; at.bsa = p[18]; at.bdt = p[19];
      at.c = c; at.fm = 1;
      llb_fulb_run(&at, pass_x[2], grid, gpu_mail->pt[i]);
    } else {
      u32 r = pass_r[i];
      pass_r[i] = r + 1;
      at.k  = pass_b[i] + (u64)(r % 4) * cv * 4;
      at.v  = pass_b[i] + (u64)((r + 1) % 4) * cv * 4;
      at.wn = pass_b[i] + (u64)((r + 2) % 4) * cv * 4;
      at.qk = pass_b[i] + (u64)((r + 3) % 4) * cv * 4;
      at.r  = pass_S[i];
      at.c = p[5]; at.bq = p[6]; at.bg = p[7]; at.bb = p[8]; at.ba = p[9];
      at.bsa = p[10]; at.bdt = p[11]; at.bcv = p[12]; at.bsn = p[13];
      llb_linb_run(&at, pass_x[2], grid, gpu_mail->pt[i]);
    }
    WarpOp ff = {0};
    ff.w = base + p[1]; ff.k = base + p[2]; ff.v = base + p[3]; ff.wn = base + p[4];
    ff.x = cur; ff.r = pass_x[2]; ff.n = sh.d; ff.rb = o->brg; ff.d = o->rb; ff.fm = 1;
    u64 nxt = j + 1 == k ? yp : pass_x[cur == pass_x[0] ? 1 : 0];
    if (llb_moe(i)) {  // tools/payload-moeany.patch
      ff.qk = base;
      llb_moe_run(&ff, nxt, grid, gpu_mail->pt[i], i);
    } else {
      llb_fbn_run(&ff, nxt, grid, gpu_mail->pt[i]);
    }
    if (llb_dump && llb_dump_pos >= 0) {
      llb_dptr hp[2] = { pass_x[2], nxt };
      u32 hn[2] = { sh.d, sh.d };
      llb_dump_put("h", pos, -1, i == 0 ? "wb" : "ab", hp, hn, 2);
      if ((int)pos == llb_dump_pos) {
        llb_dptr fp[6] = { gpu_blk, gpu_blk + sh.d * 4, gpu_blk + 2 * sh.d * 4,
          gpu_blk + (2 * sh.d + sh.f) * 4, gpu_blk + (2 * sh.d + 2 * sh.f) * 4, nxt };
        u32 fn[6] = { sh.d, sh.d, sh.f, sh.f, sh.f, sh.d };
        llb_dump_put("f", pos, (int)i, "wb", fp, fn, 6);
      }
    }
    cur = nxt;
  }
}

// One folded step at pos (o: the op's copy): the embedding row, every layer, rms_final, the head
// GEMV and llb_amax's four words into yp -- the launches llb_pass_run made inline before
// reports/cuda-catchup. dev: the decode run's later steps, whose token is the device's previous
// pick (yp word 1): llb_embt reads it there, so the host queues the step before it knows the id.
static void pass_fold(WarpOp* o, u64 yp, u32 grid, LlbShape sh, u32 dT, u32 pos, bool dev) {
  u32 s = o->n, k = o->d, c = dT | pos << 5;
  u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
  llb_graph_begin();
  u64 lg = gpu_logit;
  u32 nh = o->gm;
  if (s == 0 && llb_turbo_can_run(sh, k, o->bg)) {
    turbo_pass_emit(o, yp, grid, sh, dT, pos, dev, false, turbo_fd_nc(turbo_fd_tier(pos)));
    goto pass_fold_sample;
  }
  // the folded step: the token's embedding row into pass_x[0] (o->bb its
  // format, pass_mail admits Q8_0 and Q4_K; Q6_K the 0.8B's, tools/payload-w1024.patch)
  u64 er = o->w, x0 = pass_x[0], cur;
  u32 c4 = sh.d;
#if CUDA_VERSION >= 13000
  // reports/cuda-catchup: the embedding table lives in the corpus (unified memory) and a table
  // under 16 MiB is read in by a host memcpy, so each token's row first faulted its page over
  // (~40 us a new token): move the whole table to the device once (a hint; no bytes change)
  static u64 epf;
  if (epf != o->r) {
    epf = o->r;
    CUmemLocation lc = { CU_MEM_LOCATION_TYPE_DEVICE, gpu_dev };
    cuMemPrefetchAsync((CUdeviceptr)o->r, (size_t)o->gm * LLB_FM_RB(o->bb, sh.d), lc, 0, NULL);
  }
#endif
  if (dev) {
    u64 eb = o->r, ty = yp;
    u32 rb = LLB_FM_RB(o->bb, sh.d), fm = o->bb;
    if (!LLB_LAUNCH(gpu_embt, (c4 + 255) / 256, 1, 256, &eb, &rb, &fm, &ty, &c4, &x0)) {
      err_fail("device launch failed");
    }
  // (G4 F1, FUS-V46 V5) an <|image_pad|> slot takes its image row instead
  } else if (!llb_img_step((u32)((o->w - o->r) / LLB_FM_RB(o->bb, sh.d)), pos, x0, c4)
    && !LLB_LAUNCH(o->bb == LLB_FM_Q4_K ? gpu_embedk : o->bb == LLB_FM_Q6_K ? gpu_embed6 : gpu_embed, (c4 + 255) / 256, 1, 256, &er, &c4, &x0)) {
    err_fail("device launch failed");
  }
  if (!dev) {
    llb_img_seen_row(pos, x0, c4);
  }
  cur = x0;
  for (u32 j = 0; j < k; j += 1) {
    u32  i = s + j;
    bool full = llb_full(i);
    pass_layer(i, full, pos, dT, sh);
    u64 base = gpu_mail->pw[j];
    // the layer's table row (tools/payload-table.patch): offset | fm << 28
    u32 p[20];
    for (u32 f = 0; f < 20; f += 1) {
      p[f] = gpu_mail->pt[i][f] & 0x0fffffffu;
    }
    WarpOp at = {0};
    at.w = base; at.x = cur; at.brg = o->brg; at.bro = o->bro; at.ban = p[0];
    if (full) {
      at.k = pass_kc[i]; at.v = pass_vc[i];
      at.bq = p[14]; at.bg = p[15]; at.bb = p[16];
      at.ba = p[17]; at.bsa = p[18]; at.bdt = p[19];
      at.c = c; at.fm = 1;
      llb_fulb_run(&at, pass_x[2], grid, gpu_mail->pt[i]);
    } else {
      u32 r = pass_r[i];
      pass_r[i] = r + 1;
      at.k  = pass_b[i] + (u64)(r % 4) * cv * 4;
      at.v  = pass_b[i] + (u64)((r + 1) % 4) * cv * 4;
      at.wn = pass_b[i] + (u64)((r + 2) % 4) * cv * 4;
      at.qk = pass_b[i] + (u64)((r + 3) % 4) * cv * 4;
      at.r  = pass_S[i];
      at.c = p[5]; at.bq = p[6]; at.bg = p[7]; at.bb = p[8]; at.ba = p[9];
      at.bsa = p[10]; at.bdt = p[11]; at.bcv = p[12]; at.bsn = p[13];
      llb_linb_run(&at, pass_x[2], grid, gpu_mail->pt[i]);
    }
    WarpOp ff = {0};
    ff.w = base + p[1]; ff.k = base + p[2]; ff.v = base + p[3]; ff.wn = base + p[4];
    ff.x = cur; ff.r = pass_x[2]; ff.n = sh.d; ff.rb = o->brg; ff.d = o->rb; ff.fm = 1;
    u64 nxt = pass_x[cur == pass_x[0] ? 1 : 0];
    if (llb_moe(i)) {  // tools/payload-moeany.patch
      ff.qk = base;
      llb_moe_run(&ff, nxt, grid, gpu_mail->pt[i], i);
    } else {
      llb_fbn_run(&ff, nxt, grid, gpu_mail->pt[i]);
    }
    // the per-layer h's only with LLB_DUMP_POS set (K3's logit-only runs skip them)
    if (llb_dump && llb_dump_pos >= 0) {
      llb_dptr hp[2] = { pass_x[2], nxt };
      u32 hn[2] = { sh.d, sh.d };
      llb_dump_put("h", pos, -1, i == 0 ? "wb" : "ab", hp, hn, 2);
      if ((int)pos == llb_dump_pos) {
        // fbn's gpu_blk layout: x1, h2 (d each), g, u, silu (f each)
        llb_dptr fp[6] = { gpu_blk, gpu_blk + sh.d * 4, gpu_blk + 2 * sh.d * 4,
          gpu_blk + (2 * sh.d + sh.f) * 4, gpu_blk + (2 * sh.d + 2 * sh.f) * 4, nxt };
        u32 fn[6] = { sh.d, sh.d, sh.f, sh.f, sh.f, sh.d };
        llb_dump_put("f", pos, (int)i, "wb", fp, fn, 6);
      }
    }
    cur = nxt;
  }
  // the head bang's chain (kind 14): rms_final -> gpu_headh, the head GEMV
  // (o->bg its format) into gpu_logit, llb_amax's four words into y
  u64 wn = o->k, wo = o->v, op2 = gpu_headh;
  u32 n4 = sh.d, rq = o->bq, cg = o->bq / 17 * 4, dh = llb_cdepth(sh.d);
  bool q8 = o->bg == LLB_FM_Q8_0 && llb_tuned(LLB_FM_Q8_0, sh.d);
  if (!LLB_LAUNCH(gpu_rnorm, 1, 1, 1024, &cur, &wn, &op2, &n4)
    || (q8 && !LLB_LAUNCH(gpu_warpq, grid, 1, 128, &wo, &rq, &cg, &op2, &lg, &nh, &dh))) {
    err_fail("device launch failed");
  }
  llb_hidden_put(pos, n4, op2);
  if (!q8) {
    llb_kgemv(o->bg, wo, n4, op2, lg, nh, grid);
  }
  if (!LLB_LAUNCH(gpu_amaxp, AMAX_G, 1, AMAX_T, &lg, &nh, &yp)
    || !LLB_LAUNCH(gpu_amax, 1, 1, AMAX_G, &lg, &nh, &yp)) {
    err_fail("device launch failed");
  }
pass_fold_sample:
  if (smp_gpu_temp_ok()) {
    // Runs INSIDE CUDA Graph replay: zero 1MB D2H copy, zero graph bail!
    if (!gpu_smp_loaded) {
      llb_graph_bail();
      smp_gpu_init();
    }
    float inv_t = 1.0f / smp_par.temp;
    double rnd = smp_draw_seed(smp_par.seed, (uint64_t)pos + 1, 0);
    if (!LLB_LAUNCH(gpu_smp_part, 256, 1, 256, &lg, &yp, &gpu_smp_buf, &nh, &inv_t)
      || !LLB_LAUNCH(gpu_smp_pick, 1, 1, 256, &lg, &gpu_smp_buf, &yp, &nh, &inv_t, &rnd)) {
      err_fail("device launch failed");
    }
    llb_graph_end();
  } else {
    // End CUDA Graph BEFORE host smp_pick so non-greedy/grammar steps STILL replay the graph!
    llb_graph_end();
    if (smp_on()) {
      smp_pick(yp, lg, nh, pos, -1);
    }
  }
  if (llb_dump) {
    llb_dptr lgp = lg;
    llb_dump_put("l", pos, -1, "wb", &lgp, &nh, 1);
  }
}

// reports/cuda-catchup: the decode run. gen's bang asks for up to n steps (pos, pos + 1, ...);
// the host serves them back to back -- every step the folded step above -- so the Bend loop
// (~0.8 ms/token) runs once a run instead of once a token. Supports greedy, GPU-native
// temperature sampling (with 1-step-ahead pipelining AND LLB_SPEC_AUTO), AND host sampling/
// grammar (with CUDA Graph replay + LLB_GEN_EOG + SIGUSR1 cancel).
// LLB_GEN=0 turns it off (one step a bang, as before).
static bool gen_ok(volatile WarpOp* o) {
  static int env = -1;
  if (env < 0) {
    const char* e = getenv("LLB_GEN");
    env = e == NULL || atoi(e) != 0;
  }
  if (env && spec_k < 0 && !spec_mtp && llb_bx_max() < 2 && !llb_dump
    && !llb_hidden_path && !llb_img_dump && (!llb_img_req || llb_img_spec[0] == 0) && llb_img_state == 1
    && o->n == 0) {
    return true;
  }
  return env && spec_k < 0 && !spec_mtp && llb_bx_max() < 2 && !llb_dump
    && !llb_hidden_path && !llb_img_dump && !llb_img_req && llb_img_state == 1 && !llb_pfx_on()
    && o->n == 0;
}

static void gen_line(FILE* f, const char* t, u64 n) {
  if (fwrite(t, 1, n, f) != n) {
    err_fail("a short write on a standard stream");
  }
}

static void gen_run(volatile WarpOp* o, u64 yp, u32 grid, LlbShape sh, u32 dT, u32 pos, u32 n) {
  static float* tp;  // pinned: two steps' four words
  static CUevent ev[2];
  // the run's four words on the device, not in y: y is the corpus's (unified memory), which the
  // host's Bend evaluation reads, so each touch there would move its page back (a ~40 us fault)
  static llb_dptr gy;
  if (tp == NULL) {
    gy = llb_alloc_zero(64);
    if (!gy || cuMemHostAlloc((void**)&tp, 8 * sizeof(float), 0) != CUDA_SUCCESS
      || cuEventCreate(&ev[0], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS
      || cuEventCreate(&ev[1], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
      err_fail("decode run: cannot set up");
    }
  }
  WarpOp op = *(WarpOp*)o;
  u32 cnt = n;
  if (pos + n > pass_cap) {
    cnt = pass_cap - pos;
  }
  struct timespec t0;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  if ((sa_can_run(sh, o->d, o->bb, o->bg) || (draft_enabled() && sa_shape_ok(sh, o->d, o->bb, o->bg)))
      && (!smp_on() || smp_gpu_temp_ok())) {
    bool smp_gpu = smp_gpu_temp_ok();
    if (smp_gpu) smp_gpu_init();
    bool turbo_ok = llb_turbo_can_run(sh, op.d, op.bg);
    bool use_draft = draft_init(op.gm, pass_cap);
    u32 rbe = LLB_FM_RB(op.bb, sh.d);
    u32 cur_tok = (u32)((op.w - op.r) / rbe);
    u32 q = 0;
    bool pipe_on = false;   // true when step q is ALREADY queued on GPU in slot (q & 1)
    bool dev_g = false;     // true when gpu_dev_step is live for zero-update Turbo graph replay

    // Queue one T=1 step at position (pos + idx) into slot (idx & 1).
    // When dev == true and dev_g is ready, runs zero-update Turbo CUDA Graph!
    #define SA_QUEUE_T1(idx, is_dev, tok_id) do { \
      u32 _idx = (idx); bool _dev = (is_dev); \
      if (_idx > 0) step_us(pos + _idx); \
      if (_dev && !dev_g && turbo_ok && cnt - _idx >= 2) { \
        u32 _r0 = 0; \
        if (turbo_dev_graph_ready(sh, op.d, pos + _idx, cnt - _idx, &_r0)) { \
          turbo_load_kernels(); \
          if (cuMemsetD32Async(gpu_dev_step, pos + _idx, 1, NULL) != CUDA_SUCCESS \
            || cuMemsetD32Async(gpu_dev_step + 4u, _r0, 1, NULL) != CUDA_SUCCESS) \
            err_fail("turbo: dev_step set failed"); \
          dev_g = true; \
        } \
      } \
      if (_dev && dev_g) { \
        turbo_dev_graph_launch(&op, gy, grid, sh, dT, pos + _idx, smp_gpu); \
        for (u32 _li = 0; _li < op.d; _li += 1) { \
          pass_pos[_li] = pos + _idx; \
          if (!llb_full(_li)) pass_r[_li] += 1u; \
        } \
      } else { \
        if (!_dev) op.w = op.r + (u64)(tok_id) * rbe; \
        llb_gforce = 1; \
        pass_fold(&op, gy, grid, sh, dT, pos + _idx, _dev); \
        llb_gforce = 0; \
      } \
      if (cuMemcpyDtoHAsync(tp + 4 * (_idx & 1), gy, 16, NULL) != CUDA_SUCCESS \
        || cuEventRecord(ev[_idx & 1], NULL) != CUDA_SUCCESS) \
        err_fail("decode run: cannot queue the pick's copy"); \
      sa_t1_steps += 1; \
    } while (0)

    while (q < cnt) {
      float yrows[SA_MAXT * 4];
      u32 n_acc = 1;
      u32 rem = cnt - q;
      u32 max_k = (u32)sa_max_k();
      if (use_draft && dr_max_k > max_k) max_k = dr_max_k;
      if (rem <= 1) max_k = 0;
      else if (max_k > rem - 1) max_k = rem - 1;
      bool can_spec = (q > 0) && !(pfx_on == 1 && pos + q <= pfx_n)
        && !(cowrie_save_K >= pos + q && cowrie_save_K <= pos + q + max_k);

      if (!pipe_on) {
        u32 tin[SA_MAXT];
        tin[0] = cur_tok;
        u32 dk = (can_spec && sa_max_k() > 0) ? sa_draft(pos + q, cur_tok, tin, max_k, pass_cap) : 0u;
        bool used_draft = false;
        if (dk < 2u && can_spec && use_draft) {
          dk = draft_sync_and_propose(pos + q, cur_tok, tin, max_k, pass_cap);
          used_draft = (dk >= 2u);
        }
        if (dk >= 2u) {
          dev_g = false;
          n_acc = sa_verify_and_commit(&op, sh, dT, pos + q, 1u + dk, tin, yrows);
          if (used_draft) {
            draft_commit(pos + q, dk, n_acc, tin[dk]);
          }
        } else {
          SA_QUEUE_T1(q, false, cur_tok);
          if (q + 1 < cnt && !use_draft) {
            SA_QUEUE_T1(q + 1, true, 0u);
            pipe_on = true;
          }
          if (cuEventSynchronize(ev[q & 1]) != CUDA_SUCCESS) err_fail("device fault");
          memcpy(yrows, tp + 4 * (q & 1), 16);
        }
      } else {
        // Step q is ALREADY in flight on GPU! Check if an N-gram match is active before overlapping q + 1.
        bool keep_pipe = (q + 1 < cnt) && !use_draft;
        if (keep_pipe && can_spec && sa_draft_peek(pos + q, cur_tok, max_k, pass_cap) >= 2u) {
          keep_pipe = false;
        }
        if (keep_pipe) {
          SA_QUEUE_T1(q + 1, true, 0u);
        } else {
          pipe_on = false;
          dev_g = false;
        }
        if (cuEventSynchronize(ev[q & 1]) != CUDA_SUCCESS) err_fail("device fault");
        memcpy(yrows, tp + 4 * (q & 1), 16);
      }

      for (u32 r = 0; r < n_acc && q < cnt; r++, q++) {
        const float* tr = yrows + (size_t)r * 4;
        union { float f; u32 u; } v = { tr[0] }, w = { tr[2] };
        bool fin = (v.u & 0x7f800000u) != 0x7f800000u && (w.u & 0x7f800000u) != 0x7f800000u;
        u32 sid = (u32)tr[1], sj = (u32)tr[3];
        if (q + 1 == cnt || !fin) {
          if (cuCtxSynchronize() != CUDA_SUCCESS || cuMemcpyHtoD(yp, tr, 16) != CUDA_SUCCESS) {
            err_fail("device fault");
          }
          union { float f; u32 u; } cf = { (float)(q + 1) };
          if (cuMemsetD32Async(yp + 16, cf.u, 1, NULL) != CUDA_SUCCESS) {
            err_fail("decode run: cannot set the count");
          }
          return;
        }
        char b[160];
        struct timespec t1;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        long long ms = ((long long)t1.tv_sec * 1000 + t1.tv_nsec / 1000000) - ((long long)t0.tv_sec * 1000 + t0.tv_nsec / 1000000);
        t0 = t1;
        if (fflush(stdout) != 0) err_fail("a short write on a standard stream");
#ifdef LLB_HAS_GEN_EOG
        if (gen_eog(sid) || gen_cancel()) {
          gen_cancelled = 0;
          for (u32 rr = q; rr + 1 < cnt; rr++) {
            int pm = snprintf(b, sizeof b, "%u\n", sid);
            gen_line(stdout, b, (u64)pm);
          }
          if (cuCtxSynchronize() != CUDA_SUCCESS || cuMemcpyHtoD(yp, tr, 16) != CUDA_SUCCESS) {
            err_fail("device fault");
          }
          union { float f; u32 u; } pc = { (float)cnt };
          if (cuMemsetD32Async(yp + 16, pc.u, 1, NULL) != CUDA_SUCCESS) {
            err_fail("decode run: cannot set the count");
          }
          return;
        }
#endif
        int m = snprintf(b, sizeof b, "logits %u %u %u %u %u\n", pos + q, sid, v.u, sj, w.u);
        gen_line(stderr, b, (u64)m);
        m = snprintf(b, sizeof b, "step %u %lld\n", pos + q, ms);
        gen_line(stderr, b, (u64)m);
        m = snprintf(b, sizeof b, "%u\n", sid);
        gen_line(stdout, b, (u64)m);
        cur_tok = sid;
        sa_hist_note(pos + q + 1, cur_tok);
      }
    }
    #undef SA_QUEUE_T1
    return;
  }
  if (smp_on() && !smp_gpu_temp_ok()) {
    // Host-sampled / grammar decode run: full CUDA Graph replay per step + instant EOG/cancel!
    u32 rbe = LLB_FM_RB(op.bb, sh.d);
    u32 cur_tok = (u32)((op.w - op.r) / rbe);
    for (u32 q = 0; q < cnt; q += 1) {
      if (q > 0) {
        step_us(pos + q);
        smp_note(pos + q, cur_tok);
        sa_hist_note(pos + q, cur_tok);
      }
      op.w = op.r + (u64)cur_tok * rbe;
      llb_gforce = 1;
      pass_fold(&op, gy, grid, sh, dT, pos + q, false);
      llb_gforce = 0;
      float t[4];
      if (!llb_read(t, gy, 16)) err_fail("decode run: host sample read failed");
      union { float f; u32 u; } v = { t[0] }, w = { t[2] };
      bool fin = (v.u & 0x7f800000u) != 0x7f800000u && (w.u & 0x7f800000u) != 0x7f800000u;
      u32 id = (u32)t[1], j = (u32)t[3];
      if (q + 1 == cnt || !fin) {
        if (cuCtxSynchronize() != CUDA_SUCCESS || cuMemcpyHtoD(yp, t, 16) != CUDA_SUCCESS) {
          err_fail("device fault");
        }
        union { float f; u32 u; } cf = { (float)(q + 1) };
        if (cuMemsetD32Async(yp + 16, cf.u, 1, NULL) != CUDA_SUCCESS) {
          err_fail("decode run: cannot set the count");
        }
        return;
      }
      char b[160];
      struct timespec t1;
      clock_gettime(CLOCK_MONOTONIC, &t1);
      long long ms = ((long long)t1.tv_sec * 1000 + t1.tv_nsec / 1000000) - ((long long)t0.tv_sec * 1000 + t0.tv_nsec / 1000000);
      t0 = t1;
      if (fflush(stdout) != 0) err_fail("a short write on a standard stream");
#ifdef LLB_HAS_GEN_EOG
      if (gen_eog(id) || gen_cancel()) {
        gen_cancelled = 0;
        for (u32 r = q; r + 1 < cnt; r += 1) {
          int pm = snprintf(b, sizeof b, "%u\n", id);
          gen_line(stdout, b, (u64)pm);
        }
        if (cuCtxSynchronize() != CUDA_SUCCESS || cuMemcpyHtoD(yp, t, 16) != CUDA_SUCCESS) {
          err_fail("device fault");
        }
        union { float f; u32 u; } pc = { (float)cnt };
        if (cuMemsetD32Async(yp + 16, pc.u, 1, NULL) != CUDA_SUCCESS) {
          err_fail("decode run: cannot set the count");
        }
        return;
      }
#endif
      int m = snprintf(b, sizeof b, "logits %u %u %u %u %u\n", pos + q, id, v.u, j, w.u);
      gen_line(stderr, b, (u64)m);
      m = snprintf(b, sizeof b, "step %u %lld\n", pos + q, ms);
      gen_line(stderr, b, (u64)m);
      m = snprintf(b, sizeof b, "%u\n", id);
      gen_line(stdout, b, (u64)m);
      cur_tok = id;
    }
    return;
  }
  bool smp_gpu = smp_gpu_temp_ok();
  if (smp_gpu) smp_gpu_init();
  bool dev_g_active = false;
  bool turbo_ok = llb_turbo_can_run(sh, op.d, op.bg);
  for (u32 s = 0; s <= cnt; s += 1) {
    if (s < cnt) {
      if (s > 0) {
        step_us(pos + s);
      }
      if (!dev_g_active && s >= 1 && turbo_ok && cnt - s >= 2) {
        u32 r0 = 0;
        if (turbo_dev_graph_ready(sh, op.d, pos + s, cnt - s, &r0)) {
          turbo_load_kernels();
          if (cuMemsetD32Async(gpu_dev_step, pos + s, 1, NULL) != CUDA_SUCCESS
            || cuMemsetD32Async(gpu_dev_step + 4u, r0, 1, NULL) != CUDA_SUCCESS) {
            err_fail("turbo: dev_step set failed");
          }
          dev_g_active = true;
        }
      }
      if (dev_g_active) {
        turbo_dev_graph_launch(&op, gy, grid, sh, dT, pos + s, smp_gpu);
        for (u32 i = 0; i < op.d; i += 1) {
          pass_pos[i] = pos + s;
          if (!llb_full(i)) pass_r[i] += 1u;
        }
      } else {
        llb_gforce = 1;
        pass_fold(&op, gy, grid, sh, dT, pos + s, s > 0);
        llb_gforce = 0;
      }
      if (cuMemcpyDtoHAsync(tp + 4 * (s & 1), gy, 16, NULL) != CUDA_SUCCESS
        || cuEventRecord(ev[s & 1], NULL) != CUDA_SUCCESS) {
        err_fail("decode run: cannot queue the pick's copy");
      }
    }
    if (s == 0) {
      continue;
    }
    // step s - 1 is done once its copy is: print it (all but the last step of the run)
    u32 q = s - 1;
    if (cuEventSynchronize(ev[q & 1]) != CUDA_SUCCESS) {
      err_fail("device fault");
    }
    const float* t = tp + 4 * (q & 1);
    union { float f; u32 u; } v = { t[0] }, w = { t[2] };
    bool fin = (v.u & 0x7f800000u) != 0x7f800000u && (w.u & 0x7f800000u) != 0x7f800000u;
    if (q + 1 == cnt || !fin) {
      // the last step (or a nonfinite one, which gen's check then reports): its words into y
      // (a nonfinite step q < cnt - 1 has step q + 1 queued behind it: y gets q's words)
      if (q + 1 != cnt) {
        if (cuCtxSynchronize() != CUDA_SUCCESS || cuMemcpyHtoD(yp, t, 16) != CUDA_SUCCESS) {
          err_fail("device fault");
        }
      } else if (cuMemcpyDtoDAsync(yp, gy, 16, NULL) != CUDA_SUCCESS) {
        err_fail("device fault");
      }
      union { float f; u32 u; } cf = { (float)(q + 1) };
      if (cuMemsetD32Async(yp + 16, cf.u, 1, NULL) != CUDA_SUCCESS) {
        err_fail("decode run: cannot set the count");
      }
      return;
    }
    char b[160];
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    long long ms = ((long long)t1.tv_sec * 1000 + t1.tv_nsec / 1000000) - ((long long)t0.tv_sec * 1000 + t0.tv_nsec / 1000000);
    t0 = t1;
    u32 id = (u32)t[1], j = (u32)t[3];
    if (fflush(stdout) != 0) {
      err_fail("a short write on a standard stream");
    }
    int m = snprintf(b, sizeof b, "logits %u %u %u %u %u\n", pos + q, id, v.u, j, w.u);
    gen_line(stderr, b, (u64)m);
    m = snprintf(b, sizeof b, "step %u %lld\n", pos + q, ms);
    gen_line(stderr, b, (u64)m);
    m = snprintf(b, sizeof b, "%u\n", id);
    gen_line(stdout, b, (u64)m);
  }
}
#endif

#if defined(LLB_LAUNCH) && defined(LLB_WARP_FID)
// The parked warp GEMVs (warp_park), args (f, +wb, +x, y, +base, +n, +d, +rb)
// as flat.bend's gemv: each runs as one llb_warp launch (LLB_WARP_GRID
// blocks of 128, default 164), then llb_deliver hands y to its continuation.
// The operands come from the mailbox (llb_mail): the host reads no corpus
// word, and the next batch queues behind these launches without a sync.
static bool warp_serve(Corpus H) {
  u32 m = gpu_mail->m;
  if (m == 0) {
    return false;
  }
  if (gpu_mail->bad != 0) {
    err_fail(gpu_mail->bad == 7 ? "warp pass: the model shape is outside the CUDA kernels' envelope (head_dim 256, "
        "ssm_state_size 128, n_heads a multiple of n_kv_heads, ssm_time_step_rank a multiple of ssm_group_count "
        "and <= 256, d_model <= 32768, every width a multiple of 256)"
      : gpu_mail->bad == 6 ? "warp pass: bad config words or a position past the KV capacity (prompt + steps)"
      : gpu_mail->bad == 8 ? "warp pass: a MoE layer's table is outside the CUDA expert kernels (expert_used_count "
        "<= expert_count, expert and shared widths multiples of 256, router and shared-expert gate F32, experts Q8_0 / "
        "Q4_K / Q5_K / Q6_K; rebuild the sidecar with this gguf2pack)"
      : gpu_mail->bad == 2 ? "warp attention: unsupported operands"
      : gpu_mail->bad == 3 ? "warp rms: unsupported operands"
      : gpu_mail->bad == 4 ? "warp GEMV: row format refused (untagged"
        " 17 | rb reads as F32 or Q8_0, or a bad tag)"
      : "warp GEMV: unsupported operands");
  }
  const char* gs   = getenv("LLB_WARP_GRID");
  u32         grid = gs != NULL && atoi(gs) > 0 ? (u32)atoi(gs) : 768;
  const char* qg   = getenv("LLB_Q4GLUE");
  llb_q4glue = qg != NULL ? (u32)atoi(qg) : 3;
  const char* qd   = getenv("LLB_Q4_DP4A");
  int qdi = qd == NULL ? (llb_exact_mode() ? 0 : 10) : atoi(qd);
  llb_q4dp = qdi == 1 ? 3 : qdi == 2 ? 1 : qdi == 3 ? 2
    : qdi == 4 ? 15 : qdi == 5 ? 11 : qdi == 6 ? 7 : qdi == 7 ? 31 : qdi == 8 ? 63 : qdi == 9 ? 127 : qdi == 10 ? 255 : 0;
  const char* dp = getenv("LLB_DUMP");
  llb_dump = dp != NULL && *dp ? dp : NULL;
  const char* dpp = getenv("LLB_DUMP_POS");
  llb_dump_pos = dpp != NULL ? atoi(dpp) : -1;
  const char* sps = getenv("LLB_SPEC");
  spec_k = sps != NULL && *sps ? atoi(sps) : -1;
  spec_mtp = getenv("LLB_MTP");
  spec_mtp = spec_mtp != NULL && *spec_mtp ? spec_mtp : NULL;
  spec_adapt = getenv("LLB_SPEC_ADAPT") != NULL && atoi(getenv("LLB_SPEC_ADAPT")) == 1;
  for (u32 j = 0; j < m; j += 1) {
    volatile WarpOp* o = &gpu_mail->op[j];
    u64 w = o->w, xp = o->x, yp = o->y;
    // Q8_0 / F16 / Q4_K / Q6_K (llb_warp_q8 / llb_warp_f16 / llb_warp_q4k /
    // llb_warp_q6k): rq is the row's bytes; cg = c / 4 = rb / 17 * 4 (Q8_0),
    // rb / 8 (F16), rb / 144 * 64 (Q4_K), rb / 210 * 64 (Q6_K)
    u32 n = o->n, d = o->d, fm = o->fm, rq = fm ? o->rb : o->rb / 16;
    u32 cg = fm == 1 ? o->rb / 17 * 4 : fm == 3 ? o->rb / 144 * 64
      : fm == 4 ? o->rb / 210 * 64 : fm == 5 ? o->rb / 110 * 64
      : fm == 6 ? o->rb / 18 * 16 : fm == 7 ? o->rb / 34 * 32
      : fm == 8 ? o->rb / 136 * 64
      : o->rb / (fm ? 8 : 16);
    llb_dptr op = gpu_att + (llb_dptr)j * 2048 * 4;
    // attention (f, +wt, +q, +kc, +vc, +c, y, +wo, +r): its o GEMV reads
    // llb_attn's output, a slot of gpu_att (2048 x 2048 rows of wo, d = 9);
    // then llb_add adds the residual r into y
    if (o->kind == 1) {
      u64 kp = o->k, vp = o->v;
      u32 c  = o->c;
      if (!LLB_LAUNCH(gpu_attn, 16, 1, 128, &xp, &kp, &vp, &op, &c)) {
        err_fail("device launch failed");
      }
      xp = op;
    }
    // rms (f, +wb, +x, y, +base, +n, +d, +rb, +an): the GEMV reads
    // llb_rms(x, the 2048 f32 at byte an of wb), a slot of gpu_att
    if (o->kind == 2 || o->kind == 4) {
      u64 wn = o->wn;
      if (!LLB_LAUNCH(gpu_rms, 1, 1, 1024, &xp, &wn, &op)) {
        err_fail("device launch failed");
      }
      xp = op;
    }
    // FFN (kind 5): llb_rms(x) -> the gate and up GEMVs -> llb_silu, three
    // 6144 slots of gpu_act; the down GEMV below reads the silu slot
    if (o->kind == 5) {
      u64 wn = o->wn, wg = o->k, wu = o->v;
      u32 rg = o->c, gm = o->gm, nf = 6144, df = 9;
      // gate/up carry their own format (gm), which may differ from the down
      // rows' (fm) in a Q4_K_M mixture
      u32 gq = gm ? rg : rg / 16, gc = gm == 1 ? rg / 17 * 4
        : gm == 3 ? rg / 144 * 64 : gm == 4 ? rg / 210 * 64
        : gm == 5 ? rg / 110 * 64 : gm == 6 ? rg / 18 * 16
        : gm == 7 ? rg / 34 * 32 : gm == 8 ? rg / 136 * 64 : rg / (gm ? 8 : 16);
      llb_dptr ga = gpu_act + (llb_dptr)j * 3 * 6144 * 4;
      llb_dptr ua = ga + 6144 * 4, sa = ua + 6144 * 4;
      if (!LLB_LAUNCH(gpu_rms, 1, 1, 1024, &xp, &wn, &op)
        || !LLB_LAUNCH(gm == 8 ? gpu_warp4 : gm == 7 ? gpu_warpq2 : gm == 6 ? gpu_warp2 : gm == 5 ? gpu_warp3 : gm == 4 ? gpu_warp6 : gm == 3 ? gpu_warpk : gm == 2 ? gpu_warph : gm ? gpu_warpq : gpu_warp, grid, 1, 128, &wg, &gq, &gc, &op, &ga, &nf, &df)
        || !LLB_LAUNCH(gm == 8 ? gpu_warp4 : gm == 7 ? gpu_warpq2 : gm == 6 ? gpu_warp2 : gm == 5 ? gpu_warp3 : gm == 4 ? gpu_warp6 : gm == 3 ? gpu_warpk : gm == 2 ? gpu_warph : gm ? gpu_warpq : gpu_warp, grid, 1, 128, &wu, &gq, &gc, &op, &ua, &nf, &df)
        || !LLB_LAUNCH(gpu_silu, 24, 1, 256, &ga, &ua, &sa, &nf)) {
        err_fail("device launch failed");
      }
      xp = sa;
    }
    // the Qwen3.5 hybrid bangs (tools/payload-hybrid.patch): one kernel a task
    // into y; no generic GEMV follows
    if (o->kind >= 6) {
      if (o->kind == 6) {
        union { u32 u; float f; } sc = { o->c };
        u32 hs = o->n;
        if (!LLB_LAUNCH(gpu_l2n, hs, 1, 64, &xp, &yp, &sc.f, &hs)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 7) {
        u64 wp = o->w, xp2 = o->x, h0p = o->k, h1p = o->v, h2p = o->wn;
        u32 nch = o->n;
        if (!LLB_LAUNCH(gpu_conv, (nch + 255) / 256, 1, 256, &wp, &xp2, &h0p, &h1p, &h2p, &yp, &nch)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 8) {
        u64 op8 = o->x, wp8 = o->w, zp = o->k;
        u32 hs = o->n;
        if (!LLB_LAUNCH(gpu_grn, hs, 1, 64, &op8, &wp8, &zp, &yp, &hs)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 9) {
        u64 Sp = o->w, qp = o->x, kkp = o->k, vp = o->v, decp = o->wn, betp = o->r;
        u32 hs = o->n;
        if (!LLB_LAUNCH(gpu_gdl, hs, 32, 128, &Sp, &qp, &kkp, &vp, &decp, &betp, &yp, &hs)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 10) {
        // the standalone rms_norm bang (tools/payload-rmsnorm.patch)
        u64 xp10 = o->x, wp10 = o->w;
        u32 n10 = o->n;
        if (!LLB_LAUNCH(gpu_rnorm, 1, 1, 1024, &xp10, &wp10, &yp, &n10)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 11 || o->kind == 12) {
        // the elementwise vadd / vmul bangs (tools/payload-vadd.patch)
        u64 xp11 = o->x, zp11 = o->k;
        u32 n11 = o->n;
        u32 g11 = (n11 + 1023) / 1024;
        if (!LLB_LAUNCH(o->kind == 11 ? gpu_vadd : gpu_vmul, g11, 1, 1024, &xp11, &zp11, &yp, &n11)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 21) {
        // the KV-cache slot write (tools/payload-slot.patch)
        u64 xp21 = o->x;
        if (!LLB_LAUNCH(gpu_slot, 1, 1, 1024, &xp21, &yp)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 20) {
        // the qk-norm + neox rope bangs (tools/payload-qkr.patch)
        u64 xp20 = o->x, wp20 = o->w;
        u32 n20 = o->n, qk20 = o->c, pos20 = (u32)o->r;
        u32 rows20 = qk20 != 0 ? n20 / 512 : n20 / 256;
        if (!LLB_LAUNCH(gpu_qkr, rows20, 1, 256, &xp20, &wp20, &yp, &n20, &qk20, &pos20)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 14) {
        // the head bang (tools/payload-head.patch): rms_final -> h (gpu_headh),
        // the head GEMV into gpu_logit, then llb_amax into y
        if (smp_on()) {
          err_fail("LLB_SAMPLE: needs the folded pass (the unfolded head op has no position)");
        }
        u64 wn = o->k, op2 = gpu_headh;
        u32 n4 = 4096;
        u32 rq = o->rb, cg = o->rb / 17 * 4, dh = o->d;
        if (!LLB_LAUNCH(gpu_rnorm, 1, 1, 1024, &xp, &wn, &op2, &n4)
          || !LLB_LAUNCH(gpu_warpq, grid, 1, 128, &w, &rq, &cg, &op2, &gpu_logit, &n, &dh)
          || !LLB_LAUNCH(gpu_amaxp, AMAX_G, 1, AMAX_T, &gpu_logit, &n, &yp)
          || !LLB_LAUNCH(gpu_amax, 1, 1, AMAX_G, &gpu_logit, &n, &yp)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 15) {
        // the Qwen3.5 attention block bang (tools/payload-attn4.patch): one
        // block a query head, 256 threads (a dim each)
        u64 qp15 = o->x, kp15 = o->k, vp15 = o->v;
        u32 c15 = o->c;
        u64 s15 = gpu_atts, p15 = gpu_atts + ((u64)16 << 17) * 4;
        u32 gqa4 = 4;
        if (!llb_attn4_run(16, qp15, kp15, vp15, yp, s15, p15, c15, gqa4)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 16) {
        // the SwiGLU silu-mul bang (tools/payload-silumul.patch): y :=
        // silu(g) * u, the existing llb_silu (256 threads, one an element)
        u64 gp16 = o->x, up16 = o->k;
        u32 n16 = o->n;
        u32 g16 = (n16 + 255) / 256;
        if (!LLB_LAUNCH(gpu_silu, g16, 1, 256, &gp16, &up16, &yp, &n16)) {
          err_fail("device launch failed");
        }
      } else if (o->kind == 17) {
        llb_fbn_run(o, yp, grid, NULL);
      } else if (o->kind == 18) {
        llb_linb_run(o, yp, grid, NULL);
      } else if (o->kind == 22) {
        // the full-attention block bang (tools/payload-fulb.patch): the
        // kernels, grids and arguments of the rmsnorm, q GEMV, qkr(q), k
        // GEMV, qkr(k), v GEMV, slot, slot and aob bangs, in that order, on
        // gpu_blk scratch instead of the interpreter's arrays
        if (m != 1) {
          err_fail("warp fulb: gpu_blk scratch needs a one-task batch");
        }
        llb_fulb_run(o, yp, grid, NULL);
      } else if (o->kind == 23) {
        if (m != 1) {
          err_fail("warp pass: gpu_blk scratch needs a one-task batch");
        }
        llb_pass_run(o, yp, grid);
      } else if (o->kind == 19) {
        // the full-attention output tail bang (tools/payload-aob.patch):
        // attn4(q, kc, vc) -> outputgate(attn, gate) -> the o GEMV into y
        u64 qp19 = o->x, gp19 = o->k, kcp19 = o->v, vcp19 = o->wn;
        u64 wao19 = o->w;
        u32 c19 = o->c, rg19 = o->rb, cg19 = rg19 / 17 * 4;
        u64 s19 = gpu_atts, p19 = gpu_atts + ((u64)16 << 17) * 4;
        u32 gqa19 = 4;
        llb_dptr attn19 = gpu_blk, gated19 = attn19 + 4096 * 4;
        u32 n4_19 = 4096, d10_19 = 10, gog19 = (4096 + 1023) / 1024;
        if (!llb_attn4_run(16, qp19, kcp19, vcp19, attn19, s19, p19, c19, gqa19)
          || !LLB_LAUNCH(gpu_og, gog19, 1, 1024, &attn19, &gp19, &gated19, &n4_19)
          || !LLB_LAUNCH(gpu_warpq, grid, 1, 128, &wao19, &rg19, &cg19, &gated19, &yp, &n4_19, &d10_19)) {
          err_fail("device launch failed");
        }
      } else {
        // the output gate bang (tools/payload-og.patch)
        u64 xp13 = o->x, gp13 = o->k;
        u32 n13 = o->n;
        u32 g13 = (n13 + 1023) / 1024;
        if (!LLB_LAUNCH(gpu_og, g13, 1, 1024, &xp13, &gp13, &yp, &n13)) {
          err_fail("device launch failed");
        }
      }
      continue;
    }
    if (!LLB_LAUNCH(fm == 9 ? gpu_warp5 : fm == 8 ? gpu_warp4 : fm == 7 ? gpu_warpq2 : fm == 6 ? gpu_warp2 : fm == 5 ? gpu_warp3 : fm == 4 ? gpu_warp6 : fm == 3 ? gpu_warpk : fm == 2 ? gpu_warph : fm ? gpu_warpq : gpu_warp, grid, 1, 128, &w, &rq, &cg, &xp, &yp, &n, &d)) {
      err_fail("device launch failed");
    }
    // the residual add: attention's (kind 1), the GEMV-add bang's (3), FFN's (5)
    if (o->kind == 1 || o->kind == 3 || o->kind == 5) {
      u64 rp = o->r;
      if (!LLB_LAUNCH(gpu_add, 8, 1, 256, &rp, &yp)) {
        err_fail("device launch failed");
      }
    }
    // rope (kind 4): K.rope over the GEMV's n outputs in place, at o->c
    if (o->kind == 4) {
      float pf = (float)o->c;
      if (!LLB_LAUNCH(gpu_rope, (n / 2 + 127) / 128, 1, 128, &yp, &n, &pf)) {
        err_fail("device launch failed");
      }
    }
  }
  llb_dptr hd = llb_dev(H);
  if (!LLB_LAUNCH(gpu_dlv, 1, 1, 1, &hd, &m)) {
    err_fail("device launch failed");
  }
  gpu_mail->m = 0;
  return true;
}
#else
#define warp_serve(H) false
#endif
