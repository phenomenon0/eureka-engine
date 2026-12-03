// llb_pf.h (PF27 stage 2): the fast prefill tier, LLB_PREFILL=fast (default off: every step
// takes the exact path untouched). Inlined into llb_host.c after pass_layer.
//
// The engine's prompt loop sets the defer bit (pass_mail: o->bsn) on every prompt token but
// the last. With the tier on, a deferred folded step only embeds its token into the chunk's
// row pf_x[0][q] and returns (y stays the caller's zeros; the prompt loop reads only the last
// token's). A full chunk (LLB_PF_T tokens, default 512), or the next non-deferred step, runs
// the queued tokens layer-major: T-row GEMMs on int8 tensor cores (tools/pf27/pfmm.cuh) and the
// row-batched small kernels (llb_pf.cuh), on the same host-held layer state the exact path
// reads -- conv ring and index, S, kc / vc slots, pass_pos -- left as T exact steps would leave
// it. The non-deferred step (the prompt's last token) then runs the exact path as before.
// Not byte-exact: x is quantized per 32-block to int8 (q8_1) for the GEMMs.

static u32 pf_mode = 2;  // 2 = LLB_PREFILL unread, 1 = fast, 0 = off
// G15: nonzero = this request takes the exact path even with LLB_PREFILL=fast (tools/sys1dual/sys1.c
// sets it for requests that read hidden rows at every position, i.e. decide)
int llb_pf_hold;
// IMG-FAST: nonzero = the request dual.c just parsed carries images (tower rows spliced at <|image_pad|>); sys1.c holds
// it to the exact path, so an image request runs on an engine started with LLB_PREFILL=fast instead of being refused
int llb_pf_hold_req;
static u32 pf_T, pf_n, pf_pos0;
// W1-PREFILL: LLB_PF_MS (--prefill-ms) caps a chunk by time: after each full chunk the flush
// threshold pf_lim becomes the rows that fit pf_ms at the chunk just measured (multiple of 16,
// 16 .. LLB_PF_T). Each timed chunk costs two syncs. Unset: pf_lim = LLB_PF_T, no syncs.
static u32 pf_lim;
static double pf_ms;
// chunk rows: x ping-pong, x1, the norm h, the GEMM outputs and the small kernels' rows
static llb_dptr pf_x[2], pf_x1, pf_h, pf_qx, pf_xd, pf_qkv, pf_z, pf_bp, pf_ap, pf_beta, pf_dec;
static llb_dptr pf_cnv, pf_qt, pf_kt, pf_go, pf_nm, pf_g, pf_u, pf_kb, pf_vb, pf_kn;
// the chunk's token ids and embedding rows, the output norm (o->k): LLB_SPEC's handoff reads them
static u32* pf_tk;
static u64* pf_er;
static u64 pf_wn;
static void spec_pf(u32 T, llb_dptr x, LlbShape sh);  // llb_host.c: LLB_SPEC after a fast chunk
static void sa_hist_note(u32 pos, u32 tok);  // llb_host.c: LLB_SPEC_AUTO prompt n-gram history

static llb_dptr pf_alloc(size_t bytes) {
  llb_dptr p = llb_alloc_zero(bytes);
  if (!p) {
    err_fail("fast prefill: cannot allocate the chunk rows");
  }
  return p;
}

// S6-GUARD: true when pf_mm runs every GEMM of the k layers: Q4_K / Q5_K / Q6_K, or Q8_0 with an
// input width c % 128 == 0, and every input width c % 256 == 0 (pf_q8). Slots as pf_chunk reads them:
// 2 3 4 the FFN (c = d d f); GDN 5 6 7 8 (c = d) and 13 (c = lv); full 14 15 16 (c = d) and 19 (c = qa).
// Otherwise one stderr line names the first offender and the tier stays off (every step exact): the
// 9B clef-flash Q4_K_S has F32 ssm_beta / ssm_alpha (slots 7, 8), which used to err_fail mid-request.
// SI-FASTDECIDE: LLB_PF_SSMQ8=1 (default off) admits F32 ssm_beta / ssm_alpha (GDN slots 7, 8): the
// fast tier reads a Q8_0 shadow of them (pf_ssmq8, ggml's q8_0 rounding in the pack's row-split layout, made once on the
// host from the device F32 rows); the exact path keeps reading the F32 rows. Tolerance-gated, not byte-exact.
#include <math.h>
static u32 pf_sq8 = 2;  // 2 unread, 1 on, 0 off
static llb_dptr pf_sw[LLB_MAXL][2];
static bool pf_sq8_on(void) {
  if (pf_sq8 == 2) {
    const char* e = getenv("LLB_PF_SSMQ8");
    pf_sq8 = e != NULL ? (atoi(e) == 1) : (!llb_exact_mode());
  }
  return pf_sq8 == 1;
}
static unsigned short pf_f2h(float f) {  // f32 -> f16 bits, round to nearest even (finite inputs)
  union { float f; u32 u; } v = { f };
  u32 x = v.u, sg = (x >> 16) & 0x8000u, e = (x >> 23) & 0xffu, m = x & 0x7fffffu;
  int ex = (int)e - 127 + 15;
  if (e == 0xffu || ex >= 31) {
    return (unsigned short)(sg | 0x7c00u);
  }
  if (ex <= 0) {
    if (ex < -10) {
      return (unsigned short)sg;
    }
    m |= 0x800000u;
    u32 sh = (u32)(14 - ex), h = m >> sh, r = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    h += r > half || (r == half && (h & 1));
    return (unsigned short)(sg | h);
  }
  u32 h = ((u32)ex << 10) | (m >> 13), r = m & 0x1fffu;
  h += r > 0x1000u || (r == 0x1000u && (h & 1));
  return (unsigned short)(sg | h);
}
// n rows of c F32 at w -> a fresh Q8_0 copy (rows padded to 128 with zero blocks for the tile loads)
static llb_dptr pf_ssmq8(u64 w, u32 n, u32 c) {
  u32 rb = c / 32 * 34, np = (n + 127) / 128 * 128;
  float* x = malloc((size_t)n * c * 4);
  unsigned char* q = calloc((size_t)np * rb, 1);
  llb_dptr d = llb_alloc_zero((size_t)np * rb);
  if (!x || !q || !d || !llb_read(x, w, (size_t)n * c * 4)) {
    err_fail("fast prefill: cannot build the ssm Q8_0 shadow");
  }
  for (u32 r = 0; r < n; r += 1) {
    for (u32 b = 0; b < c / 32; b += 1) {
      const float* v = x + (size_t)r * c + b * 32;
      unsigned char* o = q + (size_t)r * rb + b * 32;  // the pack's row-split Q8_0 (llb_gguf.c): c qs, then c / 32 f16 d
      unsigned char* od = q + (size_t)r * rb + c + b * 2;
      float a = 0;
      for (u32 j = 0; j < 32; j += 1) {
        a = fabsf(v[j]) > a ? fabsf(v[j]) : a;
      }
      float dd = a / 127, id = dd != 0 ? 1.0f / dd : 0;
      unsigned short hb = pf_f2h(dd);
      memcpy(od, &hb, 2);
      for (u32 j = 0; j < 32; j += 1) {
        o[j] = (unsigned char)(signed char)roundf(v[j] * id);
      }
    }
  }
  if (!llb_write(d, q, (size_t)np * rb)) {
    err_fail("fast prefill: cannot upload the ssm Q8_0 shadow");
  }
  free(x);
  free(q);
  return d;
}

static bool pf_formats(u32 k, LlbShape sh) {
  static const unsigned char gs[2][8] = { { 2, 3, 4, 5, 6, 7, 8, 13 }, { 2, 3, 4, 14, 15, 16, 19, 19 } };
  static const char* nm[10] = { "F32", "Q8_0", "F16", "Q4_K", "Q6_K", "Q3_K", "Q2_0", "PQ2_0", "IQ4_XS", "Q5_K" };
  u32 lv = sh.lvh * sh.sd, qa = sh.nh * sh.hd;
  // reports/cuda-catchup: routed-expert layers run pf_moe (the experts on the int8 kernels, grouped
  // by expert); their residency must be on the device or in mapped host RAM (stream copies each
  // token's experts in, so a chunk would need all of them: the tier stays off there)
  for (u32 i = 0; i < k; i += 1) {
    if (gpu_mail->pt[i][26] != 0) {
      if (moe_mode < 0) {
        llb_moe_load(sh);
      }
      if (moe_mode == 2) {
        fprintf(stderr, "fast prefill: off for this model (its experts stream from the GGUF): every step exact\n");
        return false;
      }
    }
  }
  for (u32 i = 0; i < k; i += 1) {
    bool full = llb_full(i);
    for (u32 j = 0; j < 8; j += 1) {
      u32 q = gs[full][j];
      u32 fm = gpu_mail->pt[i][q] >> 28, c = q == 4 ? sh.f : q == 13 ? lv : q == 19 ? qa : sh.d;
      bool sq = !full && (q == 7 || q == 8) && fm == LLB_FM_F32 && pf_sq8_on();  // pf_ssmq8 shadows it
      bool ok = (fm == LLB_FM_Q4_K || fm == LLB_FM_Q5_K || fm == LLB_FM_Q6_K || ((fm == LLB_FM_Q8_0 || sq) && c % 128 == 0))
        && c % 256 == 0;
      if (!ok) {
        fprintf(stderr, "fast prefill: off for this model (layer %u GEMM slot %u is %s, width %u; needs Q4_K/Q5_K/Q6_K/Q8_0): every step exact\n",
          i, q, fm < 10 ? nm[fm] : "?", c);
        return false;
      }
    }
  }
  return true;
}

static bool pf_want_fast(void) {
  const char* e = getenv("LLB_PREFILL");
  if (e != NULL && e[0] != 0) {
    return strcmp(e, "fast") == 0 || strcmp(e, "1") == 0;
  }
  return !llb_exact_mode();
}

static bool pf_fast(u32 k, LlbShape sh) {
  if (pf_mode == 2) {
    // Default fast prefill tier when !llb_exact_mode() (Tolerance Doctrine); exact oracle via LLB_EXACT=1 / LLB_PREFILL=exact.
    pf_mode = pf_want_fast() && pf_formats(k, sh);
    if (pf_mode) {
      setenv("LLB_PF_VISION_OK", "1", 0);
      const char* t = getenv("LLB_PF_T");
      pf_T = t != NULL && atoi(t) > 0 ? (u32)atoi(t) : 512;
      // a chunk writes KV slots up to pos0 + T: pass_kv's slack is 4096
      pf_T = pf_T < 4096 ? pf_T : 4096;
      const char* ms = getenv("LLB_PF_MS");
      pf_ms = ms != NULL && atof(ms) > 0 ? atof(ms) : 0;
      pf_lim = pf_T;
      size_t T = pf_T, d = sh.d, f = sh.f, lk = sh.lkh * sh.sd, lv = sh.lvh * sh.sd;
      size_t cv = 2 * lk + lv, qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd;
      // (reports/cuda-catchup: a MoE file's d_ff is the expert / shared width, which can be under
      // d_model, lv or qa; pf_qx / pf_xd and pf_g / pf_u hold any of those rows)
      f = f > d ? f : d;
      f = f > lv ? f : lv;
      f = f > qa ? f : qa;
      size_t wq = cv > 2 * qa ? cv : 2 * qa;
      pf_x[0] = pf_alloc(T * d * 4); pf_x[1] = pf_alloc(T * d * 4);
      pf_x1 = pf_alloc(T * d * 4); pf_h = pf_alloc(T * d * 4);
      pf_qx = pf_alloc(T * f); pf_xd = pf_alloc(T * f / 32 * 8);
      pf_qkv = pf_alloc(T * wq * 4); pf_cnv = pf_alloc(T * wq * 4);
      pf_z = pf_alloc(T * lv * 4);
      pf_bp = pf_alloc(T * sh.lvh * 4); pf_ap = pf_alloc(T * sh.lvh * 4);
      pf_beta = pf_alloc(T * sh.lvh * 4); pf_dec = pf_alloc(T * sh.lvh * 4);
      pf_qt = pf_alloc(T * lv * 4); pf_kt = pf_alloc(T * lv * 4);
      pf_go = pf_alloc(T * lv * 4); pf_nm = pf_alloc(T * lv * 4);
      pf_g = pf_alloc(T * f * 4); pf_u = pf_alloc(T * f * 4);
      pf_kb = pf_alloc(T * kv * 4); pf_vb = pf_alloc(T * kv * 4); pf_kn = pf_alloc(T * kv * 4);
      for (u32 i = 0; pf_sq8_on() && i < k && i < LLB_MAXL; i += 1) {
        for (u32 q = 7; !llb_full(i) && q <= 8; q += 1) {
          if (gpu_mail->pt[i][q] >> 28 == LLB_FM_F32) {
            pf_sw[i][q - 7] = pf_ssmq8(gpu_mail->pw[i] + (gpu_mail->pt[i][q] & 0x0fffffffu), sh.lvh, sh.d);
          }
        }
      }
      if (pf_sw[0][0] || pf_sw[0][1]) {
        fprintf(stderr, "fast prefill: LLB_PF_SSMQ8=1 -- ssm_beta / ssm_alpha F32 -> Q8_0 shadow for the fast tier (exact path keeps F32)\n");
      }
      pf_tk = malloc(T * 4); pf_er = malloc(T * 8);
      if (!pf_tk || !pf_er) {
        err_fail("fast prefill: cannot allocate the chunk ids");
      }
    }
  }
  return pf_mode == 1 && !llb_pf_hold;
}

// pfmm.cuh's PfT<TY, 4, 2, EP, NT>::SM: 2 ST + ROWS NJ 8 (ROWS 128); TY 3 Q4_K (TK 64), 1 Q8_0
// (TK 128), 5 Q5_K (TK 48, + the qh plane 128 x 32)
static u32 pf_tile(u32 ty) {
  return ty == 1 ? 128 : ty == 5 ? 48 : 64;
}
static u32 pf_sm(u32 ty) {
  u32 ks = ty == 1 ? 128 : 256, eb = ty == 1 ? 48 : 80, tk = pf_tile(ty), qh = ty == 5 ? 128 * 32 : 0;
  return 2 * (128 * 160 + tk * (ks + 32) + tk * eb + qh) + 128 * (ks / 32) * 8;
}

// x (T rows of c) to q8_1, then y = W x (+ x1 when x1 != 0) in W's format fm
static void pf_q8(llb_dptr x, u32 c, u32 T) {
  u32 g = T * c / 256;
  if (c % 256 != 0 || !LLB_LAUNCH(gpu_pfq8x, g, 1, 256, &x, &pf_qx, &pf_xd)) {
    err_fail("fast prefill: q8x launch failed");
  }
}
static void pf_mm(u32 fm, u64 w, u32 n, u32 c, u32 T, llb_dptr y, llb_dptr x1) {
  u32 tb = (T + 63) / 64, rb = (n + 127) / 128;
  bool ok;
  if (fm == LLB_FM_Q4_K) {
    ok = LLB_LAUNCH_SM(x1 ? gpu_pfq4mr : gpu_pfq4m, tb, rb, 256, pf_sm(3),
      &w, &w, &n, &c, &pf_qx, &pf_xd, &T, &y, &x1);
  } else if (fm == LLB_FM_Q8_0 && c % 128 == 0) {
    tb = (T + pf_tile(1) - 1) / pf_tile(1);
    ok = LLB_LAUNCH_SM(x1 ? gpu_pfq8mr : gpu_pfq8m, tb, rb, 256, pf_sm(1),
      &w, &w, &n, &c, &pf_qx, &pf_xd, &T, &y, &x1);
  } else if (fm == LLB_FM_Q5_K) {
    tb = (T + pf_tile(5) - 1) / pf_tile(5);
    ok = LLB_LAUNCH_SM(x1 ? gpu_pfq5mr : gpu_pfq5m, tb, rb, 256, pf_sm(5),
      &w, &w, &n, &c, &pf_qx, &pf_xd, &T, &y, &x1);
  } else if (fm == LLB_FM_Q6_K) {
    ok = LLB_LAUNCH_SM(x1 ? gpu_pfq6wr : gpu_pfq6w, tb, rb, 256, 90112,  // pfmm.cuh's PF6_SM
      &w, &w, &n, &c, &pf_qx, &pf_xd, &T, &y, &x1);
  } else {
    err_fail("fast prefill: a GEMM format outside Q4_K / Q5_K / Q8_0 / Q6_K");
  }
  if (!ok) {
    err_fail("fast prefill: GEMM launch failed");
  }
}

// pfmm.cuh's PfCat: up to 4 Q8_0 GEMMs on one x in one launch (b: cumulative 128-row blocks)
struct PfCat { u64 W[4]; llb_dptr y[4]; u32 n[4]; u32 b[5]; };
static void pf_catq(u32 m, const u32* fm, const u64* w, const u32* n, const llb_dptr* y, u32 c, u32 T) {
  bool q8 = c % 128 == 0;
  for (u32 i = 0; i < m; i += 1) {
    q8 = q8 && fm[i] == LLB_FM_Q8_0;
  }
  if (!q8) {
    for (u32 i = 0; i < m; i += 1) {
      pf_mm(fm[i], w[i], n[i], c, T, y[i], 0);
    }
    return;
  }
  struct PfCat k = { { 0 }, { 0 }, { 0 }, { 0 } };
  for (u32 i = 0; i < 4; i += 1) {
    u32 j = i < m ? i : m - 1;
    k.W[i] = w[j]; k.y[i] = y[j]; k.n[i] = n[j];
    k.b[i + 1] = k.b[i] + (i < m ? (n[i] + 127) / 128 : 0);
  }
  if (!LLB_LAUNCH_SM(gpu_pfq8mc, (T + pf_tile(1) - 1) / pf_tile(1), k.b[4], 256, pf_sm(1), &k, &c, &pf_qx, &pf_xd, &T)) {
    err_fail("fast prefill: GEMM launch failed");
  }
}

// reports/cuda-catchup: a routed-expert layer's FFN for the chunk's T tokens (not exact; the
// tolerance gate is reports/cuda-catchup G-PF): h = rms(x1, post); the router (F32) and the top k
// per token (llb_moe_topk's math); the T k (token, rank) slots grouped by expert (llb_mx_group);
// each expert's gate / up / silu over its slots and its down over theirs (llb_mx_gu / llb_mx_dn,
// int8 q8_1 x, each expert's rows read once a chunk); the shared expert on the pfmm GEMMs; then
// y = (rank-order weighted sum + sigmoid(shared gate) shared) + x1 (llb_mx_comb)
static llb_dptr pfm_buf;
static size_t pfm_have;
// the grouped leaves' shared memory: pfmm's PfT<TY, 4, 2, EP, 1>::SM (16-token tiles; ROWS 128)
static u32 pfx_sm(u32 fm) {
  u32 ty = fm == LLB_FM_Q4_K ? 3 : 5, tk = 16, qh = ty == 5 ? 128 * 32 : 0;
  return 2 * (128 * 160 + tk * (256 + 32) + tk * 80 + qh) + 128 * 8 * 8;
}
// a grid with z (the expert): straight to the driver (the fast tier is never graph-recorded)
#define PFX_GO(f, gx, gy, gz, sm, ...) ({ void* a_[] = { __VA_ARGS__ }; \
  llb_graph_bail(); cuLaunchKernel((f), (gx), (gy), (gz), 256, 1, 1, (sm), NULL, a_, NULL) == CUDA_SUCCESS; })
static void pf_moe(u32 i, u32 T, LlbShape sh, u64 base, const u32* fm, u64 post, llb_dptr nxt) {
  const volatile u32* tw = gpu_mail->pt[i];
  u32 dm = sh.d, ne = tw[26], nk = tw[29], ef = tw[27], sf = tw[28], fx = tw[25];
  u32 fg = fx & 15, fu = fx >> 4 & 15, fd = fx >> 8 & 15, fz = fx >> 12 & 1;
  u64 rp = base + (tw[20] & 0x0fffffffu), gp = base + (tw[21] & 0x0fffffffu);
  u64 wg = base + (tw[2] & 0x0fffffffu), wu = base + (tw[3] & 0x0fffffffu), wd = base + (tw[4] & 0x0fffffffu);
  u32 rbg = LLB_FM_RB(fg, dm), rbu = LLB_FM_RB(fu, dm), rbd = LLB_FM_RB(fd, ef);
  const MoeL* m = &moe_l[i];
  u64 esg = (u64)(fz ? 2 : 1) * ef * rbg, esd = (u64)dm * rbd;
  u64 Gp = m->g, Up = fz ? m->g + (u64)ef * rbg : m->u, Dp = m->d;
  u32 nr = gp == rp + (u64)ne * dm * 4 ? ne + 1 : ne, ns = T * nk;
  mx_load();
  // scratch: lg T nr, sg T, pv T ne, ids / wt / inv ns, off ne + 1, xmap ns, sgo T, act ns ef,
  // aq ns ef, ad ns ef / 32 float2, out ns dm, shd T dm
  // (aq / ad hold the gathered x rows (dm wide) first, then act's q8 (ef wide))
  size_t a4 = (size_t)T * nr + T + (size_t)T * ne + 3 * (size_t)ns + ne + 1 + ns + T, cw = dm > ef ? dm : ef;
  size_t need = a4 * 4 + 256 + (size_t)ns * ef * 4 + (size_t)ns * cw + (size_t)ns * cw / 32 * 8 + (size_t)ns * dm * 4
    + (size_t)T * dm * 4 + 1024;
  llb_scratch(&pfm_buf, &pfm_have, need, "fast prefill moe");
  llb_dptr lg = pfm_buf, sgl = lg + (u64)T * nr * 4, pv = sgl + (u64)T * 4, ids = pv + (u64)T * ne * 4;
  llb_dptr wt = ids + (u64)ns * 4, inv = wt + (u64)ns * 4, off = inv + (u64)ns * 4, xmap = off + (u64)(ne + 1) * 4;
  llb_dptr sgo = xmap + (u64)ns * 4, act = (sgo + (u64)T * 4 + 255) & ~(llb_dptr)255;
  llb_dptr aq = act + (u64)ns * ef * 4, ad = (aq + (u64)ns * cw + 255) & ~(llb_dptr)255;
  llb_dptr out = (ad + (u64)ns * cw / 32 * 8 + 255) & ~(llb_dptr)255, shd = out + (u64)ns * dm * 4;
  u64 nul = 0;
  u32 one = 1, gu = (ef + 3) / 4, gd = ef / 32 <= 16 ? (dm + 7) / 8 : (dm + 3) / 4;
  u32 gc = (dm + 255) / 256, ga = ns * ef / 256;
  if (!LLB_LAUNCH(gpu_pfrms, T, 1, 1024, &pf_x1, &post, &pf_h, &dm)
    || !LLB_LAUNCH(mx_frg, (T + 63) / 64, (nr + 63) / 64, 256, &rp, &nr, &dm, &pf_h, &T, &lg)
    || (nr == ne && !LLB_LAUNCH(mx_froute, one, T, 128, &gp, &one, &dm, &pf_h, &sgl))
    || !LLB_LAUNCH(mx_ftopk, one, T, 256, &lg, &nr, &ne, &nk, &sgl, &pv, &ids, &wt, &sgo)
    || !LLB_LAUNCH(mx_fgroup, ne, 1, 256, &ids, &ns, &nk, &ne, &off, &xmap, &inv)) {
    err_fail("fast prefill: launch failed");
  }
  pf_q8(pf_h, dm, T);
  // the most slots any expert has (one read of off a layer: the grouped grids' x is its tiles,
  // so the experts' empty tiles do not each take an SM's shared memory)
  static u32* hoff;
  static u32 hoff_n;
  if (hoff_n < ne + 1) {
    free(hoff);
    hoff = malloc((size_t)(ne + 1) * 4);
    hoff_n = ne + 1;
    if (!hoff) {
      err_fail("fast prefill: out of host memory");
    }
  }
  if (!llb_read(hoff, off, (size_t)(ne + 1) * 4)) {
    err_fail("fast prefill: cannot read the expert groups");
  }
  u32 maxm = 1;
  for (u32 e = 0; e < ne; e += 1) {
    maxm = hoff[e + 1] - hoff[e] > maxm ? hoff[e + 1] - hoff[e] : maxm;
  }
  // gate / up: Q4_K or Q5_K pairs on the grouped pfmm leaves (the slots' x gathered in slot order
  // into aq / ad first, then reused for act's q8), else the int8 GEMV kernels over the slots
  bool kg = fg == fu && (fg == LLB_FM_Q4_K || fg == LLB_FM_Q5_K);
  bool kd = fd == LLB_FM_Q4_K || fd == LLB_FM_Q5_K || fd == LLB_FM_Q6_K;
  if (kg) {
    u32 tk = 16, gy = (ef + 63) / 64;
    if (!LLB_LAUNCH(mx_fgather, ns, 1, 256, &pf_qx, &pf_xd, &xmap, &dm, &aq, &ad)
      || !PFX_GO(fg == LLB_FM_Q4_K ? pfx_q4g : pfx_q5g, (maxm + tk - 1) / tk, gy, ne,
        pfx_sm(fg), &Gp, &Up, &esg, &ef, &dm, &aq, &ad, &off, &act)) {
      err_fail("fast prefill: launch failed");
    }
  } else if (!LLB_LAUNCH(mx_fgu, gu, ne, 128, &Gp, &Up, &esg, &rbg, &rbu, &fg, &fu, &dm, &pf_qx, &pf_xd, &nul, &off,
      &xmap, &act, &ef)) {
    err_fail("fast prefill: launch failed");
  }
  if (!LLB_LAUNCH(gpu_pfq8x, ga, 1, 256, &act, &aq, &ad)) {
    err_fail("fast prefill: launch failed");
  }
  if (kd) {
    u32 tk = fd == LLB_FM_Q6_K ? 64 : 16, gy = (dm + 127) / 128;
    CUfunction f = fd == LLB_FM_Q4_K ? pfx_q4m : fd == LLB_FM_Q5_K ? pfx_q5m : pfx_q6m;
    if (!PFX_GO(f, (maxm + tk - 1) / tk, gy, ne, fd == LLB_FM_Q6_K ? 90112 : pfx_sm(fd),
        &Dp, &Dp, &esd, &dm, &ef, &aq, &ad, &off, &out)) {
      err_fail("fast prefill: launch failed");
    }
  } else if (!LLB_LAUNCH(mx_fdn, gd, ne, 128, &Dp, &esd, &rbd, &fd, &ef, &aq, &ad, &nul, &off, &out, &dm)) {
    err_fail("fast prefill: launch failed");
  }
  // the shared expert (gate / up / silu into pf_g, then its down into shd) on h's q8 (pf_qx)
  if (fm[2] == LLB_FM_Q4_K && fm[3] == LLB_FM_Q4_K) {
    u32 zero = 0;
    if (!LLB_LAUNCH_SM(gpu_pfq4mg, (T + 63) / 64, (sf + 63) / 64, 256, pf_sm(3),
      &wg, &wu, &sf, &dm, &pf_qx, &pf_xd, &T, &pf_g, &zero)) {
      err_fail("fast prefill: GEMM launch failed");
    }
  } else {
    u32 tf = T * sf;
    pf_mm(fm[2], wg, sf, dm, T, pf_g, 0);
    pf_mm(fm[3], wu, sf, dm, T, pf_u, 0);
    if (!LLB_LAUNCH(gpu_silu, (tf + 255) / 256, 1, 256, &pf_g, &pf_u, &pf_g, &tf)) {
      err_fail("fast prefill: launch failed");
    }
  }
  pf_q8(pf_g, sf, T);
  pf_mm(fm[4], wd, dm, sf, T, shd, 0);
  if (!LLB_LAUNCH(mx_fcomb, gc, T, 256, &out, &wt, &inv, &nk, &shd, &sgo, &pf_x1, &nxt, &dm)) {
    err_fail("fast prefill: launch failed");
  }
}

// the queued tokens pf_pos0 .. + T - 1 through all k layers (layer bases and table from the Mail)
static void pf_chunk(u32 T, u32 k, u32 dT, LlbShape sh) {
  u32 d = sh.d, f = sh.f, lk = sh.lkh * sh.sd, lv = sh.lvh * sh.sd, cv = 2 * lk + lv;
  u32 qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd, q2 = 2 * qa, nm = sh.lvh, hk = sh.lkh;
  u32 rep = sh.lvh / sh.lkh, grp = sh.nh / sh.nkv, pos0 = pf_pos0, one = 1, zero = 0;
  union { u32 u; float f; } sq = { 0x413504f3u };
  llb_dptr cur = pf_x[0];
  for (u32 i = 0; i < k; i += 1) {
    bool full = llb_full(i);
    pass_layer(i, full, pos0, dT, sh);
    pass_pos[i] = pos0 + T - 1;
    u64 base = gpu_mail->pw[i];
    u32 p[20], fm[20];
    for (u32 q = 0; q < 20; q += 1) {
      p[q] = gpu_mail->pt[i][q] & 0x0fffffffu;
      fm[q] = gpu_mail->pt[i][q] >> 28;
    }
    u64 an = base + p[0];
    if (!LLB_LAUNCH(gpu_pfrms, T, 1, 1024, &cur, &an, &pf_h, &d)) {
      err_fail("fast prefill: launch failed");
    }
    pf_q8(pf_h, d, T);
    if (full) {
      llb_dptr kc = pass_kc[i], vc = pass_vc[i], qn = base + p[17], kn = base + p[18];
      llb_dptr gate = pf_cnv + (llb_dptr)qa * 4;
      u32 nh = sh.nh, nkv = sh.nkv, ogx = (qa + 255) / 256;
      u64 cw3[3] = { base + p[14], base + p[15], base + p[16] };
      u32 cn3[3] = { q2, kv, kv };
      llb_dptr cy3[3] = { pf_qkv, pf_kb, pf_vb };
      pf_catq(3, fm + 14, cw3, cn3, cy3, d, T);
      // q rows of 2 qa -> pf_cnv (q heads, then the gates), k -> pf_kn
      CUfunction slot_fn = llb_kv_type == 1 ? gpu_pfslot_f16 : llb_kv_type == 2 ? gpu_pfslot_q8 : gpu_pfslot;
      u32 slot_bx = llb_kv_type == 0 ? 1024 : 256;
      if (!LLB_LAUNCH(gpu_pfqkr, nh, T, 256, &pf_qkv, &qn, &pf_cnv, &q2, &one, &pos0)
        || !LLB_LAUNCH(gpu_pfqkr, nkv, T, 256, &pf_kb, &kn, &pf_kn, &kv, &zero, &pos0)
        || !LLB_LAUNCH(slot_fn, T, 2, slot_bx, &pf_kn, &pf_vb, &kc, &vc, &pos0, &kv)) {
        err_fail("fast prefill: launch failed");
      }
      // the chunk's causal attention, tiled (llb_pf.cuh pf_attn / pf_attn_f16 / pf_attn_q8; PF_ATT_SM)
      u32 asm_ = (32 * 264 + 256 * 40) * 2;
      CUfunction attn_fn = llb_kv_type == 1 ? gpu_pfattn_f16 : llb_kv_type == 2 ? gpu_pfattn_q8 : gpu_pfattn;
      if (!LLB_LAUNCH_SM(attn_fn, nkv, (T * grp + 63) / 64, 128, asm_, &pf_cnv, &q2, &kc, &vc, &kv,
          &pf_go, &qa, &pos0, &T, &grp)) {
        err_fail("fast prefill: launch failed");
      }
      if (!LLB_LAUNCH(gpu_pfog, ogx, T, 256, &pf_go, &gate, &q2, &pf_nm, &qa)) {
        err_fail("fast prefill: launch failed");
      }
      pf_q8(pf_nm, qa, T);
      pf_mm(fm[19], base + p[19], d, qa, T, pf_x1, cur);
    } else {
      llb_dptr ring = pass_b[i], S = pass_S[i];
      llb_dptr dt = base + p[10], sa = base + p[9], cw = base + p[11], sn = base + p[12];
      llb_dptr ck = pf_cnv + (llb_dptr)lk * 4, cvv = pf_cnv + (llb_dptr)2 * lk * 4;
      u32 r0 = pass_r[i], gx = 1 + (cv + 255) / 256, rx = (cv + 255) / 256, rt = T < 4 ? T : 4;
      u32 gdy = sh.sd / 16;  // pf_gdl: 16 rows a block
      pass_r[i] = r0 + T;
      u64 cw4[4] = { base + p[5], base + p[6], base + p[7], base + p[8] };
      for (u32 q = 0; q < 2 && i < LLB_MAXL; q += 1) {
        if (pf_sw[i][q]) {
          cw4[2 + q] = pf_sw[i][q];
          fm[7 + q] = LLB_FM_Q8_0;
        }
      }
      u32 cn4[4] = { cv, lv, nm, nm };
      llb_dptr cy4[4] = { pf_qkv, pf_z, pf_bp, pf_ap };
      pf_catq(4, fm + 5, cw4, cn4, cy4, d, T);
      if (!LLB_LAUNCH(gpu_pfmc, gx, T, 256, &pf_bp, &pf_ap, &dt, &sa, &pf_beta, &pf_dec, &nm,
          &cw, &pf_qkv, &ring, &r0, &pf_cnv, &cv)
        || !LLB_LAUNCH(gpu_pfring, rx, rt, 256, &pf_qkv, &ring, &r0, &T, &cv)
        || !LLB_LAUNCH(gpu_pfl2qk, 2 * hk, T, 64, &pf_cnv, &ck, &cv, &pf_qt, &pf_kt, &lv, &sq.f, &hk, &rep)
        || !LLB_LAUNCH(gpu_pfgdl, nm, gdy, 128, &S, &pf_qt, &pf_kt, &lv, &cvv, &cv, &pf_dec, &pf_beta,
          &pf_go, &nm, &T)
        || !LLB_LAUNCH(gpu_pfgrn, nm, T, 64, &pf_go, &sn, &pf_z, &pf_nm, &nm)) {
        err_fail("fast prefill: launch failed");
      }
      pf_q8(pf_nm, lv, T);
      pf_mm(fm[13], base + p[13], d, lv, T, pf_x1, cur);
    }
    // fbn: h = rms(x1, post), gate / up (silu(g) u), down + x1 into the other x
    llb_dptr nxt = pf_x[cur == pf_x[0] ? 1 : 0];
    u64 post = base + p[1];
    if (llb_moe(i)) {
      pf_moe(i, T, sh, base, fm, post, nxt);
      cur = nxt;
      continue;
    }
    if (!LLB_LAUNCH(gpu_pfrms, T, 1, 1024, &pf_x1, &post, &pf_h, &d)) {
      err_fail("fast prefill: launch failed");
    }
    pf_q8(pf_h, d, T);
    if (fm[2] == LLB_FM_Q4_K && fm[3] == LLB_FM_Q4_K) {
      u64 wg = base + p[2], wu = base + p[3];
      if (!LLB_LAUNCH_SM(gpu_pfq4mg, (T + 63) / 64, (f + 63) / 64, 256, pf_sm(3),
        &wg, &wu, &f, &d, &pf_qx, &pf_xd, &T, &pf_g, &zero)) {
        err_fail("fast prefill: GEMM launch failed");
      }
    } else {
      u32 tf = T * f;
      pf_mm(fm[2], base + p[2], f, d, T, pf_g, 0);
      pf_mm(fm[3], base + p[3], f, d, T, pf_u, 0);
      if (!LLB_LAUNCH(gpu_silu, (tf + 255) / 256, 1, 256, &pf_g, &pf_u, &pf_g, &tf)) {
        err_fail("fast prefill: launch failed");
      }
    }
    pf_q8(pf_g, f, T);
    pf_mm(fm[4], base + p[4], d, f, T, nxt, pf_x1);
    cur = nxt;
  }
  spec_pf(T, cur, sh);
}

// a full chunk; with LLB_PF_MS timed (synced both sides) and the next threshold set from it
static void pf_timed(u32 T, u32 k, u32 dT, LlbShape sh) {
  if (pf_ms <= 0) {
    pf_chunk(T, k, dT, sh);
    return;
  }
  struct timespec a, b;
  if (!llb_sync()) {
    err_fail("fast prefill: sync failed");
  }
  clock_gettime(CLOCK_MONOTONIC, &a);
  pf_chunk(T, k, dT, sh);
  if (!llb_sync()) {
    err_fail("fast prefill: sync failed");
  }
  clock_gettime(CLOCK_MONOTONIC, &b);
  double ms = (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
  double fit = pf_ms / (ms / T);
  u32 lim = fit >= pf_T ? pf_T : fit < 16 ? 16 : (u32)fit / 16 * 16;
  fprintf(stderr, "pfchunk %u %.3f ms next %u\n", T, ms, lim);
  pf_lim = lim;
}

// token row er (format fm) at pos into the chunk; a full chunk runs
static void pf_push(u64 er, u32 fm, u32 pos, u32 tok, u32 k, u32 dT, LlbShape sh) {
  smp_note(pos, tok);
  sa_hist_note(pos, tok);
  if (pfx_on == 1 && pf_n != 0 && ((pos % pfx_C == 0 && pos <= pfx_n)
      || (cowrie_save_K > 0 && pos == cowrie_save_K)
      || (pfx_boundary >= 16 && pos == pfx_boundary && pos <= pfx_n))) {
    pf_chunk(pf_n, k, dT, sh);  // W1-KVPFX / Cowrie v1.3.1: chunk starts at chunk & prefix boundaries
    pf_n = 0;
  }
  if (pf_n != 0 && llb_img_is_start(tok)) {
    pf_chunk(pf_n, k, dT, sh);  // IMG-FAST: flush before image start so llb_mr never changes mid-chunk
    pf_n = 0;
  }
  if (pf_n == 0) {
    pf_pos0 = pos;
  } else if (pos != pf_pos0 + pf_n) {
    err_fail("fast prefill: a deferred token out of order");
  }
  u32 c4 = sh.d;
  llb_dptr row = pf_x[0] + (llb_dptr)pf_n * sh.d * 4;
  if (!llb_img_step(tok, pos, row, c4)
    && !LLB_LAUNCH(fm == LLB_FM_Q4_K ? gpu_embedk : fm == LLB_FM_Q6_K ? gpu_embed6 : gpu_embed, (c4 + 255) / 256, 1, 256, &er, &c4, &row)) {
    err_fail("device launch failed");
  }
  llb_img_seen_row(pos, row, c4);
  pf_tk[pf_n] = tok;
  pf_er[pf_n] = er;
  pf_n += 1;
  if (pf_n == pf_lim) {
    pf_timed(pf_n, k, dT, sh);
    pf_n = 0;
  }
}

// the folded step's hook: true = deferred (queued, nothing else to run). o->bsn (pass_mail):
// 1 one deferred token (answered with pf_mark's cue), 2 + n a batch of n ids in x (as F32) from
// pos on, o->w then the embedding's row 0
static bool pf_take(volatile WarpOp* o, u32 pos, u32 dT, LlbShape sh, u64 yp) {
  // Check the embedding before pf_fast can admit any deferred position.
  const char* mode = getenv("LLB_PREFILL");
  if (o->bb != LLB_FM_Q8_0 && o->bb != LLB_FM_Q4_K && o->bb != LLB_FM_Q6_K) {
    if (mode != NULL && strcmp(mode, "fast") == 0) {
      err_fail("fast prefill: unsupported token_embd format; refused before defer; run exact");
    }
    pf_mode = 0;
  }
  if (!pf_fast(o->d, sh)) {
    return false;
  }
  if (o->n != 0) {
    err_fail("fast prefill: a folded step must start at layer 0");
  }
  u32 rb = LLB_FM_RB(o->bb, sh.d);
  pf_wn = o->k;
  if (o->bsn == 1) {
    pf_push(o->w, o->bb, pos, (u32)((o->w - o->r) / rb), o->d, dT, sh);
    if (!LLB_LAUNCH(gpu_pfmark, 1, 1, 1, &yp)) {
      err_fail("device launch failed");
    }
    return true;
  }
  if (o->bsn >= 2) {
    static float ids[4096];
    u32 n = o->bsn - 2;
    if (n > 4096 || !llb_read(ids, o->x, (size_t)n * 4)) {
      err_fail("fast prefill: cannot read the batch's ids");
    }
    for (u32 q = 0; q < n; q += 1) {
      pf_push(o->w + (u64)ids[q] * rb, o->bb, pos + q, (u32)ids[q], o->d, dT, sh);
    }
    return true;
  }
  if (pf_n != 0) {
    if (pos != pf_pos0 + pf_n) {
      err_fail("fast prefill: the step after the queue out of order");
    }
    pf_chunk(pf_n, o->d, dT, sh);
    pf_n = 0;
  }
  return false;
}

// G3's state dump (LLB_PF_DUMP=dir, LLB_PF_DUMP_POS=p0,p1,..: prompt k of a multi-prompt run
// at pos p_k; default off), from pass_layer before layer i's step at pos: its state over the
// tokens 0..pos-1 into dir/p<k>_s<pos>_<i>.bin, f32 -- full: kc then vc rows 0..pos-1; GDN:
// the conv ring's 4 rows oldest first (token t's row in slot (t + 3) & 3), then S. Read only,
// either tier: the exact step of the last token reaches it after the fast chunks
static int pf_dk = -1;
static void pf_dump(u32 i, bool full, u32 pos, LlbShape sh) {
  static const char* dir;
  static u32 dp[64], nd;
  if (nd == 0) {
    dir = getenv("LLB_PF_DUMP");
    const char* e = getenv("LLB_PF_DUMP_POS");
    for (nd = 1; e && *e && nd < 64; nd += 1) {
      dp[nd] = (u32)strtoul(e, (char**)&e, 10);
      e += *e == ',';
    }
  }
  if (!dir) {
    return;
  }
  if (i == 0 && pos == 0) {
    pf_dk += 1;
  }
  if (pf_dk < 0 || (u32)pf_dk + 1 >= nd || pos != dp[pf_dk + 1] || !pass_on[i]) {
    return;
  }
  char path[512];
  snprintf(path, sizeof path, "%s/p%d_s%u_%u.bin", dir, pf_dk, pos, i);
  FILE* f = fopen(path, "wb");
  u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd, kv = sh.nkv * sh.hd;
  llb_dptr src[6];
  size_t n[6], m = 0;
  if (full) {
    src[0] = pass_kc[i]; n[0] = (size_t)pos * kv;
    src[1] = pass_vc[i]; n[1] = (size_t)pos * kv;
    m = 2;
  } else {
    for (u32 j = 0; j < 4; j += 1) {
      src[j] = pass_b[i] + (u64)((pass_r[i] + 3 + j) & 3) * cv * 4; n[j] = cv;
    }
    src[4] = pass_S[i]; n[4] = (size_t)sh.lvh * sh.sd * sh.sd;
    m = 5;
  }
  static float buf[1 << 18];
  for (size_t j = 0; f && j < m; j += 1) {
    for (size_t o = 0; o < n[j]; o += 1 << 18) {
      size_t c = n[j] - o < (1 << 18) ? n[j] - o : 1 << 18;
      if (!llb_read(buf, src[j] + o * 4, c * 4) || fwrite(buf, 4, c, f) != c) {
        err_fail("LLB_PF_DUMP: read / write failed");
      }
    }
  }
  if (!f || fclose(f) != 0) {
    err_fail("LLB_PF_DUMP: cannot write a dump file");
  }
}
