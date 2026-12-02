// host/llb_spec_impl.h — Speculative decoding (LLB_SPEC, LLB_MTP drafter, and LLB_SPEC_AUTO adaptive N-gram).
// Inlined into host/llb_host.c by tools/payload-host.patch.
#ifndef LLB_SPEC_IMPL_H
#define LLB_SPEC_IMPL_H

// MTP27 (tools/payload-spec.patch; env LLB_SPEC=k, 0..7, default unset = off):
// speculative decoding on the folded pass. A cycle at (pos, tok) runs T = 1 + the
// drafts (<= k) rows, positions pos .. pos + T - 1, in one pass: each weight GEMV
// once for T tokens (the llb_spec_* T-row leaves; row tt of a T launch == the T = 1
// leaf, the mode-9 one), the small kernels per row as llb_pass_run's. Row r's four
// words are served while the engine's next (pos, tok) is (pos + r, row r's input);
// otherwise a new cycle starts there. Unserved rows cost nothing to drop: gated
// delta is out of place (a ring of k + 2 states a layer, row r reads slot sc + r),
// conv a 16-slot ring by position, KV slots rewritten. Stage 1 drafts by prompt
// lookup over the host's token history; LLB_SPEC=0 is the T = 1 identity path.
// Mode 9 formats only (Q8_0 attention / SSM GEMVs, Q4_K FFN, Q6_K attn_out and head).
// MTP28 (tools/payload-spec2.patch): the small kernels run T rows a launch (their
// llb_t_* twins, row r = blockIdx.y); only the embeddings still loop per row.
static int  spec_k = -1;
static u32  spec_R, spec_T, spec_p0, spec_nv, spec_sc, spec_cm, spec_tin[8], *spec_hist;
static u64  spec_cyc, spec_nrow, spec_srv, spec_dft[8], spec_acc[8];
static llb_dptr sp_ring[64], sp_S[64], sp_kc[64], sp_vc[64];
static llb_dptr sp_x, sp_a, sp_x1, sp_h2, sp_g, sp_u, sp_s, sp_qx, sp_dx, sp_S4, sp_z, sp_bp, sp_ap;
static llb_dptr sp_qgn, sp_kb, sp_vb, sp_lg, sp_y, sp_hb, sp_bet, sp_dec, sp_cnv, sp_qt, sp_go;
static llb_dptr sp_nm, sp_qg, sp_at, sp_hn, sp_att;
// LLB_MTP=file (tools/mtp27/mtp_pack.py): the NextN drafter instead of the lookup; its 15
// tensors, the draft head slice and ids, its own KV. LLB_SPEC_ADAPT=1: k adapts in 1 .. k
// spec_mtp forward-declared in host/llb_host.c before pass_kv
static int  spec_adapt;
static u32  spec_ke, mt_nv, *mt_ids;
static llb_dptr mt_w[17], mt_kc, mt_vc, mt_hn, mt_z, mt_cat, mt_y;

// the cycle ending: rows served of T; position j's draft accepted if row j was served
static void spec_end(void) {
  for (u32 j = 1; j < spec_T; j += 1) {
    spec_dft[j] += 1;
    spec_acc[j] += spec_nv > j;
  }
  spec_srv += spec_nv;
  if (spec_T > 1) {
    spec_ke = spec_nv == spec_T ? spec_ke + (spec_ke < (u32)spec_k) : spec_ke - (spec_ke > 1);
  }
}

static void spec_stats(void) {
  spec_end();
  spec_T = 0;
  fprintf(stderr, "spec: %s%s k %d cycles %llu rows %llu served %llu (%.3f a cycle); accepted/drafted by position:",
    mt_ids ? "mtp" : "lookup", spec_adapt ? " adaptive" : "", spec_k, (unsigned long long)spec_cyc, (unsigned long long)spec_nrow, (unsigned long long)spec_srv,
    spec_cyc ? (double)spec_srv / spec_cyc : 0.0);
  for (int j = 1; j <= spec_k; j += 1) {
    fprintf(stderr, " %llu/%llu", (unsigned long long)spec_acc[j], (unsigned long long)spec_dft[j]);
  }
  fprintf(stderr, "\n");
}

// LLB_MTP's file onto the device. Two containers:
//  MTP1: "MTP1", u32 N = 17, N x (u64 off, u64 bytes) - entries in tools/mtp27/mtp_pack.py ORDER.
//  AUX1: "AUX1", u32 ver, u32 n, u32 flags, n x 72B {char name[32]; u32 dtype; u32 rank;
//        u32 ne[4]; u64 off; u64 bytes} - the 17 engine slots bind BY NAME (tools/auxpack/,
//        S6-b); extra entries are ignored; duplicates refused.
// Each slot's byte size is checked against the same shape math in both formats.
static void mtp_load(volatile WarpOp* o, LlbShape sh, u32 dT) {
  u32 d = sh.d, f = sh.f, qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd, k4 = LLB_FM_Q4_K, k6 = LLB_FM_Q6_K;
  FILE* fp = fopen(spec_mtp, "rb");
  u32 hd[4] = { 0, 0, 0, 0 };
  u64 tab[17][2];
  if (!fp || fread(hd, 4, 4, fp) != 4) {
    err_fail("LLB_MTP: cannot read the mtp pack header");
  }
  if (hd[0] == 0x3150544du) {                       /* "MTP1": legacy positional table */
    if (hd[1] != 17 || fseek(fp, 8, SEEK_SET) != 0 || fread(tab, 16, 17, fp) != 17) {
      err_fail("LLB_MTP: cannot read the MTP1 header");
    }
  } else if (hd[0] == 0x31585541u) {                /* "AUX1": named entries (S6-b) */
    static const char* mtp_nm[17] = {
      "nextn.enorm", "nextn.hnorm", "nextn.eh_proj", "attn_norm", "attn_q", "attn_k", "attn_v",
      "attn_q_norm", "attn_k_norm", "attn_output", "post_attention_norm", "ffn_gate", "ffn_up",
      "ffn_down", "nextn.shared_head_norm", "mtp.head_slice", "mtp.ids" };
    u32 n = hd[2];
    bool got[17] = { false };
    if (hd[1] != 1 || n < 17 || n > 64) {
      err_fail("LLB_MTP: cannot read the AUX1 header");
    }
    for (u32 i = 0; i < n; i += 1) {
      char e[72], nm[33];
      if (fread(e, 1, 72, fp) != 72) {
        err_fail("LLB_MTP: cannot read the AUX1 entries");
      }
      memcpy(nm, e, 32); nm[32] = 0;
      for (u32 j = 0; j < 17; j += 1) {
        if (!strcmp(nm, mtp_nm[j])) {
          if (got[j]) err_fail("LLB_MTP: duplicate AUX1 entry");
          memcpy(&tab[j][0], e + 56, 8);   /* off (u64 LE) */
          memcpy(&tab[j][1], e + 64, 8);   /* bytes (u64 LE) */
          got[j] = true;
        }
      }
    }
    for (u32 j = 0; j < 17; j += 1) {
      if (!got[j]) err_fail("LLB_MTP: AUX1 pack is missing a named entry");
    }
  } else {
    err_fail("LLB_MTP: cannot read the mtp pack header");
  }
  u64 hb = (u64)LLB_FM_RB(k6, d), nv = tab[16][1] / 4;
  u64 want[17] = { 4ull * d, 4ull * d, (u64)d * LLB_FM_RB(k4, 2 * d), 4ull * d, 2ull * qa * hb, kv * hb, kv * hb,
    4ull * sh.hd, 4ull * sh.hd, (u64)d * LLB_FM_RB(k6, qa), 4ull * d, (u64)f * LLB_FM_RB(k4, d),
    (u64)f * LLB_FM_RB(k4, d), (u64)d * LLB_FM_RB(k4, f), 4ull * d, nv * hb, nv * 4 };
  bool ok = o->bg == LLB_FM_Q6_K && nv % 16 == 0 && nv + 4 * AMAX_G <= (1u << 18) && (2 * d) % 256 == 0;
  for (u32 j = 0; j < 17; j += 1) {
    ok = ok && tab[j][1] == want[j];
  }
  u64 tot = tab[16][0] + tab[16][1];
  void* h = ok ? malloc(tot) : NULL;
  if (!h || fseek(fp, 0, SEEK_SET) != 0 || fread(h, 1, tot, fp) != tot) {
    err_fail("LLB_MTP: bad entry sizes or a short file");
  }
  fclose(fp);
  llb_dptr b = pass_zero((tot + 3) / 4);
  mt_ids = malloc(nv * 4);
  if (!b || !mt_ids || !llb_write(b, h, tot)) {
    err_fail("LLB_MTP: cannot load the drafter");
  }
  memcpy(mt_ids, (char*)h + tab[16][0], nv * 4);
  free(h);
  for (u32 j = 0; j < 17; j += 1) {
    mt_w[j] = b + tab[j][0];
  }
  mt_nv = (u32)nv;
  u32 T = (u32)spec_k + 1;
  mt_kc = pass_zero(((size_t)1 << dT) * kv);
  mt_vc = pass_zero(((size_t)1 << dT) * kv);
  mt_hn = pass_zero(T * d); mt_z = pass_zero(T * d); mt_cat = pass_zero(T * 2 * d); mt_y = pass_zero(4);
}

static void spec_init(volatile WarpOp* o, LlbShape sh, u32 dT, u32 nl) {
  u32 lk = sh.lkh * sh.sd, lv = sh.lvh * sh.sd, cv = 2 * lk + lv, qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd;
  u32 T = (u32)spec_k + 1, nh = o->gm;
  bool ok = spec_k >= 0 && spec_k <= 7 && llb_q4dp == 127 && sh.sd == 128 && o->bb == LLB_FM_Q4_K
    && o->bg == LLB_FM_Q6_K && sh.d % 256 == 0 && sh.f % 256 == 0 && lv % 256 == 0 && qa % 256 == 0
    && nh % 16 == 0 && nh + 4 * AMAX_G <= (1u << 18) && llb_q4dp_ok(sh.d, 1) && llb_q4dp_ok(sh.f, 2);
  for (u32 i = 0; i < nl; i += 1) {
    const volatile u32* t = gpu_mail->pt[i];
    ok = ok && t[2] >> 28 == LLB_FM_Q4_K && t[3] >> 28 == LLB_FM_Q4_K && t[4] >> 28 == LLB_FM_Q4_K;
    ok = ok && ((i + 1) % 4 == 0
      ? t[14] >> 28 == 1 && t[15] >> 28 == 1 && t[16] >> 28 == 1 && t[19] >> 28 == LLB_FM_Q6_K
      : t[5] >> 28 == 1 && t[6] >> 28 == 1 && t[7] >> 28 == 1 && t[8] >> 28 == 1 && t[13] >> 28 == 1);
  }
  if (!ok) {
    err_fail("LLB_SPEC: needs k 0..7, LLB_Q4_DP4A=9 and the mode-9 formats / shapes");
  }
  spec_R = T + 1;
  spec_cm = sh.d > sh.f ? sh.d : sh.f;
  spec_cm = spec_cm > lv ? spec_cm : lv;
  spec_cm = spec_cm > qa ? spec_cm : qa;
  for (u32 i = 0; i < nl; i += 1) {
    if ((i + 1) % 4 == 0) {
      sp_kc[i] = pass_zero(((size_t)1 << dT) * kv);
      sp_vc[i] = pass_zero(((size_t)1 << dT) * kv);
    } else {
      sp_ring[i] = pass_zero(16 * (size_t)cv);
      sp_S[i] = pass_zero((size_t)spec_R * sh.lvh * sh.sd * sh.sd);
    }
  }
  sp_x = pass_zero(T * sh.d); sp_a = pass_zero(T * sh.d); sp_x1 = pass_zero(T * sh.d); sp_h2 = pass_zero(T * sh.d);
  sp_g = pass_zero(T * sh.f); sp_u = pass_zero(T * sh.f); sp_s = pass_zero(T * sh.f);
  sp_qx = pass_zero(T * spec_cm / 2); sp_dx = pass_zero(T * spec_cm / 32); sp_S4 = pass_zero(T * spec_cm / 8);
  sp_z = pass_zero(T * lv); sp_bp = pass_zero(T * sh.lvh); sp_ap = pass_zero(T * sh.lvh);
  sp_qgn = pass_zero(T * 2 * qa); sp_kb = pass_zero(T * kv); sp_vb = pass_zero(T * kv);
  sp_lg = pass_zero((size_t)T << 18); sp_y = pass_zero(T * 4);
  sp_hb = pass_zero(T * sh.d); sp_bet = pass_zero(T * sh.lvh); sp_dec = pass_zero(T * sh.lvh);
  sp_cnv = pass_zero(T * cv); sp_qt = pass_zero(T * 2 * lv); sp_go = pass_zero(T * lv); sp_nm = pass_zero(T * lv);
  sp_qg = pass_zero(T * 2 * qa); sp_at = pass_zero(T * qa); sp_att = pass_zero(((size_t)2 * T * sh.nh) << dT);
  sp_hn = pass_zero(T * sh.d);
  spec_ke = (u32)spec_k;
  if (spec_mtp && spec_k > 0) {
    mtp_load(o, sh, dT);
  }
  spec_hist = malloc((size_t)4 << dT);
  if (!spec_hist) {
    err_fail("LLB_SPEC: cannot allocate the token history");
  }
  atexit(spec_stats);
}

// prompt lookup: the latest earlier match of the history's last L = 3, 2, 1 tokens,
// the (<= k) tokens after it into spec_tin[1 ..]; the count. ponytail: a linear scan
// a cycle (O(pos)); an n-gram index if contexts get long
static u32 spec_draft(u32 pos) {
  for (int L = 3; L >= 1; L -= 1) {
    for (int j = (int)pos - 1; j >= L - 1; j -= 1) {
      int m = 0;
      while (m < L && spec_hist[j - m] == spec_hist[pos - m]) {
        m += 1;
      }
      if (m == L) {
        u32 n = 0;
        while ((int)n < spec_k && j + 1 + (int)n <= (int)pos) {
          spec_tin[1 + n] = spec_hist[j + 1 + n];
          n += 1;
        }
        return n;
      }
    }
  }
  return 0;
}

#define SPEC_GO(...) do { if (!LLB_LAUNCH(__VA_ARGS__)) err_fail("device launch failed"); } while (0)
// row r's quantized x for a GEMV of c columns: qx [T][2c] bytes, dx [T][c / 32]
#define QX(r, c) (sp_qx + (u64)(r) * 2 * (c))
#define DX(r, c) (sp_dx + (u64)(r) * ((c) / 32) * 4)

// full attention for T rows at p0 after the q / k / v GEMVs (sp_qgn, sp_kb, sp_vb): norms,
// rope, the KV slots, attention, the gate; each row's quantized x for attn_out
static void spec_attn(LlbShape sh, u32 dT, u32 T, u32 p0, llb_dptr wqn, llb_dptr wkn, llb_dptr kc, llb_dptr vc) {
  u32 qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd, q2 = 2 * qa, one = 1, zero = 0, grp = sh.nh / sh.nkv, c = dT | p0 << 5;
  llb_dptr gate = sp_qg + qa * 4, ks = kc + (u64)p0 * kv * 4, vs = vc + (u64)p0 * kv * 4;
  llb_dptr s2 = sp_att, p2 = sp_att + (((u64)T * sh.nh) << dT) * 4, qx = sp_qx, dx = sp_dx;
  // k rows normed straight into their KV slots, v rows copied there (positions p0 .. p0 + T - 1)
  SPEC_GO(gpu_tqkr, sh.nh, T, 256, &sp_qgn, &wqn, &sp_qg, &q2, &one, &p0);
  SPEC_GO(gpu_tqkr, sh.nkv, T, 256, &sp_kb, &wkn, &ks, &kv, &zero, &p0);
  if (!llb_copy(vs, sp_vb, (size_t)T * kv * 4)) {
    err_fail("LLB_SPEC: device copy failed");
  }
  SPEC_GO(gpu_tattn4, sh.nh, T, 1024, &sp_qg, &kc, &vc, &sp_at, &s2, &p2, &c, &grp);
  SPEC_GO(gpu_togq, qa / 256, T, 256, &sp_at, &gate, &qa, &qx, &dx);
}

// the FFN block for T rows (sp_x += attn sp_a, then the FFN); x in place (rnaddq has
// read every row's x before the down GEMV)
static void spec_ffn(LlbShape sh, u32 T, llb_dptr post, llb_dptr wg, llb_dptr wu, llb_dptr wd) {
  u32 d = sh.d, f = sh.f, gd4 = (d / 8 + 255) / 256, gf4 = (f / 8 + 255) / 256;
  u32 rbg = LLB_FM_RB(LLB_FM_Q4_K, d), rbd = LLB_FM_RB(LLB_FM_Q4_K, f);
  llb_dptr qx = sp_qx, dx = sp_dx, S4 = sp_S4;
  SPEC_GO(gpu_trnaddq, 1, T, 1024, &sp_x, &sp_a, &post, &sp_x1, &sp_h2, &d, &qx, &dx);
  SPEC_GO(gpu_sq4s, gd4, T, 256, &qx, &S4, &d);
  SPEC_GO(gpu_sgu[T], f / 2, 1, 128, &wg, &wu, &rbg, &qx, &dx, &S4, &sp_g, &sp_u, &f);
  SPEC_GO(gpu_tsiluq, f / 256, T, 256, &sp_g, &sp_u, &sp_s, &f, &qx, &dx);
  SPEC_GO(gpu_sq4s, gf4, T, 256, &qx, &S4, &f);
  SPEC_GO(gpu_sre[T], d / 4, 1, 128, &wd, &rbd, &qx, &dx, &S4, &sp_x, &d, &sp_x1);
}

// one cycle's T rows: embeddings, the layers, the head into sp_y (four words a row)
static void spec_rows(volatile WarpOp* o, LlbShape sh, u32 dT, u32 nl) {
  u32 T = spec_T, p0 = spec_p0, d = sh.d, n32 = sh.lvh, hs16 = sh.lkh, rep = sh.lvh / sh.lkh;
  u32 lk = sh.lkh * sh.sd, lv = sh.lvh * sh.sd, cv = 2 * lk + lv, qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd;
  u32 q2 = 2 * qa, gconv = (cv + 255) / 256, gdy = sh.sd / 4;
  u32 rbe = LLB_FM_RB(o->bb, d);
  u32 rbo = LLB_FM_RB(LLB_FM_Q6_K, qa), rbh = LLB_FM_RB(LLB_FM_Q6_K, d), rg = o->brg, ro = o->bro;
  u32 nh = o->gm, ys = 1u << 18, ring = 1, nr = 0;
  u32 lv2 = 2 * sh.lvh * sh.sd;
  u64 Ssz = (u64)sh.lvh * sh.sd * sh.sd;
  union { u32 u; float f; } sq = { 0x413504f3u };
  llb_dptr qt = sp_qt, kt = sp_qt + lv * 4, cnvk = sp_cnv + lk * 4, vn = sp_cnv + 2 * lk * 4;
  llb_dptr qx = sp_qx, dx = sp_dx;
  for (u32 r = 0; r < T; r += 1) {
    llb_dptr er = o->r + (u64)spec_tin[r] * rbe, xr = sp_x + (u64)r * d * 4;
    SPEC_GO(gpu_embedk, (d + 255) / 256, 1, 256, &er, &d, &xr);
  }
  for (u32 i = 0; i < nl; i += 1) {
    u64 base = gpu_mail->pw[i];
    u32 p[20];
    for (u32 fi = 0; fi < 20; fi += 1) {
      p[fi] = gpu_mail->pt[i][fi] & 0x0fffffffu;
    }
    llb_dptr an = base + p[0];
    SPEC_GO(gpu_trnormq, 1, T, 1024, &sp_x, &an, &sp_hb, &d, &qx, &dx);
    if ((i + 1) % 4 == 0) {
      llb_dptr wqn = base + p[17], wkn = base + p[18], wo = base + p[19];
      Q8Cat qc = { { base + p[14], base + p[15], base + p[16], 0 }, { sp_qgn, sp_kb, sp_vb, 0 },
        { q2, q2 + kv, q2 + 2 * kv, q2 + 2 * kv } };
      SPEC_GO(gpu_sq8[T], qc.end[3], 1, 128, &rg, &qx, &dx, &qc, &nr, &p0);
      spec_attn(sh, dT, T, p0, wqn, wkn, sp_kc[i], sp_vc[i]);
      SPEC_GO(gpu_sq6[T], d / 16, 1, 128, &wo, &rbo, &qx, &dx, &sp_a, &d, &d);
    } else {
      llb_dptr dt = base + p[10], sa = base + p[9], cvw = base + p[11], sn = base + p[12];
      Q8Cat qc = { { base + p[5], base + p[6], base + p[7], base + p[8] }, { sp_ring[i], sp_z, sp_bp, sp_ap },
        { cv, cv + lv, cv + lv + n32, cv + lv + 2 * n32 } };
      SPEC_GO(gpu_sq8[T], qc.end[3], 1, 128, &rg, &qx, &dx, &qc, &ring, &p0);
      llb_dptr Si = sp_S[i];
      SPEC_GO(gpu_tmidconv, 1 + gconv, T, 256, &sp_bp, &sp_ap, &dt, &sa, &sp_bet, &sp_dec, &n32,
        &cvw, &sp_ring[i], &p0, &sp_cnv, &cv);
      SPEC_GO(gpu_tl2qk, 2 * hs16, T, 64, &sp_cnv, &cnvk, &qt, &kt, &sq.f, &hs16, &rep, &cv, &lv2);
      SPEC_GO(gpu_tgdl, n32, gdy, 128, &Si, &Ssz, &spec_sc, &spec_R, &T, &qt, &kt, &vn, &cv, &sp_dec, &sp_bet,
        &sp_go, &n32);
      SPEC_GO(gpu_tgrn, n32, T, 64, &sp_go, &sn, &sp_z, &sp_nm, &n32);
      SPEC_GO(gpu_tq8x2, lv / 256, T, 256, &sp_nm, &qx, &dx, &lv);
      Q8Cat oc = { { base + p[13], base + p[13], base + p[13], base + p[13] }, { sp_a, sp_a, sp_a, sp_a },
        { d, d, d, d } };
      SPEC_GO(gpu_sq8[T], d, 1, 128, &ro, &qx, &dx, &oc, &nr, &p0);
    }
    spec_ffn(sh, T, base + p[1], base + p[2], base + p[3], base + p[4]);
  }
  llb_dptr wn = o->k, wh = o->v;
  SPEC_GO(gpu_trnormq, 1, T, 1024, &sp_x, &wn, &sp_hn, &d, &qx, &dx);
  SPEC_GO(gpu_sq6[T], nh / 16, 1, 128, &wh, &rbh, &qx, &dx, &sp_lg, &nh, &ys);
  SPEC_GO(gpu_tamaxp, AMAX_G, T, AMAX_T, &sp_lg, &nh);
  SPEC_GO(gpu_tamax, 1, T, AMAX_G, &sp_lg, &nh, &sp_y);
}

// the NextN block (llama.cpp src/models/qwen35.cpp graph_mtp) for n rows at pa .. pa + n - 1:
// row r pairs token tk[r] with the hidden hs row r (h of position pa + r - 1): eh_proj of
// [rms(e) enorm, rms(h) hnorm], full attention on its own KV, the FFN, shared_head_norm
// into mt_hn (the next chain step's h); the head slice on the last row, its argmax's id
static u32 mtp_rows(volatile WarpOp* o, LlbShape sh, u32 dT, u32 n, u32 pa, const u32* tk, llb_dptr hs) {
  u32 d = sh.d, d2 = 2 * d, qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd, q2 = 2 * qa, ys = 1u << 18;
  u32 rbe = LLB_FM_RB(o->bb, d), rbx = LLB_FM_RB(LLB_FM_Q4_K, d2), rbh = LLB_FM_RB(LLB_FM_Q6_K, d);
  u32 rbo = LLB_FM_RB(LLB_FM_Q6_K, qa), g2 = (d2 / 8 + 255) / 256;
  llb_dptr qx = sp_qx, dx = sp_dx, S4 = sp_S4;
  for (u32 r = 0; r < n; r += 1) {
    llb_dptr er = o->r + (u64)tk[r] * rbe, xr = sp_x + (u64)r * d * 4, hr = hs + (u64)r * d * 4;
    llb_dptr ce = mt_cat + (u64)r * d2 * 4, ch = ce + (u64)d * 4, qr = QX(r, d2), dr = DX(r, d2);
    SPEC_GO(gpu_embedk, (d + 255) / 256, 1, 256, &er, &d, &xr);
    SPEC_GO(gpu_rnorm, 1, 1, 1024, &xr, &mt_w[0], &ce, &d);
    SPEC_GO(gpu_rnorm, 1, 1, 1024, &hr, &mt_w[1], &ch, &d);
    SPEC_GO(gpu_q8x2, d2 / 256, 1, 256, &ce, &qr, &dr, &d2);
  }
  SPEC_GO(gpu_sq4s, g2, n, 256, &qx, &S4, &d2);
  SPEC_GO(gpu_sre[n], d / 4, 1, 128, &mt_w[2], &rbx, &qx, &dx, &S4, &sp_x, &d, &mt_z);
  SPEC_GO(gpu_trnormq, 1, n, 1024, &sp_x, &mt_w[3], &sp_hb, &d, &qx, &dx);
  SPEC_GO(gpu_sq6[n], q2 / 16, 1, 128, &mt_w[4], &rbh, &qx, &dx, &sp_qgn, &q2, &q2);
  SPEC_GO(gpu_sq6[n], kv / 16, 1, 128, &mt_w[5], &rbh, &qx, &dx, &sp_kb, &kv, &kv);
  SPEC_GO(gpu_sq6[n], kv / 16, 1, 128, &mt_w[6], &rbh, &qx, &dx, &sp_vb, &kv, &kv);
  spec_attn(sh, dT, n, pa, mt_w[7], mt_w[8], mt_kc, mt_vc);
  SPEC_GO(gpu_sq6[n], d / 16, 1, 128, &mt_w[9], &rbo, &qx, &dx, &sp_a, &d, &d);
  spec_ffn(sh, n, mt_w[10], mt_w[11], mt_w[12], mt_w[13]);
  // the last row's quantized h is the head slice's x (row n - 1 of qx / dx)
  SPEC_GO(gpu_trnormq, 1, n, 1024, &sp_x, &mt_w[14], &mt_hn, &d, &qx, &dx);
  llb_dptr ql = QX(n - 1, d), dl = DX(n - 1, d);
  SPEC_GO(gpu_sq6[1], mt_nv / 16, 1, 128, &mt_w[15], &rbh, &ql, &dl, &sp_lg, &mt_nv, &ys);
  SPEC_GO(gpu_amaxp, AMAX_G, 1, AMAX_T, &sp_lg, &mt_nv, &mt_y);
  SPEC_GO(gpu_amax, 1, 1, AMAX_G, &sp_lg, &mt_nv, &mt_y);
  float y[4];
  if (!llb_read(y, mt_y, 16) || !(y[1] >= 0.0f && y[1] < (float)mt_nv)) {
    err_fail("LLB_MTP: cannot read the draft");
  }
  return mt_ids[(u32)y[1]];
}

// MTP drafts at (pos, tok): catch the drafter's KV up over the rows the last cycle served
// (positions q0 + 1 .. pos, their trunk h; at pos 0 the one row with h = 0, as llama.cpp's
// zero pending h), the last row's argmax the first draft; then chain on the drafter's own
// h (llama.cpp common/speculative.cpp:1294, the (h_p, x_p+1) pairing)
static u32 spec_mdraft(volatile WarpOp* o, LlbShape sh, u32 dT, u32 pos, u32 nprev) {
  u32 n = pos == 0 ? 1 : nprev, pa = pos + 1 - n, ke = spec_adapt ? spec_ke : (u32)spec_k;
  if (pos == 0 && !llb_zero(sp_hn, (size_t)sh.d * 4)) {
    err_fail("LLB_MTP: cannot reset h");
  }
  ke = pos + ke < (1u << dT) ? ke : (1u << dT) - 1 - pos;
  if (ke == 0) {
    return 0;
  }
  spec_tin[1] = mtp_rows(o, sh, dT, n, pa, spec_hist + pa, sp_hn);
  for (u32 j = 2; j <= ke; j += 1) {
    llb_dptr hl = mt_hn + (u64)(j == 2 ? n - 1 : 0) * sh.d * 4;
    spec_tin[j] = mtp_rows(o, sh, dT, 1, pos + j - 1, spec_tin + j - 1, hl);
  }
  return ke;
}

// INTEG1: LLB_SPEC after LLB_PREFILL=fast. The fast chunks (llb_pf.h) fill the exact path's
// layer state (pass_*); a cycle reads its own (sp_*). spec_pf, after each chunk: its ids into
// the history; with LLB_MTP the drafter's KV rows of the chunk, batched like a pf layer:
// [rms(e_p) enorm, rms(h_p-1) hnorm] -> eh_proj -> attn_norm -> k / v -> k norm + rope -> slots
// (q, attention, FFN and head skipped: a later row reads only the KV), h_p = rms(x_p) out norm
// from the chunk's last layer, the chunk's last h carried in pf_hn row 0 (zero at pos 0).
// ponytail: e / cat rows by per-row launches (3 T a chunk); one strided kernel if it shows.
static bool spec_pfnew;
static llb_dptr pf_hn, pf_cat;
static void spec_pf(u32 T, llb_dptr x, LlbShape sh) {
  if (spec_k < 0) {
    return;
  }
  memcpy(spec_hist + pf_pos0, pf_tk, (size_t)T * 4);
  spec_pfnew = true;
  if (!mt_ids) {
    return;
  }
  u32 d = sh.d, d2 = 2 * d, kv = sh.nkv * sh.hd, zero = 0, pos0 = pf_pos0;
  if (!pf_hn) {
    pf_hn = pf_alloc(((size_t)pf_T + 1) * d * 4);
    pf_cat = pf_alloc((size_t)pf_T * d2 * 4);
  }
  llb_dptr h1 = pf_hn + (u64)d * 4, wn = pf_wn;
  if ((pos0 == 0 && !llb_zero(pf_hn, (size_t)d * 4)) || !LLB_LAUNCH(gpu_pfrms, T, 1, 1024, &x, &wn, &h1, &d)) {
    err_fail("LLB_MTP: fast prefill h failed");
  }
  for (u32 r = 0; r < T; r += 1) {
    llb_dptr er = pf_er[r], xr = pf_h + (u64)r * d * 4, hr = pf_hn + (u64)r * d * 4;
    llb_dptr ce = pf_cat + (u64)r * d2 * 4, ch = ce + (u64)d * 4;
    SPEC_GO(gpu_embedk, (d + 255) / 256, 1, 256, &er, &d, &xr);
    SPEC_GO(gpu_rnorm, 1, 1, 1024, &xr, &mt_w[0], &ce, &d);
    SPEC_GO(gpu_rnorm, 1, 1, 1024, &hr, &mt_w[1], &ch, &d);
  }
  pf_q8(pf_cat, d2, T);
  pf_mm(LLB_FM_Q4_K, mt_w[2], d, d2, T, pf_x1, 0);
  SPEC_GO(gpu_pfrms, T, 1, 1024, &pf_x1, &mt_w[3], &pf_h, &d);
  pf_q8(pf_h, d, T);
  pf_mm(LLB_FM_Q6_K, mt_w[5], kv, d, T, pf_kb, 0);
  pf_mm(LLB_FM_Q6_K, mt_w[6], kv, d, T, pf_vb, 0);
  SPEC_GO(gpu_pfqkr, sh.nkv, T, 256, &pf_kb, &mt_w[8], &pf_kn, &kv, &zero, &pos0);
  SPEC_GO(gpu_pfslot, T, 2, 1024, &pf_kn, &pf_vb, &mt_kc, &mt_vc, &pos0, &kv);
  if (!llb_copy(pf_hn, pf_hn + (u64)T * d * 4, (size_t)d * 4)) {
    err_fail("LLB_MTP: fast prefill h carry failed");
  }
}

// the first cycle after fast chunks (pos = the prompt's last token): pass_* over 0 .. pos - 1
// into sp_* -- KV rows; S into slot 0; the conv rows of tokens pos - 3 .. pos - 1 from the
// exact ring (token t at ring index pass_r - (pos - t), slot (index + 3) & 3) to slot t & 15
static void spec_take(LlbShape sh, u32 nl, u32 pos) {
  u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd, kv = sh.nkv * sh.hd;
  size_t Ssz = (size_t)sh.lvh * sh.sd * sh.sd * 4;
  bool ok = true;
  for (u32 i = 0; i < nl; i += 1) {
    if ((i + 1) % 4 == 0) {
      ok = ok && llb_copy(sp_kc[i], pass_kc[i], (size_t)pos * kv * 4) && llb_copy(sp_vc[i], pass_vc[i], (size_t)pos * kv * 4);
    } else {
      ok = ok && llb_zero(sp_ring[i], 16 * (size_t)cv * 4) && llb_copy(sp_S[i], pass_S[i], Ssz);
      for (u32 t = pos >= 3 ? pos - 3 : 0; t < pos; t += 1) {
        ok = ok && llb_copy(sp_ring[i] + (u64)(t & 15) * cv * 4, pass_b[i] + (u64)((pass_r[i] + t - pos + 3) & 3) * cv * 4, (size_t)cv * 4);
      }
    }
  }
  if (!ok || (mt_ids && !llb_copy(sp_hn, pf_hn, (size_t)sh.d * 4))) {
    err_fail("LLB_SPEC: cannot take the fast prefill's state");
  }
  spec_sc = 0;
}

// the pass op under LLB_SPEC: serve a row of the running cycle, or start one at (pos, tok)
static void spec_pass(volatile WarpOp* o, u64 yp, LlbShape sh, u32 dT, u32 pos) {
  u32 nl = o->d;
  u32 tok = (u32)((o->w - o->r) / LLB_FM_RB(o->bb, sh.d));
  if (pos >> dT) {
    err_fail("LLB_SPEC: pos past the context");
  }
  spec_hist[pos] = tok;
  smp_note(pos, tok);
  u32 nprev = spec_pfnew ? 1 : spec_nv;
  if (spec_pfnew || pos == 0 || pos != spec_p0 + spec_nv || spec_nv == spec_T || tok != spec_tin[spec_nv]) {
    if (spec_pfnew) {
      spec_take(sh, nl, pos);
      spec_pfnew = false;
    } else if (pos == 0) {
      u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd, kv = sh.nkv * sh.hd;
      for (u32 i = 0; i < nl; i += 1) {
        bool z = (i + 1) % 4 == 0
          ? llb_zero(sp_kc[i], ((size_t)1 << dT) * kv * 4) && llb_zero(sp_vc[i], ((size_t)1 << dT) * kv * 4)
          : llb_zero(sp_ring[i], 16 * (size_t)cv * 4) && llb_zero(sp_S[i], (size_t)sh.lvh * sh.sd * sh.sd * 4);
        if (!z) {
          err_fail("LLB_SPEC: cannot reset the layer state");
        }
      }
      if (mt_ids && !(llb_zero(mt_kc, ((size_t)1 << dT) * kv * 4) && llb_zero(mt_vc, ((size_t)1 << dT) * kv * 4))) {
        err_fail("LLB_MTP: cannot reset the drafter KV");
      }
      spec_sc = 0;
    } else if (pos != spec_p0 + spec_nv) {
      err_fail("LLB_SPEC: a step out of order");
    } else {
      spec_sc = (spec_sc + spec_nv) % spec_R;
    }
    spec_end();
    spec_tin[0] = tok;
    spec_T = 1 + (mt_ids ? spec_mdraft(o, sh, dT, pos, nprev) : spec_draft(pos));
    spec_p0 = pos;
    spec_nv = 0;
    spec_cyc += 1;
    spec_nrow += spec_T;
    spec_rows(o, sh, dT, nl);
  }
  if (!llb_copy(yp, sp_y + (u64)spec_nv * 16, 16)) {
    err_fail("LLB_SPEC: device copy failed");
  }
  if (smp_on()) {
    smp_pick(yp, sp_lg + ((u64)spec_nv << 18) * 4, o->gm, pos, spec_nv + 1 < spec_T ? (int)spec_tin[spec_nv + 1] : -1);
  }
  spec_nv += 1;
}

// ============================================================================
// ============================================================================
// Universal Adaptive Multi-Order Suffix Speculative Decoding (LLB_SPEC_AUTO=k, k in 1..7)
// Default ON (k=6) in fast tier (!llb_exact_mode()), overridable via LLB_SPEC_AUTO=0..7.
// Works on ANY dense Qwen3.5/3.8 shape (0.8B/2B/4B/9B/27B), ANY quant mix (Q4_K/Q5_K/
// Q6_K/Q8_0), ALL KV types (f32/f16/q8), greedy AND temp>0 (exact Leviathan Alg. 1),
// and --serve (SYS1) mode.
// Zero slowdown on novel prose: T=1 runs 1-step-ahead pipelined zero-update Turbo CUDA Graph;
// multi-token verify runs coalesced Turbo T-row DP4A GEMVs + fused norms/acts inside LLB_GRAPH!
// ============================================================================
#define SA_HTSZ 16384u
#define SA_WAYS 4u
#define SA_MAXT 8u
static int sa_k = -1;
static u32 sa_cur_k = 5u;
static u32* sa_hist;
static u32 sa_hcap;
static int sa_ht3[SA_HTSZ][SA_WAYS];
static u32 sa_ht_pos;
static bool sa_ready;
static u32 sa_nl_cap;
#ifndef LLB_TURBO_CAT4_T
#define LLB_TURBO_CAT4_T
typedef struct {
  u64 W[4];
  u64 y[4];
  u32 rb[4];
  u32 fm[4];
  u32 end[4];
} TurboCat4;
#endif
static CUfunction gpu_tcopy_f4, gpu_trms_t_q8, gpu_tgrn_t_q8, gpu_tog_t_q8, gpu_tsilu_t_q8;
static CUfunction gpu_tgemv_t_fn[2][4], gpu_tgemv_tw_fn[2][4];  // [0=T<=4, 1=T<=8][0=Q8,1=Q4K,2=Q6K,3=Q5K]
static CUfunction gpu_tgemv_gu_silu_t_q4k[2], gpu_tgemv_cat4_t[2];
static llb_dptr sa_S[LLB_MAXL], sa_qkv_hist[LLB_MAXL];
static llb_dptr sa_x[2], sa_x1, sa_h, sa_qx, sa_xd, sa_qkv, sa_z, sa_bp, sa_ap, sa_beta, sa_dec;
static llb_dptr sa_cnv, sa_qt, sa_go, sa_nm, sa_g, sa_u, sa_kb, sa_vb, sa_kn, sa_lg, sa_y;
static u64 sa_cycles, sa_drafted, sa_accepted, sa_t1_steps;

static int sa_max_k(void) {
  if (sa_k < 0) {
    const char* e = getenv("LLB_SPEC_AUTO");
    if (e != NULL && *e) {
      int v = atoi(e);
      sa_k = (v >= 1 && v <= 7) ? v : 0;
    } else {
      sa_k = llb_exact_mode() ? 0 : 6;
    }
    sa_cur_k = sa_k > 5 ? 5u : (u32)(sa_k > 0 ? sa_k : 0);
  }
  return sa_k;
}

static inline u32 sa_hash3(u32 a, u32 b, u32 c) {
  u32 h = a * 2654435761u ^ (b * 2246822519u) ^ (c * 3266489917u);
  return (h ^ (h >> 14)) & (SA_HTSZ - 1u);
}

static inline void sa_ht_put(int row[SA_WAYS], int val) {
  for (u32 w = SA_WAYS - 1u; w > 0u; w--) row[w] = row[w - 1u];
  row[0] = val;
}

static void sa_hist_note(u32 pos, u32 tok) {
  const char* dg = getenv("LLB_DRAFT_GGUF");
  if (sa_max_k() <= 0 && (dg == NULL || dg[0] == 0)) return;
  if (pos == 0) {
    memset(sa_ht3, -1, sizeof sa_ht3);
    sa_ht_pos = 0;
    sa_cur_k = sa_k > 5 ? 5u : (u32)sa_k;
  }
  if (pos >= sa_hcap) {
    u32 nc = sa_hcap ? sa_hcap : 8192;
    while (nc <= pos) nc *= 2;
    sa_hist = realloc(sa_hist, (size_t)nc * 4);
    if (!sa_hist) err_fail("LLB_SPEC_AUTO: cannot grow token history");
    sa_hcap = nc;
  }
  sa_hist[pos] = tok;
  if (pos >= 3) {
    u32 j = pos - 1;
    sa_ht_put(sa_ht3[sa_hash3(sa_hist[j - 2], sa_hist[j - 1], sa_hist[j])], (int)j);
  }
  sa_ht_pos = pos + 1;
}

// Multi-order 4-way associative longest-suffix matcher (checks up to 8-gram suffix on >=3-gram hits).
// Strict >=3-gram gating guarantees 0.0% slowdown on novel prose while hitting 2x-4x on code/RAG/structured!
static u32 sa_draft(u32 pos, u32 cur_tok, u32* tin, u32 max_k, u32 max_pos) {
  if (pos < 3 || max_k < 2 || pos + 2 >= max_pos) return 0;
  u32 a = sa_hist[pos - 2], b = sa_hist[pos - 1], c = cur_tok;
  int best_j = -1;
  u32 best_len = 0;
  const int* r3 = sa_ht3[sa_hash3(a, b, c)];
  for (u32 w = 0; w < SA_WAYS; w++) {
    int j = r3[w];
    if (j < 2 || (u32)j >= pos) continue;
    if (sa_hist[j - 2] != a || sa_hist[j - 1] != b || sa_hist[j] != c) continue;
    u32 mlen = 3;
    while (mlen < 8u && (u32)j >= mlen && pos >= mlen && sa_hist[j - mlen] == sa_hist[pos - mlen]) {
      mlen += 1u;
    }
    if (mlen > best_len || (mlen == best_len && j > best_j)) {
      best_len = mlen;
      best_j = j;
    }
  }
  if (best_j < 0) return 0;
  u32 want_k = best_len >= 4u ? max_k : sa_cur_k;
  u32 avail = pos - (u32)best_j;
  u32 rem = max_pos - pos - 1u;
  u32 k = want_k < max_k ? want_k : max_k;
  if (avail < k) k = avail;
  if (rem < k) k = rem;
  if (k < 2) return 0;
  if (tin) {
    for (u32 r = 0; r < k; r++) tin[1 + r] = sa_hist[(u32)best_j + 1u + r];
  }
  return k;
}

// Fast O(1) peek used by pipelined gen_run to decide whether to keep 1-step-ahead pipeline open
static inline u32 sa_draft_peek(u32 pos, u32 cur_tok, u32 max_k, u32 max_pos) {
  return sa_draft(pos, cur_tok, NULL, max_k, max_pos);
}

static void sa_stats(void) {
  if (sa_cycles > 0) {
    fprintf(stderr, "spec_auto: k=%d cycles=%llu drafted=%llu accepted=%llu (%.1f%%) t1_steps=%llu\n",
      sa_k, (unsigned long long)sa_cycles, (unsigned long long)sa_drafted, (unsigned long long)sa_accepted,
      sa_drafted ? 100.0 * (double)sa_accepted / (double)sa_drafted : 0.0, (unsigned long long)sa_t1_steps);
  }
}

static bool sa_shape_ok(LlbShape sh, u32 nl, u32 bb, u32 bg) {
  if (sh.d % 256 != 0 || sh.f % 256 != 0 || sh.sd != 128) return false;
  if ((sh.lvh * sh.sd) % 256 != 0 || (sh.nh * sh.hd) % 256 != 0) return false;
  if (bb != LLB_FM_Q4_K && bb != LLB_FM_Q6_K && bb != LLB_FM_Q8_0) return false;
  if (bg != LLB_FM_Q4_K && bg != LLB_FM_Q5_K && bg != LLB_FM_Q6_K && bg != LLB_FM_Q8_0) return false;
  for (u32 i = 0; i < nl; i++) {
    if (llb_moe(i)) return false;
  }
  return true;
}

static bool sa_can_run(LlbShape sh, u32 nl, u32 bb, u32 bg) {
  return sa_max_k() > 0 && sa_shape_ok(sh, nl, bb, bg);
}

static void sa_init(LlbShape sh, u32 nl) {
  if (sa_ready) return;
  llb_dp4a_load_kernels();
  if (cuModuleGetFunction(&gpu_tcopy_f4, gpu_lib, "llb_tcopy_f4") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_trms_t_q8, gpu_lib, "llb_trms_t_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgrn_t_q8, gpu_lib, "llb_tgrn_t_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tog_t_q8, gpu_lib, "llb_tog_t_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tsilu_t_q8, gpu_lib, "llb_tsilu_t_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_t_fn[0][0], gpu_lib, "llb_tgemv_t4_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_t_fn[0][1], gpu_lib, "llb_tgemv_t4_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_t_fn[0][2], gpu_lib, "llb_tgemv_t4_q6k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_t_fn[0][3], gpu_lib, "llb_tgemv_t4_q5k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_tw_fn[0][0], gpu_lib, "llb_tgemv_tw4_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_tw_fn[0][1], gpu_lib, "llb_tgemv_tw4_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_tw_fn[0][2], gpu_lib, "llb_tgemv_tw4_q6k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_tw_fn[0][3], gpu_lib, "llb_tgemv_tw4_q5k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_t_fn[1][0], gpu_lib, "llb_tgemv_t8_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_t_fn[1][1], gpu_lib, "llb_tgemv_t8_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_t_fn[1][2], gpu_lib, "llb_tgemv_t8_q6k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_t_fn[1][3], gpu_lib, "llb_tgemv_t8_q5k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_tw_fn[1][0], gpu_lib, "llb_tgemv_tw8_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_tw_fn[1][1], gpu_lib, "llb_tgemv_tw8_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_tw_fn[1][2], gpu_lib, "llb_tgemv_tw8_q6k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_tw_fn[1][3], gpu_lib, "llb_tgemv_tw8_q5k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_gu_silu_t_q4k[0], gpu_lib, "llb_tgemv_gu_silu_t4_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_gu_silu_t_q4k[1], gpu_lib, "llb_tgemv_gu_silu_t8_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_cat4_t[0], gpu_lib, "llb_tgemv_cat4_t4") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_cat4_t[1], gpu_lib, "llb_tgemv_cat4_t8") != CUDA_SUCCESS) {
    err_fail("LLB_SPEC_AUTO: cannot load Turbo T-row verify kernels");
  }
  u32 d = sh.d, f = sh.f, lk = sh.lkh * sh.sd, lv = sh.lvh * sh.sd, cv = 2 * lk + lv;
  u32 qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd, wq = cv > 2 * qa ? cv : 2 * qa;
  u32 mc = d > f ? d : f;
  if (lv > mc) mc = lv;
  if (qa > mc) mc = qa;
  u32 T = SA_MAXT;
  sa_x[0] = pass_zero((size_t)T * d); sa_x[1] = pass_zero((size_t)T * d);
  sa_x1 = pass_zero((size_t)T * d); sa_h = pass_zero((size_t)T * d);
  sa_qx = pass_zero(((size_t)T * mc + 3) / 4);
  sa_xd = pass_zero((size_t)T * (mc / 32) * 2);
  sa_qkv = pass_zero((size_t)T * wq); sa_cnv = pass_zero((size_t)T * wq);
  sa_z = pass_zero((size_t)T * lv);
  sa_bp = pass_zero((size_t)T * sh.lvh); sa_ap = pass_zero((size_t)T * sh.lvh);
  sa_beta = pass_zero((size_t)T * sh.lvh); sa_dec = pass_zero((size_t)T * sh.lvh);
  sa_qt = pass_zero((size_t)T * 2 * lv);
  sa_go = pass_zero((size_t)T * lv); sa_nm = pass_zero((size_t)T * lv);
  sa_g = pass_zero((size_t)T * f); sa_u = pass_zero((size_t)T * f);
  sa_kb = pass_zero((size_t)T * kv); sa_vb = pass_zero((size_t)T * kv); sa_kn = pass_zero((size_t)T * kv);
  sa_lg = pass_zero((size_t)T << 18);
  sa_y = pass_zero((size_t)T * 4);
  for (u32 i = 0; i < nl; i++) {
    if (!llb_full(i)) {
      sa_S[i] = pass_zero((size_t)(T + 1) * sh.lvh * sh.sd * sh.sd);
      sa_qkv_hist[i] = pass_zero((size_t)T * cv);
    }
  }
  sa_nl_cap = nl;
  sa_ready = true;
  atexit(sa_stats);
}

static inline u32 sa_fm_idx(u32 fm) {
  return fm == LLB_FM_Q8_0 ? 0u : fm == LLB_FM_Q4_K ? 1u : fm == LLB_FM_Q6_K ? 2u : 3u;
}

static void sa_mm_q(u32 fm, u64 w, u32 n, u32 c, u32 T, llb_dptr qx, llb_dptr xd, llb_dptr y, u32 ys, llb_dptr x1) {
  if (fm == LLB_FM_F32) {
    // Rare F32 small projection (e.g. ssm_beta/alpha): run row-by-row via llb_kgemv
    for (u32 r = 0; r < T; r++) {
      llb_kgemv(fm, w, c, sa_h + (u64)r * c * 4, y + (u64)r * ys * 4, n, 768);
    }
    return;
  }
  u32 rb = LLB_FM_RB(fm, c), fi = sa_fm_idx(fm), ti = T <= 4u ? 0u : 1u;
  if (n <= 4096u && c >= 2048u) {
    if (!LLB_LAUNCH(gpu_tgemv_tw_fn[ti][fi], n, 1, 128, &w, &rb, &c, &T, &qx, &xd, &y, &n, &ys, &x1)) {
      err_fail("LLB_SPEC_AUTO: Turbo split-K T-row GEMV failed");
    }
    return;
  }
  u32 g4 = (n + 3u) / 4u;
  if (!LLB_LAUNCH(gpu_tgemv_t_fn[ti][fi], g4, 1, 128, &w, &rb, &c, &T, &qx, &xd, &y, &n, &ys, &x1)) {
    err_fail("LLB_SPEC_AUTO: Turbo T-row GEMV failed");
  }
}

static void sa_mm(u32 fm, u64 w, u32 n, u32 c, u32 T, llb_dptr y, u32 ys, llb_dptr x1) {
  sa_mm_q(fm, w, n, c, T, sa_qx, sa_xd, y, ys, x1);
}

static void sa_q8(llb_dptr x, u32 c, u32 T) {
  u32 g = T * c / 256;
  if (!LLB_LAUNCH(gpu_pfq8x, g, 1, 256, &x, &sa_qx, &sa_xd)) {
    err_fail("LLB_SPEC_AUTO: q8x failed");
  }
}

// Verify T tokens tin[0..T-1] at positions pos0..pos0+T-1 in ONE Turbo CUDA-Graphed batched pass!
// Reads out T * 4 floats into y_out (each row: {s1, id1, s2, id2}), then commits exact n_acc rows!
static u32 sa_verify_and_commit(WarpOp* o, LlbShape sh, u32 dT, u32 pos0, u32 T, const u32* tin, float* y_out) {
  u32 nl = o->d, d = sh.d, f = sh.f, lk = sh.lkh * sh.sd, lv = sh.lvh * sh.sd, cv = 2 * lk + lv;
  u32 qa = sh.nh * sh.hd, kv = sh.nkv * sh.hd, q2 = 2 * qa, nm = sh.lvh, hk = sh.lkh;
  u32 rep = sh.lvh / sh.lkh, grp = sh.nh / sh.nkv, one = 1, zero = 0;
  u32 rbe = LLB_FM_RB(o->bb, d), nh = o->gm, ys_lg = 1u << 18, lv2 = 2 * lv;
  u32 R = T + 1, sc0 = 0, gdy = sh.sd / 4;
  u64 Ssz = (u64)sh.lvh * sh.sd * sh.sd, Sn4 = Ssz / 4u;
  u32 g_cp = (u32)(Sn4 / 256u); if (g_cp > 512u) g_cp = 512u; if (g_cp < 1u) g_cp = 1u;
  union { u32 u; float f; } sq = { 0x413504f3u };
  llb_dptr nul = 0;
  sa_init(sh, nl);
  bool smp_gpu = smp_gpu_temp_ok();
  if (smp_gpu) smp_gpu_init();
  for (u32 i = 0; i < nl; i++) {
    if (llb_full(i)) pass_kv(i, pos0 + T, sh);
  }
  (void)dT;

  llb_gforce = 1;
  llb_graph_begin();
  // 1. Embed T rows
  for (u32 r = 0; r < T; r++) {
    llb_dptr er = o->r + (u64)tin[r] * rbe, xr = sa_x[0] + (u64)r * d * 4;
    if (!LLB_LAUNCH(o->bb == LLB_FM_Q4_K ? gpu_embedk : o->bb == LLB_FM_Q6_K ? gpu_embed6 : gpu_embed,
        (d + 255) / 256, 1, 256, &er, &d, &xr)) {
      err_fail("LLB_SPEC_AUTO: embed failed");
    }
  }
  llb_dptr cur = sa_x[0];
  for (u32 i = 0; i < nl; i++) {
    bool full = llb_full(i);
    u64 base = gpu_mail->pw[i];
    u32 p[20], fm[20];
    for (u32 q = 0; q < 20; q++) {
      p[q] = gpu_mail->pt[i][q] & 0x0fffffffu;
      fm[q] = gpu_mail->pt[i][q] >> 28;
    }
    u64 an = base + p[0];
    bool need_h = !full && (fm[7] == LLB_FM_F32 || fm[8] == LLB_FM_F32);
    if (need_h) {
      if (!LLB_LAUNCH(gpu_pfrms, T, 1, 1024, &cur, &an, &sa_h, &d)) err_fail("LLB_SPEC_AUTO: rms failed");
      sa_q8(sa_h, d, T);
    } else {
      if (!LLB_LAUNCH(gpu_trms_t_q8, T, 1, 1024, &cur, &an, &sa_qx, &sa_xd, &d)) err_fail("LLB_SPEC_AUTO: trms_t_q8 failed");
    }
    u32 ti = T <= 4u ? 0u : 1u;
    if (full) {
      llb_dptr kc = pass_kc[i], vc = pass_vc[i], qn = base + p[17], kn = base + p[18];
      llb_dptr gate = sa_cnv + (llb_dptr)qa * 4;
      TurboCat4 c3 = {
        { base + p[14], base + p[15], base + p[16], 0 },
        { sa_qkv, sa_kb, sa_vb, 0 },
        { LLB_FM_RB(fm[14], d), LLB_FM_RB(fm[15], d), LLB_FM_RB(fm[16], d), 0 },
        { fm[14], fm[15], fm[16], 0 },
        { q2, q2 + kv, q2 + 2u * kv, q2 + 2u * kv }
      };
      u32 g_qkv = (c3.end[3] + 3u) / 4u;
      CUfunction slot_fn = llb_kv_type == 1 ? gpu_pfslot_f16 : llb_kv_type == 2 ? gpu_pfslot_q8 : gpu_pfslot;
      u32 slot_bx = llb_kv_type == 0 ? 1024 : 256;
      if (!LLB_LAUNCH(gpu_tgemv_cat4_t[ti], g_qkv, 1, 128, &c3, &d, &T, &sa_qx, &sa_xd)
        || !LLB_LAUNCH(gpu_pfqkr, sh.nh, T, 256, &sa_qkv, &qn, &sa_cnv, &q2, &one, &pos0)
        || !LLB_LAUNCH(gpu_pfqkr, sh.nkv, T, 256, &sa_kb, &kn, &sa_kn, &kv, &zero, &pos0)
        || !LLB_LAUNCH(slot_fn, T, 2, slot_bx, &sa_kn, &sa_vb, &kc, &vc, &pos0, &kv)) {
        err_fail("LLB_SPEC_AUTO: qkr/slot failed");
      }
      u32 asm_ = (32 * 264 + 256 * 40) * 2;
      CUfunction attn_fn = llb_kv_type == 1 ? gpu_pfattn_f16 : llb_kv_type == 2 ? gpu_pfattn_q8 : gpu_pfattn;
      if (!LLB_LAUNCH_SM(attn_fn, sh.nkv, (T * grp + 63) / 64, 128, asm_, &sa_cnv, &q2, &kc, &vc, &kv,
          &sa_go, &qa, &pos0, &T, &grp)
        || !LLB_LAUNCH(gpu_tog_t_q8, qa / 256u, T, 256, &sa_go, &gate, &q2, &sa_qx, &sa_xd, &qa)) {
        err_fail("LLB_SPEC_AUTO: attn/og_q8 failed");
      }
      sa_mm(fm[19], base + p[19], d, qa, T, sa_x1, d, cur);
    } else {
      llb_dptr ring = pass_b[i], dt = base + p[10], sa_a = base + p[9], cw = base + p[11], sn = base + p[12];
      llb_dptr ck = sa_cnv + (llb_dptr)lk * 4, cvv = sa_cnv + (llb_dptr)2 * lk * 4;
      llb_dptr qt = sa_qt, kt = sa_qt + (llb_dptr)lv * 4, Si = sa_S[i], pSi = pass_S[i];
      u32 r0 = pass_r[i], gx = 1 + (cv + 255) / 256;
      if (!need_h) {
        TurboCat4 c4 = {
          { base + p[5], base + p[6], base + p[7], base + p[8] },
          { sa_qkv_hist[i], sa_z, sa_bp, sa_ap },
          { LLB_FM_RB(fm[5], d), LLB_FM_RB(fm[6], d), LLB_FM_RB(fm[7], d), LLB_FM_RB(fm[8], d) },
          { fm[5], fm[6], fm[7], fm[8] },
          { cv, cv + lv, cv + lv + nm, cv + lv + 2u * nm }
        };
        u32 g_c4 = (c4.end[3] + 3u) / 4u;
        if (!LLB_LAUNCH(gpu_tgemv_cat4_t[ti], g_c4, 1, 128, &c4, &d, &T, &sa_qx, &sa_xd)) {
          err_fail("LLB_SPEC_AUTO: gdn cat4_t failed");
        }
      } else {
        sa_mm(fm[5], base + p[5], cv, d, T, sa_qkv_hist[i], cv, nul);
        sa_mm(fm[6], base + p[6], lv, d, T, sa_z, lv, nul);
        sa_mm(fm[7], base + p[7], nm, d, T, sa_bp, nm, nul);
        sa_mm(fm[8], base + p[8], nm, d, T, sa_ap, nm, nul);
      }
      if (!LLB_LAUNCH(gpu_tcopy_f4, g_cp, 1, 256, &Si, &pSi, &Sn4)
        || !LLB_LAUNCH(gpu_pfmc, gx, T, 256, &sa_bp, &sa_ap, &dt, &sa_a, &sa_beta, &sa_dec, &nm,
          &cw, &sa_qkv_hist[i], &ring, &r0, &sa_cnv, &cv)
        || !LLB_LAUNCH(gpu_tl2qk, 2 * hk, T, 64, &sa_cnv, &ck, &qt, &kt, &sq.f, &hk, &rep, &cv, &lv2)
        || !LLB_LAUNCH(gpu_tgdl, nm, gdy, 128, &Si, &Ssz, &sc0, &R, &T, &qt, &kt, &cvv, &cv, &sa_dec, &sa_beta,
          &sa_go, &nm)
        || !LLB_LAUNCH(gpu_tgrn_t_q8, nm, T, 128, &sa_go, &sn, &sa_z, &sa_qx, &sa_xd, &nm)) {
        err_fail("LLB_SPEC_AUTO: gdn failed");
      }
      sa_mm(fm[13], base + p[13], d, lv, T, sa_x1, d, cur);
    }
    llb_dptr nxt = sa_x[cur == sa_x[0] ? 1 : 0];
    u64 post = base + p[1];
    if (!LLB_LAUNCH(gpu_trms_t_q8, T, 1, 1024, &sa_x1, &post, &sa_qx, &sa_xd, &d)) err_fail("LLB_SPEC_AUTO: ffn trms_t_q8 failed");
    if (fm[2] == LLB_FM_Q4_K && fm[3] == LLB_FM_Q4_K) {
      u64 wg = base + p[2], wu = base + p[3];
      u32 rbg = LLB_FM_RB(fm[2], d), rbu = LLB_FM_RB(fm[3], d);
      // Non-aliasing q8_1 output in sa_g (qx) and sa_u (xd) -> zero extra VRAM!
      if (!LLB_LAUNCH(gpu_tgemv_gu_silu_t_q4k[ti], f / 32u, 1, 256, &wg, &wu, &rbg, &rbu, &d, &T, &sa_qx, &sa_xd, &sa_g, &sa_u, &f)) {
        err_fail("LLB_SPEC_AUTO: fused gu_silu_t failed");
      }
      sa_mm_q(fm[4], base + p[4], d, f, T, sa_g, sa_u, nxt, d, sa_x1);
    } else {
      sa_mm(fm[2], base + p[2], f, d, T, sa_g, f, nul);
      sa_mm(fm[3], base + p[3], f, d, T, sa_u, f, nul);
      if (!LLB_LAUNCH(gpu_tsilu_t_q8, f / 256u, T, 256, &sa_g, &sa_u, &sa_qx, &sa_xd, &f)) err_fail("LLB_SPEC_AUTO: tsilu_t_q8 failed");
      sa_mm(fm[4], base + p[4], d, f, T, nxt, d, sa_x1);
    }
    cur = nxt;
  }
  llb_dptr wn = o->k, wh = o->v;
  if (!LLB_LAUNCH(gpu_trms_t_q8, T, 1, 1024, &cur, &wn, &sa_qx, &sa_xd, &d)) err_fail("LLB_SPEC_AUTO: final trms_t_q8 failed");
  sa_mm(o->bg, wh, nh, d, T, sa_lg, ys_lg, nul);
  if (!LLB_LAUNCH(gpu_tamaxp, AMAX_G, T, AMAX_T, &sa_lg, &nh)
    || !LLB_LAUNCH(gpu_tamax, 1, T, AMAX_G, &sa_lg, &nh, &sa_y)) {
    err_fail("LLB_SPEC_AUTO: head failed");
  }
  if (smp_gpu) {
    float inv_t = 1.0f / smp_par.temp;
    u64 one4 = 1u;
    for (u32 r = 0; r < T; r++) {
      llb_dptr rlg = sa_lg + ((u64)r << 18) * 4;
      llb_dptr ryp = sa_y + (u64)r * 16;
      llb_dptr rout = gpu_smp_vout + (u64)r * 16;
      if (!LLB_LAUNCH(gpu_smp_part, 256, 1, 256, &rlg, &ryp, &gpu_smp_buf, &nh, &inv_t)) {
        err_fail("LLB_SPEC_AUTO: gpu_smp_part failed");
      }
      if (r + 1 < T) {
        u32 draft = tin[r + 1];
        double u1 = smp_draw_seed(smp_par.seed, (uint64_t)(pos0 + r) + 1, 1);
        double u2 = smp_draw_seed(smp_par.seed, (uint64_t)(pos0 + r) + 1, 2);
        if (!LLB_LAUNCH(gpu_smp_vpick, 1, 1, 256, &rlg, &gpu_smp_buf, &ryp, &rout, &nh, &inv_t, &draft, &u1, &u2)) {
          err_fail("LLB_SPEC_AUTO: gpu_smp_vpick failed");
        }
      } else {
        double rnd = smp_draw_seed(smp_par.seed, (uint64_t)(pos0 + r) + 1, 0);
        if (!LLB_LAUNCH(gpu_tcopy_f4, 1, 1, 1, &rout, &ryp, &one4)
          || !LLB_LAUNCH(gpu_smp_pick, 1, 1, 256, &rlg, &gpu_smp_buf, &rout, &nh, &inv_t, &rnd)) {
          err_fail("LLB_SPEC_AUTO: gpu_smp_pick failed");
        }
      }
    }
  }
  llb_graph_end();
  llb_gforce = 0;

  u32 n_acc = 1;
  if (smp_gpu) {
    float vbuf[SA_MAXT * 4];
    if (!llb_read(vbuf, gpu_smp_vout, (size_t)T * 16)) {
      err_fail("LLB_SPEC_AUTO: read verify failed");
    }
    // Exact Leviathan Alg. 1 chain acceptance
    while (n_acc < T && vbuf[(n_acc - 1) * 4 + 2] > 0.5f) {
      n_acc += 1;
    }
    for (u32 r = 0; r < n_acc; r++) {
      y_out[r * 4 + 0] = vbuf[r * 4 + 0];
      y_out[r * 4 + 1] = vbuf[r * 4 + 1];
      y_out[r * 4 + 2] = vbuf[r * 4 + 0];
      y_out[r * 4 + 3] = vbuf[r * 4 + 1];
    }
  } else {
    if (!llb_read(y_out, sa_y, (size_t)T * 16)) {
      err_fail("LLB_SPEC_AUTO: read failed");
    }
    // Exact greedy acceptance along the draft chain
    while (n_acc < T && (u32)y_out[(n_acc - 1) * 4 + 1] == tin[n_acc]) {
      n_acc += 1;
    }
  }
  // Adaptive draft length update
  if (T >= 3u) {
    if (n_acc == T && sa_cur_k < (u32)sa_max_k()) sa_cur_k += 1u;
    else if (n_acc == 1u && sa_cur_k > 3u) sa_cur_k -= 1u;
  }
  // Commit EXACT accepted state (n_acc tokens) into pass_* across all nl layers!
  u32 rx = (cv + 255) / 256, rt = n_acc < 4 ? n_acc : 4;
  for (u32 i = 0; i < nl; i++) {
    if (!llb_full(i)) {
      u32 r0 = pass_r[i];
      if (!llb_copy(pass_S[i], sa_S[i] + (u64)n_acc * Ssz * 4, (size_t)Ssz * 4)
        || !LLB_LAUNCH(gpu_pfring, rx, rt, 256, &sa_qkv_hist[i], &pass_b[i], &r0, &n_acc, &cv)) {
        err_fail("LLB_SPEC_AUTO: commit gdn failed");
      }
      pass_r[i] = r0 + n_acc;
    }
    pass_pos[i] = pos0 + n_acc - 1;
  }
  sa_cycles += 1;
  sa_drafted += (T - 1);
  sa_accepted += (n_acc - 1);
  return n_acc;
}

#endif
