// host/llb_draft_impl.h — Eureka v2 Small-Model Speculative Drafter (LLB_DRAFT_GGUF=<path>)
// Loads a small dense Qwen3.5 GGUF (e.g. Qwen3.5-0.8B-Q4_K_M.gguf, ~508 MB) into GPU VRAM
// and runs it via our exact Turbo v2 CUDA kernels + zero-update Device-Step CUDA Graphs (slots 8..15),
// feeding proposals directly into sa_verify_and_commit (100% lossless greedy & exact Leviathan temp>0!).
// Inlined into host/llb_host.c by tools/payload-host.patch.
#ifndef LLB_DRAFT_IMPL_H
#define LLB_DRAFT_IMPL_H

int llb_gg_load_draft(const char* path, uint32_t meta_out[16], uint64_t heads_out[4],
    uint64_t layer_base_out[64], uint32_t pt_out[64][20], uint8_t is_full_out[64],
    void** host_buf_out, size_t* bytes_out);

#define DR_SG_HEAD_BASE 8u   // slots 8..12: 5 FlashDecoding tiers with LM head
#define DR_SG_NOHD_BASE 13u  // slots 13..15: 3 FlashDecoding tiers without LM head (fast prompt sync)

static int  dr_state;  // 0 uninit, -1 off/failed, 1 ready
static u32  dr_nl, dr_vocab, dr_emb_fm, dr_out_fm, dr_cap;
static LlbShape dr_sh;
static u64  dr_emb_off, dr_norm_off, dr_out_off;
static u64  dr_lbase[64];
static u32  dr_pt[64][20];
static uint8_t dr_full[64];
static llb_dptr dr_w, dr_x[3], dr_blk, dr_q8b, dr_q8c, dr_atts, dr_logit, dr_y, dr_dev_step;
static llb_dptr dr_kc[64], dr_vc[64], dr_b[64], dr_S[64], dr_b_snap[64], dr_S_snap[64];
static float* dr_tok_pin;
static u32  dr_pos, dr_r, dr_max_k = 5u, dr_cur_k = 5u;
static u64  dr_cycles, dr_drafted, dr_accepted;

static void draft_stats(void) {
  if (dr_cycles > 0) {
    fprintf(stderr, "draft_spec: k_max=%u cycles=%llu drafted=%llu accepted=%llu (%.1f%%) tok/cycle=%.2f\n",
      dr_max_k, (unsigned long long)dr_cycles, (unsigned long long)dr_drafted, (unsigned long long)dr_accepted,
      dr_drafted ? 100.0 * (double)dr_accepted / (double)dr_drafted : 0.0,
      (double)(dr_accepted + dr_cycles) / (double)dr_cycles);
  }
}

static bool draft_enabled(void) {
  if (llb_exact_mode()) return false;
  const char* p = getenv("LLB_DRAFT_GGUF");
  return p != NULL && p[0] != 0;
}

static bool draft_init(u32 target_vocab, u32 target_cap) {
  if (dr_state != 0) return dr_state > 0;
  const char* path = getenv("LLB_DRAFT_GGUF");
  if (!path || !path[0] || llb_exact_mode()) { dr_state = -1; return false; }
  uint32_t meta[16];
  uint64_t heads[4];
  void* hbuf = NULL;
  size_t bytes = 0;
  if (llb_gg_load_draft(path, meta, heads, dr_lbase, dr_pt, dr_full, &hbuf, &bytes) != 0) {
    dr_state = -1;
    return false;
  }
  dr_nl = meta[0];
  dr_sh = (LlbShape){ meta[1], meta[2], meta[3], meta[4], meta[5], meta[6], meta[7], meta[8] };
  dr_vocab = meta[9]; dr_emb_fm = meta[10]; dr_out_fm = meta[11];
  dr_emb_off = heads[0]; dr_norm_off = heads[1]; dr_out_off = heads[2];

  u32 d = dr_sh.d, f = dr_sh.f, qa = dr_sh.nh * dr_sh.hd, kv = dr_sh.nkv * dr_sh.hd;
  u32 lv = dr_sh.lvh * dr_sh.sd, cv = 2u * dr_sh.lkh * dr_sh.sd + lv;
  bool ok = (dr_vocab == target_vocab) && (d % 256u == 0u) && (f % 256u == 0u)
    && (qa % 256u == 0u) && (lv % 256u == 0u) && (dr_sh.hd == 256u) && (dr_sh.sd == 128u)
    && (dr_sh.nh % dr_sh.nkv == 0u) && (dr_sh.nh / dr_sh.nkv <= 8u) && ((dr_sh.lvh & 1u) == 0u)
    && turbo_fm_ok(dr_out_fm)
    && (dr_emb_fm == LLB_FM_Q4_K || dr_emb_fm == LLB_FM_Q6_K || dr_emb_fm == LLB_FM_Q8_0);
  for (u32 i = 0; ok && i < dr_nl; i++) {
    u32* tw = dr_pt[i];
    ok = turbo_fm_ok(tw[2] >> 28) && turbo_fm_ok(tw[3] >> 28) && turbo_fm_ok(tw[4] >> 28);
    if (dr_full[i]) {
      ok = ok && turbo_fm_ok(tw[14] >> 28) && turbo_fm_ok(tw[15] >> 28)
        && turbo_fm_ok(tw[16] >> 28) && turbo_fm_ok(tw[19] >> 28);
    } else {
      ok = ok && turbo_fm_ok(tw[5] >> 28) && turbo_fm_ok(tw[6] >> 28)
        && turbo_fm_ok(tw[7] >> 28) && turbo_fm_ok(tw[8] >> 28) && turbo_fm_ok(tw[13] >> 28);
    }
  }
  if (!ok) {
    fprintf(stderr, "LLB_DRAFT_GGUF: incompatible draft model shape/vocab/quant (%s)\n", path);
    free(hbuf);
    dr_state = -1;
    return false;
  }

  turbo_load_kernels();
  dr_w = llb_alloc_zero(bytes);
  if (!dr_w || !llb_write(dr_w, hbuf, bytes)) {
    fprintf(stderr, "LLB_DRAFT_GGUF: cannot upload %.1f MiB to GPU\n", bytes / 1048576.0);
    free(hbuf);
    dr_state = -1;
    return false;
  }
  free(hbuf);

  dr_cap = target_cap < 8192u ? target_cap : 8192u;
  if (dr_cap < 512u) dr_cap = 512u;
  const char* dk_env = getenv("LLB_DRAFT_K");
  if (dk_env && dk_env[0]) {
    int v = atoi(dk_env);
    dr_max_k = (v >= 2 && v <= 7) ? (u32)v : 5u;
  } else {
    dr_max_k = 5u;
  }
  dr_cur_k = dr_max_k;

  u32 mc = d > f ? d : f;
  if (qa > mc) mc = qa;
  if (lv > mc) mc = lv;
  u64 blk_f = (u64)5u * lv + 4u * dr_sh.lvh;
  u64 full_f = (u64)5u * qa + 2u * kv;
  if (full_f > blk_f) blk_f = full_f;
  for (u32 b = 0; b < 3u; b++) dr_x[b] = llb_alloc_zero((size_t)d * 4u);
  dr_blk = llb_alloc_zero((size_t)blk_f * 4u);
  dr_q8b = llb_alloc_zero((size_t)mc + (size_t)(mc / 32u) * 8u + 256u);
  dr_q8c = llb_alloc_zero((size_t)f + (size_t)(f / 32u) * 8u + 256u);
  dr_atts = llb_alloc_zero((size_t)dr_sh.nh * 256u * 260u * 4u);
  size_t logit_n = dr_vocab + 4u * AMAX_G;
  if (logit_n < (1u << 18)) logit_n = (1u << 18);  // llb_amax_part writes partials at z + (1<<18) - 4*AMAX_G!
  dr_logit = llb_alloc_zero(logit_n * 4u);
  dr_y = llb_alloc_zero(64u);
  dr_dev_step = llb_alloc_zero(64u);
  if (!dr_blk || !dr_q8b || !dr_q8c || !dr_atts || !dr_logit || !dr_y || !dr_dev_step
    || cuMemHostAlloc((void**)&dr_tok_pin, SA_MAXT * 16, 0) != CUDA_SUCCESS) {
    err_fail("LLB_DRAFT_GGUF: out of GPU memory for draft scratch");
  }
  size_t s_bytes = (size_t)dr_sh.lvh * 128u * 128u * 4u;
  size_t b_bytes = (size_t)4u * cv * 4u;
  size_t kv_bytes = (size_t)dr_cap * kv * 2u;  // FP16 KV
  for (u32 i = 0; i < dr_nl; i++) {
    if (dr_full[i]) {
      dr_kc[i] = llb_alloc_zero(kv_bytes);
      dr_vc[i] = llb_alloc_zero(kv_bytes);
      if (!dr_kc[i] || !dr_vc[i]) err_fail("LLB_DRAFT_GGUF: out of GPU memory for draft KV");
    } else {
      dr_b[i] = llb_alloc_zero(b_bytes);
      dr_S[i] = llb_alloc_zero(s_bytes);
      dr_b_snap[i] = llb_alloc_zero(b_bytes * SA_MAXT);
      dr_S_snap[i] = llb_alloc_zero(s_bytes * SA_MAXT);
      if (!dr_b[i] || !dr_S[i] || !dr_b_snap[i] || !dr_S_snap[i]) {
        err_fail("LLB_DRAFT_GGUF: out of GPU memory for draft GDN state");
      }
    }
  }
  dr_pos = 0; dr_r = 0;
  dr_state = 1;
  atexit(draft_stats);
  fprintf(stderr, "draft: loaded %s (%.1f MiB, d=%u f=%u nl=%u nh=%u/%u lvh=%u kv_cap=%u f16, k=%u)\n",
    path, bytes / 1048576.0, d, f, dr_nl, dr_sh.nh, dr_sh.nkv, dr_sh.lvh, dr_cap, dr_max_k);
  return true;
}

static void draft_reset(void) {
  u32 lv = dr_sh.lvh * dr_sh.sd, cv = 2u * dr_sh.lkh * dr_sh.sd + lv;
  size_t s_bytes = (size_t)dr_sh.lvh * 128u * 128u * 4u;
  size_t b_bytes = (size_t)4u * cv * 4u;
  for (u32 i = 0; i < dr_nl; i++) {
    if (!dr_full[i]) {
      if (cuMemsetD32Async(dr_b[i], 0, b_bytes / 4u, NULL) != CUDA_SUCCESS
        || cuMemsetD32Async(dr_S[i], 0, s_bytes / 4u, NULL) != CUDA_SUCCESS) {
        err_fail("LLB_DRAFT_GGUF: reset failed");
      }
    }
  }
  dr_pos = 0; dr_r = 0;
}

// Emit 1 draft step into current graph/stream using exact Turbo v2 kernels + device-step counter!
static void draft_emit_step(u32 fd_nc, bool with_head) {
  u32 d = dr_sh.d, f = dr_sh.f, nh = dr_sh.nh, nkv = dr_sh.nkv, grp = nh / nkv;
  u32 qa = nh * dr_sh.hd, kv = nkv * dr_sh.hd;
  u32 lkh = dr_sh.lkh, lvh = dr_sh.lvh, lk = lkh * dr_sh.sd, lv = lvh * dr_sh.sd, cv = 2u * lk + lv;
  u32 rep = lvh / lkh, gdy = dr_sh.sd / 4u, kvt_f16 = 1u, zero32 = 0u;
  llb_dptr dev_sp = dr_dev_step, nul = 0;

  llb_dptr qxb = dr_q8b;
  llb_dptr xdb_d  = (qxb + d  + 15u) & ~(llb_dptr)15u;
  llb_dptr xdb_lv = (qxb + lv + 15u) & ~(llb_dptr)15u;
  llb_dptr xdb_qa = (qxb + qa + 15u) & ~(llb_dptr)15u;
  llb_dptr qxc = dr_q8c;
  llb_dptr xdc_f  = (qxc + f  + 15u) & ~(llb_dptr)15u;

  llb_dptr zz   = dr_blk;
  llb_dptr bpre = zz + (u64)lv * 4u;
  llb_dptr apre = bpre + (u64)lvh * 4u;
  llb_dptr beta = apre + (u64)lvh * 4u;
  llb_dptr dec  = beta + (u64)lvh * 4u;
  llb_dptr vn   = dec + (u64)lvh * 4u;
  llb_dptr gout = vn + (u64)lv * 4u;
  llb_dptr qt   = gout + (u64)lv * 4u;
  llb_dptr kt   = qt + (u64)lv * 4u;

  llb_dptr qgn    = dr_blk;
  llb_dptr kb     = qgn + (u64)2u * qa * 4u;
  llb_dptr vb     = kb + (u64)kv * 4u;
  llb_dptr qg_out = vb + (u64)kv * 4u;
  llb_dptr gate   = qg_out + (u64)qa * 4u;

  u64 cur = dr_x[0], eb = dr_w + dr_emb_off, ty = dr_y;
  u32 rbe = LLB_FM_RB(dr_emb_fm, d), efm = dr_emb_fm;
  if (!LLB_LAUNCH(gpu_embt, (d + 255u) / 256u, 1, 256, &eb, &rbe, &efm, &ty, &d, &cur)) {
    err_fail("draft: embt launch failed");
  }
  float inv_sq = 0.08838834764831845f;
  u32 g_midconv = 1u + 2u * lkh + (lv + 127u) / 128u;
  u32 g_gu = f / 32u;
  u32 g_grp_idx = grp <= 4u ? 0u : (grp <= 6u ? 1u : 2u);

  for (u32 i = 0; i < dr_nl; i++) {
    u64 base = dr_w + dr_lbase[i];
    u32 p[20], fm[20];
    for (u32 fi = 0; fi < 20; fi++) {
      p[fi]  = dr_pt[i][fi] & 0x0fffffffu;
      fm[fi] = dr_pt[i][fi] >> 28;
    }
    u64 an = base + p[0];
    llb_dptr x1 = dr_x[2], nxt = dr_x[cur == dr_x[0] ? 1 : 0];
    if (!LLB_LAUNCH(gpu_trms_q8, 1, 1, 1024, &cur, &an, &qxb, &xdb_d, &d)) err_fail("draft: rms failed");
    if (dr_full[i]) {
      TurboCat4 c3 = {
        { base + p[14], base + p[15], base + p[16], 0 },
        { qgn, kb, vb, 0 },
        { LLB_FM_RB(fm[14], d), LLB_FM_RB(fm[15], d), LLB_FM_RB(fm[16], d), 0 },
        { fm[14], fm[15], fm[16], 0 },
        { 2u * qa, 2u * qa + kv, 2u * qa + 2u * kv, 2u * qa + 2u * kv }
      };
      u32 g_qkv = (c3.end[3] + 7u) / 8u;
      llb_dptr kc = dr_kc[i], vc = dr_vc[i], wqn = base + p[17], wkn = base + p[18];
      CUfunction tfd_fn = gpu_tfd_f16[g_grp_idx];
      if (!LLB_LAUNCH(gpu_tgemv_cat4, g_qkv, 1, 128, &c3, &d, &qxb, &xdb_d, &zero32, &zero32, &dev_sp)
        || !LLB_LAUNCH(gpu_tqkr_slot, nh + nkv, 1, 256, &qgn, &kb, &vb, &wqn, &wkn, &qg_out, &kc, &vc,
            &nh, &nkv, &kvt_f16, &zero32, &dev_sp)
        || !LLB_LAUNCH(tfd_fn, fd_nc, nkv, 128, &qg_out, &kc, &vc, &dr_atts, &gate, &qxb, &xdb_qa,
            &zero32, &dev_sp, &grp, &kv, &fd_nc)) {
        err_fail("draft: full attn failed");
      }
      if (fd_nc > 1u) {
        if (!LLB_LAUNCH(gpu_tfd_comb_og_q8, nh, 1, 256, &dr_atts, &gate, &qxb, &xdb_qa, &fd_nc)) {
          err_fail("draft: fd_comb failed");
        }
      }
      if (!turbo_launch_gemv1(fm[19], base + p[19], qa, qxb, xdb_qa, x1, d, cur)) err_fail("draft: attn_o failed");
    } else {
      llb_dptr ring = dr_b[i], S = dr_S[i];
      TurboCat4 c4 = {
        { base + p[5], base + p[6], base + p[7], base + p[8] },
        { ring, zz, bpre, apre },
        { LLB_FM_RB(fm[5], d), LLB_FM_RB(fm[6], d), LLB_FM_RB(fm[7], d), LLB_FM_RB(fm[8], d) },
        { fm[5], fm[6], fm[7], fm[8] },
        { cv, cv + lv, cv + lv + lvh, cv + lv + 2u * lvh }
      };
      u32 g_c4 = (c4.end[3] + 7u) / 8u;
      u64 sap = base + p[9], dtp = base + p[10], cw = base + p[11], sn = base + p[12], so = base + p[13];
      if (!LLB_LAUNCH(gpu_tgemv_cat4, g_c4, 1, 128, &c4, &d, &qxb, &xdb_d, &cv, &zero32, &dev_sp)
        || !LLB_LAUNCH(gpu_tmidconv_l2, g_midconv, 1, 128, &bpre, &apre, &dtp, &sap, &beta, &dec, &lvh,
            &cw, &ring, &zero32, &dev_sp, &qt, &kt, &vn, &inv_sq, &lkh, &rep, &cv)
        || !LLB_LAUNCH(gpu_turbo_gdl, lvh, gdy, 128, &S, &qt, &kt, &vn, &dec, &beta, &gout, &lvh)
        || !LLB_LAUNCH(gpu_tgrn_q8, lvh, 1, 128, &gout, &sn, &zz, &qxb, &xdb_lv, &lvh)
        || !turbo_launch_gemv1(fm[13], so, lv, qxb, xdb_lv, x1, d, cur)) {
        err_fail("draft: gdn failed");
      }
    }
    u64 post = base + p[1], wg = base + p[2], wu = base + p[3], wd = base + p[4];
    u32 rbg = LLB_FM_RB(fm[2], d), rbu = LLB_FM_RB(fm[3], d);
    bool gu_q4 = (fm[2] == LLB_FM_Q4_K && fm[3] == LLB_FM_Q4_K);
    if (!LLB_LAUNCH(gpu_trms_q8, 1, 1, 1024, &x1, &post, &qxb, &xdb_d, &d)
      || !(gu_q4
           ? LLB_LAUNCH(gpu_tgemv_gu_silu_q8_q4k, g_gu, 1, 256, &wg, &wu, &rbg, &rbu, &d, &qxb, &xdb_d, &qxc, &xdc_f, &f)
           : LLB_LAUNCH(gpu_tgemv_gu_silu_q8, g_gu, 1, 256, &wg, &wu, &rbg, &rbu, &fm[2], &fm[3], &d, &qxb, &xdb_d, &qxc, &xdc_f, &f))
      || !turbo_launch_gemv1(fm[4], wd, f, qxc, xdc_f, nxt, d, x1)) {
      err_fail("draft: ffn failed");
    }
    cur = nxt;
  }
  if (with_head) {
    u64 wn = dr_w + dr_norm_off, wo = dr_w + dr_out_off, lg = dr_logit, yp = dr_y;
    u32 nv = dr_vocab;
    if (!LLB_LAUNCH(gpu_trms_q8, 1, 1, 1024, &cur, &wn, &qxb, &xdb_d, &d)
      || !turbo_launch_gemv1(dr_out_fm, wo, d, qxb, xdb_d, lg, nv, nul)
      || !LLB_LAUNCH(gpu_amaxp, AMAX_G, 1, AMAX_T, &lg, &nv, &yp)
      || !LLB_LAUNCH(gpu_amax, 1, 1, AMAX_G, &lg, &nv, &yp)) {
      err_fail("draft: head/amax failed");
    }
  }
  if (!LLB_LAUNCH(gpu_tstep_inc, 1, 1, 1, &dev_sp)) err_fail("draft: step_inc failed");
}

static void draft_launch_graph(u32 pos, bool with_head) {
#ifdef LLB_BACKEND_CUDA_H
  u32 tier = turbo_fd_tier(pos);
  if (!with_head && tier > 2u) tier = 2u;  // slots 13..15 (NC = 1, 8, 32)
  u32 fd_nc = turbo_fd_nc(tier);
  u32 slot = with_head ? (DR_SG_HEAD_BASE + tier) : (DR_SG_NOHD_BASE + tier);
  u64 key = (dr_w ^ ((u64)slot << 56) ^ (with_head ? 0x55aau : 0xaa55u)) | 1ull;
  if (!llb_sgraph_hit(slot, key)) {
    llb_grec = 1; llb_gn = 0; llb_gb = 0;
    draft_emit_step(fd_nc, with_head);
    llb_grec = 0;
    llb_sgraph_build(slot, key, -1);
  }
  llb_sgraph_launch(slot);
#else
  (void)pos; (void)with_head;
#endif
}

static void draft_set_step(u32 pos, u32 r) {
  if (cuMemsetD32Async(dr_dev_step, pos, 1, NULL) != CUDA_SUCCESS
    || cuMemsetD32Async(dr_dev_step + 4u, r, 1, NULL) != CUDA_SUCCESS) {
    err_fail("draft: dev_step set failed");
  }
}

static void draft_set_tok(u32 tok) {
  union { float f; u32 u; } tf = { (float)tok };
  if (cuMemsetD32Async(dr_y + 4u, tf.u, 1, NULL) != CUDA_SUCCESS) {
    err_fail("draft: set_tok failed");
  }
}

static void draft_snap_save(u32 slot) {
  u32 lv = dr_sh.lvh * dr_sh.sd, cv = 2u * dr_sh.lkh * dr_sh.sd + lv;
  size_t s_bytes = (size_t)dr_sh.lvh * 128u * 128u * 4u;
  size_t b_bytes = (size_t)4u * cv * 4u;
  for (u32 i = 0; i < dr_nl; i++) {
    if (!dr_full[i]) {
      if (cuMemcpyDtoDAsync(dr_S_snap[i] + (u64)slot * s_bytes, dr_S[i], s_bytes, NULL) != CUDA_SUCCESS
        || cuMemcpyDtoDAsync(dr_b_snap[i] + (u64)slot * b_bytes, dr_b[i], b_bytes, NULL) != CUDA_SUCCESS) {
        err_fail("draft: snap save failed");
      }
    }
  }
}

static void draft_snap_restore(u32 slot) {
  u32 lv = dr_sh.lvh * dr_sh.sd, cv = 2u * dr_sh.lkh * dr_sh.sd + lv;
  size_t s_bytes = (size_t)dr_sh.lvh * 128u * 128u * 4u;
  size_t b_bytes = (size_t)4u * cv * 4u;
  for (u32 i = 0; i < dr_nl; i++) {
    if (!dr_full[i]) {
      if (cuMemcpyDtoDAsync(dr_S[i], dr_S_snap[i] + (u64)slot * s_bytes, s_bytes, NULL) != CUDA_SUCCESS
        || cuMemcpyDtoDAsync(dr_b[i], dr_b_snap[i] + (u64)slot * b_bytes, b_bytes, NULL) != CUDA_SUCCESS) {
        err_fail("draft: snap restore failed");
      }
    }
  }
}

// Synchronize draft model state up to pos (processing sa_hist[dr_pos .. pos - 1] via nohead CUDA Graph).
static u32 draft_sync_and_propose(u32 pos, u32 cur_tok, u32* tin, u32 max_k, u32 max_pos) {
  if (dr_state <= 0 || max_k < 2u || pos + 2u >= dr_cap || pos + 2u >= max_pos) return 0u;
  if (pos < dr_pos) draft_reset();
  if (pos > dr_pos && pos - dr_pos > 1024u) return 0u;  // skip draft catch-up on giant >1K prompts
  if (pos > dr_pos) {
    draft_set_step(dr_pos, dr_r);
    for (u32 p = dr_pos; p < pos; p++) {
      draft_set_tok(sa_hist[p]);
      draft_launch_graph(p, false);
    }
    dr_pos = pos;
    dr_r = pos;
  }
  u32 k = dr_cur_k < max_k ? dr_cur_k : max_k;
  if (pos + k >= dr_cap) k = dr_cap - pos - 1u;
  if (pos + k >= max_pos) k = max_pos - pos - 1u;
  if (k < 2u) return 0u;

  draft_set_step(dr_pos, dr_r);
  draft_set_tok(cur_tok);
  for (u32 m = 0; m < k; m++) {
    draft_launch_graph(pos + m, true);
    draft_snap_save(m);
    if (cuMemcpyDtoHAsync(dr_tok_pin + (size_t)m * 4u, dr_y, 16, NULL) != CUDA_SUCCESS) {
      err_fail("draft: read tok failed");
    }
  }
  if (cuCtxSynchronize() != CUDA_SUCCESS) err_fail("draft: sync failed");
  for (u32 m = 0; m < k; m++) {
    u32 id = (u32)dr_tok_pin[m * 4u + 1u];
    tin[1u + m] = id < dr_vocab ? id : 0u;
  }
  dr_pos = pos + k;
  dr_r = pos + k;
  return k;
}

static void draft_commit(u32 pos0, u32 k, u32 n_acc, u32 last_draft_tok) {
  if (n_acc <= k) {
    draft_snap_restore(n_acc - 1u);
    dr_pos = pos0 + n_acc;
    dr_r = pos0 + n_acc;
  } else {
    // All k drafts accepted + bonus token! Advance draft 1 nohead step on tin[k] at pos0 + k.
    draft_set_step(pos0 + k, pos0 + k);
    draft_set_tok(last_draft_tok);
    draft_launch_graph(pos0 + k, false);
    dr_pos = pos0 + k + 1u;
    dr_r = pos0 + k + 1u;
  }
  dr_cycles += 1;
  dr_drafted += k;
  dr_accepted += (n_acc - 1u);
  if (n_acc == k + 1u && dr_cur_k < dr_max_k) dr_cur_k += 1u;
  else if (n_acc <= 2u && dr_cur_k > 2u) dr_cur_k -= 1u;
}

#endif
