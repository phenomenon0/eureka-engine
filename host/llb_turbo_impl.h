// host/llb_turbo_impl.h — Eureka v2 Turbo Decode Path:
//   - Coalesced 16-lane/superblock single-plane q8_1 DP4A GEMVs (Q4_K/Q5_K/Q6_K/Q8_0, NROWS=2)
//   - Fused multi-tensor projections (GDN qkv+z+b+a & Full q+k+v in 1 launch)
//   - Fused Gate+Up+FP32 SiLU+q8_1 quantize (zero intermediate DRAM traffic)
//   - Fused RMSNorm+q8_1, midconv+l2norm_qk, gated_rmsnorm+q8_1, qkr+kv_slot (precomputed RoPE invf)
//   - Spill-free vectorized FlashDecoding (FP16 uint2 / Q8_0 dp4a) + fused output_gate+q8_1
//   - Zero-update device-step CUDA Graph replay (0 cuGraphExecKernelNodeSetParams/token!)
// Inlined into host/llb_host.c by tools/payload-host.patch.
#ifndef LLB_TURBO_IMPL_H
#define LLB_TURBO_IMPL_H

typedef struct {
  u64 W[4];
  u64 y[4];
  u32 rb[4];
  u32 fm[4];
  u32 end[4];
} TurboCat4;

static CUfunction gpu_tstep_inc, gpu_trms_q8, gpu_tgemv_cat4, gpu_tgemv_gu_silu_q8, gpu_tgemv_gu_silu_q8_q4k;
static CUfunction gpu_tgemv_1_fn[4], gpu_tgemv_1w_fn[4];  // 0=Q8_0, 1=Q4_K, 2=Q6_K, 3=Q5_K
static CUfunction gpu_tmidconv_l2, gpu_tgdl, gpu_tgrn_q8, gpu_tqkr_slot, gpu_tfd_comb_og_q8;
static CUfunction gpu_tfd_f16[3], gpu_tfd_q8[3];  // 0=g4, 1=g6, 2=g8
static llb_dptr gpu_dev_step;
static u32* turbo_dev_step_pin;
static bool turbo_loaded;
static int turbo_env = -1;
static int turbo_dev_graph_env = -1;

#define TURBO_TIERS 5

static bool llb_turbo_enabled(void) {
  if (llb_exact_mode()) return false;
  if (turbo_env < 0) {
    const char* e = getenv("LLB_TURBO");
    if (e != NULL && e[0] != 0) {
      turbo_env = atoi(e) != 0;
    } else {
      // Default ON in fast tier unless caller explicitly requested a legacy LLB_Q4_DP4A mode != 10
      const char* qd = getenv("LLB_Q4_DP4A");
      turbo_env = (qd == NULL || qd[0] == 0 || atoi(qd) == 10);
    }
  }
  return turbo_env != 0;
}

static bool llb_dev_graph_enabled(void) {
  if (turbo_dev_graph_env < 0) {
    const char* e = getenv("LLB_DEV_GRAPH");
    const char* g = getenv("LLB_GRAPH");
    turbo_dev_graph_env = (g != NULL && g[0] == '0') ? 0 : (e == NULL || atoi(e) != 0);
  }
  return turbo_dev_graph_env != 0;
}

static void turbo_upload_rope_invf(u32 rope_base_bits, u32 rope_dim, float yfac, u32 orig_ctx) {
  union { u32 u; float f; } rb = { rope_base_bits };
  u32 rh = rope_dim >> 1;
  if (rh > 128) rh = 128;
  float invf[128];
  memset(invf, 0, sizeof invf);
  for (u32 t = 0; t < rh; t += 1) {
    double freq = pow((double)rb.f, -(double)(2u * t) / (double)(2u * rh));
    if (yfac > 1.0f) {
      const double orig = (double)orig_ctx;
      const double wavelen = 6.283185307179586476925286766559 / freq;
      const double lo = orig;
      const double hi = orig * 0.03125;
      double gamma = wavelen < hi ? 1.0 : (wavelen > lo ? 0.0 : (orig / wavelen - 1.0) / 31.0);
      freq = freq * ((1.0 - gamma) / (double)yfac + gamma);
    }
    invf[t] = (float)freq;
  }
  CUdeviceptr gp;
  size_t gz;
  if (cuModuleGetGlobal(&gp, &gz, gpu_lib, "llb_rope_invf") == CUDA_SUCCESS && gz == sizeof invf) {
    if (!llb_write(gp, invf, sizeof invf)) {
      err_fail("turbo: cannot upload RoPE inv_freq table");
    }
  }
}

static void turbo_load_kernels(void) {
  if (turbo_loaded) return;
  if (cuModuleGetFunction(&gpu_tstep_inc, gpu_lib, "llb_tstep_inc") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_trms_q8, gpu_lib, "llb_trms_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_1_fn[0], gpu_lib, "llb_tgemv_1_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_1_fn[1], gpu_lib, "llb_tgemv_1_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_1_fn[2], gpu_lib, "llb_tgemv_1_q6k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_1_fn[3], gpu_lib, "llb_tgemv_1_q5k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_1w_fn[0], gpu_lib, "llb_tgemv_1w_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_1w_fn[1], gpu_lib, "llb_tgemv_1w_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_1w_fn[2], gpu_lib, "llb_tgemv_1w_q6k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_1w_fn[3], gpu_lib, "llb_tgemv_1w_q5k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_cat4, gpu_lib, "llb_tgemv_cat4") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_gu_silu_q8_q4k, gpu_lib, "llb_tgemv_gu_silu_q8_q4k") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgemv_gu_silu_q8, gpu_lib, "llb_tgemv_gu_silu_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tmidconv_l2, gpu_lib, "llb_tmidconv_l2") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgdl, gpu_lib, "llb_tgdl") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tgrn_q8, gpu_lib, "llb_tgrn_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tqkr_slot, gpu_lib, "llb_tqkr_slot") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tfd_comb_og_q8, gpu_lib, "llb_tfd_comb_og_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tfd_f16[0], gpu_lib, "llb_tfd_f16_g4") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tfd_f16[1], gpu_lib, "llb_tfd_f16_g6") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tfd_f16[2], gpu_lib, "llb_tfd_f16_g8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tfd_q8[0], gpu_lib, "llb_tfd_q8_g4") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tfd_q8[1], gpu_lib, "llb_tfd_q8_g6") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_tfd_q8[2], gpu_lib, "llb_tfd_q8_g8") != CUDA_SUCCESS) {
    err_fail("turbo: cannot load Eureka v2 Turbo CUDA kernels");
  }
  gpu_dev_step = llb_alloc_zero(64);
  if (!gpu_dev_step || cuMemHostAlloc((void**)&turbo_dev_step_pin, 16, 0) != CUDA_SUCCESS) {
    err_fail("turbo: cannot alloc dev_step");
  }
  turbo_loaded = true;
}

static inline u32 turbo_fm_idx(u32 fm) {
  return fm == LLB_FM_Q8_0 ? 0u : fm == LLB_FM_Q4_K ? 1u : fm == LLB_FM_Q6_K ? 2u : 3u;
}

static inline bool turbo_launch_gemv1(u32 fm, u64 W, u32 c, llb_dptr qx, llb_dptr xd, llb_dptr y, u32 n, llb_dptr x1) {
  u32 rb = LLB_FM_RB(fm, c), fi = turbo_fm_idx(fm);
  if (n <= 8192u && c >= 2048u) {
    return LLB_LAUNCH(gpu_tgemv_1w_fn[fi], (n + 1u) / 2u, 1, 128, &W, &rb, &c, &qx, &xd, &y, &n, &x1);
  }
  return LLB_LAUNCH(gpu_tgemv_1_fn[fi], (n + 7u) / 8u, 1, 128, &W, &rb, &c, &qx, &xd, &y, &n, &x1);
}

static inline bool turbo_fm_ok(u32 fm) {
  return fm == LLB_FM_Q8_0 || fm == LLB_FM_Q4_K || fm == LLB_FM_Q5_K || fm == LLB_FM_Q6_K;
}

static bool llb_turbo_can_run(LlbShape sh, u32 nl, u32 head_fm) {
  if (!llb_turbo_enabled()) return false;
  if (llb_dump || llb_hidden_path) return false;
  if (sh.d % 256 != 0 || sh.f % 256 != 0 || sh.hd != 256 || sh.sd != 128 || (sh.lvh & 1u) != 0u) return false;
  u32 qa = sh.nh * sh.hd, lv = sh.lvh * sh.sd;
  if (qa % 256 != 0 || lv % 256 != 0) return false;
  if (sh.nkv == 0 || (sh.nh % sh.nkv) != 0 || (sh.nh / sh.nkv) > 8) return false;
  if (!turbo_fm_ok(head_fm)) return false;
  for (u32 i = 0; i < nl; i += 1) {
    if (llb_moe(i)) return false;
    const volatile u32* tw = gpu_mail->pt[i];
    if (!turbo_fm_ok(tw[2] >> 28) || !turbo_fm_ok(tw[3] >> 28) || !turbo_fm_ok(tw[4] >> 28)) return false;
    if (llb_full(i)) {
      if (!turbo_fm_ok(tw[14] >> 28) || !turbo_fm_ok(tw[15] >> 28)
        || !turbo_fm_ok(tw[16] >> 28) || !turbo_fm_ok(tw[19] >> 28)) return false;
    } else {
      // Allow F32 ssm_beta/ssm_alpha (slots 7/8) via fallback or Q8/Q4/Q5/Q6 in cat4
      u32 fb = tw[7] >> 28, fa = tw[8] >> 28;
      if (!turbo_fm_ok(tw[5] >> 28) || !turbo_fm_ok(tw[6] >> 28) || !turbo_fm_ok(tw[13] >> 28)) return false;
      if ((!turbo_fm_ok(fb) && fb != LLB_FM_F32) || (!turbo_fm_ok(fa) && fa != LLB_FM_F32)) return false;
    }
  }
  return true;
}

// Tiered FlashDecoding NC schedule: stays constant across long runs so CUDA Graphs need 0 rebuilds!
static u32 turbo_fd_tier(u32 pos) {
  if (pos < 128u) return 0u;
  if (pos < 512u) return 1u;
  if (pos < 2048u) return 2u;
  if (pos < 8192u) return 3u;
  return 4u;
}
static u32 turbo_fd_nc(u32 tier) {
  static const u32 nc_tab[TURBO_TIERS] = { 1u, 8u, 32u, 64u, 128u };
  return nc_tab[tier < TURBO_TIERS ? tier : (TURBO_TIERS - 1u)];
}

// Emit one complete Turbo decode pass into the current recording/stream.
// When use_dev_step is true, every pos/r-dependent kernel reads gpu_dev_step on GPU (0 graph node updates!)
// and llb_tstep_inc advances gpu_dev_step[0..1] at the end of the graph.
static void turbo_pass_emit(WarpOp* o, u64 yp, u32 grid, LlbShape sh, u32 dT, u32 pos, bool dev, bool use_dev_step, u32 fd_nc) {
  turbo_load_kernels();
  u32 s = o->n, k = o->d;
  u32 d = sh.d, f = sh.f, nh = sh.nh, nkv = sh.nkv, grp = nh / nkv;
  u32 qa = nh * sh.hd, kv = nkv * sh.hd;
  u32 lkh = sh.lkh, lvh = sh.lvh, lk = lkh * sh.sd, lv = lvh * sh.sd, cv = 2 * lk + lv;
  u32 rep = lvh / lkh, gdy = sh.sd / 4;
  llb_dptr dev_sp = use_dev_step ? gpu_dev_step : (llb_dptr)0;
  llb_dptr nul = 0;

  // Scratch layout in gpu_blk (floats):
  //   GDN:  zz[lv], bpre[lvh], apre[lvh], beta[lvh], dec[lvh], vn[lv], gout[lv], qt[lv], kt[lv]
  //   Full: qgn[2*qa], kb[kv], vb[kv], qg_out[2*qa] (first qa = Q, second qa = gate), attn[qa]
  // Quantized buffers (non-aliasing!):
  //   Input activations (d or lv or qa): gpu_q8b -> qxb = gpu_q8b, xdb = aligned(gpu_q8b + cols)
  //   FFN SwiGLU output (f):             gpu_q8c -> qxc = gpu_q8c, xdc = aligned(gpu_q8c + f)
  llb_dptr qxb = gpu_q8b;
  llb_dptr xdb_d  = (qxb + d  + 15u) & ~(llb_dptr)15u;
  llb_dptr xdb_lv = (qxb + lv + 15u) & ~(llb_dptr)15u;
  llb_dptr xdb_qa = (qxb + qa + 15u) & ~(llb_dptr)15u;
  llb_dptr qxc = gpu_q8c;
  llb_dptr xdc_f  = (qxc + f  + 15u) & ~(llb_dptr)15u;

  llb_dptr zz   = gpu_blk;
  llb_dptr bpre = zz + (u64)lv * 4u;
  llb_dptr apre = bpre + (u64)lvh * 4u;
  llb_dptr beta = apre + (u64)lvh * 4u;
  llb_dptr dec  = beta + (u64)lvh * 4u;
  llb_dptr vn   = dec + (u64)lvh * 4u;
  llb_dptr gout = vn + (u64)lv * 4u;
  llb_dptr qt   = gout + (u64)lv * 4u;
  llb_dptr kt   = qt + (u64)lv * 4u;

  llb_dptr qgn    = gpu_blk;
  llb_dptr kb     = qgn + (u64)2u * qa * 4u;
  llb_dptr vb     = kb + (u64)kv * 4u;
  llb_dptr qg_out = vb + (u64)kv * 4u;
  llb_dptr gate   = qg_out + (u64)qa * 4u;
  llb_dptr attn   = qg_out + (u64)2u * qa * 4u;

  u64 x0 = pass_x[0], cur = x0;
#if CUDA_VERSION >= 13000
  static u64 tepf;
  if (tepf != o->r) {
    tepf = o->r;
    CUmemLocation lc = { CU_MEM_LOCATION_TYPE_DEVICE, gpu_dev };
    cuMemPrefetchAsync((CUdeviceptr)o->r, (size_t)o->gm * LLB_FM_RB(o->bb, sh.d), lc, 0, NULL);
  }
#endif
  if (dev) {
    u64 eb = o->r, ty = yp;
    u32 rb = LLB_FM_RB(o->bb, d), fm = o->bb;
    if (!LLB_LAUNCH(gpu_embt, (d + 255u) / 256u, 1, 256, &eb, &rb, &fm, &ty, &d, &x0)) {
      err_fail("turbo: embt launch failed");
    }
  } else {
    u64 er = o->w;
    if (!llb_img_step((u32)((o->w - o->r) / LLB_FM_RB(o->bb, d)), pos, x0, d)
      && !LLB_LAUNCH(o->bb == LLB_FM_Q4_K ? gpu_embedk : o->bb == LLB_FM_Q6_K ? gpu_embed6 : gpu_embed,
          (d + 255u) / 256u, 1, 256, &er, &d, &x0)) {
      err_fail("turbo: embed launch failed");
    }
    llb_img_seen_row(pos, x0, d);
  }

  float inv_sq = 0.08838834764831845f;  // 1 / sqrt(128)
  u32 g_midconv = 1u + 2u * lkh + (lv + 127u) / 128u;
  u32 g_gu = f / 32u;
  u32 g_grp_idx = grp <= 4u ? 0u : (grp <= 6u ? 1u : 2u);

  for (u32 j = 0; j < k; j += 1) {
    u32 i = s + j;
    bool full = llb_full(i);
    if (!use_dev_step) {
      pass_layer(i, full, pos, dT, sh);
    }
    u64 base = gpu_mail->pw[j];
    const volatile u32* tw = gpu_mail->pt[i];
    u32 p[20], fm[20];
    for (u32 fi = 0; fi < 20; fi += 1) {
      p[fi]  = tw[fi] & 0x0fffffffu;
      fm[fi] = tw[fi] >> 28;
    }
    u64 an = base + p[0];
    llb_dptr x1 = pass_x[2];
    llb_dptr nxt = pass_x[cur == pass_x[0] ? 1 : 0];

    // 1. Attention / GDN RMSNorm + q8_1 directly into gpu_q8b (1024 threads, single-read x!)
    if (!LLB_LAUNCH(gpu_trms_q8, 1, 1, 1024, &cur, &an, &qxb, &xdb_d, &d)) {
      err_fail("turbo: attn rms_q8 failed");
    }

    if (full) {
      // 2. Fused Q + K + V projection in ONE launch
      TurboCat4 c3 = {
        { base + p[14], base + p[15], base + p[16], 0 },
        { qgn, kb, vb, 0 },
        { LLB_FM_RB(fm[14], d), LLB_FM_RB(fm[15], d), LLB_FM_RB(fm[16], d), 0 },
        { fm[14], fm[15], fm[16], 0 },
        { 2u * qa, 2u * qa + kv, 2u * qa + 2u * kv, 2u * qa + 2u * kv }
      };
      u32 zero32 = 0u, g_qkv = (c3.end[3] + 7u) / 8u;
      llb_dptr kc = pass_kc[i], vc = pass_vc[i], wqn = base + p[17], wkn = base + p[18];
      u32 kvt = llb_kv_type;
      if (!LLB_LAUNCH(gpu_tgemv_cat4, g_qkv, 1, 128, &c3, &d, &qxb, &xdb_d, &zero32, &zero32, &dev_sp)
        || !LLB_LAUNCH(gpu_tqkr_slot, nh + nkv, 1, 256, &qgn, &kb, &vb, &wqn, &wkn, &qg_out, &kc, &vc,
            &nh, &nkv, &kvt, &pos, &dev_sp)) {
        err_fail("turbo: full qkv/qkr_slot failed");
      }
      // 3. Spill-free vectorized FlashDecoding (+ fused output_gate + q8_1!)
      if (kvt == 1u || kvt == 2u) {
        CUfunction tfd_fn = kvt == 1u ? gpu_tfd_f16[g_grp_idx] : gpu_tfd_q8[g_grp_idx];
        u32 n_tok = pos + 1u;
        if (!LLB_LAUNCH(tfd_fn, fd_nc, nkv, 128, &qg_out, &kc, &vc, &gpu_atts, &gate, &qxb, &xdb_qa,
            &n_tok, &dev_sp, &grp, &kv, &fd_nc)) {
          err_fail("turbo: tfd_split failed");
        }
        if (fd_nc > 1u) {
          if (!LLB_LAUNCH(gpu_tfd_comb_og_q8, nh, 1, 256, &gpu_atts, &gate, &qxb, &xdb_qa, &fd_nc)) {
            err_fail("turbo: tfd_comb_og_q8 failed");
          }
        }
      } else {
        // F32 KV fallback (non-device-step): reuse attn4 + og + pfq8x
        u32 c22 = dT | (pos << 5);
        u32 pl22 = dT > 17u ? dT : 17u;
        u64 s22 = gpu_atts, p22 = gpu_atts + ((u64)nh << pl22) * 4u;
        u32 gog = (qa + 1023u) / 1024u, qg = qa / 256u;
        if (!llb_attn4_run(nh, qg_out, kc, vc, attn, s22, p22, c22, grp)
          || !LLB_LAUNCH(gpu_og, gog, 1, 1024, &attn, &gate, &attn, &qa)
          || !LLB_LAUNCH(gpu_pfq8x, qg, 1, 256, &attn, &qxb, &xdb_qa)) {
          err_fail("turbo: f32 attn fallback failed");
        }
      }
      // 4. attn_output + residual cur -> x1 (high-occupancy 4-warp-split GEMV!)
      if (!turbo_launch_gemv1(fm[19], base + p[19], qa, qxb, xdb_qa, x1, d, cur)) {
        err_fail("turbo: attn_output failed");
      }
    } else {
      // GDN Layer
      u32 r_cur = pass_r[i];
      if (!use_dev_step) {
        pass_r[i] = r_cur + 1u;
      }
      llb_dptr ring = pass_b[i], S = pass_S[i];
      bool ba_ok = turbo_fm_ok(fm[7]) && turbo_fm_ok(fm[8]);
      if (ba_ok) {
        // 2. Fused QKV + Z + beta + alpha in ONE launch (writes QKV directly into ring[(r+3)&3])!
        TurboCat4 c4 = {
          { base + p[5], base + p[6], base + p[7], base + p[8] },
          { ring, zz, bpre, apre },
          { LLB_FM_RB(fm[5], d), LLB_FM_RB(fm[6], d), LLB_FM_RB(fm[7], d), LLB_FM_RB(fm[8], d) },
          { fm[5], fm[6], fm[7], fm[8] },
          { cv, cv + lv, cv + lv + lvh, cv + lv + 2u * lvh }
        };
        u32 g_c4 = (c4.end[3] + 7u) / 8u;
        if (!LLB_LAUNCH(gpu_tgemv_cat4, g_c4, 1, 128, &c4, &d, &qxb, &xdb_d, &cv, &r_cur, &dev_sp)) {
          err_fail("turbo: gdn cat4 failed");
        }
      } else {
        // Rare F32 beta/alpha model: fuse QKV + Z, run F32 beta/alpha via llb_kgemv
        TurboCat4 c2 = {
          { base + p[5], base + p[6], 0, 0 },
          { ring, zz, 0, 0 },
          { LLB_FM_RB(fm[5], d), LLB_FM_RB(fm[6], d), 0, 0 },
          { fm[5], fm[6], 0, 0 },
          { cv, cv + lv, cv + lv, cv + lv }
        };
        u32 g_c2 = (c2.end[3] + 7u) / 8u;
        llb_dptr hb_tmp = kt + (u64)lv * 4u;
        if (!LLB_LAUNCH(gpu_tgemv_cat4, g_c2, 1, 128, &c2, &d, &qxb, &xdb_d, &cv, &r_cur, &dev_sp)
          || !LLB_LAUNCH(gpu_rnorm, 1, 1, 1024, &cur, &an, &hb_tmp, &d)) {
          err_fail("turbo: gdn cat2 failed");
        }
        llb_kgemv(fm[7], base + p[7], d, hb_tmp, bpre, lvh, grid);
        llb_kgemv(fm[8], base + p[8], d, hb_tmp, apre, lvh, grid);
      }
      // 3. Fused mid32 + conv1d + l2norm_qk -> 4. Fast FMA gated_delta -> 5. Fused gated_rmsnorm + q8_1
      u64 sap = base + p[9], dtp = base + p[10], cw = base + p[11], sn = base + p[12], so = base + p[13];
      if (!LLB_LAUNCH(gpu_tmidconv_l2, g_midconv, 1, 128, &bpre, &apre, &dtp, &sap, &beta, &dec, &lvh,
          &cw, &ring, &r_cur, &dev_sp, &qt, &kt, &vn, &inv_sq, &lkh, &rep, &cv)
        || !LLB_LAUNCH(gpu_tgdl, lvh, gdy, 128, &S, &qt, &kt, &vn, &dec, &beta, &gout, &lvh)
        || !LLB_LAUNCH(gpu_tgrn_q8, lvh, 1, 128, &gout, &sn, &zz, &qxb, &xdb_lv, &lvh)
        || !turbo_launch_gemv1(fm[13], so, lv, qxb, xdb_lv, x1, d, cur)) {
        err_fail("turbo: gdn body/out failed");
      }
    }

    // 5. FFN: post_norm + q8_1 (1024t) -> 1-wave Q4_K gate+up+SiLU+q8_1 -> 4-warp-split down+res (x1 -> nxt)
    u64 post = base + p[1], wg = base + p[2], wu = base + p[3], wd = base + p[4];
    u32 rbg = LLB_FM_RB(fm[2], d), rbu = LLB_FM_RB(fm[3], d);
    bool gu_q4 = (fm[2] == LLB_FM_Q4_K && fm[3] == LLB_FM_Q4_K);
    if (!LLB_LAUNCH(gpu_trms_q8, 1, 1, 1024, &x1, &post, &qxb, &xdb_d, &d)
      || !(gu_q4
           ? LLB_LAUNCH(gpu_tgemv_gu_silu_q8_q4k, g_gu, 1, 256, &wg, &wu, &rbg, &rbu, &d, &qxb, &xdb_d, &qxc, &xdc_f, &f)
           : LLB_LAUNCH(gpu_tgemv_gu_silu_q8, g_gu, 1, 256, &wg, &wu, &rbg, &rbu, &fm[2], &fm[3], &d, &qxb, &xdb_d, &qxc, &xdc_f, &f))
      || !turbo_launch_gemv1(fm[4], wd, f, qxc, xdc_f, nxt, d, x1)) {
      err_fail("turbo: ffn failed");
    }
    cur = nxt;
  }

  // Final RMSNorm + q8_1 (1024t) -> Templated LM Head Turbo GEMV -> Argmax
  u64 wn = o->k, wo = o->v, lg = gpu_logit;
  u32 n_vocab = o->gm, hfm = o->bg;
  if (!LLB_LAUNCH(gpu_trms_q8, 1, 1, 1024, &cur, &wn, &qxb, &xdb_d, &d)
    || !turbo_launch_gemv1(hfm, wo, d, qxb, xdb_d, lg, n_vocab, nul)
    || !LLB_LAUNCH(gpu_amaxp, AMAX_G, 1, AMAX_T, &lg, &n_vocab, &yp)
    || !LLB_LAUNCH(gpu_amax, 1, 1, AMAX_G, &lg, &n_vocab, &yp)) {
    err_fail("turbo: head/amax failed");
  }
  if (use_dev_step) {
    if (!LLB_LAUNCH(gpu_tstep_inc, 1, 1, 1, &gpu_dev_step)) {
      err_fail("turbo: step_inc failed");
    }
  }
}

// Compute a fingerprint key for the steady-state device-step graph of a tier.
static u64 turbo_make_gkey(const WarpOp* o, u64 yp, LlbShape sh, u32 tier, bool smp_gpu, u32 nl) {
  u64 h = 0xcbf29ce484222325ull;
  u64 vals[10] = { o->r, o->k, o->v, yp, (u64)sh.d << 32 | sh.f, (u64)nl << 32 | tier,
    (u64)llb_kv_type << 8 | (smp_gpu ? 1u : 0u), pass_x[0], gpu_blk, gpu_atts };
  for (u32 i = 0; i < 10; i += 1) h = (h ^ vals[i]) * 0x100000001b3ull;
  for (u32 i = 0; i < nl; i += 1) {
    h = (h ^ (llb_full(i) ? pass_kc[i] : pass_b[i])) * 0x100000001b3ull;
  }
  return h ? h : 1ull;
}

// Check if all layers are initialized, KV capacity covers pos + cnt - 1, and all GDN ring counters match.
static bool turbo_dev_graph_ready(LlbShape sh, u32 nl, u32 pos, u32 cnt, u32* r0_out) {
  if (!llb_dev_graph_enabled() || llb_kv_type == 0) return false;
  if (pfx_arm >= 0 && pos <= pfx_K) return false;
  if (cowrie_save_K >= pos && cowrie_save_K < pos + cnt) return false;
  if (pfx_on == 1 && pos <= pfx_n) return false;
  bool have_r = false;
  u32 r0 = 0;
  for (u32 i = 0; i < nl; i += 1) {
    if (!pass_on[i]) return false;
    bool full = llb_full(i);
    if (full) {
      pass_kv(i, pos + cnt - 1u, sh);
    } else {
      if (!have_r) { r0 = pass_r[i]; have_r = true; }
      else if (pass_r[i] != r0) return false;
    }
    // Check no F32 beta/alpha (keeps graph pure Turbo!)
    if (!full) {
      u32 fb = gpu_mail->pt[i][7] >> 28, fa = gpu_mail->pt[i][8] >> 28;
      if (!turbo_fm_ok(fb) || !turbo_fm_ok(fa)) return false;
    }
  }
  *r0_out = r0;
  return true;
}

// Launch one steady-state (dev=true) step with ZERO host graph re-recording and ZERO node updates (1 update if temp>0)!
static void turbo_dev_graph_launch(WarpOp* o, u64 yp, u32 grid, LlbShape sh, u32 dT, u32 pos, bool smp_gpu) {
#ifdef LLB_BACKEND_CUDA_H
  u32 tier = turbo_fd_tier(pos);
  u32 fd_nc = turbo_fd_nc(tier);
  u32 nl = o->d;
  u64 key = turbo_make_gkey(o, yp, sh, tier, smp_gpu, nl);
  if (!llb_sgraph_hit(tier, key)) {
    // Record all Turbo launches into llb_gq (reuse llb_backend_cuda.h's param serializer!)
    llb_grec = 1; llb_gn = 0; llb_gb = 0;
    turbo_pass_emit(o, yp, grid, sh, dT, pos, true, true, fd_nc);
    int smp_idx = -1;
    if (smp_gpu) {
      u32 nh = o->gm;
      llb_dptr lg = gpu_logit;
      float inv_t = 1.0f / smp_par.temp;
      double rnd = smp_draw_seed(smp_par.seed, (uint64_t)pos + 1, 0);
      if (!LLB_LAUNCH(gpu_smp_part, 256, 1, 256, &lg, &yp, &gpu_smp_buf, &nh, &inv_t)) {
        err_fail("turbo: smp_part failed");
      }
      smp_idx = (int)llb_gn;
      if (!LLB_LAUNCH(gpu_smp_pick, 1, 1, 256, &lg, &gpu_smp_buf, &yp, &nh, &inv_t, &rnd)) {
        err_fail("turbo: smp_pick failed");
      }
    }
    llb_grec = 0;
    llb_sgraph_build(tier, key, smp_idx);
  } else if (smp_gpu) {
    u32 nh = o->gm;
    llb_dptr lg = gpu_logit;
    float inv_t = 1.0f / smp_par.temp;
    double rnd = smp_draw_seed(smp_par.seed, (uint64_t)pos + 1, 0);
    void* a[6] = { &lg, &gpu_smp_buf, &yp, &nh, &inv_t, &rnd };
    llb_sgraph_update(tier, gpu_smp_pick, 1, 1, 256, 0, a);
  }
  llb_sgraph_launch(tier);
#else
  (void)o; (void)yp; (void)grid; (void)sh; (void)dT; (void)pos; (void)smp_gpu;
#endif
}

#endif
