// host/llb_kv_impl.h — Long-context FP16/Q8 KV cache, YaRN RoPE, FlashDecoding, and split-K decode attention.
// Inlined into host/llb_host.c by tools/payload-host.patch.
#ifndef LLB_KV_IMPL_H
#define LLB_KV_IMPL_H

#if defined(BEND_CUDA) && defined(LLB_LAUNCH)
// LLB_ATTN_SK8=1 (default off): decode attention split over 8 key segments per head, then
// combined (llb_attn4_sk8 / _combine, tools/payload-sk8add.patch). llb_attn4 stays the default.
static bool llb_sk8_enabled(void) {
  const char* e = getenv("LLB_ATTN_SK8"); return e && !strcmp(e, "1");
}
// its private planes hold 2^17 slots a head for <= 128 heads; past that the canonical
// llb_attn4 runs (its planes grow with dT, tools/payload-anyshape.patch)
static bool llb_sk8_fits(u32 c, u32 nh) { return nh <= 128 && (c & 31) <= 17; }
static bool llb_sk8_launch(CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr out,
  u32 c, u32 grp, u32 nh) {
  static CUdeviceptr tmp, sc, pr;
  // Private planes, allocated only for the opt-in; default launch is unchanged.
  if (!tmp && cuMemAlloc(&tmp, 128 * 8 * 258 * sizeof(float)) != CUDA_SUCCESS) return false;
  if (!sc && cuMemAlloc(&sc, 128ull * (1u << 17) * sizeof(float)) != CUDA_SUCCESS) return false;
  if (!pr && cuMemAlloc(&pr, 128ull * (1u << 17) * sizeof(float)) != CUDA_SUCCESS) return false;
  return LLB_LAUNCH(gpu_sk8, nh * 8, 1, 1024, &q, &k, &v, &tmp, &sc, &pr, &c, &grp, &nh)
    && LLB_LAUNCH(gpu_sk8_combine, nh, 1, 256, &tmp, &out);
}
#endif

// llb_attn4 as the ATTN4S split (host/llb_pf.cuh llb_a4s_*): the same bits over NC x nkv
// blocks instead of nh. LLB_ATTN4_SPLIT=0 keeps the one-block-a-head kernel. nh q heads, grp
// a kv head; the args as llb_attn4's.
static CUfunction gpu_a4s_score, gpu_a4s_exp, gpu_a4s_wv, gpu_a4s_out;
static bool llb_attn4_run(u32 nh, u64 q, u64 kc, u64 vc, u64 att, u64 s, u64 p, u32 c, u32 grp) {
  static int on = -1;
  if (on < 0) {
    const char* e = getenv("LLB_ATTN4_SPLIT");
    on = !(e != NULL && e[0] == '0')
      && cuModuleGetFunction(&gpu_a4s_score, gpu_lib, "llb_a4s_score") == CUDA_SUCCESS
      && cuModuleGetFunction(&gpu_a4s_exp, gpu_lib, "llb_a4s_exp") == CUDA_SUCCESS
      && cuModuleGetFunction(&gpu_a4s_wv, gpu_lib, "llb_a4s_wv") == CUDA_SUCCESS
      && cuModuleGetFunction(&gpu_a4s_out, gpu_lib, "llb_a4s_out") == CUDA_SUCCESS;
  }
  if (!on || grp == 0 || grp > 8 || nh % grp != 0 || (kc & 15) != 0) {
    return LLB_LAUNCH(gpu_attn4, nh, 1, 1024, &q, &kc, &vc, &att, &s, &p, &c, &grp);
  }
  const u32 dT = c & 31, pos = c >> 5, T = 1u << dT, n = pos < T ? pos + 1 : T;
  u32 T2 = 1;
  while (T2 < n) {
    T2 <<= 1;
  }
  const u32 C = T2 <= 256 ? T2 : (T2 >> 8 > 256 ? T2 >> 8 : 256), NC = T2 / C, nkv = nh / grp;
  return LLB_LAUNCH(gpu_a4s_score, NC, nkv, 256, &q, &kc, &s, &p, &c, &grp)
    && LLB_LAUNCH(gpu_a4s_exp, NC, nkv, 256, &s, &p, &c, &grp)
    && LLB_LAUNCH(gpu_a4s_wv, NC, nkv, 1024, &vc, &att, &s, &p, &c, &grp)
    && (NC == 1 || LLB_LAUNCH(gpu_a4s_out, nh, 1, 256, &att, &p, &c));
}

// Long-context KV cache precision (0=f32, 1=f16, 2=q8), YaRN RoPE scaling (>256K -> 1M),
// and O(1)-scratch FlashDecoding (arbitrary context length, all 3 KV formats).
static u32 llb_kv_type;  // 0 = f32, 1 = f16, 2 = q8
static bool llb_yarn_on;
static CUfunction gpu_pfslot_f16, gpu_pfslot_q8, gpu_pfattn_f16, gpu_pfattn_q8;
static CUfunction gpu_fd_f32, gpu_fd_f16, gpu_fd_q8, gpu_fd_comb;
static bool llb_kv_loaded;

static size_t llb_kv_row_bytes(size_t kv) {
  return llb_kv_type == 1 ? kv * 2 : llb_kv_type == 2 ? kv + (kv / 32) * 2 : kv * 4;
}

static void llb_kv_load_kernels(void) {
  if (llb_kv_loaded) return;
  if (cuModuleGetFunction(&gpu_pfslot_f16, gpu_lib, "pf_slot_f16") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_pfslot_q8, gpu_lib, "pf_slot_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_pfattn_f16, gpu_lib, "pf_attn_f16") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_pfattn_q8, gpu_lib, "pf_attn_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_fd_f32, gpu_lib, "llb_fd_split_f32") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_fd_f16, gpu_lib, "llb_fd_split_f16") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_fd_q8, gpu_lib, "llb_fd_split_q8") != CUDA_SUCCESS
    || cuModuleGetFunction(&gpu_fd_comb, gpu_lib, "llb_fd_combine") != CUDA_SUCCESS
    || cuFuncSetAttribute(gpu_pfattn_f16, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024) != CUDA_SUCCESS
    || cuFuncSetAttribute(gpu_pfattn_q8, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024) != CUDA_SUCCESS) {
    err_fail("warp pass: cannot load long-context KV / FlashDecoding CUDA kernels");
  }
  llb_kv_loaded = true;
}

static bool llb_fd_run(u32 nh, u64 q, u64 kc, u64 vc, u64 att, u64 pr, u32 c, u32 grp) {
  llb_kv_load_kernels();
  u32 dT = c & 31, pos = c >> 5, T = 1u << dT, n = pos < T ? pos + 1 : T;
  u32 nkv = nh / grp, kv = nkv * 256;
  u32 NC = (n + 63) / 64;
  if (NC < 1) NC = 1;
  if (NC > 256) NC = 256;
  CUfunction fn = llb_kv_type == 1 ? gpu_fd_f16 : llb_kv_type == 2 ? gpu_fd_q8 : gpu_fd_f32;
  return LLB_LAUNCH(fn, NC, nkv, 256, &q, &kc, &vc, &pr, &n, &grp, &kv, &NC)
    && LLB_LAUNCH(gpu_fd_comb, nh, 1, 256, &att, &pr, &NC);
}

// Parse LLB_KV_TYPE and configure YaRN RoPE scaling for long-context runs.
static void llb_kv_init(u32 dT, u32 cap, float* yfac_out, float* ymscale_out) {
  // Parse LLB_KV_TYPE:
  //   Fast tier default (Tolerance Doctrine): f16 (2x lower KV VRAM + FlashDecoding).
  //   Exact oracle (LLB_EXACT=1 / --exact) or LLB_MTP: f32.
  //   Explicit env (f32 | f16 | q8 | q8_0 | auto) always overrides.
  const char* kve = getenv("LLB_KV_TYPE");
  if (kve == NULL || kve[0] == 0) {
    const char* mtp_e = getenv("LLB_MTP");
    llb_kv_type = (llb_exact_mode() || (mtp_e != NULL && mtp_e[0] != 0)) ? 0 : (cap > 262144 ? 2 : 1);
  } else if (strcmp(kve, "f32") == 0) {
    llb_kv_type = 0;
  } else if (strcmp(kve, "f16") == 0) {
    llb_kv_type = 1;
  } else if (strcmp(kve, "q8") == 0 || strcmp(kve, "q8_0") == 0) {
    llb_kv_type = 2;
  } else if (strcmp(kve, "auto") == 0) {
    llb_kv_type = cap > 262144 ? 2 : 1;
  } else {
    err_fail("warp pass: LLB_KV_TYPE must be f32, f16, q8, or auto");
  }
  if (llb_kv_type != 0 || dT > 17) {
    llb_kv_load_kernels();
  }
  // YaRN RoPE scaling for contexts past native 256K (Peng et al. 2023)
  const char* yo = getenv("LLB_YARN_ORIG_CTX");
  u32 orig_ctx = yo != NULL && atoi(yo) >= 4096 ? (u32)atoi(yo) : 262144u;
  const char* yf_env = getenv("LLB_YARN_FACTOR");
  float yfac = (yf_env != NULL && atof(yf_env) > 0.0) ? (float)atof(yf_env)
    : (cap > orig_ctx ? (float)cap / (float)orig_ctx : 1.0f);
  float ymscale = yfac > 1.0f ? (0.1f * logf(yfac) + 1.0f) : 1.0f;
  llb_yarn_on = yfac > 1.0f;
  float ybuf[4] = { llb_yarn_on ? yfac : 0.0f, ymscale, (float)orig_ctx, 0.0f };
  CUdeviceptr yp_g;
  size_t yz;
  if (cuModuleGetGlobal(&yp_g, &yz, gpu_lib, "llb_yarn") == CUDA_SUCCESS && yz == 16) {
    if (!llb_write(yp_g, ybuf, 16)) {
      err_fail("warp pass: cannot set YaRN config on the device");
    }
  } else if (llb_yarn_on) {
    err_fail("warp pass: llb_yarn device global missing");
  }
  *yfac_out = yfac;
  *ymscale_out = ymscale;
}

#endif
