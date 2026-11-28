// host/llb_moe_impl.h — MoE expert staging, loading, and routed-expert execution.
// Inlined into host/llb_host.c by tools/payload-host.patch.
#ifndef LLB_MOE_IMPL_H
#define LLB_MOE_IMPL_H

// tools/payload-moeany.patch: a routed-expert layer's FFN (the table row's words 21..30, pt[20..29]:
// gguf2pack.c moe_sidecar; pass_mail checked them). rms(post, x + a) as fbn; the router and the
// shared expert's gate (F32 GEMVs); llb_moe_topk (softmax over all experts, the top k, weights
// renormalized); the shared expert (gate / up / silu / down on llb_kgemv's bodies, sf rows, into
// shd); llb_moe_gu (the k experts' gate + up + silu); llb_moe_dn (their down, weighted, + the gated
// shared expert + the residual) into y. Expert ids and weights stay on the device except in the
// stream residency, which reads the k ids back to copy those experts in.
//
// The expert stacks are not in the layer's Bytes: llb_moe_load reads them from the GGUF by name
// (llb_gg_tensor, 64-bit offsets and sizes) into one of three residencies, picked from the device
// actually present and the file (LLB_MOE_EXPERTS=auto, the default, or device / host / stream):
//   device  every stack in VRAM (cuMemAlloc per stack) when they fit the free VRAM less a reserve;
//   host    every stack in pinned, device-mapped host RAM (the kernels read the k experts' rows
//           over the bus, nothing else) when they fit MemAvailable less a reserve;
//   stream  the GGUF mmapped; per layer and token the k chosen experts are copied into a device
//           staging area (k slots), so a model larger than RAM runs at disk / page-cache speed.
// LLB_MOE_VRAM / LLB_MOE_RAM (bytes) stand in for the free VRAM / MemAvailable the auto choice reads
// (tests force the host and stream paths on a small file with them).
int llb_gg_tensor(const char* name, uint64_t* src, uint64_t* bytes, uint32_t* ty, int* fd, const char** path);
static void llb_scratch(llb_dptr* p, size_t* have, size_t n, const char* what);
typedef struct {
  llb_dptr g, u, d;  // device-visible bases (device / host); stream: 0
  u64 sg, su, sd;    // file offsets (stream)
  u64 bg, bu, bd;    // bytes
} MoeL;
static MoeL moe_l[LLB_MAXL];
static int moe_mode = -1;  // 0 device, 1 host, 2 stream
static const unsigned char* moe_map;
static llb_dptr moe_stg, moe_stu, moe_std, moe_slot;
static u32* moe_hid;
// reports/cuda-moe-speed: the stream residency's copies. The k experts' bytes go from the mmapped
// GGUF into pinned host slots by MOE_NT threads (each a slice of every piece), and each slot is sent
// to the device staging area by an async copy on the null stream while the next is filled; the
// expert kernels queue behind the copies. The bytes are the same, so are the results
#define MOE_NT 8
static unsigned char* moe_pin;
static struct { unsigned char* d[3]; const unsigned char* s[3]; u64 n[3]; } moe_job;
static pthread_mutex_t moe_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t moe_go = PTHREAD_COND_INITIALIZER, moe_done = PTHREAD_COND_INITIALIZER;
static u32 moe_gen, moe_left;
static void* moe_worker(void* a) {
  u32 i = (u32)(uintptr_t)a, seen = 0;
  for (;;) {
    pthread_mutex_lock(&moe_mx);
    while (moe_gen == seen) {
      pthread_cond_wait(&moe_go, &moe_mx);
    }
    seen = moe_gen;
    pthread_mutex_unlock(&moe_mx);
    for (u32 k = 0; k < 3; k += 1) {
      u64 n = moe_job.n[k], a0 = n * i / MOE_NT, a1 = n * (i + 1) / MOE_NT;
      if (a1 > a0) {
        memcpy(moe_job.d[k] + a0, moe_job.s[k] + a0, (size_t)(a1 - a0));
      }
    }
    pthread_mutex_lock(&moe_mx);
    if (--moe_left == 0) {
      pthread_cond_signal(&moe_done);
    }
    pthread_mutex_unlock(&moe_mx);
  }
  return NULL;
}
// up to three pieces (n 0: none) copied by the pool; returns when all are in place
static void moe_pcopy(unsigned char* d0, const unsigned char* s0, u64 n0, unsigned char* d1, const unsigned char* s1,
  u64 n1, unsigned char* d2, const unsigned char* s2, u64 n2) {
  pthread_mutex_lock(&moe_mx);
  moe_job.d[0] = d0; moe_job.s[0] = s0; moe_job.n[0] = n0;
  moe_job.d[1] = d1; moe_job.s[1] = s1; moe_job.n[1] = n1;
  moe_job.d[2] = d2; moe_job.s[2] = s2; moe_job.n[2] = n2;
  moe_left = MOE_NT;
  moe_gen += 1;
  pthread_cond_broadcast(&moe_go);
  while (moe_left != 0) {
    pthread_cond_wait(&moe_done, &moe_mx);
  }
  pthread_mutex_unlock(&moe_mx);
}
static llb_dptr gpu_moe;  // lg[ne] sg pv[ne] sgo pad pad ids[k] wt[k] shd[d] act[k ef]
static size_t gpu_moe_have;
static bool llb_moe(u32 i) {
  return gpu_mail->pt[i][26] != 0;
}

static u32 moe_fm(u32 ty) {  // a ggml type id as the registry's format (llb_formats.h)
  return ty == 8 ? LLB_FM_Q8_0 : ty == 12 ? LLB_FM_Q4_K : ty == 13 ? LLB_FM_Q5_K : ty == 14 ? LLB_FM_Q6_K : 99;
}

static u64 moe_env(const char* k, u64 dflt) {
  const char* e = getenv(k);
  return e != NULL && *e ? strtoull(e, NULL, 10) : dflt;
}

#ifdef _WIN32
// XPLAT-WIN: no /proc/meminfo; GlobalMemoryStatusEx's available physical memory (it read 0 here, so a 35B-A3B whose
// experts missed the VRAM by 0.1 GiB streamed them from the GGUF at ~1 token/s instead of using the RAM)
typedef struct { unsigned long len, load; unsigned long long phys, avail, pf, apf, virt, avirt, x; } MoeMs;
__declspec(dllimport) int __stdcall GlobalMemoryStatusEx(MoeMs* m);
static u64 moe_memavail(void) {
  MoeMs m = { sizeof m };
  return GlobalMemoryStatusEx(&m) ? m.avail : 0;
}
#else
static u64 moe_memavail(void) {
  FILE* f = fopen("/proc/meminfo", "r");
  char ln[256];
  u64 kb = 0;
  while (f != NULL && fgets(ln, sizeof ln, f) != NULL) {
    if (strncmp(ln, "MemAvailable:", 13) == 0) {
      kb = strtoull(ln + 13, NULL, 10);
    }
  }
  if (f != NULL) {
    fclose(f);
  }
  return kb * 1024;
}
#endif

// one stack: device (cuMemAlloc + pread in 64 MiB pieces) or host (pinned, mapped, pread in place)
static llb_dptr moe_fill(int fd, u64 src, u64 n, int mode, const char* name) {
  if (mode == 1) {
    void* h = NULL;
    CUdeviceptr dp = 0;
    if (cuMemHostAlloc(&h, n, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS
      || cuMemHostGetDevicePointer(&dp, h, 0) != CUDA_SUCCESS) {
      fprintf(stderr, "moe: cannot pin %llu bytes of host RAM for %s\n", (unsigned long long)n, name);
      err_fail("moe: pinned host allocation failed (LLB_MOE_EXPERTS=stream needs no pinned RAM)");
    }
    for (u64 k = 0; k < n;) {
      ssize_t r = pread(fd, (unsigned char*)h + k, n - k > (1u << 30) ? (1u << 30) : (size_t)(n - k), (off_t)(src + k));
      if (r <= 0) {
        err_fail("moe: GGUF read failed");
      }
      k += (u64)r;
    }
    return dp;
  }
  llb_dptr d = 0;
  llb_graph_bail();
  if (cuMemAlloc(&d, n) != CUDA_SUCCESS) {
    fprintf(stderr, "moe: cannot allocate %llu bytes of VRAM for %s\n", (unsigned long long)n, name);
    err_fail("moe: out of device memory for the experts (LLB_MOE_EXPERTS=host or stream keeps them off the GPU)");
  }
  static unsigned char* buf;
  const u64 CH = 64u << 20;
  if (buf == NULL && (buf = malloc(CH)) == NULL) {
    err_fail("moe: out of host memory");
  }
  for (u64 k = 0; k < n; k += CH) {
    size_t c = n - k < CH ? (size_t)(n - k) : (size_t)CH;
    for (size_t q = 0; q < c;) {
      ssize_t r = pread(fd, buf + q, c - q, (off_t)(src + k + q));
      if (r <= 0) {
        err_fail("moe: GGUF read failed");
      }
      q += (size_t)r;
    }
    if (!llb_write(d + k, buf, c)) {
      err_fail("moe: cannot upload an expert stack");
    }
  }
  return d;
}

// the stacks of every MoE layer, once: names, sizes and formats against the table, then the
// residency, then the bytes
static void llb_moe_load(LlbShape sh) {
  int fd = -1;
  const char* path = NULL;
  u64 tot = 0, stg = 0, std_ = 0;
  u32 nkmax = 0, nmoe = 0;
  bool need_stu = false;
  for (u32 i = 0; i < LLB_MAXL; i += 1) {
    const volatile u32* tw = gpu_mail->pt[i];
    if (tw[26] == 0) {
      continue;
    }
    u32 fx = tw[25], fz = fx >> 12 & 1, ne = tw[26], ef = tw[27], nk = tw[29];
    if (!fz) need_stu = true;
    const char* nm[3] = { fz ? "ffn_gate_up_exps" : "ffn_gate_exps", fz ? NULL : "ffn_up_exps", "ffn_down_exps" };
    u64 want[3] = { (u64)ne * (fz ? 2 : 1) * ef * LLB_FM_RB(fx & 15, sh.d), fz ? 0 : (u64)ne * ef * LLB_FM_RB(fx >> 4 & 15, sh.d),
      (u64)ne * sh.d * LLB_FM_RB(fx >> 8 & 15, ef) };
    u64 src[3] = { 0, 0, 0 }, by[3] = { 0, 0, 0 };
    for (u32 j = 0; j < 3; j += 1) {
      if (nm[j] == NULL) {
        continue;
      }
      char name[96];
      uint32_t ty = 0;
      snprintf(name, sizeof name, "blk.%u.%s.weight", i, nm[j]);
      if (llb_gg_tensor(name, &src[j], &by[j], &ty, &fd, &path) != 0) {
        fprintf(stderr, "moe: %s not found\n", name);
        err_fail("moe: the routed experts load from the GGUF: run with LLB_GGUF=MODEL.gguf and its gguf2pack --sidecar-only dir");
      }
      if (moe_fm(ty) != (fx >> (4 * j) & 15) || by[j] != want[j]) {
        fprintf(stderr, "moe: %s: type %u, %llu bytes; the sidecar says format %u, %llu bytes\n", name, ty,
          (unsigned long long)by[j], fx >> (4 * j) & 15, (unsigned long long)want[j]);
        err_fail("moe: the sidecar is for another GGUF (rebuild it with gguf2pack --sidecar-only)");
      }
    }
    moe_l[i] = (MoeL){ 0, 0, 0, src[0], src[1], src[2], by[0], by[1], by[2] };
    tot += by[0] + by[1] + by[2];
    stg = stg > by[0] / ne ? stg : by[0] / ne;
    std_ = std_ > by[2] / ne ? std_ : by[2] / ne;
    nkmax = nkmax > nk ? nkmax : nk;
    nmoe += 1;
  }
  size_t fr = 0, tv = 0;
  cuMemGetInfo(&fr, &tv);
  u64 vram = moe_env("LLB_MOE_VRAM", fr), ram = moe_env("LLB_MOE_RAM", moe_memavail());
  // the reserves: KV growth and scratch / the rest of the system. VRAM 0.75 GiB (was 1): a 35B-A3B Q4_K_S on a 24 GB
  // card (Windows desktop holding 1.1 GB) had 17.75 GiB free for 16.88 GiB of experts and streamed them at ~1 token/s;
  // in VRAM it runs 137 tokens/s at an 8K context with 0.3 GB to spare (RTX 3090, 2026-11-16)
  // Transfer from Inkling/Strata: when experts exceed free VRAM, pack as many whole MoE layers as fit into VRAM and
  // spill ONLY the remaining layers to pinned device-mapped RAM (mode 3: hybrid) instead of spilling 100% of layers!
  u64 rv = (u64)3 << 28, rr = (u64)3 << 30;
  const char* e = getenv("LLB_MOE_EXPERTS");
  u64 vram_budget = vram > rv ? vram - rv : 0;
  bool can_hybrid = vram_budget >= (1024ull << 20) && (tot > vram_budget) && ((tot - vram_budget) + rr <= ram);
  moe_mode = e != NULL && strcmp(e, "device") == 0 ? 0 : e != NULL && strcmp(e, "host") == 0 ? 1
    : e != NULL && strcmp(e, "stream") == 0 ? 2 : e != NULL && strcmp(e, "hybrid") == 0 ? 3
    : tot + rv <= vram ? 0 : can_hybrid ? 3 : tot + rr <= ram ? 1 : 2;
  static const char* mn[4] = {
    "device (VRAM)",
    "host (pinned, device-mapped RAM)",
    "stream (mmapped GGUF, the k experts copied per token)",
    "hybrid (tiered VRAM + pinned device-mapped RAM)"
  };
  fprintf(stderr, "moe: %u layers, experts %.2f GiB -> %s [free VRAM %.2f GiB%s, MemAvailable %.2f GiB%s]\n", nmoe,
    tot / 1073741824.0, mn[moe_mode], vram / 1073741824.0, getenv("LLB_MOE_VRAM") ? " (LLB_MOE_VRAM)" : "",
    ram / 1073741824.0, getenv("LLB_MOE_RAM") ? " (LLB_MOE_RAM)" : "");
  if (moe_mode == 2) {
    struct stat st;
    if (fstat(fd, &st) != 0 || (moe_map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0)) == MAP_FAILED) {
      err_fail("moe: cannot mmap the GGUF");
    }
    moe_stg = llb_alloc_zero(stg * nkmax);
    moe_stu = need_stu ? llb_alloc_zero(stg * nkmax) : 0;
    moe_std = llb_alloc_zero(std_ * nkmax);
    moe_slot = llb_alloc_zero((size_t)nkmax * 4);
    moe_hid = malloc((size_t)nkmax * 4);
    if (cuMemHostAlloc((void**)&moe_pin, (size_t)((need_stu ? 2 : 1) * stg + std_) * nkmax, 0) != CUDA_SUCCESS) {
      err_fail("moe: cannot pin the stream copy slots");
    }
    for (u32 t = 0; t < MOE_NT; t += 1) {
      pthread_t th;
      if (pthread_create(&th, NULL, moe_worker, (void*)(uintptr_t)t) != 0) {
        err_fail("moe: cannot start the stream copy threads");
      }
      pthread_detach(th);
    }
    u32* sl = malloc((size_t)nkmax * 4);
    for (u32 j = 0; sl != NULL && j < nkmax; j += 1) {
      sl[j] = j;
    }
    if (!moe_stg || (need_stu && !moe_stu) || !moe_std || !moe_slot || !moe_hid || !sl || !llb_write(moe_slot, sl, (size_t)nkmax * 4)) {
      err_fail("moe: cannot allocate the stream staging area");
    }
    free(sl);
    return;
  }
  u64 vram_used = 0, host_used = 0;
  u32 n_vram_l = 0, n_host_l = 0;
  for (u32 i = 0; i < LLB_MAXL; i += 1) {
    MoeL* m = &moe_l[i];
    if (gpu_mail->pt[i][26] == 0) {
      continue;
    }
    u64 lbytes = m->bg + m->bu + m->bd;
    int lmode = moe_mode;
    if (moe_mode == 3) {
      if (vram_used + lbytes <= vram_budget) {
        lmode = 0;
        vram_used += lbytes;
        n_vram_l += 1;
      } else {
        lmode = 1;
        host_used += lbytes;
        n_host_l += 1;
      }
    }
    m->g = moe_fill(fd, m->sg, m->bg, lmode, "a gate stack");
    m->u = m->bu ? moe_fill(fd, m->su, m->bu, lmode, "an up stack") : 0;
    m->d = moe_fill(fd, m->sd, m->bd, lmode, "a down stack");
  }
  if (moe_mode == 3) {
    fprintf(stderr, "moe: hybrid placement -> %u layers (%.2f GiB) in VRAM + %u layers (%.2f GiB) in pinned RAM\n",
      n_vram_l, vram_used / 1073741824.0, n_host_l, host_used / 1073741824.0);
  }
  (void)path;
}

// reports/cuda-catchup: the int8 expert kernels (host/llb_pf.cuh llb_mx_*), shared by the dp4a
// decode tier (LLB_MOE_DP4A=1, default off) and the fast MoE prefill (LLB_PREFILL=fast); loaded on
// first use
static CUfunction mx_fgu, mx_fdn, mx_fcomb, mx_froute, mx_ftopk, mx_fgroup, mx_fgather, mx_frg;
static CUfunction pfx_q4g, pfx_q4m, pfx_q5g, pfx_q5m, pfx_q6m;  // the grouped pfmm leaves (fast prefill)
static void mx_load(void) {
  if (mx_fgu != NULL) {
    return;
  }
  const char* nm[13] = { "llb_mx_gu", "llb_mx_dn", "llb_mx_comb", "llb_mx_route", "llb_mx_topk", "llb_mx_group",
    "llb_mx_gather", "llb_mx_rgemm", "pfx_q4k_g", "pfx_q4k_m", "pfx_q5k_g", "pfx_q5k_m", "pfx_q6k_m" };
  CUfunction* fp[13] = { &mx_fgu, &mx_fdn, &mx_fcomb, &mx_froute, &mx_ftopk, &mx_fgroup, &mx_fgather, &mx_frg,
    &pfx_q4g, &pfx_q4m, &pfx_q5g, &pfx_q5m, &pfx_q6m };
  for (u32 i = 0; i < 13; i += 1) {
    if (cuModuleGetFunction(fp[i], gpu_lib, nm[i]) != CUDA_SUCCESS
      || (i >= 8 && cuFuncSetAttribute(*fp[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 * 1024) != CUDA_SUCCESS)) {
      err_fail("moe: cannot load the int8 expert kernels");
    }
  }
}
static bool moe_dp4a(void) {
  static int v = -1;
  if (v < 0) {
    const char* e = getenv("LLB_MOE_DP4A");
    v = e != NULL && atoi(e) == 1;
    if (v) {
      fprintf(stderr, "moe: LLB_MOE_DP4A=1 -- routed experts on int8 activations (dp4a tier, not exact)\n");
    }
  }
  return v;
}
static llb_dptr mx_dq;
static size_t mx_dq_have;

static void llb_moe_run(volatile WarpOp* o, u64 yp, u32 grid, const volatile u32* tw, u32 li) {
  u64 postp = o->w, fgp = o->k, fup = o->v, fdp = o->wn, xp = o->x, ap = o->r, base = o->qk;  // qk: the layer base
  u32 dm = llb_sh.d, ne = tw[26], nk = tw[29], ef = tw[27], sf = tw[28], fx = tw[25];
  u32 fg = fx & 15, fu = fx >> 4 & 15, fd = fx >> 8 & 15, fz = fx >> 12 & 1;
  u32 sg = tw[2] >> 28, su = tw[3] >> 28, sd = tw[4] >> 28;
  u64 rp = base + (tw[20] & 0x0fffffffu), gp = base + (tw[21] & 0x0fffffffu);
  u32 rbg = LLB_FM_RB(fg, dm), rbu = LLB_FM_RB(fu, dm), rbd = LLB_FM_RB(fd, ef);
  if (moe_mode < 0) {
    llb_moe_load(llb_sh);
  }
  const MoeL* m = &moe_l[li];
  u64 esg = (u64)(fz ? 2 : 1) * ef * rbg, esd = (u64)dm * rbd;
  size_t need = ((size_t)2 * ne + 4 + 2 * (size_t)nk + dm + (size_t)nk * ef) * 4;
  llb_scratch(&gpu_moe, &gpu_moe_have, need, "gpu_moe");
  // reports/cuda-moe-speed: the router's logits and the shared gate's next to each other (lg, sg), so
  // the two F32 GEMVs are one launch where their rows are adjacent in the layer (gguf2pack's name
  // order puts ffn_gate_inp_shexp right after ffn_gate_inp); the shared gate and up likewise (ggb, uub)
  llb_dptr lg = gpu_moe, sgl = lg + (u64)ne * 4, pvp = sgl + 4, sgo = pvp + (u64)ne * 4, idp = sgo + 3 * 4;
  llb_dptr wtp = idp + (u64)nk * 4, shd = wtp + (u64)nk * 4, act = shd + (u64)dm * 4;
  llb_dptr x1b = gpu_blk, h2b = x1b + dm * 4, ggb = h2b + dm * 4, uub = ggb + (u64)sf * 4, aab = uub + (u64)sf * 4;
  u32 n4 = dm, nsf = sf, cgd = dm / 4, cge = ef / 4, tkG = 1 + (sf + 1023) / 1024;
  // a GEMV's rows are independent of the grid (it moves rows between warps only): the F32 ones take
  // a warp a row, not the default grid's idle warps
  u32 gr1 = (ne + 4) / 4 < grid ? (ne + 4) / 4 : grid;
  if (!LLB_LAUNCH(gpu_rnadd, 1, 1, 1024, &xp, &ap, &postp, &x1b, &h2b, &n4)) {
    err_fail("device launch failed");
  }
  if (gp == rp + (u64)ne * dm * 4) {
    llb_kgemv(LLB_FM_F32, rp, dm, h2b, lg, ne + 1, gr1);
  } else {
    llb_kgemv(LLB_FM_F32, rp, dm, h2b, lg, ne, gr1);
    llb_kgemv(LLB_FM_F32, gp, dm, h2b, sgl, 1, 1);
  }
  if (su == sg && fup == fgp + (u64)sf * LLB_FM_RB(sg, dm)) {
    llb_kgemv(sg, fgp, dm, h2b, ggb, 2 * sf, grid);
  } else {
    llb_kgemv(sg, fgp, dm, h2b, ggb, sf, grid);
    llb_kgemv(su, fup, dm, h2b, uub, sf, grid);
  }
  // the top k, and the shared expert's silu in the same launch (blocks 1..)
  if (!LLB_LAUNCH(gpu_moetk, tkG, 1, 1024, &lg, &ne, &nk, &sgl, &pvp, &idp, &wtp, &sgo, &ggb, &uub, &aab, &nsf)) {
    err_fail("device launch failed");
  }
  // the shared expert's down inside llb_moe_dn where llb_kgemv would take llb_gemv_any for it (the
  // same leaf and order: no tuned body for sf columns, a K-quant, not LLB_Q4_DP4A's Q6_K planes);
  // else its own GEMV into shd
  bool dq = moe_dp4a();
  bool sfold = !dq && !llb_tuned(sd, sf) && (sd == LLB_FM_Q4_K || sd == LLB_FM_Q5_K || (sd == LLB_FM_Q6_K && !(llb_q4dp & 32)));
  u64 SDp = sfold ? fdp : 0;
  u32 rbs = LLB_FM_RB(sd, sf), cgs = sf / 4;
  if (!sfold) {
    llb_kgemv(sd, fdp, sf, aab, shd, dm, grid);
  }
  u64 Gp = m->g, Up = fz ? m->g + (u64)ef * rbg : m->u, Dp = m->d;
  llb_dptr ids = idp;
  if (moe_mode == 2) {
    // the k chosen experts into the staging slots (gate (+ up), down), then slot j is expert j
    if (!llb_read(moe_hid, idp, (size_t)nk * 4)) {
      err_fail("moe: cannot read the chosen experts back");
    }
    u64 eu = fz ? 0 : esg, sl = esg + eu + esd;
    for (u32 j = 0; j < nk; j += 1) {
      u64 e = moe_hid[j];
      unsigned char* hp = moe_pin + j * sl;
      if (e >= ne) {
        err_fail("moe: cannot stage an expert");
      }
      moe_pcopy(hp, moe_map + m->sg + e * esg, esg, hp + esg, fz ? NULL : moe_map + m->su + e * esg, eu,
        hp + esg + eu, moe_map + m->sd + e * esd, esd);
      if (cuMemcpyHtoDAsync(moe_stg + j * esg, hp, esg, NULL) != CUDA_SUCCESS
        || (!fz && cuMemcpyHtoDAsync(moe_stu + j * esg, hp + esg, esg, NULL) != CUDA_SUCCESS)
        || cuMemcpyHtoDAsync(moe_std + j * esd, hp + esg + eu, esd, NULL) != CUDA_SUCCESS) {
        err_fail("moe: cannot stage an expert");
      }
    }
    Gp = moe_stg, Up = fz ? moe_stg + (u64)ef * rbg : moe_stu, Dp = moe_std, ids = moe_slot;
  }
  if (dq) {
    // the dp4a tier: h and the k experts' act rows to q8_1, the int8 gate / up / down, then the
    // weighted rank-order sum + the gated shared expert + the residual (llb_mx_comb)
    mx_load();
    size_t qn = (size_t)dm + dm / 32 * 8 + (size_t)nk * ef + (size_t)nk * ef / 32 * 8 + (size_t)nk * dm * 4 + 256;
    llb_scratch(&mx_dq, &mx_dq_have, qn, "moe dp4a");
    llb_dptr hq = mx_dq, hd = hq + dm, aq = hd + dm / 32 * 8, ad = aq + (u64)nk * ef, out = ad + (u64)nk * ef / 32 * 8;
    out = (out + 15) & ~(llb_dptr)15;
    u64 nul = 0;
    u32 one = 1, gq = dm / 256, ga = nk * ef / 256, gu = (ef + 3) / 4, gd = ef / 32 <= 16 ? (dm + 7) / 8 : (dm + 3) / 4;
    u32 gc = (dm + 255) / 256;
    if (!LLB_LAUNCH(gpu_pfq8x, gq, 1, 256, &h2b, &hq, &hd)
      || !LLB_LAUNCH(mx_fgu, gu, nk, 128, &Gp, &Up, &esg, &rbg, &rbu, &fg, &fu, &dm, &hq, &hd, &ids, &nul, &nul, &act, &ef)
      || !LLB_LAUNCH(gpu_pfq8x, ga, 1, 256, &act, &aq, &ad)
      || !LLB_LAUNCH(mx_fdn, gd, nk, 128, &Dp, &esd, &rbd, &fd, &ef, &aq, &ad, &ids, &nul, &out, &dm)
      || !LLB_LAUNCH(mx_fcomb, gc, one, 256, &out, &wtp, &nul, &nk, &shd, &sgo, &x1b, &yp, &dm)) {
      err_fail("device launch failed");
    }
    return;
  }
  if (!LLB_LAUNCH(gpu_moegu, (ef + 3) / 4, nk, 128, &Gp, &Up, &esg, &rbg, &rbu, &fg, &fu, &cgd, &h2b, &ids, &act, &ef)
    || !LLB_LAUNCH(gpu_moedn, (dm + 3) / 4, 1, 128, &Dp, &esd, &rbd, &fd, &cge, &act, &ids, &wtp, &nk, &ef,
      &x1b, &shd, &sgo, &yp, &n4, &SDp, &rbs, &sd, &cgs, &aab)) {
    err_fail("device launch failed");
  }
}

#endif
