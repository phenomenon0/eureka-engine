// host/llb_batch_impl.h — Native lockstep & continuous batching (llb_bx_*).
// Inlined into host/llb_host.c by tools/payload-host.patch.
#ifndef LLB_BATCH_IMPL_H
#define LLB_BATCH_IMPL_H

// BATCH-NATIVE (env LLB_BATCH=N, 2..8; unset, 0 or 1 = off and nothing below runs): N decide
// sequences in one forward a step. dual.c hands a decide_batch's K sequences (K <= BX_K) to
// llb_bx_plan and names the running request's one with llb_bx_select (by its ids). A step is
// one pass over the <= N rows holding an item (row r = its item at that item's own pos). Each
// layer's launches are recorded once per row (llb_graph's recorder: the same chains, args and
// order llb_pass_run would issue, on the row's own state and scratch) and issued interleaved:
// the exact-tier pair GEMVs (Q4_K / Q5_K / Q6_K / Q4_K + residual) as one llb_bx_* launch for
// all rows (one weight read; row t's arithmetic is the T = 1 kernel's: payload-batch.patch),
// every other launch row by row. A row's state (GDN conv ring + S, KV slots by position,
// x ping-pong, 81920-float scratch) is its own, so no row reads another's, and no launch's
// shape depends on its row's pos (pos rides as an argument), so rows at different positions
// record the same chain.
// BATCH-NATIVE-2 stage 3 (continuous batching): the lockstep is resumable. A planned
// request's first step runs it only until that request's item is done: its hidden rows and
// four words go to the host and its row is free. At every step boundary a free row takes the
// plan's next item, on a zeroed state or on the shared prefix's snapshot (stage 2), so the N
// rows stay full while items remain and an item is answered when it is done, not when its
// group is. The request's prompt steps are then served from its host rows (the fast tier's
// cue, pf_mark, turns the deferred steps into one batch op) and its last step gets the four
// words. The live single-sequence state (pass_*) is never touched. Off: llb_bx_select is
// never called and bx_take returns false.
#define BX_R 8
#define BX_K 256
typedef struct {
  u32 kvcap;
  size_t blk_bytes, atts_bytes;
  llb_dptr b[LLB_MAXL], S[LLB_MAXL], kc[LLB_MAXL], vc[LLB_MAXL], x[3], blk, hid, y, atts;
  u32 r[LLB_MAXL];
  CUstream st;  // the row's launches; rows join only at the T-row GEMVs (bx_issue)
  CUevent ev;
} BxSeq;
typedef struct {
  u32 n, cap, *ids;
  u32 st;          // 0 queued, 1 on a row, 2 done (rows and words on the host), 3 served
  float* hh;       // done: its n hidden rows
  size_t hcap;
  float y[4];      // done: its last step's four words
} BxItem;
typedef struct { LlbGNode q[256]; unsigned char b[256 * 128]; u32 n, nb; } BxRec;
static int bx_max = -1;
static BxSeq bx_s[BX_R], bx_pf;  // the rows; the shared prefix's snapshot (state at bx_L)
static BxItem bx_it[BX_K];
static u32 bx_nk, bx_nr, bx_next, bx_L, bx_tok, bx_steps;  // items, rows, next to admit, prefix
static u32 bx_t[BX_R];  // row r's pos
static int bx_ri[BX_R];  // row r's item; -1 free
static bool bx_live;  // the plan's rows are set up (bx_begin ran)
static int bx_cur = -1;
static WarpOp bx_o;  // stage 3b: the step's model words, dT, shape and grid, kept from bx_begin
static u32 bx_dT, bx_grid;
static LlbShape bx_sh;
static CUfunction bx_f[4][3];
static llb_dptr bx_dummy;
static BxRec bx_rec[BX_R];
static double bx_ms;
// LLB_BATCH_PROF=1: a sync around each issued node, its ms into [twin GEMVs, row-by-row launches];
// =2 (BATCH-NATIVE-2, the CUDA-graph lever's gate): per step, the host's issue ms and the step's ms
// to a sync after it, into [issue, step]
static int bx_prof = -1;
static double bx_pt[2];
// BATCH-NATIVE-2 lever 1 (LLB_BATCH_GRAPH=1; unset = off): a step's row launches (embed, every layer
// with its twin joins, the final norm) are captured across the row streams into one CUDA graph and
// launched as one; the next step updates the instantiated graph in place (cuGraphExecUpdate: the same
// kernels, new args), and a changed row set (an item done or admitted) instantiates it again. The
// launches, their args and their order per row are the uncaptured ones, so each row's arithmetic is.
static int bx_graph = -1;
static CUgraphExec bx_ge;
static CUevent bx_fork;
static u32 bx_gstat[2];  // instantiations, in-place updates
static double bx_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

// BATCH-NATIVE-2: the corpus bump (H_BUMP, 1 KB pages handed out and never returned to it)
// for dual.c's LLB_MEMPROBE line; a 4-byte device read, so the host page stays put
unsigned llb_heap_bump(void) {
  u32 v = 0;
  return cuMemcpyDtoH(&v, (CUdeviceptr)(uintptr_t)a32_at(CORPUS, H_BUMP), 4) == CUDA_SUCCESS ? v : 0;
}

int llb_bx_max(void) {
  if (bx_max < 0) {
    const char* e = getenv("LLB_BATCH");
    bx_max = e != NULL && atoi(e) >= 2 && atoi(e) <= BX_R ? atoi(e) : 0;
    if (bx_max) {
      fprintf(stderr, "native batch on: up to %d decide sequences a forward (exact per item)\n", bx_max);
    }
  }
  return bx_max;
}

// the next decide_batch's sequences (k <= BX_K; ids copied); k = 0 clears the plan
void llb_bx_plan(const int* const* ids, const unsigned* n, unsigned k) {
  bx_nk = 0, bx_live = false, bx_cur = -1, bx_next = 0;  // FOLD-BEND-ALL: a new plan has not started (stage 3b reads bx_next)
  if (llb_bx_max() < 2 || k < 2 || k > BX_K) {
    return;
  }
  for (u32 j = 0; j < k; j += 1) {
    BxItem* q = &bx_it[j];
    if (n[j] < 2) {
      return;  // a one-token prompt has no deferred steps to serve: no plan
    }
    if (n[j] > q->cap) {
      q->ids = realloc(q->ids, (size_t)n[j] * 4);
      if (!q->ids) err_fail("native batch: cannot allocate the ids");
      q->cap = n[j];
    }
    q->n = n[j], q->st = 0;
    for (u32 t = 0; t < n[j]; t += 1) q->ids[t] = (u32)ids[j][t];
  }
  bx_nk = k;
}

// the running request's sequence (its ids): the first equal item not yet served, else the
// first equal one (a repeat is served again from its rows); NULL = none
void llb_bx_select(const int* ids, unsigned n) {
  bx_cur = -1;
  for (int pass = 0; ids && pass < 2 && bx_cur < 0; pass += 1) {
    for (u32 j = 0; j < bx_nk; j += 1) {
      bool eq = bx_it[j].n == n && (pass || bx_it[j].st != 3);
      for (u32 t = 0; eq && t < n; t += 1) eq = bx_it[j].ids[t] == (u32)ids[t];
      if (eq) {
        bx_cur = (int)j;
        break;
      }
    }
  }
}

// kind of a recorded launch: 1..4 = a pair GEMV with a T-row twin, 0 = row by row
static int bx_kind(CUfunction f) {
  return f == gpu_warpk ? 1 : f == gpu_warp5 ? 2 : f == gpu_warp6 ? 3 : f == gpu_warpke ? 4 : 0;
}

static void bx_load(void) {
  static const char* nm[4] = { "q4k", "q5k", "q6k", "q4kr" };
  static const u32 tv[3] = { 2, 4, 8 };
  char b[32];
  for (u32 k = 0; k < 4; k += 1) {
    for (u32 j = 0; j < 3; j += 1) {
      snprintf(b, sizeof b, "llb_bx_%s_%u", nm[k], tv[j]);
      if (cuModuleGetFunction(&bx_f[k][j], gpu_lib, b) != CUDA_SUCCESS) {
        err_fail("native batch: the llb_bx kernels are missing (payload-batch.patch)");
      }
    }
  }
  bx_dummy = pass_zero(1u << 18);
  for (u32 r = 0; r < BX_R; r += 1) {
    if (cuStreamCreate(&bx_s[r].st, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS
      || cuEventCreate(&bx_s[r].ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
      err_fail("native batch: cannot create the row streams");
    }
  }
}

static void bx_go(CUstream st, CUfunction f, u32 gx, u32 gy, u32 bx, u32 sm, void** a) {
  if (cuLaunchKernel(f, gx, gy, 1, bx, 1, 1, sm, st, a, NULL) != CUDA_SUCCESS) {
    err_fail("device launch failed");
  }
}

static llb_dptr bx_need(llb_dptr p, size_t bytes, bool zero) {
  if (p) {
    return zero && !llb_zero(p, bytes) ? (err_fail("native batch: cannot reset a row"), 0) : p;
  }
  return pass_zero((bytes + 3) / 4);
}

// the recorded args of node q: arg i's bytes
static const unsigned char* bx_arg(const BxRec* rc, const LlbGNode* q, u32 i) {
  const unsigned short* z;
  llb_psz(q->f, q->na, &z);
  u32 at = q->off;
  for (u32 j = 0; j < i; j += 1) at += ((u32)z[j] + 7) & ~7u;
  return rc->b + at;
}

// issue the na rows' recorded launches, node by node: the pair GEMVs as T-row launches
static void bx_issue(u32 na, const u32* act) {
  u32 nn = bx_rec[0].n;
  for (u32 a = 1; a < na; a += 1) {
    if (bx_rec[a].n != nn) err_fail("native batch: rows recorded different chains");
  }
  if (bx_prof < 0) bx_prof = getenv("LLB_BATCH_PROF") != NULL ? atoi(getenv("LLB_BATCH_PROF")) : 0;
  for (u32 k = 0; k < nn; k += 1) {
    const LlbGNode* q0 = &bx_rec[0].q[k];
    double tp = bx_prof == 1 && llb_sync() ? bx_now() : 0;
    int kind = bx_kind(q0->f);
    bool same = true;
    u32 W0[2], cg = 0, n = 0, d = 0;
    u64 W = 0;
    if (kind) {
      memcpy(&W, bx_arg(&bx_rec[0], q0, 0), 8);
      memcpy(&W0[0], bx_arg(&bx_rec[0], q0, 1), 4);
      memcpy(&cg, bx_arg(&bx_rec[0], q0, 2), 4);
      memcpy(&n, bx_arg(&bx_rec[0], q0, 5), 4);
      memcpy(&d, bx_arg(&bx_rec[0], q0, 6), 4);
      // the T = 1 kernel takes the pair body exactly there (llb_warp_q4k / _q6k); q5k / q4kr always
      same = na > 1 && ((kind != 1 && kind != 3) || (cg % 256 == 0 && d >= 9 && d <= 13));
    }
    for (u32 a = 0; a < na; a += 1) {
      const LlbGNode* q = &bx_rec[a].q[k];
      if (q->f != q0->f || q->gx != q0->gx || q->gy != q0->gy || q->bx != q0->bx || q->sm != q0->sm || q->na != q0->na) {
        err_fail("native batch: rows recorded different launches");
      }
      if (kind && same) {
        u64 w;
        u32 v[4];
        memcpy(&w, bx_arg(&bx_rec[a], q, 0), 8);
        memcpy(&v[0], bx_arg(&bx_rec[a], q, 1), 4);
        memcpy(&v[1], bx_arg(&bx_rec[a], q, 2), 4);
        memcpy(&v[2], bx_arg(&bx_rec[a], q, 5), 4);
        memcpy(&v[3], bx_arg(&bx_rec[a], q, 6), 4);
        same = w == W && v[0] == W0[0] && v[1] == cg && v[2] == n && v[3] == d;
      }
    }
    if (kind && same) {
      for (u32 a0 = 0; a0 < na; a0 += 8) {
        u32 m = na - a0 < 8 ? na - a0 : 8, ti = m <= 2 ? 0 : m <= 4 ? 1 : 2, T = 2u << ti;
        struct { u64 x[8], y[8], e[8]; } B;
        for (u32 t = 0; t < T; t += 1) {
          u32 a = a0 + (t < m ? t : 0);
          memcpy(&B.x[t], bx_arg(&bx_rec[a], &bx_rec[a].q[k], 3), 8);
          memcpy(&B.y[t], bx_arg(&bx_rec[a], &bx_rec[a].q[k], 4), 8);
          B.e[t] = 0;
          if (kind == 4) memcpy(&B.e[t], bx_arg(&bx_rec[a], &bx_rec[a].q[k], 7), 8);
          if (t >= m) B.y[t] = bx_dummy;  // a pad row: row a0's x into a scratch y
        }
        u32 rb = W0[0];
        // join: the twin runs on row a0's stream after every row's inputs, then the rows wait on it
        CUstream s0 = bx_s[act[a0]].st;
        for (u32 a = a0 + 1; a < a0 + m; a += 1) {
          if (cuEventRecord(bx_s[act[a]].ev, bx_s[act[a]].st) != CUDA_SUCCESS
            || cuStreamWaitEvent(s0, bx_s[act[a]].ev, 0) != CUDA_SUCCESS) err_fail("native batch: join failed");
        }
        void* ta[] = { &W, &rb, &cg, &B, &n, &d };
        bx_go(s0, bx_f[kind - 1][ti], q0->gx, 1, q0->bx, 0, ta);
        if (cuEventRecord(bx_s[act[a0]].ev, s0) != CUDA_SUCCESS) err_fail("native batch: join failed");
        for (u32 a = a0 + 1; a < a0 + m; a += 1) {
          if (cuStreamWaitEvent(bx_s[act[a]].st, bx_s[act[a0]].ev, 0) != CUDA_SUCCESS) err_fail("native batch: join failed");
        }
      }
      if (bx_prof == 1 && llb_sync()) bx_pt[0] += bx_now() - tp;
      continue;
    }
    for (u32 a = 0; a < na; a += 1) {
      void* args[64];
      CUDA_KERNEL_NODE_PARAMS p;
      llb_gparams(&p, &bx_rec[a].q[k], bx_rec[a].b, args);
      bx_go(bx_s[act[a]].st, p.func, p.gridDimX, p.gridDimY, p.blockDimX, p.sharedMemBytes, args);
    }
    if (bx_prof == 1 && llb_sync()) bx_pt[1] += bx_now() - tp;
  }
}

static void bx_keep(BxRec* rc) {
  if (llb_gn > 256 || llb_gb > sizeof rc->b) err_fail("native batch: a row's layer chain is too long");
  memcpy(rc->q, llb_gq, llb_gn * sizeof *llb_gq);
  memcpy(rc->b, llb_gqb, llb_gb);
  rc->n = llb_gn, rc->nb = llb_gb;
  llb_grec = 0, llb_gn = 0, llb_gb = 0;
}

static u64 bx_p2(u64 n) {
  u64 p = 1;
  while (p < n) p <<= 1;
  return p;
}

static size_t bx_blk_bytes(LlbShape sh) {
  u64 d = sh.d, f = sh.f, qa = (u64)sh.nh * sh.hd, kv = (u64)sh.nkv * sh.hd, lv = (u64)sh.lvh * sh.sd;
  u64 lvh = sh.lvh, cv = 2 * (u64)sh.lkh * sh.sd + lv, e18 = 4 * lv + 4 * lvh + cv, hb = e18 > 39040 ? e18 : 39040;
  u64 nb = 2 * d + 3 * f;
  nb = nb > 2 * d + 2 * f + bx_p2(f) ? nb : 2 * d + 2 * f + bx_p2(f);
  nb = nb > d + bx_p2(d) ? nb : d + bx_p2(d);
  nb = nb > hb + bx_p2(d) ? nb : hb + bx_p2(d);
  nb = nb > e18 + bx_p2(lv) ? nb : e18 + bx_p2(lv);
  nb = nb > e18 + lv ? nb : e18 + lv;
  nb = nb > 6 * qa + d + 3 * kv ? nb : 6 * qa + d + 3 * kv;
  nb = nb > 2 * qa + bx_p2(d) ? nb : 2 * qa + bx_p2(d);
  nb = nb > qa + bx_p2(qa) ? nb : qa + bx_p2(qa);
  if (nb < 81920) nb = 81920;
  return (size_t)nb * 4;
}

// a row's (or the snapshot's) state for items of up to mx positions; row: also its x ping-pong,
// scratch, head words and attention scratch (works on ALL dense Qwen3.5 shapes & all KV types)
static void bx_alloc(BxSeq* q, u32 mx, u32 nl, LlbShape sh, bool row) {
  u32 d = sh.d, cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd, kv = sh.nkv * sh.hd;
  size_t rbytes = llb_kv_row_bytes(kv);
  bool grow = mx > q->kvcap;
  for (u32 i = 0; i < nl; i += 1) {
    if (llb_full(i)) {
      if (grow && q->kc[i]) cuMemFree(q->kc[i]), cuMemFree(q->vc[i]), q->kc[i] = q->vc[i] = 0;
      q->kc[i] = bx_need(q->kc[i], (size_t)mx * rbytes, false);
      q->vc[i] = bx_need(q->vc[i], (size_t)mx * rbytes, false);
    } else {
      q->b[i] = bx_need(q->b[i], 4 * (size_t)cv * 4, false);
      q->S[i] = bx_need(q->S[i], (size_t)sh.lvh * sh.sd * sh.sd * 4, false);
    }
  }
  if (grow && q->hid) cuMemFree(q->hid), q->hid = 0;
  q->kvcap = grow ? mx : q->kvcap;
  q->hid = bx_need(q->hid, (size_t)q->kvcap * d * 4, false);
  if (row) {
    size_t blkb = bx_blk_bytes(sh);
    size_t fd_bytes = (size_t)sh.nh * 256 * 260 * 4;
    size_t attb = (llb_kv_type != 0 || pass_dT > 17) ? fd_bytes : (size_t)2 * sh.nh * ((size_t)1 << (pass_dT > 17 ? pass_dT : 17)) * 4;
    for (u32 b = 0; b < 3; b += 1) q->x[b] = bx_need(q->x[b], (size_t)d * 4, false);
    if (q->blk && blkb > q->blk_bytes) cuMemFree(q->blk), q->blk = 0;
    q->blk = bx_need(q->blk, blkb, false);
    q->blk_bytes = blkb;
    q->y = bx_need(q->y, 16, false);
    if (q->atts && attb > q->atts_bytes) cuMemFree(q->atts), q->atts = 0;
    q->atts = bx_need(q->atts, attb, false);
    q->atts_bytes = attb;
  }
}

// row r takes item j (between steps, the device idle): a zeroed state at pos 0, as stage 1's
// rows began, and for j > 0 with a shared prefix the snapshot's (GDN ring + S + ring index,
// KV slots [0, L), hidden rows [0, L)) at pos L: what the item's own L steps would have left
static void bx_admit(u32 r, u32 j, u32 nl, LlbShape sh) {
  BxSeq* q = &bx_s[r];
  u32 d = sh.d, cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd, kv = sh.nkv * sh.hd, L = j > 0 ? bx_L : 0;
  size_t rbytes = llb_kv_row_bytes(kv);
  bool ok = llb_zero(q->blk, q->blk_bytes);
  for (u32 i = 0; ok && i < nl; i += 1) {
    if (llb_full(i)) {
      ok = llb_zero(q->kc[i], (size_t)q->kvcap * rbytes) && llb_zero(q->vc[i], (size_t)q->kvcap * rbytes)
        && (!L || (llb_copy(q->kc[i], bx_pf.kc[i], (size_t)L * rbytes) && llb_copy(q->vc[i], bx_pf.vc[i], (size_t)L * rbytes)));
    } else {
      ok = L ? llb_copy(q->b[i], bx_pf.b[i], 4 * (size_t)cv * 4) && llb_copy(q->S[i], bx_pf.S[i], (size_t)sh.lvh * sh.sd * sh.sd * 4)
        : llb_zero(q->b[i], 4 * (size_t)cv * 4) && llb_zero(q->S[i], (size_t)sh.lvh * sh.sd * sh.sd * 4);
      q->r[i] = L ? bx_pf.r[i] : 0;
    }
  }
  if (ok && L) ok = llb_copy(q->hid, bx_pf.hid, (size_t)L * d * 4);
  if (!ok) err_fail("native batch: cannot set up a row");
  bx_t[r] = L, bx_ri[r] = (int)j, bx_it[j].st = 1;
}

// at a step boundary: every free row takes the plan's next item
static void bx_fill(u32 nl, LlbShape sh) {
  bool any = false;
  for (u32 r = 0; r < bx_nr && bx_next < bx_nk; r += 1) {
    if (bx_ri[r] >= 0) continue;
    if (!any && !llb_sync()) err_fail("native batch: the device failed before an admission");
    any = true;
    bx_admit(r, bx_next++, nl, sh);
  }
  if (any && !llb_sync()) err_fail("native batch: cannot set up a row");
}

// one lockstep step over the na rows act[], each at its item's pos: hidden rows into the row's
// store; an item at its last pos also takes the head (llb_pass_run's fold: head + amax into its
// four words), then its rows and words go to the host and its row is free
static void bx_step(volatile WarpOp* o, u32 dT, LlbShape sh, u32 grid, u32 na, const u32* act) {
  u32 nl = o->d, d = sh.d, cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
  u32 rbe = LLB_FM_RB(o->bb, d);
  llb_dptr blk0 = gpu_blk, atts0 = gpu_atts, cur[BX_R];
  double tp0 = bx_prof == 2 ? bx_now() : 0;
  if (bx_graph < 0) bx_graph = getenv("LLB_BATCH_GRAPH") != NULL && atoi(getenv("LLB_BATCH_GRAPH")) == 1;
  CUstream s0 = bx_s[act[0]].st;
  if (bx_graph) {
    if ((!bx_fork && cuEventCreate(&bx_fork, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
      || cuStreamBeginCapture(s0, CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS
      || cuEventRecord(bx_fork, s0) != CUDA_SUCCESS) err_fail("native batch: cannot capture a step");
    for (u32 a = 1; a < na; a += 1) {
      if (cuStreamWaitEvent(bx_s[act[a]].st, bx_fork, 0) != CUDA_SUCCESS) err_fail("native batch: cannot capture a step");
    }
  }
  for (u32 a = 0; a < na; a += 1) {
    BxSeq* q = &bx_s[act[a]];
    u64 er = o->r + (u64)bx_it[bx_ri[act[a]]].ids[bx_t[act[a]]] * rbe;
    u32 c4 = d;
    llb_dptr x0 = q->x[0];
    void* ea[] = { &er, &c4, &x0 };
    bx_go(q->st, o->bb == LLB_FM_Q4_K ? gpu_embedk : o->bb == LLB_FM_Q6_K ? gpu_embed6 : gpu_embed, (c4 + 255) / 256, 1, 256, 0, ea);
    cur[a] = x0;
  }
  for (u32 i = 0; i < nl; i += 1) {
    bool full = llb_full(i);
    u64 base = gpu_mail->pw[i];
    u32 p[20];
    for (u32 f = 0; f < 20; f += 1) {
      p[f] = gpu_mail->pt[i][f] & 0x0fffffffu;
    }
    for (u32 a = 0; a < na; a += 1) {
      BxSeq* q = &bx_s[act[a]];
      u32 c = dT | bx_t[act[a]] << 5;
      gpu_blk = q->blk, gpu_atts = q->atts;
      llb_grec = 1, llb_gn = 0, llb_gb = 0;
      WarpOp at = {0};
      at.w = base; at.x = cur[a]; at.brg = o->brg; at.bro = o->bro; at.ban = p[0];
      if (full) {
        at.k = q->kc[i]; at.v = q->vc[i];
        at.bq = p[14]; at.bg = p[15]; at.bb = p[16];
        at.ba = p[17]; at.bsa = p[18]; at.bdt = p[19];
        at.c = c; at.fm = 1;
        llb_fulb_run(&at, q->x[2], grid, gpu_mail->pt[i]);
      } else {
        u32 rr = q->r[i];
        q->r[i] = rr + 1;
        at.k  = q->b[i] + (u64)(rr % 4) * cv * 4;
        at.v  = q->b[i] + (u64)((rr + 1) % 4) * cv * 4;
        at.wn = q->b[i] + (u64)((rr + 2) % 4) * cv * 4;
        at.qk = q->b[i] + (u64)((rr + 3) % 4) * cv * 4;
        at.r  = q->S[i];
        at.c = p[5]; at.bq = p[6]; at.bg = p[7]; at.bb = p[8]; at.ba = p[9];
        at.bsa = p[10]; at.bdt = p[11]; at.bcv = p[12]; at.bsn = p[13];
        llb_linb_run(&at, q->x[2], grid, gpu_mail->pt[i]);
      }
      WarpOp ff = {0};
      ff.w = base + p[1]; ff.k = base + p[2]; ff.v = base + p[3]; ff.wn = base + p[4];
      ff.x = cur[a]; ff.r = q->x[2]; ff.n = sh.d; ff.rb = o->brg; ff.d = o->rb; ff.fm = 1;
      llb_dptr nxt = q->x[cur[a] == q->x[0] ? 1 : 0];
      llb_fbn_run(&ff, nxt, grid, gpu_mail->pt[i]);
      bx_keep(&bx_rec[a]);
      cur[a] = nxt;
    }
    gpu_blk = blk0, gpu_atts = atts0;
    bx_issue(na, act);
  }
  for (u32 a = 0; a < na; a += 1) {
    BxSeq* q = &bx_s[act[a]];
    u64 wn = o->k, op2 = q->hid + (u64)bx_t[act[a]] * d * 4;
    u32 n4 = d;
    void* na4[] = { &cur[a], &wn, &op2, &n4 };
    bx_go(q->st, gpu_rnorm, 1, 1, 1024, 0, na4);
  }
  if (bx_graph) {
    CUgraph g = NULL;
    CUgraphExecUpdateResultInfo ui;
    for (u32 a = 1; a < na; a += 1) {
      if (cuEventRecord(bx_s[act[a]].ev, bx_s[act[a]].st) != CUDA_SUCCESS
        || cuStreamWaitEvent(s0, bx_s[act[a]].ev, 0) != CUDA_SUCCESS) err_fail("native batch: cannot capture a step");
    }
    if (cuStreamEndCapture(s0, &g) != CUDA_SUCCESS) err_fail("native batch: cannot capture a step");
    if (bx_ge && cuGraphExecUpdate(bx_ge, g, &ui) == CUDA_SUCCESS) {
      bx_gstat[1] += 1;
    } else {
      if (bx_ge) cuGraphExecDestroy(bx_ge);
      if (cuGraphInstantiate(&bx_ge, g, 0) != CUDA_SUCCESS) err_fail("native batch: cannot instantiate a step");
      bx_gstat[0] += 1;
    }
    if (cuGraphLaunch(bx_ge, s0) != CUDA_SUCCESS || cuGraphDestroy(g) != CUDA_SUCCESS) err_fail("native batch: graph launch failed");
  }
  bool fin = false;
  for (u32 a = 0; a < na; a += 1) {
    BxSeq* q = &bx_s[act[a]];
    u32 t = bx_t[act[a]];
    u64 wo = o->v, op2 = q->hid + (u64)t * d * 4, lg = gpu_logit, yp = q->y;
    u32 n4 = d, nh = o->gm, rq = o->bq, cg = o->bq / 17 * 4, dh = llb_cdepth(d);
    bool q8 = o->bg == LLB_FM_Q8_0;
    if (t + 1 == bx_it[bx_ri[act[a]]].n) {  // the last position: llb_pass_run's head chain (null stream, after the row)
      if (cuStreamSynchronize(bx_graph ? s0 : q->st) != CUDA_SUCCESS) err_fail("native batch: a row failed on the device");
      if ((q8 && !LLB_LAUNCH(gpu_warpq, grid, 1, 128, &wo, &rq, &cg, &op2, &lg, &nh, &dh))) {
        err_fail("device launch failed");
      }
      if (!q8) {
        llb_kgemv(o->bg, wo, n4, op2, lg, nh, grid);
      }
      if (!LLB_LAUNCH(gpu_amaxp, AMAX_G, 1, AMAX_T, &lg, &nh, &yp)
        || !LLB_LAUNCH(gpu_amax, 1, 1, AMAX_G, &lg, &nh, &yp)) {
        err_fail("device launch failed");
      }
      fin = true;
    }
  }
  bx_tok += na, bx_steps += 1;
  if (bx_prof == 2) {
    bx_pt[0] += bx_now() - tp0;
    if (!llb_sync()) err_fail("native batch: a row failed on the device");
    bx_pt[1] += bx_now() - tp0;
  }
  if (fin && !llb_sync()) err_fail("native batch: a row failed on the device");
  for (u32 a = 0; a < na; a += 1) {
    u32 r = act[a];
    BxItem* it = &bx_it[bx_ri[r]];
    bx_t[r] += 1;
    if (bx_t[r] < it->n) continue;
    if ((size_t)it->n * d > it->hcap) {
      it->hcap = (size_t)it->n * d;
      it->hh = realloc(it->hh, it->hcap * 4);
      if (!it->hh) err_fail("native batch: cannot allocate an item's hidden rows");
    }
    if (!llb_read(it->hh, bx_s[r].hid, (size_t)it->n * d * 4) || !llb_read(it->y, bx_s[r].y, 16)) {
      err_fail("native batch: cannot read a done row");
    }
    it->st = 2, bx_ri[r] = -1;
  }
}

static double bx_since(const struct timespec* t0) {
  struct timespec t1;
  clock_gettime(CLOCK_MONOTONIC, &t1);
  return (t1.tv_sec - t0->tv_sec) * 1e3 + (t1.tv_nsec - t0->tv_nsec) * 1e-6;
}

// the plan's first request: rows sized for its longest item, item 0 on row 0; with a shared
// prefix (LLB_BATCH_PREFIX, default on; 0 = off: the longest prefix every item's ids share,
// capped so each keeps its last step) row 0 runs it alone and its state at L is the snapshot
// every other item starts from (equal ids on an equal state give equal bits); then every row
// takes an item
static void bx_begin(volatile WarpOp* o, LlbShape sh) {
  struct timespec ts0;
  clock_gettime(CLOCK_MONOTONIC, &ts0);
  if (!bx_f[0][0]) bx_load();
  if (!llb_sync()) err_fail("native batch: the device failed before the batch");
  u32 nl = o->d, mx = 0;
  const char* pe = getenv("LLB_BATCH_PREFIX");
  u32 L = pe != NULL && atoi(pe) == 0 ? 0 : ~0u;
  for (u32 j = 0; j < bx_nk; j += 1) {
    u32 m = 0, lim = bx_it[j].n < bx_it[0].n ? bx_it[j].n : bx_it[0].n;
    while (m < lim && bx_it[j].ids[m] == bx_it[0].ids[m]) m += 1;
    L = m < L ? m : L;
    L = bx_it[j].n - 1 < L ? bx_it[j].n - 1 : L;
    mx = bx_it[j].n > mx ? bx_it[j].n : mx;
  }
  bx_L = L;
  bx_nr = bx_nk < (u32)bx_max ? bx_nk : (u32)bx_max;
  for (u32 r = 0; r < bx_nr; r += 1) bx_alloc(&bx_s[r], mx, nl, sh, true), bx_ri[r] = -1;
  if (L > 0) bx_alloc(&bx_pf, L, nl, sh, false);
  bx_next = 0, bx_tok = 0, bx_steps = 0, bx_live = true;
  memcpy(&bx_o, (const void*)o, sizeof bx_o);
  bx_sh = sh;
  bx_admit(0, bx_next++, nl, sh);
  if (!llb_sync()) err_fail("native batch: cannot set up a row");
  bx_ms = bx_since(&ts0);
}

// the second half of bx_begin, inside the step loop: at pos L row 0's state becomes the snapshot
static void bx_snap(u32 nl, LlbShape sh) {
  u32 d = sh.d, cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd, kv = sh.nkv * sh.hd, L = bx_L;
  BxSeq* q0 = &bx_s[0];
  if (!llb_sync()) err_fail("native batch: the shared prefix failed on the device");
  bool ok = llb_copy(bx_pf.hid, q0->hid, (size_t)L * d * 4);
  for (u32 i = 0; ok && i < nl; i += 1) {
    if (llb_full(i)) {
      size_t rbytes = llb_kv_row_bytes(kv);
      ok = llb_copy(bx_pf.kc[i], q0->kc[i], (size_t)L * rbytes) && llb_copy(bx_pf.vc[i], q0->vc[i], (size_t)L * rbytes);
    } else {
      ok = llb_copy(bx_pf.b[i], q0->b[i], 4 * (size_t)cv * 4) && llb_copy(bx_pf.S[i], q0->S[i], (size_t)sh.lvh * sh.sd * sh.sd * 4);
      bx_pf.r[i] = q0->r[i];
    }
  }
  if (!ok || !llb_sync()) err_fail("native batch: cannot snapshot the shared prefix");
}

// one lockstep step (the prefix's snapshot and the fill around it); between steps free rows take
// the next items
static void bx_advance(volatile WarpOp* o, u32 dT, LlbShape sh, u32 grid) {
  u32 nl = o->d;
  {
    u32 act[BX_R], na = 0;
    if (bx_next == 1 && bx_t[0] == bx_L) {  // the prefix is done (or empty): snapshot, then fill
      if (bx_L > 0 && bx_nk > 1) bx_snap(nl, sh);
      bx_fill(nl, sh);
    }
    for (u32 r = 0; r < bx_nr; r += 1) {
      if (bx_ri[r] >= 0) act[na++] = r;
    }
    if (na == 0) err_fail("native batch: a planned item never ran");
    bx_step(o, dT, sh, grid, na, act);
    if (bx_next > 1 || bx_nk == 1) bx_fill(nl, sh);
  }
}

// every item on the host: the plan's line, and its rows may be reused by the next plan
static void bx_end(void) {
  bool all = bx_next == bx_nk;
  for (u32 r = 0; all && r < bx_nr; r += 1) all = bx_ri[r] < 0;
  if (all && bx_live) {
    u32 tok = 0;
    for (u32 k = 0; k < bx_nk; k += 1) tok += bx_it[k].n;
    fprintf(stderr, "native batch: %u sequences, %u tokens, %u steps (shared prefix %u, %u rows, %u row-steps), %.1f ms\n",
      bx_nk, tok, bx_steps, bx_L, bx_nr, bx_tok, bx_ms);
    if (bx_prof == 1) fprintf(stderr, "native batch prof: twin GEMVs %.1f ms, row-by-row %.1f ms\n", bx_pt[0], bx_pt[1]);
    if (bx_prof == 2) fprintf(stderr, "native batch prof2: host issue %.1f ms, step to sync %.1f ms (%u steps)\n", bx_pt[0], bx_pt[1], bx_steps);
    if (bx_graph > 0) fprintf(stderr, "native batch graph: %u instantiations, %u in-place updates\n", bx_gstat[0], bx_gstat[1]), bx_gstat[0] = bx_gstat[1] = 0;
    bx_pt[0] = bx_pt[1] = 0;
    bx_live = false;
  }
}

// run the lockstep until item j is done
static void bx_until(volatile WarpOp* o, u32 dT, LlbShape sh, u32 grid, u32 j) {
  struct timespec ts0;
  clock_gettime(CLOCK_MONOTONIC, &ts0);
  bx_dT = dT, bx_grid = grid;
  while (bx_it[j].st < 2) bx_advance(o, dT, sh, grid);
  bx_ms += bx_since(&ts0);
  bx_end();
}

// stage 3b (dual.c, LLB_BATCH_OOO=1): the plan item to answer next: one already done and not yet
// served, else the lockstep runs until one is; -1 = the plan has not started (its first request
// starts it) or every item is served
int llb_bx_next_done(void) {
  if (bx_nk == 0 || (!bx_live && bx_next == 0)) return -1;
  struct timespec ts0;
  clock_gettime(CLOCK_MONOTONIC, &ts0);
  int got = -1;
  for (;;) {
    for (u32 j = 0; got < 0 && j < bx_nk; j += 1) {
      if (bx_it[j].st == 2) got = (int)j;
    }
    bool run = false;
    for (u32 r = 0; r < bx_nr; r += 1) run = run || bx_ri[r] >= 0;
    if (got >= 0 || (!run && bx_next >= bx_nk)) break;
    bx_advance(&bx_o, bx_dT, bx_sh, bx_grid);
  }
  bx_ms += bx_since(&ts0);
  bx_end();
  return got;
}

// llb_hidden_put for rows pos0 .. pos0 + n - 1 of an item's host rows (one file open; the same bytes)
static void bx_hidden(u32 pos0, u32 n, u32 width, const float* rows) {
  if (!llb_hidden_path) return;
  FILE* f = NULL;
  for (u32 j = 0; j < n; j += 1) {
    u32 pos = pos0 + j;
    if (pos >= llb_hidden_tokens || !llb_hidden_positions[pos]) continue;
    u32 header[2] = { pos, width };
    if (!f) f = fopen(llb_hidden_path, llb_hidden_written ? "ab" : "wb");
    if (!f || fwrite(header, 4, 2, f) != 2 || fwrite(rows + (size_t)j * width, 4, width, f) != width)
      err_fail("LLB_DUMP_HIDDEN: write failed");
    llb_hidden_written = true;
  }
  if (f && fclose(f)) err_fail("LLB_DUMP_HIDDEN: close failed");
}

// llb_pass_run's folded-step hook: true = this step was served from the batch
static bool bx_take(volatile WarpOp* o, u32 pos, u32 dT, LlbShape sh, u64 yp, u32 grid) {
  if (bx_cur < 0) {
    return false;
  }
  BxItem* q = &bx_it[bx_cur];
  if (q->st < 2) {
    // an item runs at its request's first step, on the whole-model folded pass only; one that
    // cannot is not planned (before the plan's rows start: no plan) and runs as a single
    if (pos != 0 || o->n != 0 || o->bsn != 1 || spec_k >= 0 || llb_dump || smp_on() || llb_hidden_path == NULL) {
      if (!bx_live && bx_next == 0) bx_nk = 0;
      bx_cur = -1;
      return false;
    }
    if (!bx_live) bx_begin(o, sh);
    bx_until(o, dT, sh, grid, (u32)bx_cur);
  }
  if (o->bsn >= 2) {
    static float ids[4096];
    u32 n = o->bsn - 2;
    if (n > 4096 || !llb_read(ids, o->x, (size_t)n * 4)) err_fail("native batch: cannot read the batch's ids");
    for (u32 j = 0; j < n; j += 1) {
      if (pos + j >= q->n || (u32)ids[j] != q->ids[pos + j]) err_fail("native batch: a served step differs from its plan");
    }
    bx_hidden(pos, n, sh.d, q->hh + (size_t)pos * sh.d);
    return true;
  }
  u32 rb = LLB_FM_RB(o->bb, sh.d);
  if (pos >= q->n || (u32)((o->w - o->r) / rb) != q->ids[pos]) err_fail("native batch: a served step differs from its plan");
  bx_hidden(pos, 1, sh.d, q->hh + (size_t)pos * sh.d);
  if (o->bsn == 1) {
    // the fast tier's cue: the loop sends the rest but the last as one batch op
    if (!LLB_LAUNCH(gpu_pfmark, 1, 1, 1, &yp)) err_fail("device launch failed");
  } else {
    if (pos + 1 != q->n || cuMemcpyHtoD(yp, q->y, 16) != CUDA_SUCCESS) err_fail("native batch: the last step is not the plan's");
    q->st = 3, bx_cur = -1;  // served
  }
  return true;
}

#endif
