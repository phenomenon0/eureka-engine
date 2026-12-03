// host/llb_banks_impl.h — Cross-request prefix cache (llb_pfx_*) and multi-bank sequence state (llb_bank*).
// Inlined into host/llb_host.c by tools/payload-host.patch.
#ifndef LLB_BANKS_IMPL_H
#define LLB_BANKS_IMPL_H

// W1-KVPFX: cross-request prefix reuse (env LLB_PREFIX_CACHE=1; unset = off, nothing below runs).
// Qwen3.5 is hybrid. A full layer's KV slots are by position: slots < K stay valid while the
// ids before K are unchanged, and slots >= pos are masked. A GatedDeltaNet layer's state (the
// conv ring + S) folds the whole history, so reuse at K needs that state as it was at K: the
// host snapshots every GDN layer's (ring, S, r) when it reaches a chunk boundary K = j * C
// inside the known ids, keyed by a hash chain over ids[0, K). The request layer
// (tools/sys1dual/dual.c) calls llb_pfx_begin with a request's full ids before the engine runs
// it: the longest valid boundary whose chain AND ids match is restored and only ids[K..] run
// at --pos K. Stale guard: every snapshot past the request's start is dropped there (its ids
// may change from that position on), and a hit also compares the ids themselves.
// LLB_PREFIX_CHUNK (C, default 128), LLB_PREFIX_SLOTS (default 8, <= 64; the lowest boundary is
// evicted first). Compatible with LLB_SPEC / LLB_MTP (restore runs strictly before drafting begins).
typedef struct { u32 pos; u64 h; bool done[LLB_MAXL]; u32 r[LLB_MAXL]; llb_dptr b[LLB_MAXL], S[LLB_MAXL]; } PfxSnap;
static int pfx_on = -1;  // -1 unread, 0 off, 1 on
static u32 pfx_C = 128, pfx_ns = 8, pfx_n, pfx_cap, pfx_K, pfx_boundary;
static int pfx_arm = -1;
static u32* pfx_ids;
static unsigned char pfx_kind[LLB_MAXL];  // 1 GDN, 2 full (as pass_layer last saw layer i)
static PfxSnap pfx_s[64];

void llb_pfx_set_boundary(unsigned boundary) {
  pfx_boundary = (u32)boundary;
}

int llb_pfx_on(void) {
  if (pfx_on < 0) {
    const char* e = getenv("LLB_PREFIX_CACHE");
    const char* td = getenv("LLB_COWRIE_STATE_DIR");
    const char* c = getenv("LLB_PREFIX_CHUNK");
    const char* s = getenv("LLB_PREFIX_SLOTS");
    bool want = e != NULL ? (strcmp(e, "1") == 0) : (!llb_exact_mode() || (td != NULL && td[0] != 0));
    if (td != NULL && td[0] != 0 && (e == NULL || strcmp(e, "0") != 0)) want = true;
    pfx_on = want ? 1 : 0;
    if (c != NULL && atoi(c) >= 16) {
      pfx_C = (u32)atoi(c);
    }
    if (s != NULL && atoi(s) >= 1 && atoi(s) <= 64) {
      pfx_ns = (u32)atoi(s);
    }
    if (pfx_on) {
      fprintf(stderr, "prefix_cache on chunk %u slots %u%s\n", pfx_C, pfx_ns, (td && td[0]) ? " (cowrie StatePages on)" : "");
    }
  }
  return pfx_on;
}

static u64 pfx_hash(const u32* ids, u32 k) {
  u64 h = 0xcbf29ce484222325ull;  // FNV-1a over the ids, one link per chunk of C
  for (u32 t = 0; t < k; t += 1) {
    h = (h ^ ids[t]) * 0x100000001b3ull;
    if ((t + 1) % pfx_C == 0) {
      h = (h ^ (t + 1)) * 0x100000001b3ull;
    }
  }
  return h;
}

static bool pfx_valid(const PfxSnap* s) {
  if (s->pos == 0) {
    return false;
  }
  for (u32 i = 0; i < LLB_MAXL; i += 1) {
    if (pfx_kind[i] == 1 && !s->done[i]) {
      return false;
    }
  }
  return true;
}

static unsigned cowrie_pfx_try_load_longer(const u32* ids, u32 n, u32 min_start);
static void cowrie_pfx_plan_save(const u32* ids, u32 n, u32 restored_start);

// before the engine runs ids[0, n) from start: returns the start it should use (the cached count)
unsigned llb_pfx_begin(const int* ids, unsigned n, unsigned start, int reuse) {
  if (llb_pfx_on() != 1) {
    return start;
  }
  if (n > pfx_cap) {
    pfx_cap = n < 4096 ? 4096 : n;
    pfx_ids = realloc(pfx_ids, (size_t)pfx_cap * 4);
    if (!pfx_ids) {
      err_fail("prefix cache: cannot allocate the resident ids");
    }
  }
  pfx_arm = -1;
  u32 ram_start = start;
  if (reuse && start == 0) {
    static u32* pfx_q;
    static u32 pfx_qcap;
    if (n > pfx_qcap) {
      pfx_qcap = n < 4096 ? 4096 : n;
      pfx_q = realloc(pfx_q, (size_t)pfx_qcap * 4);
      if (!pfx_q) {
        err_fail("prefix cache: cannot allocate the compare ids");
      }
    }
    for (u32 t = 0; t < n; t += 1) {
      pfx_q[t] = (u32)ids[t];
    }
    for (u32 j = 0; j < pfx_ns; j += 1) {
      PfxSnap* s = &pfx_s[j];
      if (pfx_valid(s) && s->pos + 1 <= n && s->pos <= pfx_n && s->pos > start
          && s->h == pfx_hash(pfx_q, s->pos) && memcmp(pfx_q, pfx_ids, (size_t)s->pos * 4) == 0) {
        start = s->pos;
        pfx_arm = (int)j;
      }
    }
    ram_start = start;
    // Probe disk StatePages whenever disk can strictly beat the RAM match (fixes shallow-RAM-hit bug)
    u32 disk_k = cowrie_pfx_try_load_longer(pfx_q, n, start);
    if (disk_k > start) {
      start = disk_k;
      pfx_arm = -1;
    }
    pfx_K = start;
  }
  for (u32 j = 0; j < pfx_ns; j += 1) {
    if (pfx_s[j].pos > ram_start || !pfx_valid(&pfx_s[j])) {
      pfx_s[j].pos = 0;
    }
  }
  for (u32 t = 0; t < n; t += 1) {
    pfx_ids[t] = (u32)ids[t];
  }
  pfx_n = n;
  cowrie_pfx_plan_save(pfx_ids, n, start);
  return start;
}

// pass_layer, before the guard: the armed snapshot back into layer i at its start pos K
static void pfx_restore(u32 i, bool full, u32 pos, LlbShape sh) {
  if (pfx_arm < 0 || pos != pfx_K) {
    return;
  }
  PfxSnap* s = &pfx_s[pfx_arm];
  if (!pass_on[i] || s->pos != pos) {
    err_fail("prefix cache: the armed snapshot does not match the layer");
  }
  if (!full) {
    u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
    if (!s->done[i] || !llb_copy(pass_b[i], s->b[i], 4 * (size_t)cv * 4)
        || !llb_copy(pass_S[i], s->S[i], (size_t)sh.lvh * sh.sd * sh.sd * 4)) {
      err_fail("prefix cache: cannot restore a layer's state");
    }
    pass_r[i] = s->r[i];
  }
  pass_pos[i] = pos - 1;
}

// pass_layer, after the guard: layer i's state over ids[0, pos) at a boundary inside the known ids
static void pfx_take(u32 i, bool full, u32 pos, LlbShape sh) {
  pfx_kind[i] = full ? 2 : 1;
  bool at_boundary = (pos % pfx_C == 0) || (pfx_boundary >= 16 && pos == pfx_boundary);
  if (pfx_on != 1 || full || pos == 0 || !at_boundary || pos > pfx_n) {
    return;
  }
  PfxSnap* s = NULL;
  for (u32 j = 0; j < pfx_ns && !s; j += 1) {
    s = pfx_s[j].pos == pos ? &pfx_s[j] : NULL;
  }
  if (!s) {
    for (u32 j = 0; j < pfx_ns; j += 1) {
      if (!s || pfx_s[j].pos < s->pos) {
        s = &pfx_s[j];  // a free slot (pos 0), else the lowest boundary
      }
    }
    s->pos = pos;
    s->h = pfx_hash(pfx_ids, pos);
    memset(s->done, 0, sizeof s->done);
  }
  if (s->done[i]) {
    return;
  }
  u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
  size_t nb = 4 * (size_t)cv * 4, ns = (size_t)sh.lvh * sh.sd * sh.sd * 4;
  if (!s->b[i]) {
    s->b[i] = llb_alloc_zero(nb);
    s->S[i] = llb_alloc_zero(ns);
    if (!s->b[i] || !s->S[i]) {
      err_fail("prefix cache: cannot allocate a snapshot");
    }
  }
  if (!llb_copy(s->b[i], pass_b[i], nb) || !llb_copy(s->S[i], pass_S[i], ns)) {
    err_fail("prefix cache: cannot snapshot a layer's state");
  }
  s->r[i] = pass_r[i];
  s->done[i] = true;
}

// G20 (S1 banks; env LLB_BANKS=B, 2..16; unset or 1 = off, nothing below runs): B independent
// sequence states behind ONE copy of the weights. A bank is everything the host keeps for one
// sequence: every layer's KV slots (full) or conv ring + S + ring index (GDN), the per-layer pos
// guard, and the prefix cache's snapshots and resident ids. llb_bank_select(j) parks the live
// views in the current bank and loads bank j's (host pointers and counters; no device copy, no
// kernel change). A bank's device buffers are allocated on its first pass (pass_layer at pos 0),
// so an unused bank costs nothing. The x ping-pong and the shape record stay shared: a pass
// writes them fully before reading. The request layer (tools/sys1dual/dual.c) selects the
// bank before llb_pfx_begin, between requests only.
typedef struct {
  llb_dptr b[LLB_MAXL], S[LLB_MAXL], kc[LLB_MAXL], vc[LLB_MAXL];
  size_t kcap[LLB_MAXL];
  u32 r[LLB_MAXL], pos[LLB_MAXL];
  bool on[LLB_MAXL];
  u32 pfx_n, pfx_cap, pfx_K;
  int pfx_arm;
  u32* pfx_ids;
  PfxSnap pfx_s[64];
} LlbBank;
static LlbBank* llb_bank;
static int llb_nbank = -1, llb_bcur;

int llb_banks(void) {
  if (llb_nbank < 0) {
    const char* e = getenv("LLB_BANKS");
    llb_nbank = e != NULL && atoi(e) >= 2 && atoi(e) <= 16 ? atoi(e) : 1;
    if (llb_nbank > 1) {
      llb_bank = calloc((size_t)llb_nbank, sizeof *llb_bank);
      if (!llb_bank) {
        err_fail("banks: cannot allocate the bank table");
      }
      for (int j = 0; j < llb_nbank; j += 1) {
        llb_bank[j].pfx_arm = -1;
      }
      fprintf(stderr, "banks on %d (one weights copy, %d sequence states)\n", llb_nbank, llb_nbank);
    }
  }
  return llb_nbank;
}

// 0 = bank j is live; -1 = no such bank
int llb_bank_select(int j) {
  if (j < 0 || j >= llb_banks()) {
    return -1;
  }
  if (j == llb_bcur) {
    return 0;
  }
  LlbBank* o = &llb_bank[llb_bcur];
  memcpy(o->b, pass_b, sizeof pass_b), memcpy(o->S, pass_S, sizeof pass_S);
  memcpy(o->kc, pass_kc, sizeof pass_kc), memcpy(o->vc, pass_vc, sizeof pass_vc), memcpy(o->kcap, pass_kcap, sizeof pass_kcap);
  memcpy(o->r, pass_r, sizeof pass_r), memcpy(o->pos, pass_pos, sizeof pass_pos), memcpy(o->on, pass_on, sizeof pass_on);
  o->pfx_n = pfx_n, o->pfx_cap = pfx_cap, o->pfx_K = pfx_K, o->pfx_arm = pfx_arm, o->pfx_ids = pfx_ids;
  memcpy(o->pfx_s, pfx_s, sizeof pfx_s);
  LlbBank* n = &llb_bank[j];
  memcpy(pass_b, n->b, sizeof pass_b), memcpy(pass_S, n->S, sizeof pass_S);
  memcpy(pass_kc, n->kc, sizeof pass_kc), memcpy(pass_vc, n->vc, sizeof pass_vc), memcpy(pass_kcap, n->kcap, sizeof pass_kcap);
  memcpy(pass_r, n->r, sizeof pass_r), memcpy(pass_pos, n->pos, sizeof pass_pos), memcpy(pass_on, n->on, sizeof pass_on);
  pfx_n = n->pfx_n, pfx_cap = n->pfx_cap, pfx_K = n->pfx_K, pfx_arm = n->pfx_arm, pfx_ids = n->pfx_ids;
  memcpy(pfx_s, n->pfx_s, sizeof pfx_s);
  llb_bcur = j;
  return 0;
}

#endif
