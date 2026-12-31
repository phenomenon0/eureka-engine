// tests/gemma4_minsky_session.c — Persistent JSON-lines session server for Stock Gemma-4 26B-A4B
// wrapping the verified native CUDA Minsky runtime (`host/llb_gemma4.h`).
//
// Commands (1 JSON object per line on stdin -> 1 JSON object per line on stdout):
//   {"cmd":"RESET"}
//   {"cmd":"COUNT_TOKENS","text":"...","parse_special":true,"add_bos":false,"reset":false}
//   {"cmd":"PREFILL","text":"...","parse_special":true,"add_bos":false}
//   {"cmd":"GENERATE","max_tokens":512,"rf_toks":128,"rf_suffix":"<channel|>\nFinal Answer:","stop_seqs":[...],"think":true,"return_ids":false}
//   {"cmd":"PUSH","slot":0,"eager":false}
//   {"cmd":"POP","slot":0}
//   {"cmd":"COMMIT","slot":0}
//   {"cmd":"STATS"}
//   {"cmd":"QUIT"}
//
// Build in /var/tmp or /tmp ONLY (never inside source worktrees):
//   clang-21 -O2 -std=gnu23 -D_GNU_SOURCE -Wall -Wextra -Werror -Wno-unused-function
//     -Ihost -I/usr/local/cuda/include tests/gemma4_minsky_session.c tools/clef3/json.c
//     -L/usr/local/cuda/lib64 -lcuda -lnvrtc -lm -o /var/tmp/eureka-gemma4-minsky/gemma4_minsky_session

#include <dirent.h>
#include <fcntl.h>
#include <inttypes.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>
#define LLB_MINSKY_OMEGA_WITH_DRIVER_CUDA 1
#include "llb_minsky_omega.h"

static FILE* g_ses_out = NULL;
static inline FILE* ses_out(void) { return g_ses_out ? g_ses_out : stdout; }

enum {
  SES_MAX_STOPS = 32,
  SES_MAX_IDS = 131072,
  SES_MAX_ENCODE_CAP = 4194304,
  SES_MAX_USED_TX = 256
};

#define SES_OMEGA_COMMIT_MAGIC   UINT64_C(0x4f4d434d30303032) /* "OMCM0002" */
#define SES_OMEGA_COMMIT_VERSION 2u
#define SES_OMEGA_COMMIT_STD_SZ  1360u
#define G4_SESSION_MAX_BATCH_D   16384

typedef struct {
  int      B, D, step, cap_step, return_ids, any_stoch, budget_hit, yielded, enable_loop_retire;
  uint32_t loop_retired_mask;
  double   temps[G4_SUFFIX_MAX_LANES];
  uint64_t rng[G4_SUFFIX_MAX_LANES];
  int32_t  cur_id[G4_SUFFIX_MAX_LANES];
  int32_t  term_nxt[G4_SUFFIX_MAX_LANES];
  int      finished[G4_SUFFIX_MAX_LANES];
  int      acc_len[G4_SUFFIX_MAX_LANES];
  const char* fin_rsn[G4_SUFFIX_MAX_LANES];
  const char* m_stop[G4_SUFFIX_MAX_LANES];
  size_t   vis_len[G4_SUFFIX_MAX_LANES];
  sb       ltxt[G4_SUFFIX_MAX_LANES];
  char*    stops[SES_MAX_STOPS];
  size_t   stop_lens[SES_MAX_STOPS];
  int      n_stops;
  uint64_t total_phys, total_use, total_pad, total_eos, sum_act_b;
  double   sum_ub, sum_bw_ub;
} ActiveBatchState;

typedef struct {
  float* parent_logits;
  float* tmp_logits;
  float* term_x_pool;
  float* term_xn_pool;
  float* push_x_pool;
  float* push_xn_pool;
  float* last_rlog;
  int32_t* batch_lane_ids;
  size_t batch_lane_stride;
  int    batch_lane_lens[G4_SUFFIX_MAX_LANES];
  ActiveBatchState* active_batch;
  int    last_rlog_lanes, last_rlog_valid, last_rlog_step, last_rlog_batch_steps;
  uint32_t last_rlog_active_mask;
  char   last_rlog_batch_id[64];
  uint64_t host_anchor_bytes;
} SessionBufs;

static void ses_free_active_batch(SessionBufs* bufs) {
  if (!bufs) return;
  if (bufs->active_batch) {
    ActiveBatchState* ab = bufs->active_batch;
    for (int l = 0; l < G4_SUFFIX_MAX_LANES; l++) free(ab->ltxt[l].p);
    for (int i = 0; i < ab->n_stops; i++) free(ab->stops[i]);
    free(ab);
    bufs->active_batch = NULL;
  }
  free(bufs->batch_lane_ids);
  bufs->batch_lane_ids = NULL;
  bufs->batch_lane_stride = 0u;
  memset(bufs->batch_lane_lens, 0, sizeof bufs->batch_lane_lens);
}

// Astra Pass 2 §2.2 deterministic single-lane pathological loop detector:
//   Rule 1 (loop_marker):   >= 6 consecutive identical complete protocol-marker lines
//   Rule 2 (loop_repeat32): >= 4 consecutive identical 32-token blocks (128 tokens)
static int ses_is_protocol_marker_line(const char* s, size_t len) {
  static const char* const k_markers[] = {
    ">>>>>>> REPLACE", "<<<<<<< SEARCH", "=======", "<<<<<<< END_FILE", ">>>>>>> END_FILE"
  };
  for (size_t i = 0; i < sizeof(k_markers) / sizeof(k_markers[0]); i++) {
    if (strlen(k_markers[i]) == len && memcmp(s, k_markers[i], len) == 0) return 1;
  }
  return 0;
}

static int ses_detect_lane_loop_cpu(const char* txt, size_t txt_len, const int32_t* ids, int n_ids) {
  if (ids && n_ids >= 128) {
    const int32_t* b3 = ids + (n_ids - 32);
    const int32_t* b2 = ids + (n_ids - 64);
    const int32_t* b1 = ids + (n_ids - 96);
    const int32_t* b0 = ids + (n_ids - 128);
    if (memcmp(b3, b2, 32u * sizeof(int32_t)) == 0 &&
        memcmp(b2, b1, 32u * sizeof(int32_t)) == 0 &&
        memcmp(b1, b0, 32u * sizeof(int32_t)) == 0) {
      return 2;
    }
  }
  if (txt && txt_len >= 40u) {
    size_t pos = txt_len;
    while (pos > 0u && txt[pos - 1u] != '\n') pos--;
    const char* target = NULL;
    size_t target_len = 0u;
    int consec = 0;
    while (pos > 0u) {
      size_t end = pos - 1u;
      size_t beg = end;
      while (beg > 0u && txt[beg - 1u] != '\n') beg--;
      size_t a = beg, b = end;
      while (a < b && (txt[a] == ' ' || txt[a] == '\t' || txt[a] == '\r')) a++;
      while (b > a && (txt[b - 1u] == ' ' || txt[b - 1u] == '\t' || txt[b - 1u] == '\r')) b--;
      if (b == a) break;
      size_t llen = b - a;
      if (!target) {
        if (!ses_is_protocol_marker_line(txt + a, llen)) break;
        target = txt + a;
        target_len = llen;
        consec = 1;
      } else if (llen == target_len && memcmp(txt + a, target, target_len) == 0) {
        consec++;
        if (consec >= 6) return 1;
      } else {
        break;
      }
      pos = beg;
    }
  }
  return 0;
}

typedef struct {
  int32_t  next_tok;
  int      slot_ids[G4_MINSKY_MAX_DEPTH];
  int32_t  saved_next[G4_MINSKY_MAX_DEPTH];
  uint64_t saved_rng[G4_MINSKY_MAX_DEPTH];
  int      saved_anchor_valid[G4_MINSKY_MAX_DEPTH];
  int      peak_pos;
  uint64_t total_prefill_tokens;
  uint64_t total_generated_tokens;
  uint64_t n_pushes;
  uint64_t n_pops;
  uint64_t n_commits;
  double   last_push_us;
  double   last_pop_us;
  double   total_push_us;
  double   total_pop_us;
  uint64_t total_saved_bytes;
  uint64_t total_restored_bytes;
  LlbWorkMeter meter;
  uint64_t max_decode_tokens;
  uint64_t physical_decode_rows, useful_tokens, padding_rows, eos_stop_rows, promoted_rows, rejected_rows;
  uint64_t rng_state, saved_batch_rng, last_batch_phys_rows;
  int      parent_logits_valid, saved_batch_logits_valid, transactional_mode;
  int      batch_open, batch_B, batch_D, batch_steps;
  int32_t  saved_batch_next;
  char     batch_id[64];
  G4LaneTerminal terminals[G4_SUFFIX_MAX_LANES];
  LlbCid   used_tx_cids[SES_MAX_USED_TX];
  uint32_t n_used_tx_cids;
} SessionState;

static int ses_parse_seed(const jv* req, uint64_t def_seed, uint64_t* out_seed) {
  const jv* js = req ? json_get(req, "seed") : NULL;
  if (!js) { *out_seed = def_seed; return 0; }
  if (js->type == J_NUM) {
    // Reject non-integer JSON number literals ("1e3", "2.0", "-0") by validating raw literal token.
    if (!js->raw || !js->raw[0]) return -1;
    for (const char* p = js->raw; *p; p++) {
      if (*p < '0' || *p > '9') return -1;
    }
    char* end = NULL;
    errno = 0;
    unsigned long long v = strtoull(js->raw, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > UINT64_C(9007199254740991)) return -1;
    *out_seed = (uint64_t)v;
    return 0;
  }
  if (js->type == J_STR && js->str[0]) {
    for (const char* p = js->str; *p; p++) {
      if (*p < '0' || *p > '9') return -1;
    }
    char* end = NULL;
    errno = 0;
    unsigned long long v = strtoull(js->str, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out_seed = (uint64_t)v;
    return 0;
  }
  return -1;
}

static int ses_parse_hex_cid(const char* hex, LlbCid* out) {
  if (!hex || !out) return -1;
  for (int i = 0; i < 32; i++) {
    unsigned char hi = (unsigned char)hex[2 * i];
    unsigned char lo = (unsigned char)hex[2 * i + 1];
    if (!hi || !lo) return -1;
    int vh = (hi >= '0' && hi <= '9') ? (hi - '0')
           : (hi >= 'a' && hi <= 'f') ? (hi - 'a' + 10)
           : (hi >= 'A' && hi <= 'F') ? (hi - 'A' + 10) : -1;
    int vl = (lo >= '0' && lo <= '9') ? (lo - '0')
           : (lo >= 'a' && lo <= 'f') ? (lo - 'a' + 10)
           : (lo >= 'A' && lo <= 'F') ? (lo - 'A' + 10) : -1;
    if (vh < 0 || vl < 0) return -1;
    out->bytes[i] = (uint8_t)((vh << 4) | vl);
  }
  return (hex[64] == '\0') ? 0 : -1;
}

static uint32_t ses_get_u32_le(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t ses_get_u64_le(const uint8_t* p) {
  return (uint64_t)ses_get_u32_le(p) | ((uint64_t)ses_get_u32_le(p + 4) << 32);
}

static void ses_put_u32_le(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xffu); p[1] = (uint8_t)((v >> 8) & 0xffu);
  p[2] = (uint8_t)((v >> 16) & 0xffu); p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void ses_put_u64_le(uint8_t* p, uint64_t v) {
  ses_put_u32_le(p, (uint32_t)(v & 0xffffffffu));
  ses_put_u32_le(p + 4, (uint32_t)(v >> 32));
}

static void ses_compute_accepted_tape_cid(
    uint64_t parent_pos, uint32_t accepted_prefix, const int32_t* tokens, LlbCid* out) {
  LlbSha256Ctx ctx;
  uint8_t b8[8], b4[4];
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.accepted_tape.v1", 22u);
  ses_put_u64_le(b8, parent_pos);
  llb_sha256_update(&ctx, b8, 8u);
  ses_put_u32_le(b4, accepted_prefix);
  llb_sha256_update(&ctx, b4, 4u);
  for (uint32_t i = 0u; i < accepted_prefix; i++) {
    ses_put_u32_le(b4, (uint32_t)tokens[i]);
    llb_sha256_update(&ctx, b4, 4u);
  }
  llb_sha256_final(&ctx, out->bytes);
}

typedef struct {
  uint64_t prev_epoch;
  uint64_t next_epoch;
  uint64_t prev_pos;
  uint64_t next_pos;
  uint32_t lane;
  uint32_t accepted_prefix;
  int32_t  winning_next_token;
  LlbCid   prev_commit_cid;
  LlbCid   tape_cid;
  LlbCid   record_cid;
} SesParsedCommit;

static int ses_read_and_verify_commit_file(const char* path, SesParsedCommit* out) {
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != (off_t)SES_OMEGA_COMMIT_STD_SZ) {
    close(fd);
    return -1;
  }
  uint8_t buf[SES_OMEGA_COMMIT_STD_SZ];
  size_t sz = sizeof(buf), got = 0u;
  while (got < sz) {
    ssize_t r = read(fd, buf + got, sz - got);
    if (r < 0) { if (errno == EINTR) continue; close(fd); return -1; }
    if (r == 0) break;
    got += (size_t)r;
  }
  close(fd);
  if (got != sz) return -1;

  uint64_t magic = ses_get_u64_le(buf + 0u);
  uint32_t ver   = ses_get_u32_le(buf + 8u);
  if (magic != SES_OMEGA_COMMIT_MAGIC || ver != SES_OMEGA_COMMIT_VERSION) return -1;

  LlbSha256Ctx ctx;
  LlbCid exp_cid;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.commit.v2", 15u);
  llb_sha256_update(&ctx, buf, sz - 32u);
  llb_sha256_final(&ctx, exp_cid.bytes);
  if (memcmp(exp_cid.bytes, buf + (sz - 32u), 32u) != 0) return -1;

  memset(out, 0, sizeof *out);
  memcpy(out->prev_commit_cid.bytes, buf + 16u, 32u);
  out->lane               = ses_get_u32_le(buf + 156u);
  out->prev_epoch         = ses_get_u64_le(buf + 160u);
  out->next_epoch         = ses_get_u64_le(buf + 168u);
  out->accepted_prefix    = ses_get_u32_le(buf + 268u);
  out->prev_pos           = ses_get_u64_le(buf + 272u);
  out->next_pos           = ses_get_u64_le(buf + 280u);
  out->winning_next_token = (int32_t)ses_get_u32_le(buf + 288u);
  memcpy(out->tape_cid.bytes, buf + 304u, 32u);
  out->record_cid         = exp_cid;
  return (out->next_epoch >= 1ULL) ? 0 : -1;
}

static int ses_verify_omega_commit_artifact(
    const SessionState* st, const char* tx_dir, const char* tx_id_hex,
    int64_t expected_epoch_opt, uint64_t expected_root_pos, int expected_lane, int expected_acc,
    int32_t expected_next_token, const int32_t* expected_lane_ids, LlbCid* out_verified_cid) {
  if (!st || !tx_dir || !*tx_dir || !tx_id_hex || !expected_lane_ids ||
      expected_lane < 0 || expected_acc <= 0) return -1;
  if (expected_epoch_opt >= 0 && expected_epoch_opt < 2) return -1;
  if (strstr(tx_dir, "..") != NULL) return -1;
  LlbCid want_cid;
  if (ses_parse_hex_cid(tx_id_hex, &want_cid) != 0) return -1;

  // Anti-replay: reject reuse of a previously consumed commit CID within this task/session.
  for (uint32_t i = 0u; i < st->n_used_tx_cids; i++) {
    if (llb_cid_eq(&st->used_tx_cids[i], &want_cid)) return -1;
  }
  if (st->n_used_tx_cids >= SES_MAX_USED_TX) return -1;

  char cdir[1024];
  int n = snprintf(cdir, sizeof cdir, "%s/meta/commits", tx_dir);
  if (n <= 0 || (size_t)n >= sizeof cdir) return -1;
  DIR* d = opendir(cdir);
  if (!d) {
    n = snprintf(cdir, sizeof cdir, "%s/commits", tx_dir);
    if (n <= 0 || (size_t)n >= sizeof cdir) return -1;
    d = opendir(cdir);
    if (!d) return -1;
  }

  int found = 0;
  SesParsedCommit matched;
  memset(&matched, 0, sizeof matched);
  struct dirent* de;
  while ((de = readdir(d)) != NULL) {
    if (strlen(de->d_name) != 27u || strcmp(de->d_name + 20u, ".commit") != 0) continue;
    int all_dig = 1;
    for (int k = 0; k < 20; k++) {
      if (de->d_name[k] < '0' || de->d_name[k] > '9') { all_dig = 0; break; }
    }
    if (!all_dig) continue;
    char fpath[1200];
    if (snprintf(fpath, sizeof fpath, "%s/%s", cdir, de->d_name) >= (int)sizeof fpath) continue;
    SesParsedCommit cur;
    if (ses_read_and_verify_commit_file(fpath, &cur) != 0) continue;
    if (!llb_cid_eq(&cur.record_cid, &want_cid)) continue;

    // Filename epoch must match record next_epoch; must be a real post-genesis commit (>= 2).
    char ep_str[21];
    memcpy(ep_str, de->d_name, 20u);
    ep_str[20] = '\0';
    unsigned long long file_ep = strtoull(ep_str, NULL, 10);
    if (file_ep != cur.next_epoch || cur.next_epoch < 2ULL || cur.prev_epoch != cur.next_epoch - 1ULL) {
      closedir(d);
      return -1;
    }
    matched = cur;
    found = 1;
    break;
  }
  closedir(d);
  if (!found) return -1;

  // Verify non-zero predecessor link AND predecessor file integrity on disk.
  if (llb_cid_is_zero(&matched.prev_commit_cid)) return -1;
  char ppath[1200];
  if (snprintf(ppath, sizeof ppath, "%s/%020llu.commit",
               cdir, (unsigned long long)matched.prev_epoch) >= (int)sizeof ppath) return -1;
  SesParsedCommit pred;
  if (ses_read_and_verify_commit_file(ppath, &pred) != 0 ||
      pred.next_epoch != matched.prev_epoch ||
      !llb_cid_eq(&pred.record_cid, &matched.prev_commit_cid)) {
    return -1;
  }

  // Bind verified commit payload directly to GPU root_pos, predecessor continuity, epoch, lane,
  // prefix, next_token & accepted tape CID!
  LlbCid exp_tape_cid;
  ses_compute_accepted_tape_cid(expected_root_pos, (uint32_t)expected_acc, expected_lane_ids, &exp_tape_cid);
  if ((expected_epoch_opt >= 2 && matched.next_epoch != (uint64_t)expected_epoch_opt) ||
      matched.prev_pos != expected_root_pos ||
      pred.next_pos != matched.prev_pos ||
      matched.lane != (uint32_t)expected_lane ||
      matched.accepted_prefix != (uint32_t)expected_acc ||
      matched.next_pos != expected_root_pos + (uint64_t)expected_acc ||
      matched.winning_next_token != expected_next_token ||
      !llb_cid_eq(&matched.tape_cid, &exp_tape_cid)) {
    return -1;
  }
  if (out_verified_cid) *out_verified_cid = want_cid;
  return 0;
}

static int ses_write_commit_artifact_file(
    const char* path, uint64_t prev_ep, uint64_t next_ep, const LlbCid* prev_cid,
    uint64_t prev_pos, uint32_t lane, uint32_t acc, int32_t win_tok,
    const int32_t* lane_ids, LlbCid* out_cid) {
  uint8_t buf[SES_OMEGA_COMMIT_STD_SZ];
  memset(buf, 0, sizeof buf);
  ses_put_u64_le(buf + 0u, SES_OMEGA_COMMIT_MAGIC);
  ses_put_u32_le(buf + 8u, SES_OMEGA_COMMIT_VERSION);
  ses_put_u32_le(buf + 12u, 1u);
  if (prev_cid) memcpy(buf + 16u, prev_cid->bytes, 32u);
  ses_put_u32_le(buf + 156u, lane);
  ses_put_u64_le(buf + 160u, prev_ep);
  ses_put_u64_le(buf + 168u, next_ep);
  ses_put_u32_le(buf + 268u, acc);
  ses_put_u64_le(buf + 272u, prev_pos);
  ses_put_u64_le(buf + 280u, prev_pos + (uint64_t)acc);
  ses_put_u32_le(buf + 288u, (uint32_t)win_tok);
  if (acc > 0u && lane_ids) {
    LlbCid tcid;
    ses_compute_accepted_tape_cid(prev_pos, acc, lane_ids, &tcid);
    memcpy(buf + 304u, tcid.bytes, 32u);
  }
  LlbSha256Ctx ctx;
  LlbCid cid;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.commit.v2", 15u);
  llb_sha256_update(&ctx, buf, sizeof(buf) - 32u);
  llb_sha256_final(&ctx, cid.bytes);
  memcpy(buf + (sizeof(buf) - 32u), cid.bytes, 32u);
  FILE* fp = fopen(path, "wb");
  if (!fp) return -1;
  int ok = (fwrite(buf, 1u, sizeof buf, fp) == sizeof buf);
  if (fclose(fp) != 0) ok = 0;
  if (ok && out_cid) *out_cid = cid;
  return ok ? 0 : -1;
}

static int ses_validate_repulsive_req_cpu(
    const jv* req, int rlog_valid, int rlog_lanes, int rlog_step, int rlog_batch_steps,
    uint32_t rlog_active_mask, const char* rlog_batch_id,
    int* out_fail_l, int* out_base_l, int* out_pol_id,
    float* out_eta, float* out_mabs) {
  if (!req || !rlog_valid || rlog_batch_steps <= 0 || !rlog_batch_id || !rlog_batch_id[0]) return -1;
  const char* req_bid = g4_req_str(req, "batch_id", NULL);
  if (!req_bid || !*req_bid || strcmp(req_bid, rlog_batch_id) != 0) return -1;
  const jv* jstep = json_get(req, "capture_rlog_step");
  if (!jstep) jstep = json_get(req, "rlog_step");
  if (!jstep || jstep->type != J_NUM || !isfinite(jstep->num) ||
      jstep->num < 0.0 || jstep->num >= (double)rlog_batch_steps ||
      (double)(int)jstep->num != jstep->num || (int)jstep->num != rlog_step) return -1;
  int fail_l = g4_req_count(req, "fail_lane", 1);
  int base_l = g4_req_count(req, "base_lane", 0);
  int pol_id = g4_req_count(req, "policy_id", 1);
  if (fail_l < 0 || base_l < 0 || fail_l >= rlog_lanes || base_l >= rlog_lanes ||
      pol_id < 0 || pol_id >= G4_AGENCY_MAX_POLICIES ||
      !(rlog_active_mask & (1u << (unsigned)fail_l)) ||
      !(rlog_active_mask & (1u << (unsigned)base_l))) return -1;
  const jv *je = json_get(req, "eta"), *jm = json_get(req, "max_abs");
  float eta = (je && je->type == J_NUM && isfinite(je->num)) ? (float)je->num : 4.0f;
  float mabs = (jm && jm->type == J_NUM && isfinite(jm->num)) ? (float)jm->num : 2.0f;
  if (!isfinite(eta) || eta < 0.0f || !isfinite(mabs) || mabs <= 0.0f) return -1;
  if (out_fail_l) *out_fail_l = fail_l;
  if (out_base_l) *out_base_l = base_l;
  if (out_pol_id) *out_pol_id = pol_id;
  if (out_eta) *out_eta = eta;
  if (out_mabs) *out_mabs = mabs;
  return 0;
}

static void ses_clear_stats(SessionState* st, uint64_t max_gpu_toks, uint64_t max_dec_toks) {
  memset(st, 0, sizeof *st);
  st->next_tok = -1;
  st->saved_batch_next = -1;
  for (int i = 0; i < G4_MINSKY_MAX_DEPTH; i++) {
    st->slot_ids[i] = -1;
    st->saved_next[i] = -1;
  }
  llb_work_meter_init(&st->meter, max_gpu_toks, 0ull, 0ull);
  st->max_decode_tokens = max_dec_toks;
}

static int ses_can_afford_decode(const SessionState* st, uint64_t add_rows) {
  if (!llb_work_can_afford_tokens(&st->meter, add_rows)) return 0;
  if (st->max_decode_tokens > 0ull &&
      (add_rows > st->max_decode_tokens || st->meter.gpu_decode_tokens > st->max_decode_tokens - add_rows)) return 0;
  return 1;
}

static int32_t ses_sample_logits_f32(const float* logits, int V, double temp, uint64_t* rng) {
  if (!logits || V <= 0) return -1;
  int32_t argm = 0;
  double mx = -INFINITY;
  for (int v = 0; v < V; v++) {
    double x = (double)logits[v];
    if (isfinite(x) && x > mx) { mx = x; argm = (int32_t)v; }
  }
  if (!isfinite(mx) || temp <= 0.0) return argm;
  double inv_t = 1.0 / temp, sum = 0.0;
  for (int v = 0; v < V; v++) {
    double x = (double)logits[v];
    if (isfinite(x)) sum += exp((x - mx) * inv_t);
  }
  if (!isfinite(sum) || sum <= 0.0) return argm;
  double u = ((double)(g4_agency_splitmix64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0) * sum;
  double acc = 0.0;
  for (int v = 0; v < V; v++) {
    double x = (double)logits[v];
    if (isfinite(x)) { acc += exp((x - mx) * inv_t); if (acc >= u) return (int32_t)v; }
  }
  return argm;
}

static int ses_refresh_parent_logits(G4Runtime* rt, SessionState* st, SessionBufs* bufs) {
  if (st->parent_logits_valid) return 0;
  const G4HParams* hp = &rt->meta.hp;
  int H = hp->n_embd, V = hp->n_vocab;
  CUstream strm = rt->gc.stream;
  if (!rt->exact_mode) {
    int one = 1, nb = H >> 5;
    void* qargs[] = { &rt->d_x_norm, &rt->d_x_q8, &one, &H };
    if (g4_launch(rt->gc.fn_quantize_q8_1, strm, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
  }
  if (g4_dispatch_linear(rt, &rt->tok_embd, rt->d_x_norm, rt->d_x_q8, rt->d_logits, 1, V, H) != 0) return -1;
  if (hp->final_logit_softcapping > 0.0f) {
    float cap = hp->final_logit_softcapping;
    void* cargs[] = { &rt->d_logits, &V, &cap };
    if (g4_launch(rt->gc.fn_softcap_f32, strm, (unsigned)((V + 255) / 256), 1, 1, 256, 1, 1, cargs) != 0) return -1;
  }
  if (cuMemcpyDtoHAsync(bufs->parent_logits, rt->d_logits, (size_t)V * sizeof(float), strm) != CUDA_SUCCESS ||
      cuStreamSynchronize(strm) != CUDA_SUCCESS) return -1;
  st->parent_logits_valid = 1;
  return 0;
}

static void ses_error(const char* cmd, const char* msg) {
  FILE* out = ses_out();
  fputs("{\"ok\":false", out);
  if (cmd && *cmd) {
    fputs(",\"cmd\":", out);
    g4_json_escape_print(out, cmd);
  }
  fputs(",\"error\":", out);
  g4_json_escape_print(out, msg ? msg : "error");
  fputs("}\n", out);
  fflush(out);
}

static void ses_error_overflow(const char* cmd, const char* msg, int needed, int pos, int ctx_cap) {
  FILE* out = ses_out();
  int rem = (ctx_cap > pos) ? (ctx_cap - pos) : 0;
  int over = (needed > rem) ? (needed - rem) : 0;
  fputs("{\"ok\":false", out);
  if (cmd && *cmd) {
    fputs(",\"cmd\":", out);
    g4_json_escape_print(out, cmd);
  }
  fputs(",\"error\":", out);
  g4_json_escape_print(out, msg ? msg : "ctx_overflow");
  fprintf(out, ",\"error_code\":\"ctx_overflow\",\"needed_tokens\":%d,\"pos\":%d,"
          "\"ctx_cap\":%d,\"remaining\":%d,\"overflow_tokens\":%d}\n",
          needed, pos, ctx_cap, rem, over);
  fflush(out);
}

static int ses_find_slot(const SessionState* st, int depth, int slot) {
  for (int i = depth - 1; i >= 0; i--) {
    if (st->slot_ids[i] == slot) return i;
  }
  return -1;
}

// Boundary-window stop search across the newly appended token piece (catches stop_seqs
// embedded inside multi-char BPE tokens like "</bash>\n" as well as cross-token spans).
static int ses_find_stop(const sb* buf, size_t prev_len,
                         const char* const* stops, const size_t* stop_lens, int n_stops,
                         size_t* out_end_pos) {
  if (!buf || !buf->p || buf->n == 0 || n_stops <= 0) return -1;
  int best_si = -1;
  size_t best_pos = 0;
  for (int si = 0; si < n_stops; si++) {
    size_t sl = stop_lens[si];
    if (sl == 0 || sl > buf->n) continue;
    size_t start = (prev_len >= sl - 1u) ? (prev_len - (sl - 1u)) : 0u;
    if (start > buf->n - sl) continue;
    const char* hit = (const char*)memmem(buf->p + start, buf->n - start, stops[si], sl);
    if (hit) {
      size_t pos = (size_t)(hit - buf->p);
      if (best_si < 0 || pos < best_pos) {
        best_si = si;
        best_pos = pos;
      }
    }
  }
  if (best_si >= 0 && out_end_pos) *out_end_pos = best_pos + stop_lens[best_si];
  return best_si;
}

// Overflow-safe text tokenization: uses scratch buffer on the fast path and dynamically grows
// up to SES_MAX_ENCODE_CAP so huge texts report exact token counts instead of silently truncating.
static int ses_encode_text(const G4Tokenizer* tok, const char* text, int add_bos, int parse_special,
                           int32_t* scratch, int scratch_cap,
                           int32_t** out_ids, int* out_n, int* out_alloc) {
  *out_ids = scratch;
  *out_n = 0;
  *out_alloc = 0;
  if (!text) return -1;
  size_t tlen = strlen(text);
  if (tlen == 0 && (!add_bos || !tok->add_bos || tok->bos < 0)) return 0;

  int cap = scratch_cap;
  int32_t* buf = scratch;
  int alloc = 0;
  if (tlen + 64u >= (size_t)cap) {
    size_t need = (tlen <= (size_t)SES_MAX_ENCODE_CAP / 3u) ? (tlen * 3u + 64u) : (size_t)SES_MAX_ENCODE_CAP;
    if (need > (size_t)SES_MAX_ENCODE_CAP) need = (size_t)SES_MAX_ENCODE_CAP;
    buf = (int32_t*)malloc(need * sizeof(int32_t));
    if (!buf) return -1;
    cap = (int)need;
    alloc = 1;
  }
  int n = g4_tok_encode_ex(tok, text, add_bos, parse_special, buf, cap);
  if (n >= cap && cap < SES_MAX_ENCODE_CAP) {
    int32_t* nb = (int32_t*)malloc((size_t)SES_MAX_ENCODE_CAP * sizeof(int32_t));
    if (!nb) { if (alloc) free(buf); return -1; }
    if (alloc) free(buf);
    buf = nb;
    cap = SES_MAX_ENCODE_CAP;
    alloc = 1;
    n = g4_tok_encode_ex(tok, text, add_bos, parse_special, buf, cap);
  }
  if (n < 0 || n >= cap) {
    if (alloc) free(buf);
    return -2;
  }
  *out_ids = buf;
  *out_n = n;
  *out_alloc = alloc;
  return 0;
}

static int ses_handle_count_tokens(const G4Runtime* rt, const jv* req, int32_t* ids, int cap) {
  int do_reset = g4_req_bool(req, "reset", 0);
  int parse_special = g4_req_bool(req, "parse_special", 1);
  int add_bos = g4_req_bool(req, "add_bos", 0);
  if (do_reset < 0 || parse_special < 0 || add_bos < 0) {
    ses_error("COUNT_TOKENS", "invalid boolean option");
    return -1;
  }
  const char* text = g4_req_str(req, "text", NULL);
  if (!text) text = g4_req_str(req, "prompt", NULL);
  if (!text) {
    ses_error("COUNT_TOKENS", "missing text");
    return -1;
  }

  int32_t* enc_ids = NULL;
  int n = 0, alloc = 0;
  int erc = ses_encode_text(&rt->meta.tok, text, add_bos, parse_special, ids, cap, &enc_ids, &n, &alloc);
  if (alloc) free(enc_ids);
  if (erc != 0) {
    ses_error("COUNT_TOKENS", erc == -2 ? "text exceeds max tokenizable length" : "oom tokenizing text");
    return -1;
  }
  int base_pos = do_reset ? 0 : rt->pos;
  int rem = (rt->ctx_cap > base_pos) ? (rt->ctx_cap - base_pos) : 0;
  int fits = (n <= rem);
  int over = fits ? 0 : (n - rem);
  fprintf(ses_out(), "{\"ok\":true,\"cmd\":\"COUNT_TOKENS\",\"tokens\":%d,\"pos\":%d,\"ctx_cap\":%d,"
          "\"remaining\":%d,\"fits\":%s,\"overflow_tokens\":%d}\n",
          n, base_pos, rt->ctx_cap, rem, fits ? "true" : "false", over);
  fflush(ses_out());
  return 0;
}

static int ses_resolve_ch_end(const G4Tokenizer* tok, int32_t* out_id) {
  int32_t id = -1;
  if (g4_tok_encode_ex(tok, "<channel|>", 0, 1, &id, 1) != 1 ||
      id < 0 || id >= tok->n_vocab ||
      tok->len[id] != sizeof("<channel|>") - 1 ||
      memcmp(tok->buf + tok->off[id], "<channel|>", sizeof("<channel|>") - 1) != 0) {
    return -1;
  }
  *out_id = id;
  return 0;
}

static int ses_handle_reset(G4Runtime* rt, G4SuffixRuntime* sbr, SessionState* st, SessionBufs* bufs, const jv* req) {
  if (st->batch_open && !(sbr && sbr->promotion_poisoned)) {
    ses_error("RESET", "open batch must be promoted or aborted first");
    return -1;
  }
  int mg = req ? g4_req_count(req, "max_gpu_tokens", 0) : 0;
  int md = req ? g4_req_count(req, "max_decode_tokens", 0) : 0;
  int txm = st->transactional_mode;
  if (mg < 0 || md < 0) { ses_error("RESET", "invalid budget option"); return -1; }
  if (g4_rt_reset_checked(rt) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("RESET", "cuda reset failed");
    return -1;
  }
  g4_suffix_recover_after_reset(sbr);
  ses_clear_stats(st, (uint64_t)mg, (uint64_t)md);
  st->transactional_mode = txm;
  if (bufs) {
    ses_free_active_batch(bufs);
    bufs->last_rlog_valid = 0; bufs->last_rlog_lanes = 0; bufs->last_rlog_step = 0;
    bufs->last_rlog_batch_steps = 0; bufs->last_rlog_active_mask = 0u; bufs->last_rlog_batch_id[0] = 0;
  }
  fputs("{\"ok\":true,\"cmd\":\"RESET\",\"pos\":0,\"depth\":0}\n", ses_out());
  fflush(ses_out());
  return 0;
}

static int ses_handle_prefill(G4Runtime* rt, SessionState* st, SessionBufs* bufs, const jv* req, int32_t* ids, int cap) {
  if (st->batch_open) { ses_error("PREFILL", "open batch must be promoted or aborted first"); return -1; }
  int do_reset = g4_req_bool(req, "reset", 0);
  int parse_special = g4_req_bool(req, "parse_special", 1);
  int add_bos = g4_req_bool(req, "add_bos", 0);
  if (do_reset < 0 || parse_special < 0 || add_bos < 0) {
    ses_error("PREFILL", "invalid boolean option");
    return -1;
  }
  const jv* j_ids = json_get(req, "ids");
  const char* text = g4_req_str(req, "text", NULL);
  if (!text) text = g4_req_str(req, "prompt", NULL);
  if (j_ids && text) {
    ses_error("PREFILL", "specify either text or ids, not both");
    return -1;
  }
  if (!j_ids && !text) {
    ses_error("PREFILL", "missing text or ids");
    return -1;
  }

  int32_t* use_ids = ids;
  int use_alloc = 0;
  int n = 0;
  if (j_ids) {
    if (j_ids->type != J_ARR || j_ids->n == 0 || j_ids->n > (size_t)cap) {
      ses_error("PREFILL", "invalid ids array");
      return -1;
    }
    for (size_t i = 0; i < j_ids->n; i++) {
      const jv* it = j_ids->items[i];
      if (!it || it->type != J_NUM || !isfinite(it->num) ||
          it->num < 0 || it->num >= rt->meta.hp.n_vocab || (int)it->num != it->num) {
        ses_error("PREFILL", "invalid token id in ids array");
        return -1;
      }
      ids[i] = (int32_t)it->num;
    }
    n = (int)j_ids->n;
  } else {
    int erc = ses_encode_text(&rt->meta.tok, text, add_bos, parse_special, ids, cap,
                              &use_ids, &n, &use_alloc);
    if (erc != 0) {
      ses_error("PREFILL", erc == -2 ? "text exceeds max tokenizable length" : "oom tokenizing text");
      return -1;
    }
    if (n <= 0) {
      if (use_alloc) free(use_ids);
      ses_error("PREFILL", "tokenization produced 0 tokens");
      return -1;
    }
  }

  int base_pos = do_reset ? 0 : rt->pos;
  if (n > rt->ctx_cap - base_pos) {
    if (use_alloc) free(use_ids);
    ses_error_overflow("PREFILL", "prefill exceeds ctx_cap", n, base_pos, rt->ctx_cap);
    return -1;
  }
  if (do_reset) {
    if (g4_rt_reset_checked(rt) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
      if (use_alloc) free(use_ids);
      ses_error("PREFILL", "cuda reset failed");
      return -1;
    }
    st->next_tok = -1;
    for (int i = 0; i < G4_MINSKY_MAX_DEPTH; i++) {
      st->slot_ids[i] = -1;
      st->saved_next[i] = -1;
    }
  }

  double t0 = g4_now_ms();
  int32_t next = -1;
  st->next_tok = -1;
  st->parent_logits_valid = 0;
  int prc = g4_prefill_ids(rt, use_ids, n, &next, bufs->parent_logits);
  if (use_alloc) free(use_ids);
  if (rt->pos > st->peak_pos) st->peak_pos = rt->pos;
  if (prc != 0) {
    ses_error("PREFILL", "g4_prefill_ids failed");
    return -1;
  }
  int last_row = (n - 1) % rt->m_max;
  if (last_row > 0) {
    size_t hb = (size_t)rt->meta.hp.n_embd * sizeof(float);
    if (cuMemcpyDtoDAsync(rt->d_x, rt->d_x + (uint64_t)last_row * (uint64_t)hb, hb, rt->gc.stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
      ses_error("PREFILL", "anchor copy failed");
      return -1;
    }
  }
  double elapsed_us = (g4_now_ms() - t0) * 1000.0;
  st->next_tok = next;
  st->parent_logits_valid = 1;
  st->total_prefill_tokens += (uint64_t)n;
  (void)llb_work_charge_tokens(&st->meter, (uint64_t)n, 0ull, 0ull);

  fprintf(ses_out(), "{\"ok\":true,\"cmd\":\"PREFILL\",\"added_tokens\":%d,\"tokens\":%d,\"n_tokens\":%d,\"pos\":%d,"
          "\"peak_pos\":%d,\"peak_kv_pos\":%d,\"next_token\":%d,\"elapsed_us\":%.3f}\n",
          n, n, n, rt->pos, st->peak_pos, st->peak_pos, st->next_tok, elapsed_us);
  fflush(ses_out());
  return 0;
}

static int ses_handle_generate(G4Runtime* rt, SessionState* st, SessionBufs* bufs, const jv* req) {
  if (st->batch_open) { ses_error("GENERATE", "open batch must be promoted or aborted first"); return -1; }
  const G4Tokenizer* tok = &rt->meta.tok;
  int max_tokens = g4_req_count(req, "max_tokens", 512);
  int max_think_req = g4_req_count(req, "max_think_tokens", -2);
  int rf_toks = g4_req_count(req, "rf_toks", 0);
  int think = g4_req_bool(req, "think", 1);
  int return_ids = g4_req_bool(req, "return_ids", 0);
  const char* rf_suffix = g4_req_str(req, "rf_suffix", "<channel|>\nFinal Answer:");
  const jv* j_temp = json_get(req, "temperature");
  double temp = 0.0;
  if (j_temp) {
    if (j_temp->type != J_NUM || !isfinite(j_temp->num) || j_temp->num < 0.0) {
      ses_error("GENERATE", "invalid temperature");
      return -1;
    }
    temp = j_temp->num;
  }
  uint64_t rng = 0;
  if (ses_parse_seed(req, st->rng_state ? st->rng_state : UINT64_C(20261016), &rng) != 0) {
    ses_error("GENERATE", "invalid seed (must be integral 0..2^53-1 or u64 string)");
    return -1;
  }
  if (max_tokens < 0 || max_think_req == -1 || rf_toks < 0 || think < 0 || return_ids < 0 || !rf_suffix) {
    ses_error("GENERATE", "invalid generation parameters");
    return -1;
  }
  if (st->next_tok < 0 || rt->pos <= 0) {
    ses_error("GENERATE", "no prefilled context; call PREFILL first");
    return -1;
  }

  // Parse optional stop_seqs array
  const char* stops[SES_MAX_STOPS];
  size_t stop_lens[SES_MAX_STOPS];
  int n_stops = 0;
  const jv* j_stops = json_get(req, "stop_seqs");
  if (j_stops) {
    if (j_stops->type != J_ARR || j_stops->n > SES_MAX_STOPS) {
      ses_error("GENERATE", "invalid stop_seqs array");
      return -1;
    }
    for (size_t i = 0; i < j_stops->n; i++) {
      const jv* s = j_stops->items[i];
      if (!s || s->type != J_STR || !s->str[0]) {
        ses_error("GENERATE", "stop_seqs entries must be non-empty strings");
        return -1;
      }
      stops[n_stops] = s->str;
      stop_lens[n_stops] = strlen(s->str);
      n_stops++;
    }
  }

  int32_t ch_end = -1;
  if (think && ses_resolve_ch_end(tok, &ch_end) != 0) {
    ses_error("GENERATE", "failed to resolve <channel|> token");
    return -1;
  }

  int32_t suffix_ids[512];
  int suffix_n = 0;
  int use_rf = (think && rf_toks > 0);
  if (use_rf) {
    suffix_n = g4_tok_encode_ex(tok, rf_suffix, 0, 1, suffix_ids, 512);
    if (suffix_n <= 0 || suffix_n >= 512) {
      ses_error("GENERATE", "invalid rf_suffix tokenization");
      return -1;
    }
    if (suffix_n > rt->ctx_cap - rt->pos) {
      ses_error_overflow("GENERATE", "insufficient ctx_cap remaining for rf_suffix",
                         suffix_n, rt->pos, rt->ctx_cap);
      return -1;
    }
  }

  int64_t cap64 = (int64_t)rt->ctx_cap;
  int64_t mt64 = (max_tokens > cap64) ? cap64 : (int64_t)max_tokens;
  int64_t rf64 = (rf_toks > cap64) ? cap64 : (int64_t)rf_toks;
  int64_t mth64 = (max_think_req > cap64) ? cap64 : (int64_t)max_think_req;

  int stage_budget[2];
  if (!think) {
    stage_budget[0] = 0;
    stage_budget[1] = (int)mt64;
  } else if (use_rf) {
    if (mth64 >= 0) {
      stage_budget[0] = (int)mth64;
      int64_t sum64 = mth64 + rf64;
      if (sum64 > cap64) sum64 = cap64;
      if (mt64 < sum64) mt64 = sum64;
    } else {
      stage_budget[0] = (mt64 > rf64) ? (int)(mt64 - rf64) : 0;
    }
    stage_budget[1] = (int)rf64;
  } else {
    stage_budget[0] = (mth64 >= 0 && mth64 < mt64) ? (int)mth64 : (int)mt64;
    stage_budget[1] = (int)mt64;
  }
  max_tokens = (int)mt64;

  sb text[2] = {0}, full = {0};
  int32_t* gen_ids = NULL;
  int gen_id_cap = 0, gen_id_n = 0;
  if (return_ids) {
    int avail_ctx = (rt->ctx_cap > rt->pos) ? (rt->ctx_cap - rt->pos) : 0;
    int64_t max_emit64 = (int64_t)stage_budget[0] + (int64_t)stage_budget[1];
    if (max_emit64 < mt64) max_emit64 = mt64;
    if (max_emit64 > (int64_t)avail_ctx) max_emit64 = (int64_t)avail_ctx;
    gen_id_cap = (int)max_emit64;
    gen_ids = (int32_t*)malloc((size_t)(gen_id_cap > 0 ? gen_id_cap : 1) * sizeof *gen_ids);
    if (!gen_ids) {
      ses_error("GENERATE", "oom gen_ids");
      return -1;
    }
  }

  int counts[2] = {0, 0};
  int seen_end = 0, rf_triggered = 0, hit_eog = 0, hit_ctx = 0, hit_budget = 0;
  const char* matched_stop = NULL;
  int32_t cur = st->next_tok;
  if (temp > 0.0) {
    if (ses_refresh_parent_logits(rt, st, bufs) != 0) { free(gen_ids); ses_error("GENERATE", "parent logits failed"); return -1; }
    cur = ses_sample_logits_f32(bufs->parent_logits, rt->meta.hp.n_vocab, temp, &rng);
  }
  st->next_tok = -1;
  int rc = -1;
  double t0 = g4_now_ms();

  for (int stage = think ? 0 : 1; stage < 2 && !g4_gpu_cancelled && !hit_eog && !matched_stop && !hit_ctx && !hit_budget; stage++) {
    if (stage == 1 && think && !seen_end) {
      if (!use_rf) break;
      if (suffix_n > rt->ctx_cap - rt->pos) { hit_ctx = 1; break; }
      if (g4_prefill_ids(rt, suffix_ids, suffix_n, &cur, temp > 0.0 ? bufs->parent_logits : NULL) != 0 ||
          g4_buf_append(&full, rf_suffix, strlen(rf_suffix)) != 0) {
        goto cleanup;
      }
      if (temp > 0.0) { st->parent_logits_valid = 1; cur = ses_sample_logits_f32(bufs->parent_logits, rt->meta.hp.n_vocab, temp, &rng); }
      else st->parent_logits_valid = 0;
      st->total_prefill_tokens += (uint64_t)suffix_n;
      (void)llb_work_charge_tokens(&st->meter, (uint64_t)suffix_n, 0ull, 0ull);
      if (rt->pos > st->peak_pos) st->peak_pos = rt->pos;
      rf_triggered = 1;
    } else if (stage == 1 && think && seen_end) {
      // Natural thought close: allow remaining total max_tokens budget for Stage 2 answer.
      stage_budget[1] = (max_tokens > counts[0]) ? (max_tokens - counts[0]) : 0;
    }

    int pos_lim = (stage == 0 && use_rf) ? (rt->ctx_cap - suffix_n) : rt->ctx_cap;
    while (counts[stage] < stage_budget[stage] && !g4_gpu_cancelled) {
      if (rt->pos >= pos_lim) { hit_ctx = 1; break; }
      if (!ses_can_afford_decode(st, 1ull)) { hit_budget = 1; break; }
      if (g4_tok_is_eog(tok, cur)) { hit_eog = 1; break; }
      if (stage == 1 && think && cur == ch_end) { hit_eog = 1; break; }
      if (cur < 0 || cur >= tok->n_vocab) goto cleanup;

      char piece[1024];
      if (tok->len[cur] >= sizeof piece) goto cleanup;
      int plen = g4_tok_piece(tok, cur, piece, sizeof piece, 1);
      int is_delim = (stage == 0 && think && cur == ch_end);
      size_t prev_t1_len = text[1].n;
      if (g4_buf_append(&full, piece, (size_t)plen) != 0 ||
          (!is_delim && g4_buf_append(&text[stage], piece, (size_t)plen) != 0)) {
        goto cleanup;
      }
      if (gen_ids && gen_id_n < gen_id_cap) {
        gen_ids[gen_id_n++] = cur;
      }
      counts[stage]++;
      (void)llb_work_charge_tokens(&st->meter, 0ull, 1ull, 0ull);
      st->physical_decode_rows++;
      st->useful_tokens++;
      int32_t next_id = -1;
      if (temp > 0.0) {
        if (g4_forward_decode_dpos(rt, cur, NULL, bufs->parent_logits) != 0) goto cleanup;
        st->parent_logits_valid = 1;
        next_id = ses_sample_logits_f32(bufs->parent_logits, rt->meta.hp.n_vocab, temp, &rng);
      } else {
        if (g4_forward_chunk(rt, &cur, 1, &next_id, NULL) != 0) goto cleanup;
        st->parent_logits_valid = 0;
      }
      cur = next_id;
      if (rt->pos > st->peak_pos) st->peak_pos = rt->pos;
      if (is_delim) { seen_end = 1; break; }

      if (stage == 1 && n_stops > 0) {
        size_t stop_end = 0;
        int si = ses_find_stop(&text[1], prev_t1_len, stops, stop_lens, n_stops, &stop_end);
        if (si >= 0) {
          matched_stop = stops[si];
          if (text[1].p && stop_end < text[1].n) {
            text[1].n = stop_end;
            text[1].p[stop_end] = 0;
          }
          break;
        }
      }
    }
  }

  double elapsed_us = (g4_now_ms() - t0) * 1000.0;
  int total_gen = counts[0] + counts[1];
  st->next_tok = cur;
  st->rng_state = rng;
  st->total_generated_tokens += (uint64_t)total_gen;
  double tok_s = (total_gen > 0 && elapsed_us > 1.0) ? ((double)total_gen * 1e6 / elapsed_us) : 0.0;
  const char* finish = g4_gpu_cancelled ? "cancelled"
                     : hit_budget       ? "budget_exhausted"
                     : hit_eog          ? "stop"
                     : matched_stop     ? "stop_seq"
                     : hit_ctx          ? "ctx_limit"
                                        : "length";

  FILE* out = ses_out();
  fprintf(out, "{\"ok\":true,\"cmd\":\"GENERATE\",\"thought_text\":");
  g4_json_escape_print_n(out, text[0].p ? text[0].p : "", text[0].n);
  fputs(",\"answer_text\":", out);
  g4_json_escape_print_n(out, text[1].p ? text[1].p : "", text[1].n);
  fputs(",\"full_text\":", out);
  g4_json_escape_print_n(out, full.p ? full.p : "", full.n);
  fputs(",\"text\":", out);
  g4_json_escape_print_n(out, full.p ? full.p : "", full.n);
  fprintf(out, ",\"stage1_tokens\":%d,\"stage2_tokens\":%d,\"tokens_generated\":%d,\"tokens\":%d,"
          "\"rf_triggered\":%s,\"stage2_triggered\":%s,\"finish\":\"%s\",\"stop_seq\":",
          counts[0], counts[1], total_gen, total_gen,
          rf_triggered ? "true" : "false", rf_triggered ? "true" : "false", finish);
  if (matched_stop) g4_json_escape_print(out, matched_stop);
  else fputs("null", out);
  if (gen_ids) {
    fputs(",\"ids\":[", out);
    for (int i = 0; i < gen_id_n; i++) fprintf(out, "%s%d", i ? "," : "", gen_ids[i]);
    fputc(']', out);
  }
  fprintf(out, ",\"pos\":%d,\"peak_pos\":%d,\"peak_kv_pos\":%d,\"next_token\":%d,"
          "\"elapsed_us\":%.3f,\"wall_ms\":%.3f,\"tok_s\":%.2f,\"graph_used\":%s}\n",
          rt->pos, st->peak_pos, st->peak_pos, st->next_tok,
          elapsed_us, elapsed_us / 1000.0, tok_s,
          rt->dec_graph_ready[rt->exact_mode ? 1 : 0] ? "true" : "false");
  fflush(out);
  rc = 0;

cleanup:
  if (rc != 0) ses_error("GENERATE", "generation failed");
  free(gen_ids);
  free(text[0].p);
  free(text[1].p);
  free(full.p);
  return rc;
}

static int ses_handle_push(G4Runtime* rt, SessionState* st, SessionBufs* bufs, const jv* req) {
  if (st->batch_open) { ses_error("PUSH", "open batch must be promoted or aborted first"); return -1; }
  int slot = g4_req_count(req, "slot", rt->minsky_depth);
  int eager = g4_req_bool(req, "eager", 0);
  if (slot < 0 || eager < 0) {
    ses_error("PUSH", "invalid slot or eager parameter");
    return -1;
  }
  if (rt->minsky_depth >= G4_MINSKY_MAX_DEPTH) {
    ses_error("PUSH", "minsky stack full");
    return -1;
  }
  if (ses_find_slot(st, rt->minsky_depth, slot) >= 0) {
    ses_error("PUSH", "slot already active on stack");
    return -1;
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("PUSH", "pre-push stream sync failed");
    return -1;
  }

  int fid = 0;
  double t0 = g4_now_ms();
  if (g4_minsky_push(rt, eager, &fid) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("PUSH", "g4_minsky_push failed");
    return -1;
  }
  int d = rt->minsky_depth - 1;
  size_t hb = (size_t)rt->meta.hp.n_embd * sizeof(float);
  if (bufs && bufs->push_x_pool && bufs->push_xn_pool &&
      (cuMemcpyDtoHAsync(bufs->push_x_pool + (size_t)d * (size_t)rt->meta.hp.n_embd, rt->d_x, hb, rt->gc.stream) != CUDA_SUCCESS ||
       cuMemcpyDtoHAsync(bufs->push_xn_pool + (size_t)d * (size_t)rt->meta.hp.n_embd, rt->d_x_norm, hb, rt->gc.stream) != CUDA_SUCCESS ||
       cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS)) {
    ses_error("PUSH", "anchor save failed");
    return -1;
  }
  double lat_us = (g4_now_ms() - t0) * 1000.0;
  st->slot_ids[d] = slot;
  st->saved_next[d] = st->next_tok;
  st->saved_rng[d] = st->rng_state;
  st->saved_anchor_valid[d] = (bufs && bufs->push_x_pool && bufs->push_xn_pool) ? 1 : 0;
  uint64_t sb_bytes = rt->minsky_stack[d].saved_bytes;
  st->n_pushes++;
  st->last_push_us = lat_us;
  st->total_push_us += lat_us;
  st->total_saved_bytes += sb_bytes;

  fprintf(ses_out(), "{\"ok\":true,\"cmd\":\"PUSH\",\"slot\":%d,\"frame_id\":%d,\"pos\":%d,\"saved_pos\":%d,\"depth\":%d,"
          "\"saved_bytes\":%" PRIu64 ",\"latency_us\":%.3f}\n",
          slot, fid, rt->pos, rt->pos, rt->minsky_depth, sb_bytes, lat_us);
  fflush(ses_out());
  return 0;
}

static int ses_handle_pop(G4Runtime* rt, SessionState* st, SessionBufs* bufs, const jv* req) {
  if (st->batch_open) { ses_error("POP", "open batch must be promoted or aborted first"); return -1; }
  if (rt->minsky_depth <= 0) {
    ses_error("POP", "minsky stack empty");
    return -1;
  }
  int has_slot = (json_get(req, "slot") != NULL);
  int slot = has_slot ? g4_req_count(req, "slot", -1) : st->slot_ids[rt->minsky_depth - 1];
  if (slot < 0) {
    ses_error("POP", "invalid slot parameter");
    return -1;
  }
  int idx = ses_find_slot(st, rt->minsky_depth, slot);
  if (idx < 0) {
    ses_error("POP", "requested slot not active on stack");
    return -1;
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("POP", "pre-pop stream sync failed");
    return -1;
  }

  int pos_before = rt->pos;
  int32_t target_next = st->saved_next[idx];
  uint64_t target_rng = st->saved_rng[idx];
  int had_anchor = st->saved_anchor_valid[idx];
  st->next_tok = -1;
  uint64_t total_rb = 0;
  double t0 = g4_now_ms();
  while (rt->minsky_depth > idx) {
    uint64_t rb = 0;
    if (g4_minsky_pop(rt, &rb) != 0) {
      ses_error("POP", "g4_minsky_pop failed");
      return -1;
    }
    st->slot_ids[rt->minsky_depth] = -1;
    st->saved_next[rt->minsky_depth] = -1;
    st->saved_rng[rt->minsky_depth] = 0;
    st->saved_anchor_valid[rt->minsky_depth] = 0;
    total_rb += rb;
  }
  if (had_anchor && bufs && bufs->push_x_pool && bufs->push_xn_pool) {
    size_t hb = (size_t)rt->meta.hp.n_embd * sizeof(float);
    if (cuMemcpyHtoDAsync(rt->d_x, bufs->push_x_pool + (size_t)idx * (size_t)rt->meta.hp.n_embd, hb, rt->gc.stream) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(rt->d_x_norm, bufs->push_xn_pool + (size_t)idx * (size_t)rt->meta.hp.n_embd, hb, rt->gc.stream) != CUDA_SUCCESS) {
      ses_error("POP", "anchor restore failed");
      return -1;
    }
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    ses_error("POP", "post-pop stream sync failed");
    return -1;
  }
  double lat_us = (g4_now_ms() - t0) * 1000.0;
  st->next_tok = target_next;
  st->rng_state = target_rng;
  st->parent_logits_valid = 0; // force lazy refresh from restored d_x_norm[0]
  st->n_pops++;
  st->last_pop_us = lat_us;
  st->total_pop_us += lat_us;
  st->total_restored_bytes += total_rb;

  fprintf(ses_out(), "{\"ok\":true,\"cmd\":\"POP\",\"slot\":%d,\"pos\":%d,\"pos_before\":%d,"
          "\"erased_tokens\":%d,\"evicted_tokens\":%d,\"depth\":%d,\"restored_bytes\":%" PRIu64 ","
          "\"latency_us\":%.3f,\"next_token\":%d}\n",
          slot, rt->pos, pos_before, pos_before - rt->pos, pos_before - rt->pos, rt->minsky_depth,
          total_rb, lat_us, st->next_tok);
  fflush(ses_out());
  return 0;
}

static int ses_handle_commit(G4Runtime* rt, SessionState* st, const jv* req) {
  if (st->batch_open) { ses_error("COMMIT", "open batch must be promoted or aborted first"); return -1; }
  if (rt->minsky_depth <= 0) {
    ses_error("COMMIT", "minsky stack empty");
    return -1;
  }
  int has_slot = (json_get(req, "slot") != NULL);
  int slot = has_slot ? g4_req_count(req, "slot", -1) : st->slot_ids[rt->minsky_depth - 1];
  if (slot < 0) {
    ses_error("COMMIT", "invalid slot parameter");
    return -1;
  }
  int idx = ses_find_slot(st, rt->minsky_depth, slot);
  if (idx < 0) {
    ses_error("COMMIT", "requested slot not active on stack");
    return -1;
  }
  while (rt->minsky_depth > idx) {
    if (g4_minsky_commit(rt) != 0) {
      ses_error("COMMIT", "g4_minsky_commit failed");
      return -1;
    }
    st->slot_ids[rt->minsky_depth] = -1;
    st->saved_next[rt->minsky_depth] = -1;
    st->n_commits++;
  }
  fprintf(ses_out(), "{\"ok\":true,\"cmd\":\"COMMIT\",\"slot\":%d,\"pos\":%d,\"depth\":%d}\n",
          slot, rt->pos, rt->minsky_depth);
  fflush(ses_out());
  return 0;
}

static int ses_handle_set_agency_bank(G4SuffixRuntime* sbr, G4Runtime* rt, SessionState* st,
                                      const SessionBufs* bufs, const jv* req) {
  if (st->batch_open) { ses_error("SET_AGENCY_BANK", "open batch must be promoted or aborted first"); return -1; }
  const char* mode = g4_req_str(req, "mode", "hadamard");
  if (!mode || !*mode) { ses_error("SET_AGENCY_BANK", "invalid mode"); return -1; }
  int B = g4_req_count(req, "B", 8);
  const jv* ja = json_get(req, "alpha");
  float alpha = (ja && ja->type == J_NUM && isfinite(ja->num)) ? (float)ja->num : 0.35f;
  uint64_t seed = 0;
  if (ses_parse_seed(req, UINT64_C(0x51600128), &seed) != 0) {
    ses_error("SET_AGENCY_BANK", "invalid seed"); return -1;
  }
  int rc = 0;
  if (!strcasecmp(mode, "clear")) {
    rc = g4_agency_bank_clear_policies(sbr, rt);
  } else if (!strcasecmp(mode, "repulsive")) {
    int fail_l = 1, base_l = 0, pol_id = 1;
    float eta = 4.0f, mabs = 2.0f;
    size_t stride = (size_t)rt->meta.hp.n_layer * (size_t)rt->meta.hp.n_expert;
    if (!bufs->last_rlog ||
        ses_validate_repulsive_req_cpu(req, bufs->last_rlog_valid, bufs->last_rlog_lanes,
                                       bufs->last_rlog_step, bufs->last_rlog_batch_steps,
                                       bufs->last_rlog_active_mask, bufs->last_rlog_batch_id,
                                       &fail_l, &base_l, &pol_id, &eta, &mabs) != 0) {
      ses_error("SET_AGENCY_BANK", "missing, stale, step-mismatched, or padded router logits for repulsive compile");
      return -1;
    }
    rc = g4_agency_compile_repulsive_bias(sbr, rt, (uint32_t)pol_id,
             bufs->last_rlog + (size_t)fail_l * stride, bufs->last_rlog + (size_t)base_l * stride,
             eta, mabs, 6, 24, 15.0f, 4.0f, NULL);
  } else {
    rc = g4_agency_bank_set_hadamard_aim516(sbr, rt, B, alpha, 6, 24, 15.0f, 4.0f, seed);
  }
  const jv* jlp = json_get(req, "lane_policies");
  if (rc == 0 && jlp) {
    if (jlp->type != J_ARR || jlp->n == 0 || jlp->n > G4_SUFFIX_MAX_LANES) { rc = -1; }
    else {
      int32_t pols[G4_SUFFIX_MAX_LANES];
      for (size_t i = 0; i < jlp->n; i++) {
        if (!jlp->items[i] || jlp->items[i]->type != J_NUM || !isfinite(jlp->items[i]->num) ||
            jlp->items[i]->num < -2147483648.0 || jlp->items[i]->num > 2147483647.0 ||
            (double)(int32_t)jlp->items[i]->num != jlp->items[i]->num) { rc = -1; break; }
        pols[i] = (int32_t)jlp->items[i]->num;
      }
      if (rc == 0) rc = g4_agency_bank_set_lane_policies(sbr, rt, pols, (int)jlp->n);
    }
  }
  if (rc != 0) { ses_error("SET_AGENCY_BANK", "agency bank update failed"); return -1; }
  FILE* out = ses_out();
  fprintf(out, "{\"ok\":true,\"cmd\":\"SET_AGENCY_BANK\",\"mode\":\"%s\",\"B\":%d,\"alpha\":%.4f,\"seed\":%" PRIu64 ",\"lane_policies\":[",
          mode, B, (double)alpha, seed);
  for (int i = 0; i < G4_SUFFIX_MAX_LANES; i++) fprintf(out, "%s%d", i ? "," : "", sbr->agency.h_lane_policy[i]);
  fprintf(out, "],\"agency_vram_bytes\":%" PRIu64 ",\"graph_resets\":%" PRIu64 "}\n",
          sbr->agency_vram_bytes, sbr->graph_reset_count);
  fflush(out);
  return 0;
}

// Shared execution & JSON emission engine for GENERATE_BATCH and CONTINUE_BATCH (V2.2 resumable bursts).
static int ses_run_batch_steps(G4SuffixRuntime* sbr, G4Runtime* rt, SessionState* st,
                               SessionBufs* bufs, int chunk_limit, const char* cmd_name, double t0) {
  ActiveBatchState* ab = bufs ? bufs->active_batch : NULL;
  if (!ab || !bufs->batch_lane_ids) {
    ses_error(cmd_name, "missing active batch state");
    return -1;
  }
  const G4Tokenizer* tok = &rt->meta.tok;
  int B = ab->B, D = ab->D, V = rt->meta.hp.n_vocab;
  int32_t pad_id = (rt->meta.hp.bos_token_id >= 0) ? rt->meta.hp.bos_token_id : 0;
  int target_end = ab->step + chunk_limit;
  if (target_end > D) target_end = D;

  int ok = 1;
  int d_steps = 0;
  uint64_t d_phys = 0, d_use = 0, d_pad = 0, d_eos = 0;

  while (ab->step < target_end && ok && !g4_gpu_cancelled) {
    int all_done = 1;
    for (int l = 0; l < B; l++) if (!ab->finished[l]) { all_done = 0; break; }
    if (all_done) break;
    if (!ses_can_afford_decode(st, (uint64_t)B)) { ab->budget_hit = 1; break; }

    int s = ab->step;
    (void)llb_work_charge_tokens(&st->meter, 0, (uint64_t)B, 0);
    d_phys += (uint64_t)B; ab->total_phys += (uint64_t)B;
    d_steps++; ab->step++;

    int32_t in_ids[G4_SUFFIX_MAX_LANES], gr_nxt[G4_SUFFIX_MAX_LANES], mon_ids[G4_SUFFIX_MAX_LANES];
    uint32_t step_active_mask = 0u;
    for (int l = 0; l < B; l++) {
      in_ids[l] = ab->finished[l] ? pad_id : ab->cur_id[l];
      if (ab->finished[l]) { d_pad++; ab->total_pad++; }
      else step_active_mask |= (1u << (unsigned)l);
    }
    if (g4_suffix_set_live_mask(sbr, rt, step_active_mask) != 0) { ok = 0; break; }
    int did_cap = (s == ab->cap_step && bufs->last_rlog != NULL);
    if (did_cap) { sbr->capture_rlog_dst = bufs->last_rlog; sbr->capture_rlog_lanes = B; }
    G4SuffixStepTelemetry tel;
    int src = g4_suffix_step(sbr, rt, in_ids, gr_nxt, &tel);
    sbr->capture_rlog_dst = NULL; sbr->capture_rlog_lanes = 0;
    if (src != 0) { ok = 0; break; }
    if (did_cap) {
      bufs->last_rlog_valid = 1; bufs->last_rlog_lanes = B; bufs->last_rlog_step = s;
      bufs->last_rlog_active_mask = step_active_mask;
      snprintf(bufs->last_rlog_batch_id, sizeof bufs->last_rlog_batch_id, "%s", st->batch_id);
    }
    ab->sum_ub += tel.mean_unique_experts; ab->sum_bw_ub += tel.byte_weighted_u_b; ab->sum_act_b += tel.active_expert_bytes;

    int newly_fin[G4_SUFFIX_MAX_LANES] = {0};
    for (int l = 0; l < B && ok; l++) {
      if (ab->finished[l]) { mon_ids[l] = pad_id; continue; }
      char piece[1024];
      if (ab->cur_id[l] < 0 || ab->cur_id[l] >= tok->n_vocab || tok->len[ab->cur_id[l]] >= sizeof piece) { ok = 0; break; }
      int plen = g4_tok_piece(tok, ab->cur_id[l], piece, sizeof piece, 1);
      size_t prev_n = ab->ltxt[l].n;
      if (g4_buf_append(&ab->ltxt[l], piece, (size_t)plen) != 0) { ok = 0; break; }
      int32_t* lane_tape = bufs->batch_lane_ids + (size_t)l * bufs->batch_lane_stride;
      lane_tape[ab->acc_len[l]] = ab->cur_id[l];
      ab->acc_len[l]++; d_use++; ab->total_use++;

      int32_t nxt = gr_nxt[l];
      if (ab->temps[l] > 0.0) {
        if (g4_suffix_compute_lane_logits(sbr, rt, l, bufs->tmp_logits) != 0) { ok = 0; break; }
        nxt = ses_sample_logits_f32(bufs->tmp_logits, V, ab->temps[l], &ab->rng[l]);
      }
      mon_ids[l] = nxt; ab->term_nxt[l] = nxt; ab->cur_id[l] = nxt; ab->vis_len[l] = ab->ltxt[l].n;

      size_t s_end = 0;
      int si = (ab->n_stops > 0) ? ses_find_stop(&ab->ltxt[l], prev_n, (const char* const*)ab->stops, ab->stop_lens, ab->n_stops, &s_end) : -1;
      if (si >= 0) {
        ab->finished[l] = 1; newly_fin[l] = 1; ab->fin_rsn[l] = "stop_seq"; ab->m_stop[l] = ab->stops[si];
        ab->vis_len[l] = s_end; d_eos++; ab->total_eos++;
      } else if (g4_tok_is_eog(tok, nxt)) {
        ab->finished[l] = 1; newly_fin[l] = 1; ab->fin_rsn[l] = "stop"; d_eos++; ab->total_eos++;
      } else if (ab->enable_loop_retire) {
        int lrc = ses_detect_lane_loop_cpu(ab->ltxt[l].p, ab->ltxt[l].n, lane_tape, ab->acc_len[l]);
        if (lrc != 0) {
          ab->finished[l] = 1; newly_fin[l] = 1;
          ab->fin_rsn[l] = (lrc == 1) ? "loop_marker" : "loop_repeat32";
          ab->loop_retired_mask |= (1u << (unsigned)l);
        }
      }
      if (!ab->finished[l] && s + 1 == D) {
        ab->finished[l] = 1; newly_fin[l] = 1; ab->fin_rsn[l] = "length";
      }
    }
    if (ok) g4_suffix_update_monitors(sbr, mon_ids, &tel);
    for (int l = 0; l < B && ok; l++) {
      if (newly_fin[l] && g4_suffix_capture_lane_terminal(sbr, rt, l, ab->term_nxt[l], ab->rng[l], &st->terminals[l]) != 0) ok = 0;
    }
  }

  // Finalize unfinished lanes ONLY if budget exhausted or cancelled; otherwise yield cleanly!
  int any_active = 0;
  for (int l = 0; l < B && ok; l++) {
    if (!ab->finished[l]) {
      if (ab->budget_hit || g4_gpu_cancelled) {
        ab->finished[l] = 1;
        ab->fin_rsn[l] = ab->budget_hit ? "budget_exhausted" : "cancelled";
        if (g4_suffix_capture_lane_terminal(sbr, rt, l, ab->term_nxt[l], ab->rng[l], &st->terminals[l]) != 0) ok = 0;
      } else {
        any_active = 1;
      }
    }
  }

  if (!ok) {
    if (d_phys > d_use + d_pad) d_pad += (d_phys - (d_use + d_pad));
    st->physical_decode_rows += d_phys;
    st->useful_tokens += d_use;
    st->padding_rows += d_pad;
    st->eos_stop_rows += d_eos;
    st->total_generated_tokens += d_use;
    st->rejected_rows += ab->total_phys;
    st->last_batch_phys_rows = 0;
    bufs->last_rlog_valid = 0; bufs->last_rlog_lanes = 0; bufs->last_rlog_step = 0;
    bufs->last_rlog_batch_steps = 0; bufs->last_rlog_active_mask = 0u; bufs->last_rlog_batch_id[0] = 0;
    int ab_rc = g4_suffix_abort(sbr, rt);
    ses_free_active_batch(bufs);
    st->batch_open = 0;
    if (ab_rc != 0) {
      sbr->promotion_poisoned = 1;
      ses_error(cmd_name, "ERROR_REQUIRES_RECOVERY: batch step and rollback failed; call RESET");
    } else {
      st->next_tok = st->saved_batch_next;
      st->rng_state = st->saved_batch_rng;
      st->parent_logits_valid = st->saved_batch_logits_valid;
      llb_work_record_rollback(&st->meter);
      ses_error(cmd_name, "batch step failed");
    }
    return -1;
  }

  ab->yielded = any_active;
  if (bufs->last_rlog_valid) bufs->last_rlog_batch_steps = ab->step;
  double el_us = (g4_now_ms() - t0) * 1000.0;
  for (int l = 0; l < G4_SUFFIX_MAX_LANES; l++) bufs->batch_lane_lens[l] = 0;
  for (int l = 0; l < B; l++) bufs->batch_lane_lens[l] = ab->acc_len[l];

  st->batch_open = 1; st->batch_B = B; st->batch_D = D; st->batch_steps = ab->step;
  st->last_batch_phys_rows = ab->total_phys;
  st->physical_decode_rows += d_phys; st->useful_tokens += d_use; st->padding_rows += d_pad;
  st->eos_stop_rows += d_eos; st->total_generated_tokens += d_use;

  FILE* out = ses_out();
  fprintf(out, "{\"ok\":true,\"cmd\":\"%s\",\"batch_id\":", cmd_name);
  g4_json_escape_print(out, st->batch_id);
  fprintf(out, ",\"B\":%d,\"D\":%d,\"steps_executed\":%d,\"delta_steps\":%d,\"cursor\":%d,"
          "\"yielded\":%s,\"budget_exhausted\":%s,\"loop_retired_mask\":%u,\"lanes\":[",
          B, D, ab->step, d_steps, ab->step, ab->yielded ? "true" : "false",
          ab->budget_hit ? "true" : "false", ab->loop_retired_mask);
  for (int l = 0; l < B; l++) {
    const char* fstr = ab->finished[l] ? ab->fin_rsn[l] : "active";
    fprintf(out, "%s{\"lane\":%d,\"accepted_length\":%d,\"completed\":%s,\"finish\":\"%s\",\"finish_reason\":\"%s\",\"stop_seq\":",
            l ? "," : "", l, ab->acc_len[l], ab->finished[l] ? "true" : "false", fstr, fstr);
    if (ab->m_stop[l]) g4_json_escape_print(out, ab->m_stop[l]); else fputs("null", out);
    fputs(",\"text\":", out);
    g4_json_escape_print_n(out, ab->ltxt[l].p ? ab->ltxt[l].p : "", ab->vis_len[l]);
    if (ab->return_ids) {
      fputs(",\"ids\":[", out);
      const int32_t* lt = bufs->batch_lane_ids + (size_t)l * bufs->batch_lane_stride;
      for (int i = 0; i < ab->acc_len[l]; i++) fprintf(out, "%s%d", i ? "," : "", lt[i]);
      fputc(']', out);
    }
    int32_t rpt_nxt = ab->finished[l] ? st->terminals[l].next_token : ab->term_nxt[l];
    const LlbMonitor* rpt_mon = ab->finished[l] ? &st->terminals[l].monitor : &sbr->mon[l];
    fprintf(out, ",\"next_token\":%d,\"margin_ema\":%.5f,\"router_gap_ema\":%.5f,\"monitor_flags\":%u}",
            rpt_nxt, (double)rpt_mon->margin_ema,
            (double)rpt_mon->router_gap_ema, rpt_mon->flags);
  }
  double inv_s = ab->step > 0 ? (1.0 / (double)ab->step) : 0.0;
  uint64_t mean_act_b = ab->step ? (ab->sum_act_b / (uint64_t)ab->step) : UINT64_C(0);
  uint64_t tot_anc_b = sbr->host_anchor_bytes + bufs->host_anchor_bytes;
  fprintf(out, "],\"mean_unique_experts\":%.3f,\"byte_weighted_u_b\":%.3f,\"active_expert_bytes\":%" PRIu64 ","
          "\"physical_decode_rows\":%" PRIu64 ",\"useful_tokens\":%" PRIu64 ",\"padding_rows\":%" PRIu64 ","
          "\"eos_stop_rows\":%" PRIu64 ",\"delta_physical_decode_rows\":%" PRIu64 ",\"delta_useful_tokens\":%" PRIu64 ","
          "\"delta_padding_rows\":%" PRIu64 ",\"added_kv_bytes\":%" PRIu64 ",\"host_anchor_bytes\":%" PRIu64 ","
          "\"graph_resets\":%" PRIu64 ",\"elapsed_us\":%.3f,\"wall_ms\":%.3f}\n",
          ab->sum_ub * inv_s, ab->sum_bw_ub * inv_s, mean_act_b,
          ab->total_phys, ab->total_use, ab->total_pad, ab->total_eos,
          d_phys, d_use, d_pad, sbr->added_kv_bytes, tot_anc_b, sbr->graph_reset_count, el_us, el_us / 1000.0);
  fflush(out);
  return 0;
}

static int ses_handle_generate_batch(G4SuffixRuntime* sbr, G4Runtime* rt, SessionState* st,
                                     SessionBufs* bufs, const jv* req) {
  if (st->batch_open) { ses_error("GENERATE_BATCH", "open batch already active"); return -1; }
  bufs->last_rlog_valid = 0; bufs->last_rlog_lanes = 0; bufs->last_rlog_step = 0;
  bufs->last_rlog_batch_steps = 0; bufs->last_rlog_active_mask = 0u; bufs->last_rlog_batch_id[0] = 0;
  if (st->next_tok < 0 || rt->pos <= 0) { ses_error("GENERATE_BATCH", "call PREFILL first"); return -1; }
  if (rt->minsky_depth != 0 || rt->paged.enabled) { ses_error("GENERATE_BATCH", "requires flat KV and depth==0"); return -1; }
  int B = g4_req_count(req, "B", 8), D = g4_req_count(req, "D", 128);
  int chunk_steps = g4_req_count(req, "chunk_steps", 0);
  int loop_retire = g4_req_bool(req, "loop_retire", 0);
  int return_ids = g4_req_bool(req, "return_ids", 1), cap_step = -1;
  if (B < 1 || B > G4_SUFFIX_MAX_LANES || D < 1 || D > G4_SESSION_MAX_BATCH_D || return_ids < 0 ||
      chunk_steps < 0 || chunk_steps > G4_SESSION_MAX_BATCH_D || loop_retire < 0 ||
      (size_t)D > (SIZE_MAX / sizeof(int32_t)) / (size_t)B) {
    ses_error("GENERATE_BATCH", "invalid B/D, chunk_steps, or batch horizon");
    return -1;
  }
  const jv* jcap = json_get(req, "capture_rlog_step");
  if (jcap) {
    if (jcap->type != J_NUM || !isfinite(jcap->num) || jcap->num < 0.0 || jcap->num >= (double)D ||
        (double)(int)jcap->num != jcap->num) {
      ses_error("GENERATE_BATCH", "invalid capture_rlog_step");
      return -1;
    }
    cap_step = (int)jcap->num;
  }
  const char* bid = g4_req_str(req, "batch_id", NULL);
  if (!bid || !*bid || strlen(bid) >= sizeof(st->batch_id)) {
    ses_error("GENERATE_BATCH", "missing, empty, or oversized batch_id");
    return -1;
  }
  if ((int64_t)rt->pos + (int64_t)B * (int64_t)D > (int64_t)rt->ctx_cap) {
    char cmsg[192];
    snprintf(cmsg, sizeof cmsg, "global KV ctx_cap overflow: need --ctx >= %lld (pos=%d + B=%d * D=%d), got %d",
             (long long)((int64_t)rt->pos + (int64_t)B * (int64_t)D), rt->pos, B, D, rt->ctx_cap);
    ses_error("GENERATE_BATCH", cmsg);
    return -1;
  }
  if (g4_suffix_validate_geometry_ex(rt, sbr, rt->pos, B, D) != 0) {
    ses_error("GENERATE_BATCH", "invalid B/D or suffix geometry");
    return -1;
  }
  double temps[G4_SUFFIX_MAX_LANES] = {0};
  int any_stoch = 0;
  const jv* jt = json_get(req, "temperature");
  if (jt) {
    if (jt->type == J_NUM && isfinite(jt->num) && jt->num >= 0.0) {
      for (int l = 0; l < B; l++) temps[l] = jt->num;
    } else if (jt->type == J_ARR && (int)jt->n == B) {
      for (int l = 0; l < B; l++) {
        if (!jt->items[l] || jt->items[l]->type != J_NUM || !isfinite(jt->items[l]->num) || jt->items[l]->num < 0.0) {
          ses_error("GENERATE_BATCH", "invalid temperature entry"); return -1;
        }
        temps[l] = jt->items[l]->num;
      }
    } else { ses_error("GENERATE_BATCH", "invalid temperature field"); return -1; }
    for (int l = 0; l < B; l++) if (temps[l] > 0.0) any_stoch = 1;
  }
  const char* stops[SES_MAX_STOPS]; size_t stop_lens[SES_MAX_STOPS]; int n_stops = 0;
  const jv* j_stops = json_get(req, "stop_seqs");
  if (j_stops) {
    if (j_stops->type != J_ARR || j_stops->n > SES_MAX_STOPS) { ses_error("GENERATE_BATCH", "invalid stop_seqs"); return -1; }
    for (size_t i = 0; i < j_stops->n; i++) {
      if (!j_stops->items[i] || j_stops->items[i]->type != J_STR || !j_stops->items[i]->str[0]) {
        ses_error("GENERATE_BATCH", "bad stop_seqs entry"); return -1;
      }
      stops[n_stops] = j_stops->items[i]->str; stop_lens[n_stops] = strlen(stops[n_stops]); n_stops++;
    }
  }
  uint64_t base_seed = 0;
  if (ses_parse_seed(req, UINT64_C(20261016), &base_seed) != 0) {
    ses_error("GENERATE_BATCH", "invalid seed"); return -1;
  }
  if (any_stoch && ses_refresh_parent_logits(rt, st, bufs) != 0) { ses_error("GENERATE_BATCH", "parent logits failed"); return -1; }

  ses_free_active_batch(bufs);
  ActiveBatchState* ab = (ActiveBatchState*)calloc(1u, sizeof *ab);
  int32_t* lids = (int32_t*)calloc((size_t)B * (size_t)D, sizeof(int32_t));
  if (!ab || !lids) {
    free(ab); free(lids);
    ses_error("GENERATE_BATCH", "oom active batch");
    return -1;
  }
  ab->B = B; ab->D = D; ab->cap_step = cap_step; ab->return_ids = return_ids;
  ab->any_stoch = any_stoch; ab->enable_loop_retire = loop_retire;
  for (int l = 0; l < B; l++) ab->temps[l] = temps[l];
  for (int i = 0; i < n_stops; i++) {
    ab->stops[i] = (char*)malloc(stop_lens[i] + 1u);
    if (!ab->stops[i]) {
      for (int j = 0; j < i; j++) free(ab->stops[j]);
      free(ab); free(lids);
      ses_error("GENERATE_BATCH", "oom stop_seqs");
      return -1;
    }
    memcpy(ab->stops[i], stops[i], stop_lens[i] + 1u);
    ab->stop_lens[i] = stop_lens[i];
  }
  ab->n_stops = n_stops;

  double t0 = g4_now_ms();
  if (g4_suffix_begin(sbr, rt, B, D) != 0) {
    for (int i = 0; i < ab->n_stops; i++) free(ab->stops[i]);
    free(ab); free(lids);
    ses_error("GENERATE_BATCH", "g4_suffix_begin failed");
    return -1;
  }
  sbr->skip_auto_monitor_update = 1;
  st->saved_batch_next = st->next_tok;
  st->saved_batch_rng = st->rng_state;
  st->saved_batch_logits_valid = st->parent_logits_valid;
  snprintf(st->batch_id, sizeof st->batch_id, "%s", bid);

  bufs->active_batch = ab;
  bufs->batch_lane_ids = lids;
  bufs->batch_lane_stride = (size_t)D;

  const G4Tokenizer* tok = &rt->meta.tok;
  int V = rt->meta.hp.n_vocab, H = rt->meta.hp.n_embd;
  int ok = 1;
  for (int l = 0; l < B && ok; l++) {
    st->terminals[l].h_x = bufs->term_x_pool + (size_t)l * (size_t)H;
    st->terminals[l].h_x_norm = bufs->term_xn_pool + (size_t)l * (size_t)H;
    ab->rng[l] = base_seed ^ ((uint64_t)(l + 1) * UINT64_C(0xbf58476d1ce4e5b9));
    (void)g4_agency_splitmix64(&ab->rng[l]);
    ab->cur_id[l] = (ab->temps[l] > 0.0) ? ses_sample_logits_f32(bufs->parent_logits, V, ab->temps[l], &ab->rng[l]) : st->next_tok;
    ab->term_nxt[l] = ab->cur_id[l];
    ab->fin_rsn[l] = "active";
    if (ab->cur_id[l] < 0 || ab->cur_id[l] >= V) { ok = 0; break; }
    if (g4_tok_is_eog(tok, ab->cur_id[l])) {
      ab->finished[l] = 1; ab->fin_rsn[l] = "stop"; ab->total_eos++;
      st->eos_stop_rows++;
      if (g4_suffix_capture_lane_terminal(sbr, rt, l, ab->cur_id[l], ab->rng[l], &st->terminals[l]) != 0) ok = 0;
    }
  }
  if (!ok) {
    int ab_rc = g4_suffix_abort(sbr, rt);
    ses_free_active_batch(bufs);
    if (ab_rc != 0) {
      sbr->promotion_poisoned = 1;
      ses_error("GENERATE_BATCH", "ERROR_REQUIRES_RECOVERY: batch init and rollback failed; call RESET");
    } else {
      ses_error("GENERATE_BATCH", "batch init failed");
    }
    return -1;
  }
  int run_steps = (chunk_steps > 0) ? chunk_steps : D;
  return ses_run_batch_steps(sbr, rt, st, bufs, run_steps, "GENERATE_BATCH", t0);
}

static int ses_handle_continue_batch(G4SuffixRuntime* sbr, G4Runtime* rt, SessionState* st,
                                     SessionBufs* bufs, const jv* req) {
  if (!st->batch_open || !bufs || !bufs->active_batch) {
    ses_error("CONTINUE_BATCH", "no open resumable batch");
    return -1;
  }
  ActiveBatchState* ab = bufs->active_batch;
  const char* bid = g4_req_str(req, "batch_id", NULL);
  if (!bid || strcmp(bid, st->batch_id) != 0) {
    ses_error("CONTINUE_BATCH", "batch_id mismatch");
    return -1;
  }
  if (!ab->yielded) {
    ses_error("CONTINUE_BATCH", "open batch has already completed; promote or abort");
    return -1;
  }
  const jv* jexp = json_get(req, "expected_step");
  if (jexp) {
    int exp_s = g4_req_count(req, "expected_step", -1);
    if (exp_s != ab->step) {
      ses_error("CONTINUE_BATCH", "expected_step cursor mismatch");
      return -1;
    }
  }
  int chunk_steps = g4_req_count(req, "chunk_steps", ab->D - ab->step);
  if (chunk_steps < 1 || chunk_steps > G4_SESSION_MAX_BATCH_D) {
    ses_error("CONTINUE_BATCH", "invalid chunk_steps");
    return -1;
  }
  double t0 = g4_now_ms();
  return ses_run_batch_steps(sbr, rt, st, bufs, chunk_steps, "CONTINUE_BATCH", t0);
}

static int ses_handle_promote_lane(G4SuffixRuntime* sbr, G4Runtime* rt, SessionState* st,
                                   SessionBufs* bufs, const jv* req) {
  if (!st->batch_open) { ses_error("PROMOTE_LANE", "no open batch"); return -1; }
  const char* bid = g4_req_str(req, "batch_id", NULL);
  int lane = g4_req_count(req, "lane", -1);
  if (!bid || strcmp(bid, st->batch_id) != 0 || lane < 0 || lane >= st->batch_B) {
    ses_error("PROMOTE_LANE", "invalid or missing batch_id or lane"); return -1;
  }
  int acc = (json_get(req, "accepted_prefix") != NULL)
      ? g4_req_count(req, "accepted_prefix", -1) : st->terminals[lane].accepted;
  if (bufs && bufs->active_batch && !bufs->active_batch->finished[lane]) {
    ses_error("PROMOTE_LANE", "cannot promote incomplete active lane; continue or abort batch");
    return -1;
  }
  if (g4_suffix_validate_promotion_cpu(
          sbr->batch_gen, sbr->batch.lanes, sbr->batch.step, rt->meta.hp.n_embd,
          sbr->unbounded_swa_max_lanes, sbr->promotion_poisoned, sbr->parent_anchor_valid,
          sbr->written, lane, acc, &st->terminals[lane]) != 0) {
    ses_error("PROMOTE_LANE", "invalid accepted_prefix or terminal state for promotion");
    return -1;
  }
  LlbCid verified_tx_cid;
  memset(&verified_tx_cid, 0, sizeof verified_tx_cid);
  int has_verified_tx = 0;
  if (st->transactional_mode) {
    const char* tx_id  = g4_req_str(req, "tx_id", NULL);
    const char* tx_dir = g4_req_str(req, "tx_dir", NULL);
    int64_t tx_ep = -1;
    const jv* jep = json_get(req, "tx_epoch");
    if (jep) {
      if (jep->type != J_NUM || !isfinite(jep->num) || jep->num < 2.0 ||
          jep->num > 9007199254740991.0 || (double)(int64_t)jep->num != jep->num) {
        ses_error("PROMOTE_LANE", "invalid tx_epoch");
        return -1;
      }
      tx_ep = (int64_t)jep->num;
    }
    const int32_t* lane_ids = (bufs && bufs->batch_lane_ids && acc <= bufs->batch_lane_lens[lane])
        ? (bufs->batch_lane_ids + (size_t)lane * bufs->batch_lane_stride) : NULL;
    if (acc <= 0 || !lane_ids || !tx_id || !*tx_id || !tx_dir || !*tx_dir ||
        sbr->batch.root_pos < 0 ||
        ses_verify_omega_commit_artifact(st, tx_dir, tx_id, tx_ep, (uint64_t)sbr->batch.root_pos,
                                         lane, acc, st->terminals[lane].next_token,
                                         lane_ids, &verified_tx_cid) != 0) {
      ses_error("PROMOTE_LANE", "transactional mode requires verified on-disk LlbOmegaTx commit artifact {tx_dir, tx_id}");
      return -1;
    }
    has_verified_tx = 1;
  }
  uint64_t copied = 0;
  double t0 = g4_now_ms();
  if (g4_suffix_promote_prefix(sbr, rt, lane, acc, &st->terminals[lane], &copied) != 0) {
    if (sbr->promotion_poisoned) {
      st->batch_open = 0;
      ses_error("PROMOTE_LANE", "ERROR_REQUIRES_RECOVERY: mid-promotion CUDA failure poisoned canonical SWA; call RESET");
    } else {
      ses_error("PROMOTE_LANE", "g4_suffix_promote_prefix failed");
    }
    return -1;
  }
  if (bufs) ses_free_active_batch(bufs);
  if (has_verified_tx && st->n_used_tx_cids < SES_MAX_USED_TX) {
    st->used_tx_cids[st->n_used_tx_cids++] = verified_tx_cid;
  }
  double el_us = (g4_now_ms() - t0) * 1000.0;
  llb_work_charge_copy_bytes(&st->meter, copied);
  st->next_tok = st->terminals[lane].next_token;
  st->rng_state = st->terminals[lane].rng_state;
  st->parent_logits_valid = 0;
  st->batch_open = 0;
  if (rt->pos > st->peak_pos) st->peak_pos = rt->pos;
  st->promoted_rows += (uint64_t)acc;
  if (st->last_batch_phys_rows >= (uint64_t)acc) st->rejected_rows += st->last_batch_phys_rows - (uint64_t)acc;
  FILE* out = ses_out();
  fprintf(out, "{\"ok\":true,\"cmd\":\"PROMOTE_LANE\",\"batch_id\":");
  g4_json_escape_print(out, st->batch_id);
  fprintf(out, ",\"lane\":%d,\"accepted_prefix\":%d,\"pos\":%d,\"next_token\":%d,\"copied_bytes\":%" PRIu64 ",\"tx_verified\":%s,\"elapsed_us\":%.3f}\n",
          lane, acc, rt->pos, st->next_tok, copied, has_verified_tx ? "true" : "false", el_us);
  fflush(out);
  return 0;
}

static int ses_handle_abort_batch(G4SuffixRuntime* sbr, G4Runtime* rt, SessionState* st,
                                  SessionBufs* bufs, const jv* req) {
  if (!st->batch_open) { ses_error("ABORT_BATCH", "no open batch"); return -1; }
  const char* bid = g4_req_str(req, "batch_id", NULL);
  if (bid && strcmp(bid, st->batch_id) != 0) { ses_error("ABORT_BATCH", "batch_id mismatch"); return -1; }
  double t0 = g4_now_ms();
  if (g4_suffix_abort(sbr, rt) != 0) {
    sbr->promotion_poisoned = 1;
    st->batch_open = 0;
    ses_error("ABORT_BATCH", "ERROR_REQUIRES_RECOVERY: g4_suffix_abort failed; call RESET");
    return -1;
  }
  double el_us = (g4_now_ms() - t0) * 1000.0;
  if (bufs) ses_free_active_batch(bufs);
  st->next_tok = st->saved_batch_next;
  st->rng_state = st->saved_batch_rng;
  st->parent_logits_valid = st->saved_batch_logits_valid;
  st->batch_open = 0;
  st->rejected_rows += st->last_batch_phys_rows;
  llb_work_record_rollback(&st->meter);
  FILE* out = ses_out();
  fprintf(out, "{\"ok\":true,\"cmd\":\"ABORT_BATCH\",\"batch_id\":");
  g4_json_escape_print(out, st->batch_id);
  fprintf(out, ",\"pos\":%d,\"next_token\":%d,\"copied_bytes\":0,\"elapsed_us\":%.3f}\n",
          rt->pos, st->next_tok, el_us);
  fflush(out);
  return 0;
}

static int ses_run_cpu_selftest(void) {
  int ok = 1;
  float lg[4] = { 1000.0f, 999.0f, 990.0f, -500.0f };
  uint64_t r1 = UINT64_C(20261016), r2 = UINT64_C(20261016);
  ok &= (ses_sample_logits_f32(lg, 4, 0.0, &r1) == 0);
  int32_t s1 = ses_sample_logits_f32(lg, 4, 0.7, &r1), s2 = ses_sample_logits_f32(lg, 4, 0.7, &r2);
  ok &= (s1 == s2 && s1 >= 0 && s1 < 4);
  sb buf = {0};
  const char* stp[1] = { "\nEND" }; size_t sln[1] = { 4 }; size_t send = 0;
  ok &= (g4_buf_append(&buf, "abc\nE", 5) == 0 && ses_find_stop(&buf, 0, stp, sln, 1, &send) == -1);
  ok &= (g4_buf_append(&buf, "NDextra", 7) == 0 && ses_find_stop(&buf, 5, stp, sln, 1, &send) == 0 && send == 7);
  free(buf.p);
  SessionState st;
  ses_clear_stats(&st, 0, 16);
  ok &= (ses_can_afford_decode(&st, 8) == 1);
  ok &= (llb_work_charge_tokens(&st.meter, 100, 8, 0) == LLB_CONT_OK);
  ok &= (ses_can_afford_decode(&st, 8) == 1);
  ok &= (llb_work_charge_tokens(&st.meter, 0, 8, 0) == LLB_CONT_OK);
  ok &= (ses_can_afford_decode(&st, 8) == 0);
  llb_work_record_rollback(&st.meter);
  ok &= (st.meter.gpu_decode_tokens == 16 && st.meter.rollbacks_recorded == 1);

  // 1. Strict seed validation (digits-only JSON number literals & strings: rejects 1e3, 2.0, -0, " -1", "+1", " 42", overflow)
  {
    const char* jerr = NULL;
    jv *j1 = json_parse("{\"seed\":20261016}", &jerr), *j2 = json_parse("{\"seed\":\"18446744073709551615\"}", &jerr);
    jv *j3 = json_parse("{\"seed\":1.5}", &jerr), *j4 = json_parse("{\"seed\":-1}", &jerr);
    jv *j5 = json_parse("{\"seed\":\" -1\"}", &jerr), *j6 = json_parse("{\"seed\":\"+1\"}", &jerr);
    jv *j7 = json_parse("{\"seed\":\" 42\"}", &jerr), *j8 = json_parse("{\"seed\":\"18446744073709551616\"}", &jerr);
    jv *j9 = json_parse("{\"seed\":1e3}", &jerr), *j10 = json_parse("{\"seed\":2.0}", &jerr), *j11 = json_parse("{\"seed\":-0}", &jerr);
    uint64_t sv = 0;
    ok &= (ses_parse_seed(j1, 0, &sv) == 0 && sv == UINT64_C(20261016));
    ok &= (ses_parse_seed(j2, 0, &sv) == 0 && sv == UINT64_MAX);
    ok &= (ses_parse_seed(j3, 0, &sv) != 0 && ses_parse_seed(j4, 0, &sv) != 0);
    ok &= (ses_parse_seed(j5, 0, &sv) != 0 && ses_parse_seed(j6, 0, &sv) != 0);
    ok &= (ses_parse_seed(j7, 0, &sv) != 0 && ses_parse_seed(j8, 0, &sv) != 0);
    ok &= (ses_parse_seed(j9, 0, &sv) != 0 && ses_parse_seed(j10, 0, &sv) != 0 && ses_parse_seed(j11, 0, &sv) != 0);
    json_free(j1); json_free(j2); json_free(j3); json_free(j4);
    json_free(j5); json_free(j6); json_free(j7); json_free(j8);
    json_free(j9); json_free(j10); json_free(j11);
  }

  // 2. Post-BF16 repulsive projection Shewchuk-exact zero-sum & |v| <= max_abs (incl. symmetric-tie counterexample)
  {
    float rf[128], rb[128], rf_sym[128], rb_sym[128];
    uint64_t rg = UINT64_C(0x51600128);
    for (int e = 0; e < 128; e++) {
      rf[e] = (float)(((double)(g4_agency_splitmix64(&rg) >> 11) / 9007199254740992.0) * 6.0 - 3.0) + (e < 32 ? 4.0f : 0.0f);
      rb[e] = (float)(((double)(g4_agency_splitmix64(&rg) >> 11) / 9007199254740992.0) * 4.0 - 2.0);
      rb_sym[e] = 0.0f;
      rf_sym[e] = (e < 2) ? 0.0f : ((e < 65) ? 1.0f : -1.0f);
    }
    const float caps[2] = { 2.0f, 0.1f };
    for (int kind = 0; kind < 2; kind++) {
      const float *af = kind ? rf_sym : rf, *ab = kind ? rb_sym : rb;
      for (int ci = 0; ci < 2; ci++) {
        uint16_t bf[128];
        ok &= (g4_agency_project_repulsive_layer_bf16_cpu(af, ab, 128, -4.0f, caps[ci], bf) == 0);
        double pk = 0.0;
        for (int e = 0; e < 128; e++) {
          float v = g4_suffix_bf162f(bf[e]);
          ok &= isfinite(v);
          if (fabs((double)v) > pk) pk = fabs((double)v);
        }
        ok &= (pk <= (double)caps[ci] && g4_suffix_exact_bf16_sum(bf, 128) == 0.0);
      }
    }
  }

  // 3. Repulsive SET_AGENCY_BANK binding (batch_id + capture_rlog_step + active lanes)
  {
    const char* jerr = NULL;
    jv *r_ok   = json_parse("{\"batch_id\":\"b7\",\"capture_rlog_step\":4,\"fail_lane\":2,\"base_lane\":0}", &jerr);
    jv *r_nob  = json_parse("{\"capture_rlog_step\":4,\"fail_lane\":2,\"base_lane\":0}", &jerr);
    jv *r_badb = json_parse("{\"batch_id\":\"b8\",\"capture_rlog_step\":4,\"fail_lane\":2,\"base_lane\":0}", &jerr);
    jv *r_nost = json_parse("{\"batch_id\":\"b7\",\"fail_lane\":2,\"base_lane\":0}", &jerr);
    jv *r_bads = json_parse("{\"batch_id\":\"b7\",\"capture_rlog_step\":5,\"fail_lane\":2,\"base_lane\":0}", &jerr);
    jv *r_pad  = json_parse("{\"batch_id\":\"b7\",\"capture_rlog_step\":4,\"fail_lane\":3,\"base_lane\":0}", &jerr);
    jv *r_deep = json_parse("{\"batch_id\":\"b7\",\"capture_rlog_step\":2048,\"fail_lane\":2,\"base_lane\":0}", &jerr);
    jv *r_oob  = json_parse("{\"batch_id\":\"b7\",\"capture_rlog_step\":4096,\"fail_lane\":2,\"base_lane\":0}", &jerr);
    ok &= (ses_validate_repulsive_req_cpu(r_ok,   1, 8,    4,    8, 0x05u, "b7", NULL, NULL, NULL, NULL, NULL) == 0);
    ok &= (ses_validate_repulsive_req_cpu(r_nob,  1, 8,    4,    8, 0x05u, "b7", NULL, NULL, NULL, NULL, NULL) != 0);
    ok &= (ses_validate_repulsive_req_cpu(r_badb, 1, 8,    4,    8, 0x05u, "b7", NULL, NULL, NULL, NULL, NULL) != 0);
    ok &= (ses_validate_repulsive_req_cpu(r_nost, 1, 8,    4,    8, 0x05u, "b7", NULL, NULL, NULL, NULL, NULL) != 0);
    ok &= (ses_validate_repulsive_req_cpu(r_bads, 1, 8,    4,    8, 0x05u, "b7", NULL, NULL, NULL, NULL, NULL) != 0);
    ok &= (ses_validate_repulsive_req_cpu(r_pad,  1, 8,    4,    8, 0x05u, "b7", NULL, NULL, NULL, NULL, NULL) != 0);
    ok &= (ses_validate_repulsive_req_cpu(r_deep, 1, 4, 2048, 4096, 0x05u, "b7", NULL, NULL, NULL, NULL, NULL) == 0);
    ok &= (ses_validate_repulsive_req_cpu(r_oob,  1, 4, 4096, 4096, 0x05u, "b7", NULL, NULL, NULL, NULL, NULL) != 0);
    json_free(r_ok); json_free(r_nob); json_free(r_badb);
    json_free(r_nost); json_free(r_bads); json_free(r_pad);
    json_free(r_deep); json_free(r_oob);
  }

  // 3b. Engine V2.1 unbounded SWA promotion guards, s_bad = max(a, W), & copied_bytes accounting
  {
    float hx[8] = {0}, hxn[8] = {0};
    int32_t written[G4_SUFFIX_MAX_LANES] = { 0, 300, 1200, 4096, 0, 0, 0, 0 };
    G4LaneTerminal t0 = { .batch_gen = 7u, .lane = 0, .accepted = 0,    .hidden_dim = 8, .h_x = hx, .h_x_norm = hxn };
    G4LaneTerminal t1 = { .batch_gen = 7u, .lane = 1, .accepted = 300,  .hidden_dim = 8, .h_x = hx, .h_x_norm = hxn };
    G4LaneTerminal t2 = { .batch_gen = 7u, .lane = 2, .accepted = 1200, .hidden_dim = 8, .h_x = hx, .h_x_norm = hxn };
    G4LaneTerminal t2_trunc = t2; t2_trunc.accepted = 900;
    ok &= (g4_suffix_first_destructive_step_cpu(500, 1024) == 1024);
    ok &= (g4_suffix_first_destructive_step_cpu(1024, 1024) == 1024);
    ok &= (g4_suffix_first_destructive_step_cpu(1200, 1024) == 1200);
    ok &= (g4_suffix_validate_promotion_cpu(7u, 4, 4096, 8, 4, 0, 1, written, 0,    0, &t0) == 0);
    ok &= (g4_suffix_validate_promotion_cpu(7u, 4, 4096, 8, 4, 0, 0, written, 0,    0, &t0) != 0); // missing parent anchor
    ok &= (g4_suffix_validate_promotion_cpu(7u, 4, 4096, 8, 4, 0, 1, written, 1,  300, &t1) == 0);
    ok &= (g4_suffix_validate_promotion_cpu(7u, 4, 4096, 8, 4, 0, 1, written, 2, 1200, &t2) == 0);
    ok &= (g4_suffix_validate_promotion_cpu(7u, 4, 4096, 8, 4, 0, 1, written, 2,  900, &t2_trunc) != 0); // retrospective truncation rejected!
    ok &= (g4_suffix_validate_promotion_cpu(7u, 4, 4096, 8, 4, 1, 1, written, 2, 1200, &t2) != 0); // promotion_poisoned rejected!
    ok &= (g4_suffix_expected_copied_bytes_cpu(0, 1024, 25, 4096, 10240u, 0,    5) == UINT64_C(0));
    ok &= (g4_suffix_expected_copied_bytes_cpu(1, 1024, 25, 4096, 10240u, 0,    5) == UINT64_C(1024000));
    ok &= (g4_suffix_expected_copied_bytes_cpu(1, 1024, 25, 4096, 10240u, 3,    5) == UINT64_C(1075200));
    ok &= (g4_suffix_expected_copied_bytes_cpu(1, 1024, 25, 4096, 20480u, 3,    5) == UINT64_C(1126400));
    ok &= (g4_suffix_expected_copied_bytes_cpu(1, 1024, 25, 4096, 10240u, 0, 4096) == UINT64_C(209715200));
    ok &= (g4_suffix_expected_copied_bytes_cpu(1, 1024, 25, 4096, 10240u, 3, 4096) == UINT64_C(251658240));
  }

  // 4. Transactional PROMOTE_LANE on-disk LlbOmegaTx commit artifact verifier (1360 B + tape_cid + anti-replay)
  {
    char tdir[128], mdir[160], cdir[192], gpath[256], cpath[256], bpath[256];
    snprintf(tdir, sizeof tdir, "/tmp/ses_cpu_tx_%ld", (long)getpid());
    snprintf(mdir, sizeof mdir, "%s/meta", tdir);
    snprintf(cdir, sizeof cdir, "%s/meta/commits", tdir);
    snprintf(gpath, sizeof gpath, "%s/00000000000000000001.commit", cdir);
    snprintf(cpath, sizeof cpath, "%s/00000000000000000002.commit", cdir);
    snprintf(bpath, sizeof bpath, "%s/00000000000000000003.commit", cdir);
    (void)mkdir(tdir, 0700); (void)mkdir(mdir, 0700); (void)mkdir(cdir, 0700);
    const int32_t tids[5] = { 101, 202, 303, 404, 505 };
    const int32_t bad_tids[5] = { 101, 202, 303, 404, 506 };
    LlbCid gcid, c2cid, badpred_cid, ver_cid;
    memset(&gcid, 0, sizeof gcid);
    ok &= (ses_write_commit_artifact_file(gpath, 0ULL, 1ULL, NULL, 10ULL, 0u, 0u, 0, NULL, &gcid) == 0);
    ok &= (ses_write_commit_artifact_file(cpath, 1ULL, 2ULL, &gcid, 10ULL, 3u, 5u, 4242, tids, &c2cid) == 0);
    LlbCid fake_pred = gcid; fake_pred.bytes[0] ^= 0xffu;
    ok &= (ses_write_commit_artifact_file(bpath, 2ULL, 3ULL, &fake_pred, 15ULL, 3u, 5u, 4242, tids, &badpred_cid) == 0);
    char ghex[65], c2hex[65], bhex[65];
    llb_cid_to_hex(&gcid, ghex);
    llb_cid_to_hex(&c2cid, c2hex);
    llb_cid_to_hex(&badpred_cid, bhex);
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, "x",    -1, 10ULL, 3, 5, 4242, tids, &ver_cid) != 0); // short tx_id
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, ghex,   -1, 10ULL, 0, 0,    0, tids, &ver_cid) != 0); // genesis replay
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   3, 10ULL, 3, 5, 4242, tids, &ver_cid) != 0); // wrong tx_epoch
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2, 11ULL, 3, 5, 4242, tids, &ver_cid) != 0); // wrong root_pos!
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2,  0ULL, 3, 5, 4242, tids, &ver_cid) != 0); // zero root_pos mismatch!
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2, 10ULL, 2, 5, 4242, tids, &ver_cid) != 0); // wrong lane
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2, 10ULL, 3, 4, 4242, tids, &ver_cid) != 0); // wrong prefix
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2, 10ULL, 3, 5, 9999, tids, &ver_cid) != 0); // wrong next_token
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2, 10ULL, 3, 5, 4242, bad_tids, &ver_cid) != 0); // wrong tape_cid!
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, bhex,    3, 15ULL, 3, 5, 4242, tids, &ver_cid) != 0); // broken pred chain
    ok &= (ses_verify_omega_commit_artifact(&st, "/tmp/nonexistent_tx_dir", c2hex, 2, 10ULL, 3, 5, 4242, tids, &ver_cid) != 0);
    // Disjoint predecessor next_pos (0 != 10) must fail even with valid prev_commit_cid!
    {
      LlbCid g0cid, c2badpos_cid;
      char c2badpos_hex[65];
      ok &= (ses_write_commit_artifact_file(gpath, 0ULL, 1ULL, NULL, 0ULL, 0u, 0u, 0, NULL, &g0cid) == 0);
      ok &= (ses_write_commit_artifact_file(bpath, 1ULL, 2ULL, &g0cid, 10ULL, 3u, 5u, 4242, tids, &c2badpos_cid) == 0);
      (void)rename(bpath, cpath);
      llb_cid_to_hex(&c2badpos_cid, c2badpos_hex);
      ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2badpos_hex, 2, 10ULL, 3, 5, 4242, tids, &ver_cid) != 0);
      // Restore valid genesis@10 -> c2@10
      ok &= (ses_write_commit_artifact_file(gpath, 0ULL, 1ULL, NULL, 10ULL, 0u, 0u, 0, NULL, &gcid) == 0);
      ok &= (ses_write_commit_artifact_file(cpath, 1ULL, 2ULL, &gcid, 10ULL, 3u, 5u, 4242, tids, &c2cid) == 0);
      llb_cid_to_hex(&c2cid, c2hex);
    }
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2, 10ULL, 3, 5, 4242, tids, &ver_cid) == 0 && llb_cid_eq(&ver_cid, &c2cid));
    st.used_tx_cids[st.n_used_tx_cids++] = ver_cid;
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2, 10ULL, 3, 5, 4242, tids, &ver_cid) != 0); // anti-replay!
    // 1-bit tamper on commit file must fail even if unused:
    st.n_used_tx_cids = 0;
    FILE* tf = fopen(cpath, "r+b");
    if (tf) {
      if (fseek(tf, 40, SEEK_SET) == 0) {
        int ch = fgetc(tf);
        if (ch >= 0 && fseek(tf, 40, SEEK_SET) == 0) fputc(ch ^ 1, tf);
      }
      fclose(tf);
    }
    ok &= (ses_verify_omega_commit_artifact(&st, tdir, c2hex,   2, 10ULL, 3, 5, 4242, tids, &ver_cid) != 0);
    // Non-1360 B commit file (even with valid self-hash!) must fail:
    {
      uint8_t big[SES_OMEGA_COMMIT_STD_SZ + 16u];
      memset(big, 0, sizeof big);
      ses_put_u64_le(big, SES_OMEGA_COMMIT_MAGIC); ses_put_u32_le(big + 8u, SES_OMEGA_COMMIT_VERSION);
      memcpy(big + 16u, gcid.bytes, 32u); ses_put_u32_le(big + 156u, 3u);
      ses_put_u64_le(big + 160u, 1ULL); ses_put_u64_le(big + 168u, 2ULL);
      ses_put_u32_le(big + 268u, 5u); ses_put_u64_le(big + 272u, 10ULL); ses_put_u64_le(big + 280u, 15ULL);
      ses_put_u32_le(big + 288u, 4242u);
      LlbCid tc, bc; ses_compute_accepted_tape_cid(10ULL, 5u, tids, &tc); memcpy(big + 304u, tc.bytes, 32u);
      LlbSha256Ctx cx; llb_sha256_init(&cx); llb_sha256_update(&cx, "omega.commit.v2", 15u);
      llb_sha256_update(&cx, big, sizeof(big) - 32u); llb_sha256_final(&cx, bc.bytes);
      memcpy(big + sizeof(big) - 32u, bc.bytes, 32u);
      FILE* bf = fopen(cpath, "wb"); if (bf) { (void)fwrite(big, 1u, sizeof big, bf); fclose(bf); }
      char bchex[65]; llb_cid_to_hex(&bc, bchex);
      ok &= (ses_verify_omega_commit_artifact(&st, tdir, bchex, 2, 10ULL, 3, 5, 4242, tids, &ver_cid) != 0);
    }
    (void)unlink(gpath); (void)unlink(cpath); (void)unlink(bpath);
    (void)rmdir(cdir); (void)rmdir(mdir); (void)rmdir(tdir);
  }

  // 5. V2.2 pathological loop detector unit controls (Astra Pass 2 §2.2: 6 marker lines / 4x32 token cycle)
  {
    const char* ok_patch = "FILE a.c\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\nEND\n";
    ok &= (ses_detect_lane_loop_cpu(ok_patch, strlen(ok_patch), NULL, 0) == 0);
    const char* five_m = "foo\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n";
    ok &= (ses_detect_lane_loop_cpu(five_m, strlen(five_m), NULL, 0) == 0);
    const char* six_m = "foo\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n";
    ok &= (ses_detect_lane_loop_cpu(six_m, strlen(six_m), NULL, 0) == 1);
    const char* blank_split = "=======\n=======\n=======\n\n=======\n=======\n=======\n";
    ok &= (ses_detect_lane_loop_cpu(blank_split, strlen(blank_split), NULL, 0) == 0);
    const char* ws_split = ">>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n   \t\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n>>>>>>> REPLACE\n";
    ok &= (ses_detect_lane_loop_cpu(ws_split, strlen(ws_split), NULL, 0) == 0);
    int32_t rep[128], nonrep[128];
    for (int i = 0; i < 128; i++) { rep[i] = 1000 + (i % 32); nonrep[i] = 1000 + i; }
    ok &= (ses_detect_lane_loop_cpu(NULL, 0, rep, 96) == 0);
    ok &= (ses_detect_lane_loop_cpu(NULL, 0, nonrep, 128) == 0);
    ok &= (ses_detect_lane_loop_cpu(NULL, 0, rep, 128) == 2);
  }

  printf("gemma4_minsky_session --cpu-self-test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

static void ses_handle_stats(const G4Runtime* rt, const G4SuffixRuntime* sbr,
                             const SessionState* st, const SessionBufs* bufs) {
  size_t vf = 0, vt = 0;
  cuMemGetInfo(&vf, &vt);
  double mean_push = st->n_pushes ? (st->total_push_us / (double)st->n_pushes) : 0.0;
  double mean_pop  = st->n_pops   ? (st->total_pop_us  / (double)st->n_pops)   : 0.0;
  uint64_t akv = sbr ? sbr->added_kv_bytes : UINT64_C(0);
  uint64_t svb = sbr ? sbr->scratch_vram_bytes : UINT64_C(0);
  uint64_t hab = (sbr ? sbr->host_anchor_bytes : UINT64_C(0)) + (bufs ? bufs->host_anchor_bytes : UINT64_C(0));
  int unb_bmax = sbr ? sbr->unbounded_swa_max_lanes : 0;
  uint64_t g_cap = sbr ? sbr->graph_capture_count : UINT64_C(0);
  uint64_t g_rst = sbr ? sbr->graph_reset_count   : UINT64_C(0);
  uint64_t g_lch = sbr ? sbr->graph_launch_count  : UINT64_C(0);
  FILE* out = ses_out();
  fprintf(out, "{\"ok\":true,\"cmd\":\"STATS\",\"pos\":%d,\"peak_pos\":%d,\"peak_kv_pos\":%d,\"ctx_cap\":%d,"
          "\"swa_kv_cap\":%d,\"unbounded_swa_max_lanes\":%d,\"depth\":%d,\"active_slots\":[",
          rt->pos, st->peak_pos, st->peak_pos, rt->ctx_cap, rt->swa_kv_cap, unb_bmax, rt->minsky_depth);
  for (int i = 0; i < rt->minsky_depth; i++) {
    fprintf(out, "%s%d", i ? "," : "", st->slot_ids[i]);
  }
  fprintf(out, "],\"next_token\":%d,\"total_prefill_tokens\":%" PRIu64 ","
          "\"total_generated_tokens\":%" PRIu64 ",\"n_pushes\":%" PRIu64 ","
          "\"n_pops\":%" PRIu64 ",\"n_commits\":%" PRIu64 ","
          "\"last_push_us\":%.3f,\"last_pop_us\":%.3f,"
          "\"mean_push_us\":%.3f,\"mean_pop_us\":%.3f,"
          "\"total_saved_bytes\":%" PRIu64 ",\"total_restored_bytes\":%" PRIu64 ","
          "\"vram_free_mib\":%.2f,\"vram_total_mib\":%.2f,"
          "\"exact_mode\":%s,\"fold_global_kv\":%s,\"fold_enabled\":%s,\"transactional_mode\":%s,\"graph_ready\":%s,"
          "\"batch_open\":%s,\"physical_decode_rows\":%" PRIu64 ",\"useful_tokens\":%" PRIu64 ","
          "\"padding_rows\":%" PRIu64 ",\"eos_stop_rows\":%" PRIu64 ",\"promoted_rows\":%" PRIu64 ","
          "\"rejected_rows\":%" PRIu64 ",\"meter_prefill\":%" PRIu64 ",\"meter_decode\":%" PRIu64 ","
          "\"meter_copied_bytes\":%" PRIu64 ",\"meter_rollbacks\":%" PRIu64 ","
          "\"added_kv_bytes\":%" PRIu64 ",\"scratch_vram_bytes\":%" PRIu64 ",\"host_anchor_bytes\":%" PRIu64 ","
          "\"graph_captures\":%" PRIu64 ",\"graph_resets\":%" PRIu64 ",\"graph_launches\":%" PRIu64 "}\n",
          st->next_tok, st->total_prefill_tokens, st->total_generated_tokens,
          st->n_pushes, st->n_pops, st->n_commits,
          st->last_push_us, st->last_pop_us, mean_push, mean_pop,
          st->total_saved_bytes, st->total_restored_bytes,
          (double)vf / 1048576.0, (double)vt / 1048576.0,
          rt->exact_mode ? "true" : "false",
          rt->fold_global_kv ? "true" : "false",
          rt->fold_global_kv ? "true" : "false",
          st->transactional_mode ? "true" : "false",
          rt->dec_graph_ready[rt->exact_mode ? 1 : 0] ? "true" : "false",
          st->batch_open ? "true" : "false",
          st->physical_decode_rows, st->useful_tokens, st->padding_rows, st->eos_stop_rows,
          st->promoted_rows, st->rejected_rows, st->meter.gpu_prefill_tokens, st->meter.gpu_decode_tokens,
          st->meter.bytes_copied, st->meter.rollbacks_recorded, akv, svb, hab, g_cap, g_rst, g_lch);
  fflush(out);
}

static int ses_dispatch_line(G4Runtime* rt, G4SuffixRuntime* sbr, SessionState* st,
                             SessionBufs* bufs, int32_t* ids, const char* line, int* out_quit) {
  if (out_quit) *out_quit = 0;
  const char* p = line;
  while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
  if (!*p) return 0;

  const char* jerr = NULL;
  jv* req = json_parse(line, &jerr);
  if (!req || req->type != J_OBJ) {
    json_free(req);
    char ebuf[160];
    if (jerr && *jerr) snprintf(ebuf, sizeof ebuf, "invalid json object: %s", jerr);
    else snprintf(ebuf, sizeof ebuf, "invalid json object");
    ses_error(NULL, ebuf);
    return -1;
  }
  const char* cmd = g4_req_str(req, "cmd", NULL);
  if (!cmd) cmd = g4_req_str(req, "mode", NULL);
  if (!cmd || !*cmd) {
    json_free(req);
    ses_error(NULL, "missing cmd field");
    return -1;
  }

  if (sbr && sbr->promotion_poisoned &&
      strcasecmp(cmd, "RESET") != 0 && strcasecmp(cmd, "QUIT") != 0) {
    ses_error(cmd, "ERROR_REQUIRES_RECOVERY: mid-promotion failure poisoned canonical SWA; call RESET");
    json_free(req);
    return -1;
  }

  int rc = 0;
  if (!strcasecmp(cmd, "RESET")) {
    rc = ses_handle_reset(rt, sbr, st, bufs, req);
  } else if (!strcasecmp(cmd, "COUNT_TOKENS")) {
    rc = ses_handle_count_tokens(rt, req, ids, SES_MAX_IDS);
  } else if (!strcasecmp(cmd, "PREFILL")) {
    rc = ses_handle_prefill(rt, st, bufs, req, ids, SES_MAX_IDS);
  } else if (!strcasecmp(cmd, "GENERATE")) {
    rc = ses_handle_generate(rt, st, bufs, req);
  } else if (!strcasecmp(cmd, "SET_AGENCY_BANK")) {
    rc = ses_handle_set_agency_bank(sbr, rt, st, bufs, req);
  } else if (!strcasecmp(cmd, "GENERATE_BATCH")) {
    rc = ses_handle_generate_batch(sbr, rt, st, bufs, req);
  } else if (!strcasecmp(cmd, "CONTINUE_BATCH")) {
    rc = ses_handle_continue_batch(sbr, rt, st, bufs, req);
  } else if (!strcasecmp(cmd, "PROMOTE_LANE")) {
    rc = ses_handle_promote_lane(sbr, rt, st, bufs, req);
  } else if (!strcasecmp(cmd, "ABORT_BATCH")) {
    rc = ses_handle_abort_batch(sbr, rt, st, bufs, req);
  } else if (!strcasecmp(cmd, "PUSH")) {
    rc = ses_handle_push(rt, st, bufs, req);
  } else if (!strcasecmp(cmd, "POP")) {
    rc = ses_handle_pop(rt, st, bufs, req);
  } else if (!strcasecmp(cmd, "COMMIT")) {
    rc = ses_handle_commit(rt, st, req);
  } else if (!strcasecmp(cmd, "STATS")) {
    ses_handle_stats(rt, sbr, st, bufs);
  } else if (!strcasecmp(cmd, "QUIT")) {
    if (st->batch_open) { (void)g4_suffix_abort(sbr, rt); st->batch_open = 0; }
    fputs("{\"ok\":true,\"cmd\":\"QUIT\"}\n", ses_out());
    fflush(ses_out());
    if (out_quit) *out_quit = 1;
  } else {
    ses_error(cmd, "unknown command");
    rc = -1;
  }
  json_free(req);
  return rc;
}

static int ses_run_smoke(G4Runtime* rt) {
  int rc = 1;
  int V = rt->meta.hp.n_vocab;
  float* log_base = (float*)malloc((size_t)V * sizeof(float));
  float* log_replay = (float*)malloc((size_t)V * sizeof(float));
  int32_t* ids = (int32_t*)malloc(4096 * sizeof(int32_t));
  if (!log_base || !log_replay || !ids) goto cleanup;

  const char* prompt = "<bos><|turn>user\nWrite a Python function fib(n) returning the nth Fibonacci number.<turn|>\n<|turn>model\n";
  int pn = g4_tok_encode_ex(&rt->meta.tok, prompt, 0, 1, ids, 4096);
  if (pn <= 0 || pn >= 1024) goto cleanup;

  int32_t base_next = -1, base_gen[16], replay_gen[16];
  if (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, ids, pn, &base_next, log_base) != 0) goto cleanup;
  int32_t cur = base_next;
  for (int i = 0; i < 16; i++) {
    base_gen[i] = cur;
    if (g4_forward_chunk(rt, &cur, 1, &cur, NULL) != 0) goto cleanup;
  }

  // Re-run prefix -> PUSH -> branch junk exceeding SWA ring eviction boundary (>2048 if ctx allows) -> POP -> verify 0.0 drift!
  int32_t next2 = -1;
  if (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, ids, pn, &next2, NULL) != 0 || next2 != base_next) goto cleanup;
  int fid = 0;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  double tp0 = g4_now_ms();
  if (g4_minsky_push(rt, 0, &fid) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  double push_us = (g4_now_ms() - tp0) * 1000.0;

  int junk_n = (rt->ctx_cap >= 4096) ? 2100 : (rt->ctx_cap - pn - 32);
  if (junk_n > 2100) junk_n = 2100;
  for (int i = 0; i < junk_n; i++) ids[i] = 1000 + (i % 400);
  if (g4_prefill_ids(rt, ids, junk_n, NULL, NULL) != 0) goto cleanup;
  int peak = rt->pos;

  uint64_t rb = 0;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  double to0 = g4_now_ms();
  if (g4_minsky_pop(rt, &rb) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  double pop_us = (g4_now_ms() - to0) * 1000.0;
  if (rt->pos != pn || rt->minsky_depth != 0) goto cleanup;

  // Verify 0.0-drift full logits at pos=pn -> pn+1, then 0B resident POP back to pn and 16/16 graph decode!
  if (g4_minsky_push(rt, 0, &fid) != 0) goto cleanup;
  cur = base_next;
  if (g4_forward_chunk(rt, &cur, 1, NULL, log_replay) != 0) goto cleanup;
  uint64_t rb_zero = 0;
  if (g4_minsky_pop(rt, &rb_zero) != 0 || rt->pos != pn) goto cleanup;

  int match = 0;
  cur = base_next;
  for (int i = 0; i < 16; i++) {
    replay_gen[i] = cur;
    if (g4_forward_chunk(rt, &cur, 1, &cur, NULL) != 0) goto cleanup;
    if (replay_gen[i] == base_gen[i]) match++;
  }

  // Fresh baseline logits at pos=pn -> pn+1 for exact 0.0-drift comparison:
  double max_abs = 0.0;
  float* log_fresh = (float*)malloc((size_t)V * sizeof(float));
  if (!log_fresh) goto cleanup;
  pn = g4_tok_encode_ex(&rt->meta.tok, prompt, 0, 1, ids, 4096);
  if (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, ids, pn, &next2, NULL) != 0 ||
      g4_forward_chunk(rt, &next2, 1, NULL, log_fresh) != 0) {
    free(log_fresh);
    goto cleanup;
  }
  for (int j = 0; j < V; j++) {
    double d = fabs((double)log_replay[j] - (double)log_fresh[j]);
    if (!isfinite(d)) { max_abs = INFINITY; break; }
    if (d > max_abs) max_abs = d;
  }
  free(log_fresh);

  size_t vf = 0, vt = 0;
  cuMemGetInfo(&vf, &vt);
  int ok = (match == 16 && max_abs == 0.0);
  printf("{\"ok\":%s,\"smoke\":true,\"ctx_cap\":%d,\"prefix_pos\":%d,\"peak_pos\":%d,"
         "\"push_us\":%.3f,\"pop_us\":%.3f,\"restored_bytes\":%" PRIu64 ","
         "\"greedy16_match\":%d,\"logit_max_abs_drift\":%.17g,"
         "\"vram_free_mib\":%.2f,\"vram_total_mib\":%.2f}\n",
         ok ? "true" : "false", rt->ctx_cap, pn, peak, push_us, pop_us, rb,
         match, max_abs, (double)vf / 1048576.0, (double)vt / 1048576.0);
  fflush(stdout);
  rc = ok ? 0 : 1;

cleanup:
  free(log_base);
  free(log_replay);
  free(ids);
  return rc;
}

static jv* ses_smoke_rpc(G4Runtime* rt, G4SuffixRuntime* sbr, SessionState* st,
                         SessionBufs* bufs, int32_t* ids, const char* req_line) {
  char* obuf = NULL;
  size_t olen = 0;
  FILE* ms = open_memstream(&obuf, &olen);
  if (!ms) return NULL;
  g_ses_out = ms;
  int quit_flag = 0;
  (void)ses_dispatch_line(rt, sbr, st, bufs, ids, req_line, &quit_flag);
  g_ses_out = NULL;
  fclose(ms);
  const char* jerr = NULL;
  jv* resp = obuf ? json_parse(obuf, &jerr) : NULL;
  free(obuf);
  return resp;
}

static int ses_resp_ok(const jv* r) {
  if (!r || r->type != J_OBJ) return 0;
  const jv* jo = json_get(r, "ok");
  return (jo && jo->type == J_BOOL && jo->b) ? 1 : 0;
}

static int64_t ses_resp_i64(const jv* r, const char* key, int64_t defv) {
  const jv* v = r ? json_get(r, key) : NULL;
  return (v && v->type == J_NUM && isfinite(v->num)) ? (int64_t)v->num : defv;
}

static char* ses_build_prefill_ids_req(const int32_t* toks, int n) {
  char* buf = NULL;
  size_t len = 0;
  FILE* ms = open_memstream(&buf, &len);
  if (!ms) return NULL;
  fputs("{\"cmd\":\"PREFILL\",\"reset\":false,\"ids\":[", ms);
  for (int i = 0; i < n; i++) fprintf(ms, "%s%d", i ? "," : "", toks[i]);
  fputs("]}", ms);
  fclose(ms);
  return buf;
}

static char* ses_build_batch_stop_req(const char* bid, const char* stop_str, size_t stop_len) {
  char* buf = NULL;
  size_t len = 0;
  FILE* ms = open_memstream(&buf, &len);
  if (!ms) return NULL;
  fprintf(ms, "{\"cmd\":\"GENERATE_BATCH\",\"batch_id\":\"%s\",\"B\":8,\"D\":8,"
              "\"temperature\":[1.4,1.7,2.0,2.3,2.6,2.9,3.2,3.5],"
              "\"seed\":20261016,\"return_ids\":true,\"stop_seqs\":[", bid);
  g4_json_escape_print_n(ms, stop_str, stop_len);
  fputs("]}", ms);
  fclose(ms);
  return buf;
}

// Build a non-periodic prefix of exact length `target_pos` ending with an open-ended
// post-<channel|> prompt so induction heads never lock all 8 lanes onto a periodic loop.
static int ses_build_nonperiodic_smoke_prefix(const G4Tokenizer* tok, int target_pos, int32_t* out_ids) {
  static const char* k_words[16] = {
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa"
  };
  const char* head_txt = "<bos><|turn>user\nReference notes:\n";
  const char* tail_txt = "\nOutput 16 distinct random English nouns separated by commas:<turn|>\n"
                         "<|turn>model\n<|channel>thought\n<channel|>";
  int32_t head_ids[64], tail_ids[128];
  int32_t* fill_ids = (int32_t*)malloc(8192u * sizeof(int32_t));
  if (!fill_ids) return -1;
  int hn = g4_tok_encode_ex(tok, head_txt, 0, 1, head_ids, 64);
  int tn = g4_tok_encode_ex(tok, tail_txt, 0, 1, tail_ids, 128);
  if (hn <= 0 || tn <= 0 || hn + tn >= target_pos) { free(fill_ids); return -1; }
  int need_fill = target_pos - hn - tn;
  sb fsb = {0};
  for (int idx = 0; idx < 450; idx++) {
    char row[96];
    int rn = snprintf(row, sizeof row, "Item %d (%s-%d);\n",
                      1001 + idx, k_words[(idx * 7 + 3) & 15], 137 + idx * 19);
    if (rn <= 0 || g4_buf_append(&fsb, row, (size_t)rn) != 0) { free(fsb.p); free(fill_ids); return -1; }
  }
  int fn = g4_tok_encode_ex(tok, fsb.p ? fsb.p : "", 0, 0, fill_ids, 8192);
  free(fsb.p);
  if (fn < need_fill) { free(fill_ids); return -1; }
  memcpy(out_ids, head_ids, (size_t)hn * sizeof(int32_t));
  memcpy(out_ids + hn, fill_ids, (size_t)need_fill * sizeof(int32_t));
  memcpy(out_ids + hn + need_fill, tail_ids, (size_t)tn * sizeof(int32_t));
  free(fill_ids);
  return 0;
}

static int ses_run_smoke_batch(G4Runtime* rt, G4SuffixRuntime* sbr, SessionBufs* bufs,
                               int32_t* ids_scratch, int short_memcheck) {
  int V = rt->meta.hp.n_vocab, H = rt->meta.hp.n_embd, ok = 1;
  int target_pos = short_memcheck ? 63 : 2047;
  int after_pos  = target_pos + 5;
  char err[256] = {0};
  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0) return 1;
  int32_t* ids = (int32_t*)malloc(2100u * sizeof(int32_t));
  if (!ids) return 1;
  if (ses_build_nonperiodic_smoke_prefix(&rt->meta.tok, target_pos, ids) != 0) {
    fprintf(stderr, "[smoke-batch] failed to build nonperiodic prefix len=%d\n", target_pos);
    free(ids);
    return 1;
  }
  size_t hb = (size_t)H * sizeof(float);
  float *ref_x = (float*)malloc(hb), *ref_xn = (float*)malloc(hb);
  float *chk_x = (float*)malloc(hb), *chk_xn = (float*)malloc(hb);
  float *ref_log = (float*)malloc((size_t)V * sizeof(float));
  char* prefill_req = ses_build_prefill_ids_req(ids, target_pos);
  if (!ref_x || !ref_xn || !chk_x || !chk_xn || !ref_log || !prefill_req) {
    free(ids); free(ref_x); free(ref_xn); free(chk_x); free(chk_xn); free(ref_log); free(prefill_req);
    return 1;
  }

  SessionState st;
  ses_clear_stats(&st, 0ull, 0ull);
  st.transactional_mode = 1;

  // 1. Real RESET + PREFILL(target_pos tokens) via live JSONL handlers
  jv* r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"RESET\",\"max_decode_tokens\":4096}");
  if (!ses_resp_ok(r)) ok = 0;
  json_free(r);
  st.rng_state = UINT64_C(777);
  r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, prefill_req);
  int32_t root_next = (int32_t)ses_resp_i64(r, "next_token", -1);
  if (!ses_resp_ok(r) || ses_resp_i64(r, "pos", -1) != target_pos || root_next < 0) ok = 0;
  json_free(r);
  if (ok && (cuMemcpyDtoH(ref_x, rt->d_x, hb) != CUDA_SUCCESS ||
             cuMemcpyDtoH(ref_xn, rt->d_x_norm, hb) != CUDA_SUCCESS)) ok = 0;
  if (ok) memcpy(ref_log, bufs->parent_logits, (size_t)V * sizeof(float));

  // 2. Real GENERATE_BATCH + all 8 nested-command rejections + ABORT_BATCH + STATS meter reconciliation
  int nested_rejects = 0;
  int32_t probe_ids[8][8]; memset(probe_ids, 0, sizeof probe_ids);
  int probe_lens[8] = {0};
  r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch,
      "{\"cmd\":\"GENERATE_BATCH\",\"batch_id\":\"b_abort\",\"B\":8,\"D\":8,"
      "\"temperature\":[1.4,1.7,2.0,2.3,2.6,2.9,3.2,3.5],"
      "\"seed\":20261016,\"capture_rlog_step\":4,\"return_ids\":true}");
  if (!ses_resp_ok(r) || ses_resp_i64(r, "steps_executed", -1) != 8 ||
      ses_resp_i64(r, "physical_decode_rows", -1) != 64) ok = 0;
  const jv* jlanes = r ? json_get(r, "lanes") : NULL;
  if (ok && jlanes && jlanes->type == J_ARR && jlanes->n == 8) {
    for (int l = 0; l < 8; l++) {
      const jv* ji = json_get(jlanes->items[l], "ids");
      if (!ji || ji->type != J_ARR || ji->n < 5) { ok = 0; break; }
      probe_lens[l] = (int)(ji->n < 8 ? ji->n : 8);
      for (int k = 0; k < probe_lens[l]; k++) probe_ids[l][k] = (int32_t)ji->items[k]->num;
    }
  } else ok = 0;
  json_free(r);

  static const char* k_nested_cmds[8] = {
    "{\"cmd\":\"PREFILL\",\"text\":\"x\"}",
    "{\"cmd\":\"GENERATE\",\"max_tokens\":1,\"think\":false}",
    "{\"cmd\":\"PUSH\",\"slot\":0}",
    "{\"cmd\":\"POP\",\"slot\":0}",
    "{\"cmd\":\"COMMIT\",\"slot\":0}",
    "{\"cmd\":\"RESET\"}",
    "{\"cmd\":\"SET_AGENCY_BANK\",\"mode\":\"clear\"}",
    "{\"cmd\":\"GENERATE_BATCH\",\"batch_id\":\"b_nest\",\"B\":8,\"D\":2}"
  };
  for (int i = 0; i < 8 && ok; i++) {
    jv* nr = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, k_nested_cmds[i]);
    if (nr && !ses_resp_ok(nr)) nested_rejects++; else ok = 0;
    json_free(nr);
  }
  r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"ABORT_BATCH\",\"batch_id\":\"wrong\"}");
  if (!r || ses_resp_ok(r)) ok = 0;
  json_free(r);

  r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"ABORT_BATCH\",\"batch_id\":\"b_abort\"}");
  if (!ses_resp_ok(r) || ses_resp_i64(r, "pos", -1) != target_pos ||
      ses_resp_i64(r, "next_token", -1) != root_next || ses_resp_i64(r, "copied_bytes", -1) != 0) ok = 0;
  json_free(r);

  int both_anchors_exact = 1;
  if (ok && (cuMemcpyDtoH(chk_x, rt->d_x, hb) != CUDA_SUCCESS ||
             cuMemcpyDtoH(chk_xn, rt->d_x_norm, hb) != CUDA_SUCCESS ||
             memcmp(chk_x, ref_x, hb) != 0 || memcmp(chk_xn, ref_xn, hb) != 0 ||
             st.rng_state != UINT64_C(777))) {
    both_anchors_exact = 0; ok = 0;
  }
  st.parent_logits_valid = 0;
  if (ok && ses_refresh_parent_logits(rt, &st, bufs) != 0) ok = 0;
  double abort_logit_diff = 0.0;
  for (int v = 0; v < V && ok; v++) {
    double d = fabs((double)bufs->parent_logits[v] - (double)ref_log[v]);
    if (d > abort_logit_diff) abort_logit_diff = d;
  }
  if (abort_logit_diff > 1e-4) ok = 0;

  r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"STATS\"}");
  int64_t m_dec_abort = ses_resp_i64(r, "meter_decode", -1);
  int64_t m_rb_abort  = ses_resp_i64(r, "meter_rollbacks", -1);
  if (!ses_resp_ok(r) || m_dec_abort != 64 || ses_resp_i64(r, "physical_decode_rows", -1) != 64 ||
      ses_resp_i64(r, "rejected_rows", -1) != 64 || m_rb_abort != 1) ok = 0;
  json_free(r);

  // 3. SET_AGENCY_BANK("repulsive") strict binding negative + positive controls via real handler
  int rep_guards_ok = 0;
  static const char* k_rep_bad[4] = {
    "{\"cmd\":\"SET_AGENCY_BANK\",\"mode\":\"repulsive\",\"capture_rlog_step\":4,\"fail_lane\":1,\"base_lane\":0}",
    "{\"cmd\":\"SET_AGENCY_BANK\",\"mode\":\"repulsive\",\"batch_id\":\"other\",\"capture_rlog_step\":4,\"fail_lane\":1,\"base_lane\":0}",
    "{\"cmd\":\"SET_AGENCY_BANK\",\"mode\":\"repulsive\",\"batch_id\":\"b_abort\",\"fail_lane\":1,\"base_lane\":0}",
    "{\"cmd\":\"SET_AGENCY_BANK\",\"mode\":\"repulsive\",\"batch_id\":\"b_abort\",\"capture_rlog_step\":5,\"fail_lane\":1,\"base_lane\":0}"
  };
  for (int i = 0; i < 4 && ok; i++) {
    jv* rr = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, k_rep_bad[i]);
    if (rr && !ses_resp_ok(rr)) rep_guards_ok++; else ok = 0;
    json_free(rr);
  }
  r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch,
      "{\"cmd\":\"SET_AGENCY_BANK\",\"mode\":\"repulsive\",\"batch_id\":\"b_abort\",\"capture_rlog_step\":4,"
      "\"fail_lane\":1,\"base_lane\":0,\"policy_id\":1,\"eta\":4.0,\"max_abs\":2.0}");
  if (ses_resp_ok(r) && ses_resp_i64(r, "graph_resets", -1) == 0) rep_guards_ok++; else ok = 0;
  json_free(r);
  r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"SET_AGENCY_BANK\",\"mode\":\"clear\"}");
  if (!ses_resp_ok(r)) ok = 0;
  json_free(r);

  // 4. PUSH -> GENERATE -> POP exact restoration (d_x + d_x_norm + rng_state + deterministic replay)
  int push_pop_ok = 0;
  int32_t g1[2] = {-1, -1}, g2[2] = {-2, -2};
  for (int pass = 0; pass < 2 && ok; pass++) {
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"PUSH\",\"slot\":0}");
    if (!ses_resp_ok(r)) ok = 0;
    json_free(r);
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch,
        "{\"cmd\":\"GENERATE\",\"max_tokens\":2,\"think\":false,\"temperature\":0.7,\"seed\":9999,\"return_ids\":true}");
    const jv* gi = r ? json_get(r, "ids") : NULL;
    if (!ses_resp_ok(r) || !gi || gi->type != J_ARR || gi->n != 2) ok = 0;
    else {
      int32_t* dst = (pass == 0) ? g1 : g2;
      dst[0] = (int32_t)gi->items[0]->num; dst[1] = (int32_t)gi->items[1]->num;
    }
    json_free(r);
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"POP\",\"slot\":0}");
    if (!ses_resp_ok(r) || ses_resp_i64(r, "pos", -1) != target_pos || ses_resp_i64(r, "next_token", -1) != root_next) ok = 0;
    json_free(r);
    if (ok && (cuMemcpyDtoH(chk_x, rt->d_x, hb) != CUDA_SUCCESS ||
               cuMemcpyDtoH(chk_xn, rt->d_x_norm, hb) != CUDA_SUCCESS ||
               memcmp(chk_x, ref_x, hb) != 0 || memcmp(chk_xn, ref_xn, hb) != 0 ||
               st.rng_state != UINT64_C(777))) {
      both_anchors_exact = 0; ok = 0;
    }
  }
  if (ok && g1[0] == g2[0] && g1[1] == g2[1]) push_pop_ok = 1; else ok = 0;

  // 5. ALL 8 winner lanes (0..7) through REAL GENERATE_BATCH (staggered early-stop accepted=5 < step=8)
  //    + REAL transactional PROMOTE_LANE with verified on-disk chained LlbOmegaTx commits
  //    + negative authorization & anti-replay controls + back-to-back burst + 32/32 serial continuation!
  char tdir[128], mdir[160], cdir[192], gpath[256], c2path[256], badpath[256];
  snprintf(tdir, sizeof tdir, "/tmp/ses_smoke_tx_%ld", (long)getpid());
  snprintf(mdir, sizeof mdir, "%s/meta", tdir);
  snprintf(cdir, sizeof cdir, "%s/meta/commits", tdir);
  snprintf(gpath, sizeof gpath, "%s/00000000000000000001.commit", cdir);
  snprintf(c2path, sizeof c2path, "%s/00000000000000000002.commit", cdir);
  snprintf(badpath, sizeof badpath, "%s/00000000000000000003.commit", cdir);
  (void)mkdir(tdir, 0700); (void)mkdir(mdir, 0700); (void)mkdir(cdir, 0700);

  LlbCid gcid;
  memset(&gcid, 0, sizeof gcid);
  if (ok && ses_write_commit_artifact_file(gpath, 0ULL, 1ULL, NULL, (uint64_t)target_pos, 0u, 0u, 0, NULL, &gcid) != 0) ok = 0;
  char ghex[65]; llb_cid_to_hex(&gcid, ghex);

  // Exact KV byte count per accepted row (SWA K+V + Global active K/V) for strict promotion verification:
  uint64_t exp_glob_row_bytes = UINT64_C(0);
  for (int gi = 0; gi < rt->n_glob_layers; gi++) {
    const G4LayerDev* L = &rt->layers[rt->glob_layer_map[gi]];
    if (L->kv_k) exp_glob_row_bytes += (uint64_t)rt->glob_row_bytes;
    if (L->kv_v) exp_glob_row_bytes += (uint64_t)rt->glob_row_bytes;
  }
  uint64_t exp_kv_row_bytes = (uint64_t)rt->n_swa_layers * 2ull * (uint64_t)rt->swa_row_bytes + exp_glob_row_bytes;

  int promo_ok = 0, cont_matches = 0, cont_total = 0, tx_neg_rejects = 0, stats_reconciled = 1;
  int exp_promo_lanes = short_memcheck ? 2 : 8;
  for (int win = 0; win < 8 && ok; win++) {
    if (short_memcheck && win != 0 && win != 3) continue;
    // Build exact 5-token stop_seq string for lane `win` from the deterministic probe_ids[win][0..4]
    sb stop_sb = {0};
    for (int k = 0; k < 5 && ok; k++) {
      char piece[1024];
      int plen = g4_tok_piece(&rt->meta.tok, probe_ids[win][k], piece, sizeof piece, 1);
      if (plen <= 0 || g4_buf_append(&stop_sb, piece, (size_t)plen) != 0) ok = 0;
    }
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"RESET\",\"max_decode_tokens\":4096}");
    if (!ses_resp_ok(r)) ok = 0;
    json_free(r);
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, prefill_req);
    if (!ses_resp_ok(r) || ses_resp_i64(r, "pos", -1) != target_pos) ok = 0;
    json_free(r);

    char bid[32];
    snprintf(bid, sizeof bid, "b_win_%d", win);
    char* breq = ses_build_batch_stop_req(bid, stop_sb.p ? stop_sb.p : "", stop_sb.n);
    free(stop_sb.p);
    if (!breq) { ok = 0; break; }
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, breq);
    free(breq);
    int32_t win_nxt = -1, win_hist[5] = {0};
    int64_t b_steps = ses_resp_i64(r, "steps_executed", -1);
    int64_t b_pad   = ses_resp_i64(r, "padding_rows", -1);
    const jv* bl = r ? json_get(r, "lanes") : NULL;
    if (!ses_resp_ok(r) || b_steps != 8 || b_pad < 3 || !bl || bl->type != J_ARR || bl->n != 8) {
      fprintf(stderr, "[smoke-batch] win=%d batch stop mismatch: steps=%" PRId64 " pad=%" PRId64 "\n", win, b_steps, b_pad);
      ok = 0;
    } else {
      const jv* wl = bl->items[win];
      const jv* wids = json_get(wl, "ids");
      win_nxt = (int32_t)ses_resp_i64(wl, "next_token", -1);
      if (ses_resp_i64(wl, "accepted_length", -1) != 5 || !wids || wids->type != J_ARR || wids->n != 5 || win_nxt < 0) {
        fprintf(stderr, "[smoke-batch] win=%d accepted_length=%" PRId64 " win_nxt=%d\n",
                win, ses_resp_i64(wl, "accepted_length", -1), win_nxt);
        ok = 0;
      } else {
        for (int k = 0; k < 5; k++) win_hist[k] = (int32_t)wids->items[k]->num;
      }
    }
    json_free(r);
    if (!ok) break;

    LlbCid c2cid, badcid;
    char c2hex[65], badhex[65];
    (void)unlink(c2path); (void)unlink(badpath);
    if (ses_write_commit_artifact_file(c2path, 1ULL, 2ULL, &gcid, (uint64_t)target_pos, (uint32_t)win, 5u, win_nxt, win_hist, &c2cid) != 0) {
      ok = 0; break;
    }
    llb_cid_to_hex(&c2cid, c2hex);

    // On win == 0, run 8 pre-promote transactional negative controls (incl. wrong root_pos, tape_cid & 1-bit tamper)!
    if (win == 0) {
      // Valid chained epoch-3 commit with wrong lane (1 != 0)
      if (ses_write_commit_artifact_file(badpath, 2ULL, 3ULL, &c2cid, (uint64_t)target_pos + 5ULL, 1u, 5u, win_nxt, win_hist, &badcid) != 0) { ok = 0; break; }
      llb_cid_to_hex(&badcid, badhex);
      char neg_req[512];
      for (int ni = 0; ni < 5 && ok; ni++) {
        if (ni == 0) snprintf(neg_req, sizeof neg_req, "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":0,\"accepted_prefix\":5,\"tx_dir\":\"%s\"}", bid, tdir);
        else if (ni == 1) snprintf(neg_req, sizeof neg_req, "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":0,\"accepted_prefix\":5,\"tx_dir\":\"%s\",\"tx_id\":\"x\"}", bid, tdir);
        else if (ni == 2) snprintf(neg_req, sizeof neg_req, "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":0,\"accepted_prefix\":5,\"tx_id\":\"%s\"}", bid, c2hex);
        else if (ni == 3) snprintf(neg_req, sizeof neg_req, "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":0,\"accepted_prefix\":5,\"tx_dir\":\"%s\",\"tx_id\":\"%s\"}", bid, tdir, ghex);
        else snprintf(neg_req, sizeof neg_req, "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":0,\"accepted_prefix\":5,\"tx_dir\":\"%s\",\"tx_id\":\"%s\"}", bid, tdir, badhex);
        jv* nr = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, neg_req);
        if (nr && !ses_resp_ok(nr)) tx_neg_rejects++; else ok = 0;
        json_free(nr);
      }
      // 6th: valid chained epoch-3 commit for lane 0 with identical metadata EXCEPT 1 token flipped in tape_cid!
      int32_t bad_hist[5]; memcpy(bad_hist, win_hist, sizeof bad_hist); bad_hist[4] ^= 1;
      LlbCid wt_cid; char wt_hex[65];
      if (ses_write_commit_artifact_file(badpath, 2ULL, 3ULL, &c2cid, (uint64_t)target_pos, 0u, 5u, win_nxt, bad_hist, &wt_cid) != 0) { ok = 0; break; }
      llb_cid_to_hex(&wt_cid, wt_hex);
      snprintf(neg_req, sizeof neg_req, "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":0,\"accepted_prefix\":5,\"tx_dir\":\"%s\",\"tx_id\":\"%s\",\"tx_epoch\":3}", bid, tdir, wt_hex);
      jv* nr5 = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, neg_req);
      if (nr5 && !ses_resp_ok(nr5)) tx_neg_rejects++; else ok = 0;
      json_free(nr5);
      // 7th: valid chained epoch-3 commit for lane 0 with matching tape_cid, then exact 1-bit tamper at offset 64!
      LlbCid tam_cid; char tam_hex[65];
      if (ses_write_commit_artifact_file(badpath, 2ULL, 3ULL, &c2cid, (uint64_t)target_pos, 0u, 5u, win_nxt, win_hist, &tam_cid) != 0) { ok = 0; break; }
      llb_cid_to_hex(&tam_cid, tam_hex);
      FILE* tf = fopen(badpath, "r+b");
      if (tf) { if (fseek(tf, 64, SEEK_SET) == 0) { int c = fgetc(tf); if (c >= 0 && fseek(tf, 64, SEEK_SET) == 0) fputc(c ^ 1, tf); } fclose(tf); }
      snprintf(neg_req, sizeof neg_req, "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":0,\"accepted_prefix\":5,\"tx_dir\":\"%s\",\"tx_id\":\"%s\",\"tx_epoch\":3}", bid, tdir, tam_hex);
      jv* nr6 = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, neg_req);
      if (nr6 && !ses_resp_ok(nr6)) tx_neg_rejects++; else ok = 0;
      json_free(nr6);
      // 8th: valid commit with prev_pos=0 != target_pos must be REJECTED (P0-03 root-pos binding)!
      LlbCid zp_cid; char zp_hex[65];
      if (ses_write_commit_artifact_file(badpath, 2ULL, 3ULL, &c2cid, 0ULL, 0u, 5u, win_nxt, win_hist, &zp_cid) != 0) { ok = 0; break; }
      llb_cid_to_hex(&zp_cid, zp_hex);
      snprintf(neg_req, sizeof neg_req, "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":0,\"accepted_prefix\":5,\"tx_dir\":\"%s\",\"tx_id\":\"%s\",\"tx_epoch\":3}", bid, tdir, zp_hex);
      jv* nr7 = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, neg_req);
      if (nr7 && !ses_resp_ok(nr7)) tx_neg_rejects++; else ok = 0;
      json_free(nr7);
      (void)unlink(badpath);
    }

    char preq[512];
    snprintf(preq, sizeof preq,
             "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"%s\",\"lane\":%d,\"accepted_prefix\":5,"
             "\"tx_dir\":\"%s\",\"tx_id\":\"%s\",\"tx_epoch\":2}", bid, win, tdir, c2hex);
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, preq);
    int64_t copied = ses_resp_i64(r, "copied_bytes", -1);
    uint64_t exp_copied = g4_suffix_expected_copied_bytes_cpu(
        sbr->unbounded_swa_max_lanes > 0, sbr->unbounded_swa_win,
        rt->n_swa_layers, rt->swa_row_bytes, exp_glob_row_bytes, win, 5);
    const jv* jtv = r ? json_get(r, "tx_verified") : NULL;
    if (!ses_resp_ok(r) || ses_resp_i64(r, "pos", -1) != after_pos ||
        ses_resp_i64(r, "accepted_prefix", -1) != 5 || ses_resp_i64(r, "next_token", -1) != win_nxt ||
        !jtv || jtv->type != J_BOOL || !jtv->b ||
        copied < 0 || (uint64_t)copied != exp_copied) {
      fprintf(stderr, "[smoke-batch] win=%d promote ack mismatch copied=%" PRId64 " exp=%" PRIu64 "\n",
              win, copied, exp_copied);
      ok = 0;
    }
    json_free(r);

    uint64_t win_term_rng = st.terminals[win].rng_state;
    if (ok && (cuMemcpyDtoH(chk_x, rt->d_x, hb) != CUDA_SUCCESS ||
               cuMemcpyDtoH(chk_xn, rt->d_x_norm, hb) != CUDA_SUCCESS ||
               memcmp(chk_x, st.terminals[win].h_x, hb) != 0 ||
               memcmp(chk_xn, st.terminals[win].h_x_norm, hb) != 0 ||
               st.rng_state != win_term_rng)) {
      both_anchors_exact = 0; ok = 0;
    }

    // Back-to-back burst from promoted after_pos (+ 8th replay rejection on win==0) -> ABORT_BATCH
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch,
        "{\"cmd\":\"GENERATE_BATCH\",\"batch_id\":\"b_after\",\"B\":8,\"D\":2,\"temperature\":0.0,\"seed\":20261016}");
    if (!ses_resp_ok(r)) ok = 0;
    json_free(r);
    if (win == 0 && ok) {
      snprintf(preq, sizeof preq,
               "{\"cmd\":\"PROMOTE_LANE\",\"batch_id\":\"b_after\",\"lane\":0,\"accepted_prefix\":2,"
               "\"tx_dir\":\"%s\",\"tx_id\":\"%s\"}", tdir, c2hex);
      jv* rr = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, preq);
      if (rr && !ses_resp_ok(rr)) tx_neg_rejects++; else ok = 0;
      json_free(rr);
    }
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"ABORT_BATCH\",\"batch_id\":\"b_after\"}");
    if (!ses_resp_ok(r) || ses_resp_i64(r, "pos", -1) != after_pos || ses_resp_i64(r, "next_token", -1) != win_nxt) ok = 0;
    json_free(r);

    // 4 greedy continuation tokens via REAL GENERATE handler at promoted after_pos
    int32_t prom_cont[4] = {0}, ref_cont[4] = {0};
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch,
        "{\"cmd\":\"GENERATE\",\"max_tokens\":4,\"think\":false,\"temperature\":0.0,\"return_ids\":true}");
    const jv* pc = r ? json_get(r, "ids") : NULL;
    if (!ses_resp_ok(r) || !pc || pc->type != J_ARR || pc->n != 4) ok = 0;
    else { for (int k = 0; k < 4; k++) prom_cont[k] = (int32_t)pc->items[k]->num; }
    json_free(r);

    // Verify STATS meter reconciliation on this lane's full lifecycle
    r = ses_smoke_rpc(rt, sbr, &st, bufs, ids_scratch, "{\"cmd\":\"STATS\"}");
    if (!ses_resp_ok(r) ||
        ses_resp_i64(r, "meter_decode", -1) != ses_resp_i64(r, "physical_decode_rows", -2) ||
        ses_resp_i64(r, "promoted_rows", -1) != 5 || ses_resp_i64(r, "meter_rollbacks", -1) != 1 ||
        ses_resp_i64(r, "added_kv_bytes", -1) != (int64_t)sbr->added_kv_bytes) {
      stats_reconciled = 0; ok = 0;
    }
    json_free(r);

    // Independent uninterrupted B=1 serial baseline consuming strictly ids[0..target_pos-1] + win_hist[0..4] (NO padding rows!):
    // Sample exact step-4 terminal token with identical per-lane temperature & SplitMix64 RNG state, then greedy k=0..3!
    if (ok && (g4_rt_reset_checked(rt) != 0 || g4_prefill_ids(rt, ids, target_pos, &root_next, NULL) != 0)) ok = 0;
    for (int s = 0; s < 5 && ok; s++) {
      if (g4_forward_chunk(rt, &win_hist[s], 1, NULL, (s == 4) ? bufs->tmp_logits : NULL) != 0) ok = 0;
    }
    uint64_t ref_rng = UINT64_C(20261016) ^ ((uint64_t)(win + 1) * UINT64_C(0xbf58476d1ce4e5b9));
    for (int dr = 0; dr < 6; dr++) (void)g4_agency_splitmix64(&ref_rng);
    double temp_win = 1.4 + 0.3 * (double)win;
    int32_t rtok = ok ? ses_sample_logits_f32(bufs->tmp_logits, V, temp_win, &ref_rng) : -1;
    if (ok && (ref_rng != win_term_rng || rtok != win_nxt)) {
      fprintf(stderr, "[smoke-batch] win=%d serial step4 sample mismatch rtok=%d win_nxt=%d\n", win, rtok, win_nxt);
      ok = 0;
    }
    for (int k = 0; k < 4 && ok; k++) {
      ref_cont[k] = rtok;
      if (g4_forward_chunk(rt, &rtok, 1, &rtok, NULL) != 0) ok = 0;
      cont_total++;
      if (prom_cont[k] == ref_cont[k]) cont_matches++;
      else {
        fprintf(stderr, "[smoke-batch] win=%d cont[%d] prom=%d != ref=%d\n", win, k, prom_cont[k], ref_cont[k]);
        ok = 0;
      }
    }
    if (ok) promo_ok++;
  }

  (void)unlink(gpath); (void)unlink(c2path); (void)unlink(badpath);
  (void)rmdir(cdir); (void)rmdir(mdir); (void)rmdir(tdir);
  free(ids); free(prefill_req); free(ref_x); free(ref_xn); free(chk_x); free(chk_xn); free(ref_log);

  int exp_cont = exp_promo_lanes * 4;
  int all_pass = (ok && promo_ok == exp_promo_lanes && cont_matches == exp_cont && nested_rejects == 8 &&
                  rep_guards_ok == 5 && tx_neg_rejects == 9 && push_pop_ok == 1 &&
                  both_anchors_exact == 1 && stats_reconciled == 1);
  printf("{\"ok\":%s,\"smoke_batch\":true,\"short_memcheck\":%s,\"handler_routed\":true,\"ring_wrap_pos\":%d,"
         "\"promoted_lanes_ok\":%d,\"staggered_prefix\":5,\"batch_steps\":8,"
         "\"expected_5row_kv_copy_bytes\":%" PRIu64 ","
         "\"continuation_matches\":%d,\"continuation_total\":%d,"
         "\"nested_rejects_ok\":%d,\"repulsive_guards_ok\":%d,\"tx_neg_rejects_ok\":%d,"
         "\"push_pop_ok\":%s,\"both_anchors_exact\":%s,\"stats_meter_reconciled\":%s,"
         "\"abort_logit_diff\":%.3e,\"abort_meter_decode\":%" PRId64 ",\"abort_meter_rollbacks\":%" PRId64 ","
         "\"added_kv_bytes\":%" PRIu64 ",\"host_anchor_bytes\":%" PRIu64 "}\n",
         all_pass ? "true" : "false", short_memcheck ? "true" : "false", target_pos,
         promo_ok, UINT64_C(5) * exp_kv_row_bytes,
         cont_matches, cont_total, nested_rejects, rep_guards_ok, tx_neg_rejects,
         push_pop_ok ? "true" : "false", both_anchors_exact ? "true" : "false",
         stats_reconciled ? "true" : "false", abort_logit_diff, m_dec_abort, m_rb_abort,
         sbr->added_kv_bytes, sbr->host_anchor_bytes + bufs->host_anchor_bytes);
  fflush(stdout);
  return all_pass ? 0 : 1;
}

int main(int argc, char** argv) {
  const char* gguf_path = getenv("LLB_GGUF");
  int ctx_cap = 8192, swa_cap = 0, unb_swa = 0, exact_mode = 0, no_graph = 0, fold_kv = 0, do_smoke = 0, do_smoke_batch = 0, do_memcheck_smoke_batch = 0, do_cpu_test = 0, tx_mode = 0;

  for (int i = 1; i < argc; i++) {
    const char* a = argv[i];
    if ((!strcmp(a, "--gguf") || !strcmp(a, "--model")) && i + 1 < argc) {
      gguf_path = argv[++i];
    } else if (!strcmp(a, "--ctx") && i + 1 < argc) {
      char* end = NULL;
      long v = strtol(argv[++i], &end, 10);
      if (!end || *end || v < 2048 || v > 262144) {
        fprintf(stderr, "gemma4_minsky_session: invalid --ctx (must be 2048..262144)\n");
        return 1;
      }
      ctx_cap = (int)v;
    } else if (!strcmp(a, "--swa-cap") && i + 1 < argc) {
      char* end = NULL;
      long v = strtol(argv[++i], &end, 10);
      if (!end || *end || v < 2048 || v > 65536 || (v & (v - 1)) != 0) {
        fprintf(stderr, "gemma4_minsky_session: invalid --swa-cap (must be power-of-2 in 2048..65536)\n");
        return 1;
      }
      swa_cap = (int)v;
    } else if (!strcmp(a, "--unbounded-swa") && i + 1 < argc) {
      char* end = NULL;
      long v = strtol(argv[++i], &end, 10);
      if (!end || *end || v < 1 || v > G4_SUFFIX_MAX_LANES) {
        fprintf(stderr, "gemma4_minsky_session: invalid --unbounded-swa (must be 1..%d)\n", G4_SUFFIX_MAX_LANES);
        return 1;
      }
      unb_swa = (int)v;
    } else if (!strcmp(a, "--exact")) {
      exact_mode = 1;
    } else if (!strcmp(a, "--no-graph")) {
      no_graph = 1;
    } else if (!strcmp(a, "--fold")) {
      fold_kv = 1;
    } else if (!strcmp(a, "--transactional")) {
      tx_mode = 1;
    } else if (!strcmp(a, "--smoke")) {
      do_smoke = 1;
    } else if (!strcmp(a, "--smoke-batch")) {
      do_smoke_batch = 1;
    } else if (!strcmp(a, "--memcheck-smoke-batch")) {
      do_memcheck_smoke_batch = 1;
    } else if (!strcmp(a, "--cpu-self-test")) {
      do_cpu_test = 1;
    } else {
      fprintf(stderr, "usage: %s --gguf PATH [--ctx N] [--swa-cap N] [--unbounded-swa 1..8] [--exact] [--no-graph] [--fold] [--transactional] [--smoke|--smoke-batch|--memcheck-smoke-batch|--cpu-self-test]\n", argv[0]);
      return 1;
    }
  }
  if (unb_swa > 0 && swa_cap > 0 && swa_cap != 2048) {
    fprintf(stderr, "gemma4_minsky_session: --unbounded-swa requires canonical --swa-cap 2048 (got %d)\n", swa_cap);
    return 1;
  }
  if (do_cpu_test) return ses_run_cpu_selftest();
  if (!gguf_path || !*gguf_path) {
    fprintf(stderr, "usage: %s --gguf PATH [--ctx N] [--exact] [--no-graph] [--fold] [--smoke]\n", argv[0]);
    return 1;
  }

#if !defined(_WIN32) && defined(SIGUSR1)
  {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = g4_gpu_sigusr1;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR1, &sa, NULL);
  }
#endif

  if (swa_cap > 0) {
    char swa_buf[32];
    snprintf(swa_buf, sizeof swa_buf, "%d", swa_cap);
    setenv("LLB_G4_SWA_MIN_CAP", swa_buf, 1);
  }
  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof *rt);
  if (!rt) { fprintf(stderr, "gemma4_minsky_session: oom\n"); return 1; }
  char err[256] = {0};
  if (g4_rt_init_ex(rt, gguf_path, ctx_cap, exact_mode, no_graph, /*bp3_disabled=*/1,
                    fold_kv, err, sizeof err) != 0) {
    fprintf(stderr, "gemma4_minsky_session: init failed: %s\n", err);
    free(rt);
    return 1;
  }

  if (do_smoke) {
    int rc = ses_run_smoke(rt);
    g4_rt_free(rt);
    free(rt);
    return rc;
  }

  G4SuffixRuntime* sbr = (G4SuffixRuntime*)calloc(1, sizeof *sbr);
  SessionBufs bufs; memset(&bufs, 0, sizeof bufs);
  size_t hb = (size_t)rt->meta.hp.n_embd * sizeof(float);
  size_t vb = (size_t)rt->meta.hp.n_vocab * sizeof(float);
  size_t rb = (size_t)G4_SUFFIX_MAX_LANES * (size_t)rt->meta.hp.n_layer * (size_t)rt->meta.hp.n_expert * sizeof(float);
  bufs.parent_logits = (float*)malloc(vb);
  bufs.tmp_logits    = (float*)malloc(vb);
  bufs.term_x_pool   = (float*)malloc((size_t)G4_SUFFIX_MAX_LANES * hb);
  bufs.term_xn_pool  = (float*)malloc((size_t)G4_SUFFIX_MAX_LANES * hb);
  bufs.push_x_pool   = (float*)malloc((size_t)G4_MINSKY_MAX_DEPTH * hb);
  bufs.push_xn_pool  = (float*)malloc((size_t)G4_MINSKY_MAX_DEPTH * hb);
  bufs.last_rlog      = (float*)calloc(1, rb);
  bufs.batch_lane_ids = NULL;
  bufs.batch_lane_stride = 0u;
  bufs.host_anchor_bytes = 2ull * (uint64_t)G4_SUFFIX_MAX_LANES * (uint64_t)hb;
  int32_t* ids = (int32_t*)malloc(SES_MAX_IDS * sizeof(int32_t));
  if (!sbr || !ids || !bufs.parent_logits || !bufs.tmp_logits || !bufs.term_x_pool ||
      !bufs.term_xn_pool || !bufs.push_x_pool || !bufs.push_xn_pool || !bufs.last_rlog ||
      g4_suffix_init(sbr, rt, G4_AGENCY_DEFAULT_POLS, no_graph, err, sizeof err) != 0 ||
      (unb_swa > 0 && g4_suffix_enable_unbounded_swa(sbr, rt, unb_swa, err, sizeof err) != 0)) {
    fprintf(stderr, "gemma4_minsky_session: suffix init failed: %s\n", err);
    ses_free_active_batch(&bufs);
    free(bufs.parent_logits); free(bufs.tmp_logits); free(bufs.term_x_pool); free(bufs.term_xn_pool);
    free(bufs.push_x_pool); free(bufs.push_xn_pool); free(bufs.last_rlog);
    free(ids); if (sbr) { g4_suffix_free(sbr, rt); free(sbr); }
    g4_rt_free(rt); free(rt); return 1;
  }
  SessionState st;
  ses_clear_stats(&st, 0ull, 0ull);
  st.transactional_mode = tx_mode;
  if (do_smoke_batch || do_memcheck_smoke_batch) {
    int rc = ses_run_smoke_batch(rt, sbr, &bufs, ids, do_memcheck_smoke_batch);
    ses_free_active_batch(&bufs);
    free(bufs.parent_logits); free(bufs.tmp_logits); free(bufs.term_x_pool); free(bufs.term_xn_pool);
    free(bufs.push_x_pool); free(bufs.push_xn_pool); free(bufs.last_rlog);
    free(ids); g4_suffix_free(sbr, rt); free(sbr); g4_rt_free(rt); free(rt);
    return rc;
  }

  char* line = NULL;
  size_t lcap = 0;
  ssize_t nread;
  while ((nread = g4_readline(&line, &lcap, stdin)) != -1) {
    if (nread == -2) {
      ses_error(NULL, "request line exceeds max size");
      continue;
    }
    if (nread == -3) {
      ses_error(NULL, "invalid json object: embedded NUL byte");
      continue;
    }
    g4_gpu_cancelled = 0;
    int do_quit = 0;
    (void)ses_dispatch_line(rt, sbr, &st, &bufs, ids, line, &do_quit);
    if (do_quit) break;
  }

  if (st.batch_open) { (void)g4_suffix_abort(sbr, rt); st.batch_open = 0; }
  ses_free_active_batch(&bufs);
  free(line);
  free(ids);
  free(bufs.parent_logits);
  free(bufs.tmp_logits);
  free(bufs.term_x_pool);
  free(bufs.term_xn_pool);
  free(bufs.push_x_pool);
  free(bufs.push_xn_pool);
  free(bufs.last_rlog);
  g4_suffix_free(sbr, rt);
  free(sbr);
  g4_rt_free(rt);
  free(rt);
  return 0;
}
