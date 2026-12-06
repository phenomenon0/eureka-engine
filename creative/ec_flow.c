// ec_flow.c — Compiled Content-Addressed ComfyUI-Compatible DAG Engine ("Eureka Flow")
// Zero Python, zero third-party JSON parsers.

#define _POSIX_C_SOURCE 200809L
#include "ec_flow.h"
#include "ec_cowrie.h"
#include "ec_json.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double flow_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void flow_err(char *err, size_t cap, const char *msg) {
  if (err && cap > 0) snprintf(err, cap, "%s", msg);
}

void ec_flow_init(ec_flow_graph_t *g) {
  memset(g, 0, sizeof *g);
}

void ec_flow_free(ec_flow_graph_t *g) {
  if (!g) return;
  for (int32_t i = 0; i < g->n_cache; i++) {
    free(g->cache[i].payload);
    g->cache[i].payload = NULL;
  }
  memset(g, 0, sizeof *g);
}

int ec_flow_parse_comfy_json(ec_flow_graph_t *g, const char *json, char *err, size_t err_cap) {
  // Preserve existing cache across graph reloads so edits hit cache cleanly!
  g->n_nodes = 0;
  g->compiled = 0;
  const char *p = json;
  const char *end = json + strlen(json);
  ec_json_skip_ws(&p, end);
  if (p >= end || *p != '{') { flow_err(err, err_cap, "flow: root must be JSON object"); return -1; }
  p++;
  ec_json_skip_ws(&p, end);
  if (p < end && *p == '}') return 0;

  while (p < end) {
    if (g->n_nodes >= EC_FLOW_MAX_NODES) { flow_err(err, err_cap, "flow: max nodes exceeded"); return -1; }
    ec_flow_node_t *nd = &g->nodes[g->n_nodes];
    memset(nd, 0, sizeof *nd);
    if (ec_json_read_str(&p, end, nd->id, sizeof nd->id)) { flow_err(err, err_cap, "flow: bad node id"); return -1; }
    ec_json_skip_ws(&p, end);
    if (p >= end || *p != ':') { flow_err(err, err_cap, "flow: expected :"); return -1; }
    p++;
    ec_json_skip_ws(&p, end);
    if (p >= end || *p != '{') { flow_err(err, err_cap, "flow: expected node obj"); return -1; }
    p++;
    ec_json_skip_ws(&p, end);
    while (p < end && *p != '}') {
      char fk[48];
      if (ec_json_read_str(&p, end, fk, sizeof fk)) { flow_err(err, err_cap, "flow: bad node field"); return -1; }
      ec_json_skip_ws(&p, end);
      if (p >= end || *p != ':') { flow_err(err, err_cap, "flow: field :"); return -1; }
      p++;
      if (!strcmp(fk, "class_type")) {
        if (ec_json_read_str(&p, end, nd->class_type, sizeof nd->class_type)) { flow_err(err, err_cap, "flow: bad class_type"); return -1; }
      } else if (!strcmp(fk, "inputs")) {
        ec_json_skip_ws(&p, end);
        if (p >= end || *p != '{') { flow_err(err, err_cap, "flow: inputs must be obj"); return -1; }
        p++;
        ec_json_skip_ws(&p, end);
        while (p < end && *p != '}') {
          if (nd->n_inputs >= EC_FLOW_MAX_INPUTS) { flow_err(err, err_cap, "flow: max inputs"); return -1; }
          ec_flow_input_t *in = &nd->inputs[nd->n_inputs];
          memset(in, 0, sizeof *in);
          in->link_node_idx = -1;
          if (ec_json_read_str(&p, end, in->key, sizeof in->key)) { flow_err(err, err_cap, "flow: bad input key"); return -1; }
          ec_json_skip_ws(&p, end);
          if (p >= end || *p != ':') { flow_err(err, err_cap, "flow: input :"); return -1; }
          p++;
          ec_json_skip_ws(&p, end);
          if (p >= end) { flow_err(err, err_cap, "flow: EOF in input"); return -1; }
          if (*p == '[') {
            // ComfyUI link format: ["src_node_id", output_slot_int]
            p++;
            if (ec_json_read_str(&p, end, in->str_val, sizeof in->str_val)) { flow_err(err, err_cap, "flow: link target id"); return -1; }
            ec_json_skip_ws(&p, end);
            if (p >= end || *p != ',') { flow_err(err, err_cap, "flow: link comma"); return -1; }
            p++;
            double slot = 0;
            if (ec_json_read_num(&p, end, &slot)) { flow_err(err, err_cap, "flow: link slot"); return -1; }
            ec_json_skip_ws(&p, end);
            if (p >= end || *p != ']') { flow_err(err, err_cap, "flow: link ]"); return -1; }
            p++;
            in->kind = EC_VAL_LINK;
            in->link_slot = (int32_t)slot;
          } else if (*p == '"') {
            if (ec_json_read_str(&p, end, in->str_val, sizeof in->str_val)) { flow_err(err, err_cap, "flow: input str"); return -1; }
            in->kind = EC_VAL_STRING;
          } else if (*p == 't' || *p == 'f') {
            int bv = (*p == 't') ? 1 : 0;
            if (ec_json_skip_val(&p, end, 0)) return -1;
            in->kind = EC_VAL_NUMBER;
            in->num_val = (double)bv;
          } else if (*p == 'n') {
            if (ec_json_skip_val(&p, end, 0)) return -1;
            in->kind = EC_VAL_NONE;
          } else {
            if (ec_json_read_num(&p, end, &in->num_val)) { flow_err(err, err_cap, "flow: input num"); return -1; }
            in->kind = EC_VAL_NUMBER;
          }
          nd->n_inputs++;
          ec_json_skip_ws(&p, end);
          if (p < end && *p == ',') { p++; ec_json_skip_ws(&p, end); continue; }
          break;
        }
        if (p >= end || *p != '}') { flow_err(err, err_cap, "flow: inputs }"); return -1; }
        p++;
      } else {
        if (ec_json_skip_val(&p, end, 0)) { flow_err(err, err_cap, "flow: skip unknown field"); return -1; }
      }
      ec_json_skip_ws(&p, end);
      if (p < end && *p == ',') { p++; ec_json_skip_ws(&p, end); continue; }
      break;
    }
    if (p >= end || *p != '}') { flow_err(err, err_cap, "flow: node }"); return -1; }
    p++;
    if (nd->class_type[0] == '\0') { flow_err(err, err_cap, "flow: missing class_type"); return -1; }
    g->n_nodes++;
    ec_json_skip_ws(&p, end);
    if (p < end && *p == ',') { p++; ec_json_skip_ws(&p, end); continue; }
    if (p < end && *p == '}') { p++; break; }
    flow_err(err, err_cap, "flow: root syntax");
    return -1;
  }
  return 0;
}

static int32_t find_node_idx(const ec_flow_graph_t *g, const char *id) {
  for (int32_t i = 0; i < g->n_nodes; i++) {
    if (!strcmp(g->nodes[i].id, id)) return i;
  }
  return -1;
}

int ec_flow_set_input_num(ec_flow_graph_t *g, const char *node_id, const char *key, double val) {
  int32_t idx = find_node_idx(g, node_id);
  if (idx < 0) return -1;
  ec_flow_node_t *nd = &g->nodes[idx];
  for (int32_t i = 0; i < nd->n_inputs; i++) {
    if (!strcmp(nd->inputs[i].key, key)) {
      nd->inputs[i].kind = EC_VAL_NUMBER;
      nd->inputs[i].num_val = val;
      g->compiled = 0;
      return 0;
    }
  }
  return -1;
}

int ec_flow_set_input_str(ec_flow_graph_t *g, const char *node_id, const char *key, const char *val) {
  int32_t idx = find_node_idx(g, node_id);
  if (idx < 0) return -1;
  ec_flow_node_t *nd = &g->nodes[idx];
  for (int32_t i = 0; i < nd->n_inputs; i++) {
    if (!strcmp(nd->inputs[i].key, key)) {
      nd->inputs[i].kind = EC_VAL_STRING;
      snprintf(nd->inputs[i].str_val, sizeof nd->inputs[i].str_val, "%s", val);
      g->compiled = 0;
      return 0;
    }
  }
  return -1;
}

int ec_flow_compile(ec_flow_graph_t *g, char *err, size_t err_cap) {
  int32_t indeg[EC_FLOW_MAX_NODES] = {0};
  int32_t adj[EC_FLOW_MAX_NODES][EC_FLOW_MAX_NODES];
  int32_t adj_n[EC_FLOW_MAX_NODES] = {0};

  // Resolve links & build adjacency
  for (int32_t i = 0; i < g->n_nodes; i++) {
    ec_flow_node_t *nd = &g->nodes[i];
    for (int32_t k = 0; k < nd->n_inputs; k++) {
      if (nd->inputs[k].kind == EC_VAL_LINK) {
        int32_t src = find_node_idx(g, nd->inputs[k].str_val);
        if (src < 0) { flow_err(err, err_cap, "flow: dangling link target"); return -1; }
        nd->inputs[k].link_node_idx = src;
        adj[src][adj_n[src]++] = i;
        indeg[i]++;
      } else {
        nd->inputs[k].link_node_idx = -1;
      }
    }
  }

  // Kahn topological sort (detects cycles)
  int32_t q[EC_FLOW_MAX_NODES], qh = 0, qt = 0;
  for (int32_t i = 0; i < g->n_nodes; i++) {
    if (indeg[i] == 0) q[qt++] = i;
  }
  int32_t out_n = 0;
  while (qh < qt) {
    int32_t u = q[qh++];
    g->topo_order[out_n++] = u;
    for (int32_t e = 0; e < adj_n[u]; e++) {
      int32_t v = adj[u][e];
      if (--indeg[v] == 0) q[qt++] = v;
    }
  }
  if (out_n != g->n_nodes) {
    flow_err(err, err_cap, "flow: cycle detected in DAG");
    return -1;
  }

  // Static VRAM liveness planner + canonical key-order-invariant SHA-256 Merkle hashing
  for (int32_t step = 0; step < g->n_nodes; step++) {
    int32_t idx = g->topo_order[step];
    ec_flow_node_t *nd = &g->nodes[idx];
    nd->last_consumer = step; // if leaf, stays live until end

    // Sort input indices lexicographically by key so {"a":1,"b":2} == {"b":2,"a":1} (Cowrie canonical parity!)
    int32_t ord[EC_FLOW_MAX_INPUTS];
    for (int32_t k = 0; k < nd->n_inputs; k++) ord[k] = k;
    for (int32_t a = 1; a < nd->n_inputs; a++) {
      int32_t key_idx = ord[a];
      int32_t b = a - 1;
      while (b >= 0 && strcmp(nd->inputs[ord[b]].key, nd->inputs[key_idx].key) > 0) {
        ord[b + 1] = ord[b];
        b--;
      }
      ord[b + 1] = key_idx;
    }

    char canon[8192];
    size_t cpos = (size_t)snprintf(canon, sizeof canon, "v7|%s|", nd->class_type);
    for (int32_t oi = 0; oi < nd->n_inputs; oi++) {
      const ec_flow_input_t *in = &nd->inputs[ord[oi]];
      if (in->kind == EC_VAL_LINK) {
        const ec_flow_node_t *up = &g->nodes[in->link_node_idx];
        if (cpos + 160 < sizeof canon) {
          cpos += (size_t)snprintf(canon + cpos, sizeof canon - cpos, "%s=L:%s:%d;",
                                   in->key, up->merkle_cid, in->link_slot);
        }
        // Extend upstream node's liveness to at least this step
        if (step > g->nodes[in->link_node_idx].last_consumer) {
          g->nodes[in->link_node_idx].last_consumer = step;
        }
      } else if (in->kind == EC_VAL_STRING) {
        if (cpos + 128 < sizeof canon) {
          cpos += (size_t)snprintf(canon + cpos, sizeof canon - cpos, "%s=S:%.*s;",
                                   in->key, (int)(sizeof canon - cpos - 96), in->str_val);
        }
      } else if (in->kind == EC_VAL_NUMBER) {
        // Canonicalize -0.0 -> +0.0 per Cowrie float rules
        double v = (in->num_val == 0.0) ? 0.0 : in->num_val;
        if (cpos + 96 < sizeof canon) {
          cpos += (size_t)snprintf(canon + cpos, sizeof canon - cpos, "%s=N:%.12g;", in->key, v);
        }
      }
    }
    ec_cowrie_sha256_hex(canon, cpos, nd->merkle_cid);
    // Mix high + low 64 bits of real SHA-256 (always FIPS 180-4!) for 64-bit fast slot lookup
    char hi16[17], lo16[17];
    memcpy(hi16, nd->merkle_cid, 16); hi16[16] = '\0';
    memcpy(lo16, nd->merkle_cid + 16, 16); lo16[16] = '\0';
    nd->merkle_hash = (uint64_t)strtoull(hi16, NULL, 16) ^ ((uint64_t)strtoull(lo16, NULL, 16) * 0x9E3779B97F4A7C15ULL);
  }

  g->compiled = 1;
  return 0;
}

static ec_flow_cache_entry_t *cache_find(ec_flow_graph_t *g, uint64_t hash) {
  for (int32_t i = 0; i < g->n_cache; i++) {
    if (g->cache[i].hash == hash) return &g->cache[i];
  }
  return NULL;
}

void ec_flow_clear_cache(ec_flow_graph_t *g) {
  if (!g) return;
  for (int32_t i = 0; i < g->n_cache; i++) {
    free(g->cache[i].payload);
    g->cache[i].payload = NULL;
  }
  g->n_cache = 0;
}

int ec_flow_cache_has(const ec_flow_graph_t *g, uint64_t hash) {
  if (!g) return 0;
  for (int32_t i = 0; i < g->n_cache; i++) {
    if (g->cache[i].hash == hash) return 1;
  }
  return 0;
}

int ec_flow_preload_cache_entry(
    ec_flow_graph_t *g, uint64_t hash, uint64_t result_tag,
    const void *payload, size_t payload_bytes) {
  if (!g || !payload || payload_bytes == 0) return -1;
  if (ec_flow_cache_has(g, hash)) return 0;
  if (g->n_cache >= EC_FLOW_MAX_CACHE) {
    int32_t drop = EC_FLOW_MAX_CACHE / 2;
    for (int32_t c = 0; c < drop; c++) free(g->cache[c].payload);
    memmove(g->cache, g->cache + drop, (size_t)(g->n_cache - drop) * sizeof(ec_flow_cache_entry_t));
    g->n_cache -= drop;
  }
  void *copy = malloc(payload_bytes);
  if (!copy) return -1;
  memcpy(copy, payload, payload_bytes);
  ec_flow_cache_entry_t *slot = &g->cache[g->n_cache++];
  memset(slot, 0, sizeof *slot);
  slot->hash          = hash;
  slot->result_tag    = result_tag;
  slot->payload       = copy;
  slot->payload_bytes = payload_bytes;
  return 0;
}

int ec_flow_execute_ex(
    ec_flow_graph_t *g, ec_node_exec_fn exec_fn, ec_flow_node_event_fn event_fn,
    void *user_ctx, char *err, size_t err_cap) {
  if (!g->compiled) {
    if (ec_flow_compile(g, err, err_cap)) return -1;
  }
  g->last_executed = 0;
  g->last_cache_hits = 0;
  g->last_evictions = 0;

  const ec_flow_cache_entry_t *live[EC_FLOW_MAX_NODES] = {0};

  for (int32_t step = 0; step < g->n_nodes; step++) {
    int32_t idx = g->topo_order[step];
    ec_flow_node_t *nd = &g->nodes[idx];

    ec_flow_cache_entry_t *hit = cache_find(g, nd->merkle_hash);
    if (hit) {
      live[idx] = hit;
      g->last_cache_hits++;
      if (event_fn && event_fn(g, step + 1, g->n_nodes, idx, "cached", hit, 0.0, user_ctx) != 0) {
        flow_err(err, err_cap, "flow: cancelled");
        return -2;
      }
    } else {
      const ec_flow_cache_entry_t *ups[EC_FLOW_MAX_INPUTS];
      int32_t n_up = 0;
      for (int32_t k = 0; k < nd->n_inputs; k++) {
        if (nd->inputs[k].kind == EC_VAL_LINK) {
          ups[n_up++] = live[nd->inputs[k].link_node_idx];
        }
      }
      if (g->n_cache >= EC_FLOW_MAX_CACHE) {
        // Evict oldest half of cache cleanly instead of hard failing long studio sessions
        int32_t drop = EC_FLOW_MAX_CACHE / 2;
        for (int32_t c = 0; c < drop; c++) free(g->cache[c].payload);
        memmove(g->cache, g->cache + drop, (size_t)(g->n_cache - drop) * sizeof(ec_flow_cache_entry_t));
        g->n_cache -= drop;
      }
      if (event_fn && event_fn(g, step, g->n_nodes, idx, "start", NULL, 0.0, user_ctx) != 0) {
        flow_err(err, err_cap, "flow: cancelled");
        return -2;
      }
      ec_flow_cache_entry_t *slot = &g->cache[g->n_cache];
      memset(slot, 0, sizeof *slot);
      slot->hash = nd->merkle_hash;
      double t0 = flow_now_ms();
      int rc = exec_fn(g, idx, ups, n_up, slot, user_ctx);
      double dt = flow_now_ms() - t0;
      if (rc == -2) {
        free(slot->payload);
        slot->payload = NULL;
        flow_err(err, err_cap, "flow: cancelled");
        return -2;
      }
      if (rc != 0) {
        free(slot->payload);
        slot->payload = NULL;
        flow_err(err, err_cap, "flow: node execution failed");
        return -1;
      }
      g->n_cache++;
      live[idx] = slot;
      g->last_executed++;
      if (event_fn && event_fn(g, step + 1, g->n_nodes, idx, "done", slot, dt, user_ctx) != 0) {
        flow_err(err, err_cap, "flow: cancelled");
        return -2;
      }
    }

    // Liveness VRAM eviction planning: mark any upstream whose last_consumer == step
    for (int32_t prev = 0; prev < step; prev++) {
      int32_t pidx = g->topo_order[prev];
      if (g->nodes[pidx].last_consumer == step && live[pidx] != NULL) {
        g->last_evictions++;
      }
    }
  }
  return 0;
}

int ec_flow_execute(ec_flow_graph_t *g, ec_node_exec_fn exec_fn, void *user_ctx, char *err, size_t err_cap) {
  return ec_flow_execute_ex(g, exec_fn, NULL, user_ctx, err, err_cap);
}

const ec_flow_input_t *ec_flow_get_input(const ec_flow_node_t *n, const char *key) {
  if (!n || !key) return NULL;
  for (int32_t i = 0; i < n->n_inputs; i++) {
    if (!strcmp(n->inputs[i].key, key)) return &n->inputs[i];
  }
  return NULL;
}

// ===========================================================================
// Wave 2: High-Order Rectified-Flow ODE Samplers & Time-Shift Schedules
// ===========================================================================
const char *ec_rf_sched_name(ec_rf_sched_kind_t kind) {
  switch (kind) {
    case EC_SCHED_LINEAR:       return "linear";
    case EC_SCHED_SHIFTED:      return "shifted";
    case EC_SCHED_EXP_DYNAMIC:  return "exp_dynamic";
    case EC_SCHED_LOGIT_NORMAL: return "logit_normal";
    default:                    return "unknown";
  }
}

const char *ec_rf_sampler_name(ec_rf_sampler_kind_t kind) {
  switch (kind) {
    case EC_SAMPLER_EULER:    return "euler";
    case EC_SAMPLER_DPMPP_2M: return "dpmpp_2m";
    case EC_SAMPLER_UNIPC:    return "unipc";
    default:                  return "unknown";
  }
}

// Acklam's rational approximation to Phi^-1(p) (accurate to ~1.15e-9 on (0, 1))
static double rf_norm_icdf(double p) {
  if (p < 1e-6) p = 1e-6;
  if (p > 1.0 - 1e-6) p = 1.0 - 1e-6;
  static const double a[6] = {
    -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
     1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
  };
  static const double b[5] = {
    -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
     6.680131188771972e+01, -1.328068155288572e+01
  };
  static const double c[6] = {
    -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
    -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
  };
  static const double d[4] = {
     7.784695709041462e-03,  3.224671290700398e-01,
     2.445134137142996e+00,  3.754408661907416e+00
  };
  const double p_low = 0.02425;
  const double p_high = 1.0 - p_low;
  if (p < p_low) {
    double q = sqrt(-2.0 * log(p));
    return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
           ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
  }
  if (p > p_high) {
    double q = sqrt(-2.0 * log(1.0 - p));
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
  }
  double q = p - 0.5;
  double r = q * q;
  return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
         (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
}

float ec_rf_dynamic_shift(
    int width, int height, int patch_stride,
    float base_shift, float max_shift, int base_seq, int max_seq) {
  if (patch_stride <= 0) patch_stride = 16;
  if (width < patch_stride) width = patch_stride;
  if (height < patch_stride) height = patch_stride;
  if (base_seq <= 0) base_seq = 256;
  if (max_seq <= base_seq) max_seq = base_seq + 1;
  int pw = (width + patch_stride - 1) / patch_stride;
  int ph = (height + patch_stride - 1) / patch_stride;
  float seq_len = (float)((long)pw * (long)ph);
  if (seq_len < (float)base_seq) seq_len = (float)base_seq;
  float slope = (max_shift - base_shift) / (float)(max_seq - base_seq);
  float mu = base_shift + slope * (seq_len - (float)base_seq);
  if (mu > 2.5f) mu = 2.5f;
  if (mu < -2.5f) mu = -2.5f;
  return mu;
}

int ec_rf_build_schedule(
    int n_steps, ec_rf_sched_kind_t kind, float shift_or_mu, float logit_std, float *out_sigmas) {
  if (n_steps <= 0 || !out_sigmas) return -1;
  out_sigmas[0] = 1.0f;
  out_sigmas[n_steps] = 0.0f;
  float std_s = (logit_std > 1e-4f) ? logit_std : 1.0f;
  float exp_mu = (kind == EC_SCHED_EXP_DYNAMIC) ? expf(shift_or_mu) : 1.0f;
  float s_rat = (shift_or_mu > 1e-4f) ? shift_or_mu : 1.0f;

  for (int i = 1; i < n_steps; i++) {
    double u = 1.0 - (double)i / (double)n_steps;
    double sig = u;
    if (kind == EC_SCHED_SHIFTED) {
      sig = ((double)s_rat * u) / (1.0 + ((double)s_rat - 1.0) * u);
    } else if (kind == EC_SCHED_EXP_DYNAMIC) {
      sig = (double)exp_mu / ((double)exp_mu + (1.0 / u - 1.0));
    } else if (kind == EC_SCHED_LOGIT_NORMAL) {
      double z = (double)shift_or_mu + (double)std_s * rf_norm_icdf(u);
      sig = 1.0 / (1.0 + exp(-z));
    }
    if (sig >= 1.0 - 1e-6) sig = 1.0 - 1e-6;
    if (sig <= 1e-6) sig = 1e-6;
    out_sigmas[i] = (float)sig;
  }
  return 0;
}

void ec_rf_sampler_init(ec_rf_sampler_t *s, ec_rf_sampler_kind_t kind, int n_steps, size_t n_elems) {
  if (!s) return;
  memset(s, 0, sizeof *s);
  s->kind = kind;
  s->n_steps = n_steps;
  s->n_elems = n_elems;
  s->prev_sigma = 1.0f;
  s->prev2_sigma = 1.0f;
}

int ec_rf_sampler_alloc_cpu(ec_rf_sampler_t *s, ec_rf_sampler_kind_t kind, int n_steps, size_t n_elems) {
  if (!s || n_elems == 0) return -1;
  ec_rf_sampler_init(s, kind, n_steps, n_elems);
  if (kind == EC_SAMPLER_DPMPP_2M || kind == EC_SAMPLER_UNIPC) {
    s->prev_h0 = (float *)calloc(n_elems, sizeof(float));
    if (!s->prev_h0) { ec_rf_sampler_free_cpu(s); return -1; }
  }
  if (kind == EC_SAMPLER_UNIPC) {
    s->prev_x  = (float *)calloc(n_elems, sizeof(float));
    s->prev_h1 = (float *)calloc(n_elems, sizeof(float));
    if (!s->prev_x || !s->prev_h1) { ec_rf_sampler_free_cpu(s); return -1; }
  }
  s->owns_host_bufs = 1;
  return 0;
}

void ec_rf_sampler_free_cpu(ec_rf_sampler_t *s) {
  if (!s) return;
  if (s->owns_host_bufs) {
    free(s->prev_x);
    free(s->prev_h0);
    free(s->prev_h1);
  }
  memset(s, 0, sizeof *s);
}

void ec_rf_sampler_reset(ec_rf_sampler_t *s) {
  if (!s) return;
  s->step_idx = 0;
  s->prev_sigma = 1.0f;
  s->prev2_sigma = 1.0f;
}

// Exact exponential-integrator moments for Rectified Flow ODE dx/dt = (x - x0(t))/t:
//   I_k(s, t) = t * integral_t^s ((tau - s)^k / tau^2) dtau   for k = 0, 1, 2.
// Non-singular everywhere on [0, 1], including exact boundary t = 0 (I0=1, I1=-s, I2=s^2).
static void rf_exp_moments(double s, double t, double *I0, double *I1, double *I2) {
  if (s <= 1e-12) {
    *I0 = 1.0; *I1 = 0.0; *I2 = 0.0;
    return;
  }
  double h = s - t;
  double a = h / s;
  *I0 = 1.0 - t / s;
  if (fabs(a) < 1e-3) {
    *I1 = -(h * h / (2.0 * s)) * (1.0 + a / 3.0 + a * a / 6.0 + a * a * a / 10.0);
    *I2 =  (h * h * h / (3.0 * s)) * (1.0 + 0.5 * a + 0.3 * a * a + a * a * a / 5.0);
  } else {
    double tl = (t > 1e-12 && s > t) ? (t * log(s / t)) : 0.0;
    *I1 = tl - h;
    *I2 = s * s - t * t - 2.0 * s * tl;
  }
}

// 2-node exact exponential quadrature weights on [t, s] centered at s for (s0, s1)
static int rf_exp_weights2(double s, double t, double s0, double s1, float *w0, float *w1) {
  double d = s0 - s1;
  if (fabs(d) < 1e-9) return -1;
  double I0, I1, I2;
  rf_exp_moments(s, t, &I0, &I1, &I2);
  double u0 = s0 - s, u1 = s1 - s;
  double k0 = (I1 - u1 * I0) / (u0 - u1);
  double k1 = I0 - k0;
  *w0 = (float)k0;
  *w1 = (float)k1;
  return 0;
}

// 3-node exact exponential quadrature weights on [t, s] centered at s for (s0, s1, s2)
static int rf_exp_weights3(double s, double t, double s0, double s1, double s2,
                           float *w0, float *w1, float *w2) {
  double u0 = s0 - s, u1 = s1 - s, u2 = s2 - s;
  double d0 = (u0 - u1) * (u0 - u2);
  double d1 = (u1 - u0) * (u1 - u2);
  if (fabs(d0) < 1e-12 || fabs(d1) < 1e-12) return -1;
  double I0, I1, I2;
  rf_exp_moments(s, t, &I0, &I1, &I2);
  double k0 = (I2 - (u1 + u2) * I1 + (u1 * u2) * I0) / d0;
  double k1 = (I2 - (u0 + u2) * I1 + (u0 * u2) * I0) / d1;
  double k2 = I0 - k0 - k1;
  *w0 = (float)k0;
  *w1 = (float)k1;
  *w2 = (float)k2;
  return 0;
}

// Final-step (t = 0) Rectified-Flow exact extrapolation exploiting the universal identity
// dx0/dt(0) == 0 for smooth RF trajectories x(t) = (1-t)g(t) + t*eps:
//   2-point basis {1, t^2}:      x0(0) = w0*y0 + w1*y1
//   3-point basis {1, t^2, t^3}: x0(0) = w0*y0 + w1*y1 + w2*y2
static int rf_final_weights2(double s0, double s1, float *w0, float *w1) {
  double d = s1 * s1 - s0 * s0;
  if (d <= 1e-12) return -1;
  double k1 = -(s0 * s0) / d;
  if (k1 < -1.0) k1 = -1.0;
  *w1 = (float)k1;
  *w0 = (float)(1.0 - k1);
  return 0;
}

static int rf_final_weights3(double s0, double s1, double s2, float *w0, float *w1, float *w2) {
  if (s2 > 0.45) return -1; // keep 3-point final extrapolation strictly in low-noise regime (avoids Runge overshoot on shifted schedules)
  double q0 = s0 * s0, q1 = s1 * s1, q2 = s2 * s2;
  double m0 =  q1 * q2 * (s2 - s1);
  double m1 = -q0 * q2 * (s2 - s0);
  double m2 =  q0 * q1 * (s1 - s0);
  double det = m0 + m1 + m2;
  if (fabs(det) <= 1e-15) return -1;
  double k0 = m0 / det, k1 = m1 / det, k2 = 1.0 - k0 - k1;
  if (fabs(k1) > 3.5 || fabs(k2) > 2.0) return -1;
  *w0 = (float)k0;
  *w1 = (float)k1;
  *w2 = (float)k2;
  return 0;
}

int ec_rf_plan_step(const ec_rf_sampler_t *s, float sigma_cur, float sigma_next, ec_rf_step_coeffs_t *out) {
  if (!s || !out) return -1;
  memset(out, 0, sizeof *out);
  out->sigma_cur = sigma_cur;
  const float ds = sigma_next - sigma_cur;

  if (s->kind == EC_SAMPLER_EULER) {
    out->mode = 1;
    out->b_0 = ds;
    return 0;
  }

  if (s->kind == EC_SAMPLER_DPMPP_2M) {
    out->mode = 0;
    out->save_x0 = 1;
    float a_x = (sigma_cur > 1e-7f) ? (sigma_next / sigma_cur) : 0.0f;
    float c0 = 1.0f - a_x;
    out->a_x = a_x;
    out->b_0 = c0;
    out->b_1 = 0.0f;

    if (s->step_idx >= 1 && s->prev_sigma > sigma_cur + 1e-6f && sigma_cur > sigma_next + 1e-7f) {
      float w0 = c0, w1 = 0.0f;
      if (sigma_next <= 1e-5f) {
        if (rf_final_weights2((double)sigma_cur, (double)s->prev_sigma, &w0, &w1) == 0) {
          out->b_0 = w0;
          out->b_1 = w1;
        }
      } else if (rf_exp_weights2((double)sigma_cur, (double)sigma_next,
                                 (double)sigma_cur, (double)s->prev_sigma, &w0, &w1) == 0) {
        if (fabsf(w1) <= 1.5f * fabsf(c0)) {
          out->b_0 = w0;
          out->b_1 = w1;
        }
      }
    }
    return 0;
  }

  if (s->kind == EC_SAMPLER_UNIPC) {
    // True Exponential-Integrator UniPC (Zhao et al. 2023) in x0-space:
    // Integrates stiff linear part x/t analytically (unconditionally stable as t -> 0 on all schedules!)
    out->mode = 2;
    out->save_x0 = 1;
    out->a_x  = (sigma_cur > 1e-7f) ? (sigma_next / sigma_cur) : 0.0f;
    out->a_xc = (s->prev_sigma > 1e-7f) ? (sigma_cur / s->prev_sigma) : 0.0f;
    if (s->step_idx == 0) {
      out->has_corr = 0;
      out->b_0 = 1.0f - out->a_x;
      return 0;
    }

    out->has_corr = 1;
    // Default to 2nd-order exponential UniC-2 / UniP-2
    if (rf_exp_weights2((double)s->prev_sigma, (double)sigma_cur,
                        (double)sigma_cur, (double)s->prev_sigma, &out->c_0, &out->c_1) != 0) {
      out->c_0 = 1.0f - out->a_xc; out->c_1 = 0.0f;
    }
    out->c_2 = 0.0f;
    if (sigma_next <= 1e-5f) {
      if (rf_final_weights2((double)sigma_cur, (double)s->prev_sigma, &out->b_0, &out->b_1) != 0) {
        out->b_0 = 1.0f - out->a_x; out->b_1 = 0.0f;
      }
    } else if (rf_exp_weights2((double)sigma_cur, (double)sigma_next,
                               (double)sigma_cur, (double)s->prev_sigma, &out->b_0, &out->b_1) != 0) {
      out->b_0 = 1.0f - out->a_x; out->b_1 = 0.0f;
    }
    out->b_2 = 0.0f;

    // Upgrade to 3rd-order non-uniform exponential UniC-3 / UniP-3 when 2 prior x0 states exist
    if (s->step_idx >= 2) {
      float c0, c1, c2, b0, b1, b2;
      int ok_c = (rf_exp_weights3((double)s->prev_sigma, (double)sigma_cur,
                                  (double)sigma_cur, (double)s->prev_sigma, (double)s->prev2_sigma,
                                  &c0, &c1, &c2) == 0);
      float i0_c = 1.0f - out->a_xc;
      if (ok_c && fabsf(c2) <= 2.5f * fabsf(i0_c) + 1e-4f) {
        out->c_0 = c0; out->c_1 = c1; out->c_2 = c2;
      }
      if (sigma_next <= 1e-5f) {
        if (rf_final_weights3((double)sigma_cur, (double)s->prev_sigma, (double)s->prev2_sigma,
                              &b0, &b1, &b2) == 0) {
          out->b_0 = b0; out->b_1 = b1; out->b_2 = b2;
        }
      } else {
        int ok_p = (rf_exp_weights3((double)sigma_cur, (double)sigma_next,
                                    (double)sigma_cur, (double)s->prev_sigma, (double)s->prev2_sigma,
                                    &b0, &b1, &b2) == 0);
        float i0_p = 1.0f - out->a_x;
        if (ok_p && fabsf(b2) <= 4.0f * fabsf(i0_p) + 1e-4f) {
          out->b_0 = b0; out->b_1 = b1; out->b_2 = b2;
        }
      }
    }
    return 0;
  }

  return -1;
}

void ec_rf_sampler_advance(ec_rf_sampler_t *s, float sigma_cur) {
  if (!s) return;
  s->prev2_sigma = s->prev_sigma;
  s->prev_sigma = sigma_cur;
  s->step_idx++;
}

int ec_rf_sampler_step_cpu(
    ec_rf_sampler_t *s, float *x_inout, const float *v_pred, float sigma_cur, float sigma_next) {
  if (!s || !x_inout || !v_pred || s->n_elems == 0) return -1;
  ec_rf_step_coeffs_t c;
  if (ec_rf_plan_step(s, sigma_cur, sigma_next, &c) != 0) return -1;

  const size_t n = s->n_elems;
  if (c.mode == 1) {
    for (size_t i = 0; i < n; i++) {
      x_inout[i] = x_inout[i] + c.b_0 * v_pred[i];
    }
  } else if (c.mode == 0) {
    if (!s->prev_h0) return -1;
    for (size_t i = 0; i < n; i++) {
      float xi = x_inout[i];
      float x0 = xi - c.sigma_cur * v_pred[i];
      float h0 = s->prev_h0[i];
      x_inout[i] = c.a_x * xi + c.b_0 * x0 + c.b_1 * h0;
      s->prev_h0[i] = x0;
    }
  } else if (c.mode == 2) {
    if (!s->prev_x || !s->prev_h0 || !s->prev_h1) return -1;
    for (size_t i = 0; i < n; i++) {
      float xi = x_inout[i];
      float x0 = xi - c.sigma_cur * v_pred[i];
      float h0 = s->prev_h0[i];
      float h1 = s->prev_h1[i];
      float x_corr = c.has_corr
                         ? (c.a_xc * s->prev_x[i] + c.c_0 * x0 + c.c_1 * h0 + c.c_2 * h1)
                         : xi;
      x_inout[i] = c.a_x * x_corr + c.b_0 * x0 + c.b_1 * h0 + c.b_2 * h1;
      s->prev_x[i]  = x_corr;
      s->prev_h1[i] = h0;
      s->prev_h0[i] = x0;
    }
  } else {
    return -1;
  }

  ec_rf_sampler_advance(s, sigma_cur);
  return 0;
}

// ===========================================================================
// Wave 5: TaylorSeer 2nd-Order Feature Extrapolation Cache Planner
// ===========================================================================
void ec_taylorseer_init(
    ec_taylorseer_t *ts, int enabled, int order, int n_steps,
    int warmup_steps, int cooldown_steps, int interval) {
  if (!ts) return;
  memset(ts, 0, sizeof *ts);
  ts->enabled = enabled ? 1 : 0;
  ts->order = (order < 0) ? 0 : (order > 2 ? 2 : order);
  ts->n_steps = n_steps > 0 ? n_steps : 1;
  ts->warmup_steps = warmup_steps > 0 ? warmup_steps : (ts->order + 1);
  ts->cooldown_steps = cooldown_steps >= 0 ? cooldown_steps : 1;
  ts->interval = interval >= 2 ? interval : 3;
}

int ec_taylorseer_plan(
    ec_taylorseer_t *ts, int step, float tau_cur,
    float *out_w0, float *out_w1, float *out_w2) {
  if (out_w0) *out_w0 = 1.0f;
  if (out_w1) *out_w1 = 0.0f;
  if (out_w2) *out_w2 = 0.0f;
  if (!ts || !ts->enabled) return 0;

  // Always compute warmup, final cooldown, or when interval budget is reached
  if (step < ts->warmup_steps ||
      step >= ts->n_steps - ts->cooldown_steps ||
      ts->n_anchors <= 0 ||
      (ts->steps_since_eval + 1) >= ts->interval) {
    return 0;
  }

  double w0 = 1.0, w1 = 0.0, w2 = 0.0;
  const int eff_order = (ts->order < ts->n_anchors - 1) ? ts->order : (ts->n_anchors - 1);
  const double tau = (double)tau_cur;
  const double t0 = (double)ts->anchor_tau[0];

  if (eff_order == 1) {
    const double t1 = (double)ts->anchor_tau[1];
    const double d = t1 - t0;
    if (fabs(d) > 1e-7) {
      w1 = (tau - t0) / d;
      if (w1 > 3.0) w1 = 3.0;
      if (w1 < -3.0) w1 = -3.0;
      w0 = 1.0 - w1;
    }
  } else if (eff_order >= 2) {
    const double t1 = (double)ts->anchor_tau[1];
    const double t2 = (double)ts->anchor_tau[2];
    const double d0 = (t0 - t1) * (t0 - t2);
    const double d1 = (t1 - t0) * (t1 - t2);
    const double d2 = (t2 - t0) * (t2 - t1);
    if (fabs(d0) > 1e-10 && fabs(d1) > 1e-10 && fabs(d2) > 1e-10) {
      double q0 = ((tau - t1) * (tau - t2)) / d0;
      double q1 = ((tau - t0) * (tau - t2)) / d1;
      double q2 = ((tau - t0) * (tau - t1)) / d2;
      // Smoothly damp extreme 2nd-order curvature overshoot on steep shifted schedules
      if (fabs(q2) > 2.5) {
        double alpha = 2.5 / fabs(q2);
        double l1 = (fabs(t1 - t0) > 1e-7) ? ((tau - t0) / (t1 - t0)) : 0.0;
        if (l1 > 3.0) l1 = 3.0;
        if (l1 < -3.0) l1 = -3.0;
        double l0 = 1.0 - l1;
        q0 = (1.0 - alpha) * l0 + alpha * q0;
        q1 = (1.0 - alpha) * l1 + alpha * q1;
        q2 = alpha * q2;
      }
      w0 = q0;
      w1 = q1;
      w2 = q2;
    } else if (fabs(t1 - t0) > 1e-7) {
      w1 = (tau - t0) / (t1 - t0);
      if (w1 > 3.0) w1 = 3.0;
      if (w1 < -3.0) w1 = -3.0;
      w0 = 1.0 - w1;
    }
  }

  if (out_w0) *out_w0 = (float)w0;
  if (out_w1) *out_w1 = (float)w1;
  if (out_w2) *out_w2 = (float)w2;
  ts->steps_since_eval++;
  ts->skipped_count++;
  return 1;
}

void ec_taylorseer_record(ec_taylorseer_t *ts, float tau_cur) {
  if (!ts) return;
  ts->anchor_tau[2] = ts->anchor_tau[1];
  ts->anchor_tau[1] = ts->anchor_tau[0];
  ts->anchor_tau[0] = tau_cur;
  if (ts->n_anchors < 3) ts->n_anchors++;
  ts->steps_since_eval = 0;
  ts->computed_count++;
}
