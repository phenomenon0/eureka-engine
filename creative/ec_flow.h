// ec_flow.h — Compiled Content-Addressed ComfyUI-Compatible DAG Engine ("Eureka Flow")
// Parses standard ComfyUI prompt JSON workflows into a statically scheduled,
// VRAM-liveness-planned, content-addressed native execution graph. Zero Python.

#pragma once

#include "ec_types.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EC_FLOW_MAX_NODES   128
#define EC_FLOW_MAX_INPUTS  24
#define EC_FLOW_MAX_CACHE   256

typedef enum {
  EC_VAL_NONE   = 0,
  EC_VAL_LINK   = 1,  // ["node_id", slot_idx]
  EC_VAL_STRING = 2,
  EC_VAL_NUMBER = 3,
} ec_val_kind_t;

typedef struct {
  char          key[48];
  ec_val_kind_t kind;
  char          str_val[1024]; // or link target node id
  double        num_val;
  int32_t       link_slot;
  int32_t       link_node_idx; // resolved during compile (-1 if scalar)
} ec_flow_input_t;

typedef struct {
  char            id[32];
  char            class_type[64];
  ec_flow_input_t inputs[EC_FLOW_MAX_INPUTS];
  int32_t         n_inputs;
  uint64_t        merkle_hash;      // content-addressed execution identity (canonical key-sorted)
  char            merkle_cid[65];   // canonical 64-hex SHA-256 node identity (Cowrie SHA-NI)
  int32_t         last_consumer;    // topo step after which this output can be evicted from VRAM
} ec_flow_node_t;

typedef struct {
  uint64_t hash;
  uint64_t result_tag;   // payload checksum / handle id
  void    *payload;      // owned or referenced typed artifact
  size_t   payload_bytes;
} ec_flow_cache_entry_t;

typedef struct ec_flow_graph ec_flow_graph_t;

// Node executor callback: executes node using upstream cached outputs, writes result_tag.
typedef int (*ec_node_exec_fn)(
    const ec_flow_graph_t *g, int32_t node_idx,
    const ec_flow_cache_entry_t *upstream_vals[], int32_t n_upstream,
    ec_flow_cache_entry_t *out_entry, void *user_ctx);

struct ec_flow_graph {
  ec_flow_node_t        nodes[EC_FLOW_MAX_NODES];
  int32_t               n_nodes;
  int32_t               topo_order[EC_FLOW_MAX_NODES];
  int32_t               compiled;
  ec_flow_cache_entry_t cache[EC_FLOW_MAX_CACHE];
  int32_t               n_cache;
  // Telemetry from most recent execute()
  int32_t               last_executed;
  int32_t               last_cache_hits;
  int32_t               last_evictions;
};

void ec_flow_init(ec_flow_graph_t *g);
void ec_flow_free(ec_flow_graph_t *g);

// Parses ComfyUI prompt JSON: { "1": { "class_type": "...", "inputs": { ... } }, ... }
int ec_flow_parse_comfy_json(ec_flow_graph_t *g, const char *json, char *err, size_t err_cap);

// Mutates a scalar string or numeric input of a node (for testing surgical dirty invalidation)
int ec_flow_set_input_num(ec_flow_graph_t *g, const char *node_id, const char *key, double val);
int ec_flow_set_input_str(ec_flow_graph_t *g, const char *node_id, const char *key, const char *val);

// Topological sort + cycle check + static VRAM liveness planner + Merkle hash computation
int ec_flow_compile(ec_flow_graph_t *g, char *err, size_t err_cap);

// Live per-node DAG execution hook ("cached", "start", "done"); return non-zero to cancel
typedef int (*ec_flow_node_event_fn)(
    const ec_flow_graph_t *g, int32_t step, int32_t total_steps, int32_t node_idx,
    const char *status, const ec_flow_cache_entry_t *entry, double node_ms, void *user_ctx);

// Executes only cache-missed (dirty) nodes in topological order; skips content-addressed hits
int ec_flow_execute(ec_flow_graph_t *g, ec_node_exec_fn exec_fn, void *user_ctx, char *err, size_t err_cap);
int ec_flow_execute_ex(
    ec_flow_graph_t *g, ec_node_exec_fn exec_fn, ec_flow_node_event_fn event_fn,
    void *user_ctx, char *err, size_t err_cap);
void ec_flow_clear_cache(ec_flow_graph_t *g);

// Injects a verified persistent cache payload (e.g. from Cowrie StatePage on disk) into RAM cache.
int ec_flow_preload_cache_entry(
    ec_flow_graph_t *g, uint64_t hash, uint64_t result_tag,
    const void *payload, size_t payload_bytes);
int ec_flow_cache_has(const ec_flow_graph_t *g, uint64_t hash);

// Helper lookups
const ec_flow_input_t *ec_flow_get_input(const ec_flow_node_t *n, const char *key);

// ===========================================================================
// Wave 2: High-Order Rectified-Flow ODE Samplers & Time-Shift Schedules
// (FLUX.1 / FLUX.2 / SD3.5 / Wan 2.2 / LTX-2.3 / Qwen-Image / Sana)
//   - DPM-Solver++ 2M (log-SNR exponential integrator + exact boundary)
//   - UniPC (2nd/3rd-order Unified Predictor-Corrector, zero extra NFE!)
//   - Dynamic Resolution Time-Shift & Logit-Normal schedules
// ===========================================================================
typedef enum {
  EC_SCHED_LINEAR       = 0, // uniform sigma_k = 1 - k/N
  EC_SCHED_SHIFTED      = 1, // rational shift: s*u / (1 + (s - 1)*u)
  EC_SCHED_EXP_DYNAMIC  = 2, // FLUX/Qwen dynamic-res shift: exp(mu) / (exp(mu) + (1/u - 1))
  EC_SCHED_LOGIT_NORMAL = 3, // logit-normal quantile schedule: sigmoid(mu + std * Phi^-1(u))
} ec_rf_sched_kind_t;

typedef enum {
  EC_SAMPLER_EULER    = 0, // 1st-order Rectified Flow Euler
  EC_SAMPLER_DPMPP_2M = 1, // 2nd-order multistep DPM-Solver++ 2M
  EC_SAMPLER_UNIPC    = 2, // 2nd/3rd-order Unified Predictor-Corrector (0 extra NFE)
} ec_rf_sampler_kind_t;

typedef struct {
  int   mode;       // 0=DPM-x0, 1=Euler/v-space, 2=UniPC exponential predictor-corrector
  int   has_corr;   // 1 if UniC corrector uses prev_x, 0 on step 0
  int   save_x0;    // 1 to store x0_cur into prev_h0, 0 to store v into prev_h0
  float sigma_cur;
  float a_x;
  float a_xc;       // UniC exponential decay sigma_cur / prev_sigma
  float b_0, b_1, b_2;
  float c_0, c_1, c_2;
} ec_rf_step_coeffs_t;

typedef struct {
  ec_rf_sampler_kind_t kind;
  int                  step_idx;
  int                  n_steps;
  float                prev_sigma;
  float                prev2_sigma;
  float               *prev_x;   // [n_elems] UniPC corrected state x_{i-1}^c (host or device)
  float               *prev_h0;  // [n_elems] prev x0 (DPM++) or prev v (UniPC)
  float               *prev_h1;  // [n_elems] prev2 v (UniPC-3)
  size_t               n_elems;
  int                  owns_host_bufs;
} ec_rf_sampler_t;

const char *ec_rf_sched_name(ec_rf_sched_kind_t kind);
const char *ec_rf_sampler_name(ec_rf_sampler_kind_t kind);

// Dynamic resolution time-shift mu (FLUX.1 / FLUX.2 / Qwen-Image linear seq-len interpolation).
// Typical defaults: patch_stride=16, base_shift=0.5f, max_shift=1.15f, base_seq=256, max_seq=4096.
float ec_rf_dynamic_shift(
    int width, int height, int patch_stride,
    float base_shift, float max_shift, int base_seq, int max_seq);

// Writes (n_steps + 1) strictly decreasing sigmas in [1.0, 0.0] with exact endpoints 1.0 -> 0.0.
int ec_rf_build_schedule(
    int n_steps, ec_rf_sched_kind_t kind, float shift_or_mu, float logit_std, float *out_sigmas);

// Initializes sampler state (does NOT allocate buffers; attach device buffers or call alloc_cpu).
void ec_rf_sampler_init(ec_rf_sampler_t *s, ec_rf_sampler_kind_t kind, int n_steps, size_t n_elems);
int  ec_rf_sampler_alloc_cpu(ec_rf_sampler_t *s, ec_rf_sampler_kind_t kind, int n_steps, size_t n_elems);
void ec_rf_sampler_free_cpu(ec_rf_sampler_t *s);
void ec_rf_sampler_reset(ec_rf_sampler_t *s);

// Pure scalar coefficient planner shared identically by CPU (ec_flow.c) and GPU (ec_dit.cu).
int  ec_rf_plan_step(const ec_rf_sampler_t *s, float sigma_cur, float sigma_next, ec_rf_step_coeffs_t *out);
void ec_rf_sampler_advance(ec_rf_sampler_t *s, float sigma_cur);

// Pure C11 reference step: updates x_inout[0..n_elems-1] in-place given velocity v_pred and advances state.
int ec_rf_sampler_step_cpu(
    ec_rf_sampler_t *s, float *x_inout, const float *v_pred, float sigma_cur, float sigma_next);

// ===========================================================================
// Wave 5: TaylorSeer 2nd-Order Feature Extrapolation Cache Planner
//   Forecasts DiT velocity across skipped steps via 2nd-order Lagrange/Taylor
//   divided differences on the last 3 computed anchors (F0, F1, F2).
// ===========================================================================
typedef struct {
  int   enabled;
  int   order;            // 0 = TeaCache reuse, 1 = linear, 2 = 2nd-order TaylorSeer
  int   n_steps;
  int   warmup_steps;     // exact compute first N steps (default 3 for order=2)
  int   cooldown_steps;   // exact compute final N steps (default 1)
  int   interval;         // compute every `interval` steps (e.g. 3 or 4)
  int   steps_since_eval;
  int   n_anchors;        // 0..3 valid anchors recorded
  float anchor_tau[3];    // [0]=most recent, [1]=prev, [2]=prev2
  int   computed_count;
  int   skipped_count;
} ec_taylorseer_t;

void ec_taylorseer_init(
    ec_taylorseer_t *ts, int enabled, int order, int n_steps,
    int warmup_steps, int cooldown_steps, int interval);

// Returns 1 if `step` should skip DiT eval and forecast v = w0*F0 + w1*F1 + w2*F2,
// or 0 if `step` must run full DiT eval (then call ec_taylorseer_record(ts, tau_cur)).
int ec_taylorseer_plan(
    ec_taylorseer_t *ts, int step, float tau_cur,
    float *out_w0, float *out_w1, float *out_w2);

void ec_taylorseer_record(ec_taylorseer_t *ts, float tau_cur);

#ifdef __cplusplus
}
#endif
