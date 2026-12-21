// Local Gemma-4 26B-A4B qualification. Build and retain run artifacts in scratch.
// The collector records evidence even when a quality or latency gate misses.
#include <inttypes.h>
#include "llb_gemma4.h"

enum { N_SW = 10000, WARMUP = 500, PARENT = 1500, CHILD = 1564,
       N_SEQ = 6, STEPS = 400, GLOBALS = 5, LONG_PREFIX = 1200, SHORT_PREFIX = 19 };
#define CHECK(expr) do { if (!(expr)) { \
  fprintf(stderr, "%s:%d: %s failed\n", __func__, __LINE__, #expr); goto cleanup; \
} } while (0)
#define CUDA_OK(expr) CHECK((expr) == CUDA_SUCCESS)

static const char* boolean(int x) { return x ? "true" : "false"; }

static const char* const domains[N_SEQ] = {
  "code", "math", "prose", "json_tools", "long_context", "scientific_reasoning"
};

// Original passages, truncated in token space. Never pad a short passage with synthetic IDs.
static const char* const passages[N_SEQ] = {
  "// Reduce a ragged batch. The last warp can include lanes past the end of x.\n"
  "#include <cuda_runtime.h>\n#include <stdint.h>\n"
  "__global__ void sum_rows(const float *x, const int *offsets, float *out, int rows) {\n"
  "    int row = blockIdx.x;\n    if (row >= rows) return;\n"
  "    __shared__ float scratch[256];\n"
  "    int lane = threadIdx.x;\n    float value = 0.0f;\n"
  "    for (int i = offsets[row] + lane; i < offsets[row + 1]; i += blockDim.x)\n"
  "        value += x[i];\n    scratch[lane] = value;\n    __syncthreads();\n"
  "    for (int stride = blockDim.x / 2; stride; stride >>= 1) {\n"
  "        if (lane < stride) scratch[lane] += scratch[lane + stride];\n"
  "        __syncthreads();\n    }\n"
  "    if (lane == 0) out[row] = scratch[0];\n}\n"
  "extern \"C\" int launch(float *x, int *offsets, float *out, int rows, cudaStream_t stream) {\n"
  "    if (!rows) return 0;\n    sum_rows<<<rows, 256, 0, stream>>>(x, offsets, out, rows);\n"
  "    return (int)cudaGetLastError();\n}\n"
  "# Python integration test, including empty and nonaligned rows\n"
  "import numpy as np\nimport cupy as cp\nfrom kernels import reduce_rows\n\n"
  "def test_offsets():\n    rng = np.random.default_rng(42)\n"
  "    sizes = np.array([0, 1, 255, 256, 257, 1025, 0], dtype=np.int32)\n"
  "    offsets = np.concatenate(([0], sizes.cumsum())).astype(np.int32)\n"
  "    data = rng.standard_normal(offsets[-1], dtype=np.float32)\n"
  "    expected = [data[a:b].sum(dtype=np.float64) for a, b in zip(offsets, offsets[1:])]\n"
  "    with cp.cuda.Stream(non_blocking=True) as stream:\n"
  "        result = reduce_rows(cp.asarray(data), cp.asarray(offsets))\n"
  "        np.testing.assert_allclose(result.get(stream=stream), expected, atol=1e-5)\n",

  "Consider the Gaussian integral Z(A,b) over R^n with exponent -x^T A x / 2 + b^T x. "
  "Suppose A is symmetric and positive definite. By the spectral theorem A = Q Lambda Q^T, "
  "where Q^T Q = I and lambda_i > 0. Introduce y = Q^T (x - A^{-1} b). "
  "This affine change of variables has absolute Jacobian determinant one. Completing the square gives\n"
  "  x^T A x - 2 b^T x = sum_{i=1}^n lambda_i y_i^2 - b^T A^{-1} b.\n"
  "Each resulting integral is sqrt(2 pi / lambda_i). Their product yields\n"
  "  log Z = n log(2 pi)/2 - log det(A)/2 + b^T A^{-1} b / 2.\n"
  "To justify differentiation with respect to b, restrict b to a compact ball of radius R. "
  "For any component of the first two derivatives the absolute value of the integrand is bounded by "
  "(1 + ||x||^2) exp(-lambda_min ||x||^2 / 2 + R ||x||), an integrable function. "
  "Dominated convergence therefore identifies grad_b log Z with E[X] = A^{-1} b. "
  "Applying the quotient rule once more gives Hess_b log Z = E[XX^T] - E[X]E[X]^T = A^{-1}. "
  "Now perturb A along a symmetric matrix H. Differentiating A A^{-1} = I gives "
  "D(A^{-1})[H] = -A^{-1} H A^{-1}. Jacobi's identity gives D log det(A)[H] = tr(A^{-1} H). "
  "Thus the directional derivative of log Z equals -tr(H E[XX^T])/2. "
  "For H = u u^T this becomes -E[(u^T X)^2]/2, so its sign is nonpositive even when b is nonzero. "
  "As a consistency check, let b vanish and choose H=A. Scaling the precision rescales the volume "
  "element by (1+t)^{-n/2}, whose logarithmic derivative at t=0 is -n/2.",

  "The first trace from the storage service showed that reads were fast whenever a single client "
  "owned the queue. Adding writers doubled the time spent waiting for each read, even at a modest "
  "fraction of the disk bandwidth. The team initially suspected a slow flash controller. Moving "
  "the index to a separate drive changed throughput but left the worst pauses intact. A profile of "
  "the submission thread gave a better clue. It spent most of its time holding a mutex while "
  "constructing a batch of updates to the shared page map. Every request for a cached page needed "
  "that same mutex to resolve its address.\n\n"
  "A useful way to reason about this design is to follow the lifetime of a page. At publication "
  "time the page contains a complete record and a checksum. Readers have no reason to modify either "
  "field. The writer could publish a new root pointer after constructing the next generation in "
  "private. A reader that acquired the previous root would still see a consistent tree. The price "
  "is a more complicated rule for deciding when the old pages can be reclaimed. Reference counting "
  "adds traffic on precisely the cache line that is already shared by every core. An epoch scheme "
  "lets each reader announce its generation in a separate slot and amortizes the scan over a batch "
  "of retired pages. A stalled reader can pin many generations, so the memory budget must account "
  "for the longest allowed request and the maximum rate of page replacement.\n\n"
  "We tested that prediction by pausing one reader for two seconds and tracing the free list. "
  "The list shrank by roughly the number of pages written during the pause and recovered as soon "
  "as the reader left its epoch. When the same experiment ran during a checkpoint, recovery took "
  "longer because the snapshot held an independent reference to the original root. This distinction "
  "matters for operations. A server can appear idle while the checkpoint is keeping a large working "
  "set alive. Exposing the age of the oldest generation alongside the queue depth makes that case "
  "visible. It also lets an operator bound the cost of adding another reader before changing the "
  "compaction schedule. Finally we replayed the original workload with identical arrival times and "
  "measured the distribution of queueing delays separately from service time at the device.",

  "{\"role\":\"system\",\"tools\":[{\"name\":\"run\",\"description\":\"Invoke a local build tool\","
  "\"parameters\":{\"type\":\"object\",\"properties\":{\"argv\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},"
  "\"cwd\":{\"type\":\"string\"},\"timeout_s\":{\"type\":\"integer\",\"minimum\":1}},"
  "\"required\":[\"argv\",\"cwd\"],\"additionalProperties\":false}}]}\n"
  "{\"role\":\"user\",\"content\":\"Find the failing parser test and explain the expected record count.\"}\n"
  "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_01\",\"name\":\"run\","
  "\"arguments\":{\"argv\":[\"pytest\",\"-q\",\"tests/test_rows.py\"],\"cwd\":\"/project\",\"timeout_s\":30}}]}\n"
  "{\"role\":\"tool\",\"tool_call_id\":\"call_01\",\"exit_code\":1,\"stdout\":\"F...\\n"
  "FAILED tests/test_rows.py::test_blank_line - assert 3 == 2\\n1 failed, 3 passed in 0.08s\"}\n"
  "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_02\",\"name\":\"run\",\"arguments\":"
  "{\"argv\":[\"cat\",\"tests/fixtures/rows.csv\"],\"cwd\":\"/project\"}},{\"id\":\"call_03\",\"name\":\"run\","
  "\"arguments\":{\"argv\":[\"rg\",\"-n\",\"read_rows|split\",\"src/rows.py\"],\"cwd\":\"/project\"}}]}\n"
  "{\"role\":\"tool\",\"tool_call_id\":\"call_02\",\"exit_code\":0,\"stdout\":\"key,value\\nred,12\\n\\nblue,9\\n\"}\n"
  "{\"role\":\"tool\",\"tool_call_id\":\"call_03\",\"exit_code\":0,\"stdout\":\"8:def read_rows(src):\\n"
  "10:    return [line.split(',') for line in src.read().splitlines()[1:]]\"}\n"
  "{\"role\":\"assistant\",\"content\":\"The header is removed correctly. The blank line produces a third "
  "row containing an empty string. Filter empty lines before splitting the remaining rows.\"}\n"
  "{\"role\":\"user\",\"content\":\"Add a regression check for quoted empty cells and rerun the suite.\"}\n"
  "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_04\",\"name\":\"run\",\"arguments\":"
  "{\"argv\":[\"python\",\"-m\",\"pytest\",\"--collect-only\"],\"cwd\":\"/project\"}}]}\n",

  "Field notebook, estuary survey. The red reference buoy marks station H17. Readings are indexed "
  "by time since local midnight. Water level is in millimeters above the survey datum. Conductivity "
  "is in millisiemens per centimeter. A hand gauge was read independently on each visit. "
  "The two loggers shared a clock until noon when the crew replaced a cable. Retain all raw readings "
  "during the comparison, including the observations flagged for review.\n",

  "Why does a small metal sphere take longer to reach thermal equilibrium in still air than in "
  "stirred water at the same initial temperature? Begin with the energy balance. If the internal "
  "temperature is approximately uniform, the rate of energy loss is h A (T - T_b), where A is "
  "the exposed area, h is the heat transfer coefficient and T_b is the temperature of the bath. "
  "The heat stored per degree is rho V c_p. With a bath large enough to keep T_b fixed, the excess "
  "temperature must obey d(T-T_b)/dt = -h A (T-T_b)/(rho V c_p). Integration gives an exponential "
  "with time constant tau = rho c_p r / (3 h) for a sphere of radius r. Stirring brings fresh water "
  "into contact with the surface, reducing the thickness of the thermal boundary layer. The larger h "
  "shortens the time constant, even though the thermal capacity of the sphere is unchanged.\n"
  "The uniform temperature assumption has a quantitative test. Compare the resistance to conduction "
  "across the sphere with the resistance to convection at its surface. Their ratio scales with the "
  "Biot number Bi = h (V/A) / k, where k is the thermal conductivity of the solid. As h grows, the "
  "surface can cool appreciably before energy from the center reaches it. A thermocouple placed at "
  "the center then reports a delay that a single exponential cannot describe. To separate this "
  "effect from lag in the instrument, repeat the measurement with spheres of two different radii. "
  "The time for diffusion through the interior scales as r squared, while the lumped prediction "
  "is linear in r if h is held constant. In practice the flow changes around a smaller sphere, so "
  "the dependence of h on geometry must be estimated independently. An alternative is to measure "
  "both center and surface temperatures on the same object. A persistent gradient supports the "
  "diffusion explanation. A common delay observed even when the two readings agree suggests an "
  "instrument response that can be checked by calibrating each sensor separately in the bath. "
  "If the water temperature drifts during calibration, use a second reference thermometer to "
  "record the full time course and estimate the sensor delay relative to that trace."
};

static int build_ids(const G4Runtime* rt, int seq, int32_t* ids, int n) {
  const char* src = passages[seq];
  char log[16384];
  if (seq == 4) {
    int used = snprintf(log, sizeof log, "%s", src);
    for (int i = 0; i < 96; i++) {
      if (used < 0 || (size_t)used >= sizeof log) return -1;
      int level = 2110 + (int)(318 * cos(i * 0.127));
      int len = snprintf(log + used, sizeof log - (size_t)used,
                         "%02d:%02d H17 tide=%d gauge=%d conductivity=%.2f wind=%s flag=%s\n",
                         i / 4, i % 4 * 15, level + (i >= 48 ? 14 : 0), level + i % 5 - 2,
                         22.1 + 3.7 * sin(i * 0.13), i < 36 ? "NE" : "SW", i % 17 ? "ok" : "review");
      if (len < 0 || (size_t)len >= sizeof log - (size_t)used) return -1;
      used += len;
    }
    src = log;
  }
  return g4_tok_encode(&rt->meta.tok, src, 0, ids, n) == n ? 0 : -1;
}


static int read_pos(const G4Runtime* rt, int* pos) {
  return cuStreamSynchronize(rt->gc.stream) == CUDA_SUCCESS &&
         cuMemcpyDtoH(pos, rt->d_pos, sizeof *pos) == CUDA_SUCCESS;
}

static int verify_dev_frame(const G4Runtime* rt, int exp_pos, int exp_fid, int exp_gen) {
  int dpos = -1, meta[4] = {0};
  uint64_t bank = 0;
  return cuStreamSynchronize(rt->gc.stream) == CUDA_SUCCESS &&
         cuMemcpyDtoH(&dpos, rt->d_pos, sizeof dpos) == CUDA_SUCCESS &&
         cuMemcpyDtoH(meta, rt->d_frame_meta, sizeof meta) == CUDA_SUCCESS &&
         cuMemcpyDtoH(&bank, rt->d_active_bank_ptr, sizeof bank) == CUDA_SUCCESS &&
         rt->pos == exp_pos && dpos == exp_pos &&
         meta[0] == exp_fid && meta[1] == exp_gen && meta[2] == exp_pos &&
         bank == (uint64_t)rt->d_swa_ring_k_ptrs;
}

// Both windows are contiguous at PARENT < C. Hash all layers and both K and V.
typedef struct { uint64_t global, swa; } KvHash;

static int hash_parent(const G4Runtime* rt, KvHash* h) {
  int rc = -1;
  char* buf = malloc((size_t)PARENT * 4096);
  CHECK(buf);
  CUDA_OK(cuStreamSynchronize(rt->gc.stream));
  h->swa = h->global = 14695981039346656037ull;
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    const G4LayerDev* l = &rt->layers[i];
    size_t stride = (size_t)l->n_kv * l->head_dim * 2;
    size_t rows = l->is_swa ? 1024 : PARENT;
    uint64_t* hash = l->is_swa ? &h->swa : &h->global;
    CHECK(stride <= 4096 && l->kv_cap >= PARENT);
    for (int k = 0; k < 2; k++) {
      CUdeviceptr start = (k ? l->kv_v : l->kv_k) + (PARENT - rows) * stride;
      CUDA_OK(cuMemcpyDtoH(buf, start, rows * stride));
      *hash = (*hash ^ g4_fnv64(buf, rows * stride)) * 1099511628211ull;
    }
  }
  rc = 0;
cleanup:
  free(buf);
  return rc;
}

static int compare_double(const void* a, const void* b) {
  double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static double percentile(const double* sorted, double p) {
  double x = p * (N_SW - 1);
  int lo = (int)x;
  if (lo <= 0) return sorted[0];
  if (lo >= N_SW - 1) return sorted[N_SW - 1];
  return sorted[lo] + (x - lo) * (sorted[lo + 1] - sorted[lo]);
}

static double write_latency(FILE* fp, const char* name, double* samples) {
  double sum = 0;
  for (int i = 0; i < N_SW; i++) sum += samples[i];
  qsort(samples, N_SW, sizeof *samples, compare_double);
  double p95 = percentile(samples, .95);
  fprintf(fp, "\"%s\":{\"mean_us\":%.9g,\"p50_us\":%.9g,\"p95_us\":%.17g,\"p99_us\":%.9g},\n",
          name, sum / N_SW, percentile(samples, .50), p95, percentile(samples, .99));
  return p95;
}

static int graph8(G4Runtime* rt, int32_t tok, int32_t out[8]) {
  for (int i = 0; i < 8; i++) {
    if (g4_forward_chunk(rt, &tok, 1, &out[i], NULL) || !rt->dec_graph_ready[0]) return -1;
    tok = out[i];
  }
  int pos;
  return read_pos(rt, &pos) && pos == PARENT + 8 ? 0 : -1;
}

static double max_abs_diff(const float* a, const float* b, int n) {
  double mx = 0;
  for (int j = 0; j < n; j++) {
    if (!isfinite(a[j]) || !isfinite(b[j])) return INFINITY;
    mx = fmax(mx, fabs((double)a[j] - b[j]));
  }
  return mx;
}

static int benchmark(G4Runtime* rt, FILE* fp) {
  int rc = -1, fid = 0, pos = -1, host_pos_pre_replay = -1, meta[4] = {0}, child_pos[2] = {-1, -1};
  int matches = 0, push_dev_checks = 0;
  int32_t ids[CHILD], ret, ora_graph8[8], live[8];
  uint64_t rb, bank = 0, total_push_bytes = 0, total_pop_bytes = 0;
  KvHash before, after;
  CUstream st = rt->gc.stream;
  CUevent ev0 = NULL, ev1 = NULL;
  int V = rt->meta.hp.n_vocab;
  float* log_p1500_ora = malloc((size_t)V * sizeof(float));
  float* logits = malloc((size_t)V * sizeof(float));
  double (*us)[N_SW] = calloc(4, sizeof *us);
  CHECK(log_p1500_ora && logits && us && build_ids(rt, 4, ids, CHILD) == 0);
  CHECK(!g4_rt_reset_checked(rt));
  CHECK(!g4_prefill_ids(rt, ids, PARENT, &ret, NULL));
  CHECK(!hash_parent(rt, &before));
  CHECK(!graph8(rt, ret, ora_graph8));
  CHECK(!g4_minsky_set_device_state(rt, PARENT, 0));
  CHECK(!g4_forward_chunk(rt, &ret, 1, NULL, log_p1500_ora));
  CHECK(!g4_minsky_set_device_state(rt, PARENT, 0));
  CHECK(!g4_prefill_ids(rt, ids + PARENT, CHILD - PARENT, NULL, NULL));
  CHECK(!g4_minsky_set_device_state(rt, PARENT, 0));
  CUDA_OK(cuStreamSynchronize(st));
  for (int i = 0; i < WARMUP; i++) {
    CHECK(!g4_minsky_push(rt, 0, &fid));
    CUDA_OK(cuStreamSynchronize(st));
    CHECK(!g4_minsky_set_device_state(rt, CHILD, fid));
    CUDA_OK(cuStreamSynchronize(st));
    CHECK(!g4_minsky_pop(rt, &rb));
    CUDA_OK(cuStreamSynchronize(st));
  }

  // Host wall pass. No events, byte accounting or state reads inside a timed region.
  // Synchronize child transition before POP timer so POP wall measures only POP work.
  for (int i = 0; i < N_SW; i++) {
    double t = g4_now_ms();
    CHECK(!g4_minsky_push(rt, 0, &fid));
    CUDA_OK(cuStreamSynchronize(st));
    us[0][i] = (g4_now_ms() - t) * 1000;
    CHECK(rt->pos == PARENT && rt->minsky_depth == 1);
    total_push_bytes += rt->minsky_stack[0].saved_bytes;
    if (!i || i == N_SW - 1) {
      CHECK(verify_dev_frame(rt, PARENT, fid, rt->minsky_stack[0].generation));
      push_dev_checks++;
    }
    CHECK(!g4_minsky_set_device_state(rt, CHILD, fid));
    CHECK(rt->pos == CHILD);
    CUDA_OK(cuStreamSynchronize(st));
    if (!i || i == N_SW - 1) {
      CHECK(read_pos(rt, &child_pos[i != 0]) && child_pos[i != 0] == CHILD);
    }
    t = g4_now_ms();
    CHECK(!g4_minsky_pop(rt, &rb));
    CUDA_OK(cuStreamSynchronize(st));
    us[1][i] = (g4_now_ms() - t) * 1000;
    CHECK(rt->pos == PARENT && rt->minsky_depth == 0);
    total_pop_bytes += rb;
  }

  CUDA_OK(cuEventCreate(&ev0, CU_EVENT_DEFAULT));
  CUDA_OK(cuEventCreate(&ev1, CU_EVENT_DEFAULT));
  for (int i = 0; i < N_SW; i++) {
    float ms;
    CUDA_OK(cuEventRecord(ev0, st));
    CHECK(!g4_minsky_push(rt, 0, &fid));
    CUDA_OK(cuEventRecord(ev1, st));
    CUDA_OK(cuEventSynchronize(ev1));
    CUDA_OK(cuEventElapsedTime(&ms, ev0, ev1));
    us[2][i] = (double)ms * 1000;
    CHECK(rt->pos == PARENT && rt->minsky_depth == 1 && rt->minsky_stack[0].saved_bytes == 0);
    if (!i || i == N_SW - 1) {
      CHECK(verify_dev_frame(rt, PARENT, fid, rt->minsky_stack[0].generation));
      push_dev_checks++;
    }
    CHECK(!g4_minsky_set_device_state(rt, CHILD, fid));
    CHECK(rt->pos == CHILD);
    CUDA_OK(cuStreamSynchronize(st));
    CUDA_OK(cuEventRecord(ev0, st));
    CHECK(!g4_minsky_pop(rt, &rb));
    CUDA_OK(cuEventRecord(ev1, st));
    CUDA_OK(cuEventSynchronize(ev1));
    CUDA_OK(cuEventElapsedTime(&ms, ev0, ev1));
    us[3][i] = (double)ms * 1000;
    CHECK(rt->pos == PARENT && rt->minsky_depth == 0 && rb == 0);
  }
  host_pos_pre_replay = rt->pos;
  int pop_gen = rt->minsky_gen;
  CHECK(read_pos(rt, &pos));
  CUDA_OK(cuMemcpyDtoH(meta, rt->d_frame_meta, sizeof meta));
  CUDA_OK(cuMemcpyDtoH(&bank, rt->d_active_bank_ptr, sizeof bank));
  CHECK(!hash_parent(rt, &after));
  // No host position write between POP and the graph replay.
  CHECK(!graph8(rt, ret, live));
  for (int i = 0; i < 8; i++) matches += live[i] == ora_graph8[i];
  CHECK(!g4_minsky_set_device_state(rt, PARENT, 0));
  CHECK(!g4_forward_chunk(rt, &ret, 1, NULL, logits));
  double diff = max_abs_diff(log_p1500_ora, logits, V);
  CHECK(isfinite(diff));
  int structural = !rt->minsky_depth && !total_push_bytes && !total_pop_bytes &&
                   host_pos_pre_replay == PARENT && pos == PARENT &&
                   meta[2] == PARENT && meta[0] == fid && meta[1] == pop_gen &&
                   push_dev_checks == 4 && bank == (uint64_t)rt->d_swa_ring_k_ptrs &&
                   before.global == after.global && before.swa == after.swa && matches == 8 && diff == 0;

  fprintf(fp, "\"part_a\":{\"cycles_per_pass\":%d,\"warmup\":%d,\"wall_event_records\":0,\n", N_SW, WARMUP);
  double pw = write_latency(fp, "push_wall", us[0]);
  double ow = write_latency(fp, "pop_wall", us[1]);
  double pe = write_latency(fp, "push_event", us[2]);
  double oe = write_latency(fp, "pop_event", us[3]);
  fprintf(fp, "\"total_push_bytes\":%" PRIu64 ",\"total_pop_bytes\":%" PRIu64 ","
          "\"child_d_pos\":[%d,%d],\"host_pos_pre_replay\":%d,\"post_d_pos\":%d,"
          "\"frame_meta_pos\":%d,\"push_dev_checks\":%d,\"bank_matches\":%s,\n"
          "\"global_fnv64\":[\"%016" PRIx64 "\",\"%016" PRIx64 "\"],"
          "\"swa_w1024_fnv64\":[\"%016" PRIx64 "\",\"%016" PRIx64 "\"],\n"
          "\"graph8_matches\":%d,\"ret_max_abs\":%.17g,\"d5_structural_ok\":%s,"
          "\"resident_10us_qualified\":%s},\n",
          total_push_bytes, total_pop_bytes, child_pos[0], child_pos[1],
          host_pos_pre_replay, pos, meta[2], push_dev_checks,
          boolean(bank == (uint64_t)rt->d_swa_ring_k_ptrs), before.global, after.global, before.swa, after.swa,
          matches, diff, boolean(structural), boolean(structural && pw < 10 && ow < 10 && pe < 10 && oe < 10));
  rc = 0;
cleanup:
  if (ev0 && cuEventDestroy(ev0) != CUDA_SUCCESS) rc = -1;
  if (ev1 && cuEventDestroy(ev1) != CUDA_SUCCESS) rc = -1;
  free(log_p1500_ora);
  free(logits);
  free(us);
  return rc;
}

enum Arm { REF, REPEAT, FLOOR, EXACT_FOLD, FAST_FOLD };
static const char* const arm_names[] = { "floor_fast_dual", "cand_exact_fold", "cand_fast_fold" };

typedef struct {
  int top1, has_nonfinite;
  double kl, dnll, margin_change;
} Metric;

typedef struct {
  int top1, top2, target;
  double margin, log_z, nll;
  Metric arms[3];
} Row;

typedef struct {
  double max_abs;
  int agree;
} RepeatStats;

static int top_two(const float* x, int V, int* first, int* second) {
  int a = -1, b = -1;
  for (int j = 0; j < V; j++) {
    if (!isfinite(x[j])) return -1;
    if (a < 0 || x[j] > x[a]) { b = a; a = j; }
    else if (b < 0 || x[j] > x[b]) b = j;
  }
  *first = a;
  *second = b;
  return 0;
}

static int measure(Row* r, enum Arm arm, const float* ref, const float* x, int V, RepeatStats* repeat) {
  int a, b;
  if (top_two(x, V, &a, &b)) {
    if (arm < FLOOR) return -1;
    r->arms[arm - FLOOR] = (Metric){ .top1 = -1, .has_nonfinite = 1 };
    return 0;
  }
  if (arm == REPEAT) {
    repeat->agree += a == r->top1;
    repeat->max_abs = fmax(repeat->max_abs, max_abs_diff(ref, x, V));
    return 0;
  }
  double sum = 0;
  for (int j = 0; j < V; j++) sum += exp((double)x[j] - x[a]);
  double z = (double)x[a] + log(sum);
  if (arm == REF) {
    r->top1 = a;
    r->top2 = b;
    r->margin = (double)x[a] - x[b];
    r->log_z = z;
    r->nll = z - x[r->target];
    return 0;
  }
  // Full vocabulary, shifted FP64 log-softmax on both sides. The margin uses
  // the same two reference IDs even if the candidate changes its winner.
  double kl = 0;
  for (int j = 0; j < V; j++) {
    double lp = (double)ref[j] - r->log_z;
    kl += exp(lp) * (lp - ((double)x[j] - z));
  }
  r->arms[arm - FLOOR] = (Metric){
    .top1 = a, .kl = fmax(0, kl), .dnll = (z - x[r->target]) - r->nll,
    .margin_change = ((double)x[r->top1] - x[r->top2]) - r->margin
  };
  return 0;
}

static int run_arm(G4Runtime* rt, enum Arm arm, const int32_t* ids, int prefix, Row* rows,
                   float* ref, float* scratch, RepeatStats* repeat) {
  int V = rt->meta.hp.n_vocab;
  int want_exact = (arm == REF || arm == REPEAT || arm == EXACT_FOLD);
  char err[256] = {0};
  // HIGH-3: Switch the actual NVRTC module (exact vs --use_fast_math) for each arm!
  if (g4_rt_set_exact_mode(rt, want_exact, err, sizeof err) != 0) {
    fprintf(stderr, "run_arm: g4_rt_set_exact_mode(%d) failed: %s\n", want_exact, err);
    return -1;
  }
  if (rt->gc.fast_math != (want_exact ? 0 : 1)) return -1;
  if (g4_rt_reset_checked(rt) != 0) return -1;
  if (g4_rt_set_fold_mode(rt, arm >= EXACT_FOLD) || g4_prefill_ids(rt, ids, prefix, NULL, NULL)) return -1;
  for (int j = 0; j < STEPS; j++) {
    int pos = prefix + j;
    float* baseline = ref + (size_t)j * V;
    float* out = arm == REF ? baseline : scratch;
    rows[j].target = ids[pos + 1];
    // HIGH-4: Qualify the production use_dpos=1 decode path (including fn_flash_decode_512_folded_dpos)!
    if (rt->pos != pos || g4_forward_decode_dpos(rt, ids[pos], NULL, out) ||
        measure(&rows[j], arm, baseline, out, V, repeat)) return -1;
  }
  int dpos = -1;
  return (read_pos(rt, &dpos) && dpos == prefix + STEPS && rt->pos == prefix + STEPS) ? 0 : -1;
}

static size_t kv_size(const G4LayerDev* l) {
  return (size_t)l->kv_cap * l->n_kv * l->head_dim * sizeof(uint16_t);
}

static int fill_keys(G4Runtime* rt, uint16_t value) {
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    G4LayerDev* l = &rt->layers[i];
    if (!l->is_swa && cuMemsetD16Async(l->kv_k, value, kv_size(l) / 2, rt->gc.stream) != CUDA_SUCCESS) return -1;
  }
  return cuStreamSynchronize(rt->gc.stream) == CUDA_SUCCESS ? 0 : -1;
}

typedef struct { uint64_t hash[GLOBALS]; } KeyHashes;

static int hash_keys(const G4Runtime* rt, uint16_t* buf, KeyHashes* keys) {
  int count = 0;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    const G4LayerDev* l = &rt->layers[i];
    if (l->is_swa) continue;
    size_t bytes = kv_size(l);
    if (count >= GLOBALS || bytes != (size_t)rt->ctx_cap * 2048 ||
        cuMemcpyDtoH(buf, l->kv_k, bytes) != CUDA_SUCCESS) return -1;
    keys->hash[count++] = g4_fnv64((const char*)buf, bytes);
  }
  return count == GLOBALS ? 0 : -1;
}

static void write_hashes(FILE* fp, const KeyHashes* keys) {
  for (int i = 0; i < GLOBALS; i++) fprintf(fp, "%s\"%016" PRIx64 "\"", i ? "," : "", keys->hash[i]);
}

static uint64_t fnv64_update(uint64_t h, const void* data, size_t n) {
  const uint8_t* p = (const uint8_t*)data;
  for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

static int write_row(FILE* fp, uint64_t* digest, int seq, int pos, const Row* r, int poison_ok) {
  char buf[2048];
  int off = snprintf(buf, sizeof buf,
          "{\"seq_id\":%d,\"domain\":\"%s\",\"pos\":%d,\"target_tok\":%d,"
          "\"ref_top1\":%d,\"ref_top2\":%d,\"ref_margin\":%.17g,\"ref_nll\":%.17g,\"poison_ok\":%s",
          seq, domains[seq], pos, r->target, r->top1, r->top2, r->margin, r->nll, boolean(poison_ok));
  if (off < 0 || (size_t)off >= sizeof buf) return -1;
  for (int k = 0; k < 3; k++) {
    const Metric* m = &r->arms[k];
    int n1 = snprintf(buf + off, sizeof buf - (size_t)off,
            ",\"%s\":{\"top1\":%d,\"top1_eq\":%s,\"has_nonfinite\":%s,",
            arm_names[k], m->top1, boolean(m->top1 == r->top1), boolean(m->has_nonfinite));
    if (n1 < 0 || (size_t)n1 >= sizeof buf - (size_t)off) return -1;
    off += n1;
    int n2 = m->has_nonfinite
        ? snprintf(buf + off, sizeof buf - (size_t)off, "\"kl\":null,\"dnll\":null,\"margin_change\":null}")
        : snprintf(buf + off, sizeof buf - (size_t)off, "\"kl\":%.17g,\"dnll\":%.17g,\"margin_change\":%.17g}",
                   m->kl, m->dnll, m->margin_change);
    if (n2 < 0 || (size_t)n2 >= sizeof buf - (size_t)off) return -1;
    off += n2;
  }
  if ((size_t)off + 2 >= sizeof buf) return -1;
  buf[off++] = '}';
  buf[off++] = '\n';
  *digest = fnv64_update(*digest, buf, (size_t)off);
  return fwrite(buf, 1, (size_t)off, fp) == (size_t)off ? 0 : -1;
}

static int collect(G4Runtime* rt, FILE* fp, FILE* jsonl) {
  int rc = -1, all_ok = 1, nonfinite[3] = {0};
  uint64_t jsonl_fnv = 14695981039346656037ull;
  size_t V = (size_t)rt->meta.hp.n_vocab, elems = (size_t)rt->ctx_cap * 1024;
  float* ref = malloc(STEPS * V * sizeof(float));
  float* scratch = malloc(V * sizeof(float));
  uint16_t* buf = calloc(elems, sizeof *buf);
  Row* rows = calloc(STEPS, sizeof *rows);
  RepeatStats repeat = {0};
  int32_t ids[LONG_PREFIX + STEPS + 1];
  CHECK(ref && scratch && buf && rows);
  for (size_t i = 0; i < elems; i++) buf[i] = 0x7e00;
  uint64_t expected = g4_fnv64((const char*)buf, elems * sizeof *buf);
  fprintf(fp, "\"part_b\":{\"positions\":%d,\"steps_per_sequence\":%d,"
          "\"decode_path\":\"use_dpos_1_production_kernels\",\"exact_oracle_fast_math\":false,"
          "\"poison_word\":\"0x7e00\",\"expected_fnv64\":\"%016" PRIx64 "\",\"sequences\":[\n",
          STEPS * N_SEQ, STEPS, expected);
  for (int s = 0; s < N_SEQ; s++) {
    int prefix = s == 4 ? LONG_PREFIX : SHORT_PREFIX;
    int n = prefix + STEPS + 1;
    fprintf(stderr, "[fold] %d %s, positions %d..%d\n", s, domains[s], prefix, prefix + STEPS - 1);
    CHECK(!build_ids(rt, s, ids, n));
    CHECK(!run_arm(rt, REF, ids, prefix, rows, ref, scratch, &repeat));
    if (!s) CHECK(!run_arm(rt, REPEAT, ids, prefix, rows, ref, scratch, &repeat));
    CHECK(!run_arm(rt, FLOOR, ids, prefix, rows, ref, scratch, &repeat));
    KeyHashes before, after;
    CHECK(!fill_keys(rt, 0x7e00));
    CHECK(!hash_keys(rt, buf, &before));
    CHECK(!run_arm(rt, EXACT_FOLD, ids, prefix, rows, ref, scratch, &repeat));
    CHECK(!run_arm(rt, FAST_FOLD, ids, prefix, rows, ref, scratch, &repeat));
    CHECK(!hash_keys(rt, buf, &after));
    int ok = 1;
    for (int i = 0; i < GLOBALS; i++) ok &= before.hash[i] == expected && after.hash[i] == expected;
    all_ok &= ok;
    CHECK(!fill_keys(rt, 0));
    CHECK(!g4_rt_set_fold_mode(rt, 0));
    fprintf(fp, "%s{\"seq_id\":%d,\"domain\":\"%s\",\"prefix\":%d,\"ids_fnv64\":\"%016" PRIx64
            "\",\"poison_ok\":%s,\"before\":[", s ? ",\n" : "", s, domains[s], prefix,
            g4_fnv64((const char*)ids, (size_t)n * sizeof *ids), boolean(ok));
    write_hashes(fp, &before);
    fputs("],\"after\":[", fp);
    write_hashes(fp, &after);
    fputs("]}", fp);
    for (int j = 0; j < STEPS; j++) {
      CHECK(!write_row(jsonl, &jsonl_fnv, s, prefix + j, &rows[j], ok));
      for (int k = 0; k < 3; k++) nonfinite[k] += rows[j].arms[k].has_nonfinite;
    }
    CHECK(!fflush(jsonl) && !ferror(jsonl));
  }
  fprintf(fp, "],\"fold_jsonl_fnv64\":\"%016" PRIx64 "\",\"poison_ok\":%s,"
          "\"repeat_ref\":{\"max_abs\":%.17g,\"top1_agree\":%d,\"ok\":%s},"
          "\"nonfinite\":{\"floor_fast_dual\":%d,\"cand_exact_fold\":%d,\"cand_fast_fold\":%d}},\n",
          jsonl_fnv, boolean(all_ok), repeat.max_abs, repeat.agree, boolean(repeat.max_abs == 0 && repeat.agree == STEPS),
          nonfinite[0], nonfinite[1], nonfinite[2]);
  rc = 0;
cleanup:
  free(ref);
  free(scratch);
  free(buf);
  free(rows);
  return rc;
}

// Use driver allocation extents, independent of allocator counters or concurrent free memory.
static int allocation_bytes(CUdeviceptr ptr, size_t* total) {
  CUdeviceptr base;
  size_t size;
  if (!ptr || cuMemGetAddressRange(&base, &size, ptr) != CUDA_SUCCESS || base != ptr) return -1;
  *total += size;
  return 0;
}

static int global_bytes(const G4Runtime* rt, int folded, size_t* total) {
  int count = 0;
  *total = 0;
  if (rt->fold_global_kv != folded || rt->n_global_knorm_verified != GLOBALS) return -1;
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    const G4LayerDev* l = &rt->layers[i];
    if (l->is_swa) continue;
    count++;
    if (l->n_kv != 2 || l->head_dim != 512 || l->kv_folded != folded ||
        allocation_bytes(l->kv_v, total)) return -1;
    if (folded) {
      if (l->kv_k != 0) return -1;
    } else if (allocation_bytes(l->kv_k, total)) return -1;
  }
  return count == GLOBALS ? 0 : -1;
}

// Isolate global buffers at 128K after releasing weights. No 128K inference claim.
static int probe_128k(FILE* fp) {
  int rc = -1;
  CUdeviceptr k[GLOBALS] = {0}, v[GLOBALS] = {0};
  size_t dual = 0, folded = 0, bytes = (size_t)131072 * 2 * 512 * 2;
  for (int i = 0; i < GLOBALS; i++) {
    CUDA_OK(cuMemAlloc(&k[i], bytes));
    CUDA_OK(cuMemAlloc(&v[i], bytes));
    CHECK(!allocation_bytes(k[i], &dual) && !allocation_bytes(v[i], &dual));
  }
  for (int i = 0; i < GLOBALS; i++) {
    CUDA_OK(cuMemFree(k[i]));
    k[i] = 0;
    CHECK(!allocation_bytes(v[i], &folded));
  }
  fprintf(fp, "\"isolated_128k\":{\"dual_bytes\":%zu,\"folded_bytes\":%zu}", dual, folded);
  rc = 0;
cleanup:
  for (int i = 0; i < GLOBALS; i++) {
    g4_dfree(&k[i]);
    g4_dfree(&v[i]);
  }
  return rc;
}

static int check_folded(G4Runtime* rt, int smoke) {
  int rc = -1, fid = 0, fid2 = 0, pos = -1;
  int32_t ids[2049], next = -1;
  uint64_t restored = 0;
  size_t H = (size_t)rt->meta.hp.n_embd;
  size_t V = (size_t)rt->meta.hp.n_vocab;
  // Exercise 513-token tapped prefill (hits both M=512 full chunk and 1-token prefill tail!).
  float* tap = malloc(513 * H * sizeof *tap);
  float* dpos_logits = malloc(V * sizeof *dpos_logits);
  CHECK(tap && dpos_logits && !build_ids(rt, 4, ids, 2049));
  CHECK(!g4_rt_reset_checked(rt));
  CHECK(!g4_rt_set_hidden_tap(rt, 25, tap, 513));
  CHECK(!g4_prefill_ids(rt, ids, 513, &next, NULL) && rt->tap_host_n == 513);
  CHECK(!g4_rt_set_hidden_tap(rt, -1, NULL, 0));
  double norm = 0;
  for (size_t j = 0; j < 513 * H; j++) norm += (double)tap[j] * tap[j];
  CHECK(isfinite(norm) && norm > 0);
  // Eager PUSH -> child prefill -> nested PUSH + COMMIT -> POP -> fast graph decode!
  CHECK(!g4_minsky_push(rt, 1, &fid));
  CHECK(!g4_prefill_ids(rt, ids + 513, 16, NULL, NULL));
  CHECK(!g4_minsky_push(rt, 0, &fid2) && rt->minsky_depth == 2);
  CHECK(!g4_minsky_commit(rt) && rt->minsky_depth == 1);
  CHECK(!g4_minsky_set_device_state(rt, 529, fid));
  CHECK(read_pos(rt, &pos) && pos == 529);
  CHECK(!g4_minsky_pop(rt, &restored) && restored == rt->minsky_stack[0].saved_bytes && restored > 0);
  CHECK(read_pos(rt, &pos) && pos == 513 && rt->pos == 513);
  CHECK(!g4_forward_chunk(rt, &next, 1, &next, NULL) && rt->dec_graph_ready[0]);
  CHECK(read_pos(rt, &pos) && pos == 514);
  // Also exercise exact-mode folded use_dpos=1 decode with full logits under memcheck!
  char err[256] = {0};
  CHECK(!g4_rt_set_exact_mode(rt, 1, err, sizeof err) && rt->gc.fast_math == 0);
  CHECK(!g4_forward_decode_dpos(rt, next, &next, dpos_logits));
  CHECK(read_pos(rt, &pos) && pos == 515 && next >= 0 && next < (int32_t)V && isfinite(dpos_logits[next]));
  CHECK(!g4_rt_set_exact_mode(rt, 0, err, sizeof err) && rt->gc.fast_math == 1);
  if (!smoke) {
    // Positions 1200..1599 slide beyond W but do not wrap C. Cross C separately.
    CHECK(!g4_rt_reset_checked(rt));
    CHECK(!g4_prefill_ids(rt, ids, 2048, NULL, NULL));
    CHECK(!g4_forward_chunk(rt, ids + 2048, 1, &next, NULL));
    CHECK(read_pos(rt, &pos) && pos == 2049 && next >= 0 && next < rt->meta.hp.n_vocab);
  }
  rc = 0;
cleanup:
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) rc = -1;
  g4_rt_set_hidden_tap(rt, -1, NULL, 0);
  free(dpos_logits);
  free(tap);
  return rc;
}

static int load_model(G4Runtime* rt, const char* path, int ctx, int folded) {
  char err[256] = {0};
  if (g4_rt_init_ex(rt, path, ctx, 0, 0, 1, folded, err, sizeof err)) {
    fprintf(stderr, "Model initialization failed: %s\n", err);
    return -1;
  }
  const G4HParams* hp = &rt->meta.hp;
  unsigned flags;
  return cuStreamGetFlags(rt->gc.stream, &flags) == CUDA_SUCCESS && (flags & CU_STREAM_NON_BLOCKING) &&
         rt->ctx_cap == ctx && rt->swa_kv_cap == 2048 && hp->sliding_window == 1024 &&
         hp->n_layer == 30 && hp->n_vocab == 262144 && hp->n_embd == 2816 && rt->tap_layer_idx == -1 ? 0 : -1;
}

int main(int argc, char** argv) {
  int rc = 1, ctx = 0, smoke = 0;
  const char *gguf = NULL, *out = NULL, *fold = NULL;
  G4Runtime* rt = NULL;
  FILE *fp = NULL, *rows = NULL;
  size_t dual = 0, folded = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--memcheck-smoke")) smoke = 1;
    else if (!strcmp(argv[i], "--gguf") && i + 1 < argc) gguf = argv[++i];
    else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
    else if (!strcmp(argv[i], "--fold-jsonl") && i + 1 < argc) fold = argv[++i];
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) {
      char* end;
      long value = strtol(argv[++i], &end, 10);
      CHECK(!*end && value >= 2048 && value <= 262144);
      ctx = (int)value;
    } else goto usage;
  }
  if (!ctx) ctx = smoke ? 2048 : 4096;
  if (!gguf || (!smoke && (ctx <= 2048 || !out || !fold || !strcmp(out, fold) ||
                            !strcmp(gguf, out) || !strcmp(gguf, fold)))) goto usage;
  rt = calloc(1, sizeof *rt);
  CHECK(rt);
  if (!smoke) {
    fp = fopen(out, "w");
    rows = fopen(fold, "w");
    CHECK(fp && rows);
    CHECK(!load_model(rt, gguf, ctx, 0));
    CHECK(!global_bytes(rt, 0, &dual));
    fputs("{\"gguf\":", fp);
    g4_json_escape_print(fp, gguf);
    fprintf(fp, ",\"ctx\":%d,\"swa_capacity\":%d,\"sliding_window\":%d,\"stream\":\"non_blocking\",\n",
            ctx, rt->swa_kv_cap, rt->meta.hp.sliding_window);
    CHECK(!benchmark(rt, fp));
    CHECK(!collect(rt, fp, rows));
    g4_rt_free(rt);
  }
  CHECK(!load_model(rt, gguf, ctx, 1));
  CHECK(!global_bytes(rt, 1, &folded));
  CHECK(rt->global_kv_saved_bytes == (uint64_t)ctx * GLOBALS * 2048);
  CHECK(!check_folded(rt, smoke));
  g4_rt_free(rt);
  free(rt);
  rt = NULL;
  if (smoke) {
    puts("{\"ok\":true,\"tap_layer\":25,\"zero_global_k_buffers\":5,\"graph_decode\":true}");
  } else {
    fprintf(fp, "\"vram\":{\"method\":\"cuMemGetAddressRange\",\"zero_global_k_buffers\":5,"
            "\"folded_graph_wrap_pos\":2049,\"dual_bytes\":%zu,\"folded_bytes\":%zu,", dual, folded);
    CHECK(!probe_128k(fp));
    fputs("}}\n", fp);
    CHECK(!fflush(fp) && !ferror(fp));
  }
  rc = 0;
  goto cleanup;
usage:
  fprintf(stderr, "usage: %s --gguf PATH [--ctx N] (--memcheck-smoke | --out FILE --fold-jsonl FILE)\n", argv[0]);
cleanup:
  if (fp && fclose(fp)) rc = 1;
  if (rows && fclose(rows)) rc = 1;
  if (rt) { g4_rt_free(rt); free(rt); }
  return rc;
}
