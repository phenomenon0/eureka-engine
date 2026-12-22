// ec_backend_hip.c — Pure C11 Dynamic AMD ROCm/HIP Compute Backend for Eureka Creative Engine
// ZERO link-time ROCm/HIP dependency (no `-lamdhip64`, no ROCm headers):
//   - Dynamically `dlopen("libamdhip64.so.6")` -> fallback `"libamdhip64.so"` -> `"libamdhip64.so.5"`.
//   - 100% ABI-stable across ROCm 5/6/7: queries device props via `hipDeviceGetName` +
//     `hipDeviceGetAttribute` + `hipMemGetInfo` (NEVER depends on `hipDeviceProp_t` struct layout!).
//   - Live-silicon AMD Raphael (gfx1036) & CDNA/RDNA discipline:
//       * Dedicated non-blocking default stream `s0` (NEVER null-stream `hipMemset`!).
//       * All alloc zeroing uses `hipMemsetAsync(..., s0)` + `hipStreamSynchronize(s0)`.
//       * Drains `s0` before creating new user streams.
//   - Coherent allocation mirror table (`ec_hip_alloc_t`: host shadow + real `hipMalloc` device
//     buffer + `host_dirty`/`dev_dirty` tracking) keeping OpenMP glue kernels and AMDGPU `.hsaco`
//     kernel dispatches 100% coherent with zero UB or stale reads.
//   - Fail-closed proof-carrying `.hsaco` override consumer (`host/llb_ee_dispatch_v2.h`):
//     loads verified AMDGPU ELF64 (`EM_AMDGPU=224`, SHA-256) modules from `LLB_EE_DISPATCH_TABLE`
//     into `hipModuleLoadData` + `hipModuleGetFunction`, falling back cleanly to exact coherent
//     OpenMP/CPU implementations on missing/tampered/incompatible artifacts with zero leaks.

#if !defined(_WIN32)
  #if !defined(_GNU_SOURCE) && !defined(_XOPEN_SOURCE)
    #define _XOPEN_SOURCE 700
  #endif
  #if !defined(_GNU_SOURCE) && !defined(_POSIX_C_SOURCE)
    #define _POSIX_C_SOURCE 200809L
  #endif
#endif

#ifndef EC_BACKEND_HIP
  #define EC_BACKEND_HIP 1
#endif

#include "../ec_hal.h"
#include "../../host/llb_ee_dispatch_v2.h"
#include "ec_av_backend.h"
#include "ec_ops_common.h"

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ===========================================================================
// Dynamic AMD HIP Runtime / Driver ABI Definitions (ROCm 5/6/7 stable)
// ===========================================================================
typedef int   ec_hip_err_t;
typedef void *ec_hip_stream_t;
typedef void *ec_hip_event_t;
typedef void *ec_hip_module_t;
typedef void *ec_hip_func_t;

enum {
  EC_HIP_SUCCESS                   = 0,
  EC_HIP_MEMCPY_H2H                = 0,
  EC_HIP_MEMCPY_H2D                = 1,
  EC_HIP_MEMCPY_D2H                = 2,
  EC_HIP_MEMCPY_D2D                = 3,
  EC_HIP_MEMCPY_DEFAULT            = 4,
  EC_HIP_STREAM_NON_BLOCKING       = 1,
  EC_HIP_HOST_MALLOC_COHERENT      = 0x04,
  // Verified ROCm hipDeviceAttribute_t ordinals (ABI-stable across ROCm 5/6/7)
  EC_HIP_ATTR_COMPUTE_CAP_MAJOR    = 23,
  EC_HIP_ATTR_COMPUTE_CAP_MINOR    = 61,
  EC_HIP_ATTR_MULTIPROCESSOR_COUNT = 63,
  EC_HIP_ATTR_UNIFIED_ADDRESSING   = 85,
  EC_HIP_ATTR_WARP_SIZE            = 87
};

typedef ec_hip_err_t (*pfn_hipInit)(unsigned int flags);
typedef ec_hip_err_t (*pfn_hipGetDeviceCount)(int *count);
typedef ec_hip_err_t (*pfn_hipSetDevice)(int deviceId);
typedef ec_hip_err_t (*pfn_hipDeviceGetName)(char *name, int len, int deviceId);
typedef ec_hip_err_t (*pfn_hipDeviceGetAttribute)(int *pi, int attr, int deviceId);
typedef ec_hip_err_t (*pfn_hipMemGetInfo)(size_t *free_b, size_t *total_b);
typedef ec_hip_err_t (*pfn_hipMalloc)(void **ptr, size_t size);
typedef ec_hip_err_t (*pfn_hipFree)(void *ptr);
typedef ec_hip_err_t (*pfn_hipHostMalloc)(void **ptr, size_t size, unsigned int flags);
typedef ec_hip_err_t (*pfn_hipHostFree)(void *ptr);
typedef ec_hip_err_t (*pfn_hipMemcpyAsync)(void *dst, const void *src, size_t sizeBytes,
                                           int kind, ec_hip_stream_t stream);
typedef ec_hip_err_t (*pfn_hipMemsetAsync)(void *dst, int value, size_t sizeBytes,
                                           ec_hip_stream_t stream);
typedef ec_hip_err_t (*pfn_hipStreamCreate)(ec_hip_stream_t *stream);
typedef ec_hip_err_t (*pfn_hipStreamCreateWithFlags)(ec_hip_stream_t *stream, unsigned int flags);
typedef ec_hip_err_t (*pfn_hipStreamDestroy)(ec_hip_stream_t stream);
typedef ec_hip_err_t (*pfn_hipStreamSynchronize)(ec_hip_stream_t stream);
typedef ec_hip_err_t (*pfn_hipDeviceSynchronize)(void);
typedef ec_hip_err_t (*pfn_hipEventCreate)(ec_hip_event_t *event);
typedef ec_hip_err_t (*pfn_hipEventCreateWithFlags)(ec_hip_event_t *event, unsigned int flags);
typedef ec_hip_err_t (*pfn_hipEventDestroy)(ec_hip_event_t event);
typedef ec_hip_err_t (*pfn_hipEventRecord)(ec_hip_event_t event, ec_hip_stream_t stream);
typedef ec_hip_err_t (*pfn_hipEventSynchronize)(ec_hip_event_t event);
typedef ec_hip_err_t (*pfn_hipEventElapsedTime)(float *ms, ec_hip_event_t start, ec_hip_event_t stop);
typedef ec_hip_err_t (*pfn_hipStreamWaitEvent)(ec_hip_stream_t stream, ec_hip_event_t event, unsigned int flags);
typedef ec_hip_err_t (*pfn_hipModuleLoadData)(ec_hip_module_t *mod, const void *image);
typedef ec_hip_err_t (*pfn_hipModuleGetFunction)(ec_hip_func_t *func, ec_hip_module_t mod, const char *kname);
typedef ec_hip_err_t (*pfn_hipModuleLaunchKernel)(ec_hip_func_t f,
                                                  unsigned int gx, unsigned int gy, unsigned int gz,
                                                  unsigned int bx, unsigned int by, unsigned int bz,
                                                  unsigned int sharedMemBytes, ec_hip_stream_t stream,
                                                  void **kernelParams, void **extra);
typedef ec_hip_err_t (*pfn_hipModuleUnload)(ec_hip_module_t mod);

typedef struct {
  pfn_hipInit                  hipInit;
  pfn_hipGetDeviceCount        hipGetDeviceCount;
  pfn_hipSetDevice             hipSetDevice;
  pfn_hipDeviceGetName         hipDeviceGetName;
  pfn_hipDeviceGetAttribute    hipDeviceGetAttribute;
  pfn_hipMemGetInfo            hipMemGetInfo;
  pfn_hipMalloc                hipMalloc;
  pfn_hipFree                  hipFree;
  pfn_hipHostMalloc            hipHostMalloc;
  pfn_hipHostFree              hipHostFree;
  pfn_hipMemcpyAsync           hipMemcpyAsync;
  pfn_hipMemsetAsync           hipMemsetAsync;
  pfn_hipStreamCreate          hipStreamCreate;
  pfn_hipStreamCreateWithFlags hipStreamCreateWithFlags;
  pfn_hipStreamDestroy         hipStreamDestroy;
  pfn_hipStreamSynchronize     hipStreamSynchronize;
  pfn_hipDeviceSynchronize     hipDeviceSynchronize;
  pfn_hipEventCreate           hipEventCreate;
  pfn_hipEventCreateWithFlags  hipEventCreateWithFlags;
  pfn_hipEventDestroy          hipEventDestroy;
  pfn_hipEventRecord           hipEventRecord;
  pfn_hipEventSynchronize      hipEventSynchronize;
  pfn_hipEventElapsedTime      hipEventElapsedTime;
  pfn_hipStreamWaitEvent       hipStreamWaitEvent;
  pfn_hipModuleLoadData        hipModuleLoadData;
  pfn_hipModuleGetFunction     hipModuleGetFunction;
  pfn_hipModuleLaunchKernel    hipModuleLaunchKernel;
  pfn_hipModuleUnload          hipModuleUnload;
} ec_hip_api_t;

typedef enum {
  HIP_SLOT_VEL_BLEND_F32 = 0,
  HIP_SLOT_L1_REL_DELTA_F32,
  HIP_SLOT_RF_SAMPLER_STEP_F32,
  HIP_SLOT_TAYLORSEER_PREDICT,
  HIP_SLOT_GEMM_F16,
  HIP_SLOT_GEMM_BF16,
  HIP_SLOT_COUNT
} ec_hip_slot_id_t;

typedef struct {
  const char *slot_key;
  const char *default_entry;
} ec_hip_slot_spec_t;

static const ec_hip_slot_spec_t g_hip_slot_specs[HIP_SLOT_COUNT] = {
  [HIP_SLOT_VEL_BLEND_F32]       = { "ec_hip_vel_blend_f32",       "ec_hip_vel_blend_f32" },
  [HIP_SLOT_L1_REL_DELTA_F32]    = { "ec_hip_l1_rel_delta_f32",    "ec_hip_l1_rel_delta_f32" },
  [HIP_SLOT_RF_SAMPLER_STEP_F32] = { "ec_hip_rf_sampler_step_f32", "ec_hip_rf_sampler_step_f32" },
  [HIP_SLOT_TAYLORSEER_PREDICT]  = { "ec_hip_taylorseer_predict",  "ec_hip_taylorseer_predict" },
  [HIP_SLOT_GEMM_F16]            = { "ec_hip_gemm_f16",            "ec_hip_gemm_f16" },
  [HIP_SLOT_GEMM_BF16]           = { "ec_hip_gemm_bf16",           "ec_hip_gemm_bf16" },
};

typedef struct {
  uintptr_t base;           /* host shadow pointer address returned to callers */
  void     *host_ptr;       /* 64B-aligned host shadow (or hipHostMalloc ptr if pinned-only) */
  void     *dev_ptr;        /* real hipMalloc device pointer (NULL if pinned-only or CPU-only) */
  size_t    size;           /* 256B-aligned allocation size */
  int       has_dev_mirror;     /* 1 if dev_ptr is real hipMalloc device memory */
  int       is_pinned_only;     /* 1 if allocated via ec_hal_host_alloc_raw (hipHostMalloc) */
  int       host_is_hip_pinned; /* 1 if host_ptr was allocated via hipHostMalloc (free via hipHostFree) */
  int       host_dirty;     /* 1 if host_ptr[host_dirty_lo..host_dirty_hi) has un-uploaded CPU writes */
  size_t    host_dirty_lo;
  size_t    host_dirty_hi;
  int       dev_dirty;      /* 1 if dev_ptr[dev_dirty_lo..dev_dirty_hi) has un-pulled GPU writes */
  size_t    dev_dirty_lo;
  size_t    dev_dirty_hi;
} ec_hip_alloc_t;

typedef struct {
  const void *ptr;
  size_t      write_bytes; /* 0 = read-only; >0 = GPU writes [off, off + write_bytes) */
  void       *dev_out;     /* resolved device pointer populated by ec_hip_launch_slot_locked */
} ec_hip_buf_bind_t;

typedef struct {
  ec_hip_event_t  hip_ev;
  struct timespec ts;
  int             is_gpu;
} ec_hip_ev_t;

#define EC_HIP_MAX_ALLOCS   8192
#define EC_HIP_MAX_STREAMS  256

static struct {
  pthread_mutex_t mu;
  int             init_done;
  int             init_ok;
  int             has_gpu;
  int             atexit_registered;

  void           *dl_handle;
  ec_hip_api_t    fn;
  int             device_id;
  char            dev_name[256];
  int             cap_major;
  int             cap_minor;
  int             mp_count;
  int             unified_addr;
  size_t          vram_total;
  size_t          vram_used;

  ec_hip_stream_t s0; /* dedicated non-blocking default stream (NEVER null stream!) */
  ec_hip_stream_t user_streams[EC_HIP_MAX_STREAMS];
  int             n_user_streams;

  LlbEeDispatchV2 ee_d2;
  int             ee_d2_loaded;
  ec_hip_module_t slot_mod[HIP_SLOT_COUNT];
  ec_hip_func_t   slot_fn[HIP_SLOT_COUNT];
  int             ee_override_count;
  uint64_t        gpu_dispatch_count;

  ec_hip_alloc_t  allocs[EC_HIP_MAX_ALLOCS];
  int             n_allocs;
} g_hip = { .mu = PTHREAD_MUTEX_INITIALIZER };

const char *ec_hal_backend_name(void) { return "hip"; }

int ec_hip_ee_override_count(void) {
  pthread_mutex_lock(&g_hip.mu);
  int cnt = g_hip.ee_override_count;
  pthread_mutex_unlock(&g_hip.mu);
  return cnt;
}

uint64_t ec_hip_gpu_dispatch_count(void) {
  pthread_mutex_lock(&g_hip.mu);
  uint64_t cnt = g_hip.gpu_dispatch_count;
  pthread_mutex_unlock(&g_hip.mu);
  return cnt;
}

// ===========================================================================
// Dynamic Symbol Loading & Device Helpers
// ===========================================================================
static int ec_hip_load_sym(void *lib, const char *name, void *out_fn, size_t fn_sz) {
  (void)dlerror();
  void *sym = dlsym(lib, name);
  if (!sym) return 0;
  memcpy(out_fn, &sym, fn_sz);
  return 1;
}

static int ec_hip_load_api(void *lib, ec_hip_api_t *fn) {
  int ok = 1;
  ok &= ec_hip_load_sym(lib, "hipInit", &fn->hipInit, sizeof fn->hipInit);
  ok &= ec_hip_load_sym(lib, "hipGetDeviceCount", &fn->hipGetDeviceCount, sizeof fn->hipGetDeviceCount);
  ok &= ec_hip_load_sym(lib, "hipSetDevice", &fn->hipSetDevice, sizeof fn->hipSetDevice);
  ok &= ec_hip_load_sym(lib, "hipMalloc", &fn->hipMalloc, sizeof fn->hipMalloc);
  ok &= ec_hip_load_sym(lib, "hipFree", &fn->hipFree, sizeof fn->hipFree);
  ok &= ec_hip_load_sym(lib, "hipMemcpyAsync", &fn->hipMemcpyAsync, sizeof fn->hipMemcpyAsync);
  ok &= ec_hip_load_sym(lib, "hipMemsetAsync", &fn->hipMemsetAsync, sizeof fn->hipMemsetAsync);
  ok &= ec_hip_load_sym(lib, "hipStreamDestroy", &fn->hipStreamDestroy, sizeof fn->hipStreamDestroy);
  ok &= ec_hip_load_sym(lib, "hipStreamSynchronize", &fn->hipStreamSynchronize, sizeof fn->hipStreamSynchronize);
  ok &= ec_hip_load_sym(lib, "hipDeviceSynchronize", &fn->hipDeviceSynchronize, sizeof fn->hipDeviceSynchronize);
  ok &= ec_hip_load_sym(lib, "hipEventDestroy", &fn->hipEventDestroy, sizeof fn->hipEventDestroy);
  ok &= ec_hip_load_sym(lib, "hipEventRecord", &fn->hipEventRecord, sizeof fn->hipEventRecord);
  ok &= ec_hip_load_sym(lib, "hipEventSynchronize", &fn->hipEventSynchronize, sizeof fn->hipEventSynchronize);
  ok &= ec_hip_load_sym(lib, "hipEventElapsedTime", &fn->hipEventElapsedTime, sizeof fn->hipEventElapsedTime);
  ok &= ec_hip_load_sym(lib, "hipStreamWaitEvent", &fn->hipStreamWaitEvent, sizeof fn->hipStreamWaitEvent);
  ok &= ec_hip_load_sym(lib, "hipModuleLoadData", &fn->hipModuleLoadData, sizeof fn->hipModuleLoadData);
  ok &= ec_hip_load_sym(lib, "hipModuleGetFunction", &fn->hipModuleGetFunction, sizeof fn->hipModuleGetFunction);
  ok &= ec_hip_load_sym(lib, "hipModuleLaunchKernel", &fn->hipModuleLaunchKernel, sizeof fn->hipModuleLaunchKernel);
  ok &= ec_hip_load_sym(lib, "hipModuleUnload", &fn->hipModuleUnload, sizeof fn->hipModuleUnload);

  int has_sc = ec_hip_load_sym(lib, "hipStreamCreateWithFlags",
                               &fn->hipStreamCreateWithFlags, sizeof fn->hipStreamCreateWithFlags) |
               ec_hip_load_sym(lib, "hipStreamCreate",
                               &fn->hipStreamCreate, sizeof fn->hipStreamCreate);
  int has_ec = ec_hip_load_sym(lib, "hipEventCreateWithFlags",
                               &fn->hipEventCreateWithFlags, sizeof fn->hipEventCreateWithFlags) |
               ec_hip_load_sym(lib, "hipEventCreate",
                               &fn->hipEventCreate, sizeof fn->hipEventCreate);

  (void)ec_hip_load_sym(lib, "hipDeviceGetName", &fn->hipDeviceGetName, sizeof fn->hipDeviceGetName);
  (void)ec_hip_load_sym(lib, "hipDeviceGetAttribute", &fn->hipDeviceGetAttribute, sizeof fn->hipDeviceGetAttribute);
  (void)ec_hip_load_sym(lib, "hipMemGetInfo", &fn->hipMemGetInfo, sizeof fn->hipMemGetInfo);
  (void)ec_hip_load_sym(lib, "hipHostMalloc", &fn->hipHostMalloc, sizeof fn->hipHostMalloc);
  (void)ec_hip_load_sym(lib, "hipHostFree", &fn->hipHostFree, sizeof fn->hipHostFree);

  return (ok && has_sc && has_ec) ? 1 : 0;
}

static int ec_hip_bind_dev_locked(void) {
  if (!g_hip.has_gpu || !g_hip.fn.hipSetDevice) return -1;
  return (g_hip.fn.hipSetDevice(g_hip.device_id) == EC_HIP_SUCCESS) ? 0 : -1;
}

static ec_hip_stream_t ec_hip_resolve_stream_locked(cudaStream_t stream) {
  return stream ? (ec_hip_stream_t)stream : g_hip.s0;
}

static int ec_hip_query_attr_or(int attr, int fallback) {
  if (!g_hip.fn.hipDeviceGetAttribute) return fallback;
  int v = 0;
  return (g_hip.fn.hipDeviceGetAttribute(&v, attr, g_hip.device_id) == EC_HIP_SUCCESS) ? v : fallback;
}

static int ec_hip_parse_dev_ordinal(const char *s, int *out_dev) {
  if (!s || !s[0] || !out_dev) return 0;
  char *end = NULL;
  long v = strtol(s, &end, 10);
  if (!end || *end != '\0' || v < 0 || v > 1024) return 0;
  *out_dev = (int)v;
  return 1;
}

// ===========================================================================
// Coherent Allocation Mirror Table (Binary Search + Dirty-Range Tracking)
// ===========================================================================
static ec_hip_alloc_t *find_alloc_locked(const void *ptr) {
  if (!ptr || g_hip.n_allocs == 0) return NULL;
  uintptr_t addr = (uintptr_t)ptr;
  int lo = 0, hi = g_hip.n_allocs - 1;
  while (lo <= hi) {
    int mid = (lo + hi) >> 1;
    ec_hip_alloc_t *a = &g_hip.allocs[mid];
    if (addr < a->base) hi = mid - 1;
    else if (addr >= a->base + a->size) lo = mid + 1;
    else return a;
  }
  return NULL;
}

static void insert_alloc_locked(ec_hip_alloc_t entry) {
  int pos = 0;
  while (pos < g_hip.n_allocs && g_hip.allocs[pos].base < entry.base) pos++;
  memmove(&g_hip.allocs[pos + 1], &g_hip.allocs[pos],
          (size_t)(g_hip.n_allocs - pos) * sizeof(ec_hip_alloc_t));
  g_hip.allocs[pos] = entry;
  g_hip.n_allocs++;
}

static void mark_host_dirty_range_locked(ec_hip_alloc_t *a, size_t lo, size_t hi) {
  if (!a || !a->has_dev_mirror) return;
  if (lo > a->size) lo = a->size;
  if (hi > a->size) hi = a->size;
  if (hi <= lo) return;
  if (!a->host_dirty) {
    a->host_dirty = 1;
    a->host_dirty_lo = lo;
    a->host_dirty_hi = hi;
  } else {
    if (lo < a->host_dirty_lo) a->host_dirty_lo = lo;
    if (hi > a->host_dirty_hi) a->host_dirty_hi = hi;
  }
}

static void mark_dev_dirty_range_locked(ec_hip_alloc_t *a, size_t lo, size_t hi) {
  if (!a || !a->has_dev_mirror) return;
  if (lo > a->size) lo = a->size;
  if (hi > a->size) hi = a->size;
  if (hi <= lo) return;
  if (!a->dev_dirty) {
    a->dev_dirty = 1;
    a->dev_dirty_lo = lo;
    a->dev_dirty_hi = hi;
  } else {
    if (lo < a->dev_dirty_lo) a->dev_dirty_lo = lo;
    if (hi > a->dev_dirty_hi) a->dev_dirty_hi = hi;
  }
}

static int sync_all_streams_locked(void) {
  if (!g_hip.has_gpu) return 0;
  if (ec_hip_bind_dev_locked() != 0) return -1;
  if (g_hip.fn.hipDeviceSynchronize() != EC_HIP_SUCCESS) return -1;
  return 0;
}

static int ensure_dev_up_to_date_locked(ec_hip_alloc_t *a, ec_hip_stream_t s) {
  if (!a || !a->has_dev_mirror || !a->host_dirty) return 0;
  size_t lo = a->host_dirty_lo;
  size_t hi = a->host_dirty_hi;
  if (hi > a->size) hi = a->size;
  if (hi <= lo) {
    a->host_dirty = 0;
    a->host_dirty_lo = 0;
    a->host_dirty_hi = 0;
    return 0;
  }
  if (ec_hip_bind_dev_locked() != 0) return -1;
  void *dst_d = (uint8_t *)a->dev_ptr + lo;
  const void *src_h = (const uint8_t *)a->host_ptr + lo;
  if (g_hip.fn.hipMemcpyAsync(dst_d, src_h, hi - lo, EC_HIP_MEMCPY_H2D, s) != EC_HIP_SUCCESS) {
    return -1;
  }
  if (g_hip.fn.hipStreamSynchronize(s) != EC_HIP_SUCCESS) return -1;
  a->host_dirty = 0;
  a->host_dirty_lo = 0;
  a->host_dirty_hi = 0;
  return 0;
}

static int pull_dev_range_to_host_locked(ec_hip_alloc_t *a, size_t lo, size_t hi) {
  if (!a || !a->has_dev_mirror) return 0;
  if (lo > a->size) lo = a->size;
  if (hi > a->size) hi = a->size;
  if (hi <= lo) return 0;
  if (sync_all_streams_locked() != 0) return -1;
  if (g_hip.fn.hipMemcpyAsync((uint8_t *)a->host_ptr + lo, (const uint8_t *)a->dev_ptr + lo,
                              hi - lo, EC_HIP_MEMCPY_D2H, g_hip.s0) != EC_HIP_SUCCESS ||
      g_hip.fn.hipStreamSynchronize(g_hip.s0) != EC_HIP_SUCCESS) {
    return -1;
  }
  return 0;
}

static int pull_single_alloc_to_host_locked(ec_hip_alloc_t *a) {
  if (!a || !a->has_dev_mirror || !a->dev_dirty) return 0;
  size_t lo = a->dev_dirty_lo;
  size_t hi = a->dev_dirty_hi;
  if (hi > a->size) hi = a->size;
  if (hi > lo && pull_dev_range_to_host_locked(a, lo, hi) != 0) return -1;
  a->dev_dirty = 0;
  a->dev_dirty_lo = 0;
  a->dev_dirty_hi = 0;
  return 0;
}

static int pull_all_dev_dirty_locked(void) {
  if (!g_hip.has_gpu) return 0;
  if (sync_all_streams_locked() != 0) return -1;
  int pulled_any = 0;
  for (int i = 0; i < g_hip.n_allocs; i++) {
    ec_hip_alloc_t *a = &g_hip.allocs[i];
    if (a->has_dev_mirror && a->dev_dirty) {
      size_t lo = a->dev_dirty_lo;
      size_t hi = a->dev_dirty_hi;
      if (hi > a->size) hi = a->size;
      if (hi > lo) {
        if (g_hip.fn.hipMemcpyAsync((uint8_t *)a->host_ptr + lo, (const uint8_t *)a->dev_ptr + lo,
                                    hi - lo, EC_HIP_MEMCPY_D2H, g_hip.s0) != EC_HIP_SUCCESS) {
          return -1;
        }
        pulled_any = 1;
      }
      a->dev_dirty = 0;
      a->dev_dirty_lo = 0;
      a->dev_dirty_hi = 0;
    }
  }
  if (pulled_any) {
    if (g_hip.fn.hipStreamSynchronize(g_hip.s0) != EC_HIP_SUCCESS) return -1;
  }
  return 0;
}

static int resolve_dev_ptr_locked(const void *ptr, void **out_dev,
                                  ec_hip_alloc_t **out_alloc, size_t *out_off) {
  if (out_alloc) *out_alloc = NULL;
  if (out_off) *out_off = 0u;
  if (!ptr) {
    *out_dev = NULL;
    return 0;
  }
  ec_hip_alloc_t *a = find_alloc_locked(ptr);
  if (!a || !a->has_dev_mirror || !a->dev_ptr) return -1;
  size_t off = (size_t)((uintptr_t)ptr - a->base);
  *out_dev = (uint8_t *)a->dev_ptr + off;
  if (out_alloc) *out_alloc = a;
  if (out_off) *out_off = off;
  return 0;
}

static int ec_hip_launch_slot_locked(
    ec_hip_slot_id_t slot, cudaStream_t stream,
    ec_hip_buf_bind_t *bufs, int n_bufs,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    void **kparams) {
  if (!g_hip.has_gpu || !g_hip.slot_fn[slot] || n_bufs <= 0 || n_bufs > 8) return -1;
  ec_hip_alloc_t *allocs[8];
  size_t offs[8];
  for (int i = 0; i < n_bufs; i++) {
    allocs[i] = NULL;
    offs[i] = 0u;
    if (resolve_dev_ptr_locked(bufs[i].ptr, &bufs[i].dev_out, &allocs[i], &offs[i]) != 0) {
      return -1;
    }
    if (allocs[i] && bufs[i].write_bytes > 0u) {
      if (bufs[i].write_bytes > allocs[i]->size || offs[i] > allocs[i]->size - bufs[i].write_bytes) {
        return -1;
      }
    }
  }
  if (!stream && sync_all_streams_locked() != 0) return -1;
  ec_hip_stream_t s = ec_hip_resolve_stream_locked(stream);
  for (int i = 0; i < n_bufs; i++) {
    if (allocs[i] && ensure_dev_up_to_date_locked(allocs[i], s) != 0) return -1;
  }
  if (ec_hip_bind_dev_locked() != 0) return -1;
  ec_hip_err_t lr = g_hip.fn.hipModuleLaunchKernel(
      g_hip.slot_fn[slot], gx, gy, gz, bx, by, bz, 0u, s, kparams, NULL);
  if (lr != EC_HIP_SUCCESS) return -1;
  for (int i = 0; i < n_bufs; i++) {
    if (allocs[i] && bufs[i].write_bytes > 0u) {
      mark_dev_dirty_range_locked(allocs[i], offs[i], offs[i] + bufs[i].write_bytes);
    }
  }
  g_hip.gpu_dispatch_count++;
  return 0;
}

// ===========================================================================
// Verified Proof-Carrying `.hsaco` Override Loader & Teardown
// ===========================================================================
static void ec_hip_unload_overrides_locked(void) {
  for (int i = 0; i < HIP_SLOT_COUNT; i++) {
    if (g_hip.slot_mod[i] && g_hip.has_gpu && g_hip.fn.hipModuleUnload) {
      (void)g_hip.fn.hipModuleUnload(g_hip.slot_mod[i]);
    }
    g_hip.slot_mod[i] = NULL;
    g_hip.slot_fn[i] = NULL;
  }
  g_hip.ee_override_count = 0;
  if (g_hip.ee_d2_loaded) {
    llb_ee_d2_destroy(&g_hip.ee_d2);
    g_hip.ee_d2_loaded = 0;
  }
}

static void ec_hip_load_ee_overrides_locked(void) {
  const char *ee_env = getenv(LLB_EE_D2_ENV_VAR);
  if (!ee_env || !ee_env[0]) return;

  llb_ee_d2_init(&g_hip.ee_d2);
  int drc = llb_ee_d2_load(&g_hip.ee_d2, ee_env);
  if (drc != EE_D2_OK || !g_hip.ee_d2.active_is_candidate) {
    if (drc != EE_D2_FALLBACK_BASELINE) {
      fprintf(stderr, "[ee-creative-hip] REJECTED %s (%s, rc=%d) -> fail-closed CPU fallback\n",
              ee_env, g_hip.ee_d2.last_reason[0] ? g_hip.ee_d2.last_reason : "invalid", drc);
    }
    llb_ee_d2_destroy(&g_hip.ee_d2);
    return;
  }

  const char *exp_lean = getenv("EC_EE_EXPECTED_LEAN_HASH");
  if (exp_lean && exp_lean[0] &&
      (!llb_ee_is_lower_hex64(exp_lean) || !llb_ee_ct_eq_hex64(g_hip.ee_d2.lean_proof_hash, exp_lean))) {
    fprintf(stderr, "[ee-creative-hip] REJECTED %s (lean_proof_hash_mismatch) -> fail-closed CPU fallback\n",
            ee_env);
    llb_ee_d2_destroy(&g_hip.ee_d2);
    return;
  }

  g_hip.ee_d2_loaded = 1;
  if (!g_hip.has_gpu) return;

  for (int i = 0; i < HIP_SLOT_COUNT; i++) {
    const ec_hip_slot_spec_t *spec = &g_hip_slot_specs[i];
    uint8_t *hsaco_bytes = NULL;
    size_t hsaco_size = 0u;
    if (!llb_ee_d2_load_hsaco(&g_hip.ee_d2, spec->slot_key, &hsaco_bytes, &hsaco_size)) {
      continue;
    }
    const char *ep = llb_ee_d2_slot_entry_point(&g_hip.ee_d2, spec->slot_key);
    if (!ep || !ep[0]) ep = spec->default_entry;

    ec_hip_module_t mod = NULL;
    ec_hip_err_t lrc = g_hip.fn.hipModuleLoadData(&mod, hsaco_bytes);
    free(hsaco_bytes);
    hsaco_bytes = NULL;
    if (lrc != EC_HIP_SUCCESS || !mod) {
      fprintf(stderr, "[ee-creative-hip] hipModuleLoadData rejected slot '%s' (rc=%d) -> fallback\n",
              spec->slot_key, (int)lrc);
      continue;
    }
    ec_hip_func_t fn = NULL;
    ec_hip_err_t grc = g_hip.fn.hipModuleGetFunction(&fn, mod, ep);
    if (grc != EC_HIP_SUCCESS || !fn) {
      fprintf(stderr, "[ee-creative-hip] hipModuleGetFunction failed for '%s' entry '%s' (rc=%d) -> fallback\n",
              spec->slot_key, ep, (int)grc);
      (void)g_hip.fn.hipModuleUnload(mod);
      continue;
    }
    g_hip.slot_mod[i] = mod;
    g_hip.slot_fn[i] = fn;
    g_hip.ee_override_count++;
  }
  if (g_hip.ee_override_count > 0) {
    fprintf(stderr, "[ee-creative-hip] loaded %d verified AMDGPU .hsaco override(s) (lean=%.16s)\n",
            g_hip.ee_override_count, g_hip.ee_d2.lean_proof_hash);
  }
}

static void ec_hip_atexit_cleanup(void) {
  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.init_ok) {
    if (g_hip.has_gpu && ec_hip_bind_dev_locked() == 0) {
      (void)g_hip.fn.hipDeviceSynchronize();
    }
    ec_hip_unload_overrides_locked();
    if (g_hip.has_gpu && g_hip.fn.hipStreamDestroy) {
      for (int i = 0; i < g_hip.n_user_streams; i++) {
        if (g_hip.user_streams[i]) (void)g_hip.fn.hipStreamDestroy(g_hip.user_streams[i]);
      }
      g_hip.n_user_streams = 0;
      if (g_hip.s0) {
        (void)g_hip.fn.hipStreamDestroy(g_hip.s0);
        g_hip.s0 = NULL;
      }
    }
    /* Intentionally keep dl_handle loaded until OS exit so ROCm/HSA static destructors do not double-run. */
  }
  pthread_mutex_unlock(&g_hip.mu);
}

// ===========================================================================
// HAL Lifecycle, Memory, Stream, and Event APIs
// ===========================================================================
int ec_hal_init(void) {
  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.init_done) {
    int ok = g_hip.init_ok;
    pthread_mutex_unlock(&g_hip.mu);
    return ok ? 0 : -1;
  }
  g_hip.init_done = 1;

  const char *no_gpu = getenv("EC_HIP_NO_GPU");
  int allow_gpu = !(no_gpu && no_gpu[0] == '1');

  if (allow_gpu) {
    static const char *const k_hip_libs[] = {
      "libamdhip64.so.6", "libamdhip64.so", "libamdhip64.so.5"
    };
    for (size_t i = 0u; i < sizeof(k_hip_libs) / sizeof(k_hip_libs[0]); i++) {
      g_hip.dl_handle = dlopen(k_hip_libs[i], RTLD_LAZY | RTLD_LOCAL);
      if (g_hip.dl_handle) break;
    }
  }

  if (g_hip.dl_handle && ec_hip_load_api(g_hip.dl_handle, &g_hip.fn) &&
      g_hip.fn.hipInit(0u) == EC_HIP_SUCCESS) {
    int count = 0;
    if (g_hip.fn.hipGetDeviceCount(&count) == EC_HIP_SUCCESS && count > 0) {
      int ordinal = 0;
      const char *env_dev = getenv("EC_HIP_DEVICE");
      if (env_dev && env_dev[0] && ec_hip_parse_dev_ordinal(env_dev, &ordinal) && ordinal < count) {
        /* use requested ordinal */
      } else {
        ordinal = 0;
      }
      if (g_hip.fn.hipSetDevice(ordinal) == EC_HIP_SUCCESS) {
        ec_hip_stream_t s0 = NULL;
        ec_hip_err_t src = g_hip.fn.hipStreamCreateWithFlags
          ? g_hip.fn.hipStreamCreateWithFlags(&s0, (unsigned int)EC_HIP_STREAM_NON_BLOCKING)
          : g_hip.fn.hipStreamCreate(&s0);
        if (src == EC_HIP_SUCCESS && s0) {
          g_hip.device_id = ordinal;
          g_hip.s0 = s0;
          g_hip.has_gpu = 1;

          snprintf(g_hip.dev_name, sizeof g_hip.dev_name, "AMD HIP Device %d", ordinal);
          if (g_hip.fn.hipDeviceGetName) {
            char tmp[256];
            memset(tmp, 0, sizeof tmp);
            if (g_hip.fn.hipDeviceGetName(tmp, (int)(sizeof tmp - 1u), ordinal) == EC_HIP_SUCCESS && tmp[0]) {
              snprintf(g_hip.dev_name, sizeof g_hip.dev_name, "%.255s", tmp);
            }
          }
          g_hip.cap_major    = ec_hip_query_attr_or(EC_HIP_ATTR_COMPUTE_CAP_MAJOR, 10);
          g_hip.cap_minor    = ec_hip_query_attr_or(EC_HIP_ATTR_COMPUTE_CAP_MINOR, 3);
          g_hip.mp_count     = ec_hip_query_attr_or(EC_HIP_ATTR_MULTIPROCESSOR_COUNT, 1);
          g_hip.unified_addr = ec_hip_query_attr_or(EC_HIP_ATTR_UNIFIED_ADDRESSING, 1);
          g_hip.vram_total   = (4096ULL << 20);
          if (g_hip.fn.hipMemGetInfo) {
            size_t fr = 0, tot = 0;
            if (g_hip.fn.hipMemGetInfo(&fr, &tot) == EC_HIP_SUCCESS && tot > 0) {
              g_hip.vram_total = tot;
            }
          }
        }
      }
    }
  }

  if (!g_hip.has_gpu) {
    snprintf(g_hip.dev_name, sizeof g_hip.dev_name, "HIP CPU-Coherent Fallback");
    g_hip.cap_major    = 0;
    g_hip.cap_minor    = 0;
    g_hip.mp_count     = 1;
    g_hip.unified_addr = 1;
    g_hip.vram_total   = (4096ULL << 20);
  }

  ec_hip_load_ee_overrides_locked();

  g_hip.init_ok = 1;
  if (!g_hip.atexit_registered) {
    atexit(ec_hip_atexit_cleanup);
    g_hip.atexit_registered = 1;
  }
  pthread_mutex_unlock(&g_hip.mu);
  return 0;
}

cudaError_t ec_hal_get_device_props(cudaDeviceProp *prop, int device) {
  (void)device;
  if (ec_hal_init() != 0 || !prop) return cudaErrorNotSupported;
  memset(prop, 0, sizeof *prop);
  pthread_mutex_lock(&g_hip.mu);
  snprintf(prop->name, sizeof prop->name, "%.200s (HIP%s)",
           g_hip.dev_name, g_hip.has_gpu ? " AMDGPU" : " CPU-Fallback");
  prop->totalGlobalMem      = g_hip.vram_total;
  prop->major               = g_hip.cap_major;
  prop->minor               = g_hip.cap_minor;
  prop->multiProcessorCount = g_hip.mp_count > 0 ? g_hip.mp_count : 1;
  prop->unifiedAddressing   = g_hip.unified_addr;
  pthread_mutex_unlock(&g_hip.mu);
  return cudaSuccess;
}

cudaError_t ec_hal_mem_get_info(size_t *free_b, size_t *total_b) {
  if (ec_hal_init() != 0) return cudaErrorNotSupported;
  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.has_gpu && g_hip.fn.hipMemGetInfo && ec_hip_bind_dev_locked() == 0) {
    size_t fr = 0, tot = 0;
    if (g_hip.fn.hipMemGetInfo(&fr, &tot) == EC_HIP_SUCCESS) {
      if (free_b) *free_b = fr;
      if (total_b) *total_b = tot;
      pthread_mutex_unlock(&g_hip.mu);
      return cudaSuccess;
    }
  }
  size_t tot = g_hip.vram_total, used = g_hip.vram_used;
  pthread_mutex_unlock(&g_hip.mu);
  if (total_b) *total_b = tot;
  if (free_b)  *free_b  = (tot > used) ? (tot - used) : (256ULL << 20);
  return cudaSuccess;
}

cudaError_t ec_hal_malloc_raw(void **ptr, size_t nbytes) {
  if (!ptr) return cudaErrorMemoryAllocation;
  *ptr = NULL;
  if (nbytes > (SIZE_MAX - 255ULL)) return cudaErrorMemoryAllocation;
  if (nbytes == 0u) nbytes = 256u;
  if (ec_hal_init() != 0) return cudaErrorMemoryAllocation;

  size_t aligned = (nbytes + 255ULL) & ~255ULL;

  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.n_allocs >= EC_HIP_MAX_ALLOCS) {
    pthread_mutex_unlock(&g_hip.mu);
    return cudaErrorMemoryAllocation;
  }

  void *host_ptr = NULL;
  int host_pinned = 0;
  if (g_hip.has_gpu && g_hip.fn.hipHostMalloc && ec_hip_bind_dev_locked() == 0) {
    /* Fine-grained coherent pinned host shadow prevents ROCm 6.4 APU pageable-H2D vs OpenMP races! */
    if (g_hip.fn.hipHostMalloc(&host_ptr, aligned, (unsigned int)EC_HIP_HOST_MALLOC_COHERENT) == EC_HIP_SUCCESS &&
        host_ptr) {
      host_pinned = 1;
    } else if (g_hip.fn.hipHostMalloc(&host_ptr, aligned, 0u) == EC_HIP_SUCCESS && host_ptr) {
      host_pinned = 1;
    }
  }
  if (!host_ptr) {
    if (posix_memalign(&host_ptr, 64u, aligned) != 0 || !host_ptr) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorMemoryAllocation;
    }
  }
  memset(host_ptr, 0, aligned);

  void *dev_ptr = NULL;
  int has_mirror = 0;
  if (g_hip.has_gpu) {
    if (ec_hip_bind_dev_locked() != 0 ||
        g_hip.fn.hipMalloc(&dev_ptr, aligned) != EC_HIP_SUCCESS || !dev_ptr) {
      if (host_pinned && g_hip.fn.hipHostFree) (void)g_hip.fn.hipHostFree(host_ptr);
      else free(host_ptr);
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorMemoryAllocation;
    }
    /* Live-silicon discipline: ALWAYS async memset on non-blocking s0 + sync (NEVER null stream!). */
    if (g_hip.fn.hipMemsetAsync(dev_ptr, 0, aligned, g_hip.s0) != EC_HIP_SUCCESS ||
        g_hip.fn.hipStreamSynchronize(g_hip.s0) != EC_HIP_SUCCESS) {
      (void)g_hip.fn.hipFree(dev_ptr);
      if (host_pinned && g_hip.fn.hipHostFree) (void)g_hip.fn.hipHostFree(host_ptr);
      else free(host_ptr);
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorMemoryAllocation;
    }
    has_mirror = 1;
  }

  insert_alloc_locked((ec_hip_alloc_t){
    .base               = (uintptr_t)host_ptr,
    .host_ptr           = host_ptr,
    .dev_ptr            = dev_ptr,
    .size               = aligned,
    .has_dev_mirror     = has_mirror,
    .is_pinned_only     = 0,
    .host_is_hip_pinned = host_pinned,
    .host_dirty         = 0,
    .host_dirty_lo      = 0,
    .host_dirty_hi      = 0,
    .dev_dirty          = 0,
    .dev_dirty_lo       = 0,
    .dev_dirty_hi       = 0,
  });
  g_hip.vram_used += aligned;
  *ptr = host_ptr;
  pthread_mutex_unlock(&g_hip.mu);
  return cudaSuccess;
}

cudaError_t ec_hal_free_raw(void *ptr) {
  if (!ptr) return cudaSuccess;
  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.has_gpu) (void)sync_all_streams_locked();
  uintptr_t addr = (uintptr_t)ptr;
  for (int i = 0; i < g_hip.n_allocs; i++) {
    if (g_hip.allocs[i].base == addr) {
      ec_hip_alloc_t a = g_hip.allocs[i];
      if (!a.is_pinned_only && g_hip.vram_used >= a.size) g_hip.vram_used -= a.size;
      memmove(&g_hip.allocs[i], &g_hip.allocs[i + 1],
              (size_t)(g_hip.n_allocs - i - 1) * sizeof(ec_hip_alloc_t));
      g_hip.n_allocs--;
      if (a.has_dev_mirror && a.dev_ptr && g_hip.has_gpu && g_hip.fn.hipFree) {
        (void)g_hip.fn.hipFree(a.dev_ptr);
      }
      if (a.host_is_hip_pinned && g_hip.has_gpu && g_hip.fn.hipHostFree) {
        (void)g_hip.fn.hipHostFree(a.host_ptr);
      } else {
        free(a.host_ptr);
      }
      pthread_mutex_unlock(&g_hip.mu);
      return cudaSuccess;
    }
  }
  pthread_mutex_unlock(&g_hip.mu);
  return cudaSuccess;
}

void *ec_hal_mmap_bind(const void *host_ptr, size_t nbytes) {
  (void)host_ptr;
  (void)nbytes;
  return NULL;
}

cudaError_t ec_hal_host_alloc_raw(void **ptr, size_t nbytes, unsigned int flags) {
  if (!ptr) return cudaErrorMemoryAllocation;
  *ptr = NULL;
  if (nbytes > (SIZE_MAX - 255ULL)) return cudaErrorMemoryAllocation;
  if (nbytes == 0u) nbytes = 256u;
  size_t aligned = (nbytes + 255ULL) & ~255ULL;

  if (ec_hal_init() == 0) {
    pthread_mutex_lock(&g_hip.mu);
    if (g_hip.has_gpu && g_hip.fn.hipHostMalloc && g_hip.n_allocs < EC_HIP_MAX_ALLOCS &&
        ec_hip_bind_dev_locked() == 0) {
      void *pinned = NULL;
      if (g_hip.fn.hipHostMalloc(&pinned, aligned, flags) == EC_HIP_SUCCESS && pinned) {
        memset(pinned, 0, aligned);
        insert_alloc_locked((ec_hip_alloc_t){
          .base               = (uintptr_t)pinned,
          .host_ptr           = pinned,
          .dev_ptr            = NULL,
          .size               = aligned,
          .has_dev_mirror     = 0,
          .is_pinned_only     = 1,
          .host_is_hip_pinned = 1,
          .host_dirty         = 0,
          .host_dirty_lo      = 0,
          .host_dirty_hi      = 0,
          .dev_dirty          = 0,
          .dev_dirty_lo       = 0,
          .dev_dirty_hi       = 0,
        });
        *ptr = pinned;
        pthread_mutex_unlock(&g_hip.mu);
        return cudaSuccess;
      }
    }
    pthread_mutex_unlock(&g_hip.mu);
  }

  void *p = NULL;
  if (posix_memalign(&p, 64u, aligned) != 0 || !p) return cudaErrorMemoryAllocation;
  memset(p, 0, aligned);
  *ptr = p;
  return cudaSuccess;
}

cudaError_t ec_hal_host_free_raw(void *ptr) {
  if (!ptr) return cudaSuccess;
  pthread_mutex_lock(&g_hip.mu);
  ec_hip_alloc_t *a = find_alloc_locked(ptr);
  int tracked = (a != NULL && a->base == (uintptr_t)ptr);
  pthread_mutex_unlock(&g_hip.mu);
  if (tracked) return ec_hal_free_raw(ptr);
  free(ptr);
  return cudaSuccess;
}

void ec_hal_sync_ptr_for_cpu(const void *ptr) {
  if (!ptr) return;
  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.init_ok && g_hip.has_gpu) {
    ec_hip_alloc_t *a = find_alloc_locked(ptr);
    if (a && a->has_dev_mirror && a->dev_dirty) {
      (void)pull_single_alloc_to_host_locked(a);
    } else {
      (void)sync_all_streams_locked();
    }
  }
  pthread_mutex_unlock(&g_hip.mu);
}

void ec_hal_mark_host_dirty(const void *ptr) {
  if (!ptr) return;
  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.init_ok && g_hip.has_gpu) {
    ec_hip_alloc_t *a = find_alloc_locked(ptr);
    if (a && a->has_dev_mirror) {
      size_t off = (size_t)((uintptr_t)ptr - a->base);
      if (!a->dev_dirty) {
        mark_host_dirty_range_locked(a, off, a->size);
      } else if (a->dev_dirty_hi <= off) {
        /* Disjoint GPU-dirty prefix: preserve it in host_ptr without touching [off, size). */
        (void)pull_single_alloc_to_host_locked(a);
        mark_host_dirty_range_locked(a, off, a->size);
      } else if (off < a->dev_dirty_lo) {
        /* Disjoint CPU prefix before GPU-dirty suffix: keep both dirty ranges separate! */
        mark_host_dirty_range_locked(a, off, a->dev_dirty_lo);
      } else {
        /* Overlapping write into GPU-dirty range: preserve untouched prefix before `off` first. */
        if (a->dev_dirty_lo < off) {
          (void)pull_dev_range_to_host_locked(a, a->dev_dirty_lo, off);
        }
        a->dev_dirty = 0;
        a->dev_dirty_lo = 0;
        a->dev_dirty_hi = 0;
        mark_host_dirty_range_locked(a, off, a->size);
      }
    }
  }
  pthread_mutex_unlock(&g_hip.mu);
}

void ec_hal_sync_all_for_cpu(cudaStream_t stream) {
  (void)stream;
  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.init_ok && g_hip.has_gpu) {
    (void)pull_all_dev_dirty_locked();
  }
  pthread_mutex_unlock(&g_hip.mu);
}

cudaError_t ec_hal_memcpy_async(void *dst, const void *src, size_t count,
                                cudaMemcpyKind kind, cudaStream_t stream) {
  (void)kind;
  if (count == 0u || !dst || !src || dst == src) return cudaSuccess;

  pthread_mutex_lock(&g_hip.mu);
  if (!g_hip.init_ok || !g_hip.has_gpu) {
    pthread_mutex_unlock(&g_hip.mu);
    memcpy(dst, src, count);
    return cudaSuccess;
  }

  ec_hip_alloc_t *da = find_alloc_locked(dst);
  ec_hip_alloc_t *sa = find_alloc_locked(src);
  ec_hip_stream_t s  = ec_hip_resolve_stream_locked(stream);

  /* Legacy default stream (stream == NULL, including sync cudaMemcpy) drains all active streams
   * BEFORE dispatching on non-blocking g_hip.s0 to prevent cross-stream races on Raphael! */
  if (!stream && (da || sa)) {
    if (sync_all_streams_locked() != 0) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
  }

  /* Case 1: Real Device-to-Device copy inside AMD VRAM */
  if (da && da->has_dev_mirror && sa && sa->has_dev_mirror) {
    size_t d_off = (size_t)((uintptr_t)dst - da->base);
    size_t s_off = (size_t)((uintptr_t)src - sa->base);
    if (count > da->size || d_off > da->size - count ||
        count > sa->size || s_off > sa->size - count) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    if (ensure_dev_up_to_date_locked(sa, s) != 0) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    if (da->host_dirty) {
      if (d_off <= da->host_dirty_lo && d_off + count >= da->host_dirty_hi) {
        da->host_dirty = 0; da->host_dirty_lo = 0; da->host_dirty_hi = 0;
      } else if (ensure_dev_up_to_date_locked(da, s) != 0) {
        pthread_mutex_unlock(&g_hip.mu);
        return cudaErrorNotSupported;
      }
    }
    if (ec_hip_bind_dev_locked() != 0 ||
        g_hip.fn.hipMemcpyAsync((uint8_t *)da->dev_ptr + d_off,
                                (const uint8_t *)sa->dev_ptr + s_off,
                                count, EC_HIP_MEMCPY_D2D, s) != EC_HIP_SUCCESS) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    mark_dev_dirty_range_locked(da, d_off, d_off + count);
    pthread_mutex_unlock(&g_hip.mu);
    return cudaSuccess;
  }

  /* Case 2: Host-to-Device (pinned or pageable host -> real AMD VRAM) */
  if (da && da->has_dev_mirror) {
    size_t d_off = (size_t)((uintptr_t)dst - da->base);
    if (count > da->size || d_off > da->size - count) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    if (da->host_dirty) {
      if (d_off <= da->host_dirty_lo && d_off + count >= da->host_dirty_hi) {
        da->host_dirty = 0; da->host_dirty_lo = 0; da->host_dirty_hi = 0;
      } else if (ensure_dev_up_to_date_locked(da, s) != 0) {
        pthread_mutex_unlock(&g_hip.mu);
        return cudaErrorNotSupported;
      }
    }
    if (ec_hip_bind_dev_locked() != 0 ||
        g_hip.fn.hipMemcpyAsync((uint8_t *)da->dev_ptr + d_off, src,
                                count, EC_HIP_MEMCPY_H2D, s) != EC_HIP_SUCCESS) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    mark_dev_dirty_range_locked(da, d_off, d_off + count);
    pthread_mutex_unlock(&g_hip.mu);
    return cudaSuccess;
  }

  /* Case 3: Device-to-Host (real AMD VRAM -> pinned or pageable host) */
  if (sa && sa->has_dev_mirror) {
    size_t s_off = (size_t)((uintptr_t)src - sa->base);
    if (count > sa->size || s_off > sa->size - count) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    if (sa->host_dirty) {
      if (ensure_dev_up_to_date_locked(sa, s) != 0) {
        pthread_mutex_unlock(&g_hip.mu);
        return cudaErrorNotSupported;
      }
    }
    if (ec_hip_bind_dev_locked() != 0 ||
        g_hip.fn.hipMemcpyAsync(dst, (const uint8_t *)sa->dev_ptr + s_off,
                                count, EC_HIP_MEMCPY_D2H, s) != EC_HIP_SUCCESS) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    pthread_mutex_unlock(&g_hip.mu);
    return cudaSuccess;
  }

  /* Case 4: Host-to-Host */
  if (da || sa) (void)sync_all_streams_locked();
  pthread_mutex_unlock(&g_hip.mu);
  memcpy(dst, src, count);
  return cudaSuccess;
}

cudaError_t ec_hal_memset_async(void *dst, int value, size_t count, cudaStream_t stream) {
  if (count == 0u || !dst) return cudaSuccess;

  pthread_mutex_lock(&g_hip.mu);
  if (!g_hip.init_ok || !g_hip.has_gpu) {
    pthread_mutex_unlock(&g_hip.mu);
    memset(dst, value, count);
    return cudaSuccess;
  }

  ec_hip_alloc_t *da = find_alloc_locked(dst);
  if (da && da->has_dev_mirror) {
    size_t d_off = (size_t)((uintptr_t)dst - da->base);
    if (count > da->size || d_off > da->size - count) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    if (!stream && sync_all_streams_locked() != 0) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    ec_hip_stream_t s = ec_hip_resolve_stream_locked(stream);
    if (da->host_dirty) {
      if (d_off <= da->host_dirty_lo && d_off + count >= da->host_dirty_hi) {
        da->host_dirty = 0; da->host_dirty_lo = 0; da->host_dirty_hi = 0;
      } else if (ensure_dev_up_to_date_locked(da, s) != 0) {
        pthread_mutex_unlock(&g_hip.mu);
        return cudaErrorNotSupported;
      }
    }
    /* NEVER call null-stream hipMemset; always async on dedicated non-blocking s0 or user stream! */
    if (ec_hip_bind_dev_locked() != 0 ||
        g_hip.fn.hipMemsetAsync((uint8_t *)da->dev_ptr + d_off, value, count, s) != EC_HIP_SUCCESS) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    mark_dev_dirty_range_locked(da, d_off, d_off + count);
    pthread_mutex_unlock(&g_hip.mu);
    return cudaSuccess;
  }

  if (da) (void)sync_all_streams_locked();
  pthread_mutex_unlock(&g_hip.mu);
  memset(dst, value, count);
  return cudaSuccess;
}

cudaError_t ec_hal_stream_create(cudaStream_t *pStream, unsigned int flags) {
  if (!pStream) return cudaErrorNotSupported;
  *pStream = NULL;
  if (ec_hal_init() != 0) return cudaErrorNotSupported;

  pthread_mutex_lock(&g_hip.mu);
  if (!g_hip.has_gpu) {
    *pStream = (cudaStream_t)(uintptr_t)1;
    pthread_mutex_unlock(&g_hip.mu);
    return cudaSuccess;
  }
  if (g_hip.n_user_streams >= EC_HIP_MAX_STREAMS || ec_hip_bind_dev_locked() != 0) {
    pthread_mutex_unlock(&g_hip.mu);
    return cudaErrorNotSupported;
  }
  /* Live-silicon discipline: drain s0 before creating a new non-blocking stream! */
  if (g_hip.s0 && g_hip.fn.hipStreamSynchronize(g_hip.s0) != EC_HIP_SUCCESS) {
    pthread_mutex_unlock(&g_hip.mu);
    return cudaErrorNotSupported;
  }
  ec_hip_stream_t s = NULL;
  unsigned int use_flags = flags | (unsigned int)EC_HIP_STREAM_NON_BLOCKING;
  ec_hip_err_t rc = g_hip.fn.hipStreamCreateWithFlags
    ? g_hip.fn.hipStreamCreateWithFlags(&s, use_flags)
    : g_hip.fn.hipStreamCreate(&s);
  if (rc != EC_HIP_SUCCESS || !s) {
    pthread_mutex_unlock(&g_hip.mu);
    return cudaErrorNotSupported;
  }
  g_hip.user_streams[g_hip.n_user_streams++] = s;
  *pStream = (cudaStream_t)s;
  pthread_mutex_unlock(&g_hip.mu);
  return cudaSuccess;
}

cudaError_t ec_hal_stream_destroy(cudaStream_t stream) {
  if (!stream) return cudaSuccess;
  pthread_mutex_lock(&g_hip.mu);
  if (!g_hip.has_gpu) {
    pthread_mutex_unlock(&g_hip.mu);
    return cudaSuccess;
  }
  ec_hip_stream_t s = (ec_hip_stream_t)stream;
  int found = 0;
  for (int i = 0; i < g_hip.n_user_streams; i++) {
    if (g_hip.user_streams[i] == s) {
      g_hip.user_streams[i] = g_hip.user_streams[--g_hip.n_user_streams];
      found = 1;
      break;
    }
  }
  if (found && ec_hip_bind_dev_locked() == 0) {
    (void)g_hip.fn.hipStreamSynchronize(s);
    (void)g_hip.fn.hipStreamDestroy(s);
  }
  pthread_mutex_unlock(&g_hip.mu);
  return cudaSuccess;
}

cudaError_t ec_hal_stream_sync(cudaStream_t stream) {
  pthread_mutex_lock(&g_hip.mu);
  if (!g_hip.init_ok || !g_hip.has_gpu) {
    pthread_mutex_unlock(&g_hip.mu);
    return cudaSuccess;
  }
  int ok = 0;
  if (!stream) {
    ok = (pull_all_dev_dirty_locked() == 0);
  } else {
    ec_hip_stream_t s = ec_hip_resolve_stream_locked(stream);
    ok = (ec_hip_bind_dev_locked() == 0 &&
          g_hip.fn.hipStreamSynchronize(s) == EC_HIP_SUCCESS);
    if (ok) {
      int has_dirty = 0;
      for (int i = 0; i < g_hip.n_allocs; i++) {
        if (g_hip.allocs[i].has_dev_mirror && g_hip.allocs[i].dev_dirty) {
          has_dirty = 1;
          break;
        }
      }
      if (has_dirty) ok = (pull_all_dev_dirty_locked() == 0);
    }
  }
  pthread_mutex_unlock(&g_hip.mu);
  return ok ? cudaSuccess : cudaErrorNotSupported;
}

cudaError_t ec_hal_device_sync(void) {
  pthread_mutex_lock(&g_hip.mu);
  int ok = (pull_all_dev_dirty_locked() == 0);
  pthread_mutex_unlock(&g_hip.mu);
  return ok ? cudaSuccess : cudaErrorNotSupported;
}

cudaError_t ec_hal_event_create(cudaEvent_t *event, unsigned int flags) {
  if (!event) return cudaErrorNotSupported;
  *event = NULL;
  if (ec_hal_init() != 0) return cudaErrorNotSupported;

  ec_hip_ev_t *ev = (ec_hip_ev_t *)calloc(1u, sizeof *ev);
  if (!ev) return cudaErrorMemoryAllocation;

  pthread_mutex_lock(&g_hip.mu);
  if (g_hip.has_gpu && ec_hip_bind_dev_locked() == 0) {
    ec_hip_err_t rc = g_hip.fn.hipEventCreateWithFlags
      ? g_hip.fn.hipEventCreateWithFlags(&ev->hip_ev, flags)
      : g_hip.fn.hipEventCreate(&ev->hip_ev);
    if (rc != EC_HIP_SUCCESS || !ev->hip_ev) {
      pthread_mutex_unlock(&g_hip.mu);
      free(ev);
      return cudaErrorNotSupported;
    }
    ev->is_gpu = 1;
  } else {
    clock_gettime(CLOCK_MONOTONIC, &ev->ts);
    ev->is_gpu = 0;
  }
  pthread_mutex_unlock(&g_hip.mu);
  *event = (cudaEvent_t)ev;
  return cudaSuccess;
}

cudaError_t ec_hal_event_destroy(cudaEvent_t event) {
  if (!event) return cudaSuccess;
  ec_hip_ev_t *ev = (ec_hip_ev_t *)event;
  pthread_mutex_lock(&g_hip.mu);
  if (ev->is_gpu && ev->hip_ev && g_hip.has_gpu && ec_hip_bind_dev_locked() == 0) {
    (void)g_hip.fn.hipEventDestroy(ev->hip_ev);
  }
  pthread_mutex_unlock(&g_hip.mu);
  free(ev);
  return cudaSuccess;
}

cudaError_t ec_hal_event_record(cudaEvent_t event, cudaStream_t stream) {
  if (!event) return cudaErrorNotSupported;
  ec_hip_ev_t *ev = (ec_hip_ev_t *)event;
  pthread_mutex_lock(&g_hip.mu);
  if (ev->is_gpu && ev->hip_ev && g_hip.has_gpu) {
    if (!stream && sync_all_streams_locked() != 0) {
      pthread_mutex_unlock(&g_hip.mu);
      return cudaErrorNotSupported;
    }
    ec_hip_stream_t s = ec_hip_resolve_stream_locked(stream);
    int ok = (ec_hip_bind_dev_locked() == 0 &&
              g_hip.fn.hipEventRecord(ev->hip_ev, s) == EC_HIP_SUCCESS);
    pthread_mutex_unlock(&g_hip.mu);
    return ok ? cudaSuccess : cudaErrorNotSupported;
  }
  pthread_mutex_unlock(&g_hip.mu);
  clock_gettime(CLOCK_MONOTONIC, &ev->ts);
  return cudaSuccess;
}

cudaError_t ec_hal_event_sync(cudaEvent_t event) {
  if (!event) return cudaErrorNotSupported;
  ec_hip_ev_t *ev = (ec_hip_ev_t *)event;
  pthread_mutex_lock(&g_hip.mu);
  if (ev->is_gpu && ev->hip_ev && g_hip.has_gpu) {
    int ok = (ec_hip_bind_dev_locked() == 0 &&
              g_hip.fn.hipEventSynchronize(ev->hip_ev) == EC_HIP_SUCCESS);
    pthread_mutex_unlock(&g_hip.mu);
    return ok ? cudaSuccess : cudaErrorNotSupported;
  }
  pthread_mutex_unlock(&g_hip.mu);
  return cudaSuccess;
}

cudaError_t ec_hal_event_elapsed(float *ms, cudaEvent_t start, cudaEvent_t end) {
  if (!ms || !start || !end) return cudaErrorNotSupported;
  ec_hip_ev_t *ea = (ec_hip_ev_t *)start;
  ec_hip_ev_t *eb = (ec_hip_ev_t *)end;
  pthread_mutex_lock(&g_hip.mu);
  if (ea->is_gpu && eb->is_gpu && ea->hip_ev && eb->hip_ev && g_hip.has_gpu) {
    int ok = (ec_hip_bind_dev_locked() == 0 &&
              g_hip.fn.hipEventElapsedTime(ms, ea->hip_ev, eb->hip_ev) == EC_HIP_SUCCESS);
    pthread_mutex_unlock(&g_hip.mu);
    return ok ? cudaSuccess : cudaErrorNotSupported;
  }
  pthread_mutex_unlock(&g_hip.mu);
  *ms = (float)((double)(eb->ts.tv_sec - ea->ts.tv_sec) * 1e3 +
                (double)(eb->ts.tv_nsec - ea->ts.tv_nsec) * 1e-6);
  return cudaSuccess;
}

cudaError_t ec_hal_stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
  if (!event) return cudaErrorNotSupported;
  ec_hip_ev_t *ev = (ec_hip_ev_t *)event;
  pthread_mutex_lock(&g_hip.mu);
  if (ev->is_gpu && ev->hip_ev && g_hip.has_gpu) {
    ec_hip_stream_t s = ec_hip_resolve_stream_locked(stream);
    int ok = (ec_hip_bind_dev_locked() == 0 &&
              g_hip.fn.hipStreamWaitEvent(s, ev->hip_ev, flags) == EC_HIP_SUCCESS);
    pthread_mutex_unlock(&g_hip.mu);
    return ok ? cudaSuccess : cudaErrorNotSupported;
  }
  pthread_mutex_unlock(&g_hip.mu);
  return cudaSuccess;
}

// ===========================================================================
// Helper Math Utilities for Exact Coherent CPU Fallback Implementations
// ===========================================================================
static inline __half ec_hip_f32_to_f16_safe(float v) {
  if (isfinite(v)) {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
  }
  return __float2half_rn(v);
}

static inline uint16_t ec_hip_f32_to_bf16_safe(float v) {
  uint32_t u = __float_as_uint(v);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  if ((u & 0x7FFFFFFFu) == 0x7F800000u) return (uint16_t)(u >> 16);
  return ec_cmn_f32_to_bf16(v);
}

static inline int ec_hip_clamp_i(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline int ec_hip_sign_extend4(uint8_t nib) {
  return (nib & 8u) ? ((int)nib - 16) : (int)nib;
}

// ===========================================================================
// Core Heavy Compute Operators (with Verified AMDGPU `.hsaco` GPU Dispatch!)
// ===========================================================================
int ec_ops_gemm_bf16(
    const uint16_t *X, const uint16_t *W, const float *bias,
    float *Y_f32, uint16_t *Y_bf16, int M, int N, int K, cudaStream_t stream) {
  if (!X || !W || M <= 0 || N <= 0 || K <= 0 || (!Y_f32 && !Y_bf16)) return -1;
  if (ec_hal_init() != 0) return -1;

  size_t out_elems = (size_t)M * (size_t)N;
  unsigned int uM = (unsigned int)M, uN = (unsigned int)N, uK = (unsigned int)K;
  unsigned int fl = (bias ? 1u : 0u) | (Y_f32 ? 2u : 0u) | (Y_bf16 ? 4u : 0u);
  ec_hip_buf_bind_t bufs[5] = {
    { X,      0u,                                    NULL },
    { W,      0u,                                    NULL },
    { bias,   0u,                                    NULL },
    { Y_f32,  Y_f32  ? out_elems * sizeof(float)    : 0u, NULL },
    { Y_bf16, Y_bf16 ? out_elems * sizeof(uint16_t) : 0u, NULL },
  };
  void *kparams[] = {
    &bufs[0].dev_out, &bufs[1].dev_out, &bufs[2].dev_out,
    &bufs[3].dev_out, &bufs[4].dev_out, &uM, &uN, &uK, &fl
  };
  pthread_mutex_lock(&g_hip.mu);
  int launched = (ec_hip_launch_slot_locked(HIP_SLOT_GEMM_BF16, stream, bufs, 5,
                                            (uN + 15u) / 16u, (uM + 15u) / 16u, 1u,
                                            16u, 16u, 1u, kparams) == 0);
  pthread_mutex_unlock(&g_hip.mu);
  if (launched) return 0;

  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(m, M)
    const uint16_t *xr = X + (long)m * K;
    for (int n = 0; n < N; n++) {
      const uint16_t *wr = W + (long)n * K;
      float acc = bias ? bias[n] : 0.0f;
      for (int k = 0; k < K; k++) {
        acc += ec_cmn_bf16_to_f32(xr[k]) * ec_cmn_bf16_to_f32(wr[k]);
      }
      long off = (long)m * N + n;
      if (Y_f32)  Y_f32[off]  = acc;
      if (Y_bf16) Y_bf16[off] = ec_hip_f32_to_bf16_safe(acc);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Y_f32);
  ec_hal_mark_host_dirty(Y_bf16);
  return 0;
}

int ec_launch_gemm_f16(
    const __half *X, const __half *W, const float *bias, const float *res,
    float *Y, __half *Y_f16, int M, int N, int K, int epilogue, cudaStream_t stream) {
  if (!X || !W || M <= 0 || N <= 0 || K <= 0 || (!Y && !Y_f16)) return -1;
  if (ec_hal_init() != 0) return -1;

  size_t out_elems = (size_t)M * (size_t)N;
  unsigned int uM = (unsigned int)M, uN = (unsigned int)N, uK = (unsigned int)K;
  unsigned int uEp = (unsigned int)epilogue;
  unsigned int fl = (bias ? 1u : 0u) | (res ? 2u : 0u) | (Y ? 4u : 0u) | (Y_f16 ? 8u : 0u);
  ec_hip_buf_bind_t bufs[6] = {
    { X,     0u,                                  NULL },
    { W,     0u,                                  NULL },
    { bias,  0u,                                  NULL },
    { res,   0u,                                  NULL },
    { Y,     Y     ? out_elems * sizeof(float)  : 0u, NULL },
    { Y_f16, Y_f16 ? out_elems * sizeof(__half) : 0u, NULL },
  };
  void *kparams[] = {
    &bufs[0].dev_out, &bufs[1].dev_out, &bufs[2].dev_out,
    &bufs[3].dev_out, &bufs[4].dev_out, &bufs[5].dev_out,
    &uM, &uN, &uK, &uEp, &fl
  };
  pthread_mutex_lock(&g_hip.mu);
  int launched = (ec_hip_launch_slot_locked(HIP_SLOT_GEMM_F16, stream, bufs, 6,
                                            (uN + 15u) / 16u, (uM + 15u) / 16u, 1u,
                                            16u, 16u, 1u, kparams) == 0);
  pthread_mutex_unlock(&g_hip.mu);
  if (launched) return 0;

  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(m, M)
    const __half *xr = X + (long)m * K;
    for (int n = 0; n < N; n++) {
      const __half *wr = W + (long)n * K;
      float acc = 0.0f;
      for (int k = 0; k < K; k++) {
        acc += __half2float(xr[k]) * __half2float(wr[k]);
      }
      long off = (long)m * N + n;
      if (bias && epilogue >= 1) acc += bias[n];
      if (epilogue == 2) acc = ec_cmn_silu(acc);
      else if (epilogue == 3) acc = ec_gelu_tanh_h(acc);
      else if (epilogue == 4 && res) acc += res[off];
      if (Y)     Y[off]     = acc;
      if (Y_f16) Y_f16[off] = ec_hip_f32_to_f16_safe(acc);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Y);
  ec_hal_mark_host_dirty(Y_f16);
  return 0;
}

int ec_ops_quantize_bf16_q8g64(
    const uint16_t *src_bf16, int8_t *dst_q8, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  if (!src_bf16 || !dst_q8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 63)) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const int groups = cols >> 6;
  const long total_g = (long)rows * groups;
  EC_PAR_FOR_BEGIN(g, total_g)
    const uint16_t *sb = src_bf16 + g * 64;
    float vals[64];
    float amax = 0.0f;
    for (int i = 0; i < 64; i++) {
      vals[i] = ec_cmn_bf16_to_f32(sb[i]);
      float a = fabsf(vals[i]);
      if (a > amax) amax = a;
    }
    float sc = amax * (1.0f / 127.0f);
    float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    dst_sc[g] = sc;
    int8_t *dq = dst_q8 + g * 64;
    for (int i = 0; i < 64; i++) {
      dq[i] = (int8_t)lrintf(fminf(127.0f, fmaxf(-127.0f, vals[i] * inv)));
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(dst_q8);
  ec_hal_mark_host_dirty(dst_sc);
  return 0;
}

int ec_ops_gemm_q8g64(
    const int8_t *X_q8, const float *x_sc, const int8_t *W_q8, const float *w_sc,
    const float *bias, float *Y_f32, uint16_t *Y_bf16,
    int M, int N, int K, cudaStream_t stream) {
  if (!X_q8 || !x_sc || !W_q8 || !w_sc || M <= 0 || N <= 0 || K <= 0 ||
      (K & 63) || (!Y_f32 && !Y_bf16)) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const int ng = K >> 6;
  EC_PAR_FOR_BEGIN(m, M)
    const int8_t *xr = X_q8 + (long)m * K;
    const float *xsr = x_sc + (long)m * ng;
    for (int n = 0; n < N; n++) {
      const int8_t *wr = W_q8 + (long)n * K;
      const float *wsr = w_sc + (long)n * ng;
      float acc = bias ? bias[n] : 0.0f;
      for (int g = 0; g < ng; g++) {
        int32_t idot = 0;
        const int8_t *xg = xr + g * 64;
        const int8_t *wg = wr + g * 64;
        for (int i = 0; i < 64; i++) idot += (int32_t)xg[i] * (int32_t)wg[i];
        acc += (float)idot * (xsr[g] * wsr[g]);
      }
      long off = (long)m * N + n;
      if (Y_f32)  Y_f32[off]  = acc;
      if (Y_bf16) Y_bf16[off] = ec_hip_f32_to_bf16_safe(acc);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Y_f32);
  ec_hal_mark_host_dirty(Y_bf16);
  return 0;
}

int ec_ops_fa2_bf16(
    const uint16_t *Q, const uint16_t *K, const uint16_t *V,
    float *O_f32, uint16_t *O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad,
    int Hq, int Hkv, int D, float scale, int window, cudaStream_t stream) {
  if (!Q || !K || !V || Lq <= 0 || Lkv <= 0 || Lq_pad < Lq || Lkv_pad < Lkv ||
      Hq <= 0 || Hkv <= 0 || (Hq % Hkv) || (D != 64 && D != 128) || (!O_f32 && !O_bf16)) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const int gqa = Hq / Hkv;
  const long pairs = (long)Lq * Hq;
  EC_PAR_FOR_BEGIN(pair, pairs)
    int qpos = (int)(pair / Hq);
    int hq   = (int)(pair % Hq);
    int hkv  = hq / gqa;
    const uint16_t *qp = Q + ((long)hq * Lq_pad + qpos) * D;
    const uint16_t *kb = K + (long)hkv * Lkv_pad * D;
    const uint16_t *vb = V + (long)hkv * Lkv_pad * D;
    int k_start = 0, k_end = Lkv;
    if (window > 0) {
      k_start = qpos - window;
      if (k_start < 0) k_start = 0;
      k_end = qpos + window + 1;
      if (k_end > Lkv) k_end = Lkv;
    }
    float qr[128], acc[128];
    for (int d = 0; d < D; d++) { qr[d] = ec_cmn_bf16_to_f32(qp[d]); acc[d] = 0.0f; }
    float m_max = -1e30f, l_sum = 0.0f;
    for (int kpos = k_start; kpos < k_end; kpos++) {
      const uint16_t *kp = kb + (long)kpos * D;
      float dot = 0.0f;
      for (int d = 0; d < D; d++) dot += qr[d] * ec_cmn_bf16_to_f32(kp[d]);
      float sc = dot * scale;
      float nm = sc > m_max ? sc : m_max;
      float al = expf(m_max - nm);
      float p  = expf(sc - nm);
      l_sum = l_sum * al + p;
      m_max = nm;
      const uint16_t *vp = vb + (long)kpos * D;
      for (int d = 0; d < D; d++) acc[d] = acc[d] * al + p * ec_cmn_bf16_to_f32(vp[d]);
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    long o_off = ((long)qpos * Hq + hq) * D;
    for (int d = 0; d < D; d++) {
      float v = acc[d] * inv;
      if (O_f32)  O_f32[o_off + d]  = v;
      if (O_bf16) O_bf16[o_off + d] = ec_cmn_f32_to_bf16(v);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(O_f32);
  ec_hal_mark_host_dirty(O_bf16);
  return 0;
}

int ec_launch_fa2_f16(
    const __half *Q, const __half *K, const __half *V,
    float *O, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, int head_dim, float scale, int block_causal_size, cudaStream_t stream) {
  if (!Q || !K || !V || n_q <= 0 || n_kv <= 0 || n_q_pad < n_q || n_kv_pad < n_kv ||
      n_heads <= 0 || (head_dim != 64 && head_dim != 128) || (!O && !O_f16)) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const long pairs = (long)n_q * n_heads;
  EC_PAR_FOR_BEGIN(pair, pairs)
    int qpos = (int)(pair / n_heads);
    int h    = (int)(pair % n_heads);
    const __half *qp = Q + ((long)h * n_q_pad + qpos) * head_dim;
    const __half *kb = K + (long)h * n_kv_pad * head_dim;
    const __half *vb = V + (long)h * n_kv_pad * head_dim;
    int k_end = n_kv;
    if (block_causal_size > 0) {
      int lim = ((qpos / block_causal_size) + 1) * block_causal_size;
      if (lim < k_end) k_end = lim;
    }
    float qr[128], acc[128];
    for (int d = 0; d < head_dim; d++) { qr[d] = __half2float(qp[d]); acc[d] = 0.0f; }
    float m_max = -1e30f, l_sum = 0.0f;
    for (int kpos = 0; kpos < k_end; kpos++) {
      const __half *kp = kb + (long)kpos * head_dim;
      float dot = 0.0f;
      for (int d = 0; d < head_dim; d++) dot += qr[d] * __half2float(kp[d]);
      float sc = dot * scale;
      float nm = sc > m_max ? sc : m_max;
      float al = expf(m_max - nm);
      float p  = expf(sc - nm);
      l_sum = l_sum * al + p;
      m_max = nm;
      const __half *vp = vb + (long)kpos * head_dim;
      for (int d = 0; d < head_dim; d++) acc[d] = acc[d] * al + p * __half2float(vp[d]);
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    long o_off = ((long)qpos * n_heads + h) * head_dim;
    for (int d = 0; d < head_dim; d++) {
      float v = acc[d] * inv;
      if (O)     O[o_off + d]     = v;
      if (O_f16) O_f16[o_off + d] = ec_hip_f32_to_f16_safe(v);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(O);
  ec_hal_mark_host_dirty(O_f16);
  return 0;
}

int ec_ops_conv2d_3x3_nhwc_bf16(
    const uint16_t *X_nhwc, const uint16_t *W_ohwi,
    const float *bias, const float *res_f32,
    float *Y_f32, uint16_t *Y_bf16,
    int H, int W, int Cin, int Cout, cudaStream_t stream) {
  if (!X_nhwc || !W_ohwi || H <= 0 || W <= 0 || Cin <= 0 || Cout <= 0 ||
      (!Y_f32 && !Y_bf16)) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const long M = (long)H * W;
  const int K = 9 * Cin;
  EC_PAR_FOR_BEGIN(m, M)
    int oy = (int)(m / W), ox = (int)(m % W);
    for (int oc = 0; oc < Cout; oc++) {
      const uint16_t *w_oc = W_ohwi + (long)oc * K;
      float acc = bias ? bias[oc] : 0.0f;
      for (int tap = 0; tap < 9; tap++) {
        int iy = oy + (tap / 3) - 1;
        int ix = ox + (tap % 3) - 1;
        if ((unsigned)iy >= (unsigned)H || (unsigned)ix >= (unsigned)W) continue;
        const uint16_t *xp = X_nhwc + ((long)iy * W + ix) * Cin;
        const uint16_t *wp = w_oc + tap * Cin;
        for (int ic = 0; ic < Cin; ic++) {
          acc += ec_cmn_bf16_to_f32(xp[ic]) * ec_cmn_bf16_to_f32(wp[ic]);
        }
      }
      long off = m * Cout + oc;
      if (res_f32) acc += res_f32[off];
      if (Y_f32)  Y_f32[off]  = acc;
      if (Y_bf16) Y_bf16[off] = ec_hip_f32_to_bf16_safe(acc);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Y_f32);
  ec_hal_mark_host_dirty(Y_bf16);
  return 0;
}

// ===========================================================================
// Wave 2–5 Cross-Platform A/V & Realtime Backend Hooks (`ec_av_backend.h`)
// ===========================================================================
int ec_backend_sana_linear_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    float *kv_scratch, float *z_scratch,
    float *O_f32, __half *O_f16,
    int N, int N_pad, int H, int D, cudaStream_t stream) {
  if (!Q_h || !K_h || !V_h || (!O_f32 && !O_f16) ||
      N <= 0 || N_pad < N || H <= 0 || D <= 0 || D > 128) return -1;
  ec_hal_sync_all_for_cpu(stream);
  float *tmp_kv = NULL, *tmp_z = NULL;
  if (!kv_scratch) {
    tmp_kv = (float *)calloc((size_t)H * (size_t)D * (size_t)D, sizeof(float));
    if (!tmp_kv) return -1;
    kv_scratch = tmp_kv;
  }
  if (!z_scratch) {
    tmp_z = (float *)calloc((size_t)H * (size_t)D, sizeof(float));
    if (!tmp_z) { free(tmp_kv); return -1; }
    z_scratch = tmp_z;
  }

  EC_PAR_FOR_BEGIN(h, H)
    float *kv = kv_scratch + (size_t)h * (size_t)D * (size_t)D;
    float *zv = z_scratch  + (size_t)h * (size_t)D;
    memset(kv, 0, (size_t)D * (size_t)D * sizeof(float));
    memset(zv, 0, (size_t)D * sizeof(float));
    const __half *kh = K_h + (size_t)h * (size_t)N_pad * (size_t)D;
    const __half *vh = V_h + (size_t)h * (size_t)N_pad * (size_t)D;
    for (int n = 0; n < N; n++) {
      const __half *kr = kh + (size_t)n * (size_t)D;
      const __half *vr = vh + (size_t)n * (size_t)D;
      for (int dk = 0; dk < D; dk++) {
        float rk = __half2float(kr[dk]);
        if (rk <= 0.0f) continue;
        zv[dk] += rk;
        float *kv_row = kv + (size_t)dk * (size_t)D;
        for (int dv = 0; dv < D; dv++) kv_row[dv] += rk * __half2float(vr[dv]);
      }
    }
    const __half *qh = Q_h + (size_t)h * (size_t)N_pad * (size_t)D;
    const size_t E = (size_t)H * (size_t)D;
    for (int n = 0; n < N; n++) {
      const __half *qr = qh + (size_t)n * (size_t)D;
      float rq[128];
      float den = 1e-6f;
      for (int dk = 0; dk < D; dk++) {
        float v = __half2float(qr[dk]);
        rq[dk] = v > 0.0f ? v : 0.0f;
        den += rq[dk] * zv[dk];
      }
      float inv_den = 1.0f / den;
      size_t out_base = (size_t)n * E + (size_t)h * (size_t)D;
      for (int dv = 0; dv < D; dv++) {
        float num = 0.0f;
        for (int dk = 0; dk < D; dk++) num += rq[dk] * kv[(size_t)dk * (size_t)D + (size_t)dv];
        float y = num * inv_den;
        if (O_f32) O_f32[out_base + (size_t)dv] = y;
        if (O_f16) O_f16[out_base + (size_t)dv] = ec_hip_f32_to_f16_safe(y);
      }
    }
  EC_PAR_FOR_END

  if (!tmp_kv) ec_hal_mark_host_dirty(kv_scratch);
  if (!tmp_z)  ec_hal_mark_host_dirty(z_scratch);
  ec_hal_mark_host_dirty(O_f32);
  ec_hal_mark_host_dirty(O_f16);
  free(tmp_kv);
  free(tmp_z);
  return 0;
}

int ec_backend_dwconv3x3_silu_f16(
    const float *x, const float *dw_w,
    float *y_f32, __half *y_f16,
    int H_sp, int W_sp, int C, cudaStream_t stream) {
  if (!x || (!y_f32 && !y_f16) || H_sp <= 0 || W_sp <= 0 || C <= 0) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const long n_pix = (long)H_sp * W_sp;
  EC_PAR_FOR_BEGIN(pix, n_pix)
    int py = (int)(pix / W_sp), px = (int)(pix % W_sp);
    for (int c = 0; c < C; c++) {
      float acc = 0.0f;
      for (int ky = -1; ky <= 1; ky++) {
        int iy = py + ky;
        if (iy < 0 || iy >= H_sp) continue;
        for (int kx = -1; kx <= 1; kx++) {
          int ix = px + kx;
          if (ix < 0 || ix >= W_sp) continue;
          int kidx = (ky + 1) * 3 + (kx + 1);
          float w = dw_w ? dw_w[(long)c * 9 + kidx] : ((ky == 0 && kx == 0) ? 1.0f : 0.0625f);
          acc += x[((long)iy * W_sp + ix) * C + c] * w;
        }
      }
      float v = ec_cmn_silu(acc);
      long off = pix * C + c;
      if (y_f32) y_f32[off] = v;
      if (y_f16) y_f16[off] = ec_hip_f32_to_f16_safe(v);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(y_f32);
  ec_hal_mark_host_dirty(y_f16);
  return 0;
}

int ec_backend_av_cross_attn_f16(
    const __half *Qv_h, const __half *Kv_h, const __half *Vv_h,
    const __half *Qa_h, const __half *Ka_h, const __half *Va_h,
    float *Ov_f32, __half *Ov_f16,
    float *Oa_f32, __half *Oa_f16,
    int Lv, int La, int Lv_pad, int La_pad,
    int H, int D, float scale, cudaStream_t stream) {
  if (!Qv_h || !Ka_h || !Va_h || (!Ov_f32 && !Ov_f16) ||
      Lv <= 0 || La <= 0 || Lv_pad < Lv || La_pad < La || H <= 0 || (D != 64 && D != 128))
    return -1;
  if (ec_launch_fa2_f16(Qv_h, Ka_h, Va_h, Ov_f32, Ov_f16,
                        Lv, La, Lv_pad, La_pad, H, D, scale, 0, stream) != 0)
    return -1;
  if (Qa_h && Kv_h && Vv_h && (Oa_f32 || Oa_f16)) {
    if (ec_launch_fa2_f16(Qa_h, Kv_h, Vv_h, Oa_f32, Oa_f16,
                          La, Lv, La_pad, Lv_pad, H, D, scale, 0, stream) != 0)
      return -1;
  }
  return 0;
}

int ec_backend_quant_row_i8(
    const float *src_f32, const __half *src_f16,
    int8_t *dst_i8, float *dst_sc,
    int rows, int cols, int apply_gelu, cudaStream_t stream) {
  if ((!src_f32 && !src_f16) || !dst_i8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 3)) return -1;
  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(r, rows)
    float amax = 0.0f;
    for (int c = 0; c < cols; c++) {
      float v = src_f32 ? src_f32[(long)r * cols + c] : __half2float(src_f16[(long)r * cols + c]);
      if (apply_gelu) v = ec_gelu_tanh_h(v);
      float a = fabsf(v);
      if (a > amax) amax = a;
    }
    float sc  = (amax > 1e-30f) ? (amax / 127.0f) : 1e-30f;
    float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    dst_sc[r] = sc;
    int8_t *dr = dst_i8 + (long)r * cols;
    for (int c = 0; c < cols; c++) {
      float v = src_f32 ? src_f32[(long)r * cols + c] : __half2float(src_f16[(long)r * cols + c]);
      if (apply_gelu) v = ec_gelu_tanh_h(v);
      dr[c] = (int8_t)lrintf(fminf(127.0f, fmaxf(-127.0f, v * inv)));
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(dst_i8);
  ec_hal_mark_host_dirty(dst_sc);
  return 0;
}

int ec_backend_causal_conv1d_snake_f32(
    const float *x, const float *w, const float *bias, const float *snake_alpha,
    float *y, int Cin, int Cout, int T, int K, int dilation, cudaStream_t stream) {
  if (!x || !w || !y || Cin <= 0 || Cout <= 0 || T <= 0 || K <= 0 || dilation <= 0) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const long total = (long)Cout * T;
  EC_PAR_FOR_BEGIN(idx, total)
    int oc = (int)(idx / T);
    int t  = (int)(idx % T);
    float acc = bias ? bias[oc] : 0.0f;
    const float *w_oc = w + (long)oc * Cin * K;
    for (int ic = 0; ic < Cin; ic++) {
      const float *x_ic = x + (long)ic * T;
      const float *w_ic = w_oc + (long)ic * K;
      for (int k = 0; k < K; k++) {
        int t_in = t - (K - 1 - k) * dilation;
        if (t_in >= 0) acc += x_ic[t_in] * w_ic[k];
      }
    }
    if (snake_alpha) {
      float a = snake_alpha[oc];
      if (fabsf(a) > 1e-6f) {
        float s = sinf(a * acc);
        acc += (s * s) / a;
      }
    }
    y[idx] = acc;
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(y);
  return 0;
}

int ec_backend_istft_overlap_add_f32(
    const float *spec_re, const float *spec_im, const float *window,
    float *wav_out, int n_frames, int n_fft, int hop, cudaStream_t stream) {
  if (!spec_re || !spec_im || !window || !wav_out ||
      n_frames <= 0 || n_fft < 4 || (n_fft & 1) || hop <= 0 || hop > n_fft)
    return -1;
  ec_hal_sync_all_for_cpu(stream);
  const int half_n = n_fft >> 1;
  const int n_bins = half_n + 1;
  const int out_len = (n_frames - 1) * hop + n_fft;
  const double inv_n = 1.0 / (double)n_fft;
  const double two_pi = 6.28318530717958647692;
  EC_PAR_FOR_BEGIN(s, out_len)
    int f_start = (s >= n_fft) ? ((int)((s - n_fft) / hop) + 1) : 0;
    int f_end   = (int)(s / hop);
    if (f_end >= n_frames) f_end = n_frames - 1;
    double num = 0.0, den = 0.0;
    for (int f = f_start; f <= f_end; f++) {
      int n = (int)s - f * hop;
      if (n < 0 || n >= n_fft) continue;
      const float *re_f = spec_re + (long)f * n_bins;
      const float *im_f = spec_im + (long)f * n_bins;
      double xval = (double)re_f[0] + ((n & 1) ? -(double)re_f[half_n] : (double)re_f[half_n]);
      double base_ang = two_pi * (double)n * inv_n;
      double sum2 = 0.0;
      for (int k = 1; k < half_n; k++) {
        double ang = base_ang * (double)k;
        sum2 += (double)re_f[k] * cos(ang) - (double)im_f[k] * sin(ang);
      }
      xval = (xval + 2.0 * sum2) * inv_n;
      double wv = (double)window[n];
      num += wv * xval;
      den += wv * wv;
    }
    wav_out[s] = (float)((den > 1e-8) ? (num / den) : num);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(wav_out);
  return 0;
}

int ec_backend_causal_conv3d_tiled_f32(
    const float *x, const float *w, const float *bias,
    float *y, int Cin, int Cout, int T, int H, int W, int Kt,
    int apply_silu, cudaStream_t stream) {
  if (!x || !w || !y || Cin <= 0 || Cout <= 0 || T <= 0 || H <= 0 || W <= 0 || Kt <= 0) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const long hw = (long)H * W;
  const long sp_tot = (long)T * hw;
  const long total = (long)Cout * sp_tot;
  const int k_vol = Kt * 9;
  EC_PAR_FOR_BEGIN(gidx, total)
    int oc = (int)(gidx / sp_tot);
    long idx = gidx % sp_tot;
    int ot = (int)(idx / hw);
    long rem = idx % hw;
    int oy = (int)(rem / W), ox = (int)(rem % W);
    float acc = bias ? bias[oc] : 0.0f;
    const float *w_oc = w + (long)oc * Cin * k_vol;
    for (int ic = 0; ic < Cin; ic++) {
      const float *x_ic = x + (long)ic * sp_tot;
      const float *w_ic = w_oc + (long)ic * k_vol;
      for (int kt = 0; kt < Kt; kt++) {
        int it = ot - (Kt - 1 - kt);
        if (it < 0) continue;
        const float *x_t = x_ic + (long)it * hw;
        const float *w_t = w_ic + kt * 9;
        for (int ky = -1; ky <= 1; ky++) {
          int iy = oy + ky;
          if (iy < 0 || iy >= H) continue;
          for (int kx = -1; kx <= 1; kx++) {
            int ix = ox + kx;
            if (ix < 0 || ix >= W) continue;
            acc += x_t[(long)iy * W + ix] * w_t[(ky + 1) * 3 + (kx + 1)];
          }
        }
      }
    }
    if (apply_silu) acc = ec_cmn_silu(acc);
    y[gidx] = acc;
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(y);
  return 0;
}

int ec_backend_vel_blend_f32(
    const float *x, const float *h, float *v, float scale,
    size_t n_elems, cudaStream_t stream) {
  if (!x || !h || !v || n_elems == 0u || n_elems > 0x7FFFFFFFu) return -1;
  if (ec_hal_init() != 0) return -1;

  unsigned int n = (unsigned int)n_elems;
  float sc = scale;
  ec_hip_buf_bind_t bufs[3] = {
    { x, 0u,                    NULL },
    { h, 0u,                    NULL },
    { v, n_elems * sizeof(float), NULL },
  };
  void *kparams[] = { &bufs[0].dev_out, &bufs[1].dev_out, &bufs[2].dev_out, &sc, &n };
  pthread_mutex_lock(&g_hip.mu);
  int launched = (ec_hip_launch_slot_locked(HIP_SLOT_VEL_BLEND_F32, stream, bufs, 3,
                                            (n + 255u) / 256u, 1u, 1u,
                                            256u, 1u, 1u, kparams) == 0);
  pthread_mutex_unlock(&g_hip.mu);
  if (launched) return 0;

  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(i, n_elems)
    v[i] = (x[i] - h[i]) * scale;
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(v);
  return 0;
}

int ec_backend_l1_rel_delta_f32(
    const float *a, const float *b, float *stats2,
    size_t n_elems, cudaStream_t stream) {
  if (!a || !b || !stats2 || n_elems == 0u || n_elems > 0x7FFFFFFFu) return -1;
  if (ec_hal_init() != 0) return -1;

  unsigned int n = (unsigned int)n_elems;
  ec_hip_buf_bind_t bufs[3] = {
    { a,      0u,                  NULL },
    { b,      0u,                  NULL },
    { stats2, 2u * sizeof(float),  NULL },
  };
  void *kparams[] = { &bufs[0].dev_out, &bufs[1].dev_out, &bufs[2].dev_out, &n };
  pthread_mutex_lock(&g_hip.mu);
  int launched = (ec_hip_launch_slot_locked(HIP_SLOT_L1_REL_DELTA_F32, stream, bufs, 3,
                                            1u, 1u, 1u, 256u, 1u, 1u, kparams) == 0);
  pthread_mutex_unlock(&g_hip.mu);
  if (launched) return 0;

  ec_hal_sync_all_for_cpu(stream);
  double dl = 0.0, bl = 0.0;
  #pragma omp parallel for reduction(+:dl,bl) schedule(static)
  for (long i = 0; i < (long)n_elems; i++) {
    dl += fabs((double)a[i] - (double)b[i]);
    bl += fabs((double)b[i]);
  }
  stats2[0] = (float)dl;
  stats2[1] = (float)bl;
  ec_hal_mark_host_dirty(stats2);
  return 0;
}

int ec_backend_rf_sampler_step_f32(
    float *x, const float *v, float *prev_x, float *prev_h0, float *prev_h1,
    size_t n_elems, const ec_rf_step_coeffs_t *c, cudaStream_t stream) {
  if (!x || !v || !c || n_elems == 0u || n_elems > 0x7FFFFFFFu ||
      c->mode < 0 || c->mode > 2) return -1;
  if (ec_hal_init() != 0) return -1;

  unsigned int n = (unsigned int)n_elems;
  size_t nbytes = n_elems * sizeof(float);
  unsigned int fl = ((unsigned int)c->mode) |
                    (c->has_corr ? 4u : 0u) |
                    (c->save_x0  ? 8u : 0u) |
                    (prev_x      ? 16u : 0u) |
                    (prev_h0     ? 32u : 0u) |
                    (prev_h1     ? 64u : 0u);
  float a_x = c->a_x, a_xc = c->a_xc;
  float b_0 = c->b_0, b_1 = c->b_1, b_2 = c->b_2;
  float sigma_cur = c->sigma_cur;
  float c_0 = c->c_0, c_1 = c->c_1, c_2 = c->c_2;
  ec_hip_buf_bind_t bufs[5] = {
    { x,       nbytes,                                      NULL },
    { v,       0u,                                          NULL },
    { prev_x,  (prev_x  && c->mode == 2) ? nbytes : 0u,     NULL },
    { prev_h0, (prev_h0 && c->mode != 1) ? nbytes : 0u,     NULL },
    { prev_h1, (prev_h1 && c->mode == 2) ? nbytes : 0u,     NULL },
  };
  void *kparams[] = {
    &bufs[0].dev_out, &bufs[1].dev_out, &bufs[2].dev_out, &bufs[3].dev_out, &bufs[4].dev_out,
    &n, &fl, &a_x, &a_xc, &b_0, &b_1, &b_2, &sigma_cur, &c_0, &c_1, &c_2
  };
  pthread_mutex_lock(&g_hip.mu);
  int launched = (ec_hip_launch_slot_locked(HIP_SLOT_RF_SAMPLER_STEP_F32, stream, bufs, 5,
                                            (n + 255u) / 256u, 1u, 1u,
                                            256u, 1u, 1u, kparams) == 0);
  pthread_mutex_unlock(&g_hip.mu);
  if (launched) return 0;

  ec_hal_sync_all_for_cpu(stream);
  if (c->mode == 1) {
    EC_PAR_FOR_BEGIN(i, n_elems)
      x[i] = x[i] + c->b_0 * v[i];
    EC_PAR_FOR_END
  } else if (c->mode == 0) {
    EC_PAR_FOR_BEGIN(i, n_elems)
      float xi = x[i];
      float x0 = xi - c->sigma_cur * v[i];
      float h0 = prev_h0 ? prev_h0[i] : 0.0f;
      x[i] = c->a_x * xi + c->b_0 * x0 + c->b_1 * h0;
      if (prev_h0) prev_h0[i] = x0;
    EC_PAR_FOR_END
  } else if (c->mode == 2) {
    EC_PAR_FOR_BEGIN(i, n_elems)
      float xi = x[i];
      float x0 = xi - c->sigma_cur * v[i];
      float h0 = prev_h0 ? prev_h0[i] : 0.0f;
      float h1 = prev_h1 ? prev_h1[i] : 0.0f;
      float x_corr = (c->has_corr && prev_x)
        ? (c->a_xc * prev_x[i] + c->c_0 * x0 + c->c_1 * h0 + c->c_2 * h1)
        : xi;
      x[i] = c->a_x * x_corr + c->b_0 * x0 + c->b_1 * h0 + c->b_2 * h1;
      if (prev_x)  prev_x[i]  = x_corr;
      if (prev_h1) prev_h1[i] = h0;
      if (prev_h0) prev_h0[i] = x0;
    EC_PAR_FOR_END
  } else {
    return -1;
  }
  ec_hal_mark_host_dirty(x);
  if (prev_x)  ec_hal_mark_host_dirty(prev_x);
  if (prev_h0) ec_hal_mark_host_dirty(prev_h0);
  if (prev_h1) ec_hal_mark_host_dirty(prev_h1);
  return 0;
}

int ec_backend_quant_w4_g64(
    const __half *src_f16, uint8_t *dst_i4, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  if (!src_f16 || !dst_i4 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 63)) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const int ng = cols >> 6;
  const long total_g = (long)rows * ng;
  EC_PAR_FOR_BEGIN(gid, total_g)
    int r = (int)(gid / ng);
    int g = (int)(gid % ng);
    const __half *sg = src_f16 + (long)r * cols + (long)g * 64;
    float vals[64];
    float amax = 0.0f;
    for (int i = 0; i < 64; i++) {
      vals[i] = __half2float(sg[i]);
      float a = fabsf(vals[i]);
      if (a > amax) amax = a;
    }
    float sc  = (amax > 1e-30f) ? (amax / 7.0f) : 1e-30f;
    float inv = (amax > 1e-30f) ? (7.0f / amax) : 0.0f;
    dst_sc[(long)g * rows + r] = sc;
    uint8_t nib[64];
    for (int i = 0; i < 64; i++) {
      int q = ec_hip_clamp_i((int)lrintf(vals[i] * inv), -7, 7);
      nib[i] = (uint8_t)(q & 0x0F);
    }
    uint8_t *dg = dst_i4 + (long)r * (cols >> 1) + (long)g * 32;
    for (int sub = 0; sub < 2; sub++) {
      for (int j = 0; j < 16; j++) {
        dg[sub * 16 + j] = (uint8_t)(nib[sub * 32 + j] | (nib[sub * 32 + 16 + j] << 4));
      }
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(dst_i4);
  ec_hal_mark_host_dirty(dst_sc);
  return 0;
}

int ec_backend_gemm_w4a8(
    const int8_t *X_i8, const float *x_sc,
    const uint8_t *W_i4, const float *w_sc,
    const float *bias, const float *res,
    float *Y_f32, __half *Y_f16,
    int M, int N, int K, int epilogue, cudaStream_t stream) {
  if (!X_i8 || !x_sc || !W_i4 || !w_sc || M <= 0 || N <= 0 || K <= 0 ||
      (K & 63) || (!Y_f32 && !Y_f16)) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const int ng = K >> 6;
  EC_PAR_FOR_BEGIN(m, M)
    const int8_t *xr = X_i8 + (long)m * K;
    const float xs = x_sc[m];
    for (int n = 0; n < N; n++) {
      const uint8_t *wr = W_i4 + (long)n * (K >> 1);
      float acc = 0.0f;
      for (int g = 0; g < ng; g++) {
        int32_t gsum = 0;
        const int8_t *xg = xr + (long)g * 64;
        const uint8_t *wg = wr + (long)g * 32;
        for (int sub = 0; sub < 2; sub++) {
          const int8_t *xsub = xg + sub * 32;
          const uint8_t *wsub = wg + sub * 16;
          for (int j = 0; j < 16; j++) {
            uint8_t b = wsub[j];
            int w_lo = ec_hip_sign_extend4(b & 0x0Fu);
            int w_hi = ec_hip_sign_extend4((b >> 4) & 0x0Fu);
            gsum += (int32_t)xsub[j] * w_lo + (int32_t)xsub[16 + j] * w_hi;
          }
        }
        acc += (float)gsum * w_sc[(long)g * N + n];
      }
      float v = acc * xs;
      long off = (long)m * N + n;
      if (bias && epilogue >= 1) v += bias[n];
      if (epilogue == 2) v = ec_cmn_silu(v);
      else if (epilogue == 3) v = ec_gelu_tanh_h(v);
      else if (epilogue == 4 && res) v += res[off];
      if (Y_f32) Y_f32[off] = v;
      if (Y_f16) Y_f16[off] = ec_hip_f32_to_f16_safe(v);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Y_f32);
  ec_hal_mark_host_dirty(Y_f16);
  return 0;
}

int ec_backend_taylorseer_predict_f32(
    const float *f0, const float *f1, const float *f2, float *out,
    float w0, float w1, float w2, size_t n_elems, cudaStream_t stream) {
  if (!f0 || !out || n_elems == 0u || n_elems > 0x7FFFFFFFu) return -1;
  if (ec_hal_init() != 0) return -1;

  unsigned int n = (unsigned int)n_elems;
  unsigned int fl = (f1 ? 1u : 0u) | (f2 ? 2u : 0u);
  float fw0 = w0, fw1 = w1, fw2 = w2;
  ec_hip_buf_bind_t bufs[4] = {
    { f0,  0u,                      NULL },
    { f1,  0u,                      NULL },
    { f2,  0u,                      NULL },
    { out, n_elems * sizeof(float), NULL },
  };
  void *kparams[] = {
    &bufs[0].dev_out, &bufs[1].dev_out, &bufs[2].dev_out, &bufs[3].dev_out,
    &n, &fl, &fw0, &fw1, &fw2
  };
  pthread_mutex_lock(&g_hip.mu);
  int launched = (ec_hip_launch_slot_locked(HIP_SLOT_TAYLORSEER_PREDICT, stream, bufs, 4,
                                            (n + 255u) / 256u, 1u, 1u,
                                            256u, 1u, 1u, kparams) == 0);
  pthread_mutex_unlock(&g_hip.mu);
  if (launched) return 0;

  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(i, n_elems)
    float v = w0 * f0[i];
    if (f1) v += w1 * f1[i];
    if (f2) v += w2 * f2[i];
    out[i] = v;
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(out);
  return 0;
}

int ec_backend_sparge_mask_f16(
    const __half *Q_h, const __half *K_h, uint8_t *mask_out,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int H, int D, float scale, float keep_ratio, int block_causal_size,
    cudaStream_t stream) {
  if (!Q_h || !K_h || !mask_out || n_q <= 0 || n_kv <= 0 || H <= 0 || D <= 0 || D > 128)
    return -1;
  ec_hal_sync_all_for_cpu(stream);
  const int n_qb = (n_q + 15) >> 4;
  const int n_kb = (n_kv + 15) >> 4;
  float kr = keep_ratio;
  if (kr < 0.05f) kr = 0.05f;
  if (kr > 1.0f)  kr = 1.0f;

  float *Q16 = (float *)calloc((size_t)H * (size_t)n_qb * (size_t)D, sizeof(float));
  float *K16 = (float *)calloc((size_t)H * (size_t)n_kb * (size_t)D, sizeof(float));
  if (!Q16 || !K16) { free(Q16); free(K16); return -1; }

  for (int h = 0; h < H; h++) {
    for (int qb = 0; qb < n_qb; qb++) {
      int t0 = qb << 4;
      int cnt = (n_q - t0 < 16) ? (n_q - t0) : 16;
      float inv = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;
      float *dst = Q16 + ((size_t)h * (size_t)n_qb + (size_t)qb) * (size_t)D;
      for (int t = 0; t < cnt; t++) {
        const __half *row = Q_h + ((size_t)h * (size_t)n_q_pad + (size_t)(t0 + t)) * (size_t)D;
        for (int d = 0; d < D; d++) dst[d] += __half2float(row[d]);
      }
      for (int d = 0; d < D; d++) dst[d] *= inv;
    }
    for (int kb = 0; kb < n_kb; kb++) {
      int t0 = kb << 4;
      int cnt = (n_kv - t0 < 16) ? (n_kv - t0) : 16;
      float inv = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;
      float *dst = K16 + ((size_t)h * (size_t)n_kb + (size_t)kb) * (size_t)D;
      for (int t = 0; t < cnt; t++) {
        const __half *row = K_h + ((size_t)h * (size_t)n_kv_pad + (size_t)(t0 + t)) * (size_t)D;
        for (int d = 0; d < D; d++) dst[d] += __half2float(row[d]);
      }
      for (int d = 0; d < D; d++) dst[d] *= inv;
    }
  }

  const long rows = (long)H * n_qb;
  EC_PAR_FOR_BEGIN(rid, rows)
    int h  = (int)(rid / n_qb);
    int qb = (int)(rid % n_qb);
    int q0 = qb << 4;
    int max_kb = n_kb;
    if (block_causal_size > 0) {
      int last_q = (q0 + 15 < n_q - 1) ? (q0 + 15) : (n_q - 1);
      int max_k_tok = ((last_q / block_causal_size) + 1) * block_causal_size;
      if (max_k_tok > n_kv) max_k_tok = n_kv;
      max_kb = (max_k_tok + 15) >> 4;
    }
    const float *qv = Q16 + ((size_t)h * (size_t)n_qb + (size_t)qb) * (size_t)D;
    float *scores = (float *)malloc((size_t)n_kb * sizeof(float));
    uint8_t *m_row = mask_out + ((size_t)h * (size_t)n_qb + (size_t)qb) * (size_t)n_kb;
    if (scores) {
      float g_mx = -1e30f, g_mn = 1e30f;
      for (int kb = 0; kb < n_kb; kb++) {
        if (kb < max_kb) {
          const float *kv = K16 + ((size_t)h * (size_t)n_kb + (size_t)kb) * (size_t)D;
          float dot = 0.0f;
          for (int d = 0; d < D; d++) dot += qv[d] * kv[d];
          float sc = dot * scale;
          scores[kb] = sc;
          if (sc > g_mx) g_mx = sc;
          if (sc < g_mn) g_mn = sc;
        } else {
          scores[kb] = -1e30f;
        }
      }
      float t1 = g_mx - (g_mx - g_mn) * kr;
      float t2 = g_mx - 5.5f;
      float thresh = t1 > t2 ? t1 : t2;
      for (int kb = 0; kb < n_kb; kb++) {
        int keep = 0;
        if (kb < max_kb) {
          if (kb == 0 || kb == qb || (kb + 1 == qb) || (qb + 1 == kb)) keep = 1;
          else keep = (scores[kb] >= thresh) ? 1 : 0;
        }
        m_row[kb] = (uint8_t)keep;
      }
      free(scores);
    } else {
      for (int kb = 0; kb < n_kb; kb++) m_row[kb] = (uint8_t)(kb < max_kb ? 1 : 0);
    }
  EC_PAR_FOR_END

  free(Q16);
  free(K16);
  ec_hal_mark_host_dirty(mask_out);
  return 0;
}

int ec_backend_sage_sparge_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    int8_t *q_i8, int8_t *k_i8, float *q_sc, float *k_sc, float *k_mean_buf,
    const uint8_t *sparge_mask16,
    float *O_f32, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int H, int D, float scale, int block_causal_size, cudaStream_t stream) {
  (void)q_i8; (void)k_i8; (void)q_sc; (void)k_sc; (void)k_mean_buf; (void)sparge_mask16;
  return ec_launch_fa2_f16(Q_h, K_h, V_h, O_f32, O_f16,
                           n_q, n_kv, n_q_pad, n_kv_pad, H, D,
                           scale, block_causal_size, stream);
}

int ec_backend_causvid_kv_append_f16(
    __half *k_ring, __half *v_ring,
    const __half *chunk_k, const __half *chunk_v,
    int H, int cap_tokens, int chunk_tokens, int chunk_pad, int D, int write_pos,
    cudaStream_t stream) {
  if (!k_ring || !v_ring || !chunk_k || !chunk_v || H <= 0 || cap_tokens <= 0 ||
      chunk_tokens <= 0 || chunk_pad < chunk_tokens || D <= 0) return -1;
  ec_hal_sync_all_for_cpu(stream);
  int wp = (write_pos % cap_tokens + cap_tokens) % cap_tokens;
  const long pairs = (long)H * chunk_tokens;
  EC_PAR_FOR_BEGIN(idx, pairs)
    int h = (int)(idx / chunk_tokens);
    int t = (int)(idx % chunk_tokens);
    int dst_t = (wp + t) % cap_tokens;
    size_t src_off = ((size_t)h * (size_t)chunk_pad + (size_t)t) * (size_t)D;
    size_t dst_off = ((size_t)h * (size_t)cap_tokens + (size_t)dst_t) * (size_t)D;
    memcpy(k_ring + dst_off, chunk_k + src_off, (size_t)D * sizeof(__half));
    memcpy(v_ring + dst_off, chunk_v + src_off, (size_t)D * sizeof(__half));
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(k_ring);
  ec_hal_mark_host_dirty(v_ring);
  return 0;
}

int ec_backend_conv3d_causal_tc_f16(
    const __half *x_f16, const __half *w_f16, const float *bias,
    float *y_f32, __half *y_f16,
    int Cin, int Cout, int T, int H, int W, int Kt, int apply_silu,
    cudaStream_t stream) {
  if (!x_f16 || !w_f16 || (!y_f32 && !y_f16) ||
      Cin <= 0 || Cout <= 0 || T <= 0 || H <= 0 || W <= 0 || Kt <= 0) return -1;
  ec_hal_sync_all_for_cpu(stream);
  const long hw = (long)H * W;
  const long M = (long)T * hw;
  const int n_taps = Kt * 9;
  EC_PAR_FOR_BEGIN(gm, M)
    int ot = (int)(gm / hw);
    long rem = gm % hw;
    int oy = (int)(rem / W), ox = (int)(rem % W);
    for (int oc = 0; oc < Cout; oc++) {
      float acc = bias ? bias[oc] : 0.0f;
      const __half *w_oc = w_f16 + (long)oc * n_taps * Cin;
      for (int tap = 0; tap < n_taps; tap++) {
        int kt = tap / 9;
        int r9 = tap - kt * 9;
        int it = ot - (Kt - 1 - kt);
        int iy = oy + (r9 / 3) - 1;
        int ix = ox + (r9 % 3) - 1;
        if (it < 0 || iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
        const __half *xr = x_f16 + ((long)it * hw + (long)iy * W + ix) * Cin;
        const __half *wr = w_oc + (long)tap * Cin;
        for (int ic = 0; ic < Cin; ic++) {
          acc += __half2float(xr[ic]) * __half2float(wr[ic]);
        }
      }
      if (apply_silu) acc = ec_cmn_silu(acc);
      long off = gm * Cout + oc;
      if (y_f32) y_f32[off] = acc;
      if (y_f16) y_f16[off] = ec_hip_f32_to_f16_safe(acc);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(y_f32);
  ec_hal_mark_host_dirty(y_f16);
  return 0;
}

int ec_backend_tae_preview_rgb8(
    const float *latent_f32, const __half *w_enc_f16, const __half *w_dec_f16,
    float *mid_scratch, uint8_t *rgb8_out,
    int T, int C_lat, int H_lat, int W_lat, int up_scale, int is_video_3d,
    cudaStream_t stream) {
  if (!latent_f32 || !w_enc_f16 || !w_dec_f16 || !mid_scratch || !rgb8_out ||
      T <= 0 || C_lat <= 0 || H_lat <= 0 || W_lat <= 0 || up_scale <= 0)
    return -1;
  ec_hal_sync_all_for_cpu(stream);
  const long hw = (long)H_lat * W_lat;
  const long n_sp = (long)T * hw;
  const int n_k = is_video_3d ? 2 : 1;

  EC_PAR_FOR_BEGIN(idx, n_sp)
    int t = (int)(idx / hw);
    long rem = idx % hw;
    int y = (int)(rem / W_lat), x = (int)(rem % W_lat);
    for (int oc = 0; oc < 32; oc++) {
      float acc = 0.0f;
      for (int kt = 0; kt < n_k; kt++) {
        int it = t - kt;
        if (it < 0) continue;
        for (int ky = -1; ky <= 1; ky++) {
          int iy = ec_hip_clamp_i(y + ky, 0, H_lat - 1);
          for (int kx = -1; kx <= 1; kx++) {
            int ix = ec_hip_clamp_i(x + kx, 0, W_lat - 1);
            const float *lp = latent_f32 + ((long)it * hw + (long)iy * W_lat + ix) * C_lat;
            const __half *wp = w_enc_f16 + (((long)oc * n_k + kt) * 9 + (ky + 1) * 3 + (kx + 1)) * C_lat;
            for (int c = 0; c < C_lat; c++) acc += lp[c] * __half2float(wp[c]);
          }
        }
      }
      mid_scratch[idx * 32 + oc] = ec_cmn_silu(acc);
    }
  EC_PAR_FOR_END

  const int H_out = H_lat * up_scale;
  const int W_out = W_lat * up_scale;
  const long n_px = (long)T * H_out * W_out;
  EC_PAR_FOR_BEGIN(pid, n_px)
    int ox = (int)(pid % W_out);
    long rem = pid / W_out;
    int oy = (int)(rem % H_out);
    int t  = (int)(rem / H_out);
    float fy = ((float)oy + 0.5f) / (float)up_scale - 0.5f;
    float fx = ((float)ox + 0.5f) / (float)up_scale - 0.5f;
    int y0 = ec_hip_clamp_i((int)floorf(fy), 0, H_lat - 1);
    int x0 = ec_hip_clamp_i((int)floorf(fx), 0, W_lat - 1);
    int y1 = (y0 + 1 < H_lat) ? (y0 + 1) : (H_lat - 1);
    int x1 = (x0 + 1 < W_lat) ? (x0 + 1) : (W_lat - 1);
    float wy = fminf(1.0f, fmaxf(0.0f, fy - (float)y0));
    float wx = fminf(1.0f, fmaxf(0.0f, fx - (float)x0));
    float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx),          w11 = wy * wx;
    const float *p00 = mid_scratch + ((long)t * hw + (long)y0 * W_lat + x0) * 32;
    const float *p01 = mid_scratch + ((long)t * hw + (long)y0 * W_lat + x1) * 32;
    const float *p10 = mid_scratch + ((long)t * hw + (long)y1 * W_lat + x0) * 32;
    const float *p11 = mid_scratch + ((long)t * hw + (long)y1 * W_lat + x1) * 32;
    float rgb[3] = { 0.0f, 0.0f, 0.0f };
    for (int c = 0; c < 32; c++) {
      float f = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
      rgb[0] += f * __half2float(w_dec_f16[0 * 32 + c]);
      rgb[1] += f * __half2float(w_dec_f16[1 * 32 + c]);
      rgb[2] += f * __half2float(w_dec_f16[2 * 32 + c]);
    }
    for (int ch = 0; ch < 3; ch++) {
      float v = fminf(1.0f, fmaxf(0.0f, rgb[ch] * 0.5f + 0.5f)) * 255.0f + 0.5f;
      rgb8_out[pid * 3 + ch] = (uint8_t)v;
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(mid_scratch);
  ec_hal_mark_host_dirty(rgb8_out);
  return 0;
}
