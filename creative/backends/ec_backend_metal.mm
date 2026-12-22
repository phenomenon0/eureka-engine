// ec_backend_metal.mm — Universal Apple Silicon (M1-M5) + Intel/AMD Mac Metal Compute Backend
// Features:
//   - Runtime 3-tier GPU-family pipeline selection:
//       Tier 1 (Apple9+ M3/M4/M5): Native hardware `simdgroup_matrix<bfloat, 8, 8>` + 32-wide simdgroup FA2
//       Tier 2 (Apple7/8 M1/M2):   Native hardware `simdgroup_matrix<half, 8, 8>` + FP32 accum + 32-wide FA2
//       Tier 3 (Intel / AMD Mac):  Portable 16x16 threadgroup-tiled FP32 + width-agnostic 64-thread FA2
//   - Deferred async MTLCommandBuffer batching (flushes automatically on sync / memcpy / free / 64 ops)
//   - Disjoint zero-copy page-aligned `newBufferWithBytesNoCopy` Unified Memory safetensors mmap binding
//   - Native Grand Central Dispatch (`dispatch_apply_f`) multi-core CPU glue (zero OpenMP dependency!)

#ifndef EC_BACKEND_METAL
  #define EC_BACKEND_METAL 1
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/vm_page_size.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#include "../ec_hal.h"
#include "ec_av_backend.h"

// Coarse-chunked GCD parallel-for: caps dispatch_apply_f work items to <= 64 contiguous
// chunks, eliminating 500k+ atomic work-stealing contention on Apple Silicon multi-core CPUs.
template <typename Fn>
static inline void ec_metal_par_for_chunked(long n, Fn &&fn) {
  if (n <= 0) return;
  if (n < 16) {
    for (long i = 0; i < n; i++) fn(i);
    return;
  }
  const long chunks = (n < 64) ? n : 64;
  const long stride = (n + chunks - 1) / chunks;
  struct _EcChunkCtx { Fn *f; long n; long stride; };
  _EcChunkCtx ctx{ &fn, n, stride };
  dispatch_apply_f((size_t)chunks, DISPATCH_APPLY_AUTO, &ctx, [](void *p, size_t ci) {
    auto *c = static_cast<_EcChunkCtx *>(p);
    long lo = (long)ci * c->stride;
    long hi = lo + c->stride;
    if (hi > c->n) hi = c->n;
    for (long i = lo; i < hi; i++) (*c->f)(i);
  });
}
#undef EC_PAR_FOR_BEGIN
#undef EC_PAR_FOR_END
#define EC_PAR_FOR_BEGIN(var, count) ec_metal_par_for_chunked((long)(count), [&](long var) {
#define EC_PAR_FOR_END               });

// Provide Metal GPU-first implementations for hot DiT glue + FP32 GEMM while keeping
// ec_ops_common.h's portable CPU versions as safe fallbacks for non-MTLBuffer pointers.
#define ec_launch_adaln_zero ec_metal_cpu_adaln_zero
#define ec_launch_gated_res  ec_metal_cpu_gated_res
#define ec_ops_gemm_f32      ec_metal_cpu_gemm_f32
#include "ec_ops_common.h"
#undef ec_launch_adaln_zero
#undef ec_launch_gated_res
#undef ec_ops_gemm_f32
#include "../../host/llb_ee_dispatch_v2.h"

typedef struct {
  uint32_t M, N, K;
  uint32_t epilogue;
  uint32_t has_bias, has_res, write_f32, write_16;
} EcMetalGemmArgs;

typedef struct {
  uint32_t Lq, Lkv, Lq_pad, Lkv_pad, Hq, Hkv, D;
  int32_t  window;
  uint32_t block_causal, write_f32, write_16;
  float    scale;
} EcMetalFa2Args;

typedef struct {
  uint32_t H, W, Cin, Cout, has_bias, has_res, write_f32, write_bf16;
} EcMetalConv3x3Args;

typedef struct {
  uint32_t N, N_pad, H, D, write_f32, write_f16;
} EcMetalSanaArgs;

typedef struct {
  uint32_t n_tokens, n_pad, n_heads, head_dim;
  uint32_t ndims, ax0, ax1, ax2;
  uint32_t has_v, has_nq, has_nk;
  float    theta_base, eps;
} EcMetalAxialRopeArgs;

typedef struct {
  uint32_t Lq, Lkv, Lq_pad, Lkv_pad, H, D;
  uint32_t write_f32, write_f16;
  float    scale;
} EcMetalAvCrossAttnArgs;

typedef struct {
  uint32_t H_sp, W_sp, C, has_w, write_f32, write_f16;
} EcMetalDwConv3x3Args;

typedef struct {
  uint32_t rows, cols, src_is_f16, apply_gelu, aligned16;
} EcMetalQuantRowI8Args;

typedef struct {
  uint32_t Cin, Cout, T, K, dilation, has_bias, has_snake;
} EcMetalCausalConv1dSnakeArgs;

typedef struct {
  uint32_t n_frames, n_fft, hop, out_len;
} EcMetalIstftArgs;

typedef struct {
  uint32_t Cin, Cout, T, H, W, Kt, has_bias, apply_silu;
} EcMetalCausalConv3dArgs;

typedef struct {
  uint32_t n_elems;
  float    scale;
  uint32_t aligned16;
} EcMetalVelBlendArgs;

typedef struct {
  uint32_t n_elems;
  uint32_t aligned16;
} EcMetalL1RelDeltaArgs;

typedef struct {
  uint32_t n_elems;
  uint32_t flags;
  float    a_x, a_xc, b_0, b_1, b_2, sigma_cur;
  float    c_0, c_1, c_2;
} EcMetalRfSamplerStepArgs;

typedef struct {
  uint32_t rows, cols;
} EcMetalQuantW4G64Args;

typedef struct {
  uint32_t M, N, K, epilogue, has_bias, has_res, write_f32, write_f16;
} EcMetalGemmW4A8Args;

typedef struct {
  uint32_t n_elems, has_f1, has_f2, aligned16;
  float    w0, w1, w2;
} EcMetalTaylorSeerArgs;

typedef struct {
  uint32_t n_q, n_kv, n_q_pad, n_kv_pad, H, D, block_causal_size;
  float    scale, keep_ratio;
} EcMetalSpargeMaskArgs;

typedef struct {
  uint32_t H, cap_tokens, chunk_tokens, chunk_pad, D, write_pos;
} EcMetalCausVidAppendArgs;

typedef struct {
  uint32_t Cin, Cout, T, H, W, Kt, has_bias, apply_silu, write_f32, write_f16;
} EcMetalConv3dTcF16Args;

typedef struct {
  uint32_t T, C_lat, H_lat, W_lat, up_scale, is_3d;
} EcMetalTaePreviewArgs;

typedef struct {
  uint32_t n_rows, dim, norm_mode;
  uint32_t has_nw, has_shift, has_scale, write_f16, aligned16;
  float    eps;
} EcMetalAdalnZeroArgs;

typedef struct {
  uint32_t n_rows, dim, aligned16;
} EcMetalGatedResArgs;

typedef struct {
  uint32_t n_u32;
  uint32_t fill_val;
  uint32_t aligned16;
} EcMetalCopyU32Args;

typedef struct {
  uintptr_t      user_base; // Disjoint user-visible range [user_base, user_base + user_size)
  size_t         user_size;
  NSUInteger     page_off;  // Offset inside page-aligned MTLBuffer (0 for cudaMalloc, host_ptr - p0 for no_copy)
  id<MTLBuffer>  buf;
  int            no_copy;
} EcMetalAlloc;

#define EC_MTL_MAX_ALLOCS 8192
#define EC_MTL_MAX_BATCH  256

static struct {
  pthread_mutex_t             mu = PTHREAD_MUTEX_INITIALIZER;
  int                         init_done = 0;
  int                         init_ok = 0;
  int                         gpu_tier = 0; // 2=Apple9 bfloat, 1=Apple7 half simdgroup_matrix, 0=Intel/AMD tiled
  int                         ee_override_count = 0;
  id<MTLDevice>               dev = nil;
  id<MTLCommandQueue>         queue = nil;
  id<MTLLibrary>              lib = nil;
  id<MTLComputePipelineState> pso_gemm_bf16 = nil;
  id<MTLComputePipelineState> pso_gemm_f16 = nil;
  id<MTLComputePipelineState> pso_gemm_q8g64 = nil;
  id<MTLComputePipelineState> pso_gemm_i8 = nil;
  id<MTLComputePipelineState> pso_quant_q8g64 = nil;
  id<MTLComputePipelineState> pso_fa2_bf16 = nil;
  id<MTLComputePipelineState> pso_fa2_f16 = nil;
  id<MTLComputePipelineState> pso_conv3x3 = nil;
  id<MTLComputePipelineState> pso_sana_kv_accum = nil;
  id<MTLComputePipelineState> pso_sana_q_apply = nil;
  id<MTLComputePipelineState> pso_axial_rope = nil;
  id<MTLComputePipelineState> pso_av_cross_attn = nil;
  id<MTLComputePipelineState> pso_dwconv3x3 = nil;
  id<MTLComputePipelineState> pso_quant_row_i8 = nil;
  id<MTLComputePipelineState> pso_conv1d_snake = nil;
  id<MTLComputePipelineState> pso_istft = nil;
  id<MTLComputePipelineState> pso_conv3d_tiled = nil;
  id<MTLComputePipelineState> pso_vel_blend = nil;
  id<MTLComputePipelineState> pso_l1_rel_delta = nil;
  id<MTLComputePipelineState> pso_rf_sampler_step = nil;
  id<MTLComputePipelineState> pso_quant_w4_g64 = nil;
  id<MTLComputePipelineState> pso_gemm_w4a8 = nil;
  id<MTLComputePipelineState> pso_taylorseer_predict = nil;
  id<MTLComputePipelineState> pso_gemm_f32 = nil;
  id<MTLComputePipelineState> pso_sparge_pool_k = nil;
  id<MTLComputePipelineState> pso_sparge_mask_f16 = nil;
  id<MTLComputePipelineState> pso_sparge_attn_f16 = nil;
  id<MTLComputePipelineState> pso_causvid_kv_append = nil;
  id<MTLComputePipelineState> pso_conv3d_tc_f16 = nil;
  id<MTLComputePipelineState> pso_tae_stage1 = nil;
  id<MTLComputePipelineState> pso_tae_stage2 = nil;
  id<MTLComputePipelineState> pso_adaln_zero = nil;
  id<MTLComputePipelineState> pso_gated_res = nil;
  id<MTLComputePipelineState> pso_copy_u32 = nil;
  id<MTLComputePipelineState> pso_memset_u32 = nil;
  id<MTLBuffer>               dummy_buf = nil;
  id<MTLBuffer>               sparge_kpool_buf = nil;
  size_t                      sparge_kpool_cap = 0;

  // Deferred async command buffer batching + low-latency MTLSharedEvent sync (locked by mu)
  id<MTLSharedEvent>           sync_ev = nil;
  uint64_t                     sync_seq = 0;
  id<MTLCommandBuffer>         active_cb = nil;
  id<MTLCommandBuffer>         last_cb = nil;
  id<MTLComputeCommandEncoder> active_enc = nil;
  int                          pending_ops = 0;

  size_t                      total_mem = 0;
  size_t                      used_mem = 0;
  EcMetalAlloc                allocs[EC_MTL_MAX_ALLOCS] = {};
  int                         n_allocs = 0;
} g_mtl;

extern "C" const char *ec_hal_backend_name(void) { return "metal"; }

extern "C" int ec_metal_ee_override_count(void) {
  pthread_mutex_lock(&g_mtl.mu);
  int cnt = g_mtl.init_ok ? g_mtl.ee_override_count : 0;
  pthread_mutex_unlock(&g_mtl.mu);
  return cnt;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  if (!fn) return nil;
  NSError *err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso && err) {
    fprintf(stderr, "[ec_metal] pipeline '%s' failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
  }
  return pso;
}

static id<MTLLibrary> ec_metal_load_ee_metallib(id<MTLDevice> dev,
                                                const LlbEeDispatchV2 *tbl,
                                                const char *slot_name) {
  if (!dev || !tbl || !slot_name || !slot_name[0]) return nil;
  uint8_t *buf = NULL;
  size_t len = 0u;
  if (!llb_ee_d2_load_metallib(tbl, slot_name, &buf, &len) || !buf || len == 0u) {
    free(buf);
    if (llb_ee_d2_find_entry_const(tbl, slot_name) != NULL) {
      fprintf(stderr, "[ec_metal] EE metallib slot '%s' failed SHA-256/MTLB verification -> fail-closed fallback\n",
              slot_name);
    }
    return nil;
  }
  dispatch_data_t ddata = dispatch_data_create(buf, len, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
  if (!ddata) {
    free(buf);
    return nil;
  }
  NSError *err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithData:ddata error:&err];
  if (!lib) {
    const char *msg = (err && [err localizedDescription]) ? [[err localizedDescription] UTF8String] : NULL;
    fprintf(stderr, "[ec_metal] EE metallib slot '%s' rejected by Metal: %s -> fail-closed fallback\n",
            slot_name, msg ? msg : "unknown");
  }
  return lib;
}

static id<MTLComputePipelineState> ec_metal_try_override_pso(id<MTLDevice> dev,
                                                             const LlbEeDispatchV2 *tbl,
                                                             const char *slot_name,
                                                             NSString *fn_name) {
  if (dev && tbl && slot_name && slot_name[0] && fn_name) {
    const char *ep = llb_ee_d2_slot_entry_point(tbl, slot_name);
    const char *want = [fn_name UTF8String];
    if (ep && ep[0] && want && strcmp(ep, want) == 0) {
      id<MTLLibrary> ov_lib = ec_metal_load_ee_metallib(dev, tbl, slot_name);
      if (ov_lib) {
        id<MTLComputePipelineState> ov_pso = make_pso(dev, ov_lib, fn_name);
        if (ov_pso) {
          g_mtl.ee_override_count++;
          return ov_pso;
        }
        fprintf(stderr, "[ec_metal] EE metallib slot '%s' missing/invalid function '%s' -> fail-closed fallback\n",
                slot_name, want);
      }
    } else if (ep && ep[0]) {
      fprintf(stderr, "[ec_metal] EE metallib slot '%s' entry_point '%s' != tier ABI '%s' -> fail-closed fallback\n",
              slot_name, ep, want ? want : "");
    }
  }
  return make_pso(dev, g_mtl.lib, fn_name);
}

static id<MTLLibrary> ec_metal_load_stock_library(id<MTLDevice> dev,
                                                  bool is_apple9,
                                                  bool is_apple7,
                                                  NSError * __autoreleasing *out_err) {
  NSError *err = nil;
  id<MTLLibrary> lib = nil;
  const char *env_lib = getenv("EC_METALLIB_PATH");
  if (env_lib && env_lib[0]) {
    NSURL *u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:env_lib]];
    lib = [dev newLibraryWithURL:u error:&err];
  }
  if (!lib) {
    NSString *exeDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    NSString *cand = [exeDir stringByAppendingPathComponent:@"ec_creative.metallib"];
    if ([[NSFileManager defaultManager] fileExistsAtPath:cand]) {
      lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:cand] error:&err];
    }
  }
  if (!lib) {
    NSString *srcPath = @EC_METAL_SHADER_SRC_PATH;
    NSString *src = [NSString stringWithContentsOfFile:srcPath encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
      NSString *exeDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
      src = [NSString stringWithContentsOfFile:[exeDir stringByAppendingPathComponent:@"ec_creative.metal"]
                                      encoding:NSUTF8StringEncoding error:&err];
    }
    if (src) {
      MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
      if (is_apple9) {
        bool set_v4 = false;
#if defined(__MAC_26_0) || defined(__IPHONE_26_0)
        if (@available(macOS 26.0, iOS 26.0, *)) {
          opts.languageVersion = MTLLanguageVersion4_0;
          set_v4 = true;
        }
#endif
        if (!set_v4) {
          if (@available(macOS 14.0, iOS 17.0, *)) opts.languageVersion = MTLLanguageVersion3_1;
          else if (@available(macOS 13.0, iOS 16.0, *)) opts.languageVersion = MTLLanguageVersion3_0;
        }
      } else if (is_apple7) {
        if (@available(macOS 13.0, iOS 16.0, *)) opts.languageVersion = MTLLanguageVersion3_0;
      }
      lib = [dev newLibraryWithSource:src options:opts error:&err];
    }
  }
  if (out_err) *out_err = err;
  return lib;
}

static bool ec_metal_build_all_psos_locked(bool is_apple9, bool is_apple7, const LlbEeDispatchV2 *ee_ptr) {
  int ov_base = g_mtl.ee_override_count;
  g_mtl.gpu_tier = 0;
  if (is_apple9) {
    int ov_saved = g_mtl.ee_override_count;
    g_mtl.pso_gemm_bf16  = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_gemm_bf16", @"k_metal_gemm_bf16_bf");
    g_mtl.pso_gemm_q8g64 = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_gemm_q8g64_bf");
    g_mtl.pso_conv3x3    = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_conv3x3", @"k_metal_conv2d_3x3_nhwc_bf16_bf");
    if (g_mtl.pso_gemm_bf16 && g_mtl.pso_gemm_q8g64 && g_mtl.pso_conv3x3) {
      g_mtl.gpu_tier = 2;
    } else {
      g_mtl.ee_override_count = ov_saved;
    }
  }
  if (g_mtl.gpu_tier == 0 && is_apple7) {
    int ov_saved = g_mtl.ee_override_count;
    g_mtl.pso_gemm_bf16  = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_gemm_bf16", @"k_metal_gemm_bf16_f16");
    g_mtl.pso_gemm_q8g64 = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_gemm_q8g64_f16");
    g_mtl.pso_conv3x3    = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_conv3x3", @"k_metal_conv2d_3x3_nhwc_bf16_f16");
    if (g_mtl.pso_gemm_bf16 && g_mtl.pso_gemm_q8g64 && g_mtl.pso_conv3x3) {
      g_mtl.gpu_tier = 1;
    } else {
      g_mtl.ee_override_count = ov_saved;
    }
  }
  if (g_mtl.gpu_tier >= 1) {
    g_mtl.pso_gemm_f16    = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_gemm_f16", @"k_metal_gemm_f16");
    g_mtl.pso_gemm_i8     = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_gemm_i8_f16");
    g_mtl.pso_quant_q8g64 = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_quantize_bf16_q8g64");
    g_mtl.pso_fa2_bf16    = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_fa2_bf16", @"k_metal_fa2_bf16");
    g_mtl.pso_fa2_f16     = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_fa2_f16", @"k_metal_fa2_f16");
  } else {
    // Tier 3: Intel UHD/Iris & AMD Radeon Mac GPUs (width-agnostic, zero simdgroup_matrix)
    g_mtl.pso_gemm_bf16   = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_gemm_bf16", @"k_metal_gemm_bf16_tiled");
    g_mtl.pso_gemm_f16    = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_gemm_f16", @"k_metal_gemm_f16_tiled");
    g_mtl.pso_gemm_q8g64  = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_gemm_q8g64_tiled");
    g_mtl.pso_gemm_i8     = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_gemm_i8_tiled");
    g_mtl.pso_quant_q8g64 = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_quantize_bf16_q8g64_tiled");
    g_mtl.pso_fa2_bf16    = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_fa2_bf16", @"k_metal_fa2_bf16_tiled");
    g_mtl.pso_fa2_f16     = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_fa2_f16", @"k_metal_fa2_f16_tiled");
    g_mtl.pso_conv3x3     = ec_metal_try_override_pso(g_mtl.dev, ee_ptr, "ec_conv3x3", @"k_metal_conv2d_3x3_nhwc_bf16_tiled");
  }

  // Wave 2 universal GPU A/V & multi-arch DiT kernels (all Metal tiers)
  g_mtl.pso_sana_kv_accum      = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_sana_kv_accum");
  g_mtl.pso_sana_q_apply       = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_sana_q_apply");
  g_mtl.pso_axial_rope         = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_axial_rope_qk_norm");
  g_mtl.pso_av_cross_attn      = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_av_cross_attn_f16");
  g_mtl.pso_dwconv3x3          = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_dwconv3x3_silu_f16");
  g_mtl.pso_quant_row_i8       = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_quant_row_i8");
  g_mtl.pso_conv1d_snake       = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_causal_conv1d_snake");
  g_mtl.pso_istft              = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_istft_overlap_add");
  g_mtl.pso_conv3d_tiled       = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_causal_conv3d_tiled");
  g_mtl.pso_vel_blend          = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_vel_blend_f32");
  g_mtl.pso_l1_rel_delta       = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_l1_rel_delta_f32");
  g_mtl.pso_rf_sampler_step    = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_rf_sampler_step_f32");
  g_mtl.pso_gemm_f32           = (g_mtl.gpu_tier >= 1)
      ? make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_gemm_f32") : nil;
  g_mtl.pso_quant_w4_g64       = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_quant_w4_g64");
  g_mtl.pso_gemm_w4a8          = ec_metal_try_override_pso(
      g_mtl.dev, ee_ptr, "ec_gemm_w4a8",
      (g_mtl.gpu_tier >= 1) ? @"k_metal_gemm_w4a8" : @"k_metal_gemm_w4a8_tiled");
  g_mtl.pso_taylorseer_predict = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_taylorseer_predict");
  g_mtl.pso_sparge_pool_k      = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_sparge_pool_k_f16");
  g_mtl.pso_sparge_mask_f16    = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_sparge_mask_f16");
  g_mtl.pso_sparge_attn_f16    = (g_mtl.gpu_tier >= 1)
      ? make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_sparge_attn_f16") : nil;
  g_mtl.pso_causvid_kv_append  = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_causvid_kv_append");
  g_mtl.pso_conv3d_tc_f16      = make_pso(
      g_mtl.dev, g_mtl.lib,
      (g_mtl.gpu_tier >= 1) ? @"k_metal_conv3d_causal_tc_f16" : @"k_metal_conv3d_causal_tc_f16_tiled");
  g_mtl.pso_tae_stage1         = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_tae_stage1_conv");
  g_mtl.pso_tae_stage2         = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_tae_stage2_rgb8");
  g_mtl.pso_adaln_zero         = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_adaln_zero");
  g_mtl.pso_gated_res          = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_gated_res");
  g_mtl.pso_copy_u32           = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_copy_u32");
  g_mtl.pso_memset_u32         = make_pso(g_mtl.dev, g_mtl.lib, @"k_metal_memset_u32");

  bool ok = (g_mtl.pso_gemm_bf16 && g_mtl.pso_gemm_f16 && g_mtl.pso_gemm_q8g64 && g_mtl.pso_gemm_i8 &&
             g_mtl.pso_quant_q8g64 && g_mtl.pso_fa2_bf16 && g_mtl.pso_fa2_f16 && g_mtl.pso_conv3x3 &&
             g_mtl.pso_sana_kv_accum && g_mtl.pso_sana_q_apply && g_mtl.pso_axial_rope &&
             g_mtl.pso_av_cross_attn && g_mtl.pso_dwconv3x3 && g_mtl.pso_quant_row_i8 &&
             g_mtl.pso_conv1d_snake && g_mtl.pso_istft && g_mtl.pso_conv3d_tiled &&
             g_mtl.pso_vel_blend && g_mtl.pso_l1_rel_delta &&
             g_mtl.pso_rf_sampler_step &&
             g_mtl.pso_quant_w4_g64 && g_mtl.pso_gemm_w4a8 && g_mtl.pso_taylorseer_predict &&
             g_mtl.pso_sparge_pool_k && g_mtl.pso_sparge_mask_f16 && g_mtl.pso_causvid_kv_append &&
             g_mtl.pso_conv3d_tc_f16 && g_mtl.pso_tae_stage1 && g_mtl.pso_tae_stage2 &&
             g_mtl.pso_adaln_zero && g_mtl.pso_gated_res && g_mtl.pso_copy_u32 && g_mtl.pso_memset_u32 &&
             (g_mtl.gpu_tier == 0 || (g_mtl.pso_sparge_attn_f16 != nil && g_mtl.pso_gemm_f32 != nil)));
  if (!ok) {
    g_mtl.ee_override_count = ov_base;
  }
  return ok;
}

static inline void ec_metal_cpu_relax(void) {
#if defined(__aarch64__)
  __builtin_arm_yield();
#elif defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

static inline uint64_t ec_metal_mono_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void flush_batch_locked(bool wait_done) {
  if (!g_mtl.active_cb && (!wait_done || !g_mtl.last_cb)) return;
  @autoreleasepool {
    if (g_mtl.active_cb) {
      if (g_mtl.active_enc) {
        [g_mtl.active_enc endEncoding];
        g_mtl.active_enc = nil;
      }
      id<MTLCommandBuffer> cb = g_mtl.active_cb;
      g_mtl.active_cb = nil;
      g_mtl.pending_ops = 0;
      if (g_mtl.sync_ev) {
        g_mtl.sync_seq++;
        [cb encodeSignalEvent:g_mtl.sync_ev value:g_mtl.sync_seq];
      }
      [cb commit];
      g_mtl.last_cb = cb;
    }
    if (wait_done && g_mtl.last_cb) {
      id<MTLCommandBuffer> cb = g_mtl.last_cb;
      g_mtl.last_cb = nil;
      if (g_mtl.sync_ev) {
        const uint64_t target = g_mtl.sync_seq;
        // Bounded 1.5 ms poll on Apple's coherent MTLSharedEvent eliminates ~0.5-1.0 ms Mach wakeup jitter
        // for short GPU batches (e.g. TeaCache L1 syncs) while sleeping cleanly on longer kernels.
        const uint64_t t_end = ec_metal_mono_ns() + 1500000ull;
        bool done = (g_mtl.sync_ev.signaledValue >= target);
        while (!done) {
          for (int k = 0; k < 256; k++) {
            if (g_mtl.sync_ev.signaledValue >= target) { done = true; break; }
            ec_metal_cpu_relax();
          }
          if (!done && ec_metal_mono_ns() >= t_end) break;
        }
        if (!done) [cb waitUntilCompleted];
      } else {
        [cb waitUntilCompleted];
      }
    }
  }
}

static id<MTLComputeCommandEncoder> get_encoder_locked(void) {
  if (!g_mtl.active_cb) {
    g_mtl.active_cb = [g_mtl.queue commandBuffer];
    g_mtl.active_enc = [g_mtl.active_cb computeCommandEncoder];
    g_mtl.pending_ops = 0;
  }
  return g_mtl.active_enc;
}

static void finish_op_locked(void) {
  g_mtl.pending_ops++;
  if (g_mtl.pending_ops >= EC_MTL_MAX_BATCH) {
    // Commit asynchronously so CPU encoding overlaps GPU execution; next sync waits on last_cb.
    flush_batch_locked(false);
  }
}

extern "C" int ec_hal_init(void) {
  pthread_mutex_lock(&g_mtl.mu);
  if (g_mtl.init_done) {
    int ok = g_mtl.init_ok;
    pthread_mutex_unlock(&g_mtl.mu);
    return ok ? 0 : -1;
  }
  g_mtl.init_done = 1;
  g_mtl.ee_override_count = 0;

  @autoreleasepool {
    g_mtl.dev = MTLCreateSystemDefaultDevice();
    if (!g_mtl.dev) { pthread_mutex_unlock(&g_mtl.mu); return -1; }
    g_mtl.queue = [g_mtl.dev newCommandQueue];
    g_mtl.dummy_buf = [g_mtl.dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

    uint64_t hw_mem = 0;
    size_t sz = sizeof(hw_mem);
    if (sysctlbyname("hw.memsize", &hw_mem, &sz, NULL, 0) == 0 && hw_mem > 0) {
      g_mtl.total_mem = (size_t)hw_mem;
    } else {
      g_mtl.total_mem = (size_t)[g_mtl.dev recommendedMaxWorkingSetSize];
    }

    bool is_apple9 = false;
    bool is_apple7 = false;
    if (@available(macOS 14.0, iOS 17.0, *)) {
      is_apple9 = [g_mtl.dev supportsFamily:MTLGPUFamilyApple9];
    }
    if (@available(macOS 11.0, iOS 14.0, *)) {
      is_apple7 = [g_mtl.dev supportsFamily:MTLGPUFamilyApple7];
    }
    const char *force_tier = getenv("EC_METAL_TIER");
    if (force_tier && !strcmp(force_tier, "tiled")) { is_apple9 = false; is_apple7 = false; }
    else if (force_tier && !strcmp(force_tier, "half")) { is_apple9 = false; }

    LlbEeDispatchV2 ee_tbl;
    llb_ee_d2_init(&ee_tbl);
    int ee_active = 0;
    {
      const char *ee_env = getenv(LLB_EE_D2_ENV_VAR);
      if (ee_env && ee_env[0]) {
        int drc = llb_ee_d2_load(&ee_tbl, ee_env);
        if (drc == EE_D2_OK && ee_tbl.active_is_candidate) {
          const char *exp_lean = getenv("EC_EE_EXPECTED_LEAN_HASH");
          if (exp_lean && exp_lean[0] &&
              (!llb_ee_is_lower_hex64(exp_lean) || !llb_ee_ct_eq_hex64(ee_tbl.lean_proof_hash, exp_lean))) {
            fprintf(stderr, "[ec_metal] EE dispatch table '%s' rejected (lean_proof_hash_mismatch) -> fail-closed stock Metal\n",
                    ee_env);
            llb_ee_d2_destroy(&ee_tbl);
          } else {
            ee_active = 1;
          }
        } else {
          if (drc != EE_D2_FALLBACK_BASELINE) {
            fprintf(stderr, "[ec_metal] EE dispatch table '%s' rejected (%s, rc=%d) -> fail-closed stock Metal\n",
                    ee_env, ee_tbl.last_reason[0] ? ee_tbl.last_reason : "invalid", drc);
          }
          llb_ee_d2_destroy(&ee_tbl);
        }
      }
    }

    const LlbEeDispatchV2 *ee_ptr = ee_active ? &ee_tbl : NULL;
    bool psos_ok = false;

    // Try whole-library verified override first; fail closed to stock Metal if incomplete/incompatible
    if (ee_active) {
      id<MTLLibrary> ee_lib = ec_metal_load_ee_metallib(g_mtl.dev, &ee_tbl, "ec_creative_metallib");
      if (ee_lib) {
        g_mtl.lib = ee_lib;
        g_mtl.ee_override_count = 1;
        psos_ok = ec_metal_build_all_psos_locked(is_apple9, is_apple7, ee_ptr);
        if (!psos_ok) {
          fprintf(stderr, "[ec_metal] EE whole-library 'ec_creative_metallib' incomplete -> fail-closed stock Metal fallback\n");
          g_mtl.lib = nil;
          g_mtl.ee_override_count = 0;
        }
      }
    }

    if (!psos_ok) {
      NSError *err = nil;
      g_mtl.lib = ec_metal_load_stock_library(g_mtl.dev, is_apple9, is_apple7, &err);
      if (!g_mtl.lib) {
        if (ee_active) llb_ee_d2_destroy(&ee_tbl);
        g_mtl.ee_override_count = 0;
        fprintf(stderr, "[ec_metal] failed to load/compile Metal library: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        pthread_mutex_unlock(&g_mtl.mu);
        return -1;
      }
      psos_ok = ec_metal_build_all_psos_locked(is_apple9, is_apple7, ee_ptr);
    }

    if (ee_active) {
      llb_ee_d2_destroy(&ee_tbl);
      ee_active = 0;
    }

    if (!psos_ok) {
      g_mtl.ee_override_count = 0;
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
  }
  if (!g_mtl.sync_ev) {
    g_mtl.sync_ev = [g_mtl.dev newSharedEvent];
    g_mtl.sync_seq = 0;
  }
  g_mtl.init_ok = 1;
  if (g_mtl.ee_override_count > 0) {
    const char *v = getenv("EC_METAL_EE_VERBOSE");
    if (v && v[0] && strcmp(v, "0") != 0) {
      fprintf(stderr, "[ec_metal] EE verified Metal override active (%d slot(s), tier=%d)\n",
              g_mtl.ee_override_count, g_mtl.gpu_tier);
    }
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

static bool lookup_mtl_buf(const void *ptr, id<MTLBuffer> __strong *out_buf, NSUInteger *out_off) {
  if (!ptr) {
    *out_buf = g_mtl.dummy_buf;
    *out_off = 0;
    return true;
  }
  uintptr_t addr = (uintptr_t)ptr;
  int lo = 0, hi = g_mtl.n_allocs - 1;
  while (lo <= hi) {
    int mid = (lo + hi) >> 1;
    const EcMetalAlloc &a = g_mtl.allocs[mid];
    if (addr < a.user_base) hi = mid - 1;
    else if (addr >= a.user_base + a.user_size) lo = mid + 1;
    else {
      *out_buf = a.buf;
      *out_off = a.page_off + (NSUInteger)(addr - a.user_base);
      return true;
    }
  }
  return false;
}

extern "C" cudaError_t ec_hal_get_device_props(cudaDeviceProp *prop, int device) {
  (void)device;
  if (ec_hal_init() != 0 || !prop) return cudaErrorNotSupported;
  memset(prop, 0, sizeof *prop);
  const char *tier_s = (g_mtl.gpu_tier == 2) ? "Metal Apple9 bfloat"
                     : (g_mtl.gpu_tier == 1) ? "Metal Apple7 half"
                                             : "Metal Tiled";
  snprintf(prop->name, sizeof prop->name, "%s (%s)", [[g_mtl.dev name] UTF8String], tier_s);
  prop->totalGlobalMem = g_mtl.total_mem;
  prop->major = (g_mtl.gpu_tier == 2) ? 9 : (g_mtl.gpu_tier == 1 ? 7 : 2);
  prop->minor = 0;
  prop->multiProcessorCount = 32;
  prop->unifiedAddressing = [g_mtl.dev hasUnifiedMemory] ? 1 : 0;
  return cudaSuccess;
}

extern "C" cudaError_t ec_hal_mem_get_info(size_t *free_b, size_t *total_b) {
  if (ec_hal_init() != 0) return cudaErrorNotSupported;
  size_t used = (size_t)[g_mtl.dev currentAllocatedSize];
  size_t tot  = (size_t)[g_mtl.dev recommendedMaxWorkingSetSize];
  if (tot == 0) tot = g_mtl.total_mem;
  if (total_b) *total_b = tot;
  if (free_b)  *free_b  = (tot > used) ? (tot - used) : (1024ULL << 20);
  return cudaSuccess;
}

extern "C" cudaError_t ec_hal_malloc_raw(void **ptr, size_t nbytes) {
  if (!ptr) return cudaErrorMemoryAllocation;
  *ptr = NULL;
  if (nbytes == 0) nbytes = 256;
  if (ec_hal_init() != 0) return cudaErrorMemoryAllocation;
  size_t aligned = (nbytes + 255ULL) & ~255ULL;
  pthread_mutex_lock(&g_mtl.mu);
  if (g_mtl.n_allocs >= EC_MTL_MAX_ALLOCS) { pthread_mutex_unlock(&g_mtl.mu); return cudaErrorMemoryAllocation; }
  id<MTLBuffer> buf = [g_mtl.dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
  if (!buf) { pthread_mutex_unlock(&g_mtl.mu); return cudaErrorMemoryAllocation; }
  void *raw = [buf contents];
  uintptr_t base = (uintptr_t)raw;
  int pos = 0;
  while (pos < g_mtl.n_allocs && g_mtl.allocs[pos].user_base < base) pos++;
  for (int i = g_mtl.n_allocs; i > pos; i--) g_mtl.allocs[i] = g_mtl.allocs[i - 1];
  g_mtl.allocs[pos] = { base, aligned, 0u, buf, 0 };
  g_mtl.n_allocs++;
  g_mtl.used_mem += aligned;
  *ptr = raw;
  pthread_mutex_unlock(&g_mtl.mu);
  return cudaSuccess;
}

// Disjoint zero-copy page-aligned safetensors mmap -> MTLBuffer on Apple Silicon Unified Memory!
extern "C" void *ec_hal_mmap_bind(const void *host_ptr, size_t nbytes) {
  if (!host_ptr || nbytes == 0 || (((uintptr_t)host_ptr) & 3u) != 0 || ec_hal_init() != 0) return NULL;
  if (![g_mtl.dev hasUnifiedMemory]) return NULL;
  uintptr_t p0 = (uintptr_t)host_ptr & ~((uintptr_t)vm_page_size - 1ULL);
  uintptr_t p1 = ((uintptr_t)host_ptr + nbytes + vm_page_size - 1ULL) & ~((uintptr_t)vm_page_size - 1ULL);
  size_t len = (size_t)(p1 - p0);
  if (len > (size_t)[g_mtl.dev maxBufferLength]) return NULL;

  pthread_mutex_lock(&g_mtl.mu);
  if (g_mtl.n_allocs >= EC_MTL_MAX_ALLOCS) { pthread_mutex_unlock(&g_mtl.mu); return NULL; }
  uintptr_t ubase = (uintptr_t)host_ptr;
  int pos = 0;
  while (pos < g_mtl.n_allocs && g_mtl.allocs[pos].user_base < ubase) pos++;
  // Guarantee strict non-overlap in binary-search table
  if (pos > 0 && g_mtl.allocs[pos - 1].user_base + g_mtl.allocs[pos - 1].user_size > ubase) {
    pthread_mutex_unlock(&g_mtl.mu);
    return NULL;
  }
  if (pos < g_mtl.n_allocs && ubase + nbytes > g_mtl.allocs[pos].user_base) {
    pthread_mutex_unlock(&g_mtl.mu);
    return NULL;
  }

  id<MTLBuffer> buf = [g_mtl.dev newBufferWithBytesNoCopy:(void *)p0
                                                   length:len
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
  if (!buf) { pthread_mutex_unlock(&g_mtl.mu); return NULL; }
  for (int i = g_mtl.n_allocs; i > pos; i--) g_mtl.allocs[i] = g_mtl.allocs[i - 1];
  g_mtl.allocs[pos] = { ubase, nbytes, (NSUInteger)(ubase - p0), buf, 1 };
  g_mtl.n_allocs++;
  pthread_mutex_unlock(&g_mtl.mu);
  return (void *)host_ptr;
}

extern "C" cudaError_t ec_hal_free_raw(void *ptr) {
  if (!ptr) return cudaSuccess;
  pthread_mutex_lock(&g_mtl.mu);
  flush_batch_locked(true); // Never free a buffer referenced by an in-flight command buffer
  uintptr_t addr = (uintptr_t)ptr;
  for (int i = 0; i < g_mtl.n_allocs; i++) {
    if (g_mtl.allocs[i].user_base == addr) {
      if (!g_mtl.allocs[i].no_copy && g_mtl.used_mem >= g_mtl.allocs[i].user_size)
        g_mtl.used_mem -= g_mtl.allocs[i].user_size;
      g_mtl.allocs[i].buf = nil;
      for (int j = i; j + 1 < g_mtl.n_allocs; j++) g_mtl.allocs[j] = g_mtl.allocs[j + 1];
      g_mtl.n_allocs--;
      break;
    }
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return cudaSuccess;
}

extern "C" cudaError_t ec_hal_host_alloc_raw(void **ptr, size_t nbytes, unsigned int flags) {
  (void)flags;
  return ec_hal_malloc_raw(ptr, nbytes);
}
extern "C" cudaError_t ec_hal_host_free_raw(void *ptr) { return ec_hal_free_raw(ptr); }

extern "C" cudaError_t ec_hal_memcpy_async(void *dst, const void *src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
  (void)stream;
  if (count == 0 || !dst || !src || dst == src) return cudaSuccess;
  if (kind == cudaMemcpyDeviceToDevice && (count & 3u) == 0u &&
      (((uintptr_t)dst & 3u) == 0u) && (((uintptr_t)src & 3u) == 0u) &&
      count <= (size_t)0x3FFFFFFCu && g_mtl.init_ok && g_mtl.pso_copy_u32) {
    pthread_mutex_lock(&g_mtl.mu);
    @autoreleasepool {
      id<MTLBuffer> bD = nil, bS = nil;
      NSUInteger oD = 0, oS = 0;
      if (lookup_mtl_buf(dst, &bD, &oD) && lookup_mtl_buf(src, &bS, &oS) &&
          (oD & 3u) == 0u && (oS & 3u) == 0u) {
        uint32_t n_u32 = (uint32_t)(count >> 2u);
        uint32_t aligned16 = ((oD & 15u) == 0u && (oS & 15u) == 0u) ? 1u : 0u;
        uint32_t n_work = aligned16 ? ((n_u32 >> 2u) + (n_u32 & 3u)) : n_u32;
        EcMetalCopyU32Args args = { n_u32, 0u, aligned16 };
        id<MTLComputeCommandEncoder> enc = get_encoder_locked();
        [enc setComputePipelineState:g_mtl.pso_copy_u32];
        [enc setBuffer:bD offset:oD atIndex:0];
        [enc setBuffer:bS offset:oS atIndex:1];
        [enc setBytes:&args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_work + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish_op_locked();
        pthread_mutex_unlock(&g_mtl.mu);
        return cudaSuccess;
      }
    }
    flush_batch_locked(true);
    pthread_mutex_unlock(&g_mtl.mu);
    memcpy(dst, src, count);
    return cudaSuccess;
  }
  pthread_mutex_lock(&g_mtl.mu);
  flush_batch_locked(true);
  pthread_mutex_unlock(&g_mtl.mu);
  memcpy(dst, src, count);
  return cudaSuccess;
}
extern "C" cudaError_t ec_hal_memset_async(void *dst, int value, size_t count, cudaStream_t stream) {
  (void)stream;
  if (count == 0 || !dst) return cudaSuccess;
  if ((count & 3u) == 0u && (((uintptr_t)dst & 3u) == 0u) &&
      count <= (size_t)0x3FFFFFFCu && g_mtl.init_ok && g_mtl.pso_memset_u32) {
    pthread_mutex_lock(&g_mtl.mu);
    @autoreleasepool {
      id<MTLBuffer> bD = nil;
      NSUInteger oD = 0;
      if (lookup_mtl_buf(dst, &bD, &oD) && (oD & 3u) == 0u) {
        uint32_t byte_v = (uint32_t)(value & 0xFF);
        uint32_t fill_v = byte_v | (byte_v << 8) | (byte_v << 16) | (byte_v << 24);
        uint32_t n_u32 = (uint32_t)(count >> 2u);
        uint32_t aligned16 = ((oD & 15u) == 0u) ? 1u : 0u;
        uint32_t n_work = aligned16 ? ((n_u32 >> 2u) + (n_u32 & 3u)) : n_u32;
        EcMetalCopyU32Args args = { n_u32, fill_v, aligned16 };
        id<MTLComputeCommandEncoder> enc = get_encoder_locked();
        [enc setComputePipelineState:g_mtl.pso_memset_u32];
        [enc setBuffer:bD offset:oD atIndex:0];
        [enc setBytes:&args length:sizeof(args) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((n_work + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish_op_locked();
        pthread_mutex_unlock(&g_mtl.mu);
        return cudaSuccess;
      }
    }
    flush_batch_locked(true);
    pthread_mutex_unlock(&g_mtl.mu);
    memset(dst, value, count);
    return cudaSuccess;
  }
  pthread_mutex_lock(&g_mtl.mu);
  flush_batch_locked(true);
  pthread_mutex_unlock(&g_mtl.mu);
  memset(dst, value, count);
  return cudaSuccess;
}
extern "C" cudaError_t ec_hal_stream_create(cudaStream_t *pStream, unsigned int flags) {
  (void)flags;
  if (ec_hal_init() != 0) return cudaErrorNotSupported;
  if (pStream) *pStream = (cudaStream_t)(uintptr_t)1;
  return cudaSuccess;
}
extern "C" cudaError_t ec_hal_stream_destroy(cudaStream_t s) {
  (void)s;
  pthread_mutex_lock(&g_mtl.mu);
  flush_batch_locked(true);
  pthread_mutex_unlock(&g_mtl.mu);
  return cudaSuccess;
}
extern "C" cudaError_t ec_hal_stream_sync(cudaStream_t s) {
  (void)s;
  pthread_mutex_lock(&g_mtl.mu);
  flush_batch_locked(true);
  pthread_mutex_unlock(&g_mtl.mu);
  return cudaSuccess;
}
extern "C" cudaError_t ec_hal_device_sync(void) {
  pthread_mutex_lock(&g_mtl.mu);
  flush_batch_locked(true);
  pthread_mutex_unlock(&g_mtl.mu);
  return cudaSuccess;
}
extern "C" void ec_hal_sync_ptr_for_cpu(const void *ptr) {
  (void)ptr;
  ec_hal_device_sync();
}
extern "C" void ec_hal_mark_host_dirty(const void *ptr) {
  (void)ptr; // Apple Silicon MTLResourceStorageModeShared is hardware coherent
}

typedef struct { struct timespec ts; } EcMetalEv;
extern "C" cudaError_t ec_hal_event_create(cudaEvent_t *e, unsigned int f) {
  (void)f;
  EcMetalEv *ev = (EcMetalEv *)calloc(1, sizeof *ev);
  if (!ev) return cudaErrorMemoryAllocation;
  clock_gettime(CLOCK_MONOTONIC, &ev->ts);
  *e = (cudaEvent_t)ev;
  return cudaSuccess;
}
extern "C" cudaError_t ec_hal_event_destroy(cudaEvent_t e) { free(e); return cudaSuccess; }
extern "C" cudaError_t ec_hal_event_record(cudaEvent_t e, cudaStream_t s) {
  (void)s;
  pthread_mutex_lock(&g_mtl.mu);
  flush_batch_locked(true);
  pthread_mutex_unlock(&g_mtl.mu);
  if (e) clock_gettime(CLOCK_MONOTONIC, &((EcMetalEv *)e)->ts);
  return cudaSuccess;
}
extern "C" cudaError_t ec_hal_event_sync(cudaEvent_t e) {
  (void)e;
  return ec_hal_device_sync();
}
extern "C" cudaError_t ec_hal_event_elapsed(float *ms, cudaEvent_t a, cudaEvent_t b) {
  if (!ms || !a || !b) return cudaErrorNotSupported;
  EcMetalEv *ea = (EcMetalEv *)a, *eb = (EcMetalEv *)b;
  *ms = (float)((double)(eb->ts.tv_sec - ea->ts.tv_sec) * 1e3 + (double)(eb->ts.tv_nsec - ea->ts.tv_nsec) * 1e-6);
  return cudaSuccess;
}
extern "C" cudaError_t ec_hal_stream_wait_event(cudaStream_t s, cudaEvent_t e, unsigned int f) {
  (void)s; (void)e; (void)f; return cudaSuccess;
}

// ===========================================================================
// Universal Batched Metal GPU Dispatches (M1-M5 simdgroup_matrix + Intel/AMD Tiled)
// ===========================================================================
static void dispatch_gemm_2d(id<MTLComputeCommandEncoder> enc, uint32_t M, uint32_t N) {
  if (g_mtl.gpu_tier >= 1) {
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, (M + 15u) / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
  }
}

extern "C" int ec_ops_gemm_bf16(
    const uint16_t *X, const uint16_t *W, const float *bias,
    float *Y_f32, uint16_t *Y_bf16, int M, int N, int K, cudaStream_t stream) {
  (void)stream;
  if (!X || !W || M <= 0 || N <= 0 || K <= 0 || (!Y_f32 && !Y_bf16)) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bW, bB, bYf, bYb;
    NSUInteger oX, oW, oB, oYf, oYb;
    if (!lookup_mtl_buf(X, &bX, &oX) || !lookup_mtl_buf(W, &bW, &oW) ||
        !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(Y_f32, &bYf, &oYf) ||
        !lookup_mtl_buf(Y_bf16, &bYb, &oYb)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalGemmArgs args = {
      (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u,
      bias ? 1u : 0u, 0u, Y_f32 ? 1u : 0u, Y_bf16 ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_gemm_bf16];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bW offset:oW atIndex:1];
    [enc setBuffer:bB offset:oB atIndex:2];
    [enc setBuffer:bYf offset:oYf atIndex:3];
    [enc setBuffer:bYb offset:oYb atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    dispatch_gemm_2d(enc, (uint32_t)M, (uint32_t)N);
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_launch_gemm_f16(
    const __half *X, const __half *W, const float *bias, const float *res,
    float *Y, __half *Y_f16, int M, int N, int K, int epilogue, cudaStream_t stream) {
  (void)stream;
  if (!X || !W || M <= 0 || N <= 0 || K <= 0 || (!Y && !Y_f16)) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bW, bB, bR, bYf, bYh;
    NSUInteger oX, oW, oB, oR, oYf, oYh;
    if (!lookup_mtl_buf(X, &bX, &oX) || !lookup_mtl_buf(W, &bW, &oW) ||
        !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(res, &bR, &oR) ||
        !lookup_mtl_buf(Y, &bYf, &oYf) || !lookup_mtl_buf(Y_f16, &bYh, &oYh)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalGemmArgs args = {
      (uint32_t)M, (uint32_t)N, (uint32_t)K, (uint32_t)epilogue,
      bias ? 1u : 0u, res ? 1u : 0u, Y ? 1u : 0u, Y_f16 ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_gemm_f16];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bW offset:oW atIndex:1];
    [enc setBuffer:bB offset:oB atIndex:2];
    [enc setBuffer:bR offset:oR atIndex:3];
    [enc setBuffer:bYf offset:oYf atIndex:4];
    [enc setBuffer:bYh offset:oYh atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    dispatch_gemm_2d(enc, (uint32_t)M, (uint32_t)N);
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_ops_quantize_bf16_q8g64(
    const uint16_t *src_bf16, int8_t *dst_q8, float *dst_sc, int rows, int cols, cudaStream_t stream) {
  (void)stream;
  if (!src_bf16 || !dst_q8 || !dst_sc || rows <= 0 || (cols & 63)) return -1;
  if (ec_hal_init() != 0) return -1;
  uint32_t ng = (uint32_t)rows * (uint32_t)(cols >> 6);
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bS, bQ, bSc;
    NSUInteger oS, oQ, oSc;
    if (!lookup_mtl_buf(src_bf16, &bS, &oS) || !lookup_mtl_buf(dst_q8, &bQ, &oQ) || !lookup_mtl_buf(dst_sc, &bSc, &oSc)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_quant_q8g64];
    [enc setBuffer:bS offset:oS atIndex:0];
    [enc setBuffer:bQ offset:oQ atIndex:1];
    [enc setBuffer:bSc offset:oSc atIndex:2];
    [enc setBytes:&ng length:sizeof(ng) atIndex:3];
    if (g_mtl.gpu_tier >= 1) {
      [enc dispatchThreadgroups:MTLSizeMake((ng + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake((ng + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_ops_gemm_q8g64(
    const int8_t *X_q8, const float *x_sc, const int8_t *W_q8, const float *w_sc,
    const float *bias, float *Y_f32, uint16_t *Y_bf16, int M, int N, int K, cudaStream_t stream) {
  (void)stream;
  if (!X_q8 || !x_sc || !W_q8 || !w_sc || M <= 0 || N <= 0 || (K & 63) || (!Y_f32 && !Y_bf16)) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bXs, bW, bWs, bB, bYf, bYb;
    NSUInteger oX, oXs, oW, oWs, oB, oYf, oYb;
    if (!lookup_mtl_buf(X_q8, &bX, &oX) || !lookup_mtl_buf(x_sc, &bXs, &oXs) ||
        !lookup_mtl_buf(W_q8, &bW, &oW) || !lookup_mtl_buf(w_sc, &bWs, &oWs) ||
        !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(Y_f32, &bYf, &oYf) ||
        !lookup_mtl_buf(Y_bf16, &bYb, &oYb)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalGemmArgs args = {
      (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u,
      bias ? 1u : 0u, 0u, Y_f32 ? 1u : 0u, Y_bf16 ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_gemm_q8g64];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bXs offset:oXs atIndex:1];
    [enc setBuffer:bW offset:oW atIndex:2];
    [enc setBuffer:bWs offset:oWs atIndex:3];
    [enc setBuffer:bB offset:oB atIndex:4];
    [enc setBuffer:bYf offset:oYf atIndex:5];
    [enc setBuffer:bYb offset:oYb atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    dispatch_gemm_2d(enc, (uint32_t)M, (uint32_t)N);
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_launch_gemm_i8(
    const int8_t *X_i8, const float *x_sc, const int8_t *W_i8, const float *w_sc,
    const float *bias, float *Y, int M, int N, int K, cudaStream_t stream) {
  (void)stream;
  if (!X_i8 || !x_sc || !W_i8 || !w_sc || !Y || M <= 0 || N <= 0 || K <= 0) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bXs, bW, bWs, bB, bY;
    NSUInteger oX, oXs, oW, oWs, oB, oY;
    if (!lookup_mtl_buf(X_i8, &bX, &oX) || !lookup_mtl_buf(x_sc, &bXs, &oXs) ||
        !lookup_mtl_buf(W_i8, &bW, &oW) || !lookup_mtl_buf(w_sc, &bWs, &oWs) ||
        !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(Y, &bY, &oY)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalGemmArgs args = {
      (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u,
      bias ? 1u : 0u, 0u, 1u, 0u
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_gemm_i8];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bXs offset:oXs atIndex:1];
    [enc setBuffer:bW offset:oW atIndex:2];
    [enc setBuffer:bWs offset:oWs atIndex:3];
    [enc setBuffer:bB offset:oB atIndex:4];
    [enc setBuffer:bY offset:oY atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    dispatch_gemm_2d(enc, (uint32_t)M, (uint32_t)N);
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_ops_fa2_bf16(
    const uint16_t *Q, const uint16_t *K, const uint16_t *V, float *O_f32, uint16_t *O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad, int Hq, int Hkv, int D, float scale, int window, cudaStream_t stream) {
  (void)stream;
  if (!Q || !K || !V || Lq <= 0 || Lkv <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) || (D != 64 && D != 128)) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bQ, bK, bV, bOf, bOb;
    NSUInteger oQ, oK, oV, oOf, oOb;
    if (!lookup_mtl_buf(Q, &bQ, &oQ) || !lookup_mtl_buf(K, &bK, &oK) || !lookup_mtl_buf(V, &bV, &oV) ||
        !lookup_mtl_buf(O_f32, &bOf, &oOf) || !lookup_mtl_buf(O_bf16, &bOb, &oOb)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalFa2Args args = {
      (uint32_t)Lq, (uint32_t)Lkv, (uint32_t)Lq_pad, (uint32_t)Lkv_pad,
      (uint32_t)Hq, (uint32_t)Hkv, (uint32_t)D, window, 0u,
      O_f32 ? 1u : 0u, O_bf16 ? 1u : 0u, scale
    };
    uint32_t pairs = (uint32_t)Lq * (uint32_t)Hq;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_fa2_bf16];
    [enc setBuffer:bQ offset:oQ atIndex:0];
    [enc setBuffer:bK offset:oK atIndex:1];
    [enc setBuffer:bV offset:oV atIndex:2];
    [enc setBuffer:bOf offset:oOf atIndex:3];
    [enc setBuffer:bOb offset:oOb atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    if (g_mtl.gpu_tier >= 1) {
      [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)Lq + 31u) / 32u, (uint32_t)Hq, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake(pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_launch_fa2_f16(
    const __half *Q, const __half *K, const __half *V, float *O, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad, int n_heads, int head_dim, float scale, int block_causal_size, cudaStream_t stream) {
  (void)stream;
  if (!Q || !K || !V || n_q <= 0 || n_kv <= 0 || n_heads <= 0 || (head_dim != 64 && head_dim != 128)) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bQ, bK, bV, bOf, bOh;
    NSUInteger oQ, oK, oV, oOf, oOh;
    if (!lookup_mtl_buf(Q, &bQ, &oQ) || !lookup_mtl_buf(K, &bK, &oK) || !lookup_mtl_buf(V, &bV, &oV) ||
        !lookup_mtl_buf(O, &bOf, &oOf) || !lookup_mtl_buf(O_f16, &bOh, &oOh)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalFa2Args args = {
      (uint32_t)n_q, (uint32_t)n_kv, (uint32_t)n_q_pad, (uint32_t)n_kv_pad,
      (uint32_t)n_heads, (uint32_t)n_heads, (uint32_t)head_dim, 0,
      (uint32_t)(block_causal_size > 0 ? block_causal_size : 0),
      O ? 1u : 0u, O_f16 ? 1u : 0u, scale
    };
    uint32_t pairs = (uint32_t)n_q * (uint32_t)n_heads;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_fa2_f16];
    [enc setBuffer:bQ offset:oQ atIndex:0];
    [enc setBuffer:bK offset:oK atIndex:1];
    [enc setBuffer:bV offset:oV atIndex:2];
    [enc setBuffer:bOf offset:oOf atIndex:3];
    [enc setBuffer:bOh offset:oOh atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    if (g_mtl.gpu_tier >= 1) {
      [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)n_q + 31u) / 32u, (uint32_t)n_heads, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake(pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_ops_conv2d_3x3_nhwc_bf16(
    const uint16_t *X_nhwc, const uint16_t *W_ohwi, const float *bias, const float *res_f32,
    float *Y_f32, uint16_t *Y_bf16, int H, int W, int Cin, int Cout, cudaStream_t stream) {
  (void)stream;
  if (!X_nhwc || !W_ohwi || H <= 0 || W <= 0 || (Cin & 31) != 0 || (Cout & 63) != 0 || (!Y_f32 && !Y_bf16)) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bW, bB, bR, bYf, bYb;
    NSUInteger oX, oW, oB, oR, oYf, oYb;
    if (!lookup_mtl_buf(X_nhwc, &bX, &oX) || !lookup_mtl_buf(W_ohwi, &bW, &oW) ||
        !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(res_f32, &bR, &oR) ||
        !lookup_mtl_buf(Y_f32, &bYf, &oYf) || !lookup_mtl_buf(Y_bf16, &bYb, &oYb)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalConv3x3Args args = {
      (uint32_t)H, (uint32_t)W, (uint32_t)Cin, (uint32_t)Cout,
      bias ? 1u : 0u, res_f32 ? 1u : 0u, Y_f32 ? 1u : 0u, Y_bf16 ? 1u : 0u
    };
    uint32_t M = (uint32_t)H * (uint32_t)W;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_conv3x3];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bW offset:oW atIndex:1];
    [enc setBuffer:bB offset:oB atIndex:2];
    [enc setBuffer:bR offset:oR atIndex:3];
    [enc setBuffer:bYf offset:oYf atIndex:4];
    [enc setBuffer:bYb offset:oYb atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    dispatch_gemm_2d(enc, M, (uint32_t)Cout);
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

// ===========================================================================
// Wave 2: Native GPU Video/Audio & Multi-Arch DiT Dispatches (All Metal Tiers)
// ===========================================================================
extern "C" int ec_launch_rope_nd(
    const float *q_in, const float *k_in, const float *v_in,
    const int32_t *coords, const float *qk_norm_w_q, const float *qk_norm_w_k,
    __half *q_out, __half *k_out, __half *v_out,
    int n_tokens, int n_pad, int n_heads, int head_dim,
    int ndims, const int32_t axis_dims[3], float theta_base, float eps,
    cudaStream_t stream) {
  (void)stream;
  if (!q_in || !k_in || !coords || !q_out || !k_out || !axis_dims ||
      n_tokens <= 0 || n_pad < n_tokens || n_heads <= 0 || (head_dim & 1) ||
      head_dim <= 0 || ndims < 1 || ndims > 3) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bQi, bKi, bVi, bCo, bNq, bNk, bQo, bKo, bVo;
    NSUInteger oQi, oKi, oVi, oCo, oNq, oNk, oQo, oKo, oVo;
    if (!lookup_mtl_buf(q_in, &bQi, &oQi) || !lookup_mtl_buf(k_in, &bKi, &oKi) ||
        !lookup_mtl_buf(v_in, &bVi, &oVi) || !lookup_mtl_buf(coords, &bCo, &oCo) ||
        !lookup_mtl_buf(qk_norm_w_q, &bNq, &oNq) || !lookup_mtl_buf(qk_norm_w_k, &bNk, &oNk) ||
        !lookup_mtl_buf(q_out, &bQo, &oQo) || !lookup_mtl_buf(k_out, &bKo, &oKo) ||
        !lookup_mtl_buf(v_out, &bVo, &oVo)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalAxialRopeArgs args = {
      (uint32_t)n_tokens, (uint32_t)n_pad, (uint32_t)n_heads, (uint32_t)head_dim,
      (uint32_t)ndims, (uint32_t)axis_dims[0], (uint32_t)axis_dims[1], (uint32_t)axis_dims[2],
      (v_in && v_out) ? 1u : 0u, qk_norm_w_q ? 1u : 0u, qk_norm_w_k ? 1u : 0u,
      theta_base, eps
    };
    uint32_t pairs = (uint32_t)n_tokens * (uint32_t)n_heads;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_axial_rope];
    [enc setBuffer:bQi offset:oQi atIndex:0];
    [enc setBuffer:bKi offset:oKi atIndex:1];
    [enc setBuffer:bVi offset:oVi atIndex:2];
    [enc setBuffer:bCo offset:oCo atIndex:3];
    [enc setBuffer:bNq offset:oNq atIndex:4];
    [enc setBuffer:bNk offset:oNk atIndex:5];
    [enc setBuffer:bQo offset:oQo atIndex:6];
    [enc setBuffer:bKo offset:oKo atIndex:7];
    [enc setBuffer:bVo offset:oVo atIndex:8];
    [enc setBytes:&args length:sizeof(args) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_sana_linear_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    float *kv_scratch, float *z_scratch,
    float *O_f32, __half *O_f16,
    int N, int N_pad, int H, int D, cudaStream_t stream) {
  (void)stream;
  if (!Q_h || !K_h || !V_h || !kv_scratch || !z_scratch || (!O_f32 && !O_f16) ||
      N <= 0 || N_pad < N || H <= 0 || D <= 0 || D > 128) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bQ, bK, bV, bKV, bZ, bOf, bOh;
    NSUInteger oQ, oK, oV, oKV, oZ, oOf, oOh;
    if (!lookup_mtl_buf(Q_h, &bQ, &oQ) || !lookup_mtl_buf(K_h, &bK, &oK) ||
        !lookup_mtl_buf(V_h, &bV, &oV) || !lookup_mtl_buf(kv_scratch, &bKV, &oKV) ||
        !lookup_mtl_buf(z_scratch, &bZ, &oZ) || !lookup_mtl_buf(O_f32, &bOf, &oOf) ||
        !lookup_mtl_buf(O_f16, &bOh, &oOh)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalSanaArgs args = {
      (uint32_t)N, (uint32_t)N_pad, (uint32_t)H, (uint32_t)D,
      O_f32 ? 1u : 0u, O_f16 ? 1u : 0u
    };
    uint32_t d_tiles = ((uint32_t)D + 15u) / 16u;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_sana_kv_accum];
    [enc setBuffer:bK offset:oK atIndex:0];
    [enc setBuffer:bV offset:oV atIndex:1];
    [enc setBuffer:bKV offset:oKV atIndex:2];
    [enc setBuffer:bZ offset:oZ atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(d_tiles, d_tiles, (uint32_t)H)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:g_mtl.pso_sana_q_apply];
    [enc setBuffer:bQ offset:oQ atIndex:0];
    [enc setBuffer:bKV offset:oKV atIndex:1];
    [enc setBuffer:bZ offset:oZ atIndex:2];
    [enc setBuffer:bOf offset:oOf atIndex:3];
    [enc setBuffer:bOh offset:oOh atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(d_tiles, ((uint32_t)N + 63u) / 64u, (uint32_t)H)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_dwconv3x3_silu_f16(
    const float *x, const float *dw_w,
    float *y_f32, __half *y_f16,
    int H_sp, int W_sp, int C, cudaStream_t stream) {
  (void)stream;
  if (!x || (!y_f32 && !y_f16) || H_sp <= 0 || W_sp <= 0 || C <= 0) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bW, bYf, bYh;
    NSUInteger oX, oW, oYf, oYh;
    if (!lookup_mtl_buf(x, &bX, &oX) || !lookup_mtl_buf(dw_w, &bW, &oW) ||
        !lookup_mtl_buf(y_f32, &bYf, &oYf) || !lookup_mtl_buf(y_f16, &bYh, &oYh)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalDwConv3x3Args args = {
      (uint32_t)H_sp, (uint32_t)W_sp, (uint32_t)C,
      dw_w ? 1u : 0u, y_f32 ? 1u : 0u, y_f16 ? 1u : 0u
    };
    uint64_t total = (uint64_t)H_sp * (uint64_t)W_sp * (uint64_t)C;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_dwconv3x3];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bW offset:oW atIndex:1];
    [enc setBuffer:bYf offset:oYf atIndex:2];
    [enc setBuffer:bYh offset:oYh atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + 255ULL) / 256ULL), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_av_cross_attn_f16(
    const __half *Qv_h, const __half *Kv_h, const __half *Vv_h,
    const __half *Qa_h, const __half *Ka_h, const __half *Va_h,
    float *Ov_f32, __half *Ov_f16,
    float *Oa_f32, __half *Oa_f16,
    int Lv, int La, int Lv_pad, int La_pad,
    int H, int D, float scale, cudaStream_t stream) {
  (void)stream;
  if (!Qv_h || !Ka_h || !Va_h || (!Ov_f32 && !Ov_f16) ||
      Lv <= 0 || La <= 0 || Lv_pad < Lv || La_pad < La || H <= 0 || (D != 64 && D != 128)) return -1;
  bool do_a2v = (Qa_h && Kv_h && Vv_h && (Oa_f32 || Oa_f16));
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bQv, bKa, bVa, bOvf, bOvh;
    NSUInteger oQv, oKa, oVa, oOvf, oOvh;
    if (!lookup_mtl_buf(Qv_h, &bQv, &oQv) || !lookup_mtl_buf(Ka_h, &bKa, &oKa) ||
        !lookup_mtl_buf(Va_h, &bVa, &oVa) || !lookup_mtl_buf(Ov_f32, &bOvf, &oOvf) ||
        !lookup_mtl_buf(Ov_f16, &bOvh, &oOvh)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    EcMetalAvCrossAttnArgs v_args = {
      (uint32_t)Lv, (uint32_t)La, (uint32_t)Lv_pad, (uint32_t)La_pad,
      (uint32_t)H, (uint32_t)D, Ov_f32 ? 1u : 0u, Ov_f16 ? 1u : 0u, scale
    };
    [enc setComputePipelineState:g_mtl.pso_av_cross_attn];
    [enc setBuffer:bQv offset:oQv atIndex:0];
    [enc setBuffer:bKa offset:oKa atIndex:1];
    [enc setBuffer:bVa offset:oVa atIndex:2];
    [enc setBuffer:bOvf offset:oOvf atIndex:3];
    [enc setBuffer:bOvh offset:oOvh atIndex:4];
    [enc setBytes:&v_args length:sizeof(v_args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)Lv * (uint32_t)H, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    if (do_a2v) {
      id<MTLBuffer> bQa, bKv, bVv, bOaf, bOah;
      NSUInteger oQa, oKv, oVv, oOaf, oOah;
      if (!lookup_mtl_buf(Qa_h, &bQa, &oQa) || !lookup_mtl_buf(Kv_h, &bKv, &oKv) ||
          !lookup_mtl_buf(Vv_h, &bVv, &oVv) || !lookup_mtl_buf(Oa_f32, &bOaf, &oOaf) ||
          !lookup_mtl_buf(Oa_f16, &bOah, &oOah)) {
        pthread_mutex_unlock(&g_mtl.mu);
        return -1;
      }
      EcMetalAvCrossAttnArgs a_args = {
        (uint32_t)La, (uint32_t)Lv, (uint32_t)La_pad, (uint32_t)Lv_pad,
        (uint32_t)H, (uint32_t)D, Oa_f32 ? 1u : 0u, Oa_f16 ? 1u : 0u, scale
      };
      [enc setBuffer:bQa offset:oQa atIndex:0];
      [enc setBuffer:bKv offset:oKv atIndex:1];
      [enc setBuffer:bVv offset:oVv atIndex:2];
      [enc setBuffer:bOaf offset:oOaf atIndex:3];
      [enc setBuffer:bOah offset:oOah atIndex:4];
      [enc setBytes:&a_args length:sizeof(a_args) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((uint32_t)La * (uint32_t)H, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_quant_row_i8(
    const float *src_f32, const __half *src_f16,
    int8_t *dst_i8, float *dst_sc,
    int rows, int cols, int apply_gelu, cudaStream_t stream) {
  (void)stream;
  if ((!src_f32 && !src_f16) || !dst_i8 || !dst_sc || rows <= 0 || cols <= 0) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bSf, bSh, bDi, bDs;
    NSUInteger oSf, oSh, oDi, oDs;
    if (!lookup_mtl_buf(src_f32, &bSf, &oSf) || !lookup_mtl_buf(src_f16, &bSh, &oSh) ||
        !lookup_mtl_buf(dst_i8, &bDi, &oDi) || !lookup_mtl_buf(dst_sc, &bDs, &oDs)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    uint32_t aligned16 = (((cols & 3) == 0) && ((oDi & 3u) == 0u) &&
                          (src_f32 ? ((oSf & 15u) == 0u) : ((oSh & 7u) == 0u))) ? 1u : 0u;
    EcMetalQuantRowI8Args args = {
      (uint32_t)rows, (uint32_t)cols, src_f32 ? 0u : 1u, apply_gelu ? 1u : 0u, aligned16
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_quant_row_i8];
    [enc setBuffer:bSf offset:oSf atIndex:0];
    [enc setBuffer:bSh offset:oSh atIndex:1];
    [enc setBuffer:bDi offset:oDi atIndex:2];
    [enc setBuffer:bDs offset:oDs atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_causal_conv1d_snake_f32(
    const float *x, const float *w, const float *bias, const float *snake_alpha,
    float *y, int Cin, int Cout, int T, int K, int dilation, cudaStream_t stream) {
  (void)stream;
  if (!x || !w || !y || Cin <= 0 || Cout <= 0 || T <= 0 || K <= 0 || dilation <= 0) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bW, bB, bS, bY;
    NSUInteger oX, oW, oB, oS, oY;
    if (!lookup_mtl_buf(x, &bX, &oX) || !lookup_mtl_buf(w, &bW, &oW) ||
        !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(snake_alpha, &bS, &oS) ||
        !lookup_mtl_buf(y, &bY, &oY)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalCausalConv1dSnakeArgs args = {
      (uint32_t)Cin, (uint32_t)Cout, (uint32_t)T, (uint32_t)K, (uint32_t)dilation,
      bias ? 1u : 0u, snake_alpha ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_conv1d_snake];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bW offset:oW atIndex:1];
    [enc setBuffer:bB offset:oB atIndex:2];
    [enc setBuffer:bS offset:oS atIndex:3];
    [enc setBuffer:bY offset:oY atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)T + 127u) / 128u, (uint32_t)Cout, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_istft_overlap_add_f32(
    const float *spec_re, const float *spec_im, const float *window,
    float *wav_out, int n_frames, int n_fft, int hop, cudaStream_t stream) {
  (void)stream;
  if (!spec_re || !spec_im || !window || !wav_out ||
      n_frames <= 0 || n_fft < 4 || (n_fft & 1) || hop <= 0 || hop > n_fft)
    return -1;
  if (ec_hal_init() != 0) return -1;
  uint32_t out_len = (uint32_t)(n_frames - 1) * (uint32_t)hop + (uint32_t)n_fft;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bRe, bIm, bWin, bOut;
    NSUInteger oRe, oIm, oWin, oOut;
    if (!lookup_mtl_buf(spec_re, &bRe, &oRe) || !lookup_mtl_buf(spec_im, &bIm, &oIm) ||
        !lookup_mtl_buf(window, &bWin, &oWin) || !lookup_mtl_buf(wav_out, &bOut, &oOut)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalIstftArgs args = { (uint32_t)n_frames, (uint32_t)n_fft, (uint32_t)hop, out_len };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_istft];
    [enc setBuffer:bRe offset:oRe atIndex:0];
    [enc setBuffer:bIm offset:oIm atIndex:1];
    [enc setBuffer:bWin offset:oWin atIndex:2];
    [enc setBuffer:bOut offset:oOut atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((out_len + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_causal_conv3d_tiled_f32(
    const float *x, const float *w, const float *bias,
    float *y, int Cin, int Cout, int T, int H, int W, int Kt,
    int apply_silu, cudaStream_t stream) {
  (void)stream;
  if (!x || !w || !y || Cin <= 0 || Cout <= 0 || T <= 0 || H <= 0 || W <= 0 || Kt <= 0) return -1;
  if (ec_hal_init() != 0) return -1;
  uint32_t sp_tot = (uint32_t)T * (uint32_t)H * (uint32_t)W;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bW, bB, bY;
    NSUInteger oX, oW, oB, oY;
    if (!lookup_mtl_buf(x, &bX, &oX) || !lookup_mtl_buf(w, &bW, &oW) ||
        !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(y, &bY, &oY)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalCausalConv3dArgs args = {
      (uint32_t)Cin, (uint32_t)Cout, (uint32_t)T, (uint32_t)H, (uint32_t)W, (uint32_t)Kt,
      bias ? 1u : 0u, apply_silu ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_conv3d_tiled];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bW offset:oW atIndex:1];
    [enc setBuffer:bB offset:oB atIndex:2];
    [enc setBuffer:bY offset:oY atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((sp_tot + 127u) / 128u, (uint32_t)Cout, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

int ec_backend_vel_blend_f32(
    const float *x, const float *h, float *v, float scale,
    size_t n_elems, cudaStream_t stream) {
  (void)stream;
  if (!x || !h || !v || n_elems == 0 || n_elems > 0x7FFFFFFFu) return -1;
  if (ec_hal_init() != 0) return -1;
  uint32_t n = (uint32_t)n_elems;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bH, bV;
    NSUInteger oX, oH, oV;
    if (!lookup_mtl_buf(x, &bX, &oX) || !lookup_mtl_buf(h, &bH, &oH) || !lookup_mtl_buf(v, &bV, &oV)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    uint32_t aligned16 = ((oX & 15u) == 0u && (oH & 15u) == 0u && (oV & 15u) == 0u) ? 1u : 0u;
    uint32_t n_work = aligned16 ? ((n >> 2u) + (n & 3u)) : n;
    EcMetalVelBlendArgs args = { n, scale, aligned16 };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_vel_blend];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bH offset:oH atIndex:1];
    [enc setBuffer:bV offset:oV atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_work + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

int ec_backend_l1_rel_delta_f32(
    const float *a, const float *b, float *stats2,
    size_t n_elems, cudaStream_t stream) {
  (void)stream;
  if (!a || !b || !stats2 || n_elems == 0 || n_elems > 0x7FFFFFFFu) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bA, bB, bS;
    NSUInteger oA, oB, oS;
    if (!lookup_mtl_buf(a, &bA, &oA) || !lookup_mtl_buf(b, &bB, &oB) || !lookup_mtl_buf(stats2, &bS, &oS)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    uint32_t aligned16 = ((oA & 15u) == 0u && (oB & 15u) == 0u) ? 1u : 0u;
    NSUInteger max_t = [g_mtl.pso_l1_rel_delta maxTotalThreadsPerThreadgroup];
    NSUInteger tg_sz = 1024u;
    while (tg_sz > max_t && tg_sz > 64u) tg_sz >>= 1u;
    EcMetalL1RelDeltaArgs args = { (uint32_t)n_elems, aligned16 };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_l1_rel_delta];
    [enc setBuffer:bA offset:oA atIndex:0];
    [enc setBuffer:bB offset:oB atIndex:1];
    [enc setBuffer:bS offset:oS atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

int ec_backend_rf_sampler_step_f32(
    float *x, const float *v, float *prev_x, float *prev_h0, float *prev_h1,
    size_t n_elems, const ec_rf_step_coeffs_t *c, cudaStream_t stream) {
  (void)stream;
  if (!x || !v || !c || n_elems == 0 || n_elems > 0x7FFFFFFFu) return -1;
  if (ec_hal_init() != 0) return -1;
  uint32_t n = (uint32_t)n_elems;
  uint32_t fl = ((uint32_t)(c->mode & 3)) | (c->has_corr ? 4u : 0u) | (c->save_x0 ? 8u : 0u) |
                (prev_x ? 16u : 0u) | (prev_h0 ? 32u : 0u) | (prev_h1 ? 64u : 0u);
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX, bV, bPX, bH0, bH1;
    NSUInteger oX, oV, oPX, oH0, oH1;
    if (!lookup_mtl_buf(x, &bX, &oX) || !lookup_mtl_buf(v, &bV, &oV) ||
        !lookup_mtl_buf(prev_x, &bPX, &oPX) || !lookup_mtl_buf(prev_h0, &bH0, &oH0) ||
        !lookup_mtl_buf(prev_h1, &bH1, &oH1)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    bool al16 = ((oX & 15u) == 0u && (oV & 15u) == 0u &&
                 (!prev_x || (oPX & 15u) == 0u) &&
                 (!prev_h0 || (oH0 & 15u) == 0u) &&
                 (!prev_h1 || (oH1 & 15u) == 0u));
    uint32_t fl_exec = fl | (al16 ? 128u : 0u);
    uint32_t n_work = al16 ? ((n >> 2u) + (n & 3u)) : n;
    EcMetalRfSamplerStepArgs args = {
      n, fl_exec, c->a_x, c->a_xc, c->b_0, c->b_1, c->b_2, c->sigma_cur, c->c_0, c->c_1, c->c_2
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_rf_sampler_step];
    [enc setBuffer:bX  offset:oX  atIndex:0];
    [enc setBuffer:bV  offset:oV  atIndex:1];
    [enc setBuffer:bPX offset:oPX atIndex:2];
    [enc setBuffer:bH0 offset:oH0 atIndex:3];
    [enc setBuffer:bH1 offset:oH1 atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((n_work + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

// ===========================================================================
// Wave 5 Realtime 5x-12x Metal Operators (W4A8, TaylorSeer, Sparge, CausVid, TC Conv3D, TAE)
// ===========================================================================
extern "C" int ec_backend_quant_w4_g64(
    const __half *src_f16, uint8_t *dst_w4, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  (void)stream;
  if (!src_f16 || !dst_w4 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  id<MTLBuffer> bS = nil, bW = nil, bSc = nil;
  NSUInteger oS = 0, oW = 0, oSc = 0;
  if (!lookup_mtl_buf(src_f16, &bS, &oS) || !lookup_mtl_buf(dst_w4, &bW, &oW) ||
      !lookup_mtl_buf(dst_sc, &bSc, &oSc)) {
    pthread_mutex_unlock(&g_mtl.mu);
    return -1;
  }
  @autoreleasepool {
    EcMetalQuantW4G64Args args = { (uint32_t)rows, (uint32_t)cols };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_quant_w4_g64];
    [enc setBuffer:bS  offset:oS  atIndex:0];
    [enc setBuffer:bW  offset:oW  atIndex:1];
    [enc setBuffer:bSc offset:oSc atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows * (NSUInteger)(cols >> 6), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_gemm_w4a8(
    const int8_t *X_i8, const float *x_sc,
    const uint8_t *W_i4, const float *w_sc,
    const float *bias, const float *res,
    float *Y_f32, __half *Y_f16,
    int M, int N, int K, int epilogue, cudaStream_t stream) {
  (void)stream;
  if (!X_i8 || !x_sc || !W_i4 || !w_sc || M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0 || (!Y_f32 && !Y_f16))
    return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  id<MTLBuffer> bX = nil, bXS = nil, bW = nil, bWS = nil, bB = nil, bR = nil, bY32 = nil, bY16 = nil;
  NSUInteger oX = 0, oXS = 0, oW = 0, oWS = 0, oB = 0, oR = 0, oY32 = 0, oY16 = 0;
  if (!lookup_mtl_buf(X_i8, &bX, &oX) || !lookup_mtl_buf(x_sc, &bXS, &oXS) ||
      !lookup_mtl_buf(W_i4, &bW, &oW) || !lookup_mtl_buf(w_sc, &bWS, &oWS) ||
      !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(res, &bR, &oR) ||
      !lookup_mtl_buf(Y_f32, &bY32, &oY32) || !lookup_mtl_buf(Y_f16, &bY16, &oY16)) {
    pthread_mutex_unlock(&g_mtl.mu);
    return -1;
  }
  @autoreleasepool {
    EcMetalGemmW4A8Args args = {
      (uint32_t)M, (uint32_t)N, (uint32_t)K, (uint32_t)epilogue,
      bias ? 1u : 0u, res ? 1u : 0u, Y_f32 ? 1u : 0u, Y_f16 ? 1u : 0u
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_gemm_w4a8];
    [enc setBuffer:bX   offset:oX   atIndex:0];
    [enc setBuffer:bXS  offset:oXS  atIndex:1];
    [enc setBuffer:bW   offset:oW   atIndex:2];
    [enc setBuffer:bWS  offset:oWS  atIndex:3];
    [enc setBuffer:bB   offset:oB   atIndex:4];
    [enc setBuffer:bR   offset:oR   atIndex:5];
    [enc setBuffer:bY32 offset:oY32 atIndex:6];
    [enc setBuffer:bY16 offset:oY16 atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    if (g_mtl.gpu_tier >= 1) {
      [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)N + 31u) / 32u, ((uint32_t)M + 63u) / 64u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)N + 15u) / 16u, ((NSUInteger)M + 15u) / 16u, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_taylorseer_predict_f32(
    const float *f0, const float *f1, const float *f2, float *out,
    float w0, float w1, float w2, size_t n_elems, cudaStream_t stream) {
  (void)stream;
  if (!f0 || !out || n_elems == 0 || n_elems > 0x7FFFFFFFu) return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  id<MTLBuffer> b0 = nil, b1 = nil, b2 = nil, bO = nil;
  NSUInteger o0 = 0, o1 = 0, o2 = 0, oO = 0;
  if (!lookup_mtl_buf(f0, &b0, &o0) || !lookup_mtl_buf(f1, &b1, &o1) ||
      !lookup_mtl_buf(f2, &b2, &o2) || !lookup_mtl_buf(out, &bO, &oO)) {
    pthread_mutex_unlock(&g_mtl.mu);
    return -1;
  }
  @autoreleasepool {
    uint32_t n = (uint32_t)n_elems;
    uint32_t aligned16 = ((o0 & 15u) == 0u && (oO & 15u) == 0u &&
                          (!f1 || (o1 & 15u) == 0u) && (!f2 || (o2 & 15u) == 0u)) ? 1u : 0u;
    uint32_t n_work = aligned16 ? ((n >> 2u) + (n & 3u)) : n;
    EcMetalTaylorSeerArgs args = { n, f1 ? 1u : 0u, f2 ? 1u : 0u, aligned16, w0, w1, w2 };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_taylorseer_predict];
    [enc setBuffer:b0 offset:o0 atIndex:0];
    [enc setBuffer:b1 offset:o1 atIndex:1];
    [enc setBuffer:b2 offset:o2 atIndex:2];
    [enc setBuffer:bO offset:oO atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n_work + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_sparge_mask_f16(
    const __half *Q_h, const __half *K_h, uint8_t *mask_out,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, int head_dim, float scale, float keep_ratio, int block_causal_size,
    cudaStream_t stream) {
  (void)stream;
  if (!Q_h || !K_h || !mask_out || n_q <= 0 || n_kv <= 0 || n_heads <= 0 || head_dim <= 0 || head_dim > 128)
    return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  id<MTLBuffer> bQ = nil, bK = nil, bM = nil;
  NSUInteger oQ = 0, oK = 0, oM = 0;
  if (!lookup_mtl_buf(Q_h, &bQ, &oQ) || !lookup_mtl_buf(K_h, &bK, &oK) ||
      !lookup_mtl_buf(mask_out, &bM, &oM)) {
    pthread_mutex_unlock(&g_mtl.mu);
    return -1;
  }
  @autoreleasepool {
    float kr = keep_ratio;
    if (kr < 0.05f) kr = 0.05f;
    if (kr > 1.0f)  kr = 1.0f;
    EcMetalSpargeMaskArgs args = {
      (uint32_t)n_q, (uint32_t)n_kv, (uint32_t)n_q_pad, (uint32_t)n_kv_pad,
      (uint32_t)n_heads, (uint32_t)head_dim, (uint32_t)(block_causal_size > 0 ? block_causal_size : 0),
      scale, kr
    };
    NSUInteger n_kb = ((NSUInteger)n_kv + 15u) >> 4u;
    NSUInteger n_qb = ((NSUInteger)n_q + 15u) >> 4u;
    size_t need_bytes = (size_t)n_heads * (size_t)n_kb * (size_t)head_dim * sizeof(uint16_t);
    if (need_bytes < 256u) need_bytes = 256u;
    if (!g_mtl.sparge_kpool_buf || g_mtl.sparge_kpool_cap < need_bytes) {
      size_t alloc_b = (need_bytes + 4095u) & ~4095u;
      g_mtl.sparge_kpool_buf = [g_mtl.dev newBufferWithLength:alloc_b options:MTLResourceStorageModePrivate];
      if (!g_mtl.sparge_kpool_buf) {
        pthread_mutex_unlock(&g_mtl.mu);
        return -1;
      }
      g_mtl.sparge_kpool_cap = alloc_b;
    }
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_sparge_pool_k];
    [enc setBuffer:bK offset:oK atIndex:0];
    [enc setBuffer:g_mtl.sparge_kpool_buf offset:0 atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_kb, (NSUInteger)n_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:g_mtl.pso_sparge_mask_f16];
    [enc setBuffer:bQ offset:oQ atIndex:0];
    [enc setBuffer:g_mtl.sparge_kpool_buf offset:0 atIndex:1];
    [enc setBuffer:bM offset:oM atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_qb, (NSUInteger)n_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_sage_sparge_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    int8_t *q_i8, int8_t *k_i8, float *q_sc, float *k_sc, float *sage2_buf,
    const uint8_t *sparge_mask16,
    float *O_f32, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, int head_dim, float scale, int block_causal_size,
    cudaStream_t stream) {
  (void)q_i8; (void)k_i8; (void)q_sc; (void)k_sc; (void)sage2_buf;
  if (!sparge_mask16) {
    return ec_launch_fa2_f16(Q_h, K_h, V_h, O_f32, O_f16,
                             n_q, n_kv, n_q_pad, n_kv_pad, n_heads, head_dim,
                             scale, block_causal_size, stream);
  }
  if (!Q_h || !K_h || !V_h || n_q <= 0 || n_kv <= 0 || n_heads <= 0 || (head_dim != 64 && head_dim != 128))
    return -1;
  if (ec_hal_init() != 0) return -1;
  if (g_mtl.gpu_tier == 0 || !g_mtl.pso_sparge_attn_f16) {
    return ec_launch_fa2_f16(Q_h, K_h, V_h, O_f32, O_f16,
                             n_q, n_kv, n_q_pad, n_kv_pad, n_heads, head_dim,
                             scale, block_causal_size, stream);
  }
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bQ, bK, bV, bM, bOf, bOh;
    NSUInteger oQ, oK, oV, oM, oOf, oOh;
    if (!lookup_mtl_buf(Q_h, &bQ, &oQ) || !lookup_mtl_buf(K_h, &bK, &oK) ||
        !lookup_mtl_buf(V_h, &bV, &oV) || !lookup_mtl_buf(sparge_mask16, &bM, &oM) ||
        !lookup_mtl_buf(O_f32, &bOf, &oOf) || !lookup_mtl_buf(O_f16, &bOh, &oOh)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return -1;
    }
    EcMetalFa2Args args = {
      (uint32_t)n_q, (uint32_t)n_kv, (uint32_t)n_q_pad, (uint32_t)n_kv_pad,
      (uint32_t)n_heads, (uint32_t)n_heads, (uint32_t)head_dim, 0,
      (uint32_t)(block_causal_size > 0 ? block_causal_size : 0),
      O_f32 ? 1u : 0u, O_f16 ? 1u : 0u, scale
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_sparge_attn_f16];
    [enc setBuffer:bQ  offset:oQ  atIndex:0];
    [enc setBuffer:bK  offset:oK  atIndex:1];
    [enc setBuffer:bV  offset:oV  atIndex:2];
    [enc setBuffer:bM  offset:oM  atIndex:3];
    [enc setBuffer:bOf offset:oOf atIndex:4];
    [enc setBuffer:bOh offset:oOh atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_q + 15u) >> 4u, (NSUInteger)n_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_causvid_kv_append_f16(
    __half *k_ring, __half *v_ring,
    const __half *chunk_k, const __half *chunk_v,
    int H, int cap_tokens, int chunk_tokens, int chunk_pad, int D, int write_pos,
    cudaStream_t stream) {
  (void)stream;
  if (!k_ring || !v_ring || !chunk_k || !chunk_v || H <= 0 || cap_tokens <= 0 || chunk_tokens <= 0 || D <= 0)
    return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  id<MTLBuffer> bKR = nil, bVR = nil, bCK = nil, bCV = nil;
  NSUInteger oKR = 0, oVR = 0, oCK = 0, oCV = 0;
  if (!lookup_mtl_buf(k_ring, &bKR, &oKR) || !lookup_mtl_buf(v_ring, &bVR, &oVR) ||
      !lookup_mtl_buf(chunk_k, &bCK, &oCK) || !lookup_mtl_buf(chunk_v, &bCV, &oCV)) {
    pthread_mutex_unlock(&g_mtl.mu);
    return -1;
  }
  @autoreleasepool {
    uint32_t wp = (uint32_t)((write_pos % cap_tokens + cap_tokens) % cap_tokens);
    EcMetalCausVidAppendArgs args = {
      (uint32_t)H, (uint32_t)cap_tokens, (uint32_t)chunk_tokens,
      (uint32_t)chunk_pad, (uint32_t)D, wp
    };
    NSUInteger tot = (NSUInteger)H * (NSUInteger)chunk_tokens * (NSUInteger)D;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_causvid_kv_append];
    [enc setBuffer:bKR offset:oKR atIndex:0];
    [enc setBuffer:bVR offset:oVR atIndex:1];
    [enc setBuffer:bCK offset:oCK atIndex:2];
    [enc setBuffer:bCV offset:oCV atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_conv3d_causal_tc_f16(
    const __half *x_f16, const __half *w_f16, const float *bias,
    float *y_f32, __half *y_f16,
    int Cin, int Cout, int T, int H, int W, int Kt, int apply_silu,
    cudaStream_t stream) {
  (void)stream;
  if (!x_f16 || !w_f16 || (!y_f32 && !y_f16) || Cin <= 0 || Cout <= 0 || T <= 0 || H <= 0 || W <= 0 || Kt <= 0)
    return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  id<MTLBuffer> bX = nil, bW = nil, bB = nil, bY32 = nil, bY16 = nil;
  NSUInteger oX = 0, oW = 0, oB = 0, oY32 = 0, oY16 = 0;
  if (!lookup_mtl_buf(x_f16, &bX, &oX) || !lookup_mtl_buf(w_f16, &bW, &oW) ||
      !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(y_f32, &bY32, &oY32) ||
      !lookup_mtl_buf(y_f16, &bY16, &oY16)) {
    pthread_mutex_unlock(&g_mtl.mu);
    return -1;
  }
  @autoreleasepool {
    EcMetalConv3dTcF16Args args = {
      (uint32_t)Cin, (uint32_t)Cout, (uint32_t)T, (uint32_t)H, (uint32_t)W, (uint32_t)Kt,
      bias ? 1u : 0u, apply_silu ? 1u : 0u, y_f32 ? 1u : 0u, y_f16 ? 1u : 0u
    };
    NSUInteger M = (NSUInteger)T * (NSUInteger)H * (NSUInteger)W;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_conv3d_tc_f16];
    [enc setBuffer:bX   offset:oX   atIndex:0];
    [enc setBuffer:bW   offset:oW   atIndex:1];
    [enc setBuffer:bB   offset:oB   atIndex:2];
    [enc setBuffer:bY32 offset:oY32 atIndex:3];
    [enc setBuffer:bY16 offset:oY16 atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    if (g_mtl.gpu_tier >= 1) {
      [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)Cout + 31u) / 32u, (M + 31u) / 32u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake((M + 127u) / 128u, (NSUInteger)Cout, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_backend_tae_preview_rgb8(
    const float *latent_f32, const __half *w_enc_f16, const __half *w_dec_f16,
    float *mid_scratch, uint8_t *rgb8_out,
    int T, int C_lat, int H_lat, int W_lat, int up_scale, int is_video_3d,
    cudaStream_t stream) {
  (void)stream;
  if (!latent_f32 || !w_enc_f16 || !w_dec_f16 || !mid_scratch || !rgb8_out ||
      T <= 0 || C_lat <= 0 || H_lat <= 0 || W_lat <= 0 || up_scale <= 0)
    return -1;
  if (ec_hal_init() != 0) return -1;
  pthread_mutex_lock(&g_mtl.mu);
  id<MTLBuffer> bL = nil, bE = nil, bD = nil, bM = nil, bR = nil;
  NSUInteger oL = 0, oE = 0, oD = 0, oM = 0, oR = 0;
  if (!lookup_mtl_buf(latent_f32, &bL, &oL) || !lookup_mtl_buf(w_enc_f16, &bE, &oE) ||
      !lookup_mtl_buf(w_dec_f16, &bD, &oD) || !lookup_mtl_buf(mid_scratch, &bM, &oM) ||
      !lookup_mtl_buf(rgb8_out, &bR, &oR)) {
    pthread_mutex_unlock(&g_mtl.mu);
    return -1;
  }
  @autoreleasepool {
    EcMetalTaePreviewArgs args = {
      (uint32_t)T, (uint32_t)C_lat, (uint32_t)H_lat, (uint32_t)W_lat,
      (uint32_t)up_scale, is_video_3d ? 1u : 0u
    };
    NSUInteger n_sp = (NSUInteger)T * (NSUInteger)H_lat * (NSUInteger)W_lat;
    NSUInteger n_px = n_sp * (NSUInteger)up_scale * (NSUInteger)up_scale;
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_tae_stage1];
    [enc setBuffer:bL offset:oL atIndex:0];
    [enc setBuffer:bE offset:oE atIndex:1];
    [enc setBuffer:bM offset:oM atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_sp + 127u) / 128u, 32, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:g_mtl.pso_tae_stage2];
    [enc setBuffer:bM offset:oM atIndex:0];
    [enc setBuffer:bD offset:oD atIndex:1];
    [enc setBuffer:bR offset:oR atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_px + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}


// ===========================================================================
// Wave 6: Zero-Sync GPU DiT Glue + Pure IEEE FP32 Hardware SGEMM
// ===========================================================================
extern "C" int ec_launch_adaln_zero(
    const float *x, const float *norm_w, const float *shift, const float *scale,
    float *y, __half *y_f16, int n_rows, int dim, float eps, int norm_mode,
    cudaStream_t stream) {
  if (!x || !y || n_rows <= 0 || dim <= 0) return -1;
  if (ec_hal_init() != 0 || !g_mtl.pso_adaln_zero) {
    return ec_metal_cpu_adaln_zero(x, norm_w, shift, scale, y, y_f16, n_rows, dim, eps, norm_mode, stream);
  }
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX = nil, bNw = nil, bSh = nil, bSc = nil, bY = nil, bYh = nil;
    NSUInteger oX = 0, oNw = 0, oSh = 0, oSc = 0, oY = 0, oYh = 0;
    if (!lookup_mtl_buf(x, &bX, &oX) || !lookup_mtl_buf(norm_w, &bNw, &oNw) ||
        !lookup_mtl_buf(shift, &bSh, &oSh) || !lookup_mtl_buf(scale, &bSc, &oSc) ||
        !lookup_mtl_buf(y, &bY, &oY) || !lookup_mtl_buf(y_f16, &bYh, &oYh)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return ec_metal_cpu_adaln_zero(x, norm_w, shift, scale, y, y_f16, n_rows, dim, eps, norm_mode, stream);
    }
    uint32_t aligned16 = (((dim & 3) == 0) && ((oX & 15u) == 0u) && ((oY & 15u) == 0u) &&
                          (!norm_w || (oNw & 15u) == 0u) && (!shift || (oSh & 15u) == 0u) &&
                          (!scale || (oSc & 15u) == 0u) && (!y_f16 || (oYh & 7u) == 0u)) ? 1u : 0u;
    EcMetalAdalnZeroArgs args = {
      (uint32_t)n_rows, (uint32_t)dim, (uint32_t)norm_mode,
      norm_w ? 1u : 0u, shift ? 1u : 0u, scale ? 1u : 0u, y_f16 ? 1u : 0u, aligned16,
      eps
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_adaln_zero];
    [enc setBuffer:bX  offset:oX  atIndex:0];
    [enc setBuffer:bNw offset:oNw atIndex:1];
    [enc setBuffer:bSh offset:oSh atIndex:2];
    [enc setBuffer:bSc offset:oSc atIndex:3];
    [enc setBuffer:bY  offset:oY  atIndex:4];
    [enc setBuffer:bYh offset:oYh atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_launch_gated_res(
    float *x, const float *h, const float *gate, int n_rows, int dim, cudaStream_t stream) {
  if (!x || !h || !gate || n_rows <= 0 || dim <= 0) return -1;
  if (ec_hal_init() != 0 || !g_mtl.pso_gated_res) {
    return ec_metal_cpu_gated_res(x, h, gate, n_rows, dim, stream);
  }
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX = nil, bH = nil, bG = nil;
    NSUInteger oX = 0, oH = 0, oG = 0;
    if (!lookup_mtl_buf(x, &bX, &oX) || !lookup_mtl_buf(h, &bH, &oH) || !lookup_mtl_buf(gate, &bG, &oG)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return ec_metal_cpu_gated_res(x, h, gate, n_rows, dim, stream);
    }
    uint32_t aligned16 = (((dim & 3) == 0) && ((oX & 15u) == 0u) && ((oH & 15u) == 0u) && ((oG & 15u) == 0u)) ? 1u : 0u;
    EcMetalGatedResArgs args = { (uint32_t)n_rows, (uint32_t)dim, aligned16 };
    NSUInteger work = aligned16 ? ((NSUInteger)n_rows * (NSUInteger)(dim >> 2))
                                : ((NSUInteger)n_rows * (NSUInteger)dim);
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_gated_res];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bH offset:oH atIndex:1];
    [enc setBuffer:bG offset:oG atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((work + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}

extern "C" int ec_ops_gemm_f32(
    const float *X, const float *W, const float *bias,
    float *Y_f32, int M, int N, int K, cudaStream_t stream) {
  if (!X || !W || !Y_f32 || M <= 0 || N <= 0 || K <= 0) return -1;
  if (ec_hal_init() != 0 || g_mtl.gpu_tier == 0 || !g_mtl.pso_gemm_f32) {
    return ec_metal_cpu_gemm_f32(X, W, bias, Y_f32, M, N, K, stream);
  }
  pthread_mutex_lock(&g_mtl.mu);
  @autoreleasepool {
    id<MTLBuffer> bX = nil, bW = nil, bB = nil, bY = nil;
    NSUInteger oX = 0, oW = 0, oB = 0, oY = 0;
    if (!lookup_mtl_buf(X, &bX, &oX) || !lookup_mtl_buf(W, &bW, &oW) ||
        !lookup_mtl_buf(bias, &bB, &oB) || !lookup_mtl_buf(Y_f32, &bY, &oY)) {
      pthread_mutex_unlock(&g_mtl.mu);
      return ec_metal_cpu_gemm_f32(X, W, bias, Y_f32, M, N, K, stream);
    }
    EcMetalGemmArgs args = {
      (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u,
      bias ? 1u : 0u, 0u, 1u, 0u
    };
    id<MTLComputeCommandEncoder> enc = get_encoder_locked();
    [enc setComputePipelineState:g_mtl.pso_gemm_f32];
    [enc setBuffer:bX offset:oX atIndex:0];
    [enc setBuffer:bW offset:oW atIndex:1];
    [enc setBuffer:bB offset:oB atIndex:2];
    [enc setBuffer:bY offset:oY atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)N + 63u) / 64u, ((uint32_t)M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish_op_locked();
  }
  pthread_mutex_unlock(&g_mtl.mu);
  return 0;
}
