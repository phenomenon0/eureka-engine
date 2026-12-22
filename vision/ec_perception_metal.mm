// vision/ec_perception_metal.mm — Apple Silicon Metal 3.1/4 Compute Bridge for Eureka Perception
// Zero external ML frameworks; deferred MTLCommandBuffer batching + Unified Memory MTLBuffer.
// Guarded under #if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL)).

#include "ec_perception_metal.h"

#if defined(__APPLE__) && (defined(EC_PERCEPTION_METAL) || defined(EC_P_METAL))

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

typedef struct {
  uint32_t p0, p1, p2, p3;
  uint32_t p4, p5, p6, p7;
  uint32_t p8, p9, p10, p11;
  uint32_t o0, o1, o2, o3;
  uint32_t o4, o5, o6, o7;
  float    f0, f1, f2, f3;
} EcMtlParams;

enum EcMtlPipeId {
  MTL_PIPE_LINEAR_SIMD = 0,
  MTL_PIPE_LINEAR_F32,
  MTL_PIPE_CONV2D,
  MTL_PIPE_CONV_T2D,
  MTL_PIPE_LAYERNORM,
  MTL_PIPE_RMSNORM,
  MTL_PIPE_GROUPNORM,
  MTL_PIPE_ROPE_QKV,
  MTL_PIPE_FA2,
  MTL_PIPE_ELEMWISE,
  MTL_PIPE_SPATIAL,
  MTL_PIPE_DEFORM_DFL,
  MTL_PIPE_GEMM_W4A8,
  MTL_PIPE_CONV3X3_TILED,
  MTL_PIPE_FA2_SIMD,
  MTL_PIPE_WAVE5_HEADS,
  MTL_PIPE_COUNT
};

#define PMTL_MAX_ALLOCS 2048
#define PMTL_MAX_BATCH   128

struct EcMtlAlloc {
  uintptr_t     base;
  size_t        size;
  id<MTLBuffer> buf;
};

static constexpr uint32_t EC_MTL_GRAPH_MAGIC = 0x45434D47u; // "ECMG"

enum EcMtlNodeKind {
  MTL_NODE_DISPATCH = 0,
  MTL_NODE_MEMSET,
  MTL_NODE_MEMCPY_D2D
};

struct EcMtlGraphNode {
  EcMtlNodeKind kind;
  EcMtlPipeId   pid;
  id<MTLBuffer> bufs[6];
  id<MTLBuffer> e0;
  id<MTLBuffer> e1;
  EcMtlParams   pc;
  MTLSize       tg_grid;
  MTLSize       tg_size;
  void         *dst_ptr;
  const void   *src_ptr;
  int           fill_val;
  size_t        nbytes;
};

struct EcMtlGraph {
  uint32_t                    magic;
  std::vector<EcMtlGraphNode> nodes;
};

struct EcMtlState {
  id<MTLDevice>                dev;
  id<MTLCommandQueue>          queue;
  id<MTLLibrary>               lib;
  id<MTLComputePipelineState>  pipes[MTL_PIPE_COUNT];
  id<MTLBuffer>                dummy;
  id<MTLCommandBuffer>         cb;
  id<MTLComputeCommandEncoder> enc;
  int                          pending;
  int                          has_simdgroup_mat;
  char                         gpu_name[256];
  EcMtlAlloc                   allocs[PMTL_MAX_ALLOCS];
  int                          n_allocs;
  EcMtlGraph                  *capturing_graph;
};

static void mtl_flush(EcMtlState *m) {
  if (!m || !m->cb) return;
  if (m->enc) {
    [m->enc endEncoding];
    m->enc = nil;
  }
  [m->cb commit];
  [m->cb waitUntilCompleted];
  m->cb = nil;
  m->pending = 0;
}

static id<MTLComputeCommandEncoder> mtl_begin_enc(EcMtlState *m) {
  if (m->pending >= PMTL_MAX_BATCH) mtl_flush(m);
  if (!m->cb) {
    m->cb = [m->queue commandBuffer];
    if (!m->cb) return nil;
    m->enc = [m->cb computeCommandEncoder];
  }
  return m->enc;
}

static int mtl_resolve(const EcMtlState *m, const void *ptr, id<MTLBuffer> __strong *out_b, uint32_t *out_off_u32) {
  if (!ptr) {
    *out_b = m->dummy;
    *out_off_u32 = 0;
    return 0;
  }
  uintptr_t a = (uintptr_t)ptr;
  for (int i = m->n_allocs - 1; i >= 0; i--) {
    uintptr_t b = m->allocs[i].base;
    if (a >= b && a < b + m->allocs[i].size) {
      *out_b = m->allocs[i].buf;
      *out_off_u32 = (uint32_t)((a - b) >> 2);
      return 0;
    }
  }
  return -1;
}

static int mtl_dispatch(
    EcMtlState *m, EcMtlPipeId pid,
    const void *bptrs[6], const void *extra0, const void *extra1,
    EcMtlParams *pc,
    MTLSize tg_grid, MTLSize tg_size) {
  if (!m || tg_grid.width == 0 || tg_grid.height == 0 || tg_grid.depth == 0) return 0;
  id<MTLBuffer> bufs[6];
  uint32_t offs[6];
  for (int i = 0; i < 6; i++) {
    if (mtl_resolve(m, bptrs[i], &bufs[i], &offs[i]) != 0) return -1;
  }
  id<MTLBuffer> e0 = m->dummy, e1 = m->dummy;
  uint32_t o6 = 0, o7 = 0;
  if (extra0 && mtl_resolve(m, extra0, &e0, &o6) != 0) return -1;
  if (extra1 && mtl_resolve(m, extra1, &e1, &o7) != 0) return -1;
  pc->o0 = offs[0]; pc->o1 = offs[1]; pc->o2 = offs[2];
  pc->o3 = offs[3]; pc->o4 = offs[4]; pc->o5 = offs[5];
  pc->o6 = o6; pc->o7 = o7;

  if (m->capturing_graph) {
    EcMtlGraphNode node{};
    node.kind = MTL_NODE_DISPATCH;
    node.pid = pid;
    for (int i = 0; i < 6; i++) node.bufs[i] = bufs[i];
    node.e0 = e0;
    node.e1 = e1;
    node.pc = *pc;
    node.tg_grid = tg_grid;
    node.tg_size = tg_size;
    m->capturing_graph->nodes.push_back(node);
    return 0;
  }
  id<MTLComputeCommandEncoder> enc = mtl_begin_enc(m);
  if (!enc) return -1;
  [enc setComputePipelineState:m->pipes[pid]];
  for (int i = 0; i < 6; i++) [enc setBuffer:bufs[i] offset:0 atIndex:(NSUInteger)i];
  [enc setBytes:pc length:sizeof(*pc) atIndex:6];
  if (pid == MTL_PIPE_DEFORM_DFL) {
    [enc setBuffer:e0 offset:0 atIndex:7];
    [enc setBuffer:e1 offset:0 atIndex:8];
  }
  [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
  m->pending++;
  return 0;
}

extern "C" {

int ec_p_mtl_init_ctx(ec_p_ctx_t *ctx) {
  if (!ctx) return -1;
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return -1;
    EcMtlState *m = new EcMtlState();
    m->dev = dev;
    m->queue = [dev newCommandQueue];
    if (!m->queue) { delete m; return -1; }
    snprintf(m->gpu_name, sizeof m->gpu_name, "%s", [[dev name] UTF8String]);
    m->has_simdgroup_mat = [dev supportsFamily:MTLGPUFamilyApple7] ? 1 : 0;

    NSError *err = nil;
    auto compile_src = [&](NSString *src) -> id<MTLLibrary> {
      MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_26_0) || defined(__IPHONE_26_0)
      if (@available(macOS 26.0, iOS 26.0, *)) {
        opts.languageVersion = MTLLanguageVersion4_0;
      } else
#endif
      if (@available(macOS 14.0, iOS 17.0, *)) {
        opts.languageVersion = MTLLanguageVersion3_1;
      } else if (@available(macOS 13.0, iOS 16.0, *)) {
        opts.languageVersion = MTLLanguageVersion3_0;
      }
      return [dev newLibraryWithSource:src options:opts error:&err];
    };
    const char *envLib = getenv("EC_PERCEPTION_METALLIB_PATH");
    const char *envPath = getenv("EC_PERCEPTION_METAL_PATH");
    if (envLib && envLib[0]) {
      NSURL *u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:envLib]];
      m->lib = [dev newLibraryWithURL:u error:&err];
    }
    if (!m->lib && envPath && envPath[0]) {
      NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:envPath]
                                                encoding:NSUTF8StringEncoding error:&err];
      if (src) m->lib = compile_src(src);
    }
    if (!m->lib) {
      NSString *exeDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
      NSString *cand = [exeDir stringByAppendingPathComponent:@"ec_perception.metallib"];
      if ([[NSFileManager defaultManager] fileExistsAtPath:cand]) {
        m->lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:cand] error:&err];
      }
    }
    if (!m->lib) {
      NSString *src = [NSString stringWithContentsOfFile:@"vision/ec_perception.metal"
                                                encoding:NSUTF8StringEncoding error:&err];
      if (!src) {
        NSString *exeDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
        src = [NSString stringWithContentsOfFile:[exeDir stringByAppendingPathComponent:@"ec_perception.metal"]
                                        encoding:NSUTF8StringEncoding error:&err];
      }
      m->lib = src ? compile_src(src) : [dev newDefaultLibrary];
    }
    if (!m->lib) {
      fprintf(stderr, "[ec_p_mtl] failed to load/compile Metal library: %s\n",
              err ? [[err localizedDescription] UTF8String] : "unknown");
      delete m;
      return -1;
    }

    const char *fn_names[MTL_PIPE_COUNT] = {
      "ec_p_linear_simd_f16", "ec_p_linear_tiled_f32",
      "ec_p_conv2d", "ec_p_conv_transpose2d",
      "ec_p_layernorm", "ec_p_rmsnorm", "ec_p_groupnorm",
      "ec_p_rope_qkv", "ec_p_fa2",
      "ec_p_elemwise", "ec_p_spatial", "ec_p_deform_dfl",
      "ec_p_gemm_w4a8", "ec_p_conv3x3_tiled", "ec_p_fa2_simd", "ec_p_wave5_heads"
    };
    for (int i = 0; i < MTL_PIPE_COUNT; i++) {
      id<MTLFunction> fn = [m->lib newFunctionWithName:[NSString stringWithUTF8String:fn_names[i]]];
      if (!fn) { delete m; return -1; }
      m->pipes[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!m->pipes[i]) { delete m; return -1; }
    }
    m->dummy = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    ctx->hal_ctx = m;
    return 0;
  }
}

void ec_p_mtl_free_ctx(ec_p_ctx_t *ctx) {
  if (!ctx || !ctx->hal_ctx) return;
  @autoreleasepool {
    EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
    mtl_flush(m);
    if (m->capturing_graph) { delete m->capturing_graph; m->capturing_graph = nullptr; }
    for (int i = 0; i < m->n_allocs; i++) m->allocs[i].buf = nil;
    m->dummy = nil;
    for (int i = 0; i < MTL_PIPE_COUNT; i++) m->pipes[i] = nil;
    m->lib = nil; m->queue = nil; m->dev = nil;
    delete m;
    ctx->hal_ctx = NULL;
  }
}

void ec_p_mtl_sync(ec_p_ctx_t *ctx) {
  if (ctx && ctx->hal_ctx) mtl_flush((EcMtlState *)ctx->hal_ctx);
}

const char *ec_p_mtl_device_name(const ec_p_ctx_t *ctx) {
  if (!ctx || !ctx->hal_ctx) return "none";
  return ((const EcMtlState *)ctx->hal_ctx)->gpu_name;
}

int ec_p_mtl_malloc(ec_p_ctx_t *ctx, void **ptr, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !ptr) return -1;
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  if (m->n_allocs >= PMTL_MAX_ALLOCS) return -1;
  size_t ab = (nbytes < 64u) ? 64u : ((nbytes + 15u) & ~(size_t)15u);
  id<MTLBuffer> buf = [m->dev newBufferWithLength:ab options:MTLResourceStorageModeShared];
  if (!buf) return -1;
  void *p = [buf contents];
  m->allocs[m->n_allocs].base = (uintptr_t)p;
  m->allocs[m->n_allocs].size = ab;
  m->allocs[m->n_allocs].buf  = buf;
  m->n_allocs++;
  *ptr = p;
  return 0;
}

void ec_p_mtl_free(ec_p_ctx_t *ctx, void *ptr) {
  if (!ctx || !ctx->hal_ctx || !ptr) return;
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  mtl_flush(m);
  uintptr_t a = (uintptr_t)ptr;
  for (int i = m->n_allocs - 1; i >= 0; i--) {
    if (m->allocs[i].base == a) {
      m->allocs[i].buf = nil;
      m->allocs[i] = m->allocs[--m->n_allocs];
      return;
    }
  }
}

int ec_p_mtl_memset(ec_p_ctx_t *ctx, void *ptr, int val, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !ptr) return -1;
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  if (m->capturing_graph) {
    EcMtlGraphNode node{};
    node.kind = MTL_NODE_MEMSET;
    node.dst_ptr = ptr;
    node.fill_val = val;
    node.nbytes = nbytes;
    m->capturing_graph->nodes.push_back(node);
    return 0;
  }
  mtl_flush(m);
  memset(ptr, val, nbytes);
  return 0;
}

int ec_p_mtl_memcpy_h2d(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !dst || !src) return -1;
  mtl_flush((EcMtlState *)ctx->hal_ctx);
  memcpy(dst, src, nbytes);
  return 0;
}

int ec_p_mtl_memcpy_d2h(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !dst || !src) return -1;
  mtl_flush((EcMtlState *)ctx->hal_ctx);
  memcpy(dst, src, nbytes);
  return 0;
}

int ec_p_mtl_memcpy_d2d(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !dst || !src) return -1;
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  if (m->capturing_graph) {
    EcMtlGraphNode node{};
    node.kind = MTL_NODE_MEMCPY_D2D;
    node.dst_ptr = dst;
    node.src_ptr = src;
    node.nbytes = nbytes;
    m->capturing_graph->nodes.push_back(node);
    return 0;
  }
  mtl_flush(m);
  memmove(dst, src, nbytes);
  return 0;
}

int ec_p_mtl_graph_begin(ec_p_ctx_t *ctx) {
  if (!ctx || !ctx->hal_ctx) return -1;
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  if (m->capturing_graph) return -1;
  mtl_flush(m);
  EcMtlGraph *g = new EcMtlGraph();
  g->magic = EC_MTL_GRAPH_MAGIC;
  m->capturing_graph = g;
  return 0;
}

int ec_p_mtl_graph_end(ec_p_ctx_t *ctx, ec_p_graph_t *out_graph) {
  if (!ctx || !ctx->hal_ctx || !out_graph) return -1;
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  EcMtlGraph *g = m->capturing_graph;
  m->capturing_graph = nullptr;
  if (!g || g->nodes.empty()) {
    delete g;
    return -1;
  }
  out_graph->graph = (void *)g;
  out_graph->exec  = NULL;
  out_graph->valid = 1;
  return 0;
}

int ec_p_mtl_graph_replay(ec_p_ctx_t *ctx, const ec_p_graph_t *gr) {
  if (!ctx || !ctx->hal_ctx || !gr || !gr->valid || !gr->graph) return -1;
  const EcMtlGraph *g = (const EcMtlGraph *)gr->graph;
  if (g->magic != EC_MTL_GRAPH_MAGIC) return -1;
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  @autoreleasepool {
    for (const EcMtlGraphNode &node : g->nodes) {
      if (node.kind == MTL_NODE_DISPATCH) {
        id<MTLComputeCommandEncoder> enc = mtl_begin_enc(m);
        if (!enc) return -1;
        [enc setComputePipelineState:m->pipes[node.pid]];
        for (int i = 0; i < 6; i++) [enc setBuffer:node.bufs[i] offset:0 atIndex:(NSUInteger)i];
        [enc setBytes:&node.pc length:sizeof(node.pc) atIndex:6];
        if (node.pid == MTL_PIPE_DEFORM_DFL) {
          [enc setBuffer:node.e0 offset:0 atIndex:7];
          [enc setBuffer:node.e1 offset:0 atIndex:8];
        }
        [enc dispatchThreadgroups:node.tg_grid threadsPerThreadgroup:node.tg_size];
        m->pending++;
      } else if (node.kind == MTL_NODE_MEMSET) {
        mtl_flush(m);
        memset(node.dst_ptr, node.fill_val, node.nbytes);
      } else if (node.kind == MTL_NODE_MEMCPY_D2D) {
        mtl_flush(m);
        memmove(node.dst_ptr, node.src_ptr, node.nbytes);
      }
    }
  }
  return 0;
}

void ec_p_mtl_graph_free(ec_p_graph_t *gr) {
  if (!gr || !gr->graph) return;
  EcMtlGraph *g = (EcMtlGraph *)gr->graph;
  if (g->magic != EC_MTL_GRAPH_MAGIC) return;
  delete g;
  gr->graph = NULL;
  gr->valid = 0;
}

int ec_p_mtl_linear(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    const float *res, float *Y, int M, int N, int K, ec_p_act_t act) {
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  const void *bp[6] = { X, W->dev_ptr, W->dev_scale, (bias && bias->dev_ptr) ? bias->dev_ptr : NULL, res, Y };
  EcMtlParams pc = {};
  pc.p0 = (uint32_t)M; pc.p1 = (uint32_t)N; pc.p2 = (uint32_t)K; pc.p3 = (uint32_t)act;
  pc.p4 = (uint32_t)W->dtype; pc.p5 = (uint32_t)(W->dev_scale ? W->n_scale : 0u);
  pc.p6 = (bias && bias->dev_ptr) ? 1u : 0u; pc.p7 = pc.p6 ? (uint32_t)bias->dtype : 0u;
  pc.p8 = res ? 1u : 0u; pc.f0 = W->scalar_scale;
  int use_simd = (ctx->tier == EC_P_TIER_FAST && m->has_simdgroup_mat);
  MTLSize grid = MTLSizeMake((NSUInteger)((N + 31) / 32), (NSUInteger)((M + 31) / 32), 1);
  if (W->dtype == EC_DTYPE_Q4_K && use_simd) {
    return mtl_dispatch(m, MTL_PIPE_GEMM_W4A8, bp, NULL, NULL, &pc, grid, MTLSizeMake(128, 1, 1));
  }
  MTLSize tgs  = use_simd ? MTLSizeMake(128, 1, 1) : MTLSizeMake(16, 16, 1);
  return mtl_dispatch(m, use_simd ? MTL_PIPE_LINEAR_SIMD : MTL_PIPE_LINEAR_F32, bp, NULL, NULL, &pc, grid, tgs);
}

int ec_p_mtl_conv2d(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in, int C_out, int kH, int kW,
    int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups, ec_p_act_t act) {
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  int Ho = (H_in + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
  int Wo = (W_in + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;
  const void *bp[6] = { X, W->dev_ptr, W->dev_scale, (bias && bias->dev_ptr) ? bias->dev_ptr : NULL, NULL, Y };
  EcMtlParams pc = {};
  pc.p0 = (uint32_t)C_in; pc.p1 = (uint32_t)H_in; pc.p2 = (uint32_t)W_in;
  pc.p3 = (uint32_t)C_out; pc.p4 = (uint32_t)Ho; pc.p5 = (uint32_t)Wo;
  pc.p6 = ((uint32_t)kH & 0xffu) | (((uint32_t)kW & 0xffu) << 8) | (((uint32_t)stride_h & 0xffu) << 16) | (((uint32_t)stride_w & 0xffu) << 24);
  pc.p7 = ((uint32_t)pad_h & 0xffu) | (((uint32_t)pad_w & 0xffu) << 8) | (((uint32_t)dil_h & 0xffu) << 16) | (((uint32_t)dil_w & 0xffu) << 24);
  pc.p8 = (uint32_t)groups;
  uint32_t hb = (bias && bias->dev_ptr) ? 1u : 0u;
  pc.p9 = ((uint32_t)act & 0xfu) | (((uint32_t)W->dtype & 0xfu) << 4) | ((hb ? (uint32_t)bias->dtype : 0u) << 8) | (hb << 12);
  pc.p10 = (uint32_t)(W->dev_scale ? W->n_scale : 0u); pc.f0 = W->scalar_scale;
  if (kH == 3 && kW == 3 && stride_h == 1 && stride_w == 1 && pad_h == 1 && pad_w == 1 &&
      dil_h == 1 && dil_w == 1 && groups == 1 && C_in >= 16) {
    return mtl_dispatch(m, MTL_PIPE_CONV3X3_TILED, bp, NULL, NULL, &pc,
                        MTLSizeMake((NSUInteger)((Wo + 15) / 16), (NSUInteger)((Ho + 15) / 16), (NSUInteger)C_out),
                        MTLSizeMake(16, 16, 1));
  }
  size_t tot = (size_t)C_out * (size_t)Ho * (size_t)Wo;
  return mtl_dispatch(m, MTL_PIPE_CONV2D, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}

int ec_p_mtl_conv_transpose2d(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in, int C_out, int kH, int kW,
    int stride_h, int stride_w, int pad_h, int pad_w, ec_p_act_t act) {
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  int Ho = (H_in - 1) * stride_h - 2 * pad_h + kH, Wo = (W_in - 1) * stride_w - 2 * pad_w + kW;
  const void *bp[6] = { X, W->dev_ptr, W->dev_scale, (bias && bias->dev_ptr) ? bias->dev_ptr : NULL, NULL, Y };
  EcMtlParams pc = {};
  pc.p0 = (uint32_t)C_in; pc.p1 = (uint32_t)H_in; pc.p2 = (uint32_t)W_in;
  pc.p3 = (uint32_t)C_out; pc.p4 = (uint32_t)Ho; pc.p5 = (uint32_t)Wo;
  pc.p6 = ((uint32_t)kH & 0xffu) | (((uint32_t)kW & 0xffu) << 8) | (((uint32_t)stride_h & 0xffu) << 16) | (((uint32_t)stride_w & 0xffu) << 24);
  pc.p7 = ((uint32_t)pad_h & 0xffu) | (((uint32_t)pad_w & 0xffu) << 8);
  uint32_t hb = (bias && bias->dev_ptr) ? 1u : 0u;
  pc.p9 = ((uint32_t)act & 0xfu) | (((uint32_t)W->dtype & 0xfu) << 4) | ((hb ? (uint32_t)bias->dtype : 0u) << 8) | (hb << 12);
  pc.p10 = (uint32_t)(W->dev_scale ? W->n_scale : 0u); pc.f0 = W->scalar_scale;
  size_t tot = (size_t)C_out * (size_t)Ho * (size_t)Wo;
  return mtl_dispatch(m, MTL_PIPE_CONV_T2D, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}

int ec_p_mtl_layernorm(ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *g, const ec_p_weight_t *b, float *Y, int M, int C, float eps) {
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  const void *bp[6] = { X, (g && g->dev_ptr) ? g->dev_ptr : NULL, (b && b->dev_ptr) ? b->dev_ptr : NULL, NULL, NULL, Y };
  EcMtlParams pc = {};
  pc.p0 = (uint32_t)M; pc.p1 = (uint32_t)C;
  pc.p2 = (g && g->dev_ptr) ? 1u : 0u; pc.p3 = pc.p2 ? (uint32_t)g->dtype : 0u;
  pc.p4 = (b && b->dev_ptr) ? 1u : 0u; pc.p5 = pc.p4 ? (uint32_t)b->dtype : 0u; pc.f0 = eps;
  return mtl_dispatch(m, MTL_PIPE_LAYERNORM, bp, NULL, NULL, &pc, MTLSizeMake((NSUInteger)M, 1, 1), MTLSizeMake(256, 1, 1));
}

int ec_p_mtl_rmsnorm(ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *g, float *Y, int M, int C, float eps) {
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  const void *bp[6] = { X, (g && g->dev_ptr) ? g->dev_ptr : NULL, NULL, NULL, NULL, Y };
  EcMtlParams pc = {};
  pc.p0 = (uint32_t)M; pc.p1 = (uint32_t)C;
  pc.p2 = (g && g->dev_ptr) ? 1u : 0u; pc.p3 = pc.p2 ? (uint32_t)g->dtype : 0u; pc.f0 = eps;
  return mtl_dispatch(m, MTL_PIPE_RMSNORM, bp, NULL, NULL, &pc, MTLSizeMake((NSUInteger)M, 1, 1), MTLSizeMake(256, 1, 1));
}

int ec_p_mtl_groupnorm(ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *g, const ec_p_weight_t *b, float *Y, int C, int H, int W, int G, float eps, ec_p_act_t act) {
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  const void *bp[6] = { X, (g && g->dev_ptr) ? g->dev_ptr : NULL, (b && b->dev_ptr) ? b->dev_ptr : NULL, NULL, NULL, Y };
  EcMtlParams pc = {};
  pc.p0 = (uint32_t)C; pc.p1 = (uint32_t)H; pc.p2 = (uint32_t)W; pc.p3 = (uint32_t)G;
  pc.p4 = (g && g->dev_ptr) ? 1u : 0u; pc.p5 = pc.p4 ? (uint32_t)g->dtype : 0u;
  pc.p6 = (b && b->dev_ptr) ? 1u : 0u; pc.p7 = pc.p6 ? (uint32_t)b->dtype : 0u;
  pc.p8 = (uint32_t)act; pc.f0 = eps;
  return mtl_dispatch(m, MTL_PIPE_GROUPNORM, bp, NULL, NULL, &pc, MTLSizeMake((NSUInteger)G, 1, 1), MTLSizeMake(256, 1, 1));
}

int ec_p_mtl_add(ec_p_ctx_t *ctx, const float *A, const float *B, float *Y, size_t n) {
  const void *bp[6] = { A, B, NULL, NULL, NULL, Y }; EcMtlParams pc = {}; pc.p0 = 0u; pc.p1 = (uint32_t)n;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_ELEMWISE, bp, NULL, NULL, &pc, MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_add_scaled(ec_p_ctx_t *ctx, const float *A, float alpha, const float *B, float beta, float *Y, size_t n) {
  const void *bp[6] = { A, B, NULL, NULL, NULL, Y }; EcMtlParams pc = {}; pc.p0 = 1u; pc.p1 = (uint32_t)n; pc.f0 = alpha; pc.f1 = beta;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_ELEMWISE, bp, NULL, NULL, &pc, MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_act_inplace(ec_p_ctx_t *ctx, float *X, size_t n, ec_p_act_t act) {
  const void *bp[6] = { NULL, NULL, NULL, NULL, NULL, X }; EcMtlParams pc = {}; pc.p0 = 2u; pc.p1 = (uint32_t)n; pc.p2 = (uint32_t)act;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_ELEMWISE, bp, NULL, NULL, &pc, MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_chw_to_hwc(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W) {
  size_t hw = (size_t)H * (size_t)W, tot = (size_t)C * hw;
  const void *bp[6] = { X, NULL, NULL, NULL, NULL, Y }; EcMtlParams pc = {}; pc.p0 = 3u; pc.p1 = (uint32_t)tot; pc.p2 = (uint32_t)C; pc.p3 = (uint32_t)hw;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_ELEMWISE, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_hwc_to_chw(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W) {
  size_t hw = (size_t)H * (size_t)W, tot = (size_t)C * hw;
  const void *bp[6] = { X, NULL, NULL, NULL, NULL, Y }; EcMtlParams pc = {}; pc.p0 = 4u; pc.p1 = (uint32_t)tot; pc.p2 = (uint32_t)C; pc.p3 = (uint32_t)hw;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_ELEMWISE, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_concat_c(ec_p_ctx_t *ctx, const float *A, int Ca, const float *B, int Cb, float *Y, int H, int W) {
  size_t hw = (size_t)H * (size_t)W, na = (size_t)Ca * hw, tot = (size_t)(Ca + Cb) * hw;
  const void *bp[6] = { A, B, NULL, NULL, NULL, Y }; EcMtlParams pc = {}; pc.p0 = 5u; pc.p1 = (uint32_t)tot; pc.p2 = (uint32_t)na;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_ELEMWISE, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_bilinear_resize(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int Hi, int Wi, int Ho, int Wo, int ac) {
  size_t tot = (size_t)C * (size_t)Ho * (size_t)Wo;
  const void *bp[6] = { X, NULL, NULL, NULL, NULL, Y }; EcMtlParams pc = {};
  pc.p0 = 0u; pc.p1 = (uint32_t)C; pc.p2 = (uint32_t)Hi; pc.p3 = (uint32_t)Wi; pc.p4 = (uint32_t)Ho; pc.p5 = (uint32_t)Wo; pc.p6 = ac ? 1u : 0u;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_SPATIAL, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_maxpool2d(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W, int k, int st, int pad) {
  int Ho = (H + 2 * pad - k) / st + 1, Wo = (W + 2 * pad - k) / st + 1;
  size_t tot = (size_t)C * (size_t)Ho * (size_t)Wo;
  const void *bp[6] = { X, NULL, NULL, NULL, NULL, Y }; EcMtlParams pc = {};
  pc.p0 = 1u; pc.p1 = (uint32_t)C; pc.p2 = (uint32_t)H; pc.p3 = (uint32_t)W; pc.p4 = (uint32_t)Ho; pc.p5 = (uint32_t)Wo;
  pc.p6 = (uint32_t)k; pc.p7 = (uint32_t)st; pc.p8 = (uint32_t)pad;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_SPATIAL, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_window_partition(ec_p_ctx_t *ctx, const float *X, float *Wo, int H, int W, int Hp, int Wp, int C, int win) {
  size_t tot = (size_t)Hp * (size_t)Wp * (size_t)C;
  const void *bp[6] = { X, NULL, NULL, NULL, NULL, Wo }; EcMtlParams pc = {};
  pc.p0 = 2u; pc.p1 = (uint32_t)H; pc.p2 = (uint32_t)W; pc.p3 = (uint32_t)Hp; pc.p4 = (uint32_t)Wp; pc.p5 = (uint32_t)C; pc.p6 = (uint32_t)win;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_SPATIAL, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_window_unpartition(ec_p_ctx_t *ctx, const float *Wi, float *Y, int H, int W, int Hp, int Wp, int C, int win) {
  size_t tot = (size_t)H * (size_t)W * (size_t)C;
  const void *bp[6] = { Wi, NULL, NULL, NULL, NULL, Y }; EcMtlParams pc = {};
  pc.p0 = 3u; pc.p1 = (uint32_t)H; pc.p2 = (uint32_t)W; pc.p3 = (uint32_t)Hp; pc.p4 = (uint32_t)Wp; pc.p5 = (uint32_t)C; pc.p6 = (uint32_t)win;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_SPATIAL, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_rope_2d(ec_p_ctx_t *ctx, float *Q, float *K, int batch, int Hg, int Wg, int nH, int Dh, float theta) {
  size_t tot = (size_t)batch * (size_t)(Hg * Wg) * (size_t)nH * (size_t)(Dh / 4);
  const void *bp[6] = { NULL, NULL, NULL, Q, K, NULL }; EcMtlParams pc = {};
  pc.p0 = 0u; pc.p1 = (uint32_t)batch; pc.p2 = (uint32_t)Hg; pc.p3 = (uint32_t)Wg; pc.p4 = (uint32_t)nH; pc.p5 = (uint32_t)Dh; pc.p6 = K ? 1u : 0u; pc.f0 = theta;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_ROPE_QKV, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_split_qkv_rope_2d(ec_p_ctx_t *ctx, const float *QKV, float *Q, float *K, float *V, int batch, int Hg, int Wg, int nH, int Dh, int rope, float theta) {
  const void *bp[6] = { QKV, NULL, NULL, Q, K, V }; EcMtlParams pc = {};
  pc.p0 = rope ? 2u : 1u; pc.p1 = (uint32_t)batch; pc.p2 = (uint32_t)Hg; pc.p3 = (uint32_t)Wg; pc.p4 = (uint32_t)nH; pc.p5 = (uint32_t)Dh; pc.p6 = 1u; pc.f0 = theta;
  size_t tot = rope ? ((size_t)batch * (size_t)(Hg * Wg) * (size_t)nH * (size_t)(Dh / 4)) : ((size_t)batch * (size_t)(Hg * Wg) * (size_t)(nH * Dh));
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_ROPE_QKV, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_mha(ec_p_ctx_t *ctx, const float *Q, const float *K, const float *V, float *O, int batch, int nq, int nkv, int nH, int Dh, float scale, int causal) {
  if (Dh > 128) return -1;
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  const void *bp[6] = { Q, K, V, NULL, NULL, O }; EcMtlParams pc = {};
  pc.p0 = (uint32_t)batch; pc.p1 = (uint32_t)nq; pc.p2 = (uint32_t)nkv; pc.p3 = (uint32_t)nH; pc.p4 = (uint32_t)Dh; pc.p5 = causal ? 1u : 0u; pc.f0 = scale;
  EcMtlPipeId pid = (ctx->tier == EC_P_TIER_FAST && m->has_simdgroup_mat) ? MTL_PIPE_FA2_SIMD : MTL_PIPE_FA2;
  return mtl_dispatch(m, pid, bp, NULL, NULL, &pc, MTLSizeMake((NSUInteger)((nq + 3) / 4), (NSUInteger)(batch * nH), 1), MTLSizeMake(128, 1, 1));
}
int ec_p_mtl_ms_deform_sample(ec_p_ctx_t *ctx, const float *ref, const float *off, const float *aw, const float *const *vl, const int *hl, const int *wl, float *out, int Nq, int dim, int nH, int nL, int nP) {
  const void *bp[6] = { ref, off, aw, nL > 0 ? vl[0] : NULL, nL > 1 ? vl[1] : NULL, out };
  EcMtlParams pc = {}; pc.p0 = 0u; pc.p1 = (uint32_t)Nq; pc.p2 = (uint32_t)dim; pc.p3 = (uint32_t)nH; pc.p4 = (uint32_t)nL; pc.p5 = (uint32_t)nP;
  if (nL > 0) pc.p6 = ((uint32_t)hl[0] & 0xffffu) | (((uint32_t)wl[0] & 0xffffu) << 16);
  if (nL > 1) pc.p7 = ((uint32_t)hl[1] & 0xffffu) | (((uint32_t)wl[1] & 0xffffu) << 16);
  if (nL > 2) pc.p8 = ((uint32_t)hl[2] & 0xffffu) | (((uint32_t)wl[2] & 0xffffu) << 16);
  if (nL > 3) pc.p9 = ((uint32_t)hl[3] & 0xffffu) | (((uint32_t)wl[3] & 0xffffu) << 16);
  size_t tot = (size_t)Nq * (size_t)dim;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_DEFORM_DFL, bp, nL > 2 ? vl[2] : NULL, nL > 3 ? vl[3] : NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_dfl_decode(ec_p_ctx_t *ctx, const float *dfl, float *out, int N, int rm) {
  const void *bp[6] = { dfl, NULL, NULL, NULL, NULL, out }; EcMtlParams pc = {}; pc.p0 = 1u; pc.p1 = (uint32_t)N; pc.p2 = (uint32_t)rm;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_DEFORM_DFL, bp, NULL, NULL, &pc, MTLSizeMake(((size_t)N * 4u + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_detr_topk_select(
    ec_p_ctx_t *ctx, const float *enc_tok, const float *enc_cls, const float *enc_box,
    float *out_q, float *out_ref, int n_enc, int NC, int D, int K, float *scores_scratch) {
  EcMtlState *m = (EcMtlState *)ctx->hal_ctx;
  const void *p_max[6] = { enc_cls, NULL, NULL, NULL, NULL, scores_scratch };
  EcMtlParams pc = {}; pc.p0 = 2u; pc.p1 = (uint32_t)n_enc; pc.p2 = (uint32_t)NC;
  if (mtl_dispatch(m, MTL_PIPE_DEFORM_DFL, p_max, NULL, NULL, &pc, MTLSizeMake(((size_t)n_enc + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1)) != 0) return -1;
  const void *p_tk[6] = { enc_tok, enc_box, NULL, NULL, NULL, out_q };
  memset(&pc, 0, sizeof pc); pc.p0 = 3u; pc.p1 = (uint32_t)n_enc; pc.p2 = (uint32_t)D; pc.p3 = (uint32_t)K;
  return mtl_dispatch(m, MTL_PIPE_DEFORM_DFL, p_tk, scores_scratch, out_ref, &pc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
}

int ec_p_mtl_wave5_deim_refine(ec_p_ctx_t *ctx, const float *ref, const float *delta, const float *w4, float *out, int n, float scale) {
  const void *bp[6] = { ref, delta, w4, NULL, NULL, out };
  EcMtlParams pc = {}; pc.p0 = 0u; pc.p1 = (uint32_t)n; pc.f0 = scale;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_WAVE5_HEADS, bp, NULL, NULL, &pc, MTLSizeMake(((size_t)n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_wave5_yoloworld_cosine(ec_p_ctx_t *ctx, const float *q_vis, const float *t_txt, float *logits, int Nq, int Nt, int D, float scale, float bias) {
  const void *bp[6] = { q_vis, t_txt, NULL, NULL, NULL, logits };
  EcMtlParams pc = {}; pc.p0 = 1u; pc.p1 = (uint32_t)Nq; pc.p2 = (uint32_t)Nt; pc.p3 = (uint32_t)D; pc.f0 = scale; pc.f1 = bias;
  size_t tot = (size_t)Nq * (size_t)Nt;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_WAVE5_HEADS, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_wave5_depthpro_metric(ec_p_ctx_t *ctx, const float *inv_d, float *depth_m, int n, float f_scale, float shift) {
  const void *bp[6] = { inv_d, NULL, NULL, NULL, NULL, depth_m };
  EcMtlParams pc = {}; pc.p0 = 2u; pc.p1 = (uint32_t)n; pc.f0 = f_scale; pc.f1 = shift;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_WAVE5_HEADS, bp, NULL, NULL, &pc, MTLSizeMake(((size_t)n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
int ec_p_mtl_wave5_bytetrack_iou(ec_p_ctx_t *ctx, const float *boxes_a, const float *boxes_b, float *cost_mat, int Na, int Nb) {
  const void *bp[6] = { boxes_a, boxes_b, NULL, NULL, NULL, cost_mat };
  EcMtlParams pc = {}; pc.p0 = 3u; pc.p1 = (uint32_t)Na; pc.p2 = (uint32_t)Nb;
  size_t tot = (size_t)Na * (size_t)Nb;
  return mtl_dispatch((EcMtlState *)ctx->hal_ctx, MTL_PIPE_WAVE5_HEADS, bp, NULL, NULL, &pc, MTLSizeMake((tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}

} // extern "C"
#endif // __APPLE__ && (EC_PERCEPTION_METAL || EC_P_METAL)
