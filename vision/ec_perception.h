// ec_perception.h — Unified Native C11 + CUDA + Portable HAL Perception Runtime
// Zero Python, zero PyTorch, zero ONNX Runtime, zero cuBLAS/cuDNN.
// Shared primitives powering SAM 3, SAM 2/2.1, RT-DETR, RF-DETR, D-FINE,
// Grounding-DINO, OWL-v2, YOLOv11/12, and Depth Anything V2/V3 with zero duplication.

#pragma once

#include "ec_safetensors.h"
#include "ec_types.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// 1. Execution Device, Context & Architecture Auto-Detection
// ---------------------------------------------------------------------------

typedef enum {
  EC_P_DEV_CPU    = 0,
  EC_P_DEV_CUDA   = 1,
  EC_P_DEV_VULKAN = 2,
  EC_P_DEV_METAL  = 3,
} ec_p_dev_t;

typedef enum {
  EC_P_TIER_EXACT = 0, // FP32 exact reference accumulation (<= 1e-5 CPU/GPU parity)
  EC_P_TIER_FAST  = 1, // TensorCore HMMA FP16/BF16 + INT8 IMMA/DP4A turbo tier
} ec_p_tier_t;

typedef enum {
  EC_P_ACT_NONE    = 0,
  EC_P_ACT_GELU    = 1,
  EC_P_ACT_SILU    = 2,
  EC_P_ACT_RELU    = 3,
  EC_P_ACT_SIGMOID = 4,
} ec_p_act_t;

typedef enum {
  EC_P_ARCH_UNKNOWN           = 0,
  EC_P_ARCH_SAM3              = 1, // facebook/sam3, avencera/sam3-safetensors
  EC_P_ARCH_SAM2              = 2, // facebook/sam2.1-*
  EC_P_ARCH_RTDETR            = 3, // PekingU/rtdetr, RT-DETR v1/v2
  EC_P_ARCH_RFDETR            = 4, // Roboflow RF-DETR (ViT + deformable DETR)
  EC_P_ARCH_DFINE             = 5, // D-FINE (Fine-grained Distribution Refinement)
  EC_P_ARCH_GROUNDING_DINO    = 6, // IDEA-Research/grounding-dino
  EC_P_ARCH_OWLV2             = 7, // google/owlv2-*
  EC_P_ARCH_YOLOV11           = 8, // Ultralytics YOLOv11 (C3k2 + C2PSA + DFL)
  EC_P_ARCH_YOLOV12           = 9, // YOLOv12 (Area Attention + R-ELAN + DFL)
  EC_P_ARCH_DEPTH_ANYTHING_V2 = 10, // Depth Anything V2 (ViT + DPT)
  EC_P_ARCH_DEPTH_ANYTHING_V3 = 11, // Depth Anything V3 (ViT + DPT + confidence)
  EC_P_ARCH_YOLOV11_POSE      = 12, // Ultralytics YOLOv11-Pose (17-keypoint human pose)
  EC_P_ARCH_YOLOV11_OBB       = 13, // Ultralytics YOLOv11-OBB (oriented rotated boxes)
  EC_P_ARCH_DEIM              = 14, // DEIM (Dense-Matching Real-Time DETR + MAL/STA + FDR)
  EC_P_ARCH_YOLO_WORLD        = 15, // YOLO-World (Real-time open-vocab RepVL-PAN + text)
  EC_P_ARCH_DEPTH_PRO         = 16, // Apple Depth Pro (Zero-shot metric depth + focal/FOV head)
  EC_P_ARCH_BYTETRACK_SAM3    = 17, // ByteTrack 2-stage Kalman+IoU + SAM 3 Mask Re-ID Hybrid
} ec_p_arch_t;

#define EC_P_POOL_MAX 64

typedef struct {
  float *ptr;
  size_t cap;
} ec_p_pool_slot_t;

typedef struct ec_p_ctx_s {
  ec_p_dev_t       dev;
  ec_p_tier_t      tier;
  void            *cuda_stream; // opaque cudaStream_t (NULL for CPU/Vulkan/Metal)
  void            *hal_ctx;     // opaque Vulkan or Metal backend state
  int              cuda_ready;  // nonzero when GPU backend (CUDA/Vulkan/Metal) is active
  int              sm_major;    // CUDA SM major version (e.g. 7=Turing, 8=Ampere/Ada, 9=Hopper, 12=Blackwell)
  float           *arena_ptr;   // pre-allocated zero-malloc device scratch arena (Graph safe!)
  size_t           arena_cap;   // arena capacity in floats
  size_t           arena_top;   // bump-allocator watermark in floats
  int              graph_capturing;
  ec_p_pool_slot_t pool[EC_P_POOL_MAX];
  int              pool_n;
  double           last_kernel_ms;
} ec_p_ctx_t;

// Initialize / destroy runtime context. Returns 0 on ok, <0 if requested device unavailable.
int         ec_p_ctx_init(ec_p_ctx_t *ctx, ec_p_dev_t dev);
void        ec_p_ctx_free(ec_p_ctx_t *ctx);
void        ec_p_ctx_set_tier(ec_p_ctx_t *ctx, ec_p_tier_t tier);
int         ec_p_arena_reserve(ec_p_ctx_t *ctx, size_t min_floats);
int         ec_p_cuda_available(void);
int         ec_p_vulkan_available(void);
int         ec_p_metal_available(void);
const char *ec_p_dev_name(ec_p_dev_t dev);
const char *ec_p_ctx_device_name(const ec_p_ctx_t *ctx);
void        ec_p_ctx_sync(ec_p_ctx_t *ctx);
const char *ec_p_arch_name(ec_p_arch_t arch);

// CUDA Graph capture / replay handle (zero-overhead single-launch replay on CUDA; no-op on CPU)
typedef struct {
  void *graph; // opaque cudaGraph_t
  void *exec;  // opaque cudaGraphExec_t
  int   valid;
} ec_p_graph_t;

int  ec_p_graph_begin(ec_p_ctx_t *ctx);
int  ec_p_graph_end(ec_p_ctx_t *ctx, ec_p_graph_t *out_graph);
int  ec_p_graph_replay(ec_p_ctx_t *ctx, const ec_p_graph_t *g);
void ec_p_graph_free(ec_p_graph_t *g);

// Probe a .safetensors archive and auto-detect the perception architecture family.
ec_p_arch_t ec_p_probe_safetensors(const ec_safetensors_t *st);

// ---------------------------------------------------------------------------
// 2. Unified Device Buffer & Multi-Dtype Quantized Weight Views
// ---------------------------------------------------------------------------

typedef struct {
  float             *data;   // host ptr on CPU, device ptr on CUDA
  size_t             count;  // element count (floats)
  ec_p_dev_t         dev;
  size_t             cap;    // allocated capacity in floats (for zero-malloc pool reuse)
  struct ec_p_ctx_s *owner;  // owning context for CUDA pool return
} ec_p_buf_t;

// Weight view directly referencing mmap'd safetensors (zero host copy) + optional GPU mirror.
// Supports F32, F16, BF16, FP8_E4M3, and I8 (per-tensor or per-out-channel scale).
typedef struct {
  const void        *host_ptr;
  void              *dev_ptr;
  const float       *host_scale; // optional per-out-channel scale [N_out]
  float             *dev_scale;
  float              scalar_scale;
  ec_dtype_t         dtype;
  int32_t            rank;
  int64_t            shape[5];
  size_t             nbytes;
  size_t             n_scale;
  ec_p_dev_t         dev;
  struct ec_p_ctx_s *owner;      // owning context for Vulkan/Metal buffer deallocation
} ec_p_weight_t;

int  ec_p_buf_alloc(ec_p_ctx_t *ctx, ec_p_buf_t *b, size_t count);
void ec_p_buf_free(ec_p_buf_t *b);
int  ec_p_buf_zero(ec_p_ctx_t *ctx, ec_p_buf_t *b);
int  ec_p_buf_upload(ec_p_ctx_t *ctx, ec_p_buf_t *dst, const float *src_host, size_t count);
int  ec_p_buf_upload_async(ec_p_ctx_t *ctx, ec_p_buf_t *dst, const float *src_host, size_t count);
int  ec_p_buf_download(ec_p_ctx_t *ctx, float *dst_host, const ec_p_buf_t *src, size_t count);
int  ec_p_buf_copy(ec_p_ctx_t *ctx, ec_p_buf_t *dst, const ec_p_buf_t *src, size_t count);

// W4A8 packed INT4 weight helpers (EC_DTYPE_Q4_K: 32-elem interleaved nibbles [w[j]|w[j+16]<<4] biased +8)
static inline size_t ec_p_w4a8_row_bytes(int K) {
  return (K > 0) ? ((((size_t)K + 31u) / 32u) * 16u) : 0u;
}
int  ec_p_w4a8_pack_f32(const float *src, int N, int K, uint8_t *out_q4, float *out_scales);

// Bind a tensor from ec_safetensors_t (and optional "<name>.scale" for I8/FP8) and upload if CUDA.
int  ec_p_weight_bind(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *name,
                      ec_p_weight_t *out, int optional);
int  ec_p_weight_from_host(ec_p_ctx_t *ctx, const void *host_data, ec_dtype_t dtype,
                           int32_t rank, const int64_t shape[5],
                           const float *host_scale, size_t n_scale, float scalar_scale,
                           ec_p_weight_t *out);
void ec_p_weight_free(ec_p_weight_t *w);

// Exact scalar dtype conversions (shared bit-exact between CPU & fixture generators)
uint16_t ec_p_f32_to_f16(float x);
float    ec_p_f16_to_f32(uint16_t h);
uint16_t ec_p_f32_to_bf16(float x);
float    ec_p_bf16_to_f32(uint16_t b);
uint8_t  ec_p_f32_to_fp8_e4m3(float x);
float    ec_p_fp8_e4m3_to_f32(uint8_t v);

// ---------------------------------------------------------------------------
// 3. Shared Core Vision Primitives (CPU Reference + Zero-Spill CUDA Dispatch)
// ---------------------------------------------------------------------------

// Linear / GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + optional bias[N] + optional act + optional res
// Supports W in F32, F16, BF16, FP8_E4M3, or I8.
int ec_p_linear(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int M, int N, int K, ec_p_act_t act);

// 2D Convolution (standard, strided patch-embed, dilated, and depthwise when groups == C_in).
// Input X: [C_in, H_in, W_in], W: [C_out, C_in/groups, kH, kW], Y: [C_out, H_out, W_out].
int ec_p_conv2d(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, int dil_h, int dil_w, int groups,
    ec_p_act_t act);

// Fused 2D Convolution + Activation + Residual: Y = act(conv2d(X, W) + bias) + optional res
int ec_p_conv2d_res(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, int dil_h, int dil_w, int groups,
    ec_p_act_t act);

// On-device Top-K DETR Query Selection (enables whole-model zero-sync CUDA/Vulkan Graphs!)
int ec_p_detr_topk_select(
    ec_p_ctx_t *ctx,
    const float *enc_tok, const float *enc_cls, const float *enc_box,
    float *out_q, float *out_ref,
    int n_enc, int NC, int D, int K);

// 2D Transposed Convolution (upsampling in SimpleFPN, Mask Decoder, DPT).
// W: [C_in, C_out, kH, kW] (PyTorch/safetensors standard ConvTranspose2d layout).
int ec_p_conv_transpose2d(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, ec_p_act_t act);

// Normalization layers
int ec_p_layernorm(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int M, int C, float eps);

int ec_p_rmsnorm(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *gamma,
    float *Y, int M, int C, float eps);

int ec_p_groupnorm(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int C, int H, int W, int num_groups, float eps, ec_p_act_t act);

// Elementwise, layout & pooling helpers (all operate on ctx->dev buffers)
int ec_p_add(ec_p_ctx_t *ctx, const float *A, const float *B, float *Y, size_t n);
int ec_p_add_scaled(ec_p_ctx_t *ctx, const float *A, float alpha, const float *B, float beta, float *Y, size_t n);
int ec_p_act_inplace(ec_p_ctx_t *ctx, float *X, size_t n, ec_p_act_t act);
int ec_p_chw_to_hwc(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W);
int ec_p_hwc_to_chw(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W);
int ec_p_bilinear_resize(
    ec_p_ctx_t *ctx, const float *X, float *Y,
    int C, int H_in, int W_in, int H_out, int W_out, int align_corners);
int ec_p_maxpool2d(
    ec_p_ctx_t *ctx, const float *X, float *Y,
    int C, int H, int W, int k, int stride, int pad);
int ec_p_concat_c(
    ec_p_ctx_t *ctx, const float *A, int Ca, const float *B, int Cb,
    float *Y, int H, int W);

// 2D Window Partition / Unpartition for Windowed ViT Attention (H, W padded to multiples of win)
int ec_p_window_partition(
    ec_p_ctx_t *ctx, const float *X, float *W_out,
    int H, int W, int C, int win, int *out_Hp, int *out_Wp);
int ec_p_window_unpartition(
    ec_p_ctx_t *ctx, const float *W_in, float *Y,
    int H, int W, int Hp, int Wp, int C, int win);

// 2D Axial Rotary Position Embedding (applied in-place to Q and K of shape [B, H_g*W_g, H_n*D])
int ec_p_rope_2d(
    ec_p_ctx_t *ctx, float *Q, float *K,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim, float theta_base);

// Fused QKV split [B*N, 3*D] -> Q, K, V [B*N, D] + optional 2D Axial RoPE on Q & K in 1 pass
int ec_p_split_qkv_rope_2d(
    ec_p_ctx_t *ctx, const float *QKV, float *Q, float *K, float *V,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim,
    int apply_rope, float theta_base);

// FlashAttention-2 Tiled Multi-Head Attention (supports batched windowed, global, and cross-attention)
// Q: [batch, n_q, n_heads * head_dim], K/V: [batch, n_kv, n_heads * head_dim] -> O: [batch, n_q, n_heads * head_dim]
int ec_p_mha(
    ec_p_ctx_t *ctx,
    const float *Q, const float *K, const float *V, float *O,
    int batch, int n_q, int n_kv, int n_heads, int head_dim,
    float scale, int is_causal);

// FlashAttention-2 with Fused 2D Decomposed Relative Positional Bias (SAM, SlimSAM, MViTv2).
// Adds rel_h(qh - kh) + rel_w(qw - kw) directly inside online softmax with zero O(N^2) score matrix!
// rel_pos_h: [2*H_grid - 1, head_dim], rel_pos_w: [2*W_grid - 1, head_dim] (if both NULL, delegates to ec_p_mha).
int ec_p_mha_rel_pos_2d(
    ec_p_ctx_t *ctx,
    const float *Q, const float *K, const float *V,
    const ec_p_weight_t *rel_pos_h, const ec_p_weight_t *rel_pos_w,
    float *O,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim,
    float scale);

// ---------------------------------------------------------------------------
// 4. Shared Composite Blocks: ViT Block, Feature Necks & DETR Decoder
// ---------------------------------------------------------------------------

typedef struct {
  ec_p_weight_t ln1_w, ln1_b;
  ec_p_weight_t qkv_w, qkv_b;   // [3*D, D]
  ec_p_weight_t proj_w, proj_b; // [D, D]
  ec_p_weight_t ln2_w, ln2_b;
  ec_p_weight_t fc1_w, fc1_b;   // [mlp_dim, D]
  ec_p_weight_t fc2_w, fc2_b;   // [D, mlp_dim]
  ec_p_weight_t rel_pos_h, rel_pos_w; // optional 2D decomposed rel pos [2*Hg-1, dH], [2*Wg-1, dH]
  int           dim;
  int           mlp_dim;
  int           n_heads;
  int           window_size;    // 0 = global attention; >0 = windowed attention
  int           use_rope_2d;
  int           use_rel_pos_2d;
  float         rope_theta;
} ec_p_vit_block_t;

// Runs one ViT block on X [H*W, D] -> Y [H*W, D] (supports X == Y).
int ec_p_vit_block_forward(
    ec_p_ctx_t *ctx, const ec_p_vit_block_t *blk,
    const float *X, float *Y, int H, int W);
void ec_p_vit_block_free(ec_p_vit_block_t *blk);

// Multi-scale feature map descriptor [C, H, W] on ctx->dev
typedef struct {
  float *data;
  int    C;
  int    H;
  int    W;
} ec_p_feat_t;

// SimpleFPN: single-scale ViT feature [C_in, H, W] -> 3 scales:
//   s0: [C_out, 2*H, 2*W] (ConvTranspose2d 2x)
//   s1: [C_out, H, W]     (1x1 conv)
//   s2: [C_out, H/2, W/2] (stride-2 conv)
typedef struct {
  ec_p_weight_t up_w, up_b;
  ec_p_weight_t up_gn_w, up_gn_b;
  ec_p_weight_t mid_w, mid_b;
  ec_p_weight_t mid_gn_w, mid_gn_b;
  ec_p_weight_t dn_w, dn_b;
  ec_p_weight_t dn_gn_w, dn_gn_b;
  int           C_in;
  int           C_out;
  int           gn_groups;
} ec_p_simple_fpn_t;

int  ec_p_simple_fpn_forward(
    ec_p_ctx_t *ctx, const ec_p_simple_fpn_t *fpn,
    const ec_p_feat_t *in_feat,
    ec_p_feat_t *out_s0, ec_p_feat_t *out_s1, ec_p_feat_t *out_s2);
void ec_p_simple_fpn_free(ec_p_simple_fpn_t *fpn);

// BiFPN Weighted Fusion Layer across 3 scales (P3, P4, P5) with depthwise separable conv
typedef struct {
  float         td_w[2][2];   // top-down fast normalized fusion weights
  float         bu_w[2][3];   // bottom-up fast normalized fusion weights
  ec_p_weight_t dw_w[4], dw_b[4]; // 3x3 depthwise convs (td4, td3, bu4, bu5)
  ec_p_weight_t pw_w[4], pw_b[4]; // 1x1 pointwise convs
  ec_p_weight_t gn_w[4], gn_b[4];
  int           C;
  int           gn_groups;
} ec_p_bifpn_layer_t;

int  ec_p_bifpn_forward(
    ec_p_ctx_t *ctx, const ec_p_bifpn_layer_t *bifpn,
    const ec_p_feat_t in_p[3], ec_p_feat_t out_p[3]);
void ec_p_bifpn_free(ec_p_bifpn_layer_t *bifpn);

// CSP-PAN + C2PSA block weights (shared by YOLOv11/12 neck & RT-DETR hybrid CCFF)
typedef struct {
  ec_p_weight_t cv1_w, cv1_b; // 1x1 split [2*C_h, C_in]
  ec_p_weight_t b1_w, b1_b;   // 3x3 bottleneck [C_h, C_h]
  ec_p_weight_t b2_w, b2_b;   // 3x3 bottleneck [C_h, C_h]
  ec_p_weight_t cv2_w, cv2_b; // 1x1 fuse [C_out, 3*C_h]
  int           C_in, C_out, C_h;
} ec_p_c3k2_t;

int  ec_p_c3k2_forward(
    ec_p_ctx_t *ctx, const ec_p_c3k2_t *blk,
    const float *X, float *Y, int H, int W);
void ec_p_c3k2_free(ec_p_c3k2_t *blk);

// Multi-Scale Deformable Cross-Attention (shared by RT-DETR, RF-DETR, D-FINE, Grounding-DINO, SAM 3)
// queries: [N_q, D], ref_pts: [N_q, 2] in [0,1]x[0,1], levels[0..n_levels-1]: [D, Hl, Wl]
typedef struct {
  ec_p_weight_t offset_w, offset_b; // [n_heads * n_levels * n_pts * 2, D]
  ec_p_weight_t attn_w, attn_b;     // [n_heads * n_levels * n_pts, D]
  ec_p_weight_t val_w, val_b;       // [D, D]
  ec_p_weight_t out_w, out_b;       // [D, D]
  int           dim;
  int           n_heads;
  int           n_levels;
  int           n_pts;
} ec_p_ms_deform_attn_t;

int  ec_p_ms_deform_attn_forward(
    ec_p_ctx_t *ctx, const ec_p_ms_deform_attn_t *da,
    const float *queries, const float *ref_pts,
    const ec_p_feat_t *levels, int N_q, float *out);
void ec_p_ms_deform_attn_free(ec_p_ms_deform_attn_t *da);

// Shared Deformable + Cross-Modal DETR Decoder Layer
// Executes: Query Self-Attn -> Optional Text/Prompt Cross-Attn -> Image Deformable (or Dense) Cross-Attn -> FFN
typedef struct {
  // 1. Self-attention
  ec_p_weight_t sa_q_w, sa_q_b, sa_k_w, sa_k_b, sa_v_w, sa_v_b, sa_o_w, sa_o_b;
  ec_p_weight_t ln1_w, ln1_b;
  // 2. Optional cross-modal text/prompt attention (SAM 3, Grounding-DINO)
  int           has_text_cross;
  ec_p_weight_t tx_q_w, tx_q_b, tx_k_w, tx_k_b, tx_v_w, tx_v_b, tx_o_w, tx_o_b;
  ec_p_weight_t ln_tx_w, ln_tx_b;
  // 3. Spatial vision cross-attention (either Deformable or Dense MHA)
  int           use_deformable;
  ec_p_ms_deform_attn_t deform;
  ec_p_weight_t ca_q_w, ca_q_b, ca_k_w, ca_k_b, ca_v_w, ca_v_b, ca_o_w, ca_o_b;
  ec_p_weight_t ln2_w, ln2_b;
  // 4. FFN
  ec_p_weight_t fc1_w, fc1_b, fc2_w, fc2_b;
  ec_p_weight_t ln3_w, ln3_b;
  int           dim;
  int           ffn_dim;
  int           n_heads;
} ec_p_detr_decoder_layer_t;

int  ec_p_detr_decoder_layer_forward(
    ec_p_ctx_t *ctx, const ec_p_detr_decoder_layer_t *layer,
    float *queries, int N_q,
    const float *ref_pts,             // [N_q, 2] if use_deformable
    const ec_p_feat_t *feat_levels,   // [n_levels] if use_deformable
    const float *img_tokens, int N_img, // [N_img, D] if !use_deformable
    const float *text_tokens, int N_txt);
void ec_p_detr_decoder_layer_free(ec_p_detr_decoder_layer_t *layer);

// ---------------------------------------------------------------------------
// 5. Box Geometry, DFL, IoU/GIoU, GPU+CPU NMS & Mask/RLE/Polygon/PNG Exporters
// ---------------------------------------------------------------------------

typedef struct {
  float x1, y1, x2, y2; // xyxy pixel or normalized coordinates
  float score;
  int32_t class_id;
  int32_t track_id;     // >= 0 for video tracker object IDs, else -1
  float pred_iou;       // predicted mask/box IoU quality
  float stability;      // mask stability score
  float angle_rad;      // oriented box rotation angle in radians (OBB models, 0 otherwise)
  int32_t has_obb;      // 1 if oriented bounding box (center=(x1+x2)/2, (y1+y2)/2, w=x2-x1, h=y2-y1, angle_rad)
  int32_t aux_idx;      // optional index into auxiliary per-detection data (e.g. pose keypoints before NMS)
} ec_p_det_t;

void  ec_p_cxcywh_to_xyxy(const float cxcywh[4], float xyxy[4], float img_w, float img_h);
float ec_p_box_iou(const float a[4], const float b[4]);
float ec_p_box_giou(const float a[4], const float b[4]);
// Exact 2D Oriented Bounding Box IoU via Sutherland-Hodgman convex polygon clipping
// a_xywha / b_xywha = { cx, cy, w, h, angle_rad }
float ec_p_obb_iou(const float a_xywha[5], const float b_xywha[5]);

// DFL integral decode: logits [N, 4 * reg_max] -> distances [N, 4] (left, top, right, bottom)
int ec_p_dfl_decode(
    ec_p_ctx_t *ctx, const float *dfl_logits, float *out_ltrb, int N, int reg_max);

// Non-Maximum Suppression (dispatches to CUDA bitmask NMS on GPU or exact greedy NMS on CPU)
// Returns count of kept detections written to out_dets (sorted by descending score).
int ec_p_nms(
    ec_p_ctx_t *ctx,
    const ec_p_det_t *in_dets, int n_in,
    float score_thresh, float iou_thresh, int class_agnostic, int max_keep,
    ec_p_det_t *out_dets);

// Oriented Bounding Box NMS using exact rotated polygon IoU (ec_p_obb_iou)
int ec_p_nms_obb(
    const ec_p_det_t *in_dets, int n_in,
    float score_thresh, float iou_thresh, int class_agnostic, int max_keep,
    ec_p_det_t *out_dets);

// Mask upsample + binarize + stability score
int ec_p_mask_upsample_binarize(
    ec_p_ctx_t *ctx,
    const float *mask_logits_dev, int Hm, int Wm,
    int out_H, int out_W, float thresh,
    uint8_t *out_bin_host, float *out_stability);

// COCO RLE representation (column-major run lengths starting with background=0 count)
typedef struct {
  int32_t  height;
  int32_t  width;
  uint32_t *counts;
  size_t   n_counts;
} ec_p_rle_t;

int  ec_p_mask_to_rle(const uint8_t *bin_mask, int H, int W, ec_p_rle_t *out_rle);
int  ec_p_rle_to_mask(const ec_p_rle_t *rle, uint8_t *out_mask);
void ec_p_rle_free(ec_p_rle_t *rle);

// Simplified Polygon Contour
typedef struct {
  float *xy; // interleaved [x0, y0, x1, y1, ...]
  size_t n_pts;
} ec_p_polygon_t;

int  ec_p_mask_to_polygon(const uint8_t *bin_mask, int H, int W, float simplify_eps, ec_p_polygon_t *out_poly);
void ec_p_polygon_free(ec_p_polygon_t *poly);

// PNG exporters (reuse creative/ec_media.c ec_export_png — zero duplication!)
int  ec_p_export_mask_png(const char *path, const uint8_t *bin_mask, int H, int W,
                          const uint8_t *opt_rgb_bg);
int  ec_p_export_depth_png(const char *path, const float *depth_hw, int H, int W);

// Image loader via stb_image.h -> normalized planar CHW float [3, dst_H, dst_W]
int  ec_p_load_image_chw(const char *path, int dst_H, int dst_W,
                         const float mean[3], const float std[3],
                         float **out_chw, int *orig_W, int *orig_H);

// Portable high-resolution monotonic timer (milliseconds)
double ec_p_now_ms(void);

// Shared scalar & safetensors fixture builder helpers (used by ec_sam3 & ec_detect — zero duplication)
static inline float ec_p_sigmoidf(float x) {
  if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
  float e = expf(x); return e / (1.0f + e);
}
void ec_p_weight_read_row_f32(const ec_p_weight_t *w, int row, int D, float *dst);

typedef struct {
  char      **names;
  ec_dtype_t *dtypes;
  int32_t    *ranks;
  int64_t   (*shapes)[5];
  void      **datas;
  uint64_t   *nbytes;
  uint32_t    n, cap;
} ec_p_stb_t;

void ec_p_stb_fill_rand(float *buf, size_t n, uint32_t seed, float scale);
int  ec_p_stb_add_tensor(ec_p_stb_t *b, const char *name, ec_dtype_t dt,
                         int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                         const float *vals_f32);
int  ec_p_stb_add_rand(ec_p_stb_t *b, const char *name, ec_dtype_t dt,
                       int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                       uint32_t seed, float scale);
int  ec_p_stb_add_const(ec_p_stb_t *b, const char *name, ec_dtype_t dt,
                        int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3, float val);
int  ec_p_stb_write(ec_p_stb_t *b, const char *path);
void ec_p_stb_free(ec_p_stb_t *b);

// ---------------------------------------------------------------------------
// 6. Internal CUDA Backend Hooks (defined in ec_perception_cuda.cu when enabled)
// ---------------------------------------------------------------------------
#ifdef EC_PERCEPTION_CUDA
int  ec_p_cuda_init_ctx(ec_p_ctx_t *ctx);
void ec_p_cuda_free_ctx(ec_p_ctx_t *ctx);
void ec_p_cuda_sync(ec_p_ctx_t *ctx);
int  ec_p_cuda_malloc(void **ptr, size_t nbytes);
void ec_p_cuda_free(void *ptr);
int  ec_p_cuda_memset(void *ptr, int val, size_t nbytes, void *stream);
int  ec_p_cuda_memcpy_h2d(void *dst, const void *src, size_t nbytes, void *stream);
int  ec_p_cuda_memcpy_h2d_async(void *dst, const void *src, size_t nbytes, void *stream);
int  ec_p_cuda_memcpy_d2h(void *dst, const void *src, size_t nbytes, void *stream);
int  ec_p_cuda_memcpy_d2d(void *dst, const void *src, size_t nbytes, void *stream);

int ec_p_cuda_linear(
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int M, int N, int K, ec_p_act_t act, ec_p_tier_t tier, int sm_major,
    void *scratch_dev, size_t scratch_bytes, void *stream);
int ec_p_cuda_split_qkv_rope_2d(
    const float *QKV, float *Q, float *K, float *V,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim,
    int apply_rope, float theta_base, void *stream);
int  ec_p_cuda_graph_begin(ec_p_ctx_t *ctx);
int  ec_p_cuda_graph_end(ec_p_ctx_t *ctx, ec_p_graph_t *out_graph);
int  ec_p_cuda_graph_replay(ec_p_ctx_t *ctx, const ec_p_graph_t *g);
void ec_p_cuda_graph_free(ec_p_graph_t *g);
int ec_p_cuda_conv2d(
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, int dil_h, int dil_w, int groups,
    ec_p_act_t act, ec_p_tier_t tier, int sm_major,
    void *scratch_dev, size_t scratch_bytes, void *stream);
int ec_p_cuda_conv_transpose2d(
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, ec_p_act_t act, ec_p_tier_t tier, int sm_major, void *stream);
int ec_p_cuda_layernorm(
    const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int M, int C, float eps, void *stream);
int ec_p_cuda_rmsnorm(
    const float *X, const ec_p_weight_t *gamma,
    float *Y, int M, int C, float eps, void *stream);
int ec_p_cuda_groupnorm(
    const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int C, int H, int W, int num_groups, float eps, ec_p_act_t act, void *stream);
int ec_p_cuda_add(const float *A, const float *B, float *Y, size_t n, void *stream);
int ec_p_cuda_add_scaled(const float *A, float alpha, const float *B, float beta, float *Y, size_t n, void *stream);
int ec_p_cuda_act_inplace(float *X, size_t n, ec_p_act_t act, void *stream);
int ec_p_cuda_chw_to_hwc(const float *X, float *Y, int C, int H, int W, void *stream);
int ec_p_cuda_hwc_to_chw(const float *X, float *Y, int C, int H, int W, void *stream);
int ec_p_cuda_bilinear_resize(
    const float *X, float *Y, int C, int H_in, int W_in, int H_out, int W_out,
    int align_corners, void *stream);
int ec_p_cuda_maxpool2d(
    const float *X, float *Y, int C, int H, int W, int k, int stride, int pad, void *stream);
int ec_p_cuda_concat_c(
    const float *A, int Ca, const float *B, int Cb, float *Y, int H, int W, void *stream);
int ec_p_cuda_window_partition(
    const float *X, float *W_out, int H, int W, int Hp, int Wp, int C, int win, void *stream);
int ec_p_cuda_window_unpartition(
    const float *W_in, float *Y, int H, int W, int Hp, int Wp, int C, int win, void *stream);
int ec_p_cuda_rope_2d(
    float *Q, float *K, int batch, int H_grid, int W_grid, int n_heads, int head_dim,
    float theta_base, void *stream);
int ec_p_cuda_mha(
    const float *Q, const float *K, const float *V, float *O,
    int batch, int n_q, int n_kv, int n_heads, int head_dim,
    float scale, int is_causal, ec_p_tier_t tier, int sm_major, void *stream);
int ec_p_cuda_mha_rel_pos_2d(
    const float *Q, const float *K, const float *V,
    const ec_p_weight_t *rel_pos_h, const ec_p_weight_t *rel_pos_w,
    float *O,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim,
    float scale, ec_p_tier_t tier, int sm_major,
    void *scratch_dev, size_t scratch_bytes, void *stream);
int ec_p_cuda_detr_topk_select(
    const float *enc_tok, const float *enc_cls, const float *enc_box,
    float *out_q, float *out_ref,
    int n_enc, int NC, int D, int K,
    void *scratch_dev, size_t scratch_bytes, void *stream);
int ec_p_cuda_vit_block_quant(
    const ec_p_vit_block_t *blk,
    const float *X, float *Y, int H, int W,
    int sm_major,
    float *b_qkv, float *b_q, float *b_k, float *b_v, float *b_o, float *b_res, float *b_mlp,
    void *scratch_dev, size_t scratch_bytes, void *stream);
int ec_p_cuda_ms_deform_sample(
    const float *ref_pts, const float *offsets, const float *attn_w,
    const float *const *val_levels, const int *H_levels, const int *W_levels,
    float *out, int N_q, int dim, int n_heads, int n_levels, int n_pts, void *stream);
int ec_p_cuda_dfl_decode(
    const float *dfl_logits, float *out_ltrb, int N, int reg_max, void *stream);
int ec_p_cuda_nms_mask(
    const float *boxes_xyxy, int n_boxes, float iou_thresh, uint64_t *out_mask_host, void *stream);
#endif

#ifdef __cplusplus
}
#endif
