// ec_perception_metal.h — Native Apple Silicon Metal 3.1/4 Compute Backend ABI for Eureka Perception
// Compiled on macOS Darwin with -DEC_PERCEPTION_METAL=1 (or -DEC_P_METAL=1).

#pragma once

#include "ec_perception.h"

#ifdef __cplusplus
extern "C" {
#endif

int         ec_p_mtl_init_ctx(ec_p_ctx_t *ctx);
void        ec_p_mtl_free_ctx(ec_p_ctx_t *ctx);
void        ec_p_mtl_sync(ec_p_ctx_t *ctx);
const char *ec_p_mtl_device_name(const ec_p_ctx_t *ctx);

int  ec_p_mtl_malloc(ec_p_ctx_t *ctx, void **ptr, size_t nbytes);
void ec_p_mtl_free(ec_p_ctx_t *ctx, void *ptr);
int  ec_p_mtl_memset(ec_p_ctx_t *ctx, void *ptr, int val, size_t nbytes);
int  ec_p_mtl_memcpy_h2d(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes);
int  ec_p_mtl_memcpy_d2h(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes);
int  ec_p_mtl_memcpy_d2d(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes);
int  ec_p_mtl_graph_begin(ec_p_ctx_t *ctx);
int  ec_p_mtl_graph_end(ec_p_ctx_t *ctx, ec_p_graph_t *out_graph);
int  ec_p_mtl_graph_replay(ec_p_ctx_t *ctx, const ec_p_graph_t *g);
void ec_p_mtl_graph_free(ec_p_graph_t *g);

int ec_p_mtl_linear(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int M, int N, int K, ec_p_act_t act);
int ec_p_mtl_conv2d(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, int dil_h, int dil_w, int groups, ec_p_act_t act);
int ec_p_mtl_conv_transpose2d(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, ec_p_act_t act);
int ec_p_mtl_layernorm(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int M, int C, float eps);
int ec_p_mtl_rmsnorm(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *gamma, float *Y, int M, int C, float eps);
int ec_p_mtl_groupnorm(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int C, int H, int W, int num_groups, float eps, ec_p_act_t act);
int ec_p_mtl_add(ec_p_ctx_t *ctx, const float *A, const float *B, float *Y, size_t n);
int ec_p_mtl_add_scaled(ec_p_ctx_t *ctx, const float *A, float alpha, const float *B, float beta, float *Y, size_t n);
int ec_p_mtl_act_inplace(ec_p_ctx_t *ctx, float *X, size_t n, ec_p_act_t act);
int ec_p_mtl_chw_to_hwc(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W);
int ec_p_mtl_hwc_to_chw(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W);
int ec_p_mtl_bilinear_resize(
    ec_p_ctx_t *ctx, const float *X, float *Y,
    int C, int H_in, int W_in, int H_out, int W_out, int align_corners);
int ec_p_mtl_maxpool2d(
    ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W, int k, int stride, int pad);
int ec_p_mtl_concat_c(
    ec_p_ctx_t *ctx, const float *A, int Ca, const float *B, int Cb, float *Y, int H, int W);
int ec_p_mtl_window_partition(
    ec_p_ctx_t *ctx, const float *X, float *W_out, int H, int W, int Hp, int Wp, int C, int win);
int ec_p_mtl_window_unpartition(
    ec_p_ctx_t *ctx, const float *W_in, float *Y, int H, int W, int Hp, int Wp, int C, int win);
int ec_p_mtl_rope_2d(
    ec_p_ctx_t *ctx, float *Q, float *K,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim, float theta_base);
int ec_p_mtl_split_qkv_rope_2d(
    ec_p_ctx_t *ctx, const float *QKV, float *Q, float *K, float *V,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim, int apply_rope, float theta_base);
int ec_p_mtl_mha(
    ec_p_ctx_t *ctx, const float *Q, const float *K, const float *V, float *O,
    int batch, int n_q, int n_kv, int n_heads, int head_dim, float scale, int is_causal);
int ec_p_mtl_ms_deform_sample(
    ec_p_ctx_t *ctx,
    const float *ref_pts, const float *offsets, const float *attn_w,
    const float *const *val_levels, const int *H_levels, const int *W_levels,
    float *out, int N_q, int dim, int n_heads, int n_levels, int n_pts);
int ec_p_mtl_dfl_decode(ec_p_ctx_t *ctx, const float *dfl_logits, float *out_ltrb, int N, int reg_max);
int ec_p_mtl_detr_topk_select(
    ec_p_ctx_t *ctx,
    const float *enc_tok, const float *enc_cls, const float *enc_box,
    float *out_q, float *out_ref,
    int n_enc, int NC, int D, int K, float *scores_scratch);

#ifdef __cplusplus
}
#endif
