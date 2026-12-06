// ec_sam3.h — Native From-Scratch SAM 3 & SAM 2/2.1 Concept Segmentation + Video Memory Tracker
// Built 100% on shared ec_perception primitives (PE-Core ViT + SimpleFPN + Aligned Text/Exemplar
// Prompt Encoder + DETR Concept Detector + Decoupled Presence Head + Mask Decoder + Streaming
// Temporal Memory Bank). Zero Python, zero PyTorch, zero ONNX Runtime, zero cuBLAS.

#pragma once

#include "ec_perception.h"

#ifdef __cplusplus
extern "C" {
#endif

#define EC_SAM3_MAX_POINTS   16
#define EC_SAM3_MAX_BOXES     8
#define EC_SAM3_MAX_MEM       8
#define EC_SAM3_MAX_TRACKS   16

typedef struct {
  ec_p_arch_t arch;            // EC_P_ARCH_SAM3 or EC_P_ARCH_SAM2
  int         img_size;        // square input resolution (e.g. 64 mini, 1008 full SAM3)
  int         patch_size;      // e.g. 8 mini, 14/16 full
  int         embed_dim;       // ViT backbone hidden dim
  int         num_heads;       // ViT attention heads
  int         mlp_dim;         // ViT MLP hidden dim
  int         num_blocks;      // ViT transformer blocks
  int         window_size;     // local 2D RoPE attention window (0 = global)
  int         global_interval; // every K-th block uses global 2D RoPE attention
  int         fpn_dim;         // shared FPN / prompt / decoder / mask d_model
  int         vocab_size;      // text vocabulary size
  int         text_max_len;    // max text prompt tokens
  int         num_queries;     // DETR concept object queries
  int         dec_layers;      // DETR decoder layers
  int         dec_ffn_dim;     // DETR decoder FFN dim
  int         dec_heads;       // DETR decoder attention heads
  int         mask_dim;        // high-res mask feature channels
  int         mem_dim;         // streaming video memory channels
  int         max_mem_frames;  // temporal memory bank capacity (<= EC_SAM3_MAX_MEM)
} ec_sam3_cfg_t;

typedef struct {
  float x, y;   // normalized [0, 1]
  int   label;  // 1 = foreground, 0 = background
} ec_sam3_point_t;

typedef struct {
  float x1, y1, x2, y2; // normalized [0, 1]
  int   is_exemplar;    // 1 = SAM 3 visual exemplar box
} ec_sam3_box_t;

typedef struct {
  const char     *text_prompt;               // e.g. "red bicycle" (NULL = prompt-only)
  ec_sam3_point_t points[EC_SAM3_MAX_POINTS];
  int             n_points;
  ec_sam3_box_t   boxes[EC_SAM3_MAX_BOXES];
  int             n_boxes;
  const float    *mask_prompt;               // optional [mask_prompt_h, mask_prompt_w]
  int             mask_prompt_h;
  int             mask_prompt_w;
  float           score_thresh;              // default 0.30
  float           presence_thresh;           // default 0.35 (SAM 3 hallucination gate!)
  float           mask_thresh;               // default 0.0 (logit threshold)
} ec_sam3_prompt_t;

typedef struct {
  ec_p_det_t *dets;           // [n_dets] boxes, presence-gated scores, pred_iou, stability, track_id
  uint8_t   **masks;          // [n_dets] binary masks [out_H * out_W]
  float     **mask_logits;    // [n_dets] raw low-res logits [mask_H * mask_W] for parity/tracking
  int         n_dets;
  int         out_H, out_W;
  int         mask_H, mask_W;
  float       presence_logit; // SAM 3 global concept presence logit
  float       presence_prob;  // sigmoid(presence_logit)
  double      elapsed_ms;
} ec_sam3_result_t;

typedef struct ec_sam3_model ec_sam3_model_t;

// Streaming Video Memory Tracker (SAM 2 / SAM 3)
typedef struct {
  int        track_id;
  int        active;
  int        last_frame_idx;
  int        occluded_streak;
  int        n_mem;
  int        mem_write_cursor;           // ring cursor over slots 1..max_mem-1 (slot 0 = anchor)
  ec_p_buf_t mem_feats[EC_SAM3_MAX_MEM]; // spatial memory [mem_dim * H_f * W_f] on ctx->dev
  ec_p_buf_t obj_ptrs[EC_SAM3_MAX_MEM];  // object pointer [fpn_dim] on ctx->dev
  int        mem_frames[EC_SAM3_MAX_MEM];
  float      last_box[4];                // last confident xyxy box (pixel coords)
  float      anchor_box[4];              // initial prompted ROI box (pixel coords)
  int        has_spatial_anchor;         // 1 if track was initialized with explicit box/point ROI
  float      last_score;
} ec_sam3_track_slot_t;

typedef struct {
  ec_sam3_model_t     *model;
  ec_sam3_track_slot_t slots[EC_SAM3_MAX_TRACKS];
  int                  next_track_id;
  int                  frame_index;
  float                occlusion_thresh; // default 0.35 (gates memory writes during occlusion)
} ec_sam3_tracker_t;

// Load SAM 3 / SAM 2.1 model from .safetensors (auto-detects schema & hyperparameters).
int  ec_sam3_load(ec_p_ctx_t *ctx, const char *safetensors_path, ec_sam3_model_t **out_model,
                  char *err, size_t err_cap);
void ec_sam3_free(ec_sam3_model_t *m);
const ec_sam3_cfg_t *ec_sam3_get_cfg(const ec_sam3_model_t *m);

// Deterministic pure-C concept tokenizer (zero external files needed)
int  ec_sam3_tokenize_text(const char *text, int vocab_size, int32_t *out_ids, int max_tokens);

// Single-image SAM 3 concept + geometric + exemplar segmentation
// image_chw: host float [3, H, W] (auto-resized to model img_size if needed)
int  ec_sam3_segment_image(
    ec_sam3_model_t *m,
    const float *image_chw, int img_H, int img_W,
    const ec_sam3_prompt_t *prompt,
    ec_sam3_result_t *out_res);
void ec_sam3_result_free(ec_sam3_result_t *res);

// Streaming Video Tracker API (SAM 2 / SAM 3 temporal memory bank)
int  ec_sam3_tracker_init(ec_sam3_tracker_t *tr, ec_sam3_model_t *m, float occlusion_thresh);
void ec_sam3_tracker_free(ec_sam3_tracker_t *tr);
// Frame 0 (or adding a new object): segments via prompt, initializes conditioning memory slot 0
int  ec_sam3_tracker_add_prompt(
    ec_sam3_tracker_t *tr,
    const float *frame_chw, int img_H, int img_W,
    const ec_sam3_prompt_t *prompt,
    int *out_track_id, ec_sam3_result_t *out_res);
// Frame t > 0: runs memory cross-attention over temporal memory bank -> updates all active tracks
int  ec_sam3_tracker_step(
    ec_sam3_tracker_t *tr,
    const float *frame_chw, int img_H, int img_W,
    ec_sam3_result_t *out_res);
// Deactivate & free a single tracked object ID without disturbing other active tracks
int  ec_sam3_tracker_remove_track(ec_sam3_tracker_t *tr, int track_id);

// ---------------------------------------------------------------------------
// ByteTrack + SAM 3 Hybrid Multi-Object Tracker (EC_P_ARCH_BYTETRACK_SAM3)
// 2-Stage High+Low-Score Constant-Velocity Kalman + IoU Association +
// SAM 3 Mask Refinement & Mask-Cosine Re-ID (120+ FPS realtime tracking!)
// ---------------------------------------------------------------------------

#define EC_BYTETRACK_MAX_TRACKS 64

typedef enum {
  EC_BT_TRACKED = 1,
  EC_BT_LOST    = 2,
  EC_BT_REMOVED = 3,
} ec_bt_state_t;

typedef struct {
  int           track_id;
  int           class_id;
  ec_bt_state_t state;
  int           hits;
  int           age;
  int           time_since_update;
  float         score;
  float         x[8];        // Constant-velocity Kalman state [cx, cy, a, h, vx, vy, va, vh]
  float         P[8];        // Diagonal state covariance
  float         last_box[4]; // Smoothed xyxy box
  float         mask_sig[16];// Compact 16-bin SAM 3 spatial mask Re-ID descriptor (L2-normalized)
  int           has_mask_sig;
} ec_bytetrack_track_t;

typedef struct {
  ec_bytetrack_track_t tracks[EC_BYTETRACK_MAX_TRACKS];
  int                  next_track_id;
  int                  frame_id;
  float                high_thresh;      // Stage-1 high-confidence det threshold (default 0.45)
  float                low_thresh;       // Stage-2 low-confidence rescue threshold (default 0.10)
  float                match_iou_thresh; // Stage-1 IoU match gate (default 0.20)
  float                low_iou_thresh;   // Stage-2 low-score rescue IoU gate (default 0.15)
  int                  max_time_lost;    // Frames before LOST track is removed (default 30)
} ec_bytetrack_t;

int  ec_bytetrack_init(ec_bytetrack_t *bt, float high_thresh, float low_thresh,
                       float match_iou_thresh, int max_time_lost);
void ec_bytetrack_free(ec_bytetrack_t *bt);
// Pure 2-stage ByteTrack Kalman + IoU association step -> returns active tracked count
int  ec_bytetrack_step(
    ec_bytetrack_t *bt,
    const ec_p_det_t *dets, int n_dets,
    ec_p_det_t *out_tracks, int max_out);
// Hybrid ByteTrack + SAM 3 Mask Re-ID step (runs SAM 3 mask refinement on new tracks or every refine_interval frames)
int  ec_bytetrack_sam3_step(
    ec_bytetrack_t *bt,
    ec_sam3_model_t *sam3,
    const float *frame_chw, int img_H, int img_W,
    const ec_p_det_t *dets, int n_dets,
    int refine_interval,
    ec_sam3_result_t *out_res);

// Synthetic schema-accurate .safetensors fixture generator (F32/F16/BF16/FP8_E4M3/I8/Q4_K)
// Supports both EC_P_ARCH_SAM3 (facebook/sam3 keys + calibrated presence head) & EC_P_ARCH_SAM2!
int  ec_sam3_write_fixture(const char *path, ec_p_arch_t arch, ec_dtype_t weight_dtype);

#ifdef __cplusplus
}
#endif
