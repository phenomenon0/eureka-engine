// No-CUDA stand-ins for what host/llb_host.c uses from the emitted runtime (tools/step2a_neutral_check.sh). Syntax only: values are arbitrary.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
typedef uint32_t u32; typedef uint64_t u64; typedef int32_t i32;
typedef u64 llb_dptr; typedef struct llb_kernel_* llb_kernel;
typedef u64 CUdeviceptr;
typedef llb_kernel CUfunction;
typedef struct CUmod_st* CUmodule;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef struct CUgraph_st* CUgraph;
typedef struct CUgraphExec_st* CUgraphExec;
typedef struct { int unused; } CUgraphExecUpdateResultInfo;
typedef int CUresult;
enum {
  CUDA_SUCCESS = 0,
  CU_MEMHOSTALLOC_DEVICEMAP = 1,
  CU_MEMHOSTALLOC_PORTABLE = 2,
  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8,
  CU_STREAM_NON_BLOCKING = 1,
  CU_EVENT_DISABLE_TIMING = 2,
  CU_STREAM_CAPTURE_MODE_RELAXED = 2
};
typedef struct {
  CUfunction func;
  u32 gridDimX, gridDimY, gridDimZ;
  u32 blockDimX, blockDimY, blockDimZ;
  u32 sharedMemBytes;
  void** kernelParams;
  void** extra;
} CUDA_KERNEL_NODE_PARAMS;
CUresult cuMemAlloc(CUdeviceptr*, size_t);
CUresult cuMemFree(CUdeviceptr);
CUresult cuMemHostAlloc(void**, size_t, unsigned int);
CUresult cuMemFreeHost(void*);
CUresult cuMemHostGetDevicePointer(CUdeviceptr*, void*, unsigned int);
CUresult cuMemGetInfo(size_t*, size_t*);
CUresult cuModuleGetFunction(CUfunction*, CUmodule, const char*);
CUresult cuModuleGetGlobal(CUdeviceptr*, size_t*, CUmodule, const char*);
CUresult cuFuncSetAttribute(CUfunction, int, int);
CUresult cuLaunchKernel(CUfunction, u32, u32, u32, u32, u32, u32, u32, CUstream, void**, void**);
CUresult cuMemcpyHtoD(CUdeviceptr, const void*, size_t);
CUresult cuMemcpyHtoDAsync(CUdeviceptr, const void*, size_t, CUstream);
CUresult cuMemcpyDtoH(void*, CUdeviceptr, size_t);
CUresult cuMemcpyDtoHAsync(void*, CUdeviceptr, size_t, CUstream);
CUresult cuMemcpyDtoDAsync(CUdeviceptr, CUdeviceptr, size_t, CUstream);
CUresult cuMemsetD32Async(CUdeviceptr, u32, size_t, CUstream);
CUresult cuCtxSynchronize(void);
CUresult cuStreamCreate(CUstream*, unsigned int);
CUresult cuStreamSynchronize(CUstream);
CUresult cuStreamWaitEvent(CUstream, CUevent, unsigned int);
CUresult cuStreamBeginCapture(CUstream, int);
CUresult cuStreamEndCapture(CUstream, CUgraph*);
CUresult cuEventCreate(CUevent*, unsigned int);
CUresult cuEventRecord(CUevent, CUstream);
CUresult cuEventSynchronize(CUevent);
CUresult cuGraphInstantiate(CUgraphExec*, CUgraph, u64);
CUresult cuGraphExecUpdate(CUgraphExec, CUgraph, CUgraphExecUpdateResultInfo*);
CUresult cuGraphExecDestroy(CUgraphExec);
CUresult cuGraphLaunch(CUgraphExec, CUstream);
CUresult cuGraphDestroy(CUgraph);
bool llb_launch_stub(llb_kernel, u32, u32, u32, void**);
#define LLB_LAUNCH(k, gx, gy, bx, ...) llb_launch_stub((k), (gx), (gy), (bx), (void*[]){ __VA_ARGS__ })
#define LLB_LAUNCH_SM(k, gx, gy, bx, sm, ...) llb_launch_stub((k), (gx), (gy), (bx) + 0 * (sm), (void*[]){ __VA_ARGS__ })
llb_dptr llb_alloc_zero(size_t);
bool llb_zero(llb_dptr, size_t);
bool llb_read(void*, llb_dptr, size_t);
bool llb_copy(llb_dptr, llb_dptr, size_t);
bool llb_write(llb_dptr, const void*, size_t);
bool llb_sync(void);
void llb_graph_bail(void);
void llb_graph_begin(void);
void llb_graph_end(void);
#define LLB_GMAX 2048
#define LLB_GBYTES (LLB_GMAX * 128)
typedef struct { CUfunction f; u32 gx, gy, bx, sm, na, off, len; } LlbGNode;
static int llb_grec, llb_gforce;
static u32 llb_gn, llb_gb;
static LlbGNode llb_gq[LLB_GMAX];
static unsigned char llb_gqb[LLB_GBYTES];
u32 llb_psz(CUfunction, u32, const unsigned short**);
void llb_gparams(CUDA_KERNEL_NODE_PARAMS*, const LlbGNode*, unsigned char*, void**);
#define llb_dev(p) ((llb_dptr)(uintptr_t)(p))
#define LINE 512
#define WARP_MAX (LINE - 1)
#define LLB_MAXL 256u
#define H_BUMP 0u
typedef u64* Corpus;
static Corpus CORPUS;
static inline void* a32_at(Corpus c, u32 o) { return (void*)(c + o); }
typedef struct { u32 d, f, nh, nkv, hd, lkh, lvh, sd; } LlbShape;
typedef struct { u64 w, x, y, k, v, wn, r, qk; u32 kind, n, d, rb, c, fm, gm;
  u32 bq, bg, bb, ba, bsa, bdt, bcv, bsn, bso, ban, brg, bro; } WarpOp;
typedef struct Mail { u32 front, err, done, m, bad; u64 pw[LLB_MAXL]; u64 tbk, wlk, skk;
  u32 pt[LLB_MAXL][31]; LlbShape sh; u32 cfg[4]; WarpOp op[WARP_MAX]; } Mail;
_Noreturn void err_fail(const char*);
static CUmodule gpu_lib;
static llb_kernel gpu_pso;
static llb_kernel gpu_warp;
static llb_kernel gpu_warpq;
static llb_kernel gpu_warph;
static llb_kernel gpu_warpk;
static llb_kernel gpu_warp6;
static llb_kernel gpu_warp5;
static llb_kernel gpu_warpke;
static llb_kernel gpu_warp6e;
static llb_kernel gpu_warpkba;
static llb_kernel gpu_gany;
static llb_kernel gpu_ganyk;
static llb_kernel gpu_q8x;
static llb_kernel gpu_q4dpgu;
static llb_kernel gpu_q4dpre;
static llb_kernel gpu_embedk;
static llb_kernel gpu_embed6;
static llb_kernel gpu_embt;
static llb_kernel gpu_warp3;
static llb_kernel gpu_warp2;
static llb_kernel gpu_warpq2;
static llb_kernel gpu_warp4;
static llb_kernel gpu_attn;
static llb_kernel gpu_rms;
static llb_kernel gpu_mailk;
static llb_kernel gpu_dlv;
static llb_kernel gpu_add;
static llb_kernel gpu_rope;
static llb_kernel gpu_silu;
static llb_kernel gpu_qknorm;
static llb_kernel gpu_l2n;
static llb_kernel gpu_conv;
static llb_kernel gpu_grn;
static llb_kernel gpu_gdl;
static llb_kernel gpu_rnorm;
static llb_kernel gpu_vadd;
static llb_kernel gpu_vmul;
static llb_kernel gpu_og;
static llb_kernel gpu_qkr;
static llb_kernel gpu_slot;
static llb_kernel gpu_amax;
static llb_kernel gpu_amaxp;
static llb_kernel gpu_embed;
static llb_kernel gpu_attn4;
static llb_kernel gpu_sk8, gpu_sk8_combine;
static llb_kernel gpu_moetk, gpu_moegu, gpu_moedn;
static llb_kernel gpu_sgu[9], gpu_sre[9], gpu_sq8[9], gpu_sq6[9], gpu_sq4s, gpu_sgdl;
static llb_kernel gpu_tqkr, gpu_tattn4, gpu_togq, gpu_trnaddq, gpu_tsiluq, gpu_trnormq;
static llb_kernel gpu_tmidconv, gpu_tl2qk, gpu_tgdl, gpu_tgrn, gpu_tq8x2, gpu_tamaxp, gpu_tamax;
static llb_kernel gpu_mid;
static llb_kernel gpu_rnadd, gpu_l2qk, gpu_midconv, gpu_warpqr, gpu_warpqt, gpu_warpqc, gpu_warpqc11;
static llb_kernel gpu_siluq, gpu_rnaddq, gpu_rnormq;
static llb_kernel gpu_q8x2, gpu_q4dp2gu, gpu_q4dp2re, gpu_q8dp2, gpu_q8dp2c, gpu_q6dp2;
static llb_kernel gpu_pfq8x, gpu_pfq4m, gpu_pfq4mr, gpu_pfq4mg, gpu_pfq5m, gpu_pfq5mr;
static llb_kernel gpu_pfq8m, gpu_pfq8mr, gpu_pfq8mc, gpu_pfq6w, gpu_pfq6wr;
static llb_kernel gpu_pfrms, gpu_pfmc, gpu_pfring, gpu_pfl2qk, gpu_pfgdl, gpu_pfgrn, gpu_pfqkr, gpu_pfslot, gpu_pfog, gpu_pfattn, gpu_pfmark;
static llb_dptr gpu_act;
static llb_dptr gpu_blk;
static llb_dptr gpu_q8b;
static llb_dptr gpu_q8c;
static llb_dptr gpu_logit;
static llb_dptr gpu_headh;
static llb_dptr gpu_atts;
static llb_dptr gpu_att;
static volatile struct Mail* gpu_mail;
static llb_dptr gpu_maild;
#define AMAX_G 128u
#define AMAX_T 256u
