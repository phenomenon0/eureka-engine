// host/llb_vision_impl.h — Multimodal vision row splice and M-RoPE (llb_img_*, llb_vis_request*).
// Inlined into host/llb_host.c by tools/payload-host.patch.
#ifndef LLB_VISION_IMPL_H
#define LLB_VISION_IMPL_H

// (G4 F1, FUS-V46 V4/V5) image rows in place of <|image_pad|> embeddings, from fus-a-wip
// fc7af11e. LLB_VIS_EMBD=<rows.f32>:<nx>:<ny> (nx * ny rows of d floats) and the prompt carries
// them as one run of nx * ny <|image_pad|> ids (LLB_IMG_PAD); each such slot takes its row in
// place of the embedding launch. (FOLD-CONTINUE MIMG) K images: LLB_VIS_EMBD is a ';'-separated
// list <a.f32>:<nx>:<ny>;<b.f32>:<nx>:<ny>;... (1 .. LLB_IMG_KMAX entries; a path may hold ':' but
// not ';'), and the prompt then holds K runs of <|image_pad|>, run k exactly image k's nx * ny ids,
// in list order. One entry = the old single-image path exactly. The CLI names the rope with LLB_VIS_ROPE:
//   seq    (G4 F1) connector rows keep the ordinary text rope, as the connector was trained
//          (inputs_embeds at text positions);
//   imrope (default; FUS-V46 V4) the Qwen3.5 tower's rows (vision/build/cudavis-cli IMAGE MMPROJ --out
//          rows.f32; tools/vision/f1.sh runs both): image k's first pad sets the rope's image map
//          llb_mr = {s0, n, nx, sh, p0} (tools/payload-imrope.patch), mtmd's MROPE: s0 = image k's first
//          KV slot S_k, p0 = its mtmd position base S_k - P_k, sh = P_k+1, where P_k = sum over the
//          earlier images j of (n_j - max(nx_j, ny_j)) (mtmd's n_pos = max(nx, ny)). KV slot = Bend
//          pos, unchanged; only the angle moves. The exact tier runs one slot a step and the KV holds
//          the earlier slots' rotated K, so switching the map at each image's first pad is exact. The
//          map stays zero otherwise: the old rope. One image: p0 = s0, sh = n - max(nx, ny), as before.
// Unset: no device call, the text path as before. SYS1 (served): the image is per request,
// set by dual.c's "image" field through llb_vis_request (the env is not read there), always
// seq; or (MIMG) by dual.c's "images" list through llb_vis_request_list, always imrope (tower
// rows). LLB_VIS_DUMPX=<file> (CLI): the step input rows of slots 0 .. LLB_VIS_DUMPN - 1
// (default the last image's end + 16), F32, written at exit (the V5 gate).
#define LLB_IMG_PAD 248056u
#define LLB_IMG_KMAX 16u
static int llb_img_state;  // 0 unread, 1 no image, 2 rows on the device
static u32 llb_img_n, llb_img_nx, llb_img_ny, llb_img_seen, llb_img_s0, llb_img_d;
static u32 llb_img_k, llb_img_cur, llb_img_P;  // images, the current one, its P_k
static u32 llb_img_kn[LLB_IMG_KMAX], llb_img_knx[LLB_IMG_KMAX], llb_img_kny[LLB_IMG_KMAX];
static size_t llb_img_koff[LLB_IMG_KMAX];  // image k's first row
static size_t llb_img_cap;
static llb_dptr llb_img_rows;
static bool llb_img_req;   // SYS1: llb_img_spec is this request's image ("" = none)
static bool llb_img_req_mr;  // SYS1 "images": imrope
static char llb_img_spec[16384];
static bool llb_img_mr;    // LLB_VIS_ROPE=imrope: the first pad sets llb_mr
static bool llb_mr_dirty;  // llb_mr was set (SYS1 zeroes it before the next request)
static u32 llb_mr_h[5];
static float* llb_img_dump;
static u32 llb_img_dn, llb_img_dmax;
static void llb_img_atexit(void) {
  const char* f = getenv("LLB_VIS_DUMPX");
  FILE* o = f ? fopen(f, "wb") : NULL;
  if (o && fwrite(llb_img_dump, 4, (size_t)llb_img_dn * llb_img_d, o) == (size_t)llb_img_dn * llb_img_d) {
    fprintf(stderr, "vision: step rows 0 .. %u (d %u) -> %s\n", llb_img_dn, llb_img_d, f);
  }
  if (o) fclose(o);
}
// CLI: every listed image must have met its run by exit
static void llb_img_count_atexit(void) {
  if (llb_img_state == 2 && !llb_img_req && llb_img_k > 1
    && llb_img_cur + (llb_img_seen == llb_img_n ? 1u : 0u) != llb_img_k) {
    fprintf(stderr, "vision: %u images in LLB_VIS_EMBD but the prompt held %u <|image_pad|> run(s)\n",
      llb_img_k, llb_img_cur + (llb_img_seen == llb_img_n ? 1u : 0u));
    fflush(stdout);
    _exit(1);
  }
}
static void llb_mr_set(const u32* h) {
  CUdeviceptr mp = 0;
  size_t mz = 0;
  if (cuModuleGetGlobal(&mp, &mz, gpu_lib, "llb_mr") != CUDA_SUCCESS || mz != 20
    || !llb_write(mp, h, 20)) err_fail("vision: cannot set the rope's image map");
}
static void llb_img_reset_map(void) {  // SYS1: a request after an imrope one starts from the zero map
  if (!llb_mr_dirty) return;
  static const u32 z[5] = {0};
  if (!llb_sync()) err_fail("vision: device sync failed");
  llb_mr_set(z);
  llb_mr_dirty = false;
}
#if defined(__GNUC__) || defined(__clang__)
static void __attribute__((constructor)) llb_pf_vision_ready(void) {
  if (!llb_exact_mode()) setenv("LLB_PF_VISION_OK", "1", 0);
}
#endif
void llb_vis_request(const char* path, unsigned n) {
  if (!llb_exact_mode()) setenv("LLB_PF_VISION_OK", "1", 0);
  llb_img_reset_map();
  llb_img_req = true, llb_img_req_mr = false, llb_img_state = 0, llb_img_seen = 0, llb_img_spec[0] = 0;
  if (path && snprintf(llb_img_spec, sizeof llb_img_spec, "%s:%u:1", path, n) >= (int)sizeof llb_img_spec)
    err_fail("vision: the rows path is too long");
}
// MIMG: dual.c's "images" (tower rows, imrope), spec = the LLB_VIS_EMBD list form
void llb_vis_request_list(const char* spec) {
  if (!llb_exact_mode()) setenv("LLB_PF_VISION_OK", "1", 0);
  llb_img_reset_map();
  llb_img_req = true, llb_img_req_mr = true, llb_img_state = 0, llb_img_seen = 0, llb_img_spec[0] = 0;
  if (spec && snprintf(llb_img_spec, sizeof llb_img_spec, "%s", spec) >= (int)sizeof llb_img_spec)
    err_fail("vision: the rows list is too long");
}
static void llb_img_load(u32 d) {
  const char* e = llb_img_req ? llb_img_spec : getenv("LLB_VIS_EMBD");
  llb_img_state = 1;
  if (!e || !*e) return;
  const char* rp = getenv("LLB_VIS_ROPE");
  llb_img_mr = false;
  if (!llb_img_req) {
    if (!rp || !strcmp(rp, "imrope")) llb_img_mr = true;
    else if (strcmp(rp, "seq"))
      err_fail("vision: LLB_VIS_ROPE must be imrope (default) or seq");
  } else llb_img_mr = llb_img_req_mr;
  u32 k = 0;
  size_t total = 0;
  float* r = NULL;
  for (const char* item = e; ; k++) {
    const char* end = strchr(item, ';');
    if (!end) end = item + strlen(item);
    if (k >= LLB_IMG_KMAX) err_fail("vision: LLB_VIS_EMBD lists more than 16 images");
    char path[4096];
    unsigned ax = 0, ay = 0;
    const char* c2 = NULL;
    for (const char* p = item; p < end; p++) if (*p == ':') c2 = p;
    const char* c1 = NULL;
    for (const char* p = item; c2 && p < c2; p++) if (*p == ':') c1 = p;
    char tail[64];
    if (c1 && (size_t)(end - c1) < sizeof tail) memcpy(tail, c1, (size_t)(end - c1)), tail[end - c1] = 0;
    else c1 = NULL;
    if (!c1 || (size_t)(c1 - item) >= sizeof path || sscanf(tail, ":%u:%u", &ax, &ay) != 2 || !ax || !ay)
      err_fail("vision: LLB_VIS_EMBD wants <rows.f32>:<nx>:<ny>[;<rows.f32>:<nx>:<ny>...]");
    if (getenv("LLB_SPEC") || getenv("LLB_MTP"))
      err_fail("vision: LLB_SPEC / LLB_MTP not supported with an image");
    memcpy(path, item, (size_t)(c1 - item));
    path[c1 - item] = 0;
    size_t want = (size_t)ax * ay * d;
    r = realloc(r, (total + want) * 4);
    FILE* f = fopen(path, "rb");
    size_t got = f && r ? fread(r + total, 4, want, f) : 0;
    int extra = f ? fgetc(f) != EOF : 0;
    if (f) fclose(f);
    if (got != want || extra) err_fail("vision: LLB_VIS_EMBD is not nx * ny rows of d floats");
    llb_img_kn[k] = ax * ay, llb_img_knx[k] = ax, llb_img_kny[k] = ay, llb_img_koff[k] = total / d;
    total += want;
    fprintf(stderr, "vision: rows from %s: %u tokens (%u x %u), d %u\n", path, ax * ay, ax, ay, d);
    if (!*end) break;
    item = end + 1;
  }
  if (total > llb_img_cap) {  // grows only (SYS1 reuses it across requests)
    llb_img_rows = llb_alloc_zero(total * 4);
    llb_img_cap = total;
  }
  if (!llb_img_rows || !llb_write(llb_img_rows, r, total * 4)) err_fail("vision: cannot upload the image rows");
  free(r);
  llb_img_k = k + 1, llb_img_cur = 0, llb_img_P = 0;
  llb_img_n = llb_img_kn[0], llb_img_nx = llb_img_knx[0], llb_img_ny = llb_img_kny[0], llb_img_d = d, llb_img_state = 2;
  static bool cnt_reg;
  if (!llb_img_req && llb_img_k > 1 && !cnt_reg) cnt_reg = true, atexit(llb_img_count_atexit);
  if (!llb_img_req && !llb_img_dump && getenv("LLB_VIS_DUMPX")) {
    const char* m = getenv("LLB_VIS_DUMPN");
    llb_img_dmax = m ? (u32)atoi(m) : 0;
    llb_img_dump = calloc((size_t)(llb_img_dmax ? llb_img_dmax : 16384) * d, 4);
    if (!llb_img_dump) err_fail("vision: dump alloc");
    atexit(llb_img_atexit);
  }
}
static bool llb_img_is_start(u32 tok) {
  if (tok != LLB_IMG_PAD || llb_img_seen != 0) return false;
  if (llb_img_state == 2) return true;
  if (llb_img_state == 0) {
    const char* e = llb_img_req ? llb_img_spec : getenv("LLB_VIS_EMBD");
    return e != NULL && e[0] != 0;
  }
  return false;
}
// a folded step's embedding: an <|image_pad|> slot takes the next image row (true: the
// caller skips the embedding launch)
static bool llb_img_step(u32 tok, u32 pos, llb_dptr x, u32 d) {
  if (llb_img_state == 0) llb_img_load(d);
  if (llb_img_state != 2) return false;
  if (tok != LLB_IMG_PAD) {
    if (llb_img_seen != 0 && llb_img_seen != llb_img_n)
      err_fail("vision: the <|image_pad|> ids must be one run of exactly the image's rows");
    if (llb_img_seen == llb_img_n && llb_img_cur + 1 < llb_img_k) {  // MIMG: image k done, k + 1 next
      llb_img_P += llb_img_n - (llb_img_nx > llb_img_ny ? llb_img_nx : llb_img_ny);
      llb_img_cur += 1, llb_img_seen = 0;
      llb_img_n = llb_img_kn[llb_img_cur], llb_img_nx = llb_img_knx[llb_img_cur], llb_img_ny = llb_img_kny[llb_img_cur];
    }
    return false;
  }
  if (llb_img_seen == 0 && llb_img_mr) {
    llb_img_s0 = pos;
    llb_mr_h[0] = pos, llb_mr_h[1] = llb_img_n, llb_mr_h[2] = llb_img_nx;
    llb_mr_h[3] = llb_img_P + llb_img_n - (llb_img_nx > llb_img_ny ? llb_img_nx : llb_img_ny);
    llb_mr_h[4] = pos - llb_img_P;
    // image k > 0: the queued steps of the text before it read the previous map
    if (llb_img_cur > 0 && !llb_sync()) err_fail("vision: device sync failed");
    llb_mr_set(llb_mr_h);
    llb_mr_dirty = true;
    if (llb_img_k > 1) fprintf(stderr, "vision: image %u of %u: ", llb_img_cur + 1, llb_img_k);
    fprintf(stderr, "vision: image rows at slots %u .. %u, grid %u x %u, rope map {s0 %u, n %u, nx %u, sh %u, p0 %u}\n",
      pos, pos + llb_img_n - 1, llb_img_nx, llb_img_ny, llb_mr_h[0], llb_mr_h[1], llb_mr_h[2], llb_mr_h[3], llb_mr_h[4]);
  } else if (llb_img_seen == 0) {
    llb_img_s0 = pos;
    if (llb_img_k > 1) fprintf(stderr, "vision: image %u of %u: ", llb_img_cur + 1, llb_img_k);
    fprintf(stderr, "vision: image rows at slots %u .. %u, sequential text rope\n", pos, pos + llb_img_n - 1);
  }
  if (pos != llb_img_s0 + llb_img_seen || llb_img_seen >= llb_img_n || d != llb_img_d) {
    if (llb_img_seen >= llb_img_n && llb_img_cur + 1 >= llb_img_k && llb_img_k > 1)
      err_fail("vision: the prompt holds more <|image_pad|> runs than LLB_VIS_EMBD lists images");
    err_fail("vision: the <|image_pad|> ids must be one run of exactly the image's rows");
  }
  if (!llb_copy(x, llb_img_rows + (llb_dptr)(llb_img_koff[llb_img_cur] + llb_img_seen) * d * 4, (size_t)d * 4))
    err_fail("vision: cannot copy an image row");
  llb_img_seen += 1;
  return true;
}
// LLB_VIS_DUMPX: the step input row x of slot pos, read after the caller's embed
static void llb_img_seen_row(u32 pos, llb_dptr x, u32 d) {
  if (!llb_img_dump) return;
  u32 cap = llb_img_dmax ? llb_img_dmax : llb_img_s0 + llb_img_n + 16;
  if (pos >= cap || pos >= 16384) return;
  if (!llb_read(llb_img_dump + (size_t)pos * d, x, (size_t)d * 4)) err_fail("vision: dump read");
  if (pos + 1 > llb_img_dn) llb_img_dn = pos + 1;
}

#endif
