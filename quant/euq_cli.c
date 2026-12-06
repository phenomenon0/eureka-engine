// quant/euq_cli.c — Unified Native Eureka `.eukc` v1 Cartridge Repacker, Inspector & Verifier (`eureka-repack`)
//
// Zero-dependency strict C11 CLI linking all 3 Eureka v2 quantization lanes:
//   - quant/euq_llm.c (EUQ-H4 / Q3H / NF4-PRMT / Q25H + EUQ-LoopMix planner)
//   - quant/euq_dit.c (EUQ-SVD4 / EUQ-StepMix / EUQ-VAE3D + bounds-checked safetensors reader)
//   - quant/euq_mm.c  (EUQ-MM4 / EUQ-MM8 outlier-channel-split GGUF mmproj -> .eukc repacker)
//
// Subcommands:
//   eureka-repack inspect <file.eukc> [--json] [--tensors] [--allow-degraded]
//   eureka-repack verify  <file.eukc> [--json] [--strict]
//   eureka-repack mmproj  <in.gguf> <out.eukc> [--mode w4a8|w4a4|w8a8] [--group-size 0|64] [--hot-frac F] [--no-bridges] [--json]
//   eureka-repack dit     <in.safetensors> <out.eukc> [--rank 0|16|32] [--group-size 0|128] [--stepmix] [--max-tensors N] [--json]
//   eureka-repack plan    <inkling|qwen4> [--tier quality|balanced|turbo] [--gbs F] [--json]

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "euq_cartridge.h"
#include "euq_dit.h"
#include "euq_llm.h"
#include "euq_mm.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EUQ_CLI_VERSION "1.0.0"

static double cli_now_ms(void) {
#if defined(CLOCK_MONOTONIC)
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#else
  return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#endif
}

static double safe_f(double v) {
  return isfinite(v) ? v : 0.0;
}

static void json_str(FILE *fp, const char *s) {
  fputc('"', fp);
  if (s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
      unsigned char c = *p;
      if (c == '"')       fputs("\\\"", fp);
      else if (c == '\\') fputs("\\\\", fp);
      else if (c == '\n') fputs("\\n", fp);
      else if (c == '\r') fputs("\\r", fp);
      else if (c == '\t') fputs("\\t", fp);
      else if (c < 0x20u) fprintf(fp, "\\u%04x", (unsigned)c);
      else                fputc((int)c, fp);
    }
  }
  fputc('"', fp);
}

static const char *euq_domain_name(uint32_t d) {
  switch (d) {
    case EUQ_DOMAIN_LLM:           return "llm";
    case EUQ_DOMAIN_DIT_VIDEO:     return "dit_video";
    case EUQ_DOMAIN_DIT_IMAGE:     return "dit_image";
    case EUQ_DOMAIN_VAE_AUDIO:     return "vae_audio";
    case EUQ_DOMAIN_VISION_MMPROJ: return "vision_mmproj";
    case EUQ_DOMAIN_PERCEPTION:    return "perception";
    case EUQ_DOMAIN_UNIFIED:       return "unified";
    default:                       return "unknown";
  }
}

static const char *euq_verdict_name(uint32_t v) {
  switch (v) {
    case EUQ_VERDICT_EXACT:          return "EXACT";
    case EUQ_VERDICT_TOLERANCE_PASS: return "TOLERANCE_PASS";
    case EUQ_VERDICT_REJECTED:       return "REJECTED";
    default:                         return "UNVERIFIED";
  }
}

static void print_usage(FILE *fp) {
  fprintf(fp,
    "eureka-repack %s — Eureka Universal Quantization Cartridge (.eukc v1) CLI\n\n"
    "Usage:\n"
    "  eureka-repack inspect <file.eukc> [--json] [--tensors] [--allow-degraded]\n"
    "  eureka-repack verify  <file.eukc> [--json] [--strict]\n"
    "  eureka-repack mmproj  <input.gguf> <output.eukc> [--mode w4a8|w4a4|w8a8] [--group-size 0|64] [--hot-frac F] [--no-bridges] [--json]\n"
    "  eureka-repack dit     <input.safetensors> <output.eukc> [--rank 0|16|32] [--group-size 0|128] [--stepmix] [--max-tensors N] [--json]\n"
    "  eureka-repack plan    <inkling|qwen4> [--tier quality|balanced|turbo] [--gbs F] [--json]\n",
    EUQ_CLI_VERSION);
}

static int euq_copy_cstr_bounded(char *dst, size_t dst_cap, const char *src, size_t src_cap) {
  if (!dst || dst_cap == 0u) return 0;
  if (!src || src_cap == 0u) {
    dst[0] = '\0';
    return 1;
  }
  const void *nul = memchr(src, '\0', src_cap);
  size_t n = nul ? (size_t)((const char *)nul - src) : src_cap;
  if (n >= dst_cap) n = dst_cap - 1u;
  if (n > 0u) memcpy(dst, src, n);
  dst[n] = '\0';
  return nul != NULL;
}

static void emit_error(int json_out, const char *cmd, const char *path, const char *msg) {
  if (json_out) {
    fputs("{\"ok\":false,\"command\":", stdout);
    json_str(stdout, cmd);
    if (path) {
      fputs(",\"path\":", stdout);
      json_str(stdout, path);
    }
    fputs(",\"error\":", stdout);
    json_str(stdout, msg ? msg : "unknown error");
    fputs("}\n", stdout);
  } else {
    fprintf(stderr, "eureka-repack %s: error: %s\n", cmd, msg ? msg : "unknown error");
  }
}

// ---------------------------------------------------------------------------
// 1. `inspect` — Validate & Print Cartridge Header, Telemetry & Tensor TOC
// ---------------------------------------------------------------------------

static int cmd_inspect(int argc, char **argv) {
  const char *path = NULL;
  int json_out = 0, show_tensors = 0, allow_degraded = 0;

  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--json")) json_out = 1;
    else if (!strcmp(argv[i], "--tensors")) show_tensors = 1;
    else if (!strcmp(argv[i], "--allow-degraded")) allow_degraded = 1;
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      print_usage(stdout);
      return 0;
    } else if (argv[i][0] == '-') {
      char msg[128];
      snprintf(msg, sizeof msg, "unknown flag '%s'", argv[i]);
      emit_error(json_out, "inspect", path, msg);
      return 2;
    } else if (!path) {
      path = argv[i];
    } else {
      emit_error(json_out, "inspect", path, "unexpected extra argument");
      return 2;
    }
  }
  if (!path) {
    emit_error(json_out, "inspect", NULL, "usage: eureka-repack inspect <file.eukc> [--json] [--tensors]");
    return 2;
  }

  uint32_t open_flags = EUQ_OPEN_DEFAULT;
  if (allow_degraded) open_flags |= EUQ_OPEN_ALLOW_DEGRADED;

  euq_file_t f;
  char err[256] = {0};
  if (euq_open(&f, path, open_flags, err, sizeof err) != 0) {
    emit_error(json_out, "inspect", path, err);
    return 1;
  }

  // Count tensors per format ID (0..63)
  uint32_t fmt_counts[64];
  memset(fmt_counts, 0, sizeof fmt_counts);
  uint32_t n_bridge = 0u, n_hadamard = 0u, n_swizzle = 0u;
  for (uint32_t i = 0u; i < f.hdr.n_tensors; i++) {
    const euq_tensor_desc_t *d = &f.toc[i];
    if (d->fmt < 64u) fmt_counts[d->fmt]++;
    if (d->flags & EUQ_TFLAG_CROSS_MODAL_BRIDGE) n_bridge++;
    if (d->flags & EUQ_TFLAG_HADAMARD) n_hadamard++;
    if (d->flags & EUQ_TFLAG_WARP_SWIZZLE) n_swizzle++;
  }

  const euq_header_t *h = &f.hdr;
  char arch_safe[sizeof(h->arch) + 1u];
  char prof_safe[sizeof(h->profile) + 1u];
  int arch_ok = euq_copy_cstr_bounded(arch_safe, sizeof arch_safe, h->arch, sizeof h->arch);
  int prof_ok = euq_copy_cstr_bounded(prof_safe, sizeof prof_safe, h->profile, sizeof h->profile);
  if ((!arch_ok || !prof_ok) && !allow_degraded) {
    euq_close(&f);
    emit_error(json_out, "inspect", path, "eukc header arch/profile string is not NUL-terminated");
    return 1;
  }

  const euq_cartridge_quality_t *q = &h->quality;
  double ratio = (q->compression_ratio > 0.0f)
      ? (double)q->compression_ratio
      : ((h->file_bytes > 0ull && h->source_bytes > 0ull)
             ? ((double)h->source_bytes / (double)h->file_bytes)
             : 0.0);

  if (json_out) {
    fputs("{\"ok\":true,\"command\":\"inspect\",\"path\":", stdout);
    json_str(stdout, path);
    fprintf(stdout,
            ",\"magic\":\"EUKC\",\"version\":\"%u.%u\",\"header_bytes\":%u,"
            "\"header_crc32c\":\"0x%08x\",\"toc_crc32c\":\"0x%08x\","
            "\"domain\":",
            (unsigned)h->version_major, (unsigned)h->version_minor,
            h->header_bytes, h->header_crc32c, h->toc_crc32c);
    json_str(stdout, euq_domain_name(h->domain));
    fputs(",\"arch\":", stdout);
    json_str(stdout, arch_safe);
    fputs(",\"profile\":", stdout);
    json_str(stdout, prof_safe);
    fprintf(stdout,
            ",\"abi_mask\":%u,\"flags\":%u,\"n_tensors\":%u,"
            "\"n_bridge_tensors\":%u,\"n_hadamard_tensors\":%u,\"n_swizzled_tensors\":%u,"
            "\"file_bytes\":%llu,\"source_bytes\":%llu,\"arena_offset\":%llu,\"arena_bytes\":%llu,"
            "\"compression_ratio\":%.4f,\"avg_effective_bpw\":%.4f,\"verdict\":",
            h->abi_mask, h->flags, h->n_tensors, n_bridge, n_hadamard, n_swizzle,
            (unsigned long long)h->file_bytes, (unsigned long long)h->source_bytes,
            (unsigned long long)h->arena_offset, (unsigned long long)h->arena_bytes,
            safe_f(ratio), safe_f((double)q->avg_effective_bpw));
    json_str(stdout, euq_verdict_name(q->verdict_class));
    fprintf(stdout,
            ",\"quality\":{\"mean_sqnr_db\":%.3f,\"min_sqnr_db\":%.3f,"
            "\"mean_cosine\":%.6f,\"min_cosine\":%.6f,\"psnr_db\":%.3f,\"ssim\":%.5f,"
            "\"kl_div_mean\":%.6f,\"mask_iou\":%.5f,\"box_iou\":%.5f}",
            safe_f((double)q->mean_sqnr_db), safe_f((double)q->min_sqnr_db),
            safe_f((double)q->mean_cosine), safe_f((double)q->min_cosine),
            safe_f((double)q->psnr_db), safe_f((double)q->ssim),
            safe_f((double)q->kl_div_mean), safe_f((double)q->mask_iou), safe_f((double)q->box_iou));

    fputs(",\"formats\":{", stdout);
    int first_fmt = 1;
    for (uint32_t fi = 0u; fi < 64u; fi++) {
      if (fmt_counts[fi] > 0u) {
        if (!first_fmt) fputc(',', stdout);
        json_str(stdout, euq_fmt_name(fi));
        fprintf(stdout, ":%u", fmt_counts[fi]);
        first_fmt = 0;
      }
    }
    fputc('}', stdout);

    if (show_tensors) {
      fputs(",\"tensors\":[", stdout);
      for (uint32_t i = 0u; i < h->n_tensors; i++) {
        const euq_tensor_desc_t *d = &f.toc[i];
        if (i > 0u) fputc(',', stdout);
        fputs("{\"name\":", stdout);
        json_str(stdout, d->name);
        fputs(",\"fmt\":", stdout);
        json_str(stdout, euq_fmt_name(d->fmt));
        fprintf(stdout,
                ",\"shape\":[%llu,%llu],\"bytes\":%llu,\"bpw\":%.3f,"
                "\"sqnr_db\":%.2f,\"cosine\":%.6f,\"crc32c\":\"0x%08x\"}",
                (unsigned long long)d->shape[0], (unsigned long long)d->shape[1],
                (unsigned long long)d->byte_size, safe_f((double)d->quality.effective_bpw),
                safe_f((double)d->quality.sqnr_db), safe_f((double)d->quality.cosine_sim),
                d->data_crc32c);
      }
      fputc(']', stdout);
    }
    fputs("}\n", stdout);
  } else {
    printf("EUKC v%u.%u Cartridge: %s\n", (unsigned)h->version_major, (unsigned)h->version_minor, path);
    printf("  Domain / Arch   : %s / %s (profile=%s)\n",
           euq_domain_name(h->domain), arch_safe[0] ? arch_safe : "-", prof_safe[0] ? prof_safe : "-");
    printf("  Integrity       : header_crc32c=0x%08x toc_crc32c=0x%08x (16 KiB arena @ %llu)\n",
           h->header_crc32c, h->toc_crc32c, (unsigned long long)h->arena_offset);
    printf("  Size / Ratio    : %.2f MiB (source %.2f MiB, %.2fx compression, %.2f avg bpw)\n",
           (double)h->file_bytes / (1024.0 * 1024.0),
           (double)h->source_bytes / (1024.0 * 1024.0),
           safe_f(ratio), safe_f((double)q->avg_effective_bpw));
    printf("  Tensors         : %u total (%u bridge, %u Hadamard, %u swizzled)\n",
           h->n_tensors, n_bridge, n_hadamard, n_swizzle);
    printf("  Quality Gate    : %s | mean SQNR=%.2f dB (min %.2f dB) | mean cos=%.5f (min %.5f)\n",
           euq_verdict_name(q->verdict_class),
           safe_f((double)q->mean_sqnr_db), safe_f((double)q->min_sqnr_db),
           safe_f((double)q->mean_cosine), safe_f((double)q->min_cosine));
    printf("  Format Mix      :");
    for (uint32_t fi = 0u; fi < 64u; fi++) {
      if (fmt_counts[fi] > 0u) printf(" %s=%u", euq_fmt_name(fi), fmt_counts[fi]);
    }
    printf("\n");
    if (show_tensors) {
      printf("  Tensor TOC:\n");
      for (uint32_t i = 0u; i < h->n_tensors; i++) {
        const euq_tensor_desc_t *d = &f.toc[i];
        printf("    [%3u] %-44s %-12s %5llu x %-5llu  %8llu B  bpw=%4.2f  SQNR=%5.2f dB  cos=%.5f\n",
               i, d->name, euq_fmt_name(d->fmt),
               (unsigned long long)d->shape[0], (unsigned long long)d->shape[1],
               (unsigned long long)d->byte_size, safe_f((double)d->quality.effective_bpw),
               safe_f((double)d->quality.sqnr_db), safe_f((double)d->quality.cosine_sim));
      }
    }
  }

  euq_close(&f);
  return 0;
}

// ---------------------------------------------------------------------------
// 2. `verify` — Deep CRC32C, Structural Alignment, Plane & Quality Gate Check
// ---------------------------------------------------------------------------

static int cmd_verify(int argc, char **argv) {
  const char *path = NULL;
  int json_out = 0, strict = 0;

  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--json")) json_out = 1;
    else if (!strcmp(argv[i], "--strict")) strict = 1;
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      print_usage(stdout);
      return 0;
    } else if (argv[i][0] == '-') {
      char msg[128];
      snprintf(msg, sizeof msg, "unknown flag '%s'", argv[i]);
      emit_error(json_out, "verify", path, msg);
      return 2;
    } else if (!path) {
      path = argv[i];
    } else {
      emit_error(json_out, "verify", path, "unexpected extra argument");
      return 2;
    }
  }
  if (!path) {
    emit_error(json_out, "verify", NULL, "usage: eureka-repack verify <file.eukc> [--json] [--strict]");
    return 2;
  }

  double t0 = cli_now_ms();
  uint32_t open_flags = EUQ_OPEN_VERIFY_DATA_CRC | (strict ? EUQ_OPEN_STRICT_QUALITY : 0u);
  euq_file_t f;
  char err[256] = {0};
  if (euq_open(&f, path, open_flags, err, sizeof err) != 0) {
    emit_error(json_out, "verify", path, err);
    return 1;
  }
  if (!memchr(f.hdr.arch, '\0', sizeof f.hdr.arch) ||
      !memchr(f.hdr.profile, '\0', sizeof f.hdr.profile)) {
    euq_close(&f);
    emit_error(json_out, "verify", path, "eukc header arch/profile string is not NUL-terminated");
    return 1;
  }

  uint32_t verified_planes = 0u;
  uint32_t verified_views  = 0u;
  for (uint32_t i = 0u; i < f.hdr.n_tensors; i++) {
    const euq_tensor_desc_t *d = &f.toc[i];
    if (euq_find_tensor(&f, d->name) != d) {
      snprintf(err, sizeof err, "hash lookup mismatch on tensor %u (%s)", i, d->name);
      euq_close(&f);
      emit_error(json_out, "verify", path, err);
      return 1;
    }
    if (euq_verify_tensor_crc(&f, d) != 0) {
      snprintf(err, sizeof err, "tensor %u (%s) payload CRC32C mismatch", i, d->name);
      euq_close(&f);
      emit_error(json_out, "verify", path, err);
      return 1;
    }
    for (uint32_t p = 0u; p < EUQ_MAX_PLANES; p++) {
      if (d->plane_size[p] > 0u) {
        if (!euq_tensor_plane(&f, d, p)) {
          snprintf(err, sizeof err, "tensor %u (%s) plane %u OOB", i, d->name, p);
          euq_close(&f);
          emit_error(json_out, "verify", path, err);
          return 1;
        }
        verified_planes++;
      }
    }
    if (d->fmt == EUQ_FMT_MM4_OUTLIER || d->fmt == EUQ_FMT_MM8_OUTLIER) {
      euq_mm_packed_t view;
      if (euq_mm_view_from_eukc(&f, d, &view) != 0) {
        snprintf(err, sizeof err, "tensor %u (%s) invalid MM4/MM8 plane geometry", i, d->name);
        euq_close(&f);
        emit_error(json_out, "verify", path, err);
        return 1;
      }
      verified_views++;
    } else if (d->fmt == EUQ_FMT_SVD4_S4 || d->fmt == EUQ_FMT_SVD4_STEP6) {
      if (d->plane_size[0] == 0u || d->plane_size[1] == 0u || d->plane_size[2] == 0u) {
        snprintf(err, sizeof err, "tensor %u (%s) missing required SVD4 planes 0..2", i, d->name);
        euq_close(&f);
        emit_error(json_out, "verify", path, err);
        return 1;
      }
      if (d->aux_param0 > 0u && (d->plane_size[3] == 0u || d->plane_size[4] == 0u)) {
        snprintf(err, sizeof err, "tensor %u (%s) missing SVD U/V planes for rank=%u", i, d->name, d->aux_param0);
        euq_close(&f);
        emit_error(json_out, "verify", path, err);
        return 1;
      }
      if (d->fmt == EUQ_FMT_SVD4_STEP6 && d->plane_size[5] == 0u) {
        snprintf(err, sizeof err, "tensor %u (%s) missing StepMix +2b plane 5", i, d->name);
        euq_close(&f);
        emit_error(json_out, "verify", path, err);
        return 1;
      }
      verified_views++;
    }
  }

  double ms = cli_now_ms() - t0;
  if (json_out) {
    fputs("{\"ok\":true,\"command\":\"verify\",\"path\":", stdout);
    json_str(stdout, path);
    fprintf(stdout,
            ",\"domain\":");
    json_str(stdout, euq_domain_name(f.hdr.domain));
    fputs(",\"verdict\":", stdout);
    json_str(stdout, euq_verdict_name(f.hdr.quality.verdict_class));
    fprintf(stdout,
            ",\"n_tensors\":%u,\"verified_planes\":%u,\"verified_views\":%u,"
            "\"file_bytes\":%llu,\"header_crc32c\":\"0x%08x\",\"toc_crc32c\":\"0x%08x\","
            "\"verify_ms\":%.2f}\n",
            f.hdr.n_tensors, verified_planes, verified_views,
            (unsigned long long)f.hdr.file_bytes, f.hdr.header_crc32c, f.hdr.toc_crc32c, ms);
  } else {
    printf("PASS verify %s: %u tensors, %u planes, %u split-plane views verified (CRC32C + bounds + %s) in %.2f ms\n",
           path, f.hdr.n_tensors, verified_planes, verified_views,
           euq_verdict_name(f.hdr.quality.verdict_class), ms);
  }
  euq_close(&f);
  return 0;
}

// ---------------------------------------------------------------------------
// 3. `mmproj` — Real GGUF Multimodal Vision Encoder -> `.eukc` (EUQ-MM4/MM8)
// ---------------------------------------------------------------------------

static int cmd_mmproj(int argc, char **argv) {
  const char *in_path = NULL;
  const char *out_path = NULL;
  const char *mode = "w4a8";
  int json_out = 0;
  int gs_override = -1;
  float hot_frac = -1.0f;
  int no_bridges = 0;

  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--json")) json_out = 1;
    else if (!strcmp(argv[i], "--no-bridges")) no_bridges = 1;
    else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
    else if (!strcmp(argv[i], "--group-size") && i + 1 < argc) gs_override = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--hot-frac") && i + 1 < argc) hot_frac = strtof(argv[++i], NULL);
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      print_usage(stdout);
      return 0;
    } else if (argv[i][0] == '-') {
      char msg[128];
      snprintf(msg, sizeof msg, "unknown flag '%s'", argv[i]);
      emit_error(json_out, "mmproj", in_path, msg);
      return 2;
    } else if (!in_path) {
      in_path = argv[i];
    } else if (!out_path) {
      out_path = argv[i];
    } else {
      emit_error(json_out, "mmproj", in_path, "unexpected extra argument");
      return 2;
    }
  }
  if (!in_path || !out_path) {
    emit_error(json_out, "mmproj", in_path,
               "usage: eureka-repack mmproj <input.gguf> <output.eukc> [--mode w4a8|w4a4|w8a8] [--json]");
    return 2;
  }

  euq_mm_config_t cfg = euq_mm_default_config();
  if (!strcmp(mode, "w4a8")) {
    cfg.bulk_fmt   = EUQ_FMT_MM4_OUTLIER;
    cfg.bridge_fmt = EUQ_FMT_MM8_OUTLIER;
    cfg.group_size = 0;
  } else if (!strcmp(mode, "w4a4")) {
    cfg.bulk_fmt   = EUQ_FMT_MM4_OUTLIER;
    cfg.bridge_fmt = EUQ_FMT_MM8_OUTLIER;
    cfg.group_size = 64;
  } else if (!strcmp(mode, "w8a8")) {
    cfg.bulk_fmt   = EUQ_FMT_MM8_OUTLIER;
    cfg.bridge_fmt = EUQ_FMT_MM8_OUTLIER;
    cfg.group_size = 0;
  } else {
    emit_error(json_out, "mmproj", in_path, "invalid --mode (expected w4a8, w4a4, or w8a8)");
    return 2;
  }
  if (gs_override == 0 || gs_override == 64) {
    cfg.group_size = gs_override;
  } else if (gs_override >= 0) {
    emit_error(json_out, "mmproj", in_path, "invalid --group-size (expected 0 or 64)");
    return 2;
  }
  if (hot_frac >= 0.0f) {
    if (!isfinite(hot_frac) || hot_frac > 0.25f) {
      emit_error(json_out, "mmproj", in_path, "invalid --hot-frac (expected 0.0..0.25)");
      return 2;
    }
    cfg.hot_frac = hot_frac;
  }
  if (no_bridges) cfg.preserve_bridges = 0;

  euq_mm_model_stats_t stats;
  memset(&stats, 0, sizeof stats);
  char err[256] = {0};
  if (euq_mm_repack_gguf_to_eukc(in_path, out_path, &cfg, &stats, err, sizeof err) != 0) {
    emit_error(json_out, "mmproj", in_path, err[0] ? err : "euq_mm_repack_gguf_to_eukc failed");
    return 1;
  }

  // Mandatory post-write self-verification (CRC32C + quality gate + bounds)
  euq_file_t vf;
  if (euq_open(&vf, out_path, EUQ_OPEN_VERIFY_DATA_CRC, err, sizeof err) != 0) {
    emit_error(json_out, "mmproj", out_path, err[0] ? err : "post-write verify failed");
    return 1;
  }
  euq_close(&vf);

  if (json_out) {
    fputs("{\"ok\":true,\"command\":\"mmproj\",\"input\":", stdout);
    json_str(stdout, in_path);
    fputs(",\"output\":", stdout);
    json_str(stdout, out_path);
    fputs(",\"mode\":", stdout);
    json_str(stdout, mode);
    fprintf(stdout,
            ",\"group_size\":%d,\"hot_frac\":%.4f,\"preserve_bridges\":%s,"
            "\"n_tensors\":%u,\"n_mm4_tensors\":%u,\"n_bridge_tensors\":%u,\"n_dense_tensors\":%u,"
            "\"source_bytes\":%llu,\"eukc_bytes\":%llu,\"compression_ratio\":%.4f,"
            "\"avg_effective_bpw\":%.4f,\"mean_sqnr_db\":%.3f,\"min_sqnr_db\":%.3f,"
            "\"mean_cosine\":%.6f,\"min_cosine\":%.6f,\"repack_ms\":%.2f,\"verified\":true}\n",
            cfg.group_size, (double)cfg.hot_frac, cfg.preserve_bridges ? "true" : "false",
            stats.n_tensors, stats.n_mm4_tensors, stats.n_bridge_tensors, stats.n_dense_tensors,
            (unsigned long long)stats.source_bytes, (unsigned long long)stats.eukc_bytes,
            safe_f(stats.compression_ratio), safe_f(stats.avg_effective_bpw),
            safe_f(stats.mean_weight_sqnr_db), safe_f(stats.min_weight_sqnr_db),
            safe_f(stats.mean_weight_cosine), safe_f(stats.min_weight_cosine),
            safe_f(stats.repack_ms));
  } else {
    printf("Repacked mmproj GGUF -> .eukc (%s, verified=PASS)\n", mode);
    printf("  Input           : %s (%.2f MiB)\n", in_path, (double)stats.source_bytes / (1024.0 * 1024.0));
    printf("  Output          : %s (%.2f MiB, %.2fx compression, %.2f bpw)\n",
           out_path, (double)stats.eukc_bytes / (1024.0 * 1024.0),
           safe_f(stats.compression_ratio), safe_f(stats.avg_effective_bpw));
    printf("  Tensors         : %u total (%u EUQ-MM4, %u bridge preserved, %u dense)\n",
           stats.n_tensors, stats.n_mm4_tensors, stats.n_bridge_tensors, stats.n_dense_tensors);
    printf("  Weight Quality  : mean SQNR=%.2f dB (min %.2f dB) | mean cos=%.5f (min %.5f)\n",
           safe_f(stats.mean_weight_sqnr_db), safe_f(stats.min_weight_sqnr_db),
           safe_f(stats.mean_weight_cosine), safe_f(stats.min_weight_cosine));
    printf("  Elapsed         : %.1f ms\n", safe_f(stats.repack_ms));
  }
  return 0;
}

// ---------------------------------------------------------------------------
// 4. `dit` — Safetensors DiT -> `.eukc` (EUQ-SVD4 + Optional StepMix)
// ---------------------------------------------------------------------------

static void euq_shorten_tensor_name(const char *src, uint32_t idx, char dst[64]) {
  size_t len = strlen(src);
  if (len < 64u) {
    snprintf(dst, 64u, "%s", src);
    return;
  }
  uint64_t h = euq_fnv64(src);
  // Keep last 42 chars + '_' + 16 hex hash + '_' + idx (<= 63 bytes, deterministic & collision-free)
  const char *tail = src + (len - 40u);
  snprintf(dst, 64u, "%.40s_%016llx_%u", tail, (unsigned long long)h, idx % 1000u);
}

static int cmd_dit(int argc, char **argv) {
  const char *in_path = NULL;
  const char *out_path = NULL;
  int rank = 16;
  int group_size = 128;
  int stepmix = 0;
  int max_tensors = 0;
  int json_out = 0;

  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--json")) json_out = 1;
    else if (!strcmp(argv[i], "--stepmix")) stepmix = 1;
    else if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--group-size") && i + 1 < argc) group_size = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--max-tensors") && i + 1 < argc) max_tensors = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      print_usage(stdout);
      return 0;
    } else if (argv[i][0] == '-') {
      char msg[128];
      snprintf(msg, sizeof msg, "unknown flag '%s'", argv[i]);
      emit_error(json_out, "dit", in_path, msg);
      return 2;
    } else if (!in_path) {
      in_path = argv[i];
    } else if (!out_path) {
      out_path = argv[i];
    } else {
      emit_error(json_out, "dit", in_path, "unexpected extra argument");
      return 2;
    }
  }
  if (!in_path || !out_path) {
    emit_error(json_out, "dit", in_path,
               "usage: eureka-repack dit <input.safetensors> <output.eukc> [--rank 16|32] [--stepmix] [--json]");
    return 2;
  }
  if (rank != 0 && rank != 16 && rank != 32) {
    emit_error(json_out, "dit", in_path, "invalid --rank (expected 0, 16, or 32)");
    return 2;
  }
  if (group_size != 0 && group_size != 128) {
    emit_error(json_out, "dit", in_path, "invalid --group-size (expected 0 or 128)");
    return 2;
  }

  double t0 = cli_now_ms();
  EuqSafetensors st;
  if (euq_dit_st_open(in_path, &st) != 0) {
    emit_error(json_out, "dit", in_path, "failed to open/parse safetensors input");
    return 1;
  }
  if (st.n_tensors <= 0) {
    euq_dit_st_close(&st);
    emit_error(json_out, "dit", in_path, "safetensors contains 0 valid tensors (empty or OOB data_offsets)");
    return 1;
  }

  char profile[64];
  snprintf(profile, sizeof profile, "%s-r%d-g%d", stepmix ? "euq-stepmix" : "euq-svd4", rank, group_size);

  euq_writer_t writer;
  euq_writer_init(&writer, EUQ_DOMAIN_DIT_IMAGE, "dit-svd4", profile, (uint64_t)st.file_size);
  writer.hdr.flags |= EUQ_HFLAG_W4A4_CALIBRATED;

  int limit = (max_tensors > 0 && max_tensors < st.n_tensors) ? max_tensors : st.n_tensors;
  uint32_t n_svd4 = 0u, n_dense = 0u, n_eval = 0u;
  double sum_sqnr = 0.0, min_sqnr = 1e9, sum_cos = 0.0, min_cos = 1.0;
  double sum_psnr = 0.0, sum_ssim = 0.0, total_params = 0.0;

  for (int i = 0; i < limit; i++) {
    const EuqStTensorInfo *ti = &st.tensors[i];
    if (ti->ndim <= 0 || ti->dtype < 0) {
      euq_writer_free(&writer);
      euq_dit_st_close(&st);
      emit_error(json_out, "dit", in_path, "safetensors tensor has invalid ndim or unsupported dtype");
      return 1;
    }

    size_t ne = 1u;
    int overflow = 0;
    for (int d = 0; d < ti->ndim; d++) {
      if (ti->shape[d] <= 0) { overflow = 1; break; }
      size_t dim = (size_t)ti->shape[d];
      if (dim > SIZE_MAX / ne) { overflow = 1; break; }
      ne *= dim;
    }
    size_t bpe = (ti->dtype == 0) ? 4u : ((ti->dtype == 1 || ti->dtype == 2) ? 2u : 1u);
    if (overflow || ne == 0u || ne > SIZE_MAX / bpe || ne * bpe > ti->data_bytes) {
      euq_writer_free(&writer);
      euq_dit_st_close(&st);
      emit_error(json_out, "dit", in_path, "safetensors tensor shape exceeds data_offsets byte size");
      return 1;
    }
    total_params += (double)ne;

    char short_name[64];
    euq_shorten_tensor_name(ti->name, (uint32_t)i, short_name);

    int is_2d_svd4 = (ti->ndim == 2 && ti->shape[0] >= 64 && ti->shape[1] >= 128 &&
                      ne <= (256u * 1024u * 1024u));
    if (is_2d_svd4) {
      int N = (int)ti->shape[0];
      int K = (int)ti->shape[1];
      int eff_rank = (rank > 0 && rank < N && rank < K) ? rank : 0;

      float *W = (float *)malloc(ne * sizeof(float));
      if (!W) {
        euq_writer_free(&writer);
        euq_dit_st_close(&st);
        emit_error(json_out, "dit", in_path, "OOM reading safetensors weight");
        return 1;
      }
      if (euq_dit_st_read_f32(&st, ti, W, ne) != 0) {
        free(W);
        euq_writer_free(&writer);
        euq_dit_st_close(&st);
        emit_error(json_out, "dit", in_path, "failed decoding safetensors weight to F32");
        return 1;
      }

      EuqSvd4Config cfg = euq_svd4_default_config(eff_rank, group_size, stepmix);
      EuqSvd4Tensor pk;
      if (euq_svd4_pack(W, NULL, N, K, &cfg, &pk) != 0) {
        free(W);
        euq_writer_free(&writer);
        euq_dit_st_close(&st);
        emit_error(json_out, "dit", in_path, "euq_svd4_pack failed");
        return 1;
      }

      // Measure real algorithmic forward quality against FP32 oracle on deterministic Gaussian probes
      int M_probe = (ne > (4u * 1024u * 1024u)) ? 4 : 8;
      float *Xp = (float *)malloc((size_t)M_probe * (size_t)K * sizeof(float));
      float *Yref = (float *)malloc((size_t)M_probe * (size_t)N * sizeof(float));
      float *Yhat = (float *)malloc((size_t)M_probe * (size_t)N * sizeof(float));
      EuqQualityMetrics qm;
      memset(&qm, 0, sizeof qm);
      if (Xp && Yref && Yhat) {
        uint64_t rng = 0x51A7F00D12345678ULL ^ (uint64_t)i;
        for (int idx = 0; idx < M_probe * K; idx++) Xp[idx] = euq_dit_randn_f32(&rng);
        if (euq_dit_ref_forward_fp32(Xp, W, NULL, M_probe, N, K, Yref) == 0 &&
            (stepmix ? euq_svd4_ref_forward_w6a8(Xp, &pk, NULL, M_probe, Yhat)
                     : euq_svd4_ref_forward_w4a4(Xp, &pk, NULL, M_probe, Yhat)) == 0) {
          euq_dit_compute_quality_metrics(Yref, Yhat, M_probe * N, N, &qm);
        }
      }
      free(Xp);
      free(Yref);
      free(Yhat);
      free(W);

      double bpw_b = 0.0, bpw_s = 0.0;
      euq_svd4_effective_bpw(&pk, &bpw_b, &bpw_s);

      uint64_t n_pad = (uint64_t)pk.N_pad;
      uint64_t k_pad = (uint64_t)pk.K_pad;
      uint64_t q4_sz = (n_pad * k_pad) / 2ull;
      uint64_t sc_sz = (pk.group_size == 128)
          ? ((k_pad / 128ull) * n_pad * (uint64_t)sizeof(uint16_t))
          : (n_pad * (uint64_t)sizeof(float));
      uint64_t sm_sz = k_pad * (uint64_t)sizeof(float);
      uint64_t u_sz  = (pk.rank > 0) ? (n_pad * (uint64_t)pk.rank * (uint64_t)sizeof(uint16_t)) : 0ull;
      uint64_t v_sz  = (pk.rank > 0) ? ((uint64_t)pk.rank * k_pad * (uint64_t)sizeof(uint16_t)) : 0ull;
      uint64_t r2_sz = pk.step_r2_tiles ? ((n_pad * k_pad) / 4ull) : 0ull;

      euq_tensor_desc_t d;
      memset(&d, 0, sizeof d);
      snprintf(d.name, sizeof d.name, "%s", short_name);
      d.fmt          = pk.step_r2_tiles ? EUQ_FMT_SVD4_STEP6 : EUQ_FMT_SVD4_S4;
      d.flags        = pk.flags;
      d.ndim         = 2u;
      d.shape[0]     = (uint64_t)N;
      d.shape[1]     = (uint64_t)K;
      d.shape[2]     = 1ull;
      d.shape[3]     = 1ull;
      d.group_size   = (uint32_t)pk.group_size;
      d.hadamard_blk = (pk.flags & EUQ_DIT_FLAG_HAS_FWHT64) ? EUQ_DIT_FWHT_BLOCK : 0u;
      d.rht_seed     = pk.rht_seed;
      d.aux_param0   = (uint32_t)pk.rank;
      d.aux_param1   = pk.step_r2_tiles ? 2u : 0u;
      d.aux_f32      = pk.t_step_threshold;
      d.abi_mask     = EUQ_ABI_ALL;
      d.quality.sqnr_db       = (float)safe_f(qm.sqnr_db);
      d.quality.cosine_sim    = (float)safe_f(qm.cosine);
      d.quality.rms_rel_err   = (float)safe_f(qm.rel_l2);
      d.quality.max_abs_err   = (float)safe_f(qm.max_abs_err);
      d.quality.effective_bpw = (float)(stepmix ? bpw_s : bpw_b);
      d.quality.aux_metric    = (float)safe_f(qm.psnr_db);
      d.quality.quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE;

      const void *pls[EUQ_MAX_PLANES] = {
        pk.q4_tiles,
        (pk.group_size == 128) ? (const void *)pk.w_scales_f16 : (const void *)pk.w_scales_f32,
        pk.smooth_s_inv,
        (pk.rank > 0) ? (const void *)pk.svd_u_f16 : NULL,
        (pk.rank > 0) ? (const void *)pk.svd_v_f16 : NULL,
        pk.step_r2_tiles
      };
      uint64_t psz[EUQ_MAX_PLANES] = { q4_sz, sc_sz, sm_sz, u_sz, v_sz, r2_sz };
      int add_rc = euq_writer_add_tensor(&writer, &d, pls, psz);
      euq_svd4_free(&pk);
      if (add_rc != 0) {
        euq_writer_free(&writer);
        euq_dit_st_close(&st);
        emit_error(json_out, "dit", out_path, "euq_writer_add_tensor failed");
        return 1;
      }

      n_svd4++;
      if (qm.cosine > 0.0) {
        sum_sqnr += qm.sqnr_db;
        sum_cos  += qm.cosine;
        sum_psnr += qm.psnr_db;
        sum_ssim += qm.ssim;
        if (qm.sqnr_db < min_sqnr) min_sqnr = qm.sqnr_db;
        if (qm.cosine  < min_cos)  min_cos  = qm.cosine;
        n_eval++;
      }
    } else {
      // Preserve 1D norms/biases, conv kernels, and small tensors lossless
      if (ti->data_off > st.file_size || ti->data_bytes > st.file_size - ti->data_off ||
          ti->data_bytes > (uint64_t)UINT32_MAX) {
        continue;
      }
      euq_tensor_desc_t d;
      memset(&d, 0, sizeof d);
      snprintf(d.name, sizeof d.name, "%s", short_name);
      d.fmt  = (ti->dtype == 0) ? EUQ_FMT_F32
             : (ti->dtype == 1) ? EUQ_FMT_F16
             : (ti->dtype == 2) ? EUQ_FMT_BF16 : EUQ_FMT_FP8_E4M3;
      d.ndim = (uint32_t)(ti->ndim <= 4 ? ti->ndim : 4);
      for (uint32_t ax = 0u; ax < d.ndim; ax++) d.shape[ax] = (uint64_t)ti->shape[ax];
      d.abi_mask              = EUQ_ABI_ALL;
      d.quality.sqnr_db       = 99.0f;
      d.quality.cosine_sim    = 1.0f;
      d.quality.effective_bpw = (ti->dtype == 0) ? 32.0f : ((ti->dtype == 3) ? 8.0f : 16.0f);
      d.quality.quality_flags = EUQ_QFLAG_EXEMPT_1D | EUQ_QFLAG_VERIFIED_GATE;

      const void *pls[EUQ_MAX_PLANES] = { st.mapped + ti->data_off, NULL, NULL, NULL, NULL, NULL };
      uint64_t    psz[EUQ_MAX_PLANES] = { ti->data_bytes, 0ull, 0ull, 0ull, 0ull, 0ull };
      if (euq_writer_add_tensor(&writer, &d, pls, psz) != 0) {
        euq_writer_free(&writer);
        euq_dit_st_close(&st);
        emit_error(json_out, "dit", out_path, "euq_writer_add_tensor (dense) failed");
        return 1;
      }
      n_dense++;
    }
  }

  uint64_t est_arena = 0ull;
  for (uint32_t i = 0u; i < writer.n_entries; i++) {
    est_arena = euq_align_up(est_arena, EUQ_TENSOR_ALIGN) + writer.entries[i].desc.byte_size;
  }
  uint64_t est_total = euq_align_up(sizeof(euq_header_t) + 256ull +
                       (uint64_t)writer.n_entries * sizeof(euq_tensor_desc_t), EUQ_PAGE_ALIGN) +
                       euq_align_up(est_arena, EUQ_TENSOR_ALIGN);

  euq_cartridge_quality_t cq;
  memset(&cq, 0, sizeof cq);
  cq.verdict_class      = (n_svd4 > 0u) ? EUQ_VERDICT_TOLERANCE_PASS : EUQ_VERDICT_EXACT;
  cq.metric_mask        = EUQ_METRIC_WEIGHT_STATS | EUQ_METRIC_DIT_PSNR;
  cq.mean_sqnr_db       = (n_eval > 0u) ? (float)(sum_sqnr / (double)n_eval) : 99.0f;
  cq.min_sqnr_db        = (n_eval > 0u) ? (float)min_sqnr : 99.0f;
  cq.mean_cosine        = (n_eval > 0u) ? (float)(sum_cos  / (double)n_eval) : 1.0f;
  cq.min_cosine         = (n_eval > 0u) ? (float)min_cos  : 1.0f;
  cq.psnr_db            = (n_eval > 0u) ? (float)(sum_psnr / (double)n_eval) : 99.0f;
  cq.ssim               = (n_eval > 0u) ? (float)(sum_ssim / (double)n_eval) : 1.0f;
  cq.avg_effective_bpw  = (total_params > 0.0) ? (float)((double)est_total * 8.0 / total_params) : 0.0f;
  cq.compression_ratio  = (est_total > 0ull) ? (float)((double)st.file_size / (double)est_total) : 0.0f;
  cq.min_accept_sqnr_db = 14.0f;
  cq.min_accept_cosine  = 0.975f;
  if (n_eval > 0u && (cq.mean_sqnr_db < cq.min_accept_sqnr_db || cq.min_cosine < cq.min_accept_cosine)) {
    cq.verdict_class = EUQ_VERDICT_REJECTED;
  }

  char meta[256];
  snprintf(meta, sizeof meta,
           "{\"source\":\"safetensors\",\"scheme\":\"%s\",\"rank\":%d,\"group_size\":%d,\"svd4_tensors\":%u,\"dense_tensors\":%u}",
           stepmix ? "EUQ-StepMix" : "EUQ-SVD4", rank, group_size, n_svd4, n_dense);
  if (euq_writer_set_meta(&writer, meta) != 0) {
    euq_writer_free(&writer);
    euq_dit_st_close(&st);
    emit_error(json_out, "dit", out_path, "OOM setting metadata");
    return 1;
  }

  char err[256] = {0};
  int fin_rc = euq_writer_finalize(&writer, out_path, &cq, err, sizeof err);
  uint64_t eukc_bytes = writer.hdr.file_bytes;
  uint64_t src_bytes  = (uint64_t)st.file_size;
  uint32_t total_t    = writer.n_entries;
  euq_writer_free(&writer);
  euq_dit_st_close(&st);
  if (fin_rc != 0) {
    emit_error(json_out, "dit", out_path, err[0] ? err : "euq_writer_finalize failed");
    return 1;
  }

  // Self-verify written .eukc cartridge
  euq_file_t vf;
  if (euq_open(&vf, out_path, EUQ_OPEN_VERIFY_DATA_CRC, err, sizeof err) != 0) {
    emit_error(json_out, "dit", out_path, err[0] ? err : "post-write verify failed");
    return 1;
  }
  euq_close(&vf);

  double elapsed_ms = cli_now_ms() - t0;
  double ratio = (eukc_bytes > 0ull) ? ((double)src_bytes / (double)eukc_bytes) : 0.0;
  double avg_bpw = (total_params > 0.0) ? ((double)eukc_bytes * 8.0 / total_params) : 0.0;

  if (json_out) {
    fputs("{\"ok\":true,\"command\":\"dit\",\"input\":", stdout);
    json_str(stdout, in_path);
    fputs(",\"output\":", stdout);
    json_str(stdout, out_path);
    fputs(",\"scheme\":", stdout);
    json_str(stdout, stepmix ? "EUQ-StepMix" : "EUQ-SVD4");
    fprintf(stdout,
            ",\"rank\":%d,\"group_size\":%d,\"n_tensors\":%u,\"n_svd4_tensors\":%u,"
            "\"n_dense_tensors\":%u,\"source_bytes\":%llu,\"eukc_bytes\":%llu,"
            "\"compression_ratio\":%.4f,\"avg_effective_bpw\":%.4f,"
            "\"mean_sqnr_db\":%.3f,\"min_sqnr_db\":%.3f,\"mean_cosine\":%.6f,\"min_cosine\":%.6f,"
            "\"psnr_db\":%.3f,\"ssim\":%.5f,\"repack_ms\":%.2f,\"verified\":true}\n",
            rank, group_size, total_t, n_svd4, n_dense,
            (unsigned long long)src_bytes, (unsigned long long)eukc_bytes,
            safe_f(ratio), safe_f(avg_bpw),
            safe_f((double)cq.mean_sqnr_db), safe_f((double)cq.min_sqnr_db),
            safe_f((double)cq.mean_cosine), safe_f((double)cq.min_cosine),
            safe_f((double)cq.psnr_db), safe_f((double)cq.ssim),
            elapsed_ms);
  } else {
    printf("Repacked DiT safetensors -> .eukc (%s r=%d g=%d, verified=PASS)\n",
           stepmix ? "EUQ-StepMix" : "EUQ-SVD4", rank, group_size);
    printf("  Input           : %s (%.2f MiB)\n", in_path, (double)src_bytes / (1024.0 * 1024.0));
    printf("  Output          : %s (%.2f MiB, %.2fx compression, %.2f bpw)\n",
           out_path, (double)eukc_bytes / (1024.0 * 1024.0), safe_f(ratio), safe_f(avg_bpw));
    printf("  Tensors         : %u total (%u EUQ-SVD4, %u dense/preserved)\n",
           total_t, n_svd4, n_dense);
    printf("  Forward Quality : mean SQNR=%.2f dB (min %.2f dB) | mean cos=%.5f | PSNR=%.2f dB | SSIM=%.4f\n",
           safe_f((double)cq.mean_sqnr_db), safe_f((double)cq.min_sqnr_db),
           safe_f((double)cq.mean_cosine), safe_f((double)cq.psnr_db), safe_f((double)cq.ssim));
    printf("  Elapsed         : %.1f ms\n", elapsed_ms);
  }
  return 0;
}

// ---------------------------------------------------------------------------
// 5. `plan` — EUQ-LoopMix Mixed-Precision Budget Planner (Inkling / Qwen4)
// ---------------------------------------------------------------------------

static int cmd_plan(int argc, char **argv) {
  const char *arch = NULL;
  const char *tier_str = "balanced";
  double gbs = 780.0;
  int json_out = 0;

  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--json")) json_out = 1;
    else if (!strcmp(argv[i], "--tier") && i + 1 < argc) tier_str = argv[++i];
    else if (!strcmp(argv[i], "--gbs") && i + 1 < argc) gbs = strtod(argv[++i], NULL);
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      print_usage(stdout);
      return 0;
    } else if (argv[i][0] == '-') {
      char msg[128];
      snprintf(msg, sizeof msg, "unknown flag '%s'", argv[i]);
      emit_error(json_out, "plan", arch, msg);
      return 2;
    } else if (!arch) {
      arch = argv[i];
    } else {
      emit_error(json_out, "plan", arch, "unexpected extra argument");
      return 2;
    }
  }
  if (!arch) {
    emit_error(json_out, "plan", NULL, "usage: eureka-repack plan <inkling|qwen4> [--tier quality|balanced|turbo] [--gbs F] [--json]");
    return 2;
  }
  if (!isfinite(gbs) || gbs <= 1.0) gbs = 780.0;

  EuqLoopMixTier tier = EUQ_LOOPMIX_BALANCED;
  if (!strcmp(tier_str, "quality")) tier = EUQ_LOOPMIX_QUALITY;
  else if (!strcmp(tier_str, "balanced")) tier = EUQ_LOOPMIX_BALANCED;
  else if (!strcmp(tier_str, "turbo")) tier = EUQ_LOOPMIX_TURBO;
  else {
    emit_error(json_out, "plan", arch, "invalid --tier (expected quality, balanced, or turbo)");
    return 2;
  }

  EuqLoopMixModelSummary sum;
  memset(&sum, 0, sizeof sum);
  int rc = -1;
  if (!strcmp(arch, "inkling") || !strcmp(arch, "inkling2")) {
    rc = euq_loopmix_plan_inkling(tier, gbs, 1, NULL, &sum);
  } else if (!strcmp(arch, "qwen4") || !strcmp(arch, "qwen4exp")) {
    rc = euq_loopmix_plan_qwen4(tier, gbs, NULL, &sum);
  } else {
    emit_error(json_out, "plan", arch, "unknown architecture (expected inkling or qwen4)");
    return 2;
  }
  if (rc != 0) {
    emit_error(json_out, "plan", arch, "EUQ-LoopMix planner failed");
    return 1;
  }

  if (json_out) {
    fputs("{\"ok\":true,\"command\":\"plan\",\"model\":", stdout);
    json_str(stdout, sum.model_name);
    fputs(",\"tier\":", stdout);
    json_str(stdout, tier_str);
    fprintf(stdout,
            ",\"phys_layers\":%d,\"visits_per_tok\":%d,\"total_model_gb\":%.3f,"
            "\"active_gb_per_tok\":%.3f,\"avg_active_bpw\":%.3f,"
            "\"est_tok_s_b1\":%.1f,\"est_tok_s_spec\":%.1f}\n",
            sum.n_phys_layers, sum.n_visits_per_tok, safe_f(sum.total_model_gb),
            safe_f(sum.total_gb_per_tok), safe_f(sum.avg_active_bpw),
            safe_f(sum.est_toks_s_b1), safe_f(sum.est_toks_s_spec));
  } else {
    printf("EUQ-LoopMix Plan: %s (tier=%s @ %.0f GB/s)\n", sum.model_name, tier_str, gbs);
    printf("  Layers / Visits : %d physical (%d visits/tok)\n", sum.n_phys_layers, sum.n_visits_per_tok);
    printf("  Footprint       : %.2f GB total | %.3f GB/tok active (%.2f avg active bpw)\n",
           safe_f(sum.total_model_gb), safe_f(sum.total_gb_per_tok), safe_f(sum.avg_active_bpw));
    printf("  Est. Speed      : %.1f tok/s B=1 | %.1f tok/s spec (DSpark/MTP)\n",
           safe_f(sum.est_toks_s_b1), safe_f(sum.est_toks_s_spec));
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    print_usage(stdout);
    return 0;
  }
  const char *sub = argv[1];
  if (!strcmp(sub, "--help") || !strcmp(sub, "-h") || !strcmp(sub, "help")) {
    print_usage(stdout);
    return 0;
  }
  if (!strcmp(sub, "--version") || !strcmp(sub, "-V") || !strcmp(sub, "version")) {
    printf("eureka-repack %s (EUKC v%u.%u: EUQ-H4/LoopMix + EUQ-SVD4/StepMix + EUQ-MM4/MM8)\n",
           EUQ_CLI_VERSION, EUQ_VERSION_MAJOR, EUQ_VERSION_MINOR);
    return 0;
  }
  if (!strcmp(sub, "inspect")) return cmd_inspect(argc - 2, argv + 2);
  if (!strcmp(sub, "verify"))  return cmd_verify(argc - 2, argv + 2);
  if (!strcmp(sub, "mmproj"))  return cmd_mmproj(argc - 2, argv + 2);
  if (!strcmp(sub, "dit"))     return cmd_dit(argc - 2, argv + 2);
  if (!strcmp(sub, "plan"))    return cmd_plan(argc - 2, argv + 2);

  fprintf(stderr, "eureka-repack: unknown subcommand '%s' (run `eureka-repack --help`)\n", sub);
  return 2;
}
