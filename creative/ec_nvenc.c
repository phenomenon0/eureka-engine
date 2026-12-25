// ec_nvenc.c — Zero-Intermediate-File Hardware NVENC / libx264 MP4 + Stereo Audio Muxer

#define _POSIX_C_SOURCE 200809L
#include "ec_nvenc.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

struct ec_mp4_writer {
#ifdef _WIN32
  FILE  *pipe_fp;
#else
  pid_t  pid;
  int    stdin_fd;
#endif
  size_t frame_bytes;
  int    frames_written;
};

static int nvenc_is_safe_path(const char *s) {
  return (s && s[0] != '\0' && s[0] != '-') ? 1 : 0;
}

static int nvenc_is_safe_codec(const char *s) {
  if (!s || !s[0]) return 0;
  size_t n = 0;
  for (const char *p = s; *p; p++) {
    char c = *p;
    int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
             (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!ok || ++n > 63) return 0;
  }
  return 1;
}

#ifdef _WIN32
static int nvenc_is_safe_win_path(const char *s) {
  if (!s || !s[0]) return 0;
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    if (*p < 0x20u || strchr("\"&|;<>^%!`$()", (char)*p)) return 0;
  }
  return 1;
}
#endif

static int probe_encoder_works(const char *enc) {
  if (!nvenc_is_safe_codec(enc)) return 0;
  char cmd[320];
#ifdef _WIN32
  snprintf(cmd, sizeof cmd,
           "ffmpeg -hide_banner -loglevel error -f lavfi -i color=black:s=256x256:r=16 -frames:v 1 "
           "-c:v %s -pix_fmt yuv420p -f null NUL >NUL 2>&1", enc);
  FILE *p = _popen(cmd, "r");
  if (!p) return 0;
  return _pclose(p) == 0 ? 1 : 0;
#else
  snprintf(cmd, sizeof cmd,
           "ffmpeg -hide_banner -loglevel error -f lavfi -i color=black:s=256x256:r=16 -frames:v 1 "
           "-c:v %s -pix_fmt yuv420p -f null - >/dev/null 2>&1", enc);
  FILE *p = popen(cmd, "r");
  if (!p) return 0;
  int st = pclose(p);
  return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 1 : 0;
#endif
}

static int has_nvenc(void) {
  static int cached = -1;
  if (cached >= 0) return cached;
  cached = probe_encoder_works("h264_nvenc");
  return cached;
}

static int has_videotoolbox(void) {
#ifdef __APPLE__
  static int cached = -1;
  if (cached >= 0) return cached;
  cached = probe_encoder_works("h264_videotoolbox");
  return cached;
#else
  return 0;
#endif
}

static const char *select_video_codec(int prefer_nvenc) {
  const char *want = getenv("EC_VIDEO_CODEC");
  if (want && want[0]) {
    if (!strcmp(want, "av1") || !strcmp(want, "av1_nvenc")) {
      static int av1_hw = -1;
      if (av1_hw < 0) av1_hw = probe_encoder_works("av1_nvenc");
      if (av1_hw) return "av1_nvenc";
      static int svt = -1;
      if (svt < 0) svt = probe_encoder_works("libsvtav1");
      if (svt) return "libsvtav1";
    } else if (!strcmp(want, "hevc") || !strcmp(want, "hevc_nvenc") || !strcmp(want, "hevc_videotoolbox")) {
#ifdef __APPLE__
      static int vt_hevc = -1;
      if (vt_hevc < 0) vt_hevc = probe_encoder_works("hevc_videotoolbox");
      if (vt_hevc) return "hevc_videotoolbox";
#endif
      static int hevc_hw = -1;
      if (hevc_hw < 0) hevc_hw = probe_encoder_works("hevc_nvenc");
      if (hevc_hw) return "hevc_nvenc";
    } else if (!strcmp(want, "h264_videotoolbox") || !strcmp(want, "h264_amf") || !strcmp(want, "h264_qsv")) {
      if (probe_encoder_works(want)) return want;
    }
  }
  if (prefer_nvenc) {
    if (has_videotoolbox()) return "h264_videotoolbox";
    if (has_nvenc()) return "h264_nvenc";
  }
  return "libx264";
}

static ec_mp4_writer_t *spawn_ffmpeg(
    const char *out_mp4, const char *audio_wav,
    uint32_t w, uint32_t h, uint32_t fps, const char *vcodec) {
#ifdef _WIN32
  if (!nvenc_is_safe_codec(vcodec) || !nvenc_is_safe_win_path(out_mp4)) return NULL;
  if (audio_wav && audio_wav[0] && !nvenc_is_safe_win_path(audio_wav)) return NULL;
  char cmd[2048];
  char audio_in[512] = "";
  char audio_enc[128] = "";
  if (audio_wav && audio_wav[0]) {
    int an = snprintf(audio_in, sizeof audio_in, "-i \"%s\" ", audio_wav);
    if (an < 0 || (size_t)an >= sizeof audio_in) return NULL;
    snprintf(audio_enc, sizeof audio_enc, "-af apad -c:a aac -b:a 256k -shortest ");
  }
  const char *vopts = (!strcmp(vcodec, "h264_nvenc") || !strcmp(vcodec, "hevc_nvenc") || !strcmp(vcodec, "av1_nvenc"))
    ? "-preset p5 -tune hq -rc vbr -cq 19 -spatial-aq 1 -aq-strength 8 -temporal-aq 1 -rc-lookahead 12"
    : (!strcmp(vcodec, "libsvtav1") ? "-preset 8 -crf 24" : "-preset fast -crf 18");
  int cn = snprintf(cmd, sizeof cmd,
           "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %ux%u -r %u -i pipe:0 "
           "%s-c:v %s %s -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 "
           "%s-movflags +faststart \"%s\" >NUL 2>&1",
           w, h, fps, audio_in, vcodec, vopts, audio_enc, out_mp4);
  if (cn < 0 || (size_t)cn >= sizeof cmd) return NULL;
  FILE *fp = _popen(cmd, "wb");
  if (!fp) return NULL;
  ec_mp4_writer_t *wr = (ec_mp4_writer_t *)calloc(1, sizeof *wr);
  if (!wr) { _pclose(fp); return NULL; }
  wr->pipe_fp = fp;
  wr->frame_bytes = (size_t)w * h * 3u;
  return wr;
#else
  int pipefd[2];
  if (pipe(pipefd) != 0) return NULL;

  pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]); close(pipefd[1]);
    return NULL;
  }
  if (pid == 0) {
    dup2(pipefd[0], STDIN_FILENO);
    close(pipefd[0]); close(pipefd[1]);
    // Redirect ffmpeg stdout/stderr to /dev/null to keep server logs clean
    FILE *dn = fopen("/dev/null", "wb");
    if (dn) { dup2(fileno(dn), STDOUT_FILENO); dup2(fileno(dn), STDERR_FILENO); fclose(dn); }

    char size_arg[32], fps_arg[16];
    snprintf(size_arg, sizeof size_arg, "%ux%u", w, h);
    snprintf(fps_arg, sizeof fps_arg, "%u", fps);

    const char *argv[64];
    int ac = 0;
    argv[ac++] = "ffmpeg";
    argv[ac++] = "-y";
    argv[ac++] = "-loglevel"; argv[ac++] = "error";
    argv[ac++] = "-f";        argv[ac++] = "rawvideo";
    argv[ac++] = "-pix_fmt";  argv[ac++] = "rgb24";
    argv[ac++] = "-s";        argv[ac++] = size_arg;
    argv[ac++] = "-r";        argv[ac++] = fps_arg;
    argv[ac++] = "-i";        argv[ac++] = "pipe:0";
    if (audio_wav && audio_wav[0]) {
      argv[ac++] = "-i"; argv[ac++] = audio_wav;
    }
    argv[ac++] = "-c:v"; argv[ac++] = vcodec;
    if (!strcmp(vcodec, "h264_nvenc") || !strcmp(vcodec, "hevc_nvenc") || !strcmp(vcodec, "av1_nvenc")) {
      // Ampere/Ada NVENC psycho-visual HQ tuning: true uncapped VBR (-b:v 0 -cq 16) + Spatial/Temporal AQ!
      argv[ac++] = "-preset";      argv[ac++] = "p5";
      argv[ac++] = "-tune";        argv[ac++] = "hq";
      argv[ac++] = "-rc";          argv[ac++] = "vbr";
      argv[ac++] = "-cq";          argv[ac++] = "16";
      argv[ac++] = "-b:v";         argv[ac++] = "0";
      argv[ac++] = "-spatial-aq";  argv[ac++] = "1";
      argv[ac++] = "-aq-strength"; argv[ac++] = "8";
      argv[ac++] = "-temporal-aq"; argv[ac++] = "1";
      argv[ac++] = "-rc-lookahead";argv[ac++] = "12";
    } else if (!strcmp(vcodec, "h264_videotoolbox") || !strcmp(vcodec, "hevc_videotoolbox")) {
      // Apple Silicon Media Engine hardware encoder (M1/M2/M3/M4)
      argv[ac++] = "-q:v"; argv[ac++] = "72";
    } else if (!strcmp(vcodec, "libsvtav1")) {
      argv[ac++] = "-preset"; argv[ac++] = "8";
      argv[ac++] = "-crf";    argv[ac++] = "22";
    } else {
      argv[ac++] = "-preset"; argv[ac++] = "fast";
      argv[ac++] = "-crf";    argv[ac++] = "16";
    }
    // Critical color-science fix: convert RGB24 -> YUV420p using true BT.709 matrix (never legacy BT.601!)
    argv[ac++] = "-vf";              argv[ac++] = "scale=out_color_matrix=bt709:out_range=tv";
    argv[ac++] = "-pix_fmt";         argv[ac++] = "yuv420p";
    argv[ac++] = "-color_range";     argv[ac++] = "tv";
    argv[ac++] = "-colorspace";      argv[ac++] = "bt709";
    argv[ac++] = "-color_primaries"; argv[ac++] = "bt709";
    argv[ac++] = "-color_trc";       argv[ac++] = "bt709";
    if (audio_wav && audio_wav[0]) {
      argv[ac++] = "-af";  argv[ac++] = "apad";
      argv[ac++] = "-c:a"; argv[ac++] = "aac";
      argv[ac++] = "-b:a"; argv[ac++] = "256k";
      argv[ac++] = "-shortest";
    }
    argv[ac++] = "-movflags"; argv[ac++] = "+faststart";
    argv[ac++] = out_mp4;
    argv[ac] = NULL;

    execvp("ffmpeg", (char *const *)argv);
    _exit(127);
  }

  close(pipefd[0]);
  ec_mp4_writer_t *wr = (ec_mp4_writer_t *)calloc(1, sizeof *wr);
  if (!wr) { close(pipefd[1]); while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {} return NULL; }
  wr->pid = pid;
  wr->stdin_fd = pipefd[1];
  wr->frame_bytes = (size_t)w * (size_t)h * 3u;
  return wr;
#endif
}

ec_mp4_writer_t *ec_mp4_open(
    const char *out_mp4_path, const char *audio_wav_path,
    uint32_t width, uint32_t height, uint32_t fps, int prefer_nvenc,
    char *encoder_used, size_t enc_cap) {
  if (!nvenc_is_safe_path(out_mp4_path) ||
      (audio_wav_path && audio_wav_path[0] && !nvenc_is_safe_path(audio_wav_path)) ||
      width < 16u || height < 16u || width > 16384u || height > 16384u ||
      (width & 1u) || (height & 1u)) return NULL;
  uint32_t safe_fps = fps ? (fps > 240u ? 240u : fps) : 24u;
  const char *vcodec = select_video_codec(prefer_nvenc);
  ec_mp4_writer_t *wr = spawn_ffmpeg(out_mp4_path, audio_wav_path, width, height, safe_fps, vcodec);
  if (wr && encoder_used && enc_cap > 0) snprintf(encoder_used, enc_cap, "%s", vcodec);
  return wr;
}

int ec_mp4_write_rgb24(ec_mp4_writer_t *w, const uint8_t *rgb, size_t nbytes) {
  if (!w || !rgb || nbytes != w->frame_bytes) return -1;
#ifdef _WIN32
  if (!w->pipe_fp) return -1;
  if (fwrite(rgb, 1, nbytes, w->pipe_fp) != nbytes) return -1;
#else
  if (w->stdin_fd < 0) return -1;
  size_t off = 0;
  while (off < nbytes) {
    ssize_t n;
    do { n = write(w->stdin_fd, rgb + off, nbytes - off); } while (n < 0 && errno == EINTR);
    if (n <= 0) return -1;
    off += (size_t)n;
  }
#endif
  w->frames_written++;
  return 0;
}

int ec_mp4_close(ec_mp4_writer_t *w) {
  if (!w) return -1;
#ifdef _WIN32
  int st = w->pipe_fp ? _pclose(w->pipe_fp) : -1;
  int ok = (st == 0 && w->frames_written > 0) ? 0 : -1;
#else
  if (w->stdin_fd >= 0) close(w->stdin_fd);
  int status = 0;
  while (waitpid(w->pid, &status, 0) < 0 && errno == EINTR) {}
  int ok = (WIFEXITED(status) && WEXITSTATUS(status) == 0 && w->frames_written > 0) ? 0 : -1;
#endif
  free(w);
  return ok;
}
