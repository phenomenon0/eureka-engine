// /var/tmp/rtx3090-gemma4-race/eureka_race.c
// Records exact per-token wall-clock arrival timestamps (ms) for Eureka Plain M=1
// and Eureka 4-Layer KV-Borrowing MTP on identical prompts & RTX 3090.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "llb_gemma4_mtp.h"

#define N_PROMPTS 3
#define MAX_GEN   960

static const char* k_names[N_PROMPTS] = { "math", "json", "code" };
static const int   k_best_k[N_PROMPTS] = { 6, 4, 4 };

static const char* k_prompts[N_PROMPTS] = {
  "Derive the closed-form solution to the linear recurrence a_n = 5*a_{n-1} - 6*a_{n-2} "
  "with initial conditions a_0 = 2 and a_1 = 5. Prove the formula by mathematical induction, "
  "verify it for n = 0, 1, 2, 3, 4, 5, and compute a_10 and the partial sum S_10 = sum_{k=0}^{10} a_k step by step.",

  "Output a strictly valid JSON array of 12 major world cities (Paris, Tokyo, London, New York, "
  "Lagos, Seoul, Berlin, Sydney, Toronto, Singapore, Sao Paulo, Cairo). Each object must have exact keys: "
  "name, country, continent, population_millions, latitude, longitude, timezone, and top_landmarks (an array of 3 strings). "
  "Do not include markdown fences or any commentary outside the JSON.",

  "Write a clean, self-contained C11 implementation of a fixed-capacity LRU cache using a doubly-linked list "
  "and an open-addressing hash table supporting O(1) lru_get and lru_put operations. "
  "Include structs, helper functions, eviction logic, memory cleanup, and a main() test suite verifying edge cases."
};

static int encode_prompt(const G4Runtime* rt, const char* user_text, int32_t* out, int cap) {
  int n = 0;
  out[n++] = rt->meta.hp.bos_token_id;
  n += g4_tok_encode_ex(&rt->meta.tok, "<|turn>user\n", 0, 1, out + n, cap - n);
  n += g4_tok_encode_ex(&rt->meta.tok, user_text, 0, 0, out + n, cap - n);
  n += g4_tok_encode_ex(&rt->meta.tok, "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", 0, 1, out + n, cap - n);
  return n;
}

static int is_stop_tok(const G4Runtime* rt, int32_t tok) {
  if (tok == rt->meta.hp.eos_token_id) return 1;
  char piece[64];
  int len = g4_tok_piece(&rt->meta.tok, tok, piece, sizeof piece, 0);
  if (len > 0 && len < 64) {
    piece[len] = 0;
    if (strcmp(piece, "<turn|>") == 0 || strcmp(piece, "<eos>") == 0) return 1;
  }
  return 0;
}

static void write_json_str(FILE* f, const char* s) {
  fputc('"', f);
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"') fputs("\\\"", f);
    else if (c == '\\') fputs("\\\\", f);
    else if (c == '\n') fputs("\\n", f);
    else if (c == '\r') fputs("\\r", f);
    else if (c == '\t') fputs("\\t", f);
    else if (c >= 0x20 && c < 0x7f) fputc(c, f);
  }
  fputc('"', f);
}

int main(int argc, char** argv) {
  const char* gguf_path = (argc > 1) ? argv[1] : "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf";
  const char* st_path   = (argc > 2) ? argv[2] : "/var/tmp/gemma4-assistant/model.safetensors";
  const char* out_path  = (argc > 3) ? argv[3] : "/var/tmp/rtx3090-gemma4-race/eureka_timestamps.json";

  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof *rt);
  char err[256] = {0};
  // fold=1, ctx_cap=4096, exact_mode=0, graph_disabled=0, bp3_disabled=1
  if (!rt || g4_rt_init_ex(rt, gguf_path, 4096, 0, 0, 1, 1, err, sizeof err) != 0) {
    fprintf(stderr, "g4_rt_init_ex failed: %s\n", err);
    return 1;
  }
  G4MtpRuntime* mtp = (G4MtpRuntime*)calloc(1, sizeof *mtp);
  if (!mtp || g4_mtp_init(mtp, rt, st_path, G4_MTP_QUANT_Q8_ALL, 0, err, sizeof err) != 0) {
    fprintf(stderr, "g4_mtp_init failed: %s\n", err);
    return 1;
  }

  // Warmup CUDA graphs (K=4 and K=6 + plain M=1)
  int32_t wids[256];
  int wn = encode_prompt(rt, k_prompts[0], wids, 256);
  {
    int32_t tok = 0, nxt = 0;
    g4_rt_reset_checked(rt);
    g4_prefill_ids(rt, wids, wn, &tok, NULL);
    for (int i = 0; i < 8; i++) { g4_forward_chunk(rt, &tok, 1, &nxt, NULL); tok = nxt; }
    for (int ki = 0; ki < 2; ki++) {
      int wk = (ki == 0) ? 4 : 6;
      int32_t anchor = 0, stoks[8];
      G4MtpStepStats st;
      g4_rt_reset_checked(rt);
      g4_mtp_prefill(mtp, rt, wids, wn, &anchor);
      for (int i = 0; i < 4; i++) g4_mtp_step(mtp, rt, wk, &anchor, stoks, &st);
    }
    cuStreamSynchronize(rt->gc.stream);
  }

  FILE* fp = fopen(out_path, "w");
  if (!fp) { perror("fopen"); return 1; }
  fprintf(fp, "{\n  \"gpu\": \"NVIDIA GeForce RTX 3090\",\n  \"model\": \"gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf\",\n  \"prompts\": {\n");

  for (int p = 0; p < N_PROMPTS; p++) {
    int32_t pids[512];
    int pn = encode_prompt(rt, k_prompts[p], pids, 512);
    int K = k_best_k[p];

    // --- 1. Eureka Plain M=1 ---
    double plain_ts[MAX_GEN];
    int32_t plain_toks[MAX_GEN];
    int plain_n = 0;
    double plain_ttft = 0.0, plain_total = 0.0;
    {
      g4_rt_reset_checked(rt);
      int32_t tok = 0;
      double t_start = g4_now_ms();
      g4_prefill_ids(rt, pids, pn, &tok, NULL);
      double t_first = g4_now_ms() - t_start;
      plain_ttft = t_first;
      plain_toks[plain_n] = tok;
      plain_ts[plain_n] = t_first;
      plain_n++;
      while (plain_n < MAX_GEN && !is_stop_tok(rt, tok)) {
        int32_t nxt = 0;
        g4_forward_chunk(rt, &tok, 1, &nxt, NULL);
        double now = g4_now_ms() - t_start;
        plain_toks[plain_n] = nxt;
        plain_ts[plain_n] = now;
        plain_n++;
        tok = nxt;
      }
      plain_total = g4_now_ms() - t_start;
    }

    // --- 2. Eureka MTP (K=k_best_k[p], q8_all, 0 B extra KV) ---
    double mtp_ts[MAX_GEN];
    int32_t mtp_toks[MAX_GEN];
    int mtp_n = 0;
    double mtp_ttft = 0.0, mtp_total = 0.0;
    int mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
    {
      g4_rt_reset_checked(rt);
      int32_t anchor = 0;
      double t_start = g4_now_ms();
      g4_mtp_prefill(mtp, rt, pids, pn, &anchor);
      double t_first = g4_now_ms() - t_start;
      mtp_ttft = t_first;
      mtp_toks[mtp_n] = anchor;
      mtp_ts[mtp_n] = t_first;
      mtp_n++;
      int stopped = is_stop_tok(rt, anchor);
      while (mtp_n < MAX_GEN && !stopped) {
        int32_t stoks[8];
        G4MtpStepStats st;
        if (g4_mtp_step(mtp, rt, K, &anchor, stoks, &st) != 0) break;
        double now = g4_now_ms() - t_start;
        mtp_rounds++;
        mtp_drafted += st.drafted;
        mtp_accepted += st.accepted;
        for (int j = 0; j < st.emitted && mtp_n < MAX_GEN; j++) {
          mtp_toks[mtp_n] = stoks[j];
          mtp_ts[mtp_n] = now;
          mtp_n++;
          if (is_stop_tok(rt, stoks[j])) { stopped = 1; break; }
        }
      }
      mtp_total = g4_now_ms() - t_start;
    }

    // Decode preview text of MTP output (first 400 chars)
    char preview[512];
    int plen = 0;
    for (int i = 0; i < mtp_n && plen < 420; i++) {
      char pc[64];
      int l = g4_tok_piece(&rt->meta.tok, mtp_toks[i], pc, sizeof pc, 0);
      if (l > 0 && plen + l < 500) { memcpy(preview + plen, pc, (size_t)l); plen += l; }
    }
    preview[plen] = 0;

    double plain_decode_s = (plain_total - plain_ttft) * 1e-3;
    double mtp_decode_s   = (mtp_total - mtp_ttft) * 1e-3;
    double plain_tps = (plain_n > 1 && plain_decode_s > 0) ? (double)(plain_n - 1) / plain_decode_s : 0.0;
    double mtp_tps   = (mtp_n > 1 && mtp_decode_s > 0) ? (double)(mtp_n - 1) / mtp_decode_s : 0.0;

    printf("[%s] prompt_tok=%d | plain: %d tok in %.2fs (ttft=%.0fms, decode=%.1f tok/s) | MTP(K=%d): %d tok in %.2fs (ttft=%.0fms, decode=%.1f tok/s, acc=%.1f%%, %.2fx)\n",
           k_names[p], pn, plain_n, plain_total*1e-3, plain_ttft, plain_tps,
           K, mtp_n, mtp_total*1e-3, mtp_ttft, mtp_tps,
           mtp_drafted ? 100.0*(double)mtp_accepted/(double)mtp_drafted : 0.0,
           plain_tps > 0 ? mtp_tps / plain_tps : 0.0);

    fprintf(fp, "    \"%s\": {\n", k_names[p]);
    fprintf(fp, "      \"prompt\": "); write_json_str(fp, k_prompts[p]); fprintf(fp, ",\n");
    fprintf(fp, "      \"prompt_tokens\": %d,\n", pn);
    fprintf(fp, "      \"K\": %d,\n", K);
    fprintf(fp, "      \"preview\": "); write_json_str(fp, preview); fprintf(fp, ",\n");
    fprintf(fp, "      \"plain\": {\n");
    fprintf(fp, "        \"n_tokens\": %d, \"ttft_ms\": %.2f, \"total_ms\": %.2f, \"decode_tok_s\": %.2f, \"e2e_tok_s\": %.2f,\n",
            plain_n, plain_ttft, plain_total, plain_tps, plain_total > 0 ? (double)plain_n/(plain_total*1e-3) : 0.0);
    fprintf(fp, "        \"timestamps_ms\": [");
    for (int i = 0; i < plain_n; i++) fprintf(fp, "%s%.2f", i ? "," : "", plain_ts[i]);
    fprintf(fp, "]\n      },\n");
    fprintf(fp, "      \"mtp\": {\n");
    fprintf(fp, "        \"n_tokens\": %d, \"ttft_ms\": %.2f, \"total_ms\": %.2f, \"decode_tok_s\": %.2f, \"e2e_tok_s\": %.2f, \"rounds\": %d, \"accept_pct\": %.2f,\n",
            mtp_n, mtp_ttft, mtp_total, mtp_tps, mtp_total > 0 ? (double)mtp_n/(mtp_total*1e-3) : 0.0,
            mtp_rounds, mtp_drafted ? 100.0*(double)mtp_accepted/(double)mtp_drafted : 0.0);
    fprintf(fp, "        \"timestamps_ms\": [");
    for (int i = 0; i < mtp_n; i++) fprintf(fp, "%s%.2f", i ? "," : "", mtp_ts[i]);
    fprintf(fp, "]\n      }\n    }%s\n", (p + 1 < N_PROMPTS) ? "," : "");
  }

  fprintf(fp, "  }\n}\n");
  fclose(fp);
  g4_mtp_free(mtp, rt); free(mtp);
  g4_rt_free(rt); free(rt);
  return 0;
}
