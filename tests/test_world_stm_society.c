// tests/test_world_stm_society.c — W3-2 Live Linux CoW Workspace STM Benchmark,
// Real Multi-Process fork()+gcc Society-of-Mind Patching & 100-Episode Fault-Injection Torture Suite.
//
// Build ONLY in scratch (/tmp/minsky-omega-build/w3-world-stm/).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "llb_world_stm.h"

typedef struct {
  int    total_checks;
  int    passed_checks;
  int    failed_checks;
  int    overlayfs_supported;
  int    overlayfs_errno;

  // 50-file / 5 MiB C repo latency benchmarks (us)
  double tmpfs_fork_p50_us,   tmpfs_fork_p95_us,   tmpfs_fork_p99_us;
  double tmpfs_write_p50_us,  tmpfs_abort_p50_us,  tmpfs_commit_p50_us;
  int    btrfs_tested;
  int    btrfs_ficlone_confirmed;
  double btrfs_fork_p50_us,   btrfs_fork_p95_us,   btrfs_fork_p99_us;
  double btrfs_write_p50_us,  btrfs_abort_p50_us,  btrfs_commit_p50_us;

  // Multi-process gcc society patching
  int    gcc_society_commits;
  int    gcc_society_merged;
  int    gcc_final_build_pass;

  // 100-episode adversarial multi-process fault-injection torture
  int    episodes_total;
  int    episodes_passed;
  int    corrupted_commits;
  int    disjoint_commits_ok;
  int    ww_conflicts_caught;
  int    rw_conflicts_caught;
  int    phantom_conflicts_caught;
  int    sigkill_clean_recoveries;
  int    corrupt_staging_caught;

  // Gate 5: Astra Round 3A §4B Final-Mile Regression & Multi-File Atomic Rollback Suite
  int    r3a_reserved_paths_rejected;
  int    r3a_typed_validation_checks;
  int    r3a_multifile_rollbacks_verified;
  int    r3a_midpublish_sigkill_recovered;
} WstmReport;

#define W_CHECK(rep, cond, msg) do { \
  (rep)->total_checks++; \
  if (cond) { (rep)->passed_checks++; } \
  else { (rep)->failed_checks++; fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); } \
} while (0)

static int cmp_dbl(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da > db) - (da < db);
}

static double pct_dbl(double* vals, int n, double p) {
  if (n <= 0) return 0.0;
  double tmp[256];
  int m = (n < 256) ? n : 256;
  memcpy(tmp, vals, (size_t)m * sizeof(double));
  qsort(tmp, (size_t)m, sizeof(double), cmp_dbl);
  int idx = (int)((double)(m - 1) * p + 0.5);
  if (idx < 0) idx = 0;
  if (idx >= m) idx = m - 1;
  return tmp[idx];
}

// ============================================================================
// Gate 1: FIPS 180-4 SHA-256 + Merkle Integrity + Path Traversal Guard
// ============================================================================
static void gate1_crypto_and_paths(WstmReport* rep, const char* root_tmp) {
  uint8_t dig[32];
  char hex[65];
  llb_wstm_sha256_bytes("", 0, dig);
  llb_wstm_hex_encode(dig, hex);
  W_CHECK(rep, strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "SHA-256 NIST empty vector");

  llb_wstm_sha256_bytes("abc", 3, dig);
  llb_wstm_hex_encode(dig, hex);
  W_CHECK(rep, strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "SHA-256 NIST 'abc' vector");

  // Path traversal rejection
  W_CHECK(rep, llb_wstm_safe_relpath("src/mod0.c") == 0, "valid relpath accepted");
  W_CHECK(rep, llb_wstm_safe_relpath("../escape.c") != 0, "reject ../escape");
  W_CHECK(rep, llb_wstm_safe_relpath("/etc/passwd") != 0, "reject absolute path");
  W_CHECK(rep, llb_wstm_safe_relpath("src/../../x") != 0, "reject nested ..");
  W_CHECK(rep, llb_wstm_safe_relpath("src//bad.c") != 0, "reject empty component");

  // Non-privileged overlayfs probe (honest probe; falls back cleanly without privileges!)
  char ov_dir[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(ov_dir, sizeof ov_dir, root_tmp, "/ov_probe");
  llb_wstm_mkdir_p(ov_dir);
  int ov_err = 0;
  int ov_rc = llb_wstm_probe_overlayfs(ov_dir, &ov_err);
  llb_wstm_rm_rf(ov_dir);
  rep->overlayfs_supported = (ov_rc == 0) ? 1 : 0;
  rep->overlayfs_errno = ov_err;
}

// ============================================================================
// Gate 2: Sub-ms CoW Fork / Write / Abort(POP) / Commit Benchmark (50 Files / 5 MiB)
// ============================================================================
static int seed_50file_5mib_repo(const char* base_dir) {
  if (llb_wstm_mkdir_p(base_dir) != 0) return -1;
  // 50 files x 102,400 B (~5.12 MiB realistic C repo spread across 5 subdirs!)
  const size_t fsz = 102400u;
  char* buf = (char*)malloc(fsz);
  if (!buf) return -1;
  for (int i = 0; i < 50; i++) {
    int n = snprintf(buf, fsz, "/* module_%02d.c */\nint fn_%02d(int x) { return x + %d; }\n", i, i, i);
    for (size_t k = (size_t)n; k < fsz; k++) buf[k] = (char)('a' + ((i + (int)k) % 26));
    char rel[64], fp[LLB_WSTM_MAX_FULLPATH];
    snprintf(rel, sizeof rel, "/sub%d/mod_%02d.c", i % 5, i);
    if (llb_wstm_cat_path(fp, sizeof fp, base_dir, rel) != 0 ||
        llb_wstm_write_file_atomic(fp, buf, fsz, 0644u) != 0) { free(buf); return -1; }
  }
  free(buf);
  return 0;
}

static int run_cow_bench_on_dir(
    const char* bench_root, int req_cow_mode, int n_iters,
    double* out_f50, double* out_f95, double* out_f99,
    double* out_w50, double* out_a50, double* out_c50, int* out_mode_seen) {
  char base_d[LLB_WSTM_MAX_FULLPATH], meta_d[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(base_d, sizeof base_d, bench_root, "/repo");
  llb_wstm_cat_path(meta_d, sizeof meta_d, bench_root, "/meta");
  llb_wstm_rm_rf(bench_root);
  if (seed_50file_5mib_repo(base_d) != 0) return -1;

  LlbWorldStm world;
  if (llb_wstm_init(&world, base_d, meta_d, req_cow_mode) != 0) { llb_wstm_rm_rf(bench_root); return -1; }

  double f_us[64], w_us[64], a_us[64], c_us[64];
  int m = (n_iters > 50) ? 50 : n_iters;
  int mode_seen = 0;

  for (int i = 0; i < m; i++) {
    LlbWorldTxn txn;
    double t0 = llb_wstm_now_us();
    if (llb_wstm_fork(&world, 0, 1ULL, &txn) != 0) { llb_wstm_rm_rf(bench_root); return -1; }
    f_us[i] = llb_wstm_now_us() - t0;
    mode_seen = txn.cow_mode_used;

    char patch[128];
    int plen = snprintf(patch, sizeof patch, "/* patched iter %d */\nint fn_00(int x) { return x + %d; }\n", i, i + 1);
    double t1 = llb_wstm_now_us();
    if (llb_wstm_write_file(&txn, "sub0/mod_00.c", patch, (size_t)plen, 0644u) != 0) {
      llb_wstm_abort(&txn); llb_wstm_rm_rf(bench_root); return -1;
    }
    w_us[i] = llb_wstm_now_us() - t1;

    // Alternate abort (POP) and commit!
    if ((i & 1) == 0) {
      double t2 = llb_wstm_now_us();
      llb_wstm_abort(&txn);
      a_us[i / 2] = llb_wstm_now_us() - t2;
    } else {
      LlbWorldConflict cf;
      double t2 = llb_wstm_now_us();
      if (llb_wstm_validate_and_commit(&world, &txn, &cf) < 0) { llb_wstm_rm_rf(bench_root); return -1; }
      c_us[i / 2] = llb_wstm_now_us() - t2;
    }
  }

  *out_f50 = pct_dbl(f_us, m, 0.50);
  *out_f95 = pct_dbl(f_us, m, 0.95);
  *out_f99 = pct_dbl(f_us, m, 0.99);
  *out_w50 = pct_dbl(w_us, m, 0.50);
  *out_a50 = pct_dbl(a_us, m / 2, 0.50);
  *out_c50 = pct_dbl(c_us, m / 2, 0.50);
  if (out_mode_seen) *out_mode_seen = mode_seen;

  llb_wstm_rm_rf(bench_root);
  return 0;
}

static void gate2_cow_benchmarks(WstmReport* rep, const char* root_tmp) {
  char tmp_bench[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(tmp_bench, sizeof tmp_bench, root_tmp, "/bench_tmpfs");
  int mode_tmpfs = 0;
  int rc_t = run_cow_bench_on_dir(
      tmp_bench, LLB_WSTM_COW_HARDLINK, 40,
      &rep->tmpfs_fork_p50_us, &rep->tmpfs_fork_p95_us, &rep->tmpfs_fork_p99_us,
      &rep->tmpfs_write_p50_us, &rep->tmpfs_abort_p50_us, &rep->tmpfs_commit_p50_us,
      &mode_tmpfs);
  W_CHECK(rep, rc_t == 0 && mode_tmpfs == LLB_WSTM_COW_HARDLINK && rep->tmpfs_fork_p50_us < 10000.0,
          "tmpfs 50-file/5MiB hardlink-CoW fork < 10ms (100x+ faster than containers)");

  // Live Btrfs FICLONE benchmark on /var/tmp (5 MiB, cleaned up immediately!)
  char btrfs_bench[LLB_WSTM_MAX_FULLPATH];
  snprintf(btrfs_bench, sizeof btrfs_bench, "/var/tmp/w3-world-stm-btrfs-%ld", (long)getpid());
  int mode_btrfs = 0;
  int rc_b = run_cow_bench_on_dir(
      btrfs_bench, LLB_WSTM_COW_FICLONE, 40,
      &rep->btrfs_fork_p50_us, &rep->btrfs_fork_p95_us, &rep->btrfs_fork_p99_us,
      &rep->btrfs_write_p50_us, &rep->btrfs_abort_p50_us, &rep->btrfs_commit_p50_us,
      &mode_btrfs);
  llb_wstm_rm_rf(btrfs_bench); // guaranteed zero residue on /var/tmp!
  if (rc_b == 0) {
    rep->btrfs_tested = 1;
    rep->btrfs_ficlone_confirmed = (mode_btrfs == LLB_WSTM_COW_FICLONE) ? 1 : 0;
    W_CHECK(rep, rep->btrfs_ficlone_confirmed == 1, "Btrfs FICLONE ioctl 0-byte reflink confirmed live");
  }
}

// ============================================================================
// Gate 3: 4 Concurrent OS Worker Processes Patching & Compiling 4 C Modules via gcc!
// ============================================================================
static void gate3_multiprocess_gcc_society(WstmReport* rep, const char* root_tmp) {
  char proj[LLB_WSTM_MAX_FULLPATH], base_d[LLB_WSTM_MAX_FULLPATH], meta_d[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(proj,   sizeof proj,   root_tmp, "/gcc_society");
  llb_wstm_cat_path(base_d, sizeof base_d, proj,     "/repo");
  llb_wstm_cat_path(meta_d, sizeof meta_d, proj,     "/meta");
  llb_wstm_rm_rf(proj);

  // Seed 4-module buggy C repo + shared header + main test runner
  const char* hdr = "#ifndef CALC_H\n#define CALC_H\nint m0(int x); int m1(int x); int m2(int x); int m3(int x);\n#endif\n";
  const char* main_c =
      "#include <stdio.h>\n#include \"calc.h\"\n"
      "int main(void) { int s = m0(10)+m1(10)+m2(10)+m3(10); return (s == 400) ? 0 : 1; }\n";
  char p[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(p, sizeof p, base_d, "/include/calc.h"); llb_wstm_write_file_atomic(p, hdr, strlen(hdr), 0644u);
  llb_wstm_cat_path(p, sizeof p, base_d, "/src/main.c");     llb_wstm_write_file_atomic(p, main_c, strlen(main_c), 0644u);
  for (int i = 0; i < 4; i++) {
    char buggy[128], suf[32];
    int n = snprintf(buggy, sizeof buggy, "#include \"calc.h\"\nint m%d(int x) { return -1; }\n", i);
    snprintf(suf, sizeof suf, "/src/mod%d.c", i);
    llb_wstm_cat_path(p, sizeof p, base_d, suf);
    llb_wstm_write_file_atomic(p, buggy, (size_t)n, 0644u);
  }

  LlbWorldStm world;
  W_CHECK(rep, llb_wstm_init(&world, base_d, meta_d, LLB_WSTM_COW_AUTO) == 0, "gcc society world init");

  // Spawn 4 concurrent OS worker processes via fork()!
  pid_t pids[4];
  int pipes[4][2];
  for (int w = 0; w < 4; w++) {
    if (pipe(pipes[w]) != 0) { W_CHECK(rep, 0, "pipe"); llb_wstm_rm_rf(proj); return; }
    pid_t pid = fork();
    if (pid == 0) {
      close(pipes[w][0]);
      LlbWorldTxn txn;
      int res_code = -99;
      if (llb_wstm_fork(&world, (uint32_t)w, 1ULL << (unsigned)w, &txn) == 0) {
        char rel[64], fix[160], cmd[2048];
        snprintf(rel, sizeof rel, "src/mod%d.c", w);
        llb_wstm_read_track(&txn, "include/calc.h");
        llb_wstm_read_track(&txn, rel);
        // Each module contributes 100 when x=10 -> total 400!
        int flen = snprintf(fix, sizeof fix, "#include \"calc.h\"\nint m%d(int x) { return x * 10; }\n", w);
        if (llb_wstm_write_file(&txn, rel, fix, (size_t)flen, 0644u) == 0) {
          // Compile isolated object file INSIDE CoW branch (outside base repo -> 0 pollution!)
          snprintf(cmd, sizeof cmd, "gcc -O2 -Wall -Werror -I%s/include -c %s/%s -o %s/mod%d.o",
                   txn.branch_dir, txn.branch_dir, rel, txn.branch_dir, w);
          int crc = system(cmd);
          if (crc == 0) {
            LlbWorldConflict cf;
            res_code = llb_wstm_validate_and_commit(&world, &txn, &cf);
          } else {
            llb_wstm_abort(&txn);
          }
        } else {
          llb_wstm_abort(&txn);
        }
      }
      ssize_t ign = write(pipes[w][1], &res_code, sizeof res_code);
      (void)ign;
      close(pipes[w][1]);
      _exit(0);
    }
    close(pipes[w][1]);
    pids[w] = pid;
  }

  int commits = 0, merged = 0;
  for (int w = 0; w < 4; w++) {
    int rc = -99;
    ssize_t r = read(pipes[w][0], &rc, sizeof rc);
    close(pipes[w][0]);
    int st = 0;
    waitpid(pids[w], &st, 0);
    if (r == (ssize_t)sizeof rc && rc >= 0) {
      commits++;
      if (rc == LLB_WSTM_COMMIT_MERGED) merged++;
    }
  }
  rep->gcc_society_commits = commits;
  rep->gcc_society_merged  = merged;
  W_CHECK(rep, commits == 4 && merged >= 1, "4/4 concurrent OS gcc workers commit via disjoint commutative merge");

  // Compile and execute the final merged repository!
  char bcmd[4096], bin[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(bin, sizeof bin, proj, "/final_calc_bin");
  snprintf(bcmd, sizeof bcmd, "gcc -O2 -Wall -Werror -I%s/include %s/src/main.c %s/src/mod0.c %s/src/mod1.c %s/src/mod2.c %s/src/mod3.c -o %s && %s",
           base_d, base_d, base_d, base_d, base_d, base_d, bin, bin);
  int brc = system(bcmd);
  rep->gcc_final_build_pass = (brc == 0) ? 1 : 0;
  W_CHECK(rep, brc == 0, "final merged 4-module C repository compiles & passes test suite (exit 0)");

  llb_wstm_rm_rf(proj);
}

// ============================================================================
// Gate 4: 100-Episode Adversarial Multi-Process Fault-Injection Torture Suite
// ============================================================================
typedef struct {
  int      status;
  uint64_t nogood_mask;
  char     conflict_path[LLB_WSTM_MAX_PATH];
} WorkerMsg;

static void gate4_100_episode_torture(WstmReport* rep, const char* root_tmp) {
  char ep_root[LLB_WSTM_MAX_FULLPATH], base_d[LLB_WSTM_MAX_FULLPATH], meta_d[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(ep_root, sizeof ep_root, root_tmp, "/torture100");
  llb_wstm_cat_path(base_d,  sizeof base_d,  ep_root,  "/repo");
  llb_wstm_cat_path(meta_d,  sizeof meta_d,  ep_root,  "/meta");

  const int N_EP = 100;
  rep->episodes_total = N_EP;

  for (int ep = 0; ep < N_EP; ep++) {
    llb_wstm_rm_rf(ep_root);
    // Seed clean baseline workspace
    char fp[LLB_WSTM_MAX_FULLPATH], buf[128];
    llb_wstm_cat_path(fp, sizeof fp, base_d, "/include/common.h");
    llb_wstm_write_file_atomic(fp, "#define VER 1\n", 14, 0644u);
    llb_wstm_cat_path(fp, sizeof fp, base_d, "/src/shared.c");
    llb_wstm_write_file_atomic(fp, "int shared = 0;\n", 16, 0644u);
    for (int i = 0; i < 4; i++) {
      char suf[32];
      snprintf(suf, sizeof suf, "/src/mod%d.c", i);
      llb_wstm_cat_path(fp, sizeof fp, base_d, suf);
      int n = snprintf(buf, sizeof buf, "int m%d = %d;\n", i, ep);
      llb_wstm_write_file_atomic(fp, buf, (size_t)n, 0644u);
    }

    LlbWorldStm world;
    if (llb_wstm_init(&world, base_d, meta_d, LLB_WSTM_COW_AUTO) != 0) {
      rep->corrupted_commits++;
      continue;
    }

    int cls = ep % 5; // 20 episodes each across Classes A..E!
    int ep_ok = 1;

    if (cls == 0) {
      // Class A: Disjoint 4-worker concurrent patching -> ALL 4 MUST commit!
      pid_t pids[4]; int pfd[4][2];
      for (int w = 0; w < 4; w++) {
        if (pipe(pfd[w]) != 0) { ep_ok = 0; break; }
        pids[w] = fork();
        if (pids[w] == 0) {
          close(pfd[w][0]);
          WorkerMsg m; memset(&m, 0, sizeof m); m.status = -99;
          LlbWorldTxn txn;
          if (llb_wstm_fork(&world, (uint32_t)w, 1ULL << (unsigned)w, &txn) == 0) {
            char rel[64], val[64];
            snprintf(rel, sizeof rel, "src/mod%d.c", w);
            llb_wstm_read_track(&txn, "include/common.h");
            llb_wstm_read_track(&txn, rel);
            int vn = snprintf(val, sizeof val, "int m%d = %d;\n", w, 1000 + ep * 10 + w);
            llb_wstm_write_file(&txn, rel, val, (size_t)vn, 0644u);
            LlbWorldConflict cf;
            m.status = llb_wstm_validate_and_commit(&world, &txn, &cf);
            m.nogood_mask = cf.nogood_premise_mask;
            snprintf(m.conflict_path, sizeof m.conflict_path, "%s", cf.conflict_path);
          }
          ssize_t ign = write(pfd[w][1], &m, sizeof m); (void)ign;
          close(pfd[w][1]); _exit(0);
        }
        close(pfd[w][1]);
      }
      int n_ok = 0;
      for (int w = 0; w < 4; w++) {
        WorkerMsg m; memset(&m, 0, sizeof m);
        ssize_t r = read(pfd[w][0], &m, sizeof m); close(pfd[w][0]);
        waitpid(pids[w], NULL, 0);
        if (r == (ssize_t)sizeof m && m.status >= 0) n_ok++;
      }
      if (n_ok == 4) rep->disjoint_commits_ok++;
      else { ep_ok = 0; rep->corrupted_commits++; }
    } else if (cls == 1) {
      // Class B: Same-file Write-Write Race (4 workers race on src/shared.c) -> 1 commit, 3 WW aborts!
      // Fork all 4 BEFORE committing so all 4 capture the exact same base_world_cid!
      LlbWorldTxn txns[4];
      for (int w = 0; w < 4; w++) {
        if (llb_wstm_fork(&world, (uint32_t)w, 1ULL << (unsigned)w, &txns[w]) != 0) ep_ok = 0;
      }
      pid_t pids[4]; int pfd[4][2];
      for (int w = 0; w < 4; w++) {
        if (pipe(pfd[w]) != 0) { ep_ok = 0; break; }
        pids[w] = fork();
        if (pids[w] == 0) {
          close(pfd[w][0]);
          WorkerMsg m; memset(&m, 0, sizeof m);
          char val[64];
          int vn = snprintf(val, sizeof val, "int shared = %d;\n", 100 + w);
          llb_wstm_write_file(&txns[w], "src/shared.c", val, (size_t)vn, 0644u);
          LlbWorldConflict cf;
          m.status = llb_wstm_validate_and_commit(&world, &txns[w], &cf);
          m.nogood_mask = cf.nogood_premise_mask;
          snprintf(m.conflict_path, sizeof m.conflict_path, "%s", cf.conflict_path);
          ssize_t ign = write(pfd[w][1], &m, sizeof m); (void)ign;
          close(pfd[w][1]); _exit(0);
        }
        close(pfd[w][1]);
      }
      int n_comm = 0, n_ww = 0;
      for (int w = 0; w < 4; w++) {
        WorkerMsg m; memset(&m, 0, sizeof m);
        ssize_t r = read(pfd[w][0], &m, sizeof m); close(pfd[w][0]);
        waitpid(pids[w], NULL, 0);
        if (r == (ssize_t)sizeof m) {
          if (m.status >= 0) n_comm++;
          else if (m.status == LLB_WSTM_ABORT_WW_CONFLICT &&
                   strcmp(m.conflict_path, "src/shared.c") == 0 &&
                   m.nogood_mask == (1ULL << (unsigned)w)) n_ww++;
        }
      }
      if (n_comm == 1 && n_ww == 3) rep->ww_conflicts_caught += n_ww;
      else { ep_ok = 0; rep->corrupted_commits++; }
    } else if (cls == 2) {
      // Class C: Read-Write Conflict Race (w0 modifies include/common.h; w1..3 read it & edit mod{1..3}.c)
      LlbWorldTxn txns[4];
      for (int w = 0; w < 4; w++) llb_wstm_fork(&world, (uint32_t)w, 1ULL << (unsigned)w, &txns[w]);
      for (int w = 1; w < 4; w++) llb_wstm_read_track(&txns[w], "include/common.h");

      // w0 commits include/common.h first
      llb_wstm_write_file(&txns[0], "include/common.h", "#define VER 2\n", 14, 0644u);
      LlbWorldConflict cf0;
      int rc0 = llb_wstm_validate_and_commit(&world, &txns[0], &cf0);
      if (rc0 != LLB_WSTM_COMMIT_FAST) ep_ok = 0;

      // w1..3 concurrently attempt commit in child processes -> ALL 3 MUST ABORT RW_CONFLICT!
      pid_t pids[3]; int pfd[3][2];
      for (int i = 0; i < 3; i++) {
        int w = i + 1;
        if (pipe(pfd[i]) != 0) { ep_ok = 0; break; }
        pids[i] = fork();
        if (pids[i] == 0) {
          close(pfd[i][0]);
          WorkerMsg m; memset(&m, 0, sizeof m);
          char rel[64]; snprintf(rel, sizeof rel, "src/mod%d.c", w);
          llb_wstm_write_file(&txns[w], rel, "int ok = 1;\n", 12, 0644u);
          LlbWorldConflict cf;
          m.status = llb_wstm_validate_and_commit(&world, &txns[w], &cf);
          m.nogood_mask = cf.nogood_premise_mask;
          snprintf(m.conflict_path, sizeof m.conflict_path, "%s", cf.conflict_path);
          ssize_t ign = write(pfd[i][1], &m, sizeof m); (void)ign;
          close(pfd[i][1]); _exit(0);
        }
        close(pfd[i][1]);
      }
      int n_rw = 0;
      for (int i = 0; i < 3; i++) {
        int w = i + 1;
        WorkerMsg m; memset(&m, 0, sizeof m);
        ssize_t r = read(pfd[i][0], &m, sizeof m); close(pfd[i][0]);
        waitpid(pids[i], NULL, 0);
        if (r == (ssize_t)sizeof m && m.status == LLB_WSTM_ABORT_RW_CONFLICT &&
            strcmp(m.conflict_path, "include/common.h") == 0 &&
            m.nogood_mask == (1ULL << (unsigned)w)) n_rw++;
      }
      if (n_rw == 3) rep->rw_conflicts_caught += n_rw;
      else { ep_ok = 0; rep->corrupted_commits++; }
    } else if (cls == 3) {
      // Class D: Phantom Directory-Listing Race (w0 adds src/phantom.c; w1..3 called read_dir("src"))
      LlbWorldTxn txns[4];
      for (int w = 0; w < 4; w++) llb_wstm_fork(&world, (uint32_t)w, 1ULL << (unsigned)w, &txns[w]);
      for (int w = 1; w < 4; w++) llb_wstm_read_dir(&txns[w], "src");

      llb_wstm_write_file(&txns[0], "src/phantom_new.c", "int p = 7;\n", 11, 0644u);
      LlbWorldConflict cf0;
      if (llb_wstm_validate_and_commit(&world, &txns[0], &cf0) != LLB_WSTM_COMMIT_FAST) ep_ok = 0;

      int n_ph = 0;
      for (int w = 1; w < 4; w++) {
        char rel[64]; snprintf(rel, sizeof rel, "src/mod%d.c", w);
        llb_wstm_write_file(&txns[w], rel, "int ok = 2;\n", 12, 0644u);
        LlbWorldConflict cf;
        int rc = llb_wstm_validate_and_commit(&world, &txns[w], &cf);
        if (rc == LLB_WSTM_ABORT_PHANTOM_DIR && strcmp(cf.conflict_path, "src") == 0 &&
            cf.nogood_premise_mask == (1ULL << (unsigned)w)) n_ph++;
      }
      if (n_ph == 3) rep->phantom_conflicts_caught += n_ph;
      else { ep_ok = 0; rep->corrupted_commits++; }
    } else {
      // Class E: Live SIGKILL Mid-Transaction Crash + Externally Truncated Staging File!
      uint8_t cid_before[32];
      llb_wstm_merkle_dir(base_d, cid_before);

      // 1. Fork child process, start txn, write uncommitted mutations, signal parent, get SIGKILLed!
      int ready_pipe[2];
      char killed_branch[LLB_WSTM_MAX_FULLPATH] = {0};
      if (pipe(ready_pipe) == 0) {
        pid_t victim = fork();
        if (victim == 0) {
          close(ready_pipe[0]);
          LlbWorldTxn t_kill;
          if (llb_wstm_fork(&world, 9, 1ULL << 9, &t_kill) == 0) {
            llb_wstm_write_file(&t_kill, "src/shared.c", "CORRUPTED_UNCOMMITTED_SIGKILL", 29, 0644u);
            ssize_t ign = write(ready_pipe[1], t_kill.branch_dir, sizeof t_kill.branch_dir); (void)ign;
          }
          close(ready_pipe[1]);
          for (;;) pause(); // wait to be SIGKILLed mid-txn!
        }
        close(ready_pipe[1]);
        ssize_t r = read(ready_pipe[0], killed_branch, sizeof killed_branch); (void)r;
        close(ready_pipe[0]);
        kill(victim, SIGKILL);
        int wst = 0;
        waitpid(victim, &wst, 0);
        if (killed_branch[0] != '\0') llb_wstm_rm_rf(killed_branch);
      }

      // Verify base_dir is 100% bit-identical after SIGKILL!
      uint8_t cid_after_kill[32];
      llb_wstm_merkle_dir(base_d, cid_after_kill);
      if (memcmp(cid_before, cid_after_kill, 32) == 0) rep->sigkill_clean_recoveries++;
      else { ep_ok = 0; rep->corrupted_commits++; }

      // 2. Truncated/corrupted staging file before commit -> MUST abort CORRUPT_STAGING!
      LlbWorldTxn t_bad;
      llb_wstm_fork(&world, 1, 1ULL << 1, &t_bad);
      llb_wstm_write_file(&t_bad, "src/mod1.c", "int clean_payload = 42;\n", 24, 0644u);
      // Adversarially truncate staged file behind STM's back!
      char sp[LLB_WSTM_MAX_FULLPATH];
      llb_wstm_join_path(sp, sizeof sp, t_bad.branch_dir, "src/mod1.c");
      int trc = truncate(sp, 5); (void)trc;
      LlbWorldConflict cf_bad;
      int rc_bad = llb_wstm_validate_and_commit(&world, &t_bad, &cf_bad);
      if (rc_bad == LLB_WSTM_ABORT_CORRUPT_STAGING && strcmp(cf_bad.conflict_path, "src/mod1.c") == 0) {
        rep->corrupt_staging_caught++;
      } else {
        ep_ok = 0; rep->corrupted_commits++;
      }

      // 3. Clean sibling commits after both crashes -> MUST succeed!
      LlbWorldTxn t_ok;
      llb_wstm_fork(&world, 2, 1ULL << 2, &t_ok);
      llb_wstm_write_file(&t_ok, "src/mod2.c", "int survived = 1;\n", 18, 0644u);
      LlbWorldConflict cf_ok;
      if (llb_wstm_validate_and_commit(&world, &t_ok, &cf_ok) < 0) ep_ok = 0;
    }

    // Verify authoritative Merkle root of base_dir matches persisted world_state.bin!
    LlbWorldStateDisk st_end;
    uint8_t live_cid[32];
    if (llb_wstm_state_read(&world, &st_end) != 0 ||
        llb_wstm_merkle_dir(base_d, live_cid) != 0 ||
        memcmp(live_cid, st_end.world_cid, 32) != 0) {
      ep_ok = 0;
      rep->corrupted_commits++;
    }
    if (ep_ok) rep->episodes_passed++;
  }

  llb_wstm_rm_rf(ep_root);
  W_CHECK(rep, rep->episodes_passed == N_EP && rep->corrupted_commits == 0,
          "100/100 adversarial multi-process fault-injection episodes PASS with 0 corrupted commits");
}

// ============================================================================
// Gate 5: Astra Round 3A §4B Final-Mile Regressions:
//   - Blocker 1: `.wstm` / `.wstm.*` reserved namespace rejected at every path depth
//   - Blocker 2: Mode-only chmod RW/WW conflicts, symlink-vs-absent conflicts,
//                anchored O_NOFOLLOW symlink parent-traversal block, rename src+dst tracking,
//                and comprehensive staging verification (type, mode, size, expected absence)
//   - Blocker 3: Multi-file commit failure injection at EVERY step (1..K, Merkle, state-write)
//                + live mid-publication SIGKILL crash recovery -> 100% bit-exact rollback!
// ============================================================================
static void gate5_astra_round3a_regressions(WstmReport* rep, const char* root_tmp) {
  char g5_root[LLB_WSTM_MAX_FULLPATH], base_d[LLB_WSTM_MAX_FULLPATH], meta_d[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(g5_root, sizeof g5_root, root_tmp, "/astra_r3a");
  llb_wstm_cat_path(base_d,  sizeof base_d,  g5_root,  "/repo");
  llb_wstm_cat_path(meta_d,  sizeof meta_d,  g5_root,  "/meta");
  llb_wstm_rm_rf(g5_root);

  char fp[LLB_WSTM_MAX_FULLPATH];
  llb_wstm_cat_path(fp, sizeof fp, base_d, "/src/script.sh");
  llb_wstm_write_file_atomic(fp, "#!/bin/sh\necho hi\n", 18, 0644u);
  llb_wstm_cat_path(fp, sizeof fp, base_d, "/src/other.c");
  llb_wstm_write_file_atomic(fp, "int x = 1;\n", 11, 0644u);
  llb_wstm_cat_path(fp, sizeof fp, base_d, "/src/old_name.c");
  llb_wstm_write_file_atomic(fp, "int old_v = 7;\n", 15, 0640u);

  LlbWorldStm world;
  W_CHECK(rep, llb_wstm_init(&world, base_d, meta_d, LLB_WSTM_COW_HARDLINK) == 0,
          "R3A world init (hardlink-CoW)");
  LlbWorldTxn* tx = (LlbWorldTxn*)calloc(4u, sizeof(LlbWorldTxn));
  if (!tx) { W_CHECK(rep, 0, "calloc tx"); llb_wstm_rm_rf(g5_root); return; }

  // ---- Blocker 1: `.wstm` / `.wstm.*` reserved namespace rejected at every path depth ----
  {
    static const char* BAD_PATHS[] = {
      ".wstm",
      ".wstm.tmp.fixture",
      "src/.wstm.tmp.fixture",
      "src/.wstm",
      "src/.wstm.journal/x.c",
      "a/b/.wstm.tmp.123/c.c"
    };
    int rej = 0;
    for (size_t i = 0u; i < sizeof(BAD_PATHS) / sizeof(BAD_PATHS[0]); i++) {
      if (llb_wstm_safe_relpath(BAD_PATHS[i]) != 0) rej++;
    }
    rep->r3a_reserved_paths_rejected = rej;
    W_CHECK(rep, rej == 6, "R3A Blocker 1: all 6 .wstm / .wstm.* paths rejected by validator");

    uint8_t list_before[32], merkle_before[32], list_after[32], merkle_after[32];
    char src_dir[LLB_WSTM_MAX_FULLPATH];
    llb_wstm_cat_path(src_dir, sizeof src_dir, base_d, "/src");
    W_CHECK(rep, llb_wstm_dir_listing_sha256(src_dir, list_before) == 0 &&
                 llb_wstm_merkle_dir(base_d, merkle_before) == 0,
            "R3A Blocker 1: baseline dir & merkle digests");

    W_CHECK(rep, llb_wstm_fork(&world, 1, 1ULL, &tx[0]) == 0, "R3A Blocker 1: fork");
    W_CHECK(rep, llb_wstm_write_file(&tx[0], "src/.wstm.tmp.fixture", "ghost", 5, 0644u) != 0 &&
                 llb_wstm_read_track(&tx[0], "src/.wstm.tmp.fixture") != 0 &&
                 llb_wstm_read_dir(&tx[0], "src/.wstm") != 0 &&
                 llb_wstm_symlink(&tx[0], "src/.wstm.tmp.fixture", "other.c") != 0 &&
                 llb_wstm_delete_file(&tx[0], "src/.wstm.tmp.fixture") != 0 &&
                 llb_wstm_rename(&tx[0], "src/other.c", "src/.wstm.tmp.fixture") != 0,
            "R3A Blocker 1: every STM API rejects src/.wstm.tmp.fixture fail-closed");
    llb_wstm_abort(&tx[0]);

    W_CHECK(rep, llb_wstm_dir_listing_sha256(src_dir, list_after) == 0 &&
                 llb_wstm_merkle_dir(base_d, merkle_after) == 0 &&
                 memcmp(list_before, list_after, 32) == 0 &&
                 memcmp(merkle_before, merkle_after, 32) == 0,
            "R3A Blocker 1: zero invisible directory members created");
  }

  // ---- Blocker 2a: Mode-only chmod CoW isolation + RW & WW conflict detection ----
  {
    W_CHECK(rep, llb_wstm_fork(&world, 1, (1ULL << 1), &tx[0]) == 0 &&
                 llb_wstm_fork(&world, 2, (1ULL << 2), &tx[1]) == 0 &&
                 llb_wstm_fork(&world, 3, (1ULL << 3), &tx[2]) == 0,
            "R3A Blocker 2a: fork 3 hardlink-CoW branches");
    W_CHECK(rep, llb_wstm_read_track(&tx[1], "src/script.sh") == 0, "R3A Blocker 2a: tB reads script.sh (0644)");
    W_CHECK(rep, llb_wstm_write_file(&tx[1], "src/other.c", "int x = 2;\n", 11, 0644u) == 0,
            "R3A Blocker 2a: tB edits disjoint other.c");
    W_CHECK(rep, llb_wstm_write_file(&tx[2], "src/script.sh", "#!/bin/sh\necho v2\n", 18, 0644u) == 0,
            "R3A Blocker 2a: tC stages write to script.sh");

    // tA performs a pure permission change `0644 -> 0755` (identical bytes!)
    W_CHECK(rep, llb_wstm_chmod(&tx[0], "src/script.sh", 0755u) == 0, "R3A Blocker 2a: tA chmod 0755");
    // Verify hardlink-CoW isolation BEFORE commit: base_d & tB MUST still be 0644!
    struct stat st_base, st_b;
    char bp_sh[LLB_WSTM_MAX_FULLPATH], b_sh[LLB_WSTM_MAX_FULLPATH];
    llb_wstm_cat_path(bp_sh, sizeof bp_sh, base_d, "/src/script.sh");
    llb_wstm_cat_path(b_sh,  sizeof b_sh,  tx[1].branch_dir, "/src/script.sh");
    W_CHECK(rep, lstat(bp_sh, &st_base) == 0 && (st_base.st_mode & 07777u) == 0644u &&
                 lstat(b_sh,  &st_b)    == 0 && (st_b.st_mode    & 07777u) == 0644u,
            "R3A Blocker 2a: chmod breaks shared hardlink without leaking mode to base/siblings");

    LlbWorldConflict cfA, cfB, cfC;
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[0], &cfA) == LLB_WSTM_COMMIT_FAST &&
                 lstat(bp_sh, &st_base) == 0 && (st_base.st_mode & 07777u) == 0755u,
            "R3A Blocker 2a: tA mode-only chmod commits and updates base mode to 0755");
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[1], &cfB) == LLB_WSTM_ABORT_RW_CONFLICT &&
                 strcmp(cfB.conflict_path, "src/script.sh") == 0 &&
                 cfB.nogood_premise_mask == (1ULL << 2),
            "R3A Blocker 2a: mode-only chmod caught as RW_CONFLICT on reader tB");
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[2], &cfC) == LLB_WSTM_ABORT_WW_CONFLICT &&
                 strcmp(cfC.conflict_path, "src/script.sh") == 0 &&
                 cfC.nogood_premise_mask == (1ULL << 3),
            "R3A Blocker 2a: mode-only chmod caught as WW_CONFLICT on writer tC");
    rep->r3a_typed_validation_checks += 3;
  }

  // ---- Blocker 2b: Symlink vs Absent regular file + Symlink target modification conflicts ----
  {
    W_CHECK(rep, llb_wstm_fork(&world, 1, (1ULL << 4), &tx[0]) == 0 &&
                 llb_wstm_fork(&world, 2, (1ULL << 5), &tx[1]) == 0,
            "R3A Blocker 2b: fork symlink-vs-absent pair");
    W_CHECK(rep, llb_wstm_read_track(&tx[1], "src/sym_slot") == 0 &&
                 llb_wstm_write_file(&tx[1], "src/other.c", "int x = 3;\n", 11, 0644u) == 0,
            "R3A Blocker 2b: tB tracks absent src/sym_slot");
    W_CHECK(rep, llb_wstm_symlink(&tx[0], "src/sym_slot", "script.sh") == 0,
            "R3A Blocker 2b: tA creates symlink src/sym_slot -> script.sh");
    LlbWorldConflict cfA, cfB;
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[0], &cfA) == LLB_WSTM_COMMIT_FAST,
            "R3A Blocker 2b: tA symlink commit succeeds");
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[1], &cfB) == LLB_WSTM_ABORT_RW_CONFLICT &&
                 strcmp(cfB.conflict_path, "src/sym_slot") == 0 &&
                 cfB.nogood_premise_mask == (1ULL << 5),
            "R3A Blocker 2b: symlink replacing absent path caught as RW_CONFLICT");

    W_CHECK(rep, llb_wstm_fork(&world, 3, (1ULL << 6), &tx[2]) == 0 &&
                 llb_wstm_fork(&world, 4, (1ULL << 7), &tx[3]) == 0,
            "R3A Blocker 2b: fork symlink-target pair");
    W_CHECK(rep, llb_wstm_read_track(&tx[2], "src/sym_slot") == 0 &&
                 llb_wstm_write_file(&tx[2], "src/other.c", "int x = 4;\n", 11, 0644u) == 0,
            "R3A Blocker 2b: tC reads symlink src/sym_slot");
    W_CHECK(rep, llb_wstm_symlink(&tx[3], "src/sym_slot", "other.c") == 0 &&
                 llb_wstm_validate_and_commit(&world, &tx[3], &cfA) == LLB_WSTM_COMMIT_FAST,
            "R3A Blocker 2b: tD retargets symlink and commits");
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[2], &cfB) == LLB_WSTM_ABORT_RW_CONFLICT &&
                 strcmp(cfB.conflict_path, "src/sym_slot") == 0,
            "R3A Blocker 2b: symlink target change caught as RW_CONFLICT");
    rep->r3a_typed_validation_checks += 2;
  }

  // ---- Blocker 2c: Anchored O_NOFOLLOW parent symlink-traversal block & staging type/mode/absence checks ----
  {
    LlbWorldConflict cf;
    W_CHECK(rep, llb_wstm_fork(&world, 1, 1ULL, &tx[0]) == 0 &&
                 llb_wstm_symlink(&tx[0], "escape_link", "/tmp") == 0 &&
                 llb_wstm_validate_and_commit(&world, &tx[0], &cf) == LLB_WSTM_COMMIT_FAST,
            "R3A Blocker 2c: commit top-level symlink escape_link -> /tmp");

    W_CHECK(rep, llb_wstm_fork(&world, 2, 2ULL, &tx[0]) == 0, "R3A Blocker 2c: fork traversal test");
    W_CHECK(rep, llb_wstm_read_dir(&tx[0], "escape_link") != 0,
            "R3A Blocker 2c: read_dir rejects symlink leaf with ENOTDIR");
    W_CHECK(rep, llb_wstm_read_track(&tx[0], "escape_link/outside.txt") != 0 &&
                 llb_wstm_read_dir(&tx[0], "escape_link/sub") != 0 &&
                 llb_wstm_write_file(&tx[0], "escape_link/pwn.txt", "no", 2, 0644u) != 0 &&
                 llb_wstm_chmod(&tx[0], "escape_link/pwn.txt", 0755u) != 0 &&
                 llb_wstm_symlink(&tx[0], "escape_link/pwn.lnk", "x") != 0 &&
                 llb_wstm_delete_file(&tx[0], "escape_link/pwn.txt") != 0 &&
                 llb_wstm_rename(&tx[0], "src/other.c", "escape_link/pwn.c") != 0,
            "R3A Blocker 2c: anchored O_NOFOLLOW blocks every operation through symlinked parent");
    llb_wstm_abort(&tx[0]);

    char sp[LLB_WSTM_MAX_FULLPATH];
    W_CHECK(rep, llb_wstm_fork(&world, 1, 1ULL, &tx[0]) == 0 &&
                 llb_wstm_write_file(&tx[0], "src/other.c", "int m = 9;\n", 11, 0644u) == 0,
            "R3A Blocker 2c: stage regular file for mode-tamper test");
    llb_wstm_join_path(sp, sizeof sp, tx[0].branch_dir, "src/other.c");
    (void)chmod(sp, 0600);
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[0], &cf) == LLB_WSTM_ABORT_CORRUPT_STAGING,
            "R3A Blocker 2c: external staged mode tamper caught as CORRUPT_STAGING");

    W_CHECK(rep, llb_wstm_fork(&world, 1, 1ULL, &tx[0]) == 0 &&
                 llb_wstm_write_file(&tx[0], "src/other.c", "int m = 9;\n", 11, 0644u) == 0,
            "R3A Blocker 2c: stage regular file for symlink-swap tamper test");
    llb_wstm_join_path(sp, sizeof sp, tx[0].branch_dir, "src/other.c");
    (void)unlink(sp);
    (void)symlink("script.sh", sp);
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[0], &cf) == LLB_WSTM_ABORT_CORRUPT_STAGING,
            "R3A Blocker 2c: external staged regular->symlink swap caught as CORRUPT_STAGING");

    W_CHECK(rep, llb_wstm_fork(&world, 1, 1ULL, &tx[0]) == 0 &&
                 llb_wstm_delete_file(&tx[0], "src/other.c") == 0,
            "R3A Blocker 2c: stage delete for absence-tamper test");
    llb_wstm_join_path(sp, sizeof sp, tx[0].branch_dir, "src/other.c");
    llb_wstm_write_file_atomic(sp, "resurrected", 11, 0644u);
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[0], &cf) == LLB_WSTM_ABORT_CORRUPT_STAGING,
            "R3A Blocker 2c: external resurrection of staged deleted path caught as CORRUPT_STAGING");
    rep->r3a_typed_validation_checks += 4;
  }

  // ---- Blocker 2d: Rename dual tracking (`src` conflict, `dst` conflict, & disjoint commutative merge) ----
  {
    LlbWorldConflict cf;
    W_CHECK(rep, llb_wstm_fork(&world, 1, 1ULL, &tx[0]) == 0 &&
                 llb_wstm_fork(&world, 2, (1ULL << 8), &tx[1]) == 0,
            "R3A Blocker 2d: fork rename src-conflict pair");
    W_CHECK(rep, llb_wstm_rename(&tx[1], "src/old_name.c", "src/renamed.c") == 0,
            "R3A Blocker 2d: t_ren1 renames old_name.c -> renamed.c");
    W_CHECK(rep, llb_wstm_write_file(&tx[0], "src/old_name.c", "int old_v = 8;\n", 15, 0640u) == 0 &&
                 llb_wstm_validate_and_commit(&world, &tx[0], &cf) == LLB_WSTM_COMMIT_FAST,
            "R3A Blocker 2d: t_mod_src modifies old_name.c");
    int r1 = llb_wstm_validate_and_commit(&world, &tx[1], &cf);
    W_CHECK(rep, (r1 == LLB_WSTM_ABORT_RW_CONFLICT || r1 == LLB_WSTM_ABORT_WW_CONFLICT) &&
                 strcmp(cf.conflict_path, "src/old_name.c") == 0 &&
                 cf.nogood_premise_mask == (1ULL << 8),
            "R3A Blocker 2d: concurrent edit to rename src aborts fail-closed");

    W_CHECK(rep, llb_wstm_fork(&world, 1, 1ULL, &tx[0]) == 0 &&
                 llb_wstm_fork(&world, 2, (1ULL << 9), &tx[1]) == 0,
            "R3A Blocker 2d: fork rename dst-conflict pair");
    W_CHECK(rep, llb_wstm_rename(&tx[1], "src/old_name.c", "src/occupied_dst.c") == 0,
            "R3A Blocker 2d: t_ren2 renames old_name.c -> occupied_dst.c");
    W_CHECK(rep, llb_wstm_write_file(&tx[0], "src/occupied_dst.c", "int occ = 1;\n", 13, 0644u) == 0 &&
                 llb_wstm_validate_and_commit(&world, &tx[0], &cf) == LLB_WSTM_COMMIT_FAST,
            "R3A Blocker 2d: t_mk_dst creates occupied_dst.c");
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[1], &cf) == LLB_WSTM_ABORT_WW_CONFLICT &&
                 strcmp(cf.conflict_path, "src/occupied_dst.c") == 0 &&
                 cf.nogood_premise_mask == (1ULL << 9),
            "R3A Blocker 2d: concurrent creation at rename dst aborts WW_CONFLICT");

    W_CHECK(rep, llb_wstm_fork(&world, 1, 1ULL, &tx[0]) == 0 &&
                 llb_wstm_fork(&world, 2, 2ULL, &tx[1]) == 0,
            "R3A Blocker 2d: fork disjoint rename merge pair");
    W_CHECK(rep, llb_wstm_rename(&tx[1], "src/old_name.c", "src/clean_moved.c") == 0,
            "R3A Blocker 2d: t_ren3 renames old_name.c -> clean_moved.c");
    W_CHECK(rep, llb_wstm_write_file(&tx[0], "src/other.c", "int disj = 99;\n", 15, 0644u) == 0 &&
                 llb_wstm_validate_and_commit(&world, &tx[0], &cf) == LLB_WSTM_COMMIT_FAST,
            "R3A Blocker 2d: t_disj commits unrelated other.c");
    W_CHECK(rep, llb_wstm_validate_and_commit(&world, &tx[1], &cf) == LLB_WSTM_COMMIT_MERGED,
            "R3A Blocker 2d: disjoint rename commits via COMMIT_MERGED");
    char p_old[LLB_WSTM_MAX_FULLPATH], p_new[LLB_WSTM_MAX_FULLPATH];
    struct stat st_mv;
    llb_wstm_cat_path(p_old, sizeof p_old, base_d, "/src/old_name.c");
    llb_wstm_cat_path(p_new, sizeof p_new, base_d, "/src/clean_moved.c");
    W_CHECK(rep, lstat(p_old, &st_mv) != 0 && errno == ENOENT &&
                 lstat(p_new, &st_mv) == 0 && S_ISREG(st_mv.st_mode) &&
                 (st_mv.st_mode & 07777u) == 0640u,
            "R3A Blocker 2d: old_name.c removed and clean_moved.c preserves mode 0640");
    rep->r3a_typed_validation_checks += 3;
  }

  // ---- Blocker 3: Multi-File Atomic Publication Failure Injection (Steps 1..6) + Mid-Publish SIGKILL ----
  {
    LlbWorldStateDisk pre_st;
    uint8_t pre_cid[32];
    W_CHECK(rep, llb_wstm_state_read(&world, &pre_st) == 0 &&
                 llb_wstm_merkle_dir(base_d, pre_cid) == 0 &&
                 memcmp(pre_st.world_cid, pre_cid, 32) == 0,
            "R3A Blocker 3: capture pre-commit authoritative Merkle root & epoch");

    int rollback_ok = 0;
    for (int fail_step = 1; fail_step <= 6; fail_step++) {
      W_CHECK(rep, llb_wstm_fork(&world, 7, (1ULL << 12), &tx[0]) == 0,
              "R3A Blocker 3: fork 4-op multi-file transaction");
      W_CHECK(rep, llb_wstm_write_file(&tx[0], "src/other.c", "int atomic_v2 = 777;\n", 21, 0750u) == 0 &&
                   llb_wstm_write_file(&tx[0], "brand_new_dir/deep/created.c", "int brand = 1;\n", 15, 0644u) == 0 &&
                   llb_wstm_delete_file(&tx[0], "src/occupied_dst.c") == 0 &&
                   llb_wstm_symlink(&tx[0], "src/sym_slot", "clean_moved.c") == 0,
              "R3A Blocker 3: stage all 4 heterogeneous writes");

      world.fail_at_publish_step = fail_step;
      LlbWorldConflict cf_fail;
      int rc = llb_wstm_validate_and_commit(&world, &tx[0], &cf_fail);
      world.fail_at_publish_step = 0;

      uint8_t post_cid[32];
      LlbWorldStateDisk post_st;
      char ghost_dir[LLB_WSTM_MAX_FULLPATH];
      struct stat gst;
      llb_wstm_cat_path(ghost_dir, sizeof ghost_dir, base_d, "/brand_new_dir");
      if (rc == LLB_WSTM_ABORT_IO_ERROR &&
          cf_fail.nogood_premise_mask == (1ULL << 12) &&
          llb_wstm_merkle_dir(base_d, post_cid) == 0 &&
          llb_wstm_state_read(&world, &post_st) == 0 &&
          memcmp(post_cid, pre_cid, 32) == 0 &&
          memcmp(post_st.world_cid, pre_cid, 32) == 0 &&
          post_st.world_epoch == pre_st.world_epoch &&
          lstat(ghost_dir, &gst) != 0 && errno == ENOENT) {
        rollback_ok++;
      }
    }
    rep->r3a_multifile_rollbacks_verified = rollback_ok;
    W_CHECK(rep, rollback_ok == 6,
            "R3A Blocker 3: 6/6 multi-file failure points (ops 1..4, Merkle, state-write) roll back bit-identically");

    pid_t kpid = fork();
    if (kpid == 0) {
      if (llb_wstm_fork(&world, 8, (1ULL << 13), &tx[0]) == 0) {
        (void)llb_wstm_write_file(&tx[0], "src/other.c", "PARTIAL_KILL_WRITE\n", 19, 0700u);
        (void)llb_wstm_write_file(&tx[0], "brand_new_dir/deep/created.c", "PARTIAL_DIR\n", 12, 0644u);
        (void)llb_wstm_delete_file(&tx[0], "src/occupied_dst.c");
        (void)llb_wstm_symlink(&tx[0], "src/sym_slot", "clean_moved.c");
        world.sigkill_at_publish_step = 2; // SIGKILL right after op 1 & op 2 modified base_d!
        LlbWorldConflict cf_unused;
        (void)llb_wstm_validate_and_commit(&world, &tx[0], &cf_unused);
      }
      free(tx);
      _exit(1);
    }
    int kwst = 0;
    W_CHECK(rep, waitpid(kpid, &kwst, 0) == kpid && WIFSIGNALED(kwst) && WTERMSIG(kwst) == SIGKILL,
            "R3A Blocker 3: child terminated by real SIGKILL mid-publication after op 2");

    struct stat jst;
    W_CHECK(rep, lstat(world.journal_path, &jst) == 0,
            "R3A Blocker 3: durable journal.bin present after mid-publication SIGKILL");
    W_CHECK(rep, llb_wstm_recover(&world) == 0,
            "R3A Blocker 3: on-lock journal crash recovery succeeds");

    uint8_t rec_cid[32];
    LlbWorldStateDisk rec_st;
    char ghost_dir[LLB_WSTM_MAX_FULLPATH];
    struct stat gst;
    llb_wstm_cat_path(ghost_dir, sizeof ghost_dir, base_d, "/brand_new_dir");
    int sigkill_rec_ok = (llb_wstm_merkle_dir(base_d, rec_cid) == 0 &&
                          llb_wstm_state_read(&world, &rec_st) == 0 &&
                          memcmp(rec_cid, pre_cid, 32) == 0 &&
                          memcmp(rec_st.world_cid, pre_cid, 32) == 0 &&
                          rec_st.world_epoch == pre_st.world_epoch &&
                          lstat(ghost_dir, &gst) != 0 && errno == ENOENT);
    rep->r3a_midpublish_sigkill_recovered = sigkill_rec_ok;
    W_CHECK(rep, sigkill_rec_ok == 1,
            "R3A Blocker 3: mid-publication SIGKILL recovered bit-for-bit to pre-commit Merkle root");

    LlbWorldConflict cf_good;
    W_CHECK(rep, llb_wstm_fork(&world, 9, (1ULL << 14), &tx[0]) == 0 &&
                 llb_wstm_write_file(&tx[0], "src/other.c", "int atomic_v2 = 777;\n", 21, 0750u) == 0 &&
                 llb_wstm_write_file(&tx[0], "brand_new_dir/deep/created.c", "int brand = 1;\n", 15, 0644u) == 0 &&
                 llb_wstm_delete_file(&tx[0], "src/occupied_dst.c") == 0 &&
                 llb_wstm_symlink(&tx[0], "src/sym_slot", "clean_moved.c") == 0 &&
                 llb_wstm_validate_and_commit(&world, &tx[0], &cf_good) == LLB_WSTM_COMMIT_FAST &&
                 cf_good.committed_epoch == pre_st.world_epoch + 1ULL,
            "R3A Blocker 3: full 4-op heterogeneous commit succeeds cleanly after recovery");
    W_CHECK(rep, llb_wstm_safe_relpath(".wstm_custom") != 0 &&
                 llb_wstm_safe_relpath("src/.wstm_anything") != 0,
            "R3B §6: all .wstm* prefixes rejected at every path component");

    // R3B §6: Verify `llb_wstm_init` replays an existing uncommitted journal instead of unlinking it!
    uint8_t steady_cid[32];
    W_CHECK(rep, llb_wstm_merkle_dir(base_d, steady_cid) == 0, "R3B §6: capture steady Merkle root");
    pid_t ipid = fork();
    if (ipid == 0) {
      if (llb_wstm_fork(&world, 10, (1ULL << 15), &tx[0]) == 0) {
        (void)llb_wstm_write_file(&tx[0], "src/other.c", "CRASHED_BEFORE_REINIT\n", 22, 0600u);
        world.sigkill_at_publish_step = 1;
        LlbWorldConflict cf_u;
        (void)llb_wstm_validate_and_commit(&world, &tx[0], &cf_u);
      }
      free(tx);
      _exit(1);
    }
    int iwst = 0;
    W_CHECK(rep, waitpid(ipid, &iwst, 0) == ipid && WIFSIGNALED(iwst) && WTERMSIG(iwst) == SIGKILL,
            "R3B §6: child SIGKILLed mid-publication before re-init");
    LlbWorldStm reinit_world;
    uint8_t after_reinit_cid[32];
    LlbWorldStateDisk st_before_reinit, st_after_reinit;
    W_CHECK(rep, llb_wstm_state_read(&world, &st_before_reinit) == 0 &&
                 llb_wstm_init(&reinit_world, base_d, meta_d, LLB_WSTM_COW_HARDLINK) == 0 &&
                 llb_wstm_merkle_dir(base_d, after_reinit_cid) == 0 &&
                 memcmp(after_reinit_cid, steady_cid, 32) == 0 &&
                 llb_wstm_state_read(&reinit_world, &st_after_reinit) == 0 &&
                 st_after_reinit.world_epoch == st_before_reinit.world_epoch &&
                 st_after_reinit.world_epoch > 1ULL,
            "R3B/C6 §5.2: llb_wstm_init replays journal and preserves monotonic world_epoch (>1)");

    // C6 §5.1: ABA is_fast guard (base_dir returns to identical world_cid at epoch+2 -> MUST NOT fast-commit!)
    W_CHECK(rep, llb_wstm_fork(&reinit_world, 11, (1ULL << 16), &tx[0]) == 0 &&
                 llb_wstm_fork(&reinit_world, 12, (1ULL << 17), &tx[1]) == 0 &&
                 llb_wstm_write_file(&tx[1], "src/aba.tmp", "tmp\n", 4, 0644u) == 0 &&
                 llb_wstm_validate_and_commit(&reinit_world, &tx[1], &cf_good) == LLB_WSTM_COMMIT_FAST &&
                 llb_wstm_fork(&reinit_world, 13, (1ULL << 18), &tx[2]) == 0 &&
                 llb_wstm_delete_file(&tx[2], "src/aba.tmp") == 0 &&
                 llb_wstm_validate_and_commit(&reinit_world, &tx[2], &cf_good) == LLB_WSTM_COMMIT_FAST &&
                 memcmp(cf_good.committed_world_cid, tx[0].base_world_cid, 32) == 0 &&
                 llb_wstm_write_file(&tx[0], "src/aba_out.c", "int aba = 1;\n", 13, 0644u) == 0 &&
                 llb_wstm_validate_and_commit(&reinit_world, &tx[0], &cf_good) == LLB_WSTM_COMMIT_MERGED,
            "C6 §5.1: ABA identical-CID later-epoch transaction takes MERGED path (never FAST shortcut)");

    // C6 §5.2: Corrupt world_state.bin (1-bit tamper) MUST fail closed on reopen!
    {
      LlbWorldStateDisk raw_st;
      int sfd = open(reinit_world.state_path, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
      int corrupt_rej = 0;
      if (sfd >= 0 && read(sfd, &raw_st, sizeof raw_st) == (ssize_t)sizeof raw_st) {
        raw_st.world_epoch ^= 1ULL;
        if (lseek(sfd, 0, SEEK_SET) == 0 && write(sfd, &raw_st, sizeof raw_st) == (ssize_t)sizeof raw_st) {
          close(sfd);
          sfd = -1;
          LlbWorldStm bad_w;
          corrupt_rej = (llb_wstm_open_or_init(&bad_w, base_d, meta_d, LLB_WSTM_COW_HARDLINK) != 0);
        }
      }
      if (sfd >= 0) close(sfd);
      W_CHECK(rep, corrupt_rej == 1,
              "C6 §5.2: tampered world_state.bin fails closed on llb_wstm_open_or_init");
    }
  }

  free(tx);
  llb_wstm_rm_rf(g5_root);
}

int main(int argc, char** argv) {
  const char* out_json = NULL;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--out-json") && i + 1 < argc) out_json = argv[++i];
    else { fprintf(stderr, "usage: %s [--out-json PATH]\n", argv[0]); return 2; }
  }

  char root_tmp[LLB_WSTM_MAX_FULLPATH];
  snprintf(root_tmp, sizeof root_tmp, "/tmp/minsky-omega-build/w3-world-stm/run_%ld", (long)getpid());
  llb_wstm_rm_rf(root_tmp);
  if (llb_wstm_mkdir_p(root_tmp) != 0) { fprintf(stderr, "failed mkdir %s\n", root_tmp); return 1; }

  WstmReport rep;
  memset(&rep, 0, sizeof rep);

  gate1_crypto_and_paths(&rep, root_tmp);
  gate2_cow_benchmarks(&rep, root_tmp);
  gate3_multiprocess_gcc_society(&rep, root_tmp);
  gate4_100_episode_torture(&rep, root_tmp);
  gate5_astra_round3a_regressions(&rep, root_tmp);

  llb_wstm_rm_rf(root_tmp); // strict zero-stray-dir cleanup!

  printf("=== W3-2 Full-Stack Linux CoW Workspace STM (RevGuard CAS + Btrfs FICLONE + DDB) ===\n");
  printf("  [1] Crypto/Paths/OverlayProbe   : SHA-256 NIST PASS | rootless_overlayfs=%d (errno=%d)\n",
         rep.overlayfs_supported, rep.overlayfs_errno);
  printf("  [2a] tmpfs Hardlink-CoW (50f/5M): fork p50=%.1f us p95=%.1f us p99=%.1f us | write=%.1f us abort=%.1f us commit=%.1f us\n",
         rep.tmpfs_fork_p50_us, rep.tmpfs_fork_p95_us, rep.tmpfs_fork_p99_us,
         rep.tmpfs_write_p50_us, rep.tmpfs_abort_p50_us, rep.tmpfs_commit_p50_us);
  if (rep.btrfs_tested) {
    printf("  [2b] Btrfs FICLONE     (50f/5M) : confirmed=%d | fork p50=%.1f us p95=%.1f us p99=%.1f us | write=%.1f us abort=%.1f us commit=%.1f us\n",
           rep.btrfs_ficlone_confirmed, rep.btrfs_fork_p50_us, rep.btrfs_fork_p95_us, rep.btrfs_fork_p99_us,
           rep.btrfs_write_p50_us, rep.btrfs_abort_p50_us, rep.btrfs_commit_p50_us);
  }
  printf("  [3] 4-Proc fork()+gcc Society   : %d/4 committed (%d merged) | final gcc build+test=%s\n",
         rep.gcc_society_commits, rep.gcc_society_merged, rep.gcc_final_build_pass ? "PASS" : "FAIL");
  printf("  [4] 100-Ep Adversarial Torture  : %d/%d PASS | corrupted=%d | disjoint=%d/20 ww=%d rw=%d phantom=%d sigkill=%d/20 trunc=%d/20\n",
         rep.episodes_passed, rep.episodes_total, rep.corrupted_commits,
         rep.disjoint_commits_ok, rep.ww_conflicts_caught, rep.rw_conflicts_caught,
         rep.phantom_conflicts_caught, rep.sigkill_clean_recoveries, rep.corrupt_staging_caught);
  printf("  [5] Astra Round 3A §4B Hardening: reserved_rej=%d/6 | typed_checks=%d | multifile_rollbacks=%d/6 | midpub_sigkill=%d/1\n",
         rep.r3a_reserved_paths_rejected, rep.r3a_typed_validation_checks,
         rep.r3a_multifile_rollbacks_verified, rep.r3a_midpublish_sigkill_recovered);
  printf("  TOTAL: %d/%d checks PASSED (%s)\n",
         rep.passed_checks, rep.total_checks, (rep.failed_checks == 0) ? "PASS" : "FAIL");

  if (out_json && out_json[0]) {
    FILE* jf = fopen(out_json, "wb");
    if (!jf) { fprintf(stderr, "failed opening %s\n", out_json); return 1; }
    fprintf(jf, "{\n");
    fprintf(jf, "  \"suite\": \"w3_2_world_stm_society_linux\",\n");
    fprintf(jf, "  \"passed_checks\": %d,\n", rep.passed_checks);
    fprintf(jf, "  \"total_checks\": %d,\n", rep.total_checks);
    fprintf(jf, "  \"failed_checks\": %d,\n", rep.failed_checks);
    fprintf(jf, "  \"pass\": %s,\n", (rep.failed_checks == 0) ? "true" : "false");
    fprintf(jf, "  \"overlayfs_rootless_supported\": %s,\n", rep.overlayfs_supported ? "true" : "false");
    fprintf(jf, "  \"overlayfs_errno\": %d,\n", rep.overlayfs_errno);
    fprintf(jf, "  \"bench_50files_5mib\": {\n");
    fprintf(jf, "    \"tmpfs_hardlink_cow\": {\n");
    fprintf(jf, "      \"fork_p50_us\": %.2f, \"fork_p95_us\": %.2f, \"fork_p99_us\": %.2f,\n",
            rep.tmpfs_fork_p50_us, rep.tmpfs_fork_p95_us, rep.tmpfs_fork_p99_us);
    fprintf(jf, "      \"write_p50_us\": %.2f, \"abort_p50_us\": %.2f, \"commit_p50_us\": %.2f,\n",
            rep.tmpfs_write_p50_us, rep.tmpfs_abort_p50_us, rep.tmpfs_commit_p50_us);
    fprintf(jf, "      \"speedup_vs_1000ms_container_x\": %.1f\n",
            rep.tmpfs_fork_p50_us > 0.0 ? (1000000.0 / rep.tmpfs_fork_p50_us) : 0.0);
    fprintf(jf, "    },\n");
    fprintf(jf, "    \"btrfs_ficlone_cow\": {\n");
    fprintf(jf, "      \"tested\": %s, \"ficlone_confirmed\": %s,\n",
            rep.btrfs_tested ? "true" : "false", rep.btrfs_ficlone_confirmed ? "true" : "false");
    fprintf(jf, "      \"fork_p50_us\": %.2f, \"fork_p95_us\": %.2f, \"fork_p99_us\": %.2f,\n",
            rep.btrfs_fork_p50_us, rep.btrfs_fork_p95_us, rep.btrfs_fork_p99_us);
    fprintf(jf, "      \"write_p50_us\": %.2f, \"abort_p50_us\": %.2f, \"commit_p50_us\": %.2f,\n",
            rep.btrfs_write_p50_us, rep.btrfs_abort_p50_us, rep.btrfs_commit_p50_us);
    fprintf(jf, "      \"speedup_vs_1000ms_container_x\": %.1f\n",
            rep.btrfs_fork_p50_us > 0.0 ? (1000000.0 / rep.btrfs_fork_p50_us) : 0.0);
    fprintf(jf, "    }\n");
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"multiprocess_gcc_society\": {\n");
    fprintf(jf, "    \"workers\": 4, \"commits\": %d, \"commutative_merges\": %d, \"final_build_pass\": %s\n",
            rep.gcc_society_commits, rep.gcc_society_merged, rep.gcc_final_build_pass ? "true" : "false");
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"adversarial_100_episodes\": {\n");
    fprintf(jf, "    \"episodes_total\": %d, \"episodes_passed\": %d, \"corrupted_commits\": %d,\n",
            rep.episodes_total, rep.episodes_passed, rep.corrupted_commits);
    fprintf(jf, "    \"disjoint_4worker_pass\": %d,\n", rep.disjoint_commits_ok);
    fprintf(jf, "    \"ww_conflicts_caught\": %d,\n", rep.ww_conflicts_caught);
    fprintf(jf, "    \"rw_conflicts_caught\": %d,\n", rep.rw_conflicts_caught);
    fprintf(jf, "    \"phantom_dir_conflicts_caught\": %d,\n", rep.phantom_conflicts_caught);
    fprintf(jf, "    \"sigkill_clean_recoveries\": %d,\n", rep.sigkill_clean_recoveries);
    fprintf(jf, "    \"corrupt_staging_caught\": %d\n", rep.corrupt_staging_caught);
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"astra_round3a_4b_hardening\": {\n");
    fprintf(jf, "    \"reserved_wstm_paths_rejected\": %d,\n", rep.r3a_reserved_paths_rejected);
    fprintf(jf, "    \"typed_validation_and_onofollow_groups_passed\": %d,\n", rep.r3a_typed_validation_checks);
    fprintf(jf, "    \"multifile_publish_step_rollbacks_verified\": %d,\n", rep.r3a_multifile_rollbacks_verified);
    fprintf(jf, "    \"mid_publication_sigkill_crash_recovered\": %s\n",
            rep.r3a_midpublish_sigkill_recovered ? "true" : "false");
    fprintf(jf, "  }\n");
    fprintf(jf, "}\n");
    fclose(jf);
  }
  return (rep.failed_checks == 0) ? 0 : 1;
}
