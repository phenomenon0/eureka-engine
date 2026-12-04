#!/usr/bin/env python3
"""
Standardized Rival Benchmark & Parity Oracle Runner for Apple Silicon (M5 Pro).

Benchmarks and records deterministic greedy parity oracles for:
  1. llama_bench : Upstream llama.cpp (Metal 4 / tensor API / NAX) raw C++ kernel bench
                   (`llama-bench -ngl 99 -fa 1 -p 512,2048 -n 128,256 -r 5`)
  2. llama_std   : Upstream llama.cpp Q4_K_M standard B=1 via `llama-server`
                   (`-ngl 99 -fa on`) for end-to-end pp/tg + greedy parity (tokens + top-k logprobs)
  3. llama_mtp   : Upstream llama.cpp Q4_K_M + MTP speculative decoding via `llama-server`
                   (`--spec-draft-model <mtp.gguf> --spec-type draft-mtp --spec-draft-n-max 3
                     --spec-draft-sampling greedy -ngl 99 --spec-draft-ngl 99 -fa on`)
  4. mlx         : Latest MLX + mlx-vlm (qwen4_moe / qwen4_exp) / mlx-lm on mlx-4bit checkpoint
                   with Metal NAX + wired_limit (TTFT, prompt tok/s, gen tok/s, peak memory,
                   greedy parity tokens + top-k logprobs).

Standardized Protocol:
  - Workloads: pp512, pp2048, tg128, tg256
  - Sampling:  temp=0.0 (greedy), seed=42, ignore_eos=True for throughput benches
  - Runs:      5 paired timed runs (+ 1 warmup), reporting median, IQR, 95% Student-t CI
  - Parity:    3 deterministic prompts (factual, code, math), saving prompt_token_ids,
               generated_token_ids, generated_text, and top-k logprobs per step.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Default paths (M5 Pro Eureka workspace)
# ---------------------------------------------------------------------------
DEFAULT_LLAMA_BIN_DIR = Path("/Users/omen/tools/llama.cpp-upstream/build/bin")
DEFAULT_MLX_PYTHON = Path("/Users/omen/tools/mlx-bench-venv/bin/python")
DEFAULT_GGUF = Path("/Users/omen/models/qwen4-35b-a3b/gguf/Qwen4-35B-A3B-Q4_K_M.gguf")
DEFAULT_MTP_GGUF = Path("/Users/omen/models/qwen4-35b-a3b/gguf/mtp-Qwen4-35B-A3B-Q4_K_M.gguf")
DEFAULT_MLX_DIR = Path("/Users/omen/models/qwen4-35b-a3b/mlx-4bit")
DEFAULT_OUTPUT_DIR = Path("/Users/omen/eureka-engine/bench_metal/rivals/results")

# ---------------------------------------------------------------------------
# Standardized Deterministic Parity Prompts (factual / code / math)
# Raw prompts (no chat template drift across engines) so Eureka Metal 4,
# llama.cpp, and MLX can be compared token-for-token on identical prompt IDs.
# ---------------------------------------------------------------------------
PARITY_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "factual",
        "category": "factual",
        "prompt": (
            "Explain the architectural difference between Apple Silicon unified memory "
            "and discrete GPU VRAM in three concise numbered points.\n\n1."
        ),
    },
    {
        "id": "code",
        "category": "code",
        "prompt": (
            "Write a Python function `def merge_intervals(intervals: list[tuple[int, int]]) -> "
            "list[tuple[int, int]]:` that merges all overlapping half-open intervals [start, end) "
            "and returns them sorted by start.\n\n```python\n"
        ),
    },
    {
        "id": "math",
        "category": "math",
        "prompt": (
            "Solve step by step: A train leaves Station A at 08:00 traveling east at 90 km/h. "
            "A second train leaves Station B, 450 km east of Station A, at 09:00 traveling west "
            "at 110 km/h. At what exact time and distance from Station A do the two trains meet?\n\n"
            "Solution:\n"
        ),
    },
]

# Deterministic filler corpus for exact-length synthetic pp512 / pp2048 benchmarks
SYNTH_CORPUS_UNIT = (
    "Apple Silicon unified memory enables zero-copy sharing between CPU performance cores "
    "and GPU shader cores with Metal 4 tensor operations and Neural Accelerators. "
    "In mixture-of-experts transformer inference, decoding bandwidth dominates latency while "
    "prefill saturates matrix throughput across tile blocks. "
)

# Short fixed seed prompt for tg128 / tg256 decode benchmarks (same across engines)
TG_BENCH_PROMPT = (
    "Write a detailed technical specification of a high-performance Metal 4 GPU kernel "
    "for quantized matrix-vector multiplication in mixture-of-experts models:\n\n"
)

# Student-t critical values for 95% two-sided CI (df = n - 1)
_T_CRIT_95: Dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
    15: 2.131449545559323,
    20: 2.0859634472658364,
    30: 2.0422724563012373,
}


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    try:
        from scipy import stats  # type: ignore

        return float(stats.t.ppf(0.975, df))
    except Exception:
        if df in _T_CRIT_95:
            return _T_CRIT_95[df]
        # Normal approximation fallback for large df
        return 1.959963984540054


def summarize_samples(samples: Sequence[float]) -> Dict[str, Any]:
    vals = [float(x) for x in samples if x is not None and math.isfinite(float(x))]
    n = len(vals)
    if n == 0:
        return {"n": 0, "samples": []}
    s = sorted(vals)
    q25 = _percentile(s, 25.0)
    med = _percentile(s, 50.0)
    q75 = _percentile(s, 75.0)
    iqr = q75 - q25
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if n > 1 else 0.0
    if n > 1:
        t_crit = _t_critical_95(n - 1)
        half_w = t_crit * (std / math.sqrt(n))
        ci95 = [mean - half_w, mean + half_w]
    else:
        ci95 = [mean, mean]
    return {
        "n": n,
        "median": round(med, 4),
        "iqr": round(iqr, 4),
        "q25": round(q25, 4),
        "q75": round(q75, 4),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95": [round(ci95[0], 4), round(ci95[1], 4)],
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "samples": [round(v, 4) for v in vals],
    }


# ---------------------------------------------------------------------------
# System / Environment Detection
# ---------------------------------------------------------------------------
def _run_capture(cmd: Sequence[str], timeout: int = 30) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as exc:
        return -1, "", str(exc)


def collect_system_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    rc, out, _ = _run_capture(["sw_vers"])
    if rc == 0:
        for line in out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
    rc, out, _ = _run_capture(["sysctl", "-n", "machdep.cpu.brand_string", "hw.ncpu", "hw.memsize"])
    if rc == 0:
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if len(lines) >= 3:
            info["cpu_brand"] = lines[0]
            info["cpu_cores"] = int(lines[1])
            info["memory_bytes"] = int(lines[2])
            info["memory_gib"] = round(int(lines[2]) / (1024**3), 2)
    return info


def probe_llama_env(llama_bin_dir: Path) -> Dict[str, Any]:
    cli = llama_bin_dir / "llama-cli"
    bench = llama_bin_dir / "llama-bench"
    server = llama_bin_dir / "llama-server"
    spec = llama_bin_dir / "llama-speculative"
    res: Dict[str, Any] = {
        "bin_dir": str(llama_bin_dir),
        "binaries": {
            "llama-cli": cli.is_file(),
            "llama-bench": bench.is_file(),
            "llama-server": server.is_file(),
            "llama-speculative": spec.is_file(),
        },
        "version": None,
        "metal_device_init": [],
        "metal4_detected": False,
        "has_tensor_api": False,
        "gpu_name": None,
    }
    if cli.is_file():
        rc, out, err = _run_capture([str(cli), "--version"])
        res["version"] = (out or err).strip()
    if bench.is_file():
        rc, out, err = _run_capture([str(bench), "--list-devices"], timeout=60)
        combined = (out + "\n" + err).splitlines()
        metal_lines = [ln.strip() for ln in combined if "ggml_metal_device_init:" in ln or "MTL0:" in ln]
        res["metal_device_init"] = metal_lines
        for ln in metal_lines:
            if "MTLGPUFamilyMetal4" in ln:
                res["metal4_detected"] = True
            if "has tensor" in ln and "true" in ln:
                res["has_tensor_api"] = True
            if "GPU name:" in ln:
                res["gpu_name"] = ln.split("GPU name:", 1)[1].strip()
    return res


def probe_mlx_env(mlx_python: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "python": str(mlx_python),
        "available": mlx_python.is_file(),
    }
    if not mlx_python.is_file():
        return res
    code = r"""
import json, pkgutil
import mlx.core as mx
import mlx_lm, mlx_vlm
import mlx_lm.models, mlx_vlm.models
info = {
    "mlx_version": mx.__version__,
    "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
    "mlx_vlm_version": getattr(mlx_vlm, "__version__", "unknown"),
    "device_info": mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info(),
    "metal_is_available": mx.metal.is_available(),
    "nax_available": mx.metal.is_nax_available() if hasattr(mx.metal, "is_nax_available") else None,
    "mlx_lm_qwen_models": sorted([m.name for m in pkgutil.iter_modules(mlx_lm.models.__path__) if "qwen" in m.name.lower()]),
    "mlx_vlm_qwen_models": sorted([m.name for m in pkgutil.iter_modules(mlx_vlm.models.__path__) if "qwen" in m.name.lower()]),
}
print(json.dumps(info))
"""
    rc, out, err = _run_capture([str(mlx_python), "-c", code], timeout=30)
    if rc == 0:
        try:
            res.update(json.loads(out.strip()))
        except Exception as exc:
            res["probe_error"] = f"JSON parse error: {exc}; raw={out[:300]}"
    else:
        res["probe_error"] = err.strip()
    return res


def check_weights(gguf: Path, mtp_gguf: Path, mlx_dir: Path) -> Dict[str, Any]:
    mlx_cfg = mlx_dir / "config.json"
    mlx_model_type = None
    mlx_safetensors = sorted(mlx_dir.glob("*.safetensors")) if mlx_dir.is_dir() else []
    if mlx_cfg.is_file():
        try:
            cfg = json.loads(mlx_cfg.read_text())
            mlx_model_type = cfg.get("model_type")
        except Exception:
            pass
    return {
        "gguf": {
            "path": str(gguf),
            "exists": gguf.is_file(),
            "size_gib": round(gguf.stat().st_size / (1024**3), 3) if gguf.is_file() else 0.0,
        },
        "mtp_gguf": {
            "path": str(mtp_gguf),
            "exists": mtp_gguf.is_file(),
            "size_gib": round(mtp_gguf.stat().st_size / (1024**3), 3) if mtp_gguf.is_file() else 0.0,
        },
        "mlx_4bit": {
            "path": str(mlx_dir),
            "exists": mlx_cfg.is_file() and len(mlx_safetensors) > 0,
            "config_exists": mlx_cfg.is_file(),
            "model_type": mlx_model_type,
            "safetensors_count": len(mlx_safetensors),
            "total_size_gib": round(
                sum(p.stat().st_size for p in mlx_safetensors) / (1024**3), 3
            )
            if mlx_safetensors
            else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Process / HTTP utilities for llama-server
# ---------------------------------------------------------------------------
def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 600) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_process_rss_bytes(pid: int) -> Optional[int]:
    rc, out, _ = _run_capture(["ps", "-o", "rss=", "-p", str(pid)], timeout=5)
    if rc == 0 and out.strip().isdigit():
        return int(out.strip()) * 1024
    return None


class LlamaServerSession:
    def __init__(self, cmd: List[str], port: int, log_path: Path):
        self.cmd = cmd
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen[str]] = None
        self._log_file = None
        self.peak_rss_bytes: int = 0

    def __enter__(self) -> "LlamaServerSession":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._wait_ready(timeout_s=300)
        return self

    def _wait_ready(self, timeout_s: int = 300) -> None:
        deadline = time.monotonic() + timeout_s
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                self._close_log()
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(
                    f"llama-server exited prematurely (rc={self.proc.returncode}).\n"
                    f"Command: {' '.join(self.cmd)}\nLog tail:\n{tail}"
                )
            try:
                body = _http_json(health_url, payload=None, timeout=5)
                if body.get("status") == "ok":
                    self.sample_rss()
                    return
            except Exception:
                pass
            time.sleep(0.5)
        self._terminate()
        raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")

    def sample_rss(self) -> None:
        if self.proc is not None:
            rss = _get_process_rss_bytes(self.proc.pid)
            if rss is not None and rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss

    def tokenize(self, text: str, add_special: bool = False) -> List[int]:
        res = _http_json(
            f"{self.base_url}/tokenize",
            {"content": text, "add_special": add_special, "parse_special": False},
        )
        return [int(t) for t in res["tokens"]]

    def completion(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        res = _http_json(f"{self.base_url}/completion", payload, timeout=900)
        self.sample_rss()
        return res

    def _terminate(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self._close_log()

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self._terminate()


# ---------------------------------------------------------------------------
# Engine 1: llama-bench (raw C++ Metal kernel benchmark)
# ---------------------------------------------------------------------------
def run_llama_bench(
    llama_bin_dir: Path,
    gguf: Path,
    pp_lengths: Sequence[int],
    tg_lengths: Sequence[int],
    runs: int,
) -> Dict[str, Any]:
    bench_bin = llama_bin_dir / "llama-bench"
    cmd = [
        str(bench_bin),
        "-m",
        str(gguf),
        "-ngl",
        "99",
        "-fa",
        "1",
        "-p",
        ",".join(str(x) for x in pp_lengths),
        "-n",
        ",".join(str(x) for x in tg_lengths),
        "-r",
        str(runs),
        "-o",
        "json",
    ]
    print(f"[llama_bench] Running: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    rc, out, err = _run_capture(cmd, timeout=1800)
    elapsed_s = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"llama-bench failed (rc={rc}):\n{err[-2000:]}")

    # llama-bench emits JSON array on stdout
    rows = json.loads(out)
    workloads: Dict[str, Any] = {}
    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        samples_ts = [float(x) for x in row.get("samples_ts", [])]
        samples_ns = [float(x) for x in row.get("samples_ns", [])]
        if n_prompt > 0 and n_gen == 0:
            key = f"pp{n_prompt}"
        elif n_gen > 0 and n_prompt == 0:
            key = f"tg{n_gen}"
        else:
            key = f"pg{n_prompt}_{n_gen}"
        workloads[key] = {
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "tok_per_s": summarize_samples(samples_ts),
            "latency_ms": summarize_samples([ns / 1e6 for ns in samples_ns]),
            "llama_bench_avg_ts": row.get("avg_ts"),
            "llama_bench_stddev_ts": row.get("stddev_ts"),
        }

    return {
        "engine": "llama_bench",
        "command": cmd,
        "elapsed_s": round(elapsed_s, 3),
        "model_size_bytes": rows[0].get("model_size") if rows else None,
        "model_n_params": rows[0].get("model_n_params") if rows else None,
        "build_commit": rows[0].get("build_commit") if rows else None,
        "workloads": workloads,
    }


# ---------------------------------------------------------------------------
# Engine 2 & 3: llama-server (standard B=1 and MTP draft-mtp)
# ---------------------------------------------------------------------------
def _build_exact_token_prompt_llama(session: LlamaServerSession, n_tokens: int) -> List[int]:
    unit_tokens = session.tokenize(SYNTH_CORPUS_UNIT, add_special=False)
    if not unit_tokens:
        raise RuntimeError("llama-server /tokenize returned empty tokens for SYNTH_CORPUS_UNIT")
    reps = (n_tokens // len(unit_tokens)) + 2
    return (unit_tokens * reps)[:n_tokens]


def _extract_llama_top_k(resp: Dict[str, Any]) -> List[Dict[str, Any]]:
    probs_list = resp.get("completion_probabilities") or []
    out: List[Dict[str, Any]] = []
    for step_idx, item in enumerate(probs_list):
        top_entries = []
        raw_top = item.get("top_logprobs") or item.get("probs") or []
        for entry in raw_top:
            top_entries.append(
                {
                    "token_id": entry.get("id"),
                    "token": entry.get("token", entry.get("tok_str")),
                    "logprob": entry.get("logprob"),
                    "prob": entry.get("prob"),
                }
            )
        out.append(
            {
                "step": step_idx,
                "chosen_id": item.get("id"),
                "chosen_token": item.get("token", item.get("content")),
                "chosen_logprob": item.get("logprob"),
                "top_k": top_entries,
            }
        )
    return out


def run_llama_server_mode(
    mode_name: str,
    llama_bin_dir: Path,
    gguf: Path,
    mtp_gguf: Optional[Path],
    pp_lengths: Sequence[int],
    tg_lengths: Sequence[int],
    runs: int,
    warmup: int,
    seed: int,
    temp: float,
    ctx_size: int,
    mtp_draft_max: int,
    top_k_logits: int,
    parity_tokens: int,
    run_bench: bool,
    run_parity: bool,
    log_dir: Path,
) -> Dict[str, Any]:
    server_bin = llama_bin_dir / "llama-server"
    port = _find_free_port()
    cmd = [
        str(server_bin),
        "-m",
        str(gguf),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        str(ctx_size),
        "-b",
        "2048",
        "-ub",
        "512",
        "-np",
        "1",
        "--no-webui",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if mode_name == "llama_mtp":
        cmd.extend(
            [
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                str(mtp_draft_max),
                "--spec-draft-sampling",
                "greedy",
            ]
        )
        if mtp_gguf is not None and mtp_gguf.is_file():
            cmd.extend(
                [
                    "--spec-draft-model",
                    str(mtp_gguf),
                    "--spec-draft-ngl",
                    "99",
                ]
            )

    log_path = log_dir / f"{mode_name}_server.log"
    print(f"[{mode_name}] Starting server: {' '.join(cmd)}", flush=True)

    result: Dict[str, Any] = {
        "engine": mode_name,
        "command": cmd,
        "server_log": str(log_path),
        "workloads": {},
        "parity": [],
        "peak_rss_gib": None,
    }

    with LlamaServerSession(cmd, port, log_path) as srv:
        # Benchmarks
        if run_bench:
            # Prompt processing benchmarks (pp512, pp2048) with n_predict=1
            for pp in pp_lengths:
                prompt_ids = _build_exact_token_prompt_llama(srv, pp)
                pp_tps_samples: List[float] = []
                ttft_ms_samples: List[float] = []
                for it in range(warmup + runs):
                    t0 = time.perf_counter()
                    resp = srv.completion(
                        {
                            "prompt": prompt_ids,
                            "n_predict": 1,
                            "temperature": temp,
                            "seed": seed,
                            "cache_prompt": False,
                            "ignore_eos": True,
                        }
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    timings = resp.get("timings", {})
                    p_tps = float(timings.get("prompt_per_second", 0.0))
                    p_ms = float(timings.get("prompt_ms", wall_ms))
                    if it >= warmup:
                        pp_tps_samples.append(p_tps)
                        ttft_ms_samples.append(p_ms)
                result["workloads"][f"pp{pp}"] = {
                    "n_prompt": pp,
                    "n_gen": 1,
                    "tok_per_s": summarize_samples(pp_tps_samples),
                    "ttft_ms": summarize_samples(ttft_ms_samples),
                }
                print(
                    f"[{mode_name}] pp{pp}: median={result['workloads'][f'pp{pp}']['tok_per_s']['median']:.2f} tok/s "
                    f"(TTFT={result['workloads'][f'pp{pp}']['ttft_ms']['median']:.1f} ms)",
                    flush=True,
                )

            # Token generation benchmarks (tg128, tg256)
            tg_prompt_ids = srv.tokenize(TG_BENCH_PROMPT, add_special=False)
            for tg in tg_lengths:
                tg_tps_samples: List[float] = []
                tg_ms_samples: List[float] = []
                ttft_ms_samples = []
                accept_rates: List[float] = []
                draft_ns: List[int] = []
                accepted_ns: List[int] = []
                for it in range(warmup + runs):
                    resp = srv.completion(
                        {
                            "prompt": tg_prompt_ids,
                            "n_predict": tg,
                            "temperature": temp,
                            "seed": seed,
                            "cache_prompt": False,
                            "ignore_eos": True,
                        }
                    )
                    timings = resp.get("timings", {})
                    g_tps = float(timings.get("predicted_per_second", 0.0))
                    g_ms = float(timings.get("predicted_ms", 0.0))
                    p_ms = float(timings.get("prompt_ms", 0.0))
                    d_n = int(timings.get("draft_n") or 0)
                    d_acc = int(timings.get("draft_n_accepted") or 0)
                    if it >= warmup:
                        tg_tps_samples.append(g_tps)
                        tg_ms_samples.append(g_ms)
                        ttft_ms_samples.append(p_ms)
                        if d_n > 0:
                            draft_ns.append(d_n)
                            accepted_ns.append(d_acc)
                            accept_rates.append(d_acc / d_n)
                entry: Dict[str, Any] = {
                    "n_prompt": len(tg_prompt_ids),
                    "n_gen": tg,
                    "tok_per_s": summarize_samples(tg_tps_samples),
                    "gen_ms": summarize_samples(tg_ms_samples),
                    "ttft_ms": summarize_samples(ttft_ms_samples),
                }
                if accept_rates:
                    entry["mtp_accept_rate"] = summarize_samples(accept_rates)
                    entry["mtp_draft_n_total"] = sum(draft_ns)
                    entry["mtp_accepted_n_total"] = sum(accepted_ns)
                    # Mean accepted tokens per target verification pass: 1 + E[accepted per draft step]
                    entry["mtp_avg_accept_rate"] = round(sum(accepted_ns) / max(sum(draft_ns), 1), 4)
                result["workloads"][f"tg{tg}"] = entry
                extra = ""
                if accept_rates:
                    extra = f" | MTP accept={entry['mtp_avg_accept_rate']*100:.1f}%"
                print(
                    f"[{mode_name}] tg{tg}: median={entry['tok_per_s']['median']:.2f} tok/s{extra}",
                    flush=True,
                )

        # Deterministic Parity Oracle Prompts
        if run_parity:
            for p_spec in PARITY_PROMPTS:
                prompt_ids = srv.tokenize(p_spec["prompt"], add_special=False)
                resp = srv.completion(
                    {
                        "prompt": prompt_ids,
                        "n_predict": parity_tokens,
                        "temperature": 0.0,
                        "seed": seed,
                        "cache_prompt": False,
                        "return_tokens": True,
                        "n_probs": top_k_logits,
                        "post_sampling_probs": False,
                        "ignore_eos": False,
                    }
                )
                timings = resp.get("timings", {})
                gen_ids = [int(t) for t in resp.get("tokens", [])]
                d_n = int(timings.get("draft_n") or 0)
                d_acc = int(timings.get("draft_n_accepted") or 0)
                parity_rec = {
                    "prompt_id": p_spec["id"],
                    "category": p_spec["category"],
                    "prompt_text": p_spec["prompt"],
                    "prompt_token_ids": prompt_ids,
                    "generated_token_ids": gen_ids,
                    "generated_text": resp.get("content", ""),
                    "stop_type": resp.get("stop_type"),
                    "top_k_logprobs": _extract_llama_top_k(resp),
                    "timings": {
                        "prompt_n": timings.get("prompt_n"),
                        "prompt_ms": timings.get("prompt_ms"),
                        "prompt_per_second": timings.get("prompt_per_second"),
                        "predicted_n": timings.get("predicted_n"),
                        "predicted_ms": timings.get("predicted_ms"),
                        "predicted_per_second": timings.get("predicted_per_second"),
                        "draft_n": d_n,
                        "draft_n_accepted": d_acc,
                        "draft_accept_rate": round(d_acc / d_n, 4) if d_n > 0 else None,
                    },
                }
                result["parity"].append(parity_rec)
                print(
                    f"[{mode_name}] parity/{p_spec['id']}: {len(gen_ids)} tokens | "
                    f"gen={timings.get('predicted_per_second', 0.0):.2f} tok/s",
                    flush=True,
                )

        srv.sample_rss()
        result["peak_rss_gib"] = round(srv.peak_rss_bytes / (1024**3), 3)

    return result


# ---------------------------------------------------------------------------
# Engine 4: MLX (mlx-vlm / mlx-lm on mlx-4bit with Metal NAX + wired_limit)
# ---------------------------------------------------------------------------
def _run_mlx_in_process(
    mlx_dir: Path,
    pp_lengths: Sequence[int],
    tg_lengths: Sequence[int],
    runs: int,
    warmup: int,
    seed: int,
    temp: float,
    top_k_logits: int,
    parity_tokens: int,
    run_bench: bool,
    run_parity: bool,
) -> Dict[str, Any]:
    import mlx.core as mx  # type: ignore

    cfg_path = mlx_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    model_type = str(cfg.get("model_type", ""))

    mx.random.seed(seed)

    # Prefer mlx-vlm for qwen4 / qwen4_moe / qwen4_exp / VLM checkpoints; fallback to mlx-lm
    backend_used = None
    model = None
    tokenizer = None
    gen_step_fn = None
    wired_limit_ctx = None
    gen_stream = None

    use_vlm_first = any(
        k in model_type.lower() for k in ("qwen4", "vl", "vision", "omni")
    ) or ("vision_config" in cfg)

    errors: List[str] = []
    order = ["mlx_vlm", "mlx_lm"] if use_vlm_first else ["mlx_lm", "mlx_vlm"]
    for cand in order:
        try:
            if cand == "mlx_vlm":
                import importlib
                import mlx_vlm  # type: ignore
                from mlx_vlm.generate.common import wired_limit  # type: ignore

                vgen = importlib.import_module("mlx_vlm.generate")
                print(f"[mlx] Loading {mlx_dir} via mlx_vlm (model_type={model_type})...", flush=True)
                model, processor = mlx_vlm.load(str(mlx_dir))
                tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
                gen_step_fn = vgen.generate_step
                wired_limit_ctx = wired_limit
                gen_stream = getattr(mlx_vlm, "_generation_stream", mx.default_stream(mx.gpu))
                backend_used = "mlx_vlm"
                break
            else:
                import importlib
                import mlx_lm  # type: ignore
                from mlx_lm.generate import wired_limit  # type: ignore

                lgen = importlib.import_module("mlx_lm.generate")
                print(f"[mlx] Loading {mlx_dir} via mlx_lm (model_type={model_type})...", flush=True)
                model, tokenizer = mlx_lm.load(str(mlx_dir))
                gen_step_fn = lgen.generate_step
                wired_limit_ctx = wired_limit
                gen_stream = mx.default_stream(mx.gpu)
                backend_used = "mlx_lm"
                break
        except Exception as exc:
            errors.append(f"{cand}: {exc}")

    if model is None or tokenizer is None or gen_step_fn is None:
        raise RuntimeError(f"Failed to load MLX model at {mlx_dir}: {'; '.join(errors)}")

    # Resolve EOS token IDs cleanly
    eos_ids = set()
    if hasattr(tokenizer, "eos_token_ids") and tokenizer.eos_token_ids:
        eos_ids.update(int(x) for x in tokenizer.eos_token_ids)
    elif getattr(tokenizer, "eos_token_id", None) is not None:
        val = tokenizer.eos_token_id
        if isinstance(val, (list, tuple, set)):
            eos_ids.update(int(x) for x in val)
        else:
            eos_ids.add(int(val))

    def encode_raw(text: str) -> List[int]:
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]

    def decode_ids(ids: List[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=False)

    def extract_top_k_from_logprobs(lp: Any, k: int) -> List[Dict[str, Any]]:
        if lp is None or k <= 0:
            return []
        arr = lp.reshape(-1)
        # Fast top-k on device via argpartition
        k_eff = min(k, int(arr.shape[0]))
        part_idx = mx.argpartition(-arr, kth=k_eff - 1)[:k_eff]
        part_vals = arr[part_idx]
        mx.eval(part_idx, part_vals)
        idxs = part_idx.tolist()
        vals = part_vals.tolist()
        pairs = sorted(zip(idxs, vals), key=lambda kv: kv[1], reverse=True)
        out = []
        for tid, lpv in pairs:
            tok_str = tokenizer.decode([int(tid)], skip_special_tokens=False)
            out.append(
                {
                    "token_id": int(tid),
                    "token": tok_str,
                    "logprob": round(float(lpv), 6),
                    "prob": round(float(math.exp(float(lpv))), 6),
                }
            )
        return out

    def run_single_generate(
        token_ids: List[int],
        max_tokens: int,
        stop_on_eos: bool,
        capture_top_k: int,
    ) -> Dict[str, Any]:
        mx.random.seed(seed)
        mx.clear_cache()
        mx.reset_peak_memory()
        mx.synchronize()

        generated: List[int] = []
        top_k_records: List[Dict[str, Any]] = []
        t_start = time.perf_counter()
        t_first: Optional[float] = None

        if backend_used == "mlx_vlm":
            inp = mx.array([token_ids], dtype=mx.int32)
            gen = gen_step_fn(
                inp,
                model,
                pixel_values=None,
                mask=None,
                max_tokens=max_tokens,
                temperature=temp,
                top_p=1.0,
                top_k=0,
                prefill_step_size=2048,
                seed=seed,
            )
        else:
            from mlx_lm.sample_utils import make_sampler  # type: ignore

            inp = mx.array(token_ids, dtype=mx.int32)
            sampler = make_sampler(temp=temp, top_p=1.0, top_k=0)
            gen = gen_step_fn(
                inp,
                model,
                max_tokens=max_tokens,
                sampler=sampler,
                prefill_step_size=2048,
            )

        for step_idx, (tok, logprobs) in enumerate(gen):
            tid = int(tok.item()) if hasattr(tok, "item") else int(tok)
            if step_idx == 0:
                t_first = time.perf_counter()
            if stop_on_eos and tid in eos_ids:
                break
            generated.append(tid)
            if capture_top_k > 0:
                top_k_entries = extract_top_k_from_logprobs(logprobs, capture_top_k)
                chosen_lp = None
                if logprobs is not None:
                    val = logprobs.reshape(-1)[tid]
                    mx.eval(val)
                    chosen_lp = round(float(val.item()), 6)
                top_k_records.append(
                    {
                        "step": step_idx,
                        "chosen_id": tid,
                        "chosen_token": tokenizer.decode([tid], skip_special_tokens=False),
                        "chosen_logprob": chosen_lp,
                        "top_k": top_k_entries,
                    }
                )

        mx.synchronize()
        t_end = time.perf_counter()
        peak_mem_gb = mx.get_peak_memory() / 1e9
        mx.clear_cache()

        if t_first is None:
            t_first = t_end
        ttft_s = max(t_first - t_start, 1e-9)
        decode_s = max(t_end - t_first, 1e-9)
        n_decode = max(len(generated) - 1, 0)
        return {
            "generated_token_ids": generated,
            "top_k_logprobs": top_k_records,
            "n_prompt": len(token_ids),
            "n_generated": len(generated),
            "ttft_ms": ttft_s * 1000.0,
            "prompt_tps": len(token_ids) / ttft_s,
            "decode_ms": decode_s * 1000.0,
            "gen_tps": (n_decode / decode_s) if n_decode > 0 else 0.0,
            "peak_memory_gb": peak_mem_gb,
        }

    result: Dict[str, Any] = {
        "engine": "mlx",
        "mlx_backend": backend_used,
        "mlx_version": mx.__version__,
        "model_type": model_type,
        "device_info": mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info(),
        "nax_available": mx.metal.is_nax_available() if hasattr(mx.metal, "is_nax_available") else None,
        "workloads": {},
        "parity": [],
        "peak_memory_gb": 0.0,
    }

    with wired_limit_ctx(model, [gen_stream]):
        if run_bench:
            unit_ids = encode_raw(SYNTH_CORPUS_UNIT)
            for pp in pp_lengths:
                reps = (pp // len(unit_ids)) + 2
                prompt_ids = (unit_ids * reps)[:pp]
                pp_tps_s: List[float] = []
                ttft_s: List[float] = []
                peak_s: List[float] = []
                for it in range(warmup + runs):
                    r = run_single_generate(prompt_ids, max_tokens=1, stop_on_eos=False, capture_top_k=0)
                    if it >= warmup:
                        pp_tps_s.append(r["prompt_tps"])
                        ttft_s.append(r["ttft_ms"])
                        peak_s.append(r["peak_memory_gb"])
                        result["peak_memory_gb"] = max(result["peak_memory_gb"], r["peak_memory_gb"])
                result["workloads"][f"pp{pp}"] = {
                    "n_prompt": pp,
                    "n_gen": 1,
                    "tok_per_s": summarize_samples(pp_tps_s),
                    "ttft_ms": summarize_samples(ttft_s),
                    "peak_memory_gb": summarize_samples(peak_s),
                }
                print(
                    f"[mlx/{backend_used}] pp{pp}: median={result['workloads'][f'pp{pp}']['tok_per_s']['median']:.2f} tok/s "
                    f"(TTFT={result['workloads'][f'pp{pp}']['ttft_ms']['median']:.1f} ms, "
                    f"peak={result['workloads'][f'pp{pp}']['peak_memory_gb']['median']:.2f} GB)",
                    flush=True,
                )

            tg_prompt_ids = encode_raw(TG_BENCH_PROMPT)
            for tg in tg_lengths:
                tg_tps_s: List[float] = []
                tg_ms_s: List[float] = []
                ttft_s = []
                peak_s = []
                for it in range(warmup + runs):
                    # +1 token so token 0 completes prefill and tokens 1..tg measure exactly `tg` decode steps
                    r = run_single_generate(
                        tg_prompt_ids, max_tokens=tg + 1, stop_on_eos=False, capture_top_k=0
                    )
                    if it >= warmup:
                        tg_tps_s.append(r["gen_tps"])
                        tg_ms_s.append(r["decode_ms"])
                        ttft_s.append(r["ttft_ms"])
                        peak_s.append(r["peak_memory_gb"])
                        result["peak_memory_gb"] = max(result["peak_memory_gb"], r["peak_memory_gb"])
                result["workloads"][f"tg{tg}"] = {
                    "n_prompt": len(tg_prompt_ids),
                    "n_gen": tg,
                    "tok_per_s": summarize_samples(tg_tps_s),
                    "gen_ms": summarize_samples(tg_ms_s),
                    "ttft_ms": summarize_samples(ttft_s),
                    "peak_memory_gb": summarize_samples(peak_s),
                }
                print(
                    f"[mlx/{backend_used}] tg{tg}: median={result['workloads'][f'tg{tg}']['tok_per_s']['median']:.2f} tok/s "
                    f"(peak={result['workloads'][f'tg{tg}']['peak_memory_gb']['median']:.2f} GB)",
                    flush=True,
                )

        if run_parity:
            for p_spec in PARITY_PROMPTS:
                prompt_ids = encode_raw(p_spec["prompt"])
                r = run_single_generate(
                    prompt_ids,
                    max_tokens=parity_tokens,
                    stop_on_eos=True,
                    capture_top_k=top_k_logits,
                )
                result["peak_memory_gb"] = max(result["peak_memory_gb"], r["peak_memory_gb"])
                gen_ids = r["generated_token_ids"]
                result["parity"].append(
                    {
                        "prompt_id": p_spec["id"],
                        "category": p_spec["category"],
                        "prompt_text": p_spec["prompt"],
                        "prompt_token_ids": prompt_ids,
                        "generated_token_ids": gen_ids,
                        "generated_text": decode_ids(gen_ids),
                        "top_k_logprobs": r["top_k_logprobs"],
                        "timings": {
                            "prompt_n": r["n_prompt"],
                            "ttft_ms": round(r["ttft_ms"], 3),
                            "prompt_per_second": round(r["prompt_tps"], 3),
                            "predicted_n": r["n_generated"],
                            "predicted_ms": round(r["decode_ms"], 3),
                            "predicted_per_second": round(r["gen_tps"], 3),
                            "peak_memory_gb": round(r["peak_memory_gb"], 3),
                        },
                    }
                )
                print(
                    f"[mlx/{backend_used}] parity/{p_spec['id']}: {len(gen_ids)} tokens | "
                    f"gen={r['gen_tps']:.2f} tok/s",
                    flush=True,
                )

    result["peak_memory_gb"] = round(result["peak_memory_gb"], 3)
    return result


def run_mlx_isolated(args: argparse.Namespace, pp_lengths: Sequence[int], tg_lengths: Sequence[int]) -> Dict[str, Any]:
    """Run MLX benchmark in isolated mlx-bench-venv subprocess so unified memory is completely clean."""
    with tempfile.NamedTemporaryFile(prefix="mlx_rivals_", suffix=".json", delete=False) as tf:
        tmp_out = Path(tf.name)
    try:
        cmd = [
            str(args.mlx_python),
            str(Path(__file__).resolve()),
            "--_mlx-worker-out",
            str(tmp_out),
            "--mlx-dir",
            str(args.mlx_dir),
            "--pp",
            ",".join(str(x) for x in pp_lengths),
            "--tg",
            ",".join(str(x) for x in tg_lengths),
            "--runs",
            str(args.runs),
            "--warmup",
            str(args.warmup),
            "--seed",
            str(args.seed),
            "--temp",
            str(args.temp),
            "--top-k-logits",
            str(args.top_k_logits),
            "--parity-tokens",
            str(args.parity_tokens),
        ]
        if args.skip_parity:
            cmd.append("--skip-parity")
        if args.parity_only:
            cmd.append("--parity-only")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"MLX worker failed with exit code {proc.returncode}")
        return json.loads(tmp_out.read_text())
    finally:
        if tmp_out.exists():
            tmp_out.unlink()


# ---------------------------------------------------------------------------
# Cross-engine parity verification & Markdown table
# ---------------------------------------------------------------------------
def compare_parity(results_by_engine: Dict[str, Any]) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    if "llama_std" in results_by_engine and "llama_mtp" in results_by_engine:
        std_map = {p["prompt_id"]: p for p in results_by_engine["llama_std"].get("parity", [])}
        mtp_map = {p["prompt_id"]: p for p in results_by_engine["llama_mtp"].get("parity", [])}
        checks = {}
        for pid, s_rec in std_map.items():
            if pid not in mtp_map:
                continue
            m_rec = mtp_map[pid]
            s_ids = s_rec["generated_token_ids"]
            m_ids = m_rec["generated_token_ids"]
            n_min = min(len(s_ids), len(m_ids))
            first_diff = next((i for i in range(n_min) if s_ids[i] != m_ids[i]), None)
            exact = (s_ids == m_ids)
            checks[pid] = {
                "exact_token_match": exact,
                "std_len": len(s_ids),
                "mtp_len": len(m_ids),
                "first_diff_idx": first_diff,
            }
        report["llama_std_vs_llama_mtp"] = checks
    return report


def format_markdown_summary(summary: Dict[str, Any], pp_lengths: Sequence[int], tg_lengths: Sequence[int]) -> str:
    cols = [f"pp{p}" for p in pp_lengths] + [f"tg{t}" for t in tg_lengths]
    header = "| Engine | " + " | ".join(f"{c} (med ± IQR tok/s)" for c in cols) + " | Peak Mem |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|---:|"
    lines = [header, sep]
    for eng_name, data in summary.get("engines", {}).items():
        if "error" in data or data.get("skipped"):
            status = data.get("skip_reason") or data.get("error", "skipped")
            lines.append(f"| `{eng_name}` | " + " | ".join(["—"] * len(cols)) + f" | {status} |")
            continue
        w = data.get("workloads", {})
        cells = []
        for c in cols:
            if c in w and w[c].get("tok_per_s", {}).get("n", 0) > 0:
                s = w[c]["tok_per_s"]
                cell = f"{s['median']:.1f} ± {s['iqr']:.1f}"
                if "mtp_avg_accept_rate" in w[c]:
                    cell += f" ({w[c]['mtp_avg_accept_rate']*100:.0f}% acc)"
                cells.append(cell)
            else:
                cells.append("—")
        mem = data.get("peak_memory_gb") or data.get("peak_rss_gib")
        mem_str = f"{mem:.2f} GB" if isinstance(mem, (int, float)) and mem > 0 else "—"
        lines.append(f"| `{eng_name}` | " + " | ".join(cells) + f" | {mem_str} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Standardized Rival Benchmark & Parity Oracle Runner (llama.cpp Metal 4 + MTP, MLX NAX)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run pre-flight checks for binaries, Metal 4 / NAX detection, and model weights without benchmarking.",
    )
    parser.add_argument(
        "--engines",
        default="all",
        help="Comma-separated list from {llama_bench,llama_std,llama_mtp,mlx} or 'all' (default: all)",
    )
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--mtp-gguf", type=Path, default=DEFAULT_MTP_GGUF)
    parser.add_argument("--mlx-dir", type=Path, default=DEFAULT_MLX_DIR)
    parser.add_argument("--llama-bin-dir", type=Path, default=DEFAULT_LLAMA_BIN_DIR)
    parser.add_argument("--mlx-python", type=Path, default=DEFAULT_MLX_PYTHON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pp", default="512,2048", help="Prompt lengths (default: 512,2048)")
    parser.add_argument("--tg", default="128,256", help="Generation lengths (default: 128,256)")
    parser.add_argument("--runs", type=int, default=5, help="Paired timed runs per workload (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per workload (default: 1)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy)")
    parser.add_argument("--ctx-size", type=int, default=4096, help="Context size for llama-server (default: 4096)")
    parser.add_argument("--mtp-draft-max", type=int, default=3, help="MTP --spec-draft-n-max (default: 3)")
    parser.add_argument("--top-k-logits", type=int, default=5, help="Top-k logprobs saved for parity prompts (default: 5)")
    parser.add_argument("--parity-tokens", type=int, default=128, help="Max tokens per parity prompt (default: 128)")
    parser.add_argument("--skip-parity", action="store_true", help="Skip parity oracle prompts")
    parser.add_argument("--parity-only", action="store_true", help="Run only parity oracle prompts")
    parser.add_argument("--_mlx-worker-out", type=Path, default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()
    pp_lengths = parse_int_list(args.pp)
    tg_lengths = parse_int_list(args.tg)

    # Internal isolated MLX worker mode
    if args._mlx_worker_out is not None:
        res = _run_mlx_in_process(
            mlx_dir=args.mlx_dir,
            pp_lengths=pp_lengths,
            tg_lengths=tg_lengths,
            runs=args.runs,
            warmup=args.warmup,
            seed=args.seed,
            temp=args.temp,
            top_k_logits=args.top_k_logits,
            parity_tokens=args.parity_tokens,
            run_bench=not args.parity_only,
            run_parity=not args.skip_parity,
        )
        args._mlx_worker_out.write_text(json.dumps(res, indent=2))
        return 0

    sys_info = collect_system_info()
    llama_env = probe_llama_env(args.llama_bin_dir)
    mlx_env = probe_mlx_env(args.mlx_python)
    weights = check_weights(args.gguf, args.mtp_gguf, args.mlx_dir)

    if args.check:
        report = {
            "system": sys_info,
            "llama_cpp": llama_env,
            "mlx": mlx_env,
            "weights": weights,
            "protocol": {
                "pp_lengths": pp_lengths,
                "tg_lengths": tg_lengths,
                "runs": args.runs,
                "warmup": args.warmup,
                "seed": args.seed,
                "temp": args.temp,
                "parity_prompts": [p["id"] for p in PARITY_PROMPTS],
                "top_k_logits": args.top_k_logits,
            },
        }
        print(json.dumps(report, indent=2))
        return 0

    all_engines = ["llama_bench", "llama_std", "llama_mtp", "mlx"]
    selected = all_engines if args.engines.strip().lower() == "all" else [
        e.strip() for e in args.engines.split(",") if e.strip()
    ]
    for e in selected:
        if e not in all_engines:
            parser.error(f"Unknown engine '{e}'. Valid choices: {', '.join(all_engines)}, all")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_dir / f"logs_{ts}"

    summary: Dict[str, Any] = {
        "schema_version": "1.0",
        "system": sys_info,
        "llama_cpp": llama_env,
        "mlx": mlx_env,
        "weights": weights,
        "protocol": {
            "pp_lengths": pp_lengths,
            "tg_lengths": tg_lengths,
            "runs": args.runs,
            "warmup": args.warmup,
            "seed": args.seed,
            "temp": args.temp,
            "ctx_size": args.ctx_size,
            "mtp_draft_max": args.mtp_draft_max,
            "parity_tokens": args.parity_tokens,
            "top_k_logits": args.top_k_logits,
            "parity_prompts": PARITY_PROMPTS,
        },
        "engines": {},
        "parity_comparison": {},
    }

    run_bench = not args.parity_only
    run_parity = not args.skip_parity

    for eng in selected:
        if eng == "llama_bench":
            if not run_bench:
                summary["engines"][eng] = {"skipped": True, "skip_reason": "parity-only"}
                continue
            if not weights["gguf"]["exists"]:
                summary["engines"][eng] = {"skipped": True, "skip_reason": f"missing {args.gguf}"}
                continue
            try:
                summary["engines"][eng] = run_llama_bench(
                    args.llama_bin_dir, args.gguf, pp_lengths, tg_lengths, args.runs
                )
            except Exception as exc:
                summary["engines"][eng] = {"error": str(exc)}

        elif eng == "llama_std":
            if not weights["gguf"]["exists"]:
                summary["engines"][eng] = {"skipped": True, "skip_reason": f"missing {args.gguf}"}
                continue
            try:
                summary["engines"][eng] = run_llama_server_mode(
                    mode_name="llama_std",
                    llama_bin_dir=args.llama_bin_dir,
                    gguf=args.gguf,
                    mtp_gguf=None,
                    pp_lengths=pp_lengths,
                    tg_lengths=tg_lengths,
                    runs=args.runs,
                    warmup=args.warmup,
                    seed=args.seed,
                    temp=args.temp,
                    ctx_size=args.ctx_size,
                    mtp_draft_max=args.mtp_draft_max,
                    top_k_logits=args.top_k_logits,
                    parity_tokens=args.parity_tokens,
                    run_bench=run_bench,
                    run_parity=run_parity,
                    log_dir=log_dir,
                )
            except Exception as exc:
                summary["engines"][eng] = {"error": str(exc)}

        elif eng == "llama_mtp":
            if not weights["gguf"]["exists"]:
                summary["engines"][eng] = {"skipped": True, "skip_reason": f"missing {args.gguf}"}
                continue
            if not weights["mtp_gguf"]["exists"]:
                summary["engines"][eng] = {"skipped": True, "skip_reason": f"missing {args.mtp_gguf}"}
                continue
            try:
                summary["engines"][eng] = run_llama_server_mode(
                    mode_name="llama_mtp",
                    llama_bin_dir=args.llama_bin_dir,
                    gguf=args.gguf,
                    mtp_gguf=args.mtp_gguf,
                    pp_lengths=pp_lengths,
                    tg_lengths=tg_lengths,
                    runs=args.runs,
                    warmup=args.warmup,
                    seed=args.seed,
                    temp=args.temp,
                    ctx_size=args.ctx_size,
                    mtp_draft_max=args.mtp_draft_max,
                    top_k_logits=args.top_k_logits,
                    parity_tokens=args.parity_tokens,
                    run_bench=run_bench,
                    run_parity=run_parity,
                    log_dir=log_dir,
                )
            except Exception as exc:
                summary["engines"][eng] = {"error": str(exc)}

        elif eng == "mlx":
            if not weights["mlx_4bit"]["exists"]:
                summary["engines"][eng] = {"skipped": True, "skip_reason": f"missing {args.mlx_dir}"}
                continue
            try:
                summary["engines"][eng] = run_mlx_isolated(args, pp_lengths, tg_lengths)
            except Exception as exc:
                summary["engines"][eng] = {"error": str(exc)}

    summary["parity_comparison"] = compare_parity(summary["engines"])

    out_json = args.output_dir / f"rivals_{ts}.json"
    latest_json = args.output_dir / "latest.json"
    out_md = args.output_dir / f"rivals_{ts}.md"
    md_table = format_markdown_summary(summary, pp_lengths, tg_lengths)

    out_json.write_text(json.dumps(summary, indent=2))
    latest_json.write_text(json.dumps(summary, indent=2))
    out_md.write_text(md_table + "\n")

    print("\n=== RIVAL BENCHMARK SUMMARY ===")
    print(md_table)
    print(f"\nSaved JSON: {out_json}")
    print(f"Saved MD:   {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
