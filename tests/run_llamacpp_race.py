#!/usr/bin/env python3
"""Measure exact same-prompt per-token timestamps from stock llama.cpp llama-server on RTX 3090."""
import json, pathlib, subprocess, time, urllib.request, sys

LLAMA_SERVER = "/home/omen/llama-d1-src/build/bin/llama-server"
GGUF = "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
OUT = pathlib.Path("/var/tmp/rtx3090-gemma4-race/llamacpp_timestamps.json")
PORT = 18089

PROMPTS = {
    "math": (
        "Derive the closed-form solution to the linear recurrence a_n = 5*a_{n-1} - 6*a_{n-2} "
        "with initial conditions a_0 = 2 and a_1 = 5. Prove the formula by mathematical induction, "
        "verify it for n = 0, 1, 2, 3, 4, 5, and compute a_10 and the partial sum S_10 = sum_{k=0}^{10} a_k step by step."
    ),
    "json": (
        "Output a strictly valid JSON array of 12 major world cities (Paris, Tokyo, London, New York, "
        "Lagos, Seoul, Berlin, Sydney, Toronto, Singapore, Sao Paulo, Cairo). Each object must have exact keys: "
        "name, country, continent, population_millions, latitude, longitude, timezone, and top_landmarks (an array of 3 strings). "
        "Do not include markdown fences or any commentary outside the JSON."
    ),
    "code": (
        "Write a clean, self-contained C11 implementation of a fixed-capacity LRU cache using a doubly-linked list "
        "and an open-addressing hash table supporting O(1) lru_get and lru_put operations. "
        "Include structs, helper functions, eviction logic, memory cleanup, and a main() test suite verifying edge cases."
    ),
}

def format_prompt(user_text: str) -> str:
    return f"<|turn>user\n{user_text}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"

def wait_health(proc, timeout=420):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server health timeout")

def run_completion(prompt_str: str, max_tokens: int = 960):
    payload = json.dumps({
        "prompt": prompt_str,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "seed": 0,
        "stream": True,
        "cache_prompt": False,
        "stop": ["<turn|>", "<eos>"],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    ts = []
    pieces = []
    timings = {}
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            now_ms = (time.perf_counter() - t0) * 1000.0
            content = obj.get("content", "")
            if content or (obj.get("tokens") and len(obj["tokens"]) > 0):
                ts.append(round(now_ms, 2))
                pieces.append(content)
            if obj.get("stop"):
                timings = obj.get("timings", {})
                break
    total_ms = (time.perf_counter() - t0) * 1000.0
    n_tok = timings.get("predicted_n", len(ts))
    pred_ms = timings.get("predicted_ms", total_ms - (ts[0] if ts else 0.0))
    pred_per_s = timings.get("predicted_per_second", (n_tok / (pred_ms * 1e-3)) if pred_ms > 0 else 0.0)
    return {
        "n_tokens": n_tok,
        "n_events": len(ts),
        "ttft_ms": round(ts[0], 2) if ts else 0.0,
        "total_ms": round(total_ms, 2),
        "decode_tok_s": round(pred_per_s, 2),
        "e2e_tok_s": round(n_tok / (total_ms * 1e-3), 2) if total_ms > 0 else 0.0,
        "timings": timings,
        "preview": "".join(pieces)[:420],
        "timestamps_ms": ts,
    }

def main():
    cmd = [
        LLAMA_SERVER,
        "-m", GGUF,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-ngl", "99",
        "-c", "4096",
        "-fa", "on",
        "--cache-type-k", "f16",
        "--cache-type-v", "f16",
        "--load-mode", "none",
        "-np", "1",
    ]
    log_f = open("/var/tmp/rtx3090-gemma4-race/llama_server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        t0 = time.monotonic()
        wait_health(proc)
        print(f"llama-server ready in {time.monotonic() - t0:.1f}s", flush=True)
        # Warmup
        _ = run_completion(format_prompt("Say hi."), max_tokens=16)
        results = {"gpu": "NVIDIA GeForce RTX 3090", "engine": "llama.cpp (bd4eeaa0, -ngl 99 -c 4096 -fa on)", "model": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "prompts": {}}
        for name, utext in PROMPTS.items():
            res = run_completion(format_prompt(utext), max_tokens=960)
            results["prompts"][name] = res
            print(f"[llama.cpp {name}] {res['n_tokens']} tok in {res['total_ms']/1000:.2f}s (ttft={res['ttft_ms']:.0f}ms, decode={res['decode_tok_s']:.1f} tok/s, e2e={res['e2e_tok_s']:.1f} tok/s)", flush=True)
        OUT.write_text(json.dumps(results, indent=2))
        print(f"Wrote {OUT}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

if __name__ == "__main__":
    main()
