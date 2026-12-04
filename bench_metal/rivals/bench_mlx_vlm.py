import json, time
from pathlib import Path
import mlx.core as mx
import mlx_lm
import mlx_lm.utils as mlxu
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler

# Map HF model_type "qwen4_moe" -> Apple's first-party mlx_lm.models.qwen4_exp!
mlxu.MODEL_REMAPPING["qwen4_moe"] = "qwen4_exp"
mlxu.MODEL_REMAPPING["qwen4_moe_text"] = "qwen4_exp"

MODEL_DIR = "/Users/omen/models/qwen4-35b-a3b/mlx-4bit"
OUT_JSON  = "/Users/omen/eureka-engine/bench_metal/rivals/results/mlx_baseline.json"

print(f"[mlx] MLX {mx.__version__} | mlx_lm {mlx_lm.__version__} | NAX={mx.metal.is_nax_available()}", flush=True)
t0 = time.perf_counter()
model, tok = mlx_lm.load(MODEL_DIR)
load_ms = (time.perf_counter() - t0) * 1000.0
print(f"[mlx] Loaded {MODEL_DIR} via mlx_lm (qwen4_exp) in {load_ms:.1f} ms", flush=True)

greedy = make_sampler(temp=0.0)

def bench_ids(prompt_ids, max_tokens, runs=3, label=""):
    # Warmup
    for _ in stream_generate(model, tok, prompt_ids[:64], max_tokens=8, sampler=greedy):
        pass
    mx.clear_cache()
    pp_list, tg_list, peak_list = [], [], []
    for r in range(runs):
        mx.reset_peak_memory()
        last = None
        for resp in stream_generate(model, tok, prompt_ids, max_tokens=max_tokens, sampler=greedy):
            last = resp
        mx.synchronize()
        pp_list.append(float(last.prompt_tps))
        tg_list.append(float(last.generation_tps))
        peak_list.append(float(last.peak_memory))
        print(f"  [{label}] run {r+1}: pp{last.prompt_tokens}={last.prompt_tps:.2f} tok/s | tg{last.generation_tokens}={last.generation_tps:.2f} tok/s | peak={last.peak_memory:.2f} GB", flush=True)
    return {
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": max_tokens,
        "pp_tps": pp_list,
        "tg_tps": tg_list,
        "pp_median": sorted(pp_list)[len(pp_list)//2],
        "tg_median": sorted(tg_list)[len(tg_list)//2],
        "peak_gb": max(peak_list),
    }

p512  = [1000 + (i * 131) % 30000 for i in range(512)]
p2048 = [1000 + (i * 131) % 30000 for i in range(2048)]

out = {
    "mlx_version": mx.__version__,
    "mlx_lm_version": mlx_lm.__version__,
    "nax_available": bool(mx.metal.is_nax_available()),
    "load_ms": round(load_ms, 2),
    "bench": {},
    "parity": {},
}
out["bench"]["pp512_tg128"]  = bench_ids(p512,  128, runs=3, label="pp512_tg128")
out["bench"]["pp2048_tg256"] = bench_ids(p2048, 256, runs=2, label="pp2048_tg256")

prompts = {
    "factual": "The capital of France is",
    "code": "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
    "math": "Let us solve the equation 3x + 7 = 22 step by step.\nStep 1:",
}
for name, ptxt in prompts.items():
    pids = tok.encode(ptxt, add_special_tokens=False)
    gen_ids, pieces = [], []
    last = None
    for resp in stream_generate(model, tok, pids, max_tokens=128, sampler=greedy):
        gen_ids.append(int(resp.token))
        pieces.append(resp.text)
        last = resp
    text = "".join(pieces)
    out["parity"][name] = {
        "prompt": ptxt,
        "prompt_ids": pids,
        "gen_ids": gen_ids,
        "text": text,
        "pp_tps": float(last.prompt_tps) if last else 0.0,
        "tg_tps": float(last.generation_tps) if last else 0.0,
    }
    print(f"  [parity/{name}] tg={out['parity'][name]['tg_tps']:.2f} tok/s | text={text[:80]!r}", flush=True)

Path(OUT_JSON).write_text(json.dumps(out, indent=2))
print(f"[mlx] Saved -> {OUT_JSON}", flush=True)
