#!/usr/bin/env python3
"""Local Minsky bridge and paired fold analysis. Only --verify-e2e starts the GPU CLI.

Run the native collector and sanitizer under the house locks before verification.
The Python client acquires the locks for its own server. NumPy suffices for analysis.
Live dispatch also needs CPU PyTorch (available in ~/.venvs/timesfm/bin/python).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

SCRATCH = Path(os.environ.get("G4_SCRATCH_DIR", "/var/tmp/eureka-gemma4-minsky"))
CLI = SCRATCH / "gemma4_minsky_cli"
GGUF = Path("/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
EXPERIMENTS = Path("/home/omen/minsky-register-research/experiments")
MINSKY = EXPERIMENTS / "gemma4_minsky"
BUNDLE = EXPERIMENTS / "gemma4_26b_kline/receipts/kline_26b_bundle"
RECEIPT = MINSKY / "receipts/eureka_26b_cuda_e2e_qual_receipt.json"
# Lane C step3_26b_kline_omni_receipt.json, independent of the directory being tested.
MANIFEST_SHA = "1d0d6e155bc915785a7b041e96e0d4a2c2a9e6fbe403eaaca5f9065e13bd9d91"
SUFFIX = "<channel|>\nFinal Answer:"
ARMS = ("floor_fast_dual", "cand_exact_fold", "cand_fast_fold")
# Pass 2 §4.3, Verdict Gates v2. Class rationale in RULES-BETTER/ELPIS-MARGINS.md.
SEED, REPLICATES, BLOCK = 20261016, 4000, 50
LIMITS = dict(top1_lower=-0.02, equivalent_lower=-0.005, kl_ratio_upper=1.25,
              abs_dnll_upper_nat=0.05, mcnemar_min_p=0.0125)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fnv64_bytes(data: bytes) -> str:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for b in data:
        h = ((h ^ b) * 1099511628211) & mask
    return f"{h:016x}"


class Gemma4MinskyClient:
    """One ordered request stream. Return error objects intact for negative controls."""

    def __init__(self, gguf=GGUF, cli_bin=CLI, ctx=4096):
        command = ["flock", "-w", "30", "/tmp/bend-bench.lock",
                   "flock", "-w", "30", "/tmp/llb-gpu-bench.lock",
                   str(cli_bin), "--gemma4", str(gguf), "--ctx", str(ctx), "--serve-stdio"]
        env = dict(os.environ, TMPDIR=str(SCRATCH), BEND_GPU_CACHE_DIR=str(SCRATCH / "nvrtc"),
                   CUDA_CACHE_PATH=str(SCRATCH / "cuda-cache"), LLB_EXACT="0")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8", env=env)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        if not self.process.stdin.closed:
            self.process.stdin.close()
        self.process.stdout.close()
        code = self.process.wait()
        if code:
            raise RuntimeError(f"Gemma server or lock acquisition exited with status {code}")

    def _request(self, mode, **fields):
        wire = json.dumps(dict(mode=mode, **fields), ensure_ascii=False, allow_nan=False)
        self.process.stdin.write(wire + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Unexpected EOF during {mode}")
        return json.loads(line)

    def reset(self):
        return self._request("reset")

    def minsky_push(self, eager=False):
        return self._request("minsky_push", eager=eager)

    def minsky_pop(self):
        return self._request("minsky_pop")

    def minsky_commit(self):
        return self._request("minsky_commit")

    def load_lora_dir(self, path):
        return self._request("load_lora_dir", path=str(path))

    def load_lora_file(self, path):
        return self._request("load_lora_file", path=str(path))

    def detach_lora(self):
        return self._request("detach_lora")

    def prefill_continue(self, prompt, parse_special=False):
        return self._request("prefill_continue", prompt=prompt, parse_special=parse_special)

    def extract_l25(self, prompt, layer=25):
        return self._request("extract_l25", prompt=prompt, layer=layer)

    def generate_rf(self, prompt, sys="", think=True, max_think_tokens=256,
                    max_answer_tokens=128, reset=True, rf_suffix=SUFFIX):
        return self._request("generate_rf", prompt=prompt, sys=sys, think=think,
                             max_think_tokens=max_think_tokens, max_answer_tokens=max_answer_tokens,
                             reset=reset, rf_suffix=rf_suffix, return_ids=True)


def _mcnemar(b, c):
    """Exact upper binomial tail, including equality and the no-discordance case."""
    n = b + c
    return sum(math.comb(n, k) for k in range(b, n + 1)) / (1 << n)


def _blocks(rows):
    """Stratify resampling by sequence. Never join positions across a boundary."""
    rng = np.random.default_rng(SEED)
    starts, samples, ranges = [], [], []
    offset = 0
    for seq in range(6):
        group = [r for r in rows if r["seq_id"] == seq]
        require(len(group) >= BLOCK, f"Insufficient sequence {seq}")
        first = group[0]["pos"]
        require(all(r["pos"] == first + i and r["domain"] == group[0]["domain"]
                    for i, r in enumerate(group)), f"Gap or duplicate in sequence {seq}")
        ranges.append(dict(seq_id=seq, domain=group[0]["domain"], start=first, count=len(group)))
        base = len(starts)
        starts.extend(range(offset, offset + len(group), BLOCK))
        samples.append(rng.integers(base, len(starts), size=(REPLICATES, len(starts) - base)))
        offset += len(group)
    require(offset == len(rows), "Unexpected sequence ID")
    draws = np.concatenate(samples, axis=1)
    lengths = np.diff(starts + [len(rows)])
    # Keep any final partial block and weight all statistics by actual row count.
    denominators = lengths[draws].sum(axis=1)

    def bootstrap(values):
        totals = np.add.reduceat(values, starts)
        return totals[draws].sum(axis=1) / denominators

    return bootstrap, ranges, len(starts)


def _arm(rows, name):
    data = [r[name] for r in rows]
    for r, m in zip(rows, data):
        require(m["top1_eq"] in (0, 1) and bool(m["top1_eq"]) == (m["top1"] == r["ref_top1"]),
                f"Inconsistent {name} top-1 at {r['seq_id']}/{r['pos']}")
    values = np.array([[m["top1_eq"], m["kl"], m["dnll"], m["margin_change"]]
                       for m in data], dtype=np.float64)
    invalid = np.array([bool(m["has_nonfinite"]) for m in data]) | ~np.isfinite(values).all(axis=1)
    require(np.all(values[~invalid, 1] >= 0), f"Negative KL in {name}")
    return values.T, int(invalid.sum())


def analyze_fold_qualification(jsonl_path):
    """Apply all controls and Verdict Gates v2 (v2core.py) to the same paired block draws."""
    with Path(jsonl_path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    require(len(rows) == 2400, f"Need complete 6x400=2400 matched positions, got {len(rows)}")
    rows.sort(key=lambda r: (r["seq_id"], r["pos"]))
    bootstrap, ranges, blocks = _blocks(rows)
    poison_ok = all(r.get("poison_ok") is True for r in rows)
    margins = np.array([r["ref_margin"] for r in rows], dtype=np.float64)
    require(np.all(np.isfinite(margins) & (margins >= 0)) and
            all(math.isfinite(r["ref_nll"]) for r in rows), "Invalid reference logits")
    floor, bad_floor = _arm(rows, ARMS[0])
    require(not bad_floor, "Non-finite floor cannot calibrate a verdict")
    agree, kl, dnll, change = floor
    floor_kl_draws = bootstrap(kl)
    floor_dnll_draws = bootstrap(dnll)
    floor_flips = int(np.sum(agree == 0))
    # HIGH-2 / v2core.py:59-60: non-degenerate floor requires >=1% disagreement OR (mean KL > 0 and >=5 flips).
    floor_nondegenerate = bool((1.0 - float(agree.mean())) >= 0.01 or
                               (float(kl.mean()) > 0.0 and floor_flips >= 5))
    threshold = 2.0 * float(np.sqrt(np.mean(change ** 2)))
    # HIGH-2 / v2core.py:42: inclusive >= on high-margin threshold.
    high = margins >= threshold

    def interval(draws):
        return np.percentile(draws, [5, 95]).tolist()

    def tri(point, lo, hi, lim, op):
        if op == "<=":
            return "PASS" if hi <= lim else "FAIL" if point > lim else "UNRESOLVED"
        return "PASS" if lo >= lim else "FAIL" if point < lim else "UNRESOLVED"

    def evaluate(candidate, nonfinite=0, poison=True):
        if nonfinite:
            return dict(passed=False, verdict="FAIL", nonfinite=nonfinite, poison_ok=poison,
                        reason="non-finite logits, paired metrics undefined")
        eq, ck, cd, _ = candidate
        delta = eq - agree
        top_diff = float(delta.mean())
        top_ci = interval(bootstrap(delta))
        cand_kl_draws = bootstrap(ck)
        if float(kl.mean()) > 0.0:
            kl_ratio = float(ck.mean() / kl.mean())
            ratio_ci = interval(cand_kl_draws / np.maximum(floor_kl_draws, 1e-300))
        else:
            kl_ratio = float("inf") if float(ck.mean()) > 0.0 else 1.0
            ratio_ci = [kl_ratio, kl_ratio]
        # HIGH-2 / v2core.py:48,74: |mean(dnll_C)| - |mean(dnll_F)| (NOT mean(|dnll_C| - |dnll_F|)).
        cand_dnll_draws = bootstrap(cd)
        nll_excess = float(abs(float(cd.mean())) - abs(float(dnll.mean())))
        nll_excess_ci = interval(np.abs(cand_dnll_draws) - np.abs(floor_dnll_draws))
        per_pos_abs = np.abs(cd) - np.abs(dnll)
        h_c = (eq == 0) & high
        h_f = (agree == 0) & high
        b = int(np.sum(h_c & ~h_f))
        c = int(np.sum(~h_c & h_f))
        p = _mcnemar(b, c)
        v2_checks = {
            "T1": ("EQUIV" if top_ci[0] >= LIMITS["equivalent_lower"]
                   else "PASS" if top_ci[0] >= LIMITS["top1_lower"]
                   else "FAIL" if top_diff < LIMITS["top1_lower"]
                   else "UNRESOLVED"),
            "KL": tri(kl_ratio, ratio_ci[0], ratio_ci[1], LIMITS["kl_ratio_upper"], "<="),
            "NLL": tri(nll_excess, nll_excess_ci[0], nll_excess_ci[1], LIMITS["abs_dnll_upper_nat"], "<="),
            "FLIP": "FAIL" if p < LIMITS["mcnemar_min_p"] else "PASS",
        }
        checks = dict(floor_nondegenerate=floor_nondegenerate,
                      top1=v2_checks["T1"] in ("EQUIV", "PASS"),
                      kl=v2_checks["KL"] == "PASS",
                      dnll=v2_checks["NLL"] == "PASS",
                      high_margin=v2_checks["FLIP"] == "PASS",
                      finite_and_poison=poison)
        if not floor_nondegenerate:
            verdict = "NO-FLOOR"
        elif not poison or "FAIL" in v2_checks.values():
            verdict = "FAIL"
        elif "UNRESOLVED" in v2_checks.values():
            verdict = "UNRESOLVED"
        elif v2_checks["T1"] == "EQUIV":
            verdict = "PASS-EQUIV"
        else:
            verdict = "PASS"
        passed = verdict in ("PASS", "PASS-EQUIV") and all(checks.values())
        return dict(passed=passed, verdict=verdict, checks=checks, v2_checks=v2_checks,
                    nonfinite=0, poison_ok=poison,
                    top1_agreement=float(eq.mean()), top1_diff=top_diff, top1_diff_ci90=top_ci,
                    equivalent=v2_checks["T1"] == "EQUIV", mean_kl=float(ck.mean()),
                    kl_ratio=kl_ratio, kl_ratio_ci90=ratio_ci,
                    excess_abs_dnll=nll_excess, excess_abs_dnll_ci90=nll_excess_ci,
                    mean_per_pos_abs_dnll_diff=float(per_pos_abs.mean()),
                    raw_dnll_diff=float((cd - dnll).mean()), raw_dnll_diff_ci90=interval(bootstrap(cd - dnll)),
                    cand_only_flip=b, floor_only_flip=c, mcnemar_p=p,
                    low_margin_flips=int(np.sum(~high & (eq == 0))), high_margin_flips=int(np.sum(h_c)))

    perfect = np.zeros_like(floor)
    perfect[0] = 1
    corrupt = floor.copy()
    count = math.ceil(0.05 * int(high.sum()))
    eligible = np.flatnonzero(high & (agree == 1))
    changed = np.random.default_rng(SEED).choice(eligible, min(count, len(eligible)), replace=False)
    corrupt[0, changed] = 0
    corrupt[1:3, changed] += 0.5
    controls = dict(perfect_control=evaluate(perfect), floor_identical_control=evaluate(floor),
                    corrupted_control=evaluate(corrupt))
    calibrated = (floor_nondegenerate and controls["perfect_control"]["passed"] and
                  controls["floor_identical_control"]["passed"] and
                  not controls["corrupted_control"]["passed"] and len(changed) == count)
    exact, fast = [evaluate(*_arm(rows, name), poison=poison_ok) for name in ARMS[1:]]
    return dict(method="Verdict Gates v2 (v2core.py) paired percentile bootstrap, stratified by sequence",
                positions=len(rows), sequences=ranges, block_length=BLOCK, blocks=blocks,
                replicates=REPLICATES, seed=SEED, limits=LIMITS, flip_threshold=threshold,
                high_margin_positions=int(high.sum()), corruption_count=len(changed),
                floor_nondegenerate=floor_nondegenerate,
                floor=dict(mean_kl=float(kl.mean()), mean_dnll=float(dnll.mean()),
                           mean_abs_dnll=float(np.abs(dnll).mean()),
                           top1_agreement=float(agree.mean()), flips=floor_flips),
                controls=controls, all_3_controls_ok=calibrated, poison_ok=poison_ok,
                cand_exact_fold=exact, cand_fast_fold=fast,
                exact_fold_qualified=bool(calibrated and exact["passed"]),
                fast_fold_qualified=bool(calibrated and fast["passed"]),
                fold_enabled=bool(calibrated and exact["passed"] and fast["passed"]))


def checked(result):
    require(result.get("ok") is True, result.get("error", "Missing success response"))
    return result


@contextmanager
def scratch_dir(name):
    """Only remove a directory created by this invocation."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    path = SCRATCH / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(mode=0o700)
    try:
        yield path
    finally:
        shutil.rmtree(path)


PROMPTS = {
    "E_exec_recover": (
        "The CI job fails with ModuleNotFoundError after pip install -e . Inspect pyproject.toml, "
        "repair the package discovery configuration, and run the failing pytest target.",
        "Use the shell to find truncated CSV rows in the nightly import. Save the offending line "
        "numbers, correct the parser, then run the integration test and report its exit status.",
    ),
    "E_stem_think": (
        "For a positive definite matrix A, derive the Fréchet derivative of log det A in direction H.",
        "Derive the partition function and high-temperature heat capacity of a quantum harmonic oscillator.",
    ),
    "stock_calibrated_omni": (
        "Which country contains the city of Kyoto and what language is primarily spoken there?",
        "In what year did Marie Curie receive the Nobel Prize in literature? Check the premise first.",
    ),
    "stock_lcb_ret4": (
        "Given n up to 200000 and an integer array, count subarrays whose sum is divisible by n. "
        "Read stdin and print one integer. Write a C++17 contest solution.",
        "Solve in Python. Given a weighted tree with 2e5 vertices and q path queries, output the maximum "
        "edge on each path. Include complexity and handle equal endpoints.",
    ),
}


def load_dispatcher(path):
    # SafeKLineDispatcher.__init__ calls FrozenKLineRouter.load_verified and traps
    # RouterManifestError. Bind the hash from the retained Lane C receipt.
    sys.path.insert(0, str(MINSKY))
    try:
        from frozen_kline_router import SafeKLineDispatcher
    finally:
        sys.path.pop(0)
    return SafeKLineDispatcher(Path(path), expected_manifest_sha256=MANIFEST_SHA,
                               expected_backbone_model_id="google/gemma-4-26B-A4B-it",
                               expected_layer_idx=25, expected_hidden_size=2816,
                               required_experts=tuple(PROMPTS))


def tamper_router(bundle):
    with scratch_dir("tampered_kline") as path:
        shutil.copytree(bundle, path, dirs_exist_ok=True)
        manifest = path / "manifest.json"
        raw = bytearray(manifest.read_bytes())
        # Change a digit while keeping JSON syntax intact.
        raw[raw.index(b"2816")] ^= 1
        manifest.write_bytes(raw)
        bad = load_dispatcher(path)
        require(not bad.learned_dispatch_enabled, "Tampered K-Line bundle was accepted")
        result = bad.dispatch(None)
        require(result.policy_mode == "stock_fail_closed" and result.primary_expert == "stock_default",
                "Stock fallback did not run")
        return asdict(result)


def verify_routing(client, bundle, dispatcher):
    import torch
    from frozen_kline_router import ModalityRawFeatures

    records = []
    for expected, prompts in PROMPTS.items():
        for prompt in prompts:
            data = checked(client.extract_l25(prompt))
            require(data["layer"] == 25 and data["hidden_size"] == 2816 and
                    0 < data["user_span"][0] < data["user_span"][1] < data["n_tokens"],
                    "Invalid hidden-state shape or user span")
            mt, hq = (torch.tensor([data[key]], dtype=torch.float32, device="cpu") for key in ("mT", "hQ"))
            require(all(x.shape == (1, 2816) and torch.isfinite(x).all() and x.any() for x in (mt, hq)),
                    "Invalid router vector")
            features = ModalityRawFeatures(mt, hq, torch.zeros_like(mt), torch.zeros_like(mt),
                                           torch.tensor([[1., 0., 0.]], device="cpu"))
            cosine = dispatcher.dispatch(features)
            ridge = dispatcher.dispatch(features, use_ridge=True)
            require(cosine.scoring_backend == "cosine" and ridge.scoring_backend == "ridge",
                    "Unverified routing backend")
            records.append(dict(prompt=prompt, expected=expected, user_span=data["user_span"],
                                n_tokens=data["n_tokens"], cosine=asdict(cosine), ridge=asdict(ridge),
                                agree=cosine.primary_expert == ridge.primary_expert))
    return dict(manifest_sha256=MANIFEST_SHA, layer=25, routes=records,
                agreement_count=sum(r["agree"] for r in records), tamper_control=tamper_router(bundle))


def _pairs():
    for layer in range(30):
        swa = (layer + 1) % 6 != 0
        q, kv = (4096, 2048) if swa else (8192, 1024)
        yield layer, "self_attn", "q_proj", 2816, q
        yield layer, "self_attn", "k_proj", 2816, kv
        if swa:
            yield layer, "self_attn", "v_proj", 2816, kv
        yield layer, "self_attn", "o_proj", q, 2816
        yield layer, "mlp", "gate_proj", 2816, 2112
        yield layer, "mlp", "up_proj", 2816, 2112
        yield layer, "mlp", "down_proj", 2112, 2816


def _bf16(x):
    # Fixture values are small integers times powers of two, exactly representable in BF16.
    return (x.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()


def synthesize_adapter(path):
    """Lane B pre-scaled flat variant. Current unscaled exports also load directly."""
    rng = np.random.default_rng(SEED)
    entries = []
    bf, fp = path / "lora_bf16.bin", path / "lora_fp16.bin"
    with bf.open("wb") as b, fp.open("wb") as f:
        for layer, block, proj, inputs, outputs in _pairs():
            for tag, shape in (("A", (64, inputs)), ("B_scaled", (outputs, 64))):
                matrix = rng.integers(-32, 33, size=shape, dtype=np.int16).astype(np.float32) / 4096
                if tag == "B_scaled":
                    matrix *= 2
                raw = _bf16(matrix)
                entries.append(dict(layer=layer, block=block, proj=proj, matrix=tag, shape=shape,
                                    bf16_offset=b.tell(), bf16_nbytes=len(raw),
                                    fp16_offset=f.tell(), fp16_nbytes=len(raw),
                                    bf16_sha256=hashlib.sha256(raw).hexdigest()))
                b.write(raw)
                f.write(matrix.astype("<f2").tobytes())
    size = bf.stat().st_size
    require(len(entries) == 410 and size == 148684800, "Unexpected Lane B tensor layout")
    bias = np.tile(np.array([-1/32, 1/32], dtype="<f4"), (30, 64))
    (path / "router_bias_bf16.bin").write_bytes(_bf16(bias))
    (path / "router_bias_f32.bin").write_bytes(bias.tobytes())
    manifest = dict(format="eureka_gemma4_26b_shared_lora_bf_v1", base_model="google/gemma-4-26B-A4B-it",
                    lora_r=64, lora_alpha=128., pre_applied_scaling_in_B=2., scale_applied=True,
                    runtime_scale=1., lora_param_count=size // 2, lora_bf16_bytes=size,
                    lora_fp16_bytes=size, lora_bf16_sha256=sha256(bf), lora_fp16_sha256=sha256(fp),
                    router_bias=dict(num_experts=128, num_layers=30), n_matrices=len(entries), tensors=entries)
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def verify_adapter(client, adapter_dir):
    prompt = "Write a Python function to merge overlapping intervals. Include one test case."

    def greedy():
        result = checked(client.generate_rf(prompt, think=False, max_answer_tokens=32))
        require(result["ids"] and result["answer_text"].strip(), "Empty adapter probe")
        return result

    with scratch_dir("e2e_lane_b_test") as tmp:
        source = Path(adapter_dir) if adapter_dir else tmp
        if not adapter_dir:
            synthesize_adapter(source)
        manifest_path = source / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        baseline = greedy()
        loaded = checked(client.load_lora_dir(source))
        require(loaded.get("pos") == 0 and loaded.get("depth") == 0, "LoRA load did not reset KV/frames")
        if not adapter_dir:
            require((loaded["rank"], loaded["alpha"], loaded["scale"], loaded["flags"]) == (64, 128, 1, 1),
                    "Incorrect pre-scaling")
        adapted = greedy()
        require(baseline["ids"] != adapted["ids"], "Adapter had zero observable effect on greedy IDs")
        # HIGH-5 check: active frame + KV must be invalidated on LoRA hot-swap / detach!
        checked(client.minsky_push())
        detached = checked(client.detach_lora())
        require(detached.get("pos") == 0 and detached.get("depth") == 0, "Detach did not reset KV/frames")
        pop_after_swap = client.minsky_pop()
        require(pop_after_swap.get("ok") is False, "Active frame survived LoRA detach")
        restored = greedy()
        require(restored == baseline, "Stock output changed after detach")
        # Link the same payload so rejection cannot be caused by a missing file.
        bad = tmp / "tampered"
        bad.mkdir()
        for name in ("lora_bf16.bin", "router_bias_bf16.bin"):
            if (source / name).exists():
                (bad / name).symlink_to((source / name).resolve())
        manifest["lora_bf16_bytes"] += 2
        (bad / "manifest.json").write_text(json.dumps(manifest))
        checked(client.load_lora_dir(source))
        rejection = client.load_lora_dir(bad)
        require(rejection.get("ok") is False, "Invalid adapter manifest accepted")
        require(greedy() == baseline, "Failed adapter load left stale weights attached")
        checked(client.detach_lora())
        return dict(source=str(source), synthetic=not adapter_dir, manifest_sha256=sha256(manifest_path),
                    load=loaded, prompt=prompt, baseline=baseline, adapted=adapted, restored=restored,
                    changed_ids=baseline["ids"] != adapted["ids"], stock_restored=True,
                    frame_invalidated_on_swap=True,
                    tampered_load=rejection, failed_load_restored_stock=True)


def verify_rollback(client):
    prompt = ("<bos><|turn>user\nExplain how a binary search preserves its loop invariant. "
              "Give an example with five sorted numbers.<turn|>\n<|turn>model\n")

    def start():
        checked(client.reset())
        return checked(client.prefill_continue(prompt, parse_special=True))

    def resume():
        return checked(client.generate_rf("", reset=False, think=False, max_answer_tokens=32))

    parent = start()
    baseline = resume()
    require(baseline["ids"] and baseline["ids"][0] == parent["next_token"], "Missing continuation")
    require(start() == parent, "Cannot reproduce prefix")
    pushed = checked(client.minsky_push())
    # Force physical eviction, including the parent prefix at the start of the ring.
    child = checked(client.prefill_continue(" red green blue yellow" * 540))
    popped = checked(client.minsky_pop())
    require(pushed["pos"] == popped["pos"] == parent["pos"] and pushed["depth"] == 1 and
            popped["depth"] == 0 and child["pos"] > 2048 and popped["restored_bytes"] > 0,
            "No physical rewind")
    replay = resume()
    require(baseline == replay, "Greedy RET mismatch")
    return dict(prompt=prompt, parent=parent, push=pushed, child=child, pop=popped,
                baseline=baseline, replay=replay, token_agreement=1.0)


def verify_reserved_finish(client):
    prompt = ("Derive the exact value of the integral from 0 to 1 of log(x)^2 / (1-x) dx. "
              "Justify interchanging summation and integration, then give the closed form.")
    result = checked(client.generate_rf(prompt, think=True, max_think_tokens=64, max_answer_tokens=96))
    require(result["stage2_triggered"] and result["stage1_tokens"] == 64 and
            result["thought_text"].strip() and SUFFIX in result["full_text"], "Reserved finish did not fire")
    require(result.get("finish") in ("stop", "length"), "Unexpected RF finish status")
    require(result["full_text"].count("<channel|>") == 1, "Expected exactly one <channel|> delimiter")
    total_gen = result["stage1_tokens"] + result["stage2_tokens"]
    require(len(result.get("ids", [])) == total_gen and result["pos"] > total_gen,
            "RF token ID count or KV position arithmetic mismatch")
    answer = result["answer_text"].strip()
    # Observable coherence checks, keeping the full answer for qualitative review.
    require(answer and 0 < result["stage2_tokens"] <= 96 and "\ufffd" not in answer and
            len(set(answer)) >= 4 and re.search(r"zeta|ζ|integral|sum|int_|2\.404", answer, re.I),
            "Empty, malformed or off-topic reserved answer")
    return dict(prompt=prompt, suffix=SUFFIX, answer_check="nonempty, varied, on-topic", result=result)


def vram_savings(summary):
    measured = summary["vram"]
    require(measured["zero_global_k_buffers"] == 5, "Missing physical zero-K proof")
    results = {}
    for ctx, data in ((summary["ctx"], measured), (131072, measured["isolated_128k"])):
        expected = ctx * 5 * 2 * 512 * 2  # layers * KV heads * channels * FP16 bytes
        saved = data["dual_bytes"] - data["folded_bytes"]
        require(data["dual_bytes"] == 2 * expected and saved == expected, "Global KV allocation mismatch")
        results[str(ctx)] = dict(analytical_bytes=expected, measured_bytes=saved, saved_mib=saved / 2**20,
                                 saved_gib=saved / 2**30, fraction=saved / data["dual_bytes"],
                                 method=measured["method"],
                                 scope="model" if data is measured else "isolated global KV buffers")
    return results


def verify_collector(summary, analysis, gguf, fold_jsonl_path):
    part = summary["part_b"]
    part_a = summary["part_a"]
    require(Path(summary["gguf"]).resolve() == gguf.resolve(), "Different GGUF in collector")
    require(summary["ctx"] == 4096 and part["positions"] == analysis["positions"] == 2400 and
            len(part["sequences"]) == 6, "Expected the full ctx=4096 6x400 battery")
    require(part.get("decode_path") == "use_dpos_1_production_kernels" and
            part.get("exact_oracle_fast_math") is False,
            "Collector missing exact-oracle or use_dpos=1 decode metadata")
    actual_jsonl_fnv = fnv64_bytes(Path(fold_jsonl_path).read_bytes())
    require(part.get("fold_jsonl_fnv64") == actual_jsonl_fnv,
            "Collector fold_jsonl_fnv64 does not match JSONL file bytes")
    require(part["steps_per_sequence"] == 400 and part["repeat_ref"]["ok"] and
            part["repeat_ref"]["max_abs"] == 0 and part["repeat_ref"]["top1_agree"] == 400,
            "Repeat-reference determinism failed")
    expected = [part["expected_fnv64"]] * 5
    for i, (record, group) in enumerate(zip(part["sequences"], analysis["sequences"])):
        require(record["seq_id"] == group["seq_id"] == i and record["domain"] == group["domain"]
                and record["prefix"] == group["start"] == (1200 if i == 4 else 19) and group["count"] == 400,
                "Collector sequence mismatch")
        require(record["poison_ok"] == (record["before"] == record["after"] == expected),
                "Inconsistent per-layer poison evidence")
    require(part["poison_ok"] == all(r["poison_ok"] for r in part["sequences"]) == analysis["poison_ok"],
            "Inconsistent poison summary")
    require(part["nonfinite"][ARMS[0]] == 0 and
            all(part["nonfinite"][key] == analysis[key]["nonfinite"] for key in ARMS[1:]),
            "Nonfinite counts differ between collector and JSONL")
    # Recompute Part A structural & 4-domain <10us qualification independently (MEDIUM-13 + HIGH-7).
    recomputed_struct = (
        part_a["total_push_bytes"] == 0 and part_a["total_pop_bytes"] == 0 and
        part_a["child_d_pos"] == [1564, 1564] and
        part_a.get("host_pos_pre_replay") == 1500 and
        part_a["post_d_pos"] == 1500 and part_a["frame_meta_pos"] == 1500 and
        part_a.get("push_dev_checks") == 4 and part_a["bank_matches"] is True and
        part_a["global_fnv64"][0] == part_a["global_fnv64"][1] and
        part_a["swa_w1024_fnv64"][0] == part_a["swa_w1024_fnv64"][1] and
        part_a["graph8_matches"] == 8 and part_a["ret_max_abs"] == 0.0
    )
    require(part_a["d5_structural_ok"] == recomputed_struct, "Inconsistent Part A d5_structural_ok flag")
    p95_ok = all(part_a[k]["p95_us"] < 10.0 for k in ("push_wall", "pop_wall", "push_event", "pop_event"))
    recomputed_10us = bool(recomputed_struct and p95_ok)
    require(part_a["resident_10us_qualified"] == recomputed_10us, "Inconsistent Part A resident_10us_qualified flag")
    return recomputed_10us


def _parse_sanitizer_cmd(command):
    """Parse compute-sanitizer command line strictly via shlex; return (ok, tool, exitcode, target_bin, target_args)."""
    try:
        argv = shlex.split(command)
    except ValueError:
        return False, None, None, None, []
    if not argv or Path(argv[0]).name != "compute-sanitizer":
        return False, None, None, None, []
    tool = None
    exitcode = None
    i = 1
    while i < len(argv) and argv[i].startswith("-"):
        tok = argv[i]
        if tok == "--tool" and i + 1 < len(argv):
            tool = argv[i + 1]
            i += 2
        elif tok.startswith("--tool="):
            tool = tok.split("=", 1)[1]
            i += 1
        elif tok == "--error-exitcode" and i + 1 < len(argv):
            exitcode = argv[i + 1]
            i += 2
        elif tok.startswith("--error-exitcode="):
            exitcode = tok.split("=", 1)[1]
            i += 1
        else:
            # Skip any other flag with optional separate value only if known, else stop.
            return False, None, None, None, []
    if i >= len(argv):
        return False, None, None, None, []
    return True, tool, exitcode, Path(argv[i]), argv[i + 1:]


def _verify_one_sanitizer_run(run, expected_bin, required_markers, expected_gguf=None, required_flag=None):
    if not isinstance(run, dict):
        return False, dict(ok=False, reason="missing run object")
    ok_cmd, tool, exitcode, cmd_bin, target_args = _parse_sanitizer_cmd(run.get("command", ""))
    bin_path = Path(run.get("binary_path", "")) if run.get("binary_path") else None
    bin_ok = (ok_cmd and tool == "memcheck" and exitcode == "97" and
              expected_bin.is_file() and bin_path is not None and
              cmd_bin.resolve() == expected_bin.resolve() and
              bin_path.resolve() == expected_bin.resolve() and
              sha256(expected_bin) == run.get("binary_sha256"))
    args_ok = True
    if required_flag and required_flag not in target_args:
        args_ok = False
    if expected_gguf is not None:
        gguf_ok = False
        for idx, arg in enumerate(target_args):
            if arg == "--gguf" and idx + 1 < len(target_args):
                gguf_ok = Path(target_args[idx + 1]).resolve() == expected_gguf.resolve()
                break
            if arg.startswith("--gguf="):
                gguf_ok = Path(arg.split("=", 1)[1]).resolve() == expected_gguf.resolve()
                break
        args_ok = args_ok and gguf_ok
    log_ok = False
    matched_log = None
    for key in ("retained_log_path", "scratch_log_path", "log_path"):
        val = run.get(key)
        if not val:
            continue
        lp = Path(val)
        if lp.is_file() and sha256(lp) == run.get("log_sha256"):
            text = lp.read_text(errors="replace")
            if ("========= COMPUTE-SANITIZER" in text and
                    "========= ERROR SUMMARY: 0 errors" in text and
                    all(m in text for m in required_markers)):
                log_ok = True
                matched_log = str(lp.resolve())
                break
    exit_ok = run.get("exit_code") == 0
    clean = bool(bin_ok and args_ok and log_ok and exit_ok)
    return clean, dict(ok=clean, binary_match=bin_ok, args_match=args_ok,
                       log_match=log_ok, matched_log=matched_log, exit_zero=exit_ok)


def sanitizer_record(path, gguf, e2e_qual_bin=None, selfcheck_bin=None, session_bin=None):
    metadata = json.loads(path.read_text())
    qual_bin = Path(e2e_qual_bin) if e2e_qual_bin else (SCRATCH / "test_gemma4_minsky_e2e_qual")
    sc_bin = Path(selfcheck_bin) if selfcheck_bin else CLI
    smoke_markers = ('"ok":true', '"tap_layer":25', '"zero_global_k_buffers":5', '"graph_decode":true')
    sc_markers = ("gemma4 --selfcheck: 13/13 PASS",)
    real_clean, real_detail = _verify_one_sanitizer_run(
        metadata.get("real_26b_workload_run"), qual_bin, smoke_markers,
        expected_gguf=gguf, required_flag="--memcheck-smoke")
    sc_clean, sc_detail = _verify_one_sanitizer_run(
        metadata.get("selfcheck_run"), sc_bin, sc_markers,
        expected_gguf=None, required_flag="--selfcheck")
    result = dict(metadata=metadata, real_26b_check=real_detail, selfcheck_check=sc_detail,
                  matches_current_smoke=real_detail["binary_match"] and real_detail["args_match"],
                  verified_log=real_detail["log_match"] and sc_detail["log_match"],
                  verified_clean=bool(real_clean and sc_clean))
    if "session_run" in metadata:
        ses_bin = Path(session_bin) if session_bin else (SCRATCH / "gemma4_minsky_session")
        ses_markers = ('"ok":true',)
        ses_clean, ses_detail = _verify_one_sanitizer_run(
            metadata.get("session_run"), ses_bin, ses_markers,
            expected_gguf=gguf, required_flag=None)
        result["session_check"] = ses_detail
        result["verified_log"] = bool(result["verified_log"] and ses_detail["log_match"])
        result["verified_clean"] = bool(result["verified_clean"] and ses_clean)
    return result


def verify_e2e(args, analysis):
    summary = json.loads(args.e2e_qual_json.read_text())
    recomputed_10us = verify_collector(summary, analysis, args.gguf, args.fold_jsonl)
    savings = vram_savings(summary)
    sanitizer = sanitizer_record(args.sanitizer_meta, args.gguf,
                                 e2e_qual_bin=args.e2e_qual_bin, selfcheck_bin=args.cli_bin,
                                 session_bin=args.session_bin)
    require(sanitizer["verified_clean"], "Sanitizer provenance verification failed")
    dispatcher = load_dispatcher(args.kline_bundle)
    require(dispatcher.learned_dispatch_enabled, dispatcher.fail_closed_reason)
    with Gemma4MinskyClient(gguf=args.gguf, cli_bin=args.cli_bin) as client:
        routing = verify_routing(client, args.kline_bundle, dispatcher)
        adapter = verify_adapter(client, args.adapter_dir)
        rollback = verify_rollback(client)
        reserved = verify_reserved_finish(client)
    inputs = dict(cli=args.cli_bin, collector_summary=args.e2e_qual_json, per_position=args.fold_jsonl,
                  sanitizer_meta=args.sanitizer_meta, analysis_script=Path(__file__))
    return dict(gguf=str(args.gguf.resolve()), ctx=summary["ctx"],
                provenance={k: dict(path=str(p.resolve()), sha256=sha256(p)) for k, p in inputs.items()},
                deliverable_1=dict(routing=routing, hot_swap=adapter, rollback=rollback, reserved_finish=reserved),
                deliverable_2=summary["part_a"],
                deliverable_3=dict(collector=summary["part_b"], analysis=analysis, global_kv_savings=savings),
                compute_sanitizer=sanitizer, fold_enabled=analysis["fold_enabled"],
                resident_10us_qualified=recomputed_10us)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-e2e", action="store_true")
    parser.add_argument("--cli-bin", type=Path, default=CLI)
    parser.add_argument("--e2e-qual-bin", type=Path, default=SCRATCH / "test_gemma4_minsky_e2e_qual")
    parser.add_argument("--session-bin", type=Path, default=SCRATCH / "gemma4_minsky_session")
    parser.add_argument("--gguf", type=Path, default=GGUF)
    parser.add_argument("--kline-bundle", type=Path, default=BUNDLE)
    parser.add_argument("--e2e-qual-json", type=Path)
    parser.add_argument("--fold-jsonl", type=Path, required=True)
    parser.add_argument("--sanitizer-meta", type=Path)
    parser.add_argument("--out-receipt", type=Path, default=RECEIPT)
    parser.add_argument("--adapter-dir", type=Path)
    args = parser.parse_args()
    if args.verify_e2e:
        if not args.e2e_qual_json or not args.sanitizer_meta:
            parser.error("--verify-e2e needs --e2e-qual-json and --sanitizer-meta")
        # Keep research modules read-only. The stock system Python lacks torch.
        sys.dont_write_bytecode = True
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            python = Path.home() / ".venvs/timesfm/bin/python"
            if python.is_file() and Path(sys.executable) != python:
                os.execv(python, [str(python), "-B", *sys.argv])
            parser.error("Lane C dispatch needs a Python environment with CPU PyTorch")
    analysis = analyze_fold_qualification(args.fold_jsonl)
    if not args.verify_e2e:
        print(json.dumps(analysis, indent=2, allow_nan=False))
        return
    result = verify_e2e(args, analysis)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.out_receipt.write_text(encoded, encoding="utf-8")
    print(json.dumps(dict(receipt=str(args.out_receipt), fold_enabled=result["fold_enabled"],
                          resident_10us_qualified=result["resident_10us_qualified"],
                          sanitizer_verified=result["compute_sanitizer"]["verified_clean"])))


if __name__ == "__main__":
    main()
