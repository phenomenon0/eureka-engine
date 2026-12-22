#!/usr/bin/env python3
"""
tests/eval_aime2025.py — Official AIME 2025 (30-Problem) Controlled 3-Arm Eval Harness
for the Minsky Register Runtime (`/v1/minsky/*` over live `llb-serve` + `qwen4_minsky`).

STRICT EVAL HYGIENE (AGENTS.md):
- `receipts/minsky-register/aime2025_problems.json` is strictly eval-only (TDB).
- Prompt templates, budget accounting, and deterministic integer answer extractor
  below are FROZEN and SHA-256 hashed (`protocol_sha256`) BEFORE any GPU execution.
- Zero answer inspection or prompt tuning against AIME 2025 problems.

CONTROLLED 3-ARM DESIGN (identical model, quantization, greedy temp=0, reasoning effort):
- Arm A1 (Single-Shot Baseline, budget = B):
    Single-pass greedy generation with NO `DECJZ` wrap-up and NO stack frames.
    Measures baseline accuracy and truncation-death rate inside `<think>`.
- Arm A2 (Compute-Matched Flat Multi-Attempt Baseline, total budget <= 3 * B):
    Up to 3 sequential attempts appended flatly into ONE growing KV cache (no POP,
    no `DECJZ` wrap-up). Shares the exact same adaptive early-exit rule (`a1 == a2`)
    and majority/tie-breaker voting rule as Arm B so comparison is strictly fair.
- Arm B (Minsky Stack-Frame Tree/Verify + Compressed GDN + `DECJZ` Wrap-Up, total budget <= 3 * B):
    1) Prefill the AIME problem ONCE (`0` re-prefill across branches).
    2) Branch 1 (Direct Method, identical prompt to Arm A1, budget <= B with `DECJZ` wrap-up
       at `B - W` so `main + wrapup <= B`): store integer candidate into Minsky `R[1]`,
       `POP` compressed stack frame (`q8_0`/`fp16`/`fp32`) spilling trace to handle `R[11]`.
       * Free ablation: Arm B Branch 1 alone isolates pure `DECJZ` wrap-up vs Arm A1 at budget B!
    3) Branch 2 (Alternative Method from clean `POP`ped problem prefix, budget <= B + `DECJZ`):
       store integer candidate into Minsky `R[2]`, `POP` spilling trace to handle `R[12]`.
    4) Exact Minsky `CMP(R[1], R[2])`: if both valid and equal, STOP EARLY (saving ~33% compute!).
    5) Branch 3 (Tie-Breaker Judge from clean `POP`ped prefix + compact `R[1]` vs `R[2]` only,
       budget <= B + `DECJZ`): store into `R[3]`, `POP` (handle `R[13]`), exact Minsky `CMP` vote.

Usage:
    python3 tests/eval_aime2025.py --self-test
    python3 tests/eval_aime2025.py --url http://127.0.0.1:18941 --budget 2048 --snap-fmt q8_0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# FROZEN PROTOCOL CONSTANTS (SHA-256 hashed into every receipt BEFORE GPU run)
# ============================================================================

PROTOCOL_VERSION = "aime2025-minsky-eval.v1"

SYSTEM_PROMPT = (
    "You are an expert competition mathematician solving AIME problems. "
    "Every AIME answer is an integer from 0 to 999. "
    "Work carefully and put your final integer answer inside \\boxed{}."
)

# Arm A2 flat multi-turn follow-up prompts (appended onto same KV cache, no POP).
# Attempt 3 mirrors Arm B's exact 3-case adaptive wording (BOTH_VALID / ONE_VALID / NONE_VALID)
# so Arm B receives ZERO prompt-engineering advantage over Arm A2!
A2_ATTEMPT2_USER = (
    "Now solve the same problem again using an independent alternative method "
    "(such as testing small cases, symmetry, modular checks, or a different formulation) "
    "to obtain an independent verification. Put your final integer answer (0-999) inside \\boxed{}."
)

A2_ATTEMPT3_BOTH_VALID = (
    "Your two attempts produced different candidate integers: {a1} and {a2}. "
    "Check both candidates against all problem constraints, test small cases or boundary "
    "conditions, and verify carefully which exact integer (0-999) is correct. "
    "Put your final integer answer inside \\boxed{}."
)

A2_ATTEMPT3_ONE_VALID = (
    "An earlier attempt suggested the candidate integer {a_valid}, while another attempt "
    "did not produce a final boxed integer. Solve this carefully from first principles "
    "and verify whether {a_valid} or another integer (0-999) is correct. "
    "Put your final integer answer inside \\boxed{}."
)

A2_ATTEMPT3_NONE_VALID = (
    "Solve this problem cleanly and concisely from first principles, keeping every "
    "algebraic step compact so you arrive at the exact integer answer (0-999). "
    "Put your final integer answer inside \\boxed{}."
)

# Arm B clean stack-frame branch nudges (injected inside assistant <think> after POP -> 0 re-prefill!)
B_BRANCH2_THINK_PREFIX = (
    "Let me solve this problem from scratch using an alternative independent method "
    "(such as testing small cases, symmetry, modular checks, or a different formulation) "
    "to obtain an independent verification.\n"
)

B_BRANCH3_BOTH_VALID = (
    "Two independent approaches produced different candidate integers: {a1} and {a2}. "
    "Let me check both candidates against all problem constraints, test small cases or boundary "
    "conditions, and verify carefully which exact integer (0-999) is correct.\n"
)

B_BRANCH3_ONE_VALID = (
    "An earlier approach suggested the candidate integer {a_valid}, while a second approach "
    "did not produce a final boxed integer. Let me solve this carefully from first principles "
    "and verify whether {a_valid} or another integer (0-999) is correct.\n"
)

B_BRANCH3_NONE_VALID = (
    "Let me solve this problem cleanly and concisely from first principles, keeping every "
    "algebraic step compact so I arrive at the exact integer answer (0-999).\n"
)

# DECJZ hard-budget wrap-up payload injected when R_budget reaches 0 inside <think>
DEFAULT_WRAPUP_TEXT = "\n</think>\nFinal Answer: \\boxed{"
DEFAULT_WRAPUP_TEXT_OUTSIDE_THINK = "\nFinal Answer: \\boxed{"
WRAPUP_RESERVE_TOKENS = 32   # Total budget reserved inside B (forced wrapup ~8 tok + <=24 gen tok)
WRAPUP_MAX_GEN_TOKENS = 20   # Max generated tokens after wrapup_text (3 digits + "}" + EOS)


def compute_protocol_sha256(budget: int, effort: str, snap_fmt: str, tier: str) -> str:
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "a2_attempt2_user": A2_ATTEMPT2_USER,
        "a2_attempt3_both_valid": A2_ATTEMPT3_BOTH_VALID,
        "a2_attempt3_one_valid": A2_ATTEMPT3_ONE_VALID,
        "a2_attempt3_none_valid": A2_ATTEMPT3_NONE_VALID,
        "b_branch2_think_prefix": B_BRANCH2_THINK_PREFIX,
        "b_branch3_both_valid": B_BRANCH3_BOTH_VALID,
        "b_branch3_one_valid": B_BRANCH3_ONE_VALID,
        "b_branch3_none_valid": B_BRANCH3_NONE_VALID,
        "wrapup_text": DEFAULT_WRAPUP_TEXT,
        "wrapup_text_outside_think": DEFAULT_WRAPUP_TEXT_OUTSIDE_THINK,
        "wrapup_reserve_tokens": WRAPUP_RESERVE_TOKENS,
        "wrapup_max_gen_tokens": WRAPUP_MAX_GEN_TOKENS,
        "budget_per_branch": budget,
        "reasoning_effort": effort,
        "snap_fmt": snap_fmt,
        "tier": tier,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ============================================================================
# STRICT DETERMINISTIC AIME INTEGER EXTRACTOR (0..999)
# ============================================================================

_WRAPPER_CMD_RE = re.compile(
    r"^\\(?:text|textbf|textit|textrm|mathbf|mathrm|mathit|mathsf|mathtt|boldsymbol|operatorname)\s*\{(.*)\}$",
    re.DOTALL,
)
_EXPLICIT_FINAL_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer\s*(?:is|:|=))\s*(?:is|:|=)?\s*\$?\s*([0-9]{1,3})\s*\$?[\.\!\s]*$",
    re.IGNORECASE | re.MULTILINE,
)


def find_all_braced_macros(text: str, macro: str = r"\boxed") -> List[str]:
    """Extract all brace-balanced contents of \\boxed{...} (or \\fbox{...}) in order."""
    results: List[str] = []
    idx = 0
    n = len(text)
    mlen = len(macro)
    while idx < n:
        pos = text.find(macro, idx)
        if pos < 0:
            break
        j = pos + mlen
        # Ensure macro name does not continue with letters (e.g., \boxedfoo)
        if j < n and text[j].isalpha():
            idx = j
            continue
        while j < n and text[j].isspace():
            j += 1
        if j >= n or text[j] != "{":
            idx = j
            continue
        depth = 0
        start = j + 1
        k = j
        found_close = False
        while k < n:
            ch = text[k]
            if ch == "\\" and k + 1 < n:
                k += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    results.append(text[start:k])
                    found_close = True
                    idx = k + 1
                    break
            k += 1
        if not found_close:
            # Unclosed \boxed{NNN (e.g. if stopped on EOS right after digits)
            tail = text[start:].strip()
            if tail:
                results.append(tail)
            break
    return results


def parse_aime_integer_token(raw: str) -> Optional[int]:
    """
    Strictly normalize a candidate string inside \\boxed{...} into an AIME integer 0..999.
    Rejects fractions, negative numbers, decimals, expressions, or integers >= 1000.
    """
    if raw is None:
        return None
    s = raw.strip()
    # Unwrap nested LaTeX formatting macros iteratively (e.g. \textbf{\text{042}})
    for _ in range(6):
        s = s.strip()
        if s.startswith("$") and s.endswith("$") and len(s) >= 2:
            s = s[1:-1].strip()
            continue
        if s.startswith("{") and s.endswith("}") and len(s) >= 2:
            # Verify outer braces match each other
            depth = 0
            balanced_outer = True
            for ci, ch in enumerate(s):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and ci != len(s) - 1:
                        balanced_outer = False
                        break
            if balanced_outer and depth == 0:
                s = s[1:-1].strip()
                continue
        if s.startswith(r"\displaystyle"):
            s = s[len(r"\displaystyle"):].strip()
            continue
        m = _WRAPPER_CMD_RE.match(s)
        if m:
            s = m.group(1).strip()
            continue
        break

    # Strip trailing punctuation (e.g. \boxed{123.} or \boxed{123,}) or leading +
    s = s.rstrip(".,;:")
    s = s.strip()
    if s.startswith("+"):
        s = s[1:].strip()

    # Remove LaTeX thin-space commands if present between digits? No — reject spaces inside digits
    # (e.g., "12 34" is ambiguous, not an AIME integer). Only pure digits allowed!
    if not re.fullmatch(r"[0-9]+", s):
        return None
    val = int(s)
    if 0 <= val <= 999:
        return val
    return None


def split_think_and_response(text: str, prompt_started_in_think: bool = True) -> Tuple[str, str, bool]:
    """
    Split generated model output into (think_part, response_part, closed_think).
    If the prompt ended with `<think>`, then `</think>` closes the thinking block.
    If `</think>` never appears when `prompt_started_in_think=True`, the model suffered
    truncation inside `<think>` and `response_part` is `""`.
    """
    # Strip trailing <|im_end|> or <|endoftext|>
    cleaned = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    end_tag = "</think>"
    pos = cleaned.rfind(end_tag)
    if pos >= 0:
        return cleaned[:pos], cleaned[pos + len(end_tag):], True
    if prompt_started_in_think:
        return cleaned, "", False
    return "", cleaned, True


def extract_aime_answer(
    text: str, prompt_started_in_think: bool = True
) -> Dict[str, Any]:
    """
    Deterministic AIME integer extractor (0..999).
    Primary rule (strict, matches standard thinking-model evals):
      1. Look ONLY in the post-`</think>` response text.
      2. Extract the LAST valid integer (0..999) inside `\\boxed{...}` (or `\\fbox{...}`).
      3. If no boxed integer exists in post-`</think>` text, accept an explicit final-answer
         statement (`Final Answer: NNN` / `The answer is NNN`) in post-`</think>` text.
      4. If `</think>` never appeared, primary `answer` is `None` (truncation death inside `<think>`).
    Diagnostic field:
      - `think_boxed_diagnostic`: last valid boxed integer inside `<think>` if truncated,
        logged ONLY for full transparency during Socratic/QA audit (NEVER used to score!).
    """
    think_part, resp_part, closed_think = split_think_and_response(
        text, prompt_started_in_think=prompt_started_in_think
    )

    def _extract_from_segment(seg: str) -> Tuple[Optional[int], Optional[str], Optional[str]]:
        if not seg.strip():
            return None, None, None
        for macro, source_name in ((r"\boxed", "boxed"), (r"\fbox", "fbox")):
            items = find_all_braced_macros(seg, macro)
            for item in reversed(items):
                val = parse_aime_integer_token(item)
                if val is not None:
                    return val, source_name, item
        # Fallback: explicit final answer line
        matches = list(_EXPLICIT_FINAL_RE.finditer(seg))
        if matches:
            raw_num = matches[-1].group(1)
            val = parse_aime_integer_token(raw_num)
            if val is not None:
                return val, "explicit_final_line", raw_num
        return None, None, None

    ans, source, raw_match = _extract_from_segment(resp_part)

    think_diag = None
    if not closed_think:
        td_val, _, _ = _extract_from_segment(think_part)
        think_diag = td_val

    return {
        "answer": ans,
        "source": source,
        "raw_match": raw_match,
        "closed_think": closed_think,
        "think_boxed_diagnostic": think_diag,
    }


# ============================================================================
# EXACT MCNEMAR TEST & DETERMINISTIC PAIRED BOOTSTRAP CI (Zero External Deps)
# ============================================================================

def mcnemar_exact(baseline_ok: List[bool], treatment_ok: List[bool]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary correctness vectors."""
    assert len(baseline_ok) == len(treatment_ok)
    n00 = n01 = n10 = n11 = 0
    for b, t in zip(baseline_ok, treatment_ok):
        if b and t:
            n11 += 1
        elif b and not t:
            n10 += 1
        elif not b and t:
            n01 += 1
        else:
            n00 += 1
    disc = n01 + n10
    if disc == 0:
        p_exact = 1.0
        p_mid = 1.0
    else:
        k = min(n01, n10)
        denom = float(1 << disc)
        tail = sum(math.comb(disc, i) for i in range(k + 1)) / denom
        p_exact = min(1.0, 2.0 * tail)
        p_mid = min(1.0, p_exact - (math.comb(disc, k) / denom))
    return {
        "n": len(baseline_ok),
        "n11_both_right": n11,
        "n00_both_wrong": n00,
        "n10_base_only": n10,
        "n01_treat_only": n01,
        "discordant": disc,
        "delta_correct": n01 - n10,
        "delta_acc": (n01 - n10) / len(baseline_ok) if baseline_ok else 0.0,
        "p_exact_two_sided": p_exact,
        "p_mid_two_sided": p_mid,
    }


def paired_bootstrap_ci(
    vals_a: List[float],
    vals_b: List[float],
    n_resamples: int = 10000,
    seed: int = 20261214,
) -> Dict[str, float]:
    """Deterministic paired bootstrap CI for mean(B) - mean(A)."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    diffs = [b - a for a, b in zip(vals_a, vals_b)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    samples = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    return {
        "obs_diff": obs,
        "ci90_lo": samples[int(0.05 * n_resamples)],
        "ci90_hi": samples[int(0.95 * n_resamples)],
        "ci95_lo": samples[int(0.025 * n_resamples)],
        "ci95_hi": samples[int(0.975 * n_resamples)],
    }


# ============================================================================
# HTTP CLIENT FOR `/v1/minsky/*` ON `llb-serve`
# ============================================================================

class MinskyHTTPClient:
    """Thin stdlib HTTP/JSON client for Leg 3's `/v1/minsky/*` endpoints."""

    def __init__(self, base_url: str, timeout_s: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _req(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = self.base_url + path
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                obj = json.loads(raw)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code} on {method} {path}: {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"URL error on {method} {path}: {e}") from e
        if isinstance(obj, dict) and obj.get("ok") is False:
            raise RuntimeError(f"Minsky op failed on {path}: {obj}")
        return obj

    def status(self) -> Dict[str, Any]:
        return self._req("GET", "/v1/minsky/status")

    def reset(
        self,
        tier: str = "vram",
        snap_fmt: str = "q8_0",
        max_depth: int = 8,
    ) -> Dict[str, Any]:
        return self._req(
            "POST",
            "/v1/minsky/reset",
            {"tier": tier, "snap_fmt": snap_fmt, "max_depth": max_depth},
        )

    def prefill(self, text: str, parse_special: int = 0) -> Dict[str, Any]:
        return self._req(
            "POST",
            "/v1/minsky/prefill",
            {"text": text, "parse_special": parse_special},
        )

    def prefill_segments(self, segments: List[Tuple[str, int]]) -> Dict[str, Any]:
        """Anti-injection segmented prefill matching Qwen4's encoding_qwen4.py."""
        total_added = 0
        total_ms = 0.0
        last_pos = 0
        for seg_text, parse_sp in segments:
            if not seg_text:
                continue
            r = self.prefill(seg_text, parse_special=parse_sp)
            total_added += int(r.get("added_tokens", 0))
            total_ms += float(r.get("prefill_ms", 0.0))
            last_pos = int(r.get("pos", last_pos))
        return {"added_tokens": total_added, "prefill_ms": total_ms, "pos": last_pos}

    def push(
        self,
        callee_save_mask: int = 0,
        prefill_text: Optional[str] = None,
        parse_special: int = 1,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"callee_save_mask": callee_save_mask}
        if prefill_text:
            body["prefill_text"] = prefill_text
            body["parse_special"] = parse_special
        return self._req("POST", "/v1/minsky/frames/push", body)

    def pop(
        self,
        commit_text: Optional[str] = None,
        spill_reg: Optional[int] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {}
        if commit_text:
            body["commit_text"] = commit_text
        if spill_reg is not None:
            body["spill_reg"] = spill_reg
        return self._req("POST", "/v1/minsky/frames/pop", body)

    def spill_load(
        self,
        handle: Optional[int] = None,
        reg: Optional[int] = None,
        reinject: bool = False,
        push_frame: bool = False,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "reinject": bool(reinject),
            "push_frame": bool(push_frame),
        }
        if handle is not None:
            body["handle"] = int(handle)
        if reg is not None:
            body["reg"] = int(reg)
        return self._req("POST", "/v1/minsky/spill/load", body)

    def reg_op(
        self,
        op: str,
        reg: int = 0,
        src: Optional[int] = None,
        imm: Optional[int] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"op": op, "reg": int(reg)}
        if src is not None:
            body["src"] = int(src)
        if imm is not None:
            body["imm"] = int(imm)
        return self._req("POST", "/v1/minsky/registers", body)

    def generate(
        self,
        max_tokens: int,
        mode: str = "free",
        temperature: float = 0.0,
        stop_strings: Optional[List[str]] = None,
        hard_budget_wrapup: bool = False,
        budget_reg: int = 0,
        wrapup_text: Optional[str] = None,
        wrapup_text_outside_think: Optional[str] = None,
        wrapup_tokens: int = WRAPUP_MAX_GEN_TOKENS,
        wrapup_stop_strings: Optional[List[str]] = None,
        structured_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "mode": mode,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if stop_strings:
            body["stop_strings"] = stop_strings
        if hard_budget_wrapup:
            body["hard_budget_wrapup"] = True
            body["budget_reg"] = int(budget_reg)
            if wrapup_text is not None:
                body["wrapup_text"] = wrapup_text
            if wrapup_text_outside_think is not None:
                body["wrapup_text_outside_think"] = wrapup_text_outside_think
            body["wrapup_tokens"] = int(wrapup_tokens)
            if wrapup_stop_strings:
                body["wrapup_stop_strings"] = wrapup_stop_strings
        if structured_spec is not None:
            body["structured"] = structured_spec
        return self._req("POST", "/v1/minsky/generate", body)


# ============================================================================
# SHARED PROMPT BUILDER & VOTING LOGIC
# ============================================================================

def build_shared_problem_segments(raw_prompt: str, effort: str) -> List[Tuple[str, int]]:
    """
    Qwen4 chat-formatted shared prefix ending right before `<|im_start|>assistant\\n<think>`.
    Matches `host/llb_qwen4_fmt.h:1438` (`q4_encode_chat_turn`) & `encoding_qwen4.py`.
    User problem text uses `parse_special=0` (anti-injection hygiene).
    """
    return [
        ("<|im_start|>system\n", 1),
        (f"Reasoning effort is set to {effort}.", 0),
        ("<|im_end|>\n<|im_start|>system\n", 1),
        (SYSTEM_PROMPT, 0),
        ("<|im_end|>\n<|im_start|>user\n", 1),
        (raw_prompt, 0),
        ("<|im_end|>\n", 1),
    ]


def vote_three_candidates(
    a1: Optional[int], a2: Optional[int], a3: Optional[int]
) -> Tuple[Optional[int], str]:
    """
    Deterministic vote rule shared identically by Arm A2 and Arm B:
    - If a1 == a2 (both valid): early-exit consensus -> a1
    - Else if a3 == a1 (both valid): 2-of-3 majority -> a3
    - Else if a3 == a2 (both valid): 2-of-3 majority -> a3
    - Else if a3 valid: tie-breaker judge verdict -> a3
    - Else if a1 valid: fallback -> a1
    - Else if a2 valid: fallback -> a2
    - Else: None
    """
    if a1 is not None and a2 is not None and a1 == a2:
        return a1, "consensus_12_early_exit"
    if a3 is not None and a1 is not None and a3 == a1:
        return a3, "majority_13"
    if a3 is not None and a2 is not None and a3 == a2:
        return a3, "majority_23"
    if a3 is not None:
        return a3, "tiebreaker_3"
    if a1 is not None:
        return a1, "fallback_1"
    if a2 is not None:
        return a2, "fallback_2"
    return None, "no_valid_answer"


def query_gpu_vram_mib() -> Optional[int]:
    """Read live RTX 3090 VRAM used (MiB) via nvidia-smi (best-effort)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            return int(out.splitlines()[0].strip())
    except Exception:
        pass
    return None


# ============================================================================
# ARM RUNNERS (A1, A2, B)
# ============================================================================

def run_arm_a1(
    client: MinskyHTTPClient,
    raw_prompt: str,
    budget: int,
    effort: str,
    tier: str,
    snap_fmt: str,
) -> Dict[str, Any]:
    """Arm A1: Single-shot baseline (budget B, NO DECJZ wrap-up, NO stack frames)."""
    t0 = time.perf_counter()
    client.reset(tier=tier, snap_fmt=snap_fmt, max_depth=4)
    pf = client.prefill_segments(
        build_shared_problem_segments(raw_prompt, effort)
        + [("<|im_start|>assistant\n<think>", 1)]
    )
    gen = client.generate(
        max_tokens=budget,
        mode="free",
        temperature=0.0,
        stop_strings=["<|im_end|>"],
        hard_budget_wrapup=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = str(gen.get("text", ""))
    ext = extract_aime_answer(text, prompt_started_in_think=True)
    peak_pos = int(gen.get("pos", pf["pos"]))
    tokens = int(gen.get("tokens", 0))
    finish = str(gen.get("finish_reason", "unknown"))
    trunc_think = (not ext["closed_think"]) and (finish == "length" or tokens >= budget)

    return {
        "arm": "A1_single_shot",
        "final_pred": ext["answer"],
        "vote_rule": "single_shot",
        "truncated_in_think": trunc_think,
        "early_exited": False,
        "total_tokens": tokens,
        "prefill_tokens": pf["added_tokens"],
        "peak_kv_tokens": peak_pos,
        "total_wall_ms": round(wall_ms, 3),
        "total_gpu_calls": int(gen.get("gpu_calls", tokens)),
        "vram_used_mib": query_gpu_vram_mib(),
        "attempts": [
            {
                "index": 1,
                "raw_text": text,
                "extracted": ext["answer"],
                "extract_source": ext["source"],
                "closed_think": ext["closed_think"],
                "think_boxed_diagnostic": ext["think_boxed_diagnostic"],
                "finish_reason": finish,
                "tokens": tokens,
                "gpu_calls": int(gen.get("gpu_calls", tokens)),
                "decode_ms": float(gen.get("decode_ms", 0.0)),
                "pos_end": peak_pos,
            }
        ],
    }


def run_arm_a2(
    client: MinskyHTTPClient,
    raw_prompt: str,
    budget: int,
    effort: str,
    tier: str,
    snap_fmt: str,
) -> Dict[str, Any]:
    """
    Arm A2: Compute-matched flat multi-attempt baseline (total generated budget <= 3 * B).
    Appends attempts sequentially onto ONE growing KV cache without POP and without DECJZ wrap-up.
    Uses the EXACT same adaptive early-exit (`a1 == a2`) and voting rule as Arm B.
    """
    t0 = time.perf_counter()
    total_budget = 3 * budget
    used_gen = 0
    total_prefill = 0
    total_gpu_calls = 0
    peak_pos = 0
    attempts: List[Dict[str, Any]] = []

    client.reset(tier=tier, snap_fmt=snap_fmt, max_depth=4)
    pf = client.prefill_segments(
        build_shared_problem_segments(raw_prompt, effort)
        + [("<|im_start|>assistant\n<think>", 1)]
    )
    total_prefill += pf["added_tokens"]
    peak_pos = max(peak_pos, pf["pos"])

    # Attempt 1 (budget B)
    g1 = client.generate(
        max_tokens=budget,
        mode="free",
        temperature=0.0,
        stop_strings=["<|im_end|>"],
        hard_budget_wrapup=False,
    )
    t1 = str(g1.get("text", ""))
    e1 = extract_aime_answer(t1, prompt_started_in_think=True)
    tok1 = int(g1.get("tokens", 0))
    used_gen += tok1
    total_gpu_calls += int(g1.get("gpu_calls", tok1))
    pos1 = int(g1.get("pos", peak_pos))
    peak_pos = max(peak_pos, pos1)
    attempts.append(
        {
            "index": 1,
            "raw_text": t1,
            "extracted": e1["answer"],
            "extract_source": e1["source"],
            "closed_think": e1["closed_think"],
            "think_boxed_diagnostic": e1["think_boxed_diagnostic"],
            "finish_reason": str(g1.get("finish_reason", "unknown")),
            "tokens": tok1,
            "gpu_calls": int(g1.get("gpu_calls", tok1)),
            "decode_ms": float(g1.get("decode_ms", 0.0)),
            "pos_end": pos1,
        }
    )

    # Attempt 2 (budget B, appended flatly onto growing KV cache without POP!)
    # Close truncated </think> cleanly if Attempt 1 hit length inside <think> so A2 never
    # suffers malformed unclosed <think> tags in its KV cache.
    close1 = ""
    if not e1["closed_think"]:
        close1 += "</think>"
    if "<|im_end|>" not in t1:
        close1 += "<|im_end|>"
    pf2 = client.prefill_segments(
        [
            (f"{close1}\n<|im_start|>user\n", 1),
            (A2_ATTEMPT2_USER, 0),
            ("<|im_end|>\n<|im_start|>assistant\n<think>", 1),
        ]
    )
    total_prefill += pf2["added_tokens"]
    peak_pos = max(peak_pos, pf2["pos"])

    rem2 = min(budget, max(0, total_budget - used_gen))
    g2 = client.generate(
        max_tokens=rem2,
        mode="free",
        temperature=0.0,
        stop_strings=["<|im_end|>"],
        hard_budget_wrapup=False,
    )
    t2 = str(g2.get("text", ""))
    e2 = extract_aime_answer(t2, prompt_started_in_think=True)
    tok2 = int(g2.get("tokens", 0))
    used_gen += tok2
    total_gpu_calls += int(g2.get("gpu_calls", tok2))
    pos2 = int(g2.get("pos", peak_pos))
    peak_pos = max(peak_pos, pos2)
    attempts.append(
        {
            "index": 2,
            "raw_text": t2,
            "extracted": e2["answer"],
            "extract_source": e2["source"],
            "closed_think": e2["closed_think"],
            "think_boxed_diagnostic": e2["think_boxed_diagnostic"],
            "finish_reason": str(g2.get("finish_reason", "unknown")),
            "tokens": tok2,
            "gpu_calls": int(g2.get("gpu_calls", tok2)),
            "decode_ms": float(g2.get("decode_ms", 0.0)),
            "pos_end": pos2,
        }
    )

    a1, a2 = e1["answer"], e2["answer"]
    a3: Optional[int] = None
    early_exited = (a1 is not None and a2 is not None and a1 == a2)

    if not early_exited:
        close2 = ""
        if not e2["closed_think"]:
            close2 += "</think>"
        if "<|im_end|>" not in t2:
            close2 += "<|im_end|>"
        if a1 is not None and a2 is not None:
            a2_u3 = A2_ATTEMPT3_BOTH_VALID.replace("{a1}", str(a1)).replace("{a2}", str(a2))
        elif a1 is not None or a2 is not None:
            a2_u3 = A2_ATTEMPT3_ONE_VALID.replace("{a_valid}", str(a1 if a1 is not None else a2))
        else:
            a2_u3 = A2_ATTEMPT3_NONE_VALID
        pf3 = client.prefill_segments(
            [
                (f"{close2}\n<|im_start|>user\n", 1),
                (a2_u3, 0),
                ("<|im_end|>\n<|im_start|>assistant\n<think>", 1),
            ]
        )
        total_prefill += pf3["added_tokens"]
        peak_pos = max(peak_pos, pf3["pos"])
        rem3 = min(budget, max(0, total_budget - used_gen))
        g3 = client.generate(
            max_tokens=rem3,
            mode="free",
            temperature=0.0,
            stop_strings=["<|im_end|>"],
            hard_budget_wrapup=False,
        )
        t3 = str(g3.get("text", ""))
        e3 = extract_aime_answer(t3, prompt_started_in_think=True)
        tok3 = int(g3.get("tokens", 0))
        used_gen += tok3
        total_gpu_calls += int(g3.get("gpu_calls", tok3))
        pos3 = int(g3.get("pos", peak_pos))
        peak_pos = max(peak_pos, pos3)
        a3 = e3["answer"]
        attempts.append(
            {
                "index": 3,
                "raw_text": t3,
                "extracted": e3["answer"],
                "extract_source": e3["source"],
                "closed_think": e3["closed_think"],
                "think_boxed_diagnostic": e3["think_boxed_diagnostic"],
                "finish_reason": str(g3.get("finish_reason", "unknown")),
                "tokens": tok3,
                "gpu_calls": int(g3.get("gpu_calls", tok3)),
                "decode_ms": float(g3.get("decode_ms", 0.0)),
                "pos_end": pos3,
            }
        )

    final_pred, vote_rule = vote_three_candidates(a1, a2, a3)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    any_trunc = any((not a["closed_think"]) for a in attempts)
    all_trunc = all((not a["closed_think"]) for a in attempts)

    return {
        "arm": "A2_flat_multi_attempt",
        "final_pred": final_pred,
        "vote_rule": vote_rule,
        "branch1_pred": a1,
        "truncated_in_think": all_trunc,
        "any_attempt_truncated_in_think": any_trunc,
        "truncation_count": sum(1 for a in attempts if not a["closed_think"]),
        "early_exited": early_exited,
        "num_attempts": len(attempts),
        "total_tokens": used_gen,
        "prefill_tokens": total_prefill,
        "peak_kv_tokens": peak_pos,
        "total_wall_ms": round(wall_ms, 3),
        "total_gpu_calls": total_gpu_calls,
        "vram_used_mib": query_gpu_vram_mib(),
        "attempts": attempts,
    }


def run_arm_b(
    client: MinskyHTTPClient,
    raw_prompt: str,
    budget: int,
    effort: str,
    tier: str,
    snap_fmt: str,
) -> Dict[str, Any]:
    """
    Arm B: Minsky Stack-Frame Tree/Verify + Compressed GDN + `DECJZ` Hard-Budget Wrap-Up.
    - Prefills the AIME problem ONCE (`0` re-prefill across branches!).
    - Strictly budget-matched: each branch spends at most `B` total tokens
      (`main_budget = B - WRAPUP_RESERVE_TOKENS`, plus forced wrap-up + up to `WRAPUP_MAX_GEN_TOKENS`,
       strictly `<= B` per branch and `<= 3 * B` total!).
    - Stores candidates in exact Minsky registers `R[1]`, `R[2]`, `R[3]`, spills traces
      to `R[11]`, `R[12]`, `R[13]`, and executes exact `CMP` for adaptive early exit & voting!
    """
    assert budget > WRAPUP_RESERVE_TOKENS + 16, f"budget {budget} too small for wrapup reserve"
    main_budget = budget - WRAPUP_RESERVE_TOKENS
    t0 = time.perf_counter()

    rst = client.reset(tier=tier, snap_fmt=snap_fmt, max_depth=8)
    bytes_per_frame = int(rst.get("bytes_per_frame", 0))

    # Prefill the AIME problem ONCE (shared root prefix!)
    pf_root = client.prefill_segments(build_shared_problem_segments(raw_prompt, effort))
    root_pos = int(pf_root["pos"])
    total_prefill = pf_root["added_tokens"]
    peak_pos = root_pos
    total_gen_tokens = 0
    total_gpu_calls = 0
    total_push_ms = 0.0
    total_pop_ms = 0.0
    branches: List[Dict[str, Any]] = []
    spill_handles: Dict[str, int] = {}

    def _run_branch(
        branch_idx: int,
        think_prefix: str,
        cand_reg: int,
        spill_reg: int,
    ) -> Tuple[Optional[int], Dict[str, Any]]:
        nonlocal peak_pos, total_prefill, total_gen_tokens, total_gpu_calls
        nonlocal total_push_ms, total_pop_ms

        # Push compressed GDN stack frame right at root_pos
        p = client.push(callee_save_mask=0)
        total_push_ms += float(p.get("push_ms", 0.0))

        # Prefill branch assistant opener (+ optional diversity/tiebreaker think prefix)
        segs: List[Tuple[str, int]] = [("<|im_start|>assistant\n<think>", 1)]
        if think_prefix:
            segs.append((think_prefix, 0))
        pf_b = client.prefill_segments(segs)
        total_prefill += pf_b["added_tokens"]
        peak_pos = max(peak_pos, pf_b["pos"])

        # Initialize Minsky budget register R[0] = main_budget for DECJZ wrap-up!
        client.reg_op("set", reg=0, imm=main_budget)

        gen = client.generate(
            max_tokens=main_budget,
            mode="free",
            temperature=0.0,
            stop_strings=["<|im_end|>"],
            hard_budget_wrapup=True,
            budget_reg=0,
            wrapup_text=DEFAULT_WRAPUP_TEXT,
            wrapup_text_outside_think=DEFAULT_WRAPUP_TEXT_OUTSIDE_THINK,
            wrapup_tokens=WRAPUP_MAX_GEN_TOKENS,
            wrapup_stop_strings=["<|im_end|>", "\n"],
        )
        raw_text = str(gen.get("text", ""))
        pos_end = int(gen.get("pos", pf_b["pos"]))
        peak_pos = max(peak_pos, pos_end)
        toks = int(gen.get("tokens", 0))
        free_toks = int(gen.get("free_tokens", toks))
        forced_toks = int(gen.get("forced_tokens", 0))
        gpu_calls = int(gen.get("gpu_calls", toks))
        finish = str(gen.get("finish_reason", "unknown"))
        wrapup_triggered = bool(
            gen.get("wrapup_triggered", forced_toks > 0 or finish == "budget_wrapup")
        )
        total_gen_tokens += toks
        total_gpu_calls += gpu_calls

        ext = extract_aime_answer(raw_text, prompt_started_in_think=True)
        cand_val = ext["answer"]

        # Store integer candidate into exact Minsky register R[cand_reg] (-1 if invalid)
        client.reg_op("set", reg=cand_reg, imm=cand_val if cand_val is not None else -1)

        # POP frame back to root_pos (< 1.5 ms, 0 re-prefill!), saving trace to spill_reg!
        pop_res = client.pop(spill_reg=spill_reg)
        total_pop_ms += float(pop_res.get("pop_ms", 0.0))
        sp_handle = int(pop_res.get("spill_handle", 0))
        spill_handles[f"branch_{branch_idx}"] = sp_handle
        if int(pop_res.get("pos", root_pos)) != root_pos:
            raise RuntimeError(
                f"Minsky POP pos mismatch on branch {branch_idx}: "
                f"got {pop_res.get('pos')}, expected root_pos={root_pos}"
            )

        rec = {
            "index": branch_idx,
            "raw_text": raw_text,
            "extracted": cand_val,
            "extract_source": ext["source"],
            "closed_think": ext["closed_think"],
            "think_boxed_diagnostic": ext["think_boxed_diagnostic"],
            "finish_reason": finish,
            "wrapup_triggered": wrapup_triggered,
            "tokens": toks,
            "free_tokens": free_toks,
            "forced_tokens": forced_toks,
            "gpu_calls": gpu_calls,
            "decode_ms": float(gen.get("decode_ms", 0.0)),
            "push_ms": float(p.get("push_ms", 0.0)),
            "pop_ms": float(pop_res.get("pop_ms", 0.0)),
            "snapshot_bytes": int(p.get("snapshot_bytes", bytes_per_frame)),
            "spill_handle": sp_handle,
            "spill_tokens": int(pop_res.get("spill_tokens", 0)),
            "pos_end": pos_end,
            "cand_reg": cand_reg,
        }
        return cand_val, rec

    # Branch 1: Direct method (EXACT SAME prompt as Arm A1! Isolates DECJZ wrap-up!)
    a1, rec1 = _run_branch(1, "", cand_reg=1, spill_reg=11)
    branches.append(rec1)

    # Branch 2: Clean popped context, alternative independent approach
    a2, rec2 = _run_branch(2, B_BRANCH2_THINK_PREFIX, cand_reg=2, spill_reg=12)
    branches.append(rec2)

    # Exact Minsky CMP(R[1], R[2]) for adaptive early exit!
    cmp12 = client.reg_op("cmp", reg=1, src=2)
    cmp12_val = int(cmp12.get("value", 1))
    early_exited = (a1 is not None and a2 is not None and cmp12_val == 0)

    a3: Optional[int] = None
    if not early_exited:
        if a1 is not None and a2 is not None:
            b3_prefix = B_BRANCH3_BOTH_VALID.replace("{a1}", str(a1)).replace("{a2}", str(a2))
        elif a1 is not None or a2 is not None:
            b3_prefix = B_BRANCH3_ONE_VALID.replace("{a_valid}", str(a1 if a1 is not None else a2))
        else:
            b3_prefix = B_BRANCH3_NONE_VALID
        a3, rec3 = _run_branch(3, b3_prefix, cand_reg=3, spill_reg=13)
        branches.append(rec3)

        # Exercise exact Minsky CMP for 2-of-3 majority verification
        cmp31 = int(client.reg_op("cmp", reg=3, src=1).get("value", 1))
        cmp32 = int(client.reg_op("cmp", reg=3, src=2).get("value", 1))
        if a3 is not None and a1 is not None and cmp31 == 0:
            final_pred, vote_rule = a3, "majority_13_cmp"
        elif a3 is not None and a2 is not None and cmp32 == 0:
            final_pred, vote_rule = a3, "majority_23_cmp"
        else:
            final_pred, vote_rule = vote_three_candidates(a1, a2, a3)
    else:
        final_pred, vote_rule = a1, "consensus_12_cmp_early_exit"

    wall_ms = (time.perf_counter() - t0) * 1000.0
    any_trunc = any((not b["closed_think"]) for b in branches)
    all_trunc = all((not b["closed_think"]) for b in branches)

    return {
        "arm": "B_minsky_stack_decjz",
        "final_pred": final_pred,
        "vote_rule": vote_rule,
        "branch1_pred": a1,
        "branch1_closed_think": rec1["closed_think"],
        "branch1_wrapup_triggered": rec1["wrapup_triggered"],
        "truncated_in_think": all_trunc,
        "any_branch_truncated_in_think": any_trunc,
        "truncation_count": sum(1 for b in branches if not b["closed_think"]),
        "wrapup_trigger_count": sum(1 for b in branches if b["wrapup_triggered"]),
        "early_exited": early_exited,
        "num_branches": len(branches),
        "root_pos": root_pos,
        "total_tokens": total_gen_tokens,
        "prefill_tokens": total_prefill,
        "peak_kv_tokens": peak_pos,
        "bytes_per_frame": bytes_per_frame,
        "total_push_ms": round(total_push_ms, 3),
        "total_pop_ms": round(total_pop_ms, 3),
        "total_wall_ms": round(wall_ms, 3),
        "total_gpu_calls": total_gpu_calls,
        "spill_handles": spill_handles,
        "vram_used_mib": query_gpu_vram_mib(),
        "branches": branches,
    }


# ============================================================================
# SUMMARY & REPORTING
# ============================================================================

def summarize_results(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    a1_ok = [bool(r["A1"]["correct"]) for r in records]
    a2_ok = [bool(r["A2"]["correct"]) for r in records]
    b_ok = [bool(r["B"]["correct"]) for r in records]
    b1_ok = [bool(r["B"]["branch1_correct"]) for r in records]

    def _med(xs: List[float]) -> float:
        ys = sorted(xs)
        m = len(ys)
        return ys[m // 2] if m % 2 == 1 else 0.5 * (ys[m // 2 - 1] + ys[m // 2])

    a1_kv = [r["A1"]["peak_kv_tokens"] for r in records]
    a2_kv = [r["A2"]["peak_kv_tokens"] for r in records]
    b_kv = [r["B"]["peak_kv_tokens"] for r in records]

    a1_ms = [r["A1"]["total_wall_ms"] for r in records]
    a2_ms = [r["A2"]["total_wall_ms"] for r in records]
    b_ms = [r["B"]["total_wall_ms"] for r in records]

    a1_trunc = sum(1 for r in records if r["A1"]["truncated_in_think"])
    a2_trunc_attempts = sum(r["A2"]["truncation_count"] for r in records)
    a2_total_attempts = sum(r["A2"]["num_attempts"] for r in records)
    b_trunc_branches = sum(r["B"]["truncation_count"] for r in records)
    b_total_branches = sum(r["B"]["num_branches"] for r in records)
    b_wrapups = sum(r["B"]["wrapup_trigger_count"] for r in records)

    a2_early = sum(1 for r in records if r["A2"]["early_exited"])
    b_early = sum(1 for r in records if r["B"]["early_exited"])

    # Built-in temp=0 HTTP state-isolation canary: Arm A2 Attempt 1 starts from the exact
    # same prefix as Arm A1 and must match verbatim (expected 30/30).
    a2_att1_exact_text = sum(
        1 for r in records
        if r["A1"]["attempts"][0]["raw_text"] == r["A2"]["attempts"][0]["raw_text"]
    )
    a2_att1_exact_pred = sum(
        1 for r in records
        if r["A1"]["final_pred"] == r["A2"]["attempts"][0]["extracted"]
    )

    # Stratified DECJZ impact: explicitly report rescues on A1-truncated problems AND
    # any early-cutoff harms on A1-completed problems (e.g. if A1 finished in tokens B-32..B).
    trunc_idx = [i for i, r in enumerate(records) if r["A1"]["truncated_in_think"]]
    comp_idx = [i for i, r in enumerate(records) if not r["A1"]["truncated_in_think"]]
    strat_decjz = {
        "on_A1_truncated": {
            "n": len(trunc_idx),
            "A1_correct": sum(1 for i in trunc_idx if a1_ok[i]),
            "B1_decjz_correct": sum(1 for i in trunc_idx if b1_ok[i]),
            "B_full_correct": sum(1 for i in trunc_idx if b_ok[i]),
            "decjz_rescues_B1": sum(1 for i in trunc_idx if b1_ok[i] and not a1_ok[i]),
        },
        "on_A1_completed": {
            "n": len(comp_idx),
            "A1_correct": sum(1 for i in comp_idx if a1_ok[i]),
            "B1_decjz_correct": sum(1 for i in comp_idx if b1_ok[i]),
            "B_full_correct": sum(1 for i in comp_idx if b_ok[i]),
            "decjz_early_cutoff_harms_B1": sum(1 for i in comp_idx if a1_ok[i] and not b1_ok[i]),
            "decjz_gains_on_completed_B1": sum(1 for i in comp_idx if b1_ok[i] and not a1_ok[i]),
        },
    }

    summary = {
        "n_problems": n,
        "accuracy": {
            "A1_single_shot": {"correct": sum(a1_ok), "total": n, "rate": sum(a1_ok) / n},
            "B_branch1_decjz_ablation": {"correct": sum(b1_ok), "total": n, "rate": sum(b1_ok) / n},
            "A2_flat_multi_attempt": {"correct": sum(a2_ok), "total": n, "rate": sum(a2_ok) / n},
            "B_minsky_stack_decjz": {"correct": sum(b_ok), "total": n, "rate": sum(b_ok) / n},
        },
        "determinism_canary": {
            "a2_attempt1_matches_a1_text": a2_att1_exact_text,
            "a2_attempt1_matches_a1_pred": a2_att1_exact_pred,
            "total": n,
        },
        "decjz_stratified": strat_decjz,
        "truncation_death": {
            "A1_truncated_problems": a1_trunc,
            "A1_truncation_rate": a1_trunc / n,
            "A2_truncated_attempts": a2_trunc_attempts,
            "A2_total_attempts": a2_total_attempts,
            "A2_attempt_truncation_rate": a2_trunc_attempts / max(1, a2_total_attempts),
            "B_truncated_branches": b_trunc_branches,
            "B_total_branches": b_total_branches,
            "B_branch_truncation_rate": b_trunc_branches / max(1, b_total_branches),
            "B_decjz_wrapups_triggered": b_wrapups,
        },
        "early_exit": {
            "A2_early_exits": a2_early,
            "A2_early_exit_rate": a2_early / n,
            "B_early_exits": b_early,
            "B_early_exit_rate": b_early / n,
        },
        "peak_kv_tokens": {
            "A1_median": _med(a1_kv),
            "A2_median": _med(a2_kv),
            "B_median": _med(b_kv),
            "A2_max": max(a2_kv),
            "B_max": max(b_kv),
            "A2_over_B_median_ratio": _med(a2_kv) / max(1.0, _med(b_kv)),
            "A2_over_B_max_ratio": max(a2_kv) / max(1.0, max(b_kv)),
        },
        "wall_ms": {
            "A1_total_s": round(sum(a1_ms) / 1000.0, 2),
            "A2_total_s": round(sum(a2_ms) / 1000.0, 2),
            "B_total_s": round(sum(b_ms) / 1000.0, 2),
            "A1_median_ms": round(_med(a1_ms), 2),
            "A2_median_ms": round(_med(a2_ms), 2),
            "B_median_ms": round(_med(b_ms), 2),
            "B_total_push_ms": round(sum(r["B"]["total_push_ms"] for r in records), 2),
            "B_total_pop_ms": round(sum(r["B"]["total_pop_ms"] for r in records), 2),
        },
        "tokens": {
            "A1_total_gen": sum(r["A1"]["total_tokens"] for r in records),
            "A2_total_gen": sum(r["A2"]["total_tokens"] for r in records),
            "B_total_gen": sum(r["B"]["total_tokens"] for r in records),
            "A2_total_prefill": sum(r["A2"]["prefill_tokens"] for r in records),
            "B_total_prefill": sum(r["B"]["prefill_tokens"] for r in records),
        },
        "stats": {
            "B_vs_A1_mcnemar": mcnemar_exact(a1_ok, b_ok),
            "B_vs_A2_mcnemar": mcnemar_exact(a2_ok, b_ok),
            "B1_decjz_vs_A1_mcnemar": mcnemar_exact(a1_ok, b1_ok),
            "B_vs_B1_multibranch_mcnemar": mcnemar_exact(b1_ok, b_ok),
            "B_vs_A1_acc_bootstrap": paired_bootstrap_ci(
                [1.0 if x else 0.0 for x in a1_ok], [1.0 if x else 0.0 for x in b_ok]
            ),
            "B_vs_A2_acc_bootstrap": paired_bootstrap_ci(
                [1.0 if x else 0.0 for x in a2_ok], [1.0 if x else 0.0 for x in b_ok]
            ),
            "B1_vs_A1_acc_bootstrap": paired_bootstrap_ci(
                [1.0 if x else 0.0 for x in a1_ok], [1.0 if x else 0.0 for x in b1_ok]
            ),
            "B_vs_B1_acc_bootstrap": paired_bootstrap_ci(
                [1.0 if x else 0.0 for x in b1_ok], [1.0 if x else 0.0 for x in b_ok]
            ),
            "A2_vs_B_wall_ms_bootstrap": paired_bootstrap_ci(b_ms, a2_ms),
        },
    }
    return summary


# ============================================================================
# CPU-ONLY SELF-TEST SUITE (Extractor + Stats + Mock End-to-End 3-Arm Harness)
# ============================================================================

def _run_extractor_unit_tests() -> int:
    cases = [
        # (name, text, started_in_think, expected_answer, expected_closed_think)
        ("basic_boxed", "step 1\n</think>\nTherefore \\boxed{42}.", True, 42, True),
        ("leading_zeros", "work</think>\\boxed{007}", True, 7, True),
        ("zero_answer", "work</think>\\boxed{000}", True, 0, True),
        ("max_999", "work</think>\\boxed{999}", True, 999, True),
        ("out_of_range_1000", "work</think>\\boxed{1000}", True, None, True),
        ("negative_rejected", "work</think>\\boxed{-5}", True, None, True),
        ("fraction_rejected", "work</think>\\boxed{\\frac{1}{2}}", True, None, True),
        ("decimal_rejected", "work</think>\\boxed{42.5}", True, None, True),
        ("nested_text_macro", "work</think>\\boxed{\\text{084}}", True, 84, True),
        ("nested_mathbf_text", "work</think>\\boxed{\\mathbf{\\text{315}}}", True, 315, True),
        ("nested_braces_dollar", "work</think>\\boxed{{$099$}}", True, 99, True),
        ("displaystyle_boxed", "work</think>\\boxed{\\displaystyle 721}", True, 721, True),
        ("trailing_period_inside", "work</think>\\boxed{512.}", True, 512, True),
        ("multiple_boxed_takes_last", "work</think>First \\boxed{111}, wait actually \\boxed{222}.", True, 222, True),
        ("ignores_boxed_inside_think", "maybe \\boxed{111} no wait</think>Final: \\boxed{333}", True, 333, True),
        ("truncation_death_in_think", "let x = 5, maybe \\boxed{111} still thinking...", True, None, False),
        ("decjz_wrapup_closed", "still working...\n</think>\nFinal Answer: \\boxed{614}", True, 614, True),
        ("decjz_wrapup_unclosed_brace", "still working...\n</think>\nFinal Answer: \\boxed{089<|im_end|>", True, 89, True),
        ("fbox_fallback", "ok</think>The answer is \\fbox{456}.", True, 456, True),
        ("explicit_final_line", "ok</think>Hence Final Answer: 789.", True, 789, True),
        ("explicit_answer_is", "ok</think>Therefore, the answer is 012", True, 12, True),
        ("no_random_prose_scrape", "ok</think>We found 17 cases and 42 subcases.", True, None, True),
        ("comma_number_rejected", "ok</think>\\boxed{1,024}", True, None, True),
        ("spaces_between_digits_rejected", "ok</think>\\boxed{12 34}", True, None, True),
        ("boxed_with_plus", "ok</think>\\boxed{+055}", True, 55, True),
        ("multiple_think_tags_uses_last", "a</think>b</think>\\boxed{901}", True, 901, True),
        ("boxedfoo_not_matched", "ok</think>\\boxedfoo{123}", True, None, True),
        ("empty_boxed", "ok</think>\\boxed{}", True, None, True),
        ("im_end_stripped", "ok</think>\\boxed{048}<|im_end|>", True, 48, True),
        ("no_think_mode", "Solution: \\boxed{321}", False, 321, True),
        ("invalid_last_falls_back_to_prev_valid", "ok</think>\\boxed{123} and check \\boxed{x+y}", True, 123, True),
    ]
    for name, txt, in_think, exp_ans, exp_closed in cases:
        res = extract_aime_answer(txt, prompt_started_in_think=in_think)
        assert res["answer"] == exp_ans, f"[{name}] got answer={res['answer']}, expected {exp_ans} ({res})"
        assert res["closed_think"] == exp_closed, f"[{name}] got closed_think={res['closed_think']}, expected {exp_closed}"
    # Verify diagnostic captured boxed inside unclosed think without affecting primary score
    diag_res = extract_aime_answer("maybe \\boxed{111} still thinking", prompt_started_in_think=True)
    assert diag_res["answer"] is None and diag_res["think_boxed_diagnostic"] == 111
    return len(cases) + 1


def _run_stats_unit_tests() -> int:
    # Exact McNemar known values: n01=6, n10=0 -> p = 2 * (1/2)^6 = 2/64 = 0.03125
    base = [False] * 10
    treat = [True] * 6 + [False] * 4
    mc = mcnemar_exact(base, treat)
    assert abs(mc["p_exact_two_sided"] - (2.0 / 64.0)) < 1e-12, mc
    assert mc["n01_treat_only"] == 6 and mc["n10_base_only"] == 0
    # Zero discordant -> p = 1.0
    mc0 = mcnemar_exact([True, False], [True, False])
    assert mc0["p_exact_two_sided"] == 1.0
    # Bootstrap sanity
    ci = paired_bootstrap_ci([0.0] * 10, [1.0] * 10, n_resamples=500, seed=1)
    assert ci["obs_diff"] == 1.0 and ci["ci95_lo"] == 1.0 and ci["ci95_hi"] == 1.0
    return 3


def _run_mock_e2e_test() -> int:
    """Spin up an in-process mock `/v1/minsky/*` HTTP server and test all 3 arms end-to-end."""

    state: Dict[str, Any] = {
        "pos": 0,
        "stack": [],
        "regs": [0] * 32,
        "spills": {},
        "next_handle": 1,
        "prompt_log": "",
        "gen_call": 0,
    }

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, obj: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/minsky/status":
                self._send({"ok": True, "pos": state["pos"], "depth": len(state["stack"]), "model": "mock"})
            else:
                self._send({"ok": False, "error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            if self.path == "/v1/minsky/reset":
                state["pos"] = 0
                state["stack"] = []
                state["regs"] = [0] * 32
                state["spills"] = {}
                state["next_handle"] = 1
                state["prompt_log"] = ""
                state["gen_call"] = 0
                self._send({
                    "ok": True, "pos": 0, "depth": 0,
                    "tier": body.get("tier", "vram"),
                    "snap_fmt": body.get("snap_fmt", "q8_0"),
                    "bytes_per_frame": 18874368,
                    "registers": state["regs"],
                })
            elif self.path == "/v1/minsky/prefill":
                txt = body.get("text", "")
                added = max(1, len(txt) // 4)
                state["pos"] += added
                state["prompt_log"] += txt
                self._send({"ok": True, "added_tokens": added, "pos": state["pos"], "prefill_ms": 0.5})
            elif self.path == "/v1/minsky/frames/push":
                saved = state["pos"]
                state["stack"].append((saved, len(state["prompt_log"])))
                self._send({
                    "ok": True, "depth": len(state["stack"]), "saved_pos": saved,
                    "pos": state["pos"], "snapshot_bytes": 18874368, "push_ms": 0.4,
                    "registers": state["regs"],
                })
            elif self.path == "/v1/minsky/frames/pop":
                saved, pl_len = state["stack"].pop()
                spilled_toks = max(0, state["pos"] - saved)
                h = state["next_handle"]
                state["next_handle"] += 1
                state["spills"][h] = state["prompt_log"][pl_len:]
                state["pos"] = saved
                state["prompt_log"] = state["prompt_log"][:pl_len]
                if "spill_reg" in body:
                    state["regs"][int(body["spill_reg"])] = h
                self._send({
                    "ok": True, "depth": len(state["stack"]), "pos": state["pos"],
                    "pop_ms": 0.35, "spill_handle": h, "spill_tokens": spilled_toks,
                    "registers": state["regs"],
                })
            elif self.path == "/v1/minsky/registers":
                op = body["op"]
                r = int(body.get("reg", 0))
                val = state["regs"][r]
                if op == "set":
                    state["regs"][r] = int(body["imm"])
                    val = state["regs"][r]
                elif op == "inc":
                    state["regs"][r] += 1
                    val = state["regs"][r]
                elif op == "cmp":
                    s = int(body["src"])
                    a, b = state["regs"][r], state["regs"][s]
                    val = -1 if a < b else (1 if a > b else 0)
                self._send({"ok": True, "value": val, "registers": state["regs"]})
            elif self.path == "/v1/minsky/generate":
                state["gen_call"] += 1
                gc = state["gen_call"]
                wrap = bool(body.get("hard_budget_wrapup", False))
                max_t = int(body.get("max_tokens", 128))
                # Problem 1 ("MOCK-P1", gold=42): truncates without DECJZ, succeeds with DECJZ + consensus early exit!
                # Problem 2 ("MOCK-P2", gold=17): disagrees on B1=18 vs B2=17, resolved on B3=17!
                is_p1 = "MOCK-P1" in state["prompt_log"]
                if is_p1:
                    if not wrap:
                        txt = "working on algebra still thinking..."
                        toks, forced, fin = max_t, 0, "length"
                    else:
                        txt = "working..." + body.get("wrapup_text", DEFAULT_WRAPUP_TEXT) + "42}"
                        toks, forced, fin = max_t + 10, 8, "budget_wrapup"
                else:
                    if gc == 1:
                        txt = "direct calc</think>\\boxed{18}<|im_end|>"
                    elif gc == 2:
                        txt = "alt calc</think>\\boxed{17}<|im_end|>"
                    else:
                        txt = "judge check</think>\\boxed{17}<|im_end|>"
                    toks, forced, fin = 32, 0, "stop"
                state["pos"] += toks
                self._send({
                    "ok": True, "text": txt, "tokens": toks,
                    "free_tokens": toks - forced, "forced_tokens": forced,
                    "gpu_calls": toks - forced, "decode_ms": 5.0,
                    "finish_reason": fin, "wrapup_triggered": forced > 0,
                    "pos": state["pos"], "registers": state["regs"],
                })
            else:
                self._send({"ok": False, "error": "unknown route"}, 404)

    srv = HTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = MinskyHTTPClient(f"http://127.0.0.1:{port}")
        records = []
        mock_probs = [
            {"id": "MOCK-01", "raw_prompt": "MOCK-P1 find x", "answer": 42},
            {"id": "MOCK-02", "raw_prompt": "MOCK-P2 find y", "answer": 17},
        ]
        for mp in mock_probs:
            r_a1 = run_arm_a1(client, mp["raw_prompt"], 256, "low", "vram", "q8_0")
            r_a2 = run_arm_a2(client, mp["raw_prompt"], 256, "low", "vram", "q8_0")
            r_b = run_arm_b(client, mp["raw_prompt"], 256, "low", "vram", "q8_0")
            r_a1["correct"] = (r_a1["final_pred"] == mp["answer"])
            r_a2["correct"] = (r_a2["final_pred"] == mp["answer"])
            r_b["correct"] = (r_b["final_pred"] == mp["answer"])
            r_b["branch1_correct"] = (r_b["branch1_pred"] == mp["answer"])
            records.append({"id": mp["id"], "gold": mp["answer"], "A1": r_a1, "A2": r_a2, "B": r_b})

        # Verify P1: A1 truncated, A2 truncated (grew KV across 3 attempts), B solved via DECJZ + early exited!
        assert records[0]["A1"]["correct"] is False and records[0]["A1"]["truncated_in_think"] is True
        assert records[0]["A2"]["correct"] is False and records[0]["A2"]["num_attempts"] == 3
        assert records[0]["B"]["correct"] is True and records[0]["B"]["early_exited"] is True
        assert records[0]["B"]["num_branches"] == 2
        assert records[0]["B"]["peak_kv_tokens"] < records[0]["A2"]["peak_kv_tokens"]
        # Verify P2: B1=18, B2=17 -> no early exit -> B3=17 -> majority_23_cmp -> correct!
        assert records[1]["B"]["correct"] is True and records[1]["B"]["early_exited"] is False
        assert records[1]["B"]["vote_rule"] == "majority_23_cmp"
        assert records[1]["B"]["num_branches"] == 3

        summ = summarize_results(records)
        assert summ["accuracy"]["B_minsky_stack_decjz"]["correct"] == 2
        assert summ["accuracy"]["A1_single_shot"]["correct"] == 0
        assert summ["early_exit"]["B_early_exits"] == 1
        assert summ["determinism_canary"]["a2_attempt1_matches_a1_text"] == 2
        assert summ["decjz_stratified"]["on_A1_truncated"]["decjz_rescues_B1"] == 1
        assert "B_vs_B1_multibranch_mcnemar" in summ["stats"]
        return 2
    finally:
        srv.shutdown()
        srv.server_close()


def run_self_tests() -> None:
    n_ext = _run_extractor_unit_tests()
    n_stat = _run_stats_unit_tests()
    n_e2e = _run_mock_e2e_test()
    # Also verify aime2025_problems.json integrity on disk if present
    ds_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "receipts", "minsky-register", "aime2025_problems.json",
    )
    ds_msg = "skipped (not found)"
    if os.path.exists(ds_path):
        ds = json.load(open(ds_path, "r", encoding="utf-8"))
        assert ds["count"] == 30 and len(ds["problems"]) == 30
        assert len({p["raw_prompt"] for p in ds["problems"]}) == 30
        assert all(isinstance(p["answer"], int) and 0 <= p["answer"] <= 999 for p in ds["problems"])
        canon = json.dumps(ds["problems"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        assert hashlib.sha256(canon).hexdigest() == ds["dataset_sha256"]
        ds_msg = f"30/30 verified (sha256={ds['dataset_sha256'][:16]}...)"
    proto_hash = compute_protocol_sha256(2048, "low", "q8_0", "vram")
    print(
        f"[PASS] eval_aime2025 self-test: extractor={n_ext} cases, stats={n_stat} checks, "
        f"mock_e2e={n_e2e} problems, dataset={ds_msg}, protocol_sha256={proto_hash[:16]}..."
    )


# ============================================================================
# CLI MAIN
# ============================================================================

def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Official AIME 2025 3-Arm Controlled Eval Harness")
    ap.add_argument("--self-test", action="store_true", help="Run CPU unit + mock E2E tests and exit")
    ap.add_argument("--url", default="http://127.0.0.1:18941", help="Base URL of live llb-serve")
    ap.add_argument(
        "--dataset",
        default=os.path.join(repo_root, "receipts", "minsky-register", "aime2025_problems.json"),
    )
    ap.add_argument(
        "--out-json",
        default=os.path.join(repo_root, "receipts", "minsky-register", "aime2025_receipt.json"),
    )
    ap.add_argument(
        "--out-log",
        default=os.path.join(repo_root, "receipts", "minsky-register", "aime2025_receipt.log"),
    )
    ap.add_argument("--budget", type=int, default=2048, help="Per-branch / Arm A1 token budget B")
    ap.add_argument("--effort", default="low", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--snap-fmt", default="q8_0", choices=["fp32", "fp16", "q8_0"])
    ap.add_argument("--tier", default="vram", choices=["vram", "host"])
    ap.add_argument("--limit", type=int, default=30, help="Number of AIME problems to run (default 30)")
    ap.add_argument("--start", type=int, default=0, help="Starting problem index (0-based)")
    ap.add_argument("--model-label", default="unknown", help="Exact GGUF model path/quant label for receipt")
    ap.add_argument("--residency-note", default="", help="Exact VRAM/layer residency note for receipt")
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        return

    with open(args.dataset, "r", encoding="utf-8") as f:
        ds = json.load(f)
    problems = ds["problems"][args.start : args.start + args.limit]
    assert len(problems) > 0, "No problems selected"

    proto_sha = compute_protocol_sha256(args.budget, args.effort, args.snap_fmt, args.tier)
    client = MinskyHTTPClient(args.url)
    srv_status = client.status()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"=== AIME 2025 Controlled 3-Arm Eval ({PROTOCOL_VERSION}) ===")
    log(f"url={args.url} model={args.model_label} residency={args.residency_note}")
    log(f"budget_B={args.budget} total_3B={3*args.budget} effort={args.effort} snap_fmt={args.snap_fmt} tier={args.tier}")
    log(f"dataset_sha256={ds['dataset_sha256']} protocol_sha256={proto_sha}")
    log(f"problems={len(problems)} (indices {args.start}..{args.start + len(problems) - 1})")

    records: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for idx, prob in enumerate(problems):
        pid = prob["id"]
        gold = int(prob["answer"])
        raw_p = prob["raw_prompt"]

        r_a1 = run_arm_a1(client, raw_p, args.budget, args.effort, args.tier, args.snap_fmt)
        r_a2 = run_arm_a2(client, raw_p, args.budget, args.effort, args.tier, args.snap_fmt)
        r_b = run_arm_b(client, raw_p, args.budget, args.effort, args.tier, args.snap_fmt)

        r_a1["correct"] = (r_a1["final_pred"] == gold)
        r_a2["correct"] = (r_a2["final_pred"] == gold)
        r_b["correct"] = (r_b["final_pred"] == gold)
        r_b["branch1_correct"] = (r_b["branch1_pred"] == gold)

        records.append({
            "id": pid,
            "index": prob["index"],
            "gold": gold,
            "prompt_sha256": prob["prompt_sha256"],
            "A1": r_a1,
            "A2": r_a2,
            "B": r_b,
        })

        log(
            f"[{idx+1:02d}/{len(problems):02d}] {pid} gold={gold:03d} | "
            f"A1={str(r_a1['final_pred']):>4s}({'OK' if r_a1['correct'] else 'NO'},trunc={int(r_a1['truncated_in_think'])},kv={r_a1['peak_kv_tokens']},ms={r_a1['total_wall_ms']:.0f}) | "
            f"A2={str(r_a2['final_pred']):>4s}({'OK' if r_a2['correct'] else 'NO'},att={r_a2['num_attempts']},kv={r_a2['peak_kv_tokens']},ms={r_a2['total_wall_ms']:.0f}) | "
            f"B={str(r_b['final_pred']):>4s}({'OK' if r_b['correct'] else 'NO'},b1={str(r_b['branch1_pred']):>4s},br={r_b['num_branches']},wrap={r_b['wrapup_trigger_count']},kv={r_b['peak_kv_tokens']},ms={r_b['total_wall_ms']:.0f})"
        )

        # Checkpoint partial JSON after every problem so progress is crash-safe!
        partial = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": proto_sha,
            "dataset_sha256": ds["dataset_sha256"],
            "source_sha256": ds["source_sha256"],
            "completed": len(records),
            "target_total": len(problems),
            "config": {
                "url": args.url,
                "model_label": args.model_label,
                "residency_note": args.residency_note,
                "budget_B": args.budget,
                "total_budget_3B": 3 * args.budget,
                "wrapup_reserve": WRAPUP_RESERVE_TOKENS,
                "wrapup_max_gen": WRAPUP_MAX_GEN_TOKENS,
                "reasoning_effort": args.effort,
                "snap_fmt": args.snap_fmt,
                "tier": args.tier,
                "temperature": 0.0,
                "server_status_init": srv_status,
            },
            "summary": summarize_results(records),
            "problems": records,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2, ensure_ascii=False)
            f.write("\n")

    total_s = time.perf_counter() - t_all
    summ = summarize_results(records)
    log("\n=== FINAL SUMMARY ===")
    log(f"Total elapsed: {total_s:.1f}s")
    log(
        f"Accuracy: A1={summ['accuracy']['A1_single_shot']['correct']}/{len(records)} "
        f"({100*summ['accuracy']['A1_single_shot']['rate']:.1f}%) | "
        f"B_branch1(DECJZ)={summ['accuracy']['B_branch1_decjz_ablation']['correct']}/{len(records)} "
        f"({100*summ['accuracy']['B_branch1_decjz_ablation']['rate']:.1f}%) | "
        f"A2={summ['accuracy']['A2_flat_multi_attempt']['correct']}/{len(records)} "
        f"({100*summ['accuracy']['A2_flat_multi_attempt']['rate']:.1f}%) | "
        f"B={summ['accuracy']['B_minsky_stack_decjz']['correct']}/{len(records)} "
        f"({100*summ['accuracy']['B_minsky_stack_decjz']['rate']:.1f}%)"
    )
    log(
        f"Truncation death: A1={summ['truncation_death']['A1_truncated_problems']}/{len(records)} | "
        f"A2_attempts={summ['truncation_death']['A2_truncated_attempts']}/{summ['truncation_death']['A2_total_attempts']} | "
        f"B_branches={summ['truncation_death']['B_truncated_branches']}/{summ['truncation_death']['B_total_branches']} "
        f"(DECJZ wrapups={summ['truncation_death']['B_decjz_wrapups_triggered']})"
    )
    log(
        f"Peak KV median: A1={summ['peak_kv_tokens']['A1_median']:.0f} | "
        f"A2={summ['peak_kv_tokens']['A2_median']:.0f} (max {summ['peak_kv_tokens']['A2_max']}) | "
        f"B={summ['peak_kv_tokens']['B_median']:.0f} (max {summ['peak_kv_tokens']['B_max']}) "
        f"-> A2/B median={summ['peak_kv_tokens']['A2_over_B_median_ratio']:.2f}x"
    )
    log(
        f"McNemar exact p: B vs A1 p={summ['stats']['B_vs_A1_mcnemar']['p_exact_two_sided']:.4g} "
        f"(+{summ['stats']['B_vs_A1_mcnemar']['n01_treat_only']}/-{summ['stats']['B_vs_A1_mcnemar']['n10_base_only']}) | "
        f"B vs A2 p={summ['stats']['B_vs_A2_mcnemar']['p_exact_two_sided']:.4g} "
        f"(+{summ['stats']['B_vs_A2_mcnemar']['n01_treat_only']}/-{summ['stats']['B_vs_A2_mcnemar']['n10_base_only']}) | "
        f"B1(DECJZ) vs A1 p={summ['stats']['B1_decjz_vs_A1_mcnemar']['p_exact_two_sided']:.4g} "
        f"(+{summ['stats']['B1_decjz_vs_A1_mcnemar']['n01_treat_only']}/-{summ['stats']['B1_decjz_vs_A1_mcnemar']['n10_base_only']}) | "
        f"B vs B1(Branching) p={summ['stats']['B_vs_B1_multibranch_mcnemar']['p_exact_two_sided']:.4g} "
        f"(+{summ['stats']['B_vs_B1_multibranch_mcnemar']['n01_treat_only']}/-{summ['stats']['B_vs_B1_multibranch_mcnemar']['n10_base_only']})"
    )
    ds_tr = summ["decjz_stratified"]["on_A1_truncated"]
    ds_co = summ["decjz_stratified"]["on_A1_completed"]
    log(
        f"DECJZ stratified: on_A1_truncated(n={ds_tr['n']}) A1={ds_tr['A1_correct']} -> B1={ds_tr['B1_decjz_correct']} -> B={ds_tr['B_full_correct']} | "
        f"on_A1_completed(n={ds_co['n']}) A1={ds_co['A1_correct']} -> B1={ds_co['B1_decjz_correct']} (early_cutoff_harms={ds_co['decjz_early_cutoff_harms_B1']}) -> B={ds_co['B_full_correct']}"
    )
    dc = summ["determinism_canary"]
    log(f"Determinism canary (A2 att1 == A1): text={dc['a2_attempt1_matches_a1_text']}/{dc['total']}, pred={dc['a2_attempt1_matches_a1_pred']}/{dc['total']}")
    log(f"Early exit: A2={summ['early_exit']['A2_early_exits']}/{len(records)} | B={summ['early_exit']['B_early_exits']}/{len(records)}")
    log(
        f"Wall time: A1={summ['wall_ms']['A1_total_s']}s | A2={summ['wall_ms']['A2_total_s']}s | "
        f"B={summ['wall_ms']['B_total_s']}s (push={summ['wall_ms']['B_total_push_ms']}ms, pop={summ['wall_ms']['B_total_pop_ms']}ms)"
    )

    with open(args.out_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
