#!/usr/bin/env python3
"""
tests/eval_code_recall.py — 12-Problem Multi-File Codebase Debugging & Spill-Recall
Accuracy Evaluation for the Minsky Register Runtime (`/v1/minsky/*` over live `llb-serve`).

DESIGN (Frozen Pre-Run Protocol, Amendment 2 §7.3):
- Reads 8 real Eureka Engine source headers directly from `/home/omen/worktrees/eureka-minsky-register`:
    F1: tools/sys1dual/serve_structured.h   (full file)
    F2: host/llb_grammar.h                  (full file)
    F3: host/llb_kv_impl.h                  (full file)
    F4: host/llb_banks_impl.h               (full file)
    F5: host/llb_minsky_reg.h               (anchored core VM & register slice)
    F6: host/llb_minsky_jump.h              (anchored core Jump VM & opcode slice)
    F7: host/llb_qwen4.h                    (anchored CUDA init/dalloc/fnv64 slice)
    F8: host/llb_qwen4.cuh                  (anchored GGML type codes & descriptors slice)
- 12 objectively gradable engineering questions (exact constants, C struct field types,
  exact symbol names, enum error codes, env vars, and cross-file interactions):
    * Q01..Q04 (4 Live-Scan questions): answered during sequential 8-file ingestion.
    * Q05..Q08 (4 Single-File Spill-Recall questions): answered AFTER all 8 files are popped
      in Arm B, requiring live HTTP `POST /v1/minsky/spill/load` (`reg=i, reinject=true`).
    * Q09..Q12 (4 Cross-File Interaction Spill-Recall questions): each spans TWO earlier files,
      requiring live multi-handle `POST /v1/minsky/spill/load` for BOTH referenced files!
- Strict anti-leakage hygiene:
    * Arm B commits ONLY a bare manifest line per file (`[INDEXED] F{i}: {path} -> R[{i}]`)
      containing ZERO facts, constants, or symbol names.
    * Spill routing looks up filenames explicitly mentioned in each question against the
      agent's manifest (`path -> R[i]`) — zero hardcoded answer shortcuts!
    * Separate post-run Spill-Causality Proof verifies that a spilled Eureka symbol (`llb_gm_allows`)
      is genuinely absent before `spill/load` and recovered verbatim after `spill/load`.

FAIR 2-ARM COMPARISON (identical model, quant, greedy temp=0, reasoning_effort="off"):
- Arm A (Flat Full-Context Append):
    Appends all 8 files sequentially into ONE growing KV cache without popping; asks all 12
    questions in the growing flat context using standard `mode="free"` JSON decoding.
- Arm B (Minsky Folded + `LOAD(spill_handle)` + D2 Structured Answer):
    Scans each file inside a `PUSH`/`POP` compressed stack frame (`q8_0`/`fp16`/`fp32`),
    spilling each file's raw tokens to Minsky register `R[1..8]`, committing only the 1-line
    manifest. For Q05..Q12, opens a temporary recovery frame, reloads ONLY the 1–2 relevant
    file handle(s) via HTTP `/v1/minsky/spill/load` (`reinject=true`), answers via D2
    counter-guarded jump-forward structured decode (`mode="structured"`), and `POP`s cleanly!

Usage:
    python3 tests/eval_code_recall.py --self-test
    python3 tests/eval_code_recall.py --url http://127.0.0.1:18941 --snap-fmt q8_0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Tuple

# Reuse HTTP client, stats, and GPU VRAM helper from sibling eval_aime2025.py
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from eval_aime2025 import (  # noqa: E402
    MinskyHTTPClient,
    mcnemar_exact,
    query_gpu_vram_mib,
)


PROTOCOL_VERSION = "code-recall-minsky-eval.v1"

CODE_SYSTEM_PROMPT = (
    "You are a precise C/CUDA systems engineer auditing the Eureka Engine codebase. "
    "Answer every question strictly from the provided source code excerpts. "
    'Respond ONLY with a single compact JSON object of the form {"answer":"<exact value>"} '
    "with no extra prose or explanation."
)


# ============================================================================
# ANCHORED SOURCE FILE CORPUS (8 Real Eureka Files, Immune to Line Shifts!)
# ============================================================================

FILE_SPECS: List[Dict[str, Any]] = [
    {
        "fid": "F1",
        "reg": 1,
        "relpath": "tools/sys1dual/serve_structured.h",
        "mode": "full",
    },
    {
        "fid": "F2",
        "reg": 2,
        "relpath": "host/llb_grammar.h",
        "mode": "full",
    },
    {
        "fid": "F3",
        "reg": 3,
        "relpath": "host/llb_kv_impl.h",
        "mode": "full",
    },
    {
        "fid": "F4",
        "reg": 4,
        "relpath": "host/llb_banks_impl.h",
        "mode": "full",
    },
    {
        "fid": "F5",
        "reg": 5,
        "relpath": "host/llb_minsky_reg.h",
        "mode": "anchored",
        "start_anchor": "// host/llb_minsky_reg.h",
        "end_anchor": "// Minsky DECJZ:",
    },
    {
        "fid": "F6",
        "reg": 6,
        "relpath": "host/llb_minsky_jump.h",
        "mode": "anchored",
        "start_anchor": "// host/llb_minsky_jump.h",
        "end_anchor": "} LlbMjExec;",
        "include_end_anchor": True,
    },
    {
        "fid": "F7",
        "reg": 7,
        "relpath": "host/llb_qwen4.h",
        "mode": "anchored",
        "start_anchor": "static inline double q4_now_ms(void)",
        "end_anchor": "uint64_t h = q4_fnv64(",
        "include_end_anchor": True,
    },
    {
        "fid": "F8",
        "reg": 8,
        "relpath": "host/llb_qwen4.cuh",
        "mode": "anchored",
        "start_anchor": "// host/llb_qwen4.cuh",
        "end_anchor": "static __device__ const i8 kIQ4NL[16]",
        "include_end_anchor": True,
    },
]


def load_source_corpus(repo_root: str) -> List[Dict[str, Any]]:
    """Load the 8 real Eureka Engine files using full or anchor-delimited slices."""
    corpus: List[Dict[str, Any]] = []
    for spec in FILE_SPECS:
        abs_path = os.path.join(repo_root, spec["relpath"])
        with open(abs_path, "r", encoding="utf-8") as f:
            raw = f.read()
        if spec["mode"] == "full":
            content = raw
        else:
            s_anc = spec["start_anchor"]
            e_anc = spec["end_anchor"]
            si = raw.find(s_anc)
            assert si >= 0, f"Start anchor {s_anc!r} not found in {spec['relpath']}"
            ei = raw.find(e_anc, si)
            assert ei >= 0, f"End anchor {e_anc!r} not found in {spec['relpath']}"
            if spec.get("include_end_anchor"):
                nl = raw.find("\n", ei)
                ei = (nl + 1) if nl >= 0 else len(raw)
            content = raw[si:ei]
        corpus.append(
            {
                "fid": spec["fid"],
                "reg": spec["reg"],
                "relpath": spec["relpath"],
                "content": content,
                "chars": len(content),
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
    return corpus


# ============================================================================
# 12 OBJECTIVELY GRADABLE ENGINEERING QUESTIONS
# ============================================================================

QUESTIONS: List[Dict[str, Any]] = [
    # --- Category A: Live-Scan Questions (Q01..Q04, asked while file frame is open) ---
    {
        "qid": "Q01",
        "phase": "live_scan",
        "scan_trigger_file": "tools/sys1dual/serve_structured.h",
        "requires_spill": False,
        "files": ["tools/sys1dual/serve_structured.h"],
        "question": (
            "In tools/sys1dual/serve_structured.h, what is the exact integer value of macro ST_EOG_B?"
        ),
        "gold": "248046",
        "accepted": ["248046"],
        "witnesses": [("tools/sys1dual/serve_structured.h", "#define ST_EOG_B 248046")],
        "kind": "constant",
    },
    {
        "qid": "Q02",
        "phase": "live_scan",
        "scan_trigger_file": "host/llb_kv_impl.h",
        "requires_spill": False,
        "files": ["host/llb_kv_impl.h"],
        "question": (
            "In host/llb_kv_impl.h, what exact default integer value is assigned to orig_ctx in "
            "llb_kv_init when LLB_YARN_ORIG_CTX is unset?"
        ),
        "gold": "262144",
        "accepted": ["262144", "262144u"],
        "witnesses": [("host/llb_kv_impl.h", "262144u")],
        "kind": "constant",
    },
    {
        "qid": "Q03",
        "phase": "live_scan",
        "scan_trigger_file": "host/llb_minsky_reg.h",
        "requires_spill": False,
        "files": ["host/llb_minsky_reg.h"],
        "question": (
            "In host/llb_minsky_reg.h, what is the exact C element type of the saved_regs array "
            "inside struct LlbMinskyFrameMeta?"
        ),
        "gold": "int64_t",
        "accepted": ["int64_t"],
        "witnesses": [("host/llb_minsky_reg.h", "int64_t  saved_regs[LLB_MINSKY_NUM_REGS]")],
        "kind": "struct_field_type",
    },
    {
        "qid": "Q04",
        "phase": "live_scan",
        "scan_trigger_file": "host/llb_qwen4.cuh",
        "requires_spill": False,
        "files": ["host/llb_qwen4.cuh"],
        "question": (
            "In host/llb_qwen4.cuh, what is the exact numeric type code defined for Q4_TY_Q6_K_BP3?"
        ),
        "gold": "111",
        "accepted": ["111"],
        "witnesses": [("host/llb_qwen4.cuh", "#define Q4_TY_Q6_K_BP3     111")],
        "kind": "constant",
    },
    # --- Category B: Single-File Spill-Recall Questions (Q05..Q08, live /v1/minsky/spill/load) ---
    {
        "qid": "Q05",
        "phase": "spill_single",
        "requires_spill": True,
        "files": ["host/llb_grammar.h"],
        "question": (
            "In host/llb_grammar.h, what is the exact C function name that checks whether a single "
            "token is allowed right now without building a full bitmask (the greedy fast path)?"
        ),
        "gold": "llb_gm_allows",
        "accepted": ["llb_gm_allows", "llb_gm_allows()"],
        "witnesses": [("host/llb_grammar.h", "int llb_gm_allows(LlbGMatch* m, int tok);")],
        "kind": "symbol_name",
    },
    {
        "qid": "Q06",
        "phase": "spill_single",
        "requires_spill": True,
        "files": ["host/llb_banks_impl.h"],
        "question": (
            "In host/llb_banks_impl.h, what is the exact default numeric value of pfx_C "
            "(the prefix cache chunk size) when LLB_PREFIX_CHUNK is unset?"
        ),
        "gold": "128",
        "accepted": ["128"],
        "witnesses": [("host/llb_banks_impl.h", "static u32 pfx_C = 128")],
        "kind": "constant",
    },
    {
        "qid": "Q07",
        "phase": "spill_single",
        "requires_spill": True,
        "files": ["host/llb_minsky_jump.h"],
        "question": (
            "In host/llb_minsky_jump.h, what is the exact numeric status code value assigned to "
            "LLB_MJ_ERR_LOOP_LIMIT in enum LlbMjStatus?"
        ),
        "gold": "-4",
        "accepted": ["-4"],
        "witnesses": [("host/llb_minsky_jump.h", "LLB_MJ_ERR_LOOP_LIMIT = -4")],
        "kind": "enum_constant",
    },
    {
        "qid": "Q08",
        "phase": "spill_single",
        "requires_spill": True,
        "files": ["host/llb_qwen4.h"],
        "question": (
            "In host/llb_qwen4.h, what is the exact environment variable name read by q4_cuda_init "
            "to override the embedded CUDA source path?"
        ),
        "gold": "LLB_Q4_CUH_PATH",
        "accepted": ["LLB_Q4_CUH_PATH"],
        "witnesses": [("host/llb_qwen4.h", 'getenv("LLB_Q4_CUH_PATH")')],
        "kind": "env_symbol",
    },
    # --- Category C: Cross-File Interaction & Multi-Handle Spill Recall (Q09..Q12) ---
    {
        "qid": "Q09",
        "phase": "spill_cross_file",
        "requires_spill": True,
        "files": ["tools/sys1dual/serve_structured.h", "host/llb_grammar.h"],
        "question": (
            "Cross-checking tools/sys1dual/serve_structured.h and host/llb_grammar.h, what exact C "
            "function in host/llb_grammar.h configures the end-of-generation token IDs matching "
            "ST_EOG_A (248044) and ST_EOG_B (248046)?"
        ),
        "gold": "llb_gv_set_eog",
        "accepted": ["llb_gv_set_eog", "llb_gv_set_eog()"],
        "witnesses": [
            ("tools/sys1dual/serve_structured.h", "#define ST_EOG_A 248044"),
            ("host/llb_grammar.h", "void llb_gv_set_eog(LlbGVocab* v, const int* ids, int n);"),
        ],
        "kind": "cross_file_symbol",
    },
    {
        "qid": "Q10",
        "phase": "spill_cross_file",
        "requires_spill": True,
        "files": ["host/llb_kv_impl.h", "host/llb_banks_impl.h"],
        "question": (
            "Cross-checking host/llb_kv_impl.h and host/llb_banks_impl.h, what is the sum of the "
            "maximum FlashDecoding chunk count NC in llb_fd_run (host/llb_kv_impl.h) and the "
            "maximum allowed bank count in llb_banks (host/llb_banks_impl.h)? Reply with the integer only."
        ),
        "gold": "272",
        "accepted": ["272"],
        "witnesses": [
            ("host/llb_kv_impl.h", "if (NC > 256) NC = 256;"),
            ("host/llb_banks_impl.h", "atoi(e) <= 16"),
        ],
        "kind": "cross_file_arithmetic",
    },
    {
        "qid": "Q11",
        "phase": "spill_cross_file",
        "requires_spill": True,
        "files": ["host/llb_minsky_reg.h", "host/llb_minsky_jump.h"],
        "question": (
            "Cross-checking host/llb_minsky_reg.h and host/llb_minsky_jump.h, give the exact error "
            "enum constant returned on an invalid register in llb_minsky_set (host/llb_minsky_reg.h) "
            "and the register error enum constant in LlbMjStatus (host/llb_minsky_jump.h), "
            "formatted as: NAME1 / NAME2"
        ),
        "gold": "LLB_MR_ERR_BAD_REG / LLB_MJ_ERR_REG",
        "accepted": [
            "LLB_MR_ERR_BAD_REG / LLB_MJ_ERR_REG",
            "LLB_MR_ERR_BAD_REG/LLB_MJ_ERR_REG",
            "LLB_MR_ERR_BAD_REG, LLB_MJ_ERR_REG",
        ],
        "witnesses": [
            ("host/llb_minsky_reg.h", "return LLB_MR_ERR_BAD_REG;"),
            ("host/llb_minsky_jump.h", "LLB_MJ_ERR_REG        = -5"),
        ],
        "kind": "cross_file_pair",
    },
    {
        "qid": "Q12",
        "phase": "spill_cross_file",
        "requires_spill": True,
        "files": ["host/llb_qwen4.h", "host/llb_qwen4.cuh"],
        "question": (
            "Cross-checking host/llb_qwen4.h and host/llb_qwen4.cuh, what is the minimum byte size "
            "enforced by q4_dalloc when n == 0 (host/llb_qwen4.h) multiplied by the size in bytes "
            "of struct Q4GdnRbDesc (host/llb_qwen4.cuh)? Reply with the integer only."
        ),
        "gold": "640",
        "accepted": ["640"],
        "witnesses": [
            ("host/llb_qwen4.h", "if (n == 0) n = 16;"),
            ("host/llb_qwen4.cuh", "struct Q4GdnRbDesc"),
            ("host/llb_qwen4.cuh", "// 40 bytes"),
        ],
        "kind": "cross_file_arithmetic",
    },
]


def verify_corpus_witnesses(corpus: List[Dict[str, Any]]) -> None:
    """Guarantee zero ground-truth drift against live source files on disk."""
    by_path = {f["relpath"]: f["content"] for f in corpus}
    assert len(corpus) == 8, f"Expected 8 files, got {len(corpus)}"
    assert len(QUESTIONS) == 12, f"Expected 12 questions, got {len(QUESTIONS)}"
    spill_count = sum(1 for q in QUESTIONS if q["requires_spill"])
    assert spill_count >= 4, f"Need >=4 spill questions, got {spill_count}"
    for q in QUESTIONS:
        for relpath, needle in q["witnesses"]:
            assert relpath in by_path, f"{q['qid']}: missing file {relpath}"
            assert needle in by_path[relpath], (
                f"{q['qid']}: witness {needle!r} not found in extracted slice of {relpath}!"
            )


def compute_code_protocol_sha256(corpus: List[Dict[str, Any]], snap_fmt: str, tier: str) -> str:
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "system_prompt": CODE_SYSTEM_PROMPT,
        "files": [{"fid": f["fid"], "relpath": f["relpath"], "sha256": f["sha256"]} for f in corpus],
        "questions": [
            {"qid": q["qid"], "phase": q["phase"], "files": q["files"], "question": q["question"], "gold": q["gold"]}
            for q in QUESTIONS
        ],
        "snap_fmt": snap_fmt,
        "tier": tier,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# ============================================================================
# FAIR DETERMINISTIC GRADER (JSON-First + Normalized Exact Fallback)
# ============================================================================

def _norm_val(s: str) -> str:
    s = s.strip()
    s = s.strip("`").strip('"').strip("'").strip()
    s = re.sub(r"\s*/\s*", " / ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def extract_code_answer(raw_text: str) -> Dict[str, Any]:
    """
    Fair deterministic extractor for `{"answer":"..."}` responses.
    Handles optional markdown code fences or `</think>` prefix cleanly without
    unfairly penalizing Arm A (free decode) for benign whitespace or backticks.
    """
    cleaned = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    # Strip markdown ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    cand_json_str = fence.group(1).strip() if fence else cleaned

    # Try strict JSON parse on first {...} object
    valid_json = False
    extracted: Optional[str] = None
    brace_m = re.search(r"\{[^{}]*\}", cand_json_str, re.DOTALL)
    if brace_m:
        try:
            obj = json.loads(brace_m.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                valid_json = True
                extracted = str(obj["answer"]).strip()
        except Exception:
            pass

    if extracted is None:
        # Regex fallback for partial JSON {"answer":"...
        m = re.search(r'"answer"\s*:\s*"([^"]+)"', cand_json_str)
        if m:
            extracted = m.group(1).strip()
        else:
            # Bare single-line text fallback (e.g. if Arm A emitted bare value)
            first_line = cand_json_str.splitlines()[0].strip() if cand_json_str else ""
            extracted = first_line or None

    return {
        "extracted": extracted,
        "valid_json": valid_json,
    }


def grade_code_answer(extracted: Optional[str], q: Dict[str, Any]) -> bool:
    if not extracted:
        return False
    norm_pred = _norm_val(extracted)
    accepted_norm = {_norm_val(a) for a in q["accepted"]}
    if norm_pred in accepted_norm:
        return True
    # For numeric answers (e.g., "272", "-4", "640"), accept exact normalized integer string
    if re.fullmatch(r"-?[0-9]+", q["gold"]):
        m = re.fullmatch(r"(-?[0-9]+)u?", norm_pred)
        if m and m.group(1) == q["gold"]:
            return True
    # For pair question Q11, accept if both exact enum identifiers appear cleanly
    if q["kind"] == "cross_file_pair":
        parts = [p.strip() for p in q["gold"].split("/")]
        if all(re.search(rf"\b{re.escape(p)}\b", norm_pred) for p in parts):
            return True
    return False


def route_files_from_question(question_text: str, manifest: Dict[str, int]) -> List[Tuple[str, int]]:
    """
    Realistic agent spill-handle router: matches file paths explicitly referenced in the
    question text against the agent's committed manifest (`relpath -> R[reg]`).
    Zero hardcoded question-to-answer shortcuts!
    """
    matched: List[Tuple[int, str, int]] = []
    for relpath, reg_idx in manifest.items():
        pos = question_text.find(relpath)
        if pos < 0:
            base = os.path.basename(relpath)
            pos = question_text.find(base)
        if pos >= 0:
            matched.append((pos, relpath, reg_idx))
    matched.sort(key=lambda x: x[0])
    return [(rp, rg) for _, rp, rg in matched]


# ============================================================================
# ARM A (FLAT FULL-CONTEXT APPEND) vs ARM B (MINSKY FOLDED + SPILL + D2)
# ============================================================================

def _system_segments() -> List[Tuple[str, int]]:
    return [
        ("<|im_start|>system\n", 1),
        ("Reasoning effort is set to off.", 0),
        ("<|im_end|>\n<|im_start|>system\n", 1),
        (CODE_SYSTEM_PROMPT, 0),
        ("<|im_end|>\n", 1),
    ]


def _file_user_segments(finfo: Dict[str, Any]) -> List[Tuple[str, int]]:
    header = f"=== SOURCE FILE {finfo['fid']}: {finfo['relpath']} ===\n"
    footer = f"\n=== END {finfo['fid']} ===\n"
    return [
        ("<|im_start|>user\n", 1),
        (header + finfo["content"] + footer, 0),
        ("<|im_end|>\n<|im_start|>assistant\n<think></think>", 1),
        (f"Indexed {finfo['fid']} ({finfo['relpath']}).", 0),
        ("<|im_end|>\n", 1),
    ]


def _question_prompt_segments(q: Dict[str, Any]) -> List[Tuple[str, int]]:
    return [
        ("<|im_start|>user\n", 1),
        (f"Question {q['qid']}: {q['question']}\nReturn strictly {{\"answer\":\"...\"}}.", 0),
        ("<|im_end|>\n<|im_start|>assistant\n<think></think>", 1),
    ]


def run_arm_a_flat(
    client: MinskyHTTPClient,
    corpus: List[Dict[str, Any]],
    tier: str,
    snap_fmt: str,
    max_answer_tokens: int = 64,
) -> Dict[str, Any]:
    """Arm A: Flat full-context append (all 8 files kept in growing KV cache, free JSON decode)."""
    t0 = time.perf_counter()
    client.reset(tier=tier, snap_fmt=snap_fmt, max_depth=4)
    pf0 = client.prefill_segments(_system_segments())
    peak_pos = pf0["pos"]
    total_prefill = pf0["added_tokens"]
    total_gen = 0
    total_gpu_calls = 0
    results: Dict[str, Dict[str, Any]] = {}

    live_by_file = {q["scan_trigger_file"]: q for q in QUESTIONS if q["phase"] == "live_scan"}

    for finfo in corpus:
        pf = client.prefill_segments(_file_user_segments(finfo))
        total_prefill += pf["added_tokens"]
        peak_pos = max(peak_pos, pf["pos"])

        if finfo["relpath"] in live_by_file:
            q = live_by_file[finfo["relpath"]]
            qt0 = time.perf_counter()
            pfq = client.prefill_segments(_question_prompt_segments(q))
            total_prefill += pfq["added_tokens"]
            peak_pos = max(peak_pos, pfq["pos"])
            g = client.generate(
                max_tokens=max_answer_tokens,
                mode="free",
                temperature=0.0,
                stop_strings=["<|im_end|>"],
            )
            txt = str(g.get("text", ""))
            toks = int(g.get("tokens", 0))
            total_gen += toks
            total_gpu_calls += int(g.get("gpu_calls", toks))
            pos_now = int(g.get("pos", peak_pos))
            peak_pos = max(peak_pos, pos_now)
            if "<|im_end|>" not in txt:
                pfc = client.prefill("<|im_end|>\n", parse_special=1)
                total_prefill += pfc["added_tokens"]
                peak_pos = max(peak_pos, pfc["pos"])
            ext = extract_code_answer(txt)
            ok = grade_code_answer(ext["extracted"], q)
            results[q["qid"]] = {
                "qid": q["qid"],
                "phase": q["phase"],
                "raw_text": txt,
                "extracted": ext["extracted"],
                "valid_json": ext["valid_json"],
                "gold": q["gold"],
                "correct": ok,
                "tokens": toks,
                "gpu_calls": int(g.get("gpu_calls", toks)),
                "pos_end": pos_now,
                "wall_ms": round((time.perf_counter() - qt0) * 1000.0, 2),
            }

    # Ask remaining 8 questions (Q05..Q12) in the full accumulated KV cache
    for q in QUESTIONS:
        if q["phase"] == "live_scan":
            continue
        qt0 = time.perf_counter()
        pfq = client.prefill_segments(_question_prompt_segments(q))
        total_prefill += pfq["added_tokens"]
        peak_pos = max(peak_pos, pfq["pos"])
        g = client.generate(
            max_tokens=max_answer_tokens,
            mode="free",
            temperature=0.0,
            stop_strings=["<|im_end|>"],
        )
        txt = str(g.get("text", ""))
        toks = int(g.get("tokens", 0))
        total_gen += toks
        total_gpu_calls += int(g.get("gpu_calls", toks))
        pos_now = int(g.get("pos", peak_pos))
        peak_pos = max(peak_pos, pos_now)
        if "<|im_end|>" not in txt:
            pfc = client.prefill("<|im_end|>\n", parse_special=1)
            total_prefill += pfc["added_tokens"]
            peak_pos = max(peak_pos, pfc["pos"])
        ext = extract_code_answer(txt)
        ok = grade_code_answer(ext["extracted"], q)
        results[q["qid"]] = {
            "qid": q["qid"],
            "phase": q["phase"],
            "raw_text": txt,
            "extracted": ext["extracted"],
            "valid_json": ext["valid_json"],
            "gold": q["gold"],
            "correct": ok,
            "tokens": toks,
            "gpu_calls": int(g.get("gpu_calls", toks)),
            "pos_end": pos_now,
            "wall_ms": round((time.perf_counter() - qt0) * 1000.0, 2),
        }

    wall_ms = (time.perf_counter() - t0) * 1000.0
    ordered = [results[q["qid"]] for q in QUESTIONS]
    return {
        "arm": "A_flat_full_context",
        "correct": sum(1 for r in ordered if r["correct"]),
        "total": len(ordered),
        "valid_json_count": sum(1 for r in ordered if r["valid_json"]),
        "peak_kv_tokens": peak_pos,
        "total_prefill_tokens": total_prefill,
        "total_gen_tokens": total_gen,
        "total_gpu_calls": total_gpu_calls,
        "total_wall_ms": round(wall_ms, 2),
        "vram_used_mib": query_gpu_vram_mib(),
        "questions": ordered,
    }


def run_arm_b_minsky(
    client: MinskyHTTPClient,
    corpus: List[Dict[str, Any]],
    tier: str,
    snap_fmt: str,
    max_answer_tokens: int = 64,
    use_d2_structured: bool = True,
) -> Dict[str, Any]:
    """
    Arm B: Minsky Folded Stack Frames + Spill-on-Pop `R[1..8]` + Live HTTP `/v1/minsky/spill/load`
    + D2 Counter-Guarded Jump-Forward Structured Answer (`{"answer":"..."}`).
    """
    t0 = time.perf_counter()
    rst = client.reset(tier=tier, snap_fmt=snap_fmt, max_depth=8)
    bytes_per_frame = int(rst.get("bytes_per_frame", 0))
    pf0 = client.prefill_segments(_system_segments())
    peak_pos = pf0["pos"]
    total_prefill = pf0["added_tokens"]
    total_gen = 0
    total_forced = 0
    total_gpu_calls = 0
    total_push_ms = 0.0
    total_pop_ms = 0.0
    spill_loads_executed = 0
    results: Dict[str, Dict[str, Any]] = {}
    manifest: Dict[str, int] = {}
    spill_handles: Dict[str, int] = {}

    live_by_file = {q["scan_trigger_file"]: q for q in QUESTIONS if q["phase"] == "live_scan"}

    def _emit_answer(q: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal total_gen, total_forced, total_gpu_calls, peak_pos
        if use_d2_structured:
            # D2 jump-forward single-field JSON template: {"answer":"<slot>"}
            g = client.generate(
                max_tokens=max_answer_tokens,
                mode="structured",
                temperature=0.0,
                structured_spec={
                    "template": "json_kv",
                    "keys": ["answer"],
                    "slot_budget": max_answer_tokens,
                },
            )
        else:
            g = client.generate(
                max_tokens=max_answer_tokens,
                mode="free",
                temperature=0.0,
                stop_strings=["<|im_end|>"],
            )
        toks = int(g.get("tokens", 0))
        forced = int(g.get("forced_tokens", 0))
        calls = int(g.get("gpu_calls", max(0, toks - forced)))
        total_gen += toks
        total_forced += forced
        total_gpu_calls += calls
        peak_pos = max(peak_pos, int(g.get("pos", peak_pos)))
        return g

    # Phase 1: Sequential scan of F1..F8 inside PUSH/POP frames -> spill raw source to R[1..8]!
    for finfo in corpus:
        p = client.push(callee_save_mask=0)
        total_push_ms += float(p.get("push_ms", 0.0))

        # Prefill raw file content inside the temporary scratchpad frame (zero special-token injection!)
        file_block = (
            f"=== SOURCE FILE {finfo['fid']}: {finfo['relpath']} ===\n"
            + finfo["content"]
            + f"\n=== END {finfo['fid']} ===\n"
        )
        pf_f = client.prefill_segments([("<|im_start|>user\n", 1), (file_block, 0), ("<|im_end|>\n", 1)])
        total_prefill += pf_f["added_tokens"]
        peak_pos = max(peak_pos, pf_f["pos"])

        # Answer live-scan question inside a nested depth-2 PUSH/POP frame so the
        # outer depth-1 spill handle R[finfo['reg']] stores 100% pure raw source code!
        if finfo["relpath"] in live_by_file:
            q = live_by_file[finfo["relpath"]]
            qt0 = time.perf_counter()
            p2 = client.push(callee_save_mask=0)
            total_push_ms += float(p2.get("push_ms", 0.0))
            pfq = client.prefill_segments(_question_prompt_segments(q))
            total_prefill += pfq["added_tokens"]
            peak_pos = max(peak_pos, pfq["pos"])
            g = _emit_answer(q)
            txt = str(g.get("text", ""))
            ext = extract_code_answer(txt)
            ok = grade_code_answer(ext["extracted"], q)
            pos_q = int(g.get("pos", peak_pos))
            pop2 = client.pop()
            total_pop_ms += float(pop2.get("pop_ms", 0.0))
            results[q["qid"]] = {
                "qid": q["qid"],
                "phase": q["phase"],
                "raw_text": txt,
                "extracted": ext["extracted"],
                "valid_json": ext["valid_json"],
                "gold": q["gold"],
                "correct": ok,
                "tokens": int(g.get("tokens", 0)),
                "forced_tokens": int(g.get("forced_tokens", 0)),
                "gpu_calls": int(g.get("gpu_calls", 0)),
                "spill_handles_loaded": [],
                "pos_end": pos_q,
                "wall_ms": round((time.perf_counter() - qt0) * 1000.0, 2),
            }

        # POP raw file frame, spilling its pure source tokens into Minsky register R[finfo['reg']]!
        # Commit ONLY a bare manifest turn in valid Qwen4 chat framing (ZERO facts/constants/symbols leaked!).
        pop_r = client.pop(spill_reg=finfo["reg"])
        total_pop_ms += float(pop_r.get("pop_ms", 0.0))
        assert int(pop_r.get("depth", 0)) == 0, f"Stack leak after file POP: depth={pop_r.get('depth')}"
        sp_h = int(pop_r.get("spill_handle", 0))
        pf_m = client.prefill_segments(
            [
                ("<|im_start|>user\n", 1),
                (f"[INDEXED] {finfo['fid']}: {finfo['relpath']} -> spill_reg=R[{finfo['reg']}]", 0),
                ("<|im_end|>\n<|im_start|>assistant\n<think></think>Noted.<|im_end|>\n", 1),
            ]
        )
        total_prefill += pf_m["added_tokens"]
        manifest[finfo["relpath"]] = finfo["reg"]
        spill_handles[finfo["relpath"]] = sp_h
        peak_pos = max(peak_pos, int(pf_m["pos"]))

    # Record compact active KV right after all 8 files are folded!
    post_fold_pos = int(client.status().get("pos", 0))

    # Phase 2 & 3: Spill-Recall Single-File (Q05..Q08) & Cross-File (Q09..Q12) via live /v1/minsky/spill/load!
    for q in QUESTIONS:
        if q["phase"] == "live_scan":
            continue
        qt0 = time.perf_counter()
        target_handles = route_files_from_question(q["question"], manifest)
        assert len(target_handles) >= 1, f"{q['qid']}: router failed to find referenced file(s)!"

        # Open recovery stack frame so active KV returns to tiny post_fold_pos after answering!
        p = client.push(callee_save_mask=0)
        total_push_ms += float(p.get("push_ms", 0.0))

        loaded_handles: List[int] = []
        for _rp, reg_idx in target_handles:
            # Explicit push_frame=False contract: reinject exact spilled token IDs into the
            # caller-managed recovery frame (no implicit frame push / zero stack leaks!).
            sl = client.spill_load(reg=reg_idx, reinject=True, push_frame=False)
            spill_loads_executed += 1
            loaded_handles.append(int(sl.get("handle", 0)))
            total_prefill += int(sl.get("n_tokens", 0))
            peak_pos = max(peak_pos, int(sl.get("pos", peak_pos)))

        pfq = client.prefill_segments(_question_prompt_segments(q))
        total_prefill += pfq["added_tokens"]
        peak_pos = max(peak_pos, pfq["pos"])

        g = _emit_answer(q)
        txt = str(g.get("text", ""))
        pos_q = int(g.get("pos", peak_pos))
        ext = extract_code_answer(txt)
        ok = grade_code_answer(ext["extracted"], q)

        pop_q = client.pop()
        total_pop_ms += float(pop_q.get("pop_ms", 0.0))
        assert int(pop_q.get("depth", 0)) == 0, f"Stack leak after {q['qid']} POP: depth={pop_q.get('depth')}"

        results[q["qid"]] = {
            "qid": q["qid"],
            "phase": q["phase"],
            "raw_text": txt,
            "extracted": ext["extracted"],
            "valid_json": ext["valid_json"],
            "gold": q["gold"],
            "correct": ok,
            "tokens": int(g.get("tokens", 0)),
            "forced_tokens": int(g.get("forced_tokens", 0)),
            "gpu_calls": int(g.get("gpu_calls", 0)),
            "spill_handles_loaded": loaded_handles,
            "routed_files": [rp for rp, _ in target_handles],
            "pos_end": pos_q,
            "wall_ms": round((time.perf_counter() - qt0) * 1000.0, 2),
        }

    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Separate post-run Spill-Causality Proof (excluded from Arm B benchmark wall_ms!):
    # Prove that WITHOUT calling /v1/minsky/spill/load, Q05 (`llb_gm_allows`) is absent from folded KV!
    q05 = next(q for q in QUESTIONS if q["qid"] == "Q05")
    client.push(callee_save_mask=0)
    client.prefill_segments(_question_prompt_segments(q05))
    g_evicted = client.generate(max_tokens=max_answer_tokens, mode="free", temperature=0.0, stop_strings=["<|im_end|>"])
    evicted_txt = str(g_evicted.get("text", ""))
    evicted_ext = extract_code_answer(evicted_txt)
    evicted_ok = grade_code_answer(evicted_ext["extracted"], q05)
    pop_ev = client.pop()
    assert int(pop_ev.get("depth", 0)) == 0, f"Stack leak after eviction probe: depth={pop_ev.get('depth')}"

    ordered = [results[q["qid"]] for q in QUESTIONS]
    return {
        "arm": "B_minsky_folded_spill_d2",
        "correct": sum(1 for r in ordered if r["correct"]),
        "total": len(ordered),
        "valid_json_count": sum(1 for r in ordered if r["valid_json"]),
        "post_fold_kv_tokens": post_fold_pos,
        "peak_kv_tokens": peak_pos,
        "bytes_per_frame": bytes_per_frame,
        "spill_loads_executed": spill_loads_executed,
        "spill_handles": spill_handles,
        "total_prefill_tokens": total_prefill,
        "total_gen_tokens": total_gen,
        "total_forced_tokens": total_forced,
        "total_gpu_calls": total_gpu_calls,
        "total_push_ms": round(total_push_ms, 2),
        "total_pop_ms": round(total_pop_ms, 2),
        "total_wall_ms": round(wall_ms, 2),
        "vram_used_mib": query_gpu_vram_mib(),
        "spill_causality_proof": {
            "qid": "Q05",
            "gold": q05["gold"],
            "pre_spill_load_raw": evicted_txt,
            "pre_spill_load_extracted": evicted_ext["extracted"],
            "pre_spill_load_correct": evicted_ok,
            "post_spill_load_extracted": results["Q05"]["extracted"],
            "post_spill_load_correct": results["Q05"]["correct"],
        },
        "questions": ordered,
    }


# ============================================================================
# CPU-ONLY SELF-TEST SUITE
# ============================================================================

def run_self_tests(repo_root: str) -> None:
    corpus = load_source_corpus(repo_root)
    verify_corpus_witnesses(corpus)
    total_chars = sum(f["chars"] for f in corpus)

    # Grader unit tests
    assert grade_code_answer("248046", QUESTIONS[0])
    assert grade_code_answer("262144u", QUESTIONS[1])
    assert grade_code_answer("262144", QUESTIONS[1])
    assert grade_code_answer("int64_t", QUESTIONS[2])
    assert grade_code_answer("LLB_MR_ERR_BAD_REG/LLB_MJ_ERR_REG", QUESTIONS[10])
    assert grade_code_answer("LLB_MR_ERR_BAD_REG / LLB_MJ_ERR_REG", QUESTIONS[10])
    assert not grade_code_answer("LLB_MR_ERR_ARG / LLB_MJ_ERR_REG", QUESTIONS[10])
    ext1 = extract_code_answer('```json\n{"answer": "llb_gm_allows"}\n```')
    assert ext1["valid_json"] and ext1["extracted"] == "llb_gm_allows"
    ext2 = extract_code_answer('{"answer":"272"}<|im_end|>')
    assert ext2["valid_json"] and ext2["extracted"] == "272"
    ext3 = extract_code_answer('```json\n{\n  "answer": "248046"\n}\n```<|im_end|>')
    assert ext3["valid_json"] and ext3["extracted"] == "248046"

    # Mock end-to-end Arm A + Arm B + spill_load + causality proof test
    state: Dict[str, Any] = {
        "pos": 0, "stack": [], "regs": [0] * 32,
        "spills": {}, "next_handle": 1, "active_text": "",
    }

    class MockCodeHandler(BaseHTTPRequestHandler):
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
                self._send({"ok": False}, 404)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            if self.path == "/v1/minsky/reset":
                state.update({"pos": 0, "stack": [], "regs": [0] * 32, "spills": {}, "next_handle": 1, "active_text": ""})
                self._send({"ok": True, "pos": 0, "depth": 0, "bytes_per_frame": 19207168, "registers": state["regs"]})
            elif self.path == "/v1/minsky/prefill":
                txt = body.get("text", "")
                added = max(1, len(txt) // 4)
                state["pos"] += added
                state["active_text"] += txt
                self._send({"ok": True, "added_tokens": added, "pos": state["pos"], "prefill_ms": 0.5})
            elif self.path == "/v1/minsky/frames/push":
                state["stack"].append((state["pos"], len(state["active_text"])))
                self._send({"ok": True, "depth": len(state["stack"]), "saved_pos": state["pos"], "pos": state["pos"], "push_ms": 0.4})
            elif self.path == "/v1/minsky/frames/pop":
                saved_pos, saved_len = state["stack"].pop()
                spilled_txt = state["active_text"][saved_len:]
                h = state["next_handle"]
                state["next_handle"] += 1
                state["spills"][h] = spilled_txt
                state["pos"] = saved_pos
                state["active_text"] = state["active_text"][:saved_len]
                if "spill_reg" in body:
                    state["regs"][int(body["spill_reg"])] = h
                commit = body.get("commit_text", "")
                if commit:
                    state["active_text"] += commit
                    state["pos"] += max(1, len(commit) // 4)
                self._send({"ok": True, "depth": len(state["stack"]), "pos": state["pos"], "pop_ms": 0.35, "spill_handle": h, "spill_tokens": max(1, len(spilled_txt) // 4)})
            elif self.path == "/v1/minsky/spill/load":
                h = int(body["handle"]) if "handle" in body else state["regs"][int(body["reg"])]
                txt = state["spills"][h]
                ntok = max(1, len(txt) // 4)
                if body.get("reinject"):
                    state["active_text"] += txt
                    state["pos"] += ntok
                self._send({"ok": True, "handle": h, "n_tokens": ntok, "text": txt, "pos": state["pos"]})
            elif self.path == "/v1/minsky/generate":
                # Realistic mock oracle: ONLY answers correctly if EVERY witness for the asked Q is in active_text!
                ctx = state["active_text"]
                q_asked = None
                for q in reversed(QUESTIONS):
                    if f"Question {q['qid']}:" in ctx:
                        q_asked = q
                        break
                ans = "UNKNOWN"
                if q_asked is not None:
                    if all(w in ctx for _, w in q_asked["witnesses"]):
                        ans = q_asked["gold"]
                out = json.dumps({"answer": ans})
                is_struct = body.get("mode") == "structured"
                if not is_struct:
                    assert "\n" not in (body.get("stop_strings") or []), "Arm A must not stop on newline!"
                    out = f"```json\n{{\n  \"answer\": {json.dumps(ans)}\n}}\n```<|im_end|>"
                toks = 12
                forced = 6 if is_struct else 0
                state["pos"] += toks
                state["active_text"] += out
                self._send({
                    "ok": True, "text": out, "tokens": toks,
                    "free_tokens": toks - forced, "forced_tokens": forced,
                    "gpu_calls": toks - forced, "decode_ms": 2.0,
                    "finish_reason": "stop", "pos": state["pos"],
                })
            else:
                self._send({"ok": False}, 404)

    srv = HTTPServer(("127.0.0.1", 0), MockCodeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = MinskyHTTPClient(f"http://127.0.0.1:{port}")
        ra = run_arm_a_flat(client, corpus, "vram", "q8_0")
        rb = run_arm_b_minsky(client, corpus, "vram", "q8_0")
        assert ra["correct"] == 12 and rb["correct"] == 12, (ra["correct"], rb["correct"])
        assert rb["spill_loads_executed"] == 12, f"Expected 4*1 + 4*2 = 12 spill loads, got {rb['spill_loads_executed']}"
        assert rb["peak_kv_tokens"] < ra["peak_kv_tokens"] * 0.55
        assert rb["spill_causality_proof"]["pre_spill_load_correct"] is False
        assert rb["spill_causality_proof"]["post_spill_load_correct"] is True
        proto = compute_code_protocol_sha256(corpus, "q8_0", "vram")
        print(
            f"[PASS] eval_code_recall self-test: 8 files ({total_chars} chars), 12/12 witnesses verified, "
            f"mock Arm A={ra['correct']}/12 (peak_kv={ra['peak_kv_tokens']}), "
            f"Arm B={rb['correct']}/12 (peak_kv={rb['peak_kv_tokens']}, post_fold={rb['post_fold_kv_tokens']}, "
            f"spill_loads={rb['spill_loads_executed']}, causality=UNKNOWN->llb_gm_allows), "
            f"protocol_sha256={proto[:16]}..."
        )
    finally:
        srv.shutdown()
        srv.server_close()


# ============================================================================
# CLI MAIN
# ============================================================================

def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="12-Problem Multi-File Codebase Debugging & Spill-Recall Eval")
    ap.add_argument("--self-test", action="store_true", help="Verify witnesses + mock E2E test on CPU")
    ap.add_argument("--url", default="http://127.0.0.1:18941")
    ap.add_argument("--repo-root", default=repo_root)
    ap.add_argument("--snap-fmt", default="q8_0", choices=["fp32", "fp16", "q8_0"])
    ap.add_argument("--tier", default="vram", choices=["vram", "host"])
    ap.add_argument("--max-answer-tokens", type=int, default=64)
    ap.add_argument("--no-d2", action="store_true", help="Fallback to free decode in Arm B if needed")
    ap.add_argument("--model-label", default="unknown")
    ap.add_argument("--residency-note", default="")
    ap.add_argument(
        "--out-json",
        default=os.path.join(repo_root, "receipts", "minsky-register", "code_recall_receipt.json"),
    )
    ap.add_argument(
        "--out-log",
        default=os.path.join(repo_root, "receipts", "minsky-register", "code_recall_receipt.log"),
    )
    args = ap.parse_args()

    if args.self_test:
        run_self_tests(args.repo_root)
        return

    corpus = load_source_corpus(args.repo_root)
    verify_corpus_witnesses(corpus)
    proto_sha = compute_code_protocol_sha256(corpus, args.snap_fmt, args.tier)

    client = MinskyHTTPClient(args.url)
    srv_status = client.status()
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"=== 12-Problem Multi-File Codebase Debugging & Spill-Recall Eval ({PROTOCOL_VERSION}) ===")
    log(f"url={args.url} model={args.model_label} residency={args.residency_note}")
    log(f"files=8 ({sum(f['chars'] for f in corpus)} chars) snap_fmt={args.snap_fmt} tier={args.tier} d2={not args.no_d2}")
    log(f"protocol_sha256={proto_sha}")

    ra = run_arm_a_flat(client, corpus, args.tier, args.snap_fmt, args.max_answer_tokens)
    rb = run_arm_b_minsky(client, corpus, args.tier, args.snap_fmt, args.max_answer_tokens, not args.no_d2)

    a_ok = [q["correct"] for q in ra["questions"]]
    b_ok = [q["correct"] for q in rb["questions"]]
    mc = mcnemar_exact(a_ok, b_ok)
    kv_ratio = ra["peak_kv_tokens"] / max(1.0, float(rb["peak_kv_tokens"]))
    fold_ratio = ra["peak_kv_tokens"] / max(1.0, float(rb["post_fold_kv_tokens"]))
    wall_speedup_pct = (ra["total_wall_ms"] / max(1e-3, rb["total_wall_ms"]) - 1.0) * 100.0
    gpu_call_cut_pct = (1.0 - rb["total_gpu_calls"] / max(1.0, float(ra["total_gpu_calls"]))) * 100.0

    for qa, qb in zip(ra["questions"], rb["questions"]):
        log(
            f"  {qa['qid']} [{qa['phase']:16s}] gold={qa['gold']:35s} | "
            f"ArmA={str(qa['extracted']):35s}({'OK' if qa['correct'] else 'NO'}) | "
            f"ArmB={str(qb['extracted']):35s}({'OK' if qb['correct'] else 'NO'}, spills={len(qb['spill_handles_loaded'])})"
        )

    log("\n=== SUMMARY ===")
    log(
        f"Accuracy: Arm A (Flat)={ra['correct']}/12 ({ra['valid_json_count']}/12 JSON) | "
        f"Arm B (Minsky Folded+Spill+D2)={rb['correct']}/12 ({rb['valid_json_count']}/12 JSON) | "
        f"McNemar p={mc['p_exact_two_sided']:.4g} (+{mc['n01_treat_only']}/-{mc['n10_base_only']})"
    )
    log(
        f"Peak KV tokens: Arm A={ra['peak_kv_tokens']} vs Arm B={rb['peak_kv_tokens']} ({kv_ratio:.2f}x reduction; "
        f"post-fold active KV={rb['post_fold_kv_tokens']}, {fold_ratio:.2f}x vs flat)"
    )
    log(
        f"Wall time: Arm A={ra['total_wall_ms']:.1f} ms vs Arm B={rb['total_wall_ms']:.1f} ms "
        f"({wall_speedup_pct:+.1f}%; push={rb['total_push_ms']:.1f}ms, pop={rb['total_pop_ms']:.1f}ms)"
    )
    log(
        f"GPU decode calls: Arm A={ra['total_gpu_calls']} vs Arm B={rb['total_gpu_calls']} "
        f"({gpu_call_cut_pct:+.1f}%, forced={rb['total_forced_tokens']}, spill_loads={rb['spill_loads_executed']})"
    )
    cp = rb["spill_causality_proof"]
    log(
        f"Spill causality proof ({cp['qid']}): pre-load={cp['pre_spill_load_extracted']!r} (correct={cp['pre_spill_load_correct']}) "
        f"-> post-load={cp['post_spill_load_extracted']!r} (correct={cp['post_spill_load_correct']})"
    )

    receipt = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": proto_sha,
        "config": {
            "url": args.url,
            "model_label": args.model_label,
            "residency_note": args.residency_note,
            "snap_fmt": args.snap_fmt,
            "tier": args.tier,
            "use_d2_structured": not args.no_d2,
            "spill_router_type": "deterministic_filename_manifest_dispatch",
            "max_answer_tokens": args.max_answer_tokens,
            "temperature": 0.0,
            "reasoning_effort": "off",
            "server_status_init": srv_status,
        },
        "corpus": [
            {"fid": f["fid"], "reg": f["reg"], "relpath": f["relpath"], "chars": f["chars"], "sha256": f["sha256"]}
            for f in corpus
        ],
        "summary": {
            "arm_a_correct": ra["correct"],
            "arm_b_correct": rb["correct"],
            "total_questions": len(QUESTIONS),
            "arm_a_peak_kv_tokens": ra["peak_kv_tokens"],
            "arm_b_peak_kv_tokens": rb["peak_kv_tokens"],
            "arm_b_post_fold_kv_tokens": rb["post_fold_kv_tokens"],
            "peak_kv_reduction_x": round(kv_ratio, 3),
            "post_fold_kv_reduction_x": round(fold_ratio, 3),
            "arm_a_wall_ms": ra["total_wall_ms"],
            "arm_b_wall_ms": rb["total_wall_ms"],
            "wall_speedup_pct": round(wall_speedup_pct, 2),
            "arm_a_gpu_calls": ra["total_gpu_calls"],
            "arm_b_gpu_calls": rb["total_gpu_calls"],
            "gpu_call_reduction_pct": round(gpu_call_cut_pct, 2),
            "spill_loads_executed": rb["spill_loads_executed"],
            "mcnemar": mc,
        },
        "ArmA": ra,
        "ArmB": rb,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with open(args.out_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
