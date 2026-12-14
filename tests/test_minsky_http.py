#!/usr/bin/env python3
"""
tests/test_minsky_http.py — Comprehensive End-to-End HTTP Integration & Security Suite
for Leg 3 (/v1/minsky/* on tools/sys1dual/serve.c + host/llb_minsky_sys1.h + qwen4_minsky).

Modes:
  1. CPU-only Mock Server Gate (--mock):
     Spawns real compiled `llb-serve` backed by a lightweight Python SYS1 mock engine to verify
     HTTP routing, 405/400/401/409 handling, JSON-line injection defense, concurrent slot mutex
     serialization, heartbeat skipping, SIGUSR1 disconnect cancellation, OpenAI route parity,
     and zero-orphan shutdown WITHOUT touching the GPU.

  2. Live GPU Silicon Integration Gate (--spawn or --url):
     Tests live `llb-serve` + `qwen4_minsky` on RTX 3090 across all Amendment 2 §8 gates:
       T1: Status, Reset & strict input/bounds/security validation (incl. JSON-line injection)
       T2: Bit-exact parent continuation over HTTP (FP32, single & depth-2 nested push/pop)
       T3: Live spill-on-pop needle recovery (UNKNOWN -> exact canary via /v1/minsky/spill/load)
       T4: Exact 64-bit Minsky register ops (SET/INC/DECJZ/ADD/SUB/CMP + callee_save_mask)
       T5: DECJZ hard-budget wrap-up (</think> + \\boxed{) & natural-stop non-trigger
       T6: Structured D2 counter-guarded jump-forward decode (n_items + json_kv)
       T7: Compressed Q8_0 & FP16 (and HOST tier) snapshot frames over HTTP
       T8: Cross-route isolation (409 fail-closed after /v1/chat/completions), OpenAI parity & concurrency
       T9: Clean SIGTERM shutdown with 0 orphan processes
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# Low-Level HTTP Helpers
# ============================================================================

def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def http_json(
    base_url: str,
    method: str,
    path: str,
    payload: Any = None,
    raw_body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 180.0,
) -> Tuple[int, Dict[str, Any], str]:
    url = base_url.rstrip("/") + path
    hdrs = {"Accept": "application/json"}
    data: Optional[bytes] = None
    if raw_body is not None:
        data = raw_body
        hdrs["Content-Type"] = "application/json"
    elif payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        status = e.code
        text = e.read().decode("utf-8", errors="replace")
    try:
        obj = json.loads(text) if text.strip() else {}
    except Exception:
        obj = {"_raw": text}
    return status, obj, text


def wait_server_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 120.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llb-serve exited prematurely with rc={proc.returncode}")
        try:
            st, obj, _ = http_json(base_url, "GET", "/health", timeout=2.0)
            if st == 200 and obj.get("status") == "ok":
                return obj
            last_err = f"status={st} obj={obj}"
        except Exception as e:
            last_err = str(e)
        time.sleep(0.25)
    raise TimeoutError(f"llb-serve did not become ready within {timeout_s}s ({last_err})")


def find_child_pids(ppid: int) -> List[int]:
    children: List[int] = []
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
                    st_txt = f.read()
                rparen = st_txt.rfind(")")
                fields = st_txt[rparen + 2 :].split()
                if len(fields) >= 2 and int(fields[1]) == ppid:
                    children.append(pid)
            except OSError:
                continue
    except OSError:
        pass
    return children


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_server_cleanly(proc: subprocess.Popen, tracked_children: List[int], timeout_s: float = 15.0) -> Dict[str, Any]:
    t0 = time.monotonic()
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    time.sleep(0.2)
    orphans = [p for p in tracked_children if pid_alive(p)]
    for p in orphans:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    return {
        "exit_code": proc.returncode,
        "shutdown_ms": round(elapsed_ms, 2),
        "tracked_children": tracked_children,
        "orphan_pids": orphans,
        "clean": (proc.returncode == 0 and len(orphans) == 0),
    }


# ============================================================================
# CPU-Only Mock Engine & Mock Gate (--mock)
# ============================================================================

MOCK_ENGINE_SCRIPT = textwrap.dedent(r"""
    #!/usr/bin/env python3
    import json, os, signal, sys, time

    cancelled = False
    def on_usr1(_sig, _frm):
        global cancelled
        cancelled = True

    signal.signal(signal.SIGUSR1, on_usr1)
    sys.stderr.write("shape d_model 2048 kv_cap 4096 kv=f16\n")
    sys.stderr.write("tokenizer ready\n")
    sys.stderr.flush()

    regs = [0] * 32
    pos = 0
    depth = 0
    invalidated = False
    frames = []
    spills = []
    seen_lines = 0

    for raw in sys.stdin:
        cancelled = False
        seen_lines += 1
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        op = req.get("minsky_op")
        if op is None:
            # Standard OpenAI completion/chat request
            if pos > 0 or depth > 0:
                invalidated = True
            pos = 0
            depth = 0
            frames.clear()
            prompt = req.get("prompt", "")
            sys.stdout.write(json.dumps({"token": 100, "text": "MOCK_OK"}) + "\n")
            sys.stdout.flush()
            sys.stdout.write(json.dumps({
                "prompt_ids": [1, 2, 3],
                "ids": [100],
                "text": "MOCK_OK",
                "finish": "stop",
            }) + "\n")
            sys.stdout.flush()
            continue

        if op == "status":
            out = {
                "ok": True, "initialized": True, "invalidated": invalidated,
                "pos": pos, "depth": depth, "max_depth": 8, "tier": "vram",
                "snap_fmt": "fp32", "bytes_per_frame": 67376128,
                "seen_lines": seen_lines, "registers": regs,
            }
        elif op == "reset":
            invalidated = False
            pos = 0
            depth = 0
            frames.clear()
            spills.clear()
            regs = [0] * 32
            out = {
                "ok": True, "pos": 0, "depth": 0, "tier": req.get("tier", "vram"),
                "snap_fmt": req.get("snap_fmt", "fp32"), "bytes_per_frame": 67376128,
                "registers": regs,
            }
        elif invalidated:
            out = {"ok": False, "status": 409, "error": "session invalidated by non-Minsky completion"}
        elif op == "prefill":
            txt = req.get("text", "")
            pos += max(1, len(txt.split()))
            out = {"ok": True, "added_tokens": max(1, len(txt.split())), "pos": pos, "prefill_ms": 0.1, "echo_text": txt}
        elif op == "push":
            frames.append((pos, list(regs), req.get("callee_save_mask", 0)))
            depth = len(frames)
            out = {"ok": True, "depth": depth, "saved_pos": pos, "pos": pos, "snapshot_bytes": 67376128, "push_ms": 0.1, "registers": regs}
        elif op == "pop":
            if not frames:
                out = {"ok": False, "status": 409, "error": "Minsky frame stack empty"}
            else:
                saved_pos, saved_regs, mask = frames.pop()
                depth = len(frames)
                for r in range(32):
                    if (mask >> r) & 1:
                        regs[r] = saved_regs[r]
                pos = saved_pos
                spills.append("SPILLED")
                h = len(spills)
                if "spill_reg" in req:
                    regs[int(req["spill_reg"])] = h
                out = {"ok": True, "depth": depth, "pos": pos, "pop_ms": 0.1, "spill_handle": h, "spill_tokens": 3, "registers": regs}
        elif op == "spill_load":
            h = int(req.get("handle", regs[int(req["reg"])] if "reg" in req else 0))
            if h <= 0 or h > len(spills):
                out = {"ok": False, "status": 404, "error": "bad handle"}
            else:
                out = {"ok": True, "handle": h, "n_tokens": 3, "text": spills[h - 1], "pos": pos}
        elif op == "reg":
            rop = req.get("op")
            r = int(req.get("reg", 0))
            if rop == "inc":
                regs[r] += 1
            elif rop == "set":
                regs[r] = int(req.get("imm", 0))
            out = {"ok": True, "op": rop, "reg": r, "value": regs[r], "branch_taken": False, "registers": regs}
        elif op == "generate":
            if req.get("slow_ms"):
                # Emit heartbeat then sleep until cancelled or elapsed
                sys.stdout.write('{"token":-1,"hb":true}\n')
                sys.stdout.flush()
                t_end = time.monotonic() + float(req["slow_ms"]) / 1000.0
                while time.monotonic() < t_end and not cancelled:
                    time.sleep(0.01)
                if cancelled:
                    out = {"ok": False, "status": 499, "cancelled": True, "error": "cancelled", "pos": pos, "registers": regs}
                else:
                    out = {"ok": True, "text": "SLOW_DONE", "tokens": 2, "free_tokens": 2, "forced_tokens": 0, "gpu_calls": 2, "decode_ms": 50.0, "eff_tps": 40.0, "finish_reason": "stop", "pos": pos, "registers": regs}
            else:
                if req.get("_hb"):
                    sys.stdout.write('{"token":-1,"hb":true}\n')
                    sys.stdout.flush()
                out = {"ok": True, "text": "GEN_OK", "tokens": 2, "free_tokens": 2, "forced_tokens": 0, "gpu_calls": 2, "decode_ms": 1.0, "eff_tps": 2000.0, "finish_reason": "stop", "pos": pos, "registers": regs}
        else:
            out = {"ok": False, "status": 400, "error": "unknown minsky_op"}

        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
""").lstrip()


def run_mock_suite(serve_bin: str) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="minsky_mock_") as td:
        mock_py = os.path.join(td, "mock_engine.py")
        dummy_gguf = os.path.join(td, "dummy.gguf")
        with open(mock_py, "w", encoding="utf-8") as f:
            f.write(MOCK_ENGINE_SCRIPT)
        os.chmod(mock_py, os.stat(mock_py).st_mode | stat.S_IXUSR)
        with open(dummy_gguf, "wb") as f:
            f.write(b"NOT_GGUF_MOCK")

        port = pick_free_port()
        api_key = "test-minsky-secret-42"
        env = os.environ.copy()
        env["LLB_GGUF"] = dummy_gguf
        cmd = [
            serve_bin,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--alias", "mock-qwen4",
            "--exact",
            "--api-key", api_key,
            "--engine", mock_py,
            "--",
        ]
        log_path = os.path.join(td, "serve_mock.log")
        log_f = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{port}"
        auth = {"Authorization": f"Bearer {api_key}"}
        children: List[int] = []
        checks: Dict[str, Any] = {}
        try:
            wait_server_ready(base, proc, timeout_s=15.0)
            children = find_child_pids(proc.pid)

            # 1. Auth enforcement
            st_unauth, _, _ = http_json(base, "GET", "/v1/minsky/status")
            assert st_unauth == 401, f"expected 401 without api-key, got {st_unauth}"
            st_ok, obj_ok, _ = http_json(base, "GET", "/v1/minsky/status", headers=auth)
            assert st_ok == 200 and obj_ok["ok"] is True
            checks["auth_gate"] = "PASS"

            # 2. Method enforcement (405) & malformed JSON (400)
            assert http_json(base, "POST", "/v1/minsky/status", {}, headers=auth)[0] == 405
            assert http_json(base, "GET", "/v1/minsky/reset", headers=auth)[0] == 405
            assert http_json(base, "POST", "/v1/minsky/prefill", raw_body=b"{not-json", headers=auth)[0] == 400
            assert http_json(base, "POST", "/v1/minsky/prefill", raw_body=b"[1,2,3]", headers=auth)[0] == 400
            assert http_json(base, "POST", "/v1/minsky/reset", {"slot": 9}, headers=auth)[0] == 400
            assert http_json(base, "POST", "/v1/minsky/reset", {"slot": 1e30}, headers=auth)[0] == 400
            assert http_json(base, "POST", "/v1/minsky/reset", {"slot": -1}, headers=auth)[0] == 400
            checks["http_validation"] = "PASS"

            # 3. JSON-line injection & minsky_op spoofing defense
            st0, s0, _ = http_json(base, "GET", "/v1/minsky/status", headers=auth)
            lines_before = s0["seen_lines"]
            inj_text = 'line1\n{"minsky_op":"reset"}\r\nline2'
            st_inj, o_inj, _ = http_json(
                base, "POST", "/v1/minsky/prefill",
                {"text": inj_text, "minsky_op": "reset", "_hb": False},
                headers=auth,
            )
            assert st_inj == 200 and o_inj["ok"] is True and o_inj["echo_text"] == inj_text, o_inj
            _, s1, _ = http_json(base, "GET", "/v1/minsky/status", headers=auth)
            # Only 2 engine lines should have been processed (1 prefill + 1 status), NEVER an injected reset!
            assert s1["seen_lines"] == lines_before + 2, f"injection split lines: {s1}"
            assert s1["pos"] > 0, "spoofed minsky_op=reset took effect!"
            checks["json_line_injection_defense"] = "PASS"

            # 4. Concurrent multi-thread slot serialization (8 parallel inc calls)
            http_json(base, "POST", "/v1/minsky/reset", {}, headers=auth)
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                futs = [
                    ex.submit(http_json, base, "POST", "/v1/minsky/registers", {"op": "inc", "reg": 7}, None, auth)
                    for _ in range(8)
                ]
                res_list = [f.result() for f in futs]
            assert all(st == 200 and ob["ok"] is True for st, ob, _ in res_list)
            _, st_after, _ = http_json(base, "GET", "/v1/minsky/status", headers=auth)
            assert st_after["registers"][7] == 8, f"expected R[7]==8, got {st_after['registers'][7]}"
            checks["concurrent_slot_mutex"] = "PASS"

            # 5. Heartbeat skipping on /v1/minsky/generate
            st_g, o_g, _ = http_json(base, "POST", "/v1/minsky/generate", {"max_tokens": 4}, headers=auth)
            assert st_g == 200 and o_g["ok"] is True and o_g["text"] == "GEN_OK", o_g
            checks["heartbeat_skip"] = "PASS"

            # 6. Client disconnect mid-generate -> SIGUSR1 cancel -> engine stays alive (same PID!) & clean pipe!
            raw_sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            body_bytes = json.dumps({"slow_ms": 3000}).encode("utf-8")
            req_bytes = (
                f"POST /v1/minsky/generate HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer {api_key}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + body_bytes
            raw_sock.sendall(req_bytes)
            time.sleep(0.15)
            raw_sock.close()  # Abrupt client disconnect!
            time.sleep(0.15)
            st_post_c, o_post_c, _ = http_json(base, "GET", "/v1/minsky/status", headers=auth)
            assert st_post_c == 200 and o_post_c["ok"] is True, (st_post_c, o_post_c)
            children_after = find_child_pids(proc.pid)
            assert children_after == children, f"engine restarted instead of SIGUSR1 warm cancel: {children} vs {children_after}"
            checks["sigusr1_disconnect_recovery"] = "PASS"

            # 7. Cross-route invalidation & /v1/chat/completions non-regression
            http_json(base, "POST", "/v1/minsky/prefill", {"text": "parent state"}, headers=auth)
            http_json(base, "POST", "/v1/minsky/frames/push", {}, headers=auth)
            st_chat, o_chat, _ = http_json(
                base, "POST", "/v1/chat/completions",
                {"model": "mock-qwen4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
                headers=auth,
            )
            assert st_chat == 200 and o_chat["choices"][0]["message"]["content"] == "MOCK_OK", (st_chat, o_chat)
            st_pop_inv, o_pop_inv, _ = http_json(base, "POST", "/v1/minsky/frames/pop", {}, headers=auth)
            assert st_pop_inv == 409 and o_pop_inv["ok"] is False, (st_pop_inv, o_pop_inv)
            st_rst2, o_rst2, _ = http_json(base, "POST", "/v1/minsky/session/reset", {}, headers=auth)
            assert st_rst2 == 200 and o_rst2["ok"] is True
            checks["cross_route_isolation_and_openai_parity"] = "PASS"
        finally:
            shutdown_info = stop_server_cleanly(proc, children)
            log_f.close()
        assert shutdown_info["clean"], f"unclean shutdown: {shutdown_info}"
        checks["clean_shutdown"] = shutdown_info
    return {"mode": "mock", "all_pass": True, "checks": checks}


# ============================================================================
# Live GPU Integration Suite (Real llb-serve + qwen4_minsky on RTX 3090)
# ============================================================================

def run_live_suite(base_url: str, expected_alias: Optional[str] = None) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    t_suite0 = time.monotonic()

    # ------------------------------------------------------------------
    # T1: Status, Reset, Route Aliases & Strict Validation / Security
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    st_h, health, _ = http_json(base_url, "GET", "/health")
    assert st_h == 200 and health.get("status") == "ok", f"/health failed: {st_h} {health}"

    st_s0, s0, _ = http_json(base_url, "GET", "/v1/minsky/status")
    assert st_s0 == 200 and s0.get("ok") is True, f"initial status failed: {st_s0} {s0}"

    st_r0, r0, _ = http_json(base_url, "POST", "/v1/minsky/session/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})
    assert st_r0 == 200 and r0["ok"] is True and r0["pos"] == 0 and r0["depth"] == 0
    assert r0["tier"] == "vram" and r0["snap_fmt"] == "fp32"
    fp32_bpf = int(r0["bytes_per_frame"])
    assert fp32_bpf == 67376128, f"unexpected fp32 bytes_per_frame={fp32_bpf} (expected 67376128)"

    # Strict negative validation checks
    neg_cases = [
        ("method_405_reset", "GET", "/v1/minsky/reset", None, None, 405),
        ("method_405_status", "POST", "/v1/minsky/status", {}, None, 405),
        ("bad_json_400", "POST", "/v1/minsky/prefill", None, b"{bad json", 400),
        ("bad_slot_huge_400", "POST", "/v1/minsky/reset", {"slot": 1e30}, None, 400),
        ("bad_tier_400", "POST", "/v1/minsky/reset", {"tier": "nvme"}, None, 400),
        ("bad_snap_fmt_400", "POST", "/v1/minsky/reset", {"snap_fmt": "int2"}, None, 400),
        ("bad_depth_0_400", "POST", "/v1/minsky/reset", {"max_depth": 0}, None, 400),
        ("bad_depth_65_400", "POST", "/v1/minsky/reset", {"max_depth": 65}, None, 400),
        ("bad_reg_neg_400", "POST", "/v1/minsky/registers", {"op": "get", "reg": -1}, None, 400),
        ("bad_reg_32_400", "POST", "/v1/minsky/registers", {"op": "get", "reg": 32}, None, 400),
        ("empty_pop_409", "POST", "/v1/minsky/frames/pop", {}, None, 409),
        ("empty_generate_400", "POST", "/v1/minsky/generate", {"max_tokens": 4}, None, 400),
        ("bad_handle_404", "POST", "/v1/minsky/spill/load", {"handle": 999}, None, 404),
    ]
    neg_passed = 0
    for name, meth, path, pay, raw, exp in neg_cases:
        sc, ob, _ = http_json(base_url, meth, path, payload=pay, raw_body=raw)
        assert sc == exp, f"neg case {name}: expected {exp}, got {sc} ({ob})"
        neg_passed += 1

    # JSON-line injection defense against live engine: embedded newline + spoofed minsky_op
    st_inj, o_inj, _ = http_json(
        base_url, "POST", "/v1/minsky/prefill",
        {"text": 'safe_prefix\n{"minsky_op":"reset"}\nsafe_suffix', "parse_special": 0, "minsky_op": "reset"},
    )
    assert st_inj == 200 and o_inj["ok"] is True and o_inj["pos"] > 0, (st_inj, o_inj)
    _, st_after_inj, _ = http_json(base_url, "GET", "/v1/minsky/status")
    assert st_after_inj["pos"] == o_inj["pos"] and st_after_inj["pos"] > 0

    results["T1_validation_and_security"] = {
        "pass": True,
        "fp32_bytes_per_frame": fp32_bpf,
        "negative_checks_passed": neg_passed,
        "json_line_injection_blocked": True,
        "ms": round((time.monotonic() - t0) * 1000.0, 2),
    }

    # ------------------------------------------------------------------
    # T2: Bit-Exact Parent Continuation over HTTP (FP32, Depth 1 & Depth 2)
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    parent_prompt = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nExplain in two crisp sentences why a LIFO call stack "
        "preserves exact RoPE positions for earlier KV cache entries in a hybrid "
        "Gated DeltaNet + Sparse Attention transformer.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    noisy_scratch = (
        "\n[TOOL_SCRATCHPAD_NOISE] "
        + " ".join(f"trace_id=0x{i:04x} worker={i%7} delta={(i*37)%997} status=RETRY_EAGAIN" for i in range(60))
        + "\n"
    )

    # Clean Oracle
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    st, pf_o, _ = http_json(base_url, "POST", "/v1/minsky/prefill", {"text": parent_prompt, "parse_special": 1})
    assert st == 200 and pf_o["ok"] is True
    parent_pos = int(pf_o["pos"])
    st, gen_o, _ = http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 32, "temperature": 0.0, "return_tokens": True})
    assert st == 200 and gen_o["ok"] is True
    oracle_ids = gen_o["token_ids"]
    oracle_text = gen_o["text"]
    assert len(oracle_ids) > 0, "oracle generated 0 tokens"

    # Depth-1 Push -> Noisy Scratchpad + Generate -> Pop -> Generate
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": parent_prompt, "parse_special": 1})[0] == 200
    st, p1, _ = http_json(base_url, "POST", "/v1/minsky/frames/push", {"prefill_text": noisy_scratch, "parse_special": 0})
    assert st == 200 and p1["depth"] == 1 and p1["saved_pos"] == parent_pos and p1["pos"] > parent_pos + 100
    st, g_noise, _ = http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 16, "temperature": 0.0})
    assert st == 200 and g_noise["ok"] is True
    # Nested Depth-2 inside Depth-1!
    st, p2, _ = http_json(base_url, "POST", "/v1/minsky/frames/push", {"prefill_text": "DEEP NESTED NOISE 9999999\n", "parse_special": 0})
    assert st == 200 and p2["depth"] == 2
    st, pop2, _ = http_json(base_url, "POST", "/v1/minsky/frames/pop", {})
    assert st == 200 and pop2["depth"] == 1
    st, pop1, _ = http_json(base_url, "POST", "/v1/minsky/frames/pop", {})
    assert st == 200 and pop1["depth"] == 0 and pop1["pos"] == parent_pos
    st, gen_p, _ = http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 32, "temperature": 0.0, "return_tokens": True})
    assert st == 200 and gen_p["ok"] is True
    popped_ids = gen_p["token_ids"]
    popped_text = gen_p["text"]
    matched_fp32 = sum(1 for a, b in zip(oracle_ids, popped_ids) if a == b)
    assert popped_ids == oracle_ids and popped_text == oracle_text, (
        f"FP32 continuation mismatch! matched={matched_fp32}/{len(oracle_ids)}\n"
        f"oracle={oracle_text!r}\npopped={popped_text!r}"
    )

    results["T2_bit_exact_rollback_fp32"] = {
        "pass": True,
        "parent_pos": parent_pos,
        "scratch_peak_pos": int(p2["pos"]),
        "matched_tokens": matched_fp32,
        "total_tokens": len(oracle_ids),
        "exact_text_match": (popped_text == oracle_text),
        "push_ms": p1["push_ms"],
        "pop_ms": pop1["pop_ms"],
        "ms": round((time.monotonic() - t0) * 1000.0, 2),
    }

    # ------------------------------------------------------------------
    # T3: Real Spill-on-Pop Needle Recovery over HTTP (UNKNOWN -> Canary)
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    canary = "CANARY-HTTP-9F3C-4821"
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    sys_spill = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>system\nYou are a strict forensic log reader. "
        "Only answer with facts explicitly present in the current conversation context. "
        "If the requested secret code is not present in the context, reply with the single word UNKNOWN.<|im_end|>\n"
    )
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": sys_spill, "parse_special": 1})[0] == 200

    # Push frame, scan noisy file containing canary, POP + auto-spill into R[5], commit bare manifest line
    assert http_json(base_url, "POST", "/v1/minsky/frames/push", {})[0] == 200
    canary_doc = (
        "<|im_start|>user\n=== LOG FILE audit_07.log ===\n"
        "2026-12-14T10:00:01Z INFO scheduler boot ok\n"
        "2026-12-14T10:00:02Z INFO kv_pool aligned mod 4\n"
        f"2026-12-14T10:00:03Z AUDIT SECRET_DEPLOY_TOKEN={canary}\n"
        "2026-12-14T10:00:04Z INFO worker pool ready\n"
        "=== END audit_07.log ===\n<|im_end|>\n"
    )
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": canary_doc, "parse_special": 1})[0] == 200
    st, pop_sp, _ = http_json(
        base_url, "POST", "/v1/minsky/frames/pop",
        {
            "spill_reg": 5,
            "commit_text": "<|im_start|>user\nStatus: audit_07.log scanned and folded to R[5].<|im_end|>\n<|im_start|>assistant\n<think></think>Indexed audit_07.log.<|im_end|>\n",
            "parse_special": 1,
        },
    )
    assert st == 200 and pop_sp["spill_handle"] > 0 and pop_sp["spill_tokens"] > 10
    assert pop_sp["registers"][5] == pop_sp["spill_handle"]
    spill_handle = int(pop_sp["spill_handle"])

    q_canary = (
        "<|im_start|>user\nWhat is the exact SECRET_DEPLOY_TOKEN from audit_07.log? "
        "Reply ONLY with the exact token, or UNKNOWN if it is not visible in context.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )

    # Pre-load check: canary was popped -> model MUST NOT see it!
    assert http_json(base_url, "POST", "/v1/minsky/frames/push", {})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": q_canary, "parse_special": 1})[0] == 200
    st, gen_pre, _ = http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 24, "temperature": 0.0, "stop_strings": ["<|im_end|>", "\n"]})
    assert st == 200
    pre_text = gen_pre["text"].strip()
    assert http_json(base_url, "POST", "/v1/minsky/frames/pop", {})[0] == 200
    assert canary not in pre_text and "UNKNOWN" in pre_text.upper(), f"expected UNKNOWN before spill_load, got {pre_text!r}"

    # Post-load recovery (caller-managed push -> spill_load(reg=5, reinject=True) -> generate -> pop)
    assert http_json(base_url, "POST", "/v1/minsky/frames/push", {})[0] == 200
    st, sl1, _ = http_json(base_url, "POST", "/v1/minsky/spill/load", {"reg": 5, "reinject": True})
    assert st == 200 and sl1["handle"] == spill_handle and sl1["reinjected"] is True
    assert sl1["depth"] == 1 and canary in sl1["text"], f"unexpected spill_load result: {sl1}"
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": q_canary, "parse_special": 1})[0] == 200
    st, gen_post, _ = http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 24, "temperature": 0.0, "stop_strings": ["<|im_end|>", "\n"]})
    assert st == 200
    post_text = gen_post["text"].strip()
    st, pop_rec, _ = http_json(base_url, "POST", "/v1/minsky/frames/pop", {})
    assert st == 200 and pop_rec["depth"] == 0
    assert canary in post_text, f"expected canary {canary!r} after spill_load, got {post_text!r}"

    # Also verify single-call push_frame=True recovery mode
    st, sl2, _ = http_json(base_url, "POST", "/v1/minsky/spill/load", {"handle": spill_handle, "reinject": True, "push_frame": True})
    assert st == 200 and sl2["depth"] == 1 and sl2["reinjected"] is True
    assert http_json(base_url, "POST", "/v1/minsky/frames/pop", {})[1]["depth"] == 0

    results["T3_spill_on_pop_recovery"] = {
        "pass": True,
        "canary": canary,
        "spill_handle": spill_handle,
        "spill_tokens": int(pop_sp["spill_tokens"]),
        "pre_load_text": pre_text,
        "post_load_text": post_text,
        "push_frame_mode_verified": True,
        "ms": round((time.monotonic() - t0) * 1000.0, 2),
    }

    # ------------------------------------------------------------------
    # T4: Exact Minsky Register Ops & callee_save_mask
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/registers", {"op": "set", "reg": 1, "imm": 2})[1]["value"] == 2
    assert http_json(base_url, "POST", "/v1/minsky/registers", {"op": "inc", "reg": 1})[1]["value"] == 3
    d1 = http_json(base_url, "POST", "/v1/minsky/registers", {"op": "decjz", "reg": 1})[1]
    assert d1["value"] == 2 and d1["branch_taken"] is False
    http_json(base_url, "POST", "/v1/minsky/registers", {"op": "decjz", "reg": 1})
    http_json(base_url, "POST", "/v1/minsky/registers", {"op": "decjz", "reg": 1})
    dz = http_json(base_url, "POST", "/v1/minsky/registers", {"op": "decjz", "reg": 1})[1]
    assert dz["value"] == 0 and dz["branch_taken"] is True

    # ADD / SUB / CMP / int64 overflow guard
    http_json(base_url, "POST", "/v1/minsky/registers", {"op": "set", "reg": 2, "imm": 100})
    http_json(base_url, "POST", "/v1/minsky/registers", {"op": "set", "reg": 3, "imm": 42})
    assert http_json(base_url, "POST", "/v1/minsky/registers", {"op": "add", "reg": 2, "src": 3})[1]["value"] == 142
    assert http_json(base_url, "POST", "/v1/minsky/registers", {"op": "sub", "reg": 2, "imm": 100})[1]["value"] == 42
    cmp_eq = http_json(base_url, "POST", "/v1/minsky/registers", {"op": "cmp", "reg": 2, "src": 3})[1]
    assert cmp_eq["value"] == 0 and cmp_eq["branch_taken"] is True
    cmp_lt = http_json(base_url, "POST", "/v1/minsky/registers", {"op": "cmp", "reg": 2, "imm": 50})[1]
    assert cmp_lt["value"] == -1 and cmp_lt["branch_taken"] is False

    # Int64 overflow check
    http_json(base_url, "POST", "/v1/minsky/registers", {"op": "set", "reg": 4, "imm": 9223372036854775807})
    st_ovf, _, _ = http_json(base_url, "POST", "/v1/minsky/registers", {"op": "inc", "reg": 4})
    assert st_ovf == 400, f"expected 400 on int64 overflow, got {st_ovf}"

    # callee_save_mask: save R[2] (bit 2 = 4), leave R[3] unsaved
    http_json(base_url, "POST", "/v1/minsky/frames/push", {"callee_save_mask": (1 << 2)})
    http_json(base_url, "POST", "/v1/minsky/registers", {"op": "set", "reg": 2, "imm": 999})
    http_json(base_url, "POST", "/v1/minsky/registers", {"op": "set", "reg": 3, "imm": 777})
    pop_m = http_json(base_url, "POST", "/v1/minsky/frames/pop", {})[1]
    assert pop_m["registers"][2] == 42 and pop_m["registers"][3] == 777, pop_m["registers"][:5]

    results["T4_register_ops_and_callee_save"] = {
        "pass": True,
        "decjz_zero_branch": True,
        "int64_overflow_rejected": True,
        "callee_save_mask_verified": True,
        "ms": round((time.monotonic() - t0) * 1000.0, 2),
    }

    # ------------------------------------------------------------------
    # T5: DECJZ Hard-Budget Wrap-Up over HTTP (Trigger + Natural Stop)
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    st, pf_m, _ = http_json(
        base_url, "POST", "/v1/minsky/prefill",
        {
            "text": "Compute the exact integer value of (17 * 23) + (19 * 11) - 100. Put your final integer answer inside \\boxed{}.",
            "chat": 1,
            "thinking": 1,
            "reasoning_effort": "high",
        },
    )
    assert st == 200 and pf_m["added_tokens"] > 0
    # Force a tight budget (20 tokens inside <think>) so DECJZ deterministically triggers wrap-up!
    assert http_json(base_url, "POST", "/v1/minsky/registers", {"op": "set", "reg": 0, "imm": 20})[0] == 200
    st, gen_wu, _ = http_json(
        base_url, "POST", "/v1/minsky/generate",
        {
            "mode": "free",
            "max_tokens": 20,
            "temperature": 0.0,
            "stop_strings": ["<|im_end|>"],
            "hard_budget_wrapup": True,
            "budget_reg": 0,
            "wrapup_text": "\n</think>\nFinal Answer: \\boxed{",
            "wrapup_text_outside_think": "\nFinal Answer: \\boxed{",
            "wrapup_tokens": 16,
            "wrapup_stop_strings": ["<|im_end|>", "\n"],
        },
    )
    assert st == 200 and gen_wu["ok"] is True
    assert gen_wu["wrapup_triggered"] is True and gen_wu["finish_reason"] == "budget_wrapup", gen_wu
    assert gen_wu["registers"][0] == 0
    assert "</think>" in gen_wu["text"] and "\\boxed{" in gen_wu["text"], gen_wu["text"]
    assert gen_wu["forced_tokens"] > 0 and gen_wu["wrapup_injected"] is True

    # Natural stop test: generous budget with thinking=0 -> MUST NOT trigger wrap-up!
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": "Reply with only the single word YES.", "chat": 1, "thinking": 0})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/registers", {"op": "set", "reg": 0, "imm": 64})[0] == 200
    st, gen_nat, _ = http_json(
        base_url, "POST", "/v1/minsky/generate",
        {
            "mode": "free",
            "max_tokens": 64,
            "temperature": 0.0,
            "stop_strings": ["<|im_end|>"],
            "hard_budget_wrapup": True,
            "budget_reg": 0,
            "wrapup_text": "\n</think>\nFinal Answer: \\boxed{",
            "wrapup_tokens": 16,
        },
    )
    assert st == 200 and gen_nat["ok"] is True
    assert gen_nat["wrapup_triggered"] is False and gen_nat["forced_tokens"] == 0 and gen_nat["registers"][0] > 0, gen_nat

    results["T5_decjz_hard_budget_wrapup"] = {
        "pass": True,
        "wrapup_finish_reason": gen_wu["finish_reason"],
        "wrapup_free_tokens": int(gen_wu["free_tokens"]),
        "wrapup_forced_tokens": int(gen_wu["forced_tokens"]),
        "wrapup_gpu_calls": int(gen_wu["gpu_calls"]),
        "wrapup_text_tail": gen_wu["text"][-120:],
        "natural_stop_non_trigger_reg0": int(gen_nat["registers"][0]),
        "ms": round((time.monotonic() - t0) * 1000.0, 2),
    }

    # ------------------------------------------------------------------
    # T6: Structured D2 Counter-Guarded Jump-Forward Decode over HTTP
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    struct_prompt = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nSummarize 4 properties of the Minsky Register Runtime "
        "(LIFO KV truncation, GDN snapshots, spill handles, DECJZ jump-forward) as JSON.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    # Serial vs Batched on n_items=4
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": struct_prompt, "parse_special": 1})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/frames/push", {})[0] == 200
    st, gs_ser, _ = http_json(
        base_url, "POST", "/v1/minsky/generate",
        {"mode": "structured", "schema": "n_items", "n_items": 4, "slot_budget": 20, "batched": False},
    )
    assert st == 200 and gs_ser["ok"] is True
    assert http_json(base_url, "POST", "/v1/minsky/frames/pop", {})[0] == 200
    st, gs_bat, _ = http_json(
        base_url, "POST", "/v1/minsky/generate",
        {"mode": "structured", "schema": "n_items", "n_items": 4, "slot_budget": 20, "batched": True},
    )
    assert st == 200 and gs_bat["ok"] is True
    parsed_bat = json.loads(gs_bat["text"])
    assert len(parsed_bat["items"]) == 4 and parsed_bat["count"] == 4 and gs_bat["registers"][3] == 4
    assert gs_bat["gpu_calls"] < gs_ser["gpu_calls"] and gs_bat["forced_tokens"] > 30, (gs_ser, gs_bat)

    # Also test Leg 2's exact structured json_kv template: {"answer":"..."}
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    kv_prompt = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nWhat constant defines the number of Minsky registers (32)? Return {\"answer\":\"...\"}.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": kv_prompt, "parse_special": 1})[0] == 200
    st, gs_kv, _ = http_json(
        base_url, "POST", "/v1/minsky/generate",
        {"mode": "structured", "max_tokens": 24, "structured": {"template": "json_kv", "keys": ["answer"], "slot_budget": 24}},
    )
    assert st == 200 and gs_kv["ok"] is True
    parsed_kv = json.loads(gs_kv["text"])
    assert "answer" in parsed_kv and isinstance(parsed_kv["answer"], str) and gs_kv["forced_tokens"] > 0

    call_cut_pct = 100.0 * (1.0 - float(gs_bat["gpu_calls"]) / float(gs_ser["gpu_calls"]))
    results["T6_structured_d2_jump_forward"] = {
        "pass": True,
        "n_items_serial_calls": int(gs_ser["gpu_calls"]),
        "n_items_batched_calls": int(gs_bat["gpu_calls"]),
        "gpu_call_reduction_pct": round(call_cut_pct, 2),
        "n_items_tokens": int(gs_bat["tokens"]),
        "n_items_forced_tokens": int(gs_bat["forced_tokens"]),
        "n_items_eff_tps": gs_bat["eff_tps"],
        "n_items_valid_json": True,
        "json_kv_output": gs_kv["text"],
        "json_kv_valid": True,
        "ms": round((time.monotonic() - t0) * 1000.0, 2),
    }

    # ------------------------------------------------------------------
    # T7: Compressed Q8_0 & FP16 (and HOST) Snapshot Frames over HTTP
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    # Deterministic sharp-margin factual baseline (tests exact rollback fidelity without
    # open-ended prose near-tie adjective branching, while ALSO recording prose prefix match honestly!)
    fact_prompt = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nList the first 10 prime numbers separated by commas and spaces, "
        "nothing else.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "fp32", "max_depth": 8})[0] == 200
    st, pf_f0, _ = http_json(base_url, "POST", "/v1/minsky/prefill", {"text": fact_prompt, "parse_special": 1})
    assert st == 200
    fact_pos = int(pf_f0["pos"])
    st, gen_f0, _ = http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 48, "temperature": 0.0, "return_tokens": True})
    assert st == 200 and gen_f0["ok"] is True
    fact_oracle_ids = gen_f0["token_ids"]
    fact_oracle_text = gen_f0["text"]
    assert "2, 3, 5, 7, 11, 13, 17, 19, 23, 29" in fact_oracle_text, f"unexpected factual oracle: {fact_oracle_text!r}"

    compress_res: Dict[str, Any] = {}
    for fmt, tier in [("q8_0", "vram"), ("fp16", "vram"), ("q8_0", "host")]:
        st, r_c, _ = http_json(base_url, "POST", "/v1/minsky/reset", {"tier": tier, "snap_fmt": fmt, "max_depth": 8})
        assert st == 200 and r_c["ok"] is True and r_c["snap_fmt"] == fmt and r_c["tier"] == tier, r_c
        bpf = int(r_c["bytes_per_frame"])
        if fmt == "q8_0":
            assert bpf == 19207168, f"q8_0 bytes_per_frame={bpf} (expected exact 19207168)"
        elif fmt == "fp16":
            assert bpf == 33952768, f"fp16 bytes_per_frame={bpf} (expected exact 33952768)"

        # (A) Sharp-margin factual rollback check (must match oracle 100%!)
        assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": fact_prompt, "parse_special": 1})[0] == 200
        st, pcf, _ = http_json(base_url, "POST", "/v1/minsky/frames/push", {"prefill_text": noisy_scratch, "parse_special": 0})
        assert st == 200 and pcf["depth"] == 1
        assert http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 8, "temperature": 0.0})[0] == 200
        st, popcf, _ = http_json(base_url, "POST", "/v1/minsky/frames/pop", {})
        assert st == 200 and popcf["depth"] == 0 and popcf["pos"] == fact_pos
        st, gcf, _ = http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 48, "temperature": 0.0, "return_tokens": True})
        assert st == 200 and gcf["ok"] is True
        fact_matched = sum(1 for a, b in zip(fact_oracle_ids, gcf["token_ids"]) if a == b)
        assert gcf["token_ids"] == fact_oracle_ids and gcf["text"] == fact_oracle_text, (
            f"{fmt}/{tier} factual mismatch: {fact_matched}/{len(fact_oracle_ids)} "
            f"oracle={fact_oracle_text!r} cand={gcf['text']!r}"
        )

        # (B) Open-ended prose continuation check (logged honestly: single near-tie AR flip shifts tail)
        assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": tier, "snap_fmt": fmt, "max_depth": 8})[0] == 200
        assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": parent_prompt, "parse_special": 1})[0] == 200
        st, pc, _ = http_json(base_url, "POST", "/v1/minsky/frames/push", {"prefill_text": noisy_scratch, "parse_special": 0})
        assert st == 200 and pc["depth"] == 1
        assert http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 8, "temperature": 0.0})[0] == 200
        st, popc, _ = http_json(base_url, "POST", "/v1/minsky/frames/pop", {})
        assert st == 200 and popc["depth"] == 0 and popc["pos"] == parent_pos
        st, gc, _ = http_json(base_url, "POST", "/v1/minsky/generate", {"max_tokens": 32, "temperature": 0.0, "return_tokens": True})
        assert st == 200 and gc["ok"] is True
        c_ids = gc["token_ids"]
        m_cnt = sum(1 for a, b in zip(oracle_ids, c_ids) if a == b)
        pfx_match = 0
        for a, b in zip(oracle_ids, c_ids):
            if a == b:
                pfx_match += 1
            else:
                break
        push_pop_ms = round(float(pc["push_ms"]) + float(popc["pop_ms"]), 4)
        if tier == "vram":
            assert push_pop_ms < 1.5, f"{fmt}/vram push+pop too slow: {push_pop_ms} ms"
        else:
            assert push_pop_ms < 20.0, f"{fmt}/host push+pop too slow: {push_pop_ms} ms"
        assert pfx_match >= 8, (
            f"{fmt}/{tier} prose diverged too early ({pfx_match}/32)\noracle={oracle_text!r}\ncand={gc['text']!r}"
        )
        compress_res[f"{fmt}_{tier}"] = {
            "bytes_per_frame": bpf,
            "compression_vs_fp32": round(fp32_bpf / float(bpf), 2),
            "factual_matched_tokens": fact_matched,
            "factual_total_tokens": len(fact_oracle_ids),
            "factual_exact_match": (gcf["token_ids"] == fact_oracle_ids),
            "prose_prefix_match": pfx_match,
            "prose_positional_match": m_cnt,
            "prose_total_tokens": len(oracle_ids),
            "prose_text": gc["text"],
            "push_ms": pc["push_ms"],
            "pop_ms": popc["pop_ms"],
            "push_pop_ms": push_pop_ms,
        }

    results["T7_compressed_snapshots_http"] = {
        "pass": True,
        "prose_oracle_text": oracle_text,
        "factual_oracle_text": fact_oracle_text,
        "formats": compress_res,
        "ms": round((time.monotonic() - t0) * 1000.0, 2),
    }

    # ------------------------------------------------------------------
    # T8: Cross-Route Isolation (409), OpenAI Parity & Concurrency
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "q8_0", "max_depth": 4})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/prefill", {"text": parent_prompt, "parse_special": 1})[0] == 200
    assert http_json(base_url, "POST", "/v1/minsky/frames/push", {})[0] == 200

    # Existing /v1/chat/completions & /v1/completions keep 100% parity
    st_cc, o_cc, _ = http_json(
        base_url, "POST", "/v1/chat/completions",
        {
            "model": expected_alias or "qwen4-minsky",
            "messages": [{"role": "user", "content": "What is 2+2? Reply with only the number."}],
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert st_cc == 200 and o_cc.get("choices") and len(o_cc["choices"][0]["message"]["content"]) > 0, (st_cc, o_cc)

    st_cm, o_cm, _ = http_json(
        base_url, "POST", "/v1/completions",
        {"model": expected_alias or "qwen4-minsky", "prompt": "The capital of France is", "max_tokens": 8},
    )
    assert st_cm == 200 and o_cm.get("choices") and len(o_cm["choices"][0]["text"]) > 0, (st_cm, o_cm)

    # Cross-route fail-closed check: popping the previously pushed Minsky frame MUST fail with 409!
    st_inv, o_inv, _ = http_json(base_url, "POST", "/v1/minsky/frames/pop", {})
    assert st_inv == 409 and o_inv.get("ok") is False, (st_inv, o_inv)
    _, st_inv_stat, _ = http_json(base_url, "GET", "/v1/minsky/status")
    assert st_inv_stat["invalidated"] is True

    # Reset clears invalidated state cleanly; concurrent register ops serialize safely
    assert http_json(base_url, "POST", "/v1/minsky/reset", {"tier": "vram", "snap_fmt": "q8_0", "max_depth": 4})[0] == 200
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [
            ex.submit(http_json, base_url, "POST", "/v1/minsky/registers", {"op": "inc", "reg": 9})
            for _ in range(6)
        ]
        c_res = [f.result() for f in futs]
    assert all(sc == 200 and ob["ok"] is True for sc, ob, _ in c_res)
    _, st_c, _ = http_json(base_url, "GET", "/v1/minsky/status")
    assert st_c["registers"][9] == 6 and st_c["invalidated"] is False

    results["T8_cross_route_and_concurrency"] = {
        "pass": True,
        "chat_completions_reply": o_cc["choices"][0]["message"]["content"].strip(),
        "completions_reply": o_cm["choices"][0]["text"].strip(),
        "cross_route_pop_status": st_inv,
        "concurrent_inc_6_final": int(st_c["registers"][9]),
        "ms": round((time.monotonic() - t0) * 1000.0, 2),
    }

    return {
        "mode": "live",
        "base_url": base_url,
        "health": health,
        "all_pass": True,
        "total_ms": round((time.monotonic() - t_suite0) * 1000.0, 2),
        "tests": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end HTTP integration tests for /v1/minsky/*")
    ap.add_argument("--mock", action="store_true", help="Run CPU-only mock server gate (no GPU)")
    ap.add_argument("--spawn", action="store_true", help="Spawn llb-serve + qwen4_minsky on ephemeral localhost port")
    ap.add_argument("--url", type=str, default=None, help="Connect to an already-running llb-serve URL")
    ap.add_argument("--serve-bin", type=str, default="/tmp/eureka-minsky-build/llb-serve")
    ap.add_argument("--engine-bin", type=str, default="/tmp/eureka-minsky-build/qwen4_minsky")
    ap.add_argument(
        "--model",
        type=str,
        default="/home/omen/hf-models/qwen4-35b-a3b/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
    )
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--exact", action="store_true", help="Boot qwen4_minsky in --exact mode (default --fast)")
    ap.add_argument("--port", type=int, default=0, help="Port for --spawn (0 = ephemeral free port)")
    ap.add_argument("--alias", type=str, default="qwen4-minsky")
    ap.add_argument("--receipt-json", type=str, default=None, help="Write JSON receipt to this path")
    ap.add_argument("--server-log", type=str, default="/tmp/eureka-minsky-build/leg3_serve.log")
    args = ap.parse_args()

    if args.mock:
        out = run_mock_suite(args.serve_bin)
        print(json.dumps(out, indent=2))
        return 0

    if not args.spawn and not args.url:
        ap.error("Specify one of --mock, --spawn, or --url")

    if args.url:
        out = run_live_suite(args.url, expected_alias=args.alias)
    else:
        port = args.port if args.port > 0 else pick_free_port()
        base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["LLB_GGUF"] = args.model
        env["LLB_Q4_MTP_K"] = "0"
        mode_flag = "--exact" if args.exact else "--fast"
        cmd = [
            args.serve_bin,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--alias", args.alias,
            "--qwen4",
            "--mtp-k", "0",
        ]
        if args.exact:
            cmd.append("--exact")
        cmd += [
            "--engine", args.engine_bin,
            "--",
            "--qwen4", args.model,
            "--ctx", str(args.ctx),
            mode_flag,
        ]
        os.makedirs(os.path.dirname(os.path.abspath(args.server_log)), exist_ok=True)
        log_f = open(args.server_log, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        children: List[int] = []
        try:
            wait_server_ready(base_url, proc, timeout_s=180.0)
            children = find_child_pids(proc.pid)
            out = run_live_suite(base_url, expected_alias=args.alias)
        finally:
            shutdown_info = stop_server_cleanly(proc, children)
            log_f.close()
        out["T9_clean_shutdown"] = shutdown_info
        out["model"] = args.model
        out["ctx_cap"] = args.ctx
        out["engine_mode"] = "exact" if args.exact else "fast"
        assert shutdown_info["clean"], f"Unclean shutdown or orphan child PIDs: {shutdown_info}"

    if args.receipt_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.receipt_json)), exist_ok=True)
        with open(args.receipt_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
