#!/usr/bin/env python3
"""End-to-end integration test for the Eureka Platform:
- Unified `eureka` CLI (doctor, models, config, cli -p, creative)
- Unified `eureka serve` daemon (Web UI, OpenAI, Responses, Anthropic, Decision, Creative, VRAM Broker, Idle Auto-Unload)
- Native Linux `eureka-tray --check` daemon handshake
- Editorial Website (`web/`) route + link integrity + `install.sh --dry-run`
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_req(url: str, method: str = "GET", body=None, timeout: float = 10.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eureka", required=True)
    ap.add_argument("--tray", required=True)
    ap.add_argument("--web", required=True)
    args = ap.parse_args()

    # 1. CLI offline commands
    print("[1/6] Checking eureka CLI commands...")
    for cmd in [
        [args.eureka, "--version"],
        [args.eureka, "doctor", "--json"],
        [args.eureka, "models", "list", "--json"],
        [args.eureka, "models", "recommend"],
        [args.eureka, "config", "show"],
    ]:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if "--json" in cmd:
            json.loads(res.stdout)
    print("  PASS: CLI commands & JSON schemas valid")

    # 2. Live daemon with 3s idle timeout + mock engine
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    print(f"[2/6] Launching `eureka serve --port {port} --idle-timeout 3 --mock-engine`...")
    proc = subprocess.Popen(
        [args.eureka, "serve", "--port", str(port), "--idle-timeout", "3", "--mock-engine"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(40):
            try:
                st, _, _ = http_req(f"{base}/health")
                if st == 200:
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("daemon failed to become healthy")

        # Embedded Web UI
        st, ct, html = http_req(f"{base}/")
        assert st == 200 and "text/html" in ct and "Eureka" in html, "embedded webui failed"
        st, _, cat_raw = http_req(f"{base}/v1/eureka/catalog")
        cat = json.loads(cat_raw)
        assert st == 200 and len(cat["models"]) >= 15, f"expected >=15 models, got {len(cat['models'])}"

        # 3. Protocol matrix: OpenAI Chat (JSON + SSE), Responses, Anthropic (JSON + SSE), Decision
        print("[3/6] Verifying OpenAI, Responses, Anthropic, and Decision APIs...")
        st, _, body = http_req(
            f"{base}/v1/chat/completions",
            "POST",
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello Eureka"}]},
        )
        oai = json.loads(body)
        assert st == 200 and "Eureka Engine" in oai["choices"][0]["message"]["content"]

        st, ct, sse = http_req(
            f"{base}/v1/chat/completions",
            "POST",
            {"model": "qwen4-35b-a3b", "stream": True, "messages": [{"role": "user", "content": "Stream test"}]},
        )
        assert st == 200 and "text/event-stream" in ct and "data: [DONE]" in sse

        # OpenAI Responses API (Codex CLI)
        st, _, body = http_req(
            f"{base}/v1/responses",
            "POST",
            {"model": "qwen4-35b-a3b", "input": "Codex test"},
        )
        resp_api = json.loads(body)
        assert st == 200 and resp_api["object"] == "response" and "Eureka Engine" in resp_api["output_text"]

        # Anthropic Messages API (Claude Code) — JSON + SSE
        st, _, body = http_req(
            f"{base}/v1/messages",
            "POST",
            {
                "model": "qwen4-35b-a3b",
                "max_tokens": 128,
                "system": "Be concise.",
                "messages": [{"role": "user", "content": "Claude Code test"}],
            },
        )
        ant = json.loads(body)
        assert st == 200 and ant["type"] == "message" and ant["stop_reason"] == "end_turn"

        st, ct, ant_sse = http_req(
            f"{base}/v1/messages",
            "POST",
            {
                "model": "qwen4-35b-a3b",
                "max_tokens": 128,
                "stream": True,
                "messages": [{"role": "user", "content": "Claude stream"}],
            },
        )
        assert st == 200 and "event: message_start" in ant_sse and "event: message_stop" in ant_sse

        # Decision Models API (/v1/systemone)
        st, _, body = http_req(
            f"{base}/v1/systemone",
            "POST",
            {
                "state": "The export button fails with error 503. Report due in one hour. Please contact me.",
                "questions": {
                    "team": {
                        "type": "choice",
                        "criteria": {
                            "accounts": "Billing and subscriptions",
                            "technical": "Software errors and failed operations",
                        },
                    },
                    "priority": {
                        "type": "score",
                        "criteria": ["No deadline", "Within a week", "Within a day", "Within an hour"],
                    },
                    "contact": {"type": "noul", "instructions": "Does the user ask for contact?"},
                },
            },
        )
        dec = json.loads(body)
        assert st == 200 and dec["answers"]["team"]["choice"] == "technical"
        assert dec["answers"]["contact"]["answer"] is True

        # 4. Creative Studio + VRAM Broker eviction + CLI wrappers + Tray check
        print("[4/6] Verifying Creative Studio (Image/Video/3D/Music), VRAM broker, CLI & Tray...")
        st_before = json.loads(http_req(f"{base}/v1/eureka/status")[2])
        assert st_before["llm"]["loaded"] is True

        for route, key in [
            ("/v1/images/generations", "data"),
            ("/v1/videos/generations", "url"),
            ("/v1/3d/generations", "url"),
            ("/v1/audio/music", "url"),
        ]:
            st, _, body = http_req(f"{base}{route}", "POST", {"prompt": "test prompt"})
            j = json.loads(body)
            assert st == 200 and key in j, f"{route} failed: {body}"

        # On 24 GB RTX 3090 (<48 GB), Creative Studio should have cleanly evicted LLM
        st_after_cre = json.loads(http_req(f"{base}/v1/eureka/status")[2])
        assert st_after_cre["creative"]["loaded"] is True
        if st_after_cre["hardware"]["effective_memory_gb"] < 48.0:
            assert st_after_cre["llm"]["loaded"] is False, "VRAM broker should evict LLM when Creative loads on <48GB GPU"

        # Single-shot CLI chat + Creative CLI
        cli_out = subprocess.run(
            [args.eureka, "cli", "--port", str(port), "-m", "qwen4-35b-a3b", "-p", "CLI ping"],
            capture_output=True, text=True, check=True,
        )
        assert "Eureka Engine" in cli_out.stdout

        cre_out = subprocess.run(
            [args.eureka, "creative", "image", "ceramic cup", "--model", "flux2", "--port", str(port)],
            capture_output=True, text=True, check=True,
        )
        assert "mock_image.png" in cre_out.stdout

        # Native Linux tray client handshake
        tray_out = subprocess.run(
            [args.tray, "--url", base, "--check"],
            capture_output=True, text=True, check=True,
        )
        assert "eureka-tray ok" in tray_out.stdout
        print(f"  PASS: {tray_out.stdout.strip()}")

        # 5. Idle Auto-Unload verification (wait 5s > 3s idle timeout + 2s poll tick)
        print("[5/6] Waiting for automatic idle VRAM unload...")
        time.sleep(5.5)
        st_idle = json.loads(http_req(f"{base}/v1/eureka/status")[2])
        assert st_idle["llm"]["loaded"] is False, f"LLM did not idle-unload: {st_idle}"
        assert st_idle["creative"]["loaded"] is False, f"Creative did not idle-unload: {st_idle}"
        assert st_idle["unload_count"] >= 1
        print(f"  PASS: Auto-unloaded idle engines cleanly (unload_count={st_idle['unload_count']})")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    # 6. Website integrity & installer dry-run
    print("[6/6] Checking website files, relative links, and installer --dry-run...")
    required = [
        "index.html", "models.html", "docs.html", "studio.html",
        "site.css", "site.js", "style.css", "app.js",
        "install.sh", "install.ps1", "favicon.svg",
        "runtime/session.js", "runtime/tok.wasm",
    ]
    for rel in required:
        full = os.path.join(args.web, rel)
        assert os.path.isfile(full), f"missing web asset: {full}"

    for page in ("index.html", "models.html", "docs.html", "studio.html"):
        raw = open(os.path.join(args.web, page), encoding="utf-8").read()
        for ref in re.findall(r'(?:href|src)="(\./[^"#?]+)', raw):
            target = os.path.normpath(os.path.join(args.web, ref))
            assert os.path.exists(target), f"broken relative link {ref} in {page}"

    dry = subprocess.run(
        ["sh", os.path.join(args.web, "install.sh"), "--dry-run"],
        capture_output=True, text=True, check=True,
    )
    assert "dry-run ok" in dry.stdout
    print("  PASS: All web pages, assets, relative links, and install.sh --dry-run verified!")
    print("\nALL EUREKA PLATFORM INTEGRATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
