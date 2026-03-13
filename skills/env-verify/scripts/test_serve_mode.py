#!/usr/bin/env python3
"""
Test vLLM serve mode: start server, poll health, send chat completion, verify response.
Run INSIDE the container. Outputs JSON with result.

Usage:
    python3 test_serve_mode.py --model /data/models/Qwen3-0.6B [--tp 1] [--port 8000]

The script starts the server, runs the test, then stops the server before exiting.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import urllib.request


def wait_for_health(port, timeout=120):
    """Poll /health endpoint until server is ready."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            req = urllib.request.Request(f"http://localhost:{port}/health")
            resp = urllib.request.urlopen(req, timeout=5)
            if resp.status == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def send_chat_request(model, port, timeout=60):
    """Send an OpenAI-style chat completion request."""
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
        "max_tokens": 20,
        "temperature": 0.0,
    }).encode()

    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(resp.read().decode())


def main():
    parser = argparse.ArgumentParser(description="vLLM serve mode test")
    parser.add_argument("--model", required=True, help="Model path")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batched-tokens", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    parser.add_argument("--health-timeout", type=int, default=120,
                        help="Seconds to wait for server /health")
    parser.add_argument("--extra-args", default="", help="Extra vllm serve args")
    args = parser.parse_args()

    result = {
        "status": "FAIL",
        "model": args.model,
        "server_started": False,
        "health_ok": False,
        "chat_ok": False,
        "chat_response": None,
        "error": None,
        "traceback": None,
    }

    server_proc = None

    try:
        # Build serve command
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", args.model,
            "--tensor-parallel-size", str(args.tp),
            "--max-num-batched-tokens", str(args.max_batched_tokens),
            "--max-num-seqs", str(args.max_num_seqs),
            "--port", str(args.port),
        ]
        if args.trust_remote_code:
            cmd.append("--trust-remote-code")
        if args.extra_args:
            cmd.extend(args.extra_args.split())

        # Start server
        server_proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        result["server_started"] = True

        # Wait for health
        if wait_for_health(args.port, timeout=args.health_timeout):
            result["health_ok"] = True
        else:
            result["error"] = f"Server did not become healthy within {args.health_timeout}s"
            return 1

        # Send chat request
        resp = send_chat_request(args.model, args.port)
        content = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
        result["chat_ok"] = bool(content)
        result["chat_response"] = content
        result["status"] = "PASS" if result["chat_ok"] else "FAIL"

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
    finally:
        # Stop server
        if server_proc and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait()

    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
