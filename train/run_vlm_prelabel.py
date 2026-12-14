"""Launch local Qwen3-VL-4B-Instruct via Vulkan llama-server on RTX 5060 and run prelabeling."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def wait_ready(url: str, proc: subprocess.Popen, log_path: Path, timeout: float = 90.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.exists() else ""
            raise RuntimeError(f"llama-server exited early (code={proc.returncode}):\n{tail}")
        try:
            r = requests.get(f"{url}/health", timeout=1.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError(f"llama-server timed out after {timeout}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "labeled"))
    parser.add_argument("--port", type=int, default=18789)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    server_exe = ROOT / "tools" / "llama_gpu" / "llama-server.exe"
    model_gguf = ROOT / "models" / "teacher" / "Qwen3-VL-4B" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
    mmproj_gguf = ROOT / "models" / "teacher" / "Qwen3-VL-4B" / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"

    for p in (server_exe, model_gguf, mmproj_gguf):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    log_path = ROOT / "tools" / "llama_vlm_server.log"
    url = f"http://127.0.0.1:{args.port}"
    log_fh = log_path.open("w", encoding="utf-8")
    t_boot = time.time()
    proc = subprocess.Popen(
        [
            str(server_exe),
            "-m", str(model_gguf),
            "--mmproj", str(mmproj_gguf),
            "-ngl", "99",
            "-c", str(args.ctx),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--jinja",
        ],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_ready(url, proc, log_path)
        print(f"Qwen3-VL-4B Vulkan llama-server ready in {time.time() - t_boot:.2f}s at {url}")

        cmd = [
            sys.executable,
            str(ROOT / "train" / "prelabel.py"),
            "run",
            "--raw-dir", args.raw_dir,
            "--out-dir", args.out_dir,
            "--teacher-url", url,
            "--teacher-vision",
            "--ocr-model-dir", str(ROOT / "models" / "ocr"),
        ]
        if args.overwrite:
            cmd.append("--overwrite")
        subprocess.run(cmd, check=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fh.close()


if __name__ == "__main__":
    main()
