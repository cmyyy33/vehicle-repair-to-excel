"""End-to-end pure-CPU benchmark: PP-OCRv5 + layout + llama-server (Qwen3-0.6B Q4_K_M, 4 threads)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

import requests
from ocr_layout import run_ocr_pipeline
from schema import COMPACT_JSON_SCHEMA, SYSTEM_PROMPT, compact_to_full


def wait_ready(url: str, timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(f"{url}/health", timeout=1.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("llama-server did not become ready in time")


def main() -> None:
    server_exe = ROOT / "tools" / "llama_cpu" / "llama-server.exe"
    gguf_path = ROOT / "models" / "gguf" / "base_qwen3_0.6b_q4_k_m.gguf"
    port = 18788
    url = f"http://127.0.0.1:{port}"

    # Limit to 4 threads (-t 4) to simulate an ordinary worker office PC
    proc = subprocess.Popen(
        [
            str(server_exe),
            "-m", str(gguf_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", "2048",
            "-t", "4",
            "--jinja",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        t_boot0 = time.time()
        wait_ready(url)
        print(f"llama-server ready in {time.time() - t_boot0:.2f}s (4 CPU threads)")

        for sample_name in ("sample1_zhengchang.jpg", "sample2_dongrui.jpg"):
            img_path = ROOT / "data" / "samples" / sample_name
            t0 = time.time()
            ocr = run_ocr_pipeline(img_path.read_bytes(), prefer_v5=True, model_dir=str(ROOT / "models" / "ocr"))
            t_ocr = time.time() - t0

            t1 = time.time()
            resp = requests.post(
                f"{url}/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": ocr["layout_text"]},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 700,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {"type": "json_object", "schema": COMPACT_JSON_SCHEMA},
                },
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            t_llm = time.time() - t1
            usage = data.get("usage") or {}
            compact = json.loads(data["choices"][0]["message"]["content"])
            parsed = compact_to_full(compact, raw_ocr_text=ocr["layout_text"])
            print(
                f"\n=== {sample_name} ===\n"
                f"OCR: {t_ocr:.2f}s | LLM(4t CPU, untuned base): {t_llm:.2f}s | "
                f"tokens: prompt={usage.get('prompt_tokens')}, comp={usage.get('completion_tokens')}\n"
                f"plate={parsed['fields']['车牌号']['value']} | date={parsed['fields']['维修日期']['value']} | "
                f"total={parsed['fields']['维修总金额']['value']} | "
                f"labor={len(parsed['labor'])} | parts={len(parsed['parts'])} | "
                f"checks_ok={parsed['checks']['ok']}"
            )
            if parsed["checks"]["warnings"]:
                print("warnings:", parsed["checks"]["warnings"])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
