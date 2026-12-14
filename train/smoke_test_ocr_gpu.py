"""Smoke test: RTX 5060 BF16 CUDA kernel + PP-OCRv5 + red-stamp suppression + layout serialization."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

import torch
from ocr_layout import run_ocr_pipeline


def main() -> None:
    print("=== 1. PyTorch + RTX 5060 (sm_120) BF16 GPU Test ===")
    print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())
    assert torch.cuda.is_available(), "CUDA not available!"
    dev = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    y = (x @ x.T).sum().item()
    print(f"Device: {dev} | compute_capability: sm_{cap[0]}{cap[1]} | bf16 matmul ok: {y:.1f}")

    print("\n=== 2. PP-OCRv5 + Red-Stamp Suppression + Adaptive Layout Test ===")
    samples_dir = ROOT / "data" / "samples"
    for name in ("sample1_zhengchang.jpg", "sample2_dongrui.jpg"):
        p = samples_dir / name
        if not p.is_file():
            continue
        t0 = time.time()
        res = run_ocr_pipeline(p.read_bytes(), prefer_v5=True)
        dt = time.time() - t0
        print(f"\n--- {name} | backend={res['backend']} | skew={res['skew_deg']}deg | rows={len(res['rows'])} | {dt:.2f}s ---")
        print(res["layout_text"])


if __name__ == "__main__":
    main()
