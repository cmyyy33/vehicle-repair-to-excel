"""Export a merged HuggingFace Qwen3-0.6B model to Q4_K_M GGUF for offline ZIP distribution."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(ROOT / "models" / "merged_qwen3_0.6b"))
    parser.add_argument("--out-gguf", default=str(ROOT / "models" / "gguf" / "repair_qwen3_0.6b_q4_k_m.gguf"))
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--convert-script", default=str(ROOT / "tools" / "llama_convert" / "convert_hf_to_gguf.py"))
    parser.add_argument("--quantize-exe", default=str(ROOT / "tools" / "llama_cpu" / "llama-quantize.exe"))
    args = parser.parse_args()

    out_path = Path(args.out_gguf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f16_path = out_path.with_name(out_path.stem + "_f16.gguf")

    if not Path(args.convert_script).is_file():
        raise FileNotFoundError(f"Missing convert_hf_to_gguf.py at {args.convert_script}")
    if not Path(args.quantize_exe).is_file():
        raise FileNotFoundError(f"Missing llama-quantize.exe at {args.quantize_exe}")

    print(f"[1/2] Converting {args.model_dir} -> {f16_path} ...")
    subprocess.run(
        [sys.executable, args.convert_script, args.model_dir, "--outtype", "f16", "--outfile", str(f16_path)],
        check=True,
    )

    print(f"[2/2] Quantizing -> {out_path} ({args.quant}) ...")
    subprocess.run(
        [args.quantize_exe, str(f16_path), str(out_path), args.quant],
        check=True,
    )

    # Remove bulky F16 intermediate file after successful quantization
    if out_path.is_file() and out_path.stat().st_size > 100_000_000:
        f16_path.unlink(missing_ok=True)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Export complete: {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
