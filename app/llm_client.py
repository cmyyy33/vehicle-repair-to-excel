"""Local llama-server lifecycle and Qwen3-0.6B extraction client (stdlib only)."""
from __future__ import annotations

import atexit
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from schema import SYSTEM_PROMPT, _num_grounded, compact_to_full

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
GGUF_REL = os.path.join("models", "gguf", "repair_qwen3_0.6b_q4_k_m.gguf")
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_port: int | None = None
_log_fh = None
_last_fail_ts: float = 0.0
_last_error: str = ""


def _resolve_server_exe() -> str | None:
    candidates = [
        os.path.join(ROOT_DIR, "runtime", "llama", "llama-server.exe"),
        os.path.join(ROOT_DIR, "tools", "llama_cpu", "llama-server.exe"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _resolve_gguf() -> str | None:
    p = os.path.join(ROOT_DIR, GGUF_REL)
    return p if os.path.isfile(p) else None


def is_available() -> bool:
    return bool(_resolve_server_exe() and _resolve_gguf())


def get_status() -> dict[str, Any]:
    return {
        "available": is_available(),
        "ready": bool(_proc is not None and _proc.poll() is None and _port is not None),
        "error": _last_error,
    }


def _find_free_port(start: int = 8788, count: int = 20) -> int:
    for p in range(start, start + count):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("没有可用端口启动本地推理引擎")


def _wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 60.0) -> bool:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with _NO_PROXY_OPENER.open(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.15)
    return False


def _ensure_server() -> int:
    global _proc, _port, _log_fh, _last_fail_ts, _last_error
    with _lock:
        if _proc is not None and _proc.poll() is None and _port is not None:
            return _port
        if _last_fail_ts and (time.time() - _last_fail_ts < 60.0):
            raise RuntimeError(_last_error or "本地推理引擎启动失败（60秒冷却中）")

        exe = _resolve_server_exe()
        gguf = _resolve_gguf()
        if not exe or not gguf:
            raise FileNotFoundError("未找到离线推理引擎或模型文件")

        port = _find_free_port()
        threads = min(6, max(2, (os.cpu_count() or 4) // 2))
        log_dir = os.path.join(APP_DIR, "logs")
        os.makedirs(log_dir, exist_ok=True)
        if _log_fh is not None:
            try:
                _log_fh.close()
            except Exception:
                pass
        _log_fh = open(os.path.join(log_dir, "llama_server.log"), "a", encoding="utf-8")

        env = os.environ.copy()
        extra_paths = [os.path.dirname(exe), os.path.join(ROOT_DIR, "runtime", "python")]
        env["PATH"] = os.pathsep.join([p for p in extra_paths if os.path.isdir(p)] + [env.get("PATH", "")])

        try:
            model_arg = os.path.relpath(gguf, os.path.dirname(exe))
        except ValueError:
            model_arg = gguf

        cmd = [
            exe,
            "-m", model_arg,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--ctx-size", "4096",
            "--threads", str(threads),
            "--threads-batch", str(threads),
        ]
        creationflags = 0x08000000 if os.name == "nt" else 0
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=os.path.dirname(exe),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=_log_fh,
                stderr=_log_fh,
                creationflags=creationflags,
            )
        except Exception as exc:
            _last_fail_ts = time.time()
            _last_error = f"本地推理引擎拉起失败: {exc}"
            _log_fh.write(f"[llm_client] {_last_error}\n")
            _log_fh.flush()
            raise RuntimeError(_last_error) from exc

        if not _wait_ready(port, proc):
            rc = proc.poll()
            try:
                proc.kill()
            except Exception:
                pass
            _last_fail_ts = time.time()
            _last_error = f"本地推理引擎启动超时或退出 (exit={rc})"
            _log_fh.write(f"[llm_client] {_last_error}\n")
            _log_fh.flush()
            raise RuntimeError(_last_error)

        _last_fail_ts = 0.0
        _last_error = ""
        _proc = proc
        _port = port
        return port


def warmup() -> bool:
    if not is_available():
        return False
    try:
        _ensure_server()
        return True
    except Exception:
        return False


def shutdown() -> None:
    global _proc, _port, _log_fh
    with _lock:
        if _proc is not None:
            try:
                if _proc.poll() is None:
                    _proc.terminate()
                    _proc.wait(timeout=3.0)
            except Exception:
                try:
                    _proc.kill()
                except Exception:
                    pass
            _proc = None
        _port = None
        if _log_fh is not None:
            try:
                _log_fh.close()
            except Exception:
                pass
            _log_fh = None


atexit.register(shutdown)


def _post_chat(port: int, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
    payload = json.dumps({
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _NO_PROXY_OPENER.open(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def _parse_json_reply(content: str) -> dict[str, Any]:
    try:
        obj = json.loads(content)
        return obj if isinstance(obj, dict) else {"lab": [], "prt": []}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {"lab": [], "prt": []}
            except json.JSONDecodeError:
                pass
        return {"lab": [], "prt": []}


def extract_compact(layout_text: str) -> tuple[dict[str, Any], int]:
    """Run Qwen3-0.6B extraction with 1-shot guarded arithmetic self-repair retry."""
    port = _ensure_server()
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": layout_text},
    ]
    content1 = _post_chat(port, msgs, temperature=0.0)
    res = compact_to_full(_parse_json_reply(content1), raw_ocr_text=layout_text)
    passes = 1

    if not res["checks"]["ok"] and res["checks"]["warnings"]:
        raw_clean = re.sub(r"[,\s]", "", layout_text or "")
        tot1 = res["fields"]["维修总金额"]["value"]
        tot1_grounded = tot1 is not None and (not raw_clean or _num_grounded(tot1, raw_clean))
        warn_text = "\n".join(f"- {w}" for w in res["checks"]["warnings"])
        retry_msgs = msgs + [
            {"role": "assistant", "content": content1},
            {
                "role": "user",
                "content": (
                    "以上结果存在核对问题，请重查OCR原文（是否漏行、双栏漏一边、串列、"
                    "折扣实收或非零其他费用未并入配件；禁止修改单据原印维修总金额），修正后输出完整JSON：\n"
                    + warn_text
                ),
            },
        ]
        try:
            content2 = _post_chat(port, retry_msgs, temperature=0.15)
            passes = 2
            cand2 = compact_to_full(_parse_json_reply(content2), raw_ocr_text=layout_text)
            tot2 = cand2["fields"]["维修总金额"]["value"]
            tot_changed = tot1_grounded and (tot2 is None or abs(float(tot2) - float(tot1)) > 0.05)
            n1 = len(res["labor"]) + len(res["parts"])
            n2 = len(cand2["labor"]) + len(cand2["parts"])
            if (not tot_changed) and (
                cand2["checks"]["ok"]
                or (len(cand2["checks"]["warnings"]) < len(res["checks"]["warnings"]) and n2 >= max(1, n1 - 1))
            ):
                res = cand2
        except Exception:
            pass

    return res, passes
