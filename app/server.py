"""Local-only HTTP server for the offline vehicle-repair-order converter.

- Serves the static UI from app/web.
- POST /api/ocr     : raw image bytes -> structured fields + items + checks
- POST /api/export  : JSON orders -> SRM-format xlsx bytes
- GET/POST /api/settings : persisted settings in app/config.json
Runs on 127.0.0.1 only and opens the default browser on startup.
"""
import json
import os
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
LOG_DIR = os.path.join(APP_DIR, "logs")
MAX_BODY = 40 * 1024 * 1024
PORT_START = 8765
PORT_TRIES = 20
VERSION = "2.0"

DEFAULT_CONFIG = {
    "维修类型默认": "维修",
    "配件单位默认": "",
    "max_batch": 200,
}

_ocr_lock = threading.Lock()


def log(message):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(LOG_DIR, "app.log"), "a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}] {message}\n")
    except Exception:  # noqa: BLE001
        pass


def load_config():
    config = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                config.update({k: v for k, v in data.items() if k in DEFAULT_CONFIG and v is not None})
        except Exception as exc:  # noqa: BLE001
            log(f"config load failed: {exc}")
    return config


def save_config(config):
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, CONFIG_PATH)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"RepairOrderConverter/{VERSION}"

    # ------------------------------------------------------------- helpers
    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body, content_type, extra_headers=None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def read_body(self, max_size=MAX_BODY):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > max_size:
            raise ValueError("请求内容过大")
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def serve_file(self, rel_path):
        rel_path = urllib.parse.unquote(rel_path).lstrip("/")
        if not rel_path:
            rel_path = "index.html"
        full = os.path.normpath(os.path.join(WEB_DIR, rel_path))
        if not full.startswith(os.path.normpath(WEB_DIR)):
            self.send_json({"ok": False, "error": "路径非法"}, 403)
            return
        if not os.path.isfile(full):
            if not os.path.splitext(full)[1]:
                full = os.path.join(WEB_DIR, "index.html")
            if not os.path.isfile(full):
                self.send_json({"ok": False, "error": "页面不存在"}, 404)
                return
        ext = os.path.splitext(full)[1].lower()
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
            ".woff2": "font/woff2",
        }.get(ext, "application/octet-stream")
        with open(full, "rb") as fh:
            body = fh.read()
        self.send_bytes(body, content_type)

    # ------------------------------------------------------------- routing
    def do_GET(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/health":
                import llm_client

                st = llm_client.get_status()
                engine = "qwen3_0.6b" if st["available"] else "rapidocr"
                self.send_json({
                    "ok": True,
                    "version": VERSION,
                    "engine": engine,
                    "llm_ready": st["ready"],
                    "llm_error": st["error"],
                })
            elif path == "/api/settings":
                self.send_json({"ok": True, "settings": load_config()})
            elif path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif path.startswith("/api/"):
                self.send_json({"ok": False, "error": "未知接口"}, 404)
            else:
                self.serve_file(path)
        except Exception as exc:  # noqa: BLE001
            log("GET failed: " + traceback.format_exc())
            self.send_json({"ok": False, "error": str(exc)}, 500)

    def do_POST(self):  # noqa: N802
        from validation import OrderValidationError

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/settings":
                body = self.read_body(2 * 1024 * 1024)
                patch = json.loads(body.decode("utf-8") or "{}")
                config = load_config()
                if isinstance(patch, dict):
                    for key, value in patch.items():
                        if key in DEFAULT_CONFIG or key in config:
                            if isinstance(value, str):
                                value = value.strip()
                            config[key] = value
                    save_config(config)
                self.send_json({"ok": True, "settings": config})
            elif path == "/api/ocr":
                query = urllib.parse.parse_qs(parsed.query)
                name = (query.get("name") or ["photo.jpg"])[0]
                body = self.read_body()
                if not body:
                    self.send_json({"ok": False, "error": "没有收到图片数据"}, 400)
                    return
                started = time.time()
                with _ocr_lock:
                    from extract import extract_document  # local import keeps startup fast

                    result = extract_document(body)
                payload = {"ok": True, "file": name, **result}
                payload["elapsed"] = round(time.time() - started, 2)
                log(f"ocr ok file={name} engine={result.get('engine')} rows={len(result['labor']) + len(result['parts'])} "
                    f"passes={result.get('passes')} elapsed={payload['elapsed']}s fallback={result.get('fallback_reason', '')}")
                self.send_json(payload)
            elif path == "/api/export":
                body = self.read_body(20 * 1024 * 1024)
                payload = json.loads(body.decode("utf-8") or "{}")
                orders = payload.get("orders") if isinstance(payload, dict) else None
                if not isinstance(orders, list) or not orders:
                    raise OrderValidationError("没有可导出的单据")
                settings = payload.get("settings") or {}
                from srm_export import build_workbook, export_name  # local import

                data, row_count = build_workbook(orders, settings)
                filename = export_name(len(orders))
                log(f"export ok orders={len(orders)} rows={row_count} file={filename}")
                quoted = urllib.parse.quote(filename)
                self.send_bytes(
                    data,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    {
                        "Content-Disposition": f"attachment; filename*=UTF-8''{quoted}",
                        "X-Row-Count": str(row_count),
                        "X-Order-Count": str(len(orders)),
                    },
                )
            else:
                self.send_json({"ok": False, "error": "未知接口"}, 404)
        except OrderValidationError as exc:
            self.send_json({"ok": False, "error": str(exc)}, 422)
        except Exception as exc:  # noqa: BLE001
            log("POST failed: " + traceback.format_exc())
            self.send_json({"ok": False, "error": str(exc)}, 500)

    def log_message(self, fmt, *args):  # keep console quiet; file log only
        log("http " + (fmt % args))


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def existing_instance():
    for port in range(PORT_START, PORT_START + PORT_TRIES):
        if not port_in_use(port):
            continue
        try:
            import urllib.request

            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=1) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("ok") and data.get("version") == VERSION:
                return port
        except Exception:  # noqa: BLE001
            continue
    return None


def start(port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True

    def open_browser():
        time.sleep(0.8)
        url = f"http://127.0.0.1:{port}/"
        log(f"open browser {url}")
        if os.environ.get("REPAIR_NO_BROWSER") == "1":
            return
        try:
            webbrowser.open(url)
        except Exception as exc:  # noqa: BLE001
            log(f"open browser failed: {exc}")

    threading.Thread(target=open_browser, daemon=True).start()
    try:
        import llm_client

        threading.Thread(target=llm_client.warmup, daemon=True).start()
    except Exception:  # noqa: BLE001
        pass
    log(f"listening on http://127.0.0.1:{port}/")
    print(f"listening on http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    finally:
        try:
            import llm_client

            llm_client.shutdown()
        except Exception:  # noqa: BLE001
            pass


def main():
    try:
        sys.path.insert(0, APP_DIR)
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import openpyxl  # noqa: F401
        try:
            from rapidocr import RapidOCR  # noqa: F401
        except ImportError:
            from rapidocr_onnxruntime import RapidOCR  # noqa: F401

        config = load_config()
        save_config(config)
        existing = existing_instance()
        if existing:
            log(f"existing instance on {existing}; opening browser only")
            webbrowser.open(f"http://127.0.0.1:{existing}/")
            return
        for attempt in range(PORT_TRIES):
            port = PORT_START + attempt
            if port_in_use(port):
                continue
            try:
                start(port)
                return
            except OSError:
                continue
        raise RuntimeError("端口都被占用，无法启动本地服务")
    except Exception:  # noqa: BLE001
        os.makedirs(LOG_DIR, exist_ok=True)
        detail = traceback.format_exc()
        log("startup failed: " + detail)
        path = os.path.join(LOG_DIR, "启动失败.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("程序启动失败，请把本文件发给技术人员：\n\n" + detail)
        if os.environ.get("REPAIR_NO_BROWSER") != "1":
            try:
                os.startfile(path)  # noqa: S606
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
