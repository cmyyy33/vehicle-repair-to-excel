"""Lightweight local web UI for fast human verification of pre-labeled repair orders.

Usage:
  python train/label_ui.py --labeled-dir data/labeled --port 8799
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from schema import FIELD_NAMES, compact_to_full, full_to_compact

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>维修单数据核对工具</title>
<style>
  * { box-sizing: border-box; font-family: "Microsoft YaHei", sans-serif; }
  body { margin: 0; height: 100vh; display: flex; flex-direction: column; background: #f4f6f9; color: #1f2937; }
  header { height: 48px; background: #1e293b; color: #fff; display: flex; align-items: center; padding: 0 16px; gap: 12px; }
  header .title { font-weight: 700; font-size: 15px; }
  header .stat { font-size: 13px; color: #cbd5e1; margin-right: auto; }
  header button { padding: 6px 12px; border: none; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 600; }
  .btn-save { background: #10b981; color: #fff; }
  .btn-nav { background: #334155; color: #fff; }
  .main { flex: 1; display: flex; overflow: hidden; }
  .sidebar { width: 220px; background: #fff; border-right: 1px solid #e2e8f0; overflow-y: auto; padding: 8px; }
  .item { padding: 7px 8px; border-radius: 6px; cursor: pointer; font-size: 12px; margin-bottom: 4px; display: flex; justify-content: space-between; align-items: center; }
  .item:hover { background: #f1f5f9; }
  .item.active { background: #dbeafe; font-weight: 600; }
  .badge { font-size: 11px; padding: 1px 6px; border-radius: 99px; white-space: nowrap; }
  .b-ok { background: #d1fae5; color: #065f46; }
  .b-high { background: #dbeafe; color: #1e40af; }
  .b-todo { background: #fef3c7; color: #92400e; }
  .b-err { background: #fee2e2; color: #991b1b; }
  .viewer { flex: 1; background: #0f172a; overflow: auto; display: flex; align-items: flex-start; justify-content: center; padding: 12px; position: relative; }
  .viewer img { max-width: 100%; transform-origin: top center; transition: transform 0.1s; cursor: zoom-in; }
  .editor { width: 540px; background: #fff; border-left: 1px solid #e2e8f0; overflow-y: auto; padding: 12px 14px; }
  .warn-box { padding: 8px 10px; border-radius: 6px; font-size: 12px; margin-bottom: 10px; }
  .warn-ok { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
  .warn-err { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 10px; margin-bottom: 12px; }
  .field label { display: block; font-size: 11px; color: #64748b; margin-bottom: 2px; }
  .field input { width: 100%; padding: 4px 6px; border: 1px solid #cbd5e1; border-radius: 4px; font-size: 12px; }
  h3 { font-size: 13px; margin: 10px 0 6px; display: flex; justify-content: space-between; align-items: center; }
  table { width: 100%; border-collapse: collapse; margin-bottom: 10px; font-size: 12px; }
  th, td { border: 1px solid #e2e8f0; padding: 3px; }
  th { background: #f8fafc; font-weight: 600; }
  td input { width: 100%; border: none; outline: none; font-size: 12px; padding: 2px; }
  .btn-mini { font-size: 11px; padding: 2px 7px; border-radius: 4px; border: 1px solid #cbd5e1; background: #fff; cursor: pointer; }
  .btn-del { color: #dc2626; border: none; background: transparent; cursor: pointer; font-weight: bold; }
</style>
</head>
<body>
<header>
  <span class="title">维修单训练数据核对</span>
  <span class="stat" id="stat">加载中...</span>
  <button class="btn-nav" onclick="step(-1)">上一张</button>
  <button class="btn-nav" onclick="step(1)">下一张</button>
  <button class="btn-save" onclick="saveCurrent(true)">确认无误并下一张 (Ctrl+Enter)</button>
</header>
<div class="main">
  <div class="sidebar" id="sidebar"></div>
  <div class="viewer" id="viewer"><img id="photo" onclick="toggleZoom()"></div>
  <div class="editor">
    <div id="checkBox" class="warn-box warn-ok"></div>
    <div class="grid" id="fieldsGrid"></div>
    <h3>工时明细 <button class="btn-mini" onclick="addRow('labor')">+ 加一行</button></h3>
    <table id="laborTbl"><thead><tr><th>名称</th><th style="width:52px">数量</th><th style="width:62px">单价</th><th style="width:68px">金额</th><th style="width:24px"></th></tr></thead><tbody></tbody></table>
    <h3>配件明细 <button class="btn-mini" onclick="addRow('parts')">+ 加一行</button></h3>
    <table id="partsTbl"><thead><tr><th>名称</th><th style="width:42px">单位</th><th style="width:48px">数量</th><th style="width:62px">单价</th><th style="width:68px">金额</th><th style="width:24px"></th></tr></thead><tbody></tbody></table>
  </div>
</div>
<script>
const FIELDS = __FIELDS__;
let list = [], curIdx = 0, curRec = null, zoomed = false;

async function init() {
  const res = await fetch('/api/list');
  list = await res.json();
  renderSidebar();
  const firstTodo = list.findIndex(x => !x.verified);
  if (list.length) load(firstTodo >= 0 ? firstTodo : 0);
}

function tierBadge(x) {
  if (x.verified) return ['b-ok', '已核'];
  if (x.qa_tier === 'need_review') return ['b-err', '待修'];
  if (x.qa_tier === 'auto_high') return ['b-high', '双通'];
  return ['b-todo', '待抽'];
}

function renderSidebar() {
  const done = list.filter(x => x.verified).length;
  const needRev = list.filter(x => !x.verified && x.qa_tier === 'need_review').length;
  document.getElementById('stat').textContent = `已核对 ${done} / ${list.length} · 待修 ${needRev}`;
  document.getElementById('sidebar').innerHTML = list.map((x, i) => {
    const [cls, txt] = tierBadge(x);
    return `
    <div class="item ${i===curIdx?'active':''}" onclick="load(${i})">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:140px" title="${x.name}">${x.name}</span>
      <span class="badge ${cls}">${txt}</span>
    </div>`;
  }).join('');
}

async function load(i) {
  if (i < 0 || i >= list.length) return;
  curIdx = i; zoomed = false;
  document.getElementById('photo').style.transform = 'scale(1)';
  renderSidebar();
  const res = await fetch('/api/item?file=' + encodeURIComponent(list[i].file));
  curRec = await res.json();
  document.getElementById('photo').src = '/api/image?file=' + encodeURIComponent(list[i].file) + '&t=' + Date.now();
  renderEditor();
}

function toggleZoom() {
  zoomed = !zoomed;
  document.getElementById('photo').style.transform = zoomed ? 'scale(1.8)' : 'scale(1)';
}

function renderEditor() {
  const f = (curRec.label && curRec.label.fields) || {};
  document.getElementById('fieldsGrid').innerHTML = FIELDS.map(k => `
    <div class="field"><label>${k}</label><input data-f="${k}" value="${esc(f[k] ?? '')}" oninput="syncCheck()"></div>`).join('');
  renderTable('labor', curRec.label.labor || []);
  renderTable('parts', curRec.label.parts || []);
  syncCheck();
}

function esc(s) { return String(s).replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;'); }

function renderTable(kind, rows) {
  const tb = document.querySelector(`#${kind}Tbl tbody`);
  if (kind === 'labor') {
    tb.innerHTML = rows.map((r, i) => `<tr>
      <td><input data-k="名称" value="${esc(r['名称']??'')}"></td>
      <td><input data-k="工时数量" value="${esc(r['工时数量']??'')}"></td>
      <td><input data-k="工时单价" value="${esc(r['工时单价']??'')}"></td>
      <td><input data-k="金额" value="${esc(r['金额']??'')}" oninput="syncCheck()"></td>
      <td><button class="btn-del" onclick="delRow('labor',${i})">×</button></td></tr>`).join('');
  } else {
    tb.innerHTML = rows.map((r, i) => `<tr>
      <td><input data-k="名称" value="${esc(r['名称']??'')}"></td>
      <td><input data-k="单位" value="${esc(r['单位']??'')}"></td>
      <td><input data-k="数量" value="${esc(r['数量']??'')}"></td>
      <td><input data-k="单价" value="${esc(r['单价']??'')}"></td>
      <td><input data-k="金额" value="${esc(r['金额']??'')}" oninput="syncCheck()"></td>
      <td><button class="btn-del" onclick="delRow('parts',${i})">×</button></td></tr>`).join('');
  }
}

function collectLabel() {
  const fields = {};
  document.querySelectorAll('#fieldsGrid input').forEach(inp => {
    const v = inp.value.trim();
    if (v !== '') fields[inp.dataset.f] = v;
  });
  const readTbl = kind => Array.from(document.querySelectorAll(`#${kind}Tbl tbody tr`)).map(tr => {
    const obj = {};
    tr.querySelectorAll('input').forEach(inp => {
      const v = inp.value.trim();
      if (v !== '') obj[inp.dataset.k] = v;
    });
    return obj;
  }).filter(o => Object.keys(o).length > 0);
  return { fields, labor: readTbl('labor'), parts: readTbl('parts') };
}

function addRow(kind) {
  curRec.label = collectLabel();
  curRec.label[kind].push({});
  renderTable(kind, curRec.label[kind]);
}

function delRow(kind, idx) {
  curRec.label = collectLabel();
  curRec.label[kind].splice(idx, 1);
  renderTable(kind, curRec.label[kind]);
  syncCheck();
}

function num(v) { const x = parseFloat(String(v||'').replace(/,/g,'')); return isNaN(x) ? 0 : x; }

function syncCheck() {
  const lbl = collectLabel();
  const lsum = lbl.labor.reduce((s, r) => s + num(r['金额']), 0);
  const psum = lbl.parts.reduce((s, r) => s + num(r['金额']), 0);
  const tot = lbl.fields['维修总金额'] ? num(lbl.fields['维修总金额']) : null;
  const calc = +(lsum + psum).toFixed(2);
  const errs = [];
  if (!lbl.fields['车牌号']) errs.push('缺车牌号');
  if (!lbl.fields['进厂日期'] && !lbl.fields['出厂日期']) errs.push('缺进厂/出厂日期');
  if (tot === null) errs.push('缺维修总金额');
  else if (Math.abs(tot - calc) > 0.05) errs.push(`总金额 ${tot.toFixed(2)} ≠ 明细计算 ${calc.toFixed(2)}`);
  const box = document.getElementById('checkBox');
  if (errs.length) { box.className = 'warn-box warn-err'; box.textContent = '⚠ ' + errs.join('；'); }
  else { box.className = 'warn-box warn-ok'; box.textContent = `✓ 核对通过（工时 ${lsum.toFixed(2)} + 配件 ${psum.toFixed(2)} = ${calc.toFixed(2)}）`; }
}

async function saveCurrent(goNext) {
  if (!curRec) return;
  curRec.label = collectLabel();
  curRec.verified = true;
  await fetch('/api/save?file=' + encodeURIComponent(list[curIdx].file), {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(curRec)
  });
  list[curIdx].verified = true;
  renderSidebar();
  if (goNext && curIdx + 1 < list.length) load(curIdx + 1);
}

function step(d) { load(curIdx + d); }
document.addEventListener('keydown', e => {
  if (e.ctrlKey && e.key === 'Enter') { e.preventDefault(); saveCurrent(true); }
});
init();
</script>
</body>
</html>
"""


def make_handler(labeled_dir: Path):
    html_bytes = HTML.replace("__FIELDS__", json.dumps(FIELD_NAMES, ensure_ascii=False)).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, ctype: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(p.query)
            if p.path == "/":
                self._send(200, "text/html; charset=utf-8", html_bytes)
            elif p.path == "/api/list":
                order_rank = {"need_review": 0, "qwen4_ok": 1, "auto_high": 2}
                items = []
                for jf in sorted(labeled_dir.glob("*.json")):
                    d = json.loads(jf.read_text(encoding="utf-8"))
                    ver = bool(d.get("verified"))
                    tier = d.get("qa_tier") or "qwen4_ok"
                    rank = 3 if ver else order_rank.get(tier, 1)
                    items.append({
                        "file": jf.name,
                        "name": d.get("image", jf.stem),
                        "verified": ver,
                        "qa_tier": tier,
                        "_rank": rank,
                    })
                items.sort(key=lambda x: (x["_rank"], x["file"]))
                for it in items:
                    it.pop("_rank", None)
                self._send(200, "application/json; charset=utf-8", json.dumps(items, ensure_ascii=False).encode("utf-8"))
            elif p.path == "/api/item":
                fn = Path((q.get("file") or [""])[0]).name
                self._send(200, "application/json; charset=utf-8", (labeled_dir / fn).read_bytes())
            elif p.path == "/api/image":
                fn = Path((q.get("file") or [""])[0]).name
                rec = json.loads((labeled_dir / fn).read_text(encoding="utf-8"))
                img_p = Path(rec["image_path"])
                ext = img_p.suffix.lower()
                ctype = "image/png" if ext == ".png" else "image/jpeg"
                self._send(200, ctype, img_p.read_bytes())
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self):
            p = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(p.query)
            if p.path == "/api/save":
                fn = Path((q.get("file") or [""])[0]).name
                n = int(self.headers.get("Content-Length") or 0)
                rec = json.loads(self.rfile.read(n).decode("utf-8"))
                # Normalize via schema round-trip so types stay clean
                comp = full_to_compact(rec["label"])
                checked = compact_to_full(comp, raw_ocr_text=rec.get("layout_text", ""))
                rec["checks"] = checked["checks"]
                (labeled_dir / fn).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "text/plain", b"not found")

        def log_message(self, fmt, *args):
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled-dir", default=str(ROOT / "data" / "labeled"))
    parser.add_argument("--port", type=int, default=8799)
    args = parser.parse_args()
    labeled_dir = Path(args.labeled_dir)
    labeled_dir.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(labeled_dir))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Label review UI running at {url}")
    webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()
