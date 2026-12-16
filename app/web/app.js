/* ==========================================================================
   车辆维修单核对工具 —— 前端逻辑（纯原生 JavaScript，无任何外部依赖）
   流程：添加照片 → 逐张调用 /api/ocr → 人工核对 → /api/export 导出 xlsx
   ========================================================================== */
'use strict';

/* ============================== 1. 常量定义 ============================== */

/* 后端接口（全部使用相对路径，由本地服务同源提供） */
var API = {
  health: '/api/health',
  settings: '/api/settings',
  ocr: '/api/ocr',
  export: '/api/export'
};

var SETTINGS_CACHE_KEY = 'wxdh.settings.v1';
var CONFIDENCE_LIMIT = 0.8; /* 置信度低于该值的非空字段标黄 */

var DEFAULT_SETTINGS = {
  '维修类型默认': '维修',
  '配件单位默认': '只',
  'max_batch': 20
};

var ORG_KEYS = [];
var DATE_KEYS = ['进厂日期', '出厂日期'];
var MONEY_KEYS = ['工时费合计', '材料费合计', '维修总金额'];
var NUMERIC_FIELDS = ['行驶里程', '工时费合计', '材料费合计', '维修总金额'];

/* 表单分组：界面上的分组、字段、必填项完全由这里生成 */
var FIELD_GROUPS = [
  {
    title: '基础信息',
    fields: [
      { key: '车牌号', required: true, placeholder: '如 沪FP9109' },
      { key: '维修类型', type: 'select', options: ['维修', '保养'] },
      { key: '维修企业', span: 2, placeholder: '承修方 / 修理厂名称' },
      { key: '进厂日期', required: true, type: 'date', placeholder: '如 2026-07-01' },
      { key: '出厂日期', type: 'date', placeholder: '如 2026-07-01' },
      { key: '行驶里程', type: 'number', unit: 'km', placeholder: '进厂维修里程' }
    ]
  },
  {
    title: '费用合计',
    desc: '金额对不上时，下方会出现红色提示',
    fields: [
      { key: '工时费合计', type: 'money', unit: '元' },
      { key: '材料费合计', type: 'money', unit: '元' },
      { key: '维修总金额', type: 'money', unit: '元', required: true }
    ]
  }
];

/* 设置弹窗里的字段 */
var SETTINGS_FIELDS = [
  { key: '维修类型默认', label: '维修类型默认', type: 'select', options: ['维修', '保养'] },
  { key: '配件单位默认', label: '配件单位默认', placeholder: '如 只 / 个 / 桶' },
  { key: 'max_batch', label: '单批最多照片数', type: 'number', placeholder: '如 20（一次最多几张）' }
];

var STATUS_TEXT = {
  pending: '待识别',
  ocr: '识别中',
  review: '待核对',
  confirmed: '已核对',
  failed: '识别失败'
};

/* 字段定义的快速索引 */
var FIELD_DEF_MAP = {};
FIELD_GROUPS.forEach(function (group) {
  group.fields.forEach(function (field) { FIELD_DEF_MAP[field.key] = field; });
});

/* 必填字段列表（车牌号 / 进厂日期 / 维修总金额） */
var REQUIRED_KEYS = [];
FIELD_GROUPS.forEach(function (group) {
  group.fields.forEach(function (field) { if (field.required) REQUIRED_KEYS.push(field.key); });
});

/* ============================== 2. 全局状态 ============================== */

var state = {
  orders: [],          /* 单据数组，顺序即队列顺序 */
  currentId: null,     /* 当前选中的单据 id */
  seq: 1,              /* 单据自增 id */
  settings: Object.assign({}, DEFAULT_SETTINGS),
  connected: false,    /* 本地服务是否可用 */
  healthChecked: false,
  ocrBusy: false,
  exporting: false
};

/* ============================== 3. 通用工具 ============================== */

function $(selector) { return document.querySelector(selector); }

function $all(selector) { return Array.prototype.slice.call(document.querySelectorAll(selector)); }

/* HTML 转义，所有拼接到 innerHTML 的用户/OCR 文本都必须经过它 */
function esc(value) {
  return String(value === null || value === undefined ? '' : value)
    .replace(/[&<>"']/g, function (ch) {
      if (ch === '&') return '&amp;';
      if (ch === '<') return '&lt;';
      if (ch === '>') return '&gt;';
      if (ch === '"') return '&quot;';
      return '&#39;';
    });
}

function textOf(value) {
  return value === null || value === undefined ? '' : String(value).trim();
}

/* 把用户输入 / OCR 结果转成数字，空值或非数字返回 null */
function parseNum(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'number') return isFinite(value) && Math.abs(value) <= 1e12 ? value : null;
  var s = String(value).replace(/[,，\s￥¥元]/g, '').trim();
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(s)) return null;
  var n = Number(s);
  return isFinite(n) && Math.abs(n) <= 1e12 ? n : null;
}

function cents(n) {
  var parts = Math.abs(n).toExponential().split('e');
  return Math.sign(n) * Math.round(Number(parts[0] + 'e' + (Number(parts[1]) + 2)));
}

function round2(n) { return cents(n) / 100; }

function fmt2(n) {
  n = Number(n);
  if (!isFinite(n)) n = 0;
  return round2(n).toFixed(2);
}

/* 数字转文本：整数不带小数，其他最多两位小数 */
function fmtNum(value) {
  var n = parseNum(value);
  if (n === null) return '';
  if (Number.isInteger(n)) return String(n);
  return String(round2(n));
}

function pad2(n) { return (n < 10 ? '0' : '') + n; }

/* 日期统一成 yyyy-MM-dd；识别不出来的原样返回 */
function normalizeDate(text) {
  var s = textOf(text);
  if (!s) return '';
  var m = /^(\d{4})[-\/.年](\d{1,2})[-\/.月](\d{1,2})日?$/.exec(s);
  if (m) return m[1] + '-' + pad2(Number(m[2])) + '-' + pad2(Number(m[3]));
  m = /^(\d{4})(\d{2})(\d{2})$/.exec(s);
  if (m) return m[1] + '-' + m[2] + '-' + m[3];
  return s;
}

function shortText(text, len) {
  var s = textOf(text);
  return s.length > len ? s.slice(0, len) + '…' : s;
}

function timestampText() {
  var d = new Date();
  return String(d.getFullYear()) + pad2(d.getMonth() + 1) + pad2(d.getDate()) +
    '_' + pad2(d.getHours()) + pad2(d.getMinutes());
}

function debounce(fn, wait) {
  var timer = null;
  return function () {
    var args = arguments;
    var self = this;
    clearTimeout(timer);
    timer = setTimeout(function () { fn.apply(self, args); }, wait);
  };
}

var toastTimer = null;
function toast(message, isError) {
  var el = $('#toast');
  if (!el) return;
  el.textContent = message;
  el.className = 'toast' + (isError ? ' toast-err' : '');
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(function () { el.hidden = true; }, 3200);
}

/* ============================== 4. 设置相关 ============================== */

function loadSettingsCache() {
  try {
    var raw = localStorage.getItem(SETTINGS_CACHE_KEY);
    if (!raw) return;
    var obj = JSON.parse(raw);
    if (obj && typeof obj === 'object') {
      state.settings = Object.assign({}, DEFAULT_SETTINGS, obj);
    }
  } catch (e) {
    /* 本地缓存不可用时忽略，使用默认值 */
  }
}

function saveSettingsCache() {
  try {
    localStorage.setItem(SETTINGS_CACHE_KEY, JSON.stringify(state.settings));
  } catch (e) {
    /* 忽略缓存失败，不影响主流程 */
  }
}

/* 合并一组新设置，并刷新界面上尚未被改动的默认字段 */
function applySettings(newSettings) {
  if (!newSettings || typeof newSettings !== 'object') return;
  var old = Object.assign({}, state.settings);
  state.settings = Object.assign({}, state.settings, newSettings);
  saveSettingsCache();
  syncOrdersWithSettings(old);
  renderSettingsForm();
}

/* 把新的设置值同步到还没被人工改过 / 没被识别结果覆盖的单据 */
function syncOrdersWithSettings(oldSettings) {
  var changed = false;
  state.orders.forEach(function (order) {
    ORG_KEYS.forEach(function (key) {
      if (order.touched[key] || order.ocrFilled[key]) return;
      var oldValue = textOf(oldSettings[key]);
      var newValue = textOf(state.settings[key]);
      var current = textOf(order.fields[key]);
      if ((current === '' || current === oldValue) && current !== newValue) {
        order.fields[key] = newValue;
        if (order.status === 'confirmed') order.status = 'review';
        changed = true;
      }
    });
    /* 维修类型默认值 */
    var typeKey = '维修类型';
    if (!order.touched[typeKey] && !order.ocrFilled[typeKey]) {
      var oldType = textOf(oldSettings['维修类型默认']);
      var newType = textOf(state.settings['维修类型默认']) || '维修';
      var currentType = textOf(order.fields[typeKey]);
      if ((currentType === '' || currentType === oldType) && currentType !== newType) {
        order.fields[typeKey] = newType;
        if (order.status === 'confirmed') order.status = 'review';
        changed = true;
      }
    }
  });
  if (changed) {
    renderQueue();
    if (currentOrder()) renderForm();
    updateStepBar();
    updateFooter();
  }
}

function renderSettingsForm() {
  var box = $('#settingsForm');
  if (!box) return;
  box.innerHTML = SETTINGS_FIELDS.map(function (field) {
    var value = state.settings[field.key];
    var valueText = value === null || value === undefined ? '' : String(value);
    var control;
    if (field.type === 'select') {
      control = '<select class="ctl" id="set-' + esc(field.key) + '" data-setting="' + esc(field.key) + '">' +
        (field.options || []).map(function (option) {
          return '<option value="' + esc(option) + '"' + (option === valueText ? ' selected' : '') + '>' + esc(option) + '</option>';
        }).join('') +
        '</select>';
    } else {
      control = '<input class="ctl" type="text" ' +
        (field.type === 'number' ? 'inputmode="decimal" ' : '') +
        'id="set-' + esc(field.key) + '" data-setting="' + esc(field.key) + '" ' +
        'value="' + esc(valueText) + '" placeholder="' + esc(field.placeholder || '') + '">';
    }
    return '<div class="field"><label class="field-label" for="set-' + esc(field.key) + '">' +
      esc(field.label) + '</label>' + control + '</div>';
  }).join('');
}

function openSettings() {
  renderSettingsForm();
  openModal('settingsModal');
}

async function saveSettings() {
  var box = $('#settingsForm');
  if (!box) return;
  var patch = {};
  $all('[data-setting]', box).forEach(function (el) {
    var key = el.getAttribute('data-setting');
    var field = null;
    SETTINGS_FIELDS.forEach(function (f) { if (f.key === key) field = f; });
    var raw = el.value.trim();
    if (field && field.type === 'number') {
      /* 数字项留空时不提交，避免把后端的数值型设置改成 null */
      if (raw !== '') patch[key] = parseNum(raw);
    } else {
      patch[key] = raw;
    }
  });
  var button = $('#btnSettingsSave');
  if (button) { button.disabled = true; button.textContent = '保存中…'; }
  try {
    var res = await fetch(API.settings, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch)
    });
    var data = await readJson(res);
    if (!res.ok) throw new Error((data && data.error) || ('HTTP ' + res.status));
    if (data && data.ok === false) throw new Error(data.error || '保存失败');
    var merged = (data && data.settings) ? data.settings : patch;
    applySettings(merged);
    closeModal('settingsModal');
    toast('设置已保存');
  } catch (e) {
    alert('设置保存失败：' + errorText(e) + '\n\n请确认本地服务已经启动，然后再试。');
  } finally {
    if (button) { button.disabled = false; button.textContent = '保存设置'; }
  }
}

/* ============================== 5. 本地服务连接 ============================== */

async function readJson(response) {
  try {
    var text = await response.text();
    if (!text) return null;
    return JSON.parse(text);
  } catch (e) {
    return null;
  }
}

function errorText(e) {
  if (!e) return '未知错误';
  if (e.message) return e.message;
  return String(e);
}

/* 识别失败时给用户看得懂的原因 */
function friendlyOcrError(e) {
  var message = errorText(e);
  if (e && (e.name === 'TypeError' || /failed to fetch|network|load failed|fetch/i.test(message))) {
    return '无法连接本地识别服务，请确认启动程序已打开，然后点“重新连接”';
  }
  return message;
}

var _enginePollTimer = null;
function renderEngineBadge(info) {
  var el = $('#engineBadge');
  if (!el || !info) return;
  if (_enginePollTimer) {
    clearTimeout(_enginePollTimer);
    _enginePollTimer = null;
  }
  el.className = 'engine-pill';
  if (info.llm_ready === true || info.engine === 'qwen3_0.6b') {
    el.classList.add('ok');
    el.textContent = 'V2 AI引擎就绪';
    el.title = 'PP-OCRv5 + 微调 Qwen3-0.6B 纯离线推理中';
  } else if (info.llm_error || info.engine === 'v1_rule_fallback') {
    el.classList.add('err');
    el.textContent = 'AI异常(已降级V1)';
    el.title = info.fallback_reason || info.llm_error || '本地 AI 引擎未就绪，请检查 app/logs/';
  } else {
    el.classList.add('loading');
    el.textContent = 'AI引擎加载中…';
    el.title = '正在加载本地离线 AI 引擎，通常需要 1~5 秒';
    _enginePollTimer = setTimeout(function () { checkHealth(false); }, 2500);
  }
}

/* 检查本地服务；showToast 为 true 表示用户主动点了“重新连接” */
async function checkHealth(showToast) {
  var controller = null;
  var timer = null;
  try {
    if (typeof AbortController === 'function') {
      controller = new AbortController();
      timer = setTimeout(function () { controller.abort(); }, 4000);
    }
    var res = await fetch(API.health, { cache: 'no-store', signal: controller ? controller.signal : undefined });
    if (timer) clearTimeout(timer);
    if (!res.ok) throw new Error('HTTP ' + res.status);
    var data = await readJson(res);
    if (!data || data.ok !== true) throw new Error('服务返回异常');
    state.connected = true;
    state.healthChecked = true;
    renderConnection();
    renderEngineBadge(data);
    if (showToast) toast('本地服务已连接');

    /* 之前因为连不上服务而识别失败的单据，询问是否重试 */
    var failed = state.orders.filter(function (order) { return order.status === 'failed'; });
    if (showToast && failed.length) {
      var retry = confirm('有 ' + failed.length + ' 张照片识别失败。现在重新识别它们吗？');
      if (retry) {
        failed.forEach(function (order) { order.status = 'pending'; order.error = ''; });
        renderQueue();
        renderFormIfCurrent();
        updateFooter();
      }
    }
    processQueue();
    return true;
  } catch (e) {
    if (timer) clearTimeout(timer);
    state.connected = false;
    state.healthChecked = true;
    renderConnection();
    return false;
  }
}

async function fetchSettings() {
  try {
    var res = await fetch(API.settings, { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    var data = await readJson(res);
    if (!data) throw new Error('设置返回为空');
    applySettings(data.settings ? data.settings : data);
  } catch (e) {
    /* 服务不可用时使用本地缓存 / 默认设置，不打断用户 */
    console.warn('读取设置失败：', e);
  }
}

function renderConnection() {
  var banner = $('#connBanner');
  var text = $('#connBannerText');
  var dot = $('#statusConn');
  if (!state.healthChecked) {
    if (banner) banner.hidden = true;
    if (dot) {
      dot.textContent = '本地服务：连接中…';
      dot.className = 'status-dot';
    }
    return;
  }
  if (state.connected) {
    if (banner) banner.hidden = true;
    if (dot) {
      dot.textContent = '本地服务：已连接';
      dot.className = 'status-dot ok';
    }
  } else {
    if (banner) banner.hidden = false;
    if (text) {
      text.textContent = '没有连接到本地识别服务。请先双击打开“维修单工具”启动程序，再点“重新连接”。（服务地址：127.0.0.1:8765）';
    }
    if (dot) {
      dot.textContent = '本地服务：未连接';
      dot.className = 'status-dot bad';
    }
  }
}

/* ============================== 6. 单据与识别 ============================== */

function currentOrder() {
  for (var i = 0; i < state.orders.length; i++) {
    if (state.orders[i].id === state.currentId) return state.orders[i];
  }
  return null;
}

function currentIndex() {
  for (var i = 0; i < state.orders.length; i++) {
    if (state.orders[i].id === state.currentId) return i;
  }
  return -1;
}

function emptyLaborRow() {
  return { '名称': '', '工时数量': '', '工时单价': '', '金额': '', _conf: 1 };
}

function emptyPartRow() {
  return {
    '名称': '',
    '单位': textOf(state.settings['配件单位默认']),
    '数量': '',
    '单价': '',
    '金额': '',
    _conf: 1
  };
}

function createOrder(file) {
  var fields = {};
  var conf = {};
  var touched = {};
  var ocrFilled = {};
  FIELD_GROUPS.forEach(function (group) {
    group.fields.forEach(function (field) {
      fields[field.key] = '';
      conf[field.key] = 1;
      touched[field.key] = false;
      ocrFilled[field.key] = false;
    });
  });
  ORG_KEYS.forEach(function (key) { fields[key] = textOf(state.settings[key]); });
  fields['维修类型'] = textOf(state.settings['维修类型默认']) || '维修';

  return {
    id: state.seq++,
    file: file,
    url: URL.createObjectURL(file),
    status: 'pending',
    error: '',
    fields: fields,
    conf: conf,
    touched: touched,
    ocrFilled: ocrFilled,
    labor: [emptyLaborRow()],
    parts: [emptyPartRow()],
    checks: null,
    warnings: [],
    detailTouched: false,
    view: { rot: 0, zoom: 1 }
  };
}

function addFiles(fileList) {
  var all = Array.prototype.slice.call(fileList || []);
  var files = all.filter(function (file) {
    return /^image\/(jpeg|png)$/i.test(file.type) || /\.(jpe?g|png|jfif)$/i.test(file.name);
  });
  if (!files.length) {
    if (all.length) alert('只支持 jpg、png 和 jfif 格式的照片，请重新选择。');
    return;
  }
  var maxBatch = Number(state.settings['max_batch']) || 20;
  if (state.orders.length + files.length > maxBatch) {
    alert('一次最多处理 ' + maxBatch + ' 张照片。\n当前已有 ' + state.orders.length +
      ' 张，请分批添加。');
    return;
  }

  var newOrders = files.map(createOrder);
  newOrders.forEach(function (order) { state.orders.push(order); });

  /* 当前没有选中单据时才自动跳到新照片，避免打断正在核对的那张 */
  if (!currentOrder() && newOrders.length) {
    state.currentId = newOrders[0].id;
  }
  renderQueue();
  renderCurrent();
  updateStepBar();
  updateFooter();
  toast('已添加 ' + files.length + ' 张照片，开始识别…');
  processQueue();
}

function removeOrder(id) {
  var index = -1;
  for (var i = 0; i < state.orders.length; i++) {
    if (state.orders[i].id === id) { index = i; break; }
  }
  if (index < 0) return;
  var order = state.orders[index];
  if (!confirm('确定把「' + order.file.name + '」从队列里移除吗？\n移除后这张照片不再参与导出。')) return;

  try { URL.revokeObjectURL(order.url); } catch (e) { /* 忽略 */ }
  state.orders.splice(index, 1);

  if (state.currentId === id) {
    if (state.orders.length) {
      var nextIndex = Math.min(index, state.orders.length - 1);
      state.currentId = state.orders[nextIndex].id;
    } else {
      state.currentId = null;
    }
  }
  renderQueue();
  renderCurrent();
  updateStepBar();
  updateFooter();
  updateOcrProgress();
}

function processQueue() {
  if (state.ocrBusy) return;
  if (!state.orders.some(function (order) { return order.status === 'pending'; })) {
    updateOcrProgress();
    return;
  }
  state.ocrBusy = true;
  updateOcrProgress();
  updateButtons();

  (async function loop() {
    try {
      while (true) {
        var order = null;
        for (var i = 0; i < state.orders.length; i++) {
          if (state.orders[i].status === 'pending') { order = state.orders[i]; break; }
        }
        if (!order) break;
        await runOcr(order);
        updateOcrProgress();
        renderQueue();
        updateFooter();
        updateStepBar();
      }
    } finally {
      state.ocrBusy = false;
      updateOcrProgress();
      updateButtons();
      renderQueue();
      updateFooter();
      updateStepBar();
    }
  })();
}

async function runOcr(order) {
  if (!order) return;
  order.status = 'ocr';
  order.error = '';
  renderQueue();
  updateOcrProgress();

  var contentType = (order.file.type && /^image\//i.test(order.file.type))
    ? order.file.type
    : 'image/jpeg';
  try {
    var url = API.ocr + '?name=' + encodeURIComponent(order.file.name);
    var res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': contentType },
      body: order.file
    });
    var data = await readJson(res);
    if (!res.ok) throw new Error((data && data.error) || ('识别服务返回错误（HTTP ' + res.status + '）'));
    if (!data) throw new Error('识别服务没有返回结果');
    if (data.ok === false) throw new Error(data.error || '识别失败');

    /* 单据可能已被移除，避免继续写状态 */
    if (!state.orders.some(function (item) { return item.id === order.id; })) return;

    applyOcrResult(order, data);
    if (order.status === 'ocr') order.status = 'review';
    state.connected = true;
    state.healthChecked = true;
    renderConnection();
  } catch (e) {
    if (state.orders.some(function (item) { return item.id === order.id; })) {
      order.status = 'failed';
      order.error = friendlyOcrError(e);
    }
    if (e && e.name === 'TypeError') {
      state.connected = false;
      state.healthChecked = true;
      renderConnection();
    }
  }

  renderQueue();
  updateButtons();
  if (state.currentId === order.id) {
    var statusEl = $('#currentStatus');
    if (statusEl) {
      statusEl.hidden = false;
      statusEl.className = 'status-badge st-' + order.status;
      statusEl.textContent = STATUS_TEXT[order.status] || '';
    }
    renderForm();
    renderImage();
    updateButtons();
  }
  updateFooter();
  updateStepBar();
}

/* 把 OCR 接口返回的字段 / 明细应用到单据上 */
function applyOcrResult(order, data) {
  var fields = data.fields || {};
  Object.keys(fields).forEach(function (key) {
    if (!FIELD_DEF_MAP[key]) return;
    var raw = fields[key];
    var value = (raw && typeof raw === 'object' && raw.value !== undefined) ? raw.value : raw;
    if (value === null || value === undefined) return;
    var confidence = 1;
    if (raw && typeof raw === 'object' && raw.confidence !== null && raw.confidence !== undefined) {
      var parsed = Number(raw.confidence);
      confidence = isFinite(parsed) ? parsed : 1;
    }
    var text = normalizeOcrValue(key, value);
    if (text === '') return;
    if (order.touched[key]) return; /* 用户已经开始手工修改，不用识别结果覆盖 */
    order.fields[key] = text;
    order.conf[key] = confidence;
    order.ocrFilled[key] = true;
  });

  if (!order.detailTouched) {
    order.labor = normalizeOcrRows(data.labor, 'labor');
    order.parts = normalizeOcrRows(data.parts, 'parts');
  }

  order.checks = data.checks || null;
  order.warnings = [];
  renderEngineBadge(data);
  if (data.engine === 'v1_rule_fallback') {
    var reasonText = data.fallback_reason ? ('（' + data.fallback_reason + '）') : '';
    order.warnings.push('本地 AI 引擎未就绪，已临时降级为旧版规则识别' + reasonText + '，请将 app/logs/app.log 与 llama_server.log 发给技术人员');
  }
  if (fields['维修总金额'] && fields['维修总金额'].inferred && !order.touched['维修总金额']) {
    order.warnings.push('维修总金额由费用和优惠计算，请对照原单确认');
  }
}

/* OCR 值统一成界面上的文本 */
function normalizeOcrValue(key, value) {
  var text = textOf(value);
  if (DATE_KEYS.indexOf(key) >= 0) return normalizeDate(text);
  if (key === '维修类型') {
    if (text.indexOf('保养') >= 0) return '保养';
    if (text.indexOf('维修') >= 0) return '维修';
    return textOf(state.settings['维修类型默认']) || '维修';
  }
  if (MONEY_KEYS.indexOf(key) >= 0) {
    var money = parseNum(text);
    return money === null ? text : fmtNum(money);
  }
  if (key === '行驶里程') {
    var mileage = parseNum(text);
    return mileage === null ? text : String(Math.round(mileage));
  }
  return text;
}

/* 工时 / 配件明细数组归一化（兼容后端字段名差异） */
function normalizeOcrRows(rows, type) {
  if (!Array.isArray(rows)) return [];
  var result = [];
  rows.forEach(function (item) {
    if (!item || typeof item !== 'object') return;
    var confidence = 1;
    if (item.confidence !== null && item.confidence !== undefined) {
      var parsed = Number(item.confidence);
      confidence = isFinite(parsed) ? parsed : 1;
    }
    if (type === 'labor') {
      var qty = item['工时数量'] !== undefined ? item['工时数量'] : item['数量'];
      var price = item['工时单价'] !== undefined ? item['工时单价'] : item['单价'];
      var amount = item['金额'];
      if (amount === undefined || amount === null || amount === '') {
        var qn = parseNum(qty);
        var pn = parseNum(price);
        amount = (qn !== null && pn !== null) ? round2(qn * pn) : null;
      }
      result.push({
        '名称': textOf(item['名称']),
        '工时数量': qty === null || qty === undefined ? '' : fmtNum(qty),
        '工时单价': price === null || price === undefined ? '' : fmtNum(price),
        '金额': amount === null || amount === undefined ? '' : fmtNum(amount),
        _conf: confidence
      });
    } else {
      var partQty = item['数量'];
      var partPrice = item['单价'];
      var partAmount = item['金额'];
      if (partAmount === undefined || partAmount === null || partAmount === '') {
        var qn2 = parseNum(partQty);
        var pn2 = parseNum(partPrice);
        partAmount = (qn2 !== null && pn2 !== null) ? round2(qn2 * pn2) : null;
      }
      result.push({
        '名称': textOf(item['名称']),
        '单位': textOf(item['单位']),
        '数量': partQty === null || partQty === undefined ? '' : fmtNum(partQty),
        '单价': partPrice === null || partPrice === undefined ? '' : fmtNum(partPrice),
        '金额': partAmount === null || partAmount === undefined ? '' : fmtNum(partAmount),
        _conf: confidence
      });
    }
  });
  return result;
}

function retryOcr() {
  var order = currentOrder();
  if (!order) return;
  if (order.status === 'ocr') return;
  if (!confirm('重新识别这张照片吗？\n已经手工改过的字段会保留，没有改过的会用新的识别结果。')) return;
  order.status = 'pending';
  order.error = '';
  renderQueue();
  renderForm();
  updateStepBar();
  updateFooter();
  processQueue();
}

/* ============================== 7. 界面渲染 ============================== */

function renderQueue() {
  var list = $('#queueList');
  var count = $('#queueCount');
  if (count) count.textContent = String(state.orders.length);
  if (!list) return;

  if (!state.orders.length) {
    list.innerHTML = '<li class="queue-empty">还没有照片<br><span>把照片拖到上面的方框里，或点“添加照片”</span></li>';
    return;
  }

  list.innerHTML = state.orders.map(function (order) {
    var failedError = '';
    if (order.status === 'failed') {
      failedError = '<div class="qerr" title="' + esc(order.error) + '">' +
        esc(shortText(order.error, 20)) + '</div>';
    }
    return '<li class="qitem st-' + esc(order.status) + (order.id === state.currentId ? ' active' : '') +
      '" data-id="' + order.id + '" title="' + esc(order.file.name) + '">' +
      '<img class="qthumb" src="' + esc(order.url) + '" alt="">' +
      '<div class="qinfo">' +
      '<div class="qname">' + esc(order.file.name) + '</div>' +
      '<div class="qstatus">' + esc(STATUS_TEXT[order.status] || '') + '</div>' +
      failedError +
      '</div>' +
      '<button class="qdel" type="button" data-del="' + order.id + '" title="从队列中移除这张">✕</button>' +
      '</li>';
  }).join('');
}

function renderCurrent() {
  var order = currentOrder();
  var body = $('#formBody');
  var empty = $('#formEmpty');
  var statusEl = $('#currentStatus');

  if (!order) {
    if (body) { body.hidden = true; body.innerHTML = ''; }
    if (empty) empty.hidden = false;
    if (statusEl) statusEl.hidden = true;
    renderImage();
    updateButtons();
    return;
  }

  if (empty) empty.hidden = true;
  if (body) body.hidden = false;
  if (statusEl) {
    statusEl.hidden = false;
    statusEl.className = 'status-badge st-' + order.status;
    statusEl.textContent = STATUS_TEXT[order.status] || '';
  }
  renderForm();
  renderImage();
  updateButtons();
}

/* 只刷新当前单据的表单（不影响图片和队列） */
function renderFormIfCurrent() {
  if (currentOrder()) renderForm();
}

function renderForm() {
  var order = currentOrder();
  var body = $('#formBody');
  if (!body) return;
  if (!order) { body.innerHTML = ''; return; }

  var failBox = '';
  if (order.status === 'failed') {
    failBox = '<div class="fail-box">' +
      '<strong>这张照片识别失败，建议重拍或人工录入</strong>' +
      '<p>失败原因：' + esc(order.error || '未知原因') + '</p>' +
      '<p>不影响其他单据。可以在右边直接手工填写，填好后点“确认本张并下一张”，同样能一起导出。</p>' +
      '<button class="btn btn-small" id="btnRetryOcr" type="button">重新识别这张</button>' +
      '</div>';
  }

  body.innerHTML =
    '<div class="form-legend">' +
    '<span class="legend-item"><i class="lg lg-low"></i>黄底：识别不确定，请对照原图核对</span>' +
    '<span class="legend-item"><i class="lg lg-missing"></i>橙底：必填项还没有填</span>' +
    '<span class="legend-item"><i class="lg lg-error"></i>红色提示条：金额对不上</span>' +
    '</div>' +
    failBox +
    '<div class="banner banner-error" id="orderBanner" hidden></div>' +
    '<div class="banner banner-warn" id="ocrWarn" hidden></div>' +
    fieldGroupsHtml(order) +
    '<div class="detail-area" id="detailArea"></div>';

  renderDetails(order);
  refreshFormMarks();
  refreshMoney();

  var scroll = $('#formScroll');
  if (scroll) scroll.scrollTop = 0;
}

function fieldGroupsHtml(order) {
  return FIELD_GROUPS.map(function (group) {
    var fields = group.fields.map(function (field) {
      return fieldHtml(order, field);
    }).join('');
    return '<section class="fgroup">' +
      '<div class="fgroup-head"><h3>' + esc(group.title) + '</h3>' +
      (group.desc ? '<span class="fgroup-desc">' + esc(group.desc) + '</span>' : '') +
      '</div>' +
      '<div class="fields-grid">' + fields + '</div>' +
      '</section>';
  }).join('');
}

function fieldHtml(order, field) {
  var key = field.key;
  var value = textOf(order.fields[key]);
  var confidence = order.conf[key];
  var lowConfidence = value !== '' && confidence !== null && confidence !== undefined &&
    confidence < CONFIDENCE_LIMIT;
  var missing = !!field.required && value === '';

  var classes = 'ctl';
  if (lowConfidence) classes += ' low-conf';
  if (missing) classes += ' missing';

  var title = lowConfidence
    ? ' title="识别把握不大（置信度 ' + Math.round(confidence * 100) + '%），请对照原图核对"'
    : '';

  var labelText = (field.label || key) + (field.unit ? '（' + field.unit + '）' : '');
  var requiredMark = field.required ? '<span class="req">*</span>' : '';
  var spanClass = field.span === 2 ? ' span2' : '';
  var control = '';

  if (field.type === 'select') {
    control = '<select class="' + classes + '" id="f-' + esc(key) + '" data-key="' + esc(key) + '"' + title + '>' +
      '<option value="">请选择</option>' +
      (field.options || []).map(function (option) {
        return '<option value="' + esc(option) + '"' + (option === value ? ' selected' : '') + '>' +
          esc(option) + '</option>';
      }).join('') +
      '</select>';
  } else {
    var inputMode = (field.type === 'money' || field.type === 'number') ? ' inputmode="decimal"' : '';
    var listAttr = field.suggestions ? ' list="dl-settlement"' : '';
    control = '<input class="' + classes + '" id="f-' + esc(key) + '" data-key="' + esc(key) +
      '" type="text"' + inputMode + listAttr +
      ' value="' + esc(value) + '" placeholder="' + esc(field.placeholder || '') + '"' + title + '>';
  }

  return '<div class="field' + spanClass + '">' +
    '<label class="field-label" for="f-' + esc(key) + '">' + requiredMark + esc(labelText) + '</label>' +
    control +
    '</div>';
}

/* 根据当前数据刷新字段底色（黄底 = 识别不确定，橙底 = 必填未填） */
function refreshFormMarks() {
  var order = currentOrder();
  if (!order) return;
  FIELD_GROUPS.forEach(function (group) {
    group.fields.forEach(function (field) {
      var input = findFieldInput(field.key);
      if (!input) return;
      var value = textOf(order.fields[field.key]);
      var confidence = order.conf[field.key];
      var lowConfidence = value !== '' && confidence !== null && confidence !== undefined &&
        confidence < CONFIDENCE_LIMIT;
      input.classList.toggle('low-conf', lowConfidence);
      input.classList.toggle('missing', !!field.required && value === '');
      if (lowConfidence) {
        input.title = '识别把握不大（置信度 ' + Math.round(confidence * 100) + '%），请对照原图核对';
      } else {
        input.removeAttribute('title');
      }
    });
  });
}

function findFieldInput(key) {
  var body = $('#formBody');
  if (!body) return null;
  return body.querySelector('[data-key="' + key + '"]');
}

/* 渲染两张明细表 */
function renderDetails(order) {
  var box = $('#detailArea');
  if (!box) return;
  if (!order.labor.length) order.labor.push(emptyLaborRow());
  if (!order.parts.length) order.parts.push(emptyPartRow());
  box.innerHTML = detailTableHtml('labor', order) + detailTableHtml('parts', order);
}

function detailTableHtml(type, order) {
  var isLabor = type === 'labor';
  var rows = isLabor ? order.labor : order.parts;
  var title = isLabor ? '工时明细' : '配件明细';
  var hint = isLabor
    ? '数量 × 单价 自动算金额，也可以直接改金额'
    : '单位默认「' + (textOf(state.settings['配件单位默认']) || '—') + '」，可修改';
  var headers = isLabor
    ? ['名称', '数量', '单价（元）', '金额（元）', '']
    : ['名称', '单位', '数量', '单价（元）', '金额（元）', ''];
  var widths = isLabor ? [42, 14, 17, 17, 10] : [34, 13, 11, 14, 17, 11];

  var colgroup = widths.map(function (width) {
    return '<col style="width:' + width + '%">';
  }).join('');

  var headCells = headers.map(function (text) {
    return '<th>' + esc(text) + '</th>';
  }).join('');

  var bodyRows = rows.map(function (row, index) {
    return detailRowHtml(type, row, index);
  }).join('');

  var footerColSpan = isLabor ? 3 : 4;

  return '<section class="detail-block">' +
    '<div class="detail-head">' +
    '<h3>' + title + '</h3>' +
    '<span class="detail-hint">' + esc(hint) + '</span>' +
    '<button class="btn btn-small btn-add-row" type="button" data-add="' + type + '">＋ 添加一行</button>' +
    '</div>' +
    '<table class="detail-table" data-type="' + type + '">' +
    '<colgroup>' + colgroup + '</colgroup>' +
    '<thead><tr>' + headCells + '</tr></thead>' +
    '<tbody>' + bodyRows + '</tbody>' +
    '<tfoot><tr>' +
    '<td colspan="' + footerColSpan + '" class="tf-label">明细合计</td>' +
    '<td class="tf-amount" id="' + type + 'SumText">¥0.00</td>' +
    '<td></td>' +
    '</tr></tfoot>' +
    '</table>' +
    '</section>';
}

function detailRowHtml(type, row, index) {
  var isLabor = type === 'labor';
  var lowConfidence = row._conf !== null && row._conf !== undefined && row._conf < CONFIDENCE_LIMIT;
  var baseClass = lowConfidence ? 'cell low-conf' : 'cell';
  var numClass = baseClass + ' num';

  var cells = [];
  cells.push('<td><input class="' + baseClass + '" data-f="名称" type="text" value="' +
    esc(textOf(row['名称'])) + '" placeholder="名称"></td>');

  if (!isLabor) {
    cells.push('<td><input class="' + baseClass + '" data-f="单位" type="text" value="' +
      esc(textOf(row['单位'])) + '" placeholder="单位"></td>');
  }

  var qtyKey = isLabor ? '工时数量' : '数量';
  var priceKey = isLabor ? '工时单价' : '单价';

  cells.push('<td><input class="' + numClass + '" data-f="' + qtyKey + '" type="text" inputmode="decimal" value="' +
    esc(textOf(row[qtyKey])) + '" placeholder="0"></td>');
  cells.push('<td><input class="' + numClass + '" data-f="' + priceKey + '" type="text" inputmode="decimal" value="' +
    esc(textOf(row[priceKey])) + '" placeholder="0"></td>');
  cells.push('<td><input class="' + numClass + ' amount-cell" data-f="金额" type="text" inputmode="decimal" value="' +
    esc(textOf(row['金额'])) + '" placeholder="0"></td>');
  cells.push('<td class="td-del"><button class="row-del" type="button" data-del-row="' + index +
    '" title="删除这一行">✕</button></td>');

  return '<tr data-index="' + index + '">' + cells.join('') + '</tr>';
}

/* ============================== 8. 表单编辑 ============================== */

function markForReview(order) {
  if (order.status !== 'confirmed') return;
  order.status = 'review';
  renderQueue();
  updateStepBar();
  updateFooter();
}

function handleFieldInput(input) {
  var order = currentOrder();
  if (!order) return;
  var key = input.getAttribute('data-key');
  var field = FIELD_DEF_MAP[key];
  if (!field) return;

  if (order.fields[key] !== input.value) markForReview(order);
  order.fields[key] = input.value;
  order.touched[key] = true;
  order.conf[key] = 1;
  input.classList.remove('low-conf');

  var value = textOf(input.value);
  input.classList.toggle('missing', !!field.required && value === '');
  refreshMoney();
}

function handleFieldBlur(input) {
  var order = currentOrder();
  if (!order) return;
  var key = input.getAttribute('data-key');
  var field = FIELD_DEF_MAP[key];
  if (!field) return;

  if (field.type === 'date') {
    var normalized = normalizeDate(input.value);
    if (normalized !== input.value) {
      input.value = normalized;
      order.fields[key] = normalized;
    }
  } else if (field.type === 'money' || field.type === 'number') {
    var number = parseNum(input.value);
    if (number !== null) {
      var formatted = field.type === 'number' && key === '行驶里程'
        ? String(Math.round(number))
        : fmtNum(number);
      if (formatted !== input.value) {
        input.value = formatted;
        order.fields[key] = formatted;
      }
    }
  }
  refreshMoney();
}

function handleDetailInput(input) {
  var order = currentOrder();
  if (!order) return;
  var tr = input.closest('tr');
  var table = input.closest('table');
  if (!tr || !table) return;
  var type = table.getAttribute('data-type');
  var index = Number(tr.getAttribute('data-index'));
  var rows = type === 'labor' ? order.labor : order.parts;
  var row = rows[index];
  if (!row) return;

  var fieldName = input.getAttribute('data-f');
  if (row[fieldName] !== input.value) markForReview(order);
  row[fieldName] = input.value;
  order.detailTouched = true;
  input.classList.remove('low-conf');
  row._conf = 1;

  if (fieldName === '金额') {
    row._autoAmount = false;
  } else if (!textOf(row['金额']) || row._autoAmount) {
    var qtyKey = type === 'labor' ? '工时数量' : '数量';
    var priceKey = type === 'labor' ? '工时单价' : '单价';
    if (fieldName === qtyKey || fieldName === priceKey) {
      var qty = parseNum(row[qtyKey]);
      var price = parseNum(row[priceKey]);
      row['金额'] = qty === null || price === null ? '' : fmtNum(round2(qty * price));
      row._autoAmount = !!row['金额'];
      var amountInput = tr.querySelector('input[data-f="金额"]');
      if (amountInput) {
        amountInput.value = row['金额'];
        amountInput.classList.remove('low-conf');
      }
    }
  }
  updateDetailTotals();
  refreshMoney();
}

function addDetailRow(type) {
  var order = currentOrder();
  if (!order) return;
  markForReview(order);
  if (type === 'labor') {
    order.labor.push(emptyLaborRow());
  } else {
    order.parts.push(emptyPartRow());
  }
  order.detailTouched = true;
  renderDetails(order);
  updateDetailTotals();
  refreshMoney();

  /* 光标放到新行的“名称”输入框里 */
  var table = document.querySelector('.detail-table[data-type="' + type + '"]');
  if (table) {
    var rows = table.querySelectorAll('tbody tr');
    var lastRow = rows[rows.length - 1];
    if (lastRow) {
      var firstInput = lastRow.querySelector('input');
      if (firstInput) firstInput.focus();
    }
  }
}

function deleteDetailRow(type, index) {
  var order = currentOrder();
  if (!order) return;
  var rows = type === 'labor' ? order.labor : order.parts;
  if (index < 0 || index >= rows.length) return;
  markForReview(order);
  rows.splice(index, 1);
  order.detailTouched = true;
  renderDetails(order);
  updateDetailTotals();
  refreshMoney();
}

/* ============================== 9. 金额校验 ============================== */

function sumAmount(rows) {
  var sum = 0;
  (rows || []).forEach(function (row) {
    var amount = parseNum(row['金额']);
    if (amount !== null) sum += cents(amount);
  });
  return sum / 100;
}

/* 单据合计与明细合计的差异列表（空数组表示没问题） */
function moneyIssues(order) {
  var issues = [];
  var laborSum = sumAmount(order.labor);
  var partsSum = sumAmount(order.parts);
  var declaredLabor = parseNum(order.fields['工时费合计']);
  var declaredParts = parseNum(order.fields['材料费合计']);
  var total = parseNum(order.fields['维修总金额']);

  var laborHasDetail = order.labor.some(function (row) { return !isDetailRowEmpty(row); });
  var partsHasDetail = order.parts.some(function (row) { return !isDetailRowEmpty(row); });
  var hasAmount = order.labor.concat(order.parts).some(function (row) { return parseNum(row['金额']) !== null; });

  if (declaredLabor !== null && Math.abs(cents(declaredLabor) - cents(laborSum)) > 1) {
    if (!laborHasDetail) issues.push('单据有工时费，缺少对应的工时明细');
    else {
      issues.push('工时费合计 ' + fmt2(declaredLabor) + ' 元，工时明细合计 ' + fmt2(laborSum) +
        ' 元，相差 ' + fmt2(Math.abs(cents(declaredLabor) - cents(laborSum)) / 100) + ' 元');
    }
  }
  if (declaredParts !== null && Math.abs(cents(declaredParts) - cents(partsSum)) > 1) {
    if (!partsHasDetail) issues.push('单据有材料费，缺少对应的配件明细');
    else {
      issues.push('材料费合计 ' + fmt2(declaredParts) + ' 元，配件明细合计 ' + fmt2(partsSum) +
        ' 元，相差 ' + fmt2(Math.abs(cents(declaredParts) - cents(partsSum)) / 100) + ' 元');
    }
  }

  if (total !== null) {
    var expectLabor = declaredLabor !== null ? declaredLabor : laborSum;
    var expectParts = declaredParts !== null ? declaredParts : partsSum;
    var hasComponent = hasAmount || declaredLabor !== null || declaredParts !== null;
    if (hasComponent) {
      var expected = (cents(expectLabor) + cents(expectParts)) / 100;
      if (Math.abs(cents(total) - cents(expected)) > 1) {
        issues.push('维修总金额 ' + fmt2(total) + ' 元，按“工时费 + 配件费”' +
          '应为 ' + fmt2(expected) + ' 元，相差 ' + fmt2(Math.abs(cents(total) - cents(expected)) / 100) + ' 元');
      }
    }
  }

  return issues;
}

/* 刷新红色 / 黄色提示条与明细合计 */
function refreshMoney() {
  var order = currentOrder();
  if (!order) return;

  var banner = $('#orderBanner');
  if (banner) {
    var issues = moneyIssues(order);
    if (issues.length) {
      banner.hidden = false;
      banner.innerHTML = '<div class="banner-title">金额对不上，请核对</div>' +
        issues.map(function (text) {
          return '<div class="banner-line">• ' + esc(text) + '</div>';
        }).join('');
    } else {
      banner.hidden = true;
      banner.innerHTML = '';
    }
  }

  var warn = $('#ocrWarn');
  if (warn) {
    if (order.warnings && order.warnings.length) {
      warn.hidden = false;
      warn.innerHTML = '<div class="banner-title">识别程序提示（仅供参考，请人工确认）</div>' +
        order.warnings.map(function (text) {
          return '<div class="banner-line">• ' + esc(text) + '</div>';
        }).join('');
    } else {
      warn.hidden = true;
      warn.innerHTML = '';
    }
  }

  updateDetailTotals();
}

function updateDetailTotals() {
  var order = currentOrder();
  if (!order) return;
  var laborSum = sumAmount(order.labor);
  var partsSum = sumAmount(order.parts);

  var laborEl = $('#laborSumText');
  if (laborEl) {
    laborEl.textContent = '¥' + fmt2(laborSum);
    var declaredLabor = parseNum(order.fields['工时费合计']);
    laborEl.classList.toggle('bad', laborSum > 0 && declaredLabor !== null &&
      Math.abs(declaredLabor - laborSum) > 0.01);
  }
  var partsEl = $('#partsSumText');
  if (partsEl) {
    partsEl.textContent = '¥' + fmt2(partsSum);
    var declaredParts = parseNum(order.fields['材料费合计']);
    partsEl.classList.toggle('bad', partsSum > 0 && declaredParts !== null &&
      Math.abs(declaredParts - partsSum) > 0.01);
  }
}

/* ============================== 10. 图片预览 ============================== */

function renderImage() {
  var order = currentOrder();
  var img = $('#previewImg');
  var empty = $('#imageEmpty');
  var title = $('#imageTitle');
  var index = currentIndex();

  if (title) {
    title.textContent = order && index >= 0
      ? '维修单原图（' + (index + 1) + '/' + state.orders.length + '）'
      : '维修单原图';
  }

  if (!order) {
    if (img) { img.hidden = true; img.removeAttribute('src'); }
    if (empty) empty.hidden = false;
    return;
  }

  if (empty) empty.hidden = true;
  if (!img) return;
  img.hidden = false;
  if (img.getAttribute('src') !== order.url) {
    img.setAttribute('src', order.url);
  }
  img.style.transform = '';
  applyImageTransform();
}

/* 按旋转角度和缩放比例计算图片的最大显示尺寸，保证“适应窗口” */
function applyImageTransform() {
  var order = currentOrder();
  var img = $('#previewImg');
  var stage = $('#imageStage');
  if (!order || !img || !stage || img.hidden) return;

  var padding = 24;
  var stageWidth = Math.max(120, stage.clientWidth - padding);
  var stageHeight = Math.max(120, stage.clientHeight - padding);
  var rotation = ((order.view.rot % 360) + 360) % 360;
  var rotated = rotation === 90 || rotation === 270;

  /* 缩放通过放大“最大显示尺寸”实现，让滚动区域包含整张图片（不用 scale 以避免裁剪） */
  var zoom = order.view.zoom || 1;
  img.style.maxWidth = Math.round((rotated ? stageHeight : stageWidth) * zoom) + 'px';
  img.style.maxHeight = Math.round((rotated ? stageWidth : stageHeight) * zoom) + 'px';
  img.style.transform = 'rotate(' + rotation + 'deg)';
  var zoomLabel = $('#zoomLabel');
  if (zoomLabel) zoomLabel.textContent = Math.round(zoom * 100) + '%';
}

function rotateImage(delta) {
  var order = currentOrder();
  if (!order) return;
  order.view.rot = ((order.view.rot + delta) % 360 + 360) % 360;
  applyImageTransform();
}

function zoomImage(factor) {
  var order = currentOrder();
  if (!order) return;
  var next = Math.round((order.view.zoom || 1) * factor * 100) / 100;
  next = Math.min(4, Math.max(0.4, next));
  order.view.zoom = next;
  applyImageTransform();
}

function fitImage() {
  var order = currentOrder();
  if (!order) return;
  order.view.zoom = 1;
  applyImageTransform();
  var stage = $('#imageStage');
  if (stage) { stage.scrollTop = 0; stage.scrollLeft = 0; }
}

/* ============================== 11. 确认与导出 ============================== */

function fieldIssues(order) {
  var issues = [];
  Object.keys(FIELD_DEF_MAP).forEach(function (key) {
    var value = textOf(order.fields[key]);
    if (!value) {
      if (REQUIRED_KEYS.indexOf(key) >= 0) issues.push({ key: key, message: key + '必填' });
    } else if (DATE_KEYS.indexOf(key) >= 0) {
      var normalized = normalizeDate(value);
      var stamp = Date.parse(normalized + 'T00:00:00Z');
      if (!/^[1-9]\d{3}-\d{2}-\d{2}$/.test(normalized) ||
          !isFinite(stamp) || new Date(stamp).toISOString().slice(0, 10) !== normalized) {
        issues.push({ key: key, message: key + '无效，请填写真实日期' });
      }
    } else if (NUMERIC_FIELDS.indexOf(key) >= 0 && parseNum(value) === null) {
      issues.push({ key: key, message: key + '必须是有效数字' });
    }
  });
  return issues;
}

function detailIssues(order) {
  var issues = [];
  var count = 0;
  ['labor', 'parts'].forEach(function (type) {
    var keys = type === 'labor' ? ['工时数量', '工时单价', '金额'] : ['数量', '单价', '金额'];
    var label = type === 'labor' ? '工时' : '配件';
    order[type].forEach(function (row, index) {
      if (isDetailRowEmpty(row)) return;
      count++;
      keys.forEach(function (key) {
        if (textOf(row[key]) && parseNum(row[key]) === null) {
          issues.push(label + '第 ' + (index + 1) + ' 行的' + key + '必须是有效数字');
        }
      });
    });
  });
  if (!count) issues.push('没有工时或配件明细，请补录');
  return issues;
}

function focusField(key) {
  var input = findFieldInput(key);
  if (!input) return;
  input.focus();
  if (input.scrollIntoView) input.scrollIntoView({ block: 'center' });
}

/* 确认本张并跳到下一张未确认的单据 */
function confirmAndNext() {
  var order = currentOrder();
  if (!order) return;

  if (order.status === 'pending' || order.status === 'ocr') {
    toast('请等这张照片识别完成后再核对。', true);
    return;
  }

  var invalidFields = fieldIssues(order);
  var issues = invalidFields.map(function (issue) { return issue.message; })
    .concat(detailIssues(order), moneyIssues(order));
  if (issues.length) {
    alert('请检查这张单据：\n' + issues.join('\n'));
    if (invalidFields.length) focusField(invalidFields[0].key);
    return;
  }

  order.status = 'confirmed';
  renderQueue();
  renderForm();
  updateStepBar();
  updateFooter();
  updateButtons();
  updateOcrProgress();

  var next = null;
  for (var i = 0; i < state.orders.length; i++) {
    if (state.orders[i].status !== 'confirmed') { next = state.orders[i]; break; }
  }
  if (next) {
    selectOrder(next.id);
  } else {
    toast('这一批单据都核对完了，可以点“导出SRM表格”');
  }
}

function selectOrder(id) {
  if (state.currentId === id) {
    updateFooter();
    return;
  }
  state.currentId = id;
  renderQueue();
  renderCurrent();
  updateStepBar();
  updateFooter();
}

/* 组装导出用的单据 JSON（严格按接口契约的字段名） */
function orderToPayload(order) {
  var fields = {};
  FIELD_GROUPS.forEach(function (group) {
    group.fields.forEach(function (field) {
      var key = field.key;
      var raw = textOf(order.fields[key]);
      if (raw === '') {
        fields[key] = null;
        return;
      }
      if (NUMERIC_FIELDS.indexOf(key) >= 0) {
        var number = parseNum(raw);
        fields[key] = number === null ? raw : number;
      } else if (DATE_KEYS.indexOf(key) >= 0) {
        fields[key] = normalizeDate(raw);
      } else {
        fields[key] = raw;
      }
    });
  });
  if (!fields['维修类型']) {
    fields['维修类型'] = textOf(state.settings['维修类型默认']) || '维修';
  }

  var labor = order.labor.filter(function (row) { return !isDetailRowEmpty(row); }).map(function (row) {
    return {
      '名称': textOf(row['名称']),
      '工时数量': parseNum(row['工时数量']),
      '工时单价': parseNum(row['工时单价']),
      '金额': parseNum(row['金额'])
    };
  });
  var parts = order.parts.filter(function (row) { return !isDetailRowEmpty(row); }).map(function (row) {
    return {
      '名称': textOf(row['名称']),
      '单位': textOf(row['单位']),
      '数量': parseNum(row['数量']),
      '单价': parseNum(row['单价']),
      '金额': parseNum(row['金额'])
    };
  });

  return {
    file: order.file.name,
    fields: fields,
    labor: labor,
    parts: parts
  };
}

function isDetailRowEmpty(row) {
  return textOf(row['名称']) === '' &&
    textOf(row['单位']) === '' &&
    textOf(row['数量']) === '' &&
    textOf(row['工时数量']) === '' &&
    textOf(row['单价']) === '' &&
    textOf(row['工时单价']) === '' &&
    textOf(row['金额']) === '';
}

async function exportOrders() {
  if (!state.orders.length) {
    alert('还没有照片，请先添加维修单照片。');
    return;
  }
  if (state.exporting) return;

  var unconfirmed = state.orders.filter(function (order) { return order.status !== 'confirmed'; });
  if (unconfirmed.length) {
    var names = unconfirmed.slice(0, 8).map(function (order) { return order.file.name; });
    alert('还有 ' + unconfirmed.length + ' 张单据待核对：\n' +
      names.join('\n') + (unconfirmed.length > names.length ? '\n…' : ''));
    selectOrder(unconfirmed[0].id);
    return;
  }

  state.exporting = true;
  var button = $('#btnExport');
  var originalText = button ? button.textContent : '导出SRM表格';
  if (button) { button.disabled = true; button.textContent = '正在导出…'; }

  try {
    var payload = {
      orders: state.orders.map(orderToPayload),
      settings: Object.assign({}, state.settings)
    };
    var res = await fetch(API.export, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    var contentType = res.headers.get('Content-Type') || '';

    if (!res.ok || contentType.indexOf('json') >= 0) {
      var data = await readJson(res);
      if (data && data.ok === false) throw new Error(data.error || '导出失败');
      if (!res.ok) throw new Error((data && data.error) || ('导出服务返回错误（HTTP ' + res.status + '）'));
      throw new Error('导出服务没有返回 Excel 文件');
    }

    var blob = await res.blob();
    if (!blob || !blob.size) throw new Error('导出的文件内容是空的');
    var filename = filenameFromDisposition(res.headers.get('Content-Disposition')) ||
      ('车辆维修单_' + timestampText() + '.xlsx');
    downloadBlob(blob, filename);
    toast('已导出 ' + res.headers.get('X-Order-Count') + ' 张单据，共 ' +
      res.headers.get('X-Row-Count') + ' 行明细');
  } catch (e) {
    alert('导出失败：' + errorText(e));
  } finally {
    state.exporting = false;
    if (button) {
      button.disabled = state.orders.length === 0;
      button.textContent = originalText;
    }
  }
}

/* 从 Content-Disposition 里取出文件名（兼容 filename* 和 filename） */
function filenameFromDisposition(header) {
  if (!header) return null;
  var match = /filename\*\s*=\s*([^;]+)/i.exec(header);
  if (match) {
    var value = match[1].trim().replace(/^"|"$/g, '');
    var utf8 = /^UTF-8''(.+)$/i.exec(value);
    if (utf8) value = utf8[1];
    try { return decodeURIComponent(value); } catch (e) { return value; }
  }
  match = /filename\s*=\s*"?([^";]+)"?/i.exec(header);
  if (match) {
    var name = match[1].trim();
    try { return decodeURIComponent(name); } catch (e) { return name; }
  }
  return null;
}

function downloadBlob(blob, filename) {
  var url = URL.createObjectURL(blob);
  var link = document.createElement('a');
  link.href = url;
  link.download = filename || '车辆维修单.xlsx';
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  setTimeout(function () {
    if (link.parentNode) link.parentNode.removeChild(link);
    URL.revokeObjectURL(url);
  }, 4000);
}

/* ============================== 12. 界面状态刷新 ============================== */

function updateStepBar() {
  var total = state.orders.length;
  var confirmed = state.orders.filter(function (order) { return order.status === 'confirmed'; }).length;
  var current = total === 0 ? 1 : (confirmed === total ? 3 : 2);
  $all('#stepBar li').forEach(function (item) {
    var step = Number(item.getAttribute('data-step'));
    item.classList.toggle('current', step === current);
    item.classList.toggle('done', total > 0 && step < current);
  });
}

function updateButtons() {
  var order = currentOrder();
  var confirmButton = $('#btnConfirm');
  var exportButton = $('#btnExport');
  if (confirmButton) confirmButton.disabled = !order;
  if (exportButton) exportButton.disabled = state.orders.length === 0 || state.exporting;

  var imageButtons = ['#btnRotL', '#btnRotR', '#btnFit', '#btnZoomIn', '#btnZoomOut'];
  imageButtons.forEach(function (selector) {
    var button = $(selector);
    if (button) button.disabled = !order;
  });
}

function updateFooter() {
  var total = state.orders.length;
  var confirmed = state.orders.filter(function (order) { return order.status === 'confirmed'; }).length;
  var review = state.orders.filter(function (order) { return order.status === 'review'; }).length;
  var failed = state.orders.filter(function (order) { return order.status === 'failed'; }).length;
  var pending = state.orders.filter(function (order) {
    return order.status === 'pending' || order.status === 'ocr';
  }).length;

  var counts = $('#statusCounts');
  if (counts) {
    if (!total) {
      counts.textContent = '还没有照片';
    } else {
      var parts = ['共 ' + total + ' 张', '已核对 ' + confirmed + ' 张'];
      if (review) parts.push('待核对 ' + review + ' 张');
      if (failed) parts.push('识别失败 ' + failed + ' 张');
      if (pending) parts.push('待识别/识别中 ' + pending + ' 张');
      counts.textContent = parts.join(' · ');
    }
  }

  var note = $('#actionsNote');
  if (note) {
    if (!total) {
      note.textContent = '共 0 张 · 已核对 0 张';
    } else {
      var index = currentIndex();
      note.textContent = index >= 0
        ? '当前第 ' + (index + 1) + ' 张，共 ' + total + ' 张 · 已核对 ' + confirmed + ' 张'
        : '共 ' + total + ' 张 · 已核对 ' + confirmed + ' 张';
    }
  }
}

function updateOcrProgress() {
  var box = $('#ocrProgress');
  var bar = $('#ocrBar');
  var text = $('#ocrText');
  if (!box) return;

  var total = state.orders.length;
  if (!total) { box.hidden = true; return; }

  var active = null;
  for (var i = 0; i < state.orders.length; i++) {
    if (state.orders[i].status === 'ocr') { active = state.orders[i]; break; }
  }
  var done = state.orders.filter(function (order) {
    return order.status !== 'pending' && order.status !== 'ocr';
  }).length;
  var pending = state.orders.filter(function (order) { return order.status === 'pending'; }).length;

  if (!state.ocrBusy && !active) {
    box.hidden = true;
    return;
  }

  box.hidden = false;
  if (bar) bar.style.width = Math.round((done / total) * 100) + '%';
  if (text) {
    if (active) {
      text.textContent = '正在识别 ' + (done + 1) + '/' + total + '：' + active.file.name;
    } else {
      text.textContent = '还剩下 ' + pending + ' 张待识别…';
    }
  }
}

/* ============================== 13. 弹窗与提示 ============================== */

function openModal(id) {
  var modal = document.getElementById(id);
  if (!modal) return;
  modal.hidden = false;
  document.body.classList.add('modal-open');
  var focusTarget = modal.querySelector('input, select, button:not(.icon-btn)');
  if (focusTarget) setTimeout(function () { focusTarget.focus(); }, 30);
}

function closeModal(id) {
  var modal = document.getElementById(id);
  if (!modal) return;
  modal.hidden = true;
  document.body.classList.remove('modal-open');
}

/* ============================== 14. 事件绑定与初始化 ============================== */

function pickFiles() {
  var input = $('#fileInput');
  if (input) input.click();
}

function onQueueClick(event) {
  if (!(event.target instanceof Element)) return;
  var deleteButton = event.target.closest('[data-del]');
  if (deleteButton) {
    removeOrder(Number(deleteButton.getAttribute('data-del')));
    return;
  }
  var item = event.target.closest('.qitem');
  if (item) selectOrder(Number(item.getAttribute('data-id')));
}

function onFormInput(event) {
  var target = event.target;
  if (!target || !target.getAttribute) return;
  if (target.getAttribute('data-key')) {
    handleFieldInput(target);
    return;
  }
  if (target.getAttribute('data-f')) {
    handleDetailInput(target);
  }
}

function onFormFocusOut(event) {
  var target = event.target;
  if (!target || !target.getAttribute) return;
  if (target.getAttribute('data-key')) handleFieldBlur(target);
}

function onFormClick(event) {
  var target = event.target;
  if (!(target instanceof Element)) return;

  var addButton = target.closest('[data-add]');
  if (addButton) {
    addDetailRow(addButton.getAttribute('data-add'));
    return;
  }
  var deleteButton = target.closest('[data-del-row]');
  if (deleteButton) {
    var table = deleteButton.closest('table');
    if (table) {
      deleteDetailRow(table.getAttribute('data-type'),
        Number(deleteButton.getAttribute('data-del-row')));
    }
    return;
  }
  if (target.closest('#btnRetryOcr')) {
    retryOcr();
  }
}

function hasFileDrag(event) {
  var dataTransfer = event.dataTransfer;
  if (!dataTransfer) return false;
  var types = dataTransfer.types;
  if (!types) return false;
  for (var i = 0; i < types.length; i++) {
    if (types[i] === 'Files') return true;
  }
  return false;
}

function bindEvents() {
  var addButton = $('#btnAdd');
  if (addButton) addButton.addEventListener('click', pickFiles);

  var emptyPick = $('#btnEmptyPick');
  if (emptyPick) emptyPick.addEventListener('click', pickFiles);

  var dropZone = $('#dropZone');
  if (dropZone) {
    dropZone.addEventListener('click', pickFiles);
    dropZone.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        pickFiles();
      }
    });
  }

  var fileInput = $('#fileInput');
  if (fileInput) {
    fileInput.addEventListener('change', function () {
      if (fileInput.files && fileInput.files.length) addFiles(fileInput.files);
      fileInput.value = '';
    });
  }

  var queueList = $('#queueList');
  if (queueList) queueList.addEventListener('click', onQueueClick);

  var formBody = $('#formBody');
  if (formBody) {
    formBody.addEventListener('input', onFormInput);
    formBody.addEventListener('change', onFormInput);
    formBody.addEventListener('focusout', onFormFocusOut);
    formBody.addEventListener('click', onFormClick);
  }

  var rotLeft = $('#btnRotL');
  if (rotLeft) rotLeft.addEventListener('click', function () { rotateImage(-90); });
  var rotRight = $('#btnRotR');
  if (rotRight) rotRight.addEventListener('click', function () { rotateImage(90); });
  var fit = $('#btnFit');
  if (fit) fit.addEventListener('click', fitImage);
  var zoomIn = $('#btnZoomIn');
  if (zoomIn) zoomIn.addEventListener('click', function () { zoomImage(1.25); });
  var zoomOut = $('#btnZoomOut');
  if (zoomOut) zoomOut.addEventListener('click', function () { zoomImage(0.8); });

  var confirmButton = $('#btnConfirm');
  if (confirmButton) confirmButton.addEventListener('click', confirmAndNext);
  var exportButton = $('#btnExport');
  if (exportButton) exportButton.addEventListener('click', exportOrders);

  var reconnect = $('#btnReconnect');
  if (reconnect) reconnect.addEventListener('click', function () { checkHealth(true); });

  var helpButton = $('#btnHelp');
  if (helpButton) helpButton.addEventListener('click', function () { openModal('helpModal'); });
  var settingsButton = $('#btnSettings');
  if (settingsButton) settingsButton.addEventListener('click', openSettings);
  var settingsCancel = $('#btnSettingsCancel');
  if (settingsCancel) settingsCancel.addEventListener('click', function () { closeModal('settingsModal'); });
  var settingsSave = $('#btnSettingsSave');
  if (settingsSave) settingsSave.addEventListener('click', saveSettings);

  /* 弹窗关闭按钮 / 遮罩 */
  document.addEventListener('click', function (event) {
    if (!(event.target instanceof Element)) return;
    var closer = event.target.closest('[data-close]');
    if (closer) closeModal(closer.getAttribute('data-close'));
  });

  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape') {
      ['settingsModal', 'helpModal'].forEach(function (id) {
        var modal = document.getElementById(id);
        if (modal && !modal.hidden) closeModal(id);
      });
    }
  });

  /* 整页支持拖入照片 */
  var dragDepth = 0;
  document.addEventListener('dragenter', function (event) {
    if (!hasFileDrag(event)) return;
    event.preventDefault();
    dragDepth++;
    showDropOverlay(true);
  });
  document.addEventListener('dragover', function (event) {
    if (!hasFileDrag(event)) return;
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
  });
  document.addEventListener('dragleave', function (event) {
    if (!hasFileDrag(event)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) showDropOverlay(false);
  });
  document.addEventListener('drop', function (event) {
    if (!hasFileDrag(event)) return;
    event.preventDefault();
    dragDepth = 0;
    showDropOverlay(false);
    if (event.dataTransfer && event.dataTransfer.files) addFiles(event.dataTransfer.files);
  });

  window.addEventListener('resize', debounce(applyImageTransform, 120));
}

function showDropOverlay(show) {
  var overlay = $('#dropOverlay');
  if (overlay) overlay.hidden = !show;
  var dropZone = $('#dropZone');
  if (dropZone) dropZone.classList.toggle('drag', show);
}

function init() {
  loadSettingsCache();
  bindEvents();
  renderSettingsForm();
  renderQueue();
  renderCurrent();
  updateStepBar();
  updateFooter();
  updateButtons();
  updateOcrProgress();
  renderConnection();
  checkHealth(false);
  fetchSettings();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
