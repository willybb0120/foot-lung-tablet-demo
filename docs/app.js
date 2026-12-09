/* 足印心肺功能預測 Demo：照片 → 整腳 UNet 分割 → 幾何量測 → 蒸餾 MLP 預測 FEV1/FVC。全部在瀏覽器本機執行。 */
'use strict';

const MIN_FOOT_AREA_RATIO = 0.01;      // 連通區塊至少佔畫面 1% 才算腳
const HEEL_FRACTION = 1 / 3;           // L3：腳跟端 1/3 內的最寬處
const BINS = 100;

const $ = (id) => document.getElementById(id);
const state = {
  unet: null, mlp: null, provider: '',
  img: null, W: 0, H: 0, gray: null, mask: null,
  feet: [], swapped: false, pxPerCm: null, calibPts: null,
};

/* ---------- 模型載入 ---------- */
async function loadModels() {
  ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;   // 必須是絕對網址
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const mlpResp = await fetch('models/lung_student.json');
  state.mlp = await mlpResp.json();
  const providers = [];
  if ('gpu' in navigator) providers.push('webgpu');
  providers.push('wasm');
  for (const p of providers) {
    try {
      state.unet = await ort.InferenceSession.create('models/unet_foot_fp16.onnx', { executionProviders: [p] });
      state.provider = p;
      break;
    } catch (e) { console.warn('provider failed', p, e); }
  }
  if (!state.unet) throw new Error('無法載入 UNet 模型');
  setStatus(`模型就緒（${state.provider === 'webgpu' ? 'WebGPU' : 'CPU/WASM'}）`, true);
}

function setStatus(text, ok = false) { const s = $('status'); s.textContent = text; s.classList.toggle('ok', ok); }

/* ---------- 影像前處理 ---------- */
function prepareImage(img) {
  const long = Math.max(img.naturalWidth, img.naturalHeight);
  const k = parseInt($('res').value, 10) / long;   // 模型輸入長邊（像素），會取 16 的倍數
  const W = Math.max(16, Math.floor(img.naturalWidth * k / 16) * 16);
  const H = Math.max(16, Math.floor(img.naturalHeight * k / 16) * 16);
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, W, H);
  const rgba = ctx.getImageData(0, 0, W, H).data;
  const gray = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    // 與 PIL convert('L') 相同的係數
    gray[i] = (rgba[4 * i] * 299 + rgba[4 * i + 1] * 587 + rgba[4 * i + 2] * 114) / 1000 / 255;
  }
  Object.assign(state, { img, W, H, gray });
}

async function segment() {
  const { W, H, gray } = state;
  const t0 = performance.now();
  const out = await state.unet.run({ image: new ort.Tensor('float32', gray, [1, 1, H, W]) });
  const logits = out.logits.data;
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) mask[i] = logits[i] > 0 ? 1 : 0;   // sigmoid > 0.5
  state.mask = mask;
  return performance.now() - t0;
}

/* ---------- 連通區塊 ---------- */
function components(mask, W, H) {
  const lab = new Int32Array(W * H); const comps = []; let next = 1;
  const stack = new Int32Array(W * H);
  for (let s = 0; s < W * H; s++) {
    if (!mask[s] || lab[s]) continue;
    let sp = 0; stack[sp++] = s; lab[s] = next; const pix = [];
    while (sp) {
      const p = stack[--sp]; pix.push(p);
      const x = p % W, y = (p / W) | 0;
      if (x > 0 && mask[p - 1] && !lab[p - 1]) { lab[p - 1] = next; stack[sp++] = p - 1; }
      if (x < W - 1 && mask[p + 1] && !lab[p + 1]) { lab[p + 1] = next; stack[sp++] = p + 1; }
      if (y > 0 && mask[p - W] && !lab[p - W]) { lab[p - W] = next; stack[sp++] = p - W; }
      if (y < H - 1 && mask[p + W] && !lab[p + W]) { lab[p + W] = next; stack[sp++] = p + W; }
    }
    comps.push(pix); next++;
  }
  return comps;
}

/* ---------- 單腳幾何量測（像素） ---------- */
function measureFoot(pix, W) {
  const n = pix.length; let cx = 0, cy = 0;
  for (const p of pix) { cx += p % W; cy += (p / W) | 0; }
  cx /= n; cy /= n;
  let sxx = 0, syy = 0, sxy = 0;
  for (const p of pix) { const dx = p % W - cx, dy = ((p / W) | 0) - cy; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
  // 2x2 共變異矩陣的主特徵向量 = 腳的長軸
  const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  let ax = [Math.cos(th), Math.sin(th)];
  const prof = (axis) => {
    const perp = [-axis[1], axis[0]];
    const t = new Float32Array(n), w = new Float32Array(n);
    let tmin = Infinity, tmax = -Infinity;
    for (let i = 0; i < n; i++) {
      const dx = pix[i] % W - cx, dy = ((pix[i] / W) | 0) - cy;
      t[i] = dx * axis[0] + dy * axis[1]; w[i] = dx * perp[0] + dy * perp[1];
      if (t[i] < tmin) tmin = t[i]; if (t[i] > tmax) tmax = t[i];
    }
    const lo = new Float32Array(BINS).fill(Infinity), hi = new Float32Array(BINS).fill(-Infinity), cnt = new Int32Array(BINS);
    const span = tmax - tmin || 1;
    for (let i = 0; i < n; i++) {
      const b = Math.min(BINS - 1, Math.floor((t[i] - tmin) / span * BINS));
      cnt[b]++; if (w[i] < lo[b]) lo[b] = w[i]; if (w[i] > hi[b]) hi[b] = w[i];
    }
    const width = Array.from({ length: BINS }, (_, b) => (cnt[b] > 2 ? hi[b] - lo[b] + 1 : 0));
    return { perp, tmin, tmax, lo, hi, width };
  };
  let P = prof(ax);
  // 腳趾端較寬：若最寬處落在前半段（靠 tmin），把軸反過來，使 bin 0 = 腳跟、bin 99 = 腳趾
  const argmax = (arr, a = 0, b = arr.length) => { let k = a; for (let i = a; i < b; i++) if (arr[i] > arr[k]) k = i; return k; };
  if (argmax(P.width) < BINS / 2) { ax = [-ax[0], -ax[1]]; P = prof(ax); }
  const bMax = argmax(P.width);
  const bHeel = argmax(P.width, 0, Math.round(BINS * HEEL_FRACTION));
  const center = (b) => P.tmin + (b + 0.5) / BINS * (P.tmax - P.tmin);
  const pt = (t, w) => [cx + ax[0] * t + P.perp[0] * w, cy + ax[1] * t + P.perp[1] * w];
  const segAt = (b) => [pt(center(b), P.lo[b]), pt(center(b), P.hi[b])];
  return {
    cx, cy, area: n,
    lengthPx: P.tmax - P.tmin, maxWidthPx: P.width[bMax], heelWidthPx: P.width[bHeel],
    lines: { length: [pt(P.tmin, 0), pt(P.tmax, 0)], max: segAt(bMax), heel: segAt(bHeel) },
  };
}

function analyse() {
  const { W, H, mask } = state;
  const comps = components(mask, W, H).filter((c) => c.length > W * H * MIN_FOOT_AREA_RATIO);
  comps.sort((a, b) => b.length - a.length);
  const feet = comps.slice(0, 2).map((c) => measureFoot(c, W));
  feet.sort((a, b) => a.cx - b.cx);   // 畫面左邊 = 左腳（腳趾朝上、由上往下拍）
  state.feet = feet;
}

/* ---------- 比例尺 ---------- */
function updateScale() {
  const v = $('paper').value;
  $('calib').hidden = v !== 'custom';
  if (v !== 'custom') { state.pxPerCm = Math.max(state.W, state.H) / parseFloat(v); state.calibPts = null; }
  $('scaleInfo').textContent = state.pxPerCm ? `${state.pxPerCm.toFixed(2)} px/cm（模型座標）` : '請點兩點校正';
}

/* ---------- 繪圖 ---------- */
function draw() {
  const { W, H, img, mask, feet } = state;
  const cv = $('view'); cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d');
  ctx.drawImage(img, 0, 0, W, H);
  const im = ctx.getImageData(0, 0, W, H); const d = im.data;
  for (let i = 0; i < W * H; i++) if (mask[i]) { d[4 * i] = d[4 * i] * 0.45; d[4 * i + 1] = d[4 * i + 1] * 0.45 + 140; d[4 * i + 2] = d[4 * i + 2] * 0.45 + 70; }
  ctx.putImageData(im, 0, 0);
  const names = sideNames();
  const line = (seg, color, label) => {
    ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(...seg[0]); ctx.lineTo(...seg[1]); ctx.stroke();
    ctx.font = 'bold 14px system-ui'; ctx.lineWidth = 4; ctx.strokeStyle = 'rgba(0,0,0,.75)';
    const [x, y] = seg[1]; ctx.strokeText(label, x + 4, y - 4); ctx.fillStyle = color; ctx.fillText(label, x + 4, y - 4);
  };
  feet.forEach((f, i) => {
    const s = names[i];
    line(f.lines.length, '#ffd400', `${s}1`); line(f.lines.max, '#00c2ff', `${s}2`); line(f.lines.heel, '#ff4fd8', `${s}3`);
  });
  if (state.calibPts) {
    ctx.fillStyle = '#ff3b30';
    state.calibPts.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 6, 0, Math.PI * 2); ctx.fill(); });
  }
}

const sideNames = () => (state.swapped ? ['R', 'L'] : ['L', 'R']);

/* ---------- 輸入欄位與預測 ---------- */
function fillInputs() {
  const box = $('inputs'); box.innerHTML = '';
  const vals = {};
  const names = sideNames();
  state.feet.forEach((f, i) => {
    const s = names[i], k = state.pxPerCm;
    vals[`${s}1`] = k ? f.lengthPx / k : NaN; vals[`${s}2`] = k ? f.maxWidthPx / k : NaN; vals[`${s}3`] = k ? f.heelWidthPx / k : NaN;
  });
  const prev = (id) => { const el = document.getElementById('in-' + id); return el ? el.value : ''; };
  const keep = { height: prev('height') || localStorage.getItem('height') || '', weight: prev('weight') || localStorage.getItem('weight') || '' };
  const fields = [['L1', 'L1 左腳長 (cm)'], ['L2', 'L2 左最寬 (cm)'], ['L3', 'L3 左腳跟寬 (cm)'], ['R1', 'R1 右腳長 (cm)'], ['R2', 'R2 右最寬 (cm)'], ['R3', 'R3 右腳跟寬 (cm)'], ['height', '身高 (cm)'], ['weight', '體重 (kg)']];
  for (const [id, label] of fields) {
    const l = document.createElement('label'); l.textContent = label;
    const inp = document.createElement('input'); inp.type = 'number'; inp.step = '0.01'; inp.id = 'in-' + id; inp.inputMode = 'decimal';
    const v = id in vals ? vals[id] : keep[id];
    inp.value = typeof v === 'number' ? (Number.isFinite(v) ? v.toFixed(2) : '') : v;
    l.appendChild(inp); box.appendChild(l);
  }
}

function predict() {
  const m = state.mlp; const x = [];
  for (const name of m.feature_names) {
    const v = parseFloat($('in-' + name).value);
    if (!Number.isFinite(v)) { alert(`請填入 ${name}`); return; }
    x.push(v);
  }
  localStorage.setItem('height', x[6]); localStorage.setItem('weight', x[7]);
  let h = x.map((v, i) => (v - m.x_mean[i]) / m.x_std[i]);
  const outOfRange = m.feature_names.filter((_, i) => Math.abs(h[i]) > 3);
  m.layers.forEach((L, li) => {
    h = L.W.map((row, j) => row.reduce((s, w, i) => s + w * h[i], L.b[j]));
    if (li < m.layers.length - 1) h = h.map((v) => Math.max(0, v));   // ReLU（假設）
  });
  const y = h.map((v, i) => v * m.y_std[i] + m.y_mean[i]);
  const [fev1, fvc] = y;
  const r = $('result'); r.hidden = false;
  r.innerHTML = `<div><span>FEV1</span><b>${fev1.toFixed(2)} L</b></div>
                 <div><span>FVC</span><b>${fvc.toFixed(2)} L</b></div>
                 <div><span>FEV1 / FVC</span><b>${(100 * fev1 / fvc).toFixed(1)} %</b></div>`;
  const w = $('warn');
  w.hidden = !outOfRange.length;
  w.textContent = outOfRange.length ? `注意：${outOfRange.join('、')} 超出訓練資料範圍（>3 個標準差），預測可信度低。請檢查比例尺或量測。` : '';
}

/* ---------- 流程 ---------- */
async function processImage(img) {
  setStatus('分割中…');
  prepareImage(img);
  const ms = await segment();
  const t1 = performance.now();
  analyse();
  updateScale();
  $('step-seg').hidden = false; $('step-pred').hidden = false; $('result').hidden = true; $('warn').hidden = true;
  draw(); fillInputs();
  $('timing').textContent = `UNet 推論 ${ms.toFixed(0)} ms（${state.provider}），量測 ${(performance.now() - t1).toFixed(0)} ms，偵測到 ${state.feet.length} 隻腳`;
  setStatus(state.feet.length === 2 ? '完成' : `只偵測到 ${state.feet.length} 隻腳，請重拍`, state.feet.length === 2);
  $('step-seg').scrollIntoView({ behavior: 'smooth' });
}

function loadImageFromUrl(url) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
}

$('file').addEventListener('change', async (e) => {
  const f = e.target.files[0]; if (!f) return;
  const url = URL.createObjectURL(f);
  try { await processImage(await loadImageFromUrl(url)); } catch (err) { console.error(err); setStatus('處理失敗：' + err.message); }
});
$('sample').addEventListener('click', async () => processImage(await loadImageFromUrl('sample/foot.jpg')));
$('paper').addEventListener('change', () => { updateScale(); draw(); fillInputs(); });
$('swap').addEventListener('click', () => { state.swapped = !state.swapped; draw(); fillInputs(); });
$('predict').addEventListener('click', predict);
$('res').addEventListener('change', () => { if (state.img) processImage(state.img); });
$('calib').addEventListener('click', () => { state.calibPts = []; state.pxPerCm = null; updateScale(); draw(); setStatus('在圖上點兩個已知距離的點'); });
$('view').addEventListener('pointerdown', (e) => {
  if (!state.calibPts || state.calibPts.length >= 2) return;
  const r = e.target.getBoundingClientRect();
  state.calibPts.push([(e.clientX - r.left) * state.W / r.width, (e.clientY - r.top) * state.H / r.height]);
  draw();
  if (state.calibPts.length === 2) {
    const cm = parseFloat(prompt('兩點之間的實際距離（cm）？', '42'));
    const [[x1, y1], [x2, y2]] = state.calibPts;
    if (cm > 0) { state.pxPerCm = Math.hypot(x2 - x1, y2 - y1) / cm; setStatus('比例尺已校正', true); }
    updateScale(); fillInputs();
  }
});

loadModels().catch((e) => { console.error(e); setStatus('模型載入失敗：' + e.message); });
if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
