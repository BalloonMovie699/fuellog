'use strict';
// FuelLog: fill-up logger that submits to Dad's "Gas Expenses" Google Form. Field ids: see CLAUDE.md.

// The form's address is not in this public code: formlock.js holds it scrambled (AES) with a 4-digit PIN.
// The phone asks for the PIN once, then remembers the unlocked address.
let FORM_URL = localStorage.getItem('fuellog.formUrl');
async function unlockForm(pw) {
  const L = window.FORM_LOCK, un = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  const base = await crypto.subtle.importKey('raw', new TextEncoder().encode(pw), 'PBKDF2', false, ['deriveKey']);
  const key = await crypto.subtle.deriveKey({ name: 'PBKDF2', salt: un(L.salt), iterations: L.iter, hash: 'SHA-256' },
    base, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
  const url = new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: un(L.iv) }, key, un(L.data)));
  if (!url.startsWith('https://docs.google.com/forms/')) throw new Error('bad');
  localStorage.setItem('fuellog.formUrl', url); FORM_URL = url;
}
// First-time setup is one screen: "Checking your PIN" (slow on purpose, so PINs cannot be guessed quickly),
// then a short speed test that picks how many processor cores the reader uses on THIS phone (Safari will not
// say). The speed test runs after the PIN check, not alongside it, so the check does not upset the timing.
// Phones that were unlocked before this existed get the speed test on their next open.
function setupScreen(msg, pct) {
  $('tune').hidden = false; $('tuneMsg').textContent = msg;
  const bar = $('tuneBar'); bar.style.transition = pct.slow ? 'width ' + pct.slow + 's ease-out' : 'width .3s';
  bar.style.width = (pct.to ?? pct) + '%';
}
async function tuneOnce(from = 0) {
  if (!window.tuneReader || window.readerTuned()) { $('tune').hidden = true; return; }
  setupScreen('Tuning the reader to this phone. One time only.', from);
  try { await tuneReader(f => setupScreen('Tuning the reader to this phone. One time only.', from + f * (100 - from))); } catch (e) {}
  $('tune').hidden = true;
}
function showLock() {
  $('lock').hidden = false; setTimeout(() => $('lockPw').focus(), 50);
  $('lockForm').onsubmit = async e => {
    e.preventDefault(); $('lockMsg').textContent = ''; $('lockPw').blur();
    setupScreen('Checking your PIN…', 0); await new Promise(r => setTimeout(r, 30));
    setupScreen('Checking your PIN…', { to: 25, slow: 4 });        // the check takes a few seconds; creep along meanwhile
    try { await unlockForm($('lockPw').value); }
    catch { $('tune').hidden = true; $('tuneBar').style.width = '0'; $('lockMsg').textContent = 'Wrong PIN. Try again.'; $('lockPw').select(); return; }
    $('lock').hidden = true; $('lockPw').value = '';
    if (navigator.onLine) flush();
    await tuneOnce(25);
  };
}
const F = { vehicle: 'entry.2581784', odo: 'entry.2711181', gal: 'entry.2671618',
            total: 'entry.2925875', station: 'entry.2165517', notes: 'entry.2006310' };
const VEHICLES = ['Jeep', 'BMW X5', 'Audi Q5', 'Blue Utility', 'Vespa GTS 300', 'BMW R1250GSA', 'Other'];
const STATIONS = ['BART', 'Chevron', 'Costco', 'Mash', 'Safeway', '76', 'Other'];
const DRY_RUN = new URLSearchParams(location.search).has('dry'); // ?dry = never really send

const $ = id => document.getElementById(id);
let vehicle = 'Jeep';
let photos = { receipt: null, dash: null };  // {blob, img}
let current = null;                          // which photo is in the framer
let box = null;                              // selection in image pixels
let marks = null;                            // numbers the reader found: [{quad, label}] (shown on the photo)
let crops = [];                              // training samples for this fill-up

// ---------- tiny IndexedDB wrapper ----------
const dbp = new Promise((res, rej) => {
  const r = indexedDB.open('fuellog', 1);
  r.onupgradeneeded = () => {
    const db = r.result;
    db.createObjectStore('queue', { keyPath: 'id' });
    db.createObjectStore('samples', { keyPath: 'id' });
    db.createObjectStore('meta');
  };
  r.onsuccess = () => res(r.result);
  r.onerror = () => rej(r.error);
});
async function tx(store, mode, fn) {
  const db = await dbp;
  return new Promise((res, rej) => {
    const t = db.transaction(store, mode);
    const req = fn(t.objectStore(store));
    t.oncomplete = () => res(req && req.result);
    t.onerror = () => rej(t.error);
  });
}
const put = (s, v, k) => tx(s, 'readwrite', st => st.put(v, k));
const del = (s, k) => tx(s, 'readwrite', st => st.delete(k));
const getAll = s => tx(s, 'readonly', st => st.getAll());
const get = (s, k) => tx(s, 'readonly', st => st.get(k));

// ---------- vehicle ----------
function drawVehicles() {
  $('vehicles').innerHTML = '';
  for (const v of VEHICLES) {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = v; b.className = v === vehicle ? 'on' : '';
    b.onclick = () => { vehicle = v; drawVehicles(); check(); };
    $('vehicles').append(b);
  }
}

// ---------- photos + framing ----------
async function loadPhoto(file, kind) {
  if (!file) return;
  const blob = await shrink(file, 2400);                // enough detail for small receipt print
  const img = await blobToImg(blob);
  photos[kind] = { blob, img };
  $(kind === 'receipt' ? 'photoReceipt' : 'photoDash').parentElement.classList.add('done');
  current = kind; box = null; marks = null;
  $('framer').hidden = false;
  drawFramer();
  if (kind === 'receipt') { readPumpOrReceipt(img); if (!stationFound) findStation(); }
  else $('ocrStatus').textContent = 'Drag a box around the mileage, then tap "Mileage".';
}
function blobToImg(blob) {
  return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = URL.createObjectURL(blob); });
}
async function shrink(file, max) {
  const img = await blobToImg(file);
  const s = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
  const c = document.createElement('canvas');
  c.width = Math.round(img.naturalWidth * s); c.height = Math.round(img.naturalHeight * s);
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
  return new Promise(r => c.toBlob(r, 'image/jpeg', 0.85));
}
function drawFramer() {
  const c = $('canvas'), img = photos[current].img;
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  if (box) {
    g.fillStyle = 'rgba(0,0,0,.45)';
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(img, box.x, box.y, box.w, box.h, box.x, box.y, box.w, box.h);
    g.strokeStyle = '#3fa877'; g.lineWidth = Math.max(3, c.width / 200);
    g.strokeRect(box.x, box.y, box.w, box.h);
  } else if (marks && current === 'receipt') {
    // show what the reader read, and where: a box round each number plus a label with its value
    const lw = Math.max(3, c.width / 250), fs = Math.max(16, Math.round(c.width / 30)), gap = lw * 1.5;
    g.font = `600 ${fs}px -apple-system, system-ui, sans-serif`; g.textBaseline = 'bottom';
    const shapes = marks.map(m => {
      const q = m.quad, cx = q.reduce((a, p) => a + p[0], 0) / 4, cy = q.reduce((a, p) => a + p[1], 0) / 4;
      const hgt = Math.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]), wid = Math.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]) || 1;
      // a straight box with the number's own size, centred where the reader found it (a slightly turned
      // reading would otherwise draw a tilted box over straight digits)
      const w2 = wid / 2 + 0.18 * hgt, h2 = hgt * 0.68, P = [[cx - w2, cy - h2], [cx + w2, cy - h2], [cx + w2, cy + h2], [cx - w2, cy + h2]];
      const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
      return { P, cy, r: { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) } };
    });
    g.strokeStyle = '#2fd27f'; g.lineWidth = lw;
    for (const sh of shapes) { g.beginPath(); sh.P.forEach(([x, y], k) => k ? g.lineTo(x, y) : g.moveTo(x, y)); g.closePath(); g.stroke(); }
    // Smart labels: try spots around the outline; take the one that covers no number, no other label and stays
    // inside the photo (or, if none is perfect, the one that covers the least)
    const over = (a, b) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
    const placed = [], canvasR = { x: 0, y: 0, w: c.width, h: c.height };
    marks.forEach((m, i) => {
      const R = shapes[i].r, tw = g.measureText(m.label).width + fs * 0.6, th = fs * 1.35;
      const spots = [[R.x, R.y - th - gap], [R.x, R.y + R.h + gap], [R.x + R.w - tw, R.y - th - gap], [R.x + R.w - tw, R.y + R.h + gap],
        [R.x - tw - gap, shapes[i].cy - th / 2], [R.x + R.w + gap, shapes[i].cy - th / 2], [R.x + gap, R.y + gap]];
      let best = null;
      for (const [x, y] of spots) {
        const L = { x, y, w: tw, h: th };
        const cost = shapes.reduce((a, sh) => a + over(L, sh.r), 0) * 10 + placed.reduce((a, p) => a + over(L, p), 0) * 10 + (tw * th - over(L, canvasR)) * 5;
        if (!best || cost < best.cost) best = { L, cost };
        if (cost === 0) break;
      }
      const L = best.L; placed.push(L);
      g.fillStyle = '#1f6f4a'; g.beginPath(); g.roundRect(L.x, L.y, L.w, L.h, fs * 0.25); g.fill();
      g.fillStyle = '#fff'; g.fillText(m.label, L.x + fs * 0.3, L.y + L.h - fs * 0.15);
    });
  }
}
(function setupDrag() {
  const c = $('canvas'); let start = null;
  const pt = e => { const r = c.getBoundingClientRect();
    return { x: (e.clientX - r.left) * c.width / r.width, y: (e.clientY - r.top) * c.height / r.height }; };
  c.addEventListener('pointerdown', e => { start = pt(e); c.setPointerCapture(e.pointerId); });
  c.addEventListener('pointermove', e => {
    if (!start) return; const p = pt(e);
    box = { x: Math.min(start.x, p.x), y: Math.min(start.y, p.y), w: Math.abs(p.x - start.x), h: Math.abs(p.y - start.y) };
    drawFramer();
  });
  c.addEventListener('pointerup', () => { start = null; if (box && (box.w < 10 || box.h < 10)) { box = null; drawFramer(); } });
})();

// ---------- reading numbers (free on-device reader; our own model replaces this later) ----------
let workerP = null;
function worker() {
  if (!workerP) workerP = Tesseract.createWorker('eng');
  return workerP;
}
// Clean up a photo (or a boxed part of it) before reading. Modes:
//  'gray'   - just enlarged grayscale (the reader does its own clean-up)
//  'local'  - black/white judged against each spot's surroundings: copes with shadows, glare, uneven light
//  'joined' - 'local' plus thickening, so the separate bars of pump/LCD digits join into whole digits
// Light-on-dark screens are flipped to dark-on-light automatically.
function prepare(img, b, mode = 'local', targetH = 120) {
  b = b || { x: 0, y: 0, w: img.naturalWidth, h: img.naturalHeight };
  const scale = Math.max(1, Math.min(4, targetH / b.h));
  const W = Math.round(b.w * scale), H = Math.round(b.h * scale);
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(img, b.x, b.y, b.w, b.h, 0, 0, W, H);
  const d = g.getImageData(0, 0, W, H), p = d.data, n = W * H;
  const gray = new Float32Array(n);
  for (let i = 0; i < n; i++) gray[i] = p[4 * i] * .299 + p[4 * i + 1] * .587 + p[4 * i + 2] * .114;
  let out = new Uint8Array(n);
  if (mode === 'gray') {
    let lo = 255, hi = 0; for (const v of gray) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const k = 255 / Math.max(1, hi - lo);
    for (let i = 0; i < n; i++) out[i] = (gray[i] - lo) * k;           // stretch contrast
    if (targetH > 0 && lightInk(gray)) for (let i = 0; i < n; i++) out[i] = 255 - out[i];
  } else {
    // local mean via an integral image
    const I = new Float64Array((W + 1) * (H + 1));
    for (let y = 0; y < H; y++) { let row = 0;
      for (let x = 0; x < W; x++) { row += gray[y * W + x]; I[(y + 1) * (W + 1) + x + 1] = I[y * (W + 1) + x + 1] + row; } }
    const r = Math.max(8, Math.round(Math.min(W, H) / (targetH ? 8 : 40)));  // whole receipt: small neighbourhoods
    // Boxed number: the digits are the minority, so if the brighter half of the picture is the smaller one,
    // the digits are light on a dark screen. Whole receipt: always dark print on paper.
    const light = targetH > 0 && lightInk(gray);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(W, x + r + 1), y0 = Math.max(0, y - r), y1 = Math.min(H, y + r + 1);
      const s = I[y1 * (W + 1) + x1] - I[y0 * (W + 1) + x1] - I[y1 * (W + 1) + x0] + I[y0 * (W + 1) + x0];
      const m = s / ((x1 - x0) * (y1 - y0)), v = gray[y * W + x];
      out[y * W + x] = (light ? v > m + 10 : v < m - 10) ? 0 : 255;    // ink stands out from its surroundings
    }
    if (mode === 'joined') {                                             // thicken ink to bridge segment gaps
      const k = Math.max(1, Math.round(H / 40));
      const t = new Uint8Array(out);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        if (t[y * W + x]) { for (let dy = -k; dy <= k && out[y * W + x]; dy++) for (let dx = -k; dx <= k; dx++) {
          const yy = y + dy, xx = x + dx;
          if (yy >= 0 && yy < H && xx >= 0 && xx < W && !t[yy * W + xx]) { out[y * W + x] = 0; break; } } }
      }
    }
  }
  for (let i = 0; i < n; i++) { p[4 * i] = p[4 * i + 1] = p[4 * i + 2] = out[i]; p[4 * i + 3] = 255; }
  g.putImageData(d, 0, 0);
  // white margin: the reader does much better when text does not touch the edge
  const m = Math.round(H * 0.15) + 10, c2 = document.createElement('canvas');
  c2.width = W + 2 * m; c2.height = H + 2 * m;
  const g2 = c2.getContext('2d'); g2.fillStyle = '#fff'; g2.fillRect(0, 0, c2.width, c2.height); g2.drawImage(c, m, m);
  return c2;
}
function lightInk(gray) {                       // Otsu split into dark/bright; bright smaller => light digits
  const h = new Array(256).fill(0); for (const v of gray) h[v | 0]++;
  const n = gray.length; let sum = 0; for (let i = 0; i < 256; i++) sum += i * h[i];
  let sB = 0, wB = 0, best = -1, t = 127;
  for (let i = 0; i < 256; i++) { wB += h[i]; if (!wB) continue; const wF = n - wB; if (!wF) break;
    sB += i * h[i]; const v = wB * wF * (sB / wB - (sum - sB) / wF) ** 2; if (v > best) { best = v; t = i; } }
  let bright = 0; for (const v of gray) if (v > t) bright++;
  return bright < n / 2;
}

// Our own reader for pump/LCD digits (the blocky 8-shaped kind). The general reader is bad at these,
// so look at each digit's 7 bars directly and decode which are lit.
const SEG = { '1111110': '0', '0110000': '1', '1101101': '2', '1111001': '3', '0110011': '4', '1011011': '5',
              '1011111': '6', '1110000': '7', '1110010': '7', '1111111': '8', '1111011': '9', '0011111': '6', '1110011': '9' };
function readSevenSeg(img, b) {
  const c = prepare(img, b, 'local', 120), W = c.width, H = c.height;
  const px = c.getContext('2d').getImageData(0, 0, W, H).data;
  const ink = (x, y) => px[4 * (y * W + x)] < 128;
  // main band of rows that contain ink
  const rows = []; for (let y = 0; y < H; y++) { let k = 0; for (let x = 0; x < W; x++) if (ink(x, y)) k++; rows.push(k); }
  let best = [0, 0], s = -1;
  for (let y = 0; y <= H; y++) { const on = y < H && rows[y] > 1;
    if (on && s < 0) s = y; if (!on && s >= 0) { if (y - s > best[1] - best[0]) best = [s, y]; s = -1; } }
  const [top, bot] = best, dh = bot - top;
  if (dh < 20) return null;
  // split into blobs by empty columns inside the band
  const cols = []; for (let x = 0; x < W; x++) { let k = 0; for (let y = top; y < bot; y++) if (ink(x, y)) k++; cols.push(k); }
  const blobs = []; s = -1;
  for (let x = 0; x <= W; x++) { const on = x < W && cols[x] > 0;
    if (on && s < 0) s = x; if (!on && s >= 0) { blobs.push([s, x]); s = -1; } }
  const frac = (x0, x1, y0, y1) => { let k = 0, n = 0;
    for (let y = Math.round(y0); y < Math.round(y1); y++) for (let x = Math.round(x0); x < Math.round(x1); x++) { n++; if (ink(x, y)) k++; }
    return n ? k / n : 0; };
  // full digit width = widest blob; a digit with no left bars (like 7) is lined up on the right
  const digitW = Math.max(0, ...blobs.map(([a, z]) => z - a).filter(w => w < dh));
  let out = '';
  for (let [x0, x1] of blobs) {
    const w = x1 - x0;
    let y0 = bot, y1 = top; for (let y = top; y < bot; y++) for (let x = x0; x < x1; x++) if (ink(x, y)) { y0 = Math.min(y0, y); y1 = Math.max(y1, y + 1); break; }
    if (y1 - y0 < dh * 0.3) { if (y0 > top + dh * 0.6 && w < dh * 0.3) out += '.'; continue; }   // decimal point / specks
    if (w < dh * 0.25) { out += '1'; continue; }                                                 // narrow = 1
    if (w < digitW * 0.85) x0 = x1 - digitW;
    y0 = top; y1 = bot; const h = dh;
    const dw = x1 - x0, X = t => x0 + dw * t, Y = t => y0 + h * t, on = f => f > 0.35 ? '1' : '0';
    const code = on(frac(X(.3), X(.7), Y(0), Y(.14))) + on(frac(X(.75), X(1), Y(.2), Y(.4))) +
                 on(frac(X(.75), X(1), Y(.6), Y(.8))) + on(frac(X(.3), X(.7), Y(.86), Y(1))) +
                 on(frac(X(0), X(.25), Y(.6), Y(.8))) + on(frac(X(0), X(.25), Y(.2), Y(.4))) +
                 on(frac(X(.3), X(.7), Y(.43), Y(.57)));
    out += SEG[code] || '?';
  }
  readSevenSeg.last = out;                                                              // for testing
  out = out.replace(/^\.+|\.+$/g, '');
  return /^\d+(\.\d+)?$/.test(out) && out.replace('.', '').length >= 2 ? out : null;
}

// Read one boxed number: try our LCD reader, then the general reader with several clean-ups,
// and keep the most confident reading that is a sensible number.
async function readNumber(img, b, field) {
  const plausibleFor = val => field === 'odo' ? /^\d{3,7}$/.test(val)
                     : field === 'gal' ? +val > 0.2 && +val < 80 : +val > 1 && +val < 500;
  let seg = null;
  try { const ls = segNumbers(img, b).sort((x, y) => y.h - x.h); if (ls.length) seg = ls[0].text; } catch (e) {}
  if (!seg || !plausibleFor(field === 'odo' ? seg.split('.')[0] : seg)) { try { seg = readSevenSeg(img, b); } catch (e) {} }
  if (seg && field === 'odo') seg = seg.split('.')[0];
  if (seg && plausibleFor(seg)) return seg;
  const w = await worker();
  await w.setParameters({ tessedit_char_whitelist: '0123456789.', tessedit_pageseg_mode: '7' });
  let best = null;
  for (const mode of ['local', 'joined', 'gray']) {
    const { data } = await w.recognize(prepare(img, b, mode));
    const nums = data.text.replace(/\s+/g, '').match(/\d+(\.\d+)?/g) || [];
    let val = nums.sort((a, z) => z.length - a.length)[0];
    if (!val) continue;
    if (field === 'odo') val = val.split('.')[0];
    const plausible = field === 'odo' ? val.length >= 3 && val.length <= 7
                    : field === 'gal' ? +val > 0.2 && +val < 80 : +val > 1 && +val < 500;
    const score = data.confidence + (plausible ? 40 : 0);
    if (!best || score > best.score) best = { val, score };
    if (plausible && data.confidence > 85) break;                       // good enough, stop early
  }
  return best ? best.val : '';
}
async function readBox(field) {
  if (!current) return;
  const img = photos[current].img;
  const b = box || { x: 0, y: 0, w: img.naturalWidth, h: img.naturalHeight };
  $('ocrStatus').textContent = 'Reading...';
  try {
    const val = await readNumber(img, b, field);
    $(field).value = field === 'odo' ? val.split('.')[0] : val;
    $('ocrStatus').textContent = val ? `Read "${val}". Check it, fix it if wrong.` : 'Could not read that. Try a tighter box, or type it.';
    crops = crops.filter(s => s.field !== field);
    crops.push({ field, read: val, crop: await cropBlob(img, b) });
    check();
  } catch (e) {
    $('ocrStatus').textContent = 'Reader not available (no signal?). Type the number, or try again later.';
  }
}
function cropBlob(img, b) {
  const c = document.createElement('canvas'); c.width = Math.round(b.w); c.height = Math.round(b.h);
  c.getContext('2d').drawImage(img, b.x, b.y, b.w, b.h, 0, 0, c.width, c.height);
  return new Promise(r => c.toBlob(r, 'image/jpeg', 0.9));
}
// A whole pump screen is read by our own reader; if it finds nothing, treat the photo as a receipt.
async function readPumpOrReceipt(img) {
  $('ocrStatus').textContent = 'Reading...';
  await new Promise(r => setTimeout(r, 30));                     // let the message show first
  let p = null; try { p = await (window.readPumpScreenFast ? readPumpScreenFast(img) : readPumpScreen(img)); } catch (e) {}
  if (p) {
    $('gal').value = p.gal; $('total').value = p.total;
    if (p.boxes && p.boxes.total && p.boxes.gal) {
      marks = [{ quad: p.boxes.total, label: 'Total $' + p.total }, { quad: p.boxes.gal, label: p.gal + ' gal' }];
      if (current === 'receipt' && !box) drawFramer();
    }
    setUnsure(!!p.unsure);
    $('ocrStatus').textContent = p.unsure
      ? 'This screen shows no price per gallon, so I could not double-check. Please check the orange numbers match the pump.'
      : 'Read the pump screen. Check the green boxes match the numbers.';
    check(); return;
  }
  return readWholeReceipt(img);
}
// "Please check": numbers read without the price to double-check them are orange until Luke confirms or edits them.
function setUnsure(on) {
  for (const id of ['gal', 'total']) $(id).parentElement.classList.toggle('unsure', on);
  $('confirmRead').hidden = !on;
}
function unsureLeft() { return ['gal', 'total'].some(id => $(id).parentElement.classList.contains('unsure')); }
$('confirmRead').onclick = () => { setUnsure(false); $('ocrStatus').textContent = 'Thanks, numbers confirmed.'; };
['gal', 'total'].forEach(id => $(id).addEventListener('input', () => {
  $(id).parentElement.classList.remove('unsure'); if (!unsureLeft()) $('confirmRead').hidden = true; }));
async function readWholeReceipt(img) {
  $('ocrStatus').textContent = 'Reading the receipt...';
  try {
    const w = await worker();
    await w.setParameters({ tessedit_char_whitelist: '', tessedit_pageseg_mode: '6' });
    const num = s => (s.replace(/(\d),(\d{2})\b/g, '$1.$2').replace(/\s*\.\s*/g, '.').match(/\d+\.\d+/g) || []).map(Number);
    let gal = null, total = null;
    for (const mode of ['local', 'gray']) {                              // second try only if something is missing
      const { data } = await w.recognize(prepare(img, null, mode, 0));
      for (const l of data.text.split('\n')) {
        const isPrice = /price|\/\s*gal|per\s*gal|ppg|\$\s*\/|@/i.test(l);
        if (gal == null && !isPrice && /ga[l1i]|volume|vol\b|qty|quantity/i.test(l)) gal = num(l).find(v => v > 0.2 && v < 80) ?? null;
        if (!isPrice && /tota[l1]|sale|amount|amt|fuel|purchase|due/i.test(l)) {
          const m = num(l).filter(v => v > 1 && v < 500); if (m.length) total = Math.max(total || 0, ...m); }
      }
      if (gal != null && total != null) break;
    }
    if (gal != null && !$('gal').value) $('gal').value = gal;
    if (total != null && !$('total').value) $('total').value = total.toFixed(2);
    $('ocrStatus').textContent = (gal != null || total != null)
      ? 'Filled what I could read. Check the numbers. For anything missing, drag a box around it.'
      : 'Could not find the numbers. Drag a box around each one and tap what it is.';
    check();
  } catch (e) {
    $('ocrStatus').textContent = 'Reader not available (no signal?). Type the numbers, or try again later.';
  }
}

// ---------- sanity checks ----------
async function check() {
  const odo = +$('odo').value, gal = +$('gal').value, tot = +$('total').value, msg = [];
  let warn = false;
  if (gal > 0 && tot > 0) {
    const ppg = tot / gal;
    msg.push(`$${ppg.toFixed(2)} per gallon`);
    if (ppg < 2.5 || ppg > 9) { warn = true; msg.push('that looks off, check gallons and price'); }
  }
  const last = await get('meta', 'odo:' + vehicle);
  if (odo && last) {
    if (odo <= last) { warn = true; msg.push(`mileage is not higher than last time (${last})`); }
    else if (odo - last > 1500) { warn = true; msg.push(`${odo - last} miles since last time, check mileage`); }
    else msg.push(`${odo - last} miles since last fill-up`);
  }
  $('check').textContent = msg.join(' · ');
  $('check').className = 'hint' + (warn ? ' warn' : '');
}
['odo', 'gal', 'total'].forEach(id => $(id).addEventListener('input', check));

// ---------- station from GPS (OpenStreetMap, free, no account) ----------
let stationFound = false;
const OVERPASS = ['https://overpass-api.de/api/interpreter', 'https://overpass.kumi.systems/api/interpreter',
                  'https://overpass.private.coffee/api/interpreter'];
function drawStations() {
  $('station').innerHTML = STATIONS.map(s => `<option>${s}</option>`).join('');
  $('station').onchange = () => { $('stationOther').hidden = $('station').value !== 'Other'; };
}
function findStation() {
  if (!navigator.geolocation) { $('stationStatus').textContent = 'No GPS here. Pick the station.'; return; }
  $('stationStatus').textContent = 'Finding the nearest station...';
  navigator.geolocation.getCurrentPosition(pos => lookupStation(pos.coords.latitude, pos.coords.longitude),
    () => { $('stationStatus').textContent = 'Location is off. Pick the station from the list.'; },
    { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 });
}
function fetchT(url, opts = {}, ms = 12000) {      // fetch with a time limit (works on older iPhones too)
  const c = new AbortController(); const t = setTimeout(() => c.abort(), ms);
  return fetch(url, { ...opts, signal: c.signal }).finally(() => clearTimeout(t));
}
async function fromNominatim(lat, lon) {
  const d = 0.004, dl = d / Math.cos(lat * Math.PI / 180);   // about 400 m each way
  const u = `https://nominatim.openstreetmap.org/search?amenity=fuel&format=jsonv2&limit=10&extratags=1&bounded=1` +
            `&viewbox=${lon - dl},${lat + d},${lon + dl},${lat - d}`;
  const r = await fetchT(u);
  if (!r.ok) throw new Error('nominatim ' + r.status);
  return (await r.json()).map(x => ({ lat: +x.lat, lon: +x.lon,
    tags: { name: x.name, brand: x.extratags && x.extratags.brand, operator: x.extratags && x.extratags.operator } }));
}
async function fromOverpass(server, lat, lon) {
  const q = `[out:json][timeout:15];nwr["amenity"="fuel"](around:400,${lat},${lon});out center tags;`;
  const r = await fetchT(server, { method: 'POST', body: 'data=' + encodeURIComponent(q),
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' } });
  if (!r.ok) throw new Error('overpass ' + r.status);
  return ((await r.json()).elements || []).map(e => ({ lat: e.lat ?? e.center.lat, lon: e.lon ?? e.center.lon, tags: e.tags }));
}
async function lookupStation(lat, lon) {
    try {
      // Each source returns [{lat, lon, tags}]. Nominatim first (reliable), Overpass servers as backup.
      let els = null;
      try { els = await fromNominatim(lat, lon); } catch (e) {}
      for (const server of OVERPASS) {
        if (els && els.length) break;
        try { els = await fromOverpass(server, lat, lon); } catch (e) {}
      }
      if (!els) throw new Error('no station server answered');
      if (!els.length) { $('stationStatus').textContent = 'No station found nearby. Pick it from the list.'; return; }
      const dist = e => Math.hypot(e.lat - lat, (e.lon - lon) * Math.cos(lat * Math.PI / 180));
      els.sort((a, b) => dist(a) - dist(b));
      const t = els[0].tags || {}, name = t.brand || t.name || t.operator || 'Unknown station';
      const hay = [t.brand, t.name, t.operator].filter(Boolean).join(' ').toLowerCase();
      const match = STATIONS.find(s => s !== 'Other' && new RegExp(`\\b${s.toLowerCase()}\\b`).test(hay));
      $('station').value = match || 'Other';
      $('stationOther').hidden = !!match;
      $('stationOther').value = match ? '' : name;
      stationFound = true;
      $('stationStatus').textContent = `Nearest: ${name}` + (match ? '' : ' (not on the list, so it is logged as "Other" with the name in Notes)');
    } catch (e) {
      $('stationStatus').textContent = 'Could not look up the station (no signal?). Pick it from the list.';
    }
}

// ---------- send / offline queue ----------
async function submit(entry) {
  let notes = entry.notes;
  const made = new Date(entry.created);
  if (made.toDateString() !== new Date().toDateString()) {
    notes = `Fill-up date: ${made.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })}` + (notes ? '. ' + notes : '');
  }
  const body = new URLSearchParams();
  body.set(F.vehicle, entry.vehicle);
  if (entry.odo) body.set(F.odo, entry.odo);
  if (entry.gal) body.set(F.gal, entry.gal);
  if (entry.total) body.set(F.total, entry.total);
  if (entry.station) body.set(F.station, entry.station);
  if (notes) body.set(F.notes, notes);
  if (DRY_RUN) { console.log('DRY RUN, not sent:', Object.fromEntries(body)); return; }
  if (!FORM_URL) throw new Error('locked');                      // not unlocked yet: keep it saved
  // Google does not let web pages read its reply; a network error means "not sent".
  await fetch(FORM_URL, { method: 'POST', mode: 'no-cors', body });
}
let flushing = false;
async function flush() {
  if (flushing) return; flushing = true;
  let sent = 0;
  try {
    const q = (await getAll('queue')).sort((a, b) => a.created - b.created);
    for (const e of q) {
      try { await submit(e); await del('queue', e.id); sent++; } catch (err) { break; }
    }
  } finally { flushing = false; }
  await updateInfo();
  return sent;
}
$('send').onclick = async () => {
  if (!$('odo').value && !$('gal').value && !$('total').value) { $('sendStatus').textContent = 'Nothing to send yet.'; return; }
  if (unsureLeft()) { $('sendStatus').textContent = 'Please check the orange numbers first, then tap "Numbers match".'; return; }
  const station = $('station').value;
  let notes = $('notes').value.trim();
  if (station === 'Other' && $('stationOther').value.trim()) notes = `Station: ${$('stationOther').value.trim()}` + (notes ? '. ' + notes : '');
  const entry = { id: Date.now() + '-' + Math.random().toString(36).slice(2, 7), created: Date.now(), vehicle,
    odo: $('odo').value.trim(), gal: $('gal').value.trim(), total: $('total').value.trim(), station, notes };
  await put('queue', entry);
  if (entry.odo) await put('meta', +entry.odo, 'odo:' + vehicle);
  await saveSamples(entry);
  const sent = navigator.onLine ? await flush() : 0;
  const left = (await getAll('queue')).length;
  $('sendStatus').textContent = left ? 'Saved on your phone. It will send by itself when you have signal.'
                                     : (DRY_RUN ? 'Test mode: not really sent.' : 'Fill-up logged.');
  if (sent || left) resetForm();
};
async function saveSamples(entry) {
  for (const s of crops) await put('samples', { id: entry.id + ':' + s.field, field: s.field, read: s.read,
    value: entry[s.field], crop: s.crop, created: entry.created });
  for (const k of ['receipt', 'dash']) if (photos[k])
    await put('samples', { id: entry.id + ':' + k, field: k, photo: photos[k].blob, entry, created: entry.created });
}
function resetForm() {
  ['odo', 'gal', 'total', 'notes', 'stationOther'].forEach(id => $(id).value = '');
  photos = { receipt: null, dash: null }; crops = []; current = null; box = null; stationFound = false;
  document.querySelectorAll('.tile').forEach(t => t.classList.remove('done'));
  marks = null; $('framer').hidden = true; $('ocrStatus').textContent = ''; $('check').textContent = ''; setUnsure(false);
  $('station').value = 'Chevron'; $('stationOther').hidden = true; $('stationStatus').textContent = '';
  vehicle = 'Jeep'; drawVehicles();
}
async function updateInfo() {
  const n = (await getAll('queue')).length;
  $('pendingBadge').hidden = !n; $('pendingBadge').textContent = `${n} waiting`;
  $('pendingInfo').textContent = n ? `${n} fill-up(s) saved, waiting for signal.` : 'Nothing waiting to send.';
  const s = await getAll('samples');
  $('trainInfo').textContent = `${s.filter(x => x.crop).length} framed numbers and ${s.filter(x => x.photo).length} photos saved for training our own reader.`;
}

// ---------- export training data ----------
const b64 = blob => new Promise(r => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(blob); });
$('export').onclick = async () => {
  const s = await getAll('samples'), out = [];
  for (const x of s) out.push({ ...x, crop: x.crop && await b64(x.crop), photo: x.photo && await b64(x.photo) });
  const file = new File([JSON.stringify(out)], `fuellog-training-${new Date().toISOString().slice(0, 10)}.json`, { type: 'application/json' });
  if (navigator.canShare && navigator.canShare({ files: [file] })) { try { await navigator.share({ files: [file] }); return; } catch (e) {} }
  const a = document.createElement('a'); a.href = URL.createObjectURL(file); a.download = file.name; a.click();
};

// ---------- wire up ----------
$('photoReceipt').onchange = e => loadPhoto(e.target.files[0], 'receipt');
$('photoDash').onchange = e => loadPhoto(e.target.files[0], 'dash');
document.querySelectorAll('[data-read]').forEach(b => b.onclick = () => readBox(b.dataset.read));
$('findStation').onclick = findStation;
$('flush').onclick = async () => { const n = await flush(); $('sendStatus').textContent = n ? `Sent ${n} saved fill-up(s).` : 'Nothing sent.'; };
window.addEventListener('online', flush);
document.addEventListener('visibilitychange', () => { if (!document.hidden && navigator.onLine) flush(); });
drawVehicles(); drawStations(); $('station').value = 'Chevron';
updateInfo(); if (navigator.onLine) flush();
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js');
if (DRY_RUN) $('send').textContent = 'Log Fill-Up (test mode)';
if (!FORM_URL && !DRY_RUN) showLock(); else setTimeout(tuneOnce, 300);
