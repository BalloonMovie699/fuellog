'use strict';
// FuelLog: fill-up logger that submits to Dad's "Gas Expenses" Google Form. Field ids: see CLAUDE.md.

const FORM_URL = 'https://docs.google.com/forms/d/e/1FAIpQLSfxhuCAQkUJtzLqSjoV4UjO4fyXzem-lG9fskZb4FbTzUtjug/formResponse';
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
  const blob = await shrink(file, 1600);
  const img = await blobToImg(blob);
  photos[kind] = { blob, img };
  $(kind === 'receipt' ? 'photoReceipt' : 'photoDash').parentElement.classList.add('done');
  current = kind; box = null;
  $('framer').hidden = false;
  drawFramer();
  if (kind === 'receipt') { readWholeReceipt(img); if (!stationFound) findStation(); }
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
// crop, enlarge, black-on-white: helps a lot with glowing pump digits
function prepare(img, b) {
  b = b || { x: 0, y: 0, w: img.naturalWidth, h: img.naturalHeight };
  const scale = Math.max(1, Math.min(4, 120 / b.h));
  const c = document.createElement('canvas');
  c.width = Math.round(b.w * scale); c.height = Math.round(b.h * scale);
  const g = c.getContext('2d');
  g.drawImage(img, b.x, b.y, b.w, b.h, 0, 0, c.width, c.height);
  const d = g.getImageData(0, 0, c.width, c.height), p = d.data;
  const hist = new Array(256).fill(0); let sum = 0;
  for (let i = 0; i < p.length; i += 4) { const v = (p[i] * 299 + p[i + 1] * 587 + p[i + 2] * 114) / 1000 | 0; p[i] = v; hist[v]++; sum += v; }
  const n = p.length / 4, t = otsu(hist, n), dark = sum / n < 110; // dark screen with light digits -> invert
  for (let i = 0; i < p.length; i += 4) { let v = p[i] > t ? 255 : 0; if (dark) v = 255 - v; p[i] = p[i + 1] = p[i + 2] = v; }
  g.putImageData(d, 0, 0);
  return c;
}
function otsu(h, n) {
  let sum = 0; for (let i = 0; i < 256; i++) sum += i * h[i];
  let sB = 0, wB = 0, best = 0, t = 127;
  for (let i = 0; i < 256; i++) {
    wB += h[i]; if (!wB) continue; const wF = n - wB; if (!wF) break;
    sB += i * h[i]; const mB = sB / wB, mF = (sum - sB) / wF, v = wB * wF * (mB - mF) ** 2;
    if (v > best) { best = v; t = i; }
  }
  return t;
}
async function readBox(field) {
  if (!current) return;
  const img = photos[current].img;
  const b = box || { x: 0, y: 0, w: img.naturalWidth, h: img.naturalHeight };
  $('ocrStatus').textContent = 'Reading...';
  try {
    const w = await worker();
    await w.setParameters({ tessedit_char_whitelist: '0123456789.,', tessedit_pageseg_mode: '7' });
    const { data } = await w.recognize(prepare(img, b));
    const nums = (data.text.replace(/,/g, '').match(/\d+(\.\d+)?/g) || []);
    const val = nums.sort((a, z) => z.length - a.length)[0] || '';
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
async function readWholeReceipt(img) {
  $('ocrStatus').textContent = 'Reading the receipt...';
  try {
    const w = await worker();
    await w.setParameters({ tessedit_char_whitelist: '', tessedit_pageseg_mode: '6' });
    const { data } = await w.recognize(prepare(img));
    const lines = data.text.split('\n');
    const num = s => (s.replace(/,/g, '.').match(/\d+\.\d+/g) || []).map(Number);
    let gal = null, total = null;
    for (const l of lines) {
      if (gal == null && /gal|volume|vol\b/i.test(l)) gal = num(l).find(v => v > 0.5 && v < 60) ?? null;
      if (/total|sale|amount|fuel/i.test(l)) { const m = num(l).filter(v => v > 1 && v < 400); if (m.length) total = Math.max(total || 0, ...m); }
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
  $('framer').hidden = true; $('ocrStatus').textContent = ''; $('check').textContent = '';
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
