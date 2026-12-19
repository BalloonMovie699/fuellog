'use strict';
// Runs FuelLog's trained digit finder (findernet.js) in the browser, on the phone, with no outside service.
// The network looks at the whole photo (fitted into 384 x 384) and marks the centre, size and value of every
// digit and decimal point. findDigitRows(img) -> [{ text, cy, h, x0, x1, quad }] in photo coordinates.
(function () {
  const SIZE = 384, R = 4;                               // 384: as accurate as 512 on test photos, half the work
  let L = null;
  function weights() {                                    // 8-bit weights -> numbers, once
    if (L) return L; const N = window.FINDER_NET; if (!N) return null; L = {};
    for (const [k, v] of Object.entries(N)) {
      const raw = atob(v.q), w = new Float32Array(raw.length), per = raw.length / v.o;
      for (let i = 0; i < raw.length; i++) { let c = raw.charCodeAt(i); if (c > 127) c -= 256; w[i] = c * v.sc[(i / per) | 0]; }
      L[k] = { ...v, w, b: Float32Array.from(v.b) };
    }
    return L;
  }
  // one convolution layer (3x3 or 1x1, stride, dilation, padding = dilation), channels x height x width.
  // The input is padded once, so every output pixel adds up its 9 taps in one go with no edge checks.
  function conv(x, C, H, W, l) {
    const { o, k, s, d, relu, w, b } = l, p = k === 3 ? d : 0;
    const OH = Math.floor((H + 2 * p - d * (k - 1) - 1) / s) + 1, OW = Math.floor((W + 2 * p - d * (k - 1) - 1) / s) + 1;
    const PH = H + 2 * p, PW = W + 2 * p;
    let xp = x;
    if (p) { xp = new Float32Array(C * PH * PW);
      for (let c = 0; c < C; c++) for (let y = 0; y < H; y++) xp.set(x.subarray((c * H + y) * W, (c * H + y + 1) * W), (c * PH + y + p) * PW + p); }
    const y = new Float32Array(o * OH * OW);
    if (k === 1) {
      for (let oc = 0; oc < o; oc++) { const out = y.subarray(oc * OH * OW, (oc + 1) * OH * OW); out.fill(b[oc]);
        for (let ic = 0; ic < C; ic++) { const wv = w[oc * C + ic], inp = xp.subarray(ic * H * W, (ic + 1) * H * W); for (let i = 0; i < out.length; i++) out[i] += wv * inp[i]; }
        if (relu) for (let i = 0; i < out.length; i++) if (out[i] < 0) out[i] = 0; }
      return { x: y, C: o, H: OH, W: OW };
    }
    const r1 = d * PW, r2 = 2 * d * PW, d2 = 2 * d;
    for (let oc = 0; oc < o; oc++) {
      const ob = oc * OH * OW; y.fill(b[oc], ob, ob + OH * OW);
      for (let ic = 0; ic < C; ic++) {
        const wo = (oc * C + ic) * 9, ib = ic * PH * PW;
        const w0 = w[wo], w1 = w[wo + 1], w2 = w[wo + 2], w3 = w[wo + 3], w4 = w[wo + 4], w5 = w[wo + 5], w6 = w[wo + 6], w7 = w[wo + 7], w8 = w[wo + 8];
        for (let oy = 0; oy < OH; oy++) {
          let q = ib + oy * s * PW, o2 = ob + oy * OW;
          for (let ox = 0; ox < OW; ox++, q += s, o2++) {
            y[o2] += w0 * xp[q] + w1 * xp[q + d] + w2 * xp[q + d2] + w3 * xp[q + r1] + w4 * xp[q + r1 + d] + w5 * xp[q + r1 + d2]
                   + w6 * xp[q + r2] + w7 * xp[q + r2 + d] + w8 * xp[q + r2 + d2];
          }
        }
      }
      if (relu) for (let i = ob; i < ob + OH * OW; i++) if (y[i] < 0) y[i] = 0;
    }
    return { x: y, C: o, H: OH, W: OW };
  }
  function up(t, H2, W2) {                                // bilinear resize (align_corners = false)
    const { x, C, H, W } = t, y = new Float32Array(C * H2 * W2), sy = H / H2, sx = W / W2;
    for (let yy = 0; yy < H2; yy++) {
      let fy = (yy + 0.5) * sy - 0.5; if (fy < 0) fy = 0; const y0 = Math.min(H - 1, fy | 0), y1 = Math.min(H - 1, y0 + 1), ay = fy - y0;
      for (let xx = 0; xx < W2; xx++) {
        let fx = (xx + 0.5) * sx - 0.5; if (fx < 0) fx = 0; const x0 = Math.min(W - 1, fx | 0), x1 = Math.min(W - 1, x0 + 1), ax = fx - x0;
        for (let c = 0; c < C; c++) { const o = c * H * W;
          y[c * H2 * W2 + yy * W2 + xx] = (x[o + y0 * W + x0] * (1 - ax) + x[o + y0 * W + x1] * ax) * (1 - ay) + (x[o + y1 * W + x0] * (1 - ax) + x[o + y1 * W + x1] * ax) * ay; }
      }
    }
    return { x: y, C, H: H2, W: W2 };
  }
  const cat = (a, b) => { const y = new Float32Array((a.C + b.C) * a.H * a.W); y.set(a.x); y.set(b.x, a.x.length); return { x: y, C: a.C + b.C, H: a.H, W: a.W }; };
  const run = (t, ...names) => names.reduce((t, n) => conv(t.x, t.C, t.H, t.W, L[n]), t);

  function forward(gray, H, W) {
    let t = { x: gray, C: 1, H, W };
    const a = run(t, 'e1.0', 'e1.1'), b = run(a, 'e2.0', 'e2.1'), c = run(b, 'e3.0', 'e3.1', 'e3.2'), d = run(c, 'e4.0', 'e4.1', 'e4.2');
    let u = run(cat(up(d, c.H, c.W), c), 'u3');
    u = run(cat(up(u, b.H, b.W), b), 'u2');
    const hm = run(u, 'hm.0', 'hm.1'), wh = run(u, 'wh.0', 'wh.1'), off = run(u, 'off.0', 'off.1');
    for (let i = 0; i < hm.x.length; i++) hm.x[i] = 1 / (1 + Math.exp(-hm.x[i]));
    return { hm, wh, off };
  }

  function peaks({ hm, wh, off }, thr = 0.3) {
    const { C, H, W, x } = hm, G = H * W, out = [];
    for (let c = 0; c < C; c++) for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
      const v = x[c * G + y * W + xx]; if (v <= thr) continue;
      let top = true;
      for (let dy = -1; dy <= 1 && top; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, x2 = xx + dx; if (yy < 0 || x2 < 0 || yy >= H || x2 >= W) continue;
        if (x[c * G + yy * W + x2] > v) { top = false; break; } }
      if (!top) continue;
      const w = wh.x[y * W + xx], h = wh.x[G + y * W + xx], cx = (xx + off.x[y * W + xx]) * R, cy = (y + off.x[G + y * W + xx]) * R;
      out.push({ c, p: v, x0: cx - w * R / 2, y0: cy - h * R / 2, x1: cx + w * R / 2, y1: cy + h * R / 2 });
    }
    out.sort((a, b) => b.p - a.p); const kept = [];
    for (const d of out) if (kept.every(k => Math.abs((d.x0 + d.x1) / 2 - (k.x0 + k.x1) / 2) > 0.4 * (k.x1 - k.x0) || Math.abs((d.y0 + d.y1) / 2 - (k.y0 + k.y1) / 2) > 0.4 * (k.y1 - k.y0))) kept.push(d);
    return kept;
  }

  function rows(dets) {                                   // same steps as rows_of in ml/train.py
    const digs = dets.filter(d => d.c < 10), dots = dets.filter(d => d.c === 10), used = new Set(), out = [];
    for (const d of [...digs].sort((a, b) => (b.y1 - b.y0) - (a.y1 - a.y0))) {
      if (used.has(d)) continue;
      const h = d.y1 - d.y0, cy = (d.y0 + d.y1) / 2;
      const row = digs.filter(e => !used.has(e) && Math.abs((e.y0 + e.y1) / 2 - cy) < 0.4 * h && (e.y1 - e.y0) > 0.7 * h && (e.y1 - e.y0) < 1.4 * h).sort((a, b) => a.x0 - b.x0);
      let run = [];
      for (const e of row) { if (run.length && e.x0 - run[run.length - 1].x1 > 1.2 * h) { if (run.includes(d)) break; run = []; } run.push(e); }
      run.forEach(e => used.add(e)); used.add(d);
      if (run.length < 2) continue;
      let best = null;
      for (let i = 0; i < run.length - 1; i++) { const e = run[i], nx = run[i + 1];
        for (const p of dots) { const px = (p.x0 + p.x1) / 2, py = (p.y0 + p.y1) / 2;
          if (px > e.x0 + 0.5 * (e.x1 - e.x0) && px < nx.x0 + 0.5 * (nx.x1 - nx.x0) && py > cy && py < cy + 0.75 * h && (!best || p.p > best.p)) best = { i, p: p.p }; } }
      const text = run.map((e, i) => e.c + (best && best.i === i ? '.' : '')).join('');
      out.push({ text, cy, h, x0: run[0].x0, x1: run[run.length - 1].x1, sure: Math.min(...run.map(e => e.p)) });
    }
    return out;
  }

  // ---- the same network on the phone's graphics chip (WebGPU), many times faster; same weights, same steps ----
  const CONV = `
struct P { C: u32, H: u32, W: u32, O: u32, OH: u32, OW: u32, k: u32, s: u32, d: u32, p: u32, relu: u32, z: u32 }
@group(0) @binding(0) var<uniform> q: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Wt: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let ox = g.x; let oy = g.y; let oc = g.z;
  if (ox >= q.OW || oy >= q.OH || oc >= q.O) { return; }
  var acc = B[oc];
  for (var ic = 0u; ic < q.C; ic++) {
    for (var ky = 0u; ky < q.k; ky++) {
      let iy = i32(oy * q.s + ky * q.d) - i32(q.p);
      if (iy < 0 || iy >= i32(q.H)) { continue; }
      for (var kx = 0u; kx < q.k; kx++) {
        let ix = i32(ox * q.s + kx * q.d) - i32(q.p);
        if (ix < 0 || ix >= i32(q.W)) { continue; }
        acc += Wt[((oc * q.C + ic) * q.k + ky) * q.k + kx] * X[(ic * q.H + u32(iy)) * q.W + u32(ix)];
      }
    }
  }
  if (q.relu == 1u && acc < 0.0) { acc = 0.0; }
  Y[(oc * q.OH + oy) * q.OW + ox] = acc;
}`;
  const UPCAT = `
struct P { Ca: u32, H: u32, W: u32, Cb: u32, H2: u32, W2: u32, z0: u32, z1: u32 }
@group(0) @binding(0) var<uniform> q: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> Bs: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let x = g.x; let y = g.y; let c = g.z;
  if (x >= q.W2 || y >= q.H2 || c >= q.Ca + q.Cb) { return; }
  var v = 0.0;
  if (c < q.Ca) {
    var fy = (f32(y) + 0.5) * f32(q.H) / f32(q.H2) - 0.5; if (fy < 0.0) { fy = 0.0; }
    var fx = (f32(x) + 0.5) * f32(q.W) / f32(q.W2) - 0.5; if (fx < 0.0) { fx = 0.0; }
    let y0 = min(q.H - 1u, u32(fy)); let y1 = min(q.H - 1u, y0 + 1u); let ay = fy - f32(y0);
    let x0 = min(q.W - 1u, u32(fx)); let x1 = min(q.W - 1u, x0 + 1u); let ax = fx - f32(x0);
    let o = c * q.H * q.W;
    v = (A[o + y0 * q.W + x0] * (1.0 - ax) + A[o + y0 * q.W + x1] * ax) * (1.0 - ay)
      + (A[o + y1 * q.W + x0] * (1.0 - ax) + A[o + y1 * q.W + x1] * ax) * ay;
  } else { v = Bs[((c - q.Ca) * q.H2 + y) * q.W2 + x]; }
  Y[(c * q.H2 + y) * q.W2 + x] = v;
}`;
  let gpu = null;                                         // promise: graphics chip ready, or false (use the processor)
  function gpuInit() {
    if (gpu !== null) return gpu;
    gpu = (async () => {
      try {
        if (typeof navigator === 'undefined' || !navigator.gpu || !weights()) return false;
        const ad = await navigator.gpu.requestAdapter(); if (!ad) return false;
        const dev = await ad.requestDevice(), U = GPUBufferUsage;
        const mk = code => dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
        const buf = (arr, usage) => { const b = dev.createBuffer({ size: Math.max(16, Math.ceil(arr.byteLength / 4) * 4), usage, mappedAtCreation: true });
          new arr.constructor(b.getMappedRange(), 0, arr.length).set(arr); b.unmap(); return b; };
        const Wb = {}; for (const [k, l] of Object.entries(L)) Wb[k] = { w: buf(l.w, U.STORAGE), b: buf(l.b, U.STORAGE) };
        return { dev, conv: mk(CONV), upcat: mk(UPCAT), buf, Wb };
      } catch (e) { return false; }
    })();
    return gpu;
  }
  async function forwardGPU(G, gray, H, W) {
    const { dev, buf, Wb } = G, U = GPUBufferUsage, enc = dev.createCommandEncoder(), temps = [];
    const tensor = (C, H, W) => { const b = dev.createBuffer({ size: C * H * W * 4, usage: U.STORAGE | U.COPY_SRC }); temps.push(b); return { b, C, H, W }; };
    const uni = a => { const b = buf(new Uint32Array(a), U.UNIFORM); temps.push(b); return b; };
    const pass = (pipe, bufs, gx, gy, gz) => {
      const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
      const p = enc.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(gx, gy, gz); p.end(); };
    const cv = (t, n) => { const l = L[n], k = l.k, pd = k === 3 ? l.d : 0;
      const OH = Math.floor((t.H + 2 * pd - l.d * (k - 1) - 1) / l.s) + 1, OW = Math.floor((t.W + 2 * pd - l.d * (k - 1) - 1) / l.s) + 1, o = tensor(l.o, OH, OW);
      pass(G.conv, [uni([t.C, t.H, t.W, l.o, OH, OW, k, l.s, l.d, pd, l.relu ? 1 : 0, 0]), t.b, Wb[n].w, Wb[n].b, o.b], Math.ceil(OW / 8), Math.ceil(OH / 8), l.o);
      return o; };
    const run = (t, ...n) => n.reduce(cv, t);
    const upcat = (a, b) => { const o = tensor(a.C + b.C, b.H, b.W);
      pass(G.upcat, [uni([a.C, a.H, a.W, b.C, b.H, b.W, 0, 0]), a.b, b.b, o.b], Math.ceil(b.W / 8), Math.ceil(b.H / 8), a.C + b.C); return o; };
    const inp = { b: buf(gray, U.STORAGE), C: 1, H, W }; temps.push(inp.b);
    const a = run(inp, 'e1.0', 'e1.1'), b = run(a, 'e2.0', 'e2.1'), c = run(b, 'e3.0', 'e3.1', 'e3.2'), d = run(c, 'e4.0', 'e4.1', 'e4.2');
    let u = run(upcat(d, c), 'u3'); u = run(upcat(u, b), 'u2');
    const outs = [run(u, 'hm.0', 'hm.1'), run(u, 'wh.0', 'wh.1'), run(u, 'off.0', 'off.1')];
    const reads = outs.map(t => { const n = t.C * t.H * t.W * 4, r = dev.createBuffer({ size: n, usage: U.MAP_READ | U.COPY_DST });
      temps.push(r); enc.copyBufferToBuffer(t.b, 0, r, 0, n); return r; });
    dev.queue.submit([enc.finish()]);
    const res = await Promise.all(reads.map(async (r, i) => { await r.mapAsync(GPUMapMode.READ);
      const x = new Float32Array(r.getMappedRange().slice(0)); r.unmap(); return { x, C: outs[i].C, H: outs[i].H, W: outs[i].W }; }));
    temps.forEach(t => t.destroy());
    const hm = res[0]; for (let i = 0; i < hm.x.length; i++) hm.x[i] = 1 / (1 + Math.exp(-hm.x[i]));
    return { hm, wh: res[1], off: res[2] };
  }

  // photo -> the network's 384 x 384 grey input
  function prep(img, box) {
    const b = box || { x: 0, y: 0, w: img.naturalWidth || img.width, h: img.naturalHeight || img.height };
    const s = SIZE / Math.max(b.w, b.h), cv = typeof document !== 'undefined' ? document.createElement('canvas') : new OffscreenCanvas(SIZE, SIZE); cv.width = cv.height = SIZE;
    const g = cv.getContext('2d', { willReadFrequently: true }); g.fillStyle = '#808080'; g.fillRect(0, 0, SIZE, SIZE);
    g.imageSmoothingQuality = 'high'; g.drawImage(img, b.x, b.y, b.w, b.h, 0, 0, b.w * s, b.h * s);
    const p = g.getImageData(0, 0, SIZE, SIZE).data, gray = new Float32Array(SIZE * SIZE);
    for (let i = 0; i < SIZE * SIZE; i++) gray[i] = ((((p[4 * i] * 299 + p[4 * i + 1] * 587 + p[4 * i + 2] * 114) / 1000) | 0) / 255 - 0.5) / 0.25;
    return { gray, s, b };
  }
  // network output -> rows of numbers, positions in the photo's own pixels
  function finish(fw, s, b) {
    const out = rows(peaks(fw));
    for (const r of out) {
      const X = v => b.x + v / s, Y = v => b.y + v / s, t = r.cy - r.h / 2, bt = r.cy + r.h / 2;
      r.quad = [[X(r.x0), Y(t)], [X(r.x1), Y(t)], [X(r.x1), Y(bt)], [X(r.x0), Y(bt)]];
      r.cy = Y(r.cy); r.h /= s; r.x0 = X(r.x0); r.x1 = X(r.x1);
    }
    return out;
  }
  window.findDigitRows = function (img, box) {            // on the processor
    if (!weights()) return null;
    const { gray, s, b } = prep(img, box);
    return finish(forward(gray, SIZE, SIZE), s, b);
  };
  window.findDigitRowsAsync = async function (img, box) { // on the graphics chip when the phone allows it
    if (!weights()) return null;
    const { gray, s, b } = prep(img, box), G = await gpuInit();
    if (G) try { return finish(await forwardGPU(G, gray, SIZE, SIZE), s, b); } catch (e) { gpu = Promise.resolve(false); }
    return finish(forward(gray, SIZE, SIZE), s, b);
  };
  window._finder = { forward, peaks, rows, weights, gpuInit, forwardGPU, prep };    // for testing
})();
