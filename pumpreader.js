'use strict';
// FuelLog's own pump-screen reader (no outside service).
// Finds every number made of 7-bar digits in a photo, then works out which is the total and which the
// gallons using pump arithmetic: total = gallons x price per gallon.
//
//   segNumbers(img, box?) -> [{ text, h, cx, cy }]   every 7-bar number found (box = part of the photo)
//   readPumpScreen(img)   -> { total, gal, ppg } or null

(function () {
  const SEG = { '1111110': '0', '0110000': '1', '1101101': '2', '1111001': '3', '0110011': '4', '1011011': '5',
                '1011111': '6', '1110000': '7', '1110010': '7', '1111111': '8', '1111011': '9', '0011111': '6',
                '1110011': '9', '0111110': '0', '1111100': '0', '1111010': '9', '1011110': '6' };

  function grayOf(img, b, maxDim, minH, angle = 0) {
    b = b || { x: 0, y: 0, w: img.naturalWidth || img.width, h: img.naturalHeight || img.height };
    let s = Math.min(1, maxDim / Math.max(b.w, b.h));
    if (minH && b.h * s < minH) s = Math.min(4, minH / b.h);
    const w0 = b.w * s, h0 = b.h * s, ca = Math.abs(Math.cos(angle)), sa = Math.abs(Math.sin(angle));
    const W = Math.max(1, Math.round(w0 * ca + h0 * sa)), H = Math.max(1, Math.round(w0 * sa + h0 * ca));
    const c = typeof document !== 'undefined' ? document.createElement('canvas') : new OffscreenCanvas(W, H);   // (helper cores have no page)
    c.width = W; c.height = H;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.fillStyle = '#808080'; g.fillRect(0, 0, W, H);
    g.translate(W / 2, H / 2); g.rotate(angle);                    // straighten a tilted photo
    g.drawImage(img, b.x, b.y, b.w, b.h, -w0 / 2, -h0 / 2, w0, h0);
    const p = g.getImageData(0, 0, W, H).data, gray = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) gray[i] = p[4 * i] * .299 + p[4 * i + 1] * .587 + p[4 * i + 2] * .114;
    return { gray, W, H };
  }

  // ink = pixels clearly brighter (light digits) or darker (dark digits) than their surroundings
  // Sauvola thresholding: compares each pixel with the brightness AND contrast around it, so reflections,
  // shade and glare across the screen do not break the digits.
  function binarize(gray, W, H, light, K = 0.12) {
    const N = (W + 1) * (H + 1), I = new Float64Array(N), Q = new Float64Array(N);
    for (let y = 0; y < H; y++) { let row = 0, row2 = 0;
      for (let x = 0; x < W; x++) { const v = light ? 255 - gray[y * W + x] : gray[y * W + x];
        row += v; row2 += v * v; const k = (y + 1) * (W + 1) + x + 1;
        I[k] = I[k - W - 1] + row; Q[k] = Q[k - W - 1] + row2; } }
    const r = Math.max(8, Math.round(Math.min(W, H) / 16)), ink = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      const y0 = Math.max(0, y - r), y1 = Math.min(H, y + r + 1);
      for (let x = 0; x < W; x++) {
        const x0 = Math.max(0, x - r), x1 = Math.min(W, x + r + 1), n = (x1 - x0) * (y1 - y0);
        const a = y1 * (W + 1) + x1, b = y0 * (W + 1) + x1, c = y1 * (W + 1) + x0, d = y0 * (W + 1) + x0;
        const m = (I[a] - I[b] - I[c] + I[d]) / n, s = Math.sqrt(Math.max(0, (Q[a] - Q[b] - Q[c] + Q[d]) / n - m * m));
        const v = light ? 255 - gray[y * W + x] : gray[y * W + x];
        ink[y * W + x] = s > 8 && v < m * (1 + K * (s / 128 - 1));       // flat areas (s small) are never ink
      }
    }
    return ink;
  }

  function components(ink, W, H) {
    const seen = new Uint8Array(W * H), out = [], stack = new Int32Array(W * H);
    for (let i = 0; i < W * H; i++) {
      if (!ink[i] || seen[i]) continue;
      let sp = 0, n = 0, x0 = W, x1 = 0, y0 = H, y1 = 0; stack[sp++] = i; seen[i] = 1;
      while (sp) {
        const j = stack[--sp], x = j % W, y = (j / W) | 0; n++;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
          const k = yy * W + xx; if (ink[k] && !seen[k]) { seen[k] = 1; stack[sp++] = k; }
        }
      }
      out.push({ x0, x1: x1 + 1, y0, y1: y1 + 1, n });
    }
    return out;
  }

  // the separate bars of one digit sit on top of each other: join them into one box
  function mergeDigits(parts, whole) {
    let boxes = parts.map(p => ({ ...p })), changed = true;
    while (changed) {
      changed = false;
      boxes.sort((a, b) => a.x0 - b.x0);
      for (let i = 0; i < boxes.length && !changed; i++) for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i], b = boxes[j];
        if (b.x0 > a.x1) break;
        const ov = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), minW = Math.min(a.x1 - a.x0, b.x1 - b.x0);
        const gap = Math.max(a.y0, b.y0) - Math.min(a.y1, b.y1);
        const maxH = Math.max(a.y1 - a.y0, b.y1 - b.y0);
        // two whole digits on top of each other are two rows printed close together, not one digit
        // (the two halves of one digit are each wider than tall, so they still join),
        // so a shape that already looks like a whole digit never grows much taller by joining something
        const isWhole = r => r >= 0.3 && r <= 0.8, mH = Math.max(a.y1, b.y1) - Math.min(a.y0, b.y0);
        const grows = p => isWhole((p.x1 - p.x0) / (p.y1 - p.y0)) && mH > 1.6 * (p.y1 - p.y0);
        const wholeDigit = whole && (grows(a) || grows(b));        // whole photos only (a close-up has one row)
        if (ov >= 0.4 * minW && gap <= 0.12 * maxH && !wholeDigit) {
          boxes[i] = { x0: Math.min(a.x0, b.x0), x1: Math.max(a.x1, b.x1), y0: Math.min(a.y0, b.y0), y1: Math.max(a.y1, b.y1), n: a.n + b.n };
          boxes.splice(j, 1); changed = true; break;
        }
      }
    }
    return boxes;
  }

  function decodeLine(digits, dots, ink, W) {
    // line top/bottom: the extremes (4, 7 and 1 have no top or bottom bar, so their boxes are shorter)
    if (window._prTap) window._prTap.push('|');                  // training: a new line starts
    const top = Math.min(...digits.map(d => d.y0)), bot = Math.max(...digits.map(d => d.y1)), h = bot - top;
    // a decimal point stuck to the digit before it: columns at the right edge with ink only at the very bottom
    digits = digits.map(d => {
      let x = d.x1 - 1, dotCols = 0;
      for (; x > d.x0; x--) {
        let low = false, high = false;
        for (let y = top; y < bot; y++) if (ink[y * W + x]) { if (y > bot - 0.2 * h) low = true; else { high = true; break; } }
        if (high) break; if (low) dotCols++;
      }
      if (dotCols >= 2 && x - d.x0 > 0.15 * h) return { ...d, x1: x + 1, dot: true };
      // ... or stuck to the digit after it (at its left edge)
      // (a slanted digit's bottom corner also sticks out to the left, so the point must be followed by an empty column)
      let xl = d.x0, leftCols = 0, gapCols = 0;
      for (; xl < d.x1 - 1; xl++) {
        let low = false, high = false;
        for (let y = top; y < bot; y++) if (ink[y * W + xl]) { if (y > bot - 0.2 * h) low = true; else { high = true; break; } }
        if (high) break; if (low) { if (gapCols) break; leftCols++; } else if (leftCols) gapCols++;
      }
      return leftCols >= 2 && gapCols >= 1 && d.x1 - xl > 0.15 * h ? { ...d, x0: xl, leftDot: true } : d;
    });
    const dw = Math.max(...digits.map(d => d.x1 - d.x0));
    // Is a bar lit? Thin bars cover little area, so ask instead: along the bar's length, how much of it
    // has ink somewhere across its width? (rows for an upright bar, columns for a flat one)
    const frac = (x0, x1, y0, y1, upright) => {
      x0 = Math.max(0, Math.round(x0)); x1 = Math.min(W, Math.round(x1)); y0 = Math.round(y0); y1 = Math.round(y1);
      let k = 0, n = 0;
      if (upright) for (let y = y0; y < y1; y++) { n++; for (let x = x0; x < x1; x++) if (ink[y * W + x]) { k++; break; } }
      else for (let x = x0; x < x1; x++) { n++; for (let y = y0; y < y1; y++) if (ink[y * W + x]) { k++; break; } }
      return n ? k / n : 0; };
    // each position gets its digit, or (if glare hid a bar) the few digits it could be
    const opts = []; let modelPicked = false;
    digits.forEach((d, i) => {
      const w = d.x1 - d.x0;
      if (w < 0.45 * dw) { opts.push(['1']); if (window._prTap) window._prTap.push(null); }
      else {
        let x0 = d.x0; if (w < 0.85 * dw) x0 = d.x1 - dw;
        const X = t => x0 + dw * t, Y = t => top + h * t, on = f => f > 0.55 ? '1' : '0';
        // sample the middle of each bar; slanted digits lean right at the top, so shift top samples right
        const sl = 0.08;
        const code = on(frac(X(.35 + sl), X(.65 + sl), Y(0), Y(.16), false)) + on(frac(X(.7 + sl / 2), X(1), Y(.2), Y(.38), true)) +
                     on(frac(X(.66 - sl / 2), X(.98), Y(.62), Y(.8), true)) + on(frac(X(.35 - sl), X(.65 - sl), Y(.84), Y(1), false)) +
                     on(frac(X(0), X(.32 - sl / 2), Y(.62), Y(.8), true)) + on(frac(X(.02 + sl / 2), X(.32 + sl / 2), Y(.2), Y(.38), true)) +
                     on(frac(X(.35), X(.65), Y(.42), Y(.58), false));
        const feat = digitFeat(ink, W, x0, x0 + dw, top, bot);
        if (window._prTap) window._prTap.push({ f: feat, x0, x1: x0 + dw, y0: top, y1: bot });   // training: every digit picture
        if (SEG[code]) opts.push([SEG[code]]);
        else {
          // Glare and reflections make lit bars look unlit, almost never the other way round. So the real digit
          // has every bar we saw lit, plus at most 2 we missed.
          const near = Object.entries(SEG).filter(([k]) => [...code].every((c, j) => c === '0' || k[j] === '1'))
            .map(([k, v]) => [v, [...k].filter((c, j) => c !== code[j]).length])
            .filter(([, n]) => n <= 2).sort((a, b) => a[1] - b[1]).map(([v]) => v);
          let cand = [...new Set(near)];
          // our trained digit model puts the likeliest first. It only ranks, never decides: trained on made-up
          // digits it is still too often confidently wrong on real ones (10 Dec 2026). To let it decide, set
          // modelPicked here; readPumpScreen then trusts such digits only when all three numbers add up.
          const p = predict(feat);
          if (p && cand.length > 1) cand.sort((a, b) => p[b] - p[a]);
          opts.push(cand.slice(0, 3));
        }
      }
      const nx = digits[i + 1];
      if ((d.dot || (nx && nx.leftDot)) && nx) opts.push(['.']);
      else if (nx && dots.some(p => { const cx = (p.x0 + p.x1) / 2, cy = (p.y0 + p.y1) / 2;
        return cx > d.x1 - 0.25 * h && cx < nx.x0 + 0.15 * h && cy > bot - 0.3 * h && cy < bot + 0.15 * h; })) opts.push(['.']);
    });
    // keep the longest stretch where every position has at least one possible digit
    let runs = [[]]; for (const o of opts) { if (!o.length) runs.push([]); else runs[runs.length - 1].push(o); }
    runs = runs.map(r => { while (r.length && r[0][0] === '.') r.shift(); while (r.length && r[r.length - 1][0] === '.') r.pop(); return r; })
               .filter(r => r.filter(o => o[0] !== '.').length >= 2 && r.filter(o => o[0] === '.').length <= 1)
               .sort((a, b) => b.length - a.length);
    if (!runs.length) return null;
    let texts = [''];
    for (const o of runs[0]) texts = texts.flatMap(t => o.map(c => t + c)).slice(0, 12);
    return { text: texts[0], alts: texts.length > 1 ? texts : null, model: modelPicked };
  }
  // Our own trained digit model (digitmodel.js): looks at the digit as a small 12 x 20 picture
  const FW = 12, FH = 20;
  function digitFeat(ink, W, x0, x1, y0, y1) {
    const f = new Float32Array(FW * FH), cw = (x1 - x0) / FW, ch = (y1 - y0) / FH;
    for (let j = 0; j < FH; j++) for (let i = 0; i < FW; i++) {
      const ya = Math.floor(y0 + j * ch), yb = Math.max(ya + 1, Math.floor(y0 + (j + 1) * ch));
      const xa = Math.floor(x0 + i * cw), xb = Math.max(xa + 1, Math.floor(x0 + (i + 1) * cw));
      let k = 0, n = 0;
      for (let y = ya; y < yb; y++) for (let x = xa; x < xb; x++) { n++; if (x >= 0 && x < W && ink[y * W + x]) k++; }
      f[j * FW + i] = n ? k / n : 0;
    }
    return f;
  }
  function predict(f) {                                   // -> probabilities for 0..9, or null if no model
    const M = window.DIGIT_MODEL; if (!M) return null;
    const nh = M.b1.length, h = new Float32Array(nh);
    for (let j = 0; j < nh; j++) { let s = M.b1[j]; for (let i = 0; i < f.length; i++) s += M.w1[j * f.length + i] * f[i]; h[j] = s > 0 ? s : 0; }
    const o = []; for (let k = 0; k < 10; k++) { let s = M.b2[k]; for (let j = 0; j < nh; j++) s += M.w2[k * nh + j] * h[j]; o.push(s); }
    const mx = Math.max(...o), e = o.map(v => Math.exp(v - mx)), z = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / z);
  }
  const median = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };

  function numbersIn(ink, W, H, whole) {
    // in a whole photo a digit is never a big part of the picture: drop frames, edges and shadows
    // (a close-up of just the screen can have digits half the picture tall)
    const maxW = whole ? 0.25 * W : 0.6 * W, maxH = whole ? 0.55 * H : 0.95 * H;
    // erase long straight lines (the screen's frame): a digit touching the frame would otherwise be lost with it
    if (whole) {
      ink = new Uint8Array(ink);
      const longV = 0.35 * H, longH = 0.3 * W;
      for (let x = 0; x < W; x++) for (let y = 0; y < H;) {
        if (!ink[y * W + x]) { y++; continue; } let e = y; while (e < H && ink[e * W + x]) e++;
        if (e - y > longV) for (let k = y; k < e; k++) ink[k * W + x] = 0; y = e; }
      for (let y = 0; y < H; y++) for (let x = 0; x < W;) {
        if (!ink[y * W + x]) { x++; continue; } let e = x; while (e < W && ink[y * W + e]) e++;
        if (e - x > longH) for (let k = x; k < e; k++) ink[y * W + k] = 0; x = e; }
    }
    // thicken ink by 2 pixels so the bars of one digit (and hollow-looking bars) join into one piece
    const thicken = src => { const t = new Uint8Array(W * H);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (src[y * W + x])
        for (let dy = -2; dy <= 2; dy++) for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < H && xx >= 0 && xx < W) t[yy * W + xx] = 1; }
      return t; };
    const fits = c => c.n >= 4 && (c.x1 - c.x0) < maxW && (c.y1 - c.y0) < maxH;
    const all = components(thicken(ink), W, H), comps = all.filter(fits);
    // Digits touching the thick black frame round the screen (or a shadow) become part of one huge shape that is
    // thrown away. Inside such shapes, strip the thick solid areas (digit bars are thin) and look again.
    const big = all.filter(c => !fits(c) && c.n >= 4);
    if (whole && big.length) {
      const k = 7, r = k >> 1, S = new Int32Array((W + 1) * (H + 1));
      for (let y = 0; y < H; y++) { let row = 0; for (let x = 0; x < W; x++) { row += ink[y * W + x]; S[(y + 1) * (W + 1) + x + 1] = S[y * (W + 1) + x + 1] + row; } }
      const sum = (x0, y0, x1, y1) => S[y1 * (W + 1) + x1] - S[y0 * (W + 1) + x1] - S[y1 * (W + 1) + x0] + S[y0 * (W + 1) + x0];
      const solid = new Uint8Array(W * H);                                  // centre of a k x k square that is all ink
      for (let y = r; y < H - r; y++) for (let x = r; x < W - r; x++) if (sum(x - r, y - r, x + r + 1, y + r + 1) === k * k) solid[y * W + x] = 1;
      const T = new Int32Array((W + 1) * (H + 1)), R = r + 2;               // grow it back (+2 px) and cut it away
      for (let y = 0; y < H; y++) { let row = 0; for (let x = 0; x < W; x++) { row += solid[y * W + x]; T[(y + 1) * (W + 1) + x + 1] = T[y * (W + 1) + x + 1] + row; } }
      const inBig = (x, y) => big.some(c => x >= c.x0 && x < c.x1 && y >= c.y0 && y < c.y1);
      const rest = new Uint8Array(W * H);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        if (!ink[y * W + x] || !inBig(x, y)) continue;
        const x0 = Math.max(0, x - R), y0 = Math.max(0, y - R), x1 = Math.min(W, x + R + 1), y1 = Math.min(H, y + R + 1);
        if (T[y1 * (W + 1) + x1] - T[y0 * (W + 1) + x1] - T[y1 * (W + 1) + x0] + T[y0 * (W + 1) + x0] === 0) rest[y * W + x] = 1;
      }
      const overlaps = c => comps.some(d => c.x0 < d.x1 && d.x0 < c.x1 && c.y0 < d.y1 && d.y0 < c.y1);
      const mh = Math.max(12, H * 0.025), digitLike = c => { const h = c.y1 - c.y0, q = (c.x1 - c.x0) / h; return h >= mh && q >= 0.3 && q <= 0.8 && c.n >= 0.12 * h * (c.x1 - c.x0); };
      // ... and the thin rim left round the screen: long straight lines (much longer than a digit's bar)
      for (const c of big) {
        const lh = 0.2 * (c.x1 - c.x0), lv = 0.2 * (c.y1 - c.y0);
        for (let y = c.y0; y < c.y1; y++) for (let x = c.x0; x < c.x1;) {
          if (!rest[y * W + x]) { x++; continue; } let e = x; while (e < c.x1 && rest[y * W + e]) e++;
          if (e - x > lh) for (let k = x; k < e; k++) rest[y * W + k] = 2; x = e; }
        for (let x = c.x0; x < c.x1; x++) for (let y = c.y0; y < c.y1;) {
          if (!rest[y * W + x]) { y++; continue; } let e = y; while (e < c.y1 && rest[e * W + x]) e++;
          if (e - y > lv) for (let k = y; k < e; k++) rest[k * W + x] = 2; y = e; }
      }
      for (let i = 0; i < W * H; i++) if (rest[i] === 2) rest[i] = 0;
      const found = components(thicken(rest), W, H);
      if (window._prDbgOn) window._prRescue = { big, found, rest };
      comps.push(...found.filter(c => fits(c) && !overlaps(c) && digitLike(c)));
    }
    const minDigitH = Math.max(12, H * 0.025);
    const dots = comps.filter(c => (c.x1 - c.x0) <= 40 && (c.y1 - c.y0) <= 40);
    const digits = mergeDigits(comps.filter(c => c.n >= 6), whole).filter(d => {
      const h = d.y1 - d.y0, w = d.x1 - d.x0;
      return h >= minDigitH && h < maxH && w / h >= 0.06 && w / h <= 0.95;
    });
    if (window._prDbgOn) window._prDbg = { raw: comps, digits };            // testing only
    const used = new Set(), lines = [];
    for (const d of [...digits].sort((a, b) => (b.y1 - b.y0) - (a.y1 - a.y0))) {
      if (used.has(d)) continue;
      const h = d.y1 - d.y0, cy = (d.y0 + d.y1) / 2;
      const row = digits.filter(e => !used.has(e) && Math.abs((e.y1 - e.y0) - h) < 0.3 * h && Math.abs((e.y0 + e.y1) / 2 - cy) < 0.3 * h)
                        .sort((a, b) => a.x0 - b.x0);
      // a stray shape (glare, frame) must not lead a row: its height has to match the row's usual digit
      const others = row.filter(e => e !== d).map(e => e.y1 - e.y0);
      if (others.length >= 2 && h > 1.1 * Math.max(...others)) { used.add(d); continue; }
      // two digits glued together (often by a decimal point between them) make one box about twice as wide as the
      // others in the row: cut it at its thinnest column (ignoring the bottom, where the point is)
      const ws = row.map(e => e.x1 - e.x0).filter(w => w / h >= 0.3 && w / h <= 0.8).sort((p, q) => p - q);
      const medW = ws.length >= 2 ? ws[ws.length >> 1] : 0;
      const cut = e => {
        const w = e.x1 - e.x0; if (!medW || w <= 1.6 * medW) return [e];
        let best = -1, bestN = 1e9, yb = e.y0 + 0.8 * (e.y1 - e.y0);
        for (let x = Math.round(e.x0 + 0.35 * medW); x < e.x1 - 0.35 * medW; x++) {
          let n = 0; for (let y = e.y0; y < yb; y++) n += ink[y * W + x]; if (n < bestN) { bestN = n; best = x; } }
        if (best < 0) return [e];
        const piece = (x0, x1) => { let y0 = e.y1, y1 = e.y0;
          for (let y = e.y0; y < e.y1; y++) for (let x = x0; x < x1; x++) if (ink[y * W + x]) { if (y < y0) y0 = y; if (y >= y1) y1 = y + 1; break; }
          return y1 > y0 ? { x0, x1, y0, y1, n: 0, from: e.from || e } : null; };
        return [piece(e.x0, best), piece(best + 1, e.x1)].filter(Boolean).flatMap(cut);
      };
      const cutRow = row.flatMap(cut);
      // split the row where digits are far apart
      let run = [];
      const flush = () => { if (run.some(e => e === d || e.from === d)) { run.forEach(e => used.add(e.from || e)); const t = run.length >= 2 ? decodeLine(run, dots.filter(p => (p.y1 - p.y0) < 0.35 * h), ink, W) : null;
        if (t) lines.push({ text: t.text, alts: t.alts, model: t.model, h, cy, cx: (run[0].x0 + run[run.length - 1].x1) / 2,
          x0: run[0].x0, x1: run[run.length - 1].x1 }); } run = []; };
      for (const e of cutRow) { if (run.length && e.x0 - run[run.length - 1].x1 > 1.1 * h) flush(); run.push(e); }
      flush(); used.add(d);
    }
    return lines;
  }

  // try light and dark digits, and a few straightening angles; keep whichever reads the most digits
  window._pr = { digitFeat, predict, grayOf, binarize, components, mergeDigits, numbersIn };     // for testing
  const score = l => l.reduce((s, x) => s + x.text.length, 0);
  const ANGLES = [0, -4, 4, -8, 8, -12, 12];
  function* readings(img, box) {                                   // every angle x light/dark digits
    for (const deg of ANGLES) yield* readingsAt(img, box, deg);
  }
  function readingsAt(img, box, deg) {                             // one angle: 4 readings (light/dark x 2 settings)
    const sets = [];
    {
      const { gray, W, H } = grayOf(img, box, 1000, box ? 160 : 0, deg * Math.PI / 180);
      for (const light of [true, false]) for (const K of [0.2, 0.08]) {
        const ls = numbersIn(binarize(gray, W, H, light, K), W, H, !box);
        // where each number is in the original photo (undo the shrink and turn): for the on-screen preview
        const bb = box || { x: 0, y: 0, w: img.naturalWidth || img.width, h: img.naturalHeight || img.height }, sc = W / (bb.w * Math.abs(Math.cos(deg * Math.PI / 180)) + bb.h * Math.abs(Math.sin(deg * Math.PI / 180)));
        const a = -deg * Math.PI / 180, back = (px, py) => { const dx = px - W / 2, dy = py - H / 2;
          return [bb.x + bb.w / 2 + (dx * Math.cos(a) - dy * Math.sin(a)) / sc, bb.y + bb.h / 2 + (dx * Math.sin(a) + dy * Math.cos(a)) / sc]; };
        for (const l of ls) l.quad = [back(l.x0, l.cy - l.h / 2), back(l.x1, l.cy - l.h / 2), back(l.x1, l.cy + l.h / 2), back(l.x0, l.cy + l.h / 2)];
        sets.push(ls);
      }
    }
    return sets;
  }
  window._pr.readings = readings; window._pr.readingsAt = readingsAt; window._pr.ANGLES = ANGLES;                                  // for testing
  window.segNumbers = function (img, box) {
    let best = [];
    for (const lines of readings(img, box)) {
      if (score(lines) > score(best)) best = lines;
      if (box && score(best) >= 3) break;
    }
    return best;
  };

  // Pump arithmetic: total = gallons x price, to the cent. Readings from every angle are pooled; a misread
  // digit almost never still satisfies the sum, so a match is trustworthy. Also tries a missing decimal point.
  window.readPumpScreen = function (img) {
    // our trained digit finder (finder.js) reads the whole photo first; the older bar-by-bar reading follows.
    // Its numbers still have to add up like any other reading, so it cannot make the answer less safe.
    const net = window.findDigitRows && window.FINDER_NET ? findDigitRows(img) : null;
    return decide(img, net, readings(img, null));
  };
  // net = the finder's rows (or null), sets = the bar readings in order (angle by angle). Same answer whether the
  // readings were made one after another here or side by side on the phone's other cores (readPumpScreenFast).
  function decide(img, net, sets) {
    const seen = new Map();                                         // text -> {count, h}
    let found = null; const snaps = [];
    // the bar-by-bar readings measure rows on a copy shrunk to 1000 px: put the finder's rows in the same units, so
    // "was this row read two different ways?" compares like with like (the outline for the preview stays as is)
    if (net) { const s0 = Math.min(1, 1000 / Math.max(img.naturalWidth || img.width, img.naturalHeight || img.height));
      for (const r of net) { r.cy *= s0; r.h *= s0; r.x0 *= s0; r.x1 *= s0; } }
    function* netThenBars() { if (net && net.length) yield net; yield* sets; }
    for (const lines of netThenBars()) {
      for (const l of lines) {
        const add = (t, guessed, model) => { const e = seen.get(t) || { t, v: +t, count: 0, h: 0, cy: l.cy, guessed, model };
          e.count++; e.h = Math.max(e.h, l.h); if (!e.quad || (!guessed && e.guessed)) e.quad = l.quad; if (!guessed) e.guessed = false; if (!model) e.model = false; seen.set(t, e); };
        if (l.alts) l.alts.forEach(a => add(a, true)); else add(l.text, false, l.model);
        // a stray mark next to the total can read as an extra 1: also try it without its first / last digit
        if (l.text.length >= 5) { add(l.text.slice(0, -1).replace(/\.$/, ''), true); add(l.text.slice(1).replace(/^\./, ''), true); }
      }
      snaps.push([...seen.values()].map(e => ({ ...e })));
      found = solve(snaps[snaps.length - 1], false);
      if (found) return found;                                      // stop at the first angle that adds up
    }
    // no three numbers added up at any angle: only now try the screen-without-price rule, growing the readings
    // one angle at a time as before (the first time exactly one total/gallons pair fits)
    window._prSeen = snaps[snaps.length - 1];                      // for testing
    const all = snaps[snaps.length - 1] || [];
    for (const v of snaps) { found = solve(v, true, all); if (found) return found; }
    return null;
  }

  // The same reading, using all the phone's processor cores: the finder and each straightening angle of the
  // bar reading run at the same time on helper cores (readerworker.js); the answer is then worked out exactly
  // as readPumpScreen does. If helpers are not available, it falls back to readPumpScreen.
  // Adapts to the phone: Safari reports only 2 cores on every iPhone (privacy), so the app measures instead.
  // Once, at setup (tuneReader, right after the PIN), it times a practice photo with 1, 2, 3... helpers and keeps
  // the fastest count for THIS phone (remembered on the phone), so a Pro and a budget phone each get their own.
  // Helpers get a copy of the photo at most 3000 px across, to save memory (2000 px lost a borderline real photo in testing; 3000 px reads exactly as full size).
  let MAXDIM = 3000;
  const isIOS = typeof navigator !== 'undefined' && (/iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1));
  const maxHelpers = () => isIOS ? 6 : Math.max(1, Math.min(7, (navigator.hardwareConcurrency || 4) - 1));   // iPhones since 2019: 6 cores
  let pool = [], photoNo = 0, broken = false;
  const TUNE_KEY = 'fuellog.readerTune', TUNE_V = 1;             // bump TUNE_V when the reader changes a lot
  function tuned() { try { const t = JSON.parse(localStorage.getItem(TUNE_KEY)); return t && t.v === TUNE_V ? t : null; } catch (e) { return null; } }
  function pickCount() { const t = tuned(); return t ? Math.min(t.best, maxHelpers()) : (isIOS ? 3 : maxHelpers()); }
  function ask(w, msg) {
    return new Promise((res, rej) => {
      w.onmessage = e => e.data.err ? rej(new Error(e.data.err)) : res(e.data.out);
      w.onerror = ev => { ev.preventDefault && ev.preventDefault(); rej(new Error(ev.message || 'helper failed')); };
      w.postMessage(msg);
    });
  }
  if (typeof document !== 'undefined') window.readPumpScreenFast = async function (img) {
    if (broken || typeof Worker === 'undefined' || !window.createImageBitmap) return readPumpScreen(img);
    try {
      const n = window._prHelpers || pickCount();
      while (pool.length < n) pool.push(new Worker('readerworker.js'));
      const W0 = img.naturalWidth || img.width, H0 = img.naturalHeight || img.height, k = Math.min(1, MAXDIM / Math.max(W0, H0));
      const W = Math.round(W0 * k), H = Math.round(H0 * k);
      const c = document.createElement('canvas'); c.width = W; c.height = H;
      const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(img, 0, 0, W, H);
      const bmp = await createImageBitmap(c), id = ++photoNo;
      const jobs = [...(window.FINDER_NET ? ['net'] : []), ...ANGLES], got = new Map();
      await Promise.all(pool.slice(0, n).map(async w => {
        let sent = false;
        while (jobs.length) { const job = jobs.shift(); got.set(job, await ask(w, { id, bmp: sent ? null : bmp, job })); sent = true; }
      }));
      const r = decide({ naturalWidth: W, naturalHeight: H }, got.get('net') || null, ANGLES.flatMap(d => got.get(d)));
      if (r && r.boxes && k < 1) for (const q of Object.values(r.boxes)) if (q) q.forEach(p => { p[0] /= k; p[1] /= k; });
      return r;
    } catch (e) { broken = true; return readPumpScreen(img); }
  };
  // A made-up practice photo the size of a phone photo: grey screen, two rows of big dark digits, some grain.
  function practicePhoto() {
    const c = document.createElement('canvas'); c.width = 3000; c.height = 2250; const g = c.getContext('2d');
    const gr = g.createLinearGradient(0, 0, 3000, 2250); gr.addColorStop(0, '#9aa39c'); gr.addColorStop(1, '#c9d1ca');
    g.fillStyle = gr; g.fillRect(0, 0, 3000, 2250);
    g.fillStyle = '#20251f'; g.font = 'italic bold 330px monospace'; g.fillText('39.99', 700, 900); g.fillText('10.000', 600, 1550);
    const im = g.getImageData(0, 0, 3000, 2250), d = im.data; let r = 7;
    for (let i = 0; i < d.length; i += 4) { r = (r * 1103515245 + 12345) & 0x7fffffff; const n = (r % 31) - 15; d[i] += n; d[i + 1] += n; d[i + 2] += n; }
    g.putImageData(im, 0, 0); return c;
  }
  // One-time speed test at setup. onStep(fraction done). Returns the chosen number of helpers.
  window.tuneReader = async function (onStep = () => {}) {
    const M = maxHelpers(), img = practicePhoto(), ms = {};
    const time = async n => { window._prHelpers = n; const t = performance.now(); await readPumpScreenFast(img); return performance.now() - t; };
    const steps = M + 3; let done = 0; const step = () => onStep(++done / steps);
    try {
      await time(M); step();                                       // start every helper once (start-up not counted)
      for (let n = 1; n <= M; n++) { ms[n] = await time(n); step(); }
      const top = Object.keys(ms).sort((a, b) => ms[a] - ms[b]).slice(0, 2);
      for (const n of top) { ms[n] = (ms[n] + await time(+n)) / 2; step(); }   // check the two best again
    } finally { window._prHelpers = 0; }
    // fastest; but if fewer helpers are within 5% of it, use fewer (less memory, less battery)
    const fastest = Math.min(...Object.values(ms));
    const best = +Object.keys(ms).filter(n => ms[n] <= fastest * 1.05).sort((a, b) => a - b)[0];
    localStorage.setItem(TUNE_KEY, JSON.stringify({ v: TUNE_V, best, ms: Object.fromEntries(Object.entries(ms).map(([k, v]) => [k, Math.round(v)])) }));
    onStep(1); return best;
  };
  window.readerTuned = () => !!tuned();
  window._pr.helpers = { setMax: m => { MAXDIM = m; }, tuned, pickCount, maxHelpers, reset: () => localStorage.removeItem(TUNE_KEY) };   // for testing

  function solve(vals, final, all) {
    let best = null;
    for (const T of vals) for (const G of vals) for (const P of vals) {
      if (T === G || T === P || G === P) continue;
      if (P.v < PRICE_MIN || P.v > PRICE_MAX || G.v < 0.3 || G.v > 80 || T.v < 1 || T.v > 400) continue;
      // US pumps: total in cents (2 decimals), gallons and price per gallon to 3 decimals
      if (G.guessed || P.guessed || !/^\d+\.\d{3}$/.test(G.t) || !/^\d+\.\d{3}$/.test(P.t) || !/^\d+\.\d{2}$/.test(T.t)) continue;
      // pumps round to the cent; allow 1 cent for the gallons display's own rounding, but not for a trimmed total
      const off = Math.abs(Math.round(G.v * P.v * 100) / 100 - T.v);
      if (off > (T.guessed ? 0.001 : 0.011)) continue;
      const sc = T.count + G.count + P.count + (T.h + G.h) / 100 - (T.guessed ? 3 : 0) - (off > 0.001 ? 1 : 0)
               + (G.h > 1.1 * P.h ? 5 : 0) + (G.cy < P.cy ? 3 : 0);
      if (!best || sc > best.score) best = { total: (+T.t).toFixed(2), gal: G.t, ppg: P.t, score: sc, boxes: { total: T.quad, gal: G.quad, ppg: P.quad } };
    }
    if (best) return best;
    // price only partly read (e.g. "5.06" of 5.063): total / gallons must start with what was read
    for (const T of vals) for (const G of vals) {
      if (T === G || T.guessed || G.guessed || T.model || G.model || !/^\d+\.\d{2}$/.test(T.t) || !/^\d+\.\d{3}$/.test(G.t)) continue;
      const r = T.v / G.v; if (r < PRICE_MIN || r > PRICE_MAX || G.v < 0.3 || T.v > 400) continue;   // a believable price only
      const P = vals.find(p => p !== T && p !== G && !p.guessed && p.t.length >= 4 && p.t.includes('.') && r.toFixed(3).startsWith(p.t));
      if (!P) continue;
      const sc = T.count + G.count + (T.h + G.h) / 100 - 2;
      if (!best || sc > best.score) best = { total: (+T.t).toFixed(2), gal: G.t, ppg: P.t, score: sc, boxes: { total: T.quad, gal: G.quad, ppg: P.quad } };
    }
    if (best || !final) return best;
    // Screens that show only total and gallons (no price): total above gallons, cents and 3-decimal gallons,
    // and total / gallons a believable price. If more than one reading fits, it is not sure: answer nothing.
    const fits = [];
    for (const T of vals) for (const G of vals) {
      if (T === G || G.guessed || G.model || T.model || !/^\d+\.\d{2}$/.test(T.t) || !/^\d+\.\d{3}$/.test(G.t)) continue;
      const r = T.v / G.v;
      // (total and gallons must be two different rows: 14.03 and 4.033 can both be misreads of one row 14.033)
      if (r < PRICE_MIN || r > PRICE_MAX || G.cy - T.cy < 0.6 * G.h || T.h < 0.9 * G.h) continue;
      // a lost first digit still gives a believable price (38.07/7.519 -> 8.07/1.519), so without a price on
      // screen only trust ordinary fill-ups: $10 or more and 2 gallons or more
      if (T.v < 10 || G.v < 2) continue;
      fits.push({ T, G });
    }
    // readings with no doubtful digit win over ones that needed a guess; among the winners, only one may fit
    const sure = fits.filter(f => !f.T.guessed && !f.T.model), use = sure.length ? sure : fits;
    const pairs = new Set(use.map(f => f.T.t + '|' + f.G.t));
    // a row that was read two different ways (both "sure") is doubtful: e.g. 46.29 and 76.29, or 15.249 and 5.249
    // (a lost first digit). A reading that is the start of a longer one (19.5 / 19.50) is not a disagreement.
    const sameRow = (a, b) => Math.abs(a.cy - b.cy) < 0.5 * Math.max(a.h, b.h);
    // also fine: a thin 1 lost from the MIDDLE (61.18 / 61.8); a 1 lost from the front changes the amount
    const midOne = (L, S) => { for (let i = 1; i < L.length; i++) if (L[i] === '1' && L.slice(0, i) + L.slice(i + 1) === S) return true; return false; };
    const agree = (a, b) => a.t.startsWith(b.t) || b.t.startsWith(a.t) || midOne(a.t, b.t) || midOne(b.t, a.t);
    const doubtful = X => (all || vals).some(v => v !== X && !v.guessed && !v.model && v.t.replace('.', '').length >= 3 && sameRow(v, X) && !agree(v, X));
    if (pairs.size === 1 && (doubtful(use[0].T) || doubtful(use[0].G))) return null;
    if (pairs.size === 1) { const { T, G } = use[0]; return { total: T.t, gal: G.t, ppg: (T.v / G.v).toFixed(3), score: 0, unsure: true, boxes: { total: T.quad, gal: G.quad } }; }   // no price to check against: the app asks Luke to confirm
    return null;
  }
  // believable price per gallon for regular to premium (California, 2026); widen if prices move a lot
  let PRICE_MIN = 3.0, PRICE_MAX = 8.5;
  window._pr.setPrices = (lo, hi) => { PRICE_MIN = lo; PRICE_MAX = hi; };   // testing with old photos
})();
