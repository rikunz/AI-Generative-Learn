/* ==========================================================================
   Plot — chart canvas 2D ringan, HiDPI & tema-aware (classic script → window.Plot)
   Pola utama:
     const p = Plot.mount(canvas, ({ctx, w, h, theme}) => { ... gambar ... }, {height: 280});
     p.redraw();            // panggil saat data berubah
   Otomatis redraw saat ukuran kontainer berubah atau tema diganti.
   Tambahan kursus AI Image: Plot.scatter, Plot.field, Plot.quiver, Plot.image, Plot.strip, Plot.hist.
   ========================================================================== */
(function () {
  'use strict';
  const P = (window.Plot = {});
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  /* ---------- colormaps (polynomial fit dari matplotlib: viridis, magma, inferno) ---------- */
  const CM = {
    viridis: [[0.2777273272234177, 0.005407344544966578, 0.3340998053353061], [0.1050930431085774, 1.404613529898575, 1.384590162594685], [-0.3308618287255563, 0.214847559468213, 0.09509516302823659], [-4.634230498983486, -5.799100973351585, -19.33244095627987], [6.228269936347081, 14.17993336680509, 56.69055260068105], [4.776384997670288, -13.74514537774601, -65.35303263337234], [-5.435455855934631, 4.645852612178535, 26.3124352495832]],
    magma: [[-0.002136485053939582, -0.000749655052795221, -0.005386127855323933], [0.2516605407371642, 0.6775232436837668, 2.494026599312351], [8.353717279216625, -3.577719514958484, 0.3144679030132573], [-27.66873308576866, 14.26473078096533, -13.64921318813922], [52.17613981234068, -27.94360607168351, 12.94416944238394], [-50.76852536473588, 29.04658282127291, 4.23415299384598], [18.65570506591883, -11.48977351997711, -5.601961508734096]],
    inferno: [[0.0002189403691192265, 0.001651004631001012, -0.01948089843709184], [0.1065134194856116, 0.5639564367884091, 3.932712388889277], [11.60249308247187, -3.972853965665698, -15.9423941062914], [-41.70399613139459, 17.43639888205313, 44.35414519872813], [77.162935699427, -33.40235894210092, -81.80730925738993], [-71.31942824499214, 32.62606426397723, 73.20951985803202], [25.13112622477341, -12.24266895238567, -23.07032500287172]],
  };
  /** Warna colormap untuk t∈[0,1] → [r,g,b] 0..255. name: viridis|magma|inferno|gray|diverge */
  P.cmap = (name, t) => {
    t = clamp(t, 0, 1);
    if (name === 'gray') { const v = Math.round(t * 255); return [v, v, v]; }
    if (name === 'diverge') { const a = [59, 130, 246], m = [245, 245, 245], b = [239, 68, 68]; const u = t < 0.5 ? t * 2 : (t - 0.5) * 2, s = t < 0.5 ? a : m, e = t < 0.5 ? m : b; return [0, 1, 2].map((i) => Math.round(s[i] + (e[i] - s[i]) * u)); }
    const c = CM[name] || CM.magma, o = [0, 0, 0];
    for (let i = 0; i < 3; i++) { let v = c[6][i]; for (let k = 5; k >= 0; k--) v = c[k][i] + t * v; o[i] = Math.round(clamp(v, 0, 1) * 255); }
    return o;
  };
  const luts = {};
  P.lut = (name) => { if (!luts[name]) { const l = new Uint8ClampedArray(256 * 3); for (let i = 0; i < 256; i++) { const c = P.cmap(name, i / 255); l[i * 3] = c[0]; l[i * 3 + 1] = c[1]; l[i * 3 + 2] = c[2]; } luts[name] = l; } return luts[name]; };
  P.rgb = (c, a) => (a == null ? `rgb(${c[0]},${c[1]},${c[2]})` : `rgba(${c[0]},${c[1]},${c[2]},${a})`);

  /* ---------- theme ---------- */
  P.theme = () => {
    const s = getComputedStyle(document.documentElement);
    const g = (n) => s.getPropertyValue(n).trim();
    return { bg: g('--bg'), panel: g('--panel'), panel2: g('--panel-2'), panel3: g('--panel-3'), ink: g('--ink'), ink2: g('--ink-2'), muted: g('--muted'), faint: g('--faint'), line: g('--line'), line2: g('--line-2'), accent: g('--accent'), cyan: g('--cyan'), violet: g('--violet'), green: g('--green'), yellow: g('--yellow'), red: g('--red'), orange: g('--orange'), font: g('--font-ui') || 'system-ui', mono: g('--font-mono') || 'monospace', dark: document.documentElement.dataset.theme !== 'light' };
  };
  P.palette = (t) => { t = t || P.theme(); return [t.accent, t.cyan, t.yellow, t.violet, t.green, t.orange, t.ink2]; };

  /* ---------- mount ---------- */
  /**
   * Siapkan canvas HiDPI + redraw otomatis.
   * opt: { height (px, default 260), aspect (w/h, alternatif height), minHeight }
   * draw({ctx, w, h, theme, dpr}) dipanggil saat resize/tema/redraw().
   */
  P.mount = (canvas, draw, opt = {}) => {
    const ctx = canvas.getContext('2d');
    let w = 0, h = 0, dpr = 1, pending = false;
    const size = () => {
      const r = canvas.getBoundingClientRect();
      w = Math.max(10, r.width || canvas.parentElement.clientWidth || 300);
      h = opt.aspect ? Math.max(opt.minHeight || 120, w / opt.aspect) : opt.height || 260;
      dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.style.height = h + 'px';
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    const api = {
      canvas, ctx,
      get w() { return w; }, get h() { return h; },
      redraw() { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; api.now(); }); },
      now() { if (!w) size(); ctx.save(); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h); try { draw({ ctx, w, h, theme: P.theme(), dpr }); } finally { ctx.restore(); } },
      /** ubah tinggi kanvas setelah mount (px CSS), lalu gambar ulang */
      setHeight(px) { opt.height = px; opt.aspect = null; size(); api.now(); },
      /** koordinat mouse relatif kanvas (px CSS) */
      pos(e) { const r = canvas.getBoundingClientRect(); const pt = e.touches ? e.touches[0] : e; return { x: pt.clientX - r.left, y: pt.clientY - r.top }; },
    };
    canvas.style.width = '100%';
    size();
    let lastW = w;
    const ro = new ResizeObserver(() => { const r = canvas.getBoundingClientRect(); if (Math.abs(r.width - lastW) > 0.5) { lastW = r.width; size(); api.now(); } });
    ro.observe(canvas);
    window.addEventListener('vai:theme', () => api.redraw());
    api.now();
    return api;
  };

  /* ---------- scales & ticks ---------- */
  P.niceStep = (span, n) => { const raw = span / Math.max(1, n), p = 10 ** Math.floor(Math.log10(raw)), f = raw / p; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; };
  P.ticks = (a, b, n = 5) => { if (a === b) return [a]; const st = P.niceStep(b - a, n), out = []; for (let v = Math.ceil(a / st) * st; v <= b + st * 1e-9; v += st) out.push(+v.toFixed(10)); return out; };
  P.logTicks = (a, b) => { const out = []; for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++) { const v = 10 ** e; if (v >= a * 0.999 && v <= b * 1.001) out.push(v); } return out; };
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const fmtTitik = (v) => { const a = Math.abs(v); if (a === 0) return '0'; if (a >= 1e7) { const e = Math.floor(Math.log10(a)), m = v / 10 ** e, ms = Math.abs(m - Math.round(m)) < 1e-9 ? String(Math.round(m)) : m.toFixed(1); return (ms === '1' ? '' : ms === '-1' ? '-' : ms + '·') + '10' + String(e).split('').map((c) => SUP[c]).join(''); } if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + 'M'; if (a >= 1e4) return (v / 1e3).toFixed(0) + 'k'; if (a >= 1000) return (v / 1e3).toFixed(1) + 'k'; if (a >= 10) return String(Math.round(v * 10) / 10); if (a >= 1) return String(Math.round(v * 100) / 100); if (a >= 0.01) return String(Math.round(v * 1000) / 1000); const [m, e] = v.toExponential(0).split('e'); return (m === '1' ? '' : m === '-1' ? '-' : m + '·') + '10' + [...String(+e)].map((c) => SUP[c]).join(''); };
  /** angka sumbu gaya Indonesia: 0,25 · 1,5k · 5·10⁻⁴ */
  P.fmt = (v) => fmtTitik(v).replace(/\.0(?=[kM]$)/, '').replace('.', ',').replace('-', '−');
  /** Scale linear/log: s(v) → px; s.inv(px) → v */
  P.scale = (d0, d1, r0, r1, log = false) => {
    const f = log ? (v) => Math.log10(Math.max(1e-12, v)) : (v) => v;
    const a = f(d0), b = f(d1);
    const s = (v) => r0 + ((f(v) - a) / (b - a || 1)) * (r1 - r0);
    s.inv = (p) => { const u = a + ((p - r0) / (r1 - r0 || 1)) * (b - a); return log ? 10 ** u : u; };
    s.d = [d0, d1]; s.r = [r0, r1];
    return s;
  };

  /* ---------- primitives ---------- */
  P.text = (ctx, s, x, y, o = {}) => { const t = o.theme || P.theme(); ctx.save(); ctx.fillStyle = o.color || t.muted; ctx.font = `${o.weight || 500} ${o.size || 12}px ${o.mono ? t.mono : t.font}`; ctx.textAlign = o.align || 'left'; ctx.textBaseline = o.base || 'alphabetic'; if (o.rotate) { ctx.translate(x, y); ctx.rotate(o.rotate); ctx.fillText(s, 0, 0); } else ctx.fillText(s, x, y); ctx.restore(); };
  /** Kandidat teks pertama yang muat di lebar maxW px (font sama dengan P.text: size, weight, mono, theme); bila tak ada yang muat, kandidat terakhir. Urutkan kandidat dari terpanjang ke terpendek. (QA M09) */
  P.fitText = (ctx, cands, maxW, o = {}) => { const t = o.theme || P.theme(), arr = Array.isArray(cands) ? cands : [cands]; ctx.save(); ctx.font = `${o.weight || 500} ${o.size || 12}px ${o.mono ? t.mono : t.font}`; const s = arr.find((c) => ctx.measureText(c).width <= maxW); ctx.restore(); return s != null ? s : arr[arr.length - 1]; };
  /** persegi bersudut bulat; lebar/tinggi negatif dinormalkan dan radius dijepit ke min(r, |w|/2, |h|/2) supaya batang bernilai ±0 tidak menggambar artefak (laporan builder M13) */
  P.rrect = (ctx, x, y, w, h, r) => { if (w < 0) { x += w; w = -w; } if (h < 0) { y += h; h = -h; } r = Math.max(0, Math.min(r, w / 2, h / 2)); ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); };
  /** Area plot standar dengan margin. Return {x0,y0,x1,y1,w,h} */
  P.area = (w, h, m = {}) => { const l = m.l == null ? 52 : m.l, r = m.r == null ? 14 : m.r, t = m.t == null ? 14 : m.t, b = m.b == null ? 36 : m.b; return { x0: l, y0: t, x1: w - r, y1: h - b, w: w - l - r, h: h - t - b }; };
  /**
   * Gambar sumbu + grid. o: { x:[min,max], y:[min,max], xlog, ylog, xlabel, ylabel, xticks, yticks, xfmt, yfmt, grid=true, theme }
   * o.xthin: true = label sumbu x dijarangkan dengan langkah seragam bila bertumpuk (grid tetap lengkap; QA M16).
   * Return { sx, sy } scale.
   */
  P.axes = (ctx, a, o) => {
    const t = o.theme || P.theme();
    const sx = P.scale(o.x[0], o.x[1], a.x0, a.x1, o.xlog), sy = P.scale(o.y[0], o.y[1], a.y1, a.y0, o.ylog);
    const xt = Array.isArray(o.xticks) ? o.xticks : o.xlog ? P.logTicks(o.x[0], o.x[1]) : P.ticks(o.x[0], o.x[1], o.xticks || Math.max(2, Math.floor(a.w / 90)));
    const yt = Array.isArray(o.yticks) ? o.yticks : o.ylog ? P.logTicks(o.y[0], o.y[1]) : P.ticks(o.y[0], o.y[1], o.yticks || Math.max(2, Math.floor(a.h / 46)));
    ctx.save();
    ctx.lineWidth = 1;
    if (o.grid !== false) { ctx.strokeStyle = t.line; ctx.beginPath(); xt.forEach((v) => { const x = Math.round(sx(v)) + 0.5; ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y1); }); yt.forEach((v) => { const y = Math.round(sy(v)) + 0.5; ctx.moveTo(a.x0, y); ctx.lineTo(a.x1, y); }); ctx.stroke(); }
    ctx.strokeStyle = t.line2; ctx.beginPath(); ctx.moveTo(a.x0 + 0.5, a.y0); ctx.lineTo(a.x0 + 0.5, a.y1 + 0.5); ctx.lineTo(a.x1, a.y1 + 0.5); ctx.stroke();
    const xf = o.xfmt || P.fmt, yf = o.yfmt || P.fmt;
    let xl = xt; // label sumbu x; grid tetap untuk semua tick
    if (o.xthin && xt.length > 2) { ctx.save(); ctx.font = `500 11px ${t.mono}`; const W = xt.map((v) => ctx.measureText(xf(v)).width), X = xt.map((v) => sx(v)); ctx.restore(); let k = 1; const fits = (k) => { for (let i = k; i < xt.length; i += k) if (Math.abs(X[i] - X[i - k]) < (W[i] + W[i - k]) / 2 + 8) return false; return true; }; while (k < xt.length - 1 && !fits(k)) k++; xl = xt.filter((_, i) => i % k === 0); } // QA M16: xthin = jarangkan label secara seragam bila bertumpuk
    xl.forEach((v) => P.text(ctx, xf(v), sx(v), a.y1 + 15, { align: 'center', size: 11, theme: t, mono: true }));
    yt.forEach((v) => P.text(ctx, yf(v), a.x0 - 7, sy(v) + 4, { align: 'right', size: 11, theme: t, mono: true }));
    if (o.xlabel) P.text(ctx, o.xlabel, a.x0 + a.w / 2, a.y1 + 31, { align: 'center', size: 12, theme: t, color: t.ink2 });
    if (o.ylabel) P.text(ctx, o.ylabel, 13, a.y0 + a.h / 2, { align: 'center', size: 12, theme: t, color: t.ink2, rotate: -Math.PI / 2 });
    ctx.restore();
    return { sx, sy, xt, yt };
  };
  /** Garis seri. xs bisa null (pakai indeks). o: { color, width=1.8, dash, alpha, fill (y baseline px), step, clip:area } */
  P.line = (ctx, xs, ys, sx, sy, o = {}) => {
    ctx.save();
    if (o.clip) { ctx.beginPath(); ctx.rect(o.clip.x0, o.clip.y0, o.clip.w, o.clip.h); ctx.clip(); }
    ctx.strokeStyle = o.color || P.theme().accent; ctx.lineWidth = o.width || 1.8; ctx.globalAlpha = o.alpha == null ? 1 : o.alpha; ctx.lineJoin = 'round';
    if (o.dash) ctx.setLineDash(o.dash);
    ctx.beginPath();
    let started = false, lx = 0;
    for (let i = 0; i < ys.length; i++) {
      const yv = ys[i]; if (yv == null || !isFinite(yv)) { started = false; continue; }
      const x = sx(xs ? xs[i] : i), y = sy(yv);
      if (!started) { ctx.moveTo(x, y); started = true; } else if (o.step) { ctx.lineTo(x, sy(ys[i - 1])); ctx.lineTo(x, y); } else ctx.lineTo(x, y);
      lx = x;
    }
    ctx.stroke();
    if (o.fill != null && ys.length) { ctx.lineTo(lx, o.fill); ctx.lineTo(sx(xs ? xs[0] : 0), o.fill); ctx.closePath(); ctx.globalAlpha = o.fillAlpha || 0.15; ctx.fillStyle = o.color || P.theme().accent; ctx.fill(); }
    ctx.restore();
  };
  /** Waveform cepat (envelope min/max per piksel). o: { color, from, to (sampel), mid } */
  P.wave = (ctx, a, x, o = {}) => {
    const t = o.theme || P.theme(), from = o.from || 0, to = o.to || x.length, n = to - from, mid = a.y0 + a.h / 2, amp = (a.h / 2) * (o.scale || 0.95);
    ctx.save(); ctx.strokeStyle = t.line; ctx.beginPath(); ctx.moveTo(a.x0, mid + 0.5); ctx.lineTo(a.x1, mid + 0.5); ctx.stroke();
    ctx.fillStyle = o.color || t.cyan; ctx.strokeStyle = o.color || t.cyan;
    if (n <= a.w * 2) { ctx.lineWidth = 1.4; ctx.beginPath(); for (let i = 0; i < n; i++) { const px = a.x0 + (i / Math.max(1, n - 1)) * a.w, py = mid - clamp(x[from + i], -1, 1) * amp; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); } ctx.stroke(); }
    else { for (let px = 0; px < a.w; px++) { const s0 = from + Math.floor((px / a.w) * n), s1 = from + Math.floor(((px + 1) / a.w) * n); let mn = 1, mx = -1; for (let i = s0; i < s1; i++) { const v = x[i]; if (v < mn) mn = v; if (v > mx) mx = v; } if (mx < mn) continue; ctx.fillRect(a.x0 + px, mid - clamp(mx, -1, 1) * amp, 1, Math.max(1, (clamp(mx, -1, 1) - clamp(mn, -1, 1)) * amp)); } }
    ctx.restore();
  };
  /**
   * Heatmap/spektrogram. frames: array kolom (waktu) berisi Float32Array (frekuensi, indeks 0 = bawah).
   * o: { vmin, vmax, cmap='magma', smooth=false, fromBin, toBin }
   */
  P.heat = (ctx, a, frames, o = {}) => {
    const T = frames.length; if (!T) return;
    const b0 = o.fromBin || 0, b1 = o.toBin || frames[0].length, F = b1 - b0;
    let vmin = o.vmin, vmax = o.vmax;
    if (vmin == null || vmax == null) { let mn = Infinity, mx = -Infinity; frames.forEach((f) => { for (let k = b0; k < b1; k++) { const v = f[k]; if (v < mn) mn = v; if (v > mx) mx = v; } }); if (vmin == null) vmin = mn; if (vmax == null) vmax = mx; }
    const off = document.createElement('canvas'); off.width = T; off.height = F;
    const og = off.getContext('2d'), img = og.createImageData(T, F), lut = P.lut(o.cmap || 'magma'), span = vmax - vmin || 1;
    for (let t = 0; t < T; t++) for (let k = 0; k < F; k++) { const v = frames[t][b0 + k], u = clamp(Math.round(((v - vmin) / span) * 255), 0, 255), p = ((F - 1 - k) * T + t) * 4; img.data[p] = lut[u * 3]; img.data[p + 1] = lut[u * 3 + 1]; img.data[p + 2] = lut[u * 3 + 2]; img.data[p + 3] = 255; }
    og.putImageData(img, 0, 0);
    ctx.save(); ctx.imageSmoothingEnabled = !!o.smooth; ctx.drawImage(off, a.x0, a.y0, a.w, a.h); ctx.restore();
    return { vmin, vmax };
  };
  /** Colorbar vertikal. */
  P.colorbar = (ctx, x, y, w, h, cmap, vmin, vmax, label, theme) => {
    const t = theme || P.theme();
    for (let i = 0; i < h; i++) { ctx.fillStyle = P.rgb(P.cmap(cmap, 1 - i / h)); ctx.fillRect(x, y + i, w, 1); }
    P.text(ctx, P.fmt(vmax), x + w + 4, y + 9, { size: 10.5, theme: t, mono: true });
    P.text(ctx, P.fmt(vmin), x + w + 4, y + h, { size: 10.5, theme: t, mono: true });
    if (label) P.text(ctx, label, x + w + 4, y + h / 2 + 4, { size: 10.5, theme: t });
  };
  /** Bar chart sederhana (vertikal). o: { color, colors[], labels[], gap=0.2, y:[min,max] } */
  P.bars = (ctx, a, values, sy, o = {}) => {
    const t = o.theme || P.theme(), n = values.length, bw = a.w / n, gap = (o.gap == null ? 0.2 : o.gap) * bw;
    values.forEach((v, i) => { const y = sy(v), y0 = sy(o.base || 0); ctx.fillStyle = (o.colors && o.colors[i]) || o.color || t.accent; ctx.fillRect(a.x0 + i * bw + gap / 2, Math.min(y, y0), bw - gap, Math.abs(y0 - y)); if (o.labels) P.text(ctx, o.labels[i], a.x0 + i * bw + bw / 2, a.y1 + 15, { align: 'center', size: 11, theme: t }); });
  };
  /** Legenda horizontal satu baris di (x,y). items: [{label, color, dash?, mark?}]; mark 'box' (kotak, untuk bar) atau 'dot' (titik, untuk scatter), default garis. (mark: QA M14) */
  P.legend = (ctx, items, x, y, theme) => {
    const t = theme || P.theme(); let cx = x;
    ctx.save(); ctx.font = `500 12px ${t.font}`;
    items.forEach((it) => { if (it.mark === 'box' || it.mark === 'dot') { ctx.fillStyle = it.color; if (it.mark === 'box') ctx.fillRect(cx + 2, y - 10, 12, 12); else { ctx.beginPath(); ctx.arc(cx + 8, y - 4, 4.5, 0, Math.PI * 2); ctx.fill(); } } else { ctx.strokeStyle = it.color; ctx.lineWidth = 2.5; if (it.dash) ctx.setLineDash(it.dash); else ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(cx, y - 4); ctx.lineTo(cx + 16, y - 4); ctx.stroke(); } ctx.fillStyle = t.ink2; ctx.fillText(it.label, cx + 21, y); cx += 30 + ctx.measureText(it.label).width + 10; });
    ctx.restore();
  };
  /** Bagi item legenda menjadi baris yang muat di lebar maxW px (jarak antar-item sama dengan P.legend). Return array baris. (QA M11/M13) */
  P.legendRows = (ctx, items, maxW, theme) => { const t = theme || P.theme(); ctx.save(); ctx.font = `500 12px ${t.font}`; const rows = [[]]; let cx = 0; items.forEach((it) => { const wi = 30 + ctx.measureText(it.label).width + 10; if (rows[rows.length - 1].length && cx + wi - 10 > maxW) { rows.push([]); cx = 0; } rows[rows.length - 1].push(it); cx += wi; }); ctx.restore(); return rows; };
  /** Legenda yang membungkus ke baris berikut bila tidak muat di maxW px; jarak baris 16 px. Return jumlah baris: pakai untuk menggeser area plot ke bawah, mis. margin atas = 14 + 16·(baris − 1). Hitung dulu dengan P.legendRows(...).length bila margin harus diketahui sebelum menggambar. */
  P.legendWrap = (ctx, items, x, y, maxW, theme) => { const rows = P.legendRows(ctx, items, maxW, theme); rows.forEach((r, i) => P.legend(ctx, r, x, y + i * 16, theme)); return rows.length; };
  /** Penanda vertikal (mis. waktu playback). */
  P.vline = (ctx, a, x, color, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; if (dash) ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y1); ctx.stroke(); ctx.restore(); };
  P.dot = (ctx, x, y, r, color, stroke) => { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill(); if (stroke) { ctx.lineWidth = 1.5; ctx.strokeStyle = stroke; ctx.stroke(); } };
  /** Titik 2D cepat. pts: Float32Array [x0,y0,…]; o: { color | colors(i) → css, r=2, alpha=0.8, clip:area, n } */
  P.scatter = (ctx, pts, sx, sy, o = {}) => { const n = o.n || pts.length / 2, r = o.r || 2; ctx.save(); if (o.clip) { ctx.beginPath(); ctx.rect(o.clip.x0, o.clip.y0, o.clip.w, o.clip.h); ctx.clip(); } ctx.globalAlpha = o.alpha == null ? 0.8 : o.alpha; ctx.fillStyle = o.color || P.theme().accent; for (let i = 0; i < n; i++) { if (o.colors) ctx.fillStyle = o.colors(i); const x = sx(pts[2 * i]), y = sy(pts[2 * i + 1]); if (r <= 1.5) ctx.fillRect(x - r, y - r, 2 * r, 2 * r); else { ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fill(); } } ctx.restore(); };
  /** Heatmap fungsi f(x, y) di area; o: { x:[a,b], y:[a,b], res=64, cmap='magma', vmin, vmax, alpha, smooth=true, map(v) } → { vmin, vmax } */
  P.field = (ctx, a, f, o) => { const W = o.res || 64, H = Math.max(2, Math.round((W * a.h) / a.w)), v = new Float32Array(W * H); let mn = Infinity, mx = -Infinity; for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const q = f(o.x[0] + ((i + 0.5) / W) * (o.x[1] - o.x[0]), o.y[1] - ((j + 0.5) / H) * (o.y[1] - o.y[0])); v[j * W + i] = q; if (q < mn) mn = q; if (q > mx) mx = q; } const lo = o.vmin == null ? mn : o.vmin, hi = o.vmax == null ? mx : o.vmax, off = document.createElement('canvas'); off.width = W; off.height = H; const g = off.getContext('2d'), id = g.createImageData(W, H), lut = P.lut(o.cmap || 'magma'); for (let k = 0; k < W * H; k++) { const u = clamp(Math.round(((v[k] - lo) / (hi - lo || 1)) * 255), 0, 255); id.data[4 * k] = lut[3 * u]; id.data[4 * k + 1] = lut[3 * u + 1]; id.data[4 * k + 2] = lut[3 * u + 2]; id.data[4 * k + 3] = 255; } g.putImageData(id, 0, 0); ctx.save(); ctx.globalAlpha = o.alpha == null ? 1 : o.alpha; ctx.imageSmoothingEnabled = o.smooth !== false; ctx.drawImage(off, a.x0, a.y0, a.w, a.h); ctx.restore(); return { vmin: lo, vmax: hi }; };
  /** Medan vektor f(x, y) → [u, v]; o: { x, y, n=15, color, scale (px per satuan; default otomatis), max (panjang maks px) } */
  P.quiver = (ctx, a, f, o) => { const n = o.n || 15, m = Math.max(3, Math.round((n * a.h) / a.w)), V = []; let mx = 0; for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) { const x = o.x[0] + ((i + 0.5) / n) * (o.x[1] - o.x[0]), y = o.y[0] + ((j + 0.5) / m) * (o.y[1] - o.y[0]), q = f(x, y); mx = Math.max(mx, Math.hypot(q[0], q[1])); V.push([x, y, q[0], q[1]]); } const L = o.max || (0.85 * a.w) / n, k = o.scale || L / (mx || 1); V.forEach(([x, y, u, v]) => { let dx = u * k, dy = -v * k; const l = Math.hypot(dx, dy); if (l < 0.6) return; if (l > L) { dx *= L / l; dy *= L / l; } const px = a.x0 + ((x - o.x[0]) / (o.x[1] - o.x[0])) * a.w, py = a.y1 - ((y - o.y[0]) / (o.y[1] - o.y[0])) * a.h; P.arrow(ctx, px - dx / 2, py - dy / 2, px + dx / 2, py + dy / 2, o.color || P.theme().ink2, Math.min(5, l * 0.45), o.width || 1.2); }); };
  /** Gambar citra IMG di kotak dengan judul opsional di atasnya. o: opsi IMG.draw + { title, theme } */
  P.image = (ctx, im, x, y, w, h, o = {}) => { window.IMG.draw(ctx, im, x, y, w, h, o); if (o.title) P.text(ctx, o.title, x + w / 2, y - 6, { align: 'center', size: o.titleSize || 11.5, theme: o.theme, color: o.titleColor }); };
  /** Deret citra dalam satu baris (membungkus). items: [{ im, title, …opsi }]; return tinggi terpakai. o: { size, gap=10, theme } */
  P.strip = (ctx, items, x, y, maxW, o = {}) => { const s = o.size || 72, g = o.gap == null ? 10 : o.gap, per = Math.max(1, Math.floor((maxW + g) / (s + g))), rh = s + g + 16; items.forEach((it, i) => P.image(ctx, it.im, x + (i % per) * (s + g), y + 16 + Math.floor(i / per) * rh, s, s, Object.assign({ theme: o.theme, border: (o.theme || P.theme()).line2 }, it))); return Math.ceil(items.length / per) * rh; };
  /** Histogram nilai mentah → bar. o: { bins=40, range:[a,b], color, alpha, density=true } → { x, y, w, max } (sumbu y digambar pemanggil lewat sy) */
  P.histogram = (vals, o = {}) => { const n = o.bins || 40; let [a, b] = o.range || [Infinity, -Infinity]; if (!o.range) for (const v of vals) { if (v < a) a = v; if (v > b) b = v; } const w = (b - a) / n || 1, c = new Float64Array(n); let t = 0; for (const v of vals) if (v >= a && v <= b) { c[Math.min(n - 1, Math.floor((v - a) / w))]++; t++; } if (o.density !== false) for (let i = 0; i < n; i++) c[i] /= (t || 1) * w; return { x: Array.from(c, (_, i) => a + (i + 0.5) * w), y: Array.from(c), w, max: Math.max(...c) }; };
  /* ---------- tambahan kursus Generative AI (FOUNDATION-SPEC §3.3): token, matriks, batang horizontal ---------- */
  /**
   * Chip token yang membungkus baris. toks: [{text, id?, color?, warn?, sub?}] (warn = potongan UTF-8 tak lengkap → warna peringatan).
   * o: { size=13, pad=5, gap=4, rowGap=6, visibleSpace=true (spasi → ·, newline → ↵), showIds=false, active (indeks disorot), colors (palet), theme, alpha=0.22 }
   * → { height, boxes: [{x, y, w, h, i}], hit(px, py) → indeks | −1 } untuk tooltip/hover di pemanggil.
   */
  P.tokens = (ctx, toks, x, y, maxW, o = {}) => {
    const t = o.theme || P.theme(), size = o.size || 13, pad = o.pad == null ? 5 : o.pad, gap = o.gap == null ? 4 : o.gap, idH = o.showIds ? size * 0.85 : 0, h = size + pad * 2, pal = o.colors || [t.accent, t.cyan, t.violet, t.green, t.yellow];
    ctx.save(); ctx.font = `500 ${size}px ${t.mono}`; ctx.textBaseline = 'middle';
    let cx = x, cy = y; const boxes = [];
    toks.forEach((tk, i) => {
      const raw = tk.text == null ? '' : String(tk.text), label = o.visibleSpace === false ? raw : raw.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '→') || '∅';
      const w = Math.max(size * 0.9, ctx.measureText(label).width + pad * 2);
      if (cx + w > x + maxW && cx > x) { cx = x; cy += h + idH + (o.rowGap == null ? 6 : o.rowGap); }
      const col = tk.warn ? t.red || '#ff5e6e' : tk.color || pal[i % pal.length];
      ctx.globalAlpha = o.active === i ? 0.55 : o.alpha == null ? 0.22 : o.alpha; ctx.fillStyle = col; P.rrect(ctx, cx, cy, w, h, 5); ctx.fill();
      ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = o.active === i ? 2 : 1; P.rrect(ctx, cx + 0.5, cy + 0.5, w - 1, h - 1, 5); ctx.stroke();
      ctx.fillStyle = t.ink; ctx.textAlign = 'center'; ctx.fillText(label, cx + w / 2, cy + h / 2 + 0.5);
      if (o.showIds && tk.id != null) { ctx.fillStyle = t.muted; ctx.font = `500 ${Math.round(size * 0.72)}px ${t.mono}`; ctx.fillText(String(tk.id), cx + w / 2, cy + h + idH / 2 + 1); ctx.font = `500 ${size}px ${t.mono}`; }
      boxes.push({ x: cx, y: cy, w, h: h + idH, i }); cx += w + gap;
    });
    ctx.restore();
    const height = boxes.length ? boxes[boxes.length - 1].y + h + idH - y : 0;
    return { height, boxes, hit: (px, py) => { const b = boxes.find((q) => px >= q.x && px <= q.x + q.w && py >= q.y && py <= q.y + q.h); return b ? b.i : -1; } };
  };
  /** tinggi yang dibutuhkan P.tokens tanpa menggambar (untuk mengatur tinggi kanvas) */
  P.tokensHeight = (ctx, toks, maxW, o = {}) => { const t = o.theme || P.theme(), off = document.createElement('canvas').getContext('2d'); off.font = `500 ${o.size || 13}px ${t.mono}`; const r = P.tokens(off, toks, 0, 0, maxW, Object.assign({}, o, { theme: t })); return r.height; };
  /**
   * Heatmap matriks berlabel (attention, PMI, confusion). M: array baris (number[] atau Float32Array).
   * o: { cmap='viridis', vmin, vmax, rowLabels, colLabels, values=false (angka di sel bila cukup besar), digits=2, mask(r,c) → true = sel dilewati (mis. mask kausal),
   *      highlight:[r,c], labelSize=11, maxLabel=10 (karakter), theme, gridLines=true,
   *      colRotate=false | true | 'auto' (label kolom miring bila lebih lebar dari sel; laporan builder M09), colAngle=−45 (derajat; −90 = tegak), colMaxH=96 } → { cell(px, py) → [r, c] | null, cw, ch, x0, y0 }
   */
  P.matrix = (ctx, a, M, o = {}) => {
    const t = o.theme || P.theme(), R = M.length, C = R ? M[0].length : 0, ls = o.labelSize || 11, lw = o.rowLabels ? Math.min(90, 8 + ls * 0.62 * Math.min(o.maxLabel || 10, Math.max(...o.rowLabels.map((s) => String(s).length)))) : 0;
    const cut0 = (s) => { s = String(s); const m = o.maxLabel || 10; return s.length > m ? s.slice(0, m - 1) + '…' : s; };
    const x0 = a.x0 + lw, cw = (a.x1 - x0) / Math.max(1, C);
    let rot = false, lh = 0, ang = ((o.colAngle == null ? -45 : o.colAngle) * Math.PI) / 180;
    if (o.colLabels) {
      ctx.save(); ctx.font = `500 ${ls}px ${t.mono}`; const wmax = Math.max(0, ...o.colLabels.map((s) => ctx.measureText(cut0(s)).width)); ctx.restore();
      rot = o.colRotate === true || (o.colRotate === 'auto' && wmax > cw - 2);
      lh = rot ? Math.min(o.colMaxH || 96, Math.ceil(wmax * Math.abs(Math.sin(ang)) + ls * (1 + Math.abs(Math.cos(ang))))) : ls + 10;
    }
    const y0 = a.y0 + lh, ch = (a.y1 - y0) / Math.max(1, R);
    let mn = o.vmin, mx = o.vmax; if (mn == null || mx == null) { let p = Infinity, q = -Infinity; M.forEach((row, r) => Array.from(row).forEach((v, c) => { if (o.mask && o.mask(r, c)) return; if (v < p) p = v; if (v > q) q = v; })); if (mn == null) mn = p; if (mx == null) mx = q; }
    const span = mx - mn || 1, cut = (s) => { s = String(s); const m = o.maxLabel || 10; return s.length > m ? s.slice(0, m - 1) + '…' : s; };
    ctx.save();
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      const X = x0 + c * cw, Y = y0 + r * ch;
      if (o.mask && o.mask(r, c)) { ctx.fillStyle = t.panel2 || t.panel; ctx.fillRect(X, Y, cw, ch); continue; }
      const v = M[r][c], u = (v - mn) / span; ctx.fillStyle = P.rgb(P.cmap(o.cmap || 'viridis', u)); ctx.fillRect(X, Y, Math.ceil(cw), Math.ceil(ch));
      if (o.values && cw > 26 && ch > 14) P.text(ctx, Number(v).toFixed(o.digits == null ? 2 : o.digits).replace('.', ','), X + cw / 2, Y + ch / 2 + 4, { align: 'center', size: Math.min(11, ch * 0.6), color: u > 0.6 ? '#111' : '#f5f5f5', theme: t });
    }
    if (o.gridLines !== false && cw > 6 && ch > 6) { ctx.strokeStyle = t.bg; ctx.lineWidth = 1; for (let c = 0; c <= C; c++) { ctx.beginPath(); ctx.moveTo(x0 + c * cw, y0); ctx.lineTo(x0 + c * cw, y0 + R * ch); ctx.stroke(); } for (let r = 0; r <= R; r++) { ctx.beginPath(); ctx.moveTo(x0, y0 + r * ch); ctx.lineTo(x0 + C * cw, y0 + r * ch); ctx.stroke(); } }
    if (o.highlight) { const [r, c] = o.highlight; ctx.strokeStyle = t.accent; ctx.lineWidth = 2; ctx.strokeRect(x0 + c * cw + 1, y0 + r * ch + 1, cw - 2, ch - 2); }
    if (o.rowLabels) o.rowLabels.forEach((s, r) => { if (ch >= ls * 0.9 || r % Math.ceil((ls * 0.9) / ch) === 0) P.text(ctx, cut(s), x0 - 5, y0 + r * ch + ch / 2 + 4, { align: 'right', size: ls, mono: true, theme: t }); });
    if (o.colLabels && !rot) { const step = Math.max(1, Math.ceil((ls * 0.62 * 4) / cw)); o.colLabels.forEach((s, c) => { if (c % step === 0) P.text(ctx, cut(s), x0 + c * cw + cw / 2, a.y0 + ls, { align: 'center', size: ls, mono: true, theme: t }); }); }
    if (o.colLabels && rot) { const step = Math.max(1, Math.ceil((ls * 1.15) / cw)); ctx.font = `500 ${ls}px ${t.mono}`; ctx.fillStyle = t.ink2 || t.ink; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; o.colLabels.forEach((s, c) => { if (c % step) return; ctx.save(); ctx.translate(x0 + c * cw + cw / 2, y0 - 5); ctx.rotate(ang); ctx.fillText(cut(s), 0, 0); ctx.restore(); }); }
    ctx.restore();
    return { x0, y0, cw, ch, vmin: mn, vmax: mx, cell: (px, py) => { const c = Math.floor((px - x0) / cw), r = Math.floor((py - y0) / ch); return r >= 0 && r < R && c >= 0 && c < C ? [r, c] : null; } };
  };
  /**
   * Batang horizontal berlabel (top-k token berikutnya, peringkat). items: [{label, value, color?, note?}] (urutan dipertahankan).
   * o: { max (skala; default nilai terbesar), fmt(v) → teks, labelW=110, rowH=22, gap=5, highlight (indeks), theme } → { height, row(py) → indeks | −1 }
   */
  P.hbars = (ctx, a, items, o = {}) => {
    const t = o.theme || P.theme(), lw = o.labelW == null ? 110 : o.labelW, rh = o.rowH || 22, gap = o.gap == null ? 5 : o.gap, mx = o.max || Math.max(1e-12, ...items.map((it) => it.value)), fmt = o.fmt || ((v) => P.fmt(v)), pal = P.palette(t), valW = 64;
    const bw = Math.max(10, a.x1 - a.x0 - lw - valW);
    items.forEach((it, i) => {
      const y = a.y0 + i * (rh + gap), w = Math.max(1, (bw * Math.max(0, it.value)) / mx);
      P.text(ctx, String(it.label), a.x0 + lw - 8, y + rh / 2 + 4, { align: 'right', size: 12, mono: true, color: o.highlight === i ? t.ink : t.ink2, theme: t });
      ctx.save(); ctx.globalAlpha = o.highlight == null || o.highlight === i ? 0.9 : 0.45; ctx.fillStyle = it.color || pal[0]; P.rrect(ctx, a.x0 + lw, y + 2, w, rh - 4, 3); ctx.fill(); ctx.restore();
      P.text(ctx, fmt(it.value) + (it.note ? ' ' + it.note : ''), a.x0 + lw + w + 6, y + rh / 2 + 4, { size: 11.5, theme: t });
    });
    return { height: items.length * (rh + gap), row: (py) => { const i = Math.floor((py - a.y0) / (rh + gap)); return i >= 0 && i < items.length ? i : -1; } };
  };
  P.arrow = (ctx, x0, y0, x1, y1, color, head = 8, width = 1.6) => { const a = Math.atan2(y1 - y0, x1 - x0); ctx.save(); ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = width; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - Math.cos(a) * head * 0.6, y1 - Math.sin(a) * head * 0.6); ctx.stroke(); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - head * Math.cos(a - 0.4), y1 - head * Math.sin(a - 0.4)); ctx.lineTo(x1 - head * Math.cos(a + 0.4), y1 - head * Math.sin(a + 0.4)); ctx.closePath(); ctx.fill(); ctx.restore(); };

  /**
   * Line plot siap pakai. cfg: { series:[{x?, y, color, label, dash, width, fill}], x:[min,max]?, y:[min,max]?, xlabel, ylabel, xlog, ylog, legend=true, height }
   * Return api.mount + update(cfg2) untuk mengganti data.
   */
  P.linePlot = (canvas, cfg) => {
    let C = cfg;
    const api = P.mount(canvas, ({ ctx, w, h, theme }) => {
      const a = P.area(w, h, C.margin);
      const pal = P.palette(theme);
      let xr = C.x, yr = C.y;
      const kosong = !C.series.some((s) => s.y.length); // seri kosong → sumbu 0..1 tanpa garis
      if (!xr) { let mn = Infinity, mx = -Infinity; C.series.forEach((s) => { const xs = s.x || s.y.map((_, i) => i); xs.forEach((v) => { if (v < mn) mn = v; if (v > mx) mx = v; }); }); xr = kosong ? [0, 1] : [mn, mx]; }
      if (!yr) { let mn = Infinity, mx = -Infinity; C.series.forEach((s) => s.y.forEach((v) => { if (v == null || !isFinite(v)) return; if (v < mn) mn = v; if (v > mx) mx = v; })); const pad = (mx - mn) * 0.08 || 1; yr = kosong ? [C.ylog ? 0.1 : 0, 1] : [C.ylog ? mn : mn - pad, mx + pad]; }
      const { sx, sy } = P.axes(ctx, a, { x: xr, y: yr, xlabel: C.xlabel, ylabel: C.ylabel, xlog: C.xlog, ylog: C.ylog, theme, xfmt: C.xfmt, yfmt: C.yfmt });
      C.series.forEach((s, i) => P.line(ctx, s.x || null, s.y, sx, sy, { color: s.color || pal[i % pal.length], width: s.width, dash: s.dash, fill: s.fill ? a.y1 : null, clip: a, step: s.step }));
      if (C.legend !== false && C.series.some((s) => s.label)) P.legend(ctx, C.series.filter((s) => s.label).map((s, i) => ({ label: s.label, color: s.color || pal[C.series.indexOf(s) % pal.length], dash: s.dash })), a.x0 + 8, a.y0 + 14, theme);
      if (C.after) C.after({ ctx, a, sx, sy, theme });
    }, { height: cfg.height || 260 });
    api.update = (c2) => { C = Object.assign({}, C, c2); api.redraw(); };
    return api;
  };
})();
