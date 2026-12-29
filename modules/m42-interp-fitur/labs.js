/* =========================================================================
   M42 · Interpretability II — lab interaktif
   hero-m42 · lab-dua-fitur · lab-toy-superposition · lab-fitur-3d · lab-penjelajah-fitur · lab-sae-mini
   · lab-steering · lab-graf-atribusi · VAI.m42.selftest()
   Sumber angka:
   - toy model (2D/3D): dilatih di browser, float64, gradien manual + AdamW semantik torch (R42 §7.1), RNG mulberry32
     kursus (identik NN.rng / project/llm_mini/rng.py). Run tersimpan: code/toy_superposition.py (NumPy, 26 Des 2026).
   - SAE mini: aktivasi nyata resid_pre[3] stories260K dihitung di browser dengan LM (model kepala 3 blok, paritas
     persis dengan model penuh), SAE dilatih di browser dengan gradien manual (R42 §2.3), dicek beda hingga di selftest.
   - penjelajah: aset praterhitung sae-fitur-publik (code/ekstrak_fitur_sae.py).
   - steering: LM.run/LM.generateAsync dengan opts.steer; angka acuan code/steering_cpu.py (NumPy semantik run.c).
   - graf atribusi: jaringan rancangan tangan R42 §3.5 (= code/graf_atribusi.py).
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m42 = VAI.m42 || {});
  const imul = Math.imul, sqrt = Math.sqrt; // lokal: loop panas tanpa pencarian global

  /* ------------------------------------------------------------------ util */
  const fx = (v, d = 2) => (Number.isFinite(v) ? Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–');
  const fint = (v) => Number(Math.round(v)).toLocaleString('id-ID');
  const SUPD = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const fkecil = (v, s = 2) => { if (!Number.isFinite(v)) return '–'; if (v === 0) return '0'; const a = Math.abs(v); if (a >= 1e-3) return fx(v, Math.max(0, s - Math.floor(Math.log10(a)))); const e = Math.floor(Math.log10(a)), m = v / 10 ** e; return fx(m, 1) + '·10' + String(e).split('').map((c) => SUPD[c]).join(''); };
  const fp = (p) => String(p).replace('.', ',');
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c="${n}"]`), r: (n) => el.querySelector(`[data-role="${n}"]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const raf = (f) => requestAnimationFrame(f);
  const onVisible = (el, cb) => { let vis = true; if ('IntersectionObserver' in window) new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; if (cb) cb(vis); }, { rootMargin: '150px' }).observe(el); return () => vis; };
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const FC = (th, i) => [th.accent, th.cyan, th.yellow, th.violet, th.green, th.orange, th.red, th.ink2][i % 8];
  const FV = ['--accent', '--cyan', '--yellow', '--violet', '--green', '--orange', '--red', '--ink-2'];

  /** mulberry32 + Box–Muller dengan spare: urutan identik NN.rng / IMG.rng / project/llm_mini/rng.py, tetapi state terbuka (r.s) agar bisa di-inline */
  function mkRng(seed) {
    const r = { s: (seed >>> 0) || 0x9e3779b9, spare: null };
    r.uniform = () => { let s = r.s | 0; s = (s + 0x6d2b79f5) | 0; r.s = s; let t = imul(s ^ (s >>> 15), 1 | s); t = (t + imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    r.normal = () => { if (r.spare !== null) { const v = r.spare; r.spare = null; return v; } let u = 0; while (u === 0) u = r.uniform(); const v = r.uniform(), q = sqrt(-2 * Math.log(u)); r.spare = q * Math.sin(2 * Math.PI * v); return q * Math.cos(2 * Math.PI * v); };
    return r;
  }
  M.mkRng = mkRng;

  /* ============================================================== TOY MODEL */
  /* run tersimpan code/toy_superposition.py (NumPy, seed 0, 4 restart, 2.000 langkah; W (m, n), kolom = arah fitur) */
  const TOY_SAVED = {"n5_m2_p1":{"W":[[0.9523,-0.2847,0.1362,0.0922,0.0405],[0.2498,0.9375,0.2579,0.0106,-0.0137]],"b":[-0.1298,-0.0464,0.2561,0.4382,0.4948]},"n5_m2_p0.3":{"W":[[-0.3602,0.9388,-0.9439,0.3513,-0.002],[-0.9477,-0.3513,0.3582,0.9414,-0.0047]],"b":[0.0146,0.0171,0.0207,0.0225,0.1548]},"n5_m2_p0.05":{"W":[[-0.8679,0.3055,-0.9566,1.1274,0.4189],[0.7361,-1.0937,-0.6065,-0.0469,1.0255]],"b":[-0.2453,-0.245,-0.2353,-0.2455,-0.2343]},"n8_m3_p1":{"W":[[0.1939,0.5544,-0.0744,-0.6712,-0.1686,0.0164,-0.4024,0.1149],[-0.0035,-0.1341,-0.1897,0.102,-0.8246,-0.1693,0.1445,0.4646],[-0.1399,0.4925,0.3929,0.1345,0.2447,0.0364,0.3846,0.5984]],"b":[0.6855,0.0489,0.0162,0.2363,-0.0553,0.4225,0.0476,0.0239]},"n8_m3_p0.3":{"W":[[0.2927,0.7769,0.5709,-0.7702,-0.0131,-0.2973,-0.5799,-0.0161],[0.522,0.3795,-0.7682,-0.3703,0.0044,-0.5281,0.7794,-0.0181],[0.8068,-0.5281,0.2946,0.5353,0.0055,-0.8077,-0.2945,0.0017]],"b":[0.0195,0.0233,0.0177,0.0111,0.1533,0.0156,0.0197,0.1562]},"n8_m3_p0.1":{"W":[[0.4589,-0.1818,0.9031,-1.0855,-0.2417,-0.3692,-0.2966,0.8083],[-0.0753,-0.5444,-0.5598,-0.0984,-0.99,0.8277,0.7256,0.7135],[-0.9779,0.9251,0.215,-0.0156,-0.3678,-0.6098,0.7487,0.0864]],"b":[-0.2075,-0.2049,-0.203,-0.1983,-0.2073,-0.2218,-0.2149,-0.2033]},"n6_m3_p0.1":{"W":[[-0.7422,0.6678,0.7497,-0.1237,-0.6678,0.1273],[-0.5321,-0.6855,0.542,-0.4966,0.6898,0.4993],[0.409,0.3032,-0.4157,-0.8635,-0.2994,0.868]],"b":[0.0013,-0.0026,0.0024,-0.0008,0.0017,0.0002]},"n4_m3_p0.1":{"W":[[-0.6776,-0.7025,-0.1987,0.7128],[-0.4828,0.22,0.8464,-0.2271],[0.5559,-0.6741,0.4939,0.6749]],"b":[-0.0004,0.0044,0,0.0033]}};
  const savedSol = (n, m, p) => { const s = TOY_SAVED[`n${n}_m${m}_p${p}`]; if (!s) return null; const W = new Float64Array(m * n); for (let k = 0; k < m; k++) for (let j = 0; j < n; j++) W[k * n + j] = s.W[k][j]; return { W, b: Float64Array.from(s.b) }; };

  function toyState(n, m, R) {
    const sg = sqrt(2 / (n + m)), W = new Float64Array(m * n);
    for (let k = 0; k < m; k++) for (let j = 0; j < n; j++) W[k * n + j] = sg * R.normal();  // urutan: baris k lalu kolom j (paritas R42)
    return { W, b: new Float64Array(n), mW: new Float64Array(m * n), vW: new Float64Array(m * n), mb: new Float64Array(n), vb: new Float64Array(n), gW: new Float64Array(m * n), gb: new Float64Array(n), x: new Float64Array(n), h: new Float64Array(m), gz: new Float64Array(n), gh: new Float64Array(m), t: 0, loss: NaN };
  }
  /** Latih langkah from+1 … to. R = rng (dipakai untuk init lalu data, seperti paritas R42). o: {n, m, p, imp, B, lr, wd, relu} */
  function toyTrain(R, o, from, to, st) {
    const { n, m, p, imp, B, lr, wd } = o, relu = o.relu !== false, Bn = B * n, W = st.W, b = st.b, mW = st.mW, vW = st.vW, mb = st.mb, vb = st.vb, gW = st.gW, gb = st.gb, x = st.x, h = st.h, gz = st.gz, gh = st.gh;
    let s = R.s | 0, loss = 0;
    for (let t = from + 1; t <= to; t++) {
      gW.fill(0); gb.fill(0); loss = 0;
      for (let q = 0; q < B; q++) {
        for (let i = 0; i < n; i++) { // dua uniform per fitur: v lalu g (mulberry32 di-inline)
          s = (s + 0x6d2b79f5) | 0; let u = imul(s ^ (s >>> 15), 1 | s); u = (u + imul(u ^ (u >>> 7), 61 | u)) ^ u; const v = ((u ^ (u >>> 14)) >>> 0) / 4294967296;
          s = (s + 0x6d2b79f5) | 0; u = imul(s ^ (s >>> 15), 1 | s); u = (u + imul(u ^ (u >>> 7), 61 | u)) ^ u; const g = ((u ^ (u >>> 14)) >>> 0) / 4294967296;
          x[i] = g < p ? v : 0;
        }
        for (let k = 0; k < m; k++) { let a = 0; const o2 = k * n; for (let j = 0; j < n; j++) a += W[o2 + j] * x[j]; h[k] = a; }
        for (let i = 0; i < n; i++) { let a = b[i]; for (let k = 0; k < m; k++) a += W[k * n + i] * h[k]; const y = relu ? (a > 0 ? a : 0) : a, dd = y - x[i]; loss += imp[i] * dd * dd; gz[i] = !relu || a > 0 ? (2 * imp[i] * dd) / Bn : 0; }
        for (let k = 0; k < m; k++) { let a = 0; const o2 = k * n; for (let i = 0; i < n; i++) a += W[o2 + i] * gz[i]; gh[k] = a; }
        for (let k = 0; k < m; k++) { const o2 = k * n, hk = h[k], ghk = gh[k]; for (let j = 0; j < n; j++) gW[o2 + j] += hk * gz[j] + ghk * x[j]; }
        for (let i = 0; i < n; i++) gb[i] += gz[i];
      }
      loss /= Bn;
      const bc1 = 1 - 0.9 ** t, bc2 = sqrt(1 - 0.999 ** t), dec = 1 - lr * wd, a1 = lr / bc1;
      for (let q = 0; q < m * n; q++) { W[q] *= dec; const gq = gW[q]; mW[q] = 0.9 * mW[q] + 0.1 * gq; vW[q] = 0.999 * vW[q] + 0.001 * gq * gq; W[q] -= (a1 * mW[q]) / (sqrt(vW[q]) / bc2 + 1e-8); }
      for (let q = 0; q < n; q++) { b[q] *= dec; const gq = gb[q]; mb[q] = 0.9 * mb[q] + 0.1 * gq; vb[q] = 0.999 * vb[q] + 0.001 * gq * gq; b[q] -= (a1 * mb[q]) / (sqrt(vb[q]) / bc2 + 1e-8); }
      if (st.onStep) st.onStep(t, loss);
    }
    R.s = s; st.t = to; st.loss = loss; return st;
  }
  /** loss evaluasi pada N sampel segar dari rng(seed) tetap: sama untuk semua restart dan untuk W yang diputar */
  function toyEval(W, b, o, N = 20000, seed = 777) {
    const { n, m, p, imp } = o, relu = o.relu !== false, R = mkRng(seed), x = new Float64Array(n), h = new Float64Array(m); let L = 0;
    for (let s = 0; s < N; s++) {
      for (let i = 0; i < n; i++) { const v = R.uniform(), g = R.uniform(); x[i] = g < p ? v : 0; }
      for (let k = 0; k < m; k++) { let a = 0; for (let j = 0; j < n; j++) a += W[k * n + j] * x[j]; h[k] = a; }
      for (let i = 0; i < n; i++) { let a = b[i]; for (let k = 0; k < m; k++) a += W[k * n + i] * h[k]; const y = relu ? (a > 0 ? a : 0) : a; L += imp[i] * (y - x[i]) ** 2; }
    }
    return L / (N * n);
  }
  /** norma, dimensionalitas D_i, matriks kosinus, jumlah fitur terwakili (‖W_i‖ > 0,5) dan pasangan antipodal (cos < −0,95) */
  function toyGeom(W, n, m) {
    const norms = new Float64Array(n), D = new Float64Array(n), cos = Array.from({ length: n }, () => new Float64Array(n)), G = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < m; k++) s += W[k * n + i] ** 2; norms[i] = sqrt(s); }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = 0; for (let k = 0; k < m; k++) s += W[k * n + i] * W[k * n + j]; G[i][j] = s; cos[i][j] = s / ((norms[i] || 1e-12) * (norms[j] || 1e-12)); }
    for (let i = 0; i < n; i++) { if (norms[i] < 1e-9) { D[i] = 0; continue; } let den = 0; for (let j = 0; j < n; j++) den += (G[i][j] / norms[i]) ** 2; D[i] = norms[i] ** 2 / Math.max(den, 1e-12); }
    const rep = []; for (let i = 0; i < n; i++) if (norms[i] > 0.5) rep.push(i);
    const pairs = []; for (let a = 0; a < rep.length; a++) for (let c = a + 1; c < rep.length; c++) pairs.push(cos[rep[a]][rep[c]]);
    const anti = pairs.filter((c) => c < -0.95).length;
    return { norms, D, cos, G, rep, pairs: pairs.sort((a, b) => a - b), anti, sumD: D.reduce((a, b) => a + b, 0) };
  }
  /** label geometri (aturan R42 §7.2) */
  function toyLabel(g, n, m) {
    const r = g.rep.length, a = g.anti, P = g.pairs, cnt = (lo, hi) => P.filter((c) => c >= lo && c <= hi).length;
    if (r <= m && a === 0) return { key: 'pca', txt: `${r} fitur di arah sendiri (seperti PCA)` };
    if (m === 2 && r === 5 && a === 0 && cnt(0.2, 0.42) === 5 && cnt(-0.92, -0.7) === 5) return { key: 'pentagon', txt: 'pentagon (5 fitur, cos ≈ 0,31 dan −0,81)' };
    if (m === 3 && r === 8 && a === 0 && cnt(0.12, 0.38) === 16 && cnt(-0.6, -0.3) === 4 && cnt(-0.92, -0.68) === 8) return { key: 'antiprisma', txt: 'antiprisma persegi (8 fitur, tanpa pasangan antipodal)' };
    if (r >= 4 && 2 * a === r) return { key: 'antipodal', txt: m === 3 && r === 6 ? 'oktahedron (3 pasang antipodal)' : `${a} pasang antipodal` };
    if (a > 0 && r > 2 * a) return { key: 'campuran', txt: `${a} pasang antipodal + ${r - 2 * a} fitur di arah sendiri` };
    return { key: 'tak', txt: 'tak beraturan' };
  }
  /** jalankan K restart berurutan, dikerjakan per frame (≤ 12 ms), bisa dibatalkan dan dijeda */
  function runToy(o, K, steps, hooks = {}) {
    let cancelled = false;
    const promise = new Promise((resolve) => {
      let k = 0, st = null, R = null, t = 0; const results = [];
      const tick = () => {
        if (cancelled) { resolve(null); return; }
        if (hooks.paused && hooks.paused()) { setTimeout(() => raf(tick), 150); return; }
        const t0 = performance.now();
        while (performance.now() - t0 < 12 && k < K) {
          if (!st) { R = mkRng(1000 + k); st = toyState(o.n, o.m, R); st.curve = []; let ema = null; st.onStep = (tt, l) => { ema = ema == null ? l : 0.9 * ema + 0.1 * l; if (tt % 20 === 0 || tt === 1) st.curve.push([tt, ema]); }; t = 0; }
          const to = Math.min(steps, t + 50); toyTrain(R, o, t, to, st); t = to;
          if (t >= steps) { results.push({ W: st.W, b: st.b, L: toyEval(st.W, st.b, o), curve: st.curve, k }); k++; st = null; }
        }
        if (hooks.progress) hooks.progress((k + (st ? t / steps : 0)) / K, results);
        if (k >= K) { const best = results.reduce((a, b) => (b.L < a.L ? b : a)); resolve({ best, results }); return; }
        raf(tick);
      };
      raf(tick);
    });
    return { promise, cancel() { cancelled = true; } };
  }
  M.toy = { toyState, toyTrain, toyEval, toyGeom, toyLabel, savedSol };

  /* gambar panah fitur 2D di area kotak (cx, cy, R = px per satuan) */
  function drawArrows2D(ctx, th, W, n, cx, cy, R, opt = {}) {
    ctx.save(); ctx.strokeStyle = th.line2; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    ctx.globalAlpha = 0.4; ctx.beginPath(); ctx.moveTo(cx - R * 1.2, cy); ctx.lineTo(cx + R * 1.2, cy); ctx.moveTo(cx, cy - R * 1.2); ctx.lineTo(cx, cy + R * 1.2); ctx.stroke(); ctx.restore();
    const tips = [];
    for (let i = 0; i < n; i++) {
      const x = W[i], y = W[n + i], L = Math.hypot(x, y), tx = cx + x * R, ty = cy - y * R, col = FC(th, i);
      tips.push([tx, ty]);
      if (L * R > 6) Plot.arrow(ctx, cx, cy, tx, ty, col, Math.min(9, 4 + L * R * 0.08), opt.hover === i ? 3.4 : opt.width || 2.4);
      else Plot.dot(ctx, tx, ty, 3, col);
      if (opt.labels !== false && L * R > 14) { const ux = x / (L || 1), uy = y / (L || 1); Plot.text(ctx, 'f' + i, tx + ux * 11, ty - uy * 11 + 4, { theme: th, size: opt.size || 11, weight: 700, color: col, align: 'center' }); }
    }
    return tips;
  }

  /* ============================================================== HERO */
  VAI.lab('hero-m42', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Tiga panel lima panah fitur di bidang dua dimensi, hasil latih toy model: fitur padat menyimpan dua fitur, kepadatan 0,3 menyimpan dua pasang antipodal, fitur jarang menyimpan kelima fitur sebagai pentagon.');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = '5 fitur → 2 dimensi · hasil latih kursus · bawah: interferensi WᵀW'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), P = [['n5_m2_p1', 'p = 1 (padat)', '2 fitur'], ['n5_m2_p0.3', 'p = 0,3', '4 fitur'], ['n5_m2_p0.05', 'p = 0,05 (jarang)', '5 fitur']];
    const sols = P.map(([k]) => { const s = TOY_SAVED[k]; return [].concat(s.W[0], s.W[1]); });
    let w = 400, h = 320, phase = 0, last = 0;
    const draw = () => {
      const th = Plot.theme(), fs = w < 420 ? 11 : 12.5, capH = (cap.offsetHeight || 22) + 12;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Makin jarang fiturnya, makin banyak yang dijejalkan', 'Makin jarang, makin banyak fitur'], w - 24, { size: fs + 2, weight: 700, theme: th }), 12, 24, { theme: th, size: fs + 2, weight: 700, color: th.ink });
      const pw = (w - 24) / 3, cs = clamp(Math.floor(pw / 10), 6, 11), top = 36, avail = h - top - capH - 40 - 5 * cs - 12, R = Math.max(16, Math.min(pw * 0.4, avail * 0.44)), cy = top + avail / 2 + 2;
      P.forEach(([, t1, t2], i) => {
        const cx = 12 + pw * (i + 0.5), on = i === phase, W = sols[i];
        ctx.save(); ctx.globalAlpha = on ? 1 : 0.55; drawArrows2D(ctx, th, W, 5, cx, cy, R, { labels: false, width: on ? 2.6 : 2 }); ctx.restore();
        const ly = cy + R * 1.18 + 16;
        Plot.text(ctx, t1, cx, ly, { theme: th, size: fs, align: 'center', color: on ? th.ink : th.muted, weight: on ? 700 : 500 });
        Plot.text(ctx, t2, cx, ly + 16, { theme: th, size: fs, align: 'center', color: on ? th.accent : th.muted, weight: 700 });
        const hx = cx - 2.5 * cs, hy = ly + 26;
        for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) { const v = W[a] * W[b] + W[5 + a] * W[5 + b]; ctx.globalAlpha = (0.12 + 0.88 * Math.min(1, Math.abs(v) / 1.3)) * (on ? 1 : 0.6); ctx.fillStyle = v >= 0 ? th.accent : th.cyan; ctx.fillRect(hx + b * cs, hy + a * cs, cs - 1, cs - 1); }
        ctx.globalAlpha = 1;
      });
    };
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw(); };
    new ResizeObserver(size).observe(el); size();
    window.addEventListener('vai:theme', draw);
    const vis = onVisible(el), reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const loop = (t) => { if (!reduced && vis() && t - last > 1800) { phase = (phase + 1) % 3; last = t; draw(); } raf(loop); };
    raf(loop);
  }, { eager: true });

  /* ============================================================== LAB 0 — dua fitur satu dimensi (kalkulator) */
  const duaFitur = (p, I2) => ({ abaikan: I2 * (p / 3 - (p * p) / 4), antipodal: (p * p * (1 + I2)) / 6, pstar: (4 * I2) / (2 + 5 * I2) });
  function duaFiturMC(p, I2, N = 200000, seed = 2026) {
    const R = mkRng(seed); let ab = 0, an = 0;
    for (let s = 0; s < N; s++) {
      const v1 = R.uniform(), g1 = R.uniform(), v2 = R.uniform(), g2 = R.uniform(), x1 = g1 < p ? v1 : 0, x2 = g2 < p ? v2 : 0, h = x1 - x2;
      ab += I2 * (x2 - p / 2) ** 2; an += (Math.max(h, 0) - x1) ** 2 + I2 * (Math.max(-h, 0) - x2) ** 2;
    }
    return { abaikan: ab / N, antipodal: an / N };
  }
  M.duaFitur = duaFitur; M.duaFiturMC = duaFiturMC;
  VAI.lab('lab-dua-fitur', (el) => {
    const { c, r } = kit(el); let st = null, mc = null;
    let plot = null;
    plot = Plot.mount(r('kurva'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 56, r: 14, t: 34, b: 40 }), ymax = Math.max(0.05, ...[0, 0.25, 0.5, 0.75, 1].map((p) => Math.max(duaFitur(p, st.I2).abaikan, duaFitur(p, st.I2).antipodal))) * 1.08;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, ymax], xlabel: 'kepadatan p', ylabel: 'loss', theme: th });
      const xs = Array.from({ length: 101 }, (_, i) => i / 100);
      Plot.line(ctx, xs, xs.map((p) => duaFitur(p, st.I2).abaikan), sx, sy, { color: th.cyan, width: 2.4, clip: a });
      Plot.line(ctx, xs, xs.map((p) => duaFitur(p, st.I2).antipodal), sx, sy, { color: th.accent, width: 2.4, clip: a });
      const ps = st.d.pstar; if (ps <= 1) Plot.vline(ctx, a, sx(ps), th.muted, [5, 4]);
      Plot.vline(ctx, a, sx(st.p), th.line2);
      Plot.dot(ctx, sx(st.p), sy(st.d.abaikan), 4.5, th.cyan); Plot.dot(ctx, sx(st.p), sy(st.d.antipodal), 4.5, th.accent);
      if (mc && mc.p === st.p && mc.I2 === st.I2) { Plot.dot(ctx, sx(st.p), sy(mc.r.abaikan), 6, 'transparent', th.ink); Plot.dot(ctx, sx(st.p), sy(mc.r.antipodal), 6, 'transparent', th.ink); }
      const rows = Plot.legendRows(ctx, [{ label: 'buang fitur 2', color: th.cyan }, { label: 'antipodal (superposition)', color: th.accent }], w - 70, th);
      rows.forEach((row, i) => Plot.legend(ctx, row, a.x0 + 4, 16 + i * 16, th));
      if (ps <= 1) Plot.text(ctx, 'p* = ' + fx(ps, 3), sx(ps) + 5, a.y1 - 8, { theme: th, size: 11.5, color: th.ink2 });
    }, { height: 280 });
    const compute = () => {
      st = { p: +c('p').value, I2: +c('i2').value }; st.d = duaFitur(st.p, st.I2);
      const win = st.d.antipodal < st.d.abaikan ? 'antipodal' : 'buang fitur 2';
      r('out').innerHTML = stat(fx(st.d.abaikan, 5), 'loss buang fitur 2', 'cyan') + stat(fx(st.d.antipodal, 5), 'loss antipodal', 'acc') + stat(fx(st.d.pstar, 3), 'ambang p* = 4I₂/(2+5I₂)') + stat(win, 'pemenang pada p ini') + (mc && mc.p === st.p && mc.I2 === st.I2 ? stat(`${fx(mc.r.abaikan, 4)} / ${fx(mc.r.antipodal, 4)}`, 'Monte Carlo 200.000 sampel (buang / antipodal)') : '');
      plot.redraw();
    };
    c('mc').addEventListener('click', () => { const p = +c('p').value, I2 = +c('i2').value; mc = { p, I2, r: duaFiturMC(p, I2) }; compute(); });
    el.addEventListener('input', VAI.debounce(compute, 16));
    compute();
  });

  /* ============================================================== LAB 1 — toy model 2D */
  const PV2 = [1, 0.7, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01];
  VAI.lab('lab-toy-superposition', (el) => {
    const { c, r } = kit(el), n = 5, m = 2; let sol = null, runner = null, hover = -1, sweep = null;
    const vis = onVisible(el);
    const opts = () => { const rr = +c('r').value; return { n, m, p: PV2[+c('p').value], imp: Array.from({ length: n }, (_, i) => rr ** i), B: 256, lr: 0.003, wd: 0.01, relu: !c('linear').checked }; };
    const setSol = (W, b, o, src, extra = {}) => { const g = toyGeom(W, n, m); sol = Object.assign({ W, b, o, g, lab: toyLabel(g, n, m), src, L: toyEval(W, b, o) }, extra); };
    let pB = null, pP = null, pS = null;
    pB = Plot.mount(r('bidang'), ({ ctx, w, h, theme: th }) => {
      if (!sol) return;
      const R = Math.min(w, h) * 0.34, cx = w / 2, cy = h / 2 + 6;
      const tips = drawArrows2D(ctx, th, sol.W, n, cx, cy, R, { hover });
      sol.tips = tips;
      Plot.text(ctx, Plot.fitText(ctx, [`bidang tersembunyi (m = 2) · ${sol.lab.txt}`, sol.lab.txt], w - 16, { size: 12, weight: 650, theme: th }), 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      if (hover >= 0) {
        const g = sol.g, lines = [`f${hover}: ‖W‖ = ${fx(g.norms[hover], 2)} · D = ${fx(g.D[hover], 3)} · b = ${fx(sol.b[hover], 2)}`, 'cos: ' + [0, 1, 2, 3, 4].filter((j) => j !== hover).map((j) => `f${j} ${fx(g.cos[hover][j], 2)}`).join(' · ')];
        ctx.save(); ctx.font = `500 11.5px ${th.font}`; const bw = Math.min(w - 12, Math.max(...lines.map((s) => ctx.measureText(s).width)) + 14); ctx.restore();
        ctx.save(); ctx.fillStyle = th.panel2; ctx.strokeStyle = th.line2; Plot.rrect(ctx, 6, h - 46, bw, 40, 6); ctx.fill(); ctx.stroke(); ctx.restore();
        lines.forEach((s, i) => Plot.text(ctx, Plot.fitText(ctx, [s], bw - 12, { size: 11.5, theme: th }), 13, h - 30 + i * 16, { theme: th, size: 11.5, color: th.ink }));
      }
    }, { height: 300 });
    const hit = (e) => { if (!sol || !sol.tips) return; const q = pB.pos(e); let best = -1, bd = 16; sol.tips.forEach(([x, y], i) => { const d = Math.hypot(q.x - x, q.y - y); if (d < bd) { bd = d; best = i; } }); if (best !== hover) { hover = best; pB.redraw(); } };
    r('bidang').addEventListener('pointermove', hit); r('bidang').addEventListener('pointerdown', hit); r('bidang').addEventListener('pointerleave', () => { hover = -1; pB.redraw(); });
    pP = Plot.mount(r('panel'), ({ ctx, w, h, theme: th }) => {
      if (!sol) return;
      const G = sol.g.G, hs = Math.min(150, w * 0.42), lab = [0, 1, 2, 3, 4].map((i) => 'f' + i);
      Plot.text(ctx, 'WᵀW (interferensi)', 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      Plot.matrix(ctx, { x0: 6, y0: 22, x1: 6 + hs, y1: 22 + hs }, G.map((row) => Array.from(row)), { cmap: 'diverge', vmin: -1.35, vmax: 1.35, values: true, digits: 2, rowLabels: lab, colLabels: lab, theme: th, labelSize: 10.5 });
      // bias + D
      const bx = hs + 26, bw2 = w - bx - 8, bh = 76, gw = bw2 / n;
      Plot.text(ctx, 'bias bᵢ', bx, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const by0 = 28 + bh / 2, bmax = 0.6; ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(bx, by0); ctx.lineTo(bx + bw2, by0); ctx.stroke();
      for (let i = 0; i < n; i++) { const v = clamp(sol.b[i], -bmax, bmax), hh = (v / bmax) * (bh / 2); ctx.fillStyle = FC(th, i); ctx.globalAlpha = 0.85; ctx.fillRect(bx + i * gw + gw * 0.2, v >= 0 ? by0 - hh : by0, gw * 0.6, Math.abs(hh)); ctx.globalAlpha = 1; Plot.text(ctx, fx(sol.b[i], 2), bx + i * gw + gw / 2, v >= 0 ? by0 - hh - 3 : by0 - hh + 11, { theme: th, size: 10, align: 'center', color: th.muted }); }
      const dy0 = 28 + bh + 22, dh = 70;
      Plot.text(ctx, 'dimensionalitas Dᵢ', bx, dy0 - 6, { theme: th, size: 12, weight: 650, color: th.ink2 });
      [[1, '1', 0], [0.5, '½', -9], [0.4, '⅖', 2]].forEach(([v, t, dy]) => { const y = dy0 + dh - v * dh; ctx.save(); ctx.strokeStyle = th.line2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(bx, y); ctx.lineTo(bx + bw2 - 14, y); ctx.stroke(); ctx.restore(); Plot.text(ctx, t, bx + bw2 - 2, y + 4 + dy, { theme: th, size: 10, align: 'right', color: th.muted }); });
      for (let i = 0; i < n; i++) { const hh = clamp(sol.g.D[i], 0, 1.05) * dh; ctx.fillStyle = FC(th, i); ctx.globalAlpha = 0.85; ctx.fillRect(bx + i * gw + gw * 0.2, dy0 + dh - hh, gw * 0.5, hh); ctx.globalAlpha = 1; }
      // kurva loss
      const a = { x0: 44, y0: Math.max(22 + hs, dy0 + dh) + 26, x1: w - 10, y1: h - 22 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      if (sol.curves && sol.curves.length && a.h > 30) {
        let mx = 0, mn = Infinity; sol.curves.forEach((cv) => cv.forEach(([, l]) => { if (l > mx) mx = l; if (l > 0 && l < mn) mn = l; }));
        const { sx, sy } = Plot.axes(ctx, a, { x: [0, sol.steps], y: [Math.max(1e-5, mn * 0.8), mx * 1.2], ylog: true, theme: th, xticks: 3, yticks: 2 });
        sol.curves.forEach((cv, k) => Plot.line(ctx, cv.map((q) => q[0]), cv.map((q) => q[1]), sx, sy, { color: k === sol.bestK ? th.accent : th.muted, width: k === sol.bestK ? 2 : 1, alpha: k === sol.bestK ? 1 : 0.5, clip: a }));
        Plot.text(ctx, 'loss latih per langkah (log; tebal = restart terbaik)', a.x0, a.y0 - 6, { theme: th, size: 11, color: th.ink2 });
      } else if (a.h > 20) Plot.text(ctx, sol.src === 'rekaman' ? Plot.fitText(ctx, ['run tersimpan: klik "Latih" untuk melihat kurva loss di browser', 'klik "Latih" untuk kurva loss'], a.w, { size: 11.5, theme: th }) : '', a.x0, a.y0 + 14, { theme: th, size: 11.5, color: th.muted });
    }, { height: 300 });
    pS = Plot.mount(r('sapu'), ({ ctx, w, theme: th }) => {
      if (!sweep) return;
      const cols = 3, pw = w / cols, R = Math.min(pw * 0.34, 60);
      sweep.forEach((s, i) => {
        const cx = (i % cols) * pw + pw / 2, cy = Math.floor(i / cols) * (2 * R + 58) + R + 26;
        if (s.sol) { drawArrows2D(ctx, th, s.sol.W, n, cx, cy, R, { size: 10 }); const g = s.sol.g; Plot.text(ctx, `p = ${fp(s.p)} · ${g.rep.length} fitur`, cx, cy + R + 24, { theme: th, size: 11.5, align: 'center', color: th.ink, weight: 650 }); Plot.text(ctx, Plot.fitText(ctx, [s.sol.lab.txt, s.sol.lab.key], pw - 8, { size: 10.5, theme: th }), cx, cy + R + 39, { theme: th, size: 10.5, align: 'center', color: th.muted }); }
        else Plot.text(ctx, s.running ? `p = ${fp(s.p)}: melatih…` : `p = ${fp(s.p)}`, cx, cy, { theme: th, size: 11.5, align: 'center', color: th.muted });
      });
    }, { height: 10 });
    const read = (extra) => {
      if (!sol) return; const g = sol.g;
      r('out').innerHTML = stat(`${g.rep.length} dari ${n}`, 'fitur terwakili (‖Wᵢ‖ > 0,5)', 'acc') + stat(fkecil(sol.L, 2), 'loss evaluasi (20.000 sampel, dievaluasi ulang di browser)') + stat(fx(g.sumD, 3), 'Σ Dᵢ (≈ m bila padat)', 'cyan') + stat(fx(g.pairs.length ? g.pairs[0] : 0, 2), 'kosinus terkecil antarfitur') + stat(fx(sol.b.reduce((a, v) => a + v, 0) / n, 2), 'rata-rata bias') + stat(sol.src === 'rekaman' ? 'run tersimpan (NumPy)' : `dilatih di browser · ${fint(sol.ms)} ms`, 'sumber') + (extra || '');
    };
    const pLabel = () => setOut(c('p'), fp(PV2[+c('p').value]));
    let paused = false;
    const CAP0 = 'Run tersimpan untuk p = 0,05 (code/toy_superposition.py): kelima fitur masuk sebagai pentagon. Arahkan kursor ke ujung panah.';
    const setBtns = () => { const busy = !!runner; c('run').textContent = busy ? (paused ? 'Lanjutkan' : 'Jeda') : 'Latih'; c('sweep').style.display = busy ? 'none' : ''; };
    const cancelRun = () => { if (runner) runner.cancel(); runner = null; paused = false; setBtns(); };
    const startTrain = () => {
      const o = opts(), K = +c('K').value, steps = +c('steps').value, t0 = performance.now(); paused = false;
      const me = (runner = runToy(o, K, steps, { paused: () => paused || !vis(), progress: (f) => { r('cap').textContent = `melatih ${K} restart × ${fint(steps)} langkah… ${Math.round(f * 100)}%${paused ? ' (dijeda)' : ''}`; } }));
      setBtns();
      me.promise.then((res) => {
        if (runner === me) { runner = null; paused = false; setBtns(); }
        if (!res) return;
        setSol(res.best.W, res.best.b, o, 'browser', { curves: res.results.map((q) => q.curve), bestK: res.results.indexOf(res.best), steps, ms: performance.now() - t0 });
        r('cap').textContent = `restart terbaik: #${sol.bestK + 1} dari ${K} (loss evaluasi ${res.results.map((q) => fkecil(q.L, 1)).join(' / ')}). Arahkan kursor ke ujung panah untuk angka.`;
        pB.redraw(); pP.redraw(); read();
      });
    };
    const train = () => { if (runner) { paused = !paused; setBtns(); if (paused) r('cap').textContent = 'dijeda: klik "Lanjutkan" untuk meneruskan, atau "Ulangi" untuk kembali ke awal.'; return; } startTrain(); };
    const doSweep = () => {
      if (runner) return;
      const ps = [1, 0.5, 0.3, 0.2, 0.1, 0.05], K = +c('K').value, steps = +c('steps').value, base = opts(); paused = false;
      sweep = ps.map((p) => ({ p })); r('sapu').style.display = ''; { const ww = r('sapu').getBoundingClientRect().width || 600; pS.setHeight(2 * (Math.min((ww / 3) * 0.34, 60) * 2 + 58) + 20); }
      let i = 0;
      const next = () => {
        if (i >= ps.length) { runner = null; paused = false; setBtns(); r('cap').textContent = 'sapuan selesai: tiap panel = restart terbaik untuk kepadatan itu (r dan model sama dengan kontrol).'; return; }
        const o = Object.assign({}, base, { p: ps[i] }); sweep[i].running = true; pS.redraw();
        const me = (runner = runToy(o, K, steps, { paused: () => paused || !vis(), progress: (f) => { r('cap').textContent = `sapuan: p = ${fp(ps[i])} (${i + 1}/6) ${Math.round(f * 100)}%${paused ? ' (dijeda)' : ''}`; } }));
        setBtns();
        me.promise.then((res) => { if (!res || runner !== me) { if (sweep && sweep[i]) sweep[i].running = false; pS.redraw(); return; } const g = toyGeom(res.best.W, n, m); sweep[i].sol = { W: res.best.W, b: res.best.b, g, lab: toyLabel(g, n, m) }; sweep[i].running = false; pS.redraw(); i++; next(); });
      };
      next();
    };
    const reset = () => {
      cancelRun(); sweep = null; r('sapu').style.display = 'none'; hover = -1;
      c('p').value = 9; c('r').value = 0.9; c('steps').value = 2000; c('K').value = 4; c('linear').checked = false; VAI.refreshControls(el); pLabel();
      const s0 = savedSol(5, 2, 0.05); setSol(s0.W, s0.b, Object.assign(opts(), { p: 0.05 }), 'rekaman'); r('cap').textContent = CAP0; pB.redraw(); pP.redraw(); read();
    };
    c('run').addEventListener('click', train);
    c('sweep').addEventListener('click', doSweep);
    c('reset').addEventListener('click', reset);
    el.addEventListener('input', (e) => { if (e.target === c('p')) pLabel(); });
    el.addEventListener('change', (e) => { if (e.target === c('linear') || e.target === c('r') || e.target === c('p')) r('cap').textContent = 'Kontrol berubah: klik "Latih" untuk melatih ulang dengan setelan ini.'; });
    // awal: run tersimpan p = 0,05, r = 0,9 (bermakna tanpa klik)
    const s0 = savedSol(5, 2, 0.05); setSol(s0.W, s0.b, Object.assign(opts(), { p: 0.05 }), 'rekaman');
    pLabel(); r('cap').textContent = CAP0;
    pB.redraw(); pP.redraw(); read();
  });

  /* ============================================================== LAB 2 — fitur sebagai arah di 3D */
  const PV3 = [1, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.03];
  function rotRandom(R) { // rotasi acak seragam dari kuaternion (Shoemake)
    const u1 = R.uniform(), u2 = R.uniform(), u3 = R.uniform(), a = sqrt(1 - u1), b = sqrt(u1);
    const x = a * Math.sin(2 * Math.PI * u2), y = a * Math.cos(2 * Math.PI * u2), z = b * Math.sin(2 * Math.PI * u3), w = b * Math.cos(2 * Math.PI * u3);
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
  }
  const rotW = (Rm, W, n) => { const out = new Float64Array(3 * n); for (let k = 0; k < 3; k++) for (let j = 0; j < n; j++) out[k * n + j] = Rm[k][0] * W[j] + Rm[k][1] * W[n + j] + Rm[k][2] * W[2 * n + j]; return out; };
  M.rotRandom = rotRandom; M.rotW = rotW;
  VAI.lab('lab-fitur-3d', (el) => {
    const { c, r } = kit(el); let sol = null, runner = null, rotN = 0, lastDL = null;
    const vis = onVisible(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: 420, grid: false, camera: [2.1, 1.5, 2.5], help: 'Seret: putar · Scroll: zoom · Arahkan ke ujung panah: norma, D, bias' });
    const opts = () => { const n = +c('n').value; return { n, m: 3, p: PV3[+c('p').value], imp: new Array(n).fill(1), B: 256, lr: 0.003, wd: 0.01, relu: true }; };
    const setSol = (W, b, o, src, extra = {}) => { const g = toyGeom(W, o.n, 3); sol = Object.assign({ W, b, o, g, lab: toyLabel(g, o.n, 3), src, L: toyEval(W, b, o) }, extra); };
    const draw = () => {
      if (!v || !sol) return;
      v.clear();
      const n = sol.o.n, W = sol.W, g = sol.g, tip = (i) => [W[i], W[2 * n + i], W[n + i]]; // tampilkan sumbu z data sebagai "atas" (y three.js)
      const circ = (f) => { const pts = []; for (let q = 0; q <= 72; q++) { const t = (q / 72) * Math.PI * 2; pts.push(f(Math.cos(t), Math.sin(t))); } return pts; };
      v.line(circ((a, b) => [a, 0, b]), { color: '--line-2', opacity: 0.8 }); v.line(circ((a, b) => [a, b, 0]), { color: '--line-2', opacity: 0.5, dashed: true }); v.line(circ((a, b) => [0, a, b]), { color: '--line-2', opacity: 0.5, dashed: true });
      const items = [];
      for (let i = 0; i < n; i++) items.push({ v: tip(i), label: g.norms[i] > 0.3 ? 'f' + i : '', color: FV[i % 8], tip: `<b>f${i}</b><code>‖W‖ = ${fx(g.norms[i], 2)} · D = ${fx(g.D[i], 3)} · b = ${fx(sol.b[i], 2)}</code>` });
      v.arrows(items, { tipR: 0.045 });
      for (let a = 0; a < g.rep.length; a++) for (let b2 = a + 1; b2 < g.rep.length; b2++) { const i = g.rep[a], j = g.rep[b2], cs = g.cos[i][j]; if (cs > 0.15) v.line([tip(i), tip(j)], { color: '--muted', opacity: 0.55 }); else if (cs < -0.95) v.line([tip(i), tip(j)], { color: '--orange', dashed: true, opacity: 0.9 }); }
      const showAx = c('axes').checked; r('axrow').style.display = showAx ? '' : 'none';
      if (showAx) {
        v.axes(1.35, { labels: false }); const k = +c('ax').value, axv = (s) => (k === 0 ? [s, 0, 0] : k === 1 ? [0, 0, s] : [0, s, 0]);
        const sempit = el.clientWidth < 520; ['x', 'y', 'z'].forEach((nm, q) => v.label(sempit ? nm : 'neuron ' + nm, q === 0 ? [1.45, 0, 0] : q === 1 ? [0, 0, 1.45] : [0, 1.45, 0], { cls: 'plain small' }));
        const pts = []; for (let i = 0; i < n; i++) { const s = W[k * n + i]; if (Math.abs(s) > 0.02) { pts.push({ pos: axv(s), color: FV[i % 8], r: 0.045, tip: `bayangan f${i} pada neuron ${'xyz'[k]}: ${fx(s, 2)}` }); v.line([tip(i), axv(s)], { color: FV[i % 8], opacity: 0.35, dashed: true }); } }
        if (pts.length) v.spheres(pts);
        const ranked = Array.from({ length: n }, (_, i) => [i, W[k * n + i]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])), strong = ranked.filter((q) => Math.abs(q[1]) > 0.3).length;
        r('info').innerHTML = `<h4>Neuron ${'xyz'[k]} membaca ${strong} fitur dengan |bayangan| &gt; 0,3</h4><table>${ranked.map(([i, s]) => `<tr><td>f${i}</td><td><code>${fx(s, 2)}</code></td><td style="width:55%"><span style="display:inline-block;height:9px;border-radius:3px;background:var(${FV[i % 8]});width:${Math.round(Math.min(1, Math.abs(s) / 1.2) * 100)}%"></span></td></tr>`).join('')}</table><p class="small muted mb0">Bayangan = komponen W<sub>k,i</sub>: kontribusi fitur i ke neuron k. Lebih dari satu fitur besar = neuron polisemantik.</p>`;
      } else r('info').innerHTML = `<h4>${esc(sol.lab.txt)}</h4><p class="small mb0">Garis abu: tetangga dekat (cos &gt; 0,15). Garis jingga putus-putus: pasangan antipodal (cos &lt; −0,95) melewati titik asal. Lingkaran: bola satuan.</p>`;
      if (!draw.fitted) { v.fit(new v.THREE.Box3(new v.THREE.Vector3(-1.15, -1.15, -1.15), new v.THREE.Vector3(1.15, 1.15, 1.15)), 0.84); draw.fitted = true; }
    };
    const read = () => {
      if (!sol) return; const g = sol.g;
      r('out').innerHTML = stat(`${g.rep.length} dari ${sol.o.n}`, 'fitur terwakili', 'acc') + stat(g.anti, 'pasangan antipodal') + stat(esc(sol.lab.txt), 'geometri') + stat(fx(g.sumD, 3), 'Σ Dᵢ (m = 3)', 'cyan') + stat(fkecil(sol.L, 2), 'loss evaluasi') + stat(lastDL == null ? '–' : fkecil(lastDL, 1), '|ΔL| sesudah rotasi acak') + stat(sol.src === 'rekaman' ? 'run tersimpan (NumPy)' : sol.src === 'acak' ? 'acak, belum dilatih' : 'dilatih di browser', 'sumber');
    };
    const pLabel = () => setOut(c('p'), fp(PV3[+c('p').value]));
    const load = () => { const o = opts(), s = savedSol(o.n, 3, o.p); lastDL = null; rotN = 0; if (s) { setSol(s.W, s.b, o, 'rekaman'); r('cap').textContent = `Run tersimpan n = ${o.n}, p = ${fp(o.p)} (code/toy_superposition.py).`; } else { const R = mkRng(42 + o.n); const st = toyState(o.n, 3, R); setSol(st.W, st.b, o, 'acak'); r('cap').textContent = `Belum ada run tersimpan untuk n = ${o.n}, p = ${fp(o.p)}: yang tampil inisialisasi acak. Klik "Latih" (±1 detik).`; } draw(); read(); };
    let paused = false;
    const setBtns = () => { const busy = !!runner; c('run').textContent = busy ? (paused ? 'Lanjutkan' : 'Jeda') : 'Latih'; c('rot').style.display = busy ? 'none' : ''; };
    const cancelRun = () => { if (runner) runner.cancel(); runner = null; paused = false; setBtns(); };
    c('run').addEventListener('click', () => {
      if (runner) { paused = !paused; setBtns(); if (paused) r('cap').textContent = 'dijeda: klik "Lanjutkan" atau "Ulangi".'; return; }
      const o = opts(), t0 = performance.now(); paused = false;
      const me = (runner = runToy(o, 4, 2000, { paused: () => paused || !vis(), progress: (f) => { r('cap').textContent = `melatih 4 restart × 2.000 langkah… ${Math.round(f * 100)}%${paused ? ' (dijeda)' : ''}`; } }));
      setBtns();
      me.promise.then((res) => { if (runner === me) { runner = null; paused = false; setBtns(); } if (!res) return; lastDL = null; setSol(res.best.W, res.best.b, o, 'browser'); r('cap').textContent = `Dilatih di browser dalam ${fint(performance.now() - t0)} ms (restart terbaik dari 4). n = ${o.n}, p = ${fp(o.p)}.`; draw(); read(); });
    });
    c('reset').addEventListener('click', () => { cancelRun(); load(); });
    c('rot').addEventListener('click', () => { if (!sol) return; const Rm = rotRandom(mkRng(9000 + ++rotN)), W2 = rotW(Rm, sol.W, sol.o.n), L0 = sol.L; setSol(W2, sol.b, sol.o, sol.src); lastDL = Math.abs(sol.L - L0); r('cap').textContent = `Diputar acak (#${rotN}). Loss dihitung ulang pada set evaluasi yang sama: selisihnya ${fkecil(lastDL, 1)}. Bayangan pada sumbu berubah.`; draw(); read(); });
    el.addEventListener('input', (e) => { if (e.target === c('p')) pLabel(); });
    el.addEventListener('change', (e) => { if (e.target === c('n') || e.target === c('p')) { cancelRun(); load(); } else if (e.target === c('axes') || e.target === c('ax')) draw(); });
    pLabel(); load();
  });

  /* ============================================================== LAB 3 — penjelajah fitur SAE (aset) */
  VAI.lab('lab-penjelajah-fitur', (el) => {
    const { c, r } = kit(el), A = VAI.assets['sae-fitur-publik'];
    if (!A) { r('kartu').innerHTML = '<div class="info-panel">Aset sae-fitur-publik tidak termuat.</div>'; return; }
    const U = A.unit, key = (u) => (u.jenis === 'latent_sae' ? 'latent:' : 'neuron:') + u.id, guesses = {}, revealed = {};
    let idx = 0;
    const list = () => { const g = c('grp').value; let L = U.filter((u) => g === 'semua' || u.kelompok === g); const s = c('sort').value; if (s === 'frek') L = L.slice().sort((a, b) => b.frek - a.frek); if (s === 'maks') L = L.slice().sort((a, b) => b.maks - a.maks); return L; };
    const tokTxt = (t) => { const s = String(t).replace(/\n/g, '⏎'); return s.trim() === '' && s.length ? s.replace(/ /g, '␣') : s; };
    const histSvg = (u) => { const H = u.hist || [], mx = Math.max(1, ...H), w = 168, h = 44, bw = w / Math.max(1, H.length); return `<svg viewBox="0 0 ${w} ${h + 14}" width="${w}" height="${h + 14}" role="img" aria-label="Histogram aktivasi bukan nol, ${H.length} bin dari 0 sampai ${fx(u.maks, 1)}">${H.map((v, i) => `<rect x="${(i * bw + 1).toFixed(1)}" y="${(h - (v / mx) * h).toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${((v / mx) * h).toFixed(1)}" rx="1.5" style="fill:var(--orange);fill-opacity:.8"><title>${v} aktivasi</title></rect>`).join('')}<text x="0" y="${h + 12}" style="font:500 10px var(--font-mono);fill:var(--muted)">0</text><text x="${w}" y="${h + 12}" text-anchor="end" style="font:500 10px var(--font-mono);fill:var(--muted)">${fx(u.maks, 1)}</text></svg>`; };
    const card = (u) => {
      const k = key(u), thr = +c('thr').value, isL = u.jenis === 'latent_sae';
      const ex = u.contoh.slice(0, 6).map((e) => `<div class="m42-ex"><span class="act">${fx(e.act, 1)}</span><span class="m42-toks">${e.tokens.map((t, j) => { const a = clamp((e.acts[j] || 0) / (u.maks || 1), 0, 1), on = a >= thr && (e.acts[j] || 0) > 0; return `<span class="${j === e.pos ? 'pk' : ''}" style="${on ? `background:color-mix(in srgb, var(--orange) ${Math.round(18 + 70 * a)}%, transparent)` : ''}" title="aktivasi ${fx(e.acts[j] || 0, 2)}">${esc(tokTxt(t))}</span>`; }).join('')}</span></div>`).join('');
      const lg = (arr, cls) => arr.map(([t, val]) => `<span class="${cls}">${esc(JSON.stringify(t).slice(1, -1)) || '∅'} <small>${fx(val, 2)}</small></span>`).join('');
      const rv = revealed[k], g = guesses[k] || '';
      return `<div class="m42-card"><h4>${isL ? 'Latent' : 'Neuron'} ${u.id}${isL ? '' : ' <small class="muted">(MLP lapis 7)</small>'} <span class="m42-badge ${u.kelompok}">${u.kelompok}</span>${u.n_aktif <= 5 ? ' <span class="m42-badge tipis">bukti tipis</span>' : ''}</h4>
        <div class="meta">aktif pada ${fx(u.frek * 100, 2)}% token · ${fint(u.n_aktif)} aktivasi · maks ${fx(u.maks, 1)}</div>
        <div>${ex || '<p class="muted small">tidak ada contoh</p>'}</div>
        <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end;margin-top:6px"><div>${histSvg(u)}<div class="small muted">histogram aktivasi &gt; 0</div></div>
        <div class="m42-logit" style="flex:1 1 220px"><div><b class="up">${isL ? 'mendorong logit' : 'arah tulis → logit naik'}</b>${lg(u.logit_naik.slice(0, 6), 'up')}</div><div><b class="dn">menekan logit</b>${lg(u.logit_turun.slice(0, 6), 'dn')}</div></div></div>
        <div class="m42-guess"><input type="text" data-k="${esc(k)}" placeholder="tebakan label…" value="${esc(g)}" aria-label="Tebakan label untuk ${isL ? 'latent' : 'neuron'} ${u.id}" maxlength="80"><button class="btn sm" type="button" data-cmp="${esc(k)}">Bandingkan</button><button class="btn sm ghost" type="button" data-na="${esc(k)}">Tidak bisa ditafsirkan</button></div>
        ${rv ? `<div class="m42-reveal"><b>Tafsiran builder:</b> ${esc(u.label || '–')} <span class="m42-badge">${esc(u.tafsir || '?')}</span><br><b>Tebakanmu:</b> ${esc(g || '(kosong)')}<br>${isL ? `<a href="${esc(u.neuronpedia)}" target="_blank" rel="noopener">Dasbor Neuronpedia untuk latent ${u.id}</a> <span class="small muted">(butuh internet; label otomatis di sana juga tafsiran)</span>` : '<span class="small muted">Neuron MLP tidak punya tautan Neuronpedia di aset ini.</span>'}</div>` : ''}
      </div>`;
    };
    const render = () => {
      const L = list(); idx = ((idx % L.length) + L.length) % L.length; const u = L[idx], dual = c('dual').checked;
      const box = r('kartu'); box.className = 'm42-cards' + (dual ? ' two' : '');
      if (dual) { const neu = U.filter((q) => q.kelompok === 'neuron'), lat = u.jenis === 'latent_sae' ? u : U.filter((q) => q.kelompok === 'acak')[idx % 45]; box.innerHTML = card(neu[idx % neu.length]) + card(lat); }
      else box.innerHTML = card(u);
      const nRev = Object.keys(revealed).length;
      r('out').innerHTML = stat(`${idx + 1} / ${L.length}`, 'kartu dalam kelompok', 'acc') + stat(fx(u.frek * 100, 2) + '%', 'frekuensi aktif') + stat(fx(A.L0_rata2, 1), 'L0 rata-rata SAE (korpus kursus)') + stat(fx(A.FVU, 3), 'FVU SAE') + stat(fint(A.korpus_token), 'token korpus') + stat(nRev, 'kartu yang sudah dibandingkan', 'cyan');
    };
    let pR = null;
    pR = Plot.mount(r('ringkas'), ({ ctx, w, theme: th }) => {
      const G = [['acak', 'latent acak (45)'], ['bersih', 'latent "bersih" (15)*'], ['padat', 'latent padat (5)'], ['neuron', 'neuron MLP (10)']], K = ['jelas', 'sebagian', 'tidak'], col = [th.green, th.yellow, th.red];
      Plot.text(ctx, Plot.fitText(ctx, ['Tafsiran builder per kelompok: jelas · sebagian · tidak bisa ditafsirkan', 'Tafsiran builder: jelas · sebagian · tidak', 'Tafsiran builder per kelompok'], w - 12, { size: 12, weight: 650, theme: th }), 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const lw = Math.min(150, w * 0.38), x0 = lw + 8, bw = w - x0 - 10;
      G.forEach(([g, lab], i) => { const us = U.filter((u) => u.kelompok === g), y = 26 + i * 24; let x = x0; Plot.text(ctx, Plot.fitText(ctx, [lab, g], lw - 4, { size: 11.5, theme: th }), lw, y + 13, { theme: th, size: 11.5, align: 'right', color: th.ink2 }); K.forEach((kk, j) => { const nK = us.filter((u) => u.tafsir === kk).length, ww = (nK / us.length) * bw; if (nK) { ctx.fillStyle = col[j]; ctx.globalAlpha = 0.8; ctx.fillRect(x, y + 2, ww - 1, 16); ctx.globalAlpha = 1; if (ww > 18) Plot.text(ctx, String(nK), x + ww / 2, y + 14, { theme: th, size: 10.5, align: 'center', color: '#111', weight: 700 }); } x += ww; }); });
      Plot.text(ctx, Plot.fitText(ctx, ['* dipilih karena konsentrasi tokennya tinggi; bukan perkiraan mutu SAE.', '* dipilih karena bersih; bukan perkiraan mutu SAE.'], w - 12, { size: 10.5, theme: th }), 8, 26 + 4 * 24 + 12, { theme: th, size: 10.5, color: th.muted });
    }, { height: 26 + 4 * 24 + 22 });
    el.addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.cmp || b.dataset.na) { const k = b.dataset.cmp || b.dataset.na, inp = el.querySelector(`input[data-k="${CSS.escape(k)}"]`); guesses[k] = b.dataset.na ? 'tidak bisa ditafsirkan' : (inp ? inp.value.trim() : ''); revealed[k] = true; render(); return; }
      if (b === c('next')) { idx++; render(); } else if (b === c('prev')) { idx--; render(); } else if (b === c('rand')) { const L = list(); idx = Math.floor(Math.random() * L.length); render(); }
    });
    el.addEventListener('input', (e) => { if (e.target.dataset && e.target.dataset.k) guesses[e.target.dataset.k] = e.target.value; else if (e.target === c('thr')) render(); });
    el.addEventListener('change', (e) => { if (e.target === c('grp') || e.target === c('sort')) { idx = 0; render(); } else if (e.target === c('dual')) render(); });
    render(); pR.redraw();
  });

  /* ============================================================== SAE inti (gradien manual, R42 §2.3) */
  /** buat SAE: kolom W_d (disimpan berurutan per latent) = normal() urutan i (d) lalu j (k), dinormalkan; W_e = W_dᵀ; b_e = 0; b_d = bdInit */
  function saeCreate(d, K, R, bdInit) {
    const Wd = new Float64Array(K * d);
    for (let i = 0; i < d; i++) for (let j = 0; j < K; j++) Wd[j * d + i] = R.normal();
    for (let j = 0; j < K; j++) { let s = 0; for (let i = 0; i < d; i++) s += Wd[j * d + i] ** 2; s = sqrt(s); for (let i = 0; i < d; i++) Wd[j * d + i] /= s; }
    const z = () => ({ We: new Float64Array(K * d), be: new Float64Array(K), Wd: new Float64Array(K * d), bd: new Float64Array(d) });
    return { d, K, We: Float64Array.from(Wd), be: new Float64Array(K), Wd, bd: Float64Array.from(bdInit), g: z(), m: z(), v: z(), t: 0 };
  }
  const saeBuf = (K, d) => ({ pre4: new Float64Array(4 * K), act: new Int32Array(K), xc4: new Float64Array(4 * d), xh: new Float64Array(d), gx: new Float64Array(d) });
  /** pra-aktivasi untuk q ≤ 4 sampel sekaligus (blok 4: tiap baris W_e dimuat sekali). xc4 berisi x − b_d. */
  function saePre4(P, xc4, q, pre4) {
    const { d, K, We, be } = P;
    for (let j = 0; j < K; j++) {
      const o = j * d; let a0 = 0, a1 = 0, b0 = 0, b1 = 0, c0 = 0, c1 = 0, e0 = 0, e1 = 0;
      if (q === 4) { for (let i = 0; i < d; i += 2) { const w0 = We[o + i], w1 = We[o + i + 1]; a0 += w0 * xc4[i]; a1 += w1 * xc4[i + 1]; b0 += w0 * xc4[d + i]; b1 += w1 * xc4[d + i + 1]; c0 += w0 * xc4[2 * d + i]; c1 += w1 * xc4[2 * d + i + 1]; e0 += w0 * xc4[3 * d + i]; e1 += w1 * xc4[3 * d + i + 1]; } pre4[j] = a0 + a1 + be[j]; pre4[K + j] = b0 + b1 + be[j]; pre4[2 * K + j] = c0 + c1 + be[j]; pre4[3 * K + j] = e0 + e1 + be[j]; }
      else for (let s = 0; s < q; s++) { let a = 0; for (let i = 0; i < d; i++) a += We[o + i] * xc4[s * d + i]; pre4[s * K + j] = a + be[j]; }
    }
  }
  /** pilih latent aktif dari pra-aktivasi (offset off): TopK (k terbesar lalu > 0) atau ReLU (> 0). Kembalikan jumlah aktif. */
  function saeSelect(pre, off, K, mode, k, act) {
    let n = 0;
    if (mode === 'topk') {
      for (let j = 0; j < K; j++) { const v = pre[off + j]; if (n < k) { let p = n++; while (p > 0 && pre[off + act[p - 1]] < v) { act[p] = act[p - 1]; p--; } act[p] = j; } else if (v > pre[off + act[k - 1]]) { let p = k - 1; while (p > 0 && pre[off + act[p - 1]] < v) { act[p] = act[p - 1]; p--; } act[p] = j; } }
      let m2 = 0; for (let q = 0; q < n; q++) if (pre[off + act[q]] > 0) act[m2++] = act[q]; return m2;
    }
    for (let j = 0; j < K; j++) if (pre[off + j] > 0) act[n++] = j;
    return n;
  }
  /** gradien satu batch (idx: indeks baris X). loss = mean_b ‖x − x̂‖² + λ·mean_b Σf (L1). Kembalikan {rec, l1, l0}. */
  function saeGrad(P, X, idx, mode, k, lam, buf) {
    const { d, K, We, Wd, bd, g } = P, B = idx.length; g.We.fill(0); g.be.fill(0); g.Wd.fill(0); g.bd.fill(0);
    const { pre4, act, xc4, xh, gx } = buf; let rec = 0, l1 = 0, l0 = 0;
    for (let b0 = 0; b0 < B; b0 += 4) {
      const q = Math.min(4, B - b0);
      for (let s = 0; s < q; s++) { const xo = idx[b0 + s] * d; for (let i = 0; i < d; i++) xc4[s * d + i] = X[xo + i] - bd[i]; }
      saePre4(P, xc4, q, pre4);
      for (let s = 0; s < q; s++) {
        const xo = idx[b0 + s] * d, off = s * K, n = saeSelect(pre4, off, K, mode, k, act); l0 += n;
        for (let i = 0; i < d; i++) xh[i] = bd[i];
        for (let a = 0; a < n; a++) { const j = act[a], f = pre4[off + j], o = j * d; l1 += f; for (let i = 0; i < d; i++) xh[i] += f * Wd[o + i]; }
        for (let i = 0; i < d; i++) { const e = xh[i] - X[xo + i]; rec += e * e; gx[i] = (2 * e) / B; g.bd[i] += gx[i]; }
        for (let a = 0; a < n; a++) {
          const j = act[a], f = pre4[off + j], o = j * d; let gf = mode === 'l1' ? lam / B : 0;
          for (let i = 0; i < d; i++) { g.Wd[o + i] += gx[i] * f; gf += gx[i] * Wd[o + i]; }
          g.be[j] += gf;
          for (let i = 0; i < d; i++) { g.We[o + i] += gf * xc4[s * d + i]; g.bd[i] -= gf * We[o + i]; }
        }
      }
    }
    return { rec: rec / B, l1: mode === 'l1' ? (lam * l1) / B : 0, l0: l0 / B };
  }
  /** Adam (β 0,9/0,999, ε 1e-8, semantik torch) lalu normalisasi kolom W_d */
  function saeAdam(P, lr) {
    P.t++; const t = P.t, b1c = 1 - 0.9 ** t, b2c = sqrt(1 - 0.999 ** t), a1 = lr / b1c;
    for (const key of ['We', 'be', 'Wd', 'bd']) { const p = P[key], gr = P.g[key], m = P.m[key], v = P.v[key]; for (let i = 0; i < p.length; i++) { const gi = gr[i]; m[i] = 0.9 * m[i] + 0.1 * gi; v[i] = 0.999 * v[i] + 0.001 * gi * gi; p[i] -= (a1 * m[i]) / (sqrt(v[i]) / b2c + 1e-8); } }
    const { d, K, Wd } = P; for (let j = 0; j < K; j++) { const o = j * d; let s = 0; for (let i = 0; i < d; i++) s += Wd[o + i] * Wd[o + i]; s = sqrt(s); if (s > 1e-12) for (let i = 0; i < d; i++) Wd[o + i] /= s; }
  }
  /** encode + decode satu vektor x (Float64Array d) → x̂ (Float64Array d) */
  function saeRecon(P, x, mode, k, buf) {
    const { d, K, Wd, bd } = P; for (let i = 0; i < d; i++) buf.xc4[i] = x[i] - bd[i];
    saePre4(P, buf.xc4, 1, buf.pre4); const n = saeSelect(buf.pre4, 0, K, mode, k, buf.act), out = Float64Array.from(bd);
    for (let a = 0; a < n; a++) { const j = buf.act[a], f = buf.pre4[j], o = j * d; for (let i = 0; i < d; i++) out[i] += f * Wd[o + i]; }
    return out;
  }
  M.sae = { saeCreate, saeBuf, saePre4, saeSelect, saeGrad, saeAdam, saeRecon };

  /* ---------------------------------------------- model 260K bersama + aktivasi resid_pre[3] (sekali per halaman) */
  let MODEL = null, HEAD = null, TAIL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  /** model berisi lapis l0…l1−1 dari stories260K (LM.build dengan subarray bobot): forward identik dengan model penuh */
  function subModel(l0, l1) {
    const m = model(), cfg = m.cfg, W = m.W, d = cfg.dim, hid = cfg.hidden, kv = cfg.kvDim, s = (a, per) => a.subarray(l0 * per, l1 * per);
    const sm = LM.build({ arch: 'llama', dim: d, hidden: hid, L: l1 - l0, H: cfg.H, KV: cfg.KV, V: cfg.V, T: cfg.T, hs: cfg.hs, kvDim: kv, shared: true, eps: cfg.eps, theta: cfg.theta }, { tok: W.tok, rmsAtt: s(W.rmsAtt, d), wq: s(W.wq, d * d), wk: s(W.wk, kv * d), wv: s(W.wv, kv * d), wo: s(W.wo, d * d), rmsFfn: s(W.rmsFfn, d), w1: s(W.w1, hid * d), w2: s(W.w2, d * hid), w3: s(W.w3, hid * d), rmsFinal: W.rmsFinal, cls: W.cls });
    sm.tok = m.tok; return sm;
  }
  const head = () => (HEAD = HEAD || subModel(0, 3)), tail = () => (TAIL = TAIL || subModel(3, 5));
  M.subModel = subModel;
  const ACT = { state: 'idle', done: 0, total: 240, waiters: [] };
  /** kumpulkan resid_pre[3] cerita 0–199 (latih) dan 200–239 (evaluasi), satu cerita per frame */
  function collectActs(onProgress) {
    if (ACT.state === 'done') return Promise.resolve(ACT);
    const p = new Promise((res) => ACT.waiters.push(res));
    if (ACT.onProgress !== onProgress && onProgress) ACT.onProgress = onProgress;
    if (ACT.state === 'running') return p;
    ACT.state = 'running';
    const K = VAI.assets['korpus260k'].cerita, hm = head(), d = 64, tr = [], ev = [], evRaw = [], evIds = [], evTok = [];
    let i = 0;
    const tick = () => {
      const t0 = performance.now();
      while (i < 240 && performance.now() - t0 < 14) {
        const ids = hm.tok.encode(K[i]), R3 = hm.run(ids, { capture: ['resid_post'] }).acts.resid_post[2];
        if (i < 200) tr.push(R3.slice(d)); else { ev.push(R3.slice(d)); evRaw.push(R3); evIds.push(ids); for (let q = 1; q < ids.length; q++) evTok.push([i - 200, q]); }
        i++;
      }
      ACT.done = i; if (ACT.onProgress) ACT.onProgress(i / 240);
      if (i < 240) { raf(tick); return; }
      const cat = (arr) => { const N = arr.reduce((a, x) => a + x.length / d, 0), X = new Float32Array(N * d); let o = 0; for (const x of arr) { X.set(x, o); o += x.length; } return { X, N }; };
      const T = cat(tr), E = cat(ev); let nm = 0;
      for (let q = 0; q < T.N; q++) { let s = 0; for (let k = 0; k < d; k++) s += T.X[q * d + k] ** 2; nm += sqrt(s); }
      nm /= T.N; const scale = 8 / nm, Xtr = Float64Array.from(T.X, (v) => v * scale), Xev = Float64Array.from(E.X, (v) => v * scale);
      const mean = new Float64Array(d); for (let q = 0; q < T.N; q++) for (let k = 0; k < d; k++) mean[k] += Xtr[q * d + k] / T.N;
      const mev = new Float64Array(d); for (let q = 0; q < E.N; q++) for (let k = 0; k < d; k++) mev[k] += Xev[q * d + k] / E.N;
      let varEv = 0; for (let q = 0; q < E.N; q++) for (let k = 0; k < d; k++) varEv += (Xev[q * d + k] - mev[k]) ** 2; varEv /= E.N;
      Object.assign(ACT, { state: 'done', Xtr, Ntr: T.N, Xev, Nev: E.N, scale, rawNorm: nm, mean, meanRaw: Float32Array.from(mean, (v) => v / scale), varEv, evRaw, evIds, evTok });
      ACT.waiters.splice(0).forEach((f) => f(ACT));
    };
    raf(tick);
    return p;
  }
  M.collectActs = collectActs; M.ACT = ACT;

  /* ============================================================== LAB 4 — SAE mini */
  const LAMV = [0.1, 0.2, 0.3, 0.5, 1, 1.5, 2, 3, 5, 6, 10];
  /* rekaman riset R42 (sae_ref.py, NumPy): [langkah, FVU, L0, frac mati] */
  const SAE_REC = { 'TopK-8': [[1, 0.7145, 8, 0], [250, 0.2664, 8, 0], [500, 0.2011, 8, 0], [750, 0.1731, 8, 0], [1000, 0.157, 8, 0], [1250, 0.1466, 8, 0], [1500, 0.1401, 8, 0]], 'L1 λ=1': [[1, 2.8231, 127.84, 0], [250, 0.2273, 63.35, 0], [500, 0.1947, 50.21, 0], [750, 0.1761, 43.17, 0], [1000, 0.1637, 37.98, 0], [1250, 0.1568, 33.95, 0], [1500, 0.1514, 30.97, 0]], 'L1 λ=3': [[1, 2.8249, 127.83, 0], [250, 0.6742, 25.09, 0], [500, 0.5667, 15.28, 0], [750, 0.4921, 11.85, 0], [1000, 0.443, 10.4, 0], [1250, 0.4139, 9.5, 0], [1500, 0.3908, 8.78, 0]] };
  const SAE_REC_LAT = [[43, 0.111, "' a' / 'A'"], [228, 0.1036, "'my' (Amy)"], [232, 0.0785, "' p'"], [19, 0.0571, "'ce'/'or' (dance)"], [223, 0.0457, "'n' (an)"], [38, 0.039, "' the'"], [144, 0.0315, "'j'"], [49, 0.0241, "'i'"], [77, 0.0199, "'t'"], [190, 0.0108, "' k'"]];
  VAI.lab('lab-sae-mini', (el) => {
    const { c, r } = kit(el), vis = onVisible(el); let run = null, live = null, cancelled = false, ceBusy = false, paused = false, gen = 0;
    const runs = [];
    const prog = (f) => { r('prog').firstElementChild.style.width = Math.round(f * 100) + '%'; };
    const cfg = () => ({ mode: c('mode').dataset.value || 'topk', K: +c('dict').value, k: +c('k').value, lam: LAMV[+c('lam').value], steps: +c('steps').value });
    const showRows = () => { const md = c('mode').dataset.value || 'topk'; r('krow').style.display = md === 'topk' ? '' : 'none'; r('lrow').style.display = md === 'l1' ? '' : 'none'; setOut(c('lam'), fp(LAMV[+c('lam').value])); };
    let pK = null, pP = null;
    pK = Plot.mount(r('kurva'), ({ ctx, w, h, theme: th }) => {
      const panels = [['FVU', 1, (q) => q[1]], ['L0', null, (q) => q[2]], ['% latent mati', null, (q) => q[3] * 100]], legItems = Object.keys(SAE_REC).map((k) => ({ label: 'rekaman ' + k })).concat(live ? [{ label: 'run browser' }] : []), legRows = Plot.legendRows(ctx, legItems, w - 50, th).length, ph = (h - 30 - 16 * legRows) / 3;
      const recKeys = Object.keys(SAE_REC), recCol = [th.muted, th.cyan, th.yellow];
      panels.forEach(([nm, fixed, get], pi) => {
        const a = { x0: 46, y0: 10 + pi * ph + 14, x1: w - 24, y1: 10 + (pi + 1) * ph - 8 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
        let ymax = fixed || 1; if (!fixed) { const vals = []; recKeys.forEach((k) => SAE_REC[k].forEach((q) => { if (q[0] >= 250) vals.push(get(q)); })); if (live) live.curve.forEach((q) => vals.push(get(q))); ymax = Math.max(pi === 2 ? 2 : 10, ...vals) * 1.1; }
        const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1500], y: [0, ymax], theme: th, xticks: pi === 2 ? [0, 500, 1000, 1500] : [], yticks: 2, xfmt: (v) => fint(v) });
        Plot.text(ctx, nm, a.x0 + 4, a.y0 - 3, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
        recKeys.forEach((k, ki) => { const pts = SAE_REC[k]; Plot.line(ctx, pts.map((q) => q[0]), pts.map((q) => Math.min(get(q), ymax * 1.02)), sx, sy, { color: recCol[ki], width: 1.4, dash: [4, 3], clip: a }); });
        if (live && live.curve.length) Plot.line(ctx, live.curve.map((q) => q[0]), live.curve.map((q) => Math.min(get(q), ymax * 1.02)), sx, sy, { color: th.accent, width: 2.4, clip: a });
      });
      const items = recKeys.map((k, i) => ({ label: 'rekaman ' + k, color: recCol[i], dash: [4, 3] })).concat(live ? [{ label: 'run browser', color: th.accent }] : []);
      const rows = Plot.legendRows(ctx, items, w - 50, th); rows.forEach((row, i) => Plot.legend(ctx, row, 46, h - 8 - (rows.length - 1 - i) * 16, th));
    }, { height: 360 });
    pP = Plot.mount(r('pareto'), ({ ctx, w, h, theme: th }) => {
      const a = Plot.area(w, h, { l: 50, r: 12, t: 30, b: 40 }), { sx, sy } = Plot.axes(ctx, a, { x: [1, 200], y: [0, 1], xlog: true, xlabel: 'L0 (latent aktif per token, log)', ylabel: 'FVU', theme: th });
      Plot.text(ctx, 'Pareto: rekonstruksi vs kejarangan', 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const rec = [['rekaman TopK-8', 8, 0.1401], ['rekaman L1 λ=1', 30.97, 0.1514], ['rekaman L1 λ=3', 8.78, 0.3908]];
      rec.forEach(([nm, l0, f]) => { Plot.dot(ctx, sx(l0), sy(f), 5, 'transparent', th.muted); Plot.text(ctx, nm.replace('rekaman ', ''), sx(l0) + 7, sy(f) + (nm.includes('TopK') ? 12 : -5), { theme: th, size: 10.5, color: th.muted }); });
      runs.forEach((q, i) => { Plot.dot(ctx, sx(clamp(q.l0, 1, 200)), sy(clamp(q.fvu, 0, 1)), 5.5, i === runs.length - 1 ? th.accent : th.violet); });
      if (runs.length) { const q = runs[runs.length - 1]; Plot.text(ctx, Plot.fitText(ctx, [q.name, q.short], a.w - 10, { size: 11, theme: th }), a.x0 + 6, a.y0 + 12, { theme: th, size: 11, color: th.accent, weight: 650 }); }
    }, { height: 360 });
    const read = (st) => {
      const q = st ? st.cfg : cfg(), P = 2 * 64 * q.K + 64 + q.K, last = st && st.curve.length ? st.curve[st.curve.length - 1] : null;
      r('out').innerHTML = stat(st ? `${fint(st.t)} / ${fint(st.steps)}` : '–', 'langkah', 'acc') + stat(last ? fx(last[1], 3) : '–', 'FVU evaluasi') + stat(last ? fx(last[2], 1) : '–', 'L0 evaluasi', 'cyan') + stat(last ? fx(last[3] * 100, 1) + '%' : '–', 'latent mati (7.855 token)') + stat(fint(P), 'parameter SAE (2dk + d + k)') + stat(st && st.ms ? fx(st.ms / 1000, 1) + ' dtk' : '–', 'waktu latih (satu mesin)');
    };
    const showLatents = (st) => {
      if (!st || !st.top) { r('fitur').innerHTML = `<h4>Fitur dari rekaman riset (TopK-8, 256 latent)</h4><p class="small">${SAE_REC_LAT.map(([j, f, t]) => `latent ${j} (${fx(f * 100, 1)}%): <code>${esc(t)}</code>`).join(' · ')}</p><p class="small muted mb0">Latih SAE di atas untuk melihat fitur hasil run-mu sendiri, dihitung dari 7.855 token evaluasi.</p>`; return; }
      const m = model(), ACTd = ACT, order = Array.from({ length: st.K }, (_, j) => j).filter((j) => st.cnt[j] > 0).sort((a, b) => st.cnt[b] - st.cnt[a]);
      const pick = [0, 1, 5, 20, 40, 60, 100, 150, 200, 250].map((q) => order[Math.min(order.length - 1, Math.round((q * (order.length - 1)) / 255))]).filter((j, i, arr) => j != null && arr.indexOf(j) === i);
      const ctxTok = (e) => { const [s, pos] = ACTd.evTok[e], ids = ACTd.evIds[s], lo = Math.max(1, pos - 4); let out = ''; for (let q = lo; q <= Math.min(ids.length - 1, pos + 1); q++) { const tx = m.tok.piece(ids[q - 1], ids[q]).replace(/\n/g, '⏎'); out += q === pos ? `<b style="color:var(--orange)">${esc(tx)}</b>` : esc(tx); } return out; };
      r('fitur').innerHTML = `<h4>10 latent hasil run ini (dari terbanyak sampai jarang aktif)</h4><table>${pick.map((j) => { const tops = st.top[j].filter((q) => q[1] >= 0), toks = tops.map((q) => { const [s, pos] = ACTd.evTok[q[1]]; return m.tok.piece(ACTd.evIds[s][pos - 1], ACTd.evIds[s][pos]); }), freq = {}; toks.forEach((t) => (freq[t] = (freq[t] || 0) + 1)); const dom = Object.entries(freq).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([t, nn]) => `<code>${esc(JSON.stringify(t))}</code>×${nn}`).join(' '); return `<tr><td>latent ${j}</td><td>${fx((st.cnt[j] / ACTd.Nev) * 100, 1)}%</td><td>${dom}</td><td class="small">${tops.slice(0, 2).map((q) => '…' + ctxTok(q[1])).join(' · ')}</td></tr>`; }).join('')}</table><p class="small muted mb0">Kolom ketiga: token di posisi aktivasi tertinggi (dari ${st.top[0].length} teratas). Pada model 260K, kebanyakan latent = satu token atau subkata. Ini hasil yang jujur, bukan bug.</p>`;
    };
    const finishRun = (st) => {
      M.saeLast = { cfg: st.cfg, curve: st.curve.map((q) => q.slice()), ms: st.ms }; // dibaca QA
      const last = st.curve[st.curve.length - 1], q = st.cfg, name = `${q.mode === 'topk' ? 'TopK-' + q.k : 'L1 λ=' + fp(q.lam)} · kamus ${fint(q.K)} · ${fint(q.steps)} langkah`;
      runs.push({ name, short: q.mode === 'topk' ? 'TopK-' + q.k : 'L1 λ=' + fp(q.lam), l0: last[2], fvu: last[1], dead: last[3] });
      r('cap').textContent = `Selesai: ${name}. FVU ${fx(last[1], 3)}, L0 ${fx(last[2], 1)}, latent mati ${fx(last[3] * 100, 1)}%.` + (q.mode === 'l1' && q.lam >= 6 ? ' Peringatan: λ sebesar ini membuat L0 runtuh dan FVU bisa > 1 (lebih buruk dari menebak rata-rata).' : '');
      pK.redraw(); pP.redraw(); read(st); showLatents(st);
    };
    const train = async (overrides) => {
      if (run) { paused = !paused; setBtns(); return; }
      const q = Object.assign(cfg(), overrides || {}), myGen = ++gen; cancelled = false; paused = false; run = true; setBtns();
      if (ACT.state !== 'done') { r('cap').textContent = 'Menunggu aktivasi model 260K selesai diambil…'; await collectActs((f) => { prog(f); r('cap').textContent = `mengambil aktivasi resid_pre[3]: ${Math.round(f * 240)}/240 cerita`; }); }
      const D = ACT, R = mkRng(7 + q.K + q.k), P = saeCreate(64, q.K, R, D.mean), buf = saeBuf(q.K, 64), idx = new Int32Array(128), t0 = performance.now();
      const st = { cfg: q, K: q.K, steps: q.steps, t: 0, curve: [], P };
      live = st; let phase = 'train', ev = { pos: 0, se: 0, l0: 0, fired: new Uint8Array(q.K), cnt: null, top: null };
      const finalEval = () => st.t >= q.steps;
      const evalChunk = (budget) => {
        const t1 = performance.now(), d = 64, K = q.K, X = D.Xev, pre = buf.pre4, act = buf.act, xc = buf.xc4;
        if (finalEval() && !ev.cnt) { ev.cnt = new Int32Array(K); ev.top = Array.from({ length: K }, () => [[-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]]); }
        while (ev.pos < D.Nev && performance.now() - t1 < budget) {
          const qn = Math.min(4, D.Nev - ev.pos);
          for (let s = 0; s < qn; s++) { const xo = (ev.pos + s) * d; for (let i = 0; i < d; i++) xc[s * d + i] = X[xo + i] - P.bd[i]; }
          saePre4(P, xc, qn, pre);
          for (let s = 0; s < qn; s++) {
            const off = s * K, n = saeSelect(pre, off, K, q.mode, q.k, act), xo = (ev.pos + s) * d; ev.l0 += n;
            for (let i = 0; i < d; i++) buf.xh[i] = P.bd[i];
            for (let a = 0; a < n; a++) { const j = act[a], f = pre[off + j], o = j * d; ev.fired[j] = 1; for (let i = 0; i < d; i++) buf.xh[i] += f * P.Wd[o + i]; if (ev.cnt) { ev.cnt[j]++; const T = ev.top[j]; if (f > T[5][0]) { T[5] = [f, ev.pos + s]; T.sort((u, v) => v[0] - u[0]); } } }
            for (let i = 0; i < d; i++) { const e = buf.xh[i] - X[xo + i]; ev.se += e * e; }
          }
          ev.pos += qn;
        }
        if (ev.pos >= D.Nev) { let dead = 0; for (let j = 0; j < K; j++) if (!ev.fired[j]) dead++; st.curve.push([Math.max(1, st.t), ev.se / D.Nev / D.varEv, ev.l0 / D.Nev, dead / K]); if (ev.cnt) { st.cnt = ev.cnt; st.top = ev.top; } return true; }
        return false;
      };
      await new Promise((resolve) => {
        const tick = () => {
          if (cancelled || myGen !== gen) { resolve(); return; }
          if (!vis() || paused) { if (paused) r('cap').textContent = `dijeda pada langkah ${fint(st.t)}: klik "Lanjutkan" atau "Ulangi".`; setTimeout(() => raf(tick), 200); return; }
          const t1 = performance.now();
          while (performance.now() - t1 < 12) {
            if (phase === 'eval') { if (!evalChunk(12 - (performance.now() - t1))) break; if (finalEval()) { phase = 'done'; break; } phase = 'train'; ev = { pos: 0, se: 0, l0: 0, fired: new Uint8Array(q.K), cnt: null, top: null }; continue; }
            if (phase === 'train') {
              for (let b = 0; b < 128; b++) idx[b] = Math.floor(R.uniform() * D.Ntr);
              saeGrad(P, D.Xtr, idx, q.mode, q.k, q.lam, buf); saeAdam(P, 1e-3); st.t++;
              if ((st.t === 1 && q.K < 1024) || st.t % 250 === 0 || st.t >= q.steps) phase = 'eval'; // kamus besar: evaluasi tiap 250 langkah saja (hemat ±1 dtk)
            }
          }
          prog(st.t / q.steps); read(st); pK.redraw();
          r('cap').textContent = `melatih ${q.mode === 'topk' ? 'TopK-' + q.k : 'L1 λ=' + fp(q.lam)}, kamus ${fint(q.K)}: langkah ${fint(st.t)} / ${fint(q.steps)}${phase === 'eval' ? ' (evaluasi)' : ''}`;
          if (phase === 'done') { resolve(); return; }
          raf(tick);
        };
        raf(tick);
      });
      st.ms = performance.now() - t0;
      if (cancelled || myGen !== gen) return;
      run = null; paused = false; setBtns();
      finishRun(st);
    };
    const doCE = async () => {
      if (ceBusy) return;
      if (!live || !live.top || run) { r('info').innerHTML = '<p class="mb0">Latih SAE sampai selesai dulu, lalu klik "Sisipkan ke model".</p>'; return; }
      ceBusy = true; const st = live, D = ACT, q = st.cfg, tm = tail(), d = 64, buf = saeBuf(q.K, d), variants = ['bersih', 'sisip SAE', 'ablasi rata-rata', 'ablasi nol'], tot = variants.map(() => [0, 0]), zero = new Float32Array(d);
      r('info').innerHTML = '<p class="mb0">menghitung CE pada 20 cerita evaluasi…</p>';
      const jobs = []; for (let s = 0; s < 20; s++) for (let v = 0; v < 4; v++) jobs.push([s, v]);
      let ji = 0;
      await new Promise((resolve) => {
        const tick = () => {
          const t1 = performance.now();
          while (ji < jobs.length && performance.now() - t1 < 12) {
            const [s, v] = jobs[ji++], ids = D.evIds[s], raw = D.evRaw[s], n = ids.length, patch = [];
            for (let p = 0; p < n; p++) {
              const row = raw.subarray(p * d, (p + 1) * d); let val = row;
              if (p > 0 && v === 1) { const xn = Float64Array.from(row, (x) => x * D.scale), xh = saeRecon(st.P, xn, q.mode, q.k, buf); val = Float32Array.from(xh, (x) => x / D.scale); }
              else if (p > 0 && v === 2) val = D.meanRaw; else if (p > 0 && v === 3) val = zero;
              patch.push({ point: 'resid_pre', layer: 0, pos: p, value: val });
            }
            const res = tm.run(ids, { patch });
            for (let p = 0; p < n - 1; p++) { const lg = res.at(p); let mx = -Infinity; for (let i = 0; i < lg.length; i++) if (lg[i] > mx) mx = lg[i]; let z = 0; for (let i = 0; i < lg.length; i++) z += Math.exp(lg[i] - mx); tot[v][0] -= lg[ids[p + 1]] - mx - Math.log(z); }
            tot[v][1] += n - 1;
          }
          prog(ji / jobs.length);
          if (ji < jobs.length) { raf(tick); return; }
          resolve();
        };
        raf(tick);
      });
      const ce = tot.map(([a, b]) => a / b), pul = (ab) => (ce[ab] - ce[1]) / (ce[ab] - ce[0]);
      st.ce = ce;
      r('info').innerHTML = `<h4>Loss model saat rekonstruksi disisipkan (resid_pre[3], 20 cerita, ${fint(tot[0][1])} token)</h4><table>${variants.map((nm, i) => `<tr><td>${nm}</td><td><code>${fx(ce[i], 4)}</code> nat/token</td></tr>`).join('')}</table><p class="small mb0">Dipulihkan: <b>${fx(pul(3) * 100, 1)}%</b> relatif ablasi nol, <b>${fx(pul(2) * 100, 1)}%</b> relatif ablasi rata-rata. CE tetap naik ${fx(ce[1] - ce[0], 2)} nat/token.</p>`;
      ceBusy = false;
    };
    const setBtns = () => { const busy = !!run; c('run').textContent = busy ? (paused ? 'Lanjutkan' : 'Jeda') : 'Latih'; c('ce').style.display = busy ? 'none' : ''; c('dead').style.display = busy ? 'none' : ''; };
    const resetView = () => { cancelled = true; gen++; run = null; paused = false; live = null; setBtns(); prog(ACT.state === 'done' ? 1 : ACT.done / 240); pK.redraw(); read(null); showLatents(null); r('cap').textContent = 'Kembali ke awal: garis putus-putus = rekaman Python riset. Klik "Latih".'; r('info').innerHTML = '<p class="small mb0">Sesudah training selesai, klik <b>Sisipkan ke model</b> untuk mengukur loss model 260K dengan rekonstruksi SAE.</p>'; };
    c('run').addEventListener('click', () => train());
    c('reset').addEventListener('click', resetView);
    c('dead').addEventListener('click', () => { if (run) return; c('mode').querySelectorAll('button').forEach((b) => { const on = b.dataset.value === 'topk'; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); c('mode').dataset.value = 'topk'; c('k').value = 4; c('dict').value = '2048'; c('steps').value = 750; VAI.refreshControls(el); showRows(); train({ mode: 'topk', k: 4, K: 2048, steps: 750 }); });
    c('ce').addEventListener('click', doCE);
    el.addEventListener('change', showRows);
    el.addEventListener('input', (e) => { if (e.target === c('lam')) showRows(); });
    showRows(); read(null); showLatents(null); r('info').innerHTML = '<p class="small mb0">Sesudah training selesai, klik <b>Sisipkan ke model</b>: rekonstruksi SAE menggantikan resid_pre[3] dan cross-entropy model 260K diukur pada 20 cerita evaluasi.</p>';
    r('cap').textContent = 'Garis putus-putus = rekaman Python riset (patokan). Aktivasi sedang diambil di latar…';
    collectActs((f) => { prog(f); if (!run) r('cap').textContent = `mengambil aktivasi resid_pre[3] model 260K: ${Math.round(f * 240)}/240 cerita (sekali per halaman)`; }).then((D) => { prog(1); if (!run) r('cap').textContent = `Aktivasi siap: ${fint(D.Ntr)} token latih, ${fint(D.Nev)} token evaluasi, rata-rata ‖x‖ mentah ${fx(D.rawNorm, 4)} → skala ${fx(D.scale, 5)}. Klik "Latih".`; });
  });

  /* ============================================================== LAB 5 — steering */
  const HAPPY_A = ['Lily was very happy.', 'Tom smiled and laughed.', 'The girl was so happy and she smiled.', 'They laughed and played all day.', 'Ben felt happy and excited.'];
  const SAD_B = ['Lily was very sad.', 'Tom cried and cried.', 'The girl was so sad and she cried.', 'They were sad and cried all day.', 'Ben felt sad and scared.'];
  const PROBE = 'Once upon a time, there was a girl named Lily. She felt very', T_HAPPY = 393, T_SA = 296;
  /** v[l] (l = 1…5) = rata-rata resid_pre[l] (posisi tanpa BOS, lalu antarkalimat) kelompok A − B; resid_pre[5] = resid_post[4] */
  function steerVectors(A, B) {
    const m = model(), d = m.cfg.dim, mean = (texts) => { const acc = Array.from({ length: 6 }, () => new Float64Array(d)); let n = 0; for (const t of texts) { const ids = m.tok.encode(t); if (ids.length < 2) continue; n++; const r = m.run(ids, { capture: ['resid_pre', 'resid_post'] }).acts; for (let l = 1; l <= 5; l++) { const R = l < 5 ? r.resid_pre[l] : r.resid_post[4], mm = new Float64Array(d); for (let p = 1; p < ids.length; p++) for (let i = 0; i < d; i++) mm[i] += R[p * d + i] / (ids.length - 1); for (let i = 0; i < d; i++) acc[l][i] += mm[i]; } } for (let l = 1; l <= 5; l++) for (let i = 0; i < d; i++) acc[l][i] /= Math.max(1, n); return acc; };
    const a = mean(A), b = mean(B), V = {}; for (let l = 1; l <= 5; l++) V[l] = Float32Array.from(a[l], (x, i) => x - b[l][i]); return V;
  }
  const probeNorms = () => { const m = model(), ids = m.tok.encode(PROBE), r = m.run(ids, { capture: ['resid_pre', 'resid_post'] }).acts, d = m.cfg.dim, out = []; for (let l = 0; l <= 5; l++) { const R = l < 5 ? r.resid_pre[l] : r.resid_post[4]; let s = 0; for (let p = 0; p < ids.length; p++) { let q = 0; for (let i = 0; i < d; i++) q += R[p * d + i] ** 2; s += sqrt(q); } out.push(s / ids.length); } return out; };
  const probeRun = (l, vec, alpha) => { const m = model(), ids = m.tok.encode(PROBE), lg = m.run(ids, alpha ? { steer: { layer: l - 1, vec, alpha, start: 0 } } : {}).last(), p = LM.sample.softmax(lg); let am = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[am]) am = i; return { diff: lg[T_HAPPY] - lg[T_SA], pH: p[T_HAPPY], pS: p[T_SA], top: am, p }; };
  M.steer = { steerVectors, probeNorms, probeRun };
  const markWords = (s) => esc(s).replace(/\b(happy|happily|smil\w*|laugh\w*|fun|joy\w*|excited)\b/gi, '<mark>$1</mark>').replace(/\b(sad|cry|cried|crying|scared|angry|upset)\b/gi, '<mark class="sad">$1</mark>');
  const countWords = (s) => { const t = s.toLowerCase(), H = ['happy', 'smil', 'laugh', 'fun', 'joy', 'excited'], S = ['sad', 'cry', 'cried', 'scared', 'angry', 'upset']; return [H.reduce((a, w) => a + t.split(w).length - 1, 0), S.reduce((a, w) => a + t.split(w).length - 1, 0)]; };
  VAI.lab('lab-steering', (el) => {
    const { c, r } = kit(el), m = model(); let V = steerVectors(HAPPY_A, SAD_B), norms = probeNorms(), gens = { base: null, cur: null }, pend = null, curve = null, curveJob = 0, warn = '';
    const ALPHAS = Array.from({ length: 25 }, (_, i) => i - 8);
    let pPr = null, pCu = null;
    pPr = Plot.mount(r('probe'), ({ ctx, w, theme: th }) => {
      const l = +c('layer').value, al = +c('alpha').value, b0 = probeRun(l, V[l], 0), b1 = probeRun(l, V[l], al);
      Plot.text(ctx, Plot.fitText(ctx, ['probe "…She felt very" (steering semua posisi)', 'probe "…She felt very"'], w - 12, { size: 12, weight: 650, theme: th }), 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w - 4, y0: 26, y1: 140 }, [{ label: 'happy, α = 0', value: b0.pH, color: th.muted }, { label: `happy, α = ${fx(al, 1)}`, value: b1.pH, color: th.green }, { label: 'sa(d), α = 0', value: b0.pS, color: th.muted }, { label: `sa(d), α = ${fx(al, 1)}`, value: b1.pS, color: th.cyan }], { max: Math.max(0.3, b1.pH, b0.pH, b1.pS) * 1.05, labelW: Math.min(120, w * 0.36), rowH: 22, gap: 6, fmt: (v) => fx(v, 3), theme: th });
      Plot.text(ctx, Plot.fitText(ctx, [`token teratas α = ${fx(al, 1)}: ${JSON.stringify(m.tok.vocab[b1.top])} (${fx(b1.p[b1.top], 3)})`, `teratas: ${JSON.stringify(m.tok.vocab[b1.top])}`], w - 12, { size: 11.5, theme: th }), 8, 162, { theme: th, size: 11.5, color: th.ink2 });
    }, { height: 178 });
    pCu = Plot.mount(r('kurva'), ({ ctx, w, h, theme: th }) => {
      const a = Plot.area(w, h, { l: 44, r: 10, t: 34, b: 34 }), { sx, sy } = Plot.axes(ctx, a, { x: [-8, 16], y: [-5, 5.5], xlabel: 'α', theme: th, yticks: 4 });
      Plot.text(ctx, 'selisih logit happy − sa per lapis', 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const l = +c('layer').value, cols = [null, th.violet, th.yellow, th.accent, th.green, th.cyan];
      if (curve) for (let L = 1; L <= 5; L++) { const ys = ALPHAS.map((al) => (curve[L] && curve[L][al] != null ? curve[L][al] : null)); Plot.line(ctx, ALPHAS, ys, sx, sy, { color: cols[L], width: L === l ? 2.8 : 1.3, alpha: L === l ? 1 : 0.6, clip: a }); }
      Plot.vline(ctx, a, sx(+c('alpha').value), th.line2, [4, 3]);
      const rows = Plot.legendRows(ctx, [1, 2, 3, 4, 5].map((L) => ({ label: 'L' + L, color: cols[L] })), w - 52, th); rows.forEach((row, i) => Plot.legend(ctx, row, a.x0 + 4, a.y0 + 12 + i * 15, th));
    }, { height: 230 });
    const computeCurve = () => {
      const job = ++curveJob; curve = {}; const todo = []; for (let L = 1; L <= 5; L++) for (const al of ALPHAS) todo.push([L, al]);
      let i = 0; const tick = () => { if (job !== curveJob) return; const t0 = performance.now(); while (i < todo.length && performance.now() - t0 < 12) { const [L, al] = todo[i++]; (curve[L] = curve[L] || {})[al] = probeRun(L, V[L], al).diff; } pCu.redraw(); if (i < todo.length) raf(tick); }; raf(tick);
    };
    const meter = () => { const l = +c('layer').value, al = +c('alpha').value, nv = Math.hypot(...V[l]), ratio = (Math.abs(al) * nv) / norms[l]; r('meter').innerHTML = `<div class="small" style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap"><span>rasio penambahan |α|·‖v‖/‖x<sub>${l}</sub>‖ = <b>${fx(ratio, 2)}</b></span><span class="muted">hijau &lt; 0,3 · kuning 0,3–0,6 · merah &gt; 0,6</span></div><div class="m42-meter"><i style="left:${clamp(ratio, 0, 1) * 100}%"></i></div>`; return { nv, ratio }; };
    const showGen = () => {
      const pr = c('prompt').value, al = +c('alpha').value, l = +c('layer').value, mode = c('pos').dataset.value || 'baru';
      const col = (g, title) => `<div><h5>${title}</h5><span class="pr">${esc(pr)}</span>${g ? markWords(g.text) : '<span class="muted">menghitung…</span>'}</div>`;
      r('gen').innerHTML = col(gens.base, 'α = 0 (tanpa steering)') + col(gens.cur, `α = ${fx(al, 1)}, lapis ${l}, ${mode === 'baru' ? 'teks baru' : 'semua posisi'}`);
      const { nv, ratio } = meter(), [h0, s0] = gens.base ? countWords(gens.base.text) : [0, 0], [h1, s1] = gens.cur ? countWords(gens.cur.text) : [0, 0], pb = probeRun(l, V[l], al);
      r('out').innerHTML = stat(fx(nv, 4), `‖v‖ lapis ${l}`, 'acc') + stat(fx(norms[l], 3), `‖x‖ rata-rata resid_pre[${l}] (probe)`) + stat(fx(ratio, 2), 'rasio penambahan', ratio > 0.6 ? '' : 'cyan') + stat(fx(pb.pH, 3), 'P(" happy") probe') + stat(`${h0} → ${h1}`, 'kata bahagia (α = 0 → α)') + stat(`${s0} → ${s1}`, 'kata sedih') + (warn ? stat(warn, 'peringatan') : '');
    };
    const gen = () => {
      const pr = c('prompt').value || 'Once upon a time', al = +c('alpha').value, l = +c('layer').value, mode = c('pos').dataset.value || 'baru';
      if (pend) pend.forEach((q) => q.cancel());
      const key0 = pr; if (!gens.base || gens.baseKey !== key0) { gens.base = null; }
      gens.cur = null; showGen();
      const jobs = [];
      if (!gens.base) { const j0 = LM.generateAsync(m, pr, { steps: 50, temperature: 0 }); jobs.push(j0); j0.then((g) => { if (g) { gens.base = g; gens.baseKey = key0; showGen(); } }); }
      const steer = al ? Object.assign({ layer: l - 1, vec: V[l], alpha: al }, mode === 'semua' ? { start: 0 } : {}) : undefined;
      const j1 = LM.generateAsync(m, pr, { steps: 50, temperature: 0, steer }); jobs.push(j1); j1.then((g) => { if (g) { gens.cur = g; showGen(); } });
      pend = jobs;
    };
    const update = VAI.debounce(() => { gen(); pPr.redraw(); pCu.redraw(); }, 140);
    c('pair').addEventListener('change', () => { const cu = c('pair').value === 'custom'; r('custom').style.display = cu ? '' : 'none'; if (!cu) { V = steerVectors(HAPPY_A, SAD_B); warn = ''; computeCurve(); gens.base = null; update(); } });
    c('hitung').addEventListener('click', () => {
      const lines = (s) => s.split('\n').map((q) => q.trim()).filter(Boolean).slice(0, 5), A = lines(c('ta').value), B = lines(c('tb').value);
      if (!A.length || !B.length) { warn = 'isi kedua kelompok'; showGen(); return; }
      V = steerVectors(A, B); const nv = Math.hypot(...V[+c('layer').value]); warn = nv < 1e-3 ? 'vektor ≈ 0: kalimat terlalu mirip' : ''; computeCurve(); update();
    });
    el.addEventListener('input', (e) => { if (e.target === c('layer') || e.target === c('alpha')) { meter(); update(); } });
    el.addEventListener('change', (e) => { if (e.target === c('pos') || e.target === c('prompt')) { if (e.target === c('prompt')) gens.base = null; update(); } });
    computeCurve(); gen(); pPr.redraw();
  });

  /* ============================================================== LAB 6 — graf atribusi mini */
  const NAMA = ['budi', 'sari', 'made', 'ucok', 'dewi', 'agus'], HEWAN = ['anjing', 'kambing', 'ayam', 'kucing'];
  const SUARA = { anjing: 'menggonggong', kambing: 'mengembik', ayam: 'berkokok', kucing: 'mengeong' };
  const DUNIA = { budi: 'anjing', sari: 'kambing', made: 'anjing', ucok: 'ayam', dewi: 'kucing', agus: 'ayam' };
  const WG = { W_NH: 1.0, W_Q: 1.0, W_HS: 1.2, W_CS: 0.8, B_S: -1.0, W_SHORT: 0.3, W_SL: 2.0, W_HL: 0.5 };
  /** forward jaringan rancangan tangan (R42 §3.5 = code/graf_atribusi.py). forced: {simpul: nilai} dipaksa sesudah dihitung. */
  function grafRun(tokens, forced = {}, w = WG) {
    const a = {}, inE = {}, bias = {}, layer = {};
    const node = (n, v, ly) => { layer[n] = ly; a[n] = n in forced ? forced[n] : v; return a[n]; };
    const edge = (s, t, wt) => { (inE[t] = inE[t] || []).push([s, wt]); };
    const has = new Set(tokens);
    NAMA.forEach((n) => node('tok:' + n, has.has(n) ? 1 : 0, 0)); node('tok:suara', has.has('suara') ? 1 : 0, 0); node('tok:adalah', has.has('adalah') ? 1 : 0, 0);
    HEWAN.forEach((h) => { let pre = 0; NAMA.forEach((n) => { if (DUNIA[n] === h) { pre += w.W_NH * a['tok:' + n]; edge('tok:' + n, 'hewan:' + h, w.W_NH); } }); node('hewan:' + h, Math.max(pre, 0), 1); });
    edge('tok:suara', 'konteks:katakan-suara', w.W_Q); node('konteks:katakan-suara', Math.max(w.W_Q * a['tok:suara'], 0), 1);
    edge('tok:adalah', 'konteks:katakan-hewan', w.W_Q); node('konteks:katakan-hewan', Math.max(w.W_Q * a['tok:adalah'], 0), 1);
    HEWAN.forEach((h) => {
      const s = 'katakan:' + SUARA[h]; let pre = w.W_HS * a['hewan:' + h] + w.W_CS * a['konteks:katakan-suara'] + w.B_S; edge('hewan:' + h, s, w.W_HS); edge('konteks:katakan-suara', s, w.W_CS); bias[s] = w.B_S;
      NAMA.forEach((n) => { if (DUNIA[n] === h) { pre += w.W_SHORT * a['tok:' + n]; edge('tok:' + n, s, w.W_SHORT); } });
      node(s, Math.max(pre, 0), 2);
      const k2 = 'katakan:' + h; edge('hewan:' + h, k2, w.W_HS); edge('konteks:katakan-hewan', k2, w.W_CS); bias[k2] = w.B_S;
      node(k2, Math.max(w.W_HS * a['hewan:' + h] + w.W_CS * a['konteks:katakan-hewan'] + w.B_S, 0), 2);
    });
    const outs = [], logit = {};
    HEWAN.forEach((h) => { [SUARA[h], h].forEach((o) => { const t = 'logit:' + o; layer[t] = 3; edge('katakan:' + o, t, w.W_SL); edge('hewan:' + h, t, w.W_HL); logit[o] = w.W_SL * a['katakan:' + o] + w.W_HL * a['hewan:' + h]; a[t] = logit[o]; outs.push(o); }); });
    const order = HEWAN.map((h) => SUARA[h]).concat(HEWAN), z = order.map((o) => logit[o]), mx = Math.max(...z), ez = z.map((v) => Math.exp(v - mx)), S = ez.reduce((p, q) => p + q, 0), prob = {}; order.forEach((o, i) => (prob[o] = ez[i] / S));
    let am = order[0]; order.forEach((o) => { if (logit[o] > logit[am]) am = o; });
    return { a, inE, bias, layer, logit, prob, order, argmax: am, forced };
  }
  /** uraian logit menjadi kontribusi jalur (aktivasi sumber × hasil kali bobot) + suku bias; persis karena ReLU aktif linear */
  function grafPaths(G, target) {
    const memo = {};
    const rec = (n) => {
      if (memo[n]) return memo[n];
      let out;
      if (n.startsWith('tok:') || n in G.forced) out = G.a[n] ? [{ path: [n + (n in G.forced && !n.startsWith('tok:') ? ' (dipaksa)' : '')], v: G.a[n] }] : [];
      else if (!n.startsWith('logit:') && !(G.a[n] > 0)) out = [];
      else { out = []; (G.inE[n] || []).forEach(([s, w]) => rec(s).forEach((p) => out.push({ path: p.path.concat(n), v: p.v * w }))); if (G.bias[n]) out.push({ path: ['bias', n], v: G.bias[n] }); }
      return (memo[n] = out);
    };
    return rec('logit:' + target).filter((p) => Math.abs(p.v) > 1e-12).sort((p, q) => Math.abs(q.v) - Math.abs(p.v));
  }
  M.graf = { grafRun, grafPaths, WG };
  const shortName = (n) => { const [k, v] = n.split(':'); return { pre: { tok: 'token', hewan: 'hewan', konteks: 'konteks', katakan: 'katakan', logit: 'logit' }[k], name: v === 'katakan-suara' ? 'minta suara' : v === 'katakan-hewan' ? 'minta hewan' : v }; };
  const pathName = (q) => { if (q === 'bias') return 'bias'; const [k, v] = q.split(':'); return k === 'katakan' ? 'katakan:' + v : k === 'logit' ? 'logit' : k === 'konteks' ? (v.startsWith('katakan-suara') ? 'konteks suara' : 'konteks hewan') : v; };
  VAI.lab('lab-graf-atribusi', (el) => {
    const { c, r } = kit(el), off = new Set(); let G = null;
    const forced = () => { const f = {}; off.forEach((n) => (f[n] = 0)); const sw = c('swap').value; if (sw) { const toks = c('prompt').value.split('|'), nm = toks.find((t) => DUNIA[t]); if (nm && DUNIA[nm] !== sw) { f['hewan:' + DUNIA[nm]] = 0; f['hewan:' + sw] = 1; } } return f; };
    let pProb = null;
    pProb = Plot.mount(r('prob'), ({ ctx, w, theme: th }) => {
      if (!G) return;
      Plot.text(ctx, 'peluang 8 keluaran (softmax logit)', 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w - 4, y0: 24, y1: 24 + 8 * 24 }, G.order.map((o) => ({ label: o, value: G.prob[o], color: o === G.argmax ? th.accent : HEWAN.includes(o) ? th.violet : th.cyan })), { max: 1, labelW: Math.min(116, w * 0.34), rowH: 19, gap: 5, fmt: (v) => fx(v, 3), theme: th, highlight: G.order.indexOf(G.argmax) });
    }, { height: 24 + 8 * 24 + 6 });
    const draw = () => {
      const toks = c('prompt').value.split('|'), wS = +c('short').value, thr = +c('thr').value, F = forced();
      G = grafRun(toks, F, Object.assign({}, WG, { W_SHORT: wS }));
      const nodes = Object.keys(G.layer).filter((n) => { if (n.startsWith('tok:')) return G.a[n] > 0 || off.has(n); if (n.startsWith('logit:')) return false; return G.a[n] > 0 || off.has(n) || n in F; });
      const topOut = G.order.slice().sort((p, q) => G.prob[q] - G.prob[p]).slice(0, 3); topOut.forEach((o) => nodes.push('logit:' + o));
      const host = r('graf'), W = Math.max(330, Math.min(720, host.clientWidth || 600)), rowY = [0, 1, 2, 3].map((ly) => 300 - ly * 88), bw = Math.min(150, (W - 20) / 3.3), bh = 40;
      const pos = {};
      [0, 1, 2, 3].forEach((ly) => { const row = nodes.filter((n) => G.layer[n] === ly); row.forEach((n, i) => { pos[n] = [(W * (i + 0.5)) / row.length, rowY[ly] + 30]; }); });
      let svg = `<svg viewBox="0 0 ${W} 360" role="img" aria-label="Graf atribusi: simpul aktif berlapis dari token di bawah sampai logit di atas; tebal garis sebanding dengan kontribusi">`;
      ['token', 'fitur', 'katakan', 'logit'].forEach((t, ly) => { svg += `<text class="m42-glab" x="4" y="${rowY[ly] - 1}">${t}</text>`; });
      const compact = W < 520;
      let nEdge = 0;
      nodes.forEach((t) => { (G.inE[t] || []).forEach(([s, wt]) => { if (!pos[s] || !(G.a[s] > 0)) return; const A = G.a[s] * wt; if (Math.abs(A) < thr) return; if (!(G.a[t] > 0) && !t.startsWith('logit:')) return; const [x1, y1] = pos[s], [x2, y2] = pos[t], ym = (y1 + y2) / 2; svg += `<path class="ed" d="M${x1.toFixed(1)} ${(y1 - bh / 2).toFixed(1)} C${x1.toFixed(1)} ${ym} ${x2.toFixed(1)} ${ym} ${x2.toFixed(1)} ${(y2 + bh / 2).toFixed(1)}" style="stroke-width:${(1 + 2.4 * Math.min(Math.abs(A), 2.6)).toFixed(1)};opacity:.75"><title>${esc(s)} → ${esc(t)}: A = ${fx(G.a[s], 2)} × ${fx(wt, 2)} = ${fx(A, 2)}</title></path><text class="ew" x="${(x1 + 0.72 * (x2 - x1) + 5).toFixed(1)}" y="${(y1 - bh / 2 + 0.72 * (y2 + bh / 2 - (y1 - bh / 2)) + 4).toFixed(1)}">${fx(A, 1)}</text>`; nEdge++; }); });
      nodes.forEach((n) => { const [x, y] = pos[n], sn = shortName(n), isOff = off.has(n) || (n in F && F[n] === 0), isSet = n in F && F[n] > 0, lg = n.startsWith('logit:'); const cls = lg ? 'var(--accent)' : n.startsWith('tok:') ? 'var(--yellow)' : 'var(--orange)'; svg += `<g class="nd" data-n="${esc(n)}" role="button" tabindex="0" aria-label="${esc(n)} = ${fx(G.a[n], 2)}${lg ? '' : ', klik untuk mematikan/menghidupkan'}"><rect x="${(x - bw / 2).toFixed(1)}" y="${(y - bh / 2).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh}" rx="8" style="fill:color-mix(in srgb, ${cls} ${isOff ? 4 : 16}%, var(--panel));stroke:${cls};${isOff ? 'stroke-dasharray:4 3;' : ''}"/><text x="${x.toFixed(1)}" y="${(y - 3).toFixed(1)}" text-anchor="middle">${esc(sn.name)}</text><text class="v" x="${x.toFixed(1)}" y="${(y + 13).toFixed(1)}" text-anchor="middle">${compact ? '' : esc(sn.pre) + ' · '}${isOff ? 'mati' : fx(G.a[n], lg ? 2 : 1)}${isSet ? (compact ? '*' : ' (tukar)') : ''}${lg ? (compact ? ' · p ' + fx(G.prob[n.slice(6)], 2) : ' · p ' + fx(G.prob[n.slice(6)], 3)) : ''}</text></g>`; });
      svg += '</svg>'; host.innerHTML = svg;
      const paths = grafPaths(G, G.argmax), sum = paths.reduce((p, q) => p + q.v, 0);
      r('jalur').innerHTML = `<h4>Uraian logit "${esc(G.argmax)}" = ${fx(G.logit[G.argmax], 2)}</h4><ul class="m42-paths">${paths.slice(0, 7).map((p) => `<li class="${p.v < 0 ? 'neg' : 'pos'}"><b>${p.v >= 0 ? '+' : '−'}${fx(Math.abs(p.v), 2)}</b><span>${esc(p.path.map(pathName).join(' → '))}</span></li>`).join('')}</ul><p class="small muted mb0">Jumlah semua jalur = ${fx(sum, 2)}. Kontribusi jalur = aktivasi sumber × hasil kali bobot; persis karena setiap ReLU yang aktif linear di titik ini.</p>`;
      const top2 = G.order.slice().sort((p, q) => G.logit[q] - G.logit[p]).slice(0, 2);
      r('out').innerHTML = stat(`${esc(G.argmax)} · ${fx(G.prob[G.argmax], 3)}`, 'keluaran teratas · p', 'acc') + stat(top2.map((o) => `${o} ${fx(G.logit[o], 2)}`).join(' · '), 'dua logit tertinggi') + stat(Object.keys(G.layer).filter((n) => !n.startsWith('logit:') && G.a[n] > 0).length, 'simpul aktif', 'cyan') + stat(nEdge, `tepi tampil (|A| ≥ ${fx(thr, 2)})`) + stat(off.size ? [...off].map((n) => shortName(n).name).join(', ') : '–', 'simpul dimatikan');
      pProb.redraw();
    };
    r('graf').addEventListener('click', (e) => { const g = e.target.closest('.nd'); if (!g) return; const n = g.dataset.n; if (n.startsWith('logit:')) return; if (off.has(n)) off.delete(n); else off.add(n); draw(); });
    r('graf').addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && e.target.closest('.nd')) { e.preventDefault(); e.target.closest('.nd').dispatchEvent(new MouseEvent('click', { bubbles: true })); } });
    c('reset').addEventListener('click', () => { off.clear(); c('swap').value = ''; draw(); });
    el.addEventListener('change', (e) => { if (e.target === c('prompt')) off.clear(); draw(); });
    el.addEventListener('input', VAI.debounce(draw, 30));
    new ResizeObserver(VAI.debounce(draw, 80)).observe(r('graf'));
    draw();
  });

  /* ============================================================== SELFTEST (vektor uji riset R42 §7 + skrip code/) */
  M.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    // lab-dua-fitur
    row('lab-dua-fitur', 'p* untuk I₂ = 1 (4/7)', duaFitur(0.5, 1).pstar, 0.571429, 1e-6);
    row('lab-dua-fitur', 'loss buang fitur 2, p = 0,5', duaFitur(0.5, 1).abaikan, 0.104167, 1e-6);
    row('lab-dua-fitur', 'loss antipodal, p = 0,5', duaFitur(0.5, 1).antipodal, 0.083333, 1e-6);
    row('lab-dua-fitur', 'loss buang vs antipodal, p = 0,6 (0,11 − 0,12)', duaFitur(0.6, 1).abaikan - duaFitur(0.6, 1).antipodal, -0.01, 1e-9);
    row('lab-dua-fitur', 'p* untuk I₂ = 0,1', duaFitur(0.5, 0.1).pstar, 0.16, 1e-9);
    const mc = duaFiturMC(0.5, 1, 100000); row('lab-dua-fitur', 'Monte Carlo antipodal p = 0,5 (teori 0,0833)', mc.antipodal, 0.083333, 0.002);
    // lab-toy-superposition: paritas tiga langkah (R42 §7.1 vektor uji 1, sidecar paritas_toy)
    { const R = mkRng(42), imp = [0, 1, 2, 3, 4].map((i) => 0.9 ** i), st = toyState(5, 2, R), losses = [], g = []; st.onStep = (t, l) => { losses.push(l); g.push([st.gW[0], st.gb[0]]); };
      row('lab-toy-superposition', 'W awal [0][0] (seed 42)', st.W[0], -0.5110902097899201, 1e-12);
      toyTrain(R, { n: 5, m: 2, p: 0.1, imp, B: 4, lr: 0.003, wd: 0.01 }, 0, 3, st);
      row('lab-toy-superposition', 'loss langkah 1', losses[0], 0.02161432463907476, 1e-9); row('lab-toy-superposition', 'loss langkah 3', losses[2], 0.0005280826150720447, 1e-9);
      row('lab-toy-superposition', 'gW[0][0] langkah 1', g[0][0], 0.005980170870640385, 1e-9); row('lab-toy-superposition', 'gb[0] langkah 1', g[0][1], -0.027156588823075208, 1e-9);
      const WA = [[-0.515798137718478, 0.16666471842483727, -0.1392950776080953, -0.25752001858863965, -0.9775543226336719], [-0.17073388211827845, -0.6133810573843826, -0.6071929370057998, -0.2751851863601531, 0.05747857409362049]];
      let md = 0; for (let k = 0; k < 2; k++) for (let j = 0; j < 5; j++) md = Math.max(md, Math.abs(st.W[k * 5 + j] - WA[k][j])); row('lab-toy-superposition', 'maks |W − W_riset| sesudah 3 langkah', md, 0, 1e-9); }
    { const o = (p) => ({ n: 5, m: 2, p, imp: [0, 1, 2, 3, 4].map((i) => 0.9 ** i), B: 256, lr: 0.003, wd: 0.01 }), best = (p) => { let b = null; for (let k = 0; k < 4; k++) { const R = mkRng(1000 + k), st = toyState(5, 2, R); toyTrain(R, o(p), 0, 2000, st); const L = toyEval(st.W, st.b, o(p)); if (!b || L < b.L) b = { W: st.W, b: st.b, L }; } return b; };
      const b1 = best(1), g1 = toyGeom(b1.W, 5, 2); row('lab-toy-superposition', 'p = 1: fitur terwakili (2, seperti PCA)', g1.rep.length, 2, 0); row('lab-toy-superposition', 'p = 1: |cos| fitur 0 dan 1 < 0,05', Math.abs(g1.cos[0][1]), 0, 0.05);
      const b5 = best(0.05), g5 = toyGeom(b5.W, 5, 2), lab5 = toyLabel(g5, 5, 2); row('lab-toy-superposition', 'p = 0,05: pentagon (5 fitur)', lab5.key === 'pentagon' ? 1 : 0, 1, 0);
      row('lab-toy-superposition', 'p = 0,05: bias rata-rata (R42 ≈ −0,24 ± 0,03)', b5.b.reduce((a, v) => a + v, 0) / 5, -0.24, 0.03); row('lab-toy-superposition', 'p = 0,05: loss (R42 0,00136 ± 25%)', b5.L, 0.00136, 0.00034);
      const gs = toyGeom(savedSol(5, 2, 0.05).W, 5, 2); row('lab-toy-superposition', 'run tersimpan p = 0,05: Σ D (≈ 2,000)', gs.sumD, 2, 0.01); }
    // lab-fitur-3d
    { const s = savedSol(8, 3, 0.1), o = { n: 8, m: 3, p: 0.1, imp: new Array(8).fill(1), B: 256, lr: 0.003, wd: 0.01 }, g = toyGeom(s.W, 8, 3);
      row('lab-fitur-3d', 'run tersimpan n = 8, p = 0,1: antiprisma persegi', toyLabel(g, 8, 3).key === 'antiprisma' ? 1 : 0, 1, 0); row('lab-fitur-3d', 'antiprisma: Σ D (NumPy 2,978)', g.sumD, 2.978, 0.01);
      const L0 = toyEval(s.W, s.b, o), Rm = rotRandom(mkRng(31337)), L1 = toyEval(rotW(Rm, s.W, 8), s.b, o); row('lab-fitur-3d', 'invariansi rotasi |L(RW) − L(W)|', Math.abs(L1 - L0), 0, 1e-12);
      const g6 = toyGeom(savedSol(6, 3, 0.1).W, 6, 3); row('lab-fitur-3d', 'n = 6, p = 0,1: oktahedron (3 pasang antipodal)', g6.anti, 3, 0);
      const g3 = toyGeom(savedSol(8, 3, 0.3).W, 8, 3); row('lab-fitur-3d', 'n = 8, p = 0,3: 6 fitur terwakili', g3.rep.length, 6, 0); }
    // lab-penjelajah-fitur (aset praterhitung)
    { const A = VAI.assets['sae-fitur-publik'], U = A ? A.unit : [], f = (j, id) => U.find((u) => u.jenis === j && u.id === id) || {};
      row('lab-penjelajah-fitur', 'jumlah unit aset (65 latent + 10 neuron)', U.length, 75, 0); row('lab-penjelajah-fitur', 'latent 10763: aktivasi maks 37,3', f('latent_sae', 10763).maks, 37.296, 0.01);
      row('lab-penjelajah-fitur', 'latent 10763: 7 aktivasi', f('latent_sae', 10763).n_aktif, 7, 0); row('lab-penjelajah-fitur', 'neuron 2755: aktif pada 64,1% token', f('neuron_mlp7', 2755).frek, 0.64082, 1e-4);
      row('lab-penjelajah-fitur', 'L0 rata-rata SAE (R42 64,4)', A ? A.L0_rata2 : 0, 64.4, 0.05); row('lab-penjelajah-fitur', 'FVU SAE (R42 0,1543)', A ? A.FVU : 0, 0.1543, 1e-4); }
    // lab-sae-mini: paritas gradien (sidecar paritas_sae) + paritas aktivasi
    { const R = mkRng(7), d = 4, K = 6, P = saeCreate(d, K, R, new Float64Array(d)), X = new Float64Array(12); for (let s = 0; s < 3; s++) for (let i = 0; i < d; i++) X[s * d + i] = R.normal();
      for (let i = 0; i < d; i++) P.bd[i] = (X[i] + X[d + i] + X[2 * d + i]) / 3;
      const gr = saeGrad(P, X, [0, 1, 2], 'l1', 0, 0.5, saeBuf(K, d));
      row('lab-sae-mini', 'loss = rec + L1 (R42 3,1508497132)', gr.rec + gr.l1, 3.15084971320162, 1e-9); row('lab-sae-mini', 'L0 (R42 2,6667)', gr.l0, 2.6666666666666665, 1e-9);
      row('lab-sae-mini', 'gbe[2] (R42 0,49809312)', P.g.be[2], 0.4980931248246697, 1e-8); row('lab-sae-mini', 'gbd[1] (R42 −0,57318888)', P.g.bd[1], -0.5731888834878952, 1e-8); row('lab-sae-mini', '∂L/∂W_e[1][0] (beda hingga R42 −0,4494562)', P.g.We[1 * d + 0], -0.4494561946710741, 1e-8);
      row('lab-sae-mini', 'parameter SAE d = 64, k = 256 (2dk + d + k)', 2 * 64 * 256 + 64 + 256, 33088, 0);
      const m = model(), ids = m.tok.encode(VAI.assets['korpus260k'].cerita[0]), R3 = m.run(ids, { capture: ['resid_pre'] }).acts.resid_pre[3], nrm = Math.hypot(...R3.subarray(64, 128));
      row('lab-sae-mini', 'resid_pre[3] cerita 0 posisi 1: norma (R42 9,08787)', nrm, 9.08787, 1e-4); row('lab-sae-mini', 'resid_pre[3] cerita 0 posisi 1: dimensi 3 (R42 −2,60386)', R3[64 + 3], -2.60386, 1e-4);
      const H3 = head().run(ids, { capture: ['resid_post'] }).acts.resid_post[2]; let mx = 0; for (let i = 0; i < H3.length; i++) mx = Math.max(mx, Math.abs(H3[i] - R3[i])); row('lab-sae-mini', 'model kepala 3 blok = model penuh (maks selisih)', mx, 0, 0); }
    // lab-steering
    { const V = steerVectors(HAPPY_A, SAD_B), n3 = Math.hypot(...V[3]); row('lab-steering', '‖v‖ lapis 3 (R42 1,2246)', n3, 1.224554, 1e-4); row('lab-steering', 'v lapis 3 [0] (R42 0,194)', V[3][0], 0.194049, 1e-4);
      const b0 = probeRun(3, V[3], 0); row('lab-steering', 'tanpa steering P(" happy") (R42 0,0540)', b0.pH, 0.054, 1e-3); row('lab-steering', 'tanpa steering selisih logit (R42 0,0499)', b0.diff, 0.0499, 1e-3);
      const b2 = probeRun(3, V[3], 2); row('lab-steering', 'α = 2: P(" happy") (R42 0,1670)', b2.pH, 0.167, 1e-3); row('lab-steering', 'α = 2: token teratas " happy" (id 393)', b2.top, 393, 0);
      row('lab-steering', 'α = −8: selisih logit (R42 −3,562)', probeRun(3, V[3], -8).diff, -3.562, 2e-3); row('lab-steering', 'α = 16: selisih logit (R42 4,699)', probeRun(3, V[3], 16).diff, 4.699, 2e-3);
      const m = model(), g1 = LM.generate(m, 'Once upon a time, there was a girl named Lily. One day,', { steps: 50, temperature: 0, steer: { layer: 2, vec: V[3], alpha: 1 } });
      row('lab-steering', 'α = 1 teks baru memuat "She was very happy" (R42)', g1.text.includes('She was very happy') ? 1 : 0, 1, 0); }
    // lab-graf-atribusi
    { const P1 = grafRun(['suara', 'budi']); row('lab-graf-atribusi', 'P1 p(menggonggong) (R42 0,7241)', P1.prob.menggonggong, 0.7241, 1e-4); row('lab-graf-atribusi', 'P1 aktivasi katakan:menggonggong (1,3)', P1.a['katakan:menggonggong'], 1.3, 1e-12);
      row('lab-graf-atribusi', 'jumlah jalur = logit 3,1', grafPaths(P1, 'menggonggong').reduce((p, q) => p + q.v, 0), 3.1, 1e-9);
      row('lab-graf-atribusi', 'ablasi hewan:anjing → p 0,1486', grafRun(['suara', 'budi'], { 'hewan:anjing': 0 }).prob.menggonggong, 0.1486, 1e-4);
      const sw = grafRun(['suara', 'budi'], { 'hewan:anjing': 0, 'hewan:kucing': 1 }); row('lab-graf-atribusi', 'tukar anjing → kucing: p(mengeong) 0,5839', sw.prob.mengeong, 0.5839, 1e-4);
      row('lab-graf-atribusi', 'ablasi konteks:katakan-suara → p 0,3463', grafRun(['suara', 'budi'], { 'konteks:katakan-suara': 0 }).prob.menggonggong, 0.3463, 1e-4);
      row('lab-graf-atribusi', '"hewan budi adalah" → p(anjing) 0,5375', grafRun(['budi', 'adalah']).prob.anjing, 0.5375, 1e-4); }
    return out;
  };
})();
