/* =========================================================================
   M11 · Informasi Posisi: Sinusoidal sampai RoPE — lab interaktif.
   Semua angka dihitung di browser dari rumus (R11 §7), kecuali lab GPT-2 yang memakai aset nyata gpt2-wpe
   (assets/models/gpt2-wpe.js, dibuat code/analisis_wpe_gpt2.py). Selftest: VAI.m11.selftest().
   Konvensi RoPE kursus: pasangan bertetangga (2i, 2i+1), θ_i = base^(−2i/d), i mulai dari 0.
   ========================================================================= */
(function () {
  'use strict';
  VAI.m11 = VAI.m11 || {};
  const TAU = 2 * Math.PI;
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  /** angka gaya Indonesia: koma desimal, titik ribuan, minus tipografis */
  const nf = (v, d = 2) => { if (!isFinite(v)) return '–'; const s = Math.abs(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }); return (v < 0 && s !== '0' ? '−' : '') + s; };
  /** desimal tetap: fx(0.5, 3) → "0,500" */
  const fx = (v, d) => { const r = Math.abs(v) < 0.5 * 10 ** -d ? 0 : v; const s = Math.abs(r).toFixed(d).replace('.', ','); return (r < 0 ? '−' : '') + s; };
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const sup = (e) => String(e).split('').map((ch) => SUP[ch]).join('');
  /** notasi ilmiah: 6,6·10⁻¹⁵ */
  const sci = (v, d = 1) => { if (v === 0) return '0'; const e = Math.floor(Math.log10(Math.abs(v))); if (e >= -3 && e < 5) return nf(v, Math.max(d, 2 - e)); const m = v / 10 ** e; return fx(m, d) + '·10' + sup(e); };
  const baseTxt = (b) => { const e = Math.log10(b); if (Math.abs(e - Math.round(e)) < 1e-9) return '10' + sup(Math.round(e)); const k = Math.floor(e); return nf(b / 10 ** k, 2) + '·10' + sup(k); };
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- inti numerik bersama (dipakai lab dan selftest) ---------- */
  const thetas = (d, base) => Array.from({ length: d / 2 }, (_, i) => base ** (-2 * i / d));
  /** sudut m·θ dalam float64, direduksi mod 2π agar posisi besar tetap presisi */
  const ang = (m, th) => (m * th) % TAU;
  /** putar vektor x (pasangan 2i, 2i+1) ke posisi m */
  const ropeVec = (x, m, th) => { const o = new Array(x.length); for (let i = 0; i < x.length / 2; i++) { const a = ang(m, th[i]), c = Math.cos(a), s = Math.sin(a); o[2 * i] = x[2 * i] * c - x[2 * i + 1] * s; o[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c; } return o; };
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  /** kontribusi bidang i ke skor RoPE: Re[q̃ k̃* e^{i(m−n)θ_i}] */
  const ropeContrib = (q, k, m, n, th) => th.map((t, i) => { const qa = q[2 * i], qb = q[2 * i + 1], ka = k[2 * i], kb = k[2 * i + 1], re = qa * ka + qb * kb, im = qb * ka - qa * kb, a = ((m - n) * t) % TAU; return re * Math.cos(a) - im * Math.sin(a); });
  const kernel = (delta, d, base) => { let s = 0; for (let i = 0; i < d / 2; i++) s += Math.cos(delta * base ** (-2 * i / d)); return s; };
  const peVec = (pos, d, base) => { const o = new Float64Array(d); for (let i = 0; i < d / 2; i++) { const w = base ** (-2 * i / d); o[2 * i] = Math.sin(pos * w); o[2 * i + 1] = Math.cos(pos * w); } return o; };

  /* =====================================================================
     HERO — tiga jarum RoPE (θ = 1; 0,1; 0,01 = tiga bidang pertama head model 260K).
     q di posisi m, k di posisi n = m − 3. Skor = Σ cos(3θ_i) tetap walau m terus bertambah.
     ===================================================================== */
  VAI.lab('hero-m11', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Tiga jarum RoPE berputar dengan kecepatan berbeda; skor q·k tetap karena selisih posisi tetap');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'q = k = (1, 0) · θ dari head model 260K'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), TH = [1, 0.1, 0.01], NAMA = ['detik', 'menit', 'jam'], DELTA = 3;
    let w = 300, h = 300, m = 37, running = !reduced(), visible = true, last = 0; const N0 = 34;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const theme = Plot.theme(), n = m - DELTA, cw = w / 3, R = Math.max(24, Math.min(cw * 0.33, 58)), cy = 62 + R;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['q di posisi m (biru), k di posisi n = m − 3 (jingga)', 'q di m, k di n = m − 3'], w - 20, { size: 12.5, theme }), w / 2, 22, { theme, align: 'center', size: 12.5, color: theme.ink2 });
      let score = 0;
      TH.forEach((t, i) => {
        const cx = cw * i + cw / 2, aq = m * t, ak = n * t;
        score += Math.cos(DELTA * t);
        Plot.text(ctx, `θ = ${nf(t, 2)} (${NAMA[i]})`, cx, 48, { theme, align: 'center', size: 12, weight: 650, color: theme.ink2 });
        ctx.strokeStyle = theme.line2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(cx, cy, R, 0, TAU); ctx.stroke();
        for (let k = 0; k < 12; k++) { const a = (k / 12) * TAU; ctx.beginPath(); ctx.moveTo(cx + R * 0.88 * Math.cos(a), cy - R * 0.88 * Math.sin(a)); ctx.lineTo(cx + R * Math.cos(a), cy - R * Math.sin(a)); ctx.stroke(); }
        ctx.strokeStyle = theme.accent; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(cx, cy, R * 0.42, -aq, -ak, false); ctx.stroke();
        Plot.arrow(ctx, cx, cy, cx + R * 0.86 * Math.cos(ak), cy - R * 0.86 * Math.sin(ak), theme.orange, 8, 2.6);
        Plot.arrow(ctx, cx, cy, cx + R * 0.86 * Math.cos(aq), cy - R * 0.86 * Math.sin(aq), theme.cyan, 8, 2.6);
        Plot.text(ctx, Plot.fitText(ctx, [`cos 3θ = ${fx(Math.cos(DELTA * t), 3)}`, fx(Math.cos(DELTA * t), 3)], cw - 6, { size: 11.5, mono: true, theme }), cx, cy + R + 20, { theme, align: 'center', size: 11.5, mono: true });
      });
      // grafik: skor bila n ikut bergeser (datar) vs bila n tetap = 34 (berosilasi), untuk 30 posisi terakhir
      const g = { x0: 40, y0: cy + R + 56, x1: w - 14, y1: h - 84 }; g.w = g.x1 - g.x0; g.h = g.y1 - g.y0;
      if (g.h > 46) {
        const xs = [], yA = [], yB = [];
        for (let s2 = 0; s2 <= 120; s2++) { const mm = Math.max(0, m - 30) + (s2 / 120) * Math.min(30, m); xs.push(mm); yA.push(TH.reduce((a, t) => a + Math.cos(DELTA * t), 0)); yB.push(TH.reduce((a, t) => a + Math.cos((mm - N0) * t), 0)); }
        const sx = Plot.scale(xs[0], xs[xs.length - 1], g.x0, g.x1), sy = Plot.scale(-3, 3, g.y1, g.y0);
        ctx.strokeStyle = theme.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(g.x0, sy(0)); ctx.lineTo(g.x1, sy(0)); ctx.stroke();
        Plot.text(ctx, '3', g.x0 - 6, sy(3) + 4, { theme, size: 10, mono: true, align: 'right' }); Plot.text(ctx, '−3', g.x0 - 6, sy(-3), { theme, size: 10, mono: true, align: 'right' });
        Plot.line(ctx, xs, yB, sx, sy, { color: theme.ink2, width: 1.4, alpha: 0.75 });
        Plot.line(ctx, xs, yA, sx, sy, { color: theme.accent, width: 2.6 });
        Plot.legendWrap(ctx, [{ label: 'n = m − 3 (geser bersama)', color: theme.accent }, { label: `n tetap = ${N0}`, color: theme.ink2 }], g.x0, g.y0 - 10, g.w, theme);
      }
      Plot.text(ctx, `m = ${Math.floor(m)} · n = ${Math.floor(m) - DELTA}`, w / 2, h - 66, { theme, align: 'center', size: 12.5, mono: true, color: theme.ink2 });
      Plot.text(ctx, Plot.fitText(ctx, [`skor q·k = Σ cos 3θᵢ = ${fx(score, 3)}: tetap selama m − n = 3`, `skor = ${fx(score, 3)} (tetap, m − n = 3)`], w - 16, { size: 13, weight: 700, theme }), w / 2, h - 44, { theme, align: 'center', size: 13, weight: 700, color: theme.accent });
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    const loop = (now) => {
      if (!running || !visible) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now;
      m += dt * 1.6; draw();
      requestAnimationFrame(loop);
    };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) { last = 0; requestAnimationFrame(loop); } }).observe(el);
    size(); draw();
    if (running) requestAnimationFrame(loop);
  }, { eager: true });

  /* =====================================================================
     Lab 11.1 — Attention tanpa posisi (2D). Embedding 4D ilustratif, W = I, d = 4.
     ===================================================================== */
  const TOK = ['anjing', 'menggigit', 'orang'];
  const EMB = [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]];
  const TH4 = thetas(4, 1e4);
  /** tokens: indeks TOK; mode 'none' | 'sin' | 'rope'; → {A, Y, X} */
  const attnToy = (tokens, mode, causal) => {
    const n = tokens.length, X = tokens.map((t) => EMB[t].slice());
    if (mode === 'sin') X.forEach((x, i) => { const pe = peVec(i, 4, 1e4); for (let j = 0; j < 4; j++) x[j] += pe[j]; });
    const R = mode === 'rope' ? X.map((x, i) => ropeVec(x, i, TH4)) : X;
    const A = [];
    for (let i = 0; i < n; i++) {
      const s = R.map((r, j) => (causal && j > i ? -Infinity : dot(R[i], r) / 2)), mx = Math.max(...s), e = s.map((v) => Math.exp(v - mx)), z = e.reduce((a, b) => a + b, 0);
      A.push(e.map((v) => v / z));
    }
    const Y = A.map((row) => [0, 1, 2, 3].map((j) => row.reduce((acc, a, t) => acc + a * X[t][j], 0)));
    return { A, Y, X };
  };
  const meanRows = (Y) => [0, 1, 2, 3].map((j) => Y.reduce((a, r) => a + r[j], 0) / Y.length);
  VAI.lab('lab-tanpa-posisi', (el) => {
    const { c, r } = kit(el); let st = null;
    const plot = Plot.mount(r('main'), ({ ctx, w, theme }) => {
      if (!st) return;
      const narrow = w < 600, colW = narrow ? w : (w - 24) / 2, colH = 336;
      [['A', st.tA, st.rA, theme.cyan], ['B', st.tB, st.rB, theme.orange]].forEach(([nm, toks, res, col], k) => {
        const ox = narrow ? 0 : k * (colW + 24), oy = narrow ? k * (colH + 14) : 0, labels = toks.map((t) => TOK[t]);
        Plot.text(ctx, `Kalimat ${nm}: ${labels.join(' ')}`, ox + 4, oy + 15, { theme, size: 12.5, weight: 650, color: col });
        const mat = Plot.matrix(ctx, { x0: ox, y0: oy + 26, x1: ox + Math.min(colW, 300), y1: oy + 170 }, res.A, { rowLabels: labels, colLabels: labels, values: true, digits: 2, vmin: 0, vmax: 1, cmap: 'viridis', theme, mask: st.causal ? (i, j) => j > i : null, maxLabel: 10, labelSize: 11 });
        void mat;
        const top = oy + 196, rowH = 34, vmax = 1.7, bw = Math.max(10, Math.min(30, (colW - 110) / 4.6));
        Plot.text(ctx, 'keluaran Y (4 dimensi)', ox + 4, top - 4, { theme, size: 11.5, color: theme.muted });
        toks.forEach((t, i) => {
          const y = top + i * rowH, hl = t === st.tok;
          Plot.text(ctx, TOK[t], ox + 84, y + rowH / 2 + 4, { theme, size: 12, mono: true, align: 'right', color: hl ? theme.ink : theme.ink2, weight: hl ? 700 : 500 });
          res.Y[i].forEach((v, j) => { const hgt = Math.max(1, (v / vmax) * (rowH - 6)); ctx.fillStyle = col; ctx.globalAlpha = hl ? 0.95 : 0.55; ctx.fillRect(ox + 92 + j * (bw + 4), y + rowH - 3 - hgt, bw, hgt); ctx.globalAlpha = 1; });
          if (hl) { ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.6; ctx.strokeRect(ox + 88, y + 1, 4 * (bw + 4) + 4, rowH - 2); const vt = '(' + res.Y[i].map((v) => fx(v, 5)).join('; ') + ')', vt3 = '(' + res.Y[i].map((v) => fx(v, 3)).join('; ') + ')'; Plot.text(ctx, Plot.fitText(ctx, [TOK[t] + ' = ' + vt, vt, vt3], colW - 8, { size: 11.5, mono: true, theme }), ox + 4, top + 3 * rowH + 20, { theme, size: 11.5, mono: true, color: theme.ink }); }
        });
      });
    }, { height: 336 });
    const compute = () => {
      const perm = c('perm').value.split(',').map(Number), tA = [0, 1, 2], tB = perm.map((i) => tA[i]);
      const mode = c('pos').dataset.value || 'none', causal = c('causal').checked, tok = +c('tok').value;
      const rA = attnToy(tA, mode, causal), rB = attnToy(tB, mode, causal);
      const yA = rA.Y[tA.indexOf(tok)], yB = rB.Y[tB.indexOf(tok)], diff = Math.max(...yA.map((v, j) => Math.abs(v - yB[j])));
      const mA = meanRows(rA.Y), mB = meanRows(rB.Y), dMean = Math.max(...mA.map((v, j) => Math.abs(v - mB[j])));
      st = { tA, tB, rA, rB, tok, causal };
      plot.setHeight(plot.w < 600 ? 686 : 336);
      const same = diff < 1e-9;
      r('out').innerHTML = stat(same ? 'ya' : 'tidak', `"${TOK[tok]}" sama persis di A dan B?`, same ? 'good' : 'bad') + stat(diff < 1e-9 ? sci(diff, 2) : nf(diff, 5), `selisih maks "${TOK[tok]}"`, 'acc') + stat(dMean < 1e-9 ? '0' : nf(dMean, 5), 'selisih maks rata-rata Y') + stat({ none: 'tanpa', sin: 'sinusoidal', rope: 'RoPE' }[mode] + (causal ? ' + mask' : ''), 'skema posisi', 'cyan');
    };
    c('acak').addEventListener('click', () => { const opts = Array.from(c('perm').options), cur = c('perm').selectedIndex; let k = cur; while (k === cur) k = Math.floor(Math.random() * opts.length); c('perm').selectedIndex = k; compute(); });
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 11.2 — Gelombang sinusoidal (2D): heatmap PE, kurva dimensi, kernel jarak, bukti pergeseran.
     ===================================================================== */
  VAI.lab('lab-sinusoidal', (el) => {
    const { c, r } = kit(el); let st = null, hover = null, img = null, imgKey = '';
    const parseDims = (s, d) => Array.from(new Set(String(s).split(/[\s,;]+/).map((x) => parseInt(x, 10)).filter((x) => Number.isFinite(x) && x >= 0 && x < d))).slice(0, 6);
    const heatImg = (d, base, L) => {
      const key = `${d}|${base}|${L}`; if (key === imgKey && img) return img;
      const off = document.createElement('canvas'); off.width = d; off.height = L + 1;
      const g = off.getContext('2d'), id = g.createImageData(d, L + 1), lut = Plot.lut('diverge');
      for (let p = 0; p <= L; p++) for (let i = 0; i < d / 2; i++) { const a = p * base ** (-2 * i / d), vs = [Math.sin(a), Math.cos(a)]; for (let j = 0; j < 2; j++) { const u = Math.max(0, Math.min(255, Math.round(((vs[j] + 1) / 2) * 255))), q = (p * d + 2 * i + j) * 4; id.data[q] = lut[3 * u]; id.data[q + 1] = lut[3 * u + 1]; id.data[q + 2] = lut[3 * u + 2]; id.data[q + 3] = 255; } }
      g.putImageData(id, 0, 0); img = off; imgKey = key; return off;
    };
    const heatP = Plot.mount(r('heat'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = { x0: 44, y0: 22, x1: w - 10, y1: Math.round(h * 0.56) }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(heatImg(st.d, st.base, st.L), a.x0, a.y0, a.w, a.h); ctx.restore();
      ctx.strokeStyle = theme.line2; ctx.strokeRect(a.x0 + 0.5, a.y0 + 0.5, a.w, a.h);
      Plot.text(ctx, 'dim 0', a.x0, a.y1 + 12, { theme, size: 10.5, mono: true });
      Plot.text(ctx, `dim ${st.d - 1} →`, a.x1, a.y1 + 12, { theme, size: 10.5, mono: true, align: 'right' });
      Plot.text(ctx, 'pos 0', a.x0 - 4, a.y0 + 10, { theme, size: 10.5, mono: true, align: 'right' });
      Plot.text(ctx, String(st.L), a.x0 - 4, a.y1, { theme, size: 10.5, mono: true, align: 'right' });
      st.dims.forEach((dm, k) => { const x = a.x0 + ((dm + 0.5) / st.d) * a.w; ctx.strokeStyle = Plot.palette(theme)[k % 6]; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y1); ctx.stroke(); ctx.setLineDash([]); });
      if (hover != null) { const i = Math.floor(hover / 2), lam = TAU / st.base ** (-2 * i / st.d); Plot.text(ctx, `dimensi ${hover} (pasangan ${i}, ${hover % 2 ? 'cos' : 'sin'}) · λ = ${nf(lam, lam < 100 ? 2 : 0)} token`, a.x0, 13, { theme, size: 11.5, color: theme.ink, weight: 600 }); }
      else Plot.text(ctx, `PE (posisi 0…${st.L} × ${st.d} dimensi)`, a.x0, 13, { theme, size: 11.5, color: theme.ink2, weight: 600 });
      // kurva dimensi terpilih
      const lgItems = st.dims.map((dm, k) => ({ label: `dim ${dm}`, color: Plot.palette(theme)[k % 6] })), nRows = lgItems.length ? Plot.legendRows(ctx, lgItems, w - 54, theme).length : 0;
      const b = { x0: 44, y0: a.y1 + 40 + 16 * nRows, x1: w - 10, y1: h - 38 }; b.w = b.x1 - b.x0; b.h = b.y1 - b.y0;
      const { sx, sy } = Plot.axes(ctx, b, { x: [0, st.L], y: [-1.1, 1.1], yticks: [-1, 0, 1], theme, xlabel: 'posisi' });
      const pal = Plot.palette(theme), items = [];
      st.dims.forEach((dm, k) => {
        const i = Math.floor(dm / 2), wv = st.base ** (-2 * i / st.d), n = Math.min(1200, st.L * 6), xs = [], ys = [];
        for (let s = 0; s <= n; s++) { const p = (s / n) * st.L; xs.push(p); ys.push(dm % 2 ? Math.cos(p * wv) : Math.sin(p * wv)); }
        Plot.line(ctx, xs, ys, sx, sy, { color: pal[k % 6], width: 1.6, clip: b });
        items.push({ label: `dim ${dm}`, color: pal[k % 6] });
      });
      if (items.length) Plot.legendWrap(ctx, items, b.x0, a.y1 + 34, w - 54, theme);
    }, { height: 420 });
    const kerP = Plot.mount(r('ker'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = { x0: 46, y0: 26, x1: w - 12, y1: Math.round(h * 0.47) }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      const X = Math.max(st.L, st.k), { sx, sy } = Plot.axes(ctx, a, { x: [0, X], y: [-0.4, 1.05], theme, xlabel: 'jarak k' });
      Plot.line(ctx, st.kx, st.ky, sx, sy, { color: theme.accent, width: 1.8, clip: a });
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0, sy(0)); ctx.lineTo(a.x1, sy(0)); ctx.stroke();
      Plot.vline(ctx, a, sx(st.k), theme.cyan, [4, 3]); Plot.dot(ctx, sx(st.k), sy(st.K), 4, theme.cyan);
      if (st.lmax) Plot.dot(ctx, sx(st.lmax), sy(st.kernelAt(st.lmax)), 3.5, theme.yellow);
      Plot.text(ctx, `K(k) = Σ cos(k·ωᵢ) / (d/2) · K(${st.k}) = ${fx(st.K, 4)}`, a.x0, 14, { theme, size: 11.5, color: theme.ink2, weight: 600 });
      // bukti pergeseran: 8 dimensi pertama
      const n = Math.min(8, st.d), b = { x0: 46, y0: a.y1 + 84, x1: w - 12, y1: h - 30 }; b.w = b.x1 - b.x0; b.h = b.y1 - b.y0;
      Plot.text(ctx, `M_k·PE(p) vs PE(p+k), p = ${st.p}, k = ${st.k}`, b.x0, b.y0 - 30, { theme, size: 11.5, color: theme.ink2, weight: 600 });
      Plot.legend(ctx, [{ label: 'M_k·PE(p)', color: theme.cyan, mark: 'box' }, { label: 'PE(p+k)', color: theme.orange, mark: 'box' }], b.x0, b.y0 - 8, theme);
      const y0 = b.y0 + b.h / 2, gw = b.w / n, bw = Math.max(3, gw * 0.32);
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(b.x0, y0); ctx.lineTo(b.x1, y0); ctx.stroke();
      for (let j = 0; j < n; j++) {
        const x = b.x0 + j * gw + gw / 2, v1 = st.shifted[j], v2 = st.target[j], s = (b.h / 2) * 0.92;
        ctx.fillStyle = theme.cyan; ctx.fillRect(x - bw - 1, Math.min(y0, y0 - v1 * s), bw, Math.abs(v1 * s));
        ctx.fillStyle = theme.orange; ctx.fillRect(x + 1, Math.min(y0, y0 - v2 * s), bw, Math.abs(v2 * s));
        Plot.text(ctx, String(j), x, b.y1 + 14, { theme, size: 10.5, mono: true, align: 'center' });
      }
    }, { height: 420 });
    r('heat').addEventListener('mousemove', (e) => { if (!st) return; const p = heatP.pos(e), x0 = 44, x1 = heatP.w - 10, y1 = Math.round(heatP.h * 0.56); const dm = p.x >= x0 && p.x <= x1 && p.y >= 22 && p.y <= y1 ? Math.min(st.d - 1, Math.floor(((p.x - x0) / (x1 - x0)) * st.d)) : null; if (dm !== hover) { hover = dm; heatP.redraw(); } });
    r('heat').addEventListener('mouseleave', () => { hover = null; heatP.redraw(); });
    const compute = () => {
      const d = +c('d').value, base = 10 ** +c('base').value, L = +c('L').value, p = +c('p').value, k = +c('k').value, dims = parseDims(c('dims').value, d);
      const X = Math.max(L, k), kx = [], ky = [], N = Math.min(2000, X * 4);
      for (let s = 0; s <= N; s++) { const kk = (s / N) * X; kx.push(kk); ky.push(kernel(kk, d, base) / (d / 2)); }
      const kernelAt = (kk) => kernel(kk, d, base) / (d / 2);
      let lmax = null; for (let kk = 1; kk < 4096; kk++) { if (kernelAt(kk) > kernelAt(kk - 1) && kernelAt(kk) >= kernelAt(kk + 1)) { lmax = kk; break; } }
      const pe = peVec(p, d, base), tgt = peVec(p + k, d, base), shifted = new Float64Array(d);
      for (let i = 0; i < d / 2; i++) { const wv = base ** (-2 * i / d), cs = Math.cos(k * wv), sn = Math.sin(k * wv); shifted[2 * i] = cs * pe[2 * i] + sn * pe[2 * i + 1]; shifted[2 * i + 1] = -sn * pe[2 * i] + cs * pe[2 * i + 1]; }
      let err = 0; for (let j = 0; j < d; j++) err = Math.max(err, Math.abs(shifted[j] - tgt[j]));
      st = { d, base, L, p, k, dims, kx, ky, K: kernelAt(k), kernelAt, lmax, shifted, target: tgt, err };
      heatP.redraw(); kerP.redraw();
      const lam0 = TAU, lamN = TAU / base ** (-(d - 2) / d);
      r('out').innerHTML = stat(nf(lam0, 2) + ' / ' + nf(lamN, lamN < 100 ? 2 : 0), `λ₀ / λ_${d / 2 - 1} (token)`, 'cyan') + stat(fx(st.K, 4), `K(${k}) ternormalisasi`, 'acc') + stat(sci(err, 1), 'galat |M_k·PE(p) − PE(p+k)|') + stat(lmax == null ? '–' : `k = ${lmax}`, 'maksimum lokal pertama K(k)');
    };
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 11.3 — RoPE: memutar vektor (3D). Tiap bidang = satu baris; sumbu x = posisi; heliks = jejak ujung q.
     ===================================================================== */
  const V6 = { u: [1, 0, 1, 0, 1, 0], q: [0.6, 0.8, 1, 0, 0, 1], k: [1, 0, 0.6, 0.8, 0, 1] };
  const ropeMode = (mode, base) => {
    if (mode === 'm260k') return { th: thetas(8, 1e4), idx: [0, 1, 2, 3], D: 8, ext: true };
    if (mode === 'nyata') return { th: [0, 32, 63].map((i) => base ** (-2 * i / 128)), idx: [0, 32, 63], D: 128, ext: false };
    return { th: thetas(6, 1e4), idx: [0, 1, 2], D: 6, ext: false };
  };
  const ropeVecs = (vec, ext) => { const q = vec === 'u' ? V6.u.slice() : V6.q.slice(), k = vec === 'u' ? V6.u.slice() : V6.k.slice(); if (ext) { q.push(1, 0); k.push(1, 0); } return { q, k }; };
  const ropeScore = (q, k, m, n, th) => ropeContrib(q, k, m, n, th).reduce((a, b) => a + b, 0);
  VAI.lab('lab-rope-3d', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: 380, camera: [4, 3.2, 9], grid: false, help: 'Seret: putar · Scroll: zoom · Arahkan ke panah: nilai' });
    let st = null, lastFitKey = '', timer = 0, visible = true;
    const dial = Plot.mount(r('dial'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const n = st.th.length, cw = w / n, R = Math.max(22, Math.min(cw * 0.3, (h - 80) / 2)), cy = 30 + R;
      st.th.forEach((t, i) => {
        const cx = cw * i + cw / 2, zq = st.q.slice(2 * i, 2 * i + 2), zk = st.k.slice(2 * i, 2 * i + 2);
        const aq = Math.atan2(zq[1], zq[0]) + ang(st.m, t), ak = Math.atan2(zk[1], zk[0]) + ang(st.n, t), rq = Math.hypot(...zq), rk = Math.hypot(...zk);
        Plot.text(ctx, Plot.fitText(ctx, [`pasangan ${st.idx[i]} · θ = ${sci(t, 2)}`, `θ = ${sci(t, 2)}`], cw - 6, { size: 11.5, theme }), cx, 14, { theme, align: 'center', size: 11.5, weight: 650, color: theme.ink2 });
        ctx.strokeStyle = theme.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, R, 0, TAU); ctx.stroke();
        let a0 = -aq, a1 = -ak; ctx.strokeStyle = theme.accent; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.arc(cx, cy, R * 0.38, a0, a1, ((a1 - a0) % TAU + TAU) % TAU > Math.PI); ctx.stroke();
        if (rk > 0) Plot.arrow(ctx, cx, cy, cx + R * 0.9 * (rk / 1.1) * Math.cos(ak), cy - R * 0.9 * (rk / 1.1) * Math.sin(ak), theme.orange, 7, 2.4);
        if (rq > 0) Plot.arrow(ctx, cx, cy, cx + R * 0.9 * (rq / 1.1) * Math.cos(aq), cy - R * 0.9 * (rq / 1.1) * Math.sin(aq), theme.cyan, 7, 2.4);
        const lam = TAU / t;
        Plot.text(ctx, Plot.fitText(ctx, [`λ = ${nf(lam, lam < 100 ? 2 : 0)} token`, `λ ${nf(lam, 0)}`], cw - 6, { size: 11, mono: true, theme }), cx, cy + R + 16, { theme, align: 'center', size: 11, mono: true });
        Plot.text(ctx, Plot.fitText(ctx, [`kontribusi ${fx(st.contrib[i], 4)}`, fx(st.contrib[i], 4)], cw - 6, { size: 11, mono: true, theme }), cx, cy + R + 32, { theme, align: 'center', size: 11, mono: true, color: theme.ink });
      });
    }, { height: 210 });
    const build = (refit) => {
      if (!v) return;
      v.clear();
      const { th, q, k, m, n, P } = st, nP = th.length, Peff = Math.max(P, m, n) + 2, X = 8, sx = X / Peff, gy = 1.45, R0 = 0.55;
      const yOf = (i) => (nP - 1 - i) * gy;
      th.forEach((t, i) => {
        const y = yOf(i), zq = [q[2 * i], q[2 * i + 1]], zk = [k[2 * i], k[2 * i + 1]], rq = Math.hypot(...zq) / 1.1 * R0 * 1.4, rk = Math.hypot(...zk) / 1.1 * R0 * 1.4, pq = Math.atan2(zq[1], zq[0]), pk = Math.atan2(zk[1], zk[0]);
        v.line([[0, y, 0], [X, y, 0]], { color: '--line-2', opacity: 0.9 });
        if (rq > 0) { const N = Math.min(4000, Math.max(200, Math.ceil(Peff * Math.min(8, Math.max(1, t * 8))))), pts = []; for (let s = 0; s <= N; s++) { const p = (s / N) * Peff, a = pq + ang(p, t); pts.push([p * sx, y + rq * Math.sin(a), rq * Math.cos(a)]); } v.line(pts, { color: '--cyan', opacity: 0.45 }); }
        [[m, rq, pq, '--cyan', 'q'], [n, rk, pk, '--orange', 'k']].forEach(([pos, rr, ph, col, nm]) => {
          const x = pos * sx, ring = []; for (let s = 0; s <= 48; s++) { const a = (s / 48) * TAU; ring.push([x, y + R0 * 1.4 * Math.sin(a), R0 * 1.4 * Math.cos(a)]); }
          v.line(ring, { color: '--muted', opacity: 0.55 });
          if (rr > 0) { const a = ph + ang(pos, t); v.arrow([x, y, 0], [x, y + rr * Math.sin(a), rr * Math.cos(a)], { color: col }); v.sphere({ r: 0.06, pos: [x, y + rr * Math.sin(a), rr * Math.cos(a)], color: col, tip: `<b>${nm} di posisi ${pos}</b><br>bidang ${st.idx[i]}: sudut ${fx(((ph + ang(pos, t)) % TAU + TAU) % TAU, 3)} rad` }); }
        });
        v.label(`θ = ${sci(t, 2)}`, [0.15, y + R0 * 1.4 + 0.22, 0], { cls: 'plain small' });
      });
      v.label('posisi →', [X - 0.5, yOf(nP - 1) - R0 * 1.4 - 0.2, 0], { cls: 'plain small' });
      if (refit) { v.fit(null, 1.04, [0.1, 0.18, 1]); }
    };
    const compute = (opts = {}) => {
      const mode = c('mode').value, base = +c('base').value, cfg = ropeMode(mode, base), { q, k } = ropeVecs(c('vec').value, cfg.ext);
      c('base').closest('.ctrl').style.display = mode === 'nyata' ? '' : 'none';
      const m = +c('m').value, n = +c('n').value, P = +c('P').value;
      const contrib = ropeContrib(q, k, m, n, cfg.th), score = contrib.reduce((a, b) => a + b, 0);
      st = Object.assign({}, cfg, { q, k, m, n, P, contrib, score });
      const fitKey = `${mode}|${base}|${P}|${Math.max(P, m, n) > P}`;
      build(fitKey !== lastFitKey); lastFitKey = fitKey;
      { const cw = dial.w / cfg.th.length, R = Math.max(22, Math.min(cw * 0.3, 65)), hh = Math.round(2 * R + 82); if (Math.abs(hh - dial.h) > 2) dial.setHeight(hh); else dial.redraw(); }
      const t0 = cfg.th[0], tL = cfg.th[cfg.th.length - 1];
      r('out').innerHTML = stat(fx(score, 6), 'skor q_m·k_n', 'acc') + stat(String(m - n).replace('-', '−'), 'selisih m − n (yang menentukan skor)', 'cyan') + stat(nf((m * t0) / TAU, 2) + ' / ' + nf((m * tL) / TAU, 3), 'putaran bidang pertama / terakhir di posisi m') + stat(nf(TAU / tL, TAU / tL < 100 ? 2 : 0), 'λ bidang paling lambat (token)');
    };
    c('geser').addEventListener('click', () => { const d = +c('dlt').value, m = +c('m').value + d, n = +c('n').value + d; if (Math.max(m, n) > 2000) { VAI.toast('Batas slider 2000: kurangi Δ atau klik Ulangi'); return; } c('m').value = m; c('n').value = n; VAI.refreshControls(el); compute(); });
    c('reset').addEventListener('click', () => { c('m').value = 10; c('n').value = 0; VAI.refreshControls(el); compute(); });
    const tick = () => { if (!c('anim').checked || !visible) { timer = 0; return; } let m = +c('m').value + 1, n = +c('n').value + 1; if (Math.max(m, n) > 2000) { const d = m - n; m = Math.max(0, d); n = Math.max(0, -d); } c('m').value = m; c('n').value = n; VAI.refreshControls(el); compute(); timer = setTimeout(tick, 140); };
    c('anim').addEventListener('change', () => { if (c('anim').checked && !timer) tick(); });
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && c('anim').checked && !timer) tick(); }).observe(el);
    const thr = VAI.rafThrottle(() => compute());
    el.addEventListener('input', (e) => { if (e.target.type === 'range') thr(); });
    el.addEventListener('change', (e) => { if (e.target !== c('anim')) compute(); });
    compute();
  });
  VAI.m11._more3 = () => {
    const row = (name, got, exp, tol) => ({ lab: 'lab-rope-3d', name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const mn = ropeMode('mainan', 1e4), u = ropeVecs('u', false), q2 = ropeVecs('q2', false), r260 = ropeMode('m260k', 1e4), u8 = ropeVecs('u', true);
    const d4q = [1, 0, 0.5, -0.5], d4k = [0, 1, 1, 0];
    return [
      row('mainan u (1,0) = 2,539223', ropeScore(u.q, u.k, 1, 0, mn.th), 2.539223, 1e-6),
      row('mainan u (100,0) = 1,768460', ropeScore(u.q, u.k, 100, 0, mn.th), 1.76846, 1e-6),
      row('mainan u (110,10) = (100,0): geser keduanya', ropeScore(u.q, u.k, 110, 10, mn.th), 1.76846, 1e-6),
      row('mainan u (1000,0) = −0,748348', ropeScore(u.q, u.k, 1000, 0, mn.th), -0.748348, 1e-6),
      row('q2/k2 (5,3) = 0,694440', ropeScore(q2.q, q2.k, 5, 3, mn.th), 0.69444, 1e-6),
      row('q2/k2 (3,5) = 2,000998 (arah penting)', ropeScore(q2.q, q2.k, 3, 5, mn.th), 2.000998, 1e-6),
      row('260K u (10,0) = 1,696185', ropeScore(u8.q, u8.k, 10, 0, r260.th), 1.696185, 1e-6),
      row('nyata base 1e4 Δ=1000 = 0,716647', ropeScore(u.q, u.k, 1000, 0, ropeMode('nyata', 1e4).th), 0.716647, 1e-6),
      row('nyata base 5e5 Δ=100000 = −1,028114', ropeScore(u.q, u.k, 100000, 0, ropeMode('nyata', 5e5).th), -1.028114, 1e-6),
      row('d=4: dot(rope(q,103), rope(k,102)) = 1,346446', dot(ropeVec(d4q, 103, TH4), ropeVec(d4k, 102, TH4)), 1.346446, 1e-6),
      row('d=4: (2,5) = 0,343657', dot(ropeVec(d4q, 2, TH4), ropeVec(d4k, 5, TH4)), 0.343657, 1e-6),
    ];
  };

  /* =====================================================================
     Lab 11.4 — Melampaui panjang training (2D, kalkulator): sudut baru per pasangan, θ'/θ per metode, ramp YaRN.
     ===================================================================== */
  /** θ' efektif per pasangan. o: {alpha, beta, ramp: 'kode'|'paper', truncate, lowFF, highFF, Lorig} */
  const freqEff = (method, D, base, L, s, o = {}) => {
    const th = thetas(D, base);
    if (method === 'none' || s <= 1) return th.slice();
    if (method === 'pi') return th.map((t) => t / s);
    if (method === 'ntk') return thetas(D, base * s ** (D / (D - 2)));
    if (method === 'yarn') return th.map((t, i) => { const g = yarnGamma(D, base, L, o)[i]; return (1 - g) * (t / s) + g * t; });
    const lo = o.lowFF || 1, hi = o.highFF || 4, Lo = o.Lorig || L;
    return th.map((t) => { const w = TAU / t; if (w < Lo / hi) return t; if (w > Lo / lo) return t / s; const sm = (Lo / w - lo) / (hi - lo); return (1 - sm) * (t / s) + sm * t; });
  };
  /** γ per pasangan: 1 = biarkan, 0 = interpolasi penuh. ramp 'paper' atas r = L/λ; 'kode' atas indeks (transformers) */
  const yarnGamma = (D, base, L, o = {}) => {
    const a = o.alpha || 1, b = o.beta || 32, th = thetas(D, base);
    if (o.ramp === 'paper') return th.map((t) => { const r = L / (TAU / t); return r < a ? 0 : r > b ? 1 : (r - a) / (b - a); });
    const cd = (nr) => (D * Math.log(L / (nr * TAU))) / (2 * Math.log(base));
    let lo = cd(b), hi = cd(a);
    if (o.truncate !== false) { lo = Math.floor(lo); hi = Math.ceil(hi); }
    lo = Math.max(lo, 0); hi = Math.min(hi, D - 1); if (lo === hi) hi += 0.001;
    return th.map((_, i) => 1 - Math.min(1, Math.max(0, (i - lo) / (hi - lo))));
  };
  const sudutBaru = (th, the, L, k) => th.reduce((acc, t, i) => acc + (k * L * the[i] > L * t * (1 + 1e-12) && L * t < TAU ? 1 : 0), 0);
  VAI.lab('lab-ekstrapolasi', (el) => {
    const { c, r } = kit(el); let st = null;
    const MET = ['none', 'pi', 'ntk', 'yarn', 'llama3'], NAMA = { none: 'tanpa', pi: 'PI', ntk: 'NTK-aware', yarn: 'YaRN', llama3: 'llama3' };
    const colOf = (t) => ({ none: t.ink2, pi: t.yellow, ntk: t.cyan, yarn: t.accent, llama3: t.green });
    const turnP = Plot.mount(r('turn'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 56, r: 12, t: 34, b: 34 }), n = st.th.length;
      const { sx, sy } = Plot.axes(ctx, a, { x: [-0.5, n - 0.5], y: [1e-4, 1e4], ylog: true, theme, xlabel: 'pasangan i', ylabel: 'putaran', xticks: n === 64 ? [0, 16, 32, 48, 63] : [0, 8, 16, 24, 31] });
      const bw = Math.max(1.5, (a.w / n) * 0.42), y0 = a.y1;
      for (let i = 0; i < n; i++) {
        const seen = (st.L * st.th[i]) / TAU, nw = (st.k * st.L * st.the[i]) / TAU, x = sx(i), bad = st.k * st.L * st.the[i] > st.L * st.th[i] * (1 + 1e-12) && st.L * st.th[i] < TAU;
        ctx.fillStyle = theme.line2; ctx.fillRect(x - bw - 0.5, Math.min(y0, sy(Math.max(1e-4, seen))), bw, Math.max(1, y0 - sy(Math.max(1e-4, seen))));
        ctx.fillStyle = bad ? theme.red : theme.cyan; ctx.globalAlpha = 0.9; ctx.fillRect(x + 0.5, Math.min(y0, sy(Math.max(1e-4, nw))), bw, Math.max(1, y0 - sy(Math.max(1e-4, nw)))); ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = theme.ink2; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(a.x0, sy(1)); ctx.lineTo(a.x1, sy(1)); ctx.stroke(); ctx.setLineDash([]);
      Plot.text(ctx, '1 putaran penuh', a.x1 - 4, sy(1) - 4, { theme, size: 10.5, align: 'right' });
      if (st.first != null) { Plot.vline(ctx, a, sx(st.first - 0.5), theme.red, [4, 3]); Plot.text(ctx, `λ > L mulai i = ${st.first}`, sx(st.first - 0.5) - 4, a.y0 + 12, { theme, size: 10.5, align: 'right', color: theme.red }); }
      Plot.legendWrap(ctx, [{ label: `training (L = ${st.L})`, color: theme.line2, mark: 'box' }, { label: `diuji di ${st.k}·L`, color: theme.cyan, mark: 'box' }, { label: 'sudut baru', color: theme.red, mark: 'box' }], a.x0, 16, a.w, theme);
    }, { height: 280 });
    const ratioP = Plot.mount(r('ratio'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const n = st.th.length, a = { x0: 56, y0: 30, x1: w - 12, y1: Math.round(h * 0.58) }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      const ymin = Math.min(0.5, 1 / (2 * Math.max(2, st.s)));
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, n - 1], y: [ymin, 1.2], ylog: true, yticks: [1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625].filter((t) => t >= ymin), yfmt: (t) => (t === 1 ? '1' : '1/' + Math.round(1 / t)), theme, ylabel: "θ'/θ", xticks: n === 64 ? [0, 16, 32, 48, 63] : [0, 8, 16, 24, 31] });
      const items = [];
      MET.forEach((m) => { const ys = st.all[m].map((v, i) => v / st.th[i]); Plot.line(ctx, null, ys, sx, sy, { color: colOf(theme)[m], width: m === st.met ? 3 : 1.3, alpha: m === st.met ? 1 : 0.55, dash: m === 'ntk' ? [6, 4] : m === 'llama3' ? [2, 3] : null, clip: a }); items.push({ label: NAMA[m], color: colOf(theme)[m], dash: m === 'ntk' ? [6, 4] : m === 'llama3' ? [2, 3] : null }); });
      Plot.legendWrap(ctx, items, a.x0, 16, a.w, theme);
      const b = { x0: 56, y0: a.y1 + 40, x1: w - 12, y1: h - 40 }; b.w = b.x1 - b.x0; b.h = b.y1 - b.y0;
      const ax2 = Plot.axes(ctx, b, { x: [0, n - 1], y: [0, 1.05], yticks: [0, 0.5, 1], theme, xlabel: 'pasangan i', xticks: n === 64 ? [0, 16, 32, 48, 63] : [0, 8, 16, 24, 31] });
      Plot.line(ctx, null, st.gPaper, ax2.sx, ax2.sy, { color: theme.violet, width: 2, dash: [5, 3], clip: b });
      Plot.line(ctx, null, st.gKode, ax2.sx, ax2.sy, { color: theme.accent, width: 2.2, clip: b });
      Plot.legend(ctx, [{ label: 'γ kode', color: theme.accent }, { label: 'γ paper', color: theme.violet, dash: [5, 3] }], b.x0 + 6, b.y0 - 8, theme);
    }, { height: 380 });
    const compute = () => {
      const met = c('met').dataset.value || 'none', k = +c('k').value, s = c('s').value === 'auto' ? k : +c('s').value, D = +c('D').value, base = +c('base').value, L = +c('L').value;
      const yo = { alpha: +c('alpha').value, beta: +c('beta').value, ramp: c('ramp').value, truncate: true };
      ['yarn-a', 'yarn-b', 'yarn-r'].forEach((nm) => { r(nm).style.display = met === 'yarn' ? '' : 'none'; });
      const th = thetas(D, base), all = {}; MET.forEach((m) => { all[m] = freqEff(m, D, base, L, s, yo); });
      const the = all[met], first = th.findIndex((t) => TAU / t > L), nb = sudutBaru(th, the, L, k);
      st = { met, k, s, D, base, L, th, the, all, first: first < 0 ? null : first, gPaper: yarnGamma(D, base, L, Object.assign({}, yo, { ramp: 'paper' })), gKode: yarnGamma(D, base, L, Object.assign({}, yo, { ramp: 'kode' })) };
      turnP.redraw(); ratioP.redraw();
      let info = '';
      if (met === 'ntk') info = stat(nf(base * s ** (D / (D - 2)), 1), "base baru b'", 'cyan');
      else if (met === 'yarn') info = stat(fx(0.1 * Math.log(s) + 1, 4), 'suhu √(1/t) pada cos/sin', 'cyan');
      else if (met === 'pi') info = stat(fx(1 / s, 4), "θ'/θ untuk semua pasangan", 'cyan');
      else if (met === 'llama3') { const rr = the.map((v, i) => v / th[i]); const keep = rr.filter((v) => v === 1).length, div = rr.filter((v) => Math.abs(v - 1 / s) < 1e-12).length; info = stat(`${keep} / ${div} / ${th.length - keep - div}`, 'zona: tetap / dibagi s / dihaluskan', 'cyan'); }
      else info = stat(nf(k * L, 0), 'panjang uji (token)', 'cyan');
      r('out').innerHTML = stat(String(nb), 'pasangan dengan sudut baru', nb ? 'bad' : 'good') + stat(first < 0 ? '–' : `i = ${first}`, 'pasangan pertama dengan λ > L') + stat(nf(TAU / th[th.length - 1], 0), 'λ terpanjang (token)') + info;
    };
    el.addEventListener('change', compute);
    el.addEventListener('input', VAI.debounce(compute, 30));
    compute();
  });
  VAI.m11._more4 = () => {
    const row = (name, got, exp, tol) => ({ lab: 'lab-ekstrapolasi', name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const th = thetas(128, 1e4), cnt = (m, k) => sudutBaru(th, freqEff(m, 128, 1e4, 4096, k), 4096, k);
    const yg = { alpha: 1, beta: 32, ramp: 'kode', truncate: false }, ty = freqEff('yarn', 64, 150000, 4096, 32, yg);
    const l3 = freqEff('llama3', 128, 5e5, 8192, 8, { lowFF: 1, highFF: 4, Lorig: 8192 }), t3 = thetas(128, 5e5), r3 = l3.map((v, i) => v / t3[i]);
    return [
      row('tanpa skala ×2: 18 pasangan sudut baru', cnt('none', 2), 18, 0), row('tanpa skala ×8: 18', cnt('none', 8), 18, 0),
      row('PI ×4 (s = 4): 0', cnt('pi', 4), 0, 0), row('NTK ×4 (s = 4): 17', cnt('ntk', 4), 17, 0), row('NTK ×8: 17', cnt('ntk', 8), 17, 0),
      row("NTK s = 8: b' = 82.684,6226", 1e4 * 8 ** (128 / 126), 82684.6226, 1e-3),
      row("YaRN gpt-oss (kode, truncate false): θ'₁ = 0,6890443", ty[1], 0.6890443, 1e-7), row("YaRN gpt-oss: θ'₃₁ = 3,0235·10⁻⁷", ty[31], 3.0235e-7, 1e-11),
      row('YaRN γ paper pasangan 12 = 0,2086', yarnGamma(64, 150000, 4096, { ramp: 'paper' })[12], 0.2086, 1e-4), row('YaRN γ kode pasangan 12 = 0,5801', yarnGamma(64, 150000, 4096, yg)[12], 0.5801, 1e-4),
      row('suhu YaRN s = 32 = 1,3465736', 0.1 * Math.log(32) + 1, 1.3465736, 1e-7),
      row('llama3 Llama 3.1: 29 tetap', r3.filter((v) => v === 1).length, 29, 0), row('llama3 Llama 3.1: 29 dibagi 8', r3.filter((v) => Math.abs(v - 1 / 8) < 1e-12).length, 29, 0),
    ];
  };

  /* =====================================================================
     Lab 11.5 — Embedding posisi GPT-2 sungguhan (3D, aset nyata gpt2-wpe).
     ===================================================================== */
  const bytes = (b64) => { const bin = atob(b64), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; };
  let WPE = null;
  const wpe = () => {
    if (WPE) return WPE;
    const A = (VAI.assets || {})['gpt2-wpe']; if (!A) return null;
    const cos = new Int8Array(bytes(A.cos.b64).buffer), anc = new Int16Array(bytes(A.anchors.b64).buffer), comps = new Float32Array(bytes(A.sin.comps.b64).buffer);
    const ai = new Map(A.anchors.pos.map((p, k) => [p, k]));
    /** cosine GPT-2 antara posisi a dan b: baris jangkar int16 bila ada, selain itu kisi 256 × 256 int8 (tiap 4 posisi) */
    const cosAt = (a, b) => { if (ai.has(a)) return { v: anc[ai.get(a) * 1024 + b] / 32767, exact: true }; if (ai.has(b)) return { v: anc[ai.get(b) * 1024 + a] / 32767, exact: true }; const ia = Math.min(255, Math.round(a / 4)), ib = Math.min(255, Math.round(b / 4)); return { v: cos[ia * 256 + ib] / 127, exact: a % 4 === 0 && b % 4 === 0 }; };
    // PE sinusoidal d = 768 diproyeksikan ke 3 komponen PCA yang disimpan (dihitung di browser)
    const d = 768, N = 1024, mean = new Float64Array(d), P = new Float64Array(N * d);
    for (let p = 0; p < N; p++) for (let i = 0; i < d / 2; i++) { const a = p * 1e4 ** (-2 * i / d); P[p * d + 2 * i] = Math.sin(a); P[p * d + 2 * i + 1] = Math.cos(a); }
    for (let p = 0; p < N; p++) for (let j = 0; j < d; j++) mean[j] += P[p * d + j] / N;
    let tot = 0; const sinXYZ = new Float64Array(N * 3), varC = [0, 0, 0];
    for (let p = 0; p < N; p++) for (let j = 0; j < d; j++) { const x = P[p * d + j] - mean[j]; tot += x * x; for (let t = 0; t < 3; t++) sinXYZ[p * 3 + t] += x * comps[t * d + j]; }
    for (let p = 0; p < N; p++) for (let t = 0; t < 3; t++) varC[t] += sinXYZ[p * 3 + t] ** 2;
    const signs = (xyz, t) => { let s = 0; for (let p = 1; p < N; p++) if (Math.sign(xyz[p * 3 + t]) !== Math.sign(xyz[(p - 1) * 3 + t]) && xyz[p * 3 + t] !== 0) s++; return s; };
    const gXYZ = Float64Array.from(A.pca3), norms = A.norms.slice(), sorted = norms.slice().sort((x, y) => x - y);
    WPE = { A, cosAt, gXYZ, sinXYZ, sinEvr3: varC.map((v) => v / tot), norms, median: (sorted[511] + sorted[512]) / 2, signs, gSigns: [0, 1, 2].map((t) => signs(gXYZ, t)), sSigns: [0, 1, 2].map((t) => signs(sinXYZ, t)) };
    return WPE;
  };
  VAI.lab('lab-gpt2-posisi-nyata', (el) => {
    const { c, r } = kit(el), W = wpe();
    if (!W) { r('out').innerHTML = stat('–', 'aset gpt2-wpe tidak termuat'); return; }
    const v = V3.create(el.querySelector('.v3-host'), { height: 400, camera: [4, 3, 5], grid: false, help: 'Seret: putar · Scroll: zoom · Klik titik: jadikan jangkar' });
    let st = { src: 'gpt2', anchor: 100, sel: null }, lastSrc = '', hoverQ = null;
    const cosP = Plot.mount(r('cos'), ({ ctx, w, h, theme }) => {
      const narrow = w < 560, aw = narrow ? w : w * 0.62;
      const a = { x0: 44, y0: 28, x1: aw - 10, y1: narrow ? 210 : h - 32 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1023], y: [-1, 1], yticks: [-1, -0.5, 0, 0.5, 1], theme, xlabel: 'posisi', xticks: [0, 256, 512, 768, 1023] });
      const p = st.sel != null ? st.sel : st.anchor, xs = [], ys = [];
      if (st.src === 'sin') { for (let q = 0; q < 1024; q++) { xs.push(q); ys.push(kernel(q - p, 768, 1e4) / 384); } }
      else if (W.A.anchors.pos.includes(p)) { for (let q = 0; q < 1024; q++) { xs.push(q); ys.push(W.cosAt(p, q).v); } }
      else { for (let q = 0; q < 1024; q += 4) { xs.push(q); ys.push(W.cosAt(p, q).v); } }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.accent, width: 1.6, clip: a });
      Plot.vline(ctx, a, sx(p), theme.cyan, [4, 3]);
      if (hoverQ != null) { let bi = 0; xs.forEach((x, i) => { if (Math.abs(x - hoverQ) < Math.abs(xs[bi] - hoverQ)) bi = i; }); Plot.dot(ctx, sx(xs[bi]), sy(ys[bi]), 4, theme.yellow); Plot.text(ctx, `cos(${p}, ${xs[bi]}) = ${fx(ys[bi], 3)}`, a.x1, a.y0 + 12, { theme, size: 11.5, mono: true, align: 'right', color: theme.ink }); }
      Plot.text(ctx, Plot.fitText(ctx, [`cos(posisi ${p}, ·) ${st.src === 'sin' ? 'sinusoidal d = 768' : W.A.anchors.pos.includes(p) ? 'GPT-2, baris penuh' : 'GPT-2, resolusi tiap 4 posisi'}`, `cos(${p}, ·)`], a.w, { size: 11.5, theme }), a.x0, 14, { theme, size: 11.5, weight: 600, color: theme.ink2 });
      // batang varians PC1–PC10
      const evr = st.src === 'sin' ? W.A.sin.evr : W.A.evr, b = narrow ? { x0: 44, y0: 274, x1: w - 10, y1: h - 36 } : { x0: aw + 30, y0: 28, x1: w - 8, y1: h - 32 }; b.w = b.x1 - b.x0; b.h = b.y1 - b.y0;
      const yb = Plot.axes(ctx, b, { x: [0.5, 10.5], y: [0, 0.4], yticks: [0, 0.2, 0.4], xticks: [1, 5, 10], theme, xlabel: 'PC', yfmt: (q) => Math.round(q * 100) + '%' });
      evr.forEach((e, i) => { const x = yb.sx(i + 1), bw = (b.w / 10) * 0.6; ctx.fillStyle = i < 3 ? theme.cyan : theme.line2; ctx.fillRect(x - bw / 2, yb.sy(e), bw, b.y1 - yb.sy(e)); });
      Plot.text(ctx, `3 PC = ${nf((evr[0] + evr[1] + evr[2]) * 100, 2)}%`, b.x1, b.y0 + 10, { theme, size: 11.5, align: 'right', color: theme.ink, weight: 650 });
      Plot.text(ctx, 'varians dijelaskan', b.x0, narrow ? b.y0 - 12 : 14, { theme, size: 11.5, weight: 600, color: theme.ink2 });
    }, { height: 250 });
    r('cos').addEventListener('mousemove', (e) => { const q = cosP.pos(e), narrow = cosP.w < 560, aw = narrow ? cosP.w : cosP.w * 0.62, x0 = 44, x1 = aw - 10, y1 = narrow ? 210 : cosP.h - 32; const nq = q.x >= x0 && q.x <= x1 && q.y >= 28 && q.y <= y1 ? Math.round(((q.x - x0) / (x1 - x0)) * 1023) : null; if (nq !== hoverQ) { hoverQ = nq; cosP.redraw(); } });
    r('cos').addEventListener('mouseleave', () => { hoverQ = null; cosP.redraw(); });
    const build = (refit) => {
      if (!v) return;
      v.clear();
      const p0 = Math.min(+c('p0').value, +c('p1').value), p1 = Math.max(+c('p0').value, +c('p1').value), hide = c('hide').checked, xyz = st.src === 'sin' ? W.sinXYZ : W.gXYZ;
      let mx = 0; for (let i = 0; i < xyz.length; i++) mx = Math.max(mx, Math.abs(xyz[i])); const sc = 2.2 / mx;
      const items = [], line = [];
      for (let p = p0; p <= p1; p++) { if (hide && (p === 0 || p === 1023)) continue; const P = [xyz[p * 3] * sc, xyz[p * 3 + 2] * sc, xyz[p * 3 + 1] * sc], rgb = Plot.cmap('viridis', p / 1023); line.push(P); items.push({ pos: P, p, r: p === 0 || p === 1023 || p === st.anchor || p === st.sel ? 0.075 : 0.032, color: p === st.anchor || p === st.sel ? '--accent' : `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`, tip: `<b>posisi ${p}</b><br>PC = (${[0, 1, 2].map((t) => fx(xyz[p * 3 + t], 3)).join('; ')})${st.src === 'gpt2' ? `<br>norma ${fx(W.norms[p], 3)}` : ''}<br>klik: jadikan jangkar` }); }
      if (line.length > 1) v.line(line, { color: '--muted', opacity: 0.35 });
      v.spheres(items, { onClick: (i, it) => { st.sel = it.p; update(false); } });
      [[[2.6, 0, 0], 'PC1'], [[0, 0, 2.6], 'PC2'], [[0, 2.6, 0], 'PC3']].forEach(([to, nm], t) => { v.line([[-to[0], -to[1], -to[2]], to], { color: '--line-2', opacity: 0.8 }); const ev = (st.src === 'sin' ? W.A.sin.evr : W.A.evr)[[0, 1, 2][t]]; v.label(`${nm} ${nf(ev * 100, 1)}%`, to.map((x) => x * 1.08), { cls: 'plain small' }); });
      if (st.src === 'gpt2' && !hide && p0 === 0) v.label('pos 0 (pencilan)', [xyz[0] * sc, xyz[2] * sc + 0.3, xyz[1] * sc], { cls: 'small' });
      if (st.src === 'gpt2' && !hide && p1 === 1023) v.label('pos 1023', [xyz[3069] * sc, xyz[3071] * sc - 0.3, xyz[3070] * sc], { cls: 'small' });
      if (refit) v.fit(null, 1.08, [0.75, 0.55, 0.9]);
    };
    const update = (refit) => {
      st.src = c('src').dataset.value || 'gpt2'; st.anchor = +c('anc').value;
      build(refit || st.src !== lastSrc); lastSrc = st.src; cosP.setHeight(cosP.w < 560 ? 500 : 250);
      const p = st.sel != null ? st.sel : st.anchor, nb = p === 1023 ? 1022 : p + 1, xyz = st.src === 'sin' ? W.sinXYZ : W.gXYZ;
      const cv = st.src === 'sin' ? kernel(1, 768, 1e4) / 384 : W.cosAt(p, nb).v;
      r('info').innerHTML = `<h4>Posisi ${p}${st.sel != null ? ' (diklik)' : ' (jangkar)'}</h4><table><tr><td>PC1, PC2, PC3</td><td><code>${[0, 1, 2].map((t) => fx(xyz[p * 3 + t], 3)).join('; ')}</code></td></tr>${st.src === 'gpt2' ? `<tr><td>norma baris</td><td><code>${fx(W.norms[p], 3)}</code></td></tr>` : ''}<tr><td>cos(${p}, ${nb})</td><td><code>${fx(cv, 3)}</code></td></tr></table><p class="small muted" style="margin:6px 0 0">${st.sel != null ? 'Pilih jangkar di menu untuk kembali ke baris penuh.' : 'Klik titik di 3D untuk memilih posisi lain.'}</p>`;
      const evr = st.src === 'sin' ? W.A.sin.evr : W.A.evr, sg = st.src === 'sin' ? W.sSigns : W.gSigns;
      r('out').innerHTML = stat(nf((evr[0] + evr[1] + evr[2]) * 100, 2) + '%', 'varians di 3 komponen', 'acc') +
        (st.src === 'gpt2' ? stat(`${fx(W.norms[0], 3)} / ${fx(W.median, 3)} / ${fx(W.norms[1023], 3)}`, 'norma pos 0 / median / pos 1023') : stat(String(W.A.sin.n90), 'komponen untuk 90% varians')) +
        stat(sg.join(' / '), 'ganti tanda PC1 / PC2 / PC3') + stat(fx(cv, 3), `cos(${p}, ${nb})`, 'cyan');
    };
    c('anc').addEventListener('change', () => { st.sel = null; update(false); });
    el.addEventListener('change', (e) => { if (e.target !== c('anc')) update(false); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') update(false); }, 60));
    update(true);
  });
  VAI.m11._more5 = () => {
    const W = wpe(), row = (name, got, exp, tol) => ({ lab: 'lab-gpt2-posisi-nyata', name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    if (!W) return [row('aset gpt2-wpe termuat', 0, 1, 0)];
    return [
      row('varians 3 PC = 0,90389', W.A.evr[0] + W.A.evr[1] + W.A.evr[2], 0.90389, 2e-5), row('PC1 pos 0 = 0,4448', W.gXYZ[0], 0.4448, 6e-4), row('PC3 pos 0 = 3,1319', W.gXYZ[2], 3.1319, 6e-4),
      row('PC2 pos 512 = 2,8310', W.gXYZ[512 * 3 + 1], 2.831, 6e-4), row('PC2 pos 768 = −3,1413', W.gXYZ[768 * 3 + 1], -3.1413, 6e-4),
      row('norma pos 0 = 9,876', W.norms[0], 9.876, 1e-3), row('norma median = 3,372', W.median, 3.372, 1e-3), row('norma pos 1023 = 0,118', W.norms[1023], 0.118, 1e-3),
      row('ganti tanda PC1 = 7', W.gSigns[0], 7, 0), row('ganti tanda PC3 = 1', W.gSigns[2], 1, 0),
      row('cos(100, 101) = 0,9990', W.cosAt(100, 101).v, 0.999, 5e-4), row('cos(100, 1000) = −0,4120', W.cosAt(100, 1000).v, -0.412, 5e-4), row('cos(96, 608) = 0,4489 (kisi int8)', W.cosAt(96, 608).v, 0.4489, 5e-3),
      row('sinusoidal d=768: varians PC1 = 0,12999 (proyeksi di browser)', W.sinEvr3[0], 0.12999, 2e-4), row('sinusoidal d=768: PC1 pos 0 = 5,734', W.sinXYZ[0], 5.7339, 2e-3),
    ];
  };

  /* =====================================================================
     Lab 11.6 — Peta kemiripan posisi (2D): sinusoidal, GPT-2 (aset), RoPE, ALiBi berdampingan.
     ===================================================================== */
  VAI.lab('lab-peta-kemiripan', (el) => {
    const { c, r } = kit(el); let st = null; const cache = {};
    const rng = (seed) => { let s = seed >>> 0; return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
    const qkAcak = (d) => { const g = rng(11 + d), gn = () => { let u = 0, v2 = 0; while (u === 0) u = g(); v2 = g(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v2); }; return { q: Array.from({ length: d }, gn), k: Array.from({ length: d }, gn) }; };
    /** fungsi jarak (Toeplitz) untuk Δ ∈ [−N+1, N−1]; RoPE isi acak dinormalisasi |q||k| */
    const toeplitz = (kind, N, d, base, isi) => {
      const key = `${kind}|${N}|${d}|${base}|${isi}`; if (cache[key]) return cache[key];
      const f = new Float64Array(2 * N - 1), th = thetas(d, base);
      if (kind === 'rope' && isi) { const { q, k } = qkAcak(d), nq = Math.hypot(...q), nk = Math.hypot(...k); for (let D = -N + 1; D < N; D++) f[D + N - 1] = ropeContrib(q, k, D, 0, th).reduce((a, b) => a + b, 0) / (nq * nk); }
      else for (let D = -N + 1; D < N; D++) f[D + N - 1] = kernel(D, d, base) / (d / 2);
      cache[key] = f; return f;
    };
    const val = (kind, m, n) => {
      if (kind === 'sin' || kind === 'rope') return toeplitz(kind, st.N, st.d, st.base, kind === 'rope' && st.isi)[m - n + st.N - 1];
      if (kind === 'gpt2') return m < 1024 && n < 1024 ? wpe().cosAt(m, n).v : null;
      return n <= m ? -st.slope * (m - n) : null;
    };
    const panelImg = (kind) => {
      const R = Math.min(st.N, 256), off = document.createElement('canvas'); off.width = R; off.height = R;
      const g = off.getContext('2d'), id = g.createImageData(R, R), lv = Plot.lut('viridis'), ld = Plot.lut('diverge'), th = Plot.theme(), bg = th.dark ? [40, 44, 52] : [228, 230, 235];
      const V = new Float64Array(R * R).fill(NaN); let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < R; i++) for (let j = 0; j < R; j++) { const m = Math.min(st.N - 1, Math.floor(((i + 0.5) / R) * st.N)), n = Math.min(st.N - 1, Math.floor(((j + 0.5) / R) * st.N)), v = val(kind, m, n); if (v != null) { V[i * R + j] = v; if (v < lo) lo = v; if (v > hi) hi = v; } }
      st.range = st.range || {}; st.range[kind] = [lo, hi];
      for (let i = 0; i < R; i++) for (let j = 0; j < R; j++) {
        const q = (i * R + j) * 4, v = V[i * R + j];
        let col;
        if (Number.isNaN(v)) col = kind === 'gpt2' && ((i + j) % 6 < 3) ? [bg[0] + 18, bg[1] + 18, bg[2] + 18] : bg;
        else if (kind === 'alibi') { const u = Math.max(0, Math.min(255, Math.round((1 + v / (st.slope * st.N)) * 255))); col = [lv[3 * u], lv[3 * u + 1], lv[3 * u + 2]]; }
        else { const u = Math.max(0, Math.min(255, Math.round(((v - lo) / (hi - lo || 1)) * 255))); col = [ld[3 * u], ld[3 * u + 1], ld[3 * u + 2]]; }
        id.data[q] = col[0]; id.data[q + 1] = col[1]; id.data[q + 2] = col[2]; id.data[q + 3] = 255;
      }
      g.putImageData(id, 0, 0); return off;
    };
    const PANELS = [['sin', 'sinusoidal (kernel jarak)'], ['gpt2', 'GPT-2 wpe (cosine, aset nyata)'], ['rope', 'RoPE'], ['alibi', 'ALiBi']];
    const plot = Plot.mount(r('map'), ({ ctx, w, theme }) => {
      if (!st) return;
      const cols = w >= 640 ? 2 : 1, colW = (w - (cols - 1) * 20) / cols, S = Math.min(250, colW - 54), ph = 24 + S + 84;
      PANELS.forEach(([kind, title], idx) => {
        const ox = (idx % cols) * (colW + 20), oy = Math.floor(idx / cols) * (ph + 14), x0 = ox + 40, y0 = oy + 24;
        const t = kind === 'rope' ? `RoPE (${st.isi ? 'isi acak' : 'q = k = u'})` : kind === 'alibi' ? `ALiBi head ${st.h}/8 (m = 1/${2 ** st.h})` : title;
        Plot.text(ctx, Plot.fitText(ctx, [t, t.split(' (')[0]], colW - 8, { size: 12, weight: 650, theme }), ox + 4, oy + 15, { theme, size: 12, weight: 650, color: theme.ink2 });
        ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(panelImg(kind), x0, y0, S, S); ctx.restore();
        ctx.strokeStyle = theme.line2; ctx.strokeRect(x0 + 0.5, y0 + 0.5, S, S);
        const Lp = kind === 'gpt2' ? 1024 : st.L, px = (p) => (p / st.N) * S;
        if (Lp < st.N) { ctx.save(); ctx.strokeStyle = theme.ink; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0 + px(Lp), y0); ctx.lineTo(x0 + px(Lp), y0 + S); ctx.moveTo(x0, y0 + px(Lp)); ctx.lineTo(x0 + S, y0 + px(Lp)); ctx.stroke(); ctx.restore(); }
        Plot.text(ctx, '0', x0 - 4, y0 + 10, { theme, size: 10, mono: true, align: 'right' }); Plot.text(ctx, String(st.N), x0 - 4, y0 + S, { theme, size: 10, mono: true, align: 'right' });
        Plot.text(ctx, 'm', x0 - 22, y0 + S / 2, { theme, size: 11 }); Plot.text(ctx, 'n →', x0 + S, y0 - 4, { theme, size: 10.5, align: 'right' });
        if (st.pm < st.N && st.pn < st.N) { const cx = x0 + px(st.pn + 0.5), cy = y0 + px(st.pm + 0.5); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(cx - 6, cy); ctx.lineTo(cx + 6, cy); ctx.moveTo(cx, cy - 6); ctx.lineTo(cx, cy + 6); ctx.stroke(); }
        // potongan baris m
        const b = { x0, y0: y0 + S + 16, x1: x0 + S, y1: y0 + S + 64 }; b.w = b.x1 - b.x0; b.h = b.y1 - b.y0;
        const ys = [], xs = [], m = Math.min(st.pm, st.N - 1), step = 1;
        for (let n = 0; n < st.N; n += step) { xs.push(n); const v2 = val(kind, m, n); ys.push(v2 == null ? null : v2); }
        const yr = kind === 'alibi' ? [-st.slope * st.N, 0] : [-1, 1];
        ctx.strokeStyle = theme.line; ctx.strokeRect(b.x0 + 0.5, b.y0 + 0.5, b.w, b.h);
        const sx = Plot.scale(0, st.N, b.x0, b.x1), sy = Plot.scale(yr[0], yr[1], b.y1, b.y0);
        Plot.line(ctx, xs, ys, sx, sy, { color: theme.accent, width: 1.4, clip: b });
        if (Lp < st.N) Plot.vline(ctx, b, sx(Lp), theme.ink2, [3, 3]);
        Plot.text(ctx, `baris m = ${m}`, b.x0, b.y1 + 13, { theme, size: 10.5, mono: true });
        if (kind === 'gpt2' && m >= 1024) Plot.text(ctx, 'tidak ada baris (m ≥ 1024)', b.x0 + b.w / 2, b.y0 + b.h / 2 + 4, { theme, size: 11, align: 'center' });
        if (st.range && st.range[kind] && kind !== 'alibi') Plot.text(ctx, `warna ${fx(st.range[kind][0], 2)} … ${fx(st.range[kind][1], 2)}`, b.x1, b.y1 + 13, { theme, size: 10.5, mono: true, align: 'right' });
      });
    }, { height: 600 });
    const compute = () => {
      const N = +c('N').value, h = +c('h').value;
      st = { N, L: +c('L').value, d: +c('d').value, base: +c('base').value, h, slope: 2 ** -h, isi: c('isi').checked, pm: +c('pm').value, pn: +c('pn').value };
      const cols = plot.w >= 640 ? 2 : 1, colW = (plot.w - (cols - 1) * 20) / cols, S = Math.min(250, colW - 54), ph = 24 + S + 84;
      plot.setHeight((4 / cols) * (ph + 14));
      const m = st.pm, n = st.pn, f = (v, d = 3) => (v == null ? '–' : fx(v, d));
      const g2 = m < 1024 && n < 1024 ? wpe().cosAt(m, n) : null;
      r('out').innerHTML = stat(`(${m}, ${n})`, `probe (m, n), Δ = ${String(m - n).replace('-', '−')}`, 'acc') + stat(f(val('sin', Math.min(m, N - 1), Math.min(n, N - 1))), 'sinusoidal') + stat(f(val('rope', Math.min(m, N - 1), Math.min(n, N - 1))), 'RoPE') +
        stat(g2 ? fx(g2.v, 3) : 'tidak ada baris', 'GPT-2' + (g2 && !g2.exact ? ' (kisi 4 posisi)' : ''), 'cyan') + stat(n <= m ? nf(-st.slope * (m - n), 3) : 'mask', 'ALiBi');
    };
    el.addEventListener('change', compute);
    el.addEventListener('input', VAI.debounce(compute, 40));
    compute();
  });
  VAI.m11._more6 = () => {
    const row = (name, got, exp, tol) => ({ lab: 'lab-peta-kemiripan', name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const K = (D, d, b) => kernel(D, d, b) / (d / 2), W = wpe();
    return [
      row('kernel d64 Δ1 = 0,96615', K(1, 64, 1e4), 0.96615, 1e-5), row('kernel d64 Δ100 = 0,55858', K(100, 64, 1e4), 0.55858, 1e-5), row('kernel d64 Δ2000 = 0,02012', K(2000, 64, 1e4), 0.02012, 1e-5),
      row('kernel d128 Δ4000 base 1e4 = 0,00826', K(4000, 128, 1e4), 0.00826, 1e-5), row('kernel d128 Δ4000 base 1e6 = 0,2795', K(4000, 128, 1e6), 0.2795, 1e-4),
      row('ALiBi head 1: S[4][0] = −2', -(2 ** -1) * 4, -2, 0), row('ALiBi head 8: S[1000][0] = −3,90625', -(2 ** -8) * 1000, -3.90625, 1e-12),
      row('GPT-2 cos(0, 16) = 0,4068', W ? W.cosAt(0, 16).v : 0, 0.4068, 5e-4), row('GPT-2 cos(96, 112) = 0,9619 (kisi int8)', W ? W.cosAt(96, 112).v : 0, 0.9619, 5e-3),
    ];
  };



  /* ---------- selftest: nilai acuan dari R11 §7 dan skrip code/ (Python), bukan dari kode lab ---------- */
  (VAI.m11 = VAI.m11 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [];
    // lab-tanpa-posisi (R11 §7.1 + code/tanpa_posisi.py)
    const a0 = attnToy([0, 1, 2], 'none', false), b0 = attnToy([2, 1, 0], 'none', false);
    out.push(row('lab-tanpa-posisi', 'tanpa posisi: Y menggigit[1] = 0,81368', a0.Y[1][1], 0.81368, 1e-5));
    out.push(row('lab-tanpa-posisi', 'tanpa posisi: selisih menggigit A vs B = 0', Math.max(...a0.Y[1].map((v, j) => Math.abs(v - b0.Y[1][j]))), 0, 1e-12));
    out.push(row('lab-tanpa-posisi', 'tanpa posisi: Y orang[0] = 0,72593', a0.Y[2][0], 0.72593, 1e-5));
    const a1 = attnToy([0, 1, 2], 'sin', false), b1 = attnToy([2, 1, 0], 'sin', false);
    out.push(row('lab-tanpa-posisi', 'sinusoidal: menggigit A[3] = 1,65068', a1.Y[1][3], 1.65068, 1e-5), row('lab-tanpa-posisi', 'sinusoidal: menggigit B[1] = 1,54407', b1.Y[1][1], 1.54407, 1e-5));
    const b2 = attnToy([2, 1, 0], 'none', true), a2 = attnToy([0, 1, 2], 'none', true);
    out.push(row('lab-tanpa-posisi', 'causal: menggigit B[0] = 0,37754', b2.Y[1][0], 0.37754, 1e-5), row('lab-tanpa-posisi', 'causal: A baris 2 bobot ke menggigit = 0,73106', a2.A[1][1], 0.73106, 1e-5));
    const b3 = attnToy([2, 1, 0], 'rope', false);
    out.push(row('lab-tanpa-posisi', 'RoPE: menggigit B[1] = 0,70040 (tanpa_posisi.py)', b3.Y[1][1], 0.7004, 1e-5));
    // lab-sinusoidal (R11 §7.2 + code/pe_sinusoidal.py)
    const pe1 = peVec(1, 8, 1e4), pe50 = peVec(50, 8, 1e4);
    out.push(row('lab-sinusoidal', 'PE(1) d=8 [0] = 0,841471', pe1[0], 0.841471, 1e-6), row('lab-sinusoidal', 'PE(50) d=8 [2] = −0,958924', pe50[2], -0.958924, 1e-6));
    out.push(row('lab-sinusoidal', 'PE(0)·PE(16) d=64 = 19,3728', kernel(16, 64, 1e4), 19.3728, 1e-4), row('lab-sinusoidal', 'PE(0)·PE(32) d=64 = 19,5540', kernel(32, 64, 1e4), 19.554, 1e-4), row('lab-sinusoidal', 'PE(0)·PE(128) d=64 = 9,0833', kernel(128, 64, 1e4), 9.0833, 1e-4));
    out.push(row('lab-sinusoidal', 'λ₂₅₅ d=512 = 60.611,4772', TAU / 1e4 ** (-510 / 512), 60611.4772, 1e-3));
    ["_more3", "_more4", "_more5", "_more6"].forEach((k) => { if (VAI.m11[k]) out.push(...VAI.m11[k]()); });
    return out;
  };
})();
