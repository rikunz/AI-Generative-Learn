/* =========================================================================
   M09 · Seq2seq & Lahirnya Attention — lab interaktif + VAI.m09.selftest.
   Sumber angka: dihitung di browser (attention, Nadaraya–Watson, beam, BLEU, kapasitas vektor),
   aset nyata marian-align (cross-attention opus-mt-id-en, praterhitung), dan data bersumber
   bertanggal (Gambar 2 Bahdanau dkk., rekaman smoke test riset R09). Vektor uji: R09 §7.
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 4) => (Number.isFinite(v) ? Number(v).toFixed(d).replace('.', ',').replace('-', '−') : '–');
  const nv = (arr, d = 4) => '(' + Array.from(arr).map((x) => nf(x, d)).join('; ') + ')';
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const sci = (x) => { const [m, e] = x.toExponential(2).split('e'); return m.replace('.', ',') + '·10' + String(+e).split('').map((ch) => SUP[ch]).join(''); };
  const softmax = (z) => Array.from(TXT.softmax(z));
  const normalOf = (rng) => { let spare = null; return () => { if (spare != null) { const s = spare; spare = null; return s; } let u = 0; while (u <= 1e-12) u = rng.uniform(); const v = rng.uniform(), m = Math.sqrt(-2 * Math.log(u)); spare = m * Math.sin(2 * Math.PI * v); return m * Math.cos(2 * Math.PI * v); }; };
  const M09 = (VAI.m09 = VAI.m09 || {});

  /* ---------- data bersumber ---------- */
  // Bahdanau dkk. (arXiv 1409.0473v7) Gambar 2: BLEU per panjang kalimat 0..59, diekstrak dari koordinat vektor PDF (riset R09)
  const FIG2 = {"RNNsearch-50":[12.61,15.87,18.28,18.7,20.23,20.79,22.24,23.33,23.83,24.26,24.65,24.84,25.18,25.66,26.09,26.26,26.35,26.55,26.46,26.61,26.94,27.15,27.08,27.42,27.62,27.62,27.58,27.64,27.72,27.76,27.48,27.27,26.99,27.08,26.96,26.52,26.61,26.82,26.94,26.58,26.78,26.8,26.44,26.96,27.06,26.71,26.89,26.3,26.09,25.88,26.18,26.3,26.8,27.46,26.41,26.39,26.58,27.16,26.24,26.42],"RNNsearch-30":[17.17,18.78,20.5,20.13,21.69,21.38,23.06,24.54,24.77,24.66,25.23,25.38,25.58,26.18,26.61,26.45,26.73,26.83,26.65,26.64,26.99,26.74,26.5,26.65,26.28,26.06,25.46,25.13,24.56,24.03,23.35,22.62,21.95,21.25,20.15,19.3,18.6,18.23,17.26,16.2,15.44,14.75,13.87,13.56,13.15,12.47,11.54,10.52,10.25,9.81,9.66,9.39,9.47,9.33,8.48,8.08,7.84,8.14,7.74,7.63],"RNNenc-50":[15.65,17.25,17.46,18.03,18.58,18.59,19.73,20.6,20.78,20.53,21.07,21.09,21.15,21.81,22.39,22.42,22.4,22.41,22.21,22.19,22.47,22.17,21.86,21.91,21.45,20.9,20.4,20.3,19.91,19.55,19.04,18.56,18.13,17.92,17.42,16.8,16.3,16.03,15.21,14.37,13.89,13.36,12.71,12.43,11.57,10.39,10.02,9.48,9.13,8.86,8.96,8.22,8.34,7.89,7.28,7.52,7.28,6.66,6.49,6.47],"RNNenc-30":[13.5,17.13,17.29,17.46,18.81,19.47,20.57,21.23,21.37,21.43,21.37,21.13,21.21,21.49,21.9,21.73,21.58,21.42,21.05,20.92,20.67,20.3,19.96,19.73,19.07,18.4,17.52,16.87,16.02,15.21,14.31,13.45,12.74,11.79,10.68,9.91,9.05,8.48,7.55,6.94,6.49,5.89,5.6,5.28,5.1,4.48,4.02,3.62,3.61,3.64,3.27,2.99,2.76,2.41,2.07,1.87,1.81,1.97,1.99,1.57]};
  // Rekaman smoke test riset R09 (bottleneck_gru2.py, torch 2.16.0+cpu, 38 detik per model): akurasi per token panjang 1..16
  const REK = {"copy_no_attn":{"steps":1153,"params":10315,"loss":[[200,1.0118],[400,0.6618],[600,0.5742],[800,0.5662],[1000,0.5049]],"acc":[1,1,1,0.975,0.927,0.84,0.7529,0.6662,0.5761,0.5485,0.4773,0.4437,0.405,0.3725,0.3457,0.3212]},"copy_attn":{"steps":1212,"params":13419,"loss":[[200,0.0872],[400,0.0395],[600,0.0186],[800,0.0097],[1000,0.0104],[1200,0.0041]],"acc":[1,1,1,1,1,0.9917,0.9864,0.9925,0.99,0.9745,0.9818,0.985,0.9715,0.8979,0.8423,0.7859]},"reverse_no_attn":{"steps":1445,"params":10315,"loss":[[200,0.8987],[400,0.5276],[600,0.4152],[800,0.4073],[1000,0.449],[1200,0.3341],[1400,0.295]],"acc":[1,1,0.9983,0.9987,0.989,0.97,0.8879,0.8206,0.7517,0.647,0.5818,0.5138,0.4404,0.4146,0.3717,0.3459]},"reverse_attn":{"steps":1269,"params":13419,"loss":[[200,0.1458],[400,0.052],[600,0.0202],[800,0.0072],[1000,0.0032],[1200,0.0103]],"acc":[1,1,1,1,1,0.9983,0.9936,0.9962,0.9989,0.9915,0.9973,0.9808,0.8835,0.4175,0.2553,0.1978]}};
  const SERIES = [
    { k: 'RNNsearch-50', col: 'violet', dash: null, w: 2.6 },
    { k: 'RNNsearch-30', col: 'violet', dash: [2, 4], w: 2 },
    { k: 'RNNenc-50', col: 'orange', dash: [7, 4], w: 2 },
    { k: 'RNNenc-30', col: 'orange', dash: [9, 3, 2, 3], w: 2 },
  ];

  /* =====================================================================
     HERO — kurva BLEU vs panjang kalimat (Bahdanau Gambar 2) digambar bertahap
     ===================================================================== */
  VAI.lab('hero-m09', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi grafik BLEU terhadap panjang kalimat dari Gambar 2 Bahdanau dkk.: tanpa attention (RNNenc) runtuh setelah panjang 20, dengan attention (RNNsearch-50) tetap sekitar 26 sampai panjang 59.');
    el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let w = 300, h = 300, clock = 0, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const CYCLE = 11;
    const draw = () => {
      const th = Plot.theme(), t = reduce ? CYCLE : clock % CYCLE, L = clamp((t / 7.5) * 59, 0, 59);
      ctx.clearRect(0, 0, w, h);
      const items = SERIES.map((s) => ({ label: s.k, color: th[s.col], dash: s.dash }));
      const rows = Plot.legendRows(ctx, items, w - 24, th).length;
      const a = Plot.area(w, h, { l: 40, r: 14, t: 34 + 16 * rows, b: 52 });
      Plot.text(ctx, 'BLEU terhadap panjang kalimat (WMT\'14 en→fr)', 12, 18, { theme: th, size: 12.5, weight: 650, color: th.ink });
      Plot.legendWrap(ctx, items, 12, 38, w - 24, th);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 60], y: [0, 30], theme: th, xticks: [0, 10, 20, 30, 40, 50, 60], yticks: [0, 10, 20, 30] });
      Plot.text(ctx, 'panjang kalimat (kata)', a.x0 + a.w / 2, a.y1 + 30, { theme: th, size: 11.5, align: 'center', color: th.ink2 });
      const n = Math.floor(L) + 1;
      SERIES.forEach((s) => { const ys = FIG2[s.k].slice(0, n); Plot.line(ctx, null, ys, sx, sy, { color: th[s.col], width: s.w, dash: s.dash, clip: a }); });
      // kursor
      const xL = sx(L); ctx.save(); ctx.strokeStyle = th.line2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(xL, a.y0); ctx.lineTo(xL, a.y1); ctx.stroke(); ctx.restore();
      // pasangan adil: keduanya dilatih pada kalimat ≤ 50 kata, jadi satu-satunya beda adalah attention
      const Li = Math.min(59, Math.round(L)), e50 = FIG2['RNNenc-50'][Li], s50 = FIG2['RNNsearch-50'][Li];
      Plot.dot(ctx, sx(Li), sy(e50), 4.5, th.orange); Plot.dot(ctx, sx(Li), sy(s50), 4.5, th.violet);
      const box = `panjang ${Li}: tanpa attention ${nf(e50, 1)} · dengan ${nf(s50, 1)}`;
      ctx.save(); ctx.font = `600 11.5px ${th.mono}`; const bw = ctx.measureText(box).width + 14; ctx.restore();
      const bx = clamp(a.x1 - bw, a.x0 + 2, a.x1), by = a.y0 + 4;
      ctx.save(); ctx.fillStyle = th.panel2; ctx.globalAlpha = 0.92; Plot.rrect(ctx, bx, by, bw, 22, 6); ctx.fill(); ctx.restore();
      Plot.text(ctx, box, bx + 7, by + 15, { theme: th, size: 11.5, mono: true, weight: 600, color: th.ink });
      Plot.text(ctx, Plot.fitText(ctx, ['Diekstrak dari Gambar 2 Bahdanau dkk. (2014), koordinat vektor PDF', 'Bahdanau dkk. 2014, Gambar 2 (diekstrak)'], w - 24, { theme: th, size: 11 }), 12, h - 8, { theme: th, size: 11, color: th.muted });
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 33) return; clock += Math.min(0.1, (now - last) / 1000 || 0.033); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Bottleneck vektor tetap: mode A (rekaman GRU) + mode B (kapasitas satu vektor, dihitung di browser)
     ===================================================================== */
  /** Akurasi model kapasitas: c = Σ_t r_t ⊙ E[x_t], tebak argmax_v E[v]·(r_t ⊙ c). Seed per T supaya tiap T independen urutan. */
  const capAcc = (d, V, T, N, seed) => {
    const rng = TXT.rng((seed * 1000003 + T * 7919 + d * 131 + V) >>> 0), nrm = normalOf(rng);
    const E = new Float64Array(V * d), r = new Int8Array(T * d), x = new Int32Array(T), c = new Float64Array(d);
    let ok = 0;
    for (let n = 0; n < N; n++) {
      for (let v = 0; v < V; v++) { let s = 0; for (let k = 0; k < d; k++) { const z = nrm(); E[v * d + k] = z; s += z * z; } s = Math.sqrt(s) || 1; for (let k = 0; k < d; k++) E[v * d + k] /= s; }
      c.fill(0);
      for (let t = 0; t < T; t++) { x[t] = Math.min(V - 1, Math.floor(rng.uniform() * V)); for (let k = 0; k < d; k++) { const rr = rng.uniform() < 0.5 ? -1 : 1; r[t * d + k] = rr; c[k] += rr * E[x[t] * d + k]; } }
      for (let t = 0; t < T; t++) {
        let best = -Infinity, arg = 0;
        for (let v = 0; v < V; v++) { let s = 0; for (let k = 0; k < d; k++) s += E[v * d + k] * r[t * d + k] * c[k]; if (s > best) { best = s; arg = v; } }
        if (arg === x[t]) ok++;
      }
    }
    return ok / (N * T);
  };
  /** Satu contoh vektor c untuk panel kanan. */
  const capExample = (d, V, T, seed) => { const rng = TXT.rng((seed * 7 + 11) >>> 0), nrm = normalOf(rng), E = [], c = new Float64Array(d); for (let v = 0; v < V; v++) { const e = Array.from({ length: d }, nrm), s = Math.hypot(...e) || 1; E.push(e.map((z) => z / s)); } for (let t = 0; t < T; t++) { const xv = Math.floor(rng.uniform() * V); for (let k = 0; k < d; k++) c[k] += (rng.uniform() < 0.5 ? -1 : 1) * E[xv][k]; } return c; };
  M09.capAcc = capAcc;

  VAI.lab('lab-bottleneck', (el) => {
    const { c, r } = kit(el);
    const st = { mode: 'A', sel: 8, seed: 1, job: null, cache: {}, cur: null };
    const show = () => el.querySelectorAll('[data-show]').forEach((n) => { n.style.display = n.dataset.show === st.mode ? '' : 'none'; });
    const key = () => [+c('d').value, +c('V').value, +c('T').value, +c('N').value, st.seed].join('|');
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme: th }) => {
      if (!st.cur) return;
      const D = st.cur, items = [{ label: 'tanpa attention', color: th.orange }, { label: 'dengan attention', color: th.violet }, { label: 'tebakan acak 1/V', color: th.muted, dash: [4, 4] }];
      const rows = Plot.legendRows(ctx, items, w - 60, th).length;
      const a = Plot.area(w, h, { l: 46, r: 14, t: 16 + 16 * rows, b: 40 });
      Plot.legendWrap(ctx, items, a.x0, 14, w - 60, th);
      const xmax = D.xmax;
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, xmax], y: [0, 1.02], theme: th, xlabel: 'panjang sekuens T', ylabel: w >= 480 ? 'akurasi per token' : null, yticks: [0, 0.25, 0.5, 0.75, 1], xticks: Math.max(2, Math.min(8, Math.floor(a.w / 60))) });
      if (D.train) { ctx.save(); ctx.fillStyle = th.green; ctx.globalAlpha = 0.07; ctx.fillRect(sx(1), a.y0, sx(D.train) - sx(1), a.h); ctx.globalAlpha = 0.09; ctx.fillStyle = th.red; ctx.fillRect(sx(D.train), a.y0, a.x1 - sx(D.train), a.h); ctx.restore(); Plot.text(ctx, Plot.fitText(ctx, ['panjang training 1–12', 'training 1–12', '1–12'], sx(D.train) - sx(1) - 8, { theme: th, size: 11 }), sx(1) + 6, a.y1 - 8, { theme: th, size: 11, color: th.green }); Plot.text(ctx, Plot.fitText(ctx, ['di luar training', 'di luar', '›12'], a.x1 - sx(D.train) - 6, { theme: th, size: 11 }), a.x1 - 4, a.y1 - 8, { theme: th, size: 11, color: th.red, align: 'right' }); }
      const ch = 1 / D.V; ctx.save(); ctx.strokeStyle = th.muted; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(a.x0, sy(ch)); ctx.lineTo(a.x1, sy(ch)); ctx.stroke(); ctx.restore();
      const xs = D.xs;
      Plot.line(ctx, xs, D.noAttn, sx, sy, { color: th.orange, width: 2.4, clip: a });
      Plot.line(ctx, xs, D.attn, sx, sy, { color: th.violet, width: 2.4, clip: a });
      xs.forEach((x, i) => { if (D.noAttn[i] != null) Plot.dot(ctx, sx(x), sy(D.noAttn[i]), 2.6, th.orange); if (D.attn[i] != null) Plot.dot(ctx, sx(x), sy(D.attn[i]), 2.6, th.violet); });
      const sel = clamp(st.sel, 1, xmax), i = xs.indexOf(sel);
      Plot.vline(ctx, a, sx(sel), th.accent, [3, 3]);
      if (i > -1) { if (D.noAttn[i] != null) Plot.dot(ctx, sx(sel), sy(D.noAttn[i]), 5, th.orange, th.ink); if (D.attn[i] != null) Plot.dot(ctx, sx(sel), sy(D.attn[i]), 5, th.violet, th.ink); }
      st.geom = { a, sx };
    }, { height: 300 });
    const side = Plot.mount(r('side'), ({ ctx, w, h, theme: th }) => {
      if (!st.cur) return;
      if (st.mode === 'A') {
        const task = c('task').value, A = REK[task + '_no_attn'], B = REK[task + '_attn'];
        const a = Plot.area(w, h, { l: 46, r: 24, t: 26, b: 34 });
        Plot.text(ctx, 'loss training rekaman (tiap 200 langkah, skala log)', 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
        const { sx, sy } = Plot.axes(ctx, a, { x: [200, 1400], y: [0.002, 2], ylog: true, theme: th, xlabel: 'langkah', xticks: [200, 600, 1000, 1400] });
        Plot.line(ctx, A.loss.map((p) => p[0]), A.loss.map((p) => p[1]), sx, sy, { color: th.orange, width: 2.2, clip: a });
        Plot.line(ctx, B.loss.map((p) => p[0]), B.loss.map((p) => p[1]), sx, sy, { color: th.violet, width: 2.2, clip: a });
        const l1000 = A.loss.find((p) => p[0] === 1000)[1];
        Plot.text(ctx, Plot.fitText(ctx, [`tanpa attention: loss ${nf(l1000, 2)} pada langkah 1000 (belum konvergen)`, `tanpa attention: ${nf(l1000, 2)} di langkah 1000`], a.w - 12, { theme: th, size: 11 }), a.x0 + 6, a.y1 - 7, { theme: th, size: 11, color: th.orange });
      } else {
        const d = +c('d').value, V = +c('V').value, T = clamp(st.sel, 1, +c('T').value), cvec = capExample(d, V, T, st.seed);
        const a = Plot.area(w, h, { l: 46, r: 14, t: 26, b: 30 });
        Plot.text(ctx, Plot.fitText(ctx, [`vektor c: tetap ${d} angka, berapa pun T (contoh T = ${T})`, `c: ${d} angka (T = ${T})`], w - 16, { theme: th, size: 12, weight: 650 }), 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
        const m = Math.max(1, ...Array.from(cvec, Math.abs));
        const sy = Plot.scale(-m, m, a.y1, a.y0); Plot.axes(ctx, a, { x: [0, d], y: [-m, m], theme: th, xticks: [0, d], yticks: [-Math.round(m), 0, Math.round(m)] });
        const bw = a.w / d;
        Array.from(cvec).forEach((v, k) => { ctx.fillStyle = th.cyan; ctx.globalAlpha = 0.85; const y0 = sy(0), y1 = sy(v); ctx.fillRect(a.x0 + k * bw + bw * 0.12, Math.min(y0, y1), Math.max(1, bw * 0.76), Math.abs(y1 - y0)); ctx.globalAlpha = 1; });
        Plot.text(ctx, 'indeks dimensi', a.x0 + a.w / 2, a.y1 + 24, { theme: th, size: 11, align: 'center', color: th.ink2 });
      }
    }, { height: 170 });
    const readout = () => {
      const D = st.cur; if (!D) return;
      const i = D.xs.indexOf(clamp(st.sel, 1, D.xmax));
      const lastGood = (arr) => { let L = 0; arr.forEach((v, k) => { if (v != null && v >= 0.95 && k === L) L = k + 1; }); return L; };
      if (st.mode === 'A') {
        const task = c('task').value;
        r('out').innerHTML = stat(st.sel, 'panjang dibaca (klik grafik)', 'acc') + stat(nf(D.noAttn[i], 4), 'akurasi tanpa attention') + stat(nf(D.attn[i], 4), 'akurasi dengan attention', 'cyan') + stat(lastGood(D.noAttn) + ' vs ' + lastGood(D.attn), 'panjang terakhir ≥ 0,95 (tanpa vs dengan)') + stat(REK[task + '_no_attn'].params.toLocaleString('id-ID') + ' / ' + REK[task + '_attn'].params.toLocaleString('id-ID'), 'parameter (tanpa / dengan)');
        r('info').innerHTML = `<h4>Rekaman, bukan training di browser</h4><p class="small mb0">Encoder–decoder GRU mainan (H = 32, E = 16, 8 simbol), training panjang 1–12 selama 38 detik per model di CPU: ${REK[task + '_no_attn'].steps.toLocaleString('id-ID')} langkah tanpa attention, ${REK[task + '_attn'].steps.toLocaleString('id-ID')} dengan attention (global Luong, skor <i>general</i>). Evaluasi greedy 200 sekuens per panjang 1–16.</p>`;
        r('cap').innerHTML = '<b>Mode A:</b> rekaman smoke test riset R09, bukan dilatih di browser. Klik grafik untuk membaca angka di panjang tertentu.';
      } else {
        const d = +c('d').value, V = +c('V').value, T = clamp(st.sel, 1, +c('T').value), sd = Math.sqrt((T - 1) / d);
        r('out').innerHTML = stat(T, 'panjang dibaca (klik grafik)', 'acc') + stat(D.noAttn[i] == null ? 'menghitung…' : nf(D.noAttn[i], 3), 'akurasi tanpa attention') + stat('1,000', 'dengan attention (baca h_t satu per satu)', 'cyan') + stat(nf(sd, 3), 'simpangan derau √((T−1)/d)') + stat(nf(T * Math.log2(V), 1) + ' bit', `isi T·log₂V untuk ${d} angka`);
        r('info').innerHTML = `<h4>Model kapasitas (dihitung di browser)</h4><p class="small mb0">c = Σ<sub>t</sub> r<sub>t</sub> ⊙ E[x<sub>t</sub>], baca ulang argmax<sub>v</sub> E[v]·(r<sub>t</sub> ⊙ c). ${(+c('N').value).toLocaleString('id-ID')} percobaan per panjang, seed ${st.seed}. Galat Monte Carlo sekitar ±0,02; angka numpy di <code>code/kapasitas_vektor.py</code>.</p>`;
        r('cap').innerHTML = D.done ? '<b>Mode B:</b> dihitung di browser, tanpa training. Klik grafik untuk memilih T.' : `<b>Mode B:</b> menghitung… T = ${D.k}/${D.xmax}`;
      }
    };
    const buildA = () => { const task = c('task').value, xs = Array.from({ length: 16 }, (_, k) => k + 1); st.cur = { xs, xmax: 16, V: 8, train: 12, noAttn: REK[task + '_no_attn'].acc, attn: REK[task + '_attn'].acc, done: true }; };
    const runB = () => {
      if (st.job) cancelAnimationFrame(st.job);
      const d = +c('d').value, V = +c('V').value, Tm = +c('T').value, N = +c('N').value, k0 = key(), xs = Array.from({ length: Tm }, (_, k) => k + 1);
      const cached = st.cache[k0];
      st.cur = { xs, xmax: Tm, V, train: 0, noAttn: cached ? cached.slice() : xs.map(() => null), attn: xs.map(() => 1), done: !!cached, k: 0 };
      if (cached) { plot.redraw(); side.redraw(); readout(); return; }
      const D = st.cur;
      const tick = () => {
        const t0 = performance.now();
        while (D.k < Tm && performance.now() - t0 < 12) { D.noAttn[D.k] = capAcc(d, V, D.k + 1, N, st.seed); D.k++; }
        if (D.k >= Tm) { D.done = true; st.cache[k0] = D.noAttn.slice(); st.job = null; } else st.job = requestAnimationFrame(tick);
        plot.redraw(); readout();
      };
      st.job = requestAnimationFrame(tick); side.redraw(); readout();
    };
    const refresh = () => { show(); if (st.mode === 'A') { if (st.job) { cancelAnimationFrame(st.job); st.job = null; } buildA(); st.sel = clamp(st.sel, 1, 16); plot.redraw(); side.redraw(); readout(); } else { st.sel = clamp(st.sel, 1, +c('T').value); runB(); } };
    r('plot').addEventListener('click', (e) => { if (!st.geom) return; const p = plot.pos(e), x = st.geom.sx.inv(p.x); st.sel = clamp(Math.round(x), 1, st.cur.xmax); plot.redraw(); side.redraw(); readout(); });
    c('mode').addEventListener('change', (e) => { st.mode = e.detail ? e.detail.value : c('mode').dataset.value; st.sel = 8; refresh(); });
    c('rerun').addEventListener('click', () => { st.seed += 1; runB(); });
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c=mode]') || e.target === c('rerun')) return; refresh(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') refresh(); }, 120));
    refresh();
  });

  /* =====================================================================
     Lab 2 — Kalkulator attention: aditif, dot, general, concat (inti murni dipakai juga oleh selftest)
     ===================================================================== */
  const mv = (M, x) => M.map((row) => row.reduce((s, m, k) => s + m * x[k], 0));
  const dot = (a, b) => a.reduce((s, v, k) => s + v * b[k], 0);
  const DEF = () => ({ H: [[1, 0], [0, 1], [1, 1]], s: [0.5, -1], W: [[1, 0], [0, 1]], U: [[2, 0], [0, 1]], v: [1, -1], Wg: [[1, 0.5], [0, 2]], Wc: [[1, 0, 2, 0], [0, 1, 0, 1]] });
  /** Hitung satu jenis skor. Return {rows: [[label, sel...]], e, alpha, c} */
  const attnCompute = (kind, P) => {
    const { H, s } = P, rows = [], n = H.length;
    let e;
    if (kind === 'aditif') {
      const Ws = mv(P.W, s), Uh = H.map((h) => mv(P.U, h)), z = Uh.map((u) => u.map((x, k) => x + Ws[k])), tz = z.map((q) => q.map(Math.tanh));
      e = tz.map((t) => dot(P.v, t));
      rows.push(['W s', [Ws]], ['U hⱼ', Uh], ['zⱼ = W s + U hⱼ', z], ['tanh zⱼ', tz], ['eⱼ = vᵀ tanh zⱼ', e]);
    } else if (kind === 'dot') {
      e = H.map((h) => dot(s, h)); rows.push(['eⱼ = s · hⱼ', e]);
    } else if (kind === 'general') {
      const Wh = H.map((h) => mv(P.Wg, h)); e = Wh.map((q) => dot(s, q)); rows.push(['W_g hⱼ', Wh], ['eⱼ = s · (W_g hⱼ)', e]);
    } else {
      const cat = H.map((h) => s.concat(h)), Wc = cat.map((q) => mv(P.Wc, q)), tz = Wc.map((q) => q.map(Math.tanh)); e = tz.map((t) => dot(P.v, t));
      rows.push(['[s; hⱼ]', cat], ['W_c [s; hⱼ]', Wc], ['tanh(·)', tz], ['eⱼ = vᵀ tanh(·)', e]);
    }
    const m = Math.max(...e), ex = e.map((x) => Math.exp(x - m)), alpha = softmax(e), cvec = [0, 1].map((k) => alpha.reduce((acc, a, j) => acc + a * H[j][k], 0));
    rows.push(['exp(eⱼ − max e)', ex], ['αⱼ = softmax', alpha]);
    return { rows, e, alpha, c: cvec, n };
  };
  M09.attnCompute = attnCompute;
  M09.attnDefault = DEF;

  VAI.lab('lab-attention-aditif', (el) => {
    const { c, r } = kit(el);
    let P = DEF(), kind = 'aditif', revealed = 99, drag = null;
    const KINDS = ['aditif', 'dot', 'general', 'concat'];
    const vecsEl = r('vecs'), parEl = r('params');
    const num = (v) => `<input type="number" step="0.1" value="${+v.toFixed(4)}">`;
    const buildInputs = () => {
      vecsEl.innerHTML = `<span>s</span>${num(P.s[0])}${num(P.s[1])}` + P.H.map((h, j) => `<span>h${j + 1}</span>${num(h[0])}${num(h[1])}`).join('');
      vecsEl.querySelectorAll('input').forEach((inp, k) => { inp.setAttribute('aria-label', k < 2 ? `s komponen ${k + 1}` : `h${Math.floor((k - 2) / 2) + 1} komponen ${(k % 2) + 1}`); inp.addEventListener('input', () => { const x = parseFloat(inp.value); if (!Number.isFinite(x)) return; if (k < 2) P.s[k] = x; else P.H[Math.floor((k - 2) / 2)][k % 2] = x; compute(); }); });
      const mat = (name, M, w4) => `<div class="m09-grid${w4 ? ' w4' : ''}" style="margin-bottom:8px">${M.map((row, i) => `<span>${i ? '' : name}</span>${row.map((x, j) => `<input type="number" step="0.1" value="${x}" data-m="${name}" data-i="${i}" data-j="${j}" aria-label="${name}[${i + 1},${j + 1}]">`).join('')}`).join('')}</div>`;
      parEl.innerHTML = mat('W', P.W) + mat('U', P.U) + `<div class="m09-grid" style="margin-bottom:8px"><span>v</span>${P.v.map((x, j) => `<input type="number" step="0.1" value="${x}" data-m="v" data-i="0" data-j="${j}" aria-label="v[${j + 1}]">`).join('')}</div>` + mat('W_g', P.Wg) + mat('W_c', P.Wc, true) + '<p class="small muted mb0">Default W_c = [W | U], sehingga concat = aditif.</p>';
      parEl.querySelectorAll('input').forEach((inp) => inp.addEventListener('input', () => { const x = parseFloat(inp.value); if (!Number.isFinite(x)) return; const k = inp.dataset.m, i = +inp.dataset.i, j = +inp.dataset.j; if (k === 'v') P.v[j] = x; else ({ W: P.W, U: P.U, W_g: P.Wg, W_c: P.Wc })[k][i][j] = x; compute(); }));
    };
    let res = null, all = null;
    const st = {};
    const t4 = (q) => String(+q.toFixed(4)).replace('.', ',').replace('-', '−');
    const fmtCell = (x) => (Array.isArray(x) ? '(' + x.map(t4).join('; ') + ')' : nf(x, 4));
    const plane = Plot.mount(r('plane'), ({ ctx, w, h, theme: th }) => {
      if (!res) return;
      const pts = P.H.concat([P.s, res.c]); let lo = Math.min(0, ...pts.map((p) => Math.min(p[0], p[1]))) - 0.4, hi = Math.max(0, ...pts.map((p) => Math.max(p[0], p[1]))) + 0.4;
      const a = Plot.area(w, h, { l: 34, r: 10, t: 12, b: 26 }), side = Math.min(a.w, a.h), a2 = { x0: a.x0 + (a.w - side) / 2, y0: a.y0, x1: a.x0 + (a.w - side) / 2 + side, y1: a.y0 + side, w: side, h: side };
      const { sx, sy } = Plot.axes(ctx, a2, { x: [lo, hi], y: [lo, hi], theme: th, xticks: 4, yticks: 4 });
      st.map = { sx, sy };
      // selimut cembung (convex hull) anotasi
      const hull = (() => { const p = P.H.map((q, i) => [q[0], q[1], i]).sort((u, v) => u[0] - v[0] || u[1] - v[1]); if (p.length < 3) return p; const cr = (o, a1, b1) => (a1[0] - o[0]) * (b1[1] - o[1]) - (a1[1] - o[1]) * (b1[0] - o[0]); const lw = [], up = []; p.forEach((q) => { while (lw.length >= 2 && cr(lw[lw.length - 2], lw[lw.length - 1], q) <= 0) lw.pop(); lw.push(q); }); p.slice().reverse().forEach((q) => { while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }); return lw.slice(0, -1).concat(up.slice(0, -1)); })();
      if (hull.length >= 3) { ctx.save(); ctx.fillStyle = th.cyan; ctx.globalAlpha = 0.08; ctx.beginPath(); hull.forEach((q, i) => (i ? ctx.lineTo(sx(q[0]), sy(q[1])) : ctx.moveTo(sx(q[0]), sy(q[1])))); ctx.closePath(); ctx.fill(); ctx.restore(); }
      P.H.forEach((hv, j) => { Plot.arrow(ctx, sx(0), sy(0), sx(hv[0]), sy(hv[1]), th.ink2, 8, 0.8 + 6 * res.alpha[j]); Plot.text(ctx, `h${j + 1} · ${nf(res.alpha[j], 2)}`, sx(hv[0]) + 6, sy(hv[1]) - 6, { theme: th, size: 11, mono: true, color: th.ink }); });
      Plot.arrow(ctx, sx(0), sy(0), sx(P.s[0]), sy(P.s[1]), th.red, 8, 2); Plot.text(ctx, 's', sx(P.s[0]) + 6, sy(P.s[1]) + 12, { theme: th, size: 12, mono: true, weight: 700, color: th.red });
      Plot.dot(ctx, sx(res.c[0]), sy(res.c[1]), 6, th.cyan, th.ink); Plot.text(ctx, 'c', sx(res.c[0]) - 14, sy(res.c[1]) + 4, { theme: th, size: 12, mono: true, weight: 700, color: th.cyan });
    }, { height: 260 });
    const bars = Plot.mount(r('bars'), ({ ctx, w, h, theme: th }) => {
      if (!all) return;
      const n = P.H.length, a = Plot.area(w, h, { l: 34, r: 8, t: 22, b: 30 }), gw = a.w / 4;
      Plot.text(ctx, 'α untuk keempat jenis skor (vektor yang sama)', 6, 14, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const sy = Plot.scale(0, 1, a.y1, a.y0);
      Plot.axes(ctx, a, { x: [0, 4], y: [0, 1], theme: th, xticks: [], yticks: [0, 0.5, 1] });
      const pal = [th.cyan, th.green, th.yellow, th.accent, th.orange];
      KINDS.forEach((k, g) => {
        const bw = (gw * 0.8) / n;
        all[k].alpha.forEach((al, j) => { const x = a.x0 + g * gw + gw * 0.1 + j * bw; ctx.fillStyle = pal[j % pal.length]; ctx.globalAlpha = k === kind ? 0.95 : 0.5; ctx.fillRect(x + 1, sy(al), Math.max(1, bw - 2), a.y1 - sy(al)); ctx.globalAlpha = 1; if (bw >= 28) Plot.text(ctx, nf(al, 2), x + bw / 2, sy(al) - 4, { theme: th, size: 10, align: 'center', mono: true }); });
        Plot.text(ctx, k, a.x0 + g * gw + gw / 2, a.y1 + 16, { theme: th, size: 11.5, align: 'center', weight: k === kind ? 700 : 500, color: k === kind ? th.ink : th.muted });
      });
    }, { height: 260 });
    const compute = () => {
      all = {}; KINDS.forEach((k) => { all[k] = attnCompute(k, P); });
      res = all[kind];
      const rows = res.rows, n = P.H.length, vis = Math.min(revealed, rows.length);
      const amax = res.alpha.indexOf(Math.max(...res.alpha));
      r('table').innerHTML = `<table class="m09-calc"><thead><tr><th>${kind}</th>${Array.from({ length: n }, (_, j) => `<th>j = ${j + 1}</th>`).join('')}</tr></thead><tbody>${rows.map((row, i) => { const [lab, val] = row; const cells = val.length === 1 && n > 1 ? `<td colspan="${n}" style="text-align:left">${fmtCell(val[0])}</td>` : val.map((x, j) => `<td class="${lab.startsWith('α') && j === amax ? 'max' : ''}">${fmtCell(x)}</td>`).join(''); return `<tr class="${i < vis ? '' : 'hide'}"><td>${lab}</td>${cells}</tr>`; }).join('')}<tr class="${vis >= rows.length ? '' : 'hide'}"><td>c = Σ αⱼ hⱼ</td><td colspan="${n}" style="text-align:left">${nv(res.c)}</td></tr></tbody></table>`;
      const diff = Math.max(...all.concat.alpha.map((x, j) => Math.abs(x - all.aditif.alpha[j])));
      r('out').innerHTML = stat(nv(res.e), 'skor e', '') + stat(nv(res.alpha), 'bobot α', 'acc') + stat(nv(res.c), 'context vector c', 'cyan') + stat(nf(res.alpha.reduce((s, x) => s + x, 0), 6), 'Σ α') + stat(diff < 5e-13 ? '0' : sci(diff), 'selisih maks α concat − aditif');
      c('step').textContent = vis >= rows.length ? 'Langkah berikut (ulang dari awal)' : `Langkah berikut (${vis}/${rows.length})`;
      c('del').disabled = P.H.length <= 2; c('add').disabled = P.H.length >= 5;
      plane.redraw(); bars.redraw();
    };
    c('kind').addEventListener('change', (e) => { kind = e.detail ? e.detail.value : c('kind').dataset.value; revealed = 99; compute(); });
    c('step').addEventListener('click', () => { const L = res.rows.length; revealed = revealed >= L ? 1 : revealed + 1; compute(); });
    c('all').addEventListener('click', () => { revealed = 99; compute(); });
    c('reset').addEventListener('click', () => { P = DEF(); revealed = 99; buildInputs(); compute(); });
    c('add').addEventListener('click', () => { if (P.H.length >= 5) return; const k = P.H.length; P.H.push([[-1, 0.5], [0.5, -0.5], [-0.5, 1.5]][k - 3] || [0, -1]); buildInputs(); compute(); });
    c('del').addEventListener('click', () => { if (P.H.length <= 2) return; P.H.pop(); buildInputs(); compute(); });
    // seret ujung panah di bidang 2D
    const cvp = r('plane');
    const hitTip = (p) => { if (!st.map) return null; const { sx, sy } = st.map; const tips = P.H.map((h, j) => ({ k: 'h', j, x: sx(h[0]), y: sy(h[1]) })).concat([{ k: 's', x: sx(P.s[0]), y: sy(P.s[1]) }]); let best = null, bd = 14; tips.forEach((t) => { const d = Math.hypot(t.x - p.x, t.y - p.y); if (d < bd) { bd = d; best = t; } }); return best; };
    cvp.addEventListener('pointerdown', (e) => { const t = hitTip(plane.pos(e)); if (t) { drag = t; cvp.setPointerCapture(e.pointerId); e.preventDefault(); } });
    cvp.addEventListener('pointermove', (e) => { if (!drag || !st.map) { cvp.style.cursor = hitTip(plane.pos(e)) ? 'grab' : ''; return; } const p = plane.pos(e), x = Math.round(st.map.sx.inv(p.x) * 10) / 10, y = Math.round(st.map.sy.inv(p.y) * 10) / 10; if (drag.k === 's') P.s = [x, y]; else P.H[drag.j] = [x, y]; const inputs = vecsEl.querySelectorAll('input'), base = drag.k === 's' ? 0 : 2 + 2 * drag.j; inputs[base].value = x; inputs[base + 1].value = y; compute(); });
    cvp.addEventListener('pointerup', () => { drag = null; });
    cvp.style.touchAction = 'none';
    buildInputs(); compute();
  });

  /* =====================================================================
     Lab 3 — Matriks alignment terjemahan (aset nyata marian-align)
     ===================================================================== */
  const ALIGN = () => (VAI.assets || {})['marian-align'];
  /** Matriks tampilan: sumber 'h0' (L6 head 0) atau indeks layer; tanpa </s> → baris & kolom </s> dibuang, baris dinormalkan ulang. */
  const alignMatrix = (p, src, withEos) => {
    const M = src === 'h0' ? p.l6h0 : p.layers_avg[+src];
    if (withEos) return { M: M.map((row) => row.slice()), rows: p.tgt_words.slice(), cols: p.src_words.slice() };
    const R = M.slice(0, -1).map((row) => { const q = row.slice(0, -1), s = q.reduce((a, b) => a + b, 0) || 1; return q.map((v) => v / s); });
    return { M: R, rows: p.tgt_words.slice(0, -1), cols: p.src_words.slice(0, -1) };
  };
  M09.alignMatrix = alignMatrix;
  const WRONG = { 3: 'terjemahan salah: "Sari" dibaca sebagai kain sari', 7: 'terjemahan salah: nama "Dewi" menjadi "goddess"', 11: 'terjemahan tidak lengkap: "rumah" hilang', 10: 'tafsiran gender: "adik" netral', 18: 'tafsiran gender: "dia" netral' };

  VAI.lab('lab-alignment', (el) => {
    const { c, r } = kit(el), A = ALIGN();
    if (!A) { el.querySelector('.lab-body').innerHTML = '<div class="callout warn" style="margin:14px"><p>Aset <code>marian-align</code> belum dimuat.</p></div>'; return; }
    c('sent').innerHTML = A.pairs.map((p, i) => `<option value="${i}"${i === 9 ? ' selected' : ''}>${i + 1}. ${esc(p.src)}</option>`).join('');
    let cur = null, sel = 0, geomA = null, geomM = null;
    const defaultRow = (D) => { let best = 0, bs = -1; D.M.forEach((row, i) => { const j = row.indexOf(Math.max(...row)), diag = (i * (D.cols.length - 1)) / Math.max(1, D.rows.length - 1), s = Math.abs(j - diag) * row[j]; if (s > bs) { bs = s; best = i; } }); return best; };
    const layout = (ctx, words, w, size, th) => { ctx.save(); ctx.font = `600 ${size}px ${th.mono}`; const ws = words.map((t) => ctx.measureText(t).width + 12); ctx.restore(); const tot = ws.reduce((a, b) => a + b, 0) + 6 * (words.length - 1); return { ws, tot }; };
    const arcs = Plot.mount(r('arcs'), ({ ctx, w, h, theme: th }) => {
      if (!cur) return;
      const D = cur.D; let size = 14;
      while (size > 9 && Math.max(layout(ctx, D.cols, w, size, th).tot, layout(ctx, D.rows, w, size, th).tot) > w - 16) size -= 0.5;
      const place = (words, y) => { const { ws, tot } = layout(ctx, words, w, size, th); const sc = tot > w - 16 ? (w - 16) / tot : 1; let x = (w - Math.min(tot, w - 16)) / 2; return words.map((t, i) => { const bw = ws[i] * sc, b = { x, y, w: bw, h: size + 10, t }; x += bw + 6 * sc; return b; }); };
      const top = place(D.cols, 22), bot = place(D.rows, h - size - 26);
      Plot.text(ctx, 'sumber (Indonesia)', 8, 13, { theme: th, size: 10.5, color: th.muted });
      Plot.text(ctx, 'keluaran model (Inggris)', 8, h - 3, { theme: th, size: 10.5, color: th.muted });
      const row = D.M[sel] || [];
      row.forEach((v, j) => { if (v < 0.01) return; const a = top[j], b = bot[sel]; ctx.save(); ctx.strokeStyle = th.violet; ctx.globalAlpha = Math.min(1, 0.25 + v); ctx.lineWidth = 0.6 + 9 * v; ctx.beginPath(); ctx.moveTo(b.x + b.w / 2, b.y); ctx.bezierCurveTo(b.x + b.w / 2, (a.y + b.y) / 2 + 10, a.x + a.w / 2, (a.y + b.y) / 2 - 10, a.x + a.w / 2, a.y + a.h); ctx.stroke(); ctx.restore(); });
      const chip = (b, on, col, weight) => { ctx.save(); ctx.globalAlpha = on ? 0.32 : 0.12; ctx.fillStyle = col; Plot.rrect(ctx, b.x, b.y, b.w, b.h, 5); ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = on ? col : th.line2; ctx.lineWidth = on ? 2 : 1; Plot.rrect(ctx, b.x + 0.5, b.y + 0.5, b.w - 1, b.h - 1, 5); ctx.stroke(); ctx.restore(); Plot.text(ctx, b.t, b.x + b.w / 2, b.y + b.h / 2 + size * 0.36, { theme: th, size, mono: true, weight: weight || 600, align: 'center', color: th.ink }); };
      top.forEach((b, j) => chip(b, (row[j] || 0) >= 0.15, th.yellow));
      bot.forEach((b, i) => chip(b, i === sel, th.accent, i === sel ? 700 : 500));
      geomA = { bot };
    }, { height: 160 });
    const mat = Plot.mount(r('mat'), ({ ctx, w, h, theme: th }) => {
      if (!cur) return;
      const D = cur.D, narrow = w < 560, rot = narrow, labH = rot ? 64 : 24;
      const a = { x0: 4, y0: labH, x1: w - 6, y1: h - 6 };
      a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      const g = Plot.matrix(ctx, a, D.M, { cmap: 'viridis', vmin: 0, vmax: 1, rowLabels: D.rows, values: true, digits: 2, labelSize: narrow ? 10.5 : 11.5, maxLabel: 9, theme: th });
      D.cols.forEach((t, j) => { const x = g.x0 + j * g.cw + g.cw / 2; if (rot) { ctx.save(); ctx.translate(x - 3, labH - 6); ctx.rotate(-Math.PI / 4); Plot.text(ctx, t.length > 10 ? t.slice(0, 9) + '…' : t, 0, 0, { theme: th, size: 10.5, mono: true, color: th.ink2 }); ctx.restore(); } else Plot.text(ctx, Plot.fitText(ctx, [t, t.slice(0, 6) + '…'], g.cw - 2, { theme: th, size: 11.5, mono: true }), x, labH - 8, { theme: th, size: 11.5, mono: true, align: 'center', color: th.ink2 }); });
      ctx.save(); ctx.strokeStyle = th.accent; ctx.lineWidth = 2.2; ctx.strokeRect(g.x0 + 1, g.y0 + sel * g.ch + 1, g.cw * D.cols.length - 2, g.ch - 2); ctx.restore();
      geomM = g;
    }, { height: 300 });
    const setHeights = () => { const D = cur.D, w = mat.w || 600, narrow = w < 560, ch = narrow ? 30 : 34; mat.setHeight((narrow ? 64 : 24) + D.rows.length * ch + 10); };
    const render = () => {
      const i = +c('sent').value, p = A.pairs[i], src = c('src').value, withEos = c('eos').checked, D = alignMatrix(p, src, withEos);
      if (!cur || cur.i !== i) sel = defaultRow(alignMatrix(p, 'h0', false));
      sel = clamp(sel, 0, D.rows.length - 1);
      cur = { i, p, D, src };
      setHeights(); arcs.redraw(); mat.redraw();
      const row = D.M[sel], j = row.indexOf(Math.max(...row)), raw = (src === 'h0' ? p.l6h0 : p.layers_avg[+src])[sel];
      const bleu = TXT.bleu(p.hyp, [p.ref]).score;
      const lab = src === 'h0' ? 'L6_head0' : 'L' + (+src + 1), accOut = A.eval.keluaran[lab], accIn = src === 'h0' ? null : A.eval.masukan[lab];
      r('out').innerHTML = stat(esc(D.rows[sel]) + ' ← ' + esc(D.cols[j]), 'kata sumber dengan bobot terbesar', 'acc') + stat(nf(row[j], 3), 'bobot (baris ' + (withEos ? 'mentah' : 'dinormalkan ulang') + ')') + stat(nf(raw[raw.length - 1], 3), 'massa baris ini ke &lt;/s&gt; (mentah)') + stat(nf(accOut, 3) + (accIn != null ? ' / ' + nf(accIn, 3) : ''), 'akurasi vs 63 tautan emas (keluaran' + (accIn != null ? ' / masukan)' : ')'), 'cyan') + stat(nf(bleu, 2), 'BLEU kalimat (beam 6 vs referensi)');
      const flag = WRONG[i] ? ` <span class="badge ${i === 10 || i === 18 ? 'yellow' : 'red'}">${WRONG[i]}</span>` : '';
      r('sents').innerHTML = `<p class="m09-sent"><b>Sumber:</b> ${esc(p.src)}</p><p class="m09-sent"><b>Model (beam 6):</b> ${esc(p.hyp)}${flag}</p>` + (c('more').checked ? `<p class="m09-sent"><b>Greedy:</b> ${esc(p.hyp_greedy)}</p><p class="m09-sent"><b>Referensi (buatan sendiri):</b> ${esc(p.ref)}</p>` : '');
      const L = src === 'h0' ? 6 : +src + 1;
      r('info').innerHTML = src === 'h0' ? `<h4>Layer 6 · head 0</h4><p class="small mb0">Head yang (diduga kuat) diarahkan guided alignment saat training Marian: paling tajam dan paling akurat (${nf(A.eval.keluaran.L6_head0, 3)} terhadap tautan emas).</p>` : L <= 3 ? `<h4>Layer ${L}: bergeser satu baris</h4><p class="small mb0">Layer bawah menunjuk sumber dari kata yang <b>baru saja ditulis</b> (masukan decoder): akurasi ${nf(A.eval.masukan['L' + L], 3)} bila baris digeser, hanya ${nf(A.eval.keluaran['L' + L], 3)} bila tidak. Massa rata-rata ke &lt;/s&gt;: ${nf(A.eval.massa_eos['L' + L], 3)}.</p>` : `<h4>Layer ${L} (rata-rata 8 head)</h4><p class="small mb0">Layer atas menunjuk sumber dari kata yang <b>akan ditulis</b>: akurasi ${nf(A.eval.keluaran['L' + L], 3)}. Massa rata-rata ke &lt;/s&gt;: ${nf(A.eval.massa_eos['L' + L], 3)}.</p>`;
    };
    const pickA = (e) => { if (!geomA) return; const p = arcs.pos(e), k = geomA.bot.findIndex((b) => p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y - 4 && p.y <= b.y + b.h + 4); if (k > -1 && k !== sel) { sel = k; render(); } };
    const pickM = (e) => { if (!geomM) return; const p = mat.pos(e), cell = geomM.cell(p.x, p.y); if (cell && cell[0] !== sel) { sel = cell[0]; render(); } };
    r('arcs').addEventListener('pointermove', pickA); r('arcs').addEventListener('click', pickA);
    r('mat').addEventListener('pointermove', pickM); r('mat').addEventListener('click', pickM);
    el.addEventListener('change', render);
    render();
    new ResizeObserver(VAI.debounce(() => { if (cur) { setHeights(); } }, 80)).observe(r('mat'));
  });

  /* =====================================================================
     Lab 4 — Attention sebagai rata-rata berbobot (Nadaraya–Watson)
     ===================================================================== */
  /** Bobot untuk satu query. mode: gauss | dotbias | dot */
  const nwWeights = (q, xs, sigma, mode) => { const s2 = sigma * sigma; const sc = xs.map((x) => (mode === 'dot' ? (q * x) / s2 : mode === 'dotbias' ? (q * x) / s2 - (x * x) / (2 * s2) : -((q - x) * (q - x)) / (2 * s2))); return softmax(sc); };
  const nwPredict = (q, pts, sigma, mode) => { const w = nwWeights(q, pts.map((p) => p.x), sigma, mode); return { w, y: w.reduce((s, wi, i) => s + wi * pts[i].y, 0) }; };
  M09.nwPredict = nwPredict;
  const NW5 = () => [[1, 1], [2, 3], [3, 2], [4, 5], [5, 4]].map(([x, y]) => ({ x, y }));
  const noisy = () => { const rng = TXT.rng(7), nrm = normalOf(rng); return Array.from({ length: 30 }, (_, i) => { const x = 0.2 + (5.6 * (i + rng.uniform())) / 30; return { x: +x.toFixed(3), y: +(Math.sin(x) + 0.3 * nrm()).toFixed(3) }; }); };

  VAI.lab('lab-kernel-attention', (el) => {
    const { c, r } = kit(el);
    let pts = NW5(), s100 = false, drag = -1, geo = null;
    const sigma = () => (s100 ? 100 : Number((10 ** +c('lsig').value).toPrecision(2)));
    const yr = () => { const ys = pts.map((p) => p.y); const lo = Math.min(...ys), hi = Math.max(...ys), pad = Math.max(0.6, (hi - lo) * 0.15); return [Math.floor((lo - pad) * 2) / 2, Math.ceil((hi + pad) * 2) / 2]; };
    let res = null;
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme: th }) => {
      if (!res) return;
      const a = Plot.area(w, h, { l: 40, r: 12, t: 26, b: 34 }), Y = yr();
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 6], y: Y, theme: th, xlabel: 'x (key)', xticks: [0, 1, 2, 3, 4, 5, 6] });
      geo = { sx, sy, a };
      const q = +c('q').value, sg = sigma(), mode = c('mode').value, G = 200, xs = [], ys = [];
      for (let k = 0; k <= G; k++) { const x = (6 * k) / G; xs.push(x); ys.push(nwPredict(x, pts, sg, mode).y); }
      Plot.line(ctx, xs, ys, sx, sy, { color: th.cyan, width: 2.4, clip: a });
      ctx.save(); ctx.strokeStyle = th.violet; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(sx(q), a.y0); ctx.lineTo(sx(q), a.y1); ctx.stroke(); ctx.restore();
      pts.forEach((p, i) => { const rr = 3 + 11 * Math.sqrt(res.w[i]); ctx.save(); ctx.globalAlpha = 0.25; ctx.fillStyle = th.violet; ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), rr, 0, 7); ctx.fill(); ctx.restore(); Plot.dot(ctx, sx(p.x), sy(p.y), 3.2, th.ink2); });
      Plot.dot(ctx, sx(q), sy(res.y), 6, th.accent, th.ink);
      const lbl = `ŷ(q) = ${nf(res.y, 4)}`; ctx.save(); ctx.font = `700 12px ${th.mono}`; const lw = ctx.measureText(lbl).width + 10; ctx.restore(); const lx = clamp(sx(q) + 10, a.x0 + 4, a.x1 - lw - 2), ly = clamp(sy(res.y) - 26, a.y0 + 2, a.y1 - 20);
      ctx.save(); ctx.fillStyle = th.panel2; ctx.globalAlpha = 0.9; Plot.rrect(ctx, lx, ly, lw, 19, 5); ctx.fill(); ctx.restore(); Plot.text(ctx, lbl, lx + 5, ly + 14, { theme: th, size: 12, mono: true, weight: 700, color: th.accent });
      Plot.legend(ctx, [{ label: 'ŷ(x) di semua x', color: th.cyan }, { label: 'query q', color: th.violet, dash: [5, 4] }], a.x0 + 4, 16, th);
    }, { height: 300 });
    const bars = Plot.mount(r('bars'), ({ ctx, w, h, theme: th }) => {
      if (!res) return;
      const a = Plot.area(w, h, { l: 40, r: 12, t: 20, b: 26 }), n = pts.length, order = pts.map((p, i) => i).sort((i, j) => pts[i].x - pts[j].x);
      Plot.text(ctx, 'bobot softmax wᵢ (jumlah = 1), urut menurut x', 6, 13, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const sy = Plot.scale(0, 1, a.y1, a.y0); Plot.axes(ctx, a, { x: [0, n], y: [0, 1], theme: th, xticks: [], yticks: [0, 0.5, 1] });
      const bw = a.w / n;
      order.forEach((i, k) => { ctx.fillStyle = th.violet; ctx.globalAlpha = 0.85; ctx.fillRect(a.x0 + k * bw + bw * 0.15, sy(res.w[i]), Math.max(1, bw * 0.7), a.y1 - sy(res.w[i])); ctx.globalAlpha = 1; if (bw >= 30) { Plot.text(ctx, nf(res.w[i], 4), a.x0 + k * bw + bw / 2, sy(res.w[i]) - 3, { theme: th, size: 9.5, mono: true, align: 'center' }); Plot.text(ctx, 'x=' + (+pts[i].x.toFixed(2)).toString().replace('.', ','), a.x0 + k * bw + bw / 2, a.y1 + 14, { theme: th, size: 10, mono: true, align: 'center', color: th.muted }); } });
    }, { height: 150 });
    const compute = () => {
      const q = +c('q').value, sg = sigma(), mode = c('mode').value;
      res = nwPredict(q, pts, sg, mode);
      const g = nwWeights(q, pts.map((p) => p.x), sg, 'gauss'), db = nwWeights(q, pts.map((p) => p.x), sg, 'dotbias'), diff = Math.max(...g.map((x, i) => Math.abs(x - db[i])));
      const imax = res.w.indexOf(Math.max(...res.w));
      r('out').innerHTML = stat(nf(res.y, 4), 'prediksi ŷ(q)', 'acc') + stat(s100 ? '100' : nf(sg, sg < 0.1 ? 3 : 2), 'σ dipakai') + stat(`x = ${nf(pts[imax].x, 2)} · ${nf(res.w[imax], 4)}`, 'key dengan bobot terbesar') + stat(nf(res.w.reduce((s, x) => s + x, 0), 6), 'Σ wᵢ') + stat(diff < 1e-12 ? '< 10⁻¹²' : sci(diff), 'selisih bobot Gaussian vs dot+bias', 'cyan');
      const sc = { gauss: '−(q − xᵢ)² / 2σ²', dotbias: 'q·xᵢ/σ² − xᵢ²/2σ²', dot: 'q·xᵢ/σ² (tanpa bias kunci)' }[mode];
      r('info').innerHTML = `<h4>skorᵢ = ${sc}</h4>` + (pts.length <= 6 ? `<table><tr><td>xᵢ</td><td>yᵢ</td><td>wᵢ</td></tr>${pts.map((p, i) => `<tr><td><code>${nf(p.x, 2)}</code></td><td><code>${nf(p.y, 2)}</code></td><td><code>${nf(res.w[i], 4)}</code></td></tr>`).join('')}</table>` : `<p class="small mb0">${pts.length} titik. ŷ = Σ wᵢ yᵢ.</p>`);
      c('s100').classList.toggle('primary', s100);
      plot.redraw(); bars.redraw();
    };
    const cv = r('plot');
    const near = (p) => { if (!geo) return -1; let best = -1, bd = 12; pts.forEach((q, i) => { const d = Math.hypot(geo.sx(q.x) - p.x, geo.sy(q.y) - p.y); if (d < bd) { bd = d; best = i; } }); return best; };
    cv.addEventListener('pointerdown', (e) => { const p = plot.pos(e), i = near(p); if (i > -1) { drag = i; cv.setPointerCapture(e.pointerId); e.preventDefault(); return; } if (!geo) return; const x = geo.sx.inv(p.x), y = geo.sy.inv(p.y); if (p.x < geo.a.x0 || p.x > geo.a.x1 || p.y < geo.a.y0 || p.y > geo.a.y1) return; if (pts.length >= 12) { VAI.toast('Maksimal 12 titik. Reset dulu untuk menambah.'); return; } pts.push({ x: Math.round(clamp(x, 0, 6) * 10) / 10, y: Math.round(y * 10) / 10 }); compute(); });
    cv.addEventListener('pointermove', (e) => { const p = plot.pos(e); if (drag < 0) { cv.style.cursor = near(p) > -1 ? 'grab' : 'crosshair'; return; } pts[drag] = { x: Math.round(clamp(geo.sx.inv(p.x), 0, 6) * 10) / 10, y: Math.round(geo.sy.inv(p.y) * 10) / 10 }; compute(); });
    cv.addEventListener('pointerup', () => { drag = -1; });
    cv.style.touchAction = 'none';
    c('s100').addEventListener('click', () => { s100 = !s100; compute(); });
    c('noisy').addEventListener('click', () => { pts = noisy(); s100 = false; compute(); });
    c('reset').addEventListener('click', () => { pts = NW5(); s100 = false; c('q').value = 2.6; c('lsig').value = -0.3; c('mode').value = 'gauss'; VAI.refreshControls(el); compute(); });
    el.addEventListener('input', (e) => { if (e.target === c('lsig')) s100 = false; compute(); });
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 5 — Pohon beam search 3D (model mainan R09 + pohon acak)
     ===================================================================== */
  const EOS = '</s>';
  const TOY = { maxLen: 3, toks: ['a', 'b', EOS], P: { '': { a: 0.45, b: 0.30, [EOS]: 0.25 }, a: { a: 0.35, b: 0.25, [EOS]: 0.40 }, b: { a: 0.80, b: 0.10, [EOS]: 0.10 }, 'a a': { a: 0.25, b: 0.25, [EOS]: 0.50 }, 'a b': { a: 0.20, b: 0.20, [EOS]: 0.60 }, 'b a': { a: 0.05, b: 0.05, [EOS]: 0.90 }, 'b b': { a: 0.25, b: 0.25, [EOS]: 0.50 } } };
  /** Pohon acak: token a, b, </s>; panjang maks 4; logit ~ N(0, 1,5²) per simpul (mulberry32 + Box–Muller). */
  const randomModel = (seed) => { const rng = TXT.rng(seed), nrm = normalOf(rng), P = {}, toks = ['a', 'b', EOS]; const rec = (pre, depth) => { const z = toks.map(() => 1.5 * nrm()), p = softmax(z); P[pre.join(' ')] = { a: p[0], b: p[1], [EOS]: p[2] }; if (depth + 1 < 4) ['a', 'b'].forEach((t) => rec(pre.concat(t), depth + 1)); }; rec([], 0); return { maxLen: 4, toks, P }; };
  const lpOf = (n, alpha, norm) => (norm === 'none' || alpha === 0 ? 1 : norm === 'pow' ? n ** alpha : ((5 + n) / 6) ** alpha);
  /** Beam search persis code/beam_search.py: pangkas dengan log-prob mentah, hipotesis selesai keluar, pemenang = skor ternormalisasi. */
  const beamSearch = (Mdl, B, alpha, norm) => {
    let active = [{ seq: [], lp: 0 }]; const finished = [], trace = [];
    for (let step = 1; step <= Mdl.maxLen; step++) {
      const cand = [];
      active.forEach((h) => { const dist = Mdl.P[h.seq.join(' ')]; Mdl.toks.forEach((t) => { const seq = h.seq.concat(t); if (t !== EOS && seq.length >= Mdl.maxLen) return; cand.push({ seq, lp: h.lp + Math.log(dist[t]) }); }); });
      cand.sort((u, v) => v.lp - u.lp);
      const top = cand.slice(0, B); active = [];
      top.forEach((h) => { if (h.seq[h.seq.length - 1] === EOS) finished.push(Object.assign({ score: h.lp / lpOf(h.seq.length, alpha, norm), step }, h)); else active.push(h); });
      trace.push({ step, cand, kept: top });
      if (!active.length) break;
    }
    finished.sort((u, v) => v.score - u.score);
    return { winner: finished[0], finished, trace };
  };
  const exhaustive = (Mdl, alpha, norm) => { const out = []; const rec = (seq, lp) => { const dist = Mdl.P[seq.join(' ')]; Mdl.toks.forEach((t) => { const s2 = seq.concat(t), l2 = lp + Math.log(dist[t]); if (t === EOS) out.push({ seq: s2, lp: l2, score: l2 / lpOf(s2.length, alpha, norm) }); else if (s2.length < Mdl.maxLen) rec(s2, l2); }); }; rec([], 0); out.sort((u, v) => v.score - u.score); return out; };
  M09.beamSearch = beamSearch; M09.exhaustive = exhaustive; M09.TOY = TOY; M09.randomModel = randomModel;
  const seqTxt = (s) => (s.length ? s.join(' ') : '∅');

  VAI.lab('lab-beam-search-3d', (el) => {
    const { c, r } = kit(el);
    const host = el.querySelector('.v3-host');
    const v = V3.create(host, { height: (el.clientWidth || 900) < 600 ? 330 : 440, grid: false, camera: [0, -1.6, 9], help: 'Seret: putar · Scroll: zoom · Arahkan ke tabung atau bola: peluang' });
    let shown = 99, model = TOY, data = null;
    const params = () => ({ B: +c('B').value, alpha: +c('alpha').value, norm: c('norm').value });
    const compute = () => {
      const { B, alpha, norm } = params();
      const bm = beamSearch(model, B, alpha, norm), gr = beamSearch(model, 1, alpha, norm), ex = exhaustive(model, alpha, norm);
      data = { B, alpha, norm, bm, gr, ex };
      return data;
    };
    // tata letak pohon: daun berjarak sama di X, kedalaman ke bawah
    const layoutTree = (Mdl) => {
      const nodes = [], byKey = {}; let cursor = 0; const dx = Mdl.maxLen === 3 ? 0.7 : 0.36, dy = 1.25;
      const rec = (seq, p, depth) => {
        const key = seq.join(' '), done = seq.length && seq[seq.length - 1] === EOS, illegal = !done && seq.length >= Mdl.maxLen;
        const nd = { key, seq, p, depth, done, illegal, kids: [] };
        if (!done && !illegal) { const dist = Mdl.P[key]; Mdl.toks.forEach((t) => { const s2 = seq.concat(t); if (Mdl.maxLen === 4 && t !== EOS && s2.length >= Mdl.maxLen) return; nd.kids.push(rec(s2, dist[t], depth + 1)); }); }
        if (!nd.kids.length) { const wd = illegal ? dx * 0.45 : dx; nd.x = cursor + wd / 2; cursor += wd; } else nd.x = (nd.kids[0].x + nd.kids[nd.kids.length - 1].x) / 2;
        nd.y = -depth * dy; nodes.push(nd); byKey[key] = nd; return nd;
      };
      const root = rec([], 1, 0), shift = root.x;
      nodes.forEach((n) => { n.x -= shift; });
      return { root, nodes, byKey };
    };
    const build = () => {
      if (!v) return;
      const D = data || compute(), T = layoutTree(model), narrow = host.clientWidth < 560, showAll = c('scores').checked;
      v.clear();
      const maxStep = Math.min(shown, D.bm.trace.length);
      const kept = new Set(), cand = new Set();
      D.bm.trace.slice(0, maxStep).forEach((t) => { t.cand.forEach((h) => cand.add(h.seq.join(' '))); t.kept.forEach((h) => kept.add(h.seq.join(' '))); });
      const prefixes = (seq) => seq.map((_, i) => seq.slice(0, i + 1).join(' '));
      const done = maxStep >= D.bm.trace.length;
      const win = done && D.bm.winner ? new Set(prefixes(D.bm.winner.seq)) : new Set();
      const greedy = new Set(prefixes(D.gr.winner.seq));
      const opt = new Set(prefixes(D.ex[0].seq));
      const finishedShown = new Set(D.bm.finished.filter((f) => f.step <= maxStep).map((f) => f.seq.join(' ')));
      const P3 = (n, z) => [n.x, n.y, z || 0];
      T.nodes.forEach((n) => {
        if (!n.seq.length) return;
        const parent = T.byKey[n.seq.slice(0, -1).join(' ')], key = n.key, rad = 0.012 + 0.07 * n.p;
        const tip = `<b>${esc(seqTxt(n.seq))}</b>P(${esc(n.seq[n.seq.length - 1])} | ${esc(seqTxt(n.seq.slice(0, -1)))}) = ${nf(n.p, 3)}<br>P kumulatif = ${nf(Math.exp(n.seq.reduce((s, t, i) => s + Math.log(T.byKey[n.seq.slice(0, i + 1).join(' ')].p), 0)), 4)}`;
        if (n.illegal) { v.tube([P3(parent), P3(n)], { radius: 0.006, color: '--muted', opacity: 0.18 }); return; }
        const inBeam = kept.has(key), seen = cand.has(key);
        v.tube([P3(parent), P3(n)], { radius: rad, color: win.has(key) ? '--cyan' : inBeam ? '--cyan' : '--muted', opacity: win.has(key) ? 1 : inBeam ? 0.75 : seen ? 0.45 : 0.16, tip });
        if (greedy.has(key)) v.tube([P3(parent, 0.13), P3(n, 0.13)], { radius: 0.022, color: '--orange', opacity: 0.95 });
        if (opt.has(key)) v.tube([P3(parent, -0.13), P3(n, -0.13)], { radius: 0.022, color: '--green', opacity: 0.95 });
      });
      v.sphere({ r: 0.15, pos: [T.root.x, T.root.y, 0], color: '--accent', tip: '<b>&lt;s&gt;</b>akar: awal kalimat' });
      v.label('<s>', [T.root.x, T.root.y + 0.34, 0], { cls: 'plain small' });
      T.nodes.forEach((n) => {
        if (!n.seq.length || n.illegal) return;
        const key = n.key, cum = Math.exp(n.seq.reduce((s, t, i) => s + Math.log(T.byKey[n.seq.slice(0, i + 1).join(' ')].p), 0)), isWin = win.has(key) && n.done, isFin = finishedShown.has(key);
        const color = isWin ? '--cyan' : opt.has(key) && n.done ? '--green' : kept.has(key) ? '--cyan' : '--muted';
        const rr = isWin ? 0.17 : n.done ? 0.1 : 0.07;
        const f = D.bm.finished.find((h) => h.seq.join(' ') === key), sc = n.done ? (f ? f.score : Math.log(cum) / lpOf(n.seq.length, D.alpha, D.norm)) : null;
        v.sphere({ r: rr, pos: [n.x, n.y, 0], color, opacity: kept.has(key) || n.done ? 1 : 0.35, emissive: isWin ? '--cyan' : null, tip: `<b>${esc(seqTxt(n.seq))}</b>P kumulatif ${nf(cum, 4)}${sc != null ? `<br>skor ${D.norm === 'none' ? 'log P' : 'ternormalisasi'} ${nf(sc, 4)}` : ''}` });
        const important = isWin || (opt.has(key) && n.done) || (greedy.has(key) && n.done) || (model === TOY && (kept.has(key) || n.depth === 1)) || isFin;
        if (showAll || important) {
          const tok = n.seq[n.seq.length - 1], txt = n.done ? (narrow ? nf(cum, 3) : `${seqTxt(n.seq)} · ${nf(cum, 3)}`) : (narrow ? `${tok} ${nf(cum, 2)}` : `${tok} · ${nf(cum, 3)}`);
          v.label(txt + (n.done && sc != null && D.norm !== 'none' && (showAll || isWin) ? ` (${nf(sc, 3)})` : ''), [n.x, n.y - (n.done ? 0.36 : 0.3), 0], { cls: isWin ? 'small' : 'plain small' });
        }
      });
      if (!build.fitted || build.lastModel !== model) { v.fit(null, 1.06, [0, 0.12, 1]); build.fitted = true; build.lastModel = model; }
    };
    const table = () => {
      const D = data, maxStep = Math.min(shown, D.bm.trace.length);
      const fmt = (h) => `${esc(seqTxt(h.seq))} <code>${nf(Math.exp(h.lp), 4)}</code>`;
      r('info').innerHTML = `<h4>Beam B = ${D.B}${D.norm === 'none' ? '' : `, ${D.norm === 'pow' ? '|Y|^α' : 'GNMT'} α = ${nf(D.alpha, 2)}`}</h4><table>${D.bm.trace.slice(0, maxStep).map((t) => `<tr><td>langkah ${t.step}</td><td>${t.kept.map(fmt).join('<br>')}</td></tr>`).join('')}</table>` + (maxStep >= D.bm.trace.length ? `<p class="small mb0">Selesai: ${D.bm.finished.map((f) => `${esc(seqTxt(f.seq))} (${nf(f.score, 4)})`).join(', ')}</p>` : '<p class="small mb0">Klik "Langkah" untuk lanjut.</p>');
      const bw = D.bm.winner, ex = D.ex[0], gr = D.gr.winner, same = bw && bw.seq.join(' ') === ex.seq.join(' ');
      r('out').innerHTML = stat(`${esc(seqTxt(gr.seq))} · P ${nf(Math.exp(gr.lp), 3)}`, 'greedy (B = 1)') + stat(bw ? `${esc(seqTxt(bw.seq))} · P ${nf(Math.exp(bw.lp), 3)}` : '–', `pemenang beam B = ${D.B}`, 'cyan') + stat(bw ? nf(bw.score, 4) : '–', D.norm === 'none' ? 'log P pemenang' : 'skor ternormalisasi pemenang', 'acc') + stat(`${esc(seqTxt(ex.seq))} · P ${nf(Math.exp(ex.lp), 3)}`, `optimum menyeluruh (skor ${nf(ex.score, 4)})`, 'good') + stat(same ? 'ya' : 'tidak', 'beam = optimum?');
    };
    const refresh = (resetFit) => { r('alpha-ctrl').style.display = c('norm').value === 'none' ? 'none' : ''; compute(); if (resetFit) build.fitted = false; build(); table(); };
    c('model').addEventListener('change', () => { const m = c('model').value; model = m === 'toy' ? TOY : randomModel(+m.slice(1)); shown = 99; refresh(true); });
    c('step').addEventListener('click', () => { const L = data.bm.trace.length; shown = shown >= L ? 1 : shown + 1; build(); table(); });
    c('full').addEventListener('click', () => { shown = 99; build(); table(); });
    c('scores').addEventListener('change', () => { build(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') { shown = 99; refresh(false); } }, 60));
    c('norm').addEventListener('change', () => { shown = 99; refresh(false); });
    refresh(true);
    if (!v) table();
  });

  /* =====================================================================
     Lab 6 — BLEU langkah demi langkah (TXT.bleu = sacreBLEU 2.6.0)
     ===================================================================== */
  const PRESETS = [
    { nama: 'BLEU-2 kucing', hyp: 'The black cat sleeps in the kitchen.', refs: ['The black cat is sleeping in the kitchen.'], n: 2 },
    { nama: 'BLEU-4 kucing', hyp: 'The black cat sleeps in the kitchen.', refs: ['The black cat is sleeping in the kitchen.'], n: 4 },
    { nama: 'sinonim Mom/Mother', hyp: 'Mom cooked fried rice for us.', refs: ['Mother cooked fried rice for us.'], n: 4 },
    { nama: 'salah makna Dewi', hyp: 'It was read by a goddess.', refs: ['The book was read by Dewi.'], n: 4 },
    { nama: 'dapat diterima: My home…', hyp: 'My home is near school.', refs: ['My house is near the school.'], n: 4 },
    { nama: "don't vs do not", hyp: "I don't like hot coffee.", refs: ['I do not like hot coffee.'], n: 4 },
    { nama: 'Papineni the×7', hyp: 'the the the the the the the', refs: ['the cat is on the mat', 'there is a cat on the mat'], n: 4 },
    { nama: 'urutan acak', hyp: 'kitchen the in sleeps cat black The .', refs: ['The black cat is sleeping in the kitchen.'], n: 4 },
    { nama: 'pendek benar', hyp: 'The cat sleeps.', refs: ['The black cat is sleeping in the kitchen.'], n: 4 },
    { nama: 'identik', hyp: 'They went to the beach yesterday.', refs: ['They went to the beach yesterday.'], n: 4 },
  ];
  /** Status tiap n-gram kandidat untuk orde n: ok (terhitung), clip (melebihi jumlah di referensi), none (tidak ada). */
  const ngramStatus = (h, R, n) => {
    const grams = []; for (let i = 0; i + n <= h.length; i++) grams.push(h.slice(i, i + n).join(' '));
    const maxRef = new Map(); R.forEach((r) => { const cnt = new Map(); for (let i = 0; i + n <= r.length; i++) { const g = r.slice(i, i + n).join(' '); cnt.set(g, (cnt.get(g) || 0) + 1); } cnt.forEach((v2, g) => maxRef.set(g, Math.max(maxRef.get(g) || 0, v2))); });
    const used = new Map();
    return grams.map((g) => { const m = maxRef.get(g) || 0, u = used.get(g) || 0; used.set(g, u + 1); return { g, st: m === 0 ? 'none' : u < m ? 'ok' : 'clip' }; });
  };
  M09.ngramStatus = ngramStatus;

  VAI.lab('lab-bleu', (el) => {
    const { c, r } = kit(el), A = ALIGN();
    const pairs = A ? A.pairs : [];
    c('preset').innerHTML = PRESETS.map((p, i) => `<option value="p${i}">${esc(p.nama)}</option>`).join('') + (pairs.length ? '<optgroup label="Aset marian-align: beam 6 vs referensi">' + pairs.map((p, i) => `<option value="a${i}">${i + 1}. ${esc(p.hyp)}</option>`).join('') + '</optgroup>' : '');
    const load = () => { const v = c('preset').value, P = v[0] === 'p' ? PRESETS[+v.slice(1)] : { hyp: pairs[+v.slice(1)].hyp, refs: [pairs[+v.slice(1)].ref], n: 4 }; c('hyp').value = P.hyp; c('refs').value = P.refs.join('\n'); c('n').value = P.n; c('show').value = Math.min(+c('show').value, P.n); VAI.refreshControls(el); };
    const opts = () => { const [tok, smooth] = c('cfg').value.split('|'); return { maxN: +c('n').value, tokenize: tok, smooth, lowercase: c('lc').checked }; };
    const toks = (s, o) => { s = o.lowercase ? s.toLowerCase() : s; return o.tokenize === 'none' ? s.split(/\s+/).filter(Boolean) : TXT.tok13a(s); };
    const compute = () => {
      const o = opts(), corpus = c('corpus').checked;
      ['preset', 'hyp', 'refs', 'show'].forEach((k) => { c(k).closest('label').style.display = corpus ? 'none' : ''; });
      if (+c('show').value > o.maxN) { c('show').value = o.maxN; VAI.refreshControls(el); }
      let b, tokHtml = '';
      if (corpus) {
        b = TXT.bleu(pairs.map((p) => p.hyp), pairs.map((p) => [p.ref]), Object.assign({ corpus: true }, o));
        tokHtml = `<p class="m09-sent"><b>Mode korpus:</b> 20 kalimat aset (keluaran beam 6 opus-mt-id-en vs referensi buatan sendiri). Count dan total dijumlahkan dulu untuk seluruh korpus, baru skor dihitung; effective order mati.</p>`;
      } else {
        const hyp = c('hyp').value, refs = c('refs').value.split('\n').map((s) => s.trim()).filter(Boolean).slice(0, 3);
        if (!refs.length) refs.push('');
        b = TXT.bleu(hyp, refs, o);
        const h = toks(hyp, o), R = refs.map((x) => toks(x, o)), n = +c('show').value, S = ngramStatus(h, R, n);
        const refGrams = new Set(); S.forEach((s) => { if (s.st !== 'none') refGrams.add(s.g); });
        const refHtml = R.map((rt, ri) => { const mark = new Array(rt.length).fill(false); for (let i = 0; i + n <= rt.length; i++) if (refGrams.has(rt.slice(i, i + n).join(' '))) for (let k = i; k < i + n; k++) mark[k] = true; return `<div class="m09-chips" aria-label="token referensi ${ri + 1}">${rt.map((t, k) => `<span class="m09-chip${mark[k] ? ' ref' : ''}">${esc(t)}</span>`).join('') || '<span class="m09-chip">∅</span>'}</div>`; }).join('');
        tokHtml = `<p class="m09-sent"><b>Token kandidat</b> (${h.length})</p><div class="m09-chips">${h.map((t) => `<span class="m09-chip">${esc(t)}</span>`).join('') || '<span class="m09-chip">∅</span>'}</div>` +
          `<p class="m09-sent"><b>${n}-gram kandidat</b>: <span class="m09-chip ok">cocok</span> <span class="m09-chip clip">terpotong</span> <span class="m09-chip">tidak ada</span></p><div class="m09-chips">${S.map((s) => `<span class="m09-chip${s.st === 'none' ? '' : ' ' + s.st}">${esc(s.g)}</span>`).join('') || '<span class="m09-chip">(kandidat lebih pendek dari n)</span>'}</div>` +
          `<p class="m09-sent"><b>Referensi</b> (token yang ikut ${n}-gram cocok berwarna)</p>${refHtml}`;
      }
      r('tokens').innerHTML = tokHtml;
      const N = o.maxN, eff = b.effOrder || N;
      const rows = Array.from({ length: N }, (_, k) => { const pc = b.correct[k], tt = b.total[k], p = b.precisions[k], inEff = k < eff; return `<tr><td>${k + 1}-gram</td><td>${pc} / ${tt}</td><td>${tt ? nf(pc / tt, 4) : '–'}</td><td>${inEff ? nf(p / 100, 4) + (pc === 0 && p > 0 ? ' <span class="muted">(smoothing)</span>' : '') : '<span class="muted">di luar orde efektif</span>'}</td></tr>`; }).join('');
      const bpTxt = b.sysLen < b.refLen ? `c = ${b.sysLen} ≤ r = ${b.refLen} → BP = e<sup>1 − ${b.refLen}/${b.sysLen}</sup> = ${nf(b.bp, 4)}` : `c = ${b.sysLen} &gt; r = ${b.refLen}${b.sysLen === b.refLen ? ' (sama panjang)' : ''} → BP = 1`;
      r('table').innerHTML = `<table class="m09-calc"><thead><tr><th>orde</th><th>cocok / total</th><th>presisi</th><th>p_n dipakai</th></tr></thead><tbody>${rows}</tbody></table><p class="small" style="margin:8px 0 0">${bpTxt}. Rata-rata geometrik ${eff} orde × BP = <b>${nf(b.score, 4)}</b></p><p class="small mb0"><code style="overflow-wrap:anywhere">${b.signature}</code></p>`;
      r('out').innerHTML = stat(nf(b.score, 4), 'BLEU (×100)', 'acc') + stat(nf(b.bp, 4), 'brevity penalty') + stat(b.precisions.slice(0, N).map((p) => nf(p, 1)).join(' / '), 'p₁ … p_N (×100)') + stat(`${b.sysLen} / ${b.refLen}`, 'panjang c / r', 'cyan');
    };
    c('preset').addEventListener('change', () => { load(); compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target !== c('preset')) compute(); }, 80));
    el.addEventListener('change', (e) => { if (e.target !== c('preset')) compute(); });
    load(); compute();
  });

  /* ---------- selftest: dipakai QA. Nilai acuan dari riset R09 §7 dan skrip Python modul ini ---------- */
  M09.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [];
    // lab-bottleneck: rekaman (data persis) + model kapasitas di browser vs numpy (galat MC)
    out.push(row('lab-bottleneck', 'rekaman salin tanpa attention, panjang 8', REK.copy_no_attn.acc[7], 0.6662, 0), row('lab-bottleneck', 'rekaman salin dengan attention, panjang 12', REK.copy_attn.acc[11], 0.985, 0), row('lab-bottleneck', 'rekaman balik dengan attention, panjang 16', REK.reverse_attn.acc[15], 0.1978, 0));
    out.push(row('lab-bottleneck', 'kapasitas d=32 T=4 (numpy 0,902)', capAcc(32, 8, 4, 300, 1), 0.902, 0.03), row('lab-bottleneck', 'kapasitas d=32 T=8 (numpy 0,682)', capAcc(32, 8, 8, 300, 1), 0.682, 0.03), row('lab-bottleneck', 'kapasitas d=32 T=16 (numpy 0,488)', capAcc(32, 8, 16, 300, 1), 0.488, 0.03), row('lab-bottleneck', 'kapasitas d=16 T=8 (numpy 0,500)', capAcc(16, 8, 8, 300, 1), 0.5, 0.03), row('lab-bottleneck', 'T = 1 selalu benar', capAcc(16, 8, 1, 100, 1), 1, 0));
    // lab-attention-aditif
    const P = DEF(), ad = attnCompute('aditif', P), dt = attnCompute('dot', P), ge = attnCompute('general', P), co = attnCompute('concat', P);
    out.push(row('lab-attention-aditif', 'aditif e₁', ad.e[0], 1.7482, 1e-4), row('lab-attention-aditif', 'aditif α₁', ad.alpha[0], 0.5736, 1e-4), row('lab-attention-aditif', 'aditif α₃', ad.alpha[2], 0.2678, 1e-4), row('lab-attention-aditif', 'aditif c₁', ad.c[0], 0.8415, 1e-4), row('lab-attention-aditif', 'aditif c₂', ad.c[1], 0.4264, 1e-4));
    out.push(row('lab-attention-aditif', 'dot α₁', dt.alpha[0], 0.6285, 1e-4), row('lab-attention-aditif', 'dot c₁', dt.c[0], 0.8598, 1e-4), row('lab-attention-aditif', 'general α₁', ge.alpha[0], 0.7818, 1e-4), row('lab-attention-aditif', 'general c₂', ge.c[1], 0.2182, 1e-4), row('lab-attention-aditif', 'concat = aditif (selisih maks α)', Math.max(...co.alpha.map((x, j) => Math.abs(x - ad.alpha[j]))), 0, 1e-12));
    const z0 = attnCompute('dot', Object.assign(DEF(), { s: [0, 0] })), z5 = attnCompute('dot', Object.assign(DEF(), { s: [5, -10] }));
    out.push(row('lab-attention-aditif', 's = (0, 0), dot: α₁ = 1/3', z0.alpha[0], 1 / 3, 1e-9), row('lab-attention-aditif', 's = (0, 0), dot: c₁', z0.c[0], 0.6667, 1e-4), row('lab-attention-aditif', 's = (5, −10), dot: α₁', z5.alpha[0], 0.9999543, 1e-6), row('lab-attention-aditif', 's = (5, −10), dot: α₃', z5.alpha[2], 0.0000454, 1e-6));
    // lab-alignment (aset nyata; R09 §7.2, toleransi 0,0015 karena pembulatan 3 desimal ulang)
    const A = ALIGN();
    if (A) {
      const cell = (i, rw, cl) => { const p = A.pairs[i]; return p.l6h0[p.tgt_words.indexOf(rw)][p.src_words.indexOf(cl)]; };
      out.push(row('lab-alignment', 'kalimat 1: black ← hitam', cell(0, 'black', 'hitam'), 0.956, 0.0015), row('lab-alignment', 'kalimat 1: cat ← Kucing', cell(0, 'cat', 'Kucing'), 0.969, 0.0015), row('lab-alignment', 'kalimat 1: The ← Kucing', cell(0, 'The', 'Kucing'), 0.416, 0.0015));
      out.push(row('lab-alignment', 'kalimat 10: nearest ← terdekat', cell(9, 'nearest', 'terdekat'), 0.817, 0.0015), row('lab-alignment', 'kalimat 10: train ← kereta', cell(9, 'train', 'kereta'), 0.923, 0.0015), row('lab-alignment', 'kalimat 10: station ← stasiun', cell(9, 'station', 'stasiun'), 0.873, 0.0015));
      out.push(row('lab-alignment', 'kalimat 8: goddess ← Dewi', cell(7, 'goddess', 'Dewi'), 0.939, 0.0015), row('lab-alignment', 'kalimat 8: It ← Buku', cell(7, 'It', 'Buku'), 0.48, 0.0015));
      const D1 = alignMatrix(A.pairs[0], 'h0', false);
      out.push(row('lab-alignment', 'normalisasi ulang tanpa </s>: black ← hitam', D1.M[D1.rows.indexOf('black')][D1.cols.indexOf('hitam')], 0.957, 0.0015), row('lab-alignment', 'akurasi L6-head0 vs tautan emas', A.eval.keluaran.L6_head0, 0.905, 0.0005), row('lab-alignment', 'akurasi L1 bila baris digeser (masukan)', A.eval.masukan.L1, 0.984, 0.0005));
    } else out.push({ lab: 'lab-alignment', name: 'aset marian-align dimuat', got: 0, exp: 1, tol: 0, pass: false });
    // lab-kernel-attention (R09 §7.4)
    const pts = NW5();
    out.push(row('lab-kernel-attention', 'q = 2,6; σ = 0,5 → ŷ', nwPredict(2.6, pts, 0.5, 'gauss').y, 2.4362, 1e-4), row('lab-kernel-attention', 'q = 2,6; σ = 0,5 → w₃', nwPredict(2.6, pts, 0.5, 'gauss').w[2], 0.5862, 1e-4), row('lab-kernel-attention', 'q = 2,6; σ = 1 → ŷ', nwPredict(2.6, pts, 1, 'gauss').y, 2.7275, 1e-4), row('lab-kernel-attention', 'q = 2,6; σ = 0,1 → ŷ (tetangga terdekat)', nwPredict(2.6, pts, 0.1, 'gauss').y, 2, 1e-4));
    out.push(row('lab-kernel-attention', 'q = 2,6; σ = 100 → ŷ (rata-rata)', nwPredict(2.6, pts, 100, 'gauss').y, 3, 1e-4), row('lab-kernel-attention', 'q = 4,5; σ = 0,5 → ŷ', nwPredict(4.5, pts, 0.5, 'gauss').y, 4.4773, 1e-4));
    const gw = nwWeights(2.6, pts.map((p) => p.x), 0.5, 'gauss'), dw = nwWeights(2.6, pts.map((p) => p.x), 0.5, 'dotbias');
    out.push(row('lab-kernel-attention', 'Gaussian = dot + bias (selisih maks bobot)', Math.max(...gw.map((x, i) => Math.abs(x - dw[i]))), 0, 1e-12), row('lab-kernel-attention', 'dot saja: ŷ = 4,0 (key besar menyedot bobot)', nwPredict(2.6, pts, 0.5, 'dot').y, 4, 1e-4), row('lab-kernel-attention', 'σ = 0,05 tidak NaN', Number.isFinite(nwPredict(2.6, pts, 0.05, 'gauss').y) ? 1 : 0, 1, 0));
    // lab-beam-search-3d (R09 §7.5)
    const pick = (B, a, n) => beamSearch(TOY, B, a, n).winner;
    out.push(row('lab-beam-search-3d', 'tanpa norm: B=1 → a </s> (P 0,18)', Math.exp(pick(1, 0, 'none').lp), 0.18, 1e-9), row('lab-beam-search-3d', 'tanpa norm: B=2 → b a </s> (P 0,216)', pick(2, 0, 'none').seq.join(' ') === 'b a </s>' ? Math.exp(pick(2, 0, 'none').lp) : 0, 0.216, 1e-9), row('lab-beam-search-3d', 'tanpa norm: B=3 → </s> (P 0,25)', pick(3, 0, 'none').seq.join(' ') === '</s>' ? Math.exp(pick(3, 0, 'none').lp) : 0, 0.25, 1e-9));
    out.push(row('lab-beam-search-3d', '|Y|^1: B=1 skor', pick(1, 1, 'pow').score, -0.8574, 1e-4), row('lab-beam-search-3d', '|Y|^1: B=3 skor (b a </s>)', pick(3, 1, 'pow').score, -0.5108, 1e-4), row('lab-beam-search-3d', 'GNMT 0,6: B=1 skor', pick(1, 0.6, 'gnmt').score, -1.5633, 1e-4), row('lab-beam-search-3d', 'GNMT 0,6: B=3 skor (b a </s>)', pick(3, 0.6, 'gnmt').score, -1.2895, 1e-4));
    out.push(row('lab-beam-search-3d', 'GNMT 0,2: B=3 → </s> (−1,3863)', pick(3, 0.2, 'gnmt').seq.join(' ') === '</s>' ? pick(3, 0.2, 'gnmt').score : 0, -1.3863, 1e-4), row('lab-beam-search-3d', 'GNMT 1,0: B=2 skor', pick(2, 1, 'gnmt').score, -1.1494, 1e-4));
    let lo = 0.2, hi = 0.6; for (let k = 0; k < 40; k++) { const mid = (lo + hi) / 2; if (pick(3, mid, 'gnmt').seq.join(' ') === '</s>') lo = mid; else hi = mid; }
    out.push(row('lab-beam-search-3d', 'ambang α* GNMT (bisection)', (lo + hi) / 2, 0.3485, 1e-3));
    const inv = [34, 161, 111].every((sd) => { const Mdl = randomModel(sd), w = beamSearch(Mdl, 99, 0, 'none').winner, e = exhaustive(Mdl, 0, 'none')[0]; return w.seq.join(' ') === e.seq.join(' '); });
    out.push(row('lab-beam-search-3d', 'pohon acak: B besar = menyeluruh (seed 34, 161, 111)', inv ? 1 : 0, 1, 0));
    out.push(row('lab-beam-search-3d', 'seed 111: B = 4 pun keliru (P 0,0784 vs optimum 0,1466)', Math.exp(beamSearch(randomModel(111), 4, 0, 'none').winner.lp), 0.0784, 1e-4));
    // lab-bleu (R09 §7.6; sacrebleu 2.6.0)
    const bl = (h, rf, o) => TXT.bleu(h, rf, o || {}).score;
    out.push(row('lab-bleu', 'BLEU-2 kucing', bl('The black cat sleeps in the kitchen.', ['The black cat is sleeping in the kitchen.'], { maxN: 2 }), 69.7675, 1e-4), row('lab-bleu', 'BLEU-4 kucing', bl('The black cat sleeps in the kitchen.', ['The black cat is sleeping in the kitchen.']), 44.1248, 1e-4), row('lab-bleu', 'sinonim Mom/Mother', bl('Mom cooked fried rice for us.', ['Mother cooked fried rice for us.']), 80.9107, 1e-4));
    out.push(row('lab-bleu', 'salah makna Dewi', bl('It was read by a goddess.', ['The book was read by Dewi.']), 26.2691, 1e-4), row('lab-bleu', 'Papineni the×7', bl('the the the the the the the', ['the cat is on the mat', 'there is a cat on the mat']), 7.8098, 1e-4), row('lab-bleu', 'pendek benar (BP 0,2865)', bl('The cat sleeps.', ['The black cat is sleeping in the kitchen.']), 6.023, 1e-4), row('lab-bleu', 'identik', bl('They went to the beach yesterday.', ['They went to the beach yesterday.']), 100, 1e-9), row('lab-bleu', 'kuis 7: BLEU-2 the cat sat on', bl('the cat sat on', ['the cat is on the mat'], { maxN: 2 }), 30.3265, 1e-4));
    const pl = ngramStatus(TXT.tok13a('the the the the the the the'), [TXT.tok13a('the cat is on the mat'), TXT.tok13a('there is a cat on the mat')], 1);
    out.push(row('lab-bleu', 'clipping the×7: 2 cocok, 5 terpotong', pl.filter((s) => s.st === 'ok').length * 10 + pl.filter((s) => s.st === 'clip').length, 25, 0));
    if (A) { const H = A.pairs.map((p) => p.hyp), Hg = A.pairs.map((p) => p.hyp_greedy), R = A.pairs.map((p) => [p.ref]); out.push(row('lab-bleu', 'korpus 20 kalimat beam 6', TXT.bleu(H, R, { corpus: true }).score, 51.4037, 1e-4), row('lab-bleu', 'korpus 20 kalimat greedy', TXT.bleu(Hg, R, { corpus: true }).score, 53.2787, 1e-4)); }
    return out;
  };
})();
