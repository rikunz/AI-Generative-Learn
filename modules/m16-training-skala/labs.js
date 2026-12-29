/* =========================================================================
   M16 · Training Skala Besar & Scaling Laws — lab interaktif + VAI.m16.selftest
   Semua angka dihitung di browser dari rumus riset R16 §2/§7, atau dimuat dari aset checkpoint-training
   (inferensi CPU Pythia-14m) dan data bersumber bertanggal (sidecar research/data/R16-training-skala.json).
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const fx = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }).replace(/^-/, '−');
  const ix = (v) => Math.round(v).toLocaleString('id-ID');
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const sup = (e) => String(e).split('').map((c) => SUP[c] || c).join('');
  /** 5,76·10²³ */
  const sci = (v, d = 2) => { if (!isFinite(v)) return '–'; if (v === 0) return '0'; let e = Math.floor(Math.log10(Math.abs(v))), m = v / 10 ** e; if (Math.abs(+m.toFixed(d)) >= 10) { m /= 10; e += 1; } return fx(m, d) + '·10' + sup(e); };
  /** parameter/token: 32,2B, 2,98T, 124,4M */
  const cnt = (v) => (v >= 1e12 ? fx(v / 1e12, 2) + 'T' : v >= 1e9 ? fx(v / 1e9, v >= 1e11 ? 0 : v >= 1e10 ? 1 : 2) + 'B' : v >= 1e6 ? fx(v / 1e6, 1) + 'M' : ix(v));
  const gjf = (v) => (v >= 1e7 ? fx(v / 1e6, 2) + ' juta' : v >= 1000 ? ix(v) : fx(v, 2));   // GPU-jam
  const usd = (v) => (v >= 1e9 ? '$' + fx(v / 1e9, 2) + ' miliar' : v >= 1e6 ? '$' + fx(v / 1e6, 2) + ' juta' : v >= 1e4 ? '$' + ix(v) : '$' + fx(v, 2));
  const rp = (v) => (v >= 1e12 ? 'Rp ' + fx(v / 1e12, 2) + ' triliun' : v >= 1e9 ? 'Rp ' + fx(v / 1e9, 2) + ' miliar' : v >= 1e6 ? 'Rp ' + fx(v / 1e6, 2) + ' juta' : 'Rp ' + ix(v));
  const gbf = (v) => (v >= 1000 ? fx(v / 1000, 2) + ' TB' : fx(v, 2) + ' GB');
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const showIf = (el, on) => { if (el) el.style.display = on ? '' : 'none'; };

  /* =====================================================================
     INTI 1 — scaling law Chinchilla (Hoffmann dkk. 2022; Besiroglu dkk. 2024)
     ===================================================================== */
  const KONS = {
    hoffmann_bulat: { E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28, label: 'Hoffmann dibulatkan' },
    hoffmann_tex: { E: 1.6934, A: 406.4, B: 410.7, alpha: 0.3392, beta: 0.2849, label: 'Hoffmann nilai TeX' },
    besiroglu2024: { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658, label: 'Besiroglu dkk. 2024' },
  };
  const SL = {
    L: (k, N, D) => k.E + k.A / N ** k.alpha + k.B / D ** k.beta,
    opt(k, C) { const a = k.alpha, b = k.beta, G = ((a * k.A) / (b * k.B)) ** (1 / (a + b)), N = G * (C / 6) ** (b / (a + b)), D = C / (6 * N); return { N, D, L: SL.L(k, N, D), a: b / (a + b), G }; },
  };
  // model nyata (N, D dari paper; sidecar vektor_uji_chinchilla.model_nyata). MoE memakai N aktif.
  const MODELS = [
    { n: 'GPT-3 175B', s: 'GPT-3', N: 175e9, D: 300e9 }, { n: 'Gopher 280B', s: 'Gopher', N: 280e9, D: 300e9 },
    { n: 'Chinchilla 70B', s: 'Chinchilla', N: 70e9, D: 1.4e12 }, { n: 'Llama 2 70B', s: 'Llama 2', N: 70e9, D: 2e12 },
    { n: 'Llama 3 405B', s: 'Llama 3', N: 405e9, D: 15.6e12 }, { n: 'Pythia 12B', s: 'Pythia', N: 12e9, D: 299892736000 },
    { n: 'DeepSeek-V3 (37B aktif)*', s: 'DSV3*', N: 37e9, D: 14.8e12, moe: true },
  ];
  // posisi label tiap model di peta kontur (dx, dy piksel); dx negatif = rata kanan
  const LABEL_OFF = { 'GPT-3': [-8, 15], Gopher: [8, 4], Chinchilla: [8, 13], 'Llama 2': [8, -8], 'Llama 3': [8, -4], Pythia: [-8, 4], 'DSV3*': [-8, -6] };

  /* =====================================================================
     HERO — tiga kurva isoFLOP (konstanta Hoffmann dibulatkan): untuk compute tetap ada N terbaik
     ===================================================================== */
  VAI.lab('hero-m16', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Tiga kurva isoFLOP Chinchilla: loss terhadap ukuran model untuk compute tetap; titik bergerak di kurva anggaran Gopher');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'L̂(N, D) Hoffmann dkk. 2022 · D = C/(6N)'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), K = KONS.hoffmann_bulat, BUD = [[1e21, '10²¹'], [5.76e23, '5,76·10²³'], [3.8e25, '3,8·10²⁵']];
    let w = 300, h = 300, u = 0.5, dir = 1, running = !reduced(), visible = true, last = 0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const theme = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const cols = [theme.violet, theme.accent, theme.cyan], leg = BUD.map(([, lab], k) => ({ label: 'C = ' + lab + (k === 1 ? ' (Gopher)' : ''), color: cols[k] }));
      Plot.text(ctx, Plot.fitText(ctx, ['Compute tetap → ada ukuran model terbaik', 'Compute tetap → ada N terbaik'], w - 20, { size: 13, weight: 700, theme }), w / 2, 22, { theme, align: 'center', size: 13, weight: 700, color: theme.ink });
      const lrows = Plot.legendRows(ctx, leg, w - 60, theme).length;
      const a = { x0: 46, y0: 52 + 16 * lrows, x1: w - 14, y1: h - 96 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      Plot.legendWrap(ctx, leg, 50, 46, w - 60, theme);
      const { sx, sy } = Plot.axes(ctx, a, { x: [1e8, 3e12], y: [1.75, 2.75], xlog: true, theme, yticks: [1.8, 2.0, 2.2, 2.4, 2.6], xticks: [1e8, 1e9, 1e10, 1e11, 1e12], yfmt: (v) => fx(v, 1) });
      Plot.text(ctx, 'loss', 8, a.y0 - 6, { theme, size: 11, color: theme.muted });
      Plot.text(ctx, 'parameter N →', a.x1 - 2, a.y1 - 6, { theme, size: 11, align: 'right', color: theme.muted });
      BUD.forEach(([C], k) => {
        const xs = [], ys = []; for (let e = 8; e <= 12.48; e += 0.02) { const N = 10 ** e, D = C / (6 * N); if (D < 1e9) break; xs.push(N); ys.push(SL.L(K, N, D)); }
        Plot.line(ctx, xs, ys, sx, sy, { color: cols[k], width: k === 1 ? 2.6 : 1.8, alpha: k === 1 ? 1 : 0.85, clip: a });
        const o = SL.opt(K, C); if (o.L > 1.75 && o.L < 2.75) Plot.dot(ctx, sx(o.N), sy(o.L), 4.5, cols[k]);
      });
      // Gopher dan Chinchilla (dekat anggaran 5,76·10²³)
      [['Gopher 280B', 280e9, 300e9], ['Chinchilla 70B', 70e9, 1.4e12]].forEach(([n, N, D], k) => { const L = SL.L(K, N, D), x = sx(N), y = sy(L); ctx.save(); ctx.translate(x, y); ctx.rotate(Math.PI / 4); ctx.fillStyle = theme.yellow; ctx.fillRect(-4, -4, 8, 8); ctx.restore(); Plot.text(ctx, w < 380 ? n.split(' ')[0] : n, x + (k ? -8 : 8), y + (k ? 16 : -8), { theme, size: 11, align: k ? 'right' : 'left', color: theme.yellow, weight: 650 }); });
      // titik bergerak di kurva Gopher
      const C = 5.76e23, N = 10 ** (9.3 + u * 2.2), D = C / (6 * N), L = SL.L(K, N, D);
      ctx.strokeStyle = theme.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sx(N), sy(L), 6.5, 0, 6.2832); ctx.stroke();
      Plot.text(ctx, Plot.fitText(ctx, [`anggaran Gopher: N = ${cnt(N)} · D = ${cnt(D)} token · L̂ = ${fx(L, 3)}`, `N = ${cnt(N)} · D = ${cnt(D)} · L̂ = ${fx(L, 3)}`, `N ${cnt(N)} · L̂ ${fx(L, 3)}`], w - 20, { size: 12, mono: true, theme }), w / 2, h - 52, { theme, align: 'center', size: 12, mono: true, color: theme.ink2 });
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    const loop = (now) => { if (!running || !visible) return; const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now; u += dir * dt * 0.12; if (u > 1) { u = 1; dir = -1; } if (u < 0) { u = 0; dir = 1; } draw(); requestAnimationFrame(loop); };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) { last = 0; requestAnimationFrame(loop); } }).observe(el);
    size(); draw(); if (running) requestAnimationFrame(loop);
  }, { eager: true });

  /* =====================================================================
     LAB 1 — lab-memori-training: batang bertumpuk memori per GPU (R16 §7.2)
     ===================================================================== */
  const MEM_PRESET = {
    gpt2: { N: 124439808, L: 12, h: 768, a: 12, V: 50257, nama: 'GPT-2 small' },
    '1b': { N: 1e9, L: 16, h: 2048, a: 16, V: 32000, nama: '1B ilustrasi' },
    '7b': { N: 6.74e9, L: 32, h: 4096, a: 32, V: 32000, nama: '7B gaya Llama-2' },
    zero: { N: 7.5e9, L: 32, h: 4096, a: 32, V: 32000, nama: '7,5B contoh ZeRO' },
    '70b': { N: 70e9, L: 80, h: 8192, a: 64, V: 32000, nama: '70B ilustrasi' },
  };
  const KOPT = { adamw: 8, muon: 4, sgdm: 4, adafactor: 0 };
  /** memori per GPU (byte). o: {prec: fp32|mix|bf16, opt, s, b, act: none|flash|ckpt|flashckpt, zero 0–3, nd} */
  function memori(m, o) {
    const bw = o.prec === 'fp32' ? 4 : 2, bg = bw, master = o.prec === 'mix' ? 4 : 0, kopt = KOPT[o.opt] * (o.prec === 'bf16' ? 0.5 : 1);
    let W = m.N * bw, G = m.N * bg, O = m.N * (master + kopt);
    const nd = o.zero > 0 ? o.nd : 1;
    if (o.zero >= 1) O /= nd; if (o.zero >= 2) G /= nd; if (o.zero >= 3) W /= nd;
    const sbh = o.s * o.b * m.h, lapis = (flash) => sbh * (34 + (flash ? 0 : (5 * m.a * o.s) / m.h));
    const flash = o.act === 'flash' || o.act === 'flashckpt', ckpt = o.act === 'ckpt' || o.act === 'flashckpt';
    let A = ckpt ? m.L * 2 * sbh + lapis(flash) : m.L * lapis(flash);
    if (o.prec === 'fp32') A *= 2;                                  // aktivasi 4 byte, bukan 2
    const logit = o.s * o.b * m.V * 4;
    return { W, G, O, A, logit, total: W + G + O + A + logit, bw, bg, master, kopt };
  }
  VAI.lab('lab-memori-training', (el) => {
    const { c, r } = kit(el); let st = null;
    const COL = (t) => ({ W: t.cyan, G: t.orange, O: t.violet, A: t.green, logit: t.accent });
    const NAMES = { W: 'bobot', G: 'gradien', O: 'state optimizer', A: 'aktivasi', logit: 'logit' };
    const P_rr = (ctx, x, y, w, h, rr) => Plot.rrect(ctx, x, y, w, h, rr);
    const bar = Plot.mount(r('bar'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const col = COL(theme), keys = ['W', 'G', 'O', 'A', 'logit'], T = st.res.total / 1e9, V = st.vram, mx = Math.max(T, V) * 1.12;
      const items = keys.map((k) => ({ label: NAMES[k], color: col[k] }));
      const rows = Plot.legendRows(ctx, items.map((it) => ({ label: it.label, color: it.color, mark: 'box' })), w - 20, theme).length;
      const a = { x0: 12, x1: w - 12, y0: 40 + 16 * (rows - 1), y1: 0 }; a.y1 = a.y0 + 56;
      Plot.legendWrap(ctx, items.map((it) => ({ label: it.label, color: it.color, mark: 'box' })), 12, 18, w - 20, theme);
      const sx = (gb) => a.x0 + (gb / mx) * (a.x1 - a.x0);
      let x = 0;
      keys.forEach((k) => { const v = st.res[k] / 1e9; if (v <= 0) return; ctx.fillStyle = col[k]; ctx.globalAlpha = 0.85; ctx.fillRect(sx(x), a.y0, Math.max(1, sx(x + v) - sx(x)), a.y1 - a.y0); ctx.globalAlpha = 1; const wpx = sx(x + v) - sx(x); if (wpx > 44) Plot.text(ctx, fx(v, 2), sx(x) + wpx / 2, a.y0 + 33, { theme, align: 'center', size: 12, weight: 700, color: '#111' }); x += v; });
      // garis VRAM
      ctx.save(); ctx.strokeStyle = theme.red; ctx.lineWidth = 2.2; ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.moveTo(sx(V), a.y0 - 8); ctx.lineTo(sx(V), a.y1 + 8); ctx.stroke(); ctx.restore();
      const vx = sx(V), vlab = `VRAM ${V} GB`; Plot.text(ctx, vlab, vx > w - 90 ? vx - 6 : vx + 6, a.y1 + 22, { theme, size: 12, color: theme.red, weight: 650, align: vx > w - 90 ? 'right' : 'left' });
      const fit = T <= V; Plot.text(ctx, Plot.fitText(ctx, [`total ${gbf(T)} per GPU → ${fit ? 'MUAT' : 'TIDAK MUAT'}`, `${gbf(T)} → ${fit ? 'muat' : 'tidak muat'}`], w - 24, { size: 14, weight: 750, theme }), 12, a.y1 + 46, { theme, size: 14, weight: 750, color: fit ? theme.green : theme.red });
      // skala
      const tk = Plot.ticks(0, mx, Math.max(2, Math.floor(w / 110))); tk.forEach((v) => { if (v > mx) return; Plot.text(ctx, fx(v, 0), sx(v), a.y0 - 6, { theme, size: 10.5, align: 'center', mono: true, color: theme.muted }); });
    }, { height: 170 });
    const bpp = Plot.mount(r('bpp'), ({ ctx, w, theme }) => {
      if (!st) return;
      const R = st.res, parts = [['bobot', R.bw, theme.cyan], ['gradien', R.bg, theme.orange]];
      if (R.master) parts.push(['master fp32', R.master, theme.violet]);
      if (R.kopt) parts.push([st.opt === 'adamw' ? 'm + v' : st.opt === 'adafactor' ? '±0' : 'momentum', R.kopt, theme.violet]);
      const tot = parts.reduce((s, p) => s + p[1], 0), unit = Math.min(36, (w - 110) / Math.max(16, tot));
      Plot.text(ctx, 'byte per parameter (tanpa ZeRO):', 12, 18, { theme, size: 12, weight: 650, color: theme.ink2 });
      let x = 12; parts.forEach(([n, v, col], i) => { const wd = v * unit; ctx.fillStyle = col; ctx.globalAlpha = i >= 2 ? 0.55 + 0.15 * (i - 2) : 0.85; P_rr(ctx, x, 28, Math.max(2, wd - 3), 26, 4); ctx.fill(); ctx.globalAlpha = 1; if (wd > 22) Plot.text(ctx, fx(v, Number.isInteger(v) ? 0 : 1), x + (wd - 3) / 2, 46, { theme, align: 'center', size: 12.5, weight: 700, color: '#111' }); if (wd > 60) Plot.text(ctx, n, x + (wd - 3) / 2, 70, { theme, align: 'center', size: 10.5, color: theme.muted }); x += wd; });
      Plot.text(ctx, `= ${fx(tot, Number.isInteger(tot) ? 0 : 1)} byte`, Math.min(x + 8, w - 90), 46, { theme, size: 13, weight: 750, color: theme.accent });
    }, { height: 82 });
    const compute = () => {
      const m = MEM_PRESET[c('preset').value], prec = c('prec').dataset.value || 'mix', opt = c('opt').value, s = 2 ** +c('s').value, b = 2 ** +c('b').value, zero = +c('zero').value, nd = 2 ** +c('nd').value, vram = +c('vram').value, act = c('act').value;
      showIf(el.querySelector('[data-show=nd]'), zero > 0);
      const res = memori(m, { prec, opt, s, b, act, zero, nd });
      st = { res, vram, opt };
      c('s').parentElement.querySelector('output').textContent = ix(s); c('b').parentElement.querySelector('output').textContent = ix(b); c('nd').parentElement.querySelector('output').textContent = ix(nd);
      bar.redraw(); bpp.redraw();
      const g = (v) => gbf(v / 1e9), state = res.W + res.G + res.O;
      r('out').innerHTML = stat(g(res.total), 'total per GPU', res.total / 1e9 <= vram ? 'good' : 'bad') + stat(g(state), 'bobot + gradien + state') + stat(g(res.A), 'aktivasi', 'cyan') + stat(g(res.logit), 'logit fp32') + stat(fx((res.bw + res.bg + res.master + res.kopt), Number.isInteger(res.kopt) ? 0 : 1) + ' B', 'per parameter', 'acc');
      const warn = [];
      if (act === 'none' && (5 * m.a * s) / m.h > 34) warn.push(`Suku attention 5as/h = ${fx((5 * m.a * s) / m.h, 0)} sudah melebihi 34: matriks s × s mendominasi aktivasi. FlashAttention membuangnya.`);
      if (prec === 'bf16') warn.push('bf16 murni tanpa master fp32: update kecil hilang (eps bf16 0,0078). Lihat bagian presisi.');
      if (opt === 'adafactor') warn.push('Adafactor terukur 0,07 byte/parameter state (dibulatkan ke 0 di sini).');
      r('warn').innerHTML = warn.join(' ');
    };
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 2 — lab-topologi-3d: lima skema paralel (R16 §7.3)
     ===================================================================== */
  const BW_NVLINK = 450e9, BW_IB = 50e9, NODE = 4;   // byte/s per GPU; 4 GPU per node di lab (penyederhanaan)
  const PSI = { 124: { psi: 124.44e6, L: 12, h: 768 }, 7000: { psi: 7e9, L: 32, h: 4096 }, 70000: { psi: 70e9, L: 80, h: 8192 } };
  /** byte komunikasi + memori per GPU. o: {N, psi, t, p, m, k, L, h}; asumsi TP/PP/EP: b 1, s 4.096 per micro-batch */
  const TOPO = {
    ddp: (o) => ({ mem: 16 * o.psi, comm: 2 * ((o.N - 1) / o.N) * 2 * o.psi, cross: o.N > NODE }),
    fsdp: (o) => ({ mem: (16 * o.psi) / o.N, comm: 3 * ((o.N - 1) / o.N) * 2 * o.psi, cross: o.N > NODE }),
    tp: (o) => { const per = 4 * 2 * ((o.t - 1) / o.t) * 1 * 4096 * o.h * 2; return { mem: (16 * o.psi) / o.t, perLayer: per, comm: per * o.L, cross: o.t > NODE }; },
    pp: (o) => ({ mem: (16 * o.psi) / o.p, comm: 2 * o.m * 1 * 4096 * o.h * 2, bubble: (o.p - 1) / (o.m + o.p - 1), cross: o.p > NODE }),
    ep: (o) => { const per = 2 * 4096 * o.k * o.h * 2 * ((o.N - 1) / o.N); return { mem: (16 * o.psi) / o.N, perLayer: per, comm: per * o.L, cross: o.N > NODE }; },
  };
  VAI.lab('lab-topologi-3d', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: el.querySelector('.v3-host').clientHeight || 440, camera: [6, 6, 9], grid: { size: 24, div: 24 }, help: 'Seret: putar · Scroll: zoom · Arahkan ke GPU: memori' });
    let flows = [], st = null, sweep = -1, sweepRaf = 0;
    const tl = Plot.mount(r('waktu'), ({ ctx, w, theme }) => {
      if (!st) return;
      drawTimeline(ctx, w, theme, st, sweep);
    }, { height: 200 });
    const build = () => {
      const sk = c('skema').dataset.value || 'ddp', N = +c('n').value, P0 = PSI[c('psi').value];
      let t = Math.min(+c('t').value, N), p = Math.min(+c('p').value, N), m = +c('m').value, k = +c('k').value;
      el.querySelectorAll('[data-for]').forEach((x) => showIf(x, x.dataset.for === sk));
      const o = { N, psi: P0.psi, t, p, m, k, L: P0.L, h: P0.h }, res = TOPO[sk](o), bw = res.cross ? BW_IB : BW_NVLINK;
      const memGB = res.mem / 1e9, commGB = res.comm / 1e9, time = res.comm / bw;
      st = { sk, N, t, p, m, k, res, time, memGB, P0 };
      // ---- readout
      const parts = [stat(gbf(memGB), 'bobot+gradien+state per GPU', memGB <= 80 ? 'good' : 'bad')];
      if (sk === 'tp' || sk === 'ep') parts.push(stat(fx(res.perLayer / 1e9, 4) + ' GB', sk === 'tp' ? 'komunikasi per lapis' : 'all-to-all per lapis MoE (forward)'));
      parts.push(stat(fx(commGB, commGB < 1 ? 3 : 2) + ' GB', sk === 'pp' ? 'aktivasi + gradien antar tahap per GPU' : sk === 'ep' ? 'all-to-all forward, semua lapis (kasar)' : 'komunikasi per GPU per langkah', 'acc'));
      parts.push(stat(fx(time, time < 1 ? 4 : 2) + ' s', `waktu ideal (${res.cross ? 'InfiniBand 50 GB/s' : 'NVLink 450 GB/s'})`, 'cyan'));
      if (sk === 'pp') parts.push(stat(fx(res.bubble * 100, 2) + '%', 'gelembung dari total waktu', res.bubble > 0.5 ? 'bad' : ''));
      r('out').innerHTML = parts.join('');
      const HAMB = { ddp: 'memori: setiap GPU memegang model, gradien, dan state penuh (16Ψ).', fsdp: 'komunikasi: all-gather bobot dua kali + reduce-scatter gradien = 1,5× DDP.', tp: 'bandwidth: dua all-reduce di forward dan dua di backward untuk setiap lapis.', pp: `gelembung: (p − 1)/(m + p − 1) = ${p - 1}/${m + p - 1} waktu tahap menganggur.`, ep: 'all-to-all token yang tidak seimbang: GPU dengan expert populer menjadi hambatan.' };
      r('info').innerHTML = `<h4>Hambatan ${sk.toUpperCase()}</h4><p class="small mb0">${HAMB[sk]}</p>`;
      const warn = [];
      if (sk === 'tp' && t > NODE) warn.push(`TP t = ${t} melintasi node (4 GPU per node di lab): komunikasi lewat InfiniBand ±9× lebih lambat dari NVLink.`);
      if (sk === 'tp' && +c('t').value > N) warn.push(`t dibatasi N = ${N}.`);
      if (sk === 'pp' && +c('p').value > N) warn.push(`p dibatasi jumlah GPU N = ${N}.`);
      if (sk === 'pp' && m < p) warn.push('m < p: gelembung lebih dari separuh waktu.');
      if ((sk === 'ddp') && memGB > 80) warn.push('State per GPU melebihi 80 GB: DDP saja tidak cukup; pecah state (FSDP/ZeRO).');
      if (N === 1) warn.push('N = 1: tidak ada komunikasi.');
      r('warn').innerHTML = warn.join(' ');
      tl.redraw();
      if (v) scene(o, sk, res);
    };
    // ---- adegan 3D
    const scene = (o, sk, res) => {
      flows.forEach((f) => f.stop()); flows = []; v.clear();
      const N = o.N, nodes = Math.ceil(N / NODE), narrow = el.clientWidth < 560, pos = [], ordered = [];
      for (let nd = 0; nd < nodes; nd++) [0, 1, 3, 2].forEach((j) => { const i = nd * NODE + j; if (i < N) ordered.push(i); });   // urutan melingkar per node
      const rank = (i) => ordered.indexOf(i);
      for (let i = 0; i < N; i++) { const nd = Math.floor(i / NODE), j = i % NODE; pos.push([(nd - (nodes - 1) / 2) * 3.6 + (j % 2 ? 0.75 : -0.75), 0, (j < 2 ? -0.75 : 0.75)]); }
      const H = 1.6, memPer = { W: (2 * o.psi) / 1e9, G: (2 * o.psi) / 1e9, O: (12 * o.psi) / 1e9 }, div = sk === 'ddp' ? 1 : sk === 'fsdp' || sk === 'ep' ? N : sk === 'tp' ? o.t : o.p;
      const towerTop = Math.min(3 * H, ((memPer.W + memPer.G + memPer.O) / div / 80) * H), RY = Math.max(H, towerTop) + 0.35;   // paket di atas menara tertinggi
      pos.forEach((p, i) => {
        const active = !(sk === 'pp' && rank(i) >= o.p) && !(sk === 'tp' && rank(i) >= Math.min(N, o.t * Math.floor(N / o.t)));
        v.box({ size: [1.1, H, 1.1], pos: [p[0], H / 2, p[2]], color: '--panel-3', opacity: 0.18, edgeOpacity: 0.55, tip: `<b>GPU ${i}</b> (node ${Math.floor(i / NODE)})<br>bobot+gradien+state: ${gbf(res.mem / 1e9)}<br>tinggi kotak = 80 GB` });
        if (!active) return;
        let y = 0; [['W', '--cyan'], ['G', '--orange'], ['O', '--violet']].forEach(([kk, col]) => { const gb = memPer[kk] / div, hh = Math.min(3 * H, (gb / 80) * H); if (hh < 0.004) return; v.box({ size: [0.7, hh, 0.7], pos: [p[0], y + hh / 2, p[2]], color: col, opacity: 0.92, edges: false }); y += hh; });
        if (y > H) v.box({ size: [0.9, 0.02, 0.9], pos: [p[0], H, p[2]], color: '--red', opacity: 0.55, edges: false, tip: '<b>Melebihi 80 GB</b><br>menara menembus atap kotak GPU' });
        if (sk === 'pp' && !narrow) v.label('tahap ' + rank(i), [p[0], -0.3, p[2] + 0.75], { cls: 'plain small' });
      });
      // NVLink (dalam node) dan InfiniBand (antar node)
      for (let nd = 0; nd < nodes; nd++) {
        const ids = [0, 1, 3, 2].map((j) => nd * NODE + j).filter((i) => i < N), ring = ids.map((i) => [pos[i][0], 0.06, pos[i][2]]);
        if (ring.length > 1) v.tube(ring.length > 2 ? ring.concat([ring[0]]) : ring, { radius: 0.05, color: '--cyan', opacity: 0.55 });
        const cx = (nd - (nodes - 1) / 2) * 3.6; v.label(`node ${nd}`, [cx, H + 0.55, -1.5], { cls: 'small' });
        if (nodes > 1) v.line([[cx, H + 0.2, 0], [0, H + 1.6, 0]], { color: '--muted', opacity: 0.8 });
      }
      if (nodes > 1) v.box({ size: [0.6, 0.25, 0.6], pos: [0, H + 1.7, 0], color: '--muted', opacity: 0.8, tip: '<b>Switch InfiniBand</b><br>±400 GB/s per node (±50 GB/s per GPU)' });
      // aliran paket
      const lift = (p, y) => [p[0], y, p[2]];
      const pk = (bytes) => Math.max(3, Math.min(14, Math.round(2 + Math.log10(Math.max(1, bytes / 1e6)) * 2)));
      if (sk === 'ddp' || sk === 'fsdp') {
        const ring = ordered.map((i) => lift(pos[i], RY)); ring.push(ring[0]);
        if (sk === 'ddp') flows.push(v.flow(ring, { packets: pk(res.comm), speed: 0.12, color: '--orange', radius: 0.08, tube: true }));
        else { flows.push(v.flow(ring, { packets: pk(res.comm / 1.5), speed: 0.12, color: '--green', radius: 0.08, tube: true })); flows.push(v.flow(ring.map((q) => [q[0], RY + 0.3, q[2]]).reverse(), { packets: pk(res.comm / 3), speed: 0.12, color: '--orange', radius: 0.07, tube: false })); }
      } else if (sk === 'tp') {
        for (let g0 = 0; g0 + o.t <= N; g0 += o.t) { const grp = ordered.slice(g0, g0 + o.t).map((i) => lift(pos[i], RY)); if (grp.length > 1) { grp.push(grp[0]); flows.push(v.flow(grp, { packets: Math.min(14, 2 * o.t), speed: 0.45, color: '--cyan', radius: 0.07, tube: true })); } }
      } else if (sk === 'pp') {
        const path = ordered.slice(0, o.p).map((i) => lift(pos[i], RY)); if (path.length > 1) { flows.push(v.flow(path, { packets: Math.min(12, o.m), speed: 0.2, color: '--cyan', radius: 0.08, tube: true })); flows.push(v.flow(path.slice().reverse().map((q) => [q[0], RY + 0.35, q[2]]), { packets: Math.min(12, o.m), speed: 0.2, color: '--orange', radius: 0.07, tube: false })); }
      } else {
        const L = ordered.length; for (let a = 0; a < L; a++) { const b = (a + 1 + Math.floor(L / 2)) % L; if (a === b) continue; const pa = lift(pos[ordered[a]], RY), pb = lift(pos[ordered[b]], RY), mid = [(pa[0] + pb[0]) / 2, RY + 1, (pa[2] + pb[2]) / 2]; flows.push(v.flow([pa, mid, pb], { packets: 2 + (a % 3), speed: 0.25 + 0.08 * (a % 4), color: '--violet', radius: 0.065, tube: true })); }
      }
      v.fit(null, 1.06);
    };
    // ---- garis waktu satu langkah (skema)
    function drawTimeline(ctx, w, theme, s, swp) {
      const rowsN = s.sk === 'pp' ? s.p : Math.min(4, s.sk === 'tp' ? s.t : s.N), top = 34, rowH = Math.max(14, Math.min(26, 120 / rowsN)), lw = 54, x0 = lw, x1 = w - 10;
      const legend = [{ label: 'forward', color: theme.cyan, mark: 'box' }, { label: 'backward', color: theme.green, mark: 'box' }, s.sk === 'ep' ? { label: 'all-to-all token', color: theme.violet, mark: 'box' } : { label: 'komunikasi', color: theme.orange, mark: 'box' }, { label: 'menganggur', color: theme.red, mark: 'box' }];
      const lr = Plot.legendWrap(ctx, legend, 8, 16, w - 16, theme), yTop = top + 16 * (lr - 1);
      // seg: blok penuh; strip: pita tipis di bawah blok (komunikasi yang berjalan bersamaan dengan compute)
      const seg = (row, t0, t1, col, alpha, T, strip) => { const sx = (t) => x0 + (t / T) * (x1 - x0), y = yTop + row * (rowH + 4); ctx.globalAlpha = alpha; ctx.fillStyle = col; ctx.fillRect(sx(t0), strip ? y + rowH * 0.62 : y, Math.max(1, sx(t1) - sx(t0) - 1), strip ? rowH * 0.38 : rowH); ctx.globalAlpha = 1; };
      let T = 1;
      const label = (i, txt) => Plot.text(ctx, txt, lw - 6, yTop + i * (rowH + 4) + rowH * 0.72, { theme, size: 10.5, align: 'right', mono: true, color: theme.ink2 });
      if (s.sk === 'pp') {
        const p = s.p, m = s.m; T = 3 * (m + p - 1);
        for (let i = 0; i < p; i++) { label(i, 'tahap ' + i); for (let j = 0; j < m; j++) seg(i, i + j, i + j + 1, theme.cyan, 0.85, T); seg(i, 0, i, theme.red, 0.4, T); seg(i, i + m, m + p - 1, theme.red, 0.4, T); const b0 = m + p - 1; for (let j = 0; j < m; j++) { const st0 = b0 + 2 * (p - 1 - i) + 2 * j; seg(i, st0, st0 + 2, theme.green, 0.85, T); } seg(i, b0, b0 + 2 * (p - 1 - i), theme.red, 0.4, T); seg(i, b0 + 2 * (p - 1 - i) + 2 * m, T, theme.red, 0.4, T); }
      } else {
        const ratio = Math.min(2.5, Math.max(0.06, s.time / Math.max(1e-6, computeTime(s)))), rows = rowsN;
        for (let i = 0; i < rows; i++) {
          label(i, 'GPU ' + i);
          // compute satu langkah = 3 satuan (forward 1 + backward 2); komunikasi total = 3 · ratio satuan
          if (s.sk === 'ddp') { const cm = 3 * ratio; T = Math.max(3, 2 + cm); seg(i, 0, 1, theme.cyan, 0.85, T); seg(i, 1, 3, theme.green, 0.85, T); seg(i, 2, 2 + cm, theme.orange, 0.95, T, true); }   // all-reduce bucket berjalan selama paruh akhir backward
          else if (s.sk === 'fsdp') { const a = ratio; T = 3 + 3 * a; seg(i, 0, a, theme.orange, 0.8, T); seg(i, a, 1 + a, theme.cyan, 0.85, T); seg(i, 1 + a, 1 + 2 * a, theme.orange, 0.8, T); seg(i, 1 + 2 * a, 3 + 2 * a, theme.green, 0.85, T); seg(i, 3 + 2 * a, 3 + 3 * a, theme.orange, 0.8, T); }
          else if (s.sk === 'tp') { const nL = 4, a = (3 * ratio) / (4 * nL); T = 3 + 4 * nL * a; let t0 = 0; for (let l = 0; l < nL; l++) { [0.125, 0.125].forEach((d) => { seg(i, t0, t0 + d, theme.cyan, 0.85, T); t0 += d; seg(i, t0, t0 + a, theme.orange, 0.8, T); t0 += a; }); } for (let l = 0; l < nL; l++) { [0.25, 0.25].forEach((d) => { seg(i, t0, t0 + d, theme.green, 0.85, T); t0 += d; seg(i, t0, t0 + a, theme.orange, 0.8, T); t0 += a; }); } }
          else { const load = [1.0, 0.55, 0.8, 0.35][i % 4], a = Math.min(0.8, (3 * ratio) / 2); T = 1.7 + 2 * a + 1.3; let t0 = 0; seg(i, t0, t0 + 0.25, theme.cyan, 0.85, T); t0 += 0.25; seg(i, t0, t0 + a, theme.violet, 0.85, T); t0 += a; seg(i, t0, t0 + 0.5 * load, theme.cyan, 0.85, T); seg(i, t0 + 0.5 * load, t0 + 0.5, theme.red, 0.4, T); t0 += 0.5; seg(i, t0, t0 + a, theme.violet, 0.85, T); t0 += a; seg(i, t0, t0 + 0.25, theme.cyan, 0.85, T); t0 += 0.25; seg(i, t0, T, theme.green, 0.85, T); }
        }
      }
      if (swp >= 0) { const x = x0 + swp * (x1 - x0); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, yTop - 4); ctx.lineTo(x, yTop + rowsN * (rowH + 4)); ctx.stroke(); }
      const yb = yTop + rowsN * (rowH + 4) + 16;
      Plot.text(ctx, Plot.fitText(ctx, ['Skema waktu satu langkah (bukan rekaman); panjang blok komunikasi relatif terhadap compute dihitung dari readout.', 'Skema waktu satu langkah (bukan rekaman)'], w - 16, { size: 11, theme }), 8, yb, { theme, size: 11, color: theme.muted });
      const need = yb + 10; if (Math.abs(need - tl.h) > 2) requestAnimationFrame(() => tl.setHeight(need));
    }
    // compute per langkah (asumsi ilustratif: H100 989 TFLOPS × MFU 40%; DDP/FSDP 16.384 token per GPU; TP/EP 4.096 token per kelompok)
    const computeTime = (s) => { const P = 989e12 * 0.4, psi = s.P0.psi; if (s.sk === 'ddp' || s.sk === 'fsdp') return (6 * psi * 16384) / P; if (s.sk === 'tp') return (6 * psi * 4096) / (s.t * P); if (s.sk === 'ep') return (6 * psi * 4096) / (s.N * P); return 1; };
    c('putar').addEventListener('click', () => { cancelAnimationFrame(sweepRaf); const t0 = performance.now(); flows.forEach((f) => f.setSpeed(0.6)); const step = (now) => { sweep = Math.min(1, (now - t0) / 2200); tl.redraw(); if (sweep < 1) sweepRaf = requestAnimationFrame(step); else { sweep = -1; flows.forEach((f) => f.setSpeed(0.15)); tl.redraw(); } }; sweepRaf = requestAnimationFrame(step); });
    el.addEventListener('change', (e) => { if (e.target !== c('putar')) build(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') build(); }, 60));
    build();
  });

  /* =====================================================================
     LAB 3 — lab-chinchilla: kalkulator scaling law (R16 §7.1)
     ===================================================================== */
  // garis kontur L̂(N, D) (marching squares pada grid log N × log D), di-cache per set konstanta
  const KONTUR_LV = [1.9, 2.0, 2.2, 2.5, 3.0, 4.0], KONTUR = {};
  const konturSegs = (key) => {
    if (KONTUR[key]) return KONTUR[key];
    const k = KONS[key], GX = 96, GY = 80, X = (i) => 7 + (6 * i) / GX, Y = (j) => 9 + (5 * j) / GY, Z = [];
    for (let j = 0; j <= GY; j++) { const row = []; for (let i = 0; i <= GX; i++) row.push(SL.L(k, 10 ** X(i), 10 ** Y(j))); Z.push(row); }
    const out = KONTUR_LV.map((lv) => {
      const segs = [];
      for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
        const v = [Z[j][i], Z[j][i + 1], Z[j + 1][i + 1], Z[j + 1][i]], p = [[X(i), Y(j)], [X(i + 1), Y(j)], [X(i + 1), Y(j + 1)], [X(i), Y(j + 1)]], pts = [];
        for (let e = 0; e < 4; e++) { const a = v[e], b = v[(e + 1) % 4]; if ((a < lv) !== (b < lv)) { const t = (lv - a) / (b - a), q = p[e], q2 = p[(e + 1) % 4]; pts.push([q[0] + t * (q2[0] - q[0]), q[1] + t * (q2[1] - q[1])]); } }
        if (pts.length >= 2) segs.push([pts[0], pts[1]]); if (pts.length === 4) segs.push([pts[2], pts[3]]);
      }
      return segs;
    });
    return (KONTUR[key] = out);
  };
  VAI.lab('lab-chinchilla', (el) => {
    const { c, r } = kit(el); let st = null, Cover = 5.76e23;
    const kontur = Plot.mount(r('kontur'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 54, r: 12, t: 14, b: 40 }), k = st.k;
      Plot.field(ctx, a, (lx, ly) => -SL.L(k, 10 ** lx, 10 ** ly), { x: [7, 13], y: [9, 14], res: 110, cmap: 'viridis', vmin: -3.6, vmax: -1.75, alpha: 0.9 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1e7, 1e13], y: [1e9, 1e14], xlog: true, ylog: true, theme, xlabel: 'parameter N', ylabel: 'token D', grid: false, xthin: true });
      // garis kontur + label nilai
      const ks = konturSegs(st.key); ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip(); ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.lineWidth = 1;
      ks.forEach((segs, li) => { ctx.beginPath(); segs.forEach(([p, q]) => { ctx.moveTo(sx(10 ** p[0]), sy(10 ** p[1])); ctx.lineTo(sx(10 ** q[0]), sy(10 ** q[1])); }); ctx.stroke();
        const cand = segs.filter(([p]) => p[0] > 7.25 && p[0] < 9.6 && p[1] > 9.3 && p[1] < 13.7); if (cand.length) { const [p] = cand[Math.floor(cand.length / 2)], tx = sx(10 ** p[0]), ty = sy(10 ** p[1]), lab = fx(KONTUR_LV[li], 1); ctx.font = `600 10px ${theme.font}`; ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(0,0,0,0.6)'; ctx.strokeText(lab, tx + 3, ty - 3); ctx.fillStyle = '#ffffff'; ctx.fillText(lab, tx + 3, ty - 3); ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.lineWidth = 1; } });
      ctx.restore();
      // isoFLOP C terpilih
      const lC = Math.log10(st.C / 6), xa = Math.max(7, lC - 14), xb = Math.min(13, lC - 9);
      if (xb > xa) { ctx.save(); ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.moveTo(sx(10 ** xa), sy(10 ** (lC - xa))); ctx.lineTo(sx(10 ** xb), sy(10 ** (lC - xb))); ctx.stroke(); ctx.restore(); }
      // lokus optimum
      const xs = [], ys = []; for (let e = 18; e <= 27.001; e += 0.1) { const o = SL.opt(k, 10 ** e); xs.push(o.N); ys.push(o.D); }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.cyan, width: 2.6, clip: a });
      if (st.kaplan) { const kx = [], ky = []; for (let e = 18; e <= 27.001; e += 0.1) { const N = 70e9 * (10 ** e / 5.88e23) ** 0.73; kx.push(N); ky.push(10 ** e / (6 * N)); } Plot.line(ctx, kx, ky, sx, sy, { color: theme.orange, width: 2.2, dash: [7, 5], clip: a }); }
      if (st.models) MODELS.forEach((mo, i) => { const x = sx(mo.N), y = sy(mo.D); if (x < a.x0 || x > a.x1 || y < a.y0 || y > a.y1) return; ctx.save(); ctx.translate(x, y); ctx.rotate(Math.PI / 4); ctx.fillStyle = mo.moe ? 'transparent' : theme.accent; ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.fillRect(-4, -4, 8, 8); ctx.strokeRect(-4, -4, 8, 8); ctx.restore(); const lab = w < 520 ? mo.s : mo.n, off = LABEL_OFF[mo.s] || [8, -6], right = off[0] > 0, tx = x + off[0], ty = y + off[1]; ctx.save(); ctx.font = `650 10.5px ${theme.font}`; ctx.textAlign = right ? 'left' : 'right'; ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(0,0,0,0.75)'; ctx.strokeText(lab, tx, ty); ctx.fillStyle = '#ffffff'; ctx.fillText(lab, tx, ty); ctx.restore(); });
      const o = st.o; if (o.N > 1e7 && o.N < 1e13 && o.D > 1e9 && o.D < 1e14) { ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(sx(o.N), sy(o.D), 7, 0, 6.2832); ctx.stroke(); Plot.dot(ctx, sx(o.N), sy(o.D), 3.5, theme.accent); }
    }, { height: 330 });
    const iso = Plot.mount(r('iso'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const k = st.k, o = st.o, n0 = o.N / 300, n1 = o.N * 300, xs = [], ys = [];
      for (let i = 0; i <= 160; i++) { const N = n0 * (n1 / n0) ** (i / 160); xs.push(N); ys.push(SL.L(k, N, st.C / (6 * N))); }
      const yMax = Math.min(Math.max(...ys), o.L * 1.25), a = Plot.area(w, h, { l: 54, r: 14, t: 26, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [n0, n1], y: [o.L * 0.985, yMax], xlog: true, theme, xlabel: 'parameter N', ylabel: 'loss L̂', yfmt: (v) => fx(v, 2), xthin: true });
      Plot.text(ctx, Plot.fitText(ctx, [`isoFLOP C = ${sci(st.C)} FLOPs`, `C = ${sci(st.C)}`], w - 20, { size: 12, theme }), a.x0 + 4, 16, { theme, size: 12, color: theme.ink2, weight: 650 });
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.accent, width: 2.4, clip: a });
      [[0.2, '×⅕'], [5, '×5']].forEach(([f, lab]) => { const N = o.N * f, L = SL.L(k, N, st.C / (6 * N)); if (L > yMax) return; Plot.dot(ctx, sx(N), sy(L), 4, theme.yellow); Plot.text(ctx, `${lab}: +${fx((L / o.L - 1) * 100, 1)}%`, sx(N) + (f < 1 ? -6 : 6), sy(L) - 8, { theme, size: 11, align: f < 1 ? 'right' : 'left', color: theme.yellow, weight: 650 }); });
      Plot.dot(ctx, sx(o.N), sy(o.L), 5.5, theme.cyan, theme.bg);
      Plot.text(ctx, `N* = ${cnt(o.N)}`, sx(o.N), sy(o.L) + 18, { theme, size: 11.5, align: 'center', color: theme.cyan, weight: 700 });
    }, { height: 330 });
    const compute = () => {
      const k = KONS[c('kons').value], C = Cover || 10 ** +c('logC').value, o = SL.opt(k, C);
      st = { k, key: c('kons').value, C, o, models: c('model').checked, kaplan: c('kaplan').checked };
      c('logC').parentElement.querySelector('output').textContent = sci(C);
      kontur.redraw(); iso.redraw();
      r('out').innerHTML = stat(cnt(o.N), 'N* parameter', 'acc') + stat(cnt(o.D), 'D* token', 'cyan') + stat(fx(o.D / o.N, 1), 'token per parameter') + stat(fx(o.L, 4), 'L̂ optimum') + stat(fx(C / 8.64e19, C / 8.64e19 < 10 ? 2 : 0), 'PF-days') + stat(fx(o.a, 4), 'eksponen a = β/(α+β)');
      const warn = []; if (o.N < 7e7 || o.N > 1.6e10) warn.push(`Ekstrapolasi: N* = ${cnt(o.N)} di luar rentang model yang di-fit (70M–16B parameter).`); if (st.kaplan) { const nk = 70e9 * (C / 5.88e23) ** 0.73; warn.push(`Garis Kaplan (lewat titik Chinchilla 70B) pada C ini: N ≈ ${sci(nk)} = ${fx(nk / o.N, 1)}× N*.`); } if (st.models) warn.push('* DeepSeek-V3 adalah MoE (N aktif 37B dari 671B): di luar cakupan fit dense, hanya sebagai rujukan.');
      r('warn').innerHTML = warn.join(' ');
      if (st.models) r('info').innerHTML = `<h4>Model nyata (konstanta terpilih)</h4><table>${MODELS.map((mo) => { const L = SL.L(k, mo.N, mo.D), oc = SL.opt(k, 6 * mo.N * mo.D); return `<tr><td>${esc(mo.n)}</td><td><code>L̂ ${fx(L, 3)}</code></td><td><code>D/N ${fx(mo.D / mo.N, 1)}</code></td><td><code>N* ${cnt(oc.N)}</code></td></tr>`; }).join('')}</table><p class="small muted mb0">N* = optimum pada compute yang sama (6ND).</p>`;
      else r('info').innerHTML = '';
    };
    const setC = (C) => { Cover = C; c('logC').value = Math.log10(C).toFixed(2); VAI.refreshControls(el); compute(); };
    c('preGopher').addEventListener('click', () => setC(5.76e23)); c('pre21').addEventListener('click', () => setC(1e21)); c('preLlama').addEventListener('click', () => setC(3.8e25));
    c('logC').addEventListener('input', () => { Cover = 0; });
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 4 — lab-biaya-training: FLOPs → GPU-jam → hari → USD → rupiah (R16 §7.4)
     ===================================================================== */
  const BIAYA_PRESET = {
    llama2: { N: 70e9, D: 2e12, gpu: '312', mfu: 40, harga: 2, ngpu: '2048', balik: true, gpujam: 1720320 },
    llama3: { N: 405e9, D: 15.6e12, gpu: '989', mfu: 40, harga: 2, ngpu: '16384', balik: false, gpujam: 30840000 },
    dsv3: { N: 37e9, D: 14.8e12, gpu: '989', mfu: 40, harga: 2, ngpu: '2048', balik: true, gpujam: 2664000, moe: true },
    gpt3: { N: 174.6e9, D: 300e9, gpu: '312', mfu: 40, harga: 2, ngpu: '2048', balik: false, gpujam: 699519 },
    nanochat: { F: 4.3307841312289460e19, gpu: '989', mfu: 50, harga: 3, ngpu: '8', balik: true, gpujam: (8 * 10949) / 3600 },
  };
  const RESMI = [['GPT-2 1.5B (TPU v3-jam)', 32 * 168], ['nanochat', (8 * 10949) / 3600], ['Llama 2 70B', 1720320], ['DeepSeek-V3', 2788000], ['Llama 3 405B (kartu 3.1)', 30840000]];
  /** inti biaya. o: {F, peak (FLOP/s), mfu (0–1), harga, ngpu, balik, gpujam, kurs} */
  function biaya(o) {
    const gj = o.balik ? o.gpujam : o.F / (o.peak * o.mfu * 3600), mfu = o.balik ? o.F / (o.gpujam * 3600 * o.peak) : o.mfu, usdv = gj * o.harga;
    return { gj, mfu, usd: usdv, rp: usdv * o.kurs, hari: gj / (o.ngpu * 24), perGpu: o.F / (gj * 3600) };
  }
  VAI.lab('lab-biaya-training', (el) => {
    const { c, r } = kit(el); let st = null, presetF = null;
    const rantai = Plot.mount(r('rantai'), ({ ctx, w, theme }) => {
      if (!st) return;
      const boxes = [['FLOPs', sci(st.F), st.presetF ? 'dari log' : `6 · ${cnt(st.N)} · ${cnt(st.D)}`, theme.accent], ['GPU-jam', gjf(st.b.gj), st.balik ? 'resmi (mode terbalik)' : `MFU ${fx(st.mfu * 100, 0)}%`, theme.cyan], ['hari dinding', fx(st.b.hari, 2), `${ix(st.ngpu)} GPU`, theme.yellow], ['USD', usd(st.b.usd), `$${fx(st.harga, 2)}/GPU-jam`, theme.green], ['rupiah', rp(st.b.rp), `Rp ${ix(st.kurs)}/USD`, theme.violet]];
      const vert = w < 640, n = boxes.length, gap = vert ? 10 : 26, bw = vert ? w - 24 : (w - 24 - gap * (n - 1)) / n, bh = vert ? 46 : 74;
      boxes.forEach(([t1, v1, s1, col], i) => {
        const x = vert ? 12 : 12 + i * (bw + gap), y = vert ? 10 + i * (bh + gap) : 14;
        ctx.save(); ctx.globalAlpha = 0.16; ctx.fillStyle = col; Plot.rrect(ctx, x, y, bw, bh, 9); ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = 1.5; Plot.rrect(ctx, x + 0.5, y + 0.5, bw - 1, bh - 1, 9); ctx.stroke(); ctx.restore();
        if (vert) { Plot.text(ctx, t1, x + 10, y + 19, { theme, size: 11.5, color: theme.muted, weight: 650 }); Plot.text(ctx, s1, x + 10, y + 36, { theme, size: 10.5, color: theme.muted }); Plot.text(ctx, v1, x + bw - 10, y + 29, { theme, size: 15, weight: 750, align: 'right', mono: true, color: theme.ink }); }
        else { Plot.text(ctx, t1, x + bw / 2, y + 18, { theme, size: 11.5, align: 'center', color: theme.muted, weight: 650 }); Plot.text(ctx, Plot.fitText(ctx, [v1], bw - 8, { size: 15, weight: 750, mono: true, theme }), x + bw / 2, y + 42, { theme, size: v1.length > 13 ? 12.5 : 15, weight: 750, align: 'center', mono: true, color: theme.ink }); Plot.text(ctx, Plot.fitText(ctx, [s1, s1.slice(0, 14) + '…'], bw - 8, { size: 10.5, theme }), x + bw / 2, y + 62, { theme, size: 10.5, align: 'center', color: theme.muted }); }
        if (i < n - 1) { if (vert) Plot.arrow(ctx, w / 2, y + bh + 1, w / 2, y + bh + gap - 1, theme.muted, 6, 1.4); else Plot.arrow(ctx, x + bw + 3, y + bh / 2, x + bw + gap - 3, y + bh / 2, theme.muted, 7, 1.6); }
      });
      const need = vert ? 10 + n * (bh + gap) : bh + 28; if (Math.abs(need - rantai.h) > 2) requestAnimationFrame(() => rantai.setHeight(need));
    }, { height: 104 });
    const banding = Plot.mount(r('banding'), ({ ctx, w, theme }) => {
      if (!st) return;
      const items = RESMI.map(([n, v]) => ({ label: n, value: v })).concat([{ label: 'hitunganmu', value: st.b.gj, color: theme.accent }]).sort((a, b) => a.value - b.value);
      Plot.text(ctx, 'GPU-jam (skala log): angka resmi vs hitunganmu', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const lw = Math.min(190, w * 0.42), x0 = 8 + lw, x1 = w - 70, sx = (v) => x0 + ((Math.log10(Math.max(1, v)) - 0) / 8) * (x1 - x0);
      items.forEach((it, i) => { const y = 28 + i * 24; Plot.text(ctx, Plot.fitText(ctx, [it.label, it.label.split(' ')[0]], lw - 8, { size: 11.5, theme }), x0 - 8, y + 14, { theme, size: 11.5, align: 'right', color: it.color ? theme.accent : theme.ink2, weight: it.color ? 700 : 500 }); ctx.fillStyle = it.color || theme.cyan; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x0, y + 3, Math.max(2, sx(it.value) - x0), 15, 3); ctx.fill(); ctx.globalAlpha = 1; Plot.text(ctx, it.value >= 1e6 ? fx(it.value / 1e6, 2) + ' jt' : ix(it.value), sx(it.value) + 5, y + 14, { theme, size: 11, mono: true }); });
      [1, 1e2, 1e4, 1e6, 1e8].forEach((v) => Plot.text(ctx, Plot.fmt(v), sx(v), 28 + items.length * 24 + 12, { theme, size: 10, mono: true, align: 'center', color: theme.muted }));
    }, { height: 200 });
    const applyPreset = (key) => {
      const p = BIAYA_PRESET[key]; if (!p) { presetF = null; return; }
      presetF = p.F || null;
      if (p.N) { c('logN').value = Math.log10(p.N).toFixed(2); c('logD').value = Math.log10(p.D).toFixed(2); }
      c('gpu').value = p.gpu; c('mfu').value = p.mfu; c('harga').value = p.harga; c('ngpu').value = p.ngpu; c('balik').checked = p.balik; c('gpujam').value = Math.round(p.gpujam * 100) / 100;
      VAI.refreshControls(el);
    };
    let exact = null;
    const compute = () => {
      const key = c('preset').value, p = BIAYA_PRESET[key];
      const N = exact && exact.N ? exact.N : 10 ** +c('logN').value, D = exact && exact.D ? exact.D : 10 ** +c('logD').value;
      const F = presetF || 6 * N * D, peak = parseFloat(c('gpu').value) * 1e12, mfu = +c('mfu').value / 100, harga = +c('harga').value, ngpu = +c('ngpu').value, balik = c('balik').checked, gpujam = Math.max(1e-6, +c('gpujam').value || 1), kurs = Math.max(1, +c('kurs').value || 1);
      showIf(el.querySelector('[data-show=balik]'), balik); showIf(el.querySelector('[data-show=maju]'), !balik); el.querySelectorAll('[data-show=nd]').forEach((x) => showIf(x, !presetF));
      const b = biaya({ F, peak, mfu, harga, ngpu, balik, gpujam, kurs });
      st = { F, N, D, b, mfu: b.mfu, harga, ngpu, kurs, balik, presetF: !!presetF };
      c('logN').parentElement.querySelector('output').textContent = cnt(N); c('logD').parentElement.querySelector('output').textContent = cnt(D); c('harga').parentElement.querySelector('output').textContent = '$' + fx(harga, 2);
      rantai.redraw(); banding.redraw();
      r('out').innerHTML = stat(sci(F), 'FLOPs', 'acc') + stat(gjf(b.gj), 'GPU-jam', 'cyan') + stat(fx(b.mfu * 100, 2) + '%', balik ? 'MFU implisit' : 'MFU', b.mfu > 0.7 ? 'bad' : '') + stat(fx(b.hari, 2), `hari (${ix(ngpu)} GPU)`) + stat(usd(b.usd), 'biaya run final', 'good') + stat(rp(b.rp), 'dalam rupiah');
      const warn = [];
      if (b.mfu > 0.7) warn.push('MFU di atas 70%: di atas yang pernah dilaporkan (laporan resmi di ribuan GPU: 38–55%). Periksa N (aktif untuk MoE), GPU-jam, atau puncak.');
      if (key === 'dsv3') warn.push('DeepSeek-V3: MoE, dihitung dengan N aktif 37B (bukan total 671B). Paper tidak menyebut puncak H800; di sini dianggap 989 TFLOPS. GPU-jam 2.664.000 = pretraining saja; total resmi 2.788.000.');
      if (key === 'nanochat') warn.push('nanochat: FLOPs langsung dari log LEADERBOARD (4,33·10¹⁹); ukuran model run itu tidak diverifikasi, jadi N dan D disembunyikan.');
      if (key === 'gpt3') warn.push('GPT-3: perangkat dan MFU tidak dinyatakan paper; contoh ini hipotetis (A100, MFU 40%).');
      r('warn').innerHTML = warn.join(' ');
    };
    applyPreset('llama2'); exact = { N: 70e9, D: 2e12 };
    c('preset').addEventListener('change', () => { const key = c('preset').value; applyPreset(key); const p = BIAYA_PRESET[key]; exact = p && p.N ? { N: p.N, D: p.D } : null; compute(); });
    ['logN', 'logD'].forEach((n) => c(n).addEventListener('input', () => { exact = null; c('preset').value = 'kustom'; presetF = null; }));
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', (e) => { if (e.target !== c('preset')) compute(); });
    compute();
  });

  /* =====================================================================
     LAB 5 — lab-menonton-belajar: 12 checkpoint Pythia-14m (aset checkpoint-training, R16 §7.5)
     ===================================================================== */
  const ASET = () => VAI.assets && VAI.assets['checkpoint-training'];
  const fase = (step) => (step <= 256 ? [1, 'frekuensi kata'] : step <= 1000 ? [2, 'susunan lokal'] : [3, 'menyalin dari konteks']);
  VAI.lab('lab-menonton-belajar', (el) => {
    const { c, r } = kit(el), A = ASET();
    if (!A) { el.querySelector('.lab-stage').innerHTML = '<div class="info-panel">Aset checkpoint-training tidak termuat.</div>'; return; }
    const CK = A.checkpoints; let st = { i: 0 }, timer = 0, visible = true;
    const xpos = (tok, a, sx) => (tok <= 0 ? a.x0 + 8 : sx(tok));
    const lossCol = (l) => { const u = Math.max(0, Math.min(1, l / 10)), g = [46, 204, 113], y = [241, 196, 15], rr = [231, 76, 60], m = u < 0.5 ? g.map((v, k) => v + (y[k] - v) * u * 2) : y.map((v, k) => v + (rr[k] - v) * (u - 0.5) * 2); return `rgb(${m.map(Math.round).join(',')})`; };
    const show = (txt) => esc(txt).replace(/\n/g, '<span class="nl">⏎</span>');
    const curvePlot = (canvas, draw) => Plot.mount(canvas, ({ ctx, w, h, theme }) => {
      const a = Plot.area(w, h, { l: 46, r: 12, t: 30, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [2e7, 4e11], y: draw.y, xlog: true, theme, xlabel: 'token dilihat (titik kiri = langkah 0)', ylabel: 'loss (nat)', yfmt: (v) => fx(v, 0) });
      // pita fase
      [[2e7, 7.5e8, theme.yellow], [7.5e8, 3e9, theme.green], [3e9, 4e11, theme.violet]].forEach(([u0, u1, col]) => { ctx.save(); ctx.globalAlpha = 0.07; ctx.fillStyle = col; ctx.fillRect(sx(u0), a.y0, sx(u1) - sx(u0), a.h); ctx.restore(); });
      draw.fn(ctx, a, sx, sy, theme, w);
      const c0 = CK[st.i], x = xpos(c0.token_dilihat, a, sx); ctx.save(); ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y1); ctx.stroke(); ctx.restore();
    }, { height: 250 });
    const kurva = curvePlot(r('kurva'), { y: [2.5, 11.8], fn: (ctx, a, sx, sy, theme, w) => {
      const X = CK.map((q) => xpos(q.token_dilihat, a, sx)), T = CK.map((q) => q.loss_teks), R = CK.map((q) => q.loss_acak), id2 = (v) => v;
      if (c('acak').checked) { ctx.save(); ctx.globalAlpha = 0.18; ctx.fillStyle = theme.accent; ctx.beginPath(); X.forEach((x, i) => (i ? ctx.lineTo(x, sy(R[i])) : ctx.moveTo(x, sy(R[i])))); for (let i = X.length - 1; i >= 0; i--) ctx.lineTo(X[i], sy(T[i])); ctx.closePath(); ctx.fill(); ctx.restore(); Plot.line(ctx, X, R, id2, sy, { color: theme.muted, width: 1.8, dash: [5, 4] }); }
      Plot.line(ctx, X, T, id2, sy, { color: theme.cyan, width: 2.4 });
      X.forEach((x, i) => Plot.dot(ctx, x, sy(T[i]), i === st.i ? 5 : 2.5, theme.cyan));
      Plot.legend(ctx, [{ label: 'teks asli', color: theme.cyan }].concat(c('acak').checked ? [{ label: 'teks diacak', color: theme.muted, dash: [5, 4] }] : []), a.x0 + 4, 18, theme);
    } });
    const induksi = curvePlot(r('induksi'), { y: [0, 16], fn: (ctx, a, sx, sy, theme) => {
      const X = CK.map((q) => xpos(q.token_dilihat, a, sx)), U1 = CK.map((q) => q.induksi_loss_ulangan1), U2 = CK.map((q) => q.induksi_loss_ulangan2), id2 = (v) => v;
      Plot.line(ctx, X, U1, id2, sy, { color: theme.muted, width: 1.8 }); Plot.line(ctx, X, U2, id2, sy, { color: theme.accent, width: 2.4 });
      X.forEach((x, i) => Plot.dot(ctx, x, sy(U2[i]), i === st.i ? 5 : 2.5, theme.accent));
      Plot.legend(ctx, [{ label: 'ulangan 1', color: theme.muted }, { label: 'ulangan 2', color: theme.accent }], a.x0 + 4, 18, theme);
    } });
    const heads = Plot.mount(r('heads'), ({ ctx, w, h, theme }) => {
      const q = CK[st.i], M = (key) => Array.from({ length: 6 }, (_, l) => Array.from({ length: 4 }, (_, hh) => q[key][`${l}.${hh}`]));
      const half = (w - 24) / 2, ttl = (txt, x) => Plot.text(ctx, txt, x, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      ttl(Plot.fitText(ctx, ['skor induction (lapis × head)', 'induction'], half - 10, { size: 12, theme }), 8); ttl(Plot.fitText(ctx, ['skor previous-token (lapis × head)', 'prev-token'], half - 10, { size: 12, theme }), half + 16);
      const opt = (hl) => ({ rowLabels: ['L0', 'L1', 'L2', 'L3', 'L4', 'L5'], colLabels: ['h0', 'h1', 'h2', 'h3'], vmin: 0, vmax: 1, values: true, digits: 2, cmap: 'viridis', highlight: hl, theme });
      Plot.matrix(ctx, { x0: 8, y0: 24, x1: 8 + half, y1: h - 8 }, M('skor_induksi_per_head'), opt([3, 3]));
      Plot.matrix(ctx, { x0: half + 16, y0: 24, x1: w - 8, y1: h - 8 }, M('skor_prev_per_head'), opt([2, 2]));
    }, { height: 230 });
    const tokP = Plot.mount(r('token'), ({ ctx, w, h, theme }) => {
      const q = CK[st.i], nShow = 120, toks = A.tokens.slice(0, nShow).map((t, j) => { const l = j ? q.loss_per_token[j - 1] : null; return { text: t, color: l == null ? theme.muted : lossCol(l) }; });
      Plot.text(ctx, `${nShow} token pertama teks tetap · langkah ${ix(q.step)}`, 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const res = Plot.tokens(ctx, toks, 8, 26, w - 16, { theme, size: 11.5, alpha: 0.32, visibleSpace: false }), need = Math.ceil(res.height) + 36;
      if (Math.abs(need - h) > 2) requestAnimationFrame(() => tokP.setHeight(need));
    }, { height: 260 });
    const update = () => {
      st.i = +c('i').value; const q = CK[st.i], [fz, fn] = fase(q.step), pr = A.prompts[+c('prompt').value];
      c('i').parentElement.querySelector('output').textContent = `${ix(q.step)} · ${q.token_dilihat ? cnt(q.token_dilihat) + ' token' : '0 token'}`;
      kurva.redraw(); induksi.redraw(); heads.redraw(); tokP.redraw();
      r('gen').innerHTML = `<h4>Greedy 16 token</h4><div class="m16-gen"><span class="pr">${esc(pr)}</span>${show(q.greedy[pr])}</div><h4>Top-5 token berikutnya</h4><table>${q.top5[pr].map(([t, p]) => `<tr><td><code>${show(JSON.stringify(t).slice(1, -1))}</code></td><td><code>${fx(p, 4)}</code></td></tr>`).join('')}</table>`;
      r('out').innerHTML = stat(`<span class="m16-phase f${fz}">${fn}</span>`, 'fase') + stat(fx(q.loss_teks, 2), 'loss teks', 'cyan') + stat(fx(q.loss_acak, 2), 'loss diacak') + stat(fx(q.selisih_urutan, 2), 'selisih (info urutan)', 'acc') + stat(fx(q.induksi_loss_ulangan2, 2), 'loss ulangan 2') + stat(fx(q.skor_induksi_per_head['3.3'], 3), 'head 3.3 induction') + stat(fx(q.skor_prev_per_head['2.2'], 3), 'head 2.2 prev-token') + stat(fx(q.entropi_prediksi, 2), 'entropi prediksi');
    };
    const stop = () => { clearInterval(timer); timer = 0; c('putar').textContent = 'Putar semua checkpoint'; };
    c('putar').addEventListener('click', () => { if (timer) return stop(); if (+c('i').value >= 11) c('i').value = 0; c('putar').textContent = 'Jeda'; timer = setInterval(() => { if (!visible) return stop(); const n = +c('i').value + 1; if (n > 11) return stop(); c('i').value = n; VAI.refreshControls(el); update(); }, 900); });
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (!visible && timer) stop(); }).observe(el);
    el.addEventListener('input', VAI.debounce(update, 16));
    el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     LAB 6 — lab-kurva-loss: galeri diagnosis (R16 §7.6)
     ===================================================================== */
  const base = (t) => 2 + 3 * (1 + t / 50) ** -0.5;
  const KURVA = {
    sehat: (t) => base(t),
    spike: (t) => base(t) + (t >= 800 ? 1.2 * Math.exp(-(t - 800) / 15) : 0),
    nan: (t) => (t >= 900 ? NaN : base(t) * (t >= 600 ? Math.exp((t - 600) / 60) : 1)),
    plateau: (t) => base(t / 20),
    overTrain: (t) => base(t) - 0.0004 * Math.max(0, t - 700),
    overVal: (t) => base(t) + 0.0006 * Math.max(0, t - 700),
    leakVal: (t) => base(t) - 0.8 * (1 - Math.exp(-Math.max(0, t - 600) / 300)),
    wsd: (t) => base(t) - (t >= 1600 ? (0.15 * (t - 1600)) / 400 : 0),
  };
  // speedrun modded-nanogpt track 1 (README, dibuka 24 Des 2026): [tanggal, menit]
  const SPEEDRUN = [['2024-05-28', 45], ['2024-06-06', 31.4], ['2024-10-04', 24.9], ['2024-10-11', 22.3], ['2024-10-14', 15.2], ['2024-10-18', 13.1], ['2024-10-18', 12], ['2024-11-03', 10.8], ['2024-11-06', 8.2], ['2024-11-08', 7.8], ['2024-11-10', 7.2], ['2024-11-19', 5.03], ['2024-11-24', 4.66], ['2024-12-04', 4.41], ['2024-12-08', 3.95], ['2024-12-10', 3.8], ['2024-12-17', 3.57], ['2025-01-04', 3.4], ['2025-01-13', 3.142], ['2025-01-16', 2.992], ['2025-01-26', 2.933], ['2025-02-01', 2.997], ['2025-05-24', 3.014], ['2025-05-24', 2.99], ['2025-05-25', 2.979], ['2025-05-30', 2.966], ['2025-07-13', 2.896], ['2025-07-13', 2.863], ['2025-07-18', 2.817], ['2025-08-23', 2.812], ['2025-09-03', 2.731], ['2025-09-05', 2.717], ['2025-09-10', 2.656], ['2025-09-11', 2.625], ['2025-09-15', 2.565], ['2025-09-18', 2.547], ['2025-09-21', 2.527], ['2025-09-23', 2.495], ['2025-09-27', 2.483], ['2025-09-29', 2.476], ['2025-09-30', 2.447], ['2025-10-04', 2.358], ['2025-10-24', 2.345], ['2025-10-27', 2.313], ['2025-11-10', 2.284], ['2025-11-16', 2.269], ['2025-11-29', 2.203], ['2025-12-10', 2.193], ['2025-12-11', 2.17], ['2025-12-14', 2.146], ['2025-12-18', 2.128], ['2025-12-19', 2.075], ['2025-12-21', 2.037], ['2025-12-22', 1.988], ['2025-12-26', 1.94], ['2025-12-29', 1.918], ['2025-12-31', 1.894], ['2026-01-04', 1.878], ['2026-01-07', 1.82], ['2026-01-10', 1.781], ['2026-01-16', 1.765], ['2026-01-18', 1.748], ['2026-01-19', 1.655], ['2026-01-26', 1.65], ['2026-01-30', 1.63], ['2026-01-30', 1.613], ['2026-01-31', 1.595], ['2026-01-31', 1.54], ['2026-01-31', 1.535], ['2026-02-02', 1.528], ['2026-02-03', 1.521], ['2026-02-06', 1.516], ['2026-02-10', 1.496], ['2026-02-12', 1.485], ['2026-02-16', 1.468], ['2026-02-23', 1.453], ['2026-02-28', 1.446], ['2026-03-06', 1.435], ['2026-03-22', 1.426], ['2026-04-04', 1.411], ['2026-04-08', 1.406], ['2026-04-22', 1.363], ['2026-04-29', 1.353], ['2026-05-20', 1.328], ['2026-05-21', 1.32], ['2026-05-27', 1.271], ['2026-05-27', 1.266], ['2026-06-11', 1.256], ['2026-07-13', 1.243], ['2026-07-17', 1.23], ['2026-08-03', 1.13], ['2026-08-06', 1.126], ['2026-08-30', 0.665]];
  // loss OpenAI dan AECI Anthropic (anthropic.com/research/measuring-capabilities-pacing-frontier, 4 Des 2026; via R44)
  const LOSS_AECI = [['GPT-4o', 0.904, 127], ['o1', 0.904, 142.5], ['o3', 0.902, 149], ['GPT-4.5', 0.876, 137]];
  const ITEMS = [
    { id: 'sehat', nama: 'Sehat (ilustrasi)', ilu: true, q: 'Apa diagnosis kurva ini?', opts: ['Training sehat: turun cepat lalu melandai menuju lantai', 'Overfitting', 'Divergen', 'LR terlalu kecil'], ans: 0, why: 'Bentuk hukum pangkat \\(L(t) = 2 + 3(1 + t/50)^{-0,5}\\): turun cepat di awal, lalu melandai mendekati lantai 2 (entropi data ilustrasi). Inilah pembanding untuk kurva lain.' },
    { id: 'spike', nama: 'Loss spike pulih (ilustrasi)', ilu: true, q: 'Lonjakan di t = 800 lalu kembali. Apa yang terjadi dan apa yang perlu dilakukan?', opts: ['Overfitting mendadak', 'Loss spike yang pulih: catat batch dan norma gradien; bila berulang, rollback dan lewati batch', 'Warmup terlalu panjang', 'Data validasi bocor'], ans: 1, why: 'Lonjakan pendek sering dipicu batch buruk atau logit yang tumbuh. PaLM mengalami ±20 lonjakan dan memulai ulang ±100 langkah sebelumnya sambil melewati ±200–500 batch. Coba smoothing EMA 0,95: lonjakannya hampir hilang dari grafik.' },
    { id: 'nan', nama: 'Divergen ke NaN (ilustrasi)', ilu: true, q: 'Loss naik eksponensial dari t = 600 lalu putus. Penyebab yang paling mungkin?', opts: ['LR terlalu kecil', 'Dataset terlalu besar', 'Divergensi: LR terlalu tinggi, overflow fp16 tanpa scaler, atau logit meledak', 'Training sudah selesai'], ans: 2, why: 'Kenaikan eksponensial sampai NaN adalah tanda divergensi. Obat umum: turunkan LR, bf16 atau GradScaler, clipping 1,0, QK-norm/z-loss, lalu rollback ke checkpoint sebelum t = 600.' },
    { id: 'plateau', nama: 'Plateau awal (ilustrasi)', ilu: true, q: 'Kurva sangat lambat turun dibanding kurva sehat. Diagnosis?', opts: ['LR terlalu kecil atau warmup terlalu panjang', 'Overfitting', 'Kebocoran data', 'Lantai entropi tercapai'], ans: 0, why: 'Kurva ini adalah kurva sehat dengan waktu 20× lebih lambat (\\(L(t/20)\\)): loss di t = 400 sama dengan kurva sehat di t = 20 (4,5355). Sapu LR pada model kecil dulu (Wortsman dkk. 2023).' },
    { id: 'overfit', nama: 'Train vs validasi (ilustrasi)', ilu: true, q: 'Train terus turun, validasi naik sesudah t = 700. Diagnosis?', opts: ['Loss spike', 'Overfitting: model menghafal data training', 'LR terlalu tinggi', 'Cooldown'], ans: 1, why: 'Celah train–validasi yang melebar adalah tanda overfitting. Jarang pada pretraining satu epoch, sering pada data kecil yang diulang atau fine-tuning. Validasi di t = 1.000: 2,6547 + 0,18 = 2,8347.' },
    { id: 'leak', nama: 'Validasi di bawah lantai (ilustrasi)', ilu: true, q: 'Lantai entropi data adalah 2 (garis merah). Validasi turun ke 1,7. Diagnosis?', opts: ['Model sangat bagus', 'Overfitting', 'Kebocoran: data validasi ikut ter-training (kontaminasi) atau target bocor', 'LR terlalu kecil'], ans: 2, why: 'Tidak ada model yang bisa lebih baik dari entropi data. Validasi di bawah lantai berarti data validasi pernah dilihat (duplikat, kontaminasi; M15) atau ada token yang selalu tertebak (contoh M13: token &lt;s&gt; di aliran training).' },
    { id: 'wsd', nama: 'Cooldown WSD (ilustrasi)', ilu: true, q: 'Loss tiba-tiba turun lebih cepat di t = 1.600. Apa penyebab yang paling wajar?', opts: ['Bug data', 'Overfitting', 'Fase cooldown jadwal WSD: LR diturunkan cepat di akhir', 'Model mulai menyalin'], ans: 2, why: 'Jadwal warmup–stable–decay menahan LR konstan lalu menurunkannya cepat di akhir; loss turun ekstra saat itu. Karena itu checkpoint tengah run dengan jadwal berbeda tidak bisa dibandingkan langsung (Wen dkk. 2025).' },
    { id: 'pythia', nama: 'Pythia-14m: benjolan induction (data nyata)', q: 'Antara 2,1 dan 4,2 miliar token, loss ulangan kedua (merah muda) jatuh tajam. Mengapa?', opts: ['Overfitting', 'Terbentuknya induction head: model mulai menyalin dari konteks', 'LR warmup selesai', 'Data berulang'], ans: 1, why: 'Skor head 3.3 naik 0,013 → 0,765 pada interval yang sama. Olsson dkk. 2022: induction head muncul tepat saat kemampuan in-context learning melonjak, "visible as a bump in the training loss". Data: inferensi kita atas checkpoint publik (aset checkpoint-training).' },
    { id: 'speedrun', nama: 'Speedrun modded-nanogpt (data nyata)', q: 'Waktu ke val loss 3,28 turun dari 45 menit ke 39,9 detik. Apa yang berubah?', opts: ['Modelnya jauh lebih besar', 'Algoritma dan kode: optimizer (Muon), arsitektur, presisi, jadwal, pada data dan 8×H100 yang sama', 'Jumlah GPU naik', 'Target loss dilonggarkan'], ans: 1, why: 'Tugas, data (FineWeb), perangkat (8×H100), dan target (≤ 3,28) dikunci, jadi semua percepatan datang dari algoritma dan kode. Nyalakan sumbu y log: tren mendekati garis lurus. Catatan: aturan pengukuran berubah sesudah rekor ke-21 (±4 detik).' },
    { id: 'samaloss', nama: 'Loss sama, kemampuan beda (data bersumber)', q: 'GPT-4o, o1, dan o3 punya loss hampir sama (0,902–0,904), tetapi AECI berbeda jauh. Kesimpulan yang benar?', opts: ['AECI pasti salah ukur', 'o1 dan o3 punya base model yang jauh lebih baik', 'Post-training (RL) mengubah kemampuan hampir tanpa mengubah pretraining loss', 'Loss yang lebih rendah selalu berarti model lebih mampu'], ans: 2, why: 'Anthropic (4 Des 2026), dengan angka loss OpenAI: RL skala besar membawa lonjakan kemampuan "but almost no change in loss". GPT-4.5 bahkan punya loss lebih rendah (0,876) tetapi AECI 137, di bawah o3 (149). AECI = versi internal Anthropic dari Epoch Capabilities Index.' },
  ];
  const mulberry = (seed) => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const noisy = (fn, seed) => { const g = mulberry(seed), ts = [], ys = []; for (let t = 0; t <= 2000; t += 5) { const v = fn(t); ts.push(t); ys.push(isFinite(v) ? v + (g() - 0.5) * 0.06 : NaN); } return { ts, ys }; };
  const ema = (ys, a) => { if (!a) return ys.slice(); const out = []; let m = null; ys.forEach((y) => { if (!isFinite(y)) { out.push(NaN); return; } m = m == null ? y : a * m + (1 - a) * y; out.push(m); }); return out; };
  VAI.lab('lab-kurva-loss', (el) => {
    const { c, r } = kit(el), score = {};
    c('item').innerHTML = ITEMS.map((it, i) => `<option value="${i}">${i + 1}. ${esc(it.nama)}</option>`).join('');
    let cur = 0;
    const plot = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      const it = ITEMS[cur], logy = c('logy').checked, a = Plot.area(w, h, { l: 50, r: 14, t: 30, b: 40 }), al = +c('ema').value;
      if (it.ilu) {
        const tag = it.id === 'overfit' || it.id === 'leak';
        const s1 = noisy(KURVA[it.id === 'overfit' ? 'overTrain' : it.id === 'leak' ? 'sehat' : it.id], 7 + cur), s2 = tag ? noisy(it.id === 'overfit' ? KURVA.overVal : KURVA.leakVal, 99 + cur) : null;
        const all = s1.ys.concat(s2 ? s2.ys : []).filter(isFinite), ymin = Math.max(logy ? 1.2 : 0, Math.min(...all) - 0.15), ymax = Math.min(it.id === 'nan' ? 12 : 6, Math.max(...all) + 0.2);
        const { sx, sy } = Plot.axes(ctx, a, { x: [0, 2000], y: [ymin, ymax], ylog: logy, theme, xlabel: 'langkah', ylabel: 'loss', yfmt: (v) => fx(v, 1) });
        if (it.id === 'leak') { ctx.save(); ctx.strokeStyle = theme.red; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(a.x0, sy(2)); ctx.lineTo(a.x1, sy(2)); ctx.stroke(); ctx.restore(); Plot.text(ctx, 'lantai entropi = 2', a.x1 - 4, sy(2) - 6, { theme, size: 11, align: 'right', color: theme.red }); }
        if (it.id === 'wsd') { ctx.save(); ctx.globalAlpha = 0.5; ctx.strokeStyle = theme.yellow; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(sx(0), a.y0 + 8); ctx.lineTo(sx(1600), a.y0 + 8); ctx.lineTo(sx(2000), a.y0 + 40); ctx.stroke(); ctx.restore(); Plot.text(ctx, 'LR (skema)', sx(1600) - 4, a.y0 + 20, { theme, size: 10.5, align: 'right', color: theme.yellow }); }
        Plot.line(ctx, s1.ts, ema(s1.ys, al), sx, sy, { color: theme.cyan, width: 2, clip: a });
        if (s2) Plot.line(ctx, s2.ts, ema(s2.ys, al), sx, sy, { color: theme.accent, width: 2, clip: a });
        if (it.id === 'nan') { const x = sx(900); Plot.text(ctx, '✕ NaN', x + 4, a.y0 + 14, { theme, size: 12, weight: 700, color: theme.red }); ctx.save(); ctx.strokeStyle = theme.red; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y1); ctx.stroke(); ctx.restore(); }
        Plot.legend(ctx, s2 ? [{ label: 'train', color: theme.cyan }, { label: 'validasi', color: theme.accent }] : [{ label: 'loss (ilustrasi)', color: theme.cyan }], a.x0 + 6, 18, theme);
      } else if (it.id === 'pythia') {
        const CK = ASET().checkpoints.filter((q) => q.step > 0);
        const { sx, sy } = Plot.axes(ctx, a, { x: [2e7, 4e11], y: logy ? [1.5, 16] : [0, 16], xlog: true, ylog: logy, theme, xlabel: 'token dilihat', ylabel: 'loss (nat)', yfmt: (v) => fx(v, 0) });
        const X = CK.map((q) => q.token_dilihat);
        Plot.line(ctx, X, CK.map((q) => q.loss_teks), sx, sy, { color: theme.cyan, width: 2.2 }); Plot.line(ctx, X, CK.map((q) => q.induksi_loss_ulangan2), sx, sy, { color: theme.accent, width: 2.4 }); Plot.line(ctx, X, CK.map((q) => q.induksi_loss_ulangan1), sx, sy, { color: theme.muted, width: 1.6, dash: [5, 4] });
        ctx.save(); ctx.globalAlpha = 0.12; ctx.fillStyle = theme.violet; ctx.fillRect(sx(2.1e9), a.y0, sx(4.19e9) - sx(2.1e9), a.h); ctx.restore();
        Plot.legend(ctx, [{ label: 'teks', color: theme.cyan }, { label: 'ulangan 2', color: theme.accent }, { label: 'ulangan 1', color: theme.muted, dash: [5, 4] }], a.x0 + 6, 18, theme);
      } else if (it.id === 'speedrun') {
        const t0 = Date.parse('2024-05-01'), day = (s) => (Date.parse(s) - t0) / 864e5, X = SPEEDRUN.map((d) => day(d[0])), Y = SPEEDRUN.map((d) => d[1]);
        const { sx, sy } = Plot.axes(ctx, a, { x: [0, day('2026-09-30')], y: logy ? [0.5, 60] : [0, 48], ylog: logy, theme, ylabel: 'menit ke loss 3,28', xticks: ['2024-07-01', '2025-01-01', '2025-07-01', '2026-01-01', '2026-07-01'].map(day), xfmt: (v) => { const d = new Date(t0 + v * 864e5); return (d.getMonth() + 1 === 1 ? 'Jan ' : 'Jul ') + String(d.getFullYear()).slice(2); }, yfmt: (v) => fx(v, v < 1 ? 1 : 0) });
        Plot.line(ctx, X, Y, sx, sy, { color: theme.accent, width: 2, step: true });
        X.forEach((x, i) => Plot.dot(ctx, sx(x), sy(Y[i]), 2.4, theme.accent));
        Plot.text(ctx, '45 menit', sx(X[0]) + 6, sy(45) + 4, { theme, size: 11, color: theme.ink2 }); Plot.text(ctx, '39,9 detik', sx(X[X.length - 1]) - 4, sy(0.665) - 8, { theme, size: 11, align: 'right', color: theme.ink2 });
      } else {
        const { sx, sy } = Plot.axes(ctx, a, { x: [0.87, 0.91], y: [120, 155], theme, xlabel: 'pretraining loss (dataset held-out OpenAI)', ylabel: 'AECI', xfmt: (v) => fx(v, 3), yfmt: (v) => fx(v, 0) });
        LOSS_AECI.forEach(([n, L, s], i) => { Plot.dot(ctx, sx(L), sy(s), 6, i === 3 ? theme.yellow : theme.accent); Plot.text(ctx, `${n} (${fx(L, 3)}; ${fx(s, 1)})`, sx(L) + (i === 3 ? 10 : -10), sy(s) + 4, { theme, size: 11.5, align: i === 3 ? 'left' : 'right', color: theme.ink, weight: 650 }); });
        ctx.save(); ctx.strokeStyle = theme.muted; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(sx(0.903), a.y0); ctx.lineTo(sx(0.903), a.y1); ctx.stroke(); ctx.restore();
        Plot.text(ctx, 'loss hampir sama', sx(0.903) - 4, a.y1 - 8, { theme, size: 11, align: 'right', color: theme.muted });
      }
    }, { height: 380 });
    const render = () => {
      const it = ITEMS[cur];
      showIf(el.querySelector('[data-show=ema]'), !!it.ilu); showIf(el.querySelector('[data-show=logy]'), it.id !== 'samaloss');
      r('cap').innerHTML = it.ilu ? '<b>Ilustrasi</b>: kurva sintetis deterministik (noise seed tetap) untuk pola bermasalah; bukan rekaman run.' : it.id === 'pythia' ? 'Data nyata: inferensi CPU 11 checkpoint Pythia-14m (aset checkpoint-training, 25 Des 2026). Pita ungu = 2,1–4,2 miliar token.' : it.id === 'speedrun' ? 'Data nyata: rekor track 1 modded-nanogpt (README, dibuka 24 Des 2026), 93 entri termasuk penimingan ulang rekor ke-21.' : 'Data bersumber: Anthropic, 4 Des 2026 (angka loss OpenAI; AECI internal Anthropic).';
      const done = score[it.id];
      r('opts').innerHTML = `<p class="small mb0"><b>${esc(it.q)}</b></p>` + it.opts.map((o, i) => `<button type="button" data-k="${i}" class="${done != null ? (i === it.ans ? 'ok' : i === done ? 'no' : '') : ''}">${String.fromCharCode(65 + i)}. ${esc(o)}</button>`).join('');
      r('jawab').innerHTML = done != null ? `<h4>${done === it.ans ? 'Tepat' : 'Belum tepat'}: jawaban ${String.fromCharCode(65 + it.ans)}</h4><p class="small mb0">${it.why}</p>` : '<p class="small muted mb0">Pilih satu diagnosis untuk membuka penjelasan dan sumbernya.</p>';
      if (done != null && VAI.renderMath) VAI.renderMath(r('jawab'));
      const n = Object.keys(score).length, ok = Object.entries(score).filter(([k, v]) => ITEMS.find((x) => x.id === k).ans === v).length;
      let extra = '';
      if (it.id === 'sehat') extra = stat(fx(base(2000), 4), 'L(2.000) tanpa noise');
      if (it.id === 'spike') extra = stat(fx(KURVA.spike(800), 4), 'L(800) tanpa noise');
      if (it.id === 'plateau') extra = stat(fx(KURVA.plateau(400), 4), 'L(400) = sehat L(20)');
      if (it.id === 'overfit') extra = stat(fx(KURVA.overVal(1000), 4), 'validasi t = 1.000');
      r('out').innerHTML = stat(`${ok} / ${n}`, 'benar / dijawab', 'acc') + stat(`${cur + 1} / ${ITEMS.length}`, 'kurva') + extra;
      plot.redraw();
    };
    r('opts').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; const it = ITEMS[cur]; if (score[it.id] == null) score[it.id] = +b.dataset.k; render(); });
    c('item').addEventListener('change', () => { cur = +c('item').value; render(); });
    c('prev').addEventListener('click', () => { cur = (cur + ITEMS.length - 1) % ITEMS.length; c('item').value = cur; render(); });
    c('next').addEventListener('click', () => { cur = (cur + 1) % ITEMS.length; c('item').value = cur; render(); });
    c('ema').addEventListener('input', VAI.debounce(() => plot.redraw(), 16));
    c('logy').addEventListener('change', () => plot.redraw());
    render();
  });

  /* ---------- selftest: nilai acuan dari riset R16 §7 (vektor_uji.py) dan skrip code/, bukan dari kode lab ---------- */
  (VAI.m16 = VAI.m16 || {}).selftest = () => {
    const out = [], row = (lab, name, got, exp, tol, rel) => out.push({ lab, name, got, exp, tol, pass: isFinite(got) && Math.abs(got - exp) <= (rel ? tol * Math.abs(exp) : tol) });
    // lab-chinchilla (R16 §7.1)
    const hb = KONS.hoffmann_bulat, o21 = SL.opt(hb, 1e21), oG = SL.opt(hb, 5.76e23), oB = SL.opt(KONS.besiroglu2024, 5.76e23), oT = SL.opt(KONS.hoffmann_tex, 3.8e25);
    row('lab-chinchilla', 'Hoffmann bulat C 1e21: N* 1,824e9', o21.N, 1.824e9, 1e-3, true); row('lab-chinchilla', 'C 1e21: D* 9,136e10', o21.D, 9.136e10, 1e-3, true); row('lab-chinchilla', 'C 1e21: D/N 50,08', o21.D / o21.N, 50.08, 1e-3, true); row('lab-chinchilla', 'C 1e21: L* 2,3289', o21.L, 2.3289, 1e-4); row('lab-chinchilla', 'eksponen a 0,4516', o21.a, 0.4516, 1e-4);
    row('lab-chinchilla', 'Gopher: N* 3,219e10', oG.N, 3.219e10, 1e-3, true); row('lab-chinchilla', 'Gopher: D* 2,982e12', oG.D, 2.982e12, 1e-3, true); row('lab-chinchilla', 'Gopher: L* 1,9307', oG.L, 1.9307, 1e-4);
    row('lab-chinchilla', 'Besiroglu Gopher: N* 7,225e10', oB.N, 7.225e10, 1e-3, true); row('lab-chinchilla', 'Besiroglu Gopher: D/N 18,39', oB.D / oB.N, 18.39, 1e-3, true); row('lab-chinchilla', 'Besiroglu Gopher: L* 1,9744', oB.L, 1.9744, 1e-4);
    row('lab-chinchilla', 'TeX C 3,8e25: N* 2,729e11', oT.N, 2.729e11, 1e-3, true); row('lab-chinchilla', 'TeX C 3,8e25: D/N 85,06', oT.D / oT.N, 85.06, 1e-3, true); row('lab-chinchilla', 'TeX C 3,8e25: L* 1,8110', oT.L, 1.811, 1e-4);
    [[1e8, 2.6198], [1e9, 2.34], [1e10, 2.416]].forEach(([N, L]) => row('lab-chinchilla', `isoFLOP 1e21: L(${N.toExponential(0)})`, SL.L(hb, N, 1e21 / (6 * N)), L, 1e-4));
    row('lab-chinchilla', 'Chinchilla 70B/1,4T: L 1,9366', SL.L(hb, 70e9, 1.4e12), 1.9366, 1e-4); row('lab-chinchilla', 'GPT-3 175B/300B: L 2,0023', SL.L(hb, 175e9, 300e9), 2.0023, 1e-4); row('lab-chinchilla', 'GPT-3: L* pada C sama 1,9541', SL.opt(hb, 6 * 175e9 * 300e9).L, 1.9541, 1e-4);
    // lab-memori-training (R16 §7.2; GB = 1e9 byte)
    const base7 = { prec: 'mix', opt: 'adamw', s: 4096, b: 1, zero: 0, nd: 1 }, m7 = MEM_PRESET['7b'], G = 1e9;
    const v1 = memori(m7, Object.assign({ act: 'none' }, base7)), v2 = memori(m7, Object.assign({ act: 'flash' }, base7)), v3 = memori(m7, Object.assign({ act: 'flashckpt' }, base7));
    row('lab-memori-training', '7B: bobot 13,48 GB', v1.W / G, 13.48, 1e-3); row('lab-memori-training', '7B: state 80,88 GB', v1.O / G, 80.88, 1e-3); row('lab-memori-training', '7B tanpa trik: aktivasi 104,153 GB', v1.A / G, 104.153, 1e-3); row('lab-memori-training', '7B: logit 0,524 GB', v1.logit / G, 0.524, 1e-3); row('lab-memori-training', '7B tanpa trik: total 212,517 GB', v1.total / G, 212.517, 1e-3);
    row('lab-memori-training', '7B flash: aktivasi 18,254 GB', v2.A / G, 18.254, 1e-3); row('lab-memori-training', '7B flash: total 126,618 GB', v2.total / G, 126.618, 1e-3); row('lab-memori-training', '7B flash+ckpt: aktivasi 1,644 GB', v3.A / G, 1.644, 1e-3); row('lab-memori-training', '7B flash+ckpt: total 110,008 GB', v3.total / G, 110.008, 1e-3);
    const z = (st) => { const q = memori(MEM_PRESET.zero, { prec: 'mix', opt: 'adamw', s: 4096, b: 1, act: 'none', zero: st, nd: 64 }); return (q.W + q.G + q.O) / G; };
    [[0, 120], [1, 31.406], [2, 16.641], [3, 1.875]].forEach(([s, e]) => row('lab-memori-training', `ZeRO 7,5B N_d 64 tahap ${s}: ${e} GB`, z(s), e, 1e-3));
    const g2c = memori(MEM_PRESET.gpt2, { prec: 'mix', opt: 'adamw', s: 1024, b: 8, act: 'none', zero: 0, nd: 1 }), g2f = memori(MEM_PRESET.gpt2, { prec: 'fp32', opt: 'adamw', s: 1024, b: 8, act: 'none', zero: 0, nd: 1 });
    row('lab-memori-training', 'GPT-2 b8 s1024: aktivasi 16-bit 8,607 GB (R16)', g2c.A / G, 8.607, 1e-3); row('lab-memori-training', 'GPT-2 b8 s1024: logit 1,647 GB', g2c.logit / G, 1.647, 1e-3); row('lab-memori-training', 'GPT-2 fp32: total 20,851 GB (aktivasi ×2)', g2f.total / G, 20.851, 2e-3);
    // lab-topologi-3d (R16 §7.3)
    const d7 = TOPO.ddp({ N: 8, psi: 7e9 });
    row('lab-topologi-3d', 'DDP 7B N8: 24,500 GB per GPU', d7.comm / G, 24.5, 1e-3); row('lab-topologi-3d', 'DDP 7B N8: 0,0544 s pada 450 GB/s', d7.comm / BW_NVLINK, 0.0544, 1e-4); row('lab-topologi-3d', 'FSDP 7B N8: 36,750 GB', TOPO.fsdp({ N: 8, psi: 7e9 }).comm / G, 36.75, 1e-3); row('lab-topologi-3d', 'FSDP 7B N64: 41,344 GB', TOPO.fsdp({ N: 64, psi: 7e9 }).comm / G, 41.344, 1e-3);
    [[4, 1, 0.75], [4, 4, 0.4286], [4, 8, 0.2727], [4, 32, 0.0857], [8, 32, 0.1795]].forEach(([p, m, e]) => row('lab-topologi-3d', `gelembung p ${p} m ${m}`, TOPO.pp({ psi: 7e9, p, m, h: 4096 }).bubble, e, 1e-4));
    row('lab-topologi-3d', 'TP b1 s4096 h4096 t8: 0,2349 GB per lapis', TOPO.tp({ psi: 7e9, t: 8, h: 4096, L: 32 }).perLayer / G, 0.2349, 1e-4); row('lab-topologi-3d', 'DDP 124,44M N2: 0,249 GB', TOPO.ddp({ N: 2, psi: 124.44e6 }).comm / G, 0.249, 1e-3);
    // lab-biaya-training (R16 §7.4)
    const b1 = biaya({ F: 6 * 70e9 * 2e12, peak: 312e12, mfu: 0, harga: 2, ngpu: 2048, balik: true, gpujam: 1720320, kurs: 18442 });
    row('lab-biaya-training', 'Llama 2 70B: MFU implisit 0,4347', b1.mfu, 0.4347, 1e-4); row('lab-biaya-training', 'Llama 2 70B: $3,441 juta pada $2', b1.usd / 1e6, 3.441, 1e-3);
    const b2 = biaya({ F: 6 * 405e9 * 15.6e12, peak: 989e12, mfu: 0.4, harga: 2, ngpu: 16384, balik: false, kurs: 1 });
    row('lab-biaya-training', 'Llama 3 405B: F 3,791e25', 6 * 405e9 * 15.6e12, 3.791e25, 1e-3, true); row('lab-biaya-training', 'Llama 3 405B: GPU-jam 2,662e7', b2.gj, 2.662e7, 1e-3, true); row('lab-biaya-training', 'Llama 3 405B: $5,324e7', b2.usd, 5.324e7, 1e-3, true); row('lab-biaya-training', 'Llama 3 405B: 67,69 hari / 16.384 GPU', b2.hari, 67.69, 1e-2);
    const b3 = biaya({ F: 6 * 37e9 * 14.8e12, peak: 989e12, mfu: 0, harga: 2, ngpu: 2048, balik: true, gpujam: 2664000, kurs: 1 });
    row('lab-biaya-training', 'DeepSeek-V3: 3,426e14 FLOP/s/GPU', b3.perGpu, 3.426e14, 1e-3, true); row('lab-biaya-training', 'DeepSeek-V3: MFU 0,3464 (989 TFLOPS)', b3.mfu, 0.3464, 1e-4); row('lab-biaya-training', 'DeepSeek-V3: MFU 0,1732 (puncak FP8 1.978)', b3.perGpu / 1978e12, 0.1732, 1e-4);
    const b4 = biaya({ F: 6 * 174.6e9 * 300e9, peak: 312e12, mfu: 0.4, harga: 2, ngpu: 2048, balik: false, kurs: 1 });
    row('lab-biaya-training', 'GPT-3 (hipotetis): GPU-jam 6,995e5', b4.gj, 6.995e5, 1e-3, true); row('lab-biaya-training', 'GPT-3: $1,399 juta', b4.usd / 1e6, 1.399, 1e-3);
    const b5 = biaya({ F: 4.3307841312289460e19, peak: 989e12, mfu: 0, harga: 3, ngpu: 8, balik: true, gpujam: (8 * 10949) / 3600, kurs: 1 });
    row('lab-biaya-training', 'nanochat: MFU 0,4999', b5.mfu, 0.4999, 1e-4); row('lab-biaya-training', 'nanochat: 24,33 GPU-jam', b5.gj, 24.33, 1e-2); row('lab-biaya-training', 'nanochat: $72,99 pada $3', b5.usd, 72.99, 1e-2);
    // lab-menonton-belajar (R16 §7.5, aset)
    const A = ASET(), at = (s) => A.checkpoints.find((q) => q.step === s);
    row('lab-menonton-belajar', 'langkah 0: loss teks 11,0495', at(0).loss_teks, 11.0495, 1e-4); row('lab-menonton-belajar', 'ln 50.304 = 10,8258', A.meta.lnV, 10.8258, 1e-4); row('lab-menonton-belajar', 'langkah 0: selisih −0,008', at(0).selisih_urutan, -0.008, 1e-4); row('lab-menonton-belajar', 'langkah 0: entropi 10,626', at(0).entropi_prediksi, 10.626, 1e-3);
    row('lab-menonton-belajar', 'langkah 256: teks 7,1860', at(256).loss_teks, 7.186, 1e-4); row('lab-menonton-belajar', 'langkah 256: diacak 7,7639', at(256).loss_acak, 7.7639, 1e-4); row('lab-menonton-belajar', 'langkah 256: greedy 16 koma', at(256).greedy['Once upon a time, there was a'] === ',,,,,,,,,,,,,,,,' ? 1 : 0, 1, 0);
    row('lab-menonton-belajar', 'langkah 1.000: head 2.2 = 0,2556', at(1000).skor_prev_per_head['2.2'], 0.2556, 1e-4); row('lab-menonton-belajar', 'langkah 1.000: ulangan 2 = 12,6526', at(1000).induksi_loss_ulangan2, 12.6526, 1e-4);
    row('lab-menonton-belajar', 'langkah 2.000: ulangan 2 = 7,7407', at(2000).induksi_loss_ulangan2, 7.7407, 1e-4); row('lab-menonton-belajar', 'langkah 2.000: head 3.3 = 0,7653', at(2000).skor_induksi_per_head['3.3'], 0.7653, 1e-4);
    row('lab-menonton-belajar', 'langkah 143.000: teks 3,5198', at(143000).loss_teks, 3.5198, 1e-4); row('lab-menonton-belajar', 'langkah 143.000: diacak 8,2292', at(143000).loss_acak, 8.2292, 1e-4); row('lab-menonton-belajar', 'langkah 143.000: ulangan 2 = 1,8436', at(143000).induksi_loss_ulangan2, 1.8436, 1e-4); row('lab-menonton-belajar', 'langkah 143.000: head 3.3 = 0,9463', at(143000).skor_induksi_per_head['3.3'], 0.9463, 1e-4);
    // lab-kurva-loss (R16 §7.6)
    row('lab-kurva-loss', 'dasar L(0) = 5,0000', base(0), 5, 1e-4); row('lab-kurva-loss', 'dasar L(50) = 4,1213', base(50), 4.1213, 1e-4); row('lab-kurva-loss', 'dasar L(2.000) = 2,4685', base(2000), 2.4685, 1e-4);
    row('lab-kurva-loss', 'spike L(800) = 3,9276', KURVA.spike(800), 3.9276, 1e-4); row('lab-kurva-loss', 'plateau L(400) = 4,5355', KURVA.plateau(400), 4.5355, 1e-4); row('lab-kurva-loss', 'overfit val(1.000) = 2,8347', KURVA.overVal(1000), 2.8347, 1e-4);
    return out;
  };
})();
