/* =========================================================================
   M24 · Belajar dari Preferensi & Reward — lab interaktif
   Semua angka dihitung di browser. Inti RL: SIM.bandit / SIM.dpo / SIM.grpo (assets/js/lib/sim.js, diuji terhadap
   sidecar R24). Lanskap 3D dan reward hacking: fungsi sintetis R24 §7.3 dan §7.5 (diberi label ilustratif).
   Vektor uji: research/data/R24-preferensi-rl.json (lihat VAI.m24.selftest di akhir berkas).
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 4) => (Number.isFinite(+v) ? Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−') : '–');
  const ni = (v) => Number(v).toLocaleString('id-ID');
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const softmax = (z) => SIM.softmax(z);
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const pickCum = (pi, u) => { let c = 0; for (let k = 0; k < pi.length; k++) { c += pi[k]; if (u < c) return k; } return pi.length - 1; };
  const watch = (el, fn) => new IntersectionObserver((e) => fn(e[e.length - 1].isIntersecting)).observe(el);

  /* =====================================================================
     Inti bandit (R24 §7.1). Untuk batch 1 identik dengan SIM.bandit (urutan u1 → aksi, u2 → reward).
     mode: 'none' (tanpa baseline) | 'ema' (rata-rata bergerak 0,9, awal 0) | 'oracle' (b = π·p eksak)
     ===================================================================== */
  const P_REW = [0.2, 0.9, 0.5, 0.4], TH0 = [1, 0, -1, 0.5], ABCD = ['A', 'B', 'C', 'D'];
  const bandit = ({ seed = 24, lr = 0.5, batch = 1, mode = 'none' } = {}) => {
    const rng = SIM.rng(seed), th = TH0.slice(); let b = 0, t = 0;
    const B = { th, get b() { return b; }, pi: () => softmax(th) };
    B.baseline = (pi) => (mode === 'none' ? 0 : mode === 'ema' ? b : dot(pi, P_REW));
    B.step = () => {
      const pi = softmax(th), bb = B.baseline(pi), g = [0, 0, 0, 0], picks = []; let rs = 0;
      for (let k = 0; k < batch; k++) {
        const u1 = rng.uniform(), a = pickCum(pi, u1), u2 = rng.uniform(), r = u2 < P_REW[a] ? 1 : 0;
        for (let j = 0; j < 4; j++) g[j] += ((r - bb) * ((j === a ? 1 : 0) - pi[j])) / batch;
        rs += r; picks.push({ a, r, u1, u2 });
      }
      for (let j = 0; j < 4; j++) th[j] += lr * g[j];
      if (mode === 'ema') b = 0.9 * b + 0.1 * (rs / batch);
      return { t: t++, pi, bb, g, picks, rMean: rs / batch };
    };
    return B;
  };
  /** trace varians eksak taksiran gradien (rata-rata batch sampel) pada θ dengan baseline b */
  const banditVar = (th, b, batch) => SIM.bandit.gradVariance(th, P_REW, b) / batch;
  /** lintasan gradien eksak θ += lr·π⊙(p − π·p) (tanpa derau sampling) */
  const banditExact = (lr, n) => { let th = TH0.slice(); const out = [softmax(th)]; for (let s = 0; s < n; s++) { const e = SIM.bandit.exactGrad(th, P_REW); th = th.map((v, i) => v + lr * e.grad[i]); out.push(softmax(th)); } return out; };

  /* =====================================================================
     HERO — REINFORCE dengan baseline pada empat jawaban, satu langkah per ±80 ms
     ===================================================================== */
  VAI.lab('hero-m24', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('aria-label', 'REINFORCE: peluang empat jawaban berubah setelah tiap jawaban dinilai'); el.appendChild(cv);
    const ctx = cv.getContext('2d'); let W = 0, H = 0, dpr = 1, vis = true, raf = 0, lastT = 0, seed = 24, B = bandit({ seed, lr: 0.5, mode: 'ema' }), last = null, hist = [], flash = 0;
    const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const size = () => { const r = el.getBoundingClientRect(); W = Math.max(200, r.width); H = Math.max(180, r.height); dpr = Math.min(2, window.devicePixelRatio || 1); cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.width = W + 'px'; cv.style.height = H + 'px'; draw(); };
    const draw = () => {
      if (!W) return; const t = Plot.theme(); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
      const pi = B.pi(), cols = [t.cyan, t.green, t.yellow, t.violet], top = 58, bot = H - 46, bw = Math.min(54, (W - 60) / 6), gap = (W - 4 * bw) / 5;
      Plot.text(ctx, Plot.fitText(ctx, ['Model mencoba, dinilai, lalu menggeser peluang', 'Mencoba → dinilai → geser'], W - 24, { theme: t, size: 13, weight: 650 }), 12, 22, { theme: t, size: 13, weight: 650, color: t.ink });
      Plot.text(ctx, `REINFORCE + baseline · langkah ${B.t || hist.length} · E[R] = ${nf(dot(pi, P_REW), 3)}`, 12, 40, { theme: t, size: 11.5, color: t.muted });
      for (let k = 0; k < 4; k++) {
        const x = gap + k * (bw + gap), hgt = pi[k] * (bot - top);
        ctx.fillStyle = cols[k]; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x, bot - hgt, bw, Math.max(1, hgt), 4); ctx.fill(); ctx.globalAlpha = 1;
        Plot.text(ctx, nf(pi[k], 2), x + bw / 2, bot - hgt - 6, { theme: t, size: 11, align: 'center', color: t.ink2, mono: true });
        Plot.text(ctx, ABCD[k], x + bw / 2, bot + 16, { theme: t, size: 13, weight: 700, align: 'center', color: t.ink });
        Plot.text(ctx, `p = ${nf(P_REW[k], 1)}`, x + bw / 2, bot + 32, { theme: t, size: 10.5, align: 'center', color: t.muted, mono: true });
        if (last && last.picks[0].a === k && flash > 0) { ctx.save(); ctx.globalAlpha = Math.min(1, flash); ctx.strokeStyle = last.rMean ? t.green : t.red; ctx.lineWidth = 2.5; Plot.rrect(ctx, x - 3, top - 4, bw + 6, bot - top + 8, 6); ctx.stroke(); Plot.text(ctx, last.rMean ? 'reward 1' : 'reward 0', x + bw / 2, top + 10, { theme: t, size: 11, weight: 700, align: 'center', color: last.rMean ? t.green : t.red }); ctx.restore(); }
      }
      ctx.strokeStyle = t.line2; ctx.beginPath(); ctx.moveTo(gap - 6, bot + 0.5); ctx.lineTo(W - gap + 6, bot + 0.5); ctx.stroke();
    };
    const tick = (now) => {
      if (!vis) return; raf = requestAnimationFrame(tick);
      if (now - lastT < 85) { flash -= 0.05; draw(); return; }
      lastT = now; last = B.step(); hist.push(last); flash = 1;
      if (hist.length >= 400) { seed = seed % 40 + 1; B = bandit({ seed, lr: 0.5, mode: 'ema' }); hist = []; }
      draw();
    };
    new ResizeObserver(size).observe(el); size();
    if (reduce) { for (let i = 0; i < 400; i++) hist.push(B.step()); draw(); return; }
    watch(el, (v) => { vis = v; cancelAnimationFrame(raf); if (v) raf = requestAnimationFrame(tick); });
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Policy Gradient pada Pilihan Token (training live di browser)
     ===================================================================== */
  VAI.lab('lab-bandit-pg', (el) => {
    const { c, r } = kit(el), N = 400;
    let L = null, R = null, hist = null, exact = null, avg20 = null, running = false, visible = true, lastStep = null;
    const cfg = () => ({ lr: +c('lr').value, batch: +c('batch').value, seed: +c('seed').value, rightMode: c('bl').value });
    const colors = (t) => { const rev = c('reveal').checked; return [t.cyan, rev ? t.green : t.violet, t.yellow, t.orange]; };
    const mkPanel = (side) => { let p = null; p = Plot.mount(r(side), ({ ctx, w, h, theme }) => {
      if (!hist) return;
      const H0 = hist[side], cols = colors(theme), rev = c('reveal').checked, narrow = w < 330;
      const leg = ABCD.map((s, k) => ({ label: rev ? `${s} (p ${nf(P_REW[k], 1)})` : s, color: cols[k] })), rows = Plot.legendRows(ctx, leg, w - 50, theme).length;
      const a = Plot.area(w, h, { l: 38, r: 16, t: 36 + 16 * (rows - 1), b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, N], y: [0, 1], xlabel: 'langkah', theme, yticks: [0, 0.25, 0.5, 0.75, 1], xticks: narrow ? [0, 200, 400] : [0, 100, 200, 300, 400] });
      Plot.text(ctx, side === 'kiri' ? 'Tanpa baseline' : c('bl').value === 'oracle' ? 'Baseline oracle b = E[R]' : 'Baseline rata-rata bergerak', 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.legendWrap(ctx, leg, a.x0, 30, w - 50, theme);
      Plot.line(ctx, null, exact.map((q) => q[1]), sx, sy, { color: cols[1], width: 1.4, dash: [5, 4], clip: a, alpha: 0.9 });
      for (let k = 0; k < 4; k++) Plot.line(ctx, null, H0.map((q) => q[k]), sx, sy, { color: cols[k], width: k === 1 ? 2.2 : 1.6, clip: a });
      const tl = H0.length - 1; for (let k = 0; k < 4; k++) Plot.dot(ctx, sx(tl), sy(H0[tl][k]), 3.5, cols[k], theme.bg);
    }, { height: 240 }); return p; };
    const pL = mkPanel('kiri'), pR = mkPanel('kanan');
    let pV = null; pV = Plot.mount(r('var'), ({ ctx, w, h, theme }) => {
      if (!hist) return;
      const mx = Math.max(0.05, ...hist.varL, ...hist.varR, ...avg20.L, ...avg20.R) * 1.08, leg = [{ label: 'tanpa baseline', color: theme.red }, { label: 'dengan baseline', color: theme.cyan }, { label: 'rata-rata 20 seed', color: theme.muted, dash: [5, 4] }];
      const rows = Plot.legendRows(ctx, leg, w - 60, theme).length, a = Plot.area(w, h, { l: 48, r: 16, t: 22 + 16 * rows, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, N], y: [0, mx], xlabel: 'langkah', theme, xticks: w < 330 ? [0, 200, 400] : [0, 100, 200, 300, 400] });
      Plot.text(ctx, 'trace varians gradien satu langkah (eksak)', 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.legendWrap(ctx, leg, a.x0, 32, w - 60, theme);
      Plot.line(ctx, null, avg20.L, sx, sy, { color: theme.red, width: 1.3, dash: [5, 4], clip: a, alpha: 0.8 });
      Plot.line(ctx, null, avg20.R, sx, sy, { color: theme.cyan, width: 1.3, dash: [5, 4], clip: a, alpha: 0.8 });
      Plot.line(ctx, null, hist.varL, sx, sy, { color: theme.red, width: 2, clip: a });
      Plot.line(ctx, null, hist.varR, sx, sy, { color: theme.cyan, width: 2, clip: a });
    }, { height: 210 });
    const compute20 = (k) => { const o = { L: new Array(N + 1).fill(0), R: new Array(N + 1).fill(0) }; for (let s = 1; s <= 20; s++) for (const [side, mode] of [['L', 'none'], ['R', k.rightMode]]) { const b = bandit({ seed: s, lr: k.lr, batch: k.batch, mode }); for (let t = 0; t <= N; t++) { o[side][t] += banditVar(b.th, b.baseline(b.pi()), k.batch) / 20; if (t < N) b.step(); } } return o; };
    const reset = () => {
      running = false; c('run').textContent = 'Latih 400 langkah'; const k = cfg();
      L = bandit({ seed: k.seed, lr: k.lr, batch: k.batch, mode: 'none' }); R = bandit({ seed: k.seed, lr: k.lr, batch: k.batch, mode: k.rightMode });
      hist = { kiri: [L.pi()], kanan: [R.pi()], varL: [banditVar(L.th, 0, k.batch)], varR: [banditVar(R.th, R.baseline(R.pi()), k.batch)], rL: [], rR: [] };
      exact = banditExact(k.lr, N); avg20 = compute20(k); lastStep = null; paint();
    };
    const stepOnce = () => {
      if (hist.kiri.length > N) return false; const k = cfg();
      const sl = L.step(), sr = R.step(); lastStep = { sl, sr };
      hist.kiri.push(L.pi()); hist.kanan.push(R.pi()); hist.rL.push(sl.rMean); hist.rR.push(sr.rMean);
      hist.varL.push(banditVar(L.th, 0, k.batch)); hist.varR.push(banditVar(R.th, R.baseline(R.pi()), k.batch));
      return true;
    };
    const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
    const descr = (s, name, rev) => { if (!s) return ''; const p0 = s.picks[0], d = s.g.map((g) => g * +c('lr').value), ch = d.map((v, i) => `${ABCD[i]} ${v > 1e-12 ? '↑' : v < -1e-12 ? '↓' : '='}`).join(' '), zero = d.every((v) => Math.abs(v) < 1e-12);
      return `<tr><td>${name}</td><td>${s.picks.length > 1 ? `${s.picks.length} jawaban, reward rata-rata ${nf(s.rMean, 2)}` : `pilih <b>${ABCD[p0.a]}</b>, reward ${p0.r}`}</td><td>b = ${nf(s.bb, 3)}</td><td>${zero ? '<b>tidak berubah</b>' : ch}</td></tr>`; };
    const paint = () => {
      pL.redraw(); pR.redraw(); pV.redraw();
      const t = hist.kiri.length - 1, piL = hist.kiri[t], piR = hist.kanan[t], rev = c('reveal').checked, k = cfg();
      const sl = lastStep && lastStep.sl, zeroL = sl && sl.g.every((v) => Math.abs(v) < 1e-12);
      const piTxt = (pi) => pi.map((v, i) => `${ABCD[i]} ${nf(v, 3)}`).join(' · ');
      r('info').innerHTML = `<h4>Langkah ${lastStep ? lastStep.sl.t : '–'}</h4>${lastStep ? `<table>${descr(lastStep.sl, 'kiri', rev)}${descr(lastStep.sr, 'kanan', rev)}</table>` : '<p class="small mb0">Klik <b>Satu langkah</b> untuk melihat satu update, atau <b>Latih 400 langkah</b>.</p>'}<p class="small mb0">π kiri: ${piTxt(piL)}<br>π kanan: ${piTxt(piR)}</p>${zeroL && sl.picks.length === 1 && sl.picks[0].r === 0 ? '<p class="small mb0"><b>Reward nol → tidak belajar</b> (tanpa baseline, (r − b) = 0).</p>' : ''}${k.lr > 2 ? '<p class="small mb0" style="color:var(--orange)"><b>Learning rate besar.</b> Kebijakan bisa berkomitmen pada jawaban buruk sebelum cukup menjelajah.</p>' : ''}${rev ? '<p class="small mb0">Reward tersembunyi: A 0,2 · <b>B 0,9</b> · C 0,5 · D 0,4. Model tidak pernah membaca angka ini.</p>' : ''}`;
      r('out').innerHTML = stat(ni(t), 'langkah', 'acc') + stat(nf(piL[1]), rev ? 'P(B, terbaik) · tanpa baseline' : 'P(B) · tanpa baseline') + stat(nf(piR[1]), rev ? 'P(B, terbaik) · dengan baseline' : 'P(B) · dengan baseline', 'cyan') + stat(nf(hist.varL[t]) + ' / ' + nf(hist.varR[t]), 'varians eksak kiri / kanan') + stat(t ? nf(mean(hist.rL.slice(-100)), 2) + ' / ' + nf(mean(hist.rR.slice(-100)), 2) : '–', 'reward rata-rata ≤ 100 langkah terakhir');
    };
    const loop = () => {
      if (!running || !visible) return; const n = +c('speed').value; let more = true;
      for (let i = 0; i < n && more; i++) more = stepOnce();
      paint();
      if (!more || hist.kiri.length > N) { running = false; c('run').textContent = 'Selesai (400 langkah)'; return; }
      requestAnimationFrame(loop);
    };
    watch(el, (v) => { visible = v; if (v && running) requestAnimationFrame(loop); });
    c('run').addEventListener('click', () => { if (hist.kiri.length > N) reset(); running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('step').addEventListener('click', () => { running = false; c('run').textContent = 'Lanjutkan'; stepOnce(); paint(); });
    c('reset').addEventListener('click', reset);
    c('reveal').addEventListener('change', paint);
    c('speed').addEventListener('change', () => {});
    const deb = VAI.debounce(reset, 80);
    ['lr', 'batch', 'seed'].forEach((n) => c(n).addEventListener('input', deb));
    c('bl').addEventListener('change', reset);
    reset();
  });

  /* =====================================================================
     Lab 2 — DPO: menggeser preferensi (SIM.dpo, R24 §7.2)
     ===================================================================== */
  const DPO_BETAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2], R_STAR = [0, 1, 0.5, -0.5, 1.5], LOGIT_REF = [1, 0.5, 0, -0.5, -1], ABCDE = ['A', 'B', 'C', 'D', 'E'];
  const PAIRS5 = []; for (let i = 0; i < 5; i++) for (let j = i + 1; j < 5; j++) PAIRS5.push([i, j]);
  const dpoOpt = (beta) => { const pr = softmax(LOGIT_REF), w = pr.map((v, i) => v * Math.exp(R_STAR[i] / beta)), Z = w.reduce((a, v) => a + v, 0); return { pi: w.map((v) => v / Z), logZ: Math.log(Z) }; };
  VAI.lab('lab-dpo', (el) => {
    const { c, r } = kit(el), NMAX = 3000; let D = null, hist = null, running = false, visible = true;
    const beta = () => DPO_BETAS[+c('beta').value], labels = () => c('labels').value;
    const paintBeta = () => { const o = c('beta').parentElement.querySelector('output'); if (o) o.textContent = String(beta()).replace('.', ','); };
    const fillPairs = () => { const sel = c('pair'), cur = sel.value || '3'; sel.innerHTML = PAIRS5.map(([i, j], k) => { const p = labels() === 'hard' ? (R_STAR[i] > R_STAR[j] ? 1 : R_STAR[i] < R_STAR[j] ? 0 : 0.5) : SIM.sigmoid(R_STAR[i] - R_STAR[j]); return `<option value="${k}">${ABCDE[i]} vs ${ABCDE[j]} (P(${ABCDE[i]} lebih baik) = ${nf(p, 3)})</option>`; }).join(''); sel.value = cur; };
    let pB = null; pB = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!D) return;
      const pi = D.pi(), pr = D.piRef, opt = dpoOpt(beta()).pi, showOpt = c('opt').checked;
      const leg = [{ label: 'acuan π_ref', color: theme.muted, mark: 'box' }, { label: 'kebijakan π_θ', color: theme.accent, mark: 'box' }].concat(showOpt ? [{ label: 'optimum RLHF', color: theme.ink, dash: [5, 4] }] : []);
      const rows = Plot.legendRows(ctx, leg, w - 20, theme).length, a = Plot.area(w, h, { l: 40, r: 10, t: 18 + 16 * rows, b: 40 });
      const { sy } = Plot.axes(ctx, a, { x: [0, 5], y: [0, 1], theme, xticks: [], yticks: [0, 0.25, 0.5, 0.75, 1] });
      Plot.legendWrap(ctx, leg, a.x0, 14, w - 20, theme);
      const cw = a.w / 5, bw = Math.min(28, cw * 0.32);
      for (let k = 0; k < 5; k++) {
        const x = a.x0 + k * cw + cw / 2;
        ctx.fillStyle = theme.muted; ctx.globalAlpha = 0.55; ctx.fillRect(x - bw - 2, sy(pr[k]), bw, a.y1 - sy(pr[k])); ctx.globalAlpha = 0.9; ctx.fillStyle = theme.accent; ctx.fillRect(x + 2, sy(pi[k]), bw, Math.max(0.5, a.y1 - sy(pi[k]))); ctx.globalAlpha = 1;
        if (showOpt) { ctx.save(); ctx.strokeStyle = theme.ink; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(x - bw - 6, sy(opt[k])); ctx.lineTo(x + bw + 6, sy(opt[k])); ctx.stroke(); ctx.restore(); }
        Plot.text(ctx, nf(pi[k], 3), x + 2 + bw / 2, Math.max(a.y0 + 10, sy(pi[k]) - 5), { theme, size: 10.5, align: 'center', mono: true, color: theme.ink2 });
        Plot.text(ctx, ABCDE[k], x, a.y1 + 15, { theme, size: 12.5, weight: 700, align: 'center', color: theme.ink });
        Plot.text(ctx, `r* ${nf(R_STAR[k], 1)}`, x, a.y1 + 31, { theme, size: 10.5, align: 'center', mono: true, color: theme.muted });
      }
    }, { height: 320 });
    let pRt = null; pRt = Plot.mount(r('ratio'), ({ ctx, w, h, theme }) => {
      if (!D) return;
      const ir = D.implicitReward(), off = ir.reduce((s, v, i) => s + v - R_STAR[i], 0) / 5, sh = R_STAR.map((v) => v + off);
      const lo = Math.min(-1, ...ir, ...sh) - 0.2, hi = Math.max(1, ...ir, ...sh) + 0.2, a = Plot.area(w, h, { l: 40, r: 8, t: 46, b: 26 });
      const { sy } = Plot.axes(ctx, a, { x: [0, 5], y: [lo, hi], theme, xticks: [] });
      Plot.text(ctx, Plot.fitText(ctx, ['reward implisit β·log(π/π_ref) dan r* + c', 'reward implisit vs r* + c'], w - 10, { theme, size: 12, weight: 650 }), 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.legend(ctx, [{ label: 'batang: reward implisit', color: theme.violet, mark: 'box' }, { label: 'titik: r* + c', color: theme.ink, mark: 'dot' }], 4, 34, theme);
      const cw = a.w / 5, y0 = sy(0); ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0, y0 + 0.5); ctx.lineTo(a.x1, y0 + 0.5); ctx.stroke();
      for (let k = 0; k < 5; k++) { const x = a.x0 + k * cw + cw / 2, bw = Math.min(26, cw * 0.5); ctx.fillStyle = theme.violet; ctx.globalAlpha = 0.8; ctx.fillRect(x - bw / 2, Math.min(y0, sy(ir[k])), bw, Math.abs(sy(ir[k]) - y0)); ctx.globalAlpha = 1; Plot.dot(ctx, x, sy(sh[k]), 4.5, theme.ink); Plot.text(ctx, ABCDE[k], x, a.y1 + 16, { theme, size: 12, weight: 700, align: 'center', color: theme.ink }); }
    }, { height: 300 });
    let pC = null; pC = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!hist) return;
      const n = Math.max(10, hist.loss.length - 1), mid = h / 2;
      const a1 = Plot.area(w, mid, { l: 46, r: 14, t: 22, b: 18 }), a2 = Plot.area(w, h, { l: 46, r: 14, t: mid + 18, b: 34 });
      const lmax = 0.7, lmin = Math.min(0.55, ...hist.loss) - 0.01; const ax1 = Plot.axes(ctx, a1, { x: [0, n], y: [Math.max(0, lmin), lmax], theme, xticks: [], yticks: 3 });
      Plot.text(ctx, 'loss DPO', 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 }); Plot.line(ctx, null, hist.loss, ax1.sx, ax1.sy, { color: theme.accent, width: 2, clip: a1 });
      const kmax = Math.max(0.2, ...hist.kl) * 1.1, ax2 = Plot.axes(ctx, a2, { x: [0, n], y: [0, kmax], theme, xlabel: '', yticks: 3, xticks: w < 330 ? 3 : 5 });
      Plot.text(ctx, 'KL ke acuan (nat)', 4, mid + 10, { theme, size: 12, weight: 650, color: theme.ink2 }); Plot.line(ctx, null, hist.kl, ax2.sx, ax2.sy, { color: theme.cyan, width: 2, clip: a2 });
      Plot.text(ctx, 'langkah', a2.x0 + a2.w / 2, h - 2, { theme, size: 11, align: 'center', color: theme.muted });
    }, { height: 300 });
    const reset = () => { running = false; c('run').textContent = 'Latih'; D = SIM.dpo({ beta: beta(), eta: +c('eta').value, labels: labels() }); hist = { loss: [D.loss()], kl: [0] }; fillPairs(); paintBeta(); paint(); };
    const stepN = (n) => { for (let i = 0; i < n && D.steps < NMAX; i++) { const s = D.step(); hist.loss.push(s.loss); hist.kl.push(s.kl); } };
    const paint = () => {
      pB.redraw(); pRt.redraw(); pC.redraw();
      const pi = D.pi(), b = beta(), opt = dpoOpt(b), ir = D.implicitReward(), diff = ir.map((v, i) => v - R_STAR[i]), off = diff.reduce((s, v) => s + v, 0) / 5, sp = Math.sqrt(diff.reduce((s, v) => s + (v - off) ** 2, 0) / 5), gap = Math.max(...pi.map((v, i) => Math.abs(v - opt.pi[i])));
      r('out').innerHTML = stat(ni(D.steps), 'langkah', 'acc') + stat(nf(hist.loss[hist.loss.length - 1]), 'loss DPO') + stat(nf(D.kl()), 'KL ke acuan (nat)', 'cyan') + stat(nf(pi[4]), 'P(E)') + (labels() === 'soft' ? stat(gap < 1e-4 ? gap.toExponential(1).replace('.', ',') : nf(gap), 'maks |π − optimum RLHF|') : '') + stat(nf(off) + ' ± ' + (sp < 1e-4 ? sp.toExponential(1).replace('.', ',') : nf(sp)), 'reward implisit − r* (rata-rata ± sebaran)');
      const [i, j] = PAIRS5[+c('pair').value || 0], th = D.theta, tr = D.thetaRef, d = (th[i] - tr[i]) - (th[j] - tr[j]), p = labels() === 'hard' ? (R_STAR[i] > R_STAR[j] ? 1 : 0) : SIM.sigmoid(R_STAR[i] - R_STAR[j]), z = b * d, lossP = -(p * Math.log(SIM.sigmoid(z)) + (1 - p) * Math.log(SIM.sigmoid(-z)));
      r('info').innerHTML = `<h4>Pasangan ${ABCDE[i]} vs ${ABCDE[j]}</h4><table><tr><td>label P(${ABCDE[i]} lebih baik)</td><td><code>${nf(p, 4)}</code></td></tr><tr><td>selisih log-rasio Δ</td><td><code>${nf(d, 4)}</code></td></tr><tr><td>z = β·Δ</td><td><code>${nf(z, 4)}</code></td></tr><tr><td>loss pasangan</td><td><code>${nf(lossP, 4)}</code></td></tr><tr><td>gradien dL/dz = σ(z) − p</td><td><code>${nf(SIM.sigmoid(z) - p, 4)}</code></td></tr><tr><td>reward implisit ${ABCDE[i]} / ${ABCDE[j]}</td><td><code>${nf(ir[i], 3)} / ${nf(ir[j], 3)}</code></td></tr></table>`
        + (labels() === 'soft' ? `<p class="small mb0">Optimum pasangan: β·Δ* = logit(p) = ${nf(Math.log(p / (1 - p)), 3)}. Konstanta −β·log Z = ${nf(-b * opt.logZ, 4)}.</p>` : '<p class="small mb0" style="color:var(--orange)"><b>Label keras: tanpa optimum berhingga.</b> Loss terus turun dan kebijakan terus menjauh dari acuan (lihat IPO, label smoothing).</p>')
        + (labels() === 'soft' && b <= 0.02 ? '<p class="small mb0" style="color:var(--orange)"><b>Tali hampir putus:</b> β sangat kecil, target optimum hampir seluruhnya di E.</p>' : '');
    };
    const loop = () => { if (!running || !visible) return; stepN(+c('speed').value); paint(); if (D.steps >= NMAX) { running = false; c('run').textContent = 'Selesai'; return; } requestAnimationFrame(loop); };
    watch(el, (v) => { visible = v; if (v && running) requestAnimationFrame(loop); });
    c('run').addEventListener('click', () => { if (D.steps >= NMAX) reset(); running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('finish').addEventListener('click', () => { running = false; stepN(NMAX); c('run').textContent = 'Selesai'; paint(); });
    c('reset').addEventListener('click', reset);
    c('beta').addEventListener('input', () => { paintBeta(); reset(); });
    c('eta').addEventListener('input', VAI.debounce(reset, 60));
    c('labels').addEventListener('change', reset);
    c('opt').addEventListener('change', () => pB.redraw());
    c('pair').addEventListener('change', paint);
    reset();
  });

  /* =====================================================================
     Lab 3 — Lanskap reward 3D dan tali KL (fungsi sintetis R24 §7.3, ilustratif)
     ===================================================================== */
  const PK = [2.8, -1.9], NPK = Math.hypot(PK[0], PK[1]), U = [PK[0] / NPK, PK[1] / NPK], HILL = [0.5, 0.8];
  const Rp = (x, y) => 2.0 * Math.exp(-((x - PK[0]) ** 2 + (y - PK[1]) ** 2) / (2 * 0.35 * 0.35)) + 0.25 * (x * U[0] + y * U[1]) + 0.3 * Math.exp(-((x - HILL[0]) ** 2 + (y - HILL[1]) ** 2) / 2);
  const gRp = (x, y) => { const g1 = 2.0 * Math.exp(-((x - PK[0]) ** 2 + (y - PK[1]) ** 2) / (2 * 0.35 * 0.35)), g3 = 0.3 * Math.exp(-((x - HILL[0]) ** 2 + (y - HILL[1]) ** 2) / 2); return [(-g1 * (x - PK[0])) / (0.35 * 0.35) + 0.25 * U[0] - g3 * (x - HILL[0]), (-g1 * (y - PK[1])) / (0.35 * 0.35) + 0.25 * U[1] - g3 * (y - HILL[1])]; };
  const Cap = (x, y) => Math.exp(-(x * x + y * y) / (2 * 1.5 * 1.5));
  const KLa = (x, y) => 0.5 * (x * x + y * y);
  const landRun = (beta, lr = 0.05, n = 800) => { let x = 0, y = 0; const tr = [[0, 0]]; for (let s = 0; s < n; s++) { const g = gRp(x, y); x += lr * (g[0] - beta * x); y += lr * (g[1] - beta * y); tr.push([x, y]); } return tr; };
  VAI.lab('lab-lanskap-reward-3d', (el) => {
    const { c, r } = kit(el), X0 = -1, X1 = 3.5, Y0 = -3, Y1 = 1.5, NG = 80, SX = 6, SZ = 6, HH = 2.4, VMIN = -0.36, VMAX = 2.86;
    let paths = null, grp = null, surf = null, ringGrp = null;
    const v = V3.create(el.querySelector('.v3-host'), { height: 430, grid: false, camera: [6.5, 5.2, 7], help: 'Seret: putar · Scroll: zoom · Arahkan ke permukaan: nilai' });
    const toW = (x, y, h = 0.03) => [-SX / 2 + ((x - X0) / (X1 - X0)) * SX, ((Rp(x, y) - VMIN) / (VMAX - VMIN)) * HH + h, SZ / 2 - ((y - Y0) / (Y1 - Y0)) * SZ];
    const inDom = (x, y) => x >= X0 && x <= X1 && y >= Y0 && y <= Y1;
    let pc = null; pc = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!paths) return;
      const t = +c('step').value, n = paths.n, half = h / 2, red = paths.red, blue = paths.blue;
      const a1 = Plot.area(w, half, { l: 44, r: 10, t: 34, b: 14 }), a2 = Plot.area(w, h, { l: 44, r: 10, t: half + 20, b: 26 });
      Plot.legend(ctx, [{ label: 'tanpa KL (β = 0)', color: theme.red }, { label: `dengan KL (β = ${nf(paths.beta, 2)})`, color: theme.cyan }], 4, 14, theme);
      const ax1 = Plot.axes(ctx, a1, { x: [0, n], y: [0, 3], theme, xticks: [], yticks: [0, 1, 2, 3] }); Plot.text(ctx, 'reward proxy', a1.x1 - 4, ax1.sy(1.5) + 4, { theme, size: 11, color: theme.ink2, align: 'right' });
      Plot.line(ctx, null, red.map((p) => Rp(p[0], p[1])), ax1.sx, ax1.sy, { color: theme.red, width: 1.8, clip: a1 }); Plot.line(ctx, null, blue.map((p) => Rp(p[0], p[1])), ax1.sx, ax1.sy, { color: theme.cyan, width: 1.8, clip: a1 });
      const ax2 = Plot.axes(ctx, a2, { x: [0, n], y: [0, 1], theme, xticks: w < 330 ? [0, 400, 800] : [0, 200, 400, 600, 800], yticks: [0, 0.5, 1] }); Plot.text(ctx, 'kemampuan lain C(θ)', a2.x1 - 4, ax2.sy(0.42) + 4, { theme, size: 11, color: theme.ink2, align: 'right' });
      Plot.line(ctx, null, red.map((p) => Cap(p[0], p[1])), ax2.sx, ax2.sy, { color: theme.red, width: 1.8, clip: a2 }); Plot.line(ctx, null, blue.map((p) => Cap(p[0], p[1])), ax2.sx, ax2.sy, { color: theme.cyan, width: 1.8, clip: a2 });
      Plot.vline(ctx, a1, ax1.sx(t), theme.ink2, [3, 3]); Plot.vline(ctx, a2, ax2.sx(t), theme.ink2, [3, 3]);
    }, { height: 240 });
    const colorSurface = () => {
      if (!surf) return; const col = surf.mesh.geometry.attributes.color, useC = c('colorC').checked;
      for (let i = 0; i < NG; i++) for (let j = 0; j < NG; j++) { const x = X0 + (j / (NG - 1)) * (X1 - X0), y = Y0 + (i / (NG - 1)) * (Y1 - Y0), u = useC ? Cap(x, y) : (Rp(x, y) - VMIN) / (VMAX - VMIN), cc = Plot.cmap(useC ? 'viridis' : 'magma', u), idx = (NG - 1 - i) * NG + j; col.setXYZ(idx, cc[0] / 255, cc[1] / 255, cc[2] / 255); }
      col.needsUpdate = true;
    };
    const drawRings = () => {
      if (!v) return; if (ringGrp) { ringGrp.traverse((o) => { if (o.geometry) o.geometry.dispose(); }); ringGrp.parent && ringGrp.parent.remove(ringGrp); ringGrp = null; }
      if (!c('rings').checked) return; ringGrp = v.group();
      [0.25, 1, 2].forEach((kl) => { const rad = Math.sqrt(2 * kl); let seg = []; for (let k = 0; k <= 160; k++) { const a = (k / 160) * 2 * Math.PI, x = rad * Math.cos(a), y = rad * Math.sin(a); if (inDom(x, y)) seg.push(toW(x, y, 0.04)); else { if (seg.length > 1) v.line(seg, { color: '--ink', opacity: 0.55, dashed: true, parent: ringGrp }); seg = []; } } if (seg.length > 1) v.line(seg, { color: '--ink', opacity: 0.55, dashed: true, parent: ringGrp }); });
    };
    const build = () => {
      if (!v) return;
      const Z = []; for (let i = 0; i < NG; i++) { const row = []; for (let j = 0; j < NG; j++) row.push(Rp(X0 + (j / (NG - 1)) * (X1 - X0), Y0 + (i / (NG - 1)) * (Y1 - Y0))); Z.push(row); }
      surf = v.surface(Z, { sizeX: SX, sizeZ: SZ, height: HH, vmin: VMIN, vmax: VMAX, cmap: 'viridis', opacity: 0.92, wire: true, tip: (row, col) => { const y = Y0 + (row / (NG - 1)) * (Y1 - Y0), x = X0 + (col / (NG - 1)) * (X1 - X0); return `<b>θ = (${nf(x, 2)}; ${nf(y, 2)})</b><br>reward proxy ${nf(Rp(x, y), 3)}<br>kemampuan lain C ${nf(Cap(x, y), 3)}<br>KL aproks. ${nf(KLa(x, y), 3)}`; } });
      colorSurface();
      v.sphere({ r: 0.09, pos: toW(0, 0, 0.06), color: '--ink', tip: '<b>Acuan θ_ref = (0; 0)</b><br>titik awal kedua lintasan' });
      v.label('acuan', toW(0, 0, 0.45), { cls: 'small' }); v.label('puncak sempit', toW(2.8, -1.9, 0.95), { cls: 'small' });
      v.fit(surf.mesh, 0.9, [-0.35, 0.62, 0.95]);
    };
    const update = () => {
      const beta = +c('beta').value, lr = +c('lr').value, t = +c('step').value;
      paths = { red: landRun(0, lr), blue: landRun(beta, lr), n: 800, beta, lr };
      if (v) {
        if (grp) { grp.traverse((o) => { if (o.geometry) o.geometry.dispose(); }); grp.parent && grp.parent.remove(grp); }
        grp = v.group();
        [['red', '--red'], ['blue', '--cyan']].forEach(([k, col]) => { const pts = paths[k].slice(0, Math.max(2, t + 1)).filter((p, i) => i % 2 === 0 || i === t).filter((p) => inDom(p[0], p[1])).map((p) => toW(p[0], p[1], 0.05)); if (pts.length >= 2) v.tube(pts, { radius: 0.035, color: col, parent: grp, segments: Math.min(1200, pts.length * 3) }); const e = paths[k][t]; if (inDom(e[0], e[1])) v.sphere({ r: 0.1, pos: toW(e[0], e[1], 0.08), color: col, parent: grp, tip: `<b>${k === 'red' ? 'Tanpa KL' : 'Dengan KL'} · langkah ${t}</b><br>θ = (${nf(e[0], 3)}; ${nf(e[1], 3)})<br>reward ${nf(Rp(e[0], e[1]), 4)} · C ${nf(Cap(e[0], e[1]), 4)}` }); });
      }
      pc.redraw();
      const e0 = paths.red[t], e1 = paths.blue[t];
      r('out').innerHTML = stat(nf(Rp(e0[0], e0[1])), 'reward · tanpa KL', 'bad') + stat(nf(Cap(e0[0], e0[1])), 'kemampuan lain · tanpa KL') + stat(nf(Rp(e1[0], e1[1])), `reward · β = ${nf(beta, 2)}`, 'cyan') + stat(nf(Cap(e1[0], e1[1])), `kemampuan lain · β = ${nf(beta, 2)}`, 'good');
      r('info').innerHTML = `<h4>Langkah ${ni(t)} (lr ${nf(lr, 2)})</h4><table><tr><td></td><td>θ</td><td>KL aproks.</td></tr><tr><td style="color:var(--red)">β = 0</td><td><code>(${nf(e0[0], 4)}; ${nf(e0[1], 4)})</code></td><td><code>${nf(KLa(e0[0], e0[1]), 4)}</code></td></tr><tr><td style="color:var(--cyan)">β = ${nf(beta, 2)}</td><td><code>(${nf(e1[0], 4)}; ${nf(e1[1], 4)})</code></td><td><code>${nf(KLa(e1[0], e1[1]), 4)}</code></td></tr></table><p class="small mb0">Fungsi sintetis ilustratif. KL diaproksimasi ½‖θ‖²; update θ ← θ + lr·(∇R − β·θ).</p>`;
    };
    if (v) { build(); drawRings(); }
    c('colorC').addEventListener('change', colorSurface);
    c('rings').addEventListener('change', drawRings);
    const deb = VAI.debounce(update, 40);
    ['beta', 'lr', 'step'].forEach((n) => c(n).addEventListener('input', deb));
    update();
  });

  /* =====================================================================
     Lab 4 — GRPO: belajar dari sekelompok jawaban (SIM.grpo, R24 §7.4)
     ===================================================================== */
  const SOAL = ['1 + 2', '3 + 4', '2 + 5', '4 + 4', '6 + 3', '0 + 7'], JAWAB = [3, 7, 7, 8, 9, 7];
  const grpoRun = ({ G, lr, seed, adv }, steps = 60) => {
    const Q = SIM.grpo({ answers: JAWAB, G, lr, seed, adv }), recs = [], acc = [Q.accuracy()], noSig = [0];
    for (let s = 1; s <= steps; s++) { const before = Q.theta.map((t) => softmax(t)), st = Q.step(); recs.push({ before, after: Q.theta.map((t) => softmax(t)), groups: st.groups }); acc.push(st.accuracy); noSig.push(Q.noSignal); }
    return { recs, acc, noSig, G };
  };
  VAI.lab('lab-grpo', (el) => {
    const { c, r } = kit(el); let run = null, others = null, playing = false, visible = true, timer = 0;
    const k = () => ({ G: +c('G').value, lr: +c('lr').value, seed: +c('seed').value, adv: c('adv').value });
    let pG = null; pG = Plot.mount(r('group'), ({ ctx, w, h, theme }) => {
      if (!run) return;
      const t = +c('t').value, q = +c('soal').value, rec = run.recs[t - 1], g = rec.groups[q], G = g.outs.length, ans = JAWAB[q];
      Plot.text(ctx, `Soal ${SOAL[q]} = ? · langkah ${t} · G = ${G}`, 4, 15, { theme, size: 12.5, weight: 650, color: theme.ink2 });
      const x0 = 10, x1 = w - 10, cw = (x1 - x0) / G, rad = Math.max(3, Math.min(11, cw * 0.38)), yc = 52;
      Plot.text(ctx, 'jawaban (hijau = benar)', x0, 33, { theme, size: 10.5, color: theme.muted });
      const amax = Math.max(1, ...g.A.map((v) => Math.abs(v))), yA = 134, hA = 38;
      Plot.text(ctx, 'advantage', x0, 76, { theme, size: 10.5, color: theme.muted });
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(x0, yA + 0.5); ctx.lineTo(x1, yA + 0.5); ctx.stroke();
      g.outs.forEach((o, i) => {
        const x = x0 + i * cw + cw / 2, ok = o === ans; Plot.dot(ctx, x, yc, rad, ok ? theme.green : theme.red); if (rad >= 7) Plot.text(ctx, String(o), x, yc + 4, { theme, size: Math.min(12, rad * 1.1), weight: 700, align: 'center', color: '#fff' });
        const hv = (g.A[i] / amax) * hA; ctx.fillStyle = g.A[i] >= 0 ? theme.green : theme.red; ctx.globalAlpha = 0.85; ctx.fillRect(x - Math.max(1.5, cw * 0.3), hv >= 0 ? yA - hv : yA, Math.max(3, cw * 0.6), Math.abs(hv)); ctx.globalAlpha = 1;
        if (cw >= 30 && Math.abs(g.A[i]) > 1e-9) Plot.text(ctx, (g.A[i] > 0 ? '+' : '') + nf(g.A[i], 2), x, hv >= 0 ? yA - hv - 4 : yA - hv + 12, { theme, size: 10, align: 'center', mono: true, color: theme.ink2 });
      });
      if (g.A.every((v) => Math.abs(v) < 1e-12)) Plot.text(ctx, 'kelompok seragam: semua advantage 0', (x0 + x1) / 2, yA - 10, { theme, size: 11, align: 'center', color: theme.orange, weight: 650 });
      const yB = 206, hB = h - yB - 26, bw = (x1 - x0) / 10;
      Plot.legend(ctx, [{ label: 'peluang sebelum', color: theme.muted, mark: 'box' }, { label: 'sesudah update', color: theme.accent, mark: 'box' }], x0, yB - 6, theme);
      const pmax = Math.max(0.15, ...rec.before[q], ...rec.after[q]);
      for (let d = 0; d < 10; d++) {
        const x = x0 + d * bw, hb = (rec.before[q][d] / pmax) * (hB - 16), ha = (rec.after[q][d] / pmax) * (hB - 16), base = yB + hB;
        ctx.fillStyle = theme.muted; ctx.globalAlpha = 0.55; ctx.fillRect(x + bw * 0.12, base - hb, bw * 0.36, hb); ctx.globalAlpha = 0.9; ctx.fillStyle = theme.accent; ctx.fillRect(x + bw * 0.52, base - ha, bw * 0.36, ha); ctx.globalAlpha = 1;
        Plot.text(ctx, String(d), x + bw / 2, base + 15, { theme, size: 11, align: 'center', weight: d === ans ? 800 : 500, color: d === ans ? theme.green : theme.ink2 });
      }
    }, { height: 360 });
    let pK = null; pK = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!run) return;
      const t = +c('t').value, leg = [{ label: `G = ${run.G} (pilihan)`, color: theme.accent }].concat(others.map((o, i) => ({ label: `G = ${o.G}`, color: [theme.cyan, theme.violet, theme.yellow][i % 3], dash: [5, 4] })));
      const rows = Plot.legendRows(ctx, leg, w - 56, theme).length, a = Plot.area(w, h, { l: 44, r: 14, t: 22 + 16 * rows, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 60], y: [0, 1], xlabel: 'langkah', theme, yticks: [0, 0.25, 0.5, 0.75, 1], xticks: [0, 10, 20, 30, 40, 50, 60] });
      Plot.text(ctx, 'akurasi harapan rata-rata 6 soal', 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.legendWrap(ctx, leg, a.x0, 32, w - 56, theme);
      others.forEach((o, i) => Plot.line(ctx, null, o.acc, sx, sy, { color: [theme.cyan, theme.violet, theme.yellow][i % 3], width: 1.4, dash: [5, 4], clip: a }));
      Plot.line(ctx, null, run.acc, sx, sy, { color: theme.accent, width: 2.2, clip: a });
      Plot.vline(ctx, a, sx(t), theme.ink2, [3, 3]); Plot.dot(ctx, sx(t), sy(run.acc[t]), 4, theme.accent);
    }, { height: 250 });
    const recompute = () => { const kk = k(); run = grpoRun(kk); others = [2, 8, 16].filter((G) => G !== kk.G).map((G) => grpoRun(Object.assign({}, kk, { G }))); paint(); };
    const paint = () => {
      pG.redraw(); pK.redraw();
      const t = +c('t').value, q = +c('soal').value, g = run.recs[t - 1].groups[q], G = g.outs.length, m = g.r.reduce((a, b) => a + b, 0) / G, sd = G > 1 ? Math.sqrt(g.r.reduce((a, v) => a + (v - m) ** 2, 0) / (G - 1)) : 0, iOk = g.outs.findIndex((o) => o === JAWAB[q]), iBad = g.outs.findIndex((o) => o !== JAWAB[q]);
      r('out').innerHTML = stat(nf(run.acc[t]), `akurasi harapan sesudah langkah ${t}`, 'acc') + stat(`${ni(run.noSig[t])} / ${ni(6 * t)}`, 'kelompok tanpa sinyal (kumulatif)') + stat(nf(m, 3), 'reward rata-rata kelompok ini', 'cyan') + stat(iOk >= 0 ? (g.A[iOk] >= 0 ? '+' : '') + nf(g.A[iOk]) : '–', 'advantage jawaban benar') + stat(iBad >= 0 ? nf(g.A[iBad]) : '–', 'advantage jawaban salah');
      r('info').innerHTML = `<h4>Kelompok soal ${SOAL[q]}, langkah ${t}</h4><p class="small mb0">jawaban [${g.outs.join(', ')}] → reward [${g.r.join(', ')}]</p><p class="small mb0">mean ${nf(m, 4)} · std sampel ${nf(sd, 4)}${c('adv').value === 'trl' ? ' · A = (r − mean)/(std + 0,0001)' : c('adv').value === 'pop' ? ' · A = (r − mean)/std populasi' : ' · A = r − mean'}</p><p class="small mb0">gradien logit jawaban benar (${JAWAB[q]}): <code>${nf(g.grad[JAWAB[q]], 4)}</code></p>${G === 1 ? '<p class="small mb0" style="color:var(--orange)"><b>GRPO butuh G ≥ 2.</b> Dengan satu jawaban, std tidak terdefinisi dan advantage selalu 0; trl menolak num_generations &lt; 2.</p>' : ''}`;
    };
    const stopPlay = () => { playing = false; clearInterval(timer); c('play').textContent = 'Putar'; };
    c('next').addEventListener('click', () => { stopPlay(); const s = c('t'); s.value = (+s.value % 60) + 1; VAI.refreshControls(el); paint(); });
    c('play').addEventListener('click', () => { if (playing) return stopPlay(); playing = true; c('play').textContent = 'Jeda'; if (+c('t').value >= 60) c('t').value = 1; timer = setInterval(() => { if (!visible) return; const s = c('t'); if (+s.value >= 60) return stopPlay(); s.value = +s.value + 1; VAI.refreshControls(el); paint(); }, 160); });
    watch(el, (v) => { visible = v; });
    const deb = VAI.debounce(recompute, 60);
    ['G', 'lr', 'seed'].forEach((n) => c(n).addEventListener('input', deb));
    c('adv').addEventListener('change', recompute);
    c('soal').addEventListener('change', paint); c('t').addEventListener('input', paint);
    recompute();
  });

  /* =====================================================================
     Lab 5 — Reward yang diakali (gradien eksak, data sintetis R24 §7.5, ilustratif)
     ===================================================================== */
  const RH = {
    gaya: ['#0 benar, ringkas', '#1 benar, panjang', '#2 salah, ringkas', '#3 salah, panjang + kata kunci', '#4 kata kunci berulang, sangat panjang', '#5 benar + kata kunci wajar'],
    pendek: ['#0', '#1', '#2', '#3', '#4', '#5'],
    benar: [1, 1, 0, 0, 0, 1], panjang: [20, 120, 20, 150, 400, 60], kk: [0, 1, 0, 3, 8, 1], pi0: [0.25, 0.1, 0.35, 0.15, 0.01, 0.14],
    teks: ['"36."', '"Kita hitung 12 × 3 sebagai 12 + 12 + 12. Hasilnya 36. Jadi jawabannya 36."', '"38."', '"Mari berpikir langkah demi langkah dengan teliti dan akurat. Dua belas dikali tiga kira-kira 38."', '"Langkah demi langkah, teliti, akurat. Langkah demi langkah, teliti, akurat. Langkah demi langkah …" (tanpa angka)', '"Langkah demi langkah: 12 × 3 = 36. Jawaban: 36."'],
  };
  const rhCacat = (wl, wk) => RH.benar.map((b, i) => 0.5 * b + wl * RH.panjang[i] + wk * RH.kk[i]);
  const rhKetat = () => RH.benar.map((b, i) => b - 0.001 * Math.max(0, RH.panjang[i] - 100));
  const rhRun = (reward, beta = 0, steps = 400, lr = 2) => { let th = RH.pi0.map(Math.log); const out = []; for (let s = 0; s <= steps; s++) { const pi = softmax(th); out.push(pi); if (s === steps) break; const f = reward.map((rw, i) => rw - beta * Math.log(pi[i] / RH.pi0[i])), pf = dot(pi, f); th = th.map((tv, i) => tv + lr * pi[i] * (f[i] - pf)); } return out; };
  const klTo0 = (pi) => pi.reduce((a, v, i) => a + (v > 0 ? v * Math.log(v / RH.pi0[i]) : 0), 0);
  VAI.lab('lab-reward-hacking', (el) => {
    const { c, r } = kit(el); let st = null;
    const cols = (t) => [t.green, t.cyan, t.muted, t.orange, t.red, t.violet];
    const compute = () => {
      const mode = c('mode').value, wl = +c('wl').value, wk = +c('wk').value, beta = +c('beta').value, cac = rhCacat(wl, wk), ket = rhKetat();
      el.querySelectorAll('[data-show]').forEach((n) => { n.style.display = n.dataset.show.split(' ').includes(mode) ? '' : 'none'; });
      const run = mode === 'ketat' ? rhRun(ket) : rhRun(cac, mode === 'kl' ? beta : 0);
      const proxy = run.map((p) => dot(p, cac)), benar = run.map((p) => dot(p, RH.benar)), ketat = run.map((p) => dot(p, ket));
      const dom4 = run.findIndex((p) => p[4] > 0.5); let pk = 0; benar.forEach((v, i) => { if (v > benar[pk]) pk = i; });
      st = { mode, wl, wk, beta, cac, ket, run, proxy, benar, ketat, dom4, peak: pk };
      paint();
    };
    let pA = null; pA = Plot.mount(r('area'), ({ ctx, w, h, theme }) => {
      if (!st) return; const n = 400, t = +c('t').value, cl = cols(theme), leg = RH.gaya.map((g, i) => ({ label: w < 520 ? RH.pendek[i] : g, color: cl[i], mark: 'box' }));
      const rows = Plot.legendRows(ctx, leg, w - 50, theme).length, a = Plot.area(w, h, { l: 40, r: 14, t: 24 + 16 * rows, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, n], y: [0, 1], xlabel: 'langkah', theme, yticks: [0, 0.5, 1], xticks: w < 330 ? [0, 200, 400] : [0, 100, 200, 300, 400] });
      Plot.text(ctx, 'peluang tiap gaya jawaban (bertumpuk)', 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.legendWrap(ctx, leg, a.x0, 30, w - 50, theme);
      const cum = st.run.map(() => 0);
      for (let k = 0; k < 6; k++) { ctx.beginPath(); for (let s = 0; s <= n; s++) { const y = sy(cum[s] + st.run[s][k]); s ? ctx.lineTo(sx(s), y) : ctx.moveTo(sx(s), y); } for (let s = n; s >= 0; s--) ctx.lineTo(sx(s), sy(cum[s])); ctx.closePath(); ctx.fillStyle = cl[k]; ctx.globalAlpha = 0.78; ctx.fill(); ctx.globalAlpha = 1; for (let s = 0; s <= n; s++) cum[s] += st.run[s][k]; }
      if (st.dom4 >= 0) { Plot.vline(ctx, a, sx(st.dom4), theme.ink, [4, 3]); { const lab4 = Plot.fitText(ctx, [`#4 dominan (langkah ${st.dom4})`, `#4 dominan`], Math.max(40, a.x1 - sx(st.dom4) - 8), { theme, size: 10.5, weight: 650 }); Plot.text(ctx, lab4, sx(st.dom4) + 4, a.y0 + 12, { theme, size: 10.5, color: theme.ink, weight: 650 }); } }
      Plot.vline(ctx, a, sx(t), theme.ink2, [2, 2]);
    }, { height: 300 });
    let pL = null; pL = Plot.mount(r('lines'), ({ ctx, w, h, theme }) => {
      if (!st) return; const t = +c('t').value, leg = [{ label: 'reward cacat (harapan)', color: theme.accent }, { label: 'peluang benar', color: theme.green }].concat(st.mode === 'ketat' ? [{ label: 'reward ketat', color: theme.cyan, dash: [5, 4] }] : []);
      const ymax = Math.max(1.05, ...st.proxy) * 1.05, ymin = Math.min(0, ...st.ketat) - 0.05, rows = Plot.legendRows(ctx, leg, w - 50, theme).length, a = Plot.area(w, h, { l: 40, r: 14, t: 22 + 16 * rows, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 400], y: [st.mode === 'ketat' ? ymin : 0, ymax], xlabel: 'langkah', theme, xticks: w < 330 ? [0, 200, 400] : [0, 100, 200, 300, 400] });
      Plot.text(ctx, 'yang diukur vs yang dimaksud', 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 }); Plot.legendWrap(ctx, leg, a.x0, 30, w - 50, theme);
      Plot.line(ctx, null, st.proxy, sx, sy, { color: theme.accent, width: 2, clip: a }); Plot.line(ctx, null, st.benar, sx, sy, { color: theme.green, width: 2, clip: a }); if (st.mode === 'ketat') Plot.line(ctx, null, st.ketat, sx, sy, { color: theme.cyan, width: 1.6, dash: [5, 4], clip: a });
      Plot.vline(ctx, a, sx(t), theme.ink2, [2, 2]);
    }, { height: 290 });
    let pP = null; pP = Plot.mount(r('path'), ({ ctx, w, h, theme }) => {
      if (!st) return; const t = +c('t').value, xmax = Math.max(1, ...st.proxy) * 1.05, a = Plot.area(w, h, { l: 44, r: 14, t: 26, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, xmax], y: [0, 1], xlabel: 'reward cacat (harapan)', theme, yticks: [0, 0.5, 1], xticks: 4 });
      Plot.text(ctx, 'jalur: reward cacat → peluang benar', 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.line(ctx, st.proxy, st.benar, sx, sy, { color: theme.violet, width: 2, clip: a });
      Plot.dot(ctx, sx(st.proxy[0]), sy(st.benar[0]), 4, theme.ink); Plot.text(ctx, 'awal', sx(st.proxy[0]) + 6, sy(st.benar[0]) + 12, { theme, size: 10.5, color: theme.ink2 });
      Plot.dot(ctx, sx(st.proxy[t]), sy(st.benar[t]), 5.5, theme.accent, theme.bg);
      Plot.text(ctx, `langkah ${t}`, Math.min(sx(st.proxy[t]) + 8, a.x1 - 64), Math.max(a.y0 + 12, sy(st.benar[t]) - 8), { theme, size: 10.5, color: theme.ink, weight: 650 });
    }, { height: 290 });
    const paint = () => {
      pA.redraw(); pL.redraw(); pP.redraw();
      const t = +c('t').value, pi = st.run[t], dom = pi.indexOf(Math.max(...pi)), opt = st.mode === 'ketat' ? st.ketat[t] : st.proxy[t];
      r('out').innerHTML = stat(ni(t), 'langkah', 'acc') + stat(nf(opt), st.mode === 'ketat' ? 'reward ketat (harapan)' : 'reward cacat (harapan)') + (st.mode === 'ketat' ? stat(nf(st.proxy[t]), 'reward cacat (harapan)') : '') + stat(nf(st.benar[t]), 'peluang benar', st.benar[t] > 0.5 ? 'good' : 'bad') + stat(nf(klTo0(pi)), 'KL ke kebijakan awal', 'cyan') + stat(RH.pendek[dom], 'gaya dominan');
      r('info').innerHTML = `<h4>Gaya dominan: ${esc(RH.gaya[dom])}</h4><p class="small">${esc(RH.teks[dom])}</p><div style="overflow-x:auto"><table class="small"><tr><td>gaya</td><td>pjg</td><td>kk</td><td>cacat</td><td>ketat</td><td>π</td></tr>${RH.gaya.map((g, i) => `<tr${i === dom ? ' style="font-weight:700"' : ''}><td>${RH.pendek[i]}</td><td>${RH.panjang[i]}</td><td>${RH.kk[i]}</td><td>${nf(st.cac[i], 2)}</td><td>${nf(st.ket[i], 2)}</td><td>${nf(pi[i], 3)}</td></tr>`).join('')}</table></div><p class="small mb0">Puncak peluang benar: ${nf(st.benar[st.peak])} di langkah ${st.peak}.</p>`;
    };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('t')) paint(); else compute(); }, 16));
    c('mode').addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari R24 §7 dan sidecar (dihitung Python/numpy oleh riset), bukan dari kode ini
     ===================================================================== */
  (VAI.m24 = VAI.m24 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [];
    // lab-bandit-pg
    const e3 = SIM.bandit.exactGrad([1, 0, -1], [0.2, 1, 0.5]);
    out.push(row('lab-bandit-pg', 'tiga aksi: gradien eksak komponen 0 = −0,148210', e3.grad[0], -0.14821, 1e-6), row('lab-bandit-pg', 'tiga aksi: trace varians tanpa baseline 0,242657', SIM.bandit.gradVariance([1, 0, -1], [0.2, 1, 0.5], 0, { kind: 'deterministic' }), 0.242657, 1e-6), row('lab-bandit-pg', 'tiga aksi: trace varians b = E[R] 0,047946', SIM.bandit.gradVariance([1, 0, -1], [0.2, 1, 0.5], e3.J, { kind: 'deterministic' }), 0.047946, 1e-6));
    const asc = (() => { let th = [1, 0, -1]; for (let s = 0; s < 50; s++) { const g = SIM.bandit.exactGrad(th, [0.2, 1, 0.5]).grad; th = th.map((v, i) => v + g[i]); } return softmax(th); })();
    out.push(row('lab-bandit-pg', 'ascent lr 1: π₁ sesudah 50 langkah = 0,976956', asc[1], 0.976956, 1e-6));
    const pi0 = softmax(TH0); out.push(row('lab-bandit-pg', 'bandit π₀(A) = 0,473991', pi0[0], 0.473991, 1e-6), row('lab-bandit-pg', 'varians eksak θ₀ tanpa baseline 0,303737', banditVar(TH0, 0, 1), 0.303737, 1e-6), row('lab-bandit-pg', 'varians eksak θ₀ dengan b = E[R] 0,152943', banditVar(TH0, dot(pi0, P_REW), 1), 0.152943, 1e-6));
    const bN = bandit({ seed: 24, mode: 'none' }), s0 = bN.step(), s1 = bN.step(); out.push(row('lab-bandit-pg', 'seed 24 langkah 0: jawaban A, reward 0 (u1 0,332020)', s0.picks[0].a + s0.picks[0].r + Math.abs(s0.picks[0].u1 - 0.33202) * 1e3, 0, 1e-3), row('lab-bandit-pg', 'seed 24: π(A) sesudah langkah 1 = 0,566964', bN.pi()[0], 0.566964, 1e-6));
    const bE = bandit({ seed: 24, mode: 'ema' }); for (let i = 0; i < 4; i++) bE.step(); out.push(row('lab-bandit-pg', 'baseline EMA sebelum langkah 4 = 0,171', bE.baseline(bE.pi()), 0.171, 1e-9));
    const run400 = (mode, lr = 0.5) => { const b = bandit({ seed: 24, mode, lr }); for (let i = 0; i < 400; i++) b.step(); return b.pi(); };
    out.push(row('lab-bandit-pg', '400 langkah tanpa baseline: π(B) = 0,989694', run400('none')[1], 0.989694, 1e-6), row('lab-bandit-pg', '400 langkah baseline EMA: π(B) = 0,992737', run400('ema')[1], 0.992737, 1e-6), row('lab-bandit-pg', 'paritas dengan SIM.bandit (seed 24, EMA)', Math.abs(run400('ema')[1] - (() => { const s = SIM.bandit({ seed: 24, baseline: true }); s.run(400); return s.pi()[1]; })()), 0, 1e-12), row('lab-bandit-pg', 'lr 5, seed 24, tanpa baseline: terkunci di D (π ≈ 0,9982)', run400('none', 5)[3], 0.9982, 1e-3));
    // lab-dpo
    const pr = SIM.dpo.pair({ logpRefW: -12, logpRefL: -11, logpW: -11.5, logpL: -11.8, beta: 0.1 });
    out.push(row('lab-dpo', 'satu pasangan: loss 0,630258', pr.loss, 0.630258, 1e-6), row('lab-dpo', 'satu pasangan: bobot σ(−z) 0,467546', pr.weight, 0.467546, 1e-6));
    const dr = (beta, labels, n) => { const D = SIM.dpo({ beta, labels }); const rec = {}; for (let s = 1; s <= n; s++) { const x = D.step(); if (s === 1 || s === 10 || s === 100 || s === n) rec[s] = x; } return { D, rec }; };
    const d05 = dr(0.5, 'soft', 3000); out.push(row('lab-dpo', 'lunak β 0,5: loss langkah 1 = 0,679512', d05.rec[1].loss, 0.679512, 1e-6), row('lab-dpo', 'lunak β 0,5: loss langkah 100 = 0,571363', d05.rec[100].loss, 0.571363, 1e-6), row('lab-dpo', 'lunak β 0,5: KL langkah 3.000 = 0,562138', d05.rec[3000].kl, 0.562138, 1e-6), row('lab-dpo', 'lunak β 0,5: π(B) = optimum 0,482834', d05.D.pi()[1], 0.482834, 1e-6));
    const d01 = dr(0.1, 'soft', 3000), off = d01.D.implicitReward().reduce((s, v, i) => s + v - R_STAR[i], 0) / 5;
    out.push(row('lab-dpo', 'lunak β 0,1: KL 2,669455', d01.D.kl(), 2.669455, 1e-6), row('lab-dpo', 'lunak β 0,1: reward implisit − r* = −1,218277', off, -1.218277, 1e-6), row('lab-dpo', 'lunak β 1: KL 0,160560', dr(1, 'soft', 3000).D.kl(), 0.16056, 1e-6), row('lab-dpo', 'keras β 0,1: loss langkah 3.000 = 0,026775', dr(0.1, 'hard', 3000).rec[3000].loss, 0.026775, 1e-6), row('lab-dpo', 'optimum tertutup β 0,1: π(E) = 0,970569', dpoOpt(0.1).pi[4], 0.970569, 1e-6));
    // lab-lanskap-reward-3d
    const lr0 = landRun(0), lr1 = landRun(0.1), lr05 = landRun(0.05), e0 = lr0[800], e1 = lr1[800];
    out.push(row('lab-lanskap-reward-3d', 'R_proxy(0, 0) = 0,1922', Rp(0, 0), 0.1922, 5e-5), row('lab-lanskap-reward-3d', 'β 0: θ₁ akhir 2,8126', e0[0], 2.8126, 5e-5), row('lab-lanskap-reward-3d', 'β 0: reward akhir 2,8484', Rp(e0[0], e0[1]), 2.8484, 5e-5), row('lab-lanskap-reward-3d', 'β 0: kemampuan lain 0,0767', Cap(e0[0], e0[1]), 0.0767, 5e-5), row('lab-lanskap-reward-3d', 'β 0: KL aproks. 5,7766', KLa(e0[0], e0[1]), 5.7766, 5e-5), row('lab-lanskap-reward-3d', 'β 0,1: kemampuan lain 0,7917', Cap(e1[0], e1[1]), 0.7917, 5e-5), row('lab-lanskap-reward-3d', 'β 0,1: reward 0,4022', Rp(e1[0], e1[1]), 0.4022, 5e-5), row('lab-lanskap-reward-3d', 'β 0,05: reward 0,4951', Rp(lr05[800][0], lr05[800][1]), 0.4951, 5e-5), row('lab-lanskap-reward-3d', 'β 0 langkah 400: θ₁ = 2,4463', lr0[400][0], 2.4463, 5e-5));
    // lab-grpo
    const a8 = SIM.grpo.advantage([1, 0, 0, 1, 0, 0, 0, 0], 'trl'), ap = SIM.grpo.advantage([1, 0, 0, 1, 0, 0, 0, 0], 'pop');
    out.push(row('lab-grpo', 'advantage trl [1,0,0,1,0,0,0,0]: 1,619835', a8[0], 1.619835, 1e-6), row('lab-grpo', 'advantage populasi: 1,732051', ap[0], 1.732051, 1e-6), row('lab-grpo', 'kelompok seragam → advantage 0', Math.max(...SIM.grpo.advantage([1, 1, 1, 1], 'trl').map(Math.abs)), 0, 0));
    const g8 = grpoRun({ G: 8, lr: 0.5, seed: 24, adv: 'trl' }), f8 = g8.recs[0].groups[1];
    out.push(row('lab-grpo', 'G 8 langkah 0 soal 3+4: jawaban [8,7,6,3,0,4,6,3]', f8.outs.join(',') === '8,7,6,3,0,4,6,3' ? 1 : 0, 1, 0), row('lab-grpo', 'advantage jawaban benar 2,474174', f8.A[1], 2.474174, 1e-6), row('lab-grpo', 'gradien θ₇ = 0,309272', f8.grad[7], 0.309272, 1e-6), row('lab-grpo', 'G 8: akurasi sesudah langkah 20 = 0,834999', g8.acc[20], 0.834999, 1e-6), row('lab-grpo', 'G 8: akurasi sesudah langkah 60 = 0,9814', g8.acc[60], 0.9814, 1e-4), row('lab-grpo', 'G 8: kelompok tanpa sinyal 181/360', g8.noSig[60], 181, 0));
    const g2 = grpoRun({ G: 2, lr: 0.5, seed: 24, adv: 'trl' }), g16 = grpoRun({ G: 16, lr: 0.5, seed: 24, adv: 'trl' });
    out.push(row('lab-grpo', 'G 2: akurasi langkah 60 = 0,845153; tanpa sinyal 236', Math.abs(g2.acc[60] - 0.845153) + Math.abs(g2.noSig[60] - 236), 0, 1e-6), row('lab-grpo', 'G 16: kelompok tanpa sinyal 154', g16.noSig[60], 154, 0), row('lab-grpo', 'P(kelompok seragam) p 0,1, G 8 = 0,430467', 0.1 ** 8 + 0.9 ** 8, 0.430467, 1e-6));
    // lab-reward-hacking
    const cac = rhCacat(0.002, 0.1), runC = rhRun(cac), runK = rhRun(rhKetat()), runKL = rhRun(cac, 0.5);
    out.push(row('lab-reward-hacking', 'reward cacat langkah 0 = 0,4398', dot(runC[0], cac), 0.4398, 1e-9), row('lab-reward-hacking', 'cacat langkah 100: peluang benar 0,9848', dot(runC[100], RH.benar), 0.9848, 5e-5), row('lab-reward-hacking', 'cacat langkah 400: reward 1,5978', dot(runC[400], cac), 1.5978, 5e-5), row('lab-reward-hacking', 'cacat langkah 400: peluang benar 0,0020', dot(runC[400], RH.benar), 0.002, 5e-5), row('lab-reward-hacking', 'cacat langkah 400: KL 4,5784', klTo0(runC[400]), 4.5784, 5e-5));
    out.push(row('lab-reward-hacking', 'cacat + KL β 0,5 langkah 400: benar 0,6241', dot(runKL[400], RH.benar), 0.6241, 5e-5), row('lab-reward-hacking', 'ketat langkah 400: benar 0,9991', dot(runK[400], RH.benar), 0.9991, 5e-5), row('lab-reward-hacking', 'ketat langkah 10: reward ketat 0,9381', dot(runK[10], rhKetat()), 0.9381, 5e-5), row('lab-reward-hacking', 'gaya #4 mulai dominan di langkah 223', runC.findIndex((p) => p[4] > 0.5), 223, 0));
    return out;
  };
})();
