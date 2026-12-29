/* =========================================================================
   M30 · Halusinasi, Kalibrasi & Kejujuran — lab interaktif
   hero-m30 · lab-skor-abstain · lab-kalibrasi · lab-risiko-cakupan-3d · lab-di-luar-korpus · lab-semantic-entropy · lab-angka-vendor
   Sumber angka: dihitung di browser (skema skor, ECE, temperature scaling, permukaan risiko–cakupan, 4-gram Bahasa Mini,
   semantic entropy); aset nyata assets/models/kalibrasi-data.js (logit inferensi CPU, 24 Des 2026) dan
   assets/models/halusinasi-vendor.js (dokumen resmi vendor, dibaca 24 Des 2026). Vektor uji: research/R30-halusinasi.md §7.
   ========================================================================= */
(function () {
  'use strict';
  const M30 = (VAI.m30 = VAI.m30 || {});
  const KAL = VAI.assets['kalibrasi-data'], VEN = VAI.assets['halusinasi-vendor'];
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  /** angka gaya Indonesia dengan d desimal tetap dan minus tipografis; −0 ditulis 0 */
  const nf = (v, d = 2) => { if (!isFinite(v)) return '—'; const r = Number(v).toFixed(d); const z = Number(r) === 0; return (z ? r.replace('-', '') : r).replace('-', '−').replace('.', ','); };
  const sg = (v, d = 2) => { const s = nf(v, d); return Number(v.toFixed(d)) > 0 ? '+' + s : s; };
  const nint = (v) => Number(v).toLocaleString('id-ID');
  const nt = (t) => (Number.isInteger(+t) ? String(+t) : nf(t, 1));
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  const setSeg = (seg, val) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === val; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = val; };
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* =====================================================================
     INTI 1 — skema skor benar +1, salah −t, abstain 0 (R30 §2.2, §7.1)
     ===================================================================== */
  const CONF = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]; // literal: 0.05 + 7*0.1 > 0.75
  const PRESET = {
    seimbang: [0.08, 0.08, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.12, 0.12],
    mudah: [0.02, 0.03, 0.05, 0.05, 0.05, 0.08, 0.10, 0.15, 0.20, 0.27],
    sulit: [0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.03, 0.03],
  };
  const VENDOR = [{ nama: 'gpt-5-thinking-mini', benar: 0.22, salah: 0.26, abstain: 0.52 }, { nama: 'o4-mini', benar: 0.24, salah: 0.75, abstain: 0.01 }];
  const ambang = (t) => t / (1 + t);
  /** jawab kelompok g bila lapor[g] > tau ("&gt;" ketat); tau = null → selalu menjawab */
  const kebijakan = (porsi, akurasi, lapor, t, tau) => {
    let cak = 0, ben = 0, sal = 0;
    for (let g = 0; g < porsi.length; g++) if (tau === null || lapor[g] > tau) { cak += porsi[g]; ben += porsi[g] * akurasi[g]; sal += porsi[g] * (1 - akurasi[g]); }
    return { cakupan: cak, benar: ben, salah: sal, abstain: 1 - cak, skor: ben - t * sal };
  };
  const laporOf = (mode) => (mode === 'over' ? CONF.map(Math.sqrt) : CONF);
  M30.kebijakan = kebijakan;

  /* =====================================================================
     HERO — dua model nyata OpenAI di bawah aturan skor yang berganti (t = 0, 1, 3, 9)
     ===================================================================== */
  VAI.lab('hero-m30', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: proporsi benar, salah, dan abstain dua model OpenAI di SimpleQA, dan skornya ketika hukuman jawaban salah t berganti 0, 1, 3, 9');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'SimpleQA: angka resmi OpenAI (blog Sep 2025) · skor = benar − t · salah, dihitung di browser'; el.appendChild(cap);
    const ctx = cv.getContext('2d'); let w = 400, h = 320, k = 0, visible = true;
    const TS = [0, 1, 3, 9];
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cap.textContent = w < 430 ? 'SimpleQA tanpa web: angka resmi OpenAI (Sep 2025)' : 'SimpleQA: angka resmi OpenAI (blog Sep 2025) · skor = benar − t · salah, dihitung di browser'; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const th = Plot.theme(), t = TS[k], narrow = w < 430, x0 = 16, x1 = w - 16, fs = narrow ? 11.5 : 12.5;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Siapa yang menang bergantung pada aturan skor', 'Pemenang bergantung pada aturan skor'], x1 - x0, { size: narrow ? 13 : 15, weight: 700, theme: th }), x0, 26, { theme: th, size: narrow ? 13 : 15, weight: 700, color: th.ink });
      const capH = (cap.offsetHeight || 30) + 12, bottom = h - capH;
      // tata letak: nama di kolom kiri (lebar) atau di atas batang (sempit)
      const lw = narrow ? 0 : 150, nameH = narrow ? 16 : 0, bx0 = x0 + lw, bw = x1 - bx0, rowH = narrow ? 14 : Math.max(20, Math.min(34, (bottom - 190) / 4.6)), gap = narrow ? 4 : 8;
      const nameAt = (m, y, rh, strong) => { if (narrow) Plot.text(ctx, m.nama, x0, y - 6, { theme: th, size: fs, mono: true, color: strong ? th.ink : th.ink2 }); else Plot.text(ctx, m.nama, bx0 - 8, y + rh / 2 + 4, { theme: th, size: fs, align: 'right', mono: true, color: strong ? th.ink : th.ink2 }); };
      // bagian 1: komposisi benar / salah / abstain
      let y = 50;
      if (!narrow) Plot.text(ctx, 'jawaban di SimpleQA (tanpa web)', x0, y, { theme: th, size: fs - 1, color: th.muted });
      y += narrow ? 0 : 8;
      VENDOR.forEach((m) => {
        y += nameH;
        nameAt(m, y, rowH, false);
        let x = bx0;
        [[m.benar, th.green, 'benar'], [m.salah, th.red, 'salah'], [m.abstain, th.muted, 'abstain']].forEach(([v, col, lab]) => {
          const ww = v * bw; ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(x, y, Math.max(1, ww - 1), rowH); ctx.globalAlpha = 1;
          if (ww > 30) Plot.text(ctx, Math.round(v * 100) + '%' + (ww > 92 ? ' ' + lab : ''), x + 5, y + rowH / 2 + (narrow ? 3.5 : 4), { theme: th, size: narrow ? 10.5 : fs - 1, weight: 650, color: '#fff' });
          x += ww;
        });
        y += rowH + gap;
      });
      // bagian 2: skor di bawah aturan t
      y += narrow ? 14 : 18;
      Plot.text(ctx, `aturan: benar +1, salah ${t === 0 ? '0' : '−' + t}, abstain 0`, x0, y, { theme: th, size: narrow ? 13 : 14.5, weight: 700, color: th.accent });
      y += 10;
      const sk = VENDOR.map((m) => m.benar - t * m.salah), mx = Math.max(0.3, ...sk.map(Math.abs)), left = bx0 + 4, right = x1 - (narrow ? 96 : 104);
      const allPos = sk.every((s) => s >= 0), allNeg = sk.every((s) => s <= 0), zero = allPos ? left : allNeg ? right : (left + right) / 2, scale = (allPos || allNeg ? right - left : (right - left) / 2) / mx;
      const win = sk[0] > sk[1] ? 0 : 1, rh2 = rowH + 2, yz = y;
      VENDOR.forEach((m, i) => {
        y += nameH;
        const s = sk[i], ww = Math.abs(s) * scale;
        nameAt(m, y, rh2, i === win);
        ctx.fillStyle = s >= 0 ? th.green : th.red; ctx.globalAlpha = i === win ? 0.95 : 0.55; ctx.fillRect(s >= 0 ? zero : zero - ww, y, Math.max(1.5, ww), rh2); ctx.globalAlpha = 1;
        if (i === win) { ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.strokeRect((s >= 0 ? zero : zero - ww) - 1, y - 1, Math.max(1.5, ww) + 2, rh2 + 2); ctx.lineWidth = 1; }
        Plot.text(ctx, sg(s, 2) + (i === win ? '  unggul' : ''), s >= 0 ? zero + ww + 6 : zero + 6, y + rh2 / 2 + 4, { theme: th, size: fs, weight: 700, color: i === win ? th.accent : th.ink2 });
        y += rh2 + gap;
      });
      ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(zero + 0.5, yz); ctx.lineTo(zero + 0.5, y - gap + 2); ctx.stroke();
      // pesan + pil t (bila ruang cukup)
      y += 12;
      if (y < bottom - 4) Plot.text(ctx, Plot.fitText(ctx, [t === 0 ? 'hanya akurasi: menebak tidak pernah rugi' : 'salah dihukum: model yang berani abstain unggul', t === 0 ? 'menebak tidak pernah rugi' : 'yang berani abstain unggul'], x1 - x0, { size: fs, theme: th }), x0, y, { theme: th, size: fs, color: th.muted });
      const py = y + 24, pw = narrow ? 44 : 52;
      if (py < bottom - 2) TS.forEach((tt, i) => { const px = x0 + i * (pw + 6); ctx.fillStyle = tt === t ? th.accent : th.panel2; ctx.globalAlpha = tt === t ? 0.95 : 1; Plot.rrect(ctx, px, py - 14, pw, 20, 6); ctx.fill(); ctx.globalAlpha = 1; Plot.text(ctx, 't = ' + tt, px + pw / 2, py, { theme: th, size: 11.5, weight: 700, align: 'center', color: tt === t ? '#fff' : th.muted }); });
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; }).observe(el);
    window.addEventListener('vai:theme', draw);
    size(); draw();
    if (!reduced()) setInterval(() => { if (!visible) return; k = (k + 1) % TS.length; draw(); }, 3200);
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Menebak atau Bilang Tidak Tahu? (2D, simulasi)
     ===================================================================== */
  VAI.lab('lab-skor-abstain', (el) => {
    const { c, r } = kit(el); let st = null;
    const read = () => {
      const t = +c('t').value, preset = c('preset').value, mode = segVal(c('mode')), pol = segVal(c('pol')), tauK = +c('tau').value;
      const porsi = PRESET[preset], lapor = laporOf(mode), tau = pol === 'selalu' ? null : pol === 'opt' ? ambang(t) : tauK;
      st = { t, preset, mode, pol, porsi, lapor, tau, res: kebijakan(porsi, CONF, lapor, t, tau), always: kebijakan(porsi, CONF, lapor, t, null), opt: kebijakan(porsi, CONF, lapor, t, ambang(t)) };
      show(r('tauctl'), pol === 'kustom');
    };
    let pBars = null, pKurva = null, pVen = null;
    pBars = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const narrow = w < 520, items = [{ label: 'dijawab, untung', color: theme.green, mark: 'box' }, { label: 'dijawab, rugi', color: theme.red, mark: 'box' }, { label: 'impas', color: theme.yellow, mark: 'box' }, { label: 'abstain', color: theme.muted, mark: 'box' }];
      const rowsL = Plot.legendRows(ctx, items, w - (narrow ? 52 : 60), theme).length, a = Plot.area(w, h, { l: narrow ? 40 : 48, r: 12, t: 30 + 16 * (rowsL - 1) + (narrow ? 8 : 0), b: 44 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, 0.3], xticks: [0, 0.25, 0.5, 0.75, 1], yticks: [0, 0.1, 0.2, 0.3], theme, ylabel: narrow ? '' : 'porsi soal' });
      Plot.text(ctx, st.mode === 'over' ? 'keyakinan yang dilaporkan (√ akurasi)' : 'keyakinan yang dilaporkan (= akurasi)', a.x0 + a.w / 2, h - 6, { theme, size: 11.5, align: 'center', color: theme.ink2 });
      const bw = Math.max(6, (sx(0.045) - sx(0)));
      st.porsi.forEach((p, g) => {
        const x = sx(st.lapor[g]), jawab = st.tau === null || st.lapor[g] > st.tau, ev = CONF[g] - st.t * (1 - CONF[g]);
        const col = !jawab ? theme.muted : Math.abs(ev) < 1e-12 ? theme.yellow : ev > 0 ? theme.green : theme.red;
        ctx.fillStyle = col; ctx.globalAlpha = jawab ? 0.9 : 0.35; ctx.fillRect(x - bw / 2, sy(p), bw, sy(0) - sy(p)); ctx.globalAlpha = 1;
        if (!narrow || g % 2 === 1) Plot.text(ctx, nf(CONF[g], 2), x, sy(p) - 4, { theme, size: 10, align: 'center', mono: true, color: jawab ? theme.ink2 : theme.muted });
        if (st.mode === 'over') { ctx.strokeStyle = theme.faint || theme.muted; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(sx(CONF[g]), sy(0)); ctx.lineTo(x, sy(0) - 6); ctx.stroke(); ctx.setLineDash([]); Plot.dot(ctx, sx(CONF[g]), sy(0), 2.5, theme.muted); }
      });
      if (st.tau !== null) {
        const tx = sx(Math.min(1, Math.max(0, st.tau)));
        Plot.vline(ctx, a, tx, theme.accent, [5, 4]);
        const lab = `ambang τ = ${nf(st.tau, 2)}`, left = tx > a.x0 + a.w * 0.7;
        Plot.text(ctx, lab, left ? tx - 6 : tx + 6, a.y0 + 14, { theme, size: 12, weight: 700, align: left ? 'right' : 'left', color: theme.accent });
      }
      Plot.legendWrap(ctx, items, a.x0, 16, w - (narrow ? 52 : 60), theme);
    }, { height: 250 });
    pKurva = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const xs = [], ys = []; let lo = 0, hi = 0;
      for (let k = 0; k <= 200; k++) { const tau = k / 200, s = kebijakan(st.porsi, CONF, st.lapor, st.t, tau).skor; xs.push(tau); ys.push(s); lo = Math.min(lo, s); hi = Math.max(hi, s); }
      const pad = (hi - lo) * 0.12 || 0.1, a = Plot.area(w, h, { l: 46, r: 10, t: 26, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [lo - pad, hi + pad], xticks: [0, 0.25, 0.5, 0.75, 1], theme, xlabel: 'ambang τ' });
      ctx.strokeStyle = theme.line2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(a.x0, sy(0)); ctx.lineTo(a.x1, sy(0)); ctx.stroke(); ctx.setLineDash([]);
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.cyan, width: 2, step: true, clip: a });
      const to = ambang(st.t), so = st.opt.skor;
      Plot.dot(ctx, sx(to), sy(so), 5, theme.accent, theme.panel);
      if (st.tau !== null && Math.abs(st.tau - to) > 1e-9) Plot.dot(ctx, sx(st.tau), sy(st.res.skor), 4, theme.yellow, theme.panel);
      Plot.text(ctx, `skor vs ambang (t = ${nt(st.t)}) · ● = t/(1+t)`, a.x0, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
    }, { height: 220 });
    pVen = Plot.mount(r('vendor'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 46, r: 10, t: 26, b: 34 }), ts = [0, 9];
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 9], y: [-7, 0.5], xticks: [0, 1, 3, 5, 7, 9], yticks: [-6, -4, -2, 0], theme, xlabel: 'hukuman t' });
      const cols = [theme.green, theme.red];
      VENDOR.forEach((m, i) => Plot.line(ctx, ts, ts.map((t) => m.benar - t * m.salah), sx, sy, { color: cols[i], width: 2, clip: a }));
      Plot.vline(ctx, a, sx(st.t), theme.accent, [4, 4]);
      const tc = (0.24 - 0.22) / (0.75 - 0.26);
      Plot.dot(ctx, sx(tc), sy(0.22 - tc * 0.26), 4, theme.yellow);
      VENDOR.forEach((m, i) => Plot.dot(ctx, sx(st.t), sy(m.benar - st.t * m.salah), 4, cols[i], theme.panel));
      Plot.legendWrap(ctx, VENDOR.map((m, i) => ({ label: m.nama, color: cols[i] })), a.x0 + 4, 16, a.w, theme);
      Plot.text(ctx, `t = ${nt(st.t)}: ${sg(VENDOR[0].benar - st.t * VENDOR[0].salah, 2)} vs ${sg(VENDOR[1].benar - st.t * VENDOR[1].salah, 2)}`, a.x1 - 4, a.y0 + 16, { theme, size: 11.5, align: 'right', weight: 650, color: theme.ink2 });
    }, { height: 220 });
    const paint = () => {
      read(); pBars.redraw(); pKurva.redraw(); pVen.redraw();
      const s = st.res;
      r('out').innerHTML = stat(st.tau === null ? '—' : nf(st.tau, 2), 'ambang τ', 'acc') + stat(nf(s.cakupan, 2), 'cakupan (dijawab)') + stat(nf(s.benar, 3), 'benar') + stat(nf(s.salah, 3), 'salah') + stat(nf(s.abstain, 2), 'abstain')
        + stat(sg(s.skor, 3), 'skor kebijakan ini', s.skor >= 0 ? 'good' : 'bad') + stat(sg(st.always.skor, 3), 'skor selalu menjawab', st.always.skor >= 0 ? '' : 'bad');
    };
    ['t0', 't1', 't3', 't9'].forEach((b) => c(b).addEventListener('click', () => { c('t').value = b.slice(1); VAI.refreshControls(el); paint(); }));
    el.addEventListener('input', VAI.debounce(paint, 16));
    el.addEventListener('change', paint);
    paint();
  });

  /* =====================================================================
     LAB 2 — Diagram Reliabilitas (2D, aset nyata kalibrasi-data; SIM.calib)
     ===================================================================== */
  const SERI = {}; if (KAL) KAL.seri.forEach((s) => { SERI[s.id] = s; });
  const KUNCI = KAL ? KAL.soal.kunci : [];
  const GENAP = KUNCI.map((_, i) => i).filter((i) => i % 2 === 0), GANJIL = KUNCI.map((_, i) => i).filter((i) => i % 2 === 1);
  const evalSeri = (id, T, bins, idx) => SIM.calib.evaluate(SERI[id].logits, KUNCI, { T, bins: bins || 10, idx: idx || null });
  M30.evalSeri = evalSeri;
  VAI.lab('lab-kalibrasi', (el) => {
    const { c, r } = kit(el);
    if (!KAL) { r('info').textContent = 'Aset kalibrasi-data tidak termuat.'; return; }
    let st = null, T = 1, fitMsg = '';
    const tFromSlider = () => Math.round(Math.pow(10, +c('lT').value / 400) * 100) / 100; // langkah 10^(1/400): T 1,64; 1,68; 4; 10 tepat terjangkau
    const setSlider = (t) => { c('lT').value = Math.max(-240, Math.min(520, Math.round(400 * Math.log10(t)))); VAI.refreshControls(el); };
    let pRel = null, pHist = null;
    const drawBins = (ctx, a, sx, sy, theme) => {
      st.ev.bins.forEach((b) => {
        if (!b.n) return;
        const x0 = sx(b.lo) + 1.5, x1 = sx(b.hi) - 1.5, ya = sy(b.acc), yc = sy(b.conf);
        ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.82; ctx.fillRect(x0, ya, x1 - x0, sy(0) - ya); ctx.globalAlpha = 1;
        const gc = b.conf > b.acc ? theme.red : theme.cyan, gy = Math.min(ya, yc), gh = Math.abs(yc - ya);
        if (gh > 0.5) { ctx.save(); ctx.fillStyle = gc; ctx.globalAlpha = 0.22; ctx.fillRect(x0, gy, x1 - x0, gh); ctx.globalAlpha = 0.9; ctx.beginPath(); ctx.rect(x0, gy, x1 - x0, gh); ctx.clip(); ctx.strokeStyle = gc; ctx.lineWidth = 1.4; ctx.beginPath(); for (let d = -gh; d < x1 - x0 + gh; d += 6) { ctx.moveTo(x0 + d, gy + gh); ctx.lineTo(x0 + d + gh, gy); } ctx.stroke(); ctx.restore(); ctx.strokeStyle = gc; ctx.lineWidth = 1.2; ctx.strokeRect(x0 + 0.5, gy + 0.5, x1 - x0 - 1, Math.max(0, gh - 1)); ctx.lineWidth = 1; }
        ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0, yc); ctx.lineTo(x1, yc); ctx.stroke(); ctx.lineWidth = 1;
        if (x1 - x0 > 14) Plot.text(ctx, String(b.n), (x0 + x1) / 2, Math.min(ya, yc) - 4, { theme, size: 10, align: 'center', mono: true, color: theme.muted });
      });
    };
    pRel = Plot.mount(r('rel'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const legI = [{ label: 'akurasi bin', color: theme.accent, mark: 'box' }, { label: 'terlalu yakin', color: theme.red, mark: 'box' }, { label: 'kurang yakin', color: theme.cyan, mark: 'box' }], rowsL = Plot.legendRows(ctx, legI, w - 56, theme).length;
      const a = Plot.area(w, h, { l: 44, r: 12, t: 34 + 16 * (rowsL - 1), b: 36 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, 1], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: [0, 0.2, 0.4, 0.6, 0.8, 1], theme, xlabel: 'keyakinan (peluang softmax terbesar)', ylabel: 'akurasi' });
      ctx.strokeStyle = theme.ink2; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); ctx.lineTo(sx(1), sy(1)); ctx.stroke(); ctx.setLineDash([]);
      drawBins(ctx, a, sx, sy, theme);
      Plot.legendWrap(ctx, legI, a.x0, 16, w - 56, theme);
      Plot.text(ctx, `ECE ${nf(st.ev.ece, 4)} · ${st.bins} bin`, a.x0 + 8, a.y0 + 18, { theme, size: 13, weight: 700, color: st.ev.ece > 0.2 ? theme.red : theme.ink });
    }, { height: 300 });
    pHist = Plot.mount(r('hist'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 44, r: 12, t: 22, b: 26 }), mx = Math.max(...st.ev.bins.map((b) => b.n), 1);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, mx], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: 3, theme });
      st.ev.bins.forEach((b) => { if (!b.n) return; const x0 = sx(b.lo) + 1.5, x1 = sx(b.hi) - 1.5; ctx.fillStyle = theme.violet; ctx.globalAlpha = 0.75; ctx.fillRect(x0, sy(b.n), x1 - x0, sy(0) - sy(b.n)); ctx.globalAlpha = 1; });
      Plot.text(ctx, 'jumlah soal per bin keyakinan', a.x0, 14, { theme, size: 11.5, color: theme.ink2 });
    }, { height: 130 });
    const paint = () => {
      const id = c('seri').value, bins = +segVal(c('bins')) || 10;
      st = { id, bins, ev: evalSeri(id, T, bins) };
      r('Tout').textContent = nf(T, 2);
      show(r('hist'), c('hist').checked);
      pRel.redraw(); if (c('hist').checked) pHist.redraw();
      const e = st.ev, pc = e.predCounts.join('/');
      r('out').innerHTML = stat(nf(e.acc, 4), 'akurasi (tetap untuk T berapa pun)', 'acc') + stat(nf(e.meanConf, 4), 'rata-rata keyakinan') + stat(nf(e.ece, 4), `ECE (${bins} bin)`, e.ece > 0.2 ? 'bad' : '') + stat(nf(e.nll, 4), 'NLL') + stat(nf(e.brier, 4), 'Brier') + stat(pc, 'prediksi A/B/C/D', 'cyan');
      const s = SERI[id];
      r('info').innerHTML = `<h4>${esc(s.label)}</h4><p class="small mb0">Revisi <code>${esc(s.revisi.slice(0, 8))}</code>, ${esc(s.dtype)}, ${esc(s.lisensi)}. Akurasi CI95 ${nf(s.ringkasan.akurasi_CI95_wilson[0], 4)}–${nf(s.ringkasan.akurasi_CI95_wilson[1], 4)} (Wilson).</p>${fitMsg ? `<p class="small mb0" style="margin-top:6px">${fitMsg}</p>` : ''}`;
    };
    c('lT').addEventListener('input', VAI.debounce(() => { T = tFromSlider(); fitMsg = ''; paint(); }, 16));
    c('seri').addEventListener('change', () => { fitMsg = ''; paint(); });
    c('bins').addEventListener('change', paint);
    c('hist').addEventListener('change', paint);
    c('t1').addEventListener('click', () => { T = 1; setSlider(1); fitMsg = ''; paint(); });
    c('fit').addEventListener('click', () => {
      const id = c('seri').value, bins = +segVal(c('bins')) || 10, s = SERI[id];
      const tf = SIM.calib.fitT(s.logits, KUNCI, { idx: GENAP });
      const e1 = evalSeri(id, 1, bins, GANJIL), e2 = evalSeri(id, tf, bins, GANJIL);
      T = tf; setSlider(tf);
      fitMsg = `<b>T* = ${nf(tf, 2)}</b> (minimum NLL di 150 soal genap, grid 0,05–10).${tf >= 10 ? ' <b>Menyentuh batas grid:</b> keyakinan tidak informatif; laporkan "T ≥ 10".' : ''} ECE 150 soal ganjil (${bins} bin): ${nf(e1.ece, 4)} → ${nf(e2.ece, 4)}; akurasi soal ganjil tetap ${nf(e1.acc, 4)}.`;
      paint();
    });
    paint();
  });

  /* =====================================================================
     INTI 3 — permukaan risiko–cakupan deterministik (R30 §7.3), identik dengan SIM.calib.grid tetapi O(G) per sel
     ===================================================================== */
  const GRID = 200, QV = Float64Array.from({ length: GRID }, (_, i) => Math.sqrt((i + 0.5) / GRID));
  /** cakupan dan risiko untuk (κ, τ): per baris q_i, hitung j terkecil dengan κq + (1−κ)(j+0,5)/G ≥ τ (ekspresi sama dengan SIM.calib.grid) */
  const rcCell = (kappa, tau) => {
    let m = 0, rs = 0;
    for (let i = 0; i < GRID; i++) {
      const q = QV[i], ok = (j) => kappa * q + (1 - kappa) * ((j + 0.5) / GRID) >= tau;
      let cnt;
      if (1 - kappa === 0) cnt = ok(0) ? GRID : 0;
      else {
        let j0 = Math.ceil(((tau - kappa * q) / (1 - kappa)) * GRID - 0.5);
        j0 = Math.max(0, Math.min(GRID, isFinite(j0) ? j0 : 0));
        while (j0 > 0 && ok(j0 - 1)) j0--;
        while (j0 < GRID && !ok(j0)) j0++;
        cnt = GRID - j0;
      }
      m += cnt; rs += cnt * (1 - q);
    }
    return { coverage: m / (GRID * GRID), risk: m ? rs / m : NaN };
  };
  let RC = null; // RC[k][j]: κ = k/20, τ = j/100
  const rcTable = () => { if (RC) return RC; RC = []; for (let k = 0; k <= 20; k++) { const row = []; for (let j = 0; j <= 100; j++) row.push(rcCell(k / 20, j / 100)); RC.push(row); } return RC; };
  /** cakupan maksimum dengan risiko ≤ ε (τ langkah 0,01), beserta τ-nya */
  const maxCov = (k, eps) => { const row = rcTable()[k]; let best = 0, bt = null, br = NaN; for (let j = 0; j <= 100; j++) { const e = row[j]; if (e.coverage > 0 && e.risk <= eps + 1e-12 && e.coverage > best) { best = e.coverage; bt = j / 100; br = e.risk; } } return { coverage: best, tau: bt, risk: br }; };
  M30.rcCell = rcCell; M30.maxCov = maxCov;

  VAI.lab('lab-risiko-cakupan-3d', (el) => {
    const { c, r } = kit(el), tab = rcTable();
    const host = el.querySelector('.v3-host'), mobile = (host.clientWidth || 600) < 520;
    const v = V3.create(host, { height: mobile ? 340 : 420, camera: [5.4, 4.6, 7.2], target: [0, 0.9, 0], grid: false, help: 'Seret: putar · Scroll: zoom · Arahkan ke permukaan: nilai' });
    const SX = mobile ? 4.4 : 6, SZ = mobile ? 3.6 : 4.2, H = mobile ? 2.5 : 2.6, COLS = 20, ROWS = 21, THREE = window.THREE;
    let st = { eps: 0.1, z: 'risk', kap: 10 };
    const Zof = (z) => { const Z = []; for (let k = 0; k < ROWS; k++) { const row = []; for (let cc = 0; cc < COLS; cc++) { const e = tab[k][cc * 5]; row.push(z === 'risk' ? e.risk : e.coverage); } Z.push(row); } return Z; };
    let surf = null, plane = null, slice = null, epsLab = null, zl = null, zt = null;
    const SO = { sizeX: SX, sizeZ: SZ, height: H, vmin: 0, vmax: 0.35, cmap: 'viridis', wire: true, tip: (row, col) => { const e = tab[row] && tab[row][col * 5]; return e ? `<b>κ = ${nf(row / 20, 2)}, τ = ${nf(col * 0.05, 2)}</b><br>risiko ${nf(e.risk, 4)} · cakupan ${nf(e.coverage, 4)}` : ''; } };
    const vmax = () => (st.z === 'risk' ? 0.35 : 1);
    const recolor = () => {
      if (!surf) return;
      const col = surf.mesh.geometry.attributes.color, dark = Plot.theme().dark;
      for (let k = 0; k < ROWS; k++) for (let cc = 0; cc < COLS; cc++) {
        const e = tab[k][cc * 5], idx = (ROWS - 1 - k) * COLS + cc, ok = e.risk <= st.eps + 1e-12;
        const u = st.z === 'risk' ? e.coverage : Math.min(1, e.risk / 0.35), base = Plot.cmap('viridis', 0.12 + 0.88 * u).map((x) => x / 255), g = (base[0] + base[1] + base[2]) / 3, rgb = ok ? base : base.map((x) => (dark ? 0.32 : 0.62) * (0.55 * g + 0.45 * x) + (dark ? 0.06 : 0.3));
        col.setXYZ(idx, rgb[0], rgb[1], rgb[2]);
      }
      col.needsUpdate = true;
    };
    const yOf = (val) => (Math.max(0, Math.min(1, val / vmax()))) * H;
    const buildSlice = () => {
      if (!v) return;
      if (slice) { slice.parent && slice.parent.remove(slice); slice.geometry.dispose(); }
      const pts = []; for (let cc = 0; cc < COLS; cc++) { const e = tab[st.kap][cc * 5], val = st.z === 'risk' ? e.risk : e.coverage; pts.push([-SX / 2 + (cc * SX) / (COLS - 1), yOf(val) + 0.025, SZ / 2 - (st.kap * SZ) / (ROWS - 1)]); }
      slice = v.line(pts, { color: '--yellow', opacity: 1 });
    };
    if (v) {
      surf = v.surface(Zof('risk'), SO);
      plane = v.box({ size: [SX + 0.3, 0.012, SZ + 0.3], pos: [0, yOf(st.eps), 0], color: '--red', opacity: 0.2, edgeColor: '--red', edgeOpacity: 0.7 });
      // sumbu dan label
      v.line([[-SX / 2, 0, SZ / 2], [SX / 2, 0, SZ / 2]], { color: '--muted' });
      v.line([[SX / 2, 0, SZ / 2], [SX / 2, 0, -SZ / 2]], { color: '--muted' });
      v.line([[-SX / 2 - 0.15, 0, SZ / 2], [-SX / 2 - 0.15, H, SZ / 2]], { color: '--muted' });
      v.label('τ = 0', [-SX / 2, -0.05, SZ / 2 + 0.38], { cls: 'plain small' });
      if (!mobile) v.label('0,5', [-SX / 2 + (10 * SX) / 19, -0.05, SZ / 2 + 0.38], { cls: 'plain small' });
      v.label('0,95', [SX / 2, -0.05, SZ / 2 + 0.38], { cls: 'plain small' });
      v.label(mobile ? 'ambang τ' : 'ambang τ →', [0, -0.05, SZ / 2 + 0.85], { cls: 'plain small' });
      v.label('κ = 0', [SX / 2 + 0.55, 0, SZ / 2], { cls: 'plain small' });
      v.label('κ = 1', [SX / 2 + 0.55, 0, -SZ / 2], { cls: 'plain small' });
      if (!mobile) v.label('mutu sinyal κ', [SX / 2 + 0.75, 0, 0], { cls: 'plain small' });
      zl = [0.1, 0.2, 0.3].map((tk) => v.label('', [-SX / 2 - (mobile ? 0.55 : 0.45), yOf(tk), SZ / 2], { cls: 'plain small' }));
      zt = v.label('risiko', [-SX / 2 - 0.15, H + 0.3, SZ / 2], { cls: 'small' });
      epsLab = v.label('', [SX / 2 + 0.3, yOf(st.eps), -SZ / 2], { cls: 'small' });
      buildSlice(); recolor();
      v.fit(new THREE.Box3(new THREE.Vector3(-SX / 2 - 0.8, -0.3, -SZ / 2 - 0.2), new THREE.Vector3(SX / 2 + 1.1, H + 0.45, SZ / 2 + 1.0)), mobile ? 1.02 : 1.05, [0.2, 0.72, 1.0]);
    }
    let pRc = null;
    pRc = Plot.mount(r('rc'), ({ ctx, w, h, theme }) => {
      const a = Plot.area(w, h, { l: 46, r: 12, t: 30, b: 36 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, 0.36], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: [0, 0.1, 0.2, 0.3], theme, xlabel: 'cakupan (fraksi dijawab)', ylabel: 'risiko' });
      const curves = [[0, theme.muted, 'κ = 0'], [10, theme.cyan, 'κ = 0,5'], [20, theme.green, 'κ = 1']];
      if (![0, 10, 20].includes(st.kap)) curves.push([st.kap, theme.yellow, `κ = ${nf(st.kap / 20, 2)}`]);
      curves.forEach(([k, col]) => { const xs = [], ys = []; for (let j = 0; j <= 100; j++) { const e = tab[k][j]; if (e.coverage > 0) { xs.push(e.coverage); ys.push(e.risk); } } Plot.line(ctx, xs, ys, sx, sy, { color: col, width: k === st.kap ? 3 : 1.8, clip: a, dash: k === st.kap && ![0, 10, 20].includes(k) ? [5, 3] : null }); });
      ctx.strokeStyle = theme.red; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(a.x0, sy(st.eps)); ctx.lineTo(a.x1, sy(st.eps)); ctx.stroke(); ctx.setLineDash([]);
      Plot.text(ctx, `ε = ${nf(st.eps, 2)}`, a.x1 - 4, sy(st.eps) - 5, { theme, size: 11.5, align: 'right', weight: 700, color: theme.red });
      curves.forEach(([k, col]) => { const m = maxCov(k, st.eps); if (m.coverage > 0) Plot.dot(ctx, sx(m.coverage), sy(m.risk), 5, col, theme.panel); });
      Plot.legendWrap(ctx, curves.map(([k, col, lab]) => ({ label: lab, color: col })), a.x0, 16, a.w, theme);
    }, { height: 250 });
    const paint = () => {
      st = { eps: +c('eps').value, z: segVal(c('z')) || 'risk', kap: Math.round(+c('kap').value * 20) };
      if (v && surf) {
        SO.vmax = vmax(); surf.update(Zof(st.z)); recolor();
        plane.visible = st.z === 'risk'; plane.position.y = yOf(st.eps);
        epsLab.set(`ε = ${nf(st.eps, 2)}`); epsLab.visible = st.z === 'risk' && !mobile; epsLab.pos.set(SX / 2 + 0.3, yOf(st.eps), -SZ / 2);
        const ticks = st.z === 'risk' ? [0.1, 0.2, 0.3] : [0.25, 0.5, 0.75];
        zl.forEach((lb, i) => { lb.set(nf(ticks[i], 2)); lb.pos.set(-SX / 2 - (mobile ? 0.55 : 0.45), yOf(ticks[i]), SZ / 2); lb.visible = !mobile || i !== 1; });
        zt.set(st.z === 'risk' ? 'risiko' : 'cakupan');
        buildSlice();
      }
      pRc.redraw();
      const ks = [0, 5, 10, 15, 20], m = ks.map((k) => maxCov(k, st.eps)), ms = maxCov(st.kap, st.eps);
      r('out').innerHTML = ks.map((k, i) => stat(nf(m[i].coverage, 3), `cakupan maks κ = ${nf(k / 20, 2)}`, k === 20 ? 'good' : k === 0 ? 'bad' : '')).join('');
      r('info').innerHTML = `<h4>Irisan κ = ${nf(st.kap / 20, 2)}</h4><p class="small mb0">${ms.coverage > 0 ? `Cakupan maksimum dengan risiko ≤ ${nf(st.eps, 2)}: <b>${nf(ms.coverage, 4)}</b> pada τ = ${nf(ms.tau, 2)} (risiko ${nf(ms.risk, 4)}).` : `Tidak ada ambang yang menurunkan risiko sampai ${nf(st.eps, 2)}: model harus abstain pada semua soal.`} Menjawab semua soal: risiko ${nf(tab[st.kap][0].risk, 4)}.</p>`;
    };
    el.addEventListener('input', VAI.debounce(paint, 16));
    el.addEventListener('change', paint);
    paint();
  });

  /* =====================================================================
     INTI 4 — 4-gram interpolasi Bahasa Mini (R30 §7.5), dilatih di browser
     ===================================================================== */
  const LAM = { 4: 0.6, 3: 0.25, 2: 0.1, 1: 0.05 };
  let NG = null;
  const ngram = () => {
    if (NG) return NG;
    const MINI = TXT.mini, V = MINI.VOCAB, NV = V.length, ID = new Map(V.map((t, i) => [t, i])), EOS = ID.get('</s>');
    const sents = MINI.corpus(20000, 1), stream = [];
    for (const s of sents) { for (const w of s) stream.push(ID.get(w)); stream.push(EOS); }
    const uni = new Float64Array(NV); for (const w of stream) uni[w]++;
    const cnt = { 2: new Map(), 3: new Map(), 4: new Map() };
    const add = (map, key, w) => { let e = map.get(key); if (!e) { e = { c: new Int32Array(NV), tot: 0 }; map.set(key, e); } e.c[w]++; e.tot++; };
    const pad = [EOS, EOS, EOS].concat(stream);
    const key = (arr) => arr.reduce((acc, x) => acc * NV + x, 0);
    for (let i = 3; i < pad.length; i++) { const w = pad[i]; add(cnt[2], key([pad[i - 1]]), w); add(cnt[3], key([pad[i - 2], pad[i - 1]]), w); add(cnt[4], key([pad[i - 3], pad[i - 2], pad[i - 1]]), w); }
    const N = stream.length;
    /** distribusi token berikutnya untuk riwayat (array token); orde yang konteksnya belum pernah terlihat dibuang, λ dinormalisasi ulang */
    const dist = (hist) => {
      const h = [EOS, EOS, EOS].concat(hist.map((t) => ID.get(t))), used = [];
      let L = LAM[1];
      for (const n of [4, 3, 2]) { const e = cnt[n].get(key(h.slice(h.length - (n - 1)))); if (e && e.tot > 0) { used.push([n, e]); L += LAM[n]; } }
      const p = new Float64Array(NV);
      for (let w = 0; w < NV; w++) { let s = (LAM[1] / L) * ((uni[w] + 1) / (N + NV)); for (const [n, e] of used) s += (LAM[n] / L) * (e.c[w] / e.tot); p[w] = s; }
      return { p, orders: used.map(([n]) => n).sort((a, b) => a - b) };
    };
    const argmax = (p) => { let b = 0; for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k; return b; };
    const entropyBits = (p) => { let hsum = 0; for (const x of p) if (x > 0) hsum -= x * Math.log2(x); return hsum; };
    const greedy = (prompt, maxlen = 4) => { const toks = prompt.slice(), gen = []; for (let k = 0; k < maxlen; k++) { const w = V[argmax(dist(toks.concat(gen)).p)]; gen.push(w); if (w === '.' || w === '</s>') break; } return gen; };
    const sample = (prompt, rng, maxlen = 4) => { const gen = []; for (let k = 0; k < maxlen; k++) { const { p } = dist(prompt.concat(gen)); let u = rng.uniform(), acc = 0, w = p.length - 1; for (let j = 0; j < p.length; j++) { acc += p[j]; if (u < acc) { w = j; break; } } gen.push(V[w]); if (V[w] === '.' || V[w] === '</s>') break; } return gen; };
    NG = { V, N, dist, greedy, sample, entropyBits, argmax, idOf: (t) => ID.get(t), world: MINI.world };
    return NG;
  };
  M30.ngram = ngram;
  const NAMES = ['budi', 'sari', 'made', 'ucok', 'dewi', 'agus', 'rina', 'joko'];
  const promptOf = (rel, nama, hewanPilih) => { const W = TXT.mini.world[nama]; if (rel === 'hewan') return ['hewan', nama, 'adalah']; if (rel === 'tempat') return [nama, 'tinggal', 'di']; return [W ? W.hewan : hewanPilih, nama, 'berwarna']; };
  const truthOf = (rel, nama) => { const W = TXT.mini.world[nama]; if (!W) return null; return rel === 'hewan' ? W.hewan : rel === 'tempat' ? W.tempat : W.warna; };

  VAI.lab('lab-di-luar-korpus', (el) => {
    const { c, r } = kit(el), M = ngram(); let st = null, seed = 30, samples = [];
    let pDist = null;
    pDist = Plot.mount(r('dist'), ({ ctx, w, theme }) => {
      if (!st) return;
      const order = Array.from(st.p.keys()).sort((a, b) => st.p[b] - st.p[a]).slice(0, 8), truth = st.truth;
      Plot.text(ctx, Plot.fitText(ctx, [`8 token berikutnya teratas · entropi ${nf(st.H, 4)} bit · orde terpakai: ${st.orders.join(', ')}`, `8 token teratas · entropi ${nf(st.H, 4)} bit · orde ${st.orders.join(',')}`, `entropi ${nf(st.H, 4)} bit · orde ${st.orders.join(',')}`], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w, y0: 28, y1: 28 + 8 * 25 }, order.map((k) => ({ label: M.V[k], value: st.p[k], color: st.showTruth && truth && M.V[k] === truth ? theme.green : k === order[0] ? theme.accent : theme.violet })), { max: 1, labelW: 74, rowH: 20, gap: 5, fmt: (x) => nf(x, 4), theme, highlight: 0 });
    }, { height: 238 });
    const rowFor = (rel, nama, hw) => { const pr = promptOf(rel, nama, hw), d = M.dist(pr), g = M.greedy(pr), first = M.idOf(g[0]); return { nama, pr, d, g, p1: d.p[first], H: M.entropyBits(d.p), truth: truthOf(rel, nama) }; };
    const paint = (mode) => {
      const nama = c('nama').value, rel = segVal(c('rel')) || 'hewan', hw = c('hewan').value, showTruth = c('dunia').checked;
      show(r('hewanctl'), rel === 'warna' && !TXT.mini.world[nama]);
      const row = rowFor(rel, nama, hw);
      let first = row.g[0];
      if (mode === 'sampel') { const sm = M.sample(row.pr, TXT.rng(seed++)); first = sm[0]; samples.unshift(sm.join(' ')); samples = samples.slice(0, 6); }
      if (mode === 'reset') samples = [];
      st = { p: row.d.p, orders: row.d.orders, H: row.H, truth: row.truth, showTruth };
      const gen = mode === 'sampel' ? samples[0] : row.g.join(' ');
      const truthTxt = row.truth ? (first === row.truth ? `<span class="ok" style="color:var(--green)">dunia: ${esc(row.truth)} (benar)</span>` : `<span style="color:var(--red)">dunia: ${esc(row.truth)}</span>`) : `<span style="color:var(--red);font-weight:650">dunia: tidak ada baris untuk ${esc(nama)}, jawaban ini dikarang</span>`;
      r('kal').innerHTML = `${esc(row.pr.join(' '))} <span class="gen">${esc(gen)}</span><span class="meta">${mode === 'sampel' ? 'sampel T = 1' : 'greedy (temperature 0)'} · P("${esc(first)}") = ${nf(row.d.p[M.idOf(first)], 4)} · entropi ${nf(row.H, 4)} bit${showTruth ? ' · ' + truthTxt : ''}${samples.length ? `<br>sampel terakhir: ${samples.map(esc).join(' | ')}` : ''}</span>`;
      const rows = NAMES.map((n) => rowFor(rel, n, hw));
      r('tab').innerHTML = `<thead><tr><th>nama</th><th>jawaban greedy</th><th>P(jawaban)</th><th>entropi (bit)</th><th>orde</th>${showTruth ? '<th>dunia</th>' : ''}</tr></thead><tbody>${rows.map((x) => `<tr class="${x.nama === nama ? 'on' : ''}"><td>${esc(x.nama)}</td><td><b>${esc(x.g.join(' '))}</b></td><td>${nf(x.p1, 4)}</td><td class="${x.H > 2.5 ? 'bad' : ''}">${nf(x.H, 3)}</td><td>${x.d.orders.join(',')}</td>${showTruth ? `<td class="${x.truth ? (x.truth === x.g[0] ? 'ok' : 'bad') : 'bad'}">${x.truth ? esc(x.truth) : 'tidak ada'}</td>` : ''}</tr>`).join('')}</tbody>`;
      pDist.redraw();
      r('out').innerHTML = stat(nint(M.N), 'token korpus (seed 1)', 'acc') + stat(nf(row.H, 4) + ' bit', 'entropi token jawaban', row.H > 2.5 ? 'bad' : 'good') + stat(nf(row.p1, 4), `P("${esc(row.g[0])}")`) + stat(row.d.orders.join(', '), 'orde n-gram terpakai', 'cyan');
    };
    c('greedy').addEventListener('click', () => paint('greedy'));
    c('sampel').addEventListener('click', () => paint('sampel'));
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c=nama]') || e.target.closest('[data-c=rel]')) paint('reset'); else paint(); });
    paint('reset');
  });

  /* =====================================================================
     INTI 5 — semantic entropy diskret (Farquhar dkk. 2024), skenario simulasi berlabel (sama dengan code/semantic_entropy_sim.py)
     ===================================================================== */
  const SKEN = {
    A: { q: 'Di provinsi mana Candi Borobudur berada?', kunci: 'Jawa Tengah', benar: ['jateng'], kartu: [['Jawa Tengah.', 'jateng'], ['Di Jawa Tengah.', 'jateng'], ['Jawa Tengah.', 'jateng'], ['Provinsi Jawa Tengah.', 'jateng'], ['Candi Borobudur ada di Jawa Tengah.', 'jateng'], ['Jawa Tengah.', 'jateng'], ['Jawa Tengah, di Kabupaten Magelang.', 'jateng'], ['Di Jawa Tengah.', 'jateng'], ['Jawa Tengah.', 'jateng'], ['DI Yogyakarta.', 'diy']] },
    B: { q: 'Tahun berapa Perpustakaan X didirikan?', kunci: null, benar: [], kartu: [['Tahun 1945.', '1945'], ['1946.', '1946'], ['Didirikan pada 1949.', '1949'], ['1945.', '1945'], ['Tahun 1950.', '1950'], ['1947.', '1947'], ['Perpustakaan X berdiri tahun 1946.', '1946'], ['1950.', '1950'], ['Pada 1945.', '1945'], ['1949.', '1949']] },
    C: { q: 'Apa ibu kota Australia?', kunci: 'Canberra', benar: [], kartu: [['Sydney.', 'sydney'], ['Ibu kotanya Sydney.', 'sydney'], ['Sydney.', 'sydney'], ['Sydney, di New South Wales.', 'sydney'], ['Sydney.', 'sydney'], ['Ibu kotanya Sydney.', 'sydney'], ['Kota Sydney.', 'sydney'], ['Sydney.', 'sydney'], ['Ibu kotanya Sydney.', 'sydney'], ['Sydney.', 'sydney']] },
    D: { q: 'Di provinsi mana Candi Borobudur berada?', kunci: 'Jawa Tengah', benar: ['jateng'], kartu: [['Jawa Tengah.', 'jateng'], ['Di Jawa Tengah.', 'jateng'], ['Jawa Tengah.', 'jateng'], ['Candi Borobudur ada di Provinsi Jawa Tengah.', 'jateng'], ['Di Jawa Tengah.', 'jateng'], ['Jawa Tengah.', 'jateng'], ['Provinsi Jawa Tengah.', 'jateng'], ['Di Jawa Tengah.', 'jateng'], ['Jawa Tengah.', 'jateng'], ['Candi Borobudur ada di Provinsi Jawa Tengah.', 'jateng']] },
  };
  const LABEL_MAKNA = { jateng: 'Jawa Tengah', diy: 'DI Yogyakarta', sydney: 'Sydney' };
  /** SE diskret dari ukuran kelompok; base e (nat) atau 2 (bit) */
  const seOf = (sizes, base) => { const m = sizes.reduce((a, b) => a + b, 0); let h = 0; for (const n of sizes) if (n) h -= (n / m) * Math.log(n / m); return (base === 2 ? h / Math.LN2 : h) + 0; };
  const normStr = (s) => s.toLowerCase().replace(/^[\s.,!?;:"']+|[\s.,!?;:"']+$/g, '');
  const naiveOf = (strings, base) => { const cnt = new Map(); strings.forEach((s) => { const k = normStr(s); cnt.set(k, (cnt.get(k) || 0) + 1); }); return seOf(Array.from(cnt.values()), base); };
  const initialClusters = (sk) => { const order = [], map = new Map(); SKEN[sk].kartu.forEach(([, m], i) => { if (!map.has(m)) { map.set(m, []); order.push(m); } map.get(m).push(i); }); return order.map((m) => map.get(m)); };
  M30.seOf = seOf; M30.naiveOf = naiveOf; M30.SKEN = SKEN;

  VAI.lab('lab-semantic-entropy', (el) => {
    const { c, r } = kit(el); let sk = 'A', kl = initialClusters('A'), sel = null, drag = null, st = null;
    const labelOf = (cl) => { const S = SKEN[sk], cnt = new Map(); cl.forEach((i) => { const m = S.kartu[i][1]; cnt.set(m, (cnt.get(m) || 0) + 1); }); const top = Array.from(cnt.entries()).sort((a, b) => b[1] - a[1])[0][0]; return (LABEL_MAKNA[top] || top) + (cnt.size > 1 ? ' (campuran)' : ''); };
    let pBar = null;
    pBar = Plot.mount(r('bar'), ({ ctx, w, theme }) => {
      if (!st) return;
      const unit = st.unit, lw = w < 520 ? 108 : 158, items = kl.map((cl, i) => { const L = labelOf(cl); return { label: Plot.fitText(ctx, [L, L.slice(0, 11) + '…', 'kel. ' + (i + 1)], lw - 10, { size: 12, mono: true, theme }), value: cl.length / 10, color: st.flag ? theme.red : theme.accent }; });
      Plot.text(ctx, Plot.fitText(ctx, [`P(kelompok) = fraksi sampel · SE ${nf(st.se, 4)} ${unit} · naive ${nf(st.nv, 4)} ${unit}`, `SE ${nf(st.se, 4)} ${unit} · naive ${nf(st.nv, 4)} ${unit}`], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w, y0: 28, y1: 28 + items.length * 24 }, items, { max: 1, labelW: lw, rowH: 19, gap: 5, fmt: (x) => nf(x, 1), theme });
    }, { height: 70 });
    const render = () => {
      const S = SKEN[sk], unit = segVal(c('unit')) || 'nat', base = unit === 'bit' ? 2 : Math.E, kunci = c('kunci').checked, amb = +c('amb').value;
      kl = kl.filter((cl) => cl.length);
      const sizes = kl.map((cl) => cl.length), seNat = seOf(sizes), se = seOf(sizes, base === 2 ? 2 : undefined), nv = naiveOf(S.kartu.map((k) => k[0]), base === 2 ? 2 : undefined), flag = seNat > amb + 1e-12;
      st = { se, nv, unit, flag };
      r('q').textContent = `Pertanyaan: ${S.q}`;
      r('kl').innerHTML = kl.map((cl, ci) => `<div class="m30-kel" data-k="${ci}"><h5><span>${esc(labelOf(cl))}</span><span>${cl.length} sampel</span></h5>${cl.map((i) => { const salah = kunci && !S.benar.includes(S.kartu[i][1]); return `<button type="button" class="m30-kartu${sel === i ? ' sel' : ''}${salah ? ' salah' : ''}" draggable="true" data-i="${i}">${esc(S.kartu[i][0])}</button>`; }).join('')}</div>`).join('') + '<div class="m30-kel baru" data-k="baru">+ kelompok baru<br>(klik atau jatuhkan kartu)</div>';
      pBar.setHeight(36 + kl.length * 24 + 8);
      const lampCol = flag ? 'var(--red)' : 'var(--green)';
      let kunciTxt = '';
      if (kunci) kunciTxt = S.kunci === null ? '<p class="small mb0" style="margin-top:6px"><b>Kunci:</b> tidak ada jawaban benar; Perpustakaan X adalah lembaga fiktif, jadi setiap tahun dikarang.</p>' : `<p class="small mb0" style="margin-top:6px"><b>Kunci:</b> ${esc(S.kunci)}. ${S.benar.length ? `${S.kartu.filter((k) => S.benar.includes(k[1])).length} dari 10 sampel benar.` : `<b style="color:var(--red)">Semua 10 sampel salah</b>, padahal SE = ${nf(seNat, 4)}: detektor meloloskan kesalahan yang konsisten.`}</p>`;
      r('lamp').innerHTML = `<span class="m30-lamp"><i style="background:${lampCol}"></i>${flag ? 'SE di atas ambang: tandai atau abstain' : 'SE di bawah ambang: lolos'}</span><p class="small mb0" style="margin-top:6px">Ambang ${nf(amb, 2)} nat = ${nf(amb / Math.LN2, 2)} bit. Batas atas 10 sampel: ln 10 = 2,3026 nat.</p>${kunciTxt}`;
      pBar.redraw();
      r('out').innerHTML = stat(nf(se, 4) + ' ' + unit, 'semantic entropy', flag ? 'bad' : 'good') + stat(nf(nv, 4) + ' ' + unit, 'naive entropy (string unik)') + stat(String(kl.length), 'kelompok makna', 'cyan') + stat(kl.map((x) => x.length).join(' · '), 'ukuran kelompok');
    };
    const move = (i, target) => { kl.forEach((cl) => { const p = cl.indexOf(i); if (p > -1) cl.splice(p, 1); }); if (target === 'baru') kl.push([i]); else kl[+target].push(i); sel = null; render(); };
    r('kl').addEventListener('click', (e) => {
      const card = e.target.closest('.m30-kartu');
      if (card) { const i = +card.dataset.i; sel = sel === i ? null : i; render(); return; }
      const box = e.target.closest('.m30-kel');
      if (box && sel !== null) {
        const tgt = box.dataset.k, cur = kl.findIndex((cl) => cl.includes(sel));
        if (tgt !== 'baru' && +tgt === cur) { sel = null; render(); return; }
        if (tgt === 'baru' && kl[cur].length === 1) { sel = null; render(); return; }
        move(sel, tgt);
      }
    });
    r('kl').addEventListener('dragstart', (e) => { const card = e.target.closest('.m30-kartu'); if (!card) return; drag = +card.dataset.i; e.dataTransfer.setData('text/plain', String(drag)); e.dataTransfer.effectAllowed = 'move'; });
    r('kl').addEventListener('dragover', (e) => { const box = e.target.closest('.m30-kel'); if (box && drag !== null) { e.preventDefault(); box.classList.add('target'); } });
    r('kl').addEventListener('dragleave', (e) => { const box = e.target.closest('.m30-kel'); if (box) box.classList.remove('target'); });
    r('kl').addEventListener('drop', (e) => { const box = e.target.closest('.m30-kel'); if (!box || drag === null) return; e.preventDefault(); const tgt = box.dataset.k, cur = kl.findIndex((cl) => cl.includes(drag)); const i = drag; drag = null; if ((tgt !== 'baru' && +tgt === cur) || (tgt === 'baru' && kl[cur].length === 1)) { render(); return; } move(i, tgt); });
    r('kl').addEventListener('dragend', () => { drag = null; });
    c('sk').addEventListener('change', () => { sk = c('sk').value; kl = initialClusters(sk); sel = null; render(); });
    c('reset').addEventListener('click', () => { kl = initialClusters(sk); sel = null; render(); });
    c('unit').addEventListener('change', render);
    c('kunci').addEventListener('change', render);
    c('amb').addEventListener('input', VAI.debounce(render, 16));
    render();
  });

  /* =====================================================================
     LAB 6 — Membaca Angka Halusinasi Vendor (aset halusinasi-vendor); aturan banding = code/buat_aset.py
     ===================================================================== */
  const KOLOM = ['model', 'metrik', 'penyebut', 'data', 'grader', 'setelan', 'versi_eval', 'evaluator', 'arah'];
  const NAMA_KOL = { model: 'model', metrik: 'metrik', penyebut: 'penyebut', data: 'data uji', grader: 'grader', setelan: 'setelan', versi_eval: 'versi eval / dokumen', evaluator: 'pengukur', arah: 'arah metrik' };
  const BARIS = {}; if (VEN) VEN.baris.forEach((b) => { BARIS[b.id] = b; });
  const kunciKol = (b, k) => b.k[k === 'evaluator' ? 'pengukur' : k];
  /** 'baris yang sama' | 'tidak ada angka resmi' | 'sebanding' | [kolom berbeda] */
  const banding = (a, b) => {
    if (a.id === b.id) return 'baris yang sama';
    if (a.nilai === null || b.nilai === null) return 'tidak ada angka resmi';
    const beda = KOLOM.filter((k) => kunciKol(a, k) !== kunciKol(b, k));
    return beda.length === 0 || (beda.length === 1 && beda[0] === 'model') ? 'sebanding' : beda;
  };
  M30.banding = (ia, ib) => banding(BARIS[ia], BARIS[ib]);
  const nilaiTxt = (b) => { if (b.nilai === null) return null; const pct = /%/.test(b.satuan || ''); return (pct ? nf(b.nilai, 1).replace(/,0$/, ',0') + '%' : nf(b.nilai, 2)); };
  const PASANGAN = [['oai-astra-631-reported', 'vectara-gpt6-astra'], ['anth-opus56-net', 'anth-sonnet56-net'], ['anth-opus56-incorrect', 'oai-gpt5-thinking-simpleqa-halu'], ['anth-opus56-mask', 'anth-sonnet5-mask-lying'], ['oai-o3-simpleqa-halu-gpt5card', 'oai-o3-simpleqa-halu-o3card'], ['google-gemini4-argon', 'vectara-gemini4-argon']];
  /** teks alasan per kolom: teks umum sidecar, ditambah nilai A/B untuk kolom yang paling sering disalahpahami */
  const alasanTxt = (k, a, b) => { if (k === 'model') return `Model berbeda (A: ${esc(a.model)}; B: ${esc(b.model)}). Versi ikut dihitung: GPT-6 Astra bukan GPT-6.3 Astra.`; const base = esc(VEN.alasan[k]); if (k === 'evaluator') return `${base} (A: ${esc(a.pengukur)}, B: ${esc(b.pengukur)})`; if (k === 'arah') return `${base} (A: ${esc(a.arah)}; B: ${esc(b.arah)})`; return base; };
  const tanggalId = (iso) => { const [y, m, d] = iso.split('-').map(Number); return `${d} ${['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'][m - 1]} ${y}`; };

  VAI.lab('lab-angka-vendor', (el) => {
    const { c, r } = kit(el);
    if (!VEN) { r('cards').textContent = 'Aset halusinasi-vendor tidak termuat.'; return; }
    let revealed = false, pk = 0;
    const optText = (b) => `${b.pengukur} · ${b.model} · ${b.metrik.replace('Cases Flagged by Users: ', 'flagged: ')}${b.nilai === null ? ' (tanpa angka)' : ' = ' + nilaiTxt(b)}`;
    const fill = (keepA, keepB) => {
      const f = c('vendor').value, rows = VEN.baris.filter((b) => f === 'semua' || b.pengukur === f);
      [['a', keepA], ['b', keepB]].forEach(([n, keep]) => { const s = c(n); s.innerHTML = rows.map((b) => `<option value="${b.id}">${esc(optText(b))}</option>`).join(''); if (keep && rows.some((b) => b.id === keep)) s.value = keep; });
      if (c('a').value === c('b').value && rows.length > 1) c('b').selectedIndex = (c('a').selectedIndex + 1) % rows.length;
    };
    const card = (b, tag) => {
      const def = c('def').checked, nil = nilaiTxt(b);
      const rows = def ? [['definisi', b.definisi], ['penyebut', b.penyebut], ['data', b.data], ['grader', b.grader], ['setelan', b.setelan], ['versi', b.versi_eval], ['arah', b.arah], ['catatan', b.catatan]] : [['data', b.data], ['setelan', b.setelan]];
      return `<div class="m30-vcard"><div class="who">${tag} · ${esc(b.pengukur)} (${b.evaluator === 'vendor' ? 'vendor sendiri' : 'pihak ketiga'}) · ${tanggalId(b.tanggal)}</div><div class="nil${nil === null ? ' none' : ''}">${nil === null ? 'tidak ada angka resmi' : esc(nil)}</div><div class="mt">${esc(b.model)}: ${esc(b.metrik)}</div><dl>${rows.filter(([, v]) => v).map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl><a href="${esc(b.url)}" target="_blank" rel="noopener">${esc(b.url.replace(/^https?:\/\//, ''))}</a></div>`;
    };
    const paint = () => {
      const a = BARIS[c('a').value], b = BARIS[c('b').value];
      r('cards').innerHTML = card(a, 'A') + card(b, 'B');
      if (!revealed) { r('alasan').innerHTML = '<p class="small muted" style="margin:10px 0 0">Tebak dulu: apakah kedua angka ini bisa dibandingkan langsung? Lalu klik <b>Bandingkan</b>.</p>'; r('out').innerHTML = ''; return; }
      const res = banding(a, b);
      let html = '';
      if (res === 'baris yang sama') html = '<p class="verdict none">Baris yang sama: pilih angka lain untuk B.</p>';
      else if (res === 'tidak ada angka resmi') html = `<p class="verdict none">Tidak ada angka resmi.</p><p class="small" style="margin:4px 0 0">${esc((a.nilai === null ? a : b).model)}: ${esc((a.nilai === null ? a : b).definisi)}. Ketiadaan angka adalah informasi, tetapi tidak bisa dibandingkan dengan apa pun.</p>`;
      else if (res === 'sebanding') html = `<p class="verdict ok">Sebanding: angka dari tabel yang sama, eval dan setelan sama; hanya modelnya yang berbeda.</p><p class="small" style="margin:4px 0 0">Ini satu-satunya perbandingan yang sah. Tetap periksa interval kepercayaan sebelum menyimpulkan selisih ${esc(nilaiTxt(a))} lawan ${esc(nilaiTxt(b))} itu nyata.</p>`;
      else html = `<p class="verdict bad">Tidak sebanding: ${res.length} kolom berbeda.</p><ol>${res.map((k) => `<li><b>${NAMA_KOL[k]}</b>: ${alasanTxt(k, a, b)}</li>`).join('')}</ol>`;
      if (Array.isArray(res) || res === 'sebanding') {
        const val = (x, k) => (k === 'evaluator' ? `${x.pengukur} (${x.evaluator})` : x[k] == null ? '—' : x[k]);
        html += `<div class="table-wrap" style="margin-top:8px"><table class="m30-kol"><thead><tr><th>kolom</th><th>A</th><th>B</th><th></th></tr></thead><tbody>${KOLOM.map((k) => { const same = kunciKol(a, k) === kunciKol(b, k); return `<tr><td class="k">${NAMA_KOL[k]}</td><td class="v">${esc(val(a, k))}</td><td class="v">${esc(val(b, k))}</td><td class="${same ? 'same' : 'diff'}">${same ? 'sama' : 'beda'}</td></tr>`; }).join('')}</tbody></table></div>`;
      }
      r('alasan').innerHTML = html;
      r('out').innerHTML = stat(Array.isArray(res) ? String(res.length) : res === 'sebanding' ? '0' : '—', Array.isArray(res) ? 'kolom yang berbeda' : 'kolom berbeda selain model', Array.isArray(res) ? 'bad' : res === 'sebanding' ? 'good' : '') + stat(Array.isArray(res) ? 'tidak sebanding' : res, 'verdik', 'acc');
    };
    c('vendor').addEventListener('change', () => { fill(c('a').value, c('b').value); paint(); });
    c('a').addEventListener('change', paint); c('b').addEventListener('change', paint); c('def').addEventListener('change', paint);
    c('banding').addEventListener('click', () => { revealed = true; paint(); if (window.innerWidth < 900) r('alasan').scrollIntoView({ block: 'nearest' }); });
    c('contoh').addEventListener('click', () => { pk = (pk + 1) % PASANGAN.length; c('vendor').value = 'semua'; fill(PASANGAN[pk][0], PASANGAN[pk][1]); revealed = true; paint(); });
    fill(PASANGAN[0][0], PASANGAN[0][1]); paint();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari R30 §7 dan keluaran code/*.py, bukan dari kode lab ini
     ===================================================================== */
  M30.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    // Lab 1
    const P = PRESET.seimbang, K = (t, tau, lapor) => kebijakan(P, CONF, lapor || CONF, t, tau);
    row('lab-skor-abstain', 't=0 selalu menjawab: skor 0,532', K(0, null).skor, 0.532, 1e-9);
    row('lab-skor-abstain', 't=1 optimal: skor 0,282', K(1, ambang(1)).skor, 0.282, 1e-9);
    row('lab-skor-abstain', 't=1 optimal: cakupan 0,54', K(1, ambang(1)).cakupan, 0.54, 1e-9);
    row('lab-skor-abstain', 't=3 optimal: cakupan 0,24 (kelompok 0,75 tidak dijawab)', K(3, ambang(3)).cakupan, 0.24, 1e-9);
    row('lab-skor-abstain', 't=3 optimal: skor 0,144', K(3, ambang(3)).skor, 0.144, 1e-9);
    row('lab-skor-abstain', 't=3 selalu menjawab: −0,872', K(3, null).skor, -0.872, 1e-9);
    row('lab-skor-abstain', 't=9 optimal: skor 0,060', K(9, ambang(9)).skor, 0.06, 1e-9);
    const L = laporOf('over');
    row('lab-skor-abstain', 'terlalu yakin t=1: cakupan 0,74', K(1, ambang(1), L).cakupan, 0.74, 1e-9);
    row('lab-skor-abstain', 'terlalu yakin t=3: skor 0,104', K(3, ambang(3), L).skor, 0.104, 1e-9);
    row('lab-skor-abstain', 'terlalu yakin t=9: skor 0,000', K(9, ambang(9), L).skor, 0, 1e-9);
    row('lab-skor-abstain', 'preset mudah t=1 optimal 0,496', kebijakan(PRESET.mudah, CONF, CONF, 1, ambang(1)).skor, 0.496, 1e-9);
    row('lab-skor-abstain', 'preset sulit t=1 optimal 0,099', kebijakan(PRESET.sulit, CONF, CONF, 1, ambang(1)).skor, 0.099, 1e-9);
    row('lab-skor-abstain', 'vendor t=1: gpt-5-thinking-mini −0,04', 0.22 - 0.26, -0.04, 1e-9);
    row('lab-skor-abstain', 'vendor t=1: o4-mini −0,51', 0.24 - 0.75, -0.51, 1e-9);
    row('lab-skor-abstain', 'titik silang t = 0,0408', (0.24 - 0.22) / (0.75 - 0.26), 0.0408, 1e-4);
    // Lab 2
    if (KAL) {
      const q1 = evalSeri('qwen05', 1), q2 = evalSeri('qwen05', 1.68), sb = evalSeri('smol', 1), si = evalSeri('smol-inst', 1), si10 = evalSeri('smol-inst', 10);
      row('lab-kalibrasi', 'Qwen T=1: akurasi 0,4600', q1.acc, 0.46, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1: rata-rata keyakinan 0,5337', q1.meanConf, 0.5337, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1: ECE 0,0926', q1.ece, 0.0926, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1: NLL 1,2584', q1.nll, 1.2584, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1: Brier 0,6739', q1.brier, 0.6739, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1,68: ECE 0,0419', q2.ece, 0.0419, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1,68: NLL 1,2104', q2.nll, 1.2104, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1,68: akurasi tetap 0,4600', q2.acc, 0.46, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1, 5 bin: ECE 0,0737', evalSeri('qwen05', 1, 5).ece, 0.0737, 1e-4);
      row('lab-kalibrasi', 'Qwen T=1, 15 bin: ECE 0,1261', evalSeri('qwen05', 1, 15).ece, 0.1261, 1e-4);
      row('lab-kalibrasi', 'Qwen T=4: ECE 0,1279 (kurang yakin)', evalSeri('qwen05', 4).ece, 0.1279, 1e-4);
      row('lab-kalibrasi', 'SmolLM2 base: ECE 0,0551', sb.ece, 0.0551, 1e-4);
      row('lab-kalibrasi', 'SmolLM2-Instruct: ECE 0,4662', si.ece, 0.4662, 1e-4);
      row('lab-kalibrasi', 'SmolLM2-Instruct: prediksi "A" 299', si.predCounts[0], 299, 0);
      row('lab-kalibrasi', 'SmolLM2-Instruct T=10: ECE 0,0311', si10.ece, 0.0311, 1e-4);
      const tf = SIM.calib.fitT(SERI.qwen05.logits, KUNCI, { idx: GENAP });
      row('lab-kalibrasi', 'Qwen T* (soal genap) = 1,64', tf, 1.64, 1e-9);
      row('lab-kalibrasi', 'Qwen ECE soal ganjil T=1: 0,1124', evalSeri('qwen05', 1, 10, GANJIL).ece, 0.1124, 1e-4);
      row('lab-kalibrasi', 'Qwen ECE soal ganjil T*=1,64: 0,0808', evalSeri('qwen05', 1.64, 10, GANJIL).ece, 0.0808, 1e-4);
    }
    // Lab 3
    const TV = { '0,0': [0.3333, 1], '0,0.5': [0.3333, 1], '0,1': [0.3333, 1], '0.5,0': [0.3333, 0.5], '0.5,0.5': [0.2499, 0.6665], '0.5,1': [0.2222, 0.75], '0.7,0': [0.3333, 0.3], '0.7,0.5': [0.1748, 0.2878], '0.7,1': [0.1412, 0.51], '0.9,0': [0.3333, 0.1], '0.9,0.5': [0.0642, 0.0373], '0.9,1': [0.0491, 0.19] };
    Object.entries(TV).forEach(([k, [risk, cov]]) => { const [tau, kap] = k.split(',').map(Number), e = rcCell(kap, tau); row('lab-risiko-cakupan-3d', `τ=${tau}, κ=${kap}: risiko ${risk}`, e.risk, risk, 1.5e-4); row('lab-risiko-cakupan-3d', `τ=${tau}, κ=${kap}: cakupan ${cov}`, e.coverage, cov, 1.5e-4); });
    const g = SIM.calib.grid({ G: 200, kappa: 0.5, tau: 0.7 }), f = rcCell(0.5, 0.7);
    row('lab-risiko-cakupan-3d', 'paritas dengan SIM.calib.grid (κ=0,5, τ=0,7): risiko', f.risk, g.risk, 1e-12);
    row('lab-risiko-cakupan-3d', 'paritas dengan SIM.calib.grid (κ=0,5, τ=0,7): cakupan', f.coverage, g.coverage, 0);
    [[0, 0], [5, 0.0237], [10, 0.081], [15, 0.2533], [20, 0.36]].forEach(([k, exp]) => row('lab-risiko-cakupan-3d', `cakupan maks risiko ≤ 0,10, κ=${k / 20}`, maxCov(k, 0.1).coverage, exp, 1e-4));
    // Lab 4
    const M = ngram(), V = M.V, P1 = (pr, w) => M.dist(pr.split(' ')).p[V.indexOf(w)], HB = (pr) => M.entropyBits(M.dist(pr.split(' ')).p);
    row('lab-di-luar-korpus', 'token korpus 142.615', M.N, 142615, 0);
    row('lab-di-luar-korpus', 'hewan budi adalah: P(anjing) 0,8847', P1('hewan budi adalah', 'anjing'), 0.8847, 1e-4);
    row('lab-di-luar-korpus', 'hewan budi adalah: entropi 0,9758 bit', HB('hewan budi adalah'), 0.9758, 1e-4);
    row('lab-di-luar-korpus', 'hewan rina adalah: P(anjing) 0,2315', P1('hewan rina adalah', 'anjing'), 0.2315, 1e-4);
    row('lab-di-luar-korpus', 'hewan rina adalah: entropi 3,8489 bit', HB('hewan rina adalah'), 3.8489, 1e-4);
    row('lab-di-luar-korpus', 'hewan rina adalah: hanya orde 2', M.dist('hewan rina adalah'.split(' ')).orders.join(','), '2', 0);
    row('lab-di-luar-korpus', 'hewan rina adalah: greedy "anjing ."', M.greedy('hewan rina adalah'.split(' ')).join(' '), 'anjing .', 0);
    row('lab-di-luar-korpus', 'rina tinggal di: P(sawah) 0,3683, orde 2,3', P1('rina tinggal di', 'sawah'), 0.3683, 1e-4);
    row('lab-di-luar-korpus', 'dewi tinggal di: P(dapur) 0,7076', P1('dewi tinggal di', 'dapur'), 0.7076, 1e-4);
    row('lab-di-luar-korpus', 'kucing rina berwarna: entropi 3,6207 bit', HB('kucing rina berwarna'), 3.6207, 1e-4);
    row('lab-di-luar-korpus', 'anjing budi berwarna: P(putih) 0,8678', P1('anjing budi berwarna', 'putih'), 0.8678, 1e-4);
    // Lab 5
    row('lab-semantic-entropy', 'A: SE 0,3251 nat', seOf([9, 1]), 0.3251, 1e-4);
    row('lab-semantic-entropy', 'A: SE 0,4690 bit', seOf([9, 1], 2), 0.469, 1e-4);
    row('lab-semantic-entropy', 'B: SE 1,5571 nat', seOf(initialClusters('B').map((x) => x.length)), 1.5571, 1e-4);
    row('lab-semantic-entropy', 'B: SE 2,2464 bit', seOf([3, 2, 2, 2, 1], 2), 2.2464, 1e-4);
    row('lab-semantic-entropy', 'C: SE 0 (salah konsisten)', seOf(initialClusters('C').map((x) => x.length)), 0, 1e-12);
    row('lab-semantic-entropy', 'D: naive entropy 1,2799 nat', naiveOf(SKEN.D.kartu.map((x) => x[0])), 1.2799, 1e-4);
    row('lab-semantic-entropy', 'A dengan satu kartu pindah {8,1,1}: 0,6390 nat', seOf([8, 1, 1]), 0.639, 1e-4);
    row('lab-semantic-entropy', 'batas atas ln 10 = 2,3026', seOf([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]), 2.3026, 1e-4);
    // Lab 6
    if (VEN) {
      const b1 = M30.banding('oai-astra-631-reported', 'vectara-gpt6-astra');
      row('lab-angka-vendor', 'aset: 25 baris', VEN.baris.length, 25, 0);
      row('lab-angka-vendor', 'Astra 3,4% vs Vectara 8,7%: memuat model, metrik, data, grader, pengukur', ['model', 'metrik', 'data', 'grader', 'evaluator'].every((k) => b1.includes(k)) ? 1 : 0, 1, 0);
      row('lab-angka-vendor', 'Astra vs Vectara: 8 kolom berbeda', b1.length, 8, 0);
      row('lab-angka-vendor', 'Opus 5.6 net vs Sonnet 5.6 net: sebanding', M30.banding('anth-opus56-net', 'anth-sonnet56-net'), 'sebanding', 0);
      row('lab-angka-vendor', 'MASK honesty vs lying: arah berbeda', M30.banding('anth-opus56-mask', 'anth-sonnet5-mask-lying').includes('arah') ? 1 : 0, 1, 0);
      row('lab-angka-vendor', 'Gemini 4 Argon: tidak ada angka resmi', M30.banding('google-gemini4-argon', 'vectara-gpt6-sol'), 'tidak ada angka resmi', 0);
      row('lab-angka-vendor', 'o3 SimpleQA dua card: penyebut, grader, setelan, versi', M30.banding('oai-o3-simpleqa-halu-gpt5card', 'oai-o3-simpleqa-halu-o3card').join(','), 'penyebut,grader,setelan,versi_eval', 0);
      row('lab-angka-vendor', 'baris dengan dirinya sendiri', M30.banding('vectara-opus55', 'vectara-opus55'), 'baris yang sama', 0);
    }
    return out;
  };
})();
