/* =========================================================================
   M40 · Evaluasi LLM — lab interaktif + VAI.m40.selftest
   hero-m40 · lab-kejenuhan · lab-kapabilitas-biaya-3d · lab-interval · lab-bias-juri · lab-arena
   Komputasi: SIM.ci, SIM.bt, SIM.rng (sim.js; paritas dengan Python di code/), aset benchmark-data dan
   leaderboard-snapshot (milik M40). Vektor uji: research/R40-evaluasi.md §7 + keluaran code/*.py.
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m40 = VAI.m40 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  /** angka gaya Indonesia dengan d desimal tetap; minus tipografis */
  const nf = (v, d = 2) => (Number.isFinite(v) ? Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–').replace(/^-/, '−');
  const ni = (v) => Math.round(v).toLocaleString('id-ID');
  const sg = (v, d = 2) => (v > 0 ? '+' : '') + nf(v, d);
  const sig = (z) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  const BULAN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'];
  const tgl = (s) => { const [y, m, d] = s.split('-').map(Number); return `${d} ${BULAN[m - 1]} ${y}`; };
  const DAY = 86400000, ms = (s) => Date.parse(s + 'T00:00:00Z');
  const yearsBetween = (a, b) => (ms(b) - ms(a)) / (365.25 * DAY);
  const decYear = (s) => 1970 + ms(s) / (365.25 * DAY);
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ELO = 400 / Math.LN10;                       // 173,7178 poin Elo per satuan θ

  /** tooltip mengambang di dalam .lab-stage (kanvas 2D) */
  const makeTip = (stage) => { const t = document.createElement('div'); t.className = 'm40-tip'; t.style.display = 'none'; stage.appendChild(t); return { show(html, x, y) { t.innerHTML = html; t.style.display = 'block'; const W = stage.clientWidth, tw = t.offsetWidth; t.style.left = Math.max(4, Math.min(W - tw - 4, x + 12)) + 'px'; t.style.top = (y + 14) + 'px'; }, hide() { t.style.display = 'none'; } }; };

  /* =====================================================================
     Fungsi inti (dipakai lab dan selftest)
     ===================================================================== */
  /** umur benchmark: titik running-max pertama dengan skor ternormalisasi ≥ ambang → {t, s, m, umur} | null */
  M.ageOf = (seri, thr) => {
    let best = -Infinity;
    for (const [t, s, m] of seri.titik) { best = Math.max(best, s); if ((best - seri.acak) / (seri.plafon - seri.acak) >= thr - 1e-12) return { t, s, m, umur: Math.max(0, yearsBetween(seri.rilis, t)) }; }
    return null;
  };
  M.norm = (seri, s) => (s - seri.acak) / (seri.plafon - seri.acak);
  /** garis depan Pareto: maksimalkan ECI, minimalkan harga campuran (hanya baris berharga) */
  M.dominates = (j, i) => j.eci >= i.eci && j.harga.campuran <= i.harga.campuran && (j.eci > i.eci || j.harga.campuran < i.harga.campuran);
  M.pareto = (rows) => { const pr = rows.filter((r) => r.harga); return pr.filter((i) => !pr.some((j) => j !== i && M.dominates(j, i))); };
  M.blend = (pin, pout) => (3 * pin + pout) / 4;

  /** model juri: P(pilih X) = σ(s·y + b·u + c), c = b_diri·k (R40 §2.7) */
  M.judge = {
    rate(q, s, b, c, mode) {
      let good, bad;
      if (mode === 'acak') { good = 0.5 * sig(s + b + c) + 0.5 * sig(s - b + c); bad = 0.5 * sig(-s + b + c) + 0.5 * sig(-s - b + c); }
      else if (mode === 'pertama') { good = sig(s + b + c); bad = sig(-s + b + c); }
      else if (mode === 'tukar') { const both = (sx) => { const a = sig(sx + b + c), d = sig(sx - b + c); return a * d + 0.5 * (a * (1 - d) + (1 - a) * d); }; good = both(s); bad = both(-s); }
      else return M.judge.panel(q, s, b, c);
      return q * good + (1 - q) * bad;
    },
    /** tiga juri (keluarga X: +c, keluarga Y: −c, netral: 0), masing-masing urutan acak; mayoritas */
    panel(q, s, b, c) {
      const px = (sx) => { const [a, d, e] = [c, -c, 0].map((cc) => 0.5 * sig(sx + b + cc) + 0.5 * sig(sx - b + cc)); return a * d * e + a * d * (1 - e) + a * (1 - d) * e + (1 - a) * d * e; };
      return q * px(s) + (1 - q) * px(-s);
    },
    /** Monte Carlo; mode acak memakai tepat 3 uniform per pasangan (sama dengan code/bias_juri.py) */
    mc(q, s, b, c, mode, M0, seed) {
      const r = SIM.rng(seed); let win = 0;
      for (let k = 0; k < M0; k++) {
        const y = r.uniform() < q ? 1 : -1;
        if (mode === 'acak') { const u = r.uniform() < 0.5 ? 1 : -1; win += r.uniform() < sig(s * y + b * u + c) ? 1 : 0; }
        else if (mode === 'pertama') win += r.uniform() < sig(s * y + b + c) ? 1 : 0;
        else if (mode === 'tukar') { const a = r.uniform() < sig(s * y + b + c), d = r.uniform() < sig(s * y - b + c); win += a && d ? 1 : !a && !d ? 0 : 0.5; }
        else { let v = 0; for (const cc of [c, -c, 0]) { const u = r.uniform() < 0.5 ? 1 : -1; v += r.uniform() < sig(s * y + b * u + cc) ? 1 : 0; } win += v >= 2 ? 1 : 0; }
      }
      return win / M0;
    },
  };

  /** kalkulator selisih (R40 §7.1); skor dalam proporsi, keluaran dalam proporsi */
  M.interval = ({ pA, pB, n, mode = 'terpisah', rho = 0.5, disc = 8, conf = 0.95, delta = 0.01 }) => {
    const out = { pA, pB, n, mode, conf };
    out.wald = [SIM.ci.wald(pA * n, n, conf), SIM.ci.wald(pB * n, n, conf)];
    out.wilson = [SIM.ci.wilson(pA * n, n, conf), SIM.ci.wilson(pB * n, n, conf)];
    out.base = SIM.ci.diff({ pA, pB, n, mode: 'terpisah', conf });
    const zz = (SIM.ci.z(conf) + SIM.normInv(0.8)) ** 2;
    if (mode === 'hitungan') {
      const D0 = Math.round((disc / 100) * n), Dl = Math.round(n * (pA - pB));
      let D = Math.max(Math.abs(Dl), D0); if ((D + Dl) % 2 !== 0) D += 1; D = Math.min(D, n - ((n - Math.abs(Dl)) % 2));
      out.b = (D + Dl) / 2; out.c = (D - Dl) / 2;
      out.diff = SIM.ci.diff({ n, mode: 'hitungan', b: out.b, c: out.c, conf });
      const varD = (out.b + out.c) / n - out.diff.d ** 2;
      out.nPerlu = varD > 0 ? Math.ceil((zz * varD) / (delta * delta)) : Infinity;
      out.varSel = varD;
    } else {
      out.diff = SIM.ci.diff({ pA, pB, n, mode, rho, conf });
      const r = mode === 'korelasi' ? rho : 0, p = Math.min(pA, pB);
      out.nPerlu = SIM.ci.nNeeded({ p, delta, rho: r, conf });
      out.varSel = pA * (1 - pA) + pB * (1 - pB) - 2 * r * Math.sqrt(pA * (1 - pA) * pB * (1 - pB));
    }
    out.mde = Math.sqrt(zz * out.varSel / n);
    out.zz = zz;
    return out;
  };

  /* =====================================================================
     Hero — dua interval yang tumpang-tindih menyempit saat n bertambah (SIM.ci.diff, tak berpasangan)
     ===================================================================== */
  VAI.lab('hero-m40', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Interval kepercayaan skor A 71,2 dan B 70,4 serta interval selisihnya, menyempit saat jumlah soal bertambah');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'dihitung di browser · CI 95% Wald, tak berpasangan'; el.appendChild(cap);
    const ctx = cv.getContext('2d'); let w = 300, h = 300, t0 = performance.now(), visible = true, raf = 0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = (n) => {
      const T = Plot.theme(), pA = 0.712, pB = 0.704, d = SIM.ci.diff({ pA, pB, n }), wa = SIM.ci.wald(pA * n, n), wb = SIM.ci.wald(pB * n, n);
      ctx.clearRect(0, 0, w, h);
      const L = 14, R = w - 14, narrow = w < 420;
      Plot.text(ctx, 'Model A 71,2 vs model B 70,4', L, 26, { theme: T, size: narrow ? 13 : 15, weight: 700, color: T.ink });
      Plot.text(ctx, `n = ${ni(n)} soal`, R, 26, { theme: T, size: narrow ? 13 : 15, weight: 700, color: T.accent, align: 'right', mono: true });
      // panel skor
      const short = h < 360, sx = Plot.scale(55, 85, L + 24, R - 8), y1 = short ? 54 : 64, y2 = short ? 82 : 96;
      ctx.strokeStyle = T.line; ctx.lineWidth = 1; [60, 65, 70, 75, 80].forEach((v) => { ctx.beginPath(); ctx.moveTo(sx(v), y1 - 16); ctx.lineTo(sx(v), y2 + 14); ctx.stroke(); Plot.text(ctx, String(v), sx(v), y2 + 28, { theme: T, size: 11, mono: true, align: 'center' }); });
      const bar = (lo, hi, p, y, col, lab) => { ctx.strokeStyle = col; ctx.lineWidth = 7; ctx.lineCap = 'round'; ctx.globalAlpha = 0.75; ctx.beginPath(); ctx.moveTo(sx(Math.max(55, lo * 100)), y); ctx.lineTo(sx(Math.min(85, hi * 100)), y); ctx.stroke(); ctx.globalAlpha = 1; Plot.dot(ctx, sx(p * 100), y, 5, T.panel, col); Plot.text(ctx, lab, L, y + 4, { theme: T, size: 12, weight: 700, color: col }); };
      bar(wa.lo, wa.hi, pA, y1, T.cyan, 'A'); bar(wb.lo, wb.hi, pB, y2, T.violet, 'B');
      // panel selisih
      const top = y2 + (short ? 40 : 50), dy = top + (short ? 34 : 40), M0 = 8, s2 = Plot.scale(-M0, M0, L + 24, R - 8);
      Plot.text(ctx, 'selisih A − B (poin), CI 95%', L, top, { theme: T, size: 12, color: T.ink2, weight: 650 });
      [-8, -4, 0, 4, 8].forEach((v) => { ctx.strokeStyle = v === 0 ? T.red : T.line; ctx.lineWidth = v === 0 ? 2 : 1; ctx.beginPath(); ctx.moveTo(s2(v), top + 14); ctx.lineTo(s2(v), dy + 18); ctx.stroke(); Plot.text(ctx, (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v), s2(v), dy + 32, { theme: T, size: 11, mono: true, align: 'center', color: v === 0 ? T.red : T.muted }); });
      const real = !d.containsZero, col = real ? T.green : T.orange;
      ctx.strokeStyle = col; ctx.lineWidth = 9; ctx.lineCap = 'round'; ctx.beginPath(); ctx.moveTo(s2(Math.max(-M0, d.lo * 100)), dy); ctx.lineTo(s2(Math.min(M0, d.hi * 100)), dy); ctx.stroke();
      Plot.dot(ctx, s2(d.d * 100), dy, 5, T.panel, col);
      const msg = real ? 'interval tidak memuat nol: selisih terdeteksi' : 'interval memuat nol: belum bisa dibedakan dari derau';
      const yy = dy + (short ? 50 : 58);
      if (yy < h - 36) Plot.text(ctx, `[${sg(d.lo * 100)}; ${sg(d.hi * 100)}] poin`, L, yy, { theme: T, size: 13, mono: true, weight: 700, color: col });
      if (yy + 20 < h - 36) Plot.text(ctx, Plot.fitText(ctx, [msg, real ? 'selisih terdeteksi' : 'masih derau'], w - 28, { size: 12.5, theme: T }), L, yy + 20, { theme: T, size: 12.5, color: T.ink2 });
      // skala n (log): titik saat CI selisih 0,8 poin mulai tidak memuat nol, n* = z²·(var A + var B)/0,008²
      const yb = yy + 64;
      if (yb < h - 34) {
        const nStar = (1.959963984540054 ** 2 * (pA * (1 - pA) + pB * (1 - pB))) / 0.008 ** 2, s3 = Plot.scale(2, 5, L + 24, R - 8);
        Plot.text(ctx, 'jumlah soal (skala log)', L, yb - 18, { theme: T, size: 12, color: T.ink2, weight: 650 });
        ctx.strokeStyle = T.line2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(s3(2), yb); ctx.lineTo(s3(5), yb); ctx.stroke();
        [[2, '100'], [3, '1.000'], [4, '10.000'], [5, '100.000']].forEach(([e, t]) => { ctx.strokeStyle = T.line2; ctx.beginPath(); ctx.moveTo(s3(e), yb - 4); ctx.lineTo(s3(e), yb + 4); ctx.stroke(); Plot.text(ctx, t, s3(e), yb + 17, { theme: T, size: 10.5, mono: true, align: e === 5 ? 'right' : e === 2 ? 'left' : 'center' }); });
        const xs = s3(Math.log10(nStar)); ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = T.green; ctx.beginPath(); ctx.moveTo(xs, yb - 12); ctx.lineTo(xs, yb + 6); ctx.stroke(); ctx.restore();
        Plot.text(ctx, `≈ ${ni(nStar)}`, xs, yb - 15, { theme: T, size: 10.5, mono: true, align: 'center', color: T.green });
        Plot.dot(ctx, s3(Math.log10(n)), yb, 5.5, T.accent, T.panel);
      }
    };
    const N0 = 500, loop = (now) => {
      raf = 0; if (!visible) return;
      const u = ((now - t0) / 14000) % 1, ph = u < 0.5 ? u * 2 : 2 - u * 2, n = Math.round(10 ** (2 + 3 * (0.5 - 0.5 * Math.cos(Math.PI * ph))));
      draw(n); raf = requestAnimationFrame(loop);
    };
    size();
    new ResizeObserver(() => { size(); if (reduced()) draw(N0); }).observe(el);
    window.addEventListener('vai:theme', () => { if (reduced()) draw(N0); });
    if (reduced()) draw(N0);
    else new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && !raf) raf = requestAnimationFrame(loop); }).observe(el);
  }, { eager: true });

  /* =====================================================================
     Lab — Umur sebuah benchmark (aset benchmark-data: Epoch AI, CC BY 4.0 + kutipan laporan teknis)
     ===================================================================== */
  const BD = () => VAI.assets['benchmark-data'];
  const SERI_COL = { hellaswag: 'yellow', mmlu: 'cyan', math5: 'violet', gsm8k: 'green', gpqa: 'accent', swebv: 'orange', otis: 'red', fm1: 'ink2', fm2: 'ink2' };
  VAI.lab('lab-kejenuhan', (el) => {
    const { c, r } = kit(el), A = BD();
    if (!A) throw new Error('aset benchmark-data tidak termuat');
    const DEF = ['hellaswag', 'mmlu', 'gsm8k', 'gpqa', 'swebv', 'otis'];
    const box = r('pilih');
    box.innerHTML = A.seri.map((s) => `<label class="m40-chip"><input type="checkbox" value="${s.id}"${DEF.includes(s.id) ? ' checked' : ''}><i class="m40-sw" style="--sw:var(--${SERI_COL[s.id] === 'ink2' ? 'ink-2' : SERI_COL[s.id]})${s.id === 'fm1' ? ';--dash:1' : ''}"></i>${esc(s.nama)} <small>${s.rilis.slice(0, 4)}</small></label>`).join('');
    const stage = el.querySelector('.lab-stage'), tip = makeTip(stage);
    let st = null, hits = [], P1 = null, P2 = null;
    const col = (T, id) => T[SERI_COL[id]];
    const draw1 = ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      hits = [];
      const narrow = w < 560, sel = A.seri.filter((s) => st.sel.includes(s.id));
      const lg = sel.map((s) => ({ label: s.nama.replace(' (versi 2025-02-28)', ' lama').replace(' Tier 1–3 v2', ' v2'), color: col(T, s.id), dash: s.id === 'fm1' ? [6, 3] : null }));
      const lrows = lg.length ? Plot.legendRows(ctx, lg, w - (narrow ? 52 : 62), T).length : 0;
      const a = Plot.area(w, h, { l: narrow ? 40 : 50, r: 12, t: 16 + 16 * lrows + (st.sumbu === 'tanggal' ? (narrow ? 27 : 16) : 4), b: 40 });
      const xOf = (s, t) => (st.sumbu === 'tanggal' ? decYear(t) : yearsBetween(s.rilis, t));
      let x0, x1;
      if (st.sumbu === 'tanggal') { x0 = 2019; x1 = 2027.05; }
      else { const xs = sel.flatMap((s) => s.titik.map((p) => xOf(s, p[0]))); x0 = Math.max(-3, Math.floor(Math.min(-0.5, ...xs) * 2) / 2); x1 = Math.max(1, Math.ceil((Math.max(1, ...xs) + 0.2) * 2) / 2); }
      const y0 = st.norm ? -0.05 : 0, y1v = st.norm ? 1.08 : 1.02;
      const { sx, sy } = Plot.axes(ctx, a, { x: [x0, x1], y: [y0, y1v], theme: T, xlabel: st.sumbu === 'tanggal' ? 'tanggal rilis model' : 'tahun sejak benchmark dirilis', ylabel: st.norm ? 'skor ternormalisasi' : 'skor teratas', xfmt: (v) => (st.sumbu === 'tanggal' ? String(Math.round(v)) : Plot.fmt(v)), yticks: st.norm ? [0, 0.2, 0.4, 0.6, 0.8, 1] : undefined, xthin: true });
      if (st.sumbu !== 'tanggal') { ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = T.ink2; ctx.beginPath(); ctx.moveTo(sx(0), a.y0); ctx.lineTo(sx(0), a.y1); ctx.stroke(); ctx.restore(); Plot.text(ctx, 'rilis', sx(0) + 4, a.y0 + 12, { theme: T, size: 11, color: T.ink2 }); }
      if (st.norm) { ctx.save(); ctx.setLineDash([6, 4]); ctx.strokeStyle = T.accent; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(a.x0, sy(st.thr)); ctx.lineTo(a.x1, sy(st.thr)); ctx.stroke(); ctx.restore(); Plot.text(ctx, `ambang ${Math.round(st.thr * 100)}%`, a.x0 + 6, sy(st.thr) - 6, { theme: T, size: 11, color: T.accent }); }
      if (st.sumbu === 'tanggal') { let lastX = -99, lift = 0; A.peristiwa.forEach((e, k) => { const x = sx(decYear(e.tanggal)); ctx.save(); ctx.setLineDash([2, 4]); ctx.strokeStyle = T.muted; ctx.beginPath(); ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y1); ctx.stroke(); ctx.restore(); lift = x - lastX < 13 ? (lift ? 0 : 1) : 0; const tx = x + (lift && !narrow ? 7 : 0), ty = a.y0 - 5 - (lift && narrow ? 11 : 0); Plot.text(ctx, String(k + 1), tx, ty, { theme: T, size: 10.5, align: lift && !narrow ? 'left' : 'center', mono: true, color: T.muted }); lastX = x; hits.push({ x: tx, y: ty - 1, html: `<b>${k + 1}. ${esc(e.teks)}</b><br>${tgl(e.tanggal)}${e.tanggal_kira ? ' (bulan saja)' : ''}` }); }); }
      const dEnd = A.meta.tanggal_data;
      sel.forEach((s) => {
        const C = col(T, s.id), yv = (v) => (st.norm ? M.norm(s, v) : v), pts = s.titik, xs = pts.map((p) => xOf(s, p[0])), ys = pts.map((p) => yv(p[1]));
        if (!st.norm && st.plafon) { ctx.save(); ctx.globalAlpha = 0.55; ctx.setLineDash([2, 4]); ctx.strokeStyle = C; [s.acak, s.plafon].forEach((v) => { ctx.beginPath(); ctx.moveTo(sx(xOf(s, s.rilis)), sy(v)); ctx.lineTo(a.x1, sy(v)); ctx.stroke(); }); ctx.restore(); }
        let best = -Infinity; const bx = [], by = [];
        xs.forEach((x, i) => { best = Math.max(best, ys[i]); bx.push(x); by.push(best); });
        bx.push(xOf(s, dEnd)); by.push(best);
        Plot.line(ctx, bx.slice(0, -1), by.slice(0, -1), sx, sy, { color: C, width: 2.2, step: true, clip: a, dash: s.id === 'fm1' ? [7, 4] : null });
        Plot.line(ctx, bx.slice(-2), by.slice(-2), sx, sy, { color: C, width: 1.3, dash: [2, 3], alpha: 0.8, clip: a });
        pts.forEach((p, i) => { const X = sx(xs[i]), Y = sy(ys[i]); if (X < a.x0 - 1 || X > a.x1 + 1) return; Plot.dot(ctx, X, Y, 2.6, C); hits.push({ x: X, y: Y, html: `<b>${esc(s.nama)}</b><br>${esc(p[2])}<br>skor ${nf(p[1], 4)}${st.norm ? ` · ternormalisasi ${nf(M.norm(s, p[1]), 3)}` : ''}<br>rilis model ${tgl(p[0])}<br><span class="m40-dim">sumber: ${esc(A.sumber[p[3]].nama)}</span>` }); });
        const ag = M.ageOf(s, st.thr); if (ag && st.norm) { const X = sx(xOf(s, ag.t)), Y = sy(M.norm(s, ag.s)); if (X >= a.x0 && X <= a.x1) { ctx.strokeStyle = C; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X, Y, 6.5, 0, 2 * Math.PI); ctx.stroke(); } }
      });
      if (lg.length) Plot.legendWrap(ctx, lg, a.x0, 14, w - (narrow ? 52 : 62), T);
    };
    const draw2 = ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const rows = A.seri.map((s) => ({ s, ag: M.ageOf(s, st.thr) }));
      const lw = w < 560 ? 112 : 170, a = { x0: lw, x1: w - 56, y0: 26, y1: h - 22 }, mx = 4.2, rh = (a.y1 - a.y0) / rows.length;
      Plot.text(ctx, Plot.fitText(ctx, [`umur sampai ambang ${Math.round(st.thr * 100)}% (tahun), urut menurut tahun rilis benchmark`, `umur sampai ambang ${Math.round(st.thr * 100)}% (tahun)`], w - 16, { size: 12, weight: 650, theme: T }), 8, 15, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const sx = Plot.scale(0, mx, a.x0, a.x1);
      [0, 1, 2, 3, 4].forEach((v) => { ctx.strokeStyle = T.line; ctx.beginPath(); ctx.moveTo(sx(v), a.y0); ctx.lineTo(sx(v), a.y1); ctx.stroke(); Plot.text(ctx, String(v), sx(v), a.y1 + 14, { theme: T, size: 10.5, align: 'center', mono: true }); });
      rows.forEach(({ s, ag }, i) => {
        const y = a.y0 + i * rh, on = st.sel.includes(s.id), C = col(T, s.id), name = w < 560 ? s.nama.replace(' (versi 2025-02-28)', ' lama').replace('FrontierMath Tier 1–3 v2', 'FrontierMath v2').replace('SWE-bench Verified', 'SWE-bench V.') : s.nama;
        Plot.text(ctx, Plot.fitText(ctx, [`${name} (${s.rilis.slice(0, 4)})`, name], lw - 8, { size: 11, theme: T }), lw - 6, y + rh / 2 + 4, { theme: T, size: 11, align: 'right', color: on ? T.ink : T.muted });
        if (ag) { ctx.globalAlpha = on ? 0.9 : 0.25; ctx.fillStyle = C; Plot.rrect(ctx, sx(0), y + rh * 0.18, Math.max(2, sx(Math.min(mx, ag.umur)) - sx(0)), rh * 0.64, 3); ctx.fill(); ctx.globalAlpha = 1; Plot.text(ctx, ag.umur < 0.005 ? '0 (sudah lewat)' : nf(ag.umur, 2), sx(Math.min(mx, ag.umur)) + 5, y + rh / 2 + 4, { theme: T, size: 11, mono: true, color: on ? T.ink2 : T.muted }); }
        else Plot.text(ctx, 'belum', sx(0) + 5, y + rh / 2 + 4, { theme: T, size: 11, color: on ? T.ink2 : T.muted });
      });
    };
    P1 = Plot.mount(r('main'), draw1, { height: 360 });
    P2 = Plot.mount(r('bars'), draw2, { height: 250 });
    const cv = r('main');
    cv.addEventListener('mousemove', (e) => { const p = P1.pos(e); let best = null, bd = 144; hits.forEach((hh) => { const d = (hh.x - p.x) ** 2 + (hh.y - p.y) ** 2; if (d < bd) { bd = d; best = hh; } }); if (best) tip.show(best.html, p.x, p.y + cv.offsetTop); else tip.hide(); });
    cv.addEventListener('mouseleave', () => tip.hide());
    const compute = () => {
      const sel = Array.from(box.querySelectorAll('input:checked')).map((i) => i.value);
      st = { sel, sumbu: c('sumbu').dataset.value || 'tanggal', norm: c('norm').checked, thr: +(c('thr').dataset.value || 0.8), plafon: c('plafon').checked };
      c('plafon').closest('label').style.display = st.norm ? 'none' : '';
      P1.redraw(); P2.redraw();
      const ages = A.seri.map((s) => ({ s, ag: M.ageOf(s, st.thr) }));
      const sAges = ages.filter((x) => sel.includes(x.s.id));
      const done = sAges.filter((x) => x.ag && x.ag.umur > 0.005);
      const fast = done.length ? done.reduce((p, q) => (q.ag.umur < p.ag.umur ? q : p)) : null, slow = done.length ? done.reduce((p, q) => (q.ag.umur > p.ag.umur ? q : p)) : null;
      const med = (arr) => { const v = arr.map((x) => x.ag.umur).sort((p, q) => p - q); return v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : NaN; };
      const old = ages.filter((x) => x.ag && +x.s.rilis.slice(0, 4) <= 2021), neu = ages.filter((x) => x.ag && +x.s.rilis.slice(0, 4) >= 2023 && x.ag.umur > 0.005);
      const belum = ages.filter((x) => !x.ag).map((x) => x.s.nama);
      r('out').innerHTML = (fast ? stat(`${nf(fast.ag.umur, 2)} th`, `tercepat: ${esc(fast.s.nama)}`, 'acc') : '') + (slow ? stat(`${nf(slow.ag.umur, 2)} th`, `terlama: ${esc(slow.s.nama)}`) : '') +
        stat(`${nf(med(old), 2)} → ${nf(med(neu), 2)} th`, 'median umur: benchmark rilis ≤ 2021 → rilis ≥ 2023', 'cyan') + stat(belum.length ? esc(belum.join(', ')) : 'semua', belum.length ? `belum mencapai ${Math.round(st.thr * 100)}%` : `sudah mencapai ${Math.round(st.thr * 100)}%`);
    };
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 3D — Kapabilitas × Biaya × Waktu (aset leaderboard-snapshot: ECI Epoch CC BY 4.0 + harga resmi)
     ===================================================================== */
  const KEL_COL = { 'Closed weights': '--violet', 'Open weights': '--green', Other: '--yellow' };
  const KEL_ID = { 'Closed weights': 'bobot tertutup', 'Open weights': 'bobot terbuka', Other: 'lainnya (akses terbatas/tak diketahui)' };
  const SHORT = { 'Claude Opus 5.6': 'Opus 5.6', 'Gemini 4 Neon': 'Neon', 'GPT-6.2 Sol': 'Sol', 'GPT-6.1 Terra': 'Terra', 'Claude Haiku 5.5': 'Haiku 5.5', 'GPT-6.3 Astra': 'Astra', 'GPT-Ada': 'GPT-Ada', 'Kimi K3.1 Pro': 'Kimi K3.1 Pro', 'GPT-6 Luna': 'Luna' };
  VAI.lab('lab-kapabilitas-biaya-3d', (el) => {
    const { c, r } = kit(el), S = VAI.assets['leaderboard-snapshot'];
    if (!S) throw new Error('aset leaderboard-snapshot tidak termuat');
    const rows = S.eci.model, priced = rows.filter((x) => x.harga), snapNo = rows.filter((x) => x.snapshot && !x.harga), hist = rows.filter((x) => !x.snapshot);
    const front = M.pareto(rows), frontSet = new Set(front.map((x) => x.model));
    const NARROW = el.clientWidth < 560;
    const v = V3.create(el.querySelector('.v3-host'), { height: NARROW ? 400 : 560, grid: false, camera: [5, 4, 9], help: NARROW ? 'Seret: putar · Ketuk titik: kartu' : 'Seret: putar · Scroll: zoom · Klik titik: kartu model' });
    if (!v) return;
    const YT = 4.5, YN = -0.9, ZH = 2.4, Y = (p) => ((Math.log10(p) + 1) / (Math.log10(20) + 1)) * YT;
    const usd = (p) => '$' + nf(p, Math.abs(p * 100 - Math.round(p * 100)) < 1e-9 ? 2 : 4);
    const LOFF = { 'Claude Opus 5.6': -0.4, 'Gemini 4 Neon': -0.4, 'GPT-6.2 Sol': 0.36, 'GPT-6.1 Terra': -0.4, 'Claude Haiku 5.5': 0.36, 'GPT-6 Luna': -0.4, 'GPT-6.3 Astra': 0.38, 'GPT-Ada': 0.34, 'Kimi K3.1 Pro': 0.34 };
    const tipOf = (x) => `<b>${esc(x.model)}</b><br>ECI ${nf(x.eci, 2)}${x.ci ? ` [${nf(x.ci[0], 2)}; ${nf(x.ci[1], 2)}]` : ' (jangkar skala)'}<br>${x.harga ? `harga campuran ${usd(x.harga.campuran)} / 1 jt token` : 'tanpa harga di aset'}<br>rilis ${tgl(x.rilis)}`;
    const show = (x) => {
      const dom = x.harga && !frontSet.has(x.model) ? priced.filter((o) => o !== x && M.dominates(o, x)).sort((p, q) => q.eci - p.eci)[0] : null;
      let html = `<h4>${esc(x.model)}</h4><table><tr><td>organisasi</td><td>${esc(x.org)}</td></tr><tr><td>ECI [CI 95%]</td><td><code>${nf(x.eci, 2)}</code>${x.ci ? ` [${nf(x.ci[0], 2)}; ${nf(x.ci[1], 2)}]` : ' jangkar skala'}</td></tr><tr><td>rilis</td><td>${tgl(x.rilis)}</td></tr><tr><td>akses</td><td>${esc(x.akses)} (${esc(KEL_ID[x.kelompok] || x.kelompok)})</td></tr>`;
      if (x.harga) html += `<tr><td>harga /1 jt token</td><td>$${nf(x.harga.in, 2)} input · $${nf(x.harga.out, 2)} output</td></tr><tr><td>harga campuran 3:1</td><td><code>${usd(x.harga.campuran)}</code></td></tr><tr><td>garis depan</td><td>${frontSet.has(x.model) ? '<b>ya</b>' : `tidak: didominasi ${esc(dom ? dom.model : '–')}`}</td></tr>`;
      else html += '<tr><td>harga</td><td>tidak ada di aset (belum diverifikasi di halaman vendor)</td></tr>';
      html += '</table>';
      if (x.harga && x.harga.catatan) html += `<p class="small muted mb0">Catatan harga: ${esc(x.harga.catatan)}</p>`;
      if (x.catatan) html += `<p class="small muted mb0">${esc(x.catatan)}</p>`;
      if (x.harga) html += `<p class="small muted mb0">Sumber harga: <a href="${esc(x.harga.url)}" rel="noopener">${esc(x.harga.url.replace(/^https:\/\//, '').split('/')[0])}</a>, 24 Des 2026</p>`;
      r('info').innerHTML = html;
    };
    let ctx3 = null;
    const build = () => {
      v.clear();
      const H = c('hist').checked, e0 = H ? 40 : 150, e1 = 180, t0 = H ? Date.UTC(2023, 0, 1) : Date.UTC(2026, 7, 1), t1 = Date.UTC(2027, 0, 1);
      const X = (e) => -4 + (8 * (e - e0)) / (e1 - e0), Z = (d) => -ZH + (2 * ZH * (ms(d) - t0)) / (t1 - t0), pos = (x) => [X(x.eci), x.harga ? Y(x.harga.campuran) : YN, Z(x.rilis)];
      const ax = (p, q) => v.line([p, q], { color: '--line-2', opacity: 0.95 }), zb = -ZH - 0.2;
      ax([-4.3, 0, zb], [4.3, 0, zb]); ax([-4.3, 0, zb], [-4.3, YT + 0.15, zb]); ax([-4.3, YN, zb], [-4.3, YN, ZH + 0.2]);
      (H ? [60, 100, 140, 180] : [150, 160, 170, 180]).forEach((e) => { ax([X(e), 0, zb], [X(e), 0, zb + 0.15]); v.label(String(e), [X(e), -0.26, zb - 0.1], { cls: 'plain small' }); });
      [[0.1, '$0,10'], [1, '$1'], [10, '$10']].forEach(([p, t]) => { ax([-4.3, Y(p), zb], [-4.15, Y(p), zb]); v.label(t, [-4.8, Y(p), zb], { cls: 'plain small' }); });
      (H ? [['2023-01-01', '2023'], ['2024-01-01', '2024'], ['2025-01-01', '2025'], ['2026-01-01', '2026'], ['2027-01-01', '2027']] : [['2026-08-01', 'Agu 2026'], ['2026-10-01', 'Okt'], ['2026-12-01', 'Des']]).forEach(([d, t]) => { const z = Z(d); ax([-4.3, YN, z], [-4.15, YN, z]); v.label(t, [-4.95, YN, z], { cls: 'plain small' }); });
      v.label('ECI (kapabilitas) →', [H ? 2.9 : 2.3, -0.66, zb - 0.1], { cls: 'plain small' });
      v.label('harga campuran (log)', [-4.3, YT + 0.45, zb], { cls: 'plain small' });
      v.label('tanggal rilis ↓', [-3.9, YN - 0.38, ZH], { cls: 'plain small' });
      v.label('bidang "tanpa harga"', [0.9, YN + 0.22, ZH - 0.15], { cls: 'plain small' });
      v.box({ size: [8.6, 0.01, 2 * ZH + 0.4], pos: [0, YN - 0.02, 0], color: '--line', opacity: 0.22, edges: true, edgeOpacity: 0.35 });
      const gHist = v.group(), gSnap = v.group(), gNo = v.group(), gCI = v.group();
      const mk = (arr, g, o) => v.spheres(arr.map((x) => ({ pos: pos(x), color: o.color ? o.color(x) : KEL_COL[x.kelompok] || '--muted', r: o.r(x), tip: tipOf(x) })), { parent: g, opacity: o.opacity, onClick: (i) => show(arr[i]) });
      if (H) mk(hist, gHist, { r: () => 0.05, color: () => '--muted', opacity: 0.7 });
      mk(priced, gSnap, { r: (x) => (frontSet.has(x.model) ? 0.17 : 0.12) });
      mk(snapNo, gNo, { r: () => 0.11, opacity: 0.75 });
      v.tube(front.slice().sort((p, q) => p.harga.campuran - q.harga.campuran).map(pos), { radius: 0.03, color: '--accent', parent: gSnap });
      // garis tegak tipis dari titik berharga ke bidang bawah membantu membaca kedalaman
      priced.forEach((x) => { const p = pos(x); v.line([p, [p[0], YN, p[2]]], { color: '--line-2', opacity: 0.5, parent: gSnap }); });
      rows.filter((x) => x.snapshot && x.ci).forEach((x) => { const p = pos(x); v.line([[X(Math.max(e0, x.ci[0])), p[1], p[2]], [X(x.ci[1]), p[1], p[2]]], { color: KEL_COL[x.kelompok] || '--muted', parent: gCI }); });
      gCI.visible = c('ci').checked; gNo.visible = c('nopr').checked;
      Object.keys(SHORT).forEach((name) => { const x = rows.find((o) => o.model === name && o.snapshot); if (!x) return; if (!x.harga && !gNo.visible) return; if ((NARROW || H) && !['Claude Opus 5.6', 'Claude Haiku 5.5', 'GPT-6.3 Astra', 'GPT-Ada'].includes(name)) return; const p = pos(x); v.label(SHORT[name], [p[0], p[1] + (LOFF[name] || 0.32), p[2]], { cls: 'small' }); });
      ctx3 = { H, gNo, gCI };
    };
    const views = { '3d': NARROW ? [0.18, 0.28, 1] : [0.34, 0.3, 0.9], harga: [0, 0.0001, 1], waktu: [0, 1, 0.02], hw: [-1, 0.0001, 0.0001] };
    const setView = () => { v.fit(null, 1.06, views[c('view').dataset.value || '3d']); };
    const apply = () => {
      const nShow = priced.length + (c('nopr').checked ? snapNo.length : 0) + (c('hist').checked ? hist.length : 0);
      const topAll = rows.reduce((p, q) => (q.eci > p.eci ? q : p)), cheap = front.slice().sort((p, q) => p.harga.campuran - q.harga.campuran)[0], best = front.slice().sort((p, q) => q.eci - p.eci)[0];
      r('out').innerHTML = stat(ni(nShow), 'titik tampil (13 berharga)', 'cyan') + stat(`${front.length} model`, 'garis depan Pareto (ECI ↑, harga ↓)', 'acc') +
        stat(`${esc(SHORT[best.model] || best.model)} · ${nf(best.eci, 2)}`, `ECI tertinggi di antara model berharga (${usd(best.harga.campuran)})`) + stat(`${esc(topAll.model)} · ${nf(topAll.eci, 2)}`, 'ECI tertinggi semua model (akses terbatas, tanpa harga)') +
        stat(usd(cheap.harga.campuran), `termurah di garis depan: ${esc(cheap.model)}`, 'good');
    };
    el.addEventListener('change', (e) => {
      if (e.target.closest('[data-c=view]')) { setView(); return; }
      if (e.target === c('hist') || e.target === c('nopr')) { build(); setView(); }
      else if (e.target === c('ci')) ctx3.gCI.visible = c('ci').checked;
      apply();
    });
    build(); apply(); setView();
    show(rows.find((x) => x.model === 'GPT-6.3 Astra' && x.snapshot));
  });

  /* =====================================================================
     Lab — Apakah selisih ini nyata? (SIM.ci: Wald, Wilson, selisih terpisah/korelasi/hitungan, McNemar, n perlu)
     ===================================================================== */
  const NLIST = [10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 198, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 15000, 20000, 25000, 30000, 40000, 50000, 60000, 80000, 100000];
  M.NLIST = NLIST;
  VAI.lab('lab-interval', (el) => {
    const { c, r } = kit(el); let st = null, P1 = null, P2 = null;
    const pct = (x) => nf(x * 100, 2);
    const draw1 = ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const R = st.res, lw = w < 520 ? 74 : 98, L = 8, a1 = { x0: lw, x1: w - 14 };
      const lo = Math.min(R.wald[0].lo, R.wald[1].lo, R.wilson[0].lo, R.wilson[1].lo), hi = Math.max(R.wald[0].hi, R.wald[1].hi, R.wilson[0].hi, R.wilson[1].hi), pad = Math.max(0.005, (hi - lo) * 0.08);
      const sx = Plot.scale(Math.max(0, lo - pad) * 100, Math.min(1, hi + pad) * 100, a1.x0, a1.x1);
      Plot.text(ctx, Plot.fitText(ctx, [`Skor tunggal, CI ${Math.round(st.conf * 100)}%: batang = Wald, kurung tipis = Wilson`, `Skor tunggal, CI ${Math.round(st.conf * 100)}% (batang Wald, kurung Wilson)`, `Skor tunggal, CI ${Math.round(st.conf * 100)}%`], w - 16, { size: 12, weight: 650, theme: T }), L, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const ticks = Plot.ticks(sx.d[0], sx.d[1], Math.max(3, Math.floor((a1.x1 - a1.x0) / 80)));
      ticks.forEach((v) => { ctx.strokeStyle = T.line; ctx.beginPath(); ctx.moveTo(sx(v), 26); ctx.lineTo(sx(v), 96); ctx.stroke(); Plot.text(ctx, Plot.fmt(v), sx(v), 110, { theme: T, size: 10.5, mono: true, align: 'center' }); });
      [[0, 'A', T.cyan, 46], [1, 'B', T.violet, 80]].forEach(([k, n, C, y]) => {
        const wd = R.wald[k], wl = R.wilson[k], p = k ? st.pB : st.pA;
        Plot.text(ctx, `${n} ${pct(p)}`, L, y + 4, { theme: T, size: 12, weight: 700, color: C, mono: true });
        ctx.strokeStyle = C; ctx.lineWidth = 8; ctx.lineCap = 'butt'; ctx.globalAlpha = 0.7; ctx.beginPath(); ctx.moveTo(sx(Math.max(0, wd.lo) * 100), y); ctx.lineTo(sx(Math.min(1, wd.hi) * 100), y); ctx.stroke(); ctx.globalAlpha = 1;
        ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(sx(wl.lo * 100), y + 8); ctx.lineTo(sx(wl.lo * 100), y + 11); ctx.lineTo(sx(wl.hi * 100), y + 11); ctx.lineTo(sx(wl.hi * 100), y + 8); ctx.stroke();
        Plot.dot(ctx, sx(p * 100), y, 4.5, T.panel, C);
      });
      // panel selisih
      const top = 132, a2 = { x0: lw, x1: w - 14 }, D = R.diff, B = R.base, m = Math.max(Math.abs(D.lo), Math.abs(D.hi), Math.abs(B.lo), Math.abs(B.hi), 0.002) * 100 * 1.15;
      const s2 = Plot.scale(-m, m, a2.x0, a2.x1);
      Plot.text(ctx, `Selisih A − B (poin), CI ${Math.round(st.conf * 100)}%`, L, top, { theme: T, size: 12, weight: 650, color: T.ink2 });
      Plot.ticks(-m, m, Math.max(3, Math.floor((a2.x1 - a2.x0) / 70))).forEach((v) => { ctx.strokeStyle = T.line; ctx.beginPath(); ctx.moveTo(s2(v), top + 10); ctx.lineTo(s2(v), top + 82); ctx.stroke(); Plot.text(ctx, (v > 0 ? '+' : '') + Plot.fmt(v), s2(v), top + 96, { theme: T, size: 10.5, mono: true, align: 'center' }); });
      ctx.strokeStyle = T.red; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(s2(0), top + 8); ctx.lineTo(s2(0), top + 84); ctx.stroke();
      const rowD = (dd, y, C, lab, dash) => { Plot.text(ctx, lab, L, y + 4, { theme: T, size: 11.5, color: T.ink2 }); ctx.save(); ctx.strokeStyle = C; ctx.lineWidth = dash ? 2 : 8; if (dash) ctx.setLineDash([5, 4]); ctx.globalAlpha = dash ? 0.85 : 0.8; ctx.beginPath(); ctx.moveTo(s2(dd.lo * 100), y); ctx.lineTo(s2(dd.hi * 100), y); ctx.stroke(); ctx.restore(); Plot.dot(ctx, s2(dd.d * 100), y, dash ? 3 : 4.5, T.panel, C); };
      const real = !D.containsZero;
      if (st.mode !== 'terpisah') rowD(B, top + 30, T.muted, 'terpisah', true);
      rowD(D, top + (st.mode !== 'terpisah' ? 62 : 46), real ? T.green : T.orange, st.mode === 'terpisah' ? 'terpisah' : st.mode === 'korelasi' ? `ρ = ${nf(st.rho, 2)}` : `b ${R.b}, c ${R.c}`, false);
    };
    const draw2 = ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 56, r: 14, t: 28, b: 38 }), R = st.res, ds = [], yA = [], yB = [];
      const zz = R.zz, p = Math.min(st.pA, st.pB);
      const vSep = (d) => p * (1 - p) + (p + d) * (1 - p - d), vPair = (d) => (st.mode === 'hitungan' ? R.varSel : st.mode === 'korelasi' ? vSep(d) - 2 * st.rho * Math.sqrt(p * (1 - p) * (p + d) * (1 - p - d)) : null);
      for (let k = 0; k <= 60; k++) { const dp = 0.5 + (9.5 * k) / 60, d = dp / 100; ds.push(dp); yA.push((zz * vSep(d)) / (d * d)); const vp = vPair(d); yB.push(vp == null ? null : (zz * Math.max(vp, 1e-9)) / (d * d)); }
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.5, 10], y: [10, 1e6], ylog: true, theme: T, xlabel: 'selisih yang ingin dideteksi δ (poin)', ylabel: 'n soal', xticks: [1, 2, 4, 6, 8, 10] });
      Plot.line(ctx, ds, yA, sx, sy, { color: T.ink2, width: 2, clip: a });
      if (yB[0] != null) Plot.line(ctx, ds, yB, sx, sy, { color: T.accent, width: 2.2, clip: a });
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = T.cyan; ctx.beginPath(); ctx.moveTo(a.x0, sy(st.n)); ctx.lineTo(a.x1, sy(st.n)); ctx.stroke(); ctx.restore();
      Plot.text(ctx, `n kamu = ${ni(st.n)}`, a.x1 - 4, sy(st.n) - 5, { theme: T, size: 11, align: 'right', color: T.cyan });
      const dx = sx(st.delta * 100); ctx.save(); ctx.setLineDash([2, 3]); ctx.strokeStyle = T.accent; ctx.beginPath(); ctx.moveTo(dx, a.y0); ctx.lineTo(dx, a.y1); ctx.stroke(); ctx.restore();
      const mdeP = R.mde * 100; if (mdeP >= 0.5 && mdeP <= 10) { Plot.dot(ctx, sx(mdeP), sy(st.n), 5, T.cyan, T.panel); Plot.text(ctx, `MDE ${nf(mdeP, 2)}`, sx(mdeP) + (mdeP > 7 ? -8 : 8), sy(st.n) + 16, { theme: T, size: 11, color: T.cyan, align: mdeP > 7 ? 'right' : 'left', mono: true }); }
      Plot.legendWrap(ctx, [{ label: 'terpisah', color: T.ink2 }].concat(yB[0] != null ? [{ label: st.mode === 'hitungan' ? 'berpasangan (diskordan sama)' : `berpasangan ρ = ${nf(st.rho, 2)}`, color: T.accent }] : []), a.x0, 14, a.w, T);
    };
    P1 = Plot.mount(r('ci'), draw1, { height: 250 });
    P2 = Plot.mount(r('n'), draw2, { height: 230 });
    const compute = () => {
      const mode = c('mode').dataset.value || 'terpisah', conf = +(c('conf').dataset.value || 0.95);
      st = { pA: +c('pA').value / 100, pB: +c('pB').value / 100, n: NLIST[+c('nIdx').value], mode, rho: +c('rho').value, disc: +c('disc').value, conf, delta: +c('delta').value / 100 };
      st.res = M.interval(st);
      c('nIdx').closest('.ctrl').querySelector('output').textContent = ni(st.n);
      c('rho').closest('.ctrl').style.display = mode === 'korelasi' ? '' : 'none';
      c('disc').closest('.ctrl').style.display = mode === 'hitungan' ? '' : 'none';
      const R = st.res, D = R.diff, real = !D.containsZero, cf = Math.round(conf * 100);
      P1.redraw(); P2.redraw();
      const pTxt = mode === 'hitungan' ? stat(nf(D.pMcNemar, 3), `p McNemar eksak (b ${R.b}, c ${R.c})`) : stat(nf(D.p, 3), `p (z = ${nf(D.z, 3)})`);
      r('out').innerHTML = stat(`${sg(D.d * 100)} poin`, 'selisih A − B', real ? 'good' : '') + stat(nf(D.se, 5), 'galat baku selisih', 'cyan') + stat(`[${sg(D.lo * 100)}; ${sg(D.hi * 100)}]`, `CI ${cf}% selisih (poin)`, real ? 'good' : 'bad') + pTxt +
        stat(Number.isFinite(R.nPerlu) ? ni(R.nPerlu) : '–', `soal per model untuk δ = ${nf(st.delta * 100, 1)} poin (power 80%)`, 'acc') + stat(`${nf(R.mde * 100, 2)} poin`, `MDE pada n = ${ni(st.n)}`);
      const warn = st.n < 30 ? '<p class="m40-warn">n &lt; 30: pendekatan normal (CLT) tidak bisa dipercaya untuk benchmark sekecil ini (Bowyer dkk. 2025). Baca kurung Wilson, bukan batang Wald.</p>' : st.n < 100 || [st.pA, st.pB].some((p) => p <= 0 || p >= 1) ? '<p class="m40-warn">n &lt; 100 atau skor 0%/100%: interval Wald terlalu sempit; pakai Wilson.</p>' : '';
      const nNeed = Number.isFinite(R.nPerlu) ? ni(R.nPerlu) : 'tak hingga';
      const disc0 = mode === 'hitungan' && R.b + R.c === 0 ? ' Tidak ada soal diskordan: kedua model menjawab sama persis.' : '';
      const ambang = mode === 'hitungan' && real !== (D.pMcNemar < 1 - conf) ? `<p class="m40-warn">Tepat di ambang: interval normal dan p McNemar eksak (${nf(D.pMcNemar, 3)}) memberi putusan yang berbeda. Perlakukan sebagai belum pasti, lalu tambah soalnya.</p>` : '';
      r('verdict').className = 'm40-verdict ' + (real ? 'nyata' : 'derau');
      r('verdict').innerHTML = (real ? `<b>Selisih kemungkinan nyata pada tingkat ${cf}% untuk benchmark ini dan harness ini.</b> Interval selisih [${sg(D.lo * 100)}; ${sg(D.hi * 100)}] poin tidak memuat nol. Ini bukan bukti bahwa A lebih baik untuk aplikasimu.`
        : `<b>Belum bisa dibedakan dari derau:</b> interval selisih [${sg(D.lo * 100)}; ${sg(D.hi * 100)}] poin memuat nol. Untuk mendeteksi selisih sebesar ${nf(st.delta * 100, 1)} poin dengan power 80% dibutuhkan ±${nNeed} soal per model${mode === 'terpisah' ? ' (tak berpasangan)' : mode === 'korelasi' ? ` (berpasangan, ρ = ${nf(st.rho, 2)})` : ' (berpasangan, laju soal diskordan sama)'}.`) + disc0 + warn + ambang;
    };
    const PRESET = {
      pemandu: { pA: 71.2, pB: 70.4, n: 500, mode: 'terpisah' },
      gpqa: { pA: 96.84, pB: 96.78, n: 198, mode: 'terpisah' },
      kecil: { pA: 25, pB: 20, n: 20, mode: 'hitungan', disc: 15 },
      besar: { pA: 71.2, pB: 70.4, n: 10000, mode: 'hitungan', disc: 8 },
    };
    const setSeg = (name, val) => { const s = c(name); s.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === String(val); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); s.dataset.value = String(val); };
    el.querySelectorAll('[data-preset]').forEach((b) => b.addEventListener('click', () => { const p = PRESET[b.dataset.preset]; c('pA').value = p.pA; c('pB').value = p.pB; c('nIdx').value = NLIST.indexOf(p.n); setSeg('mode', p.mode); if (p.disc != null) c('disc').value = p.disc; VAI.refreshControls(el); compute(); }));
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab — Bias juri model (rumus analitik + Monte Carlo mulberry32)
     ===================================================================== */
  const MODES = [['acak', 'urutan acak'], ['pertama', 'X selalu pertama'], ['tukar', 'tukar posisi'], ['panel', 'panel 3 juri']];
  VAI.lab('lab-bias-juri', (el) => {
    const { c, r } = kit(el); let st = null, P = null;
    const draw = ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const narrow = w < 520, a = Plot.area(w, h, { l: 60, r: narrow ? 10 : 150, t: narrow ? 50 : 34, b: 40 });
      const { sy } = Plot.axes(ctx, a, { x: [0, 4], y: [0, 1], theme: T, xticks: [], yticks: [0, 0.25, 0.5, 0.75, 1], ylabel: 'tingkat menang X terukur' });
      const bw = a.w / 4;
      const hl = (v, C, lab, dash, dy) => { ctx.save(); ctx.setLineDash(dash); ctx.strokeStyle = C; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(a.x0, sy(v)); ctx.lineTo(a.x1, sy(v)); ctx.stroke(); ctx.restore(); if (!narrow) Plot.text(ctx, lab, a.x1 + 6, sy(v) + 4 + dy, { theme: T, size: 11, color: C }); };
      st.res.forEach((m, i) => {
        const x = a.x0 + i * bw + bw * 0.18, bwi = bw * 0.64, on = st.mode === m.id, C = on ? T.accent : T.violet;
        ctx.globalAlpha = on ? 0.95 : 0.45; ctx.fillStyle = C; Plot.rrect(ctx, x, sy(m.mc), bwi, sy(0) - sy(m.mc), 4); ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = T.ink; ctx.lineWidth = 1.3; const cx = x + bwi / 2; ctx.beginPath(); ctx.moveTo(cx, sy(m.ci.lo)); ctx.lineTo(cx, sy(m.ci.hi)); ctx.moveTo(cx - 5, sy(m.ci.lo)); ctx.lineTo(cx + 5, sy(m.ci.lo)); ctx.moveTo(cx - 5, sy(m.ci.hi)); ctx.lineTo(cx + 5, sy(m.ci.hi)); ctx.stroke();
        ctx.fillStyle = T.yellow; ctx.beginPath(); ctx.moveTo(cx, sy(m.an) - 6); ctx.lineTo(cx + 6, sy(m.an)); ctx.lineTo(cx, sy(m.an) + 6); ctx.lineTo(cx - 6, sy(m.an)); ctx.closePath(); ctx.fill();
        Plot.text(ctx, nf(m.mc, 3), cx, sy(Math.max(m.mc, m.ci.hi)) - 9, { theme: T, size: 11, mono: true, align: 'center', color: on ? T.ink : T.ink2 });
        const lab = narrow ? m.label.replace('X selalu pertama', 'X pertama').replace('panel 3 juri', 'panel 3') : m.label;
        Plot.text(ctx, lab, cx, a.y1 + 16, { theme: T, size: 11, align: 'center', color: on ? T.ink : T.muted, weight: on ? 700 : 500 });
      });
      const close = Math.abs(sy(st.q) - sy(st.ref)) < 14, up = st.q >= st.ref;
      hl(st.q, T.green, 'kualitas sebenarnya q', [6, 4], close ? (up ? -7 : 7) : 0); hl(st.ref, T.cyan, 'juri tanpa bias', [2, 3], close ? (up ? 7 : -7) : 0);
      const lg = [{ label: 'Monte Carlo (CI Wilson)', color: T.violet, mark: 'box' }, { label: 'rumus', color: T.yellow, mark: 'dot' }].concat(narrow ? [{ label: 'q', color: T.green, dash: [6, 4] }, { label: 'juri tanpa bias', color: T.cyan, dash: [2, 3] }] : []);
      Plot.legendWrap(ctx, lg, a.x0, 16, a.w + (narrow ? 0 : 140), T);
    };
    P = Plot.mount(r('bars'), draw, { height: 360 });
    const compute = () => {
      const q = +c('q').value, s = +c('s').value, b = +c('bpos').value, bd = +c('bdiri').value, fam = c('fam').dataset.value || 'X', mode = c('mode').dataset.value || 'acak', M0 = +c('m').value, seed = +(el.dataset.seed || 7);
      const k = fam === 'X' ? 1 : fam === 'Y' ? -1 : 0, cc = bd * k;
      const res = MODES.map(([id, label], i) => {
        const an = M.judge.rate(q, s, b, id === 'panel' ? bd : cc, id), mc = M.judge.mc(q, s, b, id === 'panel' ? bd : cc, id, M0, seed + 100 * i);
        const ci = SIM.ci.wilson(Math.round(mc * M0), M0); return { id, label, an, mc, ci };
      });
      st = { q, s, b, bd, fam, mode, res, ref: q * sig(s) + (1 - q) * sig(-s) };
      P.redraw();
      const m = res.find((x) => x.id === mode);
      r('out').innerHTML = stat(`${nf(m.mc, 4)}`, `MC ${m.label}, ${ni(M0)} pasangan, seed ${seed}`, 'acc') + stat(`[${nf(m.ci.lo, 3)}; ${nf(m.ci.hi, 3)}]`, 'CI Wilson 95% (MC)') + stat(nf(m.an, 4), 'rumus analitik', 'cyan') + stat(nf(st.ref, 4), 'acuan juri tanpa bias') + stat(`${sg((m.an - st.ref) * 100, 1)} poin`, 'distorsi oleh bias (rumus − acuan)', Math.abs(m.an - st.ref) > 0.02 ? 'bad' : 'good') + stat(nf(sig(s), 3), 'akurasi juri σ(s) bila X lebih baik');
    };
    c('seed').addEventListener('click', () => { el.dataset.seed = String(+(el.dataset.seed || 7) + 1); compute(); });
    el.addEventListener('input', VAI.debounce(compute, 40));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab — Simulator Arena (SIM.bt.simulate + SIM.bt fit MM + bootstrap; Elo online pembanding)
     ===================================================================== */
  const THETA = [1.0, 0.9, 0.8, 0.4, 0.0], NAMES = ['Model A', 'Model B', 'Model C', 'Model D', 'Model E'];
  const NVOTE = [50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000];
  M.NVOTE = NVOTE;
  VAI.lab('lab-arena', (el) => {
    const { c, r } = kit(el); let st = null, P1 = null, P2 = null, P3 = null;
    const tbar = THETA.reduce((p, q) => p + q, 0) / THETA.length, trueRel = THETA.map((t) => ELO * (t - tbar));
    const draw1 = ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const narrow = w < 470, lw = narrow ? 62 : 74, rw = narrow ? 50 : 62;
      const lg = [{ label: 'MLE', color: T.accent, mark: 'dot' }, { label: 'CI bootstrap', color: T.cyan }, { label: 'θ sebenarnya', color: T.green, dash: [3, 2] }].concat(st.online ? [{ label: 'Elo online ▲ maju', color: T.orange }, { label: '▼ dibalik', color: T.red }] : []);
      const lrows = Plot.legendRows(ctx, lg, w - lw - 8, T).length, a = { x0: lw, x1: w - rw, y0: 34, y1: h - 30 - 16 * lrows };
      const F = st.fit, rel = F.theta.map((t) => ELO * t), ci = F.thetaCI ? F.thetaCI.map(([p, q]) => [ELO * p, ELO * q]) : null;
      let lo = Math.min(...rel, ...trueRel), hi = Math.max(...rel, ...trueRel); if (ci) ci.forEach(([p, q]) => { lo = Math.min(lo, p); hi = Math.max(hi, q); }); if (st.online) st.online.forEach((o) => o.forEach((v) => { lo = Math.min(lo, v); hi = Math.max(hi, v); }));
      const pad = (hi - lo) * 0.08 + 4, sx = Plot.scale(lo - pad, hi + pad, a.x0, a.x1), rh = (a.y1 - a.y0) / 5;
      Plot.text(ctx, Plot.fitText(ctx, ['Elo relatif (rata-rata 5 model = 0): MLE ± CI bootstrap', 'Elo relatif (rata-rata = 0)'], w - 84, { size: 12, weight: 650, theme: T }), 8, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      Plot.ticks(lo - pad, hi + pad, Math.max(3, Math.floor((a.x1 - a.x0) / 70))).forEach((v) => { ctx.strokeStyle = T.line; ctx.beginPath(); ctx.moveTo(sx(v), a.y0); ctx.lineTo(sx(v), a.y1); ctx.stroke(); Plot.text(ctx, (v > 0 ? '+' : '') + Plot.fmt(v), sx(v), a.y1 + 14, { theme: T, size: 10.5, mono: true, align: 'center' }); });
      Plot.text(ctx, narrow ? 'peringkat' : 'peringkat 95%', w - 4, a.y0 - 6, { theme: T, size: 10.5, align: 'right', color: T.muted });
      NAMES.forEach((nm, i) => {
        const y = a.y0 + i * rh + rh / 2;
        Plot.text(ctx, narrow ? nm.replace('Model ', '') : nm, 8, y + 4, { theme: T, size: 12, weight: 650, color: T.ink2 });
        if (ci) { ctx.strokeStyle = T.cyan; ctx.lineWidth = 6; ctx.globalAlpha = 0.55; ctx.beginPath(); ctx.moveTo(sx(ci[i][0]), y); ctx.lineTo(sx(ci[i][1]), y); ctx.stroke(); ctx.globalAlpha = 1; }
        ctx.save(); ctx.setLineDash([3, 2]); ctx.strokeStyle = T.green; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(sx(trueRel[i]), y - rh * 0.36); ctx.lineTo(sx(trueRel[i]), y + rh * 0.36); ctx.stroke(); ctx.restore();
        if (st.online) { const [fw, rv] = st.online; ctx.fillStyle = T.orange; ctx.beginPath(); ctx.moveTo(sx(fw[i]), y - 11); ctx.lineTo(sx(fw[i]) - 5, y - 4); ctx.lineTo(sx(fw[i]) + 5, y - 4); ctx.closePath(); ctx.fill(); ctx.fillStyle = T.red; ctx.beginPath(); ctx.moveTo(sx(rv[i]), y + 11); ctx.lineTo(sx(rv[i]) - 5, y + 4); ctx.lineTo(sx(rv[i]) + 5, y + 4); ctx.closePath(); ctx.fill(); }
        Plot.dot(ctx, sx(rel[i]), y, 5, T.accent, T.panel);
        if (F.rankCI) { const [p, q] = F.rankCI[i]; Plot.text(ctx, p === q ? `#${p}` : `#${p}–${q}`, w - 6, y + 4, { theme: T, size: 12, mono: true, align: 'right', color: p === 1 ? T.accent : T.ink2, weight: 650 }); }
      });
      Plot.legendWrap(ctx, lg, a.x0, h - 8 - 16 * (lrows - 1), w - lw - 8, T);
    };
    const draw2 = ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      Plot.text(ctx, 'tingkat menang empiris (baris mengalahkan kolom)', 8, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const W = st.winMat, lab = ['A', 'B', 'C', 'D', 'E'];
      Plot.matrix(ctx, { x0: 6, x1: w - 8, y0: 28, y1: h - 8 }, W, { rowLabels: lab, colLabels: lab, mask: (i, j) => i === j || st.games[i][j] === 0, values: true, digits: 2, cmap: 'viridis', vmin: 0.2, vmax: 0.8, theme: T });
    };
    const draw3 = ({ ctx, w, h, theme: T }) => {
      const B = VAI.assets['leaderboard-snapshot'];
      if (!B) return;
      const rows = B.arena.baris.slice(0, 12), narrow = w < 520, lw = narrow ? 128 : 210, a = { x0: lw, x1: w - (narrow ? 34 : 60), y0: 30, y1: h - 26 }, rh = (a.y1 - a.y0) / rows.length;
      Plot.text(ctx, Plot.fitText(ctx, ['Papan nyata: Arena teks (style control), 12 teratas, CI 95% dan rank UB', 'Arena teks: 12 teratas, CI 95%, rank UB'], w - 12, { size: 12, theme: T, weight: 650 }), 8, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const lo = Math.min(...rows.map((x) => x.ci[0])) - 3, hi = Math.max(...rows.map((x) => x.ci[1])) + 3, sx = Plot.scale(lo, hi, a.x0, a.x1);
      Plot.ticks(lo, hi, Math.max(3, Math.floor((a.x1 - a.x0) / 70))).forEach((v) => { ctx.strokeStyle = T.line; ctx.beginPath(); ctx.moveTo(sx(v), a.y0); ctx.lineTo(sx(v), a.y1); ctx.stroke(); Plot.text(ctx, ni(v), sx(v), a.y1 + 14, { theme: T, size: 10.5, mono: true, align: 'center' }); });
      Plot.text(ctx, 'UB', w - 4, a.y0 - 4, { theme: T, size: 10.5, align: 'right', color: T.muted });
      rows.forEach((x, i) => {
        const y = a.y0 + i * rh + rh / 2, C = x.org === 'openai' ? T.cyan : x.org === 'google' ? T.yellow : x.org === 'anthropic' ? T.orange : T.violet;
        Plot.text(ctx, Plot.fitText(ctx, [`${x.peringkat}. ${x.model}`, `${x.peringkat}. ${x.model.replace(/ \(.*\)$/, '')}`], lw - 8, { size: 11, theme: T }), lw - 6, y + 4, { theme: T, size: 11, align: 'right', color: T.ink2 });
        ctx.strokeStyle = C; ctx.lineWidth = 5; ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.moveTo(sx(x.ci[0]), y); ctx.lineTo(sx(x.ci[1]), y); ctx.stroke(); ctx.globalAlpha = 1;
        Plot.dot(ctx, sx(x.rating), y, 3.6, C, T.panel);
        Plot.text(ctx, String(x.rank_ub), w - 6, y + 4, { theme: T, size: 11, mono: true, align: 'right', color: T.ink });
      });
    };
    P1 = Plot.mount(r('forest'), draw1, { height: 290 });
    P2 = Plot.mount(r('heat'), draw2, { height: 290 });
    P3 = Plot.mount(r('board'), draw3, { height: 300 });
    let job = 0;
    const compute = () => {
      const N = NVOTE[+c('nIdx').value], bpos = +c('bpos').value, B = +c('B').value, seed = +(el.dataset.seed || 42), useOnline = c('online').checked, K = +c('K').value;
      c('nIdx').closest('.ctrl').querySelector('output').textContent = ni(N);
      c('K').closest('.ctrl').style.display = useOnline ? '' : 'none';
      const my = ++job;
      requestAnimationFrame(() => {
        if (my !== job) return;
        const t0 = performance.now(), votes = SIM.bt.simulate({ theta: THETA, N, bpos, seed }), fit = SIM.bt(votes, 5, { B, seed: seed + 1 }), dt = performance.now() - t0;
        const wins = Array.from({ length: 5 }, () => new Array(5).fill(0)); votes.forEach(([wi, l]) => { wins[wi][l]++; });
        const games = fit.games, winMat = wins.map((row, i) => row.map((x, j) => (games[i][j] ? x / games[i][j] : 0)));
        let online = null;
        if (useOnline) { const fw = SIM.bt.eloOnline(votes, 5, { k: K }), rv = SIM.bt.eloOnline(votes.slice().reverse(), 5, { k: K }), cen = (arr) => { const m = arr.reduce((p, q) => p + q, 0) / 5; return arr.map((x) => x - m); }; online = [cen(fw), cen(rv)]; }
        st = { N, bpos, B, seed, fit, winMat, games, online };
        P1.redraw(); P2.redraw();
        const top = fit.rankCI.filter(([p]) => p === 1).length, rel = fit.theta.map((t) => ELO * t), order = rel.map((x, i) => [x, i]).sort((p, q) => q[0] - p[0]);
        const ordTxt = (arr) => arr.map((x, i) => [x, i]).sort((p, q) => q[0] - p[0]).slice(0, 3).map(([, i]) => 'ABCDE'[i]).join(' > ');
        const wn = [0, 0, 0, 0, 0]; votes.forEach(([wi]) => { wn[wi]++; });
        r('out').innerHTML = stat(ni(N), `suara (seed ${seed}, b_pos ${nf(bpos, 1)})`, 'cyan') + stat(wn.map(ni).join(' · '), 'jumlah menang A · B · C · D · E') + stat(`${top} model`, 'CI peringkat memuat #1', top > 1 ? 'bad' : 'good') + stat(`${nf(order[0][0] - order[1][0], 1)} Elo`, `selisih #1–#2 (${'ABCDE'[order[0][1]]} vs ${'ABCDE'[order[1][1]]})`) +
          stat(`${nf(fit.elo[0], 1)}`, 'Elo model A bila E = 1000', 'acc') + (online ? stat(`${ordTxt(online[0])} | ${ordTxt(online[1])}`, `Elo online K = ${K}: maju | dibalik`, 'bad') : '') + stat(`${ni(dt)} ms`, `fit + bootstrap B = ${B}`);
      });
    };
    c('seed').addEventListener('click', () => { el.dataset.seed = String(+(el.dataset.seed || 42) + 1); compute(); });
    c('reset').addEventListener('click', () => { el.dataset.seed = '42'; c('nIdx').value = NVOTE.indexOf(2000); c('bpos').value = 0; c('B').value = 100; c('online').checked = false; VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce(compute, 60));
    el.addEventListener('change', (e) => { if (e.target.type !== 'range') compute(); });
    compute();
  });

  /* =====================================================================
     selftest: nilai acuan dari riset §7 dan keluaran code/*.py, bukan dari kode lab ini
     ===================================================================== */
  M.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [];
    // hero
    const h = SIM.ci.diff({ pA: 0.712, pB: 0.704, n: 500 });
    out.push(row('hero-m40', 'SE selisih n 500 (R40 §2.6: 0,02876)', h.se, 0.02876, 5e-6), row('hero-m40', 'CI bawah n 500 (−4,84 poin)', h.lo * 100, -4.84, 0.005), row('hero-m40', 'CI atas n 500 (+6,44 poin)', h.hi * 100, 6.44, 0.005));
    // lab-interval (vektor_uji_statistik)
    const I = (o) => M.interval(Object.assign({ conf: 0.95, delta: 0.01, rho: 0.5, disc: 8 }, o));
    let x = I({ pA: 0.712, pB: 0.704, n: 500, mode: 'terpisah' });
    out.push(row('lab-interval', 'terpisah n 500: SE 0,02876', x.diff.se, 0.02876, 5e-6), row('lab-interval', 'terpisah n 500: p 0,781', x.diff.p, 0.781, 5e-4));
    x = I({ pA: 0.712, pB: 0.704, n: 2000, mode: 'terpisah' });
    out.push(row('lab-interval', 'terpisah n 2.000: SE 0,01438', x.diff.se, 0.01438, 5e-6), row('lab-interval', 'terpisah n 2.000: CI atas +3,62', x.diff.hi * 100, 3.62, 0.005));
    x = I({ pA: 0.712, pB: 0.704, n: 500, mode: 'korelasi', rho: 0.5 });
    out.push(row('lab-interval', 'korelasi ρ 0,5: SE 0,020334', x.diff.se, 0.020334, 5e-7), row('lab-interval', 'korelasi ρ 0,5: CI bawah −3,19', x.diff.lo * 100, -3.19, 0.005));
    x = I({ pA: 0.712, pB: 0.704, n: 10000, mode: 'hitungan', disc: 8 });
    out.push(row('lab-interval', 'hitungan n 10.000: b = 440', x.b, 440, 0), row('lab-interval', 'hitungan n 10.000: SE 0,00283', x.diff.se, 0.002827, 5e-6), row('lab-interval', 'hitungan n 10.000: McNemar 0,005', x.diff.pMcNemar, 0.0052, 5e-4), row('lab-interval', 'hitungan n 10.000: CI bawah +0,25', x.diff.lo * 100, 0.25, 0.005));
    x = I({ pA: 0.712, pB: 0.704, n: 500, mode: 'hitungan', disc: 8 });
    out.push(row('lab-interval', 'hitungan n 500 (b 22, c 18): McNemar 0,636', x.diff.pMcNemar, 0.6358, 5e-4), row('lab-interval', 'hitungan n 500: SE 0,01266', x.diff.se, 0.012657, 5e-6));
    x = I({ pA: 0.9684, pB: 0.9678, n: 198, mode: 'terpisah' });
    out.push(row('lab-interval', 'GPQA 96,84/96,78 n 198: SE 0,017662', x.diff.se, 0.017662, 5e-6), row('lab-interval', 'GPQA: p 0,973', x.diff.p, 0.973, 5e-4));
    const wl = SIM.ci.wilson(5, 20), wd = SIM.ci.wald(5, 20);
    out.push(row('lab-interval', 'Wilson 5/20 bawah 0,112', wl.lo, 0.112, 5e-4), row('lab-interval', 'Wilson 5/20 atas 0,469', wl.hi, 0.469, 5e-4), row('lab-interval', 'Wald 5/20 bawah 0,060', wd.lo, 0.060, 5e-4));
    [[0.01, 0, 32644], [0.02, 0, 8077], [0.05, 0, 1248], [0.01, 0.5, 16323], [0.02, 0.5, 4040], [0.05, 0.5, 625]].forEach(([d, rr, e]) => out.push(row('lab-interval', `n perlu p 0,70 δ ${d * 100} poin ρ ${rr}`, SIM.ci.nNeeded({ p: 0.7, delta: d, rho: rr }), e, 0)));
    // lab-arena (vektor_uji_arena)
    const ru = SIM.rng(42);
    out.push(row('lab-arena', 'mulberry32(42) uniform pertama', ru.uniform(), 0.6011037519, 1e-9), row('lab-arena', 'mulberry32(42) uniform kedua', ru.uniform(), 0.448290559, 1e-9));
    const wins = (N, b) => { const v = SIM.bt.simulate({ theta: THETA, N, bpos: b, seed: 42 }), w = [0, 0, 0, 0, 0]; v.forEach(([a]) => w[a]++); return { v, w }; };
    let A = wins(200, 0);
    out.push(row('lab-arena', 'N 200: menang A = 45', A.w[0], 45, 0), row('lab-arena', 'N 200: menang E = 21', A.w[4], 21, 0));
    let f = SIM.bt(A.v, 5, { B: 100, seed: 43 });
    out.push(row('lab-arena', 'N 200: θ A = 0,492363', f.theta[0], 0.492363, 2e-6), row('lab-arena', 'N 200: CI peringkat B = [1, 4]', f.rankCI[1][0] * 10 + f.rankCI[1][1], 14, 0));
    A = wins(2000, 0); f = SIM.bt(A.v, 5, { B: 100, seed: 43 });
    out.push(row('lab-arena', 'N 2.000: menang [480, 476, 447, 341, 256] (A)', A.w[0], 480, 0), row('lab-arena', 'N 2.000: θ C = 0,248779', f.theta[2], 0.248779, 2e-6), row('lab-arena', 'N 2.000: Elo A (E = 1000) = 1178,0', f.elo[0], 1178.0, 0.06), row('lab-arena', 'N 2.000: CI θ A bawah 0,2749', f.thetaCI[0][0], 0.2749, 6e-5), row('lab-arena', 'N 2.000: CI peringkat A = [1, 2]', f.rankCI[0][0] * 10 + f.rankCI[0][1], 12, 0), row('lab-arena', 'N 2.000: CI peringkat D = [4, 4]', f.rankCI[3][0] * 10 + f.rankCI[3][1], 44, 0));
    const on = SIM.bt.eloOnline(A.v, 5, { k: 4 }), onr = SIM.bt.eloOnline(A.v.slice().reverse(), 5, { k: 4 });
    out.push(row('lab-arena', 'Elo online K 4 maju, C = 1077,42', on[2], 1077.42, 0.01), row('lab-arena', 'Elo online K 4 dibalik, A = 1091,69', onr[0], 1091.69, 0.01));
    A = wins(2000, 0.8); f = SIM.bt(A.v, 5, {});
    out.push(row('lab-arena', 'N 2.000 b_pos 0,8: menang A = 465', A.w[0], 465, 0), row('lab-arena', 'N 2.000 b_pos 0,8: θ A = 0,311552', f.theta[0], 0.311552, 2e-6));
    A = wins(20000, 0); f = SIM.bt(A.v, 5, {});
    out.push(row('lab-arena', 'N 20.000: menang A = 4969', A.w[0], 4969, 0), row('lab-arena', 'N 20.000: θ B = 0,289597', f.theta[1], 0.289597, 2e-6));
    // lab-kejenuhan (umur_benchmark + vektor §7.3; ARC-AGI dan HLE tidak dibundel)
    const BDa = BD(), sr = (id) => BDa.seri.find((s) => s.id === id);
    const g = sr('gpqa');
    out.push(row('lab-kejenuhan', 'GPQA ambang 80% = 0,826', g.acak + 0.8 * (g.plafon - g.acak), 0.826, 1e-9), row('lab-kejenuhan', 'GPQA umur 80% = 1,34 th', M.ageOf(g, 0.8).umur, 1.34, 0.005), row('lab-kejenuhan', 'GPQA umur 90% = 2,00 th', M.ageOf(g, 0.9).umur, 2.0, 0.005));
    out.push(row('lab-kejenuhan', 'MMLU 0,864 → norm 0,8187', M.norm(sr('mmlu'), 0.864), 0.8187, 5e-5), row('lab-kejenuhan', 'MMLU umur 80% = 2,51 th', M.ageOf(sr('mmlu'), 0.8).umur, 2.51, 0.005), row('lab-kejenuhan', 'MMLU 90% belum tercapai', M.ageOf(sr('mmlu'), 0.9) === null ? 1 : 0, 1, 0));
    out.push(row('lab-kejenuhan', 'OTIS Mock AIME umur 80% = 0,32 th', M.ageOf(sr('otis'), 0.8).umur, 0.32, 0.005), row('lab-kejenuhan', 'SWE-bench Verified umur 80% = 1,67 th', M.ageOf(sr('swebv'), 0.8).umur, 1.67, 0.005), row('lab-kejenuhan', 'FrontierMath v2 umur 80% = 0 (sebelum rilis versi)', M.ageOf(sr('fm2'), 0.8).umur, 0, 0), row('lab-kejenuhan', 'HellaSwag umur 80% = 3,53 th', M.ageOf(sr('hellaswag'), 0.8).umur, 3.53, 0.005), row('lab-kejenuhan', 'jumlah seri dibundel = 9', BDa.seri.length, 9, 0));
    // lab-kapabilitas-biaya-3d (vektor §7.4)
    const S = VAI.assets['leaderboard-snapshot'].eci.model, sm = (n) => S.find((m) => m.model === n && m.snapshot);
    [['GPT-6.3 Astra', 16], ['Claude Opus 5.6', 8], ['Gemini 4 Neon', 6], ['GPT-6.1 Terra', 2], ['Claude Haiku 5.5', 0.2], ['DeepSeek V4.1 Flash 1017', 0.2625], ['DeepSeek V4 Pro 0813', 0.99]].forEach(([n, e]) => { const m = sm(n); out.push(row('lab-kapabilitas-biaya-3d', `harga campuran ${n} = ${e}`, M.blend(m.harga.in, m.harga.out), e, 1e-9)); });
    const fr = M.pareto(S).map((m) => m.model).sort().join('|');
    out.push(row('lab-kapabilitas-biaya-3d', 'himpunan Pareto = {Opus 5.6, Neon, Sol, Terra, Haiku 5.5}', fr === ['Claude Haiku 5.5', 'Claude Opus 5.6', 'GPT-6.1 Terra', 'GPT-6.2 Sol', 'Gemini 4 Neon'].sort().join('|') ? 1 : 0, 1, 0));
    out.push(row('lab-kapabilitas-biaya-3d', 'Astra didominasi Opus 5.6', M.dominates(sm('Claude Opus 5.6'), sm('GPT-6.3 Astra')) ? 1 : 0, 1, 0), row('lab-kapabilitas-biaya-3d', 'Sonnet 5.6 didominasi GPT-6.2 Sol', M.dominates(sm('GPT-6.2 Sol'), sm('Claude Sonnet 5.6')) ? 1 : 0, 1, 0), row('lab-kapabilitas-biaya-3d', 'GPT-6 Luna didominasi Haiku 5.5', M.dominates(sm('Claude Haiku 5.5'), sm('GPT-6 Luna')) ? 1 : 0, 1, 0), row('lab-kapabilitas-biaya-3d', 'ECI GPT-Ada = 177,25 (tanpa harga)', sm('GPT-Ada').eci + (sm('GPT-Ada').harga ? 1000 : 0), 177.25, 1e-9));
    // lab-bias-juri (vektor_uji_bias_juri)
    const J = M.judge;
    [[0.5, 2, 1, 0, 'acak', 0.5], [0.5, 2, 1, 0, 'pertama', 0.6108], [0.5, 2, 1, 0.5, 'acak', 0.5604], [0.5, 2, 1, 0.5, 'pertama', 0.6741], [0.5, 2, 1, 0.5, 'tukar', 0.5604], [0.5, 2, 0, 0.5, 'acak', 0.5533], [0.6, 2, 1, 0, 'pertama', 0.6791], [0.6, 2, 1, 1, 'acak', 0.6827], [0.6, 2, 1, 1, 'tukar', 0.6827]].forEach(([q, s, b, cc, md, e]) => out.push(row('lab-bias-juri', `q ${q} s ${s} b_pos ${b} b_diri ${cc} ${md} = ${e}`, J.rate(q, s, b, cc, md), e, 5e-5)));
    out.push(row('lab-bias-juri', 'panel 3 juri q 0,5 b_diri 0,5 = 0,5000', J.panel(0.5, 2, 1, 0.5), 0.5, 5e-5), row('lab-bias-juri', 'panel 3 juri q 0,6 b_diri 1 = 0,5851', J.panel(0.6, 2, 1, 1), 0.5851, 5e-5), row('lab-bias-juri', 'acuan juri tanpa bias q 0,6 s 2 = 0,5762', 0.6 * sig(2) + 0.4 * sig(-2), 0.5762, 5e-5), row('lab-bias-juri', 'MC acak M 20.000 seed 7 = 0,5594', J.mc(0.5, 2, 1, 0.5, 'acak', 20000, 7), 0.5594, 5e-5));
    return out;
  };
})();
