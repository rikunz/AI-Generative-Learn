/* =========================================================================
   labs.js — M39 Inference Engine & Serving
   hero-m39 · lab-waterfall-latensi · lab-continuous-batching · lab-kv-berhalaman · lab-topologi-serving-3d
   · lab-self-host-vs-api · tabel-mesin (aset tabel-mesin-inferensi; bukan lab bernomor)
   Sumber angka: rumus R39 §2.1/§2.9 dihitung di browser, simulator R39 §7.2 (SIM.batching = port sims.py),
   simulator KV R39 §7.3 (port kv_sim di bawah), pengukuran nyata llama-server b13683 (sidecar R39 pengukuran_lokal),
   harga GPU/API bertanggal 24 Des 2026 (sidecar harga_gpu_snapshot, harga_api_snapshot).
   Vektor uji: research/data/R39-inference-serving.json (vektor_uji_*), diperiksa VAI.m39.selftest().
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m39 = VAI.m39 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }).replace('-', '−');
  const nfx = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d }).replace('-', '−');
  const usd = (v, d) => '$' + Number(v).toLocaleString('id-ID', { minimumFractionDigits: d == null ? 2 : d, maximumFractionDigits: d == null ? (Math.abs(v) < 10 ? 3 : 2) : d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`), o: (n) => el.querySelector(`[data-o=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const sig3 = (x) => { if (!(x > 0)) return 0; const e = Math.floor(Math.log10(x)) - 2, p = 10 ** e; return e >= 0 ? Math.round(x / p) * p : +(Math.round(x / p) * p).toFixed(-e); };
  const secs = (s) => (s < 0.995 ? nfx(s, 2) : s < 99.5 ? nfx(s, 2) : nf(s, 0)) + ' dtk';
  const ms = (v) => nfx(v, 2) + ' ms';
  const SUPD = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const expo = (x) => { if (!(x > 0)) return '0'; const e = Math.floor(Math.log10(x)), m = x / 10 ** e; return nfx(m, 2) + '·10' + String(e).split('').map((ch) => SUPD[ch]).join(''); };
  const onFill = (th) => (th.dark ? '#0b0d12' : '#ffffff');
  /** tooltip kanvas sederhana (dipakai lab 2D) */
  const makeTip = (stage) => {
    stage.style.position = 'relative';
    const t = document.createElement('div');
    t.style.cssText = 'position:absolute;display:none;pointer-events:none;z-index:5;max-width:280px;padding:7px 9px;border-radius:8px;font-size:12.5px;line-height:1.4;background:var(--panel-2);color:var(--ink);border:1px solid var(--line-2);box-shadow:var(--shadow)';
    stage.appendChild(t);
    return { show(html, x, y) { t.innerHTML = html; t.style.display = 'block'; const W = stage.clientWidth, tw = t.offsetWidth; t.style.left = Math.max(4, Math.min(W - tw - 4, x + 12)) + 'px'; t.style.top = y + 14 + 'px'; }, hide() { t.style.display = 'none'; } };
  };
  /** pola arsir kanvas (padding, thinking) */
  const hatch = (ctx, color, bg, gap = 6) => { const c = document.createElement('canvas'); c.width = c.height = gap; const g = c.getContext('2d'); if (bg) { g.fillStyle = bg; g.fillRect(0, 0, gap, gap); } g.strokeStyle = color; g.lineWidth = 1.6; g.beginPath(); g.moveTo(0, gap); g.lineTo(gap, 0); g.moveTo(-1, 1); g.lineTo(1, -1); g.moveTo(gap - 1, gap + 1); g.lineTo(gap + 1, gap - 1); g.stroke(); return ctx.createPattern(c, 'repeat'); };

  /* =====================================================================
     1. WATERFALL LATENSI (R39 §2.1, §7.1)
     ===================================================================== */
  /** waterfall({P, c, think, ans, S, tpot (ms), ovh (ms)}) → {unc, prefill, ttft, first, total} (detik) */
  const waterfall = ({ P, c, think, ans, S, tpot, ovh }) => {
    const unc = P * (1 - c), prefill = unc / S, ttft = ovh / 1000 + prefill, tp = tpot / 1000;
    return { unc, prefill, ttft, first: ttft + think * tp, total: ttft + (think + ans - 1) * tp };
  };
  M.waterfall = waterfall;
  const WF_PRESETS = {
    chat: { label: 'Chat singkat', short: 'Chat', P: 500, c: 0, think: 0, ans: 200, S: 5000, tpot: 20, ovh: 50 },
    rag: { label: 'RAG panjang', short: 'RAG', P: 20000, c: 0, think: 0, ans: 300, S: 5000, tpot: 20, ovh: 50 },
    ragc: { label: 'RAG + cache 90%', short: 'RAG+cache', P: 20000, c: 0.9, think: 0, ans: 300, S: 5000, tpot: 20, ovh: 50 },
    reason: { label: 'Reasoning', short: 'Reasoning', P: 2000, c: 0, think: 4000, ans: 500, S: 5000, tpot: 20, ovh: 50 },
    laptop: { label: 'Laptop kursus (terukur)', short: 'Laptop', P: 794, c: 68 / 794, think: 0, ans: 59, S: 177.9, tpot: 27.75, ovh: 0 },
  };
  M.WF_PRESETS = WF_PRESETS;

  VAI.lab('lab-waterfall-latensi', (el) => {
    const { c, r, o } = kit(el);
    let st = null, active = 'chat', sum = false, view = 'all', plot = null;
    plot = Plot.mount(r('bars'), ({ ctx, w, theme }) => { if (st) draw(ctx, w, theme); }, { height: 330 });
    const segs = (s) => { const R = waterfall(s); return { R, parts: [['ovh', 0, s.ovh / 1000], ['pre', s.ovh / 1000, R.ttft], ['think', R.ttft, R.first], ['ans', s.think > 0 ? R.first : R.ttft, R.total]] }; };
    const colOf = (k, th) => (k === 'ovh' ? th.muted : k === 'pre' ? th.cyan : k === 'think' ? th.violet : th.accent);
    const draw = (ctx, w, th) => {
      const narrow = w < 560;
      const rows = Object.keys(WF_PRESETS).map((k) => ({ k, label: narrow ? WF_PRESETS[k].short : WF_PRESETS[k].label, s: WF_PRESETS[k] }));
      if (active === 'custom') rows.unshift({ k: 'custom', label: narrow ? 'Isian' : 'Isian sendiri', s: st });
      const thinkPat = hatch(ctx, th.violet, null, 6);
      if (view === 'all') {
        const lw = narrow ? 74 : 150, x0 = lw, x1 = w - (narrow ? 22 : 210), top = 34, rh = narrow ? 50 : 46;
        const maxT = Math.max(...rows.map((q) => waterfall(q.s).total)), tMin = 0.1, tMax = 10 ** Math.ceil(Math.log10(Math.max(1, maxT * 1.2)));
        const sx = Plot.scale(tMin, tMax, x0, x1, true);
        const X = (t) => (t <= tMin ? x0 : sx(t));
        Plot.text(ctx, Plot.fitText(ctx, ['Waktu sejak permintaan dikirim (detik, sumbu log)', 'detik (sumbu log)'], w - 12, { size: 12, weight: 650, theme: th }), 6, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
        const yEnd = top + rows.length * rh;
        Plot.logTicks(tMin, tMax).forEach((t) => { const x = sx(t); ctx.strokeStyle = th.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x + 0.5, top - 6); ctx.lineTo(x + 0.5, yEnd); ctx.stroke(); Plot.text(ctx, t < 1 ? nf(t, 2) : nf(t, 0), x, yEnd + 14, { theme: th, size: 10.5, mono: true, align: 'center' }); });
        rows.forEach((q, i) => {
          const y = top + i * rh, on = q.k === active, { R, parts } = segs(q.s), bh = narrow ? 16 : 18;
          Plot.text(ctx, q.label, x0 - 8, y + bh / 2 + 4, { theme: th, size: 12, align: 'right', color: on ? th.ink : th.ink2, weight: on ? 700 : 500 });
          ctx.save(); ctx.globalAlpha = on ? 1 : 0.55;
          parts.forEach(([k, a, b]) => { if (b <= a || b <= tMin) return; const xa = X(a), xb = X(b); ctx.fillStyle = k === 'think' ? thinkPat : colOf(k, th); Plot.rrect(ctx, xa, y, Math.max(1, xb - xa), bh, 3); ctx.fill(); if (k === 'think') { ctx.strokeStyle = th.violet; ctx.lineWidth = 1; ctx.stroke(); } });
          ctx.restore();
          const vis = sum && q.k === active ? R.ttft : R.first;
          [[R.ttft, th.accent], [vis, th.ink]].forEach(([t, col], j) => { if (j === 1 && Math.abs(vis - R.ttft) < 1e-9) return; const x = X(Math.max(t, tMin)); ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.setLineDash(j ? [4, 3] : []); ctx.beginPath(); ctx.moveTo(x, y - 4); ctx.lineTo(x, y + bh + 4); ctx.stroke(); ctx.restore(); });
          const lab1 = `TTFT ${secs(R.ttft)} · total ${secs(R.total)}`, hasAns = R.first - R.ttft > 1e-9, lab2 = hasAns ? (sum && on ? 'ringkasan thinking tampil di TTFT' : `jawaban pertama ${secs(R.first)}`) : '';
          if (narrow) Plot.text(ctx, Plot.fitText(ctx, [lab1 + (hasAns ? ' · jawaban ' + secs(R.first) : ''), lab1], w - x0 - 4, { size: 10.5, theme: th }), x0, y + bh + 13, { theme: th, size: 10.5, color: on ? th.ink : th.muted });
          else { Plot.text(ctx, lab1, x1 + 10, y + (hasAns ? 8 : bh / 2 + 4), { theme: th, size: 11, color: on ? th.ink : th.muted, weight: on ? 650 : 500 }); if (hasAns) Plot.text(ctx, lab2, x1 + 10, y + 22, { theme: th, size: 11, color: on ? th.accent : th.muted }); }
        });
        if (plot && Math.abs(plot.h - (yEnd + 24)) > 1) requestAnimationFrame(() => plot.setHeight(yEnd + 24));
      } else {
        const { R, parts } = segs(st), x0 = 12, x1 = w - 12, tMax = R.total * 1.04 || 1, sx = (t) => x0 + ((x1 - x0) * t) / tMax, y = 72, bh = 46;
        Plot.text(ctx, Plot.fitText(ctx, [`${active === 'custom' ? 'Isian sendiri' : WF_PRESETS[active].label}: waktu sejak permintaan dikirim (detik, sumbu linear)`, 'detik (sumbu linear)'], w - 12, { size: 12, weight: 650, theme: th }), 6, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
        const names = { ovh: 'antre + jaringan', pre: 'prefill', think: 'thinking', ans: 'jawaban' };
        parts.forEach(([k, a, b], j) => {
          if (b <= a) return; const xa = sx(a), xb = sx(b);
          ctx.fillStyle = k === 'think' ? thinkPat : colOf(k, th); ctx.globalAlpha = k === 'think' ? 1 : 0.9; Plot.rrect(ctx, xa, y, Math.max(1, xb - xa), bh, 4); ctx.fill(); ctx.globalAlpha = 1;
          if (k === 'think') { ctx.strokeStyle = th.violet; ctx.lineWidth = 1.2; ctx.stroke(); }
          const txt = `${names[k]} ${secs(b - a)}`; ctx.save(); ctx.font = `500 11px ${th.font}`; const tw = ctx.measureText(txt).width; ctx.restore();
          if (xb - xa > 90) Plot.text(ctx, Plot.fitText(ctx, [txt, names[k]], xb - xa - 8, { size: 11.5, theme: th, weight: 650 }), (xa + xb) / 2, y + bh / 2 + 4, { theme: th, size: 11.5, align: 'center', color: k === 'think' ? th.ink : onFill(th), weight: 650 });
          else Plot.text(ctx, txt, Math.min(xa, x1 - tw - 4), y + bh + 16 + (j % 2) * 14, { theme: th, size: 11, color: colOf(k, th) });
        });
        const vis = sum ? R.ttft : R.first;
        [[R.ttft, 'TTFT ' + secs(R.ttft), th.accent], [vis, (sum ? 'isi pertama terlihat ' : 'jawaban pertama ') + secs(vis), th.ink]].forEach(([t, lab, col], j) => {
          if (j === 1 && Math.abs(vis - R.ttft) < 1e-9) return;
          const ly = j ? 60 : 42, x = sx(t); ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.setLineDash(j ? [5, 4] : []); ctx.beginPath(); ctx.moveTo(x, ly + 4); ctx.lineTo(x, y + bh + 4); ctx.stroke(); ctx.restore();
          ctx.save(); ctx.font = `650 11.5px ${th.font}`; const tw = ctx.measureText(lab).width; ctx.restore(); Plot.text(ctx, lab, Math.max(4, Math.min(x - 2, w - tw - 6)), ly, { theme: th, size: 11.5, weight: 650, color: col });
        });
        Plot.ticks(0, tMax, Math.max(2, Math.floor((x1 - x0) / 90))).forEach((t) => { const x = sx(t); Plot.text(ctx, nf(t, t < 10 ? 2 : 0), x, y + bh + 52, { theme: th, size: 10.5, mono: true, align: 'center' }); ctx.strokeStyle = th.line; ctx.beginPath(); ctx.moveTo(x + 0.5, y + bh + 36); ctx.lineTo(x + 0.5, y + bh + 41); ctx.stroke(); });
        const wait = vis / R.total;
        Plot.text(ctx, Plot.fitText(ctx, [`Layar pengguna kosong selama ${secs(vis)} (${nf(wait * 100, 1)}% dari total), lalu teks mengalir ${nf(1000 / st.tpot, 1)} token/dtk`, `kosong ${secs(vis)}, lalu ${nf(1000 / st.tpot, 1)} token/dtk`], w - 16, { size: 12, theme: th }), 8, y + bh + 76, { theme: th, size: 12, color: th.ink2 });
        if (plot && Math.abs(plot.h - 230) > 1) requestAnimationFrame(() => plot.setHeight(230));
      }
    };
    const fmtOut = () => {
      o('P').textContent = nf(st.P, 0); o('c').textContent = nf(st.c * 100, Math.abs(st.c * 100 - Math.round(st.c * 100)) > 1e-9 ? 2 : 0) + '%';
      o('think').textContent = nf(st.think, 0); o('ans').textContent = nf(st.ans, 0); o('S').textContent = nf(st.S, 1);
      o('tpot').textContent = nf(st.tpot, 2) + ' ms'; o('ovh').textContent = nf(st.ovh, 0) + ' ms';
    };
    const setSliders = () => {
      c('P').value = st.P > 0 ? Math.min(5.3, Math.log10(st.P)).toFixed(2) : 0; c('c').value = Math.round(st.c * 100); c('think').value = st.think; c('ans').value = st.ans;
      c('S').value = Math.min(4.7, Math.max(2, Math.log10(st.S))).toFixed(2); c('tpot').value = st.tpot; c('ovh').value = st.ovh; c('sum').checked = sum;
      VAI.refreshControls(el);
    };
    const compute = () => {
      const R = waterfall(st), vis = sum ? R.ttft : R.first;
      fmtOut(); plot.redraw();
      r('out').innerHTML = stat(secs(R.ttft), 'TTFT', 'acc') + stat(secs(vis), sum ? 'isi pertama terlihat (ringkasan thinking)' : 'jawaban pertama terlihat', R.first - R.ttft > 1 && !sum ? 'bad' : '') + stat(secs(R.total), 'latensi total') + stat(nf(R.unc, 0), 'token di-prefill (tak ter-cache)', 'cyan') + stat(nf(1000 / st.tpot, 1) + ' token/dtk', 'kecepatan decode per pengguna') + stat(nf((vis / R.total) * 100, 1) + '%', 'porsi waktu sebelum isi pertama');
      show(r('src'), active === 'laptop');
    };
    const pick = (k) => { active = k; c('preset').value = k; if (k !== 'custom') st = Object.assign({}, WF_PRESETS[k]); setSliders(); compute(); };
    c('preset').addEventListener('change', () => pick(c('preset').value));
    c('view').addEventListener('change', () => { view = c('view').value; plot.redraw(); });
    c('sum').addEventListener('change', () => { sum = c('sum').checked; compute(); });
    el.addEventListener('input', (e) => {
      const t = e.target, k = t.dataset.c; if (!k || t.type !== 'range') return;
      const v = +t.value;
      if (k === 'P') st.P = v <= 0 ? 0 : sig3(10 ** v); else if (k === 'c') st.c = v / 100; else if (k === 'S') st.S = sig3(10 ** v); else st[k] = v;
      if (active !== 'custom') { active = 'custom'; c('preset').value = 'custom'; }
      compute();
    });
    st = Object.assign({}, WF_PRESETS.chat);
    pick('chat');
  });

  /* =====================================================================
     HERO — dua permintaan nyata (prompt 794 token): panggilan pertama vs prefix cache
     ===================================================================== */
  const HERO_LANES = [
    { name: 'panggilan pertama', short: 'pertama', ttft: 4.094797, tpot: 0.0277025, n: 58, total: 5.673838, pre: 'prefill 726 token baru' },
    { name: 'prompt sama diulang (prefix cache)', short: 'diulang', ttft: 0.0384743, tpot: 0.0271683, n: 58, total: 1.587065, pre: 'cache: 793 token' },
  ];
  M.HERO_LANES = HERO_LANES;
  VAI.lab('hero-m39', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', el.getAttribute('aria-label') || 'Linimasa dua permintaan');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'llama-server b13683 · Qwen3-0.6B Q4_0 · laptop kursus · diukur 24 Des 2026'; el.appendChild(cap);
    const ctx = cv.getContext('2d'); let w = 400, h = 320, T = 0, visible = true, raf = 0, last = 0, hold = 0;
    const TEND = 6.0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const th = Plot.theme(), fs = w < 420 ? 11.5 : 13, x0 = 18, x1 = w - 18, capH = (cap.offsetHeight || 22) + 14, sx = (t) => x0 + ((x1 - x0) * Math.min(t, TEND)) / TEND;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Prompt 794 token, dua kali dikirim', 'Prompt 794 token, 2×'], w - 32, { size: fs + 2, weight: 700, theme: th }), 16, 28, { theme: th, size: fs + 2, weight: 700, color: th.ink });
      Plot.text(ctx, Plot.fitText(ctx, [`detik ${nfx(Math.min(T, TEND), 2)} · token pertama menunggu prefill`, `detik ${nfx(Math.min(T, TEND), 2)}`], w - 32, { size: fs, weight: 650, theme: th }), 16, 50, { theme: th, size: fs, weight: 650, color: th.accent });
      const top = 76, avail = h - top - capH - 44, laneH = Math.max(46, Math.min(84, avail / 2));
      HERO_LANES.forEach((L, k) => {
        const y = top + k * laneH, bh = Math.min(26, laneH - 30);
        Plot.text(ctx, Plot.fitText(ctx, [L.name, L.short], w - 32, { size: 12, weight: 650, theme: th }), x0, y + 12, { theme: th, size: 12, weight: 650, color: th.ink2 });
        const yb = y + 18, preEnd = Math.min(T, L.ttft);
        ctx.save(); ctx.globalAlpha = 0.18; ctx.fillStyle = th.cyan; Plot.rrect(ctx, x0, yb, Math.max(2, sx(L.ttft) - x0), bh, 4); ctx.fill(); ctx.restore();
        ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = th.cyan; Plot.rrect(ctx, x0, yb, Math.max(2, sx(preEnd) - x0), bh, 4); ctx.fill(); ctx.restore();
        if (sx(L.ttft) - x0 > 120) Plot.text(ctx, Plot.fitText(ctx, [L.pre, 'prefill'], Math.max(40, sx(preEnd) - x0 - 12), { size: 11, weight: 650, theme: th }), x0 + 8, yb + bh / 2 + 4, { theme: th, size: 11, color: sx(preEnd) - x0 > 70 ? onFill(th) : th.ink2, weight: 650 });
        let got = 0;
        for (let i = 0; i < L.n; i++) { const t = L.ttft + i * L.tpot; if (t > T) break; got++; const x = sx(t); ctx.fillStyle = th.accent; ctx.fillRect(x, yb + 2, Math.max(1.2, ((x1 - x0) * L.tpot) / TEND - 0.8), bh - 4); }
        const done = T >= L.total, ttftTxt = T >= L.ttft ? `TTFT ${nfx(L.ttft, 2)} dtk` : 'menunggu…';
        Plot.text(ctx, Plot.fitText(ctx, [`${ttftTxt} · token ${got}/${L.n}${done ? ' · selesai ' + nfx(L.total, 2) + ' dtk' : ''}`, `${ttftTxt} · ${got}/${L.n}`], w - 32, { size: 11.5, theme: th }), x0, yb + bh + 15, { theme: th, size: 11.5, mono: true, color: T >= L.ttft ? th.ink : th.muted });
      });
      const yAx = top + 2 * laneH + 4;
      ctx.strokeStyle = th.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, yAx); ctx.lineTo(x1, yAx); ctx.stroke();
      [0, 1, 2, 3, 4, 5, 6].forEach((t) => { const x = sx(t); ctx.beginPath(); ctx.moveTo(x, yAx); ctx.lineTo(x, yAx + 4); ctx.stroke(); Plot.text(ctx, String(t), x, yAx + 16, { theme: th, size: 10.5, mono: true, align: 'center' }); });
      const xp = sx(T); ctx.save(); ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(xp, top - 4); ctx.lineTo(xp, yAx); ctx.stroke(); ctx.restore();
      Plot.text(ctx, Plot.fitText(ctx, ['TTFT + 57 × TPOT = 4,09 + 1,58 = 5,67 dtk', '4,09 + 57 × 0,0277 = 5,67 dtk'], w - 32, { size: fs - 1, theme: th }), 16, yAx + 34, { theme: th, size: fs - 1, color: th.ink2 });
    };
    const loop = (now) => {
      if (!visible) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now;
      if (T < TEND) T = Math.min(TEND, T + dt); else { hold += dt; if (hold > 2.2) { hold = 0; T = 0; } }
      draw(); raf = requestAnimationFrame(loop);
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting && !reduced(); cancelAnimationFrame(raf); if (visible) { last = 0; raf = requestAnimationFrame(loop); } }).observe(el);
    size(); T = reduced() ? TEND : 0; draw();
  }, { eager: true });

  /* =====================================================================
     2. CONTINUOUS BATCHING (R39 §7.2; SIM.batching = port sims.py)
     ===================================================================== */
  const LAM_POINTS = [2, 5, 10, 20, 40, 60, 120, 200];
  /** slotSegments(hasil SIM.batching.run) → [{slot, t0, t1, q, pad}] (ms) untuk Gantt */
  const slotSegments = (res) => {
    const R = res.reqs, it0 = new Map(res.iters.map((it) => [it.t1, it.t0])), segs = [];
    if (res.policy === 'static') {
      const groups = new Map();
      R.forEach((x, q) => { if (!groups.has(x.first)) groups.set(x.first, []); groups.get(x.first).push(q); });
      groups.forEach((qs, first) => { const b0 = it0.get(first), b1 = Math.max(...qs.map((q) => R[q].last)); qs.forEach((q, slot) => { segs.push({ slot, t0: b0, t1: R[q].last, q, pad: false }); if (R[q].last < b1) segs.push({ slot, t0: R[q].last, t1: b1, q, pad: true }); }); });
    } else {
      const order = R.map((x, q) => q).sort((a, b) => R[a].first - R[b].first || a - b), busy = [];
      order.forEach((q) => { const t0 = it0.get(R[q].first); let s = busy.findIndex((e) => e <= t0 + 1e-9); if (s < 0) { s = busy.length; busy.push(0); } busy[s] = R[q].last; segs.push({ slot: s, t0, t1: R[q].last, q, pad: false }); });
    }
    return segs;
  };
  M.slotSegments = slotSegments;
  const batchCache = new Map();
  const runBoth = (lam, bmax, seed, n, pShort) => {
    const key = [lam, bmax, seed, n, pShort].join('|');
    if (!batchCache.has(key)) { const q = SIM.batching.requests({ n, lambda: lam, seed, pShort: pShort == null ? 0.7 : pShort }); batchCache.set(key, { S: SIM.batching.run(q, { policy: 'static', Bmax: bmax }), C: SIM.batching.run(q, { policy: 'continuous', Bmax: bmax }) }); if (batchCache.size > 120) batchCache.delete(batchCache.keys().next().value); }
    return batchCache.get(key);
  };
  M.runBoth = runBoth;

  VAI.lab('lab-continuous-batching', (el) => {
    const { c, r } = kit(el); let st = null;
    const tip = makeTip(r('gantt').parentElement);
    const PAL = (th) => [th.cyan, th.violet, th.green, th.yellow, th.accent, th.orange];
    let gantt = null;
    gantt = Plot.mount(r('gantt'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const pols = st.pol === 'both' ? ['static', 'continuous'] : [st.pol], gap = 30, lw = w < 560 ? 70 : 92, x0 = lw, x1 = w - 10;
      const tMax = Math.max(...pols.map((p) => (p === 'static' ? st.res.S : st.res.C).tEnd)), sx = (t) => x0 + ((x1 - x0) * t) / tMax;
      const panelH = (h - 46 - gap * pols.length) / pols.length, pad = hatch(ctx, th.muted, null, 6), pal = PAL(th);
      st.hit = [];
      pols.forEach((p, k) => {
        const res = p === 'static' ? st.res.S : st.res.C, segs = p === 'static' ? st.segS : st.segC, y0 = gap + k * (panelH + gap), rowH = panelH / st.bmax;
        Plot.text(ctx, Plot.fitText(ctx, [`${p === 'static' ? 'Batch statis' : 'Continuous batching'}: ${nfx(res.throughput, 2)} token/dtk · TTFT rata-rata ${nfx(res.ttftMean, 2)} ms`, `${p === 'static' ? 'Statis' : 'Continuous'}: ${nf(res.throughput, 0)} tok/dtk`], w - 8, { size: 12, weight: 650, theme: th }), 4, y0 - 9, { theme: th, size: 12, weight: 650, color: p === 'static' ? th.ink2 : th.ink });
        Plot.text(ctx, `${st.bmax} slot`, lw - 8, y0 + panelH / 2 + 4, { theme: th, size: 11, align: 'right', mono: true });
        ctx.save(); ctx.fillStyle = th.panel2; ctx.fillRect(x0, y0, x1 - x0, panelH); ctx.restore();
        segs.forEach((g) => {
          const xa = sx(g.t0), xb = sx(g.t1), y = y0 + g.slot * rowH;
          ctx.fillStyle = g.pad ? pad : pal[g.q % pal.length]; ctx.globalAlpha = g.pad ? 1 : 0.85;
          ctx.fillRect(xa, y + (rowH > 4 ? 0.5 : 0), Math.max(0.6, xb - xa - (rowH > 4 ? 0.6 : 0)), Math.max(0.8, rowH - (rowH > 4 ? 1 : 0)));
          ctx.globalAlpha = 1;
          if (rowH >= 3) st.hit.push([xa, y, xb, y + rowH, g, p]);
        });
      });
      const yA = gap + pols.length * (panelH + gap) - gap + 6;
      Plot.ticks(0, tMax / 1000, Math.max(2, Math.floor((x1 - x0) / 80))).forEach((t) => { const x = sx(t * 1000); ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(x + 0.5, yA); ctx.lineTo(x + 0.5, yA + 4); ctx.stroke(); Plot.text(ctx, nf(t, 1), x, yA + 15, { theme: th, size: 10.5, mono: true, align: 'center' }); });
      Plot.text(ctx, 'waktu simulasi (detik)', x0 + (x1 - x0) / 2, yA + 30, { theme: th, size: 10.5, align: 'center' });
    }, { height: 360 });
    r('gantt').addEventListener('mousemove', (e) => {
      if (!st || !st.hit) return; const p = gantt.pos(e), hit = st.hit.find(([a, b, cc, d]) => p.x >= a && p.x <= cc && p.y >= b && p.y <= d);
      if (!hit) { tip.hide(); return; }
      const g = hit[4], R = (hit[5] === 'static' ? st.res.S : st.res.C).reqs[g.q];
      tip.show(g.pad ? `<b>Slot menganggur</b><br>permintaan #${g.q} selesai di ${nf(R.last / 1000, 3)} dtk, tetapi batch belum selesai sampai ${nf(g.t1 / 1000, 3)} dtk` : `<b>Permintaan #${g.q}</b> (${hit[5] === 'static' ? 'statis' : 'continuous'})<br>tiba ${nf(R.arr / 1000, 3)} dtk · prompt ${R.p} · keluaran ${R.o} token<br>TTFT ${nf(R.first - R.arr, 1)} ms · selesai ${nf(R.last / 1000, 3)} dtk`, p.x, p.y);
    });
    r('gantt').addEventListener('mouseleave', () => tip.hide());
    const curve = (key, title, log) => {
      let p = null;
      p = Plot.mount(r(key), ({ ctx, w, h, theme: th }) => {
        if (!st) return;
        const a = Plot.area(w, h, { l: 50, r: 10, t: 24, b: 34 }), xs = LAM_POINTS, S = st.curve.map((q) => q[key === 'thr' ? 'thrS' : 'p95S']), C = st.curve.map((q) => q[key === 'thr' ? 'thrC' : 'p95C']);
        const yAll = S.concat(C), ymin = log ? Math.max(1, Math.min(...yAll) * 0.7) : 0, ymax = Math.max(...yAll) * (log ? 1.8 : 1.12);
        const { sx, sy } = Plot.axes(ctx, a, { x: [1, 200], y: [ymin, ymax], xlog: true, ylog: log, theme: th, xticks: [1, 10, 100], yfmt: (v) => Plot.fmt(v) });
        Plot.text(ctx, Plot.fitText(ctx, [title, title.split(' (')[0]], w - 8, { size: 11.5, weight: 650, theme: th }), 4, 13, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
        Plot.line(ctx, xs, S, sx, sy, { color: th.muted, width: 2, dash: [5, 4], clip: a }); Plot.line(ctx, xs, C, sx, sy, { color: th.accent, width: 2.2, clip: a });
        xs.forEach((x, i) => { Plot.dot(ctx, sx(x), sy(S[i]), 2.6, th.muted); Plot.dot(ctx, sx(x), sy(C[i]), 2.8, th.accent); });
        const xl = sx(Math.max(1, st.lam)); ctx.save(); ctx.strokeStyle = th.ink2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(xl, a.y0); ctx.lineTo(xl, a.y1); ctx.stroke(); ctx.restore();
        Plot.text(ctx, 'λ (permintaan/dtk, log)', a.x0 + a.w / 2, h - 4, { theme: th, size: 10.5, align: 'center' });
        Plot.legend(ctx, [{ label: 'statis', color: th.muted, dash: [5, 4] }, { label: 'continuous', color: th.accent }], a.x0 + 6, a.y0 + 12, th);
      }, { height: 230 });
      return p;
    };
    const thrP = curve('thr', 'Throughput (token/dtk) vs laju kedatangan', false), p95P = curve('p95', 'TTFT p95 (ms, log) vs laju kedatangan', true);
    const compute = () => {
      const lam = +c('lam').value, bmax = +c('bmax').value, seed = +c('seed').value, n = +c('n').value, pol = c('pol').value;
      const res = runBoth(lam, bmax, seed, n), segS = slotSegments(res.S), segC = slotSegments(res.C);
      const curveKey = [bmax, seed, n].join('|');
      if (!st || st.curveKey !== curveKey) st = Object.assign(st || {}, { curve: LAM_POINTS.map((L) => { const q = runBoth(L, bmax, seed, n); return { thrS: q.S.throughput, thrC: q.C.throughput, p95S: q.S.ttftP95, p95C: q.C.ttftP95 }; }), curveKey });
      Object.assign(st, { lam, bmax, seed, n, pol, res, segS, segC });
      const panels = pol === 'both' ? 2 : 1, ph = Math.max(70, Math.min(180, bmax * 4.2));
      gantt.setHeight(panels * (ph + 30) + 46); thrP.redraw(); p95P.redraw();
      const S = res.S, C = res.C, padT = segS.filter((g) => g.pad).reduce((a, g) => a + g.t1 - g.t0, 0), busyT = segS.reduce((a, g) => a + g.t1 - g.t0, 0);
      const rows = [['throughput (token/dtk)', S.throughput, C.throughput, 1], ['TTFT rata-rata (ms)', S.ttftMean, C.ttftMean, -1], ['TTFT p95 (ms)', S.ttftP95, C.ttftP95, -1], ['latensi rata-rata (ms)', S.latMean, C.latMean, -1], ['latensi p95 (ms)', S.latP95, C.latP95, -1], ['semua selesai (dtk)', S.tEnd / 1000, C.tEnd / 1000, -1]];
      r('tbl').innerHTML = `<div style="overflow-x:auto"><table class="m39-tbl"><thead><tr><th>metrik</th><th>statis</th><th>continuous</th></tr></thead><tbody>${rows.map(([nm, a, b, dir]) => { const better = dir > 0 ? (b > a + 1e-9 ? 1 : a > b + 1e-9 ? 0 : -1) : (b < a - 1e-9 ? 1 : a < b - 1e-9 ? 0 : -1); return `<tr><td>${nm}</td><td class="${better === 0 ? 'm39-win' : ''}">${nfx(a, 2)}</td><td class="${better === 1 ? 'm39-win' : ''}">${nfx(b, 2)}</td></tr>`; }).join('')}</tbody></table></div><p class="small muted mb0">n = ${n}, λ = ${lam}/dtk, Bmax = ${bmax}, seed ${seed}. Persentil nearest-rank. Model waktu iterasi ilustratif: 8,0 + 0,1·n_seq + 0,03·token_prefill ms.</p>`;
      r('out').innerHTML = stat(nfx(C.throughput / S.throughput, 2) + '×', 'throughput continuous ÷ statis', 'acc') + stat(nfx(S.ttftMean / Math.max(1e-9, C.ttftMean), 1) + '×', 'TTFT rata-rata statis ÷ continuous', 'cyan') + stat(nf((padT / Math.max(1, busyT)) * 100, 1) + '%', 'waktu slot statis yang menganggur (padding)', padT > 0 ? 'bad' : '') + stat(nf(S.iters.length, 0) + ' vs ' + nf(C.iters.length, 0), 'jumlah iterasi statis vs continuous');
      gantt.redraw();
    };
    c('light').addEventListener('click', () => { c('lam').value = 5; c('seed').value = 11; c('bmax').value = 16; c('n').value = 200; VAI.refreshControls(el); compute(); });
    c('reset').addEventListener('click', () => { c('lam').value = 20; c('seed').value = 7; c('bmax').value = 32; c('n').value = 200; c('pol').value = 'both'; VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 40));
    c('pol').addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     3. MEMORI KV: BERSAMBUNG vs BERHALAMAN (R39 §7.3; port kv_sim dari sims.py + alamat fisik untuk peta)
     ===================================================================== */
  const KV_SCEN = [[0, 0, 'sys', 64, 20, 40, 128], [1, 0, 'sys', 64, 8, 12, 128], [2, 1, null, 0, 100, 30, 128], [3, 2, 'sys', 64, 30, 60, 128], [4, 3, null, 0, 40, 10, 128], [5, 4, 'sys', 64, 12, 25, 128], [6, 5, null, 0, 70, 50, 128], [7, 6, 'sys', 64, 5, 8, 128], [8, 8, 'sys', 64, 44, 35, 128], [9, 9, null, 0, 24, 90, 128], [10, 10, 'sys', 64, 16, 20, 128], [11, 12, null, 0, 60, 15, 128]];
  /**
   * kvSim(mode, BLK = 16, TOTAL = 512) → {makespan, waitMean, peak, utilMean, logiMean, preempt, finish, t20, frames, util, logi, stuck}
   * mode: 'bersambung-max' | 'bersambung-oracle' | 'berhalaman' | 'berhalaman+awalan'. Satu langkah = satu iterasi; g = token keluaran
   * yang sudah dibuat. Penghitungan identik dengan kv_sim riset; alamat fisik (first-fit / blok bebas terkecil) ditambahkan untuk peta.
   */
  const kvSim = (mode, BLK = 16, TOTAL = 512) => {
    const R = KV_SCEN.map(([id, arr, pid, pl, ul, o, m]) => ({ id, arr, pid, pl, ul, o, m, p: pl + ul, g: 0, blocks: [] }));
    const contig = mode.startsWith('bersambung'), NB = TOTAL / BLK, waiting = [], running = [], waits = [], util = [], logi = [], frames = [];
    const owner = new Array(TOTAL).fill(-1), blockOwner = new Array(NB).fill(null), shared = {};
    let t = 0, nxt = 0, preempt = 0, peak = 0, freeBlocks = NB, t20 = null, stuck = false;
    const sbOf = (r) => (mode === 'berhalaman+awalan' && r.pid ? Math.floor(r.pl / BLK) : 0);
    const privNeed = (r, ntok) => Math.ceil((r.p - sbOf(r) * BLK + ntok) / BLK);
    const take = (who) => { const i = blockOwner.indexOf(null); blockOwner[i] = who; freeBlocks--; return i; };
    const release = (r) => {
      if (contig) { for (let i = r.start; i < r.start + r.res; i++) owner[i] = -1; return; }
      r.blocks.forEach((b) => { blockOwner[b] = null; }); freeBlocks += r.blocks.length; r.blocks = [];
      if (sbOf(r)) { const S = shared[r.pid]; S.ref--; if (S.ref === 0) { S.blocks.forEach((b) => { blockOwner[b] = null; }); freeBlocks += S.blocks.length; delete shared[r.pid]; } }
    };
    while (nxt < R.length || waiting.length || running.length) {
      while (nxt < R.length && R[nxt].arr <= t) waiting.push(R[nxt++]);
      while (waiting.length) {                                          // admisi FCFS; berhenti di yang pertama tidak muat
        const r = waiting[0];
        if (contig) {
          const need = r.p + (mode === 'bersambung-max' ? r.m : r.o); let start = -1, run = 0;
          for (let i = 0; i < TOTAL; i++) { run = owner[i] < 0 ? run + 1 : 0; if (run === need) { start = i - need + 1; break; } }
          if (start < 0) break;
          for (let i = start; i < start + need; i++) owner[i] = r.id;
          r.start = start; r.res = need;
        } else {
          const sb = sbOf(r), addSh = sb && !shared[r.pid] ? sb : 0, priv = privNeed(r, r.g + 1);
          if (addSh + priv > freeBlocks) break;
          if (sb) { if (shared[r.pid]) shared[r.pid].ref++; else { shared[r.pid] = { n: sb, ref: 1, blocks: [] }; for (let k = 0; k < sb; k++) shared[r.pid].blocks.push(take({ sh: r.pid })); } }
          r.blocks = []; for (let k = 0; k < priv; k++) r.blocks.push(take({ id: r.id }));
        }
        waiting.shift(); r.admit = t; running.push(r);
        if (r.firstAdmit == null) { r.firstAdmit = t; waits.push(t - r.arr); }
      }
      if (!contig) {                                                    // pertumbuhan; habis → preempt yang termuda
        for (const r of running.slice()) {
          if (!running.includes(r)) continue;
          while (privNeed(r, r.g + 1) > r.blocks.length) {
            if (freeBlocks > 0) r.blocks.push(take({ id: r.id }));
            else {
              const v = running.reduce((a, b) => (b.admit > a.admit || (b.admit === a.admit && b.id > a.id) ? b : a));
              running.splice(running.indexOf(v), 1); release(v); preempt++; waiting.unshift(v);
              if (v === r) break;
            }
          }
        }
      }
      peak = Math.max(peak, running.length);
      const stored = running.reduce((a, r) => a + r.p - sbOf(r) * BLK + r.g + 1, 0) + Object.values(shared).reduce((a, S) => a + S.n * BLK, 0);
      const logical = running.reduce((a, r) => a + r.p + r.g + 1, 0);
      util.push(stored / TOTAL); logi.push(logical / TOTAL);
      frames.push({ t, run: running.map((r) => ({ id: r.id, p: r.p, g: r.g, o: r.o, start: r.start, res: r.res, blocks: r.blocks.slice(), pid: sbOf(r) ? r.pid : null, sb: sbOf(r) })), wait: waiting.map((r) => r.id), shared: Object.fromEntries(Object.entries(shared).map(([k, S]) => [k, { blocks: S.blocks.slice(), ref: S.ref }])), free: contig ? owner.filter((x) => x < 0).length : freeBlocks, stored, logical, preempt });
      if (t === 20) {
        t20 = { aktif: running.map((r) => r.id).sort((a, b) => a - b), logis: logical, fisik: stored };
        if (contig) { const holes = []; let s0 = null; for (let i = 0; i <= TOTAL; i++) { const fr = i < TOTAL && owner[i] < 0; if (fr && s0 === null) s0 = i; if (!fr && s0 !== null) { holes.push([s0, i - s0]); s0 = null; } } t20.holes = holes; }
        else { t20.blokBebas = freeBlocks; t20.bersama = Object.fromEntries(Object.entries(shared).map(([k, S]) => [k, [S.n, S.ref]])); }
      }
      t++;
      running.forEach((r) => { r.g++; });
      running.filter((r) => r.g >= r.o).forEach((r) => { running.splice(running.indexOf(r), 1); r.end = t; release(r); });
      if (t > 5000) { stuck = true; break; }
    }
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    return { mode, BLK, makespan: t, waitMean: mean(waits), peak, utilMean: mean(util), logiMean: mean(logi), preempt, finish: Object.fromEntries(R.map((r) => [r.id, r.end])), t20, frames, util, logi, stuck };
  };
  M.kvSim = kvSim;
  const KV_COL = (id, th) => `hsl(${(id * 47 + 190) % 360} ${th.dark ? '62%' : '58%'} ${th.dark ? '58%' : '44%'})`;
  const KV_MODES = { 'bersambung-max': 'bersambung, pesan p + 128', 'bersambung-oracle': 'bersambung, pesan p + o (oracle)', berhalaman: 'berhalaman', 'berhalaman+awalan': 'berhalaman + berbagi awalan' };

  VAI.lab('lab-kv-berhalaman', (el) => {
    const { c, r, o } = kit(el); let sim = null, t = 20, playing = false, visible = true, acc = 0, last = 0, hit = null;
    const tip = makeTip(r('mem').parentElement);
    let memP = null, utilP = null;
    memP = Plot.mount(r('mem'), ({ ctx, w, theme: th }) => {
      if (!sim) return;
      const F = sim.frames[Math.min(t, sim.frames.length - 1)], cols = 32, rows = 16, x0 = 34, cw = Math.max(6, Math.min(18, (w - x0 - 8) / cols)), ch = cw, y0 = 30, BLK = sim.BLK, contig = sim.mode.startsWith('bersambung');
      Plot.text(ctx, Plot.fitText(ctx, [`Langkah ${t} · ${KV_MODES[sim.mode]} · blok ${BLK} token`, `langkah ${t}`], w - 8, { size: 12, weight: 650, theme: th }), 4, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const cell = new Array(512).fill(null), res = hatch(ctx, th.muted, null, 5), frag = hatch(ctx, th.line2, null, 4), shp = hatch(ctx, th.bg, th.ink2, 6);
      if (contig) F.run.forEach((q) => { for (let k = 0; k < q.res; k++) cell[q.start + k] = { id: q.id, filled: k < q.p + q.g + 1, tok: k, q }; });
      else {
        Object.entries(F.shared).forEach(([pid, S]) => S.blocks.forEach((b, j) => { for (let k = 0; k < BLK; k++) cell[b * BLK + k] = { sh: pid, ref: S.ref, tok: j * BLK + k, filled: true }; }));
        F.run.forEach((q) => { let left = q.p - q.sb * BLK + q.g + 1; q.blocks.forEach((b, j) => { for (let k = 0; k < BLK; k++) cell[b * BLK + k] = { id: q.id, filled: left - j * BLK > k, tok: q.sb * BLK + j * BLK + k, q, frag: left - j * BLK <= k }; }); });
      }
      for (let i = 0; i < 512; i++) {
        const cx = x0 + Math.floor(i / rows) * cw, cy = y0 + (i % rows) * ch, e = cell[i];
        if (!e) { ctx.strokeStyle = th.line; ctx.lineWidth = 1; ctx.strokeRect(cx + 0.5, cy + 0.5, cw - 1, ch - 1); continue; }
        if (e.sh) { ctx.fillStyle = shp; ctx.globalAlpha = 0.85; ctx.fillRect(cx, cy, cw - 0.5, ch - 0.5); ctx.globalAlpha = 1; continue; }
        if (e.filled) { ctx.fillStyle = KV_COL(e.id, th); ctx.fillRect(cx, cy, cw - 0.5, ch - 0.5); }
        else { ctx.fillStyle = e.frag ? frag : res; ctx.fillRect(cx, cy, cw - 0.5, ch - 0.5); ctx.strokeStyle = KV_COL(e.id, th); ctx.globalAlpha = 0.6; ctx.strokeRect(cx + 0.5, cy + 0.5, cw - 1.5, ch - 1.5); ctx.globalAlpha = 1; }
      }
      if (!contig) {                                                    // batas blok + label refcount
        ctx.strokeStyle = th.ink2; ctx.globalAlpha = 0.35; ctx.lineWidth = 1;
        for (let b = 0; b <= 512 / BLK; b++) { const i = b * BLK, cx = x0 + Math.floor(i / rows) * cw, cy = y0 + (i % rows) * ch; ctx.beginPath(); if (BLK >= 16) { ctx.moveTo(cx + 0.5, y0); ctx.lineTo(cx + 0.5, y0 + rows * ch); } else { ctx.moveTo(cx, cy + 0.5); ctx.lineTo(cx + cw, cy + 0.5); } ctx.stroke(); }
        ctx.globalAlpha = 1;
        Object.values(F.shared).forEach((S) => S.blocks.forEach((b) => { const i = b * BLK, cx = x0 + Math.floor(i / rows) * cw, cy = y0 + (i % rows) * ch; { const fs = Math.min(12, cw * 0.75); ctx.save(); ctx.fillStyle = th.bg; ctx.globalAlpha = 0.85; Plot.rrect(ctx, cx + 1, cy + 2, cw - 2.5, fs + 4, 3); ctx.fill(); ctx.restore(); Plot.text(ctx, '×' + S.ref, cx + cw / 2, cy + fs + 2, { theme: th, size: fs, weight: 750, align: 'center', color: th.ink }); } }));
      }
      for (let k = 0; k <= 31; k += 8) Plot.text(ctx, String(k * 16), x0 + k * cw, y0 + rows * ch + 13, { theme: th, size: 10, mono: true });
      Plot.text(ctx, w < 560 ? '511' : 'alamat 511', x0 + cols * cw, y0 + rows * ch + 13, { theme: th, size: 10, mono: true, align: 'right' });
      const ly = y0 + rows * ch + 30, items = [{ label: '1 sel = 1 token; warna = permintaan', color: KV_COL(3, th), mark: 'box' }, { label: contig ? 'arsir: dipesan, belum terisi' : 'arsir: sisa blok (fragmentasi internal)', color: th.muted, mark: 'box' }];
      if (!contig) items.push({ label: 'abu bergaris: blok awalan bersama (×refcount)', color: th.ink2, mark: 'box' });
      const nRows = Plot.legendWrap(ctx, items, 4, ly, w - 8, th);
      hit = { x0, y0, cw, ch, cell };
      const need = ly + 16 * nRows + 4; if (memP && Math.abs(memP.h - need) > 2) requestAnimationFrame(() => memP.setHeight(need));
    }, { height: 360 });
    r('mem').addEventListener('mousemove', (e) => {
      if (!hit) return; const p = memP.pos(e), col = Math.floor((p.x - hit.x0) / hit.cw), row = Math.floor((p.y - hit.y0) / hit.ch);
      if (col < 0 || col > 31 || row < 0 || row > 15) { tip.hide(); return; }
      const i = col * 16 + row, en = hit.cell[i];
      tip.show(!en ? `<b>Slot ${i}</b><br>bebas` : en.sh ? `<b>Slot ${i}</b>: blok awalan bersama "${en.sh}"<br>token awalan ke-${en.tok} · refcount ${en.ref}` : `<b>Slot ${i}</b>: permintaan #${en.id}<br>${en.filled ? `token ke-${en.tok} dari ${en.q.p + en.q.g + 1} tersimpan` : en.frag ? 'sisa blok terakhir: fragmentasi internal' : 'dipesan untuk token masa depan (belum terisi)'}<br>prompt ${en.q.p} · keluaran ${en.q.g}/${en.q.o}`, p.x, p.y);
    });
    r('mem').addEventListener('mouseleave', () => tip.hide());
    utilP = Plot.mount(r('util'), ({ ctx, w, h, theme: th }) => {
      if (!sim) return;
      const a = Plot.area(w, h, { l: 44, r: 10, t: 26, b: 30 }), n = sim.util.length, ym = Math.max(1.1, Math.max(...sim.logi) * 1.08);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, Math.max(1, n)], y: [0, ym], theme: th, yticks: [0, 0.5, 1, 1.5].filter((v2) => v2 <= ym), yfmt: (v) => nf(v, 1) });
      Plot.line(ctx, null, sim.util, sx, sy, { color: th.cyan, width: 2, clip: a }); Plot.line(ctx, null, sim.logi, sx, sy, { color: th.accent, width: 2, dash: [5, 4], clip: a });
      const xl = sx(t); ctx.save(); ctx.strokeStyle = th.ink2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(xl, a.y0); ctx.lineTo(xl, a.y1); ctx.stroke(); ctx.restore();
      Plot.legend(ctx, [{ label: 'utilisasi fisik', color: th.cyan }, { label: 'token logis / slot', color: th.accent, dash: [5, 4] }], a.x0 + 4, 14, th);
      Plot.text(ctx, 'langkah', a.x1, h - 4, { theme: th, size: 10.5, align: 'right' });
    }, { height: 170 });
    const draw = () => {
      if (!sim) return;
      const F = sim.frames[Math.min(t, sim.frames.length - 1)], contig = sim.mode.startsWith('bersambung');
      o('t').textContent = `${t} / ${sim.frames.length - 1}`;
      memP.redraw(); utilP.redraw();
      r('queue').innerHTML = `<h4>Langkah ${t}</h4><p class="small mb0"><b>Berjalan (${F.run.length}):</b> ${F.run.map((q) => `<span style="color:${KV_COL(q.id, Plot.theme())}">#${q.id}</span> <span class="muted">(p ${q.p}, token ${q.g}/${q.o})</span>`).join(' · ') || '—'}</p><p class="small mb0"><b>Menunggu (${F.wait.length}):</b> ${F.wait.map((id) => '#' + id).join(', ') || '—'}</p><p class="small muted mb0">${contig ? `slot bebas ${F.free} dari 512` : `blok bebas ${F.free} dari ${512 / sim.BLK}`} · preemption sejauh ini ${F.preempt}</p>`;
      r('out').innerHTML = stat(nf(F.run.length, 0), 'permintaan berjalan', 'acc') + stat(nf(F.stored / 512 * 100, 1) + '%', 'utilisasi fisik langkah ini') + stat(nfx(F.logical / 512, 3), 'token logis per slot', 'cyan') + stat(nf(sim.makespan, 0), 'langkah sampai semua selesai') + stat(nfx(sim.waitMean, 3), 'tunggu rata-rata (langkah)') + stat(nf(sim.peak, 0), 'konkurensi puncak') + stat(nf(sim.preempt, 0), 'preemption total', sim.preempt ? 'bad' : '');
    };
    const rebuild = () => { sim = kvSim(c('mode').value, +c('blk').value); c('t').max = sim.frames.length - 1; t = Math.min(t, sim.frames.length - 1); c('t').value = t; VAI.refreshControls(el); draw(); };
    const setT = (v) => { t = Math.max(0, Math.min(sim.frames.length - 1, v)); c('t').value = t; VAI.refreshControls(el); draw(); };
    const loop = (now) => {
      if (!playing || !visible) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now; acc += dt * +c('speed').value;
      if (acc >= 1) { const k = Math.floor(acc); acc -= k; if (t + k >= sim.frames.length - 1) { setT(sim.frames.length - 1); playing = false; c('play').textContent = 'Putar'; return; } setT(t + k); }
      requestAnimationFrame(loop);
    };
    c('play').addEventListener('click', () => { if (!sim) return; if (!playing && t >= sim.frames.length - 1) setT(0); playing = !playing; c('play').textContent = playing ? 'Jeda' : 'Putar'; if (playing) { last = 0; requestAnimationFrame(loop); } });
    c('next').addEventListener('click', () => { playing = false; c('play').textContent = 'Putar'; setT(t + 1); });
    c('t20').addEventListener('click', () => { playing = false; c('play').textContent = 'Putar'; setT(20); });
    c('t').addEventListener('input', () => setT(+c('t').value));
    c('mode').addEventListener('change', rebuild); c('blk').addEventListener('change', rebuild);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && playing) { last = 0; requestAnimationFrame(loop); } }).observe(el);
    rebuild();
  });

  /* =====================================================================
     4. TOPOLOGI SERVING 3D (R39 §7.4): simulasi peristiwa diskret + Little/Erlang C analitik
     ===================================================================== */
  /** Erlang C (M/M/c): peluang menunggu; rekursi Erlang B yang stabil */
  const erlangC = (c, a) => { if (a >= c) return 1; let b = 1; for (let k = 1; k <= c; k++) b = (a * b) / (k + a * b); return (c * b) / (c - a * (1 - b)); };
  /** waktu tunggu persentil-p (default 95) untuk N replika × slot; Infinity bila tidak stabil */
  const waitPct = (lam, S, N, slot, p = 0.95) => { const c = N * slot, a = lam * S; if (c <= 0 || a >= c) return { w: Infinity, C: 1, util: c > 0 ? a / c : Infinity }; const C = erlangC(c, a); return { w: C <= 1 - p ? 0 : Math.log(C / (1 - p)) / (c / S - lam), C, util: a / c }; };
  /** replika minimum: aturan utilisasi ⌈λS/(slot·ρmax)⌉ dan Erlang C untuk target persentil tunggu */
  const replicas = (lam, S, slot, target, rho = 0.8) => { const a = lam * S, rule = Math.ceil(a / (slot * rho)); for (let n = 1; n <= 200; n++) { const q = waitPct(lam, S, n, slot); if (q.w <= target) return { a, rule, n, C: q.C, w: q.w, util: q.util }; } return { a, rule, n: null }; };
  M.erlangC = erlangC; M.waitPct = waitPct; M.replicas = replicas;
  const TOPO_INFO = {
    klien: ['Klien / SDK', 'Mengirim permintaan, membaca SSE, retry dengan exponential backoff, memasang timeout.', 'Koneksi putus; parser SSE yang mengindeks choices[0] pada chunk usage yang choices-nya kosong; retry tanpa backoff yang memperparah lonjakan.'],
    gateway: ['Gateway LLM (dibahas di M46)', 'Autentikasi, kuota per pengguna, batas laju (429 + Retry-After), logging biaya. llama-server punya --api-key.', 'Kuota salah hitung; 429 berantai saat klien me-retry serentak; gateway sendiri menjadi titik gagal tunggal.'],
    lb: ['Load balancer / router permintaan', 'Memilih replika: round-robin, least-load, atau prefix-aware (kirim ke replika yang mungkin sudah menyimpan cache awalan). Mengandalkan health check (GET /health).', 'Replika mati masih diberi beban sampai health check berikutnya; least-load bisa "menyedot" lalu lintas ke replika rusak yang cepat menolak; cache tidak kena karena routing acak.'],
    replika: ['Replika mesin inferensi', 'Server API (template chat, tokenisasi, SSE), penjadwal (continuous batching, admisi, chunked prefill, preemption), manajer KV cache (blok, prefix cache, eviksi). Contoh flag: vLLM --max-num-seqs, llama-server -np.', 'Antrean membengkak dan TTFT p95 meledak; template chat salah atau tokenizer beda versi; KV penuh → preemption; cache bocor lintas tenant; cold start saat ditambah.'],
    gpu: ['GPU / eksekutor model', 'Forward pass, kernel attention, CUDA graph, speculative decoding; HBM menyimpan bobot dan KV cache (isi balok = slot terpakai).', 'OOM saat batch atau konteks terlalu besar; kernel tidak didukung GPU; GPU mati, error ECC, thermal throttling.'],
    obs: ['Observability', 'Metrik (TTFT/TPOT persentil, antrean, KV, cache hit, error), trace, log, alarm. vLLM dan llama-server membuka /metrics.', 'Metrik rata-rata menutupi ekor; alarm dipicu CPU, bukan antrean atau TTFT p95; tidak ada yang melihat sampai pengguna mengeluh.'],
  };
  /** createTopoSim(params, seed) → {step(dt), state}: Poisson, gateway token bucket, router, B slot per replika, health check */
  const createTopoSim = (P, seed = 39) => {
    const rnd = SIM.rng(seed).uniform, S0 = P.ttft + (P.n - 1) * (P.tpot / 1000);
    const mkRep = (i, ready = true, readyAt = 0) => ({ i, alive: true, detected: false, ready, readyAt, deadAt: null, busy: [], queue: [] });
    const st = { t: 0, reps: Array.from({ length: P.N }, (_, i) => mkRep(i)), bucket: P.R, nextArr: -Math.log(1 - rnd()) / P.lam, surgeUntil: -1, rr: 0, events: [], win: [], lost: 0, failedBeforeDet: 0, rejected: 0, served: 0, failed: 0, hits: 0, routed: 0, killAt: null };
    const lamNow = () => P.lam * (st.t < st.surgeUntil ? 3 : 1);
    const eligible = () => st.reps.filter((r) => r.ready && !(r.detected && !r.alive));
    const pick = () => {
      const E = eligible(); if (!E.length) return null;
      if (P.router === 'rr') { const r = E[st.rr % E.length]; st.rr++; return r; }
      if (P.router === 'll') return E.reduce((a, b) => (b.busy.length + b.queue.length < a.busy.length + a.queue.length ? b : a));
      return E[Math.floor(rnd() * 1e9) % E.length];                    // prefix-aware: hash awalan (acak seragam) → replika "rumah"
    };
    const start = (rep, q) => { const hit = q.hit, ttft = hit ? 0.1 * P.ttft : P.ttft, S = ttft + (P.n - 1) * (P.tpot / 1000); q.end = st.t + S; q.ttft = st.t - q.arr + ttft; rep.busy.push(q); st.win.push({ t: st.t, kind: 'ttft', v: q.ttft }); };
    const step = (dt) => {
      const tEnd = st.t + dt;
      while (true) {
        // peristiwa berikutnya: kedatangan, selesai layanan, health check, replika siap
        let tNext = st.nextArr, kind = 'arr';
        st.reps.forEach((r) => { r.busy.forEach((q) => { if (q.end < tNext) { tNext = q.end; kind = 'done'; } }); if (!r.ready && r.readyAt < tNext) { tNext = r.readyAt; kind = 'ready'; } });
        const hc = (Math.floor(st.t / P.tdet + 1e-9) + 1) * P.tdet; if (hc < tNext) { tNext = hc; kind = 'hc'; }
        if (tNext > tEnd) break;
        st.bucket = Math.min(P.R, st.bucket + (tNext - st.t) * P.R); st.t = tNext;
        if (kind === 'arr') {
          st.nextArr = st.t - Math.log(1 - rnd()) / lamNow();
          const q = { arr: st.t, hit: rnd() < (P.router === 'pa' ? 0.8 : 0.25) };
          if (st.bucket < 1) { st.rejected++; st.win.push({ t: st.t, kind: 'rej' }); st.events.push({ kind: 'rej', t: st.t }); continue; }
          st.bucket -= 1; const rep = pick();
          if (!rep) { st.failed++; st.win.push({ t: st.t, kind: 'fail' }); st.events.push({ kind: 'fail', t: st.t, rep: -1 }); continue; }
          if (!rep.alive) { st.failed++; st.failedBeforeDet++; st.win.push({ t: st.t, kind: 'fail' }); st.events.push({ kind: 'fail', t: st.t, rep: rep.i }); continue; }
          st.routed++; if (q.hit) st.hits++;
          st.events.push({ kind: q.hit ? 'hit' : 'ok', t: st.t, rep: rep.i });
          if (rep.busy.length < P.B) start(rep, q); else rep.queue.push(q);
        } else if (kind === 'done') {
          st.reps.forEach((r) => { const k = r.busy.findIndex((q) => q.end === tNext); if (k >= 0) { r.busy.splice(k, 1); st.served++; st.win.push({ t: st.t, kind: 'served' }); if (r.queue.length) start(r, r.queue.shift()); } });
        } else if (kind === 'ready') { st.reps.forEach((r) => { if (!r.ready && r.readyAt <= st.t + 1e-9) r.ready = true; }); }
        else { st.reps.forEach((r) => { if (!r.alive) r.detected = true; }); }
      }
      st.bucket = Math.min(P.R, st.bucket + (tEnd - st.t) * P.R); st.t = tEnd;
      const cut = st.t - 30; while (st.win.length && st.win[0].t < cut) st.win.shift();
    };
    const kill = (i) => { const r = st.reps[i]; if (!r || !r.alive) return 0; const n = r.busy.length + r.queue.length; r.alive = false; r.deadAt = st.t; st.lost += n; r.busy = []; r.queue = []; st.killAt = st.t; return n; };
    const addRep = () => { const r = mkRep(st.reps.length, false, st.t + P.tcold); st.reps.push(r); return r; };
    const surge = () => { st.surgeUntil = st.t + 30; };
    return { st, step, kill, addRep, surge, S0, lamNow };
  };
  M.createTopoSim = createTopoSim;

  VAI.lab('lab-topologi-serving-3d', (el) => {
    const { c, r } = kit(el);
    const host = el.querySelector('.v3-host');
    const v = V3.create(host, { height: 420, camera: [0, 7, 12], grid: { size: 18, div: 18, y: -0.6 }, help: 'Seret: putar · Scroll: zoom · Klik komponen: tanggung jawab & mode gagal' });
    let sim = null, P = null, playing = true, scene = null, readT = 0;
    const params = () => ({ lam: +c('lam').value, N: +c('N').value, router: c('router').value, B: +c('B').value, ttft: +c('ttft').value, tpot: +c('tpot').value, n: +c('n').value, R: +c('R').value, tdet: +c('tdet').value, tcold: +c('tcold').value });
    let comp = null;
    const info = (k) => { comp = k; readout(); };
    const PATH = { cl: [-7, 0.4, 0], gw: [-4.2, 0.5, 0], lb: [-1.6, 0.5, 0] };
    const repPos = (i, n) => [1.6, 0.25, (i - (n - 1) / 2) * 1.5];
    const build = () => {
      if (!v) return;
      v.clear(); const nRep = sim.st.reps.length, labPts = [], narrow = (host.clientWidth || 600) < 560;
      const cloud = []; const g = SIM.rng(5).uniform; for (let k = 0; k < 36; k++) cloud.push({ pos: [-7.6 + g() * 1.4, 0.1 + g() * 1.2, (g() - 0.5) * 3.2], color: '--muted', r: 0.06, tip: '<b>Klien</b>' });
      v.spheres(cloud, { r: 0.06, onClick: () => info('klien') }); v.label('klien', [-7, 1.75, 0], { cls: 'small' });
      v.box({ size: [0.9, 0.9, 1.6], pos: PATH.gw, color: '--violet', opacity: 0.85, tip: '<b>Gateway LLM</b><br>klik: tanggung jawab & mode gagal', onClick: () => info('gateway'), label: narrow ? 'GW' : 'gateway' });
      v.box({ size: [0.9, 0.9, 1.2], pos: PATH.lb, color: '--cyan', opacity: 0.85, tip: '<b>Load balancer</b><br>klik: tanggung jawab & mode gagal', onClick: () => info('lb'), label: narrow ? 'LB' : 'load balancer' });
      v.box({ size: [1.2, 0.5, 0.8], pos: [-1.6, 2.6, 0], color: '--yellow', opacity: 0.7, tip: '<b>Observability</b><br>klik: tanggung jawab & mode gagal', onClick: () => info('obs'), label: 'metrik' });
      v.line([PATH.cl, PATH.gw], { color: '--line-2' }); v.line([PATH.gw, PATH.lb], { color: '--line-2' });
      const reps = sim.st.reps.map((rp, i) => {
        const p = repPos(i, nRep), base = v.box({ size: [1.0, 0.5, 0.9], pos: p, color: '--green', opacity: 0.9, tip: () => repTip(i), onClick: () => info('replika') });
        const q = v.box({ size: [0.5, 1, 0.5], pos: [p[0], p[1] + 0.25, p[2]], color: '--yellow', opacity: 0.85, edges: false });
        const gp = [4.2, 0.25, p[2]], frame = v.box({ size: [0.8, 1.2, 0.8], pos: [gp[0], gp[1] + 0.35, gp[2]], color: '--panel-2', opacity: 0.25, tip: () => gpuTip(i), onClick: () => info('gpu') });
        const fill = v.box({ size: [0.7, 1, 0.7], pos: gp, color: '--accent', opacity: 0.85, edges: false });
        v.line([PATH.lb, p], { color: '--line-2' }); v.line([[p[0] + 0.5, p[1], p[2]], [gp[0] - 0.4, gp[1], gp[2]]], { color: '--line-2' });
        v.line([[-1.6, 2.35, 0], [p[0], p[1] + 0.3, p[2]]], { color: '--line-2', dashed: true, opacity: 0.4 });
        const lab = v.label(`R${i + 1}`, [p[0] - 0.95, p[1], p[2]], { cls: 'plain small' });
        labPts.push(p, gp);
        return { base, q, frame, fill, lab, p, gp };
      });
      v.label(narrow ? 'GPU' : 'GPU (isi = slot terpakai)', [4.2, 1.45 + (nRep - 1) * 0.02, -((nRep - 1) / 2) * 1.5 - 0.9], { cls: 'plain small' });
      const pools = {}; ['ok', 'hit', 'rej', 'fail'].forEach((k) => { pools[k] = v.spheres(Array.from({ length: 160 }, () => ({ pos: [0, -50, 0], color: k === 'ok' ? '--green' : k === 'hit' ? '--cyan' : '--red', r: 0.0001 })), { r: 0.09 }); });
      const th = v.THREE, box = new th.Box3(); [[-7.9, -0.2, -1.7], [-7.9, 1.9, 1.7], [-1.6, 3.0, 0], [4.7, 1.2, 0], ...labPts.map((q) => [q[0], q[1] + 0.9, q[2] + 0.55]), ...labPts.map((q) => [q[0] - 0.9, q[1] - 0.3, q[2] - 0.55])].forEach((q) => box.expandByPoint(new th.Vector3(q[0], q[1], q[2])));
      v.fit(box, 1.0, [0.12, 0.7, 1]);
      scene = { reps, pools, flights: [] };
    };
    const repTip = (i) => { const rp = sim.st.reps[i]; return `<b>Replika R${i + 1}</b>${!rp.alive ? ' <b>(mati)</b>' : !rp.ready ? ' (cold start)' : ''}<br>slot terpakai ${rp.busy.length}/${P.B} · antre ${rp.queue.length}<br>klik: tanggung jawab & mode gagal`; };
    const gpuTip = (i) => { const rp = sim.st.reps[i]; return `<b>GPU R${i + 1}</b><br>isi balok = slot terpakai ${rp.busy.length}/${P.B} (proksi pemakaian KV)`; };
    const reset = () => { P = params(); sim = createTopoSim(P); build(); readout(); };
    el.m39Sim = () => sim;                                              // pegangan QA (probe), tidak dipakai halaman
    const pts = (a, b, u) => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u + Math.sin(Math.PI * u) * 0.35, a[2] + (b[2] - a[2]) * u];
    const animate = (dt) => {
      if (!sim || !scene || !playing) return;
      const sp = +c('speed').value; sim.step(dt * sp);
      // paket baru dari peristiwa simulasi (dibatasi agar ringan)
      const ev = sim.st.events.splice(0); const keep = Math.max(1, Math.ceil(ev.length / 4));
      ev.forEach((e, k) => { if (k % keep) return; scene.flights.push({ e, age: 0 }); });
      const dur = 0.9; const pos = { ok: [], hit: [], rej: [], fail: [] };
      scene.flights = scene.flights.filter((f) => (f.age += dt) < dur);
      scene.flights.forEach((f) => {
        const u = f.age / dur, e = f.e, nRep = sim.st.reps.length; let q;
        if (e.kind === 'rej') q = u < 0.5 ? pts(PATH.cl, PATH.gw, u / 0.5) : pts(PATH.gw, [-5.6, 0.4, 0.8], (u - 0.5) / 0.5);
        else { const rp = e.rep >= 0 ? repPos(e.rep, nRep) : PATH.lb; q = u < 0.33 ? pts(PATH.cl, PATH.gw, u / 0.33) : u < 0.6 ? pts(PATH.gw, PATH.lb, (u - 0.33) / 0.27) : pts(PATH.lb, rp, (u - 0.6) / 0.4); }
        const arr = pos[e.kind === 'fail' && u < 0.6 ? 'ok' : e.kind]; if (arr.length < 160) arr.push(q);
      });
      Object.entries(scene.pools).forEach(([k, pool]) => { const arr = pos[k], P2 = new Array(160).fill(0).map((_, i) => arr[i] || [0, -50, 0]), rr = P2.map((_, i) => (i < arr.length ? 0.09 : 0.0001)); pool.setPositions(P2, rr); });
      sim.st.reps.forEach((rp, i) => {
        const sc = scene.reps[i]; if (!sc) return;
        const qh = Math.min(3.5, 0.02 + (rp.queue.length / P.B) * 1.2); sc.q.visible = rp.queue.length > 0; sc.q.scale.y = qh; sc.q.position.y = sc.p[1] + 0.25 + qh / 2;
        const fh = Math.max(0.02, (rp.busy.length / P.B) * 1.0); sc.fill.scale.y = fh; sc.fill.position.y = sc.gp[1] - 0.25 + fh / 2;
        const col = !rp.alive ? '--red' : !rp.ready ? '--muted' : '--green'; if (sc.col !== col) { sc.base.material.color.copy(v.col(col)); sc.col = col; }
        sc.lab.set(`R${i + 1}${!rp.alive ? (rp.detected ? ' mati' : ' mati?') : !rp.ready ? ` muat ${Math.max(0, rp.readyAt - sim.st.t).toFixed(0)} dtk` : ''}`);
      });
      readT += dt; if (readT > 0.3) { readT = 0; readout(); }
    };
    const readout = () => {
      if (!sim) return;
      const st = sim.st, W = st.win, span = Math.min(30, Math.max(1e-9, st.t)), ttfts = W.filter((x) => x.kind === 'ttft').map((x) => x.v).sort((a, b) => a - b);
      const pq = (p) => (ttfts.length ? ttfts[Math.ceil(p * ttfts.length) - 1] : NaN), rate = (k) => W.filter((x) => x.kind === k).length / span;
      const live = st.reps.filter((x) => x.alive && x.ready), busy = live.reduce((a, x) => a + x.busy.length, 0), queued = st.reps.reduce((a, x) => a + x.queue.length, 0);
      const lamE = sim.lamNow(), an = waitPct(lamE, sim.S0, live.length, P.B), rec = replicas(lamE, sim.S0, P.B, 0.5);
      r('out').innerHTML = stat(nf(st.t, 0) + ' dtk', 'waktu simulasi' + (st.t < st.surgeUntil ? ' · LONJAKAN' : ''), st.t < st.surgeUntil ? 'bad' : 'acc') + stat(isFinite(pq(0.95)) ? secs(pq(0.95)) : '—', 'TTFT p95 (30 dtk terakhir)', pq(0.95) > 1 ? 'bad' : 'cyan') + stat(isFinite(pq(0.5)) ? secs(pq(0.5)) : '—', 'TTFT p50') + stat(nf(queued, 0), 'permintaan antre', queued > 0 ? 'bad' : '') + stat(nf(live.length ? (busy / (live.length * P.B)) * 100 : 0, 1) + '%', 'utilisasi slot') + stat(nf(rate('rej'), 1) + '/dtk', '429 dari gateway', rate('rej') > 0 ? 'bad' : '') + stat(nf(st.lost, 0) + ' + ' + nf(st.failedBeforeDet, 0), 'hilang saat mati + gagal sebelum terdeteksi', st.lost + st.failedBeforeDet ? 'bad' : '') + stat(st.routed ? nf((st.hits / st.routed) * 100, 0) + '%' : '—', 'laju cache hit');
      const unstable = !isFinite(an.w);
      const an4 = `<h4>Analitik (Little + Erlang C, λ = ${nf(lamE, 0)}/dtk)</h4><p class="small mb0">S = ${nf(P.ttft, 1)} + ${nf(P.n - 1, 0)} × ${nf(P.tpot / 1000, 3)} = <b>${nfx(sim.S0, 2)} dtk</b>; beban λS = <b>${nf(lamE * sim.S0, 1)}</b> slot sibuk; kapasitas ${live.length} × ${P.B} = ${nf(live.length * P.B, 0)} slot.</p><p class="small mb0">${unstable ? '<b style="color:var(--red)">Tidak stabil:</b> beban ≥ kapasitas, antrean tumbuh tanpa batas.' : `utilisasi <b>${nf(an.util * 100, 1)}%</b> · peluang menunggu C = <b>${an.C < 1e-4 ? expo(an.C) : nfx(an.C, 4)}</b> · p95 tunggu <b>${nfx(an.w, 2)} dtk</b>`}</p><p class="small muted mb0">Replika yang dibutuhkan: aturan ρ ≤ 0,8 → ${rec.rule}; Erlang C (p95 tunggu ≤ 0,5 dtk) → ${rec.n}. Asumsi: Poisson, layanan eksponensial, router ideal.</p>`;
      const ci = comp ? TOPO_INFO[comp] : null;
      r('info').innerHTML = (ci ? `<h4>${esc(ci[0])}</h4><p class="small mb0"><b>Tanggung jawab:</b> ${esc(ci[1])}</p><p class="small mb0"><b>Mode gagal:</b> ${esc(ci[2])}</p><hr>` : '<p class="small muted mb0">Klik komponen di scene (klien, gateway, load balancer, replika, GPU, metrik) untuk tanggung jawab dan mode gagalnya.</p>') + an4;
    };
    c('surge').addEventListener('click', () => { if (sim) { sim.surge(); readout(); } });
    c('kill').addEventListener('click', () => { if (sim) { sim.kill(0); readout(); } });
    c('cold').addEventListener('click', () => { if (sim) { sim.addRep(); build(); readout(); } });
    c('play').addEventListener('click', () => { playing = !playing; c('play').textContent = playing ? 'Jeda' : 'Lanjutkan'; });
    c('reset').addEventListener('click', () => { comp = null; reset(); });
    el.addEventListener('input', VAI.debounce((e) => { const k = e.target.dataset.c; if (e.target.type !== 'range' || k === 'speed') return; if (k === 'lam' && P) { P.lam = +c('lam').value; readout(); return; } reset(); }, 120));
    c('router').addEventListener('change', () => { if (P) { P.router = c('router').value; readout(); } });
    if (v) v.onFrame((dt) => animate(dt));
    let wasNarrow = (host.clientWidth || 600) < 560;
    new ResizeObserver(() => { const nw = (host.clientWidth || 600) < 560; if (nw !== wasNarrow && sim) { wasNarrow = nw; build(); } }).observe(host);
    reset();
    if (!v) { r('info').insertAdjacentHTML('afterbegin', '<p class="small">WebGL tidak tersedia: simulasi tetap berjalan, angka di panel analitik dan readout tetap dihitung.</p>'); }
  });

  /* =====================================================================
     5. SELF-HOST ATAU API? (R39 §2.9, §7.5) — harga bertanggal 24 Des 2026
     ===================================================================== */
  const GPU_PRICE = { h100m: [4.29, 'H100 SXM · Modal'], h100r: [4.39, 'H100 SXM · RunPod'], h200m: [4.99, 'H200 · Modal'], b200m: [7.49, 'B200 · Modal'], b200l: [7.69, 'B200 · Lambda'] };
  const THR = { roof: [6530, 'roofline Llama 8B B = 64 (perkiraan)'], lmsys: [2785, 'DeepSeek-V3 decode per H100 (LMSYS)'] };
  const API_PRICE = { dsp: { in: 0.30, out: 1.20, label: 'deepseek-flash peak' }, dso: { in: 0.15, out: 0.60, label: 'deepseek-flash off-peak' }, luna: { in: 0.10, out: 0.50, label: 'GPT-6 Luna' } };
  /** usd per 1M token pada utilisasi u (0–1) */
  const usdPer1M = (H, R, u) => (H / (R * 3600 * u)) * 1e6;
  /** titik impas rumus riset: biaya tetap H·n·730 vs API p (USD/1M) */
  const breakEven = (H, n, p, jam = 730) => { const fixed = H * n * jam, v = (fixed / p) * 1e6; return { fixed, v, tps: v / (jam * 3600) }; };
  M.usdPer1M = usdPer1M; M.breakEven = breakEven;
  /** biaya bulanan self-host pada volume V (token/bulan): GPU bertambah saat kapasitas R·3600·730·u habis */
  const selfCost = (V, o) => { const cap = o.R * 3600 * 730 * o.u, n = Math.max(o.n, Math.ceil(V / cap)) + (o.reserve ? 1 : 0); return { cost: o.H * 730 * n + o.other, n, cap }; };
  /** titik impas pertama (volume terkecil saat API ≥ self-host); null bila tidak ada sampai 10¹³ token/bulan */
  const crossing = (o) => {
    const cap = o.R * 3600 * 730 * o.u, n0 = o.n + (o.reserve ? 1 : 0);
    for (let k = 0; k < 400; k++) { const nG = Math.max(o.n, 1) + k, nTot = nG + (o.reserve ? 1 : 0), fixed = o.H * 730 * nTot + o.other, V = (fixed / o.p) * 1e6, lo = k === 0 ? 0 : (nG - 1) * cap, hi = nG * cap; if (V <= hi + 1e-6 && V >= lo - 1e-6) return { V, n: nTot, fixed }; if (V < lo) return { V: lo, n: nTot, fixed }; if (lo > 1e13) break; }
    return null;
  };
  M.selfCost = selfCost; M.crossing = crossing;

  VAI.lab('lab-self-host-vs-api', (el) => {
    const { c, r, o } = kit(el); let st = null, chart = null;
    const read = () => {
      const g = c('gpu').value, H = g === 'cust' ? +c('hcust').value : GPU_PRICE[g][0], t = c('thr').value, R = t === 'cust' ? +c('rcust').value : THR[t][0];
      const a = c('api').value, mix = c('mix').value, ratio = +c('ratio').value;
      const p = a === 'cust' ? +c('pcust').value : mix === 'out' ? API_PRICE[a].out : (ratio * API_PRICE[a].in + API_PRICE[a].out) / (ratio + 1);
      return { H, R, u: +c('u').value / 100, p, n: +c('ngpu').value, reserve: c('reserve').checked, other: +c('other').value, V: 10 ** +c('vol').value, g, t, a, mix, ratio };
    };
    chart = Plot.mount(r('chart'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 62, r: 14, t: 30, b: 40 }), x0 = 1e7, x1 = 1e12, self = (V) => selfCost(V, st).cost, api = (V) => (V / 1e6) * st.p;
      const yMin = 1, yMax = Math.max(1e5, api(x1) * 1.2, self(x1) * 1.2);
      const { sx, sy } = Plot.axes(ctx, a, { x: [x0, x1], y: [yMin, yMax], xlog: true, ylog: true, theme: th, xfmt: (v) => Plot.fmt(v), yfmt: (v) => '$' + Plot.fmt(v) });
      const N = 240, xs = Array.from({ length: N }, (_, i) => x0 * (x1 / x0) ** (i / (N - 1)));
      Plot.line(ctx, xs, xs.map(api), sx, sy, { color: th.cyan, width: 2.2, clip: a });
      Plot.line(ctx, xs, xs.map(self), sx, sy, { color: th.accent, width: 2.2, clip: a, step: true });
      const X = sx(st.V); ctx.save(); ctx.strokeStyle = th.ink2; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(X, a.y0); ctx.lineTo(X, a.y1); ctx.stroke(); ctx.restore();
      if (st.cross && st.cross.V >= x0 && st.cross.V <= x1) { const cx = sx(st.cross.V), cy = sy(api(st.cross.V)); Plot.dot(ctx, cx, cy, 5, th.yellow, th.ink); Plot.text(ctx, 'impas', cx + 7, cy - 7, { theme: th, size: 11.5, weight: 700, color: th.yellow }); }
      Plot.legendWrap(ctx, [{ label: `API ($${nfx(st.p, 3)}/1M)`, color: th.cyan }, { label: 'self-host (bertangga per GPU)', color: th.accent }], a.x0 + 6, 14, w - a.x0 - 10, th);
      Plot.text(ctx, 'token per bulan (log)', a.x0 + a.w / 2, h - 6, { theme: th, size: 11, align: 'center', color: th.ink2 });
      Plot.text(ctx, 'USD/bulan', 12, a.y0 + a.h / 2, { theme: th, size: 11, align: 'center', color: th.ink2, rotate: -Math.PI / 2 });
    }, { height: 320 });
    const compute = () => {
      const s = read();
      show(el.querySelector('[data-only=gpu]'), s.g === 'cust'); show(el.querySelector('[data-only=thr]'), s.t === 'cust'); show(el.querySelector('[data-only=api]'), s.a === 'cust');
      show(c('mix').closest('.ctrl'), s.a !== 'cust'); show(el.querySelector('[data-only=mix]'), s.a !== 'cust' && s.mix === 'blend');
      const per1M = usdPer1M(s.H, s.R, s.u), sc = selfCost(s.V, s), apiV = (s.V / 1e6) * s.p, cr = per1M >= s.p ? null : crossing(s);
      st = Object.assign(s, { per1M, cross: cr }); chart.redraw();
      o('vol').textContent = s.V >= 1e9 ? nfx(s.V / 1e9, 2) + ' miliar' : nfx(s.V / 1e6, 0) + ' juta'; o('other').textContent = usd(s.other, 0);
      const uImpl = s.V / (sc.n * s.R * 3600 * 730), cheaper = apiV < sc.cost ? 'API lebih murah' : 'self-host lebih murah';
      r('out').innerHTML = stat(usd(per1M, 4), `biaya self-host per 1M token (utilisasi ${nf(s.u * 100, 0)}%)`, 'acc') + stat(usd(s.p, 4), 'harga API efektif per 1M', 'cyan') + stat(usd(s.H * 730 * (s.n + (s.reserve ? 1 : 0)) + s.other, 2), 'biaya tetap self-host per bulan') + stat(cr ? nf(cr.V, 0) : 'tidak ada', cr ? `titik impas (token/bulan) = ${nf(cr.V / (730 * 3600), 1)} token/dtk rata-rata` : 'titik impas: harga API ≤ biaya per token GPU', cr ? '' : 'bad') + stat(`${usd(sc.cost, 0)} vs ${usd(apiV, 0)}`, `pada ${nf(s.V / (730 * 3600), 0)} token/dtk rata-rata: self-host (${sc.n} GPU) vs API per bulan`) + stat(cheaper, `utilisasi tersirat ${nf(Math.min(1, uImpl) * 100, 1)}% · biaya efektif ${usd((sc.cost / s.V) * 1e6, 3)}/1M`, apiV < sc.cost ? 'cyan' : 'good');
    };
    el.addEventListener('input', VAI.debounce(compute, 30)); el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Tabel mesin inferensi (aset tabel-mesin-inferensi; bukan lab bernomor)
     ===================================================================== */
  const ZONA = { 'pusat-data': 'pusat data GPU', laptop: 'laptop / desktop', tepi: 'tepi / mobile', browser: 'browser', orkestrasi: 'orkestrasi', diarsipkan: 'diarsipkan' };
  const OSN = { linux: 'Linux', windows: 'Windows', macos: 'macOS', android: 'Android', browser: 'browser' };
  const WINS = { diuji: ['Windows: dijalankan di laptop kursus', 'on'], tersedia: ['Windows: biner/wheel ada (tidak dijalankan)', 'on'], browser: ['jalan di browser', 'on'], tidak: ['Windows: tidak ada build', 'no'], 'tidak dicek': ['Windows: tidak dicek', ''], '—': ['Windows: —', ''] };
  const srcLabel = (u) => (/pypi\.org/.test(u) ? 'PyPI' : /npmjs/.test(u) ? 'npm' : /github/.test(u) ? 'GitHub' : /docs\./.test(u) ? 'dokumentasi' : 'sumber');
  VAI.lab('tabel-mesin', (el) => {
    const { c, r } = kit(el), A = VAI.assets && VAI.assets['tabel-mesin-inferensi'];
    if (!A) { r('isi').innerHTML = '<tr><td colspan="4">Aset tabel-mesin-inferensi tidak termuat.</td></tr>'; return; }
    const render = () => {
      const z = c('zona').value, win = c('win').checked;
      const rows = A.baris.filter((b) => (z === 'semua' || b.zona === z) && (!win || ['diuji', 'tersedia', 'browser'].includes(b.windows_status)));
      r('isi').innerHTML = rows.length ? rows.map((b) => `<tr class="${b.zona === 'diarsipkan' ? 'm39-arsip' : ''}"><td><b>${esc(b.mesin)}</b><br><span class="small">${esc(b.versi)}</span><br><span class="small muted">${esc(b.tanggal_rilis)} · ${esc(b.lisensi)}</span><br><span class="small">${b.sumber.map((u) => (/^https?:/.test(u) ? `<a href="${esc(u)}" target="_blank" rel="noopener">${srcLabel(u)}</a>` : esc(u))).join(' · ')}</span></td><td>${b.os.map((k) => `<span class="m39-os on">${OSN[k]}</span>`).join('') || '<span class="small muted">OS tidak disebut</span>'}<br><span class="m39-os ${WINS[b.windows_status][1]}">${WINS[b.windows_status][0]}</span><br><span class="small muted">${esc(b.platform)}</span></td><td class="small"><b>CB:</b> ${esc(b.continuous_batching)}<br><b>prefix cache:</b> ${esc(b.prefix_caching)}<br><b>spekulatif:</b> ${esc(b.speculative_decoding)}<br><b>structured:</b> ${esc(b.structured_output)}<br><b>kuantisasi:</b> ${esc(b.format_kuantisasi)}</td><td class="small">${esc(b.status)}${b.catatan ? `<br><span class="muted">${esc(b.catatan)}</span>` : ''}<br><span class="muted">zona: ${ZONA[b.zona]}</span></td></tr>`).join('') : '<tr><td colspan="4" class="muted">Tidak ada baris untuk kombinasi filter ini.</td></tr>';
      r('hit').textContent = `Menampilkan ${rows.length} dari ${A.baris.length} baris · status per 24 Des 2026 · aset tabel-mesin-inferensi (sumber dan aturan kolom turunan: assets/models/tabel-mesin-inferensi.NOTICE.md)`;
    };
    el.addEventListener('change', render);
    render();
  });


  /* =====================================================================
     SELFTEST — nilai acuan dari research/data/R39-inference-serving.json (sims.py), bukan dari kode lab ini
     ===================================================================== */
  M.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol = 1e-9) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    // --- waterfall (vektor_uji_waterfall)
    const VW = [['chat singkat', 'chat', 0.15, 0.15, 4.13], ['RAG panjang', 'rag', 4.05, 4.05, 10.03], ['RAG 90% ter-cache', 'ragc', 0.45, 0.45, 6.43], ['reasoning', 'reason', 0.45, 80.45, 90.43], ['laptop (68 token ter-cache)', 'laptop', 4.080944, 4.080944, 5.690444]];
    VW.forEach(([nm, k, ttft, first, total]) => { const g = waterfall(WF_PRESETS[k]); row('lab-waterfall-latensi', `${nm}: TTFT`, g.ttft, ttft, 1e-6); row('lab-waterfall-latensi', `${nm}: jawaban pertama`, g.first, first, 1e-6); row('lab-waterfall-latensi', `${nm}: total`, g.total, total, 1e-6); });
    row('lab-waterfall-latensi', 'RAG 90%: token tak-ter-cache 2.000', waterfall(WF_PRESETS.ragc).unc, 2000, 1e-6);
    row('lab-waterfall-latensi', 'tepi c = 1 (semua ter-cache): total 0', waterfall({ P: 1000, c: 1, think: 0, ans: 1, S: 5000, tpot: 20, ovh: 0 }).total, 0, 1e-12);
    row('lab-waterfall-latensi', 'tepi ans = 1: total = TTFT 0,15', waterfall({ P: 500, c: 0, think: 0, ans: 1, S: 5000, tpot: 20, ovh: 50 }).total, 0.15, 1e-9);
    // --- hero: total = TTFT + (n − 1)·TPOT cocok dengan total terukur klien
    HERO_LANES.forEach((L) => row('hero-m39', `${L.short}: TTFT + 57 × TPOT = total terukur`, L.ttft + (L.n - 1) * L.tpot, L.total, 1e-5));
    // --- continuous batching (vektor_uji_batching)
    const r0 = SIM.rng(7).uniform(); row('lab-continuous-batching', 'Rng(7).uniform() pertama', r0, 0.011704753153, 1e-12);
    const q8 = SIM.batching.requests({ n: 8, lambda: 20, seed: 7 });
    row('lab-continuous-batching', '8 permintaan pertama (arr, p, o)', q8.map((x) => `${x.arr},${x.p},${x.o}`).join(' '), '0,23,218 37,61,13 77,98,11 149,74,17 167,76,32 181,115,11 189,48,27 193,119,23');
    const VB = [[7, 20, 8, [301.87, 18192.62, 34296.22, 34550.62], [832.69, 3019.55, 5207.63, 6376.71]], [7, 20, 32, [702.45, 4246.30, 7484.02, 8556.85], [1180.22, 16.70, 22.89, 2358.63]], [7, 60, 32, [702.45, 7562.50, 13150.02, 15168.42], [2066.80, 548.65, 1244.43, 3491.75]], [7, 120, 32, [702.45, 8391.54, 14566.02, 16626.82], [2136.80, 1194.52, 2699.60, 4447.45]], [7, 120, 64, [957.41, 5124.80, 8411.82, 11290.42], [2862.17, 159.87, 658.80, 3400.25]], [11, 5, 16, [346.71, 1131.72, 2214.28, 3452.68], [348.99, 14.40, 19.09, 1894.26]]];
    VB.forEach(([seed, lam, B, s, cc]) => { const q = runBoth(lam, B, seed, 200); [['statis', q.S, s], ['continuous', q.C, cc]].forEach(([nm, res, e]) => { const tag = `λ ${lam} Bmax ${B}${seed !== 7 ? ' seed ' + seed : ''} ${nm}`; row('lab-continuous-batching', `${tag}: throughput`, res.throughput, e[0], 0.006); row('lab-continuous-batching', `${tag}: TTFT rata-rata`, res.ttftMean, e[1], 0.006); row('lab-continuous-batching', `${tag}: TTFT p95`, res.ttftP95, e[2], 0.006); row('lab-continuous-batching', `${tag}: latensi p95`, res.latP95, e[3], 0.006); }); });
    const b1 = runBoth(20, 1, 7, 200); row('lab-continuous-batching', 'Bmax 1: statis = continuous (throughput 122,98)', b1.S.throughput, 122.98, 0.006); row('lab-continuous-batching', 'Bmax 1: TTFT rata-rata continuous 55.265,19', b1.C.ttftMean, 55265.19, 0.006);
    const sp = runBoth(20, 32, 7, 200, 1.0); row('lab-continuous-batching', 'semua pendek: throughput statis 388,47', sp.S.throughput, 388.47, 0.006); row('lab-continuous-batching', 'semua pendek: throughput continuous 395,69', sp.C.throughput, 395.69, 0.006); row('lab-continuous-batching', 'semua pendek: TTFT rata-rata 148,49 vs 15,49', sp.S.ttftMean * 1000 + sp.C.ttftMean, 148.49 * 1000 + 15.49, 6);
    const g2 = [[0, 3], [0, 9], [0, 4], [0, 2], [2, 7], [3, 5]].map(([arr, o]) => ({ arr, p: 0, o }));
    const gs = SIM.batching.run(g2, { policy: 'static', Bmax: 4, iterMs: () => 1 }), gc = SIM.batching.run(g2, { policy: 'continuous', Bmax: 4, iterMs: () => 1 });
    row('lab-continuous-batching', 'Gambar 39.2: selesai statis 16 / continuous 9 langkah', gs.tEnd * 100 + gc.tEnd, 1609, 0); row('lab-continuous-batching', 'Gambar 39.2: rata-rata selesai statis 7,17', gs.latMean, 43 / 6, 1e-12); row('lab-continuous-batching', 'Gambar 39.2: rata-rata selesai continuous 5,00', gc.latMean, 5, 1e-12);
    const segs = slotSegments(runBoth(20, 32, 7, 200).C); row('lab-continuous-batching', 'Gantt continuous: tidak ada slot yang dipakai ganda', segs.every((a) => segs.every((b) => a === b || a.slot !== b.slot || a.t1 <= b.t0 + 1e-9 || b.t1 <= a.t0 + 1e-9)) ? 1 : 0, 1, 0);
    // --- KV (vektor_uji_kv)
    const VK = { 'bersambung-max': [217, 72.083, 2, 0.3384, 0.3384, 0], 'bersambung-oracle': [152, 27.333, 4, 0.4831, 0.4831, 0], berhalaman: [130, 15.0, 5, 0.5648, 0.5648, 5], 'berhalaman+awalan': [114, 2.167, 9, 0.4928, 0.6441, 6] };
    const KS = {};
    Object.entries(VK).forEach(([m, e]) => { const s = (KS[m] = kvSim(m)); row('lab-kv-berhalaman', `${m}: langkah selesai`, s.makespan, e[0], 0); row('lab-kv-berhalaman', `${m}: tunggu rata-rata`, s.waitMean, e[1], 5e-4); row('lab-kv-berhalaman', `${m}: konkurensi puncak`, s.peak, e[2], 0); row('lab-kv-berhalaman', `${m}: utilisasi rata-rata`, s.utilMean, e[3], 5e-5); row('lab-kv-berhalaman', `${m}: token logis/slot`, s.logiMean, e[4], 5e-5); row('lab-kv-berhalaman', `${m}: preemption`, s.preempt, e[5], 0); });
    const fin = (s) => Object.entries(s.finish).map(([k, v2]) => `${k}:${v2}`).join(' ');
    row('lab-kv-berhalaman', 'selesai per id, bersambung-max', fin(KS['bersambung-max']), '0:40 1:12 2:42 3:102 4:52 5:77 6:127 7:110 8:162 9:217 10:182 11:197');
    row('lab-kv-berhalaman', 'selesai per id, berhalaman+awalan', fin(KS['berhalaman+awalan']), '0:40 1:12 2:31 3:62 4:13 5:29 6:55 7:14 8:45 9:114 10:51 11:54');
    row('lab-kv-berhalaman', 'langkah 20, max: aktif + celah', KS['bersambung-max'].t20.aktif.join(',') + ' | ' + KS['bersambung-max'].t20.holes.map((x) => x.join('+')).join(' '), '0,2 | 440+72');
    row('lab-kv-berhalaman', 'langkah 20, oracle: aktif + celah', KS['bersambung-oracle'].t20.aktif.join(',') + ' | ' + KS['bersambung-oracle'].t20.holes.map((x) => x.join('+')).join(' '), '0,2,3,4 | 174+34 492+20');
    row('lab-kv-berhalaman', 'langkah 20, berhalaman: aktif + blok bebas', KS.berhalaman.t20.aktif.join(',') + ' | ' + KS.berhalaman.t20.blokBebas, '0,2,3,5 | 3');
    const a20 = KS['berhalaman+awalan'].t20; row('lab-kv-berhalaman', 'langkah 20, +awalan: aktif, logis/fisik, blok sys', `${a20.aktif.join(',')} | ${a20.logis}/${a20.fisik} | ${a20.bersama.sys.join(',')}`, '0,2,3,5,6,8 | 637/445 | 4,4');
    row('lab-kv-berhalaman', 'blok 8 dan 32 berjalan sampai selesai (tanpa macet)', [8, 32].every((b) => !kvSim('berhalaman+awalan', b).stuck && !kvSim('berhalaman', b).stuck) ? 1 : 0, 1, 0);
    // --- topologi: Little + Erlang C (vektor_uji_replika)
    const R1 = replicas(20, 9.27, 64, 0.5); row('lab-topologi-serving-3d', 'λ 20, S 9,27: beban Erlang', R1.a, 185.4, 1e-9); row('lab-topologi-serving-3d', 'λ 20: aturan 0,8 / Erlang → 4 / 4', R1.rule * 10 + R1.n, 44, 0); row('lab-topologi-serving-3d', 'λ 20, N 4: C ≈ 5,545·10⁻⁷', R1.C, 5.545e-7, 5e-10); row('lab-topologi-serving-3d', 'λ 20, N 4: utilisasi 0,7242', R1.util, 0.7242, 5e-5);
    const W3 = waitPct(20, 9.27, 3, 64); row('lab-topologi-serving-3d', 'N 3: C 0,52426', W3.C, 0.52426, 5e-6); row('lab-topologi-serving-3d', 'N 3: utilisasi 0,9656', W3.util, 0.9656, 5e-5); row('lab-topologi-serving-3d', 'N 3: p95 tunggu 3,3006 dtk', W3.w, 3.3006, 5e-5);
    const R3 = replicas(5, 9.27, 64, 0.5); row('lab-topologi-serving-3d', 'λ 5: N 1, C 0,008979', R3.n * 10 + R3.C, 10.008979, 5e-7);
    const R4 = replicas(50, 4, 32, 0.2); row('lab-topologi-serving-3d', 'λ 50, S 4, 32 slot: aturan 8 / Erlang 7', R4.rule * 10 + R4.n, 87, 0); row('lab-topologi-serving-3d', 'λ 50: C 0,06148', R4.C, 0.06148, 5e-6); row('lab-topologi-serving-3d', 'λ 50: p95 tunggu 0,0344', R4.w, 0.0344, 5e-5); row('lab-topologi-serving-3d', 'λ 50: utilisasi 0,8929', R4.util, 0.8929, 5e-5);
    const R5 = replicas(2, 30, 16, 1.0); row('lab-topologi-serving-3d', 'λ 2, S 30, 16 slot: N 5, C 0,008737', R5.n * 10 + R5.C, 50.008737, 5e-7);
    row('lab-topologi-serving-3d', 'Erlang C(2, 1) = 1/3', erlangC(2, 1), 1 / 3, 1e-12); row('lab-topologi-serving-3d', 'Erlang C(10, 8) = 0,40918', erlangC(10, 8), 0.40918, 5e-6);
    row('lab-topologi-serving-3d', 'replika mati: in-flight ≈ λ/N·S = 46,35', (20 / 4) * 9.27, 46.35, 1e-9); row('lab-topologi-serving-3d', 'gagal sebelum terdeteksi ≈ λ/N·T = 25', (20 / 4) * 5, 25, 1e-12);
    const base = { lam: 20, N: 4, router: 'rr', B: 64, ttft: 0.3, tpot: 30, n: 300, R: 100, tdet: 5, tcold: 60 }, sim4 = createTopoSim(base); for (let k = 0; k < 240; k++) sim4.step(0.5);
    row('lab-topologi-serving-3d', 'simulasi 120 dtk (λ 20, N 4): 0 ditolak, 0 gagal', sim4.st.rejected + sim4.st.failed + sim4.st.lost, 0, 0);
    row('lab-topologi-serving-3d', 'simulasi 120 dtk: selesai ≈ λ·(120 − S) ≈ 2.215 (±12%)', sim4.st.served, 20 * (120 - 9.27), 0.12 * 20 * (120 - 9.27));
    const sim5 = createTopoSim(base); for (let k = 0; k < 60; k++) sim5.step(0.5); sim5.kill(0); for (let k = 0; k < 20; k++) sim5.step(0.5);
    row('lab-topologi-serving-3d', 'replika mati di t 30: in-flight hilang ≈ 46 (±40%)', sim5.st.lost, 46.35, 0.4 * 46.35); row('lab-topologi-serving-3d', 'gagal sebelum health check berikutnya ≤ λ/N·T·2', sim5.st.failedBeforeDet <= 50 ? 1 : 0, 1, 0);
    // --- self-host vs API (vektor_uji_biaya)
    [[4.29, 6530, 0.6, 0.3042], [4.29, 6530, 0.2, 0.9125], [4.29, 2785, 1, 0.4279], [2.0, 2785, 1, 0.1995], [7.49, 7583, 1, 0.2744]].forEach(([H, R, u, e]) => row('lab-self-host-vs-api', `$${H}/jam, ${R} token/dtk, u ${u}: USD/1M`, usdPer1M(H, R, u), e, 5e-5));
    [[4.29, 1, 0.5, 3131.7, 6263400000, 2383.3], [4.29, 1, 0.75, 3131.7, 4175600000, 1588.9], [7.49, 8, 1.2, 43741.6, 36451333333, 13870.4]].forEach(([H, n, p, f, v2, tps]) => { const b = breakEven(H, n, p); row('lab-self-host-vs-api', `impas ${n} GPU $${H}, API $${p}: biaya tetap`, b.fixed, f, 1e-6); row('lab-self-host-vs-api', `impas ${n} GPU $${H}, API $${p}: token/bulan`, b.v, v2, 1); row('lab-self-host-vs-api', `impas ${n} GPU $${H}, API $${p}: token/dtk rata-rata`, b.tps, tps, 0.05); });
    row('lab-self-host-vs-api', 'grafik: titik impas pertama = rumus (H100, 6.530, u 0,6, $0,50)', crossing({ H: 4.29, R: 6530, u: 0.6, p: 0.5, n: 1, reserve: false, other: 0 }).V, 6263400000, 1);
    row('lab-self-host-vs-api', 'GPT-6 Luna campuran 3:1 = $0,20', (3 * API_PRICE.luna.in + API_PRICE.luna.out) / 4, 0.2, 1e-12);
    row('lab-self-host-vs-api', 'harga H100 Modal $0,001192/dtk ≈ $4,29/jam', 0.001192 * 3600, GPU_PRICE.h100m[0], 0.002);
    // --- tabel mesin
    const TA = VAI.assets && VAI.assets['tabel-mesin-inferensi'];
    row('tabel-mesin', 'aset tabel-mesin-inferensi: 18 baris', TA ? TA.baris.length : 0, 18, 0);
    row('tabel-mesin', 'tanpa build Windows: vLLM, SGLang, LMCache', TA ? TA.baris.filter((b) => b.windows_status === 'tidak').map((b) => b.mesin.split(' ')[0]).join(',') : '', 'vLLM,SGLang,LMCache');
    row('tabel-mesin', 'zona pusat data: 5 mesin', TA ? TA.baris.filter((b) => b.zona === 'pusat-data').length : 0, 5, 0);
    return out;
  };
})();
