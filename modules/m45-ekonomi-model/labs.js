/* =========================================================================
   M45 · Ekonomi LLM & Memilih Model — lab interaktif + selftest.
   hero-m45 · lab-penjelajah-harga · lab-permukaan-biaya-3d · lab-kapabilitas-vs-biaya · lab-tren-harga
   lab-pemilih-model · lab-routing
   Data: VAI.assets['harga-snapshot'] (M45, dari sidecar R45, 24 Des 2026) dan VAI.assets['leaderboard-snapshot'] (M40).
   Semua biaya dihitung dengan satu fungsi hitungBiaya(), semantik sama dengan project/llm_mini/cost.py:
   ambang eksklusif kecuali xAI; total input untuk ambang = baru + cache read + cache write; lewat ambang → SEMUA
   token tarif long; token tulis cache pada vendor tanpa tarif tulis terpisah ditagih tarif input biasa.
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const idn = (v, d = 2, min = 0) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: min });
  const tok = (n) => Number(n).toLocaleString('id-ID');
  const pct = (v, d = 1) => idn(100 * v, d, d) + '%';
  /** USD gaya Indonesia: ≥ 1000 tanpa desimal; ≥ 1 dua–tiga desimal; < 1 empat angka penting (min. 3 desimal). */
  const usd = (v) => {
    if (v == null || !isFinite(v)) return '–';
    const a = Math.abs(v);
    if (a === 0) return '$0';
    if (a >= 1000) return '$' + idn(v, 0);
    if (a >= 1) return '$' + idn(v, 3, 2);
    return '$' + Number(v.toPrecision(4)).toLocaleString('id-ID', { minimumFractionDigits: 3, maximumFractionDigits: 7 });
  };
  const H = () => VAI.assets['harga-snapshot'];
  let TB = null;
  const tabel = () => (TB = TB || Object.fromEntries(H().model.map((m) => [m.id, m])));
  const NAMA = (id) => { const m = tabel()[id]; return m ? m.nama.replace(' (deepseek-flash)', '') : id; };
  const PENDEK = { 'gpt-6.3-astra': 'GPT-6.3 Astra', 'gpt-6.2-sol': 'GPT-6.2 Sol', 'gpt-6.1-terra': 'GPT-6.1 Terra', 'gpt-6-luna': 'GPT-6 Luna', 'claude-fable-5-2': 'Fable 5.2', 'claude-opus-5-6': 'Opus 5.6', 'claude-sonnet-5-6': 'Sonnet 5.6', 'claude-haiku-5-5': 'Haiku 5.5', 'gemini-4-carbon': 'Gemini Carbon', 'gemini-4-neon': 'Gemini Neon', 'gemini-helium': 'Gemini Helium', 'gemini-3.8-flash': 'Gemini 3.8 Flash', 'deepseek-flash': 'deepseek-flash', 'deepseek-v4-pro': 'DeepSeek V4 Pro', 'grok-4.7': 'Grok 4.7' };
  const MJ = 1e6;

  /* =====================================================================
     Mesin biaya (sama dengan cost.biaya_permintaan). t: {n_baru, n_cache, n_tulis, n_think, n_jawab}
     o: {mode: standard|batch|fast|offpeak|latar2h|latar8h, ttl: pendek|panjang, geo: bool}
     ===================================================================== */
  const GEO_VENDOR = { Anthropic: 1.1, OpenAI: 1.1 };
  const ALASAN = {
    batch: (m) => (m.vendor === 'DeepSeek' ? 'batch tidak tercantum di halaman DeepSeek' : m.vendor === 'xAI' ? 'diskon batch xAI tidak dicek riset' : 'batch tidak tercantum untuk model ini'),
    fast: () => 'mode cepat tidak tercantum untuk model ini',
    offpeak: () => 'off-peak hanya DeepSeek',
    latar: () => 'jendela latar hanya OpenAI',
  };
  const lewatAmbang = (m, N) => (m.ambang == null ? false : m.ambang_inklusif ? N >= m.ambang : N > m.ambang);
  function hitungBiaya(m, t, o = {}) {
    const nb = t.n_baru || 0, nc = t.n_cache || 0, nw = t.n_tulis || 0, nt = t.n_think || 0, nj = t.n_jawab || 0;
    const mode = o.mode || 'standard', ttl = o.ttl || 'pendek';
    const N = nb + nc + nw, long = lewatAmbang(m, N);
    const L = long ? m.long || {} : null;
    const pIn = long ? L.p_in : m.p_in, pOut = long ? L.p_out : m.p_out;
    const pCache = long && L.p_cache != null ? L.p_cache : m.p_cache || 0;
    let pW = long ? L[ttl === 'panjang' ? 'p_w2' : 'p_w1'] : m[ttl === 'panjang' ? 'p_w2' : 'p_w1'];
    const tulisTerpisah = !!pW;
    if (!pW) pW = pIn; // vendor tanpa tarif tulis terpisah: token tulis = token input biasa
    let k = 1, alasan = null;
    if (mode === 'batch') { if (!m.batch) alasan = 'batch'; else k *= m.batch; }
    else if (mode === 'fast') { if (!m.fast) alasan = 'fast'; else k *= m.fast; }
    else if (mode === 'offpeak') { if (!m.offpeak) alasan = 'offpeak'; else k *= m.offpeak.p_in / m.p_in; }
    else if (mode === 'latar2h' || mode === 'latar8h') { if (!m.latar) alasan = 'latar'; else k *= m.latar[mode === 'latar2h' ? '2h' : '8h']; }
    if (alasan) return { ok: false, id: m.id, alasan: ALASAN[alasan](m) };
    const geoOn = !!(o.geo && GEO_VENDOR[m.vendor]);
    if (geoOn) k *= GEO_VENDOR[m.vendor];
    const r = { ok: true, id: m.id, tarif: long ? 'long' : 'short', N, tulisTerpisah, geoOn, n: { nb, nc, nw, nt, nj },
      masukan: (nb * pIn) / MJ, cache: (nc * pCache) / MJ, tulis: (nw * pW) / MJ, think: (nt * pOut) / MJ, jawab: (nj * pOut) / MJ,
      h: { p_in: pIn, p_cache: pCache, p_w: pW, p_out: pOut }, pengali: k };
    r.keluaran = r.think + r.jawab;
    r.dasar = r.masukan + r.cache + r.tulis + r.keluaran;
    r.total = r.dasar * k;
    r.porsiKeluaran = r.dasar > 0 ? r.keluaran / r.dasar : 0;
    return r;
  }
  const h31 = (a, b) => (3 * a + b) / 4;
  const routing = (p, r, a, acc, cr = 0) => { // acc = {hm, hs, am, as}
    const keH = p * a + (1 - p) * (1 - a), rel = keH / r + (1 - keH) + cr;
    const mutu = p * a * acc.hm + p * (1 - a) * acc.am + (1 - p) * (1 - a) * acc.hs + (1 - p) * a * acc.as;
    return { rel, hemat: 1 - rel, mutu, keH };
  };
  const kaskade = (q, r, v = 0) => { const rel = 1 / r + v + q; return { rel, hemat: 1 - rel }; };
  VAI.m45 = Object.assign(VAI.m45 || {}, { hitungBiaya, routing, kaskade, usd });

  /* warna komponen (konsisten di semua lab) */
  const KOMP = (T) => [
    { k: 'masukan', label: 'masukan', color: T.yellow },
    { k: 'cache', label: 'cache read', color: T.cyan },
    { k: 'tulis', label: 'tulis cache', color: T.orange },
    { k: 'think', label: 'thinking', color: T.violet, hatch: true },
    { k: 'jawab', label: 'jawaban', color: T.violet },
  ];
  const hatchCache = {};
  const hatch = (ctx, color) => {
    const key = color; if (hatchCache[key]) return hatchCache[key];
    const c = document.createElement('canvas'); c.width = c.height = 8; const g = c.getContext('2d');
    g.fillStyle = color; g.globalAlpha = 0.32; g.fillRect(0, 0, 8, 8); g.globalAlpha = 1;
    g.strokeStyle = color; g.lineWidth = 2.2; g.beginPath(); g.moveTo(-2, 10); g.lineTo(10, -2); g.moveTo(-2, 2); g.lineTo(2, -2); g.moveTo(6, 10); g.lineTo(10, 6); g.stroke();
    return (hatchCache[key] = ctx.createPattern(c, 'repeat'));
  };
  window.addEventListener('vai:theme', () => { for (const k in hatchCache) delete hatchCache[k]; });
  const placeTip = (tipEl, stage, canvas, x, y) => {
    const sw = stage.clientWidth, tw = tipEl.offsetWidth, th = tipEl.offsetHeight;
    let left = canvas.offsetLeft + x + 14, top = canvas.offsetTop + y + 14;
    if (left + tw > sw - 6) left = canvas.offsetLeft + x - tw - 14;
    if (left < 4) left = 4;
    if (top + th > canvas.offsetTop + canvas.clientHeight + 40) top = canvas.offsetTop + y - th - 10;
    tipEl.style.left = left + 'px'; tipEl.style.top = Math.max(4, top) + 'px';
  };

  /* =====================================================================
     HERO — komposisi biaya satu langkah agen, thinking dianimasikan 0 → 16.000
     ===================================================================== */
  const HERO_MODEL = ['gpt-6.3-astra', 'claude-opus-5-6', 'gemini-4-carbon', 'claude-haiku-5-5'];
  const heroBiaya = (id, think) => hitungBiaya(tabel()[id], { n_baru: 5000, n_cache: 45000, n_think: think, n_jawab: 1000 });
  VAI.lab('hero-m45', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Komposisi biaya satu langkah agen di empat model; token thinking bertambah dan porsi keluaran naik');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'dihitung di browser · harga resmi 24 Des 2026'; el.appendChild(cap);
    const ctx = cv.getContext('2d'); let w = 300, h = 300, raf = 0, visible = true, t0 = performance.now();
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = (think) => {
      const T = Plot.theme(), K = KOMP(T), narrow = w < 430;
      ctx.clearRect(0, 0, w, h);
      const L = 14, R = w - 14;
      Plot.text(ctx, narrow ? 'Satu langkah agen' : 'Satu langkah agen: 50.000 token konteks (90% cache)', L, 26, { theme: T, size: narrow ? 14 : 15, weight: 700, color: T.ink });
      Plot.text(ctx, '+ 1.000 token jawaban, thinking:', L, 46, { theme: T, size: 12.5, color: T.ink2 });
      Plot.text(ctx, tok(Math.round(think / 100) * 100) + ' token', R, 46, { theme: T, size: 15, weight: 700, color: T.violet, align: 'right', mono: true });
      const top = 66, avail = h - top - 66, rowH = Math.min(62, avail / HERO_MODEL.length), barH = Math.min(18, rowH * 0.34);
      HERO_MODEL.forEach((id, i) => {
        const r = heroBiaya(id, think), y = top + i * rowH;
        Plot.text(ctx, PENDEK[id], L, y + 14, { theme: T, size: 12.5, weight: 650, color: T.ink });
        Plot.text(ctx, usd(r.total) + ' · keluaran ' + pct(r.porsiKeluaran, 0), R, y + 14, { theme: T, size: 12, mono: true, align: 'right', color: T.ink2 });
        let x = L; const bw = R - L, by = y + 21;
        K.forEach((k) => { const v = r[k.k]; if (!v) return; const ww = (bw * v) / r.dasar; ctx.fillStyle = k.hatch ? hatch(ctx, k.color) : k.color; ctx.fillRect(x, by, ww, barH); x += ww; });
      });
      const ly = top + HERO_MODEL.length * rowH + 10; let lx = L;
      [['masukan', T.yellow, false], ['cache', T.cyan, false], ['thinking', T.violet, true], ['jawaban', T.violet, false]].forEach(([lab, col, hat]) => { ctx.fillStyle = hat ? hatch(ctx, col) : col; ctx.fillRect(lx, ly - 9, 11, 11); Plot.text(ctx, lab, lx + 15, ly, { theme: T, size: 11.5, color: T.ink2 }); ctx.font = `500 11.5px ${T.font}`; lx += 15 + ctx.measureText(lab).width + 12; });
    };
    const loop = (now) => {
      if (!visible) return;
      const ph = ((now - t0) / 9000) % 1, s = 0.5 - 0.5 * Math.cos(2 * Math.PI * ph); // 0 → 1 → 0 dalam 9 detik
      draw(16000 * s);
      raf = requestAnimationFrame(loop);
    };
    new ResizeObserver(() => { size(); if (!visible) draw(8000); }).observe(el);
    new IntersectionObserver((es) => { const v = es[es.length - 1].isIntersecting; if (v && !visible) { visible = true; raf = requestAnimationFrame(loop); } else if (!v && visible) { visible = false; cancelAnimationFrame(raf); } }).observe(el);
    if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) { visible = false; size(); draw(8000); return; }
    size(); draw(8000); raf = requestAnimationFrame(loop);
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Penjelajah Harga
     ===================================================================== */
  const INPUTS = [0, 500, 1000, 2000, 3000, 5000, 7500, 10000, 12000, 15000, 20000, 25000, 30000, 40000, 50000, 60000, 75000, 90000, 100000, 100001, 120000, 150000, 175000, 199999, 200000, 225000, 250000, 270000, 272000, 272001, 280000, 300000, 350000, 400000, 450000, 500000, 600000, 700000, 800000, 900000, 1000000];
  const DEF_MODEL = ['gpt-6.3-astra', 'claude-opus-5-6', 'gemini-4-carbon', 'gpt-6.2-sol', 'claude-haiku-5-5', 'deepseek-flash'];
  const DEF1 = { in: 10, cache: 0, think: 4000, ans: 1000, mode: 'standard', scale: 'comp', tulis: 'tidak', geo: false };
  const bacaLab1 = (c) => {
    const masukan = INPUTS[+c('in').value], porsi = +c('cache').value / 100, nCache = Math.round(masukan * porsi), sisa = masukan - nCache, tulis = c('tulis').value;
    return { masukan, porsi, tulis, t: { n_baru: tulis === 'tidak' ? sisa : 0, n_cache: nCache, n_tulis: tulis === 'tidak' ? 0 : sisa, n_think: +c('think').value, n_jawab: +c('ans').value }, o: { mode: c('mode').value, ttl: tulis === 'panjang' ? 'panjang' : 'pendek', geo: c('geo').checked } };
  };
  VAI.lab('lab-penjelajah-harga', (el) => {
    const { c, r } = kit(el), stage = el.querySelector('.lab-stage'), tipEl = r('tip');
    const pilih = new Set(DEF_MODEL); let st = null, rows = [], hoverIdx = -1, selId = null;
    r('models').innerHTML = H().model.map((m) => `<label class="m45-chip"><input type="checkbox" value="${m.id}" ${pilih.has(m.id) ? 'checked' : ''}>${esc(PENDEK[m.id] || m.nama)}</label>`).join('');
    const T0 = Plot.theme();
    r('legend').innerHTML = KOMP(T0).map((k) => `<span><i style="background:${k.hatch ? `repeating-linear-gradient(45deg, ${k.color} 0 2px, transparent 2px 5px), color-mix(in srgb, ${k.color} 30%, transparent)` : k.color}"></i>${k.label}</span>`).join('');
    const syncOut = () => { r('o-in').textContent = tok(INPUTS[+c('in').value]); r('o-think').textContent = tok(+c('think').value); r('o-ans').textContent = tok(+c('ans').value); };
    let plot = null;
    plot = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const K = KOMP(theme), narrow = w < 560, lw = narrow ? 0 : 128, vw = narrow ? 0 : 150, rowH = narrow ? 46 : 30, top = 8;
      const x0 = lw + 6, x1 = w - vw - 8, bw = Math.max(40, x1 - x0), maxTot = Math.max(1e-12, ...st.res.filter((q) => q.ok).map((q) => q.total));
      rows = [];
      st.res.forEach((q, i) => {
        const y = top + i * rowH, barY = narrow ? y + 20 : y + 6, barH = narrow ? 16 : 18, name = PENDEK[q.id] || q.id;
        if (narrow) { Plot.text(ctx, name, 2, y + 13, { theme, size: 12.5, weight: 650, color: q.ok ? theme.ink : theme.muted }); }
        else Plot.text(ctx, Plot.fitText(ctx, [name], lw - 4, { size: 12.5, theme }), lw, y + 20, { theme, size: 12.5, weight: 650, align: 'right', color: q.ok ? theme.ink : theme.muted });
        if (!q.ok) {
          ctx.fillStyle = theme.panel3 || theme.panel2; ctx.fillRect(x0, barY, bw, barH);
          Plot.text(ctx, Plot.fitText(ctx, [q.alasan, 'tidak tersedia'], bw - 10, { size: 11.5, theme }), x0 + 8, barY + barH - 4, { theme, size: 11.5, color: theme.muted });
          rows.push({ y0: barY, y1: barY + barH, q, segs: [] });
          return;
        }
        const scale = st.scale === 'abs' ? (bw * q.total) / maxTot : bw;
        let x = x0; const segs = [];
        K.forEach((k) => { const v = q[k.k]; if (!v) return; const ww = (scale * v) / q.dasar; ctx.fillStyle = k.hatch ? hatch(ctx, k.color) : k.color; ctx.fillRect(x, barY, Math.max(0.5, ww), barH); segs.push({ k, x0: x, x1: x + ww }); x += ww; });
        if (i === hoverIdx || q.id === selId) { ctx.strokeStyle = q.id === selId ? theme.accent : theme.ink; ctx.lineWidth = q.id === selId ? 2 : 1.2; ctx.strokeRect(x0 - 1, barY - 1, (st.scale === 'abs' ? scale : bw) + 2, barH + 2); }
        const val = usd(q.total) + ' · ' + pct(q.porsiKeluaran, 1) + (q.tarif === 'long' ? ' · Long' : '');
        if (narrow) Plot.text(ctx, val, w - 2, y + 13, { theme, size: 12, mono: true, align: 'right', color: q.tarif === 'long' ? theme.red : theme.ink2 });
        else Plot.text(ctx, val, x1 + 8, y + 20, { theme, size: 12, mono: true, color: q.tarif === 'long' ? theme.red : theme.ink2 });
        rows.push({ y0: barY - 3, y1: barY + barH + 3, q, segs });
      });
    }, { height: 200 });
    const tipHtml = (q) => {
      const n = q.n, hh = q.h, m = tabel()[q.id];
      const baris = [['masukan baru', n.nb, hh.p_in], ['cache read', n.nc, hh.p_cache], ['tulis cache', n.nw, hh.p_w], ['thinking', n.nt, hh.p_out], ['jawaban', n.nj, hh.p_out]].filter((b) => b[1] > 0);
      return `<b>${esc(m.nama)}</b> · tarif ${q.tarif === 'long' ? '<b style="color:var(--red)">Long</b> (lewat ambang)' : 'short'}<br>` + baris.map(([lab, nn, hp]) => `${lab}: ${tok(nn)} × $${idn(hp, 4)}/1M = ${usd((nn * hp) / MJ)}`).join('<br>') +
        (q.pengali !== 1 ? `<br>× pengali ${idn(q.pengali, 3)}` : '') + (q.tulis && !q.tulisTerpisah ? '<br><i>tanpa tarif tulis terpisah: token tulis = input biasa</i>' : '') + `<br>= <b>${usd(q.total)}</b> · keluaran ${pct(q.porsiKeluaran)}`;
    };
    const rinci = () => {
      if (!st) return; const q = st.res.find((x) => x.id === selId && x.ok);
      if (!q) { r('rinci').innerHTML = '<p class="m45-note">Tidak ada model yang mendukung mode ini.</p>'; return; }
      const n = q.n, hh = q.h, m = tabel()[q.id];
      const baris = [['masukan baru', n.nb, hh.p_in, q.masukan], ['cache read', n.nc, hh.p_cache, q.cache], ['tulis cache', n.nw, hh.p_w, q.tulis], ['thinking', n.nt, hh.p_out, q.think], ['jawaban', n.nj, hh.p_out, q.jawab]];
      r('rinci').innerHTML = `<h4>Rincian ${esc(m.nama)} <span class="m45-note" style="display:inline">· tarif ${q.tarif === 'long' ? '<b style="color:var(--red)">Long</b> (N = ' + tok(q.N) + ' lewat ambang ' + (m.ambang_inklusif ? '≥ ' : '&gt; ') + tok(m.ambang) + ')' : 'short'}</span></h4><div class="table-wrap"><table class="m45-num"><thead><tr><th>komponen</th><th class="n">token</th><th class="n">$/1M</th><th class="n">USD</th><th class="n">porsi</th></tr></thead><tbody>` +
        baris.map(([lab, nn, hp, v]) => `<tr><td>${lab}</td><td class="n">${tok(nn)}</td><td class="n">${idn(hp, 4)}</td><td class="n">${usd(v)}</td><td class="n">${q.dasar ? pct(v / q.dasar) : '–'}</td></tr>`).join('') +
        `</tbody></table></div><p class="m45-note">Jumlah ${usd(q.dasar)} × pengali ${idn(q.pengali, 3)}${q.geoOn ? ' (termasuk residensi ×1,1)' : ''} = <b>${usd(q.total)}</b>. ${q.tulis && !q.tulisTerpisah ? 'Vendor ini tanpa tarif tulis terpisah: token tulis ditagih tarif input biasa. ' : ''}Sumber: ${esc(m.url)} (${esc(m.tanggal_baca)}).</p>`;
    };
    const compute = () => {
      syncOut();
      const s = bacaLab1(c), ids = H().model.map((m) => m.id).filter((id) => pilih.has(id));
      const res = ids.map((id) => hitungBiaya(tabel()[id], s.t, s.o));
      res.sort((a, b) => (a.ok === b.ok ? (b.ok ? b.total - a.total : 0) : a.ok ? -1 : 1));
      st = { res, scale: c('scale').value };
      if (!res.some((q) => q.ok && q.id === selId)) { const f = res.find((q) => q.ok); selId = f ? f.id : null; }
      rinci();
      const narrow = plot.w < 560; plot.setHeight(Math.max(60, 8 + res.length * (narrow ? 46 : 30) + 6));
      const ok = res.filter((q) => q.ok);
      const out = [];
      if (ok.length) {
        const mx = ok[0], mn = ok[ok.length - 1], por = ok.map((q) => q.porsiKeluaran);
        out.push(stat(usd(mx.total), 'termahal: ' + esc(PENDEK[mx.id]), 'acc'), stat(usd(mn.total), 'termurah: ' + esc(PENDEK[mn.id]), 'cyan'));
        out.push(stat(mn.total > 0 ? '×' + idn(mx.total / mn.total, 1) : '–', 'termahal ÷ termurah'));
        out.push(stat(Math.min(...por) === Math.max(...por) ? pct(por[0]) : pct(Math.min(...por), 1) + '–' + pct(Math.max(...por), 1), 'porsi keluaran', 'good'));
      } else out.push(stat('–', 'tidak ada model yang mendukung mode ini'));
      out.push(stat(tok(s.masukan) + ' / ' + tok(s.t.n_think + s.t.n_jawab), 'token masukan / keluaran'));
      r('out').innerHTML = out.join('');
      let warn = el.querySelector('.m45-warn.lab1');
      const msg = s.tulis !== 'tidak' && s.porsi === 1 ? 'Porsi cache 100% dengan tulis cache: tidak ada token baru untuk ditulis.' : s.o.geo ? 'Residensi: ×1,1 hanya untuk Anthropic dan OpenAI; vendor lain tanpa data premi residensi (dihitung tanpa premi).' : c('mode').value === 'fast' ? 'Mode cepat: Anthropic dan OpenAI ×2, Google Priority ×1,8; harga cache di mode Priority Google tidak dicek riset (lab mengalikan semua komponen).' : '';
      if (msg) { if (!warn) { warn = document.createElement('p'); warn.className = 'm45-warn lab1'; stage.appendChild(warn); } warn.textContent = msg; warn.style.display = ''; } else if (warn) warn.style.display = 'none';
      plot.redraw();
    };
    r('bars').addEventListener('mousemove', (e) => {
      if (!st) return; const p = plot.pos(e), row = rows.findIndex((q) => p.y >= q.y0 && p.y <= q.y1);
      if (row !== hoverIdx) { hoverIdx = row; plot.redraw(); }
      if (row < 0 || !rows[row].q.ok) { tipEl.style.display = 'none'; return; }
      tipEl.innerHTML = tipHtml(rows[row].q); tipEl.style.display = 'block'; placeTip(tipEl, stage, r('bars'), p.x, p.y);
    });
    r('bars').addEventListener('mouseleave', () => { tipEl.style.display = 'none'; hoverIdx = -1; plot.redraw(); });
    r('bars').addEventListener('click', (e) => { if (!st) return; const p = plot.pos(e), row = rows.find((q) => p.y >= q.y0 && p.y <= q.y1); if (row && row.q.ok) { selId = row.q.id; rinci(); plot.redraw(); } });
    r('models').addEventListener('change', (e) => { if (e.target.checked) pilih.add(e.target.value); else pilih.delete(e.target.value); if (!pilih.size) { pilih.add(e.target.value); e.target.checked = true; VAI.toast('Minimal satu model dipilih'); } compute(); });
    const setNilai = (v) => { c('in').value = v.in; c('cache').value = v.cache; c('think').value = v.think; c('ans').value = v.ans; c('mode').value = v.mode; c('tulis').value = v.tulis; c('geo').checked = v.geo; if (v.scale) c('scale').value = v.scale; VAI.refreshControls(el); compute(); };
    el._st = () => st; // kait QA (probe)
    c('contohB').addEventListener('click', () => setNilai({ in: INPUTS.indexOf(50000), cache: 90, think: 8000, ans: 1000, mode: 'standard', tulis: 'tidak', geo: false }));
    c('reset').addEventListener('click', () => { pilih.clear(); DEF_MODEL.forEach((id) => pilih.add(id)); r('models').querySelectorAll('input').forEach((x) => { x.checked = pilih.has(x.value); }); setNilai(DEF1); });
    el.addEventListener('input', VAI.debounce((e) => { if (!e.target.closest('[data-role=models]')) compute(); }, 16));
    el.addEventListener('change', (e) => { if (e.target.matches('select, [data-c=geo]')) compute(); });
    compute();
  });

  /* =====================================================================
     LAB 2 — Permukaan Biaya 3D
     ===================================================================== */
  const EFFORTS = ['none', 'low', 'medium', 'high', 'xhigh', 'max'];
  const LM_LIST = [1000, 2000, 5000, 10000, 20000, 50000, 75000, 98000, 99000, 100000, 100001, 101000, 120000, 150000, 175000, 198000, 199000, 199999, 200000, 201000, 225000, 250000, 260000, 270000, 271000, 272000, 272001, 273000, 275000, 280000, 300000, 350000, 400000, 450000, 499000, 500000, 501000, 600000, 700000, 800000, 900000];
  const L_MIN = 1000, L_MAX = 900000;
  const targetPangkas = (m) => (m.ambang == null ? null : m.ambang - 2000); // sisakan margin 2.000 token
  const permukaanZ = (m, ans, eff) => {
    const lmax = m.konteks ? Math.min(L_MAX, m.konteks) : L_MAX, cols = [];
    for (let i = 0; i < 60; i++) cols.push(Math.round(10 ** (Math.log10(L_MIN) + (i * (Math.log10(lmax) - Math.log10(L_MIN))) / 59)));
    let cliff = null;
    if (m.ambang != null && m.ambang < lmax) {
      const a = m.ambang_inklusif ? m.ambang - 1 : m.ambang, b = a + 1; // a = nilai terakhir short, b = pertama long
      cols.push(a - 500, a, b, b + 500); cliff = [a, b];
    }
    const L = Array.from(new Set(cols)).filter((x) => x >= L_MIN && x <= lmax).sort((x, y) => x - y);
    const Z = EFFORTS.map((e) => L.map((n) => hitungBiaya(m, { n_baru: n, n_think: eff[e], n_jawab: ans }).total));
    return { L, Z, cliff, lmax };
  };
  VAI.lab('lab-permukaan-biaya-3d', (el) => {
    const { c, r } = kit(el), eff = Object.assign({}, H().permukaan.effort);
    r('effmap').innerHTML = EFFORTS.map((e) => `<label>${e}<input type="number" min="0" max="128000" step="500" value="${eff[e]}" data-eff="${e}" aria-label="token thinking effort ${e}"></label>`).join('');
    const v = V3.create(el.querySelector('.v3-host'), { height: 400, grid: { size: 10, div: 10, y: 0 }, camera: [6.5, 5.2, 7.5], help: 'Seret: putar · Scroll: zoom · Arahkan ke permukaan: biaya' });
    const SX = 8, SZ = 4, HT = 3;
    let G = null, marker = null, mline = null, mlabel = null, surf = null;
    const syncOut = () => { r('o-L').textContent = tok(LM_LIST[+c('L').value]); r('o-ans').textContent = tok(+c('ans').value); };
    const xOf = (n) => -SX / 2 + (SX * (Math.log10(n) - Math.log10(L_MIN))) / (Math.log10(L_MAX) - Math.log10(L_MIN));
    const zOf = (ri) => SZ / 2 - (ri * SZ) / (EFFORTS.length - 1);
    const zval = (cost) => (G.log ? Math.log10(Math.max(cost, 1e-6)) : cost);
    const yOf = (cost) => ((zval(cost) - G.vmin) / (G.vmax - G.vmin || 1)) * HT;
    let slice = null;
    slice = Plot.mount(r('slice'), ({ ctx, w, h, theme }) => {
      if (!G) return;
      const ei = EFFORTS.indexOf(c('effort').value), a = Plot.area(w, h, { l: 58, r: 14, t: 22, b: 34 });
      const ys = G.Z[ei], lo = G.log ? Math.min(...ys) * 0.8 : 0, hi = Math.max(...ys) * (G.log ? 1.25 : 1.08);
      const { sx, sy } = Plot.axes(ctx, a, { x: [L_MIN, L_MAX], y: [lo, hi], xlog: true, ylog: G.log, theme, xfmt: (x) => (x >= 1e6 ? '1M' : x >= 1000 ? idn(x / 1000, 0) + 'K' : String(x)), yfmt: (y) => usd(y) });
      Plot.text(ctx, `irisan effort ${c('effort').value} · ${PENDEK[G.m.id]}`, a.x0, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      if (G.m.ambang != null && G.m.ambang <= L_MAX) { const xa = sx(G.m.ambang); ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = theme.red; ctx.beginPath(); ctx.moveTo(xa, a.y0); ctx.lineTo(xa, a.y1); ctx.stroke(); ctx.restore(); const lt = 'ambang ' + tok(G.m.ambang); ctx.font = `500 11px ${theme.font}`; const kiri = xa + 4 + ctx.measureText(lt).width > a.x1; Plot.text(ctx, lt, kiri ? xa - 4 : xa + 4, a.y0 + 12, { theme, size: 11, color: theme.red, align: kiri ? 'right' : 'left' }); }
      if (G.lmax < L_MAX) { const xm = sx(G.lmax); ctx.fillStyle = theme.panel2; ctx.globalAlpha = 0.7; ctx.fillRect(xm, a.y0, a.x1 - xm, a.h); ctx.globalAlpha = 1; Plot.text(ctx, 'di luar jendela konteks', Math.min(xm + 4, a.x1 - 120), a.y0 + 26, { theme, size: 11, color: theme.muted }); }
      Plot.line(ctx, G.L, ys, sx, sy, { color: theme.accent, width: 2.2, clip: a });
      const Lm = LM_LIST[+c('L').value];
      if (Lm <= G.lmax) { const cm = hitungBiaya(G.m, { n_baru: Lm, n_think: eff[c('effort').value], n_jawab: +c('ans').value }).total; Plot.dot(ctx, sx(Lm), sy(cm), 5, theme.accent, theme.panel); const lab = tok(Lm) + ' · ' + usd(cm); const tx = sx(Lm) > a.x0 + a.w * 0.6 ? sx(Lm) - 8 : sx(Lm) + 8; Plot.text(ctx, lab, tx, Math.max(a.y0 + 12, sy(cm) - 9), { theme, size: 11.5, mono: true, align: sx(Lm) > a.x0 + a.w * 0.6 ? 'right' : 'left', color: theme.ink }); }
    }, { height: 210 });
    const buildScene = () => {
      const m = tabel()[c('model').value], ans = +c('ans').value, log = c('zscale').value === 'log';
      const P = permukaanZ(m, ans, eff);
      const flat = P.Z.flat(), Zs = P.Z.map((row) => row.map((x) => (log ? Math.log10(Math.max(x, 1e-6)) : x)));
      G = { m, ans, log, L: P.L, Z: P.Z, cliff: P.cliff, lmax: P.lmax, vmin: log ? Math.min(...Zs.flat()) : 0, vmax: Math.max(...Zs.flat()) };
      c('pangkas').style.display = m.ambang != null ? '' : 'none';
      if (!v) { slice.redraw(); return; }
      v.clear(); marker = mline = mlabel = null;
      surf = v.surface(Zs, { sizeX: SX, sizeZ: SZ, height: HT, vmin: G.vmin, vmax: G.vmax, cmap: 'viridis', wire: true, tip: (ri, ci) => { const L = G.L[ci], e = EFFORTS[ri], q = hitungBiaya(m, { n_baru: L, n_think: eff[e], n_jawab: ans }); return `<b>effort ${e}</b> · ${tok(L)} token<br>${usd(q.total)} · tarif ${q.tarif === 'long' ? '<b style="color:var(--red)">Long</b>' : 'short'}`; } });
      // sumbu x non-seragam (log konteks + titik tepat di ambang); warnai dinding tebing merah
      const geo = surf.mesh.geometry, pos = geo.attributes.position, col = geo.attributes.color, rows = EFFORTS.length, cols = G.L.length, red = v.col('--red');
      const cA = P.cliff ? G.L.indexOf(P.cliff[0]) : -1, cB = P.cliff ? G.L.indexOf(P.cliff[1]) : -1;
      for (let ri = 0; ri < rows; ri++) for (let ci = 0; ci < cols; ci++) { const idx = (rows - 1 - ri) * cols + ci; pos.setX(idx, xOf(G.L[ci])); if (ci === cA || ci === cB) { col.setXYZ(idx, red.r, red.g, red.b); } }
      pos.needsUpdate = true; col.needsUpdate = true; geo.computeVertexNormals(); geo.computeBoundingSphere(); geo.computeBoundingBox();
      if (surf.mesh.children[0]) { surf.mesh.children[0].geometry.dispose(); surf.mesh.children[0].geometry = new v.THREE.WireframeGeometry(geo); }
      if (m.ambang != null && m.ambang <= G.lmax) {
        const xa = xOf(m.ambang); v.box({ size: [0.02, HT * 1.08, SZ], pos: [xa, (HT * 1.08) / 2, 0], color: '--red', opacity: 0.16, edges: false });
        const lab = (m.ambang_inklusif ? '≥ ' : '> ') + idn(m.ambang / 1000, 0) + 'K';
        v.label('ambang ' + lab, [xa, HT * 1.16, -SZ / 2], { cls: 'small' });
      }
      const xs = [[1000, '1K'], [10000, '10K'], [100000, '100K'], [G.lmax, G.lmax >= 900000 ? '900K' : idn(G.lmax / 1000, 0) + 'K']];
      xs.forEach(([n, t]) => v.label(t, [xOf(n), 0, SZ / 2 + 0.5], { cls: 'plain small' }));
      v.label('konteks (token, log)', [0.6, 0, SZ / 2 + 1.05], { cls: 'plain small' });
      EFFORTS.forEach((e, ri) => { if (ri % (el.clientWidth < 520 ? 2 : 1) === 0 || ri === EFFORTS.length - 1) v.label(e, [-SX / 2 - 0.55, 0, zOf(ri)], { cls: 'plain small' }); });
      if (el.clientWidth >= 520) v.label('effort ↓', [-SX / 2 - 0.55, 0, -SZ / 2 - 0.6], { cls: 'plain small' });
      v.label('maks ' + usd(Math.max(...flat)), [-SX / 2, HT + 0.25, -SZ / 2], { cls: 'small' });
      placeMarker();
      const box = new v.THREE.Box3(new v.THREE.Vector3(-SX / 2 - 1.1, 0, -SZ / 2 - 0.7), new v.THREE.Vector3(xOf(G.lmax) + 0.3, HT * 1.2, SZ / 2 + 1.1));
      v.fit(box, 1.04, [-0.62, 0.62, 0.95]); // dari sisi konteks pendek: muka tebing (menghadap −x) terlihat
    };
    const placeMarker = () => {
      const Lm = LM_LIST[+c('L').value], e = c('effort').value, ri = EFFORTS.indexOf(e);
      if (v && G) {
        if (marker) { marker.parent && marker.parent.remove(marker); marker = null; }
        if (mline) { mline.parent && mline.parent.remove(mline); mline.geometry.dispose(); mline = null; }
        if (mlabel) { mlabel.remove(); mlabel = null; }
        if (Lm <= G.lmax) {
          const q = hitungBiaya(G.m, { n_baru: Lm, n_think: eff[e], n_jawab: G.ans }), p = [xOf(Lm), yOf(q.total), zOf(ri)];
          marker = v.sphere({ r: 0.12, pos: p, color: '--accent', tip: `<b>penanda</b> · ${tok(Lm)} token, effort ${e}<br>${usd(q.total)} (${q.tarif})` });
          marker.material.depthTest = false; marker.renderOrder = 10; // selalu terlihat walau berada di permukaan
          mline = v.line([[p[0], 0, p[2]], p], { color: '--accent', dashed: true, opacity: 0.8 });
          mlabel = v.label(usd(q.total), [p[0], p[1] + 0.62, p[2]], { cls: 'small' });
        }
      }
      readout();
      slice.redraw();
    };
    const readout = () => {
      if (!G) return;
      const Lm = LM_LIST[+c('L').value], e = c('effort').value, m = G.m, out = [];
      if (Lm > G.lmax) out.push(stat('–', `melebihi jendela konteks ${tok(G.lmax)} token`, 'bad'));
      else { const q = hitungBiaya(m, { n_baru: Lm, n_think: eff[e], n_jawab: G.ans }); out.push(stat(usd(q.total), `biaya di ${tok(Lm)} token, effort ${e}`, 'acc'), stat(q.tarif === 'long' ? 'Long' : 'short', 'tarif yang berlaku', q.tarif === 'long' ? 'bad' : 'good')); }
      if (G.cliff) { const qa = hitungBiaya(m, { n_baru: G.cliff[0], n_think: eff[e], n_jawab: G.ans }).total, qb = hitungBiaya(m, { n_baru: G.cliff[1], n_think: eff[e], n_jawab: G.ans }).total; out.push(stat('×' + idn(qb / qa, 2), `tebing ${tok(G.cliff[0])} → ${tok(G.cliff[1])} token`)); }
      else out.push(stat('tidak ada', 'tebing (tarif datar)', 'good'));
      const tp = targetPangkas(m);
      if (tp != null && Lm <= G.lmax && lewatAmbang(m, Lm)) { const a = hitungBiaya(m, { n_baru: Lm, n_think: eff[e], n_jawab: G.ans }).total, b = hitungBiaya(m, { n_baru: tp, n_think: eff[e], n_jawab: G.ans }).total; out.push(stat(pct(1 - b / a), `hemat bila dipangkas ke ${tok(tp)} token`, 'cyan')); }
      r('out').innerHTML = out.join('');
    };
    el._st = () => ({ G, L: LM_LIST[+c('L').value], effort: c('effort').value, eff }); // kait QA
    c('pangkas').addEventListener('click', () => { const m = tabel()[c('model').value], tp = targetPangkas(m); if (tp == null) return; const i = LM_LIST.indexOf(tp); if (i >= 0) { c('L').value = i; VAI.refreshControls(el); syncOut(); placeMarker(); VAI.toast(`Konteks dipangkas ke ${tok(tp)} token (margin 2.000 di bawah ambang)`); } });
    c('reset').addEventListener('click', () => { c('model').value = 'gpt-6.3-astra'; c('effort').value = 'medium'; c('L').value = LM_LIST.indexOf(280000); c('zscale').value = 'lin'; c('ans').value = 1000; Object.assign(eff, H().permukaan.effort); r('effmap').querySelectorAll('input').forEach((x) => { x.value = eff[x.dataset.eff]; }); VAI.refreshControls(el); syncOut(); buildScene(); });
    el.addEventListener('change', (e) => {
      if (e.target.dataset.eff) { const val = Math.max(0, Math.min(128000, Math.round(+e.target.value || 0))); e.target.value = val; eff[e.target.dataset.eff] = val; buildScene(); return; }
      if (e.target === c('model') || e.target === c('zscale')) buildScene();
      if (e.target === c('effort')) placeMarker();
    });
    c('L').addEventListener('input', VAI.rafThrottle(() => { syncOut(); placeMarker(); }));
    window.addEventListener('vai:theme', () => buildScene()); // warna dinding tebing dari --red ikut tema
    c('ans').addEventListener('input', VAI.debounce(() => { syncOut(); buildScene(); }, 60));
    syncOut(); buildScene();
  });

  /* =====================================================================
     LAB 3 — Kapabilitas vs Biaya per Tugas
     ===================================================================== */
  const CS = [0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1];
  const DATES = ['2024-12-31', '2025-01-31', '2025-02-28', '2025-03-31', '2025-04-30', '2025-05-31', '2025-06-30', '2025-07-31', '2025-08-31', '2025-09-30', '2025-10-31'];
  const BULAN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'];
  const blnTh = (d) => BULAN[+d.slice(5, 7) - 1] + ' ' + d.slice(0, 4);
  const VARIAN = [['gpt-5 (low)', 'gpt-5 (medium)', 'gpt-5 (high)'], ['DeepSeek-V3.2-Exp (Chat)', 'DeepSeek-V3.2-Exp (Reasoner)'], ['o3-mini (medium)', 'o3-mini (high)'], ['claude-3-7-sonnet-20250219 (no thinking)', 'claude-3-7-sonnet-20250219 (32k thinking tokens)'], ['claude-sonnet-4-20250514 (no thinking)', 'claude-sonnet-4-20250514 (32k thinking)'], ['claude-opus-4-20250514 (no think)', 'claude-opus-4-20250514 (32k thinking)'], ['gemini-2.5-flash-preview-05-20 (no think)', 'gemini-2.5-flash-preview-05-20 (24k think)'], ['gemini-2.5-pro-preview-06-05 (default think)', 'gemini-2.5-pro-preview-06-05 (32k think)'], ['o3', 'o3 (high)']];
  /** garis depan: urut biaya naik (seri: skor turun), ambil titik yang skornya melampaui semua sebelumnya */
  const garisDepan = (pts) => { const s = pts.slice().sort((a, b) => a.x - b.x || b.y - a.y); let best = -Infinity; const f = []; for (const p of s) if (p.y > best) { f.push(p); best = p.y; } return f; };
  const aiderPts = (sampai) => H().aider.baris.filter((b) => b.usd > 0 && (!sampai || b.tanggal <= sampai)).map((b) => ({ x: b.usd, y: b.lulus, label: b.model, d: b }));
  const eciPts = () => VAI.assets['leaderboard-snapshot'].eci.model.filter((m) => m.snapshot && m.harga).map((m) => ({ x: m.harga.campuran, y: m.eci, label: m.model, d: m }));
  const A_c = (pts, c) => { const q = pts.filter((p) => p.x <= c); return q.length ? q.reduce((a, b) => (b.y > a.y ? b : a)) : null; };
  const C_a = (pts, a) => { const q = pts.filter((p) => p.y >= a); return q.length ? q.reduce((x, y) => (y.x < x.x ? y : x)) : null; };
  VAI.lab('lab-kapabilitas-vs-biaya', (el) => {
    const { c, r } = kit(el), stage = el.querySelector('.lab-stage'), tipEl = r('tip');
    let st = null, plot = null, hits = [];
    const mode = () => c('mode').dataset.value || 'aider';
    const syncOut = () => { r('o-c').textContent = '$' + idn(CS[+c('c').value], 4, 2); r('o-a').textContent = c('a').value + '%'; r('o-date').textContent = blnTh(DATES[+c('date').value]); };
    plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const isA = st.mode === 'aider', a = Plot.area(w, h, { l: 50, r: 16, t: 16, b: 40 });
      const xr = isA ? [0.001, 1] : [0.1, 20], yr = isA ? [0, 100] : [154, 177];
      const { sx, sy } = Plot.axes(ctx, a, { x: xr, y: yr, xlog: true, theme, xlabel: isA ? 'USD per latihan (skala log)' : 'harga campuran 3:1 per 1 juta token (log) — BUKAN biaya per tugas', ylabel: isA ? 'lulus (%)' : 'ECI', xfmt: (x) => '$' + idn(x, 3) });
      const fset = new Set(st.front.map((p) => p.label));
      // pita "didominasi"
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.06; ctx.beginPath(); ctx.moveTo(sx(st.front[0].x), a.y1);
      st.front.forEach((p, i) => { ctx.lineTo(sx(p.x), sy(p.y)); const nx = st.front[i + 1]; ctx.lineTo(nx ? sx(nx.x) : a.x1, sy(p.y)); });
      ctx.lineTo(a.x1, a.y1); ctx.closePath(); ctx.fill(); ctx.restore();
      // varian effort
      if (isA && st.eff) { ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = theme.ink2; ctx.lineWidth = 1.1; VARIAN.forEach((g) => { const ps = g.map((n) => st.pts.find((p) => p.label === n)).filter(Boolean); if (ps.length < 2) return; ctx.beginPath(); ps.forEach((p, i) => (i ? ctx.lineTo(sx(p.x), sy(p.y)) : ctx.moveTo(sx(p.x), sy(p.y)))); ctx.stroke(); }); ctx.restore(); }
      // garis tangga garis depan
      ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.beginPath(); st.front.forEach((p, i) => { const x = sx(p.x), y = sy(p.y); if (!i) ctx.moveTo(x, y); else { ctx.lineTo(x, sy(st.front[i - 1].y)); ctx.lineTo(x, y); } }); ctx.lineTo(a.x1, sy(st.front[st.front.length - 1].y)); ctx.stroke(); ctx.restore();
      // anggaran dan target
      if (isA) {
        const xc = sx(st.c), ya = sy(st.a);
        ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = theme.cyan; ctx.beginPath(); ctx.moveTo(xc, a.y0); ctx.lineTo(xc, a.y1); ctx.stroke(); ctx.strokeStyle = theme.green; ctx.beginPath(); ctx.moveTo(a.x0, ya); ctx.lineTo(a.x1, ya); ctx.stroke(); ctx.restore();
        Plot.text(ctx, 'anggaran ' + '$' + idn(st.c, 4, 2), Math.min(xc + 4, a.x1 - 100), a.y1 - 6, { theme, size: 11, color: theme.cyan });
        Plot.text(ctx, 'target ' + st.a + '%', a.x0 + 4, ya - 5, { theme, size: 11, color: theme.green });
      }
      hits = [];
      const narrow = w < 520;
      st.pts.forEach((p) => { if (fset.has(p.label)) return; const x = sx(p.x), y = sy(p.y); Plot.dot(ctx, x, y, 3.6, theme.muted); hits.push({ x, y, p }); });
      const sorot = new Set([st.Ac && st.Ac.label, st.Ca && st.Ca.label].filter(Boolean)), placed = [];
      ctx.save(); ctx.font = `500 10.5px ${theme.font}`;
      st.front.forEach((p) => { const x = sx(p.x), y = sy(p.y); Plot.dot(ctx, x, y, 5, sorot.has(p.label) ? theme.cyan : theme.accent, theme.panel); hits.push({ x, y, p }); placed.push({ x0: x - 6, x1: x + 6, y0: y - 6, y1: y + 6 }); });
      st.front.forEach((p) => {
        if (narrow && !sorot.has(p.label)) return;
        const x = sx(p.x), y = sy(p.y), lab0 = p.label.replace('-2024-07-18', ''), lab = Plot.fitText(ctx, [lab0, lab0.slice(0, 18) + '…'], 170, { size: 10.5, theme }), tw = ctx.measureText(lab).width, right = x > a.x0 + a.w * 0.62;
        const lx0 = right ? x - 8 - tw : x + 8;
        const dy = [-8, 14, -20, 26, -32].find((d) => { const b = { x0: lx0 - 2, x1: lx0 + tw + 2, y0: y + d - 10, y1: y + d + 3 }; return b.y0 > a.y0 - 4 && b.y1 < a.y1 && !placed.some((q) => b.x0 < q.x1 && b.x1 > q.x0 && b.y0 < q.y1 && b.y1 > q.y0); });
        const d = dy == null ? -8 : dy; placed.push({ x0: lx0 - 2, x1: lx0 + tw + 2, y0: y + d - 10, y1: y + d + 3 });
        Plot.text(ctx, lab, right ? x - 8 : x + 8, y + d, { theme, size: 10.5, align: right ? 'right' : 'left', color: theme.ink });
      });
      ctx.restore();
    }, { height: 380 });
    const compute = () => {
      syncOut();
      const isA = mode() === 'aider';
      ['ctl-c', 'ctl-a', 'ctl-date', 'ctl-eff'].forEach((k) => { r(k).style.display = isA ? '' : 'none'; });
      const pts = isA ? aiderPts(DATES[+c('date').value]) : eciPts(), front = garisDepan(pts);
      const cc = CS[+c('c').value], aa = +c('a').value;
      st = { mode: mode(), pts, front, c: cc, a: aa, eff: c('eff').checked, Ac: isA ? A_c(pts, cc) : null, Ca: isA ? C_a(pts, aa) : null };
      r('cap').innerHTML = isA ? '<b>Titik merah muda:</b> garis depan efisiensi. <b>Abu-abu:</b> didominasi (ada run lain yang lebih murah dan lulus lebih banyak). Garis putus abu-abu menghubungkan varian effort satu model. Arahkan kursor ke titik untuk rinciannya.' : '<b>Mode pembanding:</b> 13 model Desember 2026 yang punya harga daftar resmi; sumbu x adalah harga campuran per token, bukan biaya per tugas. ECI: Epoch AI (CC BY 4.0) lewat aset leaderboard-snapshot M40.';
      const src = r('src');
      if (isA) { src.dataset.sumber = 'Aider LLM Leaderboards, polyglot_leaderboard.yml (Apache-2.0)'; src.dataset.tanggal = 'run 21 Des 2024 – 3 Okt 2025, diunduh 24 Des 2026'; } else { src.dataset.sumber = 'Epoch Capabilities Index (CC BY 4.0) × harga daftar resmi, aset leaderboard-snapshot (M40)'; src.dataset.tanggal = '24 Des 2026'; }
      src.innerHTML = `<span class="sd-k">Sumber</span> ${esc(src.dataset.sumber)} <span class="sd-k">Tanggal</span> ${esc(src.dataset.tanggal)}`;
      const out = [stat(`${front.length} dari ${pts.length}`, `di garis depan (${pct(front.length / pts.length, 1)})`, 'acc')];
      if (isA) {
        out.push(stat(st.Ac ? idn(st.Ac.y, 1, 1) + '%' : '–', `skor terbaik dengan ≤ $${idn(cc, 4, 2)}`, 'cyan'));
        out.push(stat(st.Ca ? usd(st.Ca.x) : 'tidak ada', `termurah untuk ≥ ${aa}%`, 'good'));
        out.push(stat(String(pts.length - front.length), 'run didominasi'));
        const nol = H().aider.baris.filter((b) => !(b.usd > 0) && b.tanggal <= DATES[+c('date').value]).length;
        out.push(stat(String(nol), 'run tanpa biaya tercatat (tidak ikut)'));
      } else out.push(stat(String(pts.length - front.length), 'model didominasi'));
      r('out').innerHTML = out.join('');
      r('info').innerHTML = `<h4>Garis depan (${isA ? 'urut biaya per latihan' : 'urut harga campuran per 1 juta token'})</h4><div class="m45-front">${front.map((p) => `<div><span>${esc(p.label)}</span> <code>${isA ? idn(p.y, 1, 1) + '%' : 'ECI ' + idn(p.y, 2)}</code> <code>${usd(p.x)}</code></div>`).join('')}</div>`;
      plot.redraw();
    };
    el._st = () => st; // kait QA
    r('plot').addEventListener('mousemove', (e) => {
      const p = plot.pos(e); let best = null, bd = 14;
      hits.forEach((hh) => { const d = Math.hypot(hh.x - p.x, hh.y - p.y); if (d < bd) { bd = d; best = hh; } });
      if (!best) { tipEl.style.display = 'none'; return; }
      const q = best.p, isA = st.mode === 'aider';
      tipEl.innerHTML = isA ? `<b>${esc(q.label)}</b><br>lulus ${idn(q.y, 1, 1)}% · ${usd(q.x)} per latihan<br>run ${q.d.tanggal} · format ${esc(q.d.format)} · ${q.d.n} latihan` : `<b>${esc(q.label)}</b> (${esc(q.d.org)})<br>ECI ${idn(q.y, 2)} · campuran $${idn(q.x, 4)}/1M<br>$${idn(q.d.harga.in, 3)} / $${idn(q.d.harga.out, 3)}${q.d.harga.catatan ? '<br><i>' + esc(q.d.harga.catatan) + '</i>' : ''}`;
      tipEl.style.display = 'block'; placeTip(tipEl, stage, r('plot'), p.x, p.y);
    });
    r('plot').addEventListener('mouseleave', () => { tipEl.style.display = 'none'; });
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 4 — Harga dari Waktu ke Waktu
     ===================================================================== */
  const BULAN_LAB4 = Array.from({ length: 31 }, (_, i) => { const y = 2024 + Math.floor((6 + i) / 12), mo = ((6 + i) % 12) + 1; const d = y === 2026 && mo === 12 ? 24 : 15; return `${y}-${String(mo).padStart(2, '0')}-${String(d).padStart(2, '0')}`; });
  const TOK_SEJAK = '2026-04-16';
  const seriLab4 = () => {
    const S = H().deret.seri, row = (p) => ({ id: p[0], d: p[1], pin: p[2], pout: p[3], cat: p[4] || '' });
    const SH = S['Anthropic Sonnet/Haiku'].map(row);
    const G = S['Google'].map(row), gp = (id) => G.find((x) => x.id === id);
    return [
      { k: 'OpenAI flagship', v: 'OpenAI', col: 'accent', on: true, pts: S['OpenAI flagship'].map(row) },
      { k: 'OpenAI hemat', v: 'OpenAI', col: 'cyan', on: true, pts: S['OpenAI hemat'].map(row) },
      { k: 'Anthropic teratas', v: 'Anthropic', col: 'violet', on: true, pts: S['Anthropic teratas'].map(row) },
      { k: 'Anthropic Opus 5.x', v: 'Anthropic', col: 'violet', dash: [5, 4], on: false, pts: S['Anthropic Opus'].map(row) },
      { k: 'Anthropic Sonnet', v: 'Anthropic', col: 'orange', on: false, pts: SH.filter((p) => p.id.includes('sonnet')) },
      { k: 'Anthropic Haiku', v: 'Anthropic', col: 'green', on: true, pts: SH.filter((p) => p.id.includes('haiku')) },
      { k: 'Google Flash', v: 'Google', col: 'yellow', on: true, pts: [gp('gemini-3-flash-preview'), gp('gemini-3.6-flash'), gp('gemini-3.8-flash')], sched: { id: 'gemini-3.8-flash (terjadwal)', d: '2027-01-01', pin: 1.5, pout: 7.5, cat: 'Gemini 3.6/3.8 Flash naik ke $1,50/$7,50 mulai 1 Jan 2027' } },
      { k: 'Google teratas', v: 'Google', col: 'yellow', dash: [5, 4], on: false, pts: [gp('gemini-3.1-pro-preview'), { id: 'gemini-4-carbon (intro)', d: '2026-11-10', pin: 2, pout: 10, cat: 'harga intro $2/$10 s.d. 30 Nov 2026' }, { id: 'gemini-4-carbon', d: '2026-12-01', pin: 4, pout: 20, cat: 'harga standar sejak 1 Des 2026' }] },
      { k: 'xAI', v: 'xAI', col: 'red', on: false, pts: S['xAI'].map(row) },
    ];
  };
  const hargaSeri = (p, unit, adjTok, vendor) => { const f = adjTok && vendor === 'Anthropic' && p.d >= TOK_SEJAK ? 1.3 : 1; const base = unit === 'in' ? p.pin : unit === 'out' ? p.pout : h31(p.pin, p.pout); return base * f; };
  const nilaiPada = (s, t, unit, adjTok) => { let v = null, nm = null; s.pts.forEach((p) => { if (p.d <= t) { v = hargaSeri(p, unit, adjTok, s.v); nm = p.id; } }); if (s.sched && s.sched.d <= t) { v = hargaSeri(s.sched, unit, adjTok, s.v); nm = s.sched.id; } return v == null ? null : { v, nm }; };
  VAI.lab('lab-tren-harga', (el) => {
    const { c, r } = kit(el), stage = el.querySelector('.lab-stage'), tipEl = r('tip'), SER = seriLab4();
    r('series').innerHTML = SER.map((s, i) => `<label class="m45-chip"><input type="checkbox" value="${i}" ${s.on ? 'checked' : ''}><span style="display:inline-block;width:14px;height:4px;border-radius:2px;background:var(--${s.col});${s.dash ? 'opacity:.7' : ''}"></span>${esc(s.k)}</label>`).join('');
    let plot = null, st = null, hits = [];
    const tms = (d) => new Date(d + 'T00:00:00Z').getTime();
    const syncOut = () => { r('o-t').textContent = blnTh(BULAN_LAB4[+c('t').value]); };
    plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const narrow = w < 560, a = Plot.area(w, h, { l: 56, r: narrow ? 12 : 128, t: 16, b: 36 });
      const x0 = tms(st.setara ? '2023-03-01' : '2024-07-01'), x1 = tms('2027-02-01');
      const vals = []; st.vis.forEach((s) => { s.pts.forEach((p) => vals.push(hargaSeri(p, st.unit, st.tok, s.v))); if (s.sched) vals.push(hargaSeri(s.sched, st.unit, st.tok, s.v)); });
      if (st.setara) H().setara.gpqa.forEach((p) => vals.push(p[2]));
      const ymin = st.log ? Math.max(0.05, Math.min(...vals) * 0.7) : 0, ymax = Math.max(...vals) * (st.log ? 1.5 : 1.1);
      const years = []; for (let y = 2023; y <= 2027; y++) { const t = tms(`${y}-01-01`); if (t >= x0 && t <= x1) years.push(t); }
      const yt = st.log ? [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].filter((v) => v >= ymin && v <= ymax) : undefined;
      const { sx, sy } = Plot.axes(ctx, a, { x: [x0, x1], y: [ymin, ymax], ylog: st.log, theme, xticks: years, yticks: yt, xfmt: (t) => String(new Date(t).getUTCFullYear()), yfmt: (v) => '$' + idn(v, v < 1 ? 2 : 1), ylabel: st.unit === 'h31' ? 'USD per 1M (campuran 3:1)' : st.unit === 'in' ? 'USD per 1M input' : 'USD per 1M output' });
      const snap = sx(tms('2026-12-24')); ctx.save(); ctx.setLineDash([2, 3]); ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(snap, a.y0); ctx.lineTo(snap, a.y1); ctx.stroke(); ctx.restore();
      hits = [];
      const step = (pts, col, dash, wdt, endT) => { ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip(); ctx.strokeStyle = col; ctx.lineWidth = wdt; if (dash) ctx.setLineDash(dash); ctx.beginPath(); pts.forEach((p, i) => { const x = sx(Math.max(x0, tms(p.d))), y = sy(p.v); if (!i) ctx.moveTo(x, y); else { ctx.lineTo(x, sy(pts[i - 1].v)); ctx.lineTo(x, y); } }); ctx.lineTo(sx(endT), sy(pts[pts.length - 1].v)); ctx.stroke(); ctx.restore(); };
      const labels = [];
      st.vis.forEach((s) => {
        const col = theme[s.col], pts = s.pts.map((p) => ({ d: p.d, v: hargaSeri(p, st.unit, st.tok, s.v), p }));
        step(pts, col, s.dash, 2.2, s.sched ? tms(s.sched.d) : tms('2027-01-20'));
        if (s.sched) { const lv = pts[pts.length - 1].v, sv = hargaSeri(s.sched, st.unit, st.tok, s.v), xs = sx(tms(s.sched.d)); ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(xs, sy(lv)); ctx.lineTo(xs, sy(sv)); ctx.lineTo(sx(tms('2027-01-20')), sy(sv)); ctx.stroke(); ctx.restore(); Plot.dot(ctx, xs, sy(sv), 4, theme.panel, col); hits.push({ x: xs, y: sy(sv), s, p: s.sched, v: sv }); }
        pts.forEach((q) => { if (tms(q.d) < x0) return; const x = sx(tms(q.d)), y = sy(q.v); Plot.dot(ctx, x, y, 3.4, col, theme.panel); hits.push({ x, y, s, p: q.p, v: q.v }); });
        const last = s.sched ? hargaSeri(s.sched, st.unit, st.tok, s.v) : pts[pts.length - 1].v; labels.push({ y: sy(last), s, col, v: last });
      });
      if (st.setara) { const E = H().setara.gpqa.map((p) => ({ d: p[1], v: p[2], p: { id: p[0], d: p[1], cat: 'Epoch AI: termurah dengan GPQA ≥ setara GPT-4-0314' } })); step(E, theme.muted, [3, 3], 2, tms('2025-03-12')); E.forEach((q) => { const x = sx(tms(q.d)), y = sy(q.v); Plot.dot(ctx, x, y, 3.4, theme.muted, theme.panel); hits.push({ x, y, s: { k: 'Setara GPT-4 (GPQA, Epoch)' }, p: q.p, v: q.v }); }); labels.push({ y: sy(E[E.length - 1].v), s: { k: 'setara GPT-4' }, col: theme.muted, v: E[E.length - 1].v, x: sx(tms('2025-03-12')) }); }
      // kursor tanggal
      const tc = tms(st.t), xc = sx(tc); ctx.save(); ctx.strokeStyle = theme.ink2; ctx.globalAlpha = 0.5; ctx.beginPath(); ctx.moveTo(xc, a.y0); ctx.lineTo(xc, a.y1); ctx.stroke(); ctx.restore();
      st.vis.forEach((s) => { const q = nilaiPada(s, st.t, st.unit, st.tok); if (q) Plot.dot(ctx, xc, sy(q.v), 4.5, theme[s.col], theme.ink); });
      if (!narrow) { labels.filter((l) => l.x == null).sort((p, q) => p.y - q.y).forEach((l, i, arr) => { if (i && l.y - arr[i - 1].y < 15) l.y = arr[i - 1].y + 15; Plot.text(ctx, l.s.k.replace('Anthropic', 'Anthr.'), a.x1 + 8, l.y + 4, { theme, size: 11, color: l.col }); }); }
    }, { height: 360 });
    const compute = () => {
      syncOut();
      const on = new Set(Array.from(r('series').querySelectorAll('input:checked')).map((x) => +x.value));
      st = { vis: SER.filter((_, i) => on.has(i)), unit: c('unit').value, log: c('scale').value === 'log', tok: c('tok').checked, setara: c('setara').checked, t: BULAN_LAB4[+c('t').value] };
      const fl = SER[0], hm = SER[1], hk = SER[5];
      const v = (s, id) => hargaSeri(s.pts.find((p) => p.id === id), st.unit, st.tok, s.v);
      const out = [
        stat('×' + idn(v(fl, 'gpt-6.3-astra') / v(fl, 'gpt-5.1'), 2), 'OpenAI flagship: gpt-5.1 → gpt-6.3-astra', 'bad'),
        stat('×' + idn(v(hm, 'gpt-6-luna') / v(hm, 'gpt-4o-mini'), 2), 'OpenAI hemat: gpt-4o-mini → gpt-6-luna', 'good'),
        stat('÷' + idn(v(hk, 'claude-haiku-4-5') / v(hk, 'claude-haiku-5-5'), 1), 'Anthropic Haiku 4.5 → 5.5', 'good'),
      ];
      const E = H().setara.gpqa; out.push(stat('÷' + idn(E[0][2] / E[E.length - 1][2], 1), 'setara GPT-4 di GPQA (Epoch, 2023–2024)', 'cyan'));
      r('out').innerHTML = out.join('');
      r('cap').innerHTML = `<b>Kursor ${blnTh(st.t)}:</b> ` + (st.vis.map((s) => { const q = nilaiPada(s, st.t, st.unit, st.tok); return q ? `${esc(s.k)} ${'$' + idn(q.v, 4, 2)} <span class="muted">(${esc(q.nm)})</span>` : `${esc(s.k)} –`; }).join(' · ') || 'pilih minimal satu seri') + (st.tok ? ' · <i>harga Anthropic sejak Opus 4.7 dikali 1,3 (rata-rata resmi, bervariasi)</i>' : '');
      plot.redraw();
    };
    el._st = () => st; // kait QA
    r('plot').addEventListener('mousemove', (e) => {
      const p = plot.pos(e); let best = null, bd = 12; hits.forEach((hh) => { const d = Math.hypot(hh.x - p.x, hh.y - p.y); if (d < bd) { bd = d; best = hh; } });
      if (!best) { tipEl.style.display = 'none'; return; }
      const q = best.p; tipEl.innerHTML = `<b>${esc(best.s.k)}</b><br>${esc(q.id)} · ${esc(q.d)}<br>${'$' + idn(best.v, 4)} per 1 juta token${q.pin != null ? ` ($${idn(q.pin, 3)} / $${idn(q.pout, 3)})` : ''}${q.cat ? '<br><i>' + esc(q.cat) + '</i>' : ''}`;
      tipEl.style.display = 'block'; placeTip(tipEl, stage, r('plot'), p.x, p.y);
    });
    r('plot').addEventListener('mouseleave', () => { tipEl.style.display = 'none'; });
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 5 — Pemilih Model (aturan terbuka R1–R11 + R0)
     ===================================================================== */
  const FORM = [
    ['mutu', 'Mutu yang dibutuhkan', ['rendah', 'sedang', 'tinggi', 'terdepan']],
    ['tugas', 'Jenis tugas', ['klasifikasi', 'ekstraksi', 'chat', 'coding-agen', 'campuran', 'riset']],
    ['latensi', 'Latensi', ['real-time', 'interaktif', 'bebas']],
    ['volume', 'Volume', ['rendah', 'sedang', 'tinggi']],
    ['privasi', 'Privasi data', ['boleh', 'residensi', 'tidak boleh keluar']],
    ['konteks', 'Konteks per permintaan', ['<100K', '100K-272K', '>272K']],
    ['modalitas', 'Modalitas', ['teks', 'gambar', 'audio', 'video']],
    ['bobot_terbuka', 'Perlu bobot terbuka', ['tidak', 'ya']],
  ];
  const LABEL_OPSI = { 'tidak boleh keluar': 'tidak boleh keluar', bebas: 'boleh menunggu', '<100K': '< 100K', '100K-272K': '100K–272K', '>272K': '> 272K' };
  /** aturan aktif untuk satu masukan (AND antar-kunci, OR dalam daftar) */
  const aturanAktif = (inp) => H().pemilih.aturan.filter((a) => Object.entries(a.syarat).every(([k, vals]) => vals.includes(inp[k]))).map((a) => a.id);
  const kategori = (ids, inp) => {
    const has = (x) => ids.includes(x), out = {};
    out.tier = has('R5') ? 'flagship / atas' : has('R6') ? 'hemat' : has('R4') ? 'hemat / menengah, effort rendah' : 'menengah (titik awal)';
    out.akses = has('R1') ? 'host sendiri, bobot terbuka' : has('R10') ? 'bobot terbuka (API pihak ketiga atau host sendiri)' : has('R2') ? 'API + residensi atau host di region' : 'API';
    out.mode = has('R3') ? 'batch / jendela latar' : has('R4') ? 'standar (cepat hanya bila mutu tinggi wajib)' : 'standar';
    out.pola = has('R7') ? 'routing / kaskade' : 'satu model';
    const warn = [];
    if (has('R1') && has('R11')) warn.push('R1 dan R11 bertentangan: privasi menang (host sendiri), tetapi volume rendah membuat GPU menganggur dan biaya per token melonjak. Pertimbangkan model kecil di perangkat sendiri atau host bersama di jaringan privat.');
    if (has('R10') && has('R11') && !has('R1')) warn.push('Perlu bobot terbuka di volume rendah: pakai API pihak ketiga yang melayani model terbuka itu, bukan menyewa GPU sendiri.');
    if (has('R4') && inp.mutu === 'terdepan') warn.push('Real-time + mutu terdepan: thinking panjang bertentangan dengan latensi; ukur apakah mode cepat (premi ±2×) sepadan.');
    return { out, warn };
  };
  const PRESET_NAMA = ['Bot FAQ bank', 'Klasifikasi tiket', 'Agen coding repo besar', 'Asisten internal campuran', 'Prototipe kecil', 'Ringkas video rapat'];
  VAI.lab('lab-pemilih-model', (el) => {
    const { r } = kit(el), A = H().pemilih;
    r('form').innerHTML = FORM.map(([k, lab, ops]) => `<label class="ctrl"${k === 'privasi' ? ' style="grid-column:1/-1"' : ''}><span>${lab}</span><select data-k="${k}">${ops.map((o) => `<option value="${o}">${LABEL_OPSI[o] || o}</option>`).join('')}</select></label>`).join('');
    r('presets').innerHTML = A.vektor.map((v, i) => `<button class="btn sm" type="button" data-p="${i}">${PRESET_NAMA[i]}</button>`).join('');
    const sel = (k) => r('form').querySelector(`[data-k=${k}]`);
    const baca = () => Object.fromEntries(FORM.map(([k]) => [k, k === 'bobot_terbuka' ? sel(k).value === 'ya' : sel(k).value]));
    const isi = (inp) => FORM.forEach(([k]) => { sel(k).value = k === 'bobot_terbuka' ? (inp[k] ? 'ya' : 'tidak') : inp[k]; });
    const compute = () => {
      const inp = baca(), ids = aturanAktif(inp), { out, warn } = kategori(ids, inp);
      r('hasil').innerHTML = [['Tier', out.tier], ['Jenis akses', out.akses], ['Mode tagihan', out.mode], ['Pola', out.pola]].map(([k, v]) => `<div><span>${k}</span><b>${esc(v)}</b></div>`).join('') + (warn.length ? `<div style="grid-column:1/-1;border-color:var(--orange)"><span>Peringatan</span>${warn.map((x) => `<p class="m45-warn" style="margin:2px 0">${esc(x)}</p>`).join('')}</div>` : '');
      const aktif = A.aturan.filter((a) => ids.includes(a.id)), mati = A.aturan.filter((a) => !ids.includes(a.id));
      const r0 = { id: 'R0', syarat_teks: 'tidak ada aturan lain yang aktif', saran: 'tier menengah sebagai titik awal + evaluasi', alasan: 'mulai dari tengah, turun atau naik berdasarkan hasil.', tanya: 'Apa definisi berhasil yang akan dipakai untuk evaluasi?' };
      const penuh = (a) => `<div class="m45-rule on"><b class="id">${a.id}</b><b>aktif</b> · <i>syarat:</i> ${esc(a.syarat_teks)}<br><b>${esc(a.saran)}</b> — ${esc(a.alasan)}<span class="q">Pertanyaan lanjutan: ${esc(a.tanya)}</span></div>`;
      const ringkas = (a) => `<div class="m45-rule off"><b class="id">${a.id}</b>${esc(a.syarat_teks)} → ${esc(a.saran)}</div>`;
      r('rules').innerHTML = (aktif.length ? aktif.map(penuh).join('') : penuh(r0)) + `<p class="m45-note" style="margin-top:4px">Aturan yang tidak aktif (syarat → saran):</p><div class="m45-rules-off">${mati.map(ringkas).join('')}${aktif.length ? ringkas(r0) : ''}</div>`;
      r('out').innerHTML = stat(ids.length ? ids.join(', ') : 'R0', 'aturan aktif', 'acc') + stat(String(ids.length || 1), 'jumlah aturan aktif') + stat(warn.length ? String(warn.length) : '0', 'peringatan', warn.length ? 'bad' : 'good');
    };
    r('presets').addEventListener('click', (e) => { const b = e.target.closest('[data-p]'); if (!b) return; isi(A.vektor[+b.dataset.p].masukan); compute(); });
    el.addEventListener('change', compute);
    isi(A.vektor[0].masukan); compute();
  });

  /* =====================================================================
     LAB 6 — Hemat Routing dan Kaskade
     ===================================================================== */
  VAI.lab('lab-routing', (el) => {
    const { c, r } = kit(el); let st = null, plot = null;
    const pola = () => c('pola').dataset.value || 'routing';
    plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      if (st.pola === 'kaskade') {
        const a = Plot.area(w, h, { l: 16, r: 16, t: 40, b: 46 }), bw = a.w, rowH = 40, y1 = a.y0 + 10, y2 = y1 + rowH + 34, s = bw / Math.max(1.05, st.rel + 0.05);
        Plot.text(ctx, 'biaya relatif terhadap "selalu tier atas" (= 1)', a.x0, 24, { theme, size: 12.5, weight: 650, color: theme.ink2 });
        ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.85; ctx.fillRect(a.x0, y1, s * 1, rowH); ctx.globalAlpha = 1;
        Plot.text(ctx, 'selalu tier atas: 1,000', a.x0 + 8, y1 + rowH / 2 + 5, { theme, size: 12.5, weight: 650, color: theme.bg });
        const parts = [[1 / st.r, theme.cyan, 'semua dicoba di tier hemat 1/r'], [st.v, theme.orange, 'verifikasi'], [st.q, theme.violet, 'eskalasi q']]; let x = a.x0;
        parts.forEach(([v, col]) => { ctx.fillStyle = col; ctx.fillRect(x, y2, s * v, rowH); x += s * v; });
        Plot.text(ctx, `kaskade: ${idn(1 / st.r, 3)} + ${idn(st.v, 3)} + ${idn(st.q, 3)} = ${idn(st.rel, 3)}`, a.x0, y2 + rowH + 20, { theme, size: 12.5, mono: true, color: theme.ink });
        let lx = a.x0; parts.forEach(([, col, lab]) => { ctx.fillStyle = col; ctx.fillRect(lx, y2 - 20, 11, 11); Plot.text(ctx, lab, lx + 15, y2 - 10, { theme, size: 11.5, color: theme.ink2 }); ctx.font = `500 11.5px ${theme.font}`; lx += 15 + ctx.measureText(lab).width + 14; });
        return;
      }
      const a = Plot.area(w, h, { l: 52, r: 18, t: 16, b: 40 });
      const lo = Math.min(st.hemat0.mutu, st.curve[0].mutu, st.atas.mutu) - 0.03, hi = Math.max(st.atas.mutu, st.sempurna.mutu) + 0.02;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1.05], y: [lo, hi], theme, xlabel: 'biaya relatif terhadap selalu tier atas', ylabel: 'mutu (proporsi benar)', xfmt: (x) => idn(100 * x, 0) + '%', yfmt: (y) => idn(y, 2) });
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = theme.green; ctx.beginPath(); ctx.moveTo(a.x0, sy(st.atas.mutu - 0.01)); ctx.lineTo(a.x1, sy(st.atas.mutu - 0.01)); ctx.stroke(); ctx.restore();
      Plot.text(ctx, Plot.fitText(ctx, ['margin −1 poin dari selalu-atas', 'margin −1 poin'], a.x1 - sx(0.45), { size: 11, theme }), a.x1 - 4, sy(st.atas.mutu - 0.01) + 13, { theme, size: 11, color: theme.green, align: 'right' });
      Plot.line(ctx, st.curve.map((q) => q.rel), st.curve.map((q) => q.mutu), sx, sy, { color: theme.violet, width: 2, dash: [5, 3] });
      Plot.text(ctx, 'α = 0,5', sx(st.curve[0].rel) + 6, sy(st.curve[0].mutu) + 4, { theme, size: 10.5, color: theme.violet });
      const pt = (q, col, lab, right, dy = -8) => { Plot.dot(ctx, sx(q.rel), sy(q.mutu), 5.5, col, theme.panel); Plot.text(ctx, lab, sx(q.rel) + (right ? -8 : 8), sy(q.mutu) + dy, { theme, size: 11.5, color: theme.ink, align: right ? 'right' : 'left' }); };
      pt(st.atas, theme.accent, 'selalu atas', true); pt(st.hemat0, theme.cyan, 'selalu hemat', false); pt(st.sempurna, theme.green, 'router sempurna', true, -9); pt(st.cur, theme.yellow, `router α = ${idn(st.a, 2)}`, false, 16);
    }, { height: 320 });
    const compute = () => {
      const isR = pola() === 'routing';
      r('ctl-acc').style.display = isR ? '' : 'none'; r('ctl-q').style.display = isR ? 'none' : '';
      r('lbl-biaya').textContent = isR ? 'Biaya router (% tier atas)' : 'Biaya verifikasi (% tier atas)';
      const p = +c('p').value, rr = +c('r').value, a = +c('acc').value, q = +c('q').value, cr = +c('cr').value / 100;
      const acc = { hm: +c('hm').value, hs: +c('hs').value, am: +c('am').value, as: +c('as').value };
      const atas = { rel: 1, mutu: p * acc.am + (1 - p) * acc.as }, hemat0 = { rel: 1 / rr, mutu: p * acc.hm + (1 - p) * acc.hs };
      const cur = routing(p, rr, a, acc, cr), sempurna = routing(p, rr, 1, acc, cr);
      const curve = []; for (let x = 0.5; x <= 1.0001; x += 0.025) curve.push(routing(p, rr, x, acc, cr));
      const ks = kaskade(q, rr, cr);
      st = { pola: pola(), p, r: rr, a, q, v: cr, rel: ks.rel, atas, hemat0, cur, sempurna, curve };
      if (isR) {
        r('out').innerHTML = stat(pct(cur.rel), 'biaya relatif (router α)', 'acc') + stat(pct(cur.hemat), 'hemat', cur.hemat < 0 ? 'bad' : 'good') + stat(idn(cur.mutu, 3, 3) + ' vs ' + idn(atas.mutu, 3, 3), 'mutu routing vs selalu-atas', 'cyan') + stat(idn(100 * (cur.mutu - atas.mutu), 1, 1).replace('-', '−') + ' poin', 'selisih mutu', cur.mutu - atas.mutu < -0.01 ? 'bad' : '') + stat(pct(sempurna.hemat), `hemat router sempurna (batas p = ${pct(p, 0)})`);
        r('cap').innerHTML = `<b>Titik kuning:</b> router dengan akurasi α. <b>Garis ungu putus:</b> jalur router dari α = 0,5 (menebak acak) ke α = 1. Mutu dihitung dari akurasi tiap tier (pengaturan lanjut); garis hijau putus = margin non-inferioritas 1 poin.`;
      } else {
        r('out').innerHTML = stat(pct(ks.rel), 'biaya relatif kaskade', 'acc') + stat(pct(ks.hemat), 'hemat', ks.hemat < 0 ? 'bad' : 'good') + stat(idn(1 / rr, 3), 'semua dicoba di tier hemat (1/r)') + stat(pct(q, 0), 'dieskalasi (bayar dua kali)');
        r('cap').innerHTML = '<b>Batang atas:</b> selalu tier atas. <b>Batang bawah:</b> kaskade = 1/r + verifikasi + q. Mutu kaskade bergantung pada verifier dan diukur di set evaluasimu sendiri.';
      }
      plot.redraw();
    };
    el._st = () => st; // kait QA
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari vektor uji riset R45 (aset, salinan sidecar) dan hitungan Python, bukan dari kode lab
     ===================================================================== */
  VAI.m45.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    const out = [], T = tabel(), V = H().vektor_uji;
    // hero
    const hb = heroBiaya('claude-opus-5-6', 8000);
    out.push(row('hero-m45', 'Opus 5.6 contoh B total (R45: 0,209)', hb.total, 0.209, 1e-9), row('hero-m45', 'Opus 5.6 porsi keluaran (0,180/0,209)', hb.porsiKeluaran, 0.18 / 0.209, 1e-9), row('hero-m45', 'Astra contoh B (R45: 0,418)', heroBiaya('gpt-6.3-astra', 8000).total, 0.418, 1e-9));
    // lab 1: semua vektor biaya_permintaan sidecar + vektor lab R45 §7.1
    V.biaya_permintaan.forEach((v) => { const id = v.model.split(' ')[0], kw = Object.assign({}, v.masukan), mode = kw.mode || 'standard', lat = kw.latar; delete kw.mode; delete kw.latar; out.push(row('lab-penjelajah-harga', `${v.kasus} · ${id}`, hitungBiaya(T[id], kw, { mode: lat ? 'latar' + lat : mode }).total, v.usd, 1e-6)); });
    const B = { n_baru: 5000, n_cache: 45000, n_think: 8000, n_jawab: 1000 };
    out.push(row('lab-penjelajah-harga', 'Sonnet 5.6 contoh A batch (0,006)', hitungBiaya(T['claude-sonnet-5-6'], { n_baru: 2000, n_think: 300, n_jawab: 500 }, { mode: 'batch' }).total, 0.006, 1e-9));
    out.push(row('lab-penjelajah-harga', 'Opus 5.6 contoh B + residensi (0,2299)', hitungBiaya(T['claude-opus-5-6'], B, { geo: true }).total, 0.2299, 1e-9));
    out.push(row('lab-penjelajah-harga', 'Astra contoh B latar 2h (0,2926)', hitungBiaya(T['gpt-6.3-astra'], B, { mode: 'latar2h' }).total, 0.2926, 1e-9));
    out.push(row('lab-penjelajah-harga', 'Opus 5.6 tulis cache 50.000 + 1.000 jawaban (0,27)', hitungBiaya(T['claude-opus-5-6'], { n_tulis: 50000, n_jawab: 1000 }).total, 0.27, 1e-9));
    out.push(row('lab-penjelajah-harga', 'Fable 5.2 contoh B mode cepat (0,818)', hitungBiaya(T['claude-fable-5-2'], B, { mode: 'fast' }).total, 0.818, 1e-9));
    out.push(row('lab-penjelajah-harga', 'deepseek-flash contoh A off-peak (0,00078)', hitungBiaya(T['deepseek-flash'], { n_baru: 2000, n_think: 300, n_jawab: 500 }, { mode: 'offpeak' }).total, 0.00078, 1e-9));
    out.push(row('lab-penjelajah-harga', 'DeepSeek mode batch tidak tersedia', hitungBiaya(T['deepseek-flash'], B, { mode: 'batch' }).ok ? 1 : 0, 0, 0));
    out.push(row('lab-penjelajah-harga', 'tulis cache Grok tanpa tarif terpisah = input biasa', hitungBiaya(T['grok-4.7'], { n_tulis: 10000 }).total, hitungBiaya(T['grok-4.7'], { n_baru: 10000 }).total, 1e-12));
    // lab 2: grid permukaan sidecar (5 model × 6 effort × 12 konteks) + pangkas
    const P = H().permukaan; let nOk = 0, nTot = 0;
    Object.entries(P.usd).forEach(([id, per]) => Object.entries(per).forEach(([e, arr]) => P.konteks.forEach((L, i) => { nTot++; if (Math.abs(hitungBiaya(T[id], { n_baru: L, n_think: P.effort[e], n_jawab: P.jawaban }).total - arr[i]) < 1e-6) nOk++; })));
    out.push(row('lab-permukaan-biaya-3d', `grid sidecar cocok (${nOk}/${nTot})`, nOk, nTot, 0));
    const ast = (L, e) => hitungBiaya(T['gpt-6.3-astra'], { n_baru: L, n_think: P.effort[e], n_jawab: 1000 }).total;
    out.push(row('lab-permukaan-biaya-3d', 'Astra medium 280.000 → (4,78)', ast(280000, 'medium'), 4.78, 1e-9), row('lab-permukaan-biaya-3d', 'pangkas ke 270.000 → (2,36)', ast(targetPangkas(T['gpt-6.3-astra']), 'medium'), V.pangkas_konteks.usd[1], 1e-9), row('lab-permukaan-biaya-3d', 'hemat pangkas (0,5063)', 1 - ast(270000, 'medium') / ast(280000, 'medium'), V.pangkas_konteks.hemat, 1e-4), row('lab-permukaan-biaya-3d', 'Astra max 1.000 token (1,968)', ast(1000, 'max'), 1.968, 1e-9));
    const pz = permukaanZ(T['grok-4.7'], 1000, P.effort);
    out.push(row('lab-permukaan-biaya-3d', 'Grok: grid berhenti di jendela konteks 500.000', pz.lmax, 500000, 0), row('lab-permukaan-biaya-3d', 'Grok: tebing inklusif 199.999 → 200.000', pz.cliff ? pz.cliff[1] : -1, 200000, 0), row('lab-permukaan-biaya-3d', 'Opus 5.6: tanpa tebing', permukaanZ(T['claude-opus-5-6'], 1000, P.effort).cliff === null ? 1 : 0, 1, 0));
    // lab 3: Aider garis depan, A(c), C(a); ECI pembanding
    const ap = aiderPts(null), fr = garisDepan(ap);
    out.push(row('lab-kapabilitas-vs-biaya', 'run berbiaya (51)', ap.length, 51, 0), row('lab-kapabilitas-vs-biaya', 'jumlah garis depan (8)', fr.length, 8, 0));
    out.push(row('lab-kapabilitas-vs-biaya', 'urutan garis depan (R45 §7.3)', fr.map((p) => p.label).join(' → '), 'gpt-4o-mini-2024-07-18 → DeepSeek Chat V3 (prev) → Grok 3 Mini Beta (high) → DeepSeek-V3.2-Exp (Chat) → DeepSeek-V3.2-Exp (Reasoner) → gpt-5 (low) → gpt-5 (medium) → gpt-5 (high)', 0));
    [[0.002, 48.4], [0.005, 70.2], [0.01, 74.2], [0.05, 81.3], [0.1, 86.7], [0.2, 88.0]].forEach(([cc, ex]) => out.push(row('lab-kapabilitas-vs-biaya', `A(c = ${cc})`, A_c(ap, cc).y, ex, 1e-9)));
    out.push(row('lab-kapabilitas-vs-biaya', 'C(a = 80) gpt-5 (low) $0,04609', C_a(ap, 80).x, 0.04609, 1e-9), row('lab-kapabilitas-vs-biaya', 'C(a = 85) gpt-5 (medium) $0,07864', C_a(ap, 85).x, 0.07864, 1e-9));
    const top = ap.reduce((x, y) => (y.x > x.x ? y : x));
    out.push(row('lab-kapabilitas-vs-biaya', 'run termahal o1 (high) $0,83257', top.x, 0.83257, 1e-9));
    const ef = garisDepan(eciPts());
    out.push(row('lab-kapabilitas-vs-biaya', 'ECI × harga campuran: 13 model berharga', eciPts().length, 13, 0), row('lab-kapabilitas-vs-biaya', 'garis depan pembanding (R40/R45)', ef.map((p) => p.label).join(' → '), 'Claude Haiku 5.5 → GPT-6.1 Terra → GPT-6.2 Sol → Gemini 4 Neon → Claude Opus 5.6', 0));
    // lab 4: deret harga dan laju
    const S = H().deret.seri, fl = S['OpenAI flagship'].map((p) => h31(p[2], p[3]));
    [4.375, 3.5, 3.4375, 4.8125, 5.625, 11.25, 11.25, 20, 16, 16].forEach((ex, i) => out.push(row('lab-tren-harga', `h31 ${S['OpenAI flagship'][i][0]}`, fl[i], ex, 1e-9)));
    out.push(row('lab-tren-harga', 'gpt-6.3-astra / gpt-5.1 (4,655)', fl[9] / fl[2], 4.655, 1e-3), row('lab-tren-harga', 'gpt-6-luna / gpt-4o-mini (0,762)', h31(0.1, 0.5) / h31(0.15, 0.6), 0.762, 1e-3));
    out.push(row('lab-tren-harga', 'Fable 5.2 dengan tokenizer ×1,3 (20,8)', hargaSeri({ d: '2026-11-09', pin: 8, pout: 40 }, 'h31', true, 'Anthropic'), 20.8, 1e-9), row('lab-tren-harga', 'Opus 4.6 tidak dikali (sebelum Opus 4.7)', hargaSeri({ d: '2026-02-05', pin: 5, pout: 25 }, 'h31', true, 'Anthropic'), 10, 1e-9));
    const yr = (new Date('2024-12-13') - new Date('2023-03-14')) / (365.25 * 864e5), E = H().setara.gpqa;
    out.push(row('lab-tren-harga', 'Epoch GPQA titik ujung ×312,5', E[0][2] / E[E.length - 1][2], 312.5, 1e-9), row('lab-tren-harga', 'laju titik ujung per tahun (26,5×)', (E[0][2] / E[E.length - 1][2]) ** (1 / yr), 26.53, 0.01));
    [[0.47, 12.67], [0.66, 74.83], [0.32, 4.68]].forEach(([q, ex]) => out.push(row('lab-tren-harga', `kuartal ${q} → tahun`, 1 / (1 - q) ** 4, ex, 0.01)));
    // lab 5: vektor pemilih
    H().pemilih.vektor.forEach((v) => out.push(row('lab-pemilih-model', v.masukan.nama, aturanAktif(v.masukan).join(','), v.aturan_aktif.join(','), 0)));
    out.push(row('lab-pemilih-model', 'tanpa aturan aktif → R0', aturanAktif({ mutu: 'tinggi', tugas: 'chat', latensi: 'interaktif', volume: 'sedang', privasi: 'boleh', konteks: '<100K', modalitas: 'teks', bobot_terbuka: false }).length, 0, 0));
    // lab 6: routing dan kaskade
    V.routing.forEach((v) => { const hh = v.pola === 'kaskade' ? kaskade(v.eskalasi, v.r, v.verif) : routing(v.p, v.r, 1, { hm: 1, hs: 1, am: 1, as: 1 }, v.router); out.push(row('lab-routing', v.pola === 'kaskade' ? `kaskade q ${v.eskalasi}, r ${v.r}, verif ${v.verif}` : `routing p ${v.p}, r ${v.r}, router ${v.router}`, hh.hemat, v.hemat, 1e-9)); });
    const acc0 = { hm: 0.95, hs: 0.4, am: 0.98, as: 0.85 }, r9 = routing(0.7, 20, 0.9, acc0);
    out.push(row('lab-routing', 'router 90%: biaya relatif (Monte Carlo 0,0745/0,20)', r9.rel, 0.0745 / 0.2, 0.003), row('lab-routing', 'router 90%: mutu (Monte Carlo 0,9085)', r9.mutu, 0.9085, 0.002), row('lab-routing', 'router 70%: mutu (Monte Carlo 0,8859)', routing(0.7, 20, 0.7, acc0).mutu, 0.8859, 0.002));
    out.push(row('lab-routing', 'mutu campuran router sempurna 0,95/0,97 (R45: 0,956)', routing(0.7, 20, 1, { hm: 0.95, hs: 0, am: 0, as: 0.97 }).mutu, 0.956, 1e-9));
    return out;
  };
})();
