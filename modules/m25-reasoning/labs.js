/* =========================================================================
   M25 · Reasoning Models & Test-time Compute — lab interaktif
   hero-m25 · lab-scratchpad · lab-self-consistency · lab-pohon-penalaran-3d · lab-error-vs-effort · lab-ekonomi-thinking
   Sumber angka: dihitung di browser (voting, Game of 24, biaya) atau aset nyata bertanggal
   (assets/models/reasoning-data.js, assets/models/scratchpad-kurva.js). Vektor uji: riset R25 §7 + skrip code/.
   ========================================================================= */
(function () {
  'use strict';
  const M25 = (VAI.m25 = VAI.m25 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const nfx = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const pct = (v, d = 1) => nf(v * 100 + 1e-9, d) + '%'; // epsilon: 0,0185·100 = 1,8499… di float
  /** USD: ≥ 100 tanpa desimal, ≥ 1 dua desimal, < 1 empat angka penting, minimal dua desimal (0,30 · 0,078 · 0,03075). */
  const usd = (v) => { if (!isFinite(v)) return '—'; const a = Math.abs(v); if (a >= 100) return '$' + nf(v, 0); if (a >= 1) return '$' + nf(v, 2); if (a === 0) return '$0'; return '$' + Number(v.toPrecision(4)).toLocaleString('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: 8 }); };
  /** tulis teks output slider sendiri (format Indonesia: 2.000, 0,60), dipanggil sesudah runtime mengecat output */
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  /** mulberry32: generator acak deterministik (seed tampil di readout). */
  const mulberry32 = (a) => () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };

  /* =====================================================================
     HERO — "berpikir = menambah langkah serial": menara 24 layer per token, D = L·(T+1), biaya token thinking
     ===================================================================== */
  const L_QWEN = 24, PRICE_OUT_ASTRA = 40; // config Qwen2.5-0.5B; harga keluaran GPT-6.3 Astra per 1 juta token (24 Des 2026)
  M25.depth = (L, T) => L * (T + 1);
  VAI.lab('hero-m25', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: setiap token thinking menambah satu menara 24 layer, sehingga rantai komputasi serial terpanjang menjadi L kali (T + 1); biaya token thinking ikut naik');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'L = 24: Qwen2.5-0.5B (config) · biaya: harga keluaran GPT-6.3 Astra $40/1M, 24 Des 2026'; el.appendChild(cap);
    const ctx = cv.getContext('2d');
    let w = 400, h = 320, T = 0, phase = 0, visible = true, timer = 0;
    const running = !reduced();
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const maxTowers = () => Math.max(4, Math.min(12, Math.floor((w - 32) / 34)));
    const draw = () => {
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const fs = w < 420 ? 11.5 : 13, x0 = 16, capH = (cap.offsetHeight || 40) + 12;
      Plot.text(ctx, Plot.fitText(ctx, ['Setiap token thinking = satu menara layer lagi', 'Token thinking = menara baru', 'Token = menara baru'], w - 32, { size: fs + 1.5, weight: 700, theme: th }), x0, 26, { theme: th, size: fs + 1.5, weight: 700, color: th.ink });
      const big = phase === 1 ? 200 : phase === 2 ? 10000 : T;
      const l1 = `T = ${nfx(big, 0)} token thinking · biaya ${usd((big * PRICE_OUT_ASTRA) / 1e6)}`;
      const l2 = `langkah serial ≤ 24 × ${nfx(big + 1, 0)} = ${nfx(M25.depth(L_QWEN, big), 0)}`;
      Plot.text(ctx, Plot.fitText(ctx, [l1, `T = ${nfx(big, 0)} · ${usd((big * PRICE_OUT_ASTRA) / 1e6)}`], w - 32, { size: fs, weight: 650, theme: th }), x0, 50, { theme: th, size: fs, weight: 650, color: th.orange });
      Plot.text(ctx, Plot.fitText(ctx, [l2, `serial ≤ ${nfx(M25.depth(L_QWEN, big), 0)}`], w - 32, { size: fs, theme: th, mono: true }), x0, 70, { theme: th, size: fs, mono: true, color: th.ink2 });
      const n = maxTowers(), shown = Math.min(T + 1, n), tw = Math.min(16, Math.max(8, (w - 32) / n - 16)), gap = Math.max(12, (w - 32 - n * tw) / Math.max(1, n - 1));
      const top = 90, bot = h - capH - 26, lh = (bot - top) / L_QWEN;
      for (let t = 0; t < shown; t++) {
        const x = x0 + t * (tw + gap), last = t === shown - 1;
        for (let l = 0; l < L_QWEN; l++) { const y = bot - (l + 1) * lh; ctx.fillStyle = last ? th.cyan : th.violet; ctx.globalAlpha = last ? 0.85 : 0.42; ctx.fillRect(x, y + 0.5, tw, Math.max(1, lh - 1)); }
        ctx.globalAlpha = 1;
        if (t < shown - 1) { // token: keluar dari puncak menara t, turun di celah, masuk ke dasar menara t+1
          const xm = x + tw + gap / 2;
          ctx.save(); ctx.strokeStyle = th.orange; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(x + tw / 2, top - 1); ctx.lineTo(x + tw / 2, top - 6); ctx.lineTo(xm, top - 6); ctx.lineTo(xm, bot + 6); ctx.stroke(); ctx.restore();
          Plot.arrow(ctx, xm, bot + 6, x + tw + gap + tw / 2, bot + 6, th.orange, 6, 1.6);
        }
      }
      if (T + 1 > n || phase) Plot.text(ctx, '…', x0 + (shown - 1) * (tw + gap) + tw + 4, bot - 4, { theme: th, size: 16, color: th.muted });
      Plot.text(ctx, 'prompt', x0, bot + 22, { theme: th, size: fs - 1, color: th.muted });
      if (shown > 1) Plot.text(ctx, 'jawaban', x0 + (shown - 1) * (tw + gap) + tw, bot + 22, { theme: th, size: fs - 1, color: th.cyan, align: 'right' });
    };
    const loop = () => {
      clearTimeout(timer);
      if (!running || !visible) return;
      if (phase === 0 && T < maxTowers() - 1) { T++; draw(); timer = setTimeout(loop, 520); return; }
      if (phase < 2) { phase++; draw(); timer = setTimeout(loop, 2200); return; }
      phase = 0; T = 0; draw(); timer = setTimeout(loop, 900);
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) { clearTimeout(timer); timer = setTimeout(loop, 400); } }).observe(el);
    size();
    if (!running) T = maxTowers() - 1; // gerak dikurangi: keadaan akhir statis
    draw();
    if (running) timer = setTimeout(loop, 700);
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Dengan dan Tanpa Coretan (aset nyata: scratchpad-kurva)
     ===================================================================== */
  const SK = () => VAI.assets['scratchpad-kurva'];
  M25.cell = (fmt, n) => SK().cells.find((c) => c.format === fmt && c.n_digits === n) || null;
  VAI.lab('lab-scratchpad', (el) => {
    const { c, r } = kit(el), A = SK();
    if (!A) { r('out').innerHTML = '<p class="muted">Aset scratchpad-kurva tidak dimuat.</p>'; return; }
    const NS = [2, 4, 6, 8, 10, 12];
    let st = null;
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const yTok = st.y === 'tok', narrow = w < 520;
      const legend = [{ label: 'langsung (terukur)', color: theme.cyan, mark: 'dot' }, { label: 'coretan (terukur)', color: theme.orange, mark: 'dot' }];
      if (!yTok) legend.push({ label: `hipotetis qⁿ, q = ${nf(st.q, 2)}`, color: theme.accent, dash: [5, 4] });
      legend.push({ label: narrow ? '⬚ coretan tak diukur' : '⬚ coretan tidak diukur (n ≥ 8)', color: theme.orange, dash: [2, 3] });
      const rows = Plot.legendRows(ctx, legend, w - 70, theme).length;
      const a = Plot.area(w, h, { l: 52, r: 16, t: 14 + rows * 16 + 6, b: 40 });
      const yr = yTok ? [1, 400] : [0, 1];
      const { sx, sy } = Plot.axes(ctx, a, { x: [1.4, 12.6], y: yr, ylog: yTok, xticks: NS, xlabel: 'jumlah digit tiap bilangan (n)', ylabel: yTok ? 'token dihasilkan per soal' : 'akurasi', yfmt: yTok ? undefined : (v) => Math.round(v * 100) + '%', theme });
      Plot.legendWrap(ctx, legend, a.x0 + 4, 16, w - 70, theme);
      const series = (fmt, color) => {
        const pts = NS.map((n) => M25.cell(fmt, n));
        const xs = [], ys = [];
        pts.forEach((cl, i) => { if (cl) { xs.push(NS[i]); ys.push(yTok ? cl.token_dihasilkan_rata2 : cl.akurasi); } });
        Plot.line(ctx, xs, ys, sx, sy, { color, width: 2, clip: a });
        pts.forEach((cl, i) => {
          const x = sx(NS[i]);
          if (!cl) { // tidak diukur: kotak kosong bergaris putus di dasar plot, bukan titik nol
            const y = a.y1 - 9;
            ctx.save(); ctx.strokeStyle = color; ctx.globalAlpha = 0.8; ctx.setLineDash([3, 3]); ctx.strokeRect(x - 6, y - 6, 12, 12); ctx.restore();
            return;
          }
          const yv = yTok ? cl.token_dihasilkan_rata2 : cl.akurasi;
          if (!yTok) { const [lo, hi] = cl.wilson95; ctx.save(); ctx.strokeStyle = color; ctx.globalAlpha = 0.75; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(x, sy(lo)); ctx.lineTo(x, sy(hi)); ctx.moveTo(x - 5, sy(lo)); ctx.lineTo(x + 5, sy(lo)); ctx.moveTo(x - 5, sy(hi)); ctx.lineTo(x + 5, sy(hi)); ctx.stroke(); ctx.restore(); }
          Plot.dot(ctx, x, sy(yv), NS[i] === st.n ? 6 : 4.2, color, NS[i] === st.n ? theme.ink : null);
        });
      };
      if (!yTok) { // kurva hipotetis q^n (dihitung, bukan pengukuran)
        const xs = [], ys = []; for (let n = 2; n <= 12; n += 0.25) { xs.push(n); ys.push(Math.pow(st.q, n)); }
        Plot.line(ctx, xs, ys, sx, sy, { color: theme.accent, width: 1.6, dash: [5, 4], clip: a });
      }
      series('direct', theme.cyan); series('state', theme.orange);
    }, { height: 330 });
    const ex = () => {
      const cl = M25.cell(st.fmt, st.n);
      if (!cl) { r('ex').innerHTML = `<h4>Contoh: ${st.fmt === 'state' ? 'coretan' : 'langsung'}, ${st.n} digit</h4><p class="small muted mb0">Tidak diukur: format coretan untuk n ≥ 8 terlalu mahal untuk CPU riset (±35–110 detik per 10 soal sudah pada n ≤ 6).</p>`; return; }
      const mono = 'font-family:var(--font-mono);font-size:12px;line-height:1.5;white-space:pre;overflow-x:auto;margin:2px 0 8px;padding:6px 8px;border-radius:6px;background:var(--code-bg);color:var(--code-ink)';
      const items = cl.contoh.map((e, k) => `<div class="small"><b>${k + 1}.</b> <code>${e.a} + ${e.b}</code> = <b>${e.target}</b> · jawaban model <code>${e.pred == null ? '—' : e.pred}</code> ${e.pred === e.target ? '<span style="color:var(--green)">✓ benar</span>' : '<span style="color:var(--red)">✗ salah</span>'}</div><div style="${mono}">${esc(st.fmt === 'state' ? e.text.trim() : 'A:' + e.text)}</div>`).join('');
      r('ex').innerHTML = `<h4>Keluaran nyata model · ${st.fmt === 'state' ? 'coretan' : 'langsung'} · ${st.n} digit (3 soal pertama dari 30)</h4>${items}`;
    };
    const compute = () => {
      st = { y: segVal(c('y')) || 'acc', n: +c('n').value, fmt: segVal(c('fmt')) || 'state', q: +c('q').value };
      setOut(c('n'), st.n + ' digit'); setOut(c('q'), nf(st.q, 2));
      plot.redraw(); ex();
      const d = M25.cell('direct', st.n), s = M25.cell('state', st.n), s2 = M25.cell('state', 2);
      const ci = (cl) => `[${nf(cl.wilson95[0] * 100 + 1e-9, 1)}; ${nf(cl.wilson95[1] * 100 + 1e-9, 1)}]`;
      r('out').innerHTML = stat(`${d.benar}/${d.soal} · ${pct(d.akurasi)}`, `langsung, ${st.n} digit ${ci(d)}`, 'cyan')
        + stat(s ? `${s.benar}/${s.soal} · ${pct(s.akurasi)}` : 'tidak diukur', `coretan, ${st.n} digit${s ? ' ' + ci(s) : ''}`, 'acc')
        + stat(s ? `${nfx(s.token_dihasilkan_rata2 / d.token_dihasilkan_rata2, 1)}×` : '—', `token coretan ÷ langsung (${nfx(d.token_dihasilkan_rata2, 1)} vs ${s ? nfx(s.token_dihasilkan_rata2, 1) : '—'})`)
        + stat(pct(Math.pow(st.q, st.n), 1), `qⁿ hipotetis (q = ${nf(st.q, 2)}, n = ${st.n})`)
        + stat(`${pct(s2.akurasi_langkah_coretan, 1)} → ${pct(Math.pow(s2.akurasi_langkah_coretan, 2), 2)}`, 'q terukur model (n = 2) → q²');
    };
    // petunjuk: angka diambil dari aset agar selalu cocok dengan readout
    const d2 = M25.cell('direct', 2), d12 = M25.cell('direct', 12), s2 = M25.cell('state', 2);
    r('notice').innerHTML = [
      `Jawaban langsung: ${d2.benar}/30 (${pct(d2.akurasi)}) pada 2 digit, lalu ${d12.benar}/30 (${pct(d12.akurasi)}) pada 12 digit. Bilah Wilson 12 digit [${nf(d12.wilson95[0] * 100 + 1e-9, 1)}%; ${nf(d12.wilson95[1] * 100 + 1e-9, 1)}%] jauh dari bilah 2 digit: penurunannya bukan kebetulan sampel.`,
      `Coretan pada 2 digit hanya ${s2.benar}/30 (${pct(s2.akurasi)}). Pilih n = 2, "coretan": model menulis <code>8 + 5 | 8+5+0=13 | carry 1 | result 1</code>. Bentuknya ditiru, isinya salah (seharusnya <code>8 + 5 | 8+5+0=13 | carry 1 | result 3</code>).`,
      `Geser n ke 12 dan q ke 0,99: readout q¹² = 88,6%, jauh di atas jawaban langsung 12 digit (${pct(d12.akurasi)}). Geser ke 0,90: 28,2%. Coretan hanya menang bila tiap langkah hampir selalu benar; model ini q = ${pct(s2.akurasi_langkah_coretan, 1)}.`,
      `Ganti sumbu y ke "token per soal" (skala log): coretan memakai 13–21× token jawaban langsung. Test-time compute itu dibayar penuh, termasuk saat tidak menolong.`,
    ].map((t) => `<li>${t}</li>`).join('');
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 2 — Suara Terbanyak: binomial, beta-binomial (log-space), campuran, plafon, biaya
     ===================================================================== */
  const lnC = (n) => { const out = new Float64Array(n + 1); for (let k = 1; k <= n; k++) out[k] = out[k - 1] + Math.log(n - k + 1) - Math.log(k); return out; };
  M25.binomPmf = (n, p) => { const out = new Float64Array(n + 1); if (p <= 0) { out[0] = 1; return out; } if (p >= 1) { out[n] = 1; return out; } const lc = lnC(n), lp = Math.log(p), lq = Math.log(1 - p); for (let k = 0; k <= n; k++) out[k] = Math.exp(lc[k] + k * lp + (n - k) * lq); return out; };
  /** pmf beta-binomial dengan rata-rata p dan korelasi intra-kelas rho, rekursi di ruang log (aman untuk n = 1001). */
  M25.bbPmf = (n, p, rho) => {
    const s = 1 / rho - 1, a = p * s, b = (1 - p) * s, out = new Float64Array(n + 1);
    let lp = 0; for (let i = 0; i < n; i++) lp += Math.log((b + i) / (a + b + i));
    out[0] = Math.exp(lp);
    for (let k = 0; k < n; k++) { lp += Math.log((n - k) / (k + 1)) + Math.log((k + a) / (n - k - 1 + b)); out[k + 1] = Math.exp(lp); }
    return out;
  };
  const majority = (pmf) => { const n = pmf.length - 1; let acc = 0; for (let k = 0; k <= n; k++) acc += 2 * k > n ? pmf[k] : 2 * k === n ? 0.5 * pmf[k] : 0; return acc; };
  M25.binomMajor = (n, p) => majority(M25.binomPmf(n, p));
  M25.voteAcc = (n, p, rho) => (rho <= 0 ? M25.binomMajor(n, p) : rho >= 1 ? p : majority(M25.bbPmf(n, p, rho)));
  M25.voteMix = (n, p, rho) => rho * p + (1 - rho) * M25.binomMajor(n, p);
  M25.ceiling = (p, rho, model) => (model === 'mix' ? rho * p + (1 - rho) * (p > 0.5 ? 1 : p < 0.5 ? 0 : 0.5) : rho <= 0 ? (p > 0.5 ? 1 : p < 0.5 ? 0 : 0.5) : M25.voteAcc(1001, p, rho));
  VAI.lab('lab-self-consistency', (el) => {
    const { c, r } = kit(el), RD = VAI.assets['reasoning-data'];
    const prices = RD ? RD.harga.baris.filter((b) => !/peak/.test(b.id) || /offpeak/.test(b.id)) : [];
    c('price').innerHTML = prices.map((b) => `<option value="${b.out}"${b.id === 'gpt-6.3-astra' ? ' selected' : ''}>${esc(b.nama.replace(' (deepseek-flash)', ''))} · $${nfx(b.out, 2)}/1M</option>`).join('');
    let st = null;
    const accFn = (n) => (st.model === 'mix' ? M25.voteMix(n, st.p, st.rho) : M25.voteAcc(n, st.p, st.rho));
    const NS = Array.from({ length: 101 }, (_, i) => i + 1);
    const accP = Plot.mount(r('acc'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const legend = [{ label: st.rho > 0 ? `ρ = ${nf(st.rho, 2)} (${st.model === 'mix' ? 'campuran' : 'beta-binomial'})` : 'ρ = 0 (sampel independen)', color: theme.accent }];
      if (st.rho > 0) legend.push({ label: 'ρ = 0 (pembanding)', color: theme.muted });
      legend.push({ label: 'plafon n → ∞', color: theme.orange, dash: [5, 4] }, { label: 'p (1 sampel)', color: theme.cyan, dash: [2, 3] });
      const rows = Plot.legendRows(ctx, legend, w - 70, theme).length;
      const a = Plot.area(w, h, { l: 52, r: 16, t: 14 + rows * 16 + 6, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, 101], y: [0, 1], xlog: true, xticks: [1, 2, 5, 10, 20, 50, 100], xlabel: 'jumlah sampel n (skala log)', ylabel: 'akurasi voting', yfmt: (v) => Math.round(v * 100) + '%', theme });
      Plot.legendWrap(ctx, legend, a.x0 + 4, 16, w - 70, theme);
      Plot.line(ctx, [1, 101], [st.p, st.p], sx, sy, { color: theme.cyan, dash: [2, 3], width: 1.4, clip: a });
      if (st.rho > 0) Plot.line(ctx, NS, st.curve0, sx, sy, { color: theme.muted, width: 1.6, clip: a });
      Plot.line(ctx, [1, 101], [st.ceil, st.ceil], sx, sy, { color: theme.orange, dash: [5, 4], width: 1.6, clip: a });
      Plot.line(ctx, NS, st.curve, sx, sy, { color: theme.accent, width: 2.4, clip: a });
      Plot.dot(ctx, sx(st.n), sy(st.acc), 5.5, theme.accent, theme.ink);
      const hiC = st.ceil > 0.9; // plafon dekat 100%: label di kiri bawah garis agar tidak menimpa ujung kurva
      Plot.text(ctx, (st.approx ? '≈ ' : '') + nf(st.ceil, 4), hiC ? a.x0 + 6 : a.x1 - 4, sy(st.ceil) + (hiC ? 14 : -5), { theme, size: 11, align: hiC ? 'left' : 'right', color: theme.orange });
    }, { height: 300 });
    const pmfP = Plot.mount(r('pmf'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 44, r: 10, t: 26, b: 36 }), n = st.n, mx = Math.max(...st.pmf) * 1.1 || 1;
      Plot.text(ctx, Plot.fitText(ctx, [`distribusi K (sampel benar), n = ${n}`, `K, n = ${n}`], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [-0.5, n + 0.5], y: [0, mx], xticks: n <= 10 ? Array.from({ length: n + 1 }, (_, k) => k) : [0, Math.round(n / 4), Math.round(n / 2), Math.round((3 * n) / 4), n], xlabel: 'K', yfmt: (v) => nfx(v, 2), theme });
      const bw = Math.max(1, (sx(1) - sx(0)) * 0.8);
      for (let k = 0; k <= n; k++) { ctx.fillStyle = 2 * k > n ? theme.green : 2 * k === n ? theme.yellow : theme.red; ctx.globalAlpha = 0.8; ctx.fillRect(sx(k) - bw / 2, sy(st.pmf[k]), bw, a.y1 - sy(st.pmf[k])); }
      ctx.globalAlpha = 1; Plot.vline(ctx, a, sx(n / 2), theme.ink2, [4, 3]);
      Plot.text(ctx, 'mayoritas →', Math.min(a.x1 - 70, sx(n / 2) + 4), a.y0 + 12, { theme, size: 10.5, color: theme.green });
    }, { height: 210 });
    const costP = Plot.mount(r('cost'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 44, r: 12, t: 26, b: 36 }), pts = st.costPts;
      Plot.text(ctx, Plot.fitText(ctx, ['biaya per soal vs akurasi', 'biaya vs akurasi'], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const xs = pts.map((q) => q.cost), lo = Math.min(...xs) / 1.6, hi = Math.max(...xs) * 1.6;
      const { sx, sy } = Plot.axes(ctx, a, { x: [lo, hi], y: [0, 1], xlog: true, xlabel: 'USD per soal (log)', yfmt: (v) => Math.round(v * 100) + '%', theme });
      Plot.line(ctx, xs, pts.map((q) => q.acc), sx, sy, { color: theme.accent, width: 1.6, clip: a });
      pts.forEach((q) => { Plot.dot(ctx, sx(q.cost), sy(q.acc), q.n === st.n ? 5.5 : 3.4, theme.accent, q.n === st.n ? theme.ink : null); if ([1, 5, 15, 41, 101].includes(q.n) && w > 300) Plot.text(ctx, 'n=' + q.n, sx(q.cost) + 5, sy(q.acc) + 13, { theme, size: 10, color: theme.muted }); });
    }, { height: 210 });
    const compute = () => {
      const p = +c('p').value, n = +c('n').value, rho = +c('rho').value, model = segVal(c('model')) || 'bb', tok = +c('tok').value, price = +c('price').value;
      st = { p, n, rho, model, tok, price };
      st.curve = NS.map(accFn); st.curve0 = NS.map((k) => M25.binomMajor(k, p));
      st.acc = st.curve[n - 1]; st.ceil = M25.ceiling(p, rho, model); st.approx = model !== 'mix' && rho > 0 && rho < 1;
      setOut(c('p'), nf(p, 2)); setOut(c('rho'), nf(rho, 2)); setOut(c('tok'), nfx(tok, 0));
      if (model === 'mix' && rho > 0) { const b = M25.binomPmf(n, p); st.pmf = Array.from(b, (v, k) => (1 - rho) * v + rho * (k === n ? p : k === 0 ? 1 - p : 0)); }
      else st.pmf = Array.from(rho > 0 && rho < 1 ? M25.bbPmf(n, p, rho) : M25.binomPmf(n, p));
      st.costPts = [1, 3, 5, 9, 15, 25, 41, 71, 101].concat([n]).filter((v, i, arr) => arr.indexOf(v) === i).sort((x, y) => x - y).map((k) => ({ n: k, cost: (k * tok * price) / 1e6, acc: st.curve[k - 1] }));
      accP.redraw(); pmfP.redraw(); costP.redraw();
      const gain = st.acc - p;
      r('out').innerHTML = stat(nf(st.acc, 4), `akurasi voting (n = ${n})`, 'acc') + stat(nf(p, 2), 'akurasi 1 sampel (p)', 'cyan')
        + stat((gain >= 0 ? '+' : '−') + nf(Math.abs(gain) * 100, 1) + ' poin', 'kenaikan karena voting') + stat((st.approx ? '≈ ' : '') + nf(st.ceil, 4), st.approx ? 'plafon n → ∞ (n = 1001)' : 'batas n → ∞ (eksak)')
        + stat(usd((n * tok * price) / 1e6), `biaya per soal (${n} × ${nfx(tok, 0)} token)`);
    };
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 3 — Pohon Penalaran 3D: Game of 24 dengan pecahan eksak
     ===================================================================== */
  const G24 = (M25.g24 = {});
  const gcd = (a, b) => { a = Math.abs(a); b = Math.abs(b); while (b) { [a, b] = [b, a % b]; } return a || 1; };
  const fr = (n, d = 1) => { if (d < 0) { n = -n; d = -d; } const g = gcd(n, d); return { n: n / g, d: d / g }; };
  const fstr = (f) => (f.d === 1 ? String(f.n) : `${f.n}/${f.d}`).replace('-', '−');
  const fcmp = (a, b) => a.n * b.d - b.n * a.d;
  const OPS = ['+', 'a-b', 'b-a', '*', 'a/b', 'b/a'];
  const apply = (op, a, b) => {
    if (op === '+') return fr(a.n * b.d + b.n * a.d, a.d * b.d);
    if (op === 'a-b') return fr(a.n * b.d - b.n * a.d, a.d * b.d);
    if (op === 'b-a') return fr(b.n * a.d - a.n * b.d, a.d * b.d);
    if (op === '*') return fr(a.n * b.n, a.d * b.d);
    if (op === 'a/b') return b.n === 0 ? null : fr(a.n * b.d, a.d * b.n);
    return a.n === 0 ? null : fr(b.n * a.d, b.d * a.n);
  };
  const OPSYM = { '+': (x, y) => `${x}+${y}`, 'a-b': (x, y) => `${x}−${y}`, 'b-a': (x, y) => `${y}−${x}`, '*': (x, y) => `${x}×${y}`, 'a/b': (x, y) => `${x}÷${y}`, 'b/a': (x, y) => `${y}÷${x}` };
  const wrap = (e) => (/[+−×÷]/.test(e) ? `(${e})` : e);
  G24.key = (s) => s.map((x) => x.v.n + '/' + x.v.d).join(',');
  G24.start = (nums) => nums.map((v) => ({ v: fr(v), e: String(v) })).sort((a, b) => fcmp(a.v, b.v));
  /** langkah kanonik: pasangan (i < j) leksikografis atas state terurut, lalu OPS; lewati pembagian dengan nol */
  G24.moves = (s) => {
    const out = [];
    for (let i = 0; i < s.length; i++) for (let j = i + 1; j < s.length; j++) {
      const rest = s.filter((_, k) => k !== i && k !== j);
      for (const op of OPS) { const v = apply(op, s[i].v, s[j].v); if (!v) continue; const child = rest.concat([{ v, e: OPSYM[op](wrap(s[i].e), wrap(s[j].e)) }]).sort((a, b) => fcmp(a.v, b.v)); out.push({ i, j, op, child }); }
    }
    return out;
  };
  const solMemo = new Map();
  G24.solvable = (s) => { const k = G24.key(s); if (solMemo.has(k)) return solMemo.get(k); let res; if (s.length === 1) res = s[0].v.n === 24 && s[0].v.d === 1; else res = G24.moves(s).some((m) => G24.solvable(m.child)); solMemo.set(k, res); return res; };
  const pcMemo = new Map();
  /** peluang eksak satu jalur CoT berhasil di bawah kebijakan ε (rekursi memo, tanpa Monte Carlo) */
  G24.pCot = (s, eps) => {
    const key = eps + '|' + G24.key(s); if (pcMemo.has(key)) return pcMemo.get(key);
    let res;
    if (s.length === 1) res = s[0].v.n === 24 && s[0].v.d === 1 ? 1 : 0;
    else { const ms = G24.moves(s), good = ms.filter((m) => G24.solvable(m.child)); res = 0; for (const m of ms) { const wgt = eps / ms.length + (good.length ? (G24.solvable(m.child) ? (1 - eps) / good.length : 0) : (1 - eps) / ms.length); if (wgt > 0) res += wgt * G24.pCot(m.child, eps); } }
    pcMemo.set(key, res); return res;
  };
  G24.stats = (nums) => {
    const s0 = G24.start(nums); let lvl = [s0]; const sizes = [1];
    for (let d = 0; d < 3; d++) { const nx = []; lvl.forEach((s) => G24.moves(s).forEach((m) => nx.push(m.child))); sizes.push(nx.length); lvl = nx; }
    const first = G24.moves(s0);
    return { solvable: G24.solvable(s0), sizes, total: sizes.reduce((a, b) => a + b, 0), leaves: lvl.filter((s) => s[0].v.n === 24 && s[0].v.d === 1).length, good: first.filter((m) => G24.solvable(m.child)).length, first: first.length };
  };
  /** satu jalur CoT yang di-sampling: kebijakan ε (acak seragam) atau seragam di antara langkah baik */
  G24.samplePath = (s0, eps, rng) => {
    const path = []; let s = s0;
    while (s.length > 1) { const ms = G24.moves(s), good = ms.filter((m) => G24.solvable(m.child)); const pool = rng() < eps || !good.length ? ms : good; const m = pool[Math.floor(rng() * pool.length)]; path.push(ms.indexOf(m)); s = m.child; }
    return { path, ok: s[0].v.n === 24 && s[0].v.d === 1 };
  };
  /** beam lebar B: evaluasi SEMUA anak frontier; penilai = solvable dibalik dengan peluang δ; daun dicek eksak (= 24) */
  G24.beam = (nums, B, delta, rng) => {
    const root = { s: G24.start(nums), path: [] }; let frontier = [root], evaluated = 0; const ev = [];
    for (let level = 1; level <= 3; level++) {
      const kids = [];
      frontier.forEach((f) => G24.moves(f.s).forEach((m, idx) => kids.push({ s: m.child, path: f.path.concat([idx]) })));
      evaluated += kids.length;
      if (level === 3) { kids.forEach((k) => { k.ok = k.s[0].v.n === 24 && k.s[0].v.d === 1; k.kept = k.ok; ev.push(k); }); return { evaluated, ok: kids.some((k) => k.ok), ev }; }
      kids.forEach((k) => { const truth = G24.solvable(k.s); k.judged = delta > 0 && rng() < delta ? !truth : truth; });
      const keep = kids.filter((k) => k.judged).slice(0, B);
      kids.forEach((k) => { k.kept = keep.includes(k); ev.push(k); });
      if (!keep.length) return { evaluated, ok: false, ev };
      frontier = keep;
    }
    return { evaluated, ok: false, ev };
  };
  /** DFS urutan kanonik; prune = pemangkasan oleh penilai eksak */
  G24.dfs = (nums, prune) => {
    let visited = 0, evaluated = 0;
    const rec = (s) => { visited++; if (s.length === 1) return s[0].v.n === 24 && s[0].v.d === 1; for (const m of G24.moves(s)) { evaluated++; if (prune && !G24.solvable(m.child)) continue; if (rec(m.child)) return true; } return false; };
    const ok = rec(G24.start(nums));
    return { ok, visited, evaluated };
  };
  G24.nodeAt = (nums, path) => { let s = G24.start(nums); const steps = []; path.forEach((idx) => { const m = G24.moves(s)[idx]; steps.push(m); s = m.child; }); return { s, steps }; };

  VAI.lab('lab-pohon-penalaran-3d', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: el.querySelector('.v3-host').clientWidth < 520 ? 340 : 430, grid: false, camera: [0, 7.5, 9.5], help: 'Seret: putar · Scroll: zoom · Arahkan/klik simpul: ekspresi dan nilai' });
    let st = null, runNo = 0, lastRun = null, mc = null;
    const nums = () => c('puz').value.split(',').map(Number);
    const isOk = (s) => s.length === 1 && s[0].v.n === 24 && s[0].v.d === 1;
    // ringkasan mode untuk panel 2D (dihitung eksak; beam δ > 0: Monte Carlo 200 run per B, cache)
    const mcCache = new Map();
    const beamCurve = (puz, delta) => {
      const key = puz + '|' + delta; if (mcCache.has(key)) return mcCache.get(key);
      const out = [];
      for (let B = 1; B <= 10; B++) { const rng = mulberry32(4242 + B); let ok = 0, ev = 0; const runs = delta > 0 ? 200 : 1; for (let t = 0; t < runs; t++) { const res = G24.beam(nums(), B, delta, rng); ok += res.ok; ev += res.evaluated; } out.push({ B, x: ev / runs, y: ok / runs }); }
      mcCache.set(key, out); return out;
    };
    const sumP = Plot.mount(r('sum'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const legend = [{ label: 'CoT 1 jalur', color: theme.cyan, mark: 'dot' }, { label: 'k jalur + penilai (k = 1…50)', color: theme.accent }, { label: `beam B = 1…10 (δ = ${nf(st.delta, 2)})`, color: theme.green }, { label: 'DFS (acuan)', color: theme.muted, mark: 'dot' }];
      const rows = Plot.legendRows(ctx, legend, w - 60, theme).length;
      const a = Plot.area(w, h, { l: 50, r: 16, t: 14 + rows * 16 + 6, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, 2000], y: [0, 1.04], xlog: true, xticks: [1, 10, 100, 1000], xlabel: 'simpul dievaluasi (skala log)', ylabel: 'peluang berhasil', yfmt: (v) => Math.round(v * 100) + '%', yticks: [0, 0.25, 0.5, 0.75, 1], theme });
      Plot.legendWrap(ctx, legend, a.x0 + 4, 16, w - 60, theme);
      const kx = [], ky = []; for (let k = 1; k <= 50; k++) { kx.push(3 * k); ky.push(1 - Math.pow(1 - st.p, k)); }
      Plot.line(ctx, kx, ky, sx, sy, { color: theme.accent, width: 2, clip: a });
      const bc = beamCurve(st.puz, st.delta);
      Plot.line(ctx, bc.map((q) => q.x), bc.map((q) => q.y), sx, sy, { color: theme.green, width: 2, clip: a });
      bc.forEach((q) => Plot.dot(ctx, sx(q.x), sy(q.y), st.mode === 'beam' && q.B === st.B ? 5.5 : 2.8, theme.green, st.mode === 'beam' && q.B === st.B ? theme.ink : null));
      Plot.dot(ctx, sx(3), sy(st.p), st.mode === 'cot' ? 6 : 4, theme.cyan, st.mode === 'cot' ? theme.ink : null);
      if (st.mode === 'k') Plot.dot(ctx, sx(3 * st.k), sy(1 - Math.pow(1 - st.p, st.k)), 6, theme.accent, theme.ink);
      [[st.dfsP, 'DFS + penilai eksak'], [st.dfs0, 'DFS tanpa penilai']].forEach(([d, lab]) => { if (!d || !d.ok) return; const x = d === st.dfsP ? d.evaluated : d.visited; Plot.dot(ctx, sx(x), sy(1), 4, theme.muted); if (w > 340) Plot.text(ctx, lab, sx(x) + (x > 300 ? -6 : 6), sy(1) + 15, { theme, size: 10, color: theme.muted, align: x > 300 ? 'right' : 'left' }); });
    }, { height: 250 });

    // ---------- pohon 3D: tata letak radial berbobot daun yang terlihat ----------
    // Yang digambar: akar, 36 langkah pertama, lalu SEMUA anak dari simpul yang dikunjungi/diperluas (anak yang tidak
    // diambil tampil samar sebagai "opsi"). Sudut tiap simpul sebanding dengan jumlah daun terlihat di bawahnya.
    const RAD = [0, 1.55, 2.95, 4.25], YY = [1.7, 0.75, -0.2, -1.15], ZS = 0.62; // ZS: kedalaman dipipihkan agar pohon mengisi kanvas lebar
    const host = el.querySelector('.v3-host');
    const ov = document.createElement('div');
    ov.style.cssText = 'position:absolute;left:10px;top:10px;font-size:12px;line-height:1.5;color:var(--ink-2);background:color-mix(in srgb,var(--panel) 84%,transparent);padding:6px 9px;border-radius:8px;pointer-events:none;max-width:calc(100% - 140px);z-index:2';
    if (v) host.appendChild(ov);
    const RANK = { idle: 0, pruned: 1, visit: 2, dead: 3, ok: 4 };
    const build3D = () => {
      if (!v) return;
      v.clear();
      const root = { s: G24.start(nums()), kids: null, depth: 0, path: [], status: 'root' };
      const kidsOf = (nd) => nd.kids || (nd.kids = G24.moves(nd.s).map((m, i) => ({ s: m.child, kids: null, depth: nd.depth + 1, path: nd.path.concat([i]), status: 'idle' })));
      const mark = (path, status) => { let nd = root; for (const idx of path) nd = kidsOf(nd)[idx]; if (RANK[status] > RANK[nd.status]) nd.status = status; };
      kidsOf(root);
      if (lastRun) {
        if (lastRun.mode === 'beam') {
          lastRun.ev.forEach((k) => mark(k.path, k.path.length === 3 ? (k.ok ? 'ok' : 'dead') : k.kept ? 'visit' : 'pruned'));
          lastRun.ev.filter((k) => k.ok).forEach((k) => { for (let d = 1; d <= 3; d++) mark(k.path.slice(0, d), 'ok'); });
        } else lastRun.paths.forEach((p) => { for (let d = 1; d <= 3; d++) mark(p.path.slice(0, d), p.ok ? 'ok' : d === 3 ? 'dead' : 'visit'); });
      }
      const expanded = (nd) => nd.depth === 0 || (nd.depth < 3 && nd.kids && (nd.status === 'visit' || nd.status === 'ok' || nd.status === 'dead'));
      const weight = (nd) => (nd.w = expanded(nd) ? nd.kids.reduce((s, k) => s + weight(k), 0) : 1);
      weight(root);
      const place = (nd, a0, a1) => {
        const ang = (a0 + a1) / 2; nd.pos = [RAD[nd.depth] * Math.cos(ang), YY[nd.depth], ZS * RAD[nd.depth] * Math.sin(ang)];
        if (!expanded(nd)) return; let a = a0; nd.kids.forEach((k) => { const span = ((a1 - a0) * k.w) / nd.w; place(k, a, a + span); a += span; });
      };
      place(root, Math.PI / 2, Math.PI / 2 + 2 * Math.PI);
      const COL = { ok: '--green', visit: '--cyan', pruned: '--muted', dead: '--red', idle: '--faint', root: '--accent' };
      const items = [], meta = [], segs = { ok: [], visit: [], pruned: [], dead: [], idle: [] }, cnt = [0, 0, 0, 0], drawn = [0, 0, 0, 0];
      const walk = (nd) => {
        const expr = nd.s.map((x) => x.e + (x.v.d === 1 || nd.depth === 0 ? '' : ` = ${fstr(x.v)}`)).join(' · ');
        const lab = { idle: 'tidak dikunjungi (opsi)', pruned: 'dinilai buntu, dipangkas', ok: 'jalur ke 24', dead: 'buntu', visit: 'dikunjungi' }[nd.status];
        const tip = nd.depth === 0 ? `<b>Akar</b><br>${esc(expr)}` : `<b>Level ${nd.depth}</b> · ${lab}<br><code>${esc(expr)}</code>${nd.depth === 3 ? (isOk(nd.s) ? '<br>= 24 ✓' : '<br>≠ 24') : `<br>masih bisa mencapai 24: ${G24.solvable(nd.s) ? 'ya' : 'tidak'}`}`;
        items.push({ pos: nd.pos, color: COL[nd.status], r: nd.depth === 0 ? 0.15 : nd.status === 'idle' ? 0.045 : nd.status === 'pruned' ? 0.06 : 0.085, tip });
        meta.push(nd); drawn[nd.depth]++; if (nd.depth && nd.status !== 'idle') cnt[nd.depth]++;
        if (expanded(nd)) nd.kids.forEach((k) => { segs[k.status].push(nd.pos, k.pos); walk(k); });
      };
      walk(root);
      const THREE = v.THREE;
      Object.entries(segs).forEach(([s, pts]) => {
        if (!pts.length) return;
        const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pts.flat()), 3));
        v.root.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: v.col(s === 'idle' ? '--line-2' : COL[s]), transparent: true, opacity: s === 'idle' ? 0.5 : 0.9 })));
      });
      v.spheres(items, { onClick: (i) => { const nd = meta[i]; if (nd) { r('info').dataset.keep = '1'; info(nd); } } });
      const S = st.stats, verb = st.mode === 'beam' ? 'dievaluasi' : 'dikunjungi';
      ov.innerHTML = `<b>${st.mode === 'beam' ? `beam B = ${st.B}` : st.mode === 'k' ? `${st.k} jalur` : '1 jalur (CoT)'}</b><br>level 1: ${cnt[1]} ${verb} dari 36<br>level 2: ${nfx(cnt[2], 0)} dari ${nfx(S.sizes[2], 0)} (+${nfx(S.sizes[2] - cnt[2], 0)} tak dikunjungi)<br>level 3: ${nfx(cnt[3], 0)} dari ${nfx(S.sizes[3], 0)} (+${nfx(S.sizes[3] - cnt[3], 0)} tak dikunjungi)`;
      // kamera mengikuti isi yang digambar (minimal ±2,2 di bidang datar supaya cincin level 1 tidak terlalu besar)
      const mn = [-2.2, Infinity, -1.4], mx = [2.2, -Infinity, 1.4];
      items.forEach((it) => it.pos.forEach((q, i) => { mn[i] = Math.min(mn[i], q); mx[i] = Math.max(mx[i], q); }));
      const box = new THREE.Box3(new THREE.Vector3(mn[0] - 0.3, mn[1] - 0.2, mn[2] - 0.3), new THREE.Vector3(mx[0] + 0.3, mx[1] + 0.3, mx[2] + 0.3));
      v.fit(box, 1.0, [0, 0.66, 0.75]);
    };
    window.addEventListener('vai:theme', () => build3D());
    const info = (nd) => {
      const { steps } = G24.nodeAt(nums(), nd.path);
      const desc = steps.map((m, i) => `${i + 1}. ${esc(m.child.map((x) => x.e).join(' , '))}`).join('<br>');
      r('info').innerHTML = `<h4>Simpul level ${nd.depth}</h4><p class="small mb0">${desc || 'akar'}${nd.depth === 3 ? `<br><b>${isOk(nd.s) ? '= 24 ✓' : 'hasil ' + fstr(nd.s[0].v) + ' ≠ 24'}</b>` : `<br>masih bisa mencapai 24: <b>${G24.solvable(nd.s) ? 'ya' : 'tidak'}</b>`}</p>`;
    };
    const runOnce = (seed) => {
      const rng = mulberry32(seed), s0 = G24.start(nums());
      if (st.mode === 'beam') { const res = G24.beam(nums(), st.B, st.delta, rng); return { mode: 'beam', ev: res.ev, ok: res.ok, evaluated: res.evaluated }; }
      const k = st.mode === 'k' ? st.k : 1, paths = []; for (let i = 0; i < k; i++) paths.push(G24.samplePath(s0, st.eps, rng));
      return { mode: st.mode, paths, ok: paths.some((p) => p.ok), evaluated: 3 * k };
    };
    const readout = () => {
      const exact = st.mode === 'cot' ? st.p : st.mode === 'k' ? 1 - Math.pow(1 - st.p, st.k) : null;
      const bc = st.mode === 'beam' ? beamCurve(st.puz, st.delta)[st.B - 1] : null;
      const rate = mc ? `${nf(mc.rate * 100, 1)}% (${mc.ok}/${mc.n}, seed ${mc.seed})` : '—';
      r('out').innerHTML = stat(lastRun ? nfx(lastRun.evaluated, 0) : '—', 'simpul dievaluasi (run terakhir)', 'acc')
        + stat(lastRun ? (lastRun.ok ? 'berhasil ✓' : 'gagal ✗') : '—', `hasil run #${runNo}`)
        + stat(exact != null ? (exact > 0.9995 && exact < 1 ? nf(exact, 5) : nf(exact, 4)) : bc ? nf(bc.y, 4) + (st.delta > 0 ? ' (MC 200)' : '') : '—', exact != null ? 'peluang berhasil (eksak)' : `beam B = ${st.B}: tingkat berhasil`, 'cyan')
        + stat(rate, 'jalankan 200×: empiris')
        + stat(`${nfx(st.stats.total, 0)} · ${st.stats.leaves} solusi`, `pohon penuh · langkah pertama baik ${st.stats.good}/36`);
      if (!r('info').dataset.keep) r('info').innerHTML = `<h4>Cara membaca</h4><p class="small mb0">Akar (merah muda) di atas; 36 langkah pertama melingkar. <span style="color:var(--cyan)">Biru</span> = dikunjungi, <span style="color:var(--green)">hijau</span> = jalur ke 24, <span style="color:var(--red)">merah</span> = buntu, abu = dinilai buntu lalu dipangkas, titik kecil samar = opsi yang tidak diambil. Klik simpul untuk melihat ekspresinya, mis. (4−10)×(9−13).</p>`;
    };
    const compute = (rerun) => {
      const mode = segVal(c('mode')) || 'cot', puz = c('puz').value;
      st = { mode, puz, eps: +c('eps').value, k: +c('k').value, B: +c('B').value, delta: +c('delta').value };
      delete r('info').dataset.keep; setOut(c('eps'), nf(st.eps, 2)); setOut(c('delta'), nf(st.delta, 2));
      st.stats = G24.stats(nums()); st.p = G24.pCot(G24.start(nums()), st.eps);
      st.dfs0 = G24.dfs(nums(), false); st.dfsP = G24.dfs(nums(), true);
      show(r('w-eps'), mode !== 'beam'); show(r('w-k'), mode === 'k'); show(r('w-B'), mode === 'beam'); show(r('w-d'), mode === 'beam');
      if (rerun) { runNo++; lastRun = runOnce(1948 + runNo); mc = null; }
      sumP.redraw(); build3D(); readout();
    };
    c('run1').addEventListener('click', () => { runNo++; lastRun = runOnce(1948 + runNo); mc = null; build3D(); readout(); });
    c('run200').addEventListener('click', () => { const seed = 7000 + runNo; let ok = 0; for (let t = 0; t < 200; t++) ok += runOnce(seed + t).ok; mc = { ok, n: 200, rate: ok / 200, seed }; readout(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(true); }, 60));
    el.addEventListener('change', (e) => { if (e.target.type !== 'range') compute(true); });
    compute(true);
  });

  /* =====================================================================
     LAB 4 — Error Turun, Biaya Naik (aset nyata: reasoning-data → Aider Polyglot + system card)
     ===================================================================== */
  M25.gPerDoubling = (x0, y0, x1, y1) => (x1 / x0 < 1.1 ? null : (y1 - y0) / Math.log2(x1 / x0));
  const DEFAULT_SERIES = ['gpt-5', 'o3', 'gemini-2.5-flash', 'claude-sonnet-4', 'deepseek-v3.2'];
  VAI.lab('lab-error-vs-effort', (el) => {
    const { c, r } = kit(el), RD = VAI.assets['reasoning-data'];
    if (!RD) { r('out').innerHTML = '<p class="muted">Aset reasoning-data tidak dimuat.</p>'; return; }
    const SER = RD.aider.seri, theme0 = Plot.theme();
    const VCOL = { OpenAI: 'cyan', Anthropic: 'orange', Google: 'violet', DeepSeek: 'green' };
    const DASH = { 'gpt-5': null, o3: [6, 4], 'o3-mini': [2, 3], 'claude-3-7-sonnet': [2, 3], 'claude-sonnet-4': null, 'claude-opus-4': [6, 4], 'gemini-2.5-flash': null, 'gemini-2.5-pro': [6, 4], 'deepseek-v3.2': null };
    const box = r('series'); box.style.display = 'grid'; box.style.gridTemplateColumns = 'repeat(auto-fill, minmax(150px, 1fr))'; box.style.gap = '2px 10px';
    box.innerHTML = SER.map((s) => `<label class="toggle"><input type="checkbox" data-s="${s.id}"${DEFAULT_SERIES.includes(s.id) ? ' checked' : ''}> <span style="color:var(--${VCOL[s.vendor]})">●</span> ${esc(s.label)}</label>`).join('');
    let st = null, hover = null, hits = [];
    const xval = (t, x) => (x === 'usd' ? t.usd : x === 'detik' ? t.detik : t.tok_out);
    const yval = (t, y) => (y === 'err' ? 100 - t.lulus : t.lulus);
    const XL = { usd: 'USD per latihan (log)', detik: 'detik per latihan (log)', tok: 'token keluaran per latihan (log)' };
    const fx = (v, x) => (x === 'usd' ? usd(v) : x === 'detik' ? nfx(v, 1) + ' s' : nfx(v, 0) + ' tok');
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      hits = [];
      const vis = SER.filter((s) => st.on.has(s.id));
      const pts = []; vis.forEach((s) => s.titik.forEach((t) => { const xv = xval(t, st.x); if (xv != null) pts.push(xv); }));
      const legend = vis.map((s) => ({ label: s.label, color: theme[VCOL[s.vendor]], dash: DASH[s.id] || undefined }));
      const rows = legend.length ? Plot.legendRows(ctx, legend, w - 70, theme).length : 1;
      const a = Plot.area(w, h, { l: 50, r: 18, t: 14 + rows * 16 + 8, b: 40 });
      const lo = pts.length ? Math.min(...pts) / 1.5 : 0.001, hi = pts.length ? Math.max(...pts) * 1.6 : 1;
      const ys = []; vis.forEach((s) => s.titik.forEach((t) => { if (xval(t, st.x) != null) ys.push(yval(t, st.y)); }));
      const y0 = ys.length ? Math.max(0, Math.floor((Math.min(...ys) - 6) / 10) * 10) : 0, y1 = ys.length ? Math.min(100, Math.ceil((Math.max(...ys) + 6) / 10) * 10) : 100;
      const { sx, sy } = Plot.axes(ctx, a, { x: [lo, hi], y: [y0, y1], xlog: true, xlabel: XL[st.x], ylabel: st.y === 'err' ? 'error = 100 − lulus (%)' : 'lulus (%)', xfmt: st.x === 'usd' ? (v) => '$' + Plot.fmt(v) : undefined, theme });
      if (legend.length) Plot.legendWrap(ctx, legend, a.x0 + 4, 16, w - 70, theme);
      else Plot.text(ctx, 'centang minimal satu seri', a.x0 + 8, a.y0 + 20, { theme, size: 12 });
      vis.forEach((s) => {
        const col = theme[VCOL[s.vendor]], T = s.titik.filter((t) => xval(t, st.x) != null);
        Plot.line(ctx, T.map((t) => xval(t, st.x)), T.map((t) => yval(t, st.y)), sx, sy, { color: col, width: 2, dash: DASH[s.id] || null, clip: a });
        T.forEach((t, i) => {
          const px = sx(xval(t, st.x)), py = sy(yval(t, st.y)), prev = T[i - 1];
          const odd = prev && (xval(t, st.x) < xval(prev, st.x) || t.lulus < prev.lulus); // non-monoton: lebih banyak reasoning, biaya/waktu/token turun atau skor turun
          Plot.dot(ctx, px, py, hover && hover.t === t ? 6 : 4.2, col, hover && hover.t === t ? theme.ink : null);
          if (odd) { ctx.save(); ctx.strokeStyle = theme.orange; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(px, py, 8.5, 0, Math.PI * 2); ctx.stroke(); ctx.restore(); }
          if (w > 420 || i === T.length - 1) { ctx.save(); ctx.font = '500 10px ' + theme.font; const tw = ctx.measureText(t.level).width; ctx.restore(); const right = px + 6 + tw > a.x1; Plot.text(ctx, t.level, right ? px - 6 : px + 6, py - 6, { theme, size: 10, color: theme.muted, align: right ? 'right' : 'left' }); }
          hits.push({ px, py, t, s });
        });
      });
    }, { height: 360 });
    const scP = Plot.mount(r('sc'), ({ ctx, w, h, theme }) => {
      const S = RD.systemcard, narrow = w < 520;
      Plot.text(ctx, Plot.fitText(ctx, ['System card GPT-6.3 Astra §3.4: error terhadap waktu reasoning', 'System card Astra §3.4', 'System card Astra'], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const rowsDef = [
        { g: 'mengulang error yang dilaporkan', label: 'GPT-6.2 Sol · standar tertinggi', v: 4.3, col: theme.muted },
        { g: '', label: 'GPT-6.2 Astra · standar tertinggi', v: 3.5, col: theme.muted },
        { g: '', label: 'GPT-6.3 Astra · standar tertinggi', v: 3.4, col: theme.cyan },
        { g: '', label: 'GPT-6.3 Astra · persistent ≤ 24 jam', v: 2.1, col: theme.green },
        { g: 'faktualitas umum (≥ 1 error mayor)', label: 'GPT-6.3 Astra · standar tertinggi', v: null, col: theme.cyan },
        { g: '', label: 'GPT-6.3 Astra · persistent ≤ 24 jam', v: 2.5, col: theme.green },
      ];
      const lw = narrow ? Math.min(170, w * 0.46) : 230, x0 = 8 + lw, x1 = w - 64, mx = 5;
      let y = 30;
      rowsDef.forEach((rw) => {
        if (rw.g) { y += 6; Plot.text(ctx, rw.g, 8, y + 10, { theme, size: 11, weight: 650, color: theme.ink2 }); y += 16; }
        Plot.text(ctx, Plot.fitText(ctx, [rw.label, rw.label.replace('GPT-6.3 ', '').replace('GPT-6.2 ', '6.2 ').replace('standar tertinggi', 'standar').replace('persistent ≤ 24 jam', '≤ 24 jam')], lw - 10, { size: 11, theme }), x0 - 8, y + 12, { theme, size: 11, align: 'right', color: theme.ink2 });
        const bw = rw.v == null ? ((x1 - x0) * 2.9) / mx : ((x1 - x0) * rw.v) / mx;
        ctx.save();
        if (rw.v == null) { ctx.strokeStyle = rw.col; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.4; Plot.rrect(ctx, x0, y + 2, bw, 14, 3); ctx.stroke(); }
        else { ctx.fillStyle = rw.col; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x0, y + 2, bw, 14, 3); ctx.fill(); }
        ctx.restore();
        Plot.text(ctx, rw.v == null ? 'angka tidak dicetak' : nf(rw.v, 1) + '%', x0 + bw + 6, y + 13, { theme, size: 11, color: rw.v == null ? theme.muted : theme.ink });
        y += 21;
      });
      Plot.text(ctx, Plot.fitText(ctx, ['1.000 percakapan terpilih (229 lama + 771 baru); grader otomatis; bukan tingkat error trafik. Dua titik per seri.', '1.000 percakapan terpilih; dua titik per seri.'], w - 16, { size: 10.5, theme }), 8, y + 14, { theme, size: 10.5, color: theme.muted });
      void S;
    }, { height: 228 });
    const gTable = (vis) => {
      const rows = [];
      vis.forEach((s) => { const T = s.titik.filter((t) => xval(t, st.x) != null); for (let i = 1; i < T.length; i++) { const a = T[i - 1], b = T[i], g = M25.gPerDoubling(xval(a, st.x), a.lulus, xval(b, st.x), b.lulus); rows.push(`<tr><td>${esc(s.label)}</td><td>${esc(a.level)} → ${esc(b.level)}</td><td>${(b.lulus - a.lulus >= 0 ? '+' : '−') + nf(Math.abs(b.lulus - a.lulus), 1)}</td><td>${nfx(xval(b, st.x) / xval(a, st.x), 2)}×</td><td><b>${g == null ? '—' : nf(g, 1)}</b></td></tr>`); } });
      return `<h4>Poin lulus per penggandaan ${st.x === 'usd' ? 'biaya' : st.x === 'detik' ? 'waktu' : 'token'}</h4><div class="table-wrap"><table class="small"><thead><tr><th>Seri</th><th>Langkah</th><th>Δ lulus</th><th>× ${st.x === 'usd' ? 'biaya' : st.x === 'detik' ? 'waktu' : 'token'}</th><th>g</th></tr></thead><tbody>${rows.join('') || '<tr><td colspan="5">—</td></tr>'}</tbody></table></div><p class="small muted mb0">g = Δ lulus ÷ log₂(rasio). "—" bila rasio &lt; 1,1 (tidak stabil, termasuk bila reasoning lebih banyak justru lebih murah).</p>`;
    };
    const pointInfo = (hit) => { const t = hit.t; r('info').innerHTML = `<h4>${esc(hit.s.label)} · ${esc(t.level)}</h4><table class="small"><tr><td>model (label Aider)</td><td><code>${esc(t.model)}</code></td></tr><tr><td>lulus · percobaan 1</td><td>${nf(t.lulus, 1)}% · ${nf(t.lulus1, 1)}%</td></tr><tr><td>biaya per latihan</td><td>${usd(t.usd)}</td></tr><tr><td>waktu per latihan</td><td>${nfx(t.detik, 1)} s</td></tr><tr><td>token keluaran / masukan</td><td>${t.tok_out == null ? 'tidak dicatat' : nfx(t.tok_out, 0) + ' / ' + nfx(t.tok_in, 0)}</td></tr><tr><td>tanggal run</td><td>${esc(t.tanggal)}</td></tr></table><p class="small muted mb0"><code>${esc(t.perintah)}</code>${t.catatan ? '<br>' + esc(t.catatan) : ''}</p>`; };
    const compute = () => {
      const on = new Set(Array.from(box.querySelectorAll('input[data-s]')).filter((i) => i.checked).map((i) => i.dataset.s));
      st = { x: segVal(c('x')) || 'usd', y: segVal(c('y')) || 'err', on };
      plot.redraw(); scP.redraw();
      const vis = SER.filter((s) => on.has(s.id));
      r('gtab').innerHTML = gTable(vis);
      if (!hover) r('info').innerHTML = '<h4>Rincian run</h4><p class="small muted mb0">Arahkan kursor atau ketuk sebuah titik untuk melihat label model Aider, lulus percobaan pertama, biaya, waktu, token, tanggal run, dan perintah aslinya. Cincin oranye menandai langkah non-monoton.</p>';
      const g5 = SER.find((s) => s.id === 'gpt-5').titik, o3 = SER.find((s) => s.id === 'o3').titik;
      const gA = M25.gPerDoubling(xval(g5[0], st.x), g5[0].lulus, xval(g5[1], st.x), g5[1].lulus), gB = M25.gPerDoubling(xval(g5[1], st.x), g5[1].lulus, xval(g5[2], st.x), g5[2].lulus);
      const gP = st.x === 'tok' ? null : M25.gPerDoubling(xval(o3[1], st.x), o3[1].lulus, xval(o3[2], st.x), o3[2].lulus);
      r('out').innerHTML = stat(gA == null ? '—' : nf(gA, 1), 'GPT-5 low → medium (poin/penggandaan)', 'acc') + stat(gB == null ? '—' : nf(gB, 1), 'GPT-5 medium → high', 'acc')
        + stat(gP == null ? '—' : nf(gP, 1), 'o3 high → o3-pro high') + stat(`${nf(g5[2].tok_out / g5[0].tok_out, 1)}×`, 'token keluaran GPT-5 high ÷ low')
        + stat('3,4% → 2,1%', 'Astra: standar tertinggi → ≤ 24 jam', 'cyan');
    };
    const near = (e) => { const p = plot.pos(e); let best = null, bd = 14; hits.forEach((hh) => { const d = Math.hypot(hh.px - p.x, hh.py - p.y); if (d < bd) { bd = d; best = hh; } }); return best; };
    r('plot').addEventListener('mousemove', (e) => { const hh = near(e); if ((hh && hh.t) !== (hover && hover.t)) { hover = hh; if (hh) pointInfo(hh); else compute(); plot.redraw(); } });
    r('plot').addEventListener('mouseleave', () => { if (hover) { hover = null; compute(); } });
    r('plot').addEventListener('click', (e) => { const hh = near(e); if (hh) { hover = hh; pointInfo(hh); plot.redraw(); } });
    const S = (id) => SER.find((s) => s.id === id).titik;
    const g5 = S('gpt-5'), op = S('claude-opus-4'), o3 = S('o3');
    r('notice').innerHTML = [
      `Default (biaya per latihan, error): GPT-5 turun dari ${nf(100 - g5[0].lulus, 1)}% (low, ${usd(g5[0].usd)}) ke ${nf(100 - g5[1].lulus, 1)}% (medium, ${usd(g5[1].usd)}), lalu hanya ke ${nf(100 - g5[2].lulus, 1)}% (high, ${usd(g5[2].usd)}). Readout: 7,0 lalu 1,8 poin per penggandaan biaya.`,
      `Lihat seri o3: dari o3 (high) ke o3-pro (high) error turun ${nf(o3[2].lulus - o3[1].lulus, 1)} poin dengan biaya per latihan ${nfx(o3[2].usd / o3[1].usd, 1)}× (g = 1,3).`,
      `Centang Claude Opus 4: dengan 32k thinking biaya per latihan malah turun (${usd(op[0].usd)} → ${usd(op[1].usd)}, cincin oranye) dan lulus naik ${nf(op[0].lulus, 1)}% → ${nf(op[1].lulus, 1)}%. Lulus percobaan pertama juga naik (${nf(op[0].lulus1, 1)}% → ${nf(op[1].lulus1, 1)}%), sehingga percobaan kedua lebih jarang dibutuhkan (dugaan; Aider tidak menjelaskan).`,
      `Ganti sumbu x ke "token/tugas": GPT-5 high memakai ${nfx(g5[2].tok_out, 0)} token keluaran per latihan, ${nf(g5[2].tok_out / g5[0].tok_out, 1)}× effort low. Seri tanpa data token (o3-mini, Claude 3.7 Sonnet) hilang dari grafik. Perhatikan o3-pro high: token keluarannya lebih sedikit daripada o3 high (${nfx(o3[2].tok_out, 0)} vs ${nfx(o3[1].tok_out, 0)}) padahal biayanya ${nfx(o3[2].usd / o3[1].usd, 1)}×, jadi biaya per token-nya jauh lebih tinggi.`,
      `Panel bawah: system card GPT-6.3 Astra hanya memberi dua titik per seri (3,4% pada setelan standar tertinggi, 2,1% bila diberi waktu sampai 24 jam). Jangan membayangkan kurva di antaranya.`,
    ].map((t) => `<li>${t}</li>`).join('');
    el.addEventListener('change', () => { hover = null; compute(); });
    compute();
    void theme0;
  });

  /* =====================================================================
     LAB 5 — Ekonomi Token Thinking: biaya per tugas, cache, loop agen, tarif konteks panjang
     ===================================================================== */
  /** biaya satu panggilan (USD). row: baris harga (in/cache/out per 1M, ambang, long). Tarif long berlaku untuk SEMUA token bila input melewati ambang. */
  M25.cost = (row, nin, ncache, think, ans) => {
    const long = !!(row.ambang != null && row.long && (row.ambang_inklusif ? nin >= row.ambang : nin > row.ambang));
    const pin = long ? row.long.p_in : row.in, pc = long ? row.long.p_cache : row.cache, pout = long ? row.long.p_out : row.out;
    const nc = Math.min(Math.max(0, ncache), nin);
    const parts = { input: ((nin - nc) * pin) / 1e6, cache: (nc * pc) / 1e6, think: (think * pout) / 1e6, ans: (ans * pout) / 1e6 };
    return Object.assign(parts, { total: parts.input + parts.cache + parts.think + parts.ans, long });
  };
  /** loop agen: panggilan ke-i (0-based) membawa konteks k0 + inc·i; panggilan pertama tanpa cache */
  M25.loop = (row, m, think, ans, frac, k0 = 20000, inc = 6000) => {
    const calls = []; let total = 0, anyLong = false;
    for (let i = 0; i < m; i++) { const ctxTok = k0 + inc * i, cc = M25.cost(row, ctxTok, i === 0 ? 0 : frac * ctxTok, think, ans); calls.push(cc); total += cc.total; anyLong = anyLong || cc.long; }
    return { calls, total, anyLong };
  };
  VAI.lab('lab-ekonomi-thinking', (el) => {
    const { c, r } = kit(el), RD = VAI.assets['reasoning-data'];
    if (!RD) { r('out').innerHTML = '<p class="muted">Aset reasoning-data tidak dimuat.</p>'; return; }
    const ROWS = RD.harga.baris, PRESET = RD.harga.preset_effort_ilustratif, LV = ['low', 'medium', 'high', 'xhigh', 'max'];
    c('model').innerHTML = ROWS.map((b, i) => `<option value="${i}"${b.id === 'gpt-6.3-astra' ? ' selected' : ''}>${esc(b.nama)} · $${nfx(b.in, 3)} / $${nfx(b.out, 2)}</option>`).join('');
    let st = null;
    const SHORT = (b, narrow) => { const s = b.nama.replace('DeepSeek V4.1 Flash (deepseek-flash)', 'DS Flash').replace('DeepSeek V4 Pro', 'DS V4 Pro').replace(' · ', ' ').replace('Claude ', ''); return narrow ? s.replace('DS V4 Pro', 'DS Pro').replace('off-peak', 'off').replace('Gemini ', 'Gem. ') : s; };
    const COLS = (t) => ({ input: t.cyan, cache: t.violet, think: t.orange, ans: t.green });
    const barsP = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const K = COLS(theme), legend = [{ label: 'input', color: K.input, mark: 'box' }, { label: 'input ter-cache', color: K.cache, mark: 'box' }, { label: 'thinking', color: K.think, mark: 'box' }, { label: 'jawaban', color: K.ans, mark: 'box' }];
      const rows = Plot.legendRows(ctx, legend, w - 70, theme).length;
      const a = Plot.area(w, h, { l: 58, r: 14, t: 14 + rows * 16 + 8, b: 40 });
      const data = st.loop ? st.loopRes.calls.map((cc, i) => ({ label: String(i + 1), parts: cc })) : LV.map((lv) => ({ label: lv, parts: M25.cost(st.row, st.nin, st.cache * st.nin, PRESET[lv], st.ans) }));
      const mx = Math.max(...data.map((d) => d.parts.total)) * 1.12 || 1;
      const { sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, mx], xticks: [], yfmt: (v) => '$' + Plot.fmt(v), xlabel: st.loop ? 'panggilan ke-i dalam loop agen' : 'preset thinking (ilustratif)', ylabel: 'USD', theme });
      Plot.legendWrap(ctx, legend, a.x0 + 4, 16, w - 70, theme);
      const n = data.length, bw = a.w / n, gap = Math.min(18, bw * 0.25);
      data.forEach((d, i) => {
        let y = a.y1; const x = a.x0 + i * bw + gap / 2, ww = bw - gap;
        ['input', 'cache', 'think', 'ans'].forEach((k) => { const hh = a.y1 - sy(d.parts[k]); if (hh <= 0) return; ctx.fillStyle = K[k]; ctx.globalAlpha = !st.loop && d.label === st.effSel ? 0.95 : 0.7; ctx.fillRect(x, y - hh, ww, hh); y -= hh; });
        ctx.globalAlpha = 1;
        if (!st.loop || n <= 12 || (i + 1) % Math.ceil(n / 10) === 0) Plot.text(ctx, d.label, x + ww / 2, a.y1 + 15, { theme, size: 11, align: 'center', mono: true, color: !st.loop && d.label === st.effSel ? theme.ink : theme.muted });
        if (!st.loop) Plot.text(ctx, usd(d.parts.total), x + ww / 2, y - 5, { theme, size: 10.5, align: 'center', color: theme.ink2 });
      });
    }, { height: 280 });
    const cmpP = Plot.mount(r('cmp'), ({ ctx, w, theme }) => {
      if (!st) return;
      Plot.text(ctx, Plot.fitText(ctx, [st.loop ? `total loop ${st.m} panggilan per model (setelan sama)` : 'biaya per tugas per model (setelan sama)', 'per model'], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const items = ROWS.map((b, i) => ({ i, b, v: st.loop ? M25.loop(b, st.m, st.think, st.ans, st.cache).total : M25.cost(b, st.nin, st.cache * st.nin, st.think, st.ans).total })).sort((x, y) => x.v - y.v);
      const lw = w < 460 ? 132 : 170;
      Plot.hbars(ctx, { x0: 0, x1: w - 8, y0: 28, y1: 28 + items.length * 20 }, items.map((it) => ({ label: SHORT(it.b, w < 460), value: it.v, color: it.i === st.mi ? theme.accent : theme.violet })), { labelW: lw, rowH: 16, gap: 4, fmt: (v) => usd(v), theme, highlight: items.findIndex((it) => it.i === st.mi) });
    }, { height: 28 + ROWS.length * 20 + 10 });
    const compute = (src) => {
      const mi = +c('model').value, row = ROWS[mi], loop = c('loop').checked;
      if (src === 'eff') { c('think').value = PRESET[segVal(c('eff'))]; VAI.refreshControls(el); }
      const think = +c('think').value, effSel = LV.find((lv) => PRESET[lv] === think) || null;
      el.querySelectorAll('[data-c=eff] button').forEach((b) => { const on = b.dataset.value === effSel; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); });
      st = { mi, row, loop, think, effSel, nin: +c('nin').value, cache: +c('cache').value, ans: +c('ans').value, m: +c('m').value };
      setOut(c('think'), nfx(think, 0)); setOut(c('nin'), nfx(st.nin, 0)); setOut(c('cache'), nf(st.cache, 2)); setOut(c('ans'), nfx(st.ans, 0));
      show(r('w-m'), loop); show(c('nin').closest('.ctrl'), !loop);
      if (loop) st.loopRes = M25.loop(row, st.m, think, st.ans, st.cache);
      barsP.redraw(); cmpP.redraw();
      if (loop) {
        const L0 = M25.loop(row, st.m, think, st.ans, 0), Lc = st.loopRes, inShare = Lc.calls.reduce((s, cc) => s + cc.input + cc.cache, 0) / Lc.total;
        r('out').innerHTML = stat(usd(L0.total), `total ${st.m} panggilan tanpa cache`, 'acc') + stat(usd(Lc.total), `dengan ${nf(st.cache * 100, 0)}% input ter-cache`, 'cyan')
          + stat(L0.total > 0 ? nf((1 - Lc.total / L0.total) * 100, 1) + '%' : '—', 'hemat karena cache') + stat(nf(inShare * 100, 1) + '%', 'porsi input (dengan cache)')
          + stat(nfx(20000 + 6000 * (st.m - 1), 0), 'konteks panggilan terakhir (token)') + (Lc.anyLong ? stat('ya', 'tarif konteks panjang terpakai', 'warn') : '');
      } else {
        const cc = M25.cost(row, st.nin, st.cache * st.nin, think, st.ans), lo = M25.cost(row, st.nin, st.cache * st.nin, PRESET.low, st.ans), hi = M25.cost(row, st.nin, st.cache * st.nin, PRESET.max, st.ans);
        r('out').innerHTML = stat(usd(cc.total), 'biaya per tugas', 'acc') + stat(cc.total > 0 ? nf((cc.think / cc.total) * 100, 1) + '%' : '—', 'porsi thinking', 'cyan')
          + stat(usd(cc.total * 1000), 'per 1.000 tugas') + stat(nfx(hi.total / lo.total, 1) + '×', 'biaya preset max ÷ low')
          + (cc.long ? stat('tarif long', `input > ambang ${nfx(row.ambang, 0)} token`, 'warn') : stat(`$${nfx(row.in, 3)} · $${nfx(row.cache, 3)} · $${nfx(row.out, 2)}`, 'harga in · cache · out per 1M'));
      }
    };
    c('eff').addEventListener('change', () => compute('eff'));
    el.addEventListener('input', VAI.debounce(() => compute(), 16));
    el.addEventListener('change', (e) => { if (!e.target.closest('[data-c=eff]')) compute(); });
    compute();
  });

  /* ---------- selftest: nilai acuan dari riset R25 §7 dan skrip code/ (Python), bukan dari kode lab ini ---------- */
  M25.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: got != null && exp != null ? Math.abs(got - exp) <= tol : got === exp });
    const out = [];
    // lab-scratchpad: Wilson (R25 §7.5) + integritas aset
    const w = (k, n) => SIM.ci.wilson(k, n);
    out.push(row('lab-scratchpad', 'Wilson 29/30 batas bawah (R25: 0,8333)', w(29, 30).lo, 0.8333, 1e-4), row('lab-scratchpad', 'Wilson 29/30 batas atas (0,9941)', w(29, 30).hi, 0.9941, 1e-4),
      row('lab-scratchpad', 'Wilson 3/30 [0,0346; 0,2562] batas atas', w(3, 30).hi, 0.2562, 1e-4), row('lab-scratchpad', 'Wilson 0/30 batas atas (0,1135)', w(0, 30).hi, 0.1135, 1e-4),
      row('lab-scratchpad', 'aset: langsung 2 digit benar = 29', M25.cell('direct', 2).benar, 29, 0), row('lab-scratchpad', 'aset: coretan 4 digit benar = 0', M25.cell('state', 4).benar, 0, 0),
      row('lab-scratchpad', 'aset: wilson95 sel 10/30 = [0,1923; 0,5122] (atas)', M25.cell('direct', 8).wilson95[1], 0.5122, 1e-4), row('lab-scratchpad', 'q² dengan q terukur 0,0833', Math.pow(M25.cell('state', 2).akurasi_langkah_coretan, 2), 0.00694, 1e-5));
    // lab-self-consistency: R25 §7.2
    out.push(row('lab-self-consistency', 'P_maj(5; 0,6) = 0,68256', M25.voteAcc(5, 0.6, 0), 0.68256, 1e-6), row('lab-self-consistency', 'P_maj(15; 0,6) = 0,786897', M25.voteAcc(15, 0.6, 0), 0.786897, 1e-6),
      row('lab-self-consistency', 'P_maj(41; 0,6) = 0,903483', M25.voteAcc(41, 0.6, 0), 0.903483, 1e-6), row('lab-self-consistency', 'P_maj(15; 0,4) = 0,213103', M25.voteAcc(15, 0.4, 0), 0.213103, 1e-6),
      row('lab-self-consistency', 'n = 4 genap, seri ½: 0,648', M25.voteAcc(4, 0.6, 0), 0.648, 1e-6), row('lab-self-consistency', 'beta-binomial n15 p.6 ρ.3 = 0,636142', M25.voteAcc(15, 0.6, 0.3), 0.636142, 1e-6),
      row('lab-self-consistency', 'campuran n15 p.6 ρ.3 = 0,730828', M25.voteMix(15, 0.6, 0.3), 0.730828, 1e-6), row('lab-self-consistency', 'beta-binomial n15 ρ.9 = 0,600389', M25.voteAcc(15, 0.6, 0.9), 0.600389, 1e-6),
      row('lab-self-consistency', 'beta-binomial n101 p.55 ρ.2 = 0,586607', M25.voteAcc(101, 0.55, 0.2), 0.586607, 1e-6), row('lab-self-consistency', 'campuran n101 p.55 ρ.2 = 0,785004', M25.voteMix(101, 0.55, 0.2), 0.785004, 1e-6),
      row('lab-self-consistency', 'plafon p.6 ρ.3 (n = 1001) = 0,643153', M25.voteAcc(1001, 0.6, 0.3), 0.643153, 1e-6), row('lab-self-consistency', 'biaya 15 × 2.000 × $40/1M = $1,20', (15 * 2000 * 40) / 1e6, 1.2, 1e-12));
    // lab-pohon-penalaran-3d: R25 §7.3
    const s1 = G24.stats([4, 9, 10, 13]), s116 = G24.stats([1, 1, 4, 6]), s1111 = G24.stats([1, 1, 1, 1]);
    const rng0 = mulberry32(1);
    out.push(row('lab-pohon-penalaran-3d', '[4,9,10,13] simpul level 3 = 3.880', s1.sizes[3], 3880, 0), row('lab-pohon-penalaran-3d', '[4,9,10,13] total simpul = 4.565', s1.total, 4565, 0),
      row('lab-pohon-penalaran-3d', '[4,9,10,13] daun solusi = 9', s1.leaves, 9, 0), row('lab-pohon-penalaran-3d', '[4,9,10,13] langkah pertama baik = 7', s1.good, 7, 0),
      row('lab-pohon-penalaran-3d', '[1,1,4,6] total = 4.513, daun solusi 170', s116.total * 1000 + s116.leaves, 4513170, 0), row('lab-pohon-penalaran-3d', '[1,1,1,1] tanpa solusi (total 4.141)', s1111.solvable ? -1 : s1111.total, 4141, 0),
      row('lab-pohon-penalaran-3d', 'P_CoT [4,9,10,13] ε = 0,3: 0,410312', G24.pCot(G24.start([4, 9, 10, 13]), 0.3), 0.410312, 1e-6), row('lab-pohon-penalaran-3d', 'P_CoT [1,1,4,6] ε = 0,3: 0,560617', G24.pCot(G24.start([1, 1, 4, 6]), 0.3), 0.560617, 1e-6),
      row('lab-pohon-penalaran-3d', 'P_CoT [4,9,10,13] ε = 1 (acak murni): 0,002315', G24.pCot(G24.start([4, 9, 10, 13]), 1), 0.002315, 1e-6), row('lab-pohon-penalaran-3d', 'k = 5: 1 − (1 − P)⁵ = 0,928697', 1 - Math.pow(1 - G24.pCot(G24.start([4, 9, 10, 13]), 0.3), 5), 0.928697, 1e-6),
      row('lab-pohon-penalaran-3d', 'beam B = 1, δ = 0: 60 evaluasi', G24.beam([4, 9, 10, 13], 1, 0, rng0).evaluated, 60, 0), row('lab-pohon-penalaran-3d', 'beam B = 3, δ = 0: 108 evaluasi', G24.beam([4, 9, 10, 13], 3, 0, rng0).evaluated, 108, 0),
      row('lab-pohon-penalaran-3d', 'beam [1,1,4,6] B = 1: 58; B = 3: 104', G24.beam([1, 1, 4, 6], 1, 0, rng0).evaluated * 1000 + G24.beam([1, 1, 4, 6], 3, 0, rng0).evaluated, 58104, 0), row('lab-pohon-penalaran-3d', 'beam [1,1,1,1]: 36 evaluasi lalu gagal', G24.beam([1, 1, 1, 1], 3, 0, rng0).ok ? -1 : G24.beam([1, 1, 1, 1], 3, 0, rng0).evaluated, 36, 0),
      row('lab-pohon-penalaran-3d', 'DFS tanpa penilai [4,9,10,13]: 985 simpul', G24.dfs([4, 9, 10, 13], false).visited, 985, 0), row('lab-pohon-penalaran-3d', 'DFS + penilai eksak: 26 anak dievaluasi', G24.dfs([4, 9, 10, 13], true).evaluated, 26, 0));
    // lab-error-vs-effort: g dari code/buat_aset.py (Python) + data system card
    const RD = VAI.assets['reasoning-data'], S = (id) => RD.aider.seri.find((s) => s.id === id).titik, gd = (T, i) => M25.gPerDoubling(T[i - 1].usd, T[i - 1].lulus, T[i].usd, T[i].lulus);
    out.push(row('lab-error-vs-effort', 'GPT-5 low → medium: g = 7,0077', gd(S('gpt-5'), 1), 7.0077, 1e-3), row('lab-error-vs-effort', 'GPT-5 medium → high: g = 1,8132', gd(S('gpt-5'), 2), 1.8132, 1e-3),
      row('lab-error-vs-effort', 'o3 high → o3-pro high: g = 1,2925', gd(S('o3'), 2), 1.2925, 1e-3), row('lab-error-vs-effort', 'Gemini 2.5 Flash 0 → 24k thinking: g = 3,8080', gd(S('gemini-2.5-flash'), 1), 3.808, 1e-3),
      row('lab-error-vs-effort', 'Claude Opus 4: rasio biaya < 1,1 → "—"', gd(S('claude-opus-4'), 1), null, 0), row('lab-error-vs-effort', 'GPT-5 high: 11.659,7 token keluaran per latihan', S('gpt-5')[2].tok_out, 11659.7, 0.05),
      row('lab-error-vs-effort', 'system card: Astra persistent 24 jam = 2,1%', RD.systemcard.seri[0].persistent_24j, 2.1, 1e-9));
    // lab-ekonomi-thinking: R25 §7.4
    const R = (id) => RD.harga.baris.find((b) => b.id === id), astra = R('gpt-6.3-astra');
    out.push(row('lab-ekonomi-thinking', 'contoh resmi Anthropic (Opus 5.5 $4/$20): $0,078', M25.cost({ in: 4, cache: 0.4, out: 20, ambang: null }, 2000, 0, 3000, 500).total, 0.078, 1e-9),
      row('lab-ekonomi-thinking', 'Astra low 2.000: $0,14', M25.cost(astra, 5000, 0, 2000, 500).total, 0.14, 1e-9), row('lab-ekonomi-thinking', 'Astra max 60.000: $2,46', M25.cost(astra, 5000, 0, 60000, 500).total, 2.46, 1e-9),
      row('lab-ekonomi-thinking', 'Astra max, 4.000 input ter-cache: $2,4296', M25.cost(astra, 5000, 4000, 60000, 500).total, 2.4296, 1e-9), row('lab-ekonomi-thinking', 'Opus 5.6 high 15.000: $0,33', M25.cost(R('claude-opus-5-6'), 5000, 0, 15000, 500).total, 0.33, 1e-9),
      row('lab-ekonomi-thinking', 'GPT-6 Luna max: $0,03075', M25.cost(R('gpt-6-luna'), 5000, 0, 60000, 500).total, 0.03075, 1e-9), row('lab-ekonomi-thinking', 'deepseek-flash off-peak high: $0,01005', M25.cost(R('deepseek-flash-offpeak'), 5000, 0, 15000, 500).total, 0.01005, 1e-9),
      row('lab-ekonomi-thinking', 'loop Astra 30 panggilan tanpa cache: $29,64', M25.loop(astra, 30, 3000, 300, 0).total, 29.64, 1e-9), row('lab-ekonomi-thinking', 'loop Astra, 90% input ter-cache: $7,8204', M25.loop(astra, 30, 3000, 300, 0.9).total, 7.8204, 1e-9));
    return out;
  };
})();
