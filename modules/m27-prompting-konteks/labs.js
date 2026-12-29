/* =========================================================================
   M27 · Prompting & Context Engineering — lab interaktif
   hero-m27 · lab-sensitivitas-prompt · lab-anggaran-konteks · lab-posisi-konteks-3d · lab-prompt-caching · lab-compaction
   Sumber angka: dihitung di browser (anggaran, biaya cache, simulator compaction, tokenisasi o200k lewat TXT.tok),
   aset nyata (assets/models/sensitivitas-prompt.js = inferensi CPU praterhitung; assets/models/posisi-konteks-data.js =
   tabel paper yang dikutip), dan snapshot harga/batas bertanggal 24 Des 2026 (sidecar research/data/R27-...json).
   Vektor uji: riset R27 §7 dan skrip modules/m27-prompting-konteks/code/*.py.
   ========================================================================= */
(function () {
  'use strict';
  const M27 = (VAI.m27 = VAI.m27 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 0) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const nfx = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const pct = (v, d = 1) => nf(v * 100 + (v >= 0 ? 1e-9 : -1e-9), d) + '%'; // epsilon: hindari 0,0185·100 = 1,8499…
  /** USD: ≥ 100 tanpa desimal, ≥ 1 dua desimal, < 1 empat angka penting (0,80 · 0,02475 · 0,109). */
  const usd = (v) => { if (!isFinite(v)) return '—'; const a = Math.abs(v); if (a >= 100) return '$' + nf(v, 0); if (a >= 1) return '$' + nf(v, 2); if (a === 0) return '$0'; return '$' + Number(v.toPrecision(4)).toLocaleString('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: 8 }); };
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const sgn = (d) => (d > 0 ? '+' : d < 0 ? '−' : '') + Math.abs(d); // selisih bertanda dengan tanda minus U+2212
  const showBy = (el, value) => el.querySelectorAll('[data-show]').forEach((n) => show(n, n.dataset.show.split(' ').includes(value)));
  const setSeg = (seg, value) => { if (!seg) return; seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === value; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = value; };

  /* ---------------- snapshot batas konteks & tarif (sidecar R27 batas_konteks, 24 Des 2026) ---------------- */
  const BUDGET_MODELS = {
    opus: { name: 'Claude Opus 5.6', short: 'Opus 5.6', window: 1000000, maxIn: null, maxOut: 128000, longThr: null, toolSys: 285, anthropic: true, pIn: 4, pOut: 20 },
    haiku: { name: 'Claude Haiku 5.5', short: 'Haiku 5.5', window: 1000000, maxIn: null, maxOut: 128000, longThr: 100000, toolSys: 286, anthropic: true, pIn: 0.1, pOut: 0.5, pInL: 0.5, pOutL: 2.5 },
    astra: { name: 'GPT-6.3 Astra', short: 'Astra', window: 1050000, maxIn: 922000, maxOut: 128000, longThr: 272000, toolSys: 0, pIn: 8, pOut: 40, pInL: 16, pOutL: 60 },
    carbon: { name: 'Gemini Carbon', short: 'Carbon', window: 1048576, maxIn: null, maxOut: 65536, longThr: null, toolSys: 0, pIn: 4, pOut: 20 },
    qwen: { name: 'Qwen2.5-0.5B (lokal)', short: 'Qwen2.5-0.5B', window: 32768, local: true },
    s260: { name: 'stories260K (kursus)', short: 'stories260K', window: 512, local: true },
  };
  const BUDGET_PRESETS = {
    agent: { sys: 3000, nt: 58, tpt: 948, bash: true, editor: true, turns: 30, tpturn: 3250, docs: 0, think: 32000, out: 8000 },
    chat: { sys: 2000, nt: 10, tpt: 500, bash: false, editor: false, turns: 20, tpturn: 1500, docs: 60000, think: 0, out: 4000 },
    lokal: { sys: 1000, nt: 10, tpt: 500, bash: false, editor: false, turns: 10, tpturn: 1500, docs: 0, think: 0, out: 1000 },
    mini: { sys: 100, nt: 0, tpt: 500, bash: false, editor: false, turns: 0, tpturn: 100, docs: 300, think: 0, out: 112 },
  };
  /** Anggaran satu permintaan (R27 §7.1). s = {sys, nt, tpt, bash, editor, turns, tpturn, docs, think, out}. */
  M27.budget = (mk, s) => {
    const m = BUDGET_MODELS[mk], builtin = m.anthropic ? (s.bash ? 325 : 0) + (s.editor ? 974 : 0) : 0;
    const tools = s.nt > 0 || builtin > 0 ? (m.toolSys || 0) + builtin + s.nt * s.tpt : 0, hist = s.turns * s.tpturn;
    const input = s.sys + tools + hist + s.docs, used = input + s.think + s.out, free = m.window - used, warn = [];
    if (m.maxIn && input > m.maxIn) warn.push('input');
    if (used > m.window) warn.push('window');
    if (m.longThr && input > m.longThr) warn.push('long');
    if (m.maxOut && s.think + s.out > m.maxOut) warn.push('out');
    let cost = null;
    if (m.pIn != null) { const L = m.longThr && input > m.longThr; cost = (input * (L ? m.pInL : m.pIn) + (s.think + s.out) * (L ? m.pOutL : m.pOut)) / 1e6; }
    return { tools, hist, input, used, free, warn, cost, builtin, window: m.window };
  };

  /* ---------------- snapshot harga cache (sidecar R27 harga_cache, 24 Des 2026) ---------------- */
  const TTL_A = [['a', '5 menit', 5, 1.25], ['b', '1 jam', 60, 2]], TTL_O = [['a', '30 menit', 30, 1.25], ['b', '12 jam', 720, 2.5]];
  const CACHE_MODELS = {
    opus: { name: 'Claude Opus 5.6', pIn: 4, pOut: 20, c: 0.05, ttl: TTL_A, min: 512, rule: 'Anthropic: opt-in <code>cache_control</code>, maks. 4 breakpoint; minimum 512 token; TTL 5 menit disegarkan tiap dipakai, atau 1 jam.' },
    fable: { name: 'Claude Fable 5.2', pIn: 8, pOut: 40, c: 0.025, ttl: TTL_A, min: 512, rule: 'Anthropic: baca 0,025× khusus Fable/Mythos 5.1–5.2; tulis 1,25× (5 menit) / 2× (1 jam); minimum 512 token.' },
    sonnet: { name: 'Claude Sonnet 5.6', pIn: 2, pOut: 10, c: 0.05, ttl: TTL_A, min: 512, rule: 'Anthropic: baca 0,05× (Opus/Sonnet 5.5–5.6); tulis 1,25× / 2×; minimum 512 token.' },
    haiku: { name: 'Claude Haiku 5.5', pIn: 0.1, pOut: 0.5, c: 0.1, ttl: TTL_A, min: 512, long: { thr: 100000, pIn: 0.5, pOut: 2.5 }, rule: 'Anthropic: baca 0,1×; prompt &gt; 100.000 token (termasuk cache) memakai tarif $0,50/$2,50.' },
    astra: { name: 'GPT-6.3 Astra', pIn: 8, pOut: 40, c: 0.05, ttl: TTL_O, min: 1024, long: { thr: 272000, pIn: 16, pOut: 60 }, rule: 'OpenAI GPT-5.6+: implisit atau eksplisit; minimum 1.024 token; TTL minimal 30 menit (tulis 1,25×) atau 12 jam (2,5×).' },
    luna: { name: 'GPT-6 Luna', pIn: 0.1, pOut: 0.5, c: 0.1, ttl: TTL_O, min: 1024, rule: 'OpenAI GPT-5.6+: baca 0,1×; minimum 1.024 token; TTL 30 menit / 12 jam.' },
    carbon: { name: 'Gemini Carbon', pIn: 4, pOut: 20, c: 0.05, ttl: [['a', 'implisit (best-effort)', 5, 1]], min: 4096, rule: 'Gemini 4: implisit saja, minimum 4.096 token, tanpa biaya tulis sampai 11 Jan 2027 (sesudahnya 1,25×). Hit diasumsikan bila jeda ≤ 5 menit (best-effort, tanpa jaminan).' },
    dsflash: { name: 'deepseek-flash (off-peak)', pIn: 0.15, pOut: 0.6, c: 0.02, ttl: [['a', 'otomatis', 60, 1]], min: 0, rule: 'DeepSeek: cache disk otomatis tanpa tarif tulis (data R25). Dibersihkan "within a few hours to a few days"; lab mengasumsikan hit bila jeda ≤ 60 menit.' },
  };
  /** Simulasi n permintaan tiap `gap` menit (R27 §7.3). Sufiks q, keluaran o; harga per 1 juta token. */
  M27.cacheSim = (mk, ttlKey, P, n, gap, q = 500, o = 800) => {
    const m = CACHE_MODELS[mk], t = m.ttl.find((x) => x[0] === ttlKey) || m.ttl[0];
    const L = !!(m.long && P + q > m.long.thr), pIn = L ? m.long.pIn : m.pIn, pOut = L ? m.long.pOut : m.pOut;
    const w = t[3], ttlMin = t[2], on = P > 0 && P >= m.min;
    let tanpa = 0, dengan = 0, writes = 0, reads = 0;
    const cumT = [], cumD = [], ev = [];
    for (let i = 1; i <= n; i++) {
      tanpa += ((P + q) * pIn + o * pOut) / 1e6;
      let pre;
      if (!on) { pre = P * pIn; ev.push(0); } else if (i === 1 || gap > ttlMin) { pre = w * P * pIn; writes++; ev.push(1); } else { pre = m.c * P * pIn; reads++; ev.push(2); }
      dengan += (pre + q * pIn + o * pOut) / 1e6;
      cumT.push(tanpa); cumD.push(dengan);
    }
    return { tanpa, dengan, hemat: 100 * (1 - dengan / tanpa), writes, reads, on, w, c: m.c, ttlMin, ttlName: t[1], cumT, cumD, ev, L, breakeven: w > 1 ? (w - m.c) / (1 - m.c) : 1 };
  };
  M27.breakeven = (w, c) => (w - c) / (1 - c);
  /** Latensi ilustratif: a + b · token tak ter-cache; dua titik Anthropic 2024 (100K token: 11,5 → 2,4 dtk). */
  const ttft = (uncached) => 2.4 + 0.000091 * uncached;

  /* ---------------- tokenisasi o200k di browser (aset tok-modern milik M06) ---------------- */
  let TOK = null;
  const tok = () => (TOK = TOK || TXT.tok.load(VAI.assets['tok-modern']));
  const INTI = 'Kamu adalah asisten layanan pelanggan Toko Buku Nusantara. Jawab dalam Bahasa Indonesia yang sopan dan ringkas. Ikuti kebijakan pengembalian: barang dapat dikembalikan dalam 7 hari dengan struk. Jangan menjanjikan diskon yang tidak tercantum di katalog.';
  const JAM = (mnt) => 'Waktu sekarang: 2026-12-24 10:' + String(mnt).padStart(2, '0') + '.';
  const SCN = {
    awal: { pair: () => [JAM(15) + '\n' + INTI, JAM(16) + '\n' + INTI], label: ['menit 15', 'menit 16'] },
    akhir: { pair: () => [INTI + '\n' + JAM(15), INTI + '\n' + JAM(16)], label: ['menit 15', 'menit 16'] },
    spasi: { pair: () => [INTI, INTI.split('7 hari').join('7  hari')], label: ['asli', 'spasi ganda "7  hari"'] },
  };
  M27.firstDiff = (a, b) => { const t = tok(), ea = t.encode(a), eb = t.encode(b); let i = 0; while (i < Math.min(ea.length, eb.length) && ea[i] === eb[i]) i++; return { na: ea.length, nb: eb.length, i, ea, eb }; };

  /* =====================================================================
     HERO — isi context window agent coding bertambah tiap giliran (angka = skenario §2.4)
     ===================================================================== */
  const H_TOOLS = 56568, H_TOOLS_Q = 54984, H_SYS = 3000, H_TURN = 3250, H_THINK = 32000, H_OUT = 8000, H_W = 1000000, H_WQ = 32768;
  VAI.lab('hero-m27', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: isi context window agent coding bertambah tiap giliran. Definisi tool dan riwayat memakan ruang sebelum dokumen masuk; jendela 32.768 token model lokal meluap.');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'Token tool: dokumentasi Anthropic, 24 Des 2026 · lainnya asumsi skenario'; el.appendChild(cap);
    const ctx = cv.getContext('2d');
    let w = 400, h = 320, T = 0, hold = 0, visible = true, timer = 0;
    const running = !reduced();
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const seg = (th) => [['tool', H_TOOLS, th.violet], ['system', H_SYS, th.cyan], ['riwayat', T * H_TURN, th.orange], ['thinking', H_THINK, th.muted], ['jawaban', H_OUT, th.yellow]];
    const draw = () => {
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const fs = w < 420 ? 11.5 : 13, x0 = 16, bw = w - 32, capH = (cap.offsetHeight || 22) + 14;
      const used = H_TOOLS + H_SYS + T * H_TURN + H_THINK + H_OUT, usedQ = H_TOOLS_Q + H_SYS + T * H_TURN + H_THINK + H_OUT;
      Plot.text(ctx, Plot.fitText(ctx, ['Isi context window sebuah agent coding', 'Context window agent coding', 'Context window agent'], bw, { size: fs + 2, weight: 700, theme: th }), x0, 28, { theme: th, size: fs + 2, weight: 700, color: th.ink });
      Plot.text(ctx, Plot.fitText(ctx, [`giliran ${T} dari 30 · terpakai ${nf(used)} token (${pct(used / H_W)})`, `giliran ${T}/30 · terpakai ${nf(used)}`], bw, { size: fs, weight: 650, theme: th }), x0, 52, { theme: th, size: fs, weight: 650, color: th.orange });
      Plot.text(ctx, Plot.fitText(ctx, [`tool + riwayat ${nf(H_TOOLS + T * H_TURN)} token, dokumen belum masuk`, `tool + riwayat ${nf(H_TOOLS + T * H_TURN)}`], bw, { size: fs, theme: th }), x0, 72, { theme: th, size: fs, color: th.ink2 });
      const items = seg(th).map(([n, v, col]) => ({ label: `${n} ${nf(v)}`, color: col, mark: 'box' })), legRows = Plot.legendRows(ctx, items, bw, th).length;
      const avail = h - capH - 86, rowH = Math.max(20, Math.min(34, (avail - 92 - legRows * 16) / 2.4));
      const blockA = 18 + rowH + 10 + legRows * 16, blockB = 18 + rowH + 20, gap = Math.max(10, (avail - blockA - blockB) / 3);
      let y = 86 + gap;
      // bar 1: jendela 1M dengan komponen bernilai
      Plot.text(ctx, Plot.fitText(ctx, ['Claude Opus 5.6 · jendela 1.000.000 token', 'Opus 5.6 · 1.000.000'], bw, { size: fs - 0.5, theme: th }), x0, y + 12, { theme: th, size: fs - 0.5, color: th.muted });
      y += 18;
      ctx.save(); ctx.strokeStyle = th.line2; ctx.setLineDash([4, 3]); Plot.rrect(ctx, x0 + 0.5, y + 0.5, bw - 1, rowH, 4); ctx.stroke(); ctx.restore();
      let x = x0;
      seg(th).forEach(([, v, col]) => { const ww = (bw * v) / H_W; ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(x, y + 1, Math.max(0, ww), rowH - 1); ctx.globalAlpha = 1; x += ww; });
      Plot.text(ctx, Plot.fitText(ctx, [`sisa untuk dokumen ${nf(H_W - used)}`, `sisa ${nf(H_W - used)}`], bw - (x - x0) - 12, { size: fs - 1, weight: 650, theme: th }), x + 8, y + rowH / 2 + 4, { theme: th, size: fs - 1, weight: 650, color: th.green });
      y += rowH + 10;
      Plot.legendWrap(ctx, items, x0, y + 8, bw, th);
      y += legRows * 16 + gap;
      // bar 2: jendela 32.768 model lokal
      Plot.text(ctx, Plot.fitText(ctx, ['Qwen2.5-0.5B lokal · jendela 32.768 token', 'Qwen2.5-0.5B · 32.768'], bw, { size: fs - 0.5, theme: th }), x0, y + 12, { theme: th, size: fs - 0.5, color: th.muted });
      y += 18;
      const wq = Math.min(bw * 0.28, 140);
      ctx.fillStyle = th.red; ctx.globalAlpha = 0.35; ctx.fillRect(x0, y + 1, wq, rowH - 1); ctx.globalAlpha = 1;
      ctx.strokeStyle = th.ink2; ctx.lineWidth = 1.2; Plot.rrect(ctx, x0 + 0.5, y + 0.5, wq, rowH, 4); ctx.stroke();
      Plot.text(ctx, '32.768', x0 + wq / 2, y + rowH / 2 + 4, { theme: th, size: fs - 1.5, align: 'center', mono: true, color: th.ink });
      Plot.arrow(ctx, x0 + wq + 4, y + rowH / 2, x0 + bw, y + rowH / 2, th.red, 7, 1.6);
      Plot.text(ctx, Plot.fitText(ctx, [`butuh ${nf(usedQ)} token = ${nfx(usedQ / H_WQ, 1)}× jendela`, `${nfx(usedQ / H_WQ, 1)}× jendela`], bw - wq - 12, { size: fs - 1, weight: 650, theme: th }), x0 + bw, y + rowH + 15, { theme: th, size: fs - 1, weight: 650, color: th.red, align: 'right' });
    };
    const loop = () => {
      clearTimeout(timer);
      if (!running || !visible) return;
      if (T < 30) { T++; draw(); timer = setTimeout(loop, 230); return; }
      if (hold < 1) { hold++; draw(); timer = setTimeout(loop, 2600); return; }
      hold = 0; T = 0; draw(); timer = setTimeout(loop, 700);
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) { clearTimeout(timer); timer = setTimeout(loop, 400); } }).observe(el);
    size();
    if (!running) T = 30;
    draw();
    if (running) timer = setTimeout(loop, 600);
  }, { eager: true });

  /* =====================================================================
     LAB — Sensitivitas terhadap Format (aset nyata: sensitivitas-prompt, inferensi CPU praterhitung)
     ===================================================================== */
  const SP = () => VAI.assets['sensitivitas-prompt'];
  let SPV = null;
  M27.spVariants = () => {
    if (SPV) return SPV;
    const A = SP(), K = A.kunci_varian;
    SPV = A.varian.map((row, i) => { const o = { i }; K.forEach((k, j) => { o[k] = row[j]; }); o.last = o.demos.length ? A.contoh[o.demos[o.demos.length - 1]][1] : null; return o; });
    return SPV;
  };
  M27.spFind = (exp, fmt, demos) => M27.spVariants().find((v) => v.exp === exp && v.fmt === fmt && v.demos.join(',') === demos.join(','));
  M27.spMc = (a, b) => { let b01 = 0, b10 = 0, both = 0, none = 0; for (let k = 0; k < 48; k++) { const x = a.benar_per_item[k] === '1', y = b.benar_per_item[k] === '1'; if (x && !y) b01++; else if (!x && y) b10++; else if (x) both++; else none++; } return { b01, b10, both, none, p: SIM.ci.mcnemar(b01, b10) }; };
  M27.wilson = (k, n = 48) => SIM.ci.wilson(k, n);
  const spPrompt = (v) => { const A = SP(), f = A.format[v.fmt]; const fill = (tpl, x, y) => tpl.split('{x}').join(x).split('{y}').join(y); return (v.instr ? A.instruksi_zeroshot : '') + v.demos.map((d) => fill(f.item, A.contoh[d][0], A.contoh[d][1])).join('') + fill(f.query, '‹ulasan uji›', ''); };
  const median = (xs) => { const s = xs.slice().sort((a, b) => a - b), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / (xs.length || 1);
  const FMT_COL = { F1: 'cyan', F2: 'orange', F3: 'yellow', F4: 'green', F5: 'violet' };
  const vLabel = (v) => (v.exp === 'zeroshot' ? `${v.fmt} zero-shot` : v.exp === 'jumlah' ? `F1 k = ${v.demos.length} [${v.demos.join(', ')}]` : `${v.fmt} urutan [${v.demos.join(', ')}]`);
  VAI.lab('lab-sensitivitas-prompt', (el) => {
    const { c, r } = kit(el), V = M27.spVariants();
    let A = null, B = null, dots = [], hoverItem = -1;
    const st = () => ({ mode: segVal(c('mode')) || 'urutan', last: segVal(c('last')) || 'semua', wil: c('wil').checked });
    const strip = Plot.mount(r('strip'), ({ ctx, w, h, theme }) => {
      const s = st(); dots = [];
      let cats, groups;
      if (s.mode === 'urutan') { cats = ['F1', 'F2', 'F4', 'F5']; groups = cats.map((f) => V.filter((v) => v.exp === 'urutan' && v.fmt === f)); }
      else if (s.mode === 'jumlah') { cats = ['k = 0', 'k = 1', 'k = 2', 'k = 4', 'k = 8']; groups = [V.filter((v) => v.exp === 'zeroshot' && v.fmt === 'F1'), ...[1, 2].map((k) => V.filter((v) => v.exp === 'jumlah' && v.demos.length === k)), V.filter((v) => v.exp === 'urutan' && v.fmt === 'F1'), V.filter((v) => v.exp === 'jumlah' && v.demos.length === 8)]; }
      else { cats = ['F1', 'F2', 'F3', 'F4', 'F5']; groups = cats.map((f) => V.filter((v) => v.exp === 'zeroshot' && v.fmt === f)); }
      const leg = s.mode === 'urutan' ? [{ label: 'median', color: theme.ink2 }, { label: 'zero-shot format yang sama', color: theme.accent, dash: [4, 3] }] : s.mode === 'jumlah' ? [{ label: 'k = 1, contoh positif', color: theme.green, mark: 'dot' }, { label: 'contoh negatif', color: theme.orange, mark: 'dot' }, { label: 'median', color: theme.ink2 }] : [{ label: 'massa = peluang total dua token label', color: theme.muted, mark: 'dot' }];
      const legN = Plot.legendRows(ctx, leg, w - 24, theme).length;
      const narrow = w < 520, a = Plot.area(w, h, { l: narrow ? 42 : 54, r: 10, t: s.mode === 'jumlah' ? 46 : 30, b: (s.mode === 'zero' ? 56 : 42) + (legN - 1) * 16 });
      const { sy } = Plot.axes(ctx, a, { x: [0, 1], y: [39.5, 48.5], xticks: [], yticks: [40, 42, 44, 46, 48], ylabel: narrow ? '' : 'benar dari 48', theme, yfmt: (v) => String(v) });
      const title = s.mode === 'urutan' ? 'Empat contoh yang sama: 24 urutan × 4 format' : s.mode === 'jumlah' ? 'Format F1: jumlah contoh k (tiap titik satu himpunan/urutan)' : 'Zero-shot berinstruksi: 5 format';
      Plot.text(ctx, Plot.fitText(ctx, [title, title.split(':')[0]], w - 16, { size: 12.5, weight: 650, theme }), 8, 18, { theme, size: 12.5, weight: 650, color: theme.ink2 });
      const colW = a.w / cats.length, rr = narrow ? 3.4 : 4.6;
      cats.forEach((cat, ci) => {
        const cx = a.x0 + (ci + 0.5) * colW, g = groups[ci];
        Plot.text(ctx, cat, cx, a.y1 + 16, { theme, size: 11.5, align: 'center', mono: true, color: theme.ink2 });
        if (!g.length) return;
        const byVal = {}; g.forEach((v) => { (byVal[v.benar] = byVal[v.benar] || []).push(v); });
        const maxc = Math.max(...Object.values(byVal).map((x) => x.length)), sp = Math.min(2 * rr + 1.6, (colW * 0.86) / Math.max(1, maxc));
        const med = median(g.map((v) => v.benar));
        if (s.mode !== 'zero') { ctx.save(); ctx.strokeStyle = theme.ink2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(cx - colW * 0.36, sy(med)); ctx.lineTo(cx + colW * 0.36, sy(med)); ctx.stroke(); ctx.restore(); }
        if (s.mode === 'urutan') { const z = V.find((v) => v.exp === 'zeroshot' && v.fmt === cat); ctx.save(); ctx.strokeStyle = theme.accent; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(cx - colW * 0.42, sy(z.benar)); ctx.lineTo(cx + colW * 0.42, sy(z.benar)); ctx.stroke(); ctx.restore(); }
        Object.keys(byVal).forEach((val) => {
          const arr = byVal[val];
          arr.forEach((v, j) => {
            const x = cx + (j - (arr.length - 1) / 2) * sp, y = sy(v.benar);
            let col = theme[FMT_COL[v.fmt]] || theme.cyan;
            if (s.mode === 'jumlah') col = v.demos.length === 1 ? (v.last === 'positif' ? theme.green : theme.orange) : theme.cyan;
            const dim = s.mode === 'urutan' && s.last !== 'semua' && v.last !== s.last;
            ctx.globalAlpha = dim ? 0.13 : 0.9; Plot.dot(ctx, x, y, rr, col); ctx.globalAlpha = 1;
            dots.push({ x, y, v, dim });
          });
        });
        if (s.mode === 'jumlah') Plot.text(ctx, 'rata ' + pct(mean(g.map((v) => v.benar)) / 48), cx, a.y0 - 6, { theme, size: 11, align: 'center', color: theme.ink2 });
        if (s.mode === 'zero') { const v = g[0]; Plot.text(ctx, 'massa ' + nf(v.massa_label, 3), cx, a.y1 + 31, { theme, size: 10.5, align: 'center', color: v.massa_label < 0.05 ? theme.red : theme.muted }); Plot.text(ctx, String(v.benar), cx + rr + 4, sy(v.benar) + 4, { theme, size: 11, mono: true, color: theme.ink }); }
      });
      // varian terpilih: cincin + interval Wilson
      [[A, theme.accent, 'A'], [B, theme.cyan, 'B']].forEach(([v, col, lab]) => {
        if (!v) return; const d = dots.find((q) => q.v === v); if (!d) return;
        if (s.wil) { const ci = M27.wilson(v.benar); ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(d.x, sy(Math.max(39.5, ci.lo * 48))); ctx.lineTo(d.x, sy(Math.min(48.5, ci.hi * 48))); ctx.stroke(); ctx.restore(); }
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.arc(d.x, d.y, rr + 3.5, 0, 6.2832); ctx.stroke(); ctx.restore();
        Plot.text(ctx, lab, d.x + rr + 6, d.y - 6, { theme, size: 12, weight: 750, color: col });
      });
      Plot.legendWrap(ctx, leg, 12, a.y1 + (s.mode === 'zero' ? 46 : 32), w - 24, theme);
    }, { height: 340 });
    const items = Plot.mount(r('items'), ({ ctx, w, h, theme }) => {
      const sel = [[A, 'A', theme.accent], [B, 'B', theme.cyan]].filter((x) => x[0]);
      if (!sel.length) { Plot.text(ctx, Plot.fitText(ctx, ['Klik titik di atas untuk melihat 48 jawaban sebuah varian.', 'Klik titik untuk melihat 48 jawaban.', 'Klik sebuah titik.'], w - 20, { size: 12.5, theme }), 10, 24, { theme, size: 12.5, color: theme.muted }); return; }
      const lw = 22, two = (w - lw - 16) / 48 < 7, per = two ? 24 : 48, sq = Math.max(4, Math.min(13, (w - lw - 16 - (two ? 0 : 8)) / per - 1.5)), rowH = sq + 4;
      const mc = A && B ? M27.spMc(A, B) : null;
      let y = 8;
      sel.forEach(([v, lab, col]) => {
        Plot.text(ctx, lab, 8, y + sq - 1, { theme, size: 12, weight: 750, color: col });
        for (let k = 0; k < 48; k++) {
          const line = two ? Math.floor(k / 24) : 0, kk = two ? k % 24 : k, x = lw + kk * (sq + 1.5) + (!two && k >= 24 ? 8 : 0), yy = y + line * rowH;
          const ok = v.benar_per_item[k] === '1'; ctx.fillStyle = ok ? theme.green : theme.red; ctx.globalAlpha = ok ? 0.75 : 0.9; ctx.fillRect(x, yy, sq, sq); ctx.globalAlpha = 1;
          if (mc && A && B && A.benar_per_item[k] !== B.benar_per_item[k]) { ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.4; ctx.strokeRect(x - 1, yy - 1, sq + 2, sq + 2); }
          if (k === hoverItem) { ctx.strokeStyle = theme.yellow; ctx.lineWidth = 2; ctx.strokeRect(x - 1.5, yy - 1.5, sq + 3, sq + 3); }
        }
        y += (two ? 2 : 1) * rowH + 8;
      });
      const txt = two ? 'baris atas tiap varian: 24 ulasan positif; bawah: 24 negatif · kotak bergaris = jawaban A dan B berbeda' : 'kiri 24 ulasan positif, kanan 24 negatif · kotak bergaris = jawaban A dan B berbeda';
      Plot.text(ctx, Plot.fitText(ctx, [txt, 'bergaris = A dan B berbeda'], w - 16, { size: 11, theme }), 8, h - 6, { theme, size: 11, color: theme.muted });
    }, { height: 70 });
    const itemsLayout = () => { const n = (A ? 1 : 0) + (B ? 1 : 0), w = items.w, two = (w - 22 - 16) / 48 < 7, sq = Math.max(4, Math.min(13, (w - 22 - 16 - (two ? 0 : 8)) / (two ? 24 : 48) - 1.5)); return { n, two, sq, h: n ? 8 + n * ((two ? 2 : 1) * (sq + 4) + 8) + 16 : 40 }; };
    const info = () => {
      const s = st();
      if (A || B) {
        const one = (v, lab) => { const ci = M27.wilson(v.benar); return `<p class="mb0"><b>${lab}</b> · ${esc(vLabel(v))} · <b>${v.benar}/48</b> (${pct(v.benar / 48)}), Wilson 95% [${nf(ci.lo * 100, 1)}; ${nf(ci.hi * 100, 1)}] · prediksi positif ${nf(v.frac_pred_positif, 3)} · massa label ${nf(v.massa_label, 3)}</p>`; };
        let html = '<h4>Varian terpilih</h4>' + (A ? one(A, 'A') : '') + (B ? one(B, 'B') : '');
        if (A && B) { const m = M27.spMc(A, B); html += `<table><tr><td>A benar, B salah</td><td><b>${m.b01}</b></td></tr><tr><td>A salah, B benar</td><td><b>${m.b10}</b></td></tr><tr><td>sama-sama benar / salah</td><td>${m.both} / ${m.none}</td></tr><tr><td>McNemar eksak p</td><td><b>${nfx(m.p, 5)}</b></td></tr></table>`; }
        if (A) html += `<details><summary class="small">Prompt varian A (direkonstruksi dari aset)</summary><pre class="code-out" style="max-height:170px;overflow:auto;white-space:pre-wrap;font-size:12px">${esc(spPrompt(A))}</pre></details>`;
        r('info').innerHTML = html; return;
      }
      if (s.mode === 'urutan') {
        const rows = ['F1', 'F2', 'F4', 'F5'].map((f) => { const g = V.filter((v) => v.exp === 'urutan' && v.fmt === f && (s.last === 'semua' || v.last === s.last)); return `<tr><td>${f}</td><td>${g.length}</td><td>${pct(mean(g.map((v) => v.benar)) / 48)}</td><td>${nf(mean(g.map((v) => v.frac_pred_positif)), 3)}</td></tr>`; }).join('');
        r('info').innerHTML = `<h4>Rata-rata per format${s.last === 'semua' ? '' : ' · contoh terakhir ' + s.last}</h4><table><tr><td></td><td>n</td><td>akurasi</td><td>prediksi positif</td></tr>${rows}</table><p class="small muted mb0">Proporsi ulasan positif sebenarnya 0,5.</p>`;
      } else if (s.mode === 'jumlah') {
        r('info').innerHTML = '<h4>Jumlah contoh (F1)</h4><p class="small mb0">k = 0: zero-shot berinstruksi. k = 1: delapan contoh tunggal (hijau positif, oranye negatif). k = 2 dan 8: himpunan seimbang acak (seed 27). k = 4: 24 urutan himpunan {0, 1, 4, 5}.</p>';
      } else {
        r('info').innerHTML = '<h4>Zero-shot berinstruksi</h4><p class="small mb0">Prompt: "Tentukan sentimen setiap ulasan: positif atau negatif." lalu satu ulasan. "Massa" = peluang total dua token label. Massa kecil berarti model jarang menulis label persis, tetapi perbandingan dua label tetap terdefinisi.</p>';
      }
    };
    const readout = () => {
      const s = st(), out = [];
      if (s.mode === 'urutan') { const u = V.filter((v) => v.exp === 'urutan'), xs = u.map((v) => v.benar); out.push(stat(`${Math.min(...xs)}–${Math.max(...xs)}`, '96 varian urutan × format (dari 48)', 'acc'), stat(String(median(xs)), 'median'), stat('0,34–0,72', 'Spearman urutan antar format', 'cyan')); }
      if (s.mode === 'jumlah') { [[1, 'k = 1'], [2, 'k = 2'], [4, 'k = 4'], [8, 'k = 8']].forEach(([k, lab]) => { const g = k === 4 ? V.filter((v) => v.exp === 'urutan' && v.fmt === 'F1') : V.filter((v) => v.exp === 'jumlah' && v.demos.length === k); out.push(stat(pct(mean(g.map((v) => v.benar)) / 48), `rata-rata ${lab}`, k === 2 ? 'acc' : '')); }); }
      if (s.mode === 'zero') { V.filter((v) => v.exp === 'zeroshot').forEach((v) => out.push(stat(`${v.benar}/48`, `${v.fmt} · massa ${nf(v.massa_label, 3)}${v.massa_label < 0.05 ? ' (rendah)' : ''}`))); }
      if (A) out.push(stat(`${A.benar}/48`, 'varian A', 'acc'));
      if (B) out.push(stat(`${B.benar}/48`, 'varian B', 'cyan'));
      if (A && B) { const m = M27.spMc(A, B); out.push(stat(`${m.b01} : ${m.b10}`, 'item beda (A✓B✗ : A✗B✓)'), stat(nfx(m.p, 5), 'McNemar eksak p', m.p < 0.05 ? 'good' : '')); }
      r('out').innerHTML = out.join('');
    };
    const update = () => { const s = st(); showBy(el, s.mode); const L = itemsLayout(); items.setHeight(L.h); strip.redraw(); items.redraw(); info(); readout(); };
    r('strip').addEventListener('click', (e) => {
      const p = strip.pos(e); let best = null, bd = 11;
      dots.forEach((d) => { const dd = Math.hypot(d.x - p.x, d.y - p.y); if (dd < bd && !d.dim) { bd = dd; best = d; } });
      if (!best) return;
      if (!A || (A && B)) { A = best.v; B = null; } else if (best.v !== A) B = best.v;
      update();
    });
    r('strip').addEventListener('mousemove', (e) => { const p = strip.pos(e); const hit = dots.some((d) => Math.hypot(d.x - p.x, d.y - p.y) < 10 && !d.dim); r('strip').style.cursor = hit ? 'pointer' : ''; });
    r('items').addEventListener('mousemove', (e) => {
      if (!A && !B) return; const p = items.pos(e), L = itemsLayout(), lw = 22; let k = -1;
      const col = Math.floor((p.x - lw) / (L.sq + 1.5));
      if (L.two) { const rowH = L.sq + 4, block = 2 * rowH + 8, yy = (p.y - 8) % block, line = Math.floor(yy / rowH); if (col >= 0 && col < 24 && line >= 0 && line < 2) k = line * 24 + col; }
      else { const x = p.x - lw, c2 = x > 24 * (L.sq + 1.5) + 4 ? Math.floor((x - 8) / (L.sq + 1.5)) : Math.floor(x / (L.sq + 1.5)); if (c2 >= 0 && c2 < 48) k = c2; }
      if (k !== hoverItem) { hoverItem = k; items.redraw(); r('items').title = k >= 0 ? `${k + 1}. ${SP().uji[k][0]} (${SP().uji[k][1]})` : ''; }
    });
    c('bw').addEventListener('click', () => { setSeg(c('mode'), 'urutan'); A = M27.spFind('urutan', 'F4', [1, 4, 0, 5]); B = M27.spFind('urutan', 'F2', [0, 1, 4, 5]); update(); });
    c('reset').addEventListener('click', () => { A = null; B = null; update(); });
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c=mode]')) { A = null; B = null; } update(); });
    update();
  });

  /* =====================================================================
     LAB — Anggaran Context Window (kalkulator; preset bersumber 24 Des 2026)
     ===================================================================== */
  VAI.lab('lab-anggaran-konteks', (el) => {
    const { c, r } = kit(el), SL = ['sys', 'nt', 'tpt', 'turns', 'tpturn', 'docs', 'think', 'out'];
    let res = null, mk = 'opus', s = null;
    const read = () => ({ sys: +c('sys').value, nt: +c('nt').value, tpt: +c('tpt').value, bash: c('bash').checked, editor: c('editor').checked, turns: +c('turns').value, tpturn: +c('tpturn').value, docs: +c('docs').value, think: +c('think').value, out: +c('out').value });
    const scale = (m) => { const W = m.window; if (W >= 100000) return { sys: [20000, 100], docs: [Math.floor(W / 1000) * 1000, 1000], think: [128000, 500], out: [128000, 500] }; if (W >= 8192) return { sys: [20000, 100], docs: [W, 8], think: [W, 8], out: [W, 8] }; return { sys: [W, 1], docs: [W, 1], think: [W, 1], out: [W, 1] }; };
    const applyScale = () => { const sc = scale(BUDGET_MODELS[mk]); Object.entries(sc).forEach(([k, [mx, st]]) => { const inp = c(k), v0 = +inp.value; inp.max = mx; inp.step = st; inp.value = Math.min(mx, Math.round(v0 / st) * st); }); };
    const setPreset = (p) => { const P = BUDGET_PRESETS[p]; SL.forEach((k) => { c(k).value = P[k]; }); c('bash').checked = P.bash; c('editor').checked = P.editor; };
    const SEGS = (th) => [['tool', 'tools', th.violet], ['system', 'sys', th.cyan], ['riwayat', 'hist', th.orange], ['dokumen', 'docs', th.green], ['thinking', 'think', th.muted], ['jawaban', 'out', th.yellow]];
    const val = (key) => (key === 'tools' ? res.tools : key === 'hist' ? res.hist : s[key]);
    const plot = Plot.mount(r('bar'), ({ ctx, w, h, theme }) => {
      if (!res) return;
      const m = BUDGET_MODELS[mk], x0 = 12, bw = w - 24, segs = SEGS(theme), fs = w < 480 ? 11 : 12;
      const scaleMax = Math.max(m.window, res.used), sx = (v) => (bw * v) / scaleMax;
      Plot.text(ctx, Plot.fitText(ctx, [`Seluruh jendela ${m.name}: ${nf(m.window)} token`, `${m.short}: ${nf(m.window)} token`], bw, { size: fs + 0.5, weight: 650, theme }), x0, 18, { theme, size: fs + 0.5, weight: 650, color: theme.ink2 });
      const y1 = 30, bh = 30;
      ctx.save(); ctx.strokeStyle = theme.line2; ctx.setLineDash([4, 3]); ctx.strokeRect(x0 + 0.5, y1 + 0.5, sx(m.window) - 1, bh); ctx.restore();
      let x = x0;
      segs.forEach(([, key, col]) => { const ww = sx(val(key)); if (ww <= 0) return; ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(x, y1 + 1, ww, bh - 1); ctx.globalAlpha = 1; x += ww; });
      if (res.used > m.window) { const xw = x0 + sx(m.window); ctx.fillStyle = theme.red; ctx.globalAlpha = 0.28; ctx.fillRect(xw, y1 - 3, x0 + bw - xw, bh + 6); ctx.globalAlpha = 1; ctx.strokeStyle = theme.red; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(xw, y1 - 6); ctx.lineTo(xw, y1 + bh + 6); ctx.stroke(); }
      const marks = [];
      if (m.longThr) marks.push([m.longThr, `${nf(m.longThr / 1000)}K: tarif panjang (input)`, theme.red]);
      if (m.maxIn) marks.push([m.maxIn, `${nf(m.maxIn / 1000)}K: input maks`, theme.orange]);
      marks.forEach(([v, lab, col], i) => { const xx = x0 + sx(v); ctx.save(); ctx.strokeStyle = col; ctx.setLineDash([3, 3]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(xx, y1 - 6); ctx.lineTo(xx, y1 + bh + 6); ctx.stroke(); ctx.restore(); const tw = Plot.fitText(ctx, [lab, lab.split(':')[0]], Math.max(60, bw - (xx - x0) - 4), { size: 10.5, theme }); Plot.text(ctx, tw, Math.min(xx + 4, x0 + bw - 4), y1 + bh + 16 + i * 13, { theme, size: 10.5, color: col, align: xx + 4 > x0 + bw - 100 ? 'right' : 'left' }); });
      const freeTxt = res.free >= 0 ? `sisa untuk dokumen ${nf(res.free)}` : `meluap ${nf(-res.free)} token`;
      const fx = Math.min(x + 8, x0 + bw - 6), room = x0 + bw - fx;
      if (room > 70) Plot.text(ctx, Plot.fitText(ctx, [freeTxt, res.free >= 0 ? `sisa ${nf(res.free)}` : `−${nf(-res.free)}`], room - 4, { size: fs, weight: 650, theme }), fx, y1 + bh / 2 + 4, { theme, size: fs, weight: 650, color: res.free >= 0 ? theme.green : theme.red });
      // komposisi terpakai
      const y2 = y1 + bh + 26 + Math.max(0, marks.length - 1) * 13 + 12;
      Plot.text(ctx, Plot.fitText(ctx, [`Komposisi yang terpakai: ${nf(res.used)} token`, `Terpakai ${nf(res.used)}`], bw, { size: fs + 0.5, weight: 650, theme }), x0, y2, { theme, size: fs + 0.5, weight: 650, color: theme.ink2 });
      const y3 = y2 + 10, bh2 = 34; x = x0;
      segs.forEach(([name, key, col]) => {
        const v = val(key), ww = res.used ? (bw * v) / res.used : 0; if (ww <= 0) return;
        ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(x, y3, ww, bh2); ctx.globalAlpha = 1;
        const lab = `${name} ${nf(v)}`, lab2 = name;
        ctx.save(); ctx.font = `600 11px ${theme.font}`; const fit = ctx.measureText(lab).width + 8 < ww ? lab : ctx.measureText(lab2).width + 8 < ww ? lab2 : ''; ctx.restore();
        if (fit) Plot.text(ctx, fit, x + ww / 2, y3 + bh2 / 2 + 4, { theme, size: 11, weight: 600, align: 'center', color: theme.bg });
        x += ww;
      });
      const items = segs.filter(([, key]) => val(key) > 0).map(([name, key, col]) => ({ label: `${name} ${nf(val(key))} (${nfx((100 * val(key)) / m.window, 1)}% jendela)`, color: col, mark: 'box' }));
      const rows = Plot.legendRows(ctx, items, bw, theme).length, need = y3 + bh2 + 22 + rows * 16;
      Plot.legendWrap(ctx, items, x0, y3 + bh2 + 20, bw, theme);
      if (Math.abs(need - h) > 4) requestAnimationFrame(() => plot.setHeight(need));
    }, { height: 230 });
    const update = () => {
      s = read(); mk = c('model').value; res = M27.budget(mk, s);
      const m = BUDGET_MODELS[mk];
      show(r('builtin'), !!m.anthropic);
      SL.forEach((k) => setOut(c(k), nf(+c(k).value)));
      plot.redraw();
      const out = [stat(`${nf(res.used)}`, `terpakai (${pct(res.used / m.window)} jendela)`, 'acc'), stat(res.free >= 0 ? nf(res.free) : '−' + nf(-res.free), res.free >= 0 ? 'sisa untuk dokumen' : 'melebihi jendela', res.free >= 0 ? 'good' : 'bad'), stat(nf(res.tools + res.hist), `tool + riwayat (${res.used ? pct((res.tools + res.hist) / res.used, 0) : '0%'} terpakai)`, 'cyan')];
      out.push(stat(nf(res.input), m.longThr ? `input (ambang ${nf(m.longThr)})` : 'input'));
      out.push(stat(res.cost == null ? 'lokal' : usd(res.cost), res.cost == null ? 'tanpa tarif API' : 'biaya per permintaan (tanpa cache)'));
      if (res.warn.includes('long')) out.push(stat('tarif panjang', 'SELURUH permintaan ditagih tarif tinggi', 'bad'));
      if (res.warn.includes('input')) out.push(stat('input > maks', `batas input ${nf(m.maxIn)}`, 'bad'));
      if (res.warn.includes('out')) out.push(stat('keluaran > maks', `thinking + jawaban > ${nf(m.maxOut)}`, 'bad'));
      r('out').innerHTML = out.join('');
    };
    let prevMk = 'opus';
    const onModel = () => {
      mk = c('model').value; applyScale();               // langkah slider model baru dulu, baru nilai preset (cegah snap)
      if (mk === 's260') { c('preset').value = 'mini'; setPreset('mini'); }
      else if (prevMk === 's260') { c('preset').value = mk === 'qwen' ? 'lokal' : 'agent'; setPreset(c('preset').value); }
      prevMk = mk; applyScale(); VAI.refreshControls(el); update();
    };
    c('model').addEventListener('change', onModel);
    c('preset').addEventListener('change', () => { applyScale(); setPreset(c('preset').value); applyScale(); VAI.refreshControls(el); update(); });
    c('add').addEventListener('click', () => { const d = c('docs'); d.value = Math.min(+d.max, +d.value + 50000); VAI.refreshControls(el); update(); });
    c('reset').addEventListener('click', () => { applyScale(); setPreset(c('preset').value); applyScale(); VAI.refreshControls(el); update(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') update(); }, 16));
    el.addEventListener('change', (e) => { if (e.target.type === 'checkbox') update(); });
    applyScale(); VAI.refreshControls(el); update();
  });

  /* =====================================================================
     LAB 3D — Hilang di Tengah (aset nyata: posisi-konteks-data, tabel Liu dkk. 2023 dan Zhang dkk. 2026)
     ===================================================================== */
  const PK = () => VAI.assets['posisi-konteks-data'];
  const LIU = ['GPT-3.5-Turbo (16K)', 'Claude-1.3 (100K)', 'LongChat-13B (16K)', 'MPT-30B-Instruct'];
  const LIU_COL = { 'GPT-3.5-Turbo (16K)': '--accent', 'Claude-1.3 (100K)': '--cyan', 'LongChat-13B (16K)': '--violet', 'MPT-30B-Instruct': '--green' };
  M27.relPos = (N) => PK().liu2023.indeks_posisi[String(N)].map((i) => i / (N - 1));
  const rowAt = (N, row, x) => { const xs = M27.relPos(N); for (let j = 0; j < xs.length - 1; j++) if (x >= xs[j] && x <= xs[j + 1]) { const t = (x - xs[j]) / (xs[j + 1] - xs[j]); return row[j] + t * (row[j + 1] - row[j]); } return row[row.length - 1]; };
  M27.rowAt = (model, N, x) => rowAt(N, PK().liu2023.model[model].akurasi[String(N)], x);
  /** Permukaan: interpolasi linear sepanjang posisi relatif, lalu linear terhadap ln(token rata-rata) di antara 10/20/30 dokumen. */
  M27.surf = (model, x, tok) => {
    const m = PK().liu2023.model[model], vals = [10, 20, 30].map((N) => rowAt(N, m.akurasi[String(N)], x)), Ls = m.token_rata2.map(Math.log), lt = Math.log(tok);
    if (lt <= Ls[0]) return vals[0];
    if (lt >= Ls[2]) return vals[2];
    const j = lt <= Ls[1] ? 0 : 1, t = (lt - Ls[j]) / (Ls[j + 1] - Ls[j]);
    return vals[j] + t * (vals[j + 1] - vals[j]);
  };
  M27.uDepth = (model) => [10, 20, 30].map((N) => { const r = PK().liu2023.model[model].akurasi[String(N)]; return Math.round((Math.max(r[0], r[r.length - 1]) - Math.min(...r)) * 10) / 10; });
  const Z_MODELS = { with_solutions: ['Qwen 2.5-7B', 'MiMo-v2-Flash', 'MiMo-V2.5-Pro', 'GLM-4.7-FlashX', 'GLM-5.1', 'DeepSeek-V3.2 (reasoner)', 'DeepSeek-V4-Pro', 'Kimi k2.5', 'Kimi-K2.6'], questions_only_v2: ['DeepSeek-V4-Pro', 'MiMo-V2.5-Pro', 'Kimi-K2.6', 'GLM-5.1'] };
  const Z_DEF = { with_solutions: ['MiMo-v2-Flash', 'MiMo-V2.5-Pro', 'DeepSeek-V4-Pro'], questions_only_v2: ['DeepSeek-V4-Pro', 'GLM-5.1', 'MiMo-V2.5-Pro'] };
  /** Zhang dkk. 2026: [akhir[3], tengah[3]] per model dan filler. */
  M27.zhang = (filler, model) => { const z = PK().zhang2026[filler][model]; if (!z) return null; const akhir = z.akhir, tengah = z.tengah || z.akhir.map((a, i) => a + z.drop[i]); return { akhir, tengah }; };
  VAI.lab('lab-posisi-konteks-3d', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: el.clientWidth < 560 ? 340 : 450, grid: false, camera: [5, 4, 7], help: 'Seret: putar · Scroll: zoom · Arahkan ke bola/batang: angka' });
    let sel = { '2023': ['GPT-3.5-Turbo (16K)', 'Claude-1.3 (100K)'], with_solutions: Z_DEF.with_solutions.slice(), questions_only_v2: Z_DEF.questions_only_v2.slice() };
    let surfaces = [];
    const st = () => ({ mode: segVal(c('mode')) || '2023', filler: segVal(c('filler')) || 'with_solutions', cb: c('cb').checked, pts: c('pts').checked });
    const key = (s) => (s.mode === '2023' ? '2023' : s.filler);
    const renderModels = () => {
      const s = st(), list = s.mode === '2023' ? LIU : Z_MODELS[s.filler], cur = sel[key(s)];
      r('models').innerHTML = list.map((m) => `<label class="toggle" style="min-height:28px"><input type="checkbox" data-m="${esc(m)}" ${cur.includes(m) ? 'checked' : ''}> ${esc(m)}</label>`).join('');
    };
    r('models').addEventListener('change', (e) => {
      const cb = e.target.closest('input[data-m]'); if (!cb) return;
      const s = st(), cur = sel[key(s)], m = cb.dataset.m;
      if (cb.checked) { if (cur.length >= 3) { cb.checked = false; VAI.toast('Maksimal 3 model sekaligus'); return; } cur.push(m); }
      else { if (cur.length <= 1) { cb.checked = true; return; } cur.splice(cur.indexOf(m), 1); }
      const order = s.mode === '2023' ? LIU : Z_MODELS[s.filler]; cur.sort((a, b) => order.indexOf(a) - order.indexOf(b));
      build();
    });
    const SX = 2.4, GAP = 0.9, H = 2.2;
    let SZ = 2.0;
    const build = () => {
      const s = st(); showBy(el, s.mode); SZ = s.mode === '2023' ? 2.0 : 3.0;
      const models = sel[key(s)], n = models.length, total = n * SX + (n - 1) * GAP, narrow = el.clientWidth < 560;
      const out = [];
      let infoHtml = '';
      if (v) {
        v.clear(); surfaces = [];
        const box = new v.THREE.Box3();
        models.forEach((name, i) => {
          const cx = -total / 2 + SX / 2 + i * (SX + GAP), x0 = cx - SX / 2, short = narrow ? name.replace(' (16K)', '').replace(' (100K)', '').replace('-Instruct', '') : name;
          v.box({ size: [SX, 0.02, SZ], pos: [cx, -0.01, 0], color: '--panel-2', opacity: 0.45, edges: true, edgeOpacity: 0.18 });
          if (s.mode === '2023') {
            const m = PK().liu2023.model[name], col = LIU_COL[name], t0 = Math.log(m.token_rata2[0]), t1 = Math.log(m.token_rata2[2]);
            const yA = (acc) => ((acc - 30) / 50) * H, zT = (tok) => SZ / 2 - ((Math.log(tok) - t0) / (t1 - t0)) * SZ;
            const rows = 13, cols = 21, Z = [];
            for (let ri = 0; ri < rows; ri++) { const tk = Math.exp(t0 + (ri / (rows - 1)) * (t1 - t0)), row = []; for (let ci = 0; ci < cols; ci++) row.push(M27.surf(name, ci / (cols - 1), tk)); Z.push(row); }
            const sf = v.surface(Z, { sizeX: SX, sizeZ: SZ, height: H, vmin: 30, vmax: 80, cmap: 'viridis', opacity: 0.82, pos: [cx, 0, 0], tip: (ri, ci, val) => `<b>${esc(name)}</b> (interpolasi)<br>posisi ${nf(ci / (cols - 1), 2)} · ±${nf(Math.exp(t0 + (ri / (rows - 1)) * (t1 - t0)))} token<br>akurasi ≈ ${nf(val, 1)}%` });
            sf.mesh.visible = !s.pts; surfaces.push(sf);
            const pts = [];
            [10, 20, 30].forEach((N, k) => {
              const tok = m.token_rata2[k], xs = M27.relPos(N), acc = m.akurasi[String(N)], line = [];
              xs.forEach((xr, j) => { const p = [x0 + xr * SX, yA(acc[j]), zT(tok)]; line.push(p); pts.push({ pos: p, color: col, r: 0.055, tip: `<b>${esc(name)}</b> · ${N} dokumen (±${nf(tok)} token)<br>dokumen jawaban di posisi ${PK().liu2023.indeks_posisi[String(N)][j] + 1}: <b>${nf(acc[j], 1)}%</b>` }); });
              v.line(line, { color: col, opacity: 0.95 });
              v.label(`${N} dok`, [x0 - 0.32, 0.05, zT(tok)], { cls: 'plain small' });
            });
            v.spheres(pts);
            if (s.cb) { v.box({ size: [SX, 0.012, SZ], pos: [cx, yA(m.closed_book), 0], color: '--accent', opacity: 0.2, edges: true, edgeColor: '--accent', tip: `<b>Closed-book ${esc(name)}: ${nf(m.closed_book, 1)}%</b><br>tanpa dokumen sama sekali`, labelCls: 'plain small' }); }
            const ud = M27.uDepth(name), mn30 = Math.min(...m.akurasi['30']);
            out.push(stat(ud.map((d) => nf(d, 1)).join(' / '), `${short}: kedalaman U 10/20/30 dok`, i === 0 ? 'acc' : ''));
            if (i === 0) infoHtml += `<p class="small mb0"><b>${esc(name)}</b>: titik terendah 30 dokumen ${nf(mn30, 1)}% ${mn30 < m.closed_book ? '<b>di bawah</b>' : 'di atas'} closed-book ${nf(m.closed_book, 1)}%.</p>`;
            v.label(short, [cx, H + 0.35, -SZ / 2], { cls: 'small' });
            box.expandByPoint(new v.THREE.Vector3(x0 - 0.6, -0.3, SZ / 2 + 0.4)); box.expandByPoint(new v.THREE.Vector3(x0 + SX + 0.1, H + 0.55, -SZ / 2));
          } else {
            const z = M27.zhang(s.filler, name), lens = [8, 32, 64], zL = (L) => SZ / 2 - ((Math.log(L) - Math.log(8)) / (Math.log(64) - Math.log(8))) * SZ, yA = (acc) => Math.max(0.02, (acc / 100) * H);
            const sig = PK().zhang2026.signifikan_bonferroni, ribA = [], ribT = [];
            lens.forEach((L, k) => {
              const zz = zL(L), ha = yA(z.akhir[k]), ht = yA(z.tengah[k]);
              v.box({ size: [0.3, ha, 0.3], pos: [x0 + 0.88 * SX, ha / 2, zz], color: '--green', opacity: 0.9, tip: `<b>${esc(name)}</b> · ${L}K · tugas di <b>akhir</b>: ${z.akhir[k]}%` });
              v.box({ size: [0.3, ht, 0.3], pos: [x0 + 0.5 * SX, ht / 2, zz], color: '--orange', opacity: 0.9, tip: `<b>${esc(name)}</b> · ${L}K · tugas di <b>tengah</b>: ${z.tengah[k]}% (selisih ${sgn(z.tengah[k] - z.akhir[k])} poin)` });
              if (s.filler === 'with_solutions' && sig.includes(`${name} ${L}K`)) v.label('*', [x0 + 0.5 * SX, ht + 0.2, zz], { cls: 'plain' });
              if (i === 0) v.label(`${L}K`, [x0 - 0.3, 0.05, zz], { cls: 'plain small' });
              ribA.push([x0 + 0.88 * SX, ha + 0.01, zz]); ribT.push([x0 + 0.5 * SX, ht + 0.01, zz]);
            });
            [[ribA, '--green'], [ribT, '--orange']].forEach(([pts, col]) => { for (let q = 0; q < pts.length - 1; q++) v.tube([pts[q], pts[q + 1]], { radius: 0.025, color: col }); }); // pita lurus antar titik data (tanpa lengkung interpolasi)
            v.label('tengah', [x0 + 0.5 * SX, -0.18, SZ / 2 + 0.3], { cls: 'plain small' }); v.label('akhir', [x0 + 0.88 * SX, -0.18, SZ / 2 + 0.3], { cls: 'plain small' });
            v.label(name, [cx, H + 0.35, -SZ / 2], { cls: 'small' });
            out.push(stat(z.tengah.map((t, k) => sgn(t - z.akhir[k])).join(' / '), `${name}: tengah − akhir (8K/32K/64K)`, i === 0 ? 'acc' : ''));
            box.expandByPoint(new v.THREE.Vector3(x0 - 0.5, -0.35, SZ / 2 + 0.45)); box.expandByPoint(new v.THREE.Vector3(x0 + SX + 0.1, H + 0.55, -SZ / 2));
          }
        });
        // sumbu akurasi di kiri petak pertama
        const xa = total / 2 + 0.18, ticks = s.mode === '2023' ? [30, 55, 80] : [0, 50, 100], yT = (t) => (s.mode === '2023' ? ((t - 30) / 50) * H : (t / 100) * H);
        v.line([[xa, 0, -SZ / 2], [xa, H, -SZ / 2]], { color: '--muted' });
        ticks.forEach((t) => v.label(`${t}%`, [xa + 0.3, yT(t), -SZ / 2], { cls: 'plain small' }));
        if (s.mode === '2023') { v.label('awal', [-total / 2 + 0.1, -0.18, SZ / 2 + 0.3], { cls: 'plain small' }); v.label('akhir', [-total / 2 + SX - 0.1, -0.18, SZ / 2 + 0.3], { cls: 'plain small' }); }
        box.expandByPoint(new v.THREE.Vector3(xa + 0.6, H + 0.2, -SZ / 2));
        v.fit(box, 1.04, s.mode === '2023' ? [0.35, 0.55, 1] : [0.42, 0.78, 1]);
      }
      r('out').innerHTML = out.join('');
      r('info').innerHTML = s.mode === '2023'
        ? `<h4>QA multi-dokumen (Liu dkk.)</h4><p class="small">Bola = angka tabel paper (posisi 1, 5, 10, … dari 10/20/30 dokumen). Permukaan = interpolasi linear di browser. Bidang merah muda = akurasi tanpa dokumen.</p>${infoHtml}`
        : `<h4>GSM8K di filler (Zhang dkk.)</h4><p class="small mb0">Batang hijau = tugas di akhir konteks, oranye = di tengah; garis = pita yang menghubungkan 8K, 32K, 64K. Paper hanya menguji dua posisi, jadi tidak ada permukaan. N = 50 per sel, seed 42. ${s.filler === 'with_solutions' ? '* = lolos uji Fisher berkoreksi Bonferroni (keterangan Tabel 1).' : 'Filler questions_only_v2 (Tabel 16) hanya diuji pada 4 rilis baru.'} Tugas berbeda dari mode 2023: akurasi tidak bisa dibandingkan langsung.</p>`;
    };
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c=mode]') || e.target.closest('[data-c=filler]')) renderModels(); if (!e.target.closest('[data-role=models]')) build(); });
    renderModels(); build();
    if (!v) r('out').innerHTML = stat('WebGL tidak tersedia', 'lihat Gambar 27.3 untuk data yang sama', 'bad');
  });

  /* =====================================================================
     LAB — Kalkulator Prompt Caching (kalkulator + tokenisasi o200k di browser)
     ===================================================================== */
  VAI.lab('lab-prompt-caching', (el) => {
    const { c, r } = kit(el);
    let res = null, fd = null, scn = 'awal';
    const rebuildTTL = () => {
      const m = CACHE_MODELS[c('model').value], seg = c('ttl'), cur = segVal(seg), keep = m.ttl.some((t) => t[0] === cur) ? cur : m.ttl[0][0];
      seg.innerHTML = m.ttl.map((t) => `<button type="button" data-value="${t[0]}">${t[1]}</button>`).join('');
      setSeg(seg, keep);
    };
    const cost = Plot.mount(r('cost'), ({ ctx, w, h, theme }) => {
      if (!res) return;
      const n = res.cumT.length, ymax = Math.max(res.cumT[n - 1], res.cumD[n - 1]) * 1.08 || 1, narrow = w < 520;
      const legC = [{ label: `tanpa cache ${usd(res.tanpa)}`, color: theme.muted, dash: [5, 4] }, { label: `dengan cache ${usd(res.dengan)}`, color: theme.accent }, { label: 'tulis', color: theme.red, mark: 'dot' }, { label: 'baca', color: theme.green, mark: 'dot' }], legCN = Plot.legendRows(ctx, legC, w - 24, theme).length;
      const a = Plot.area(w, h, { l: narrow ? 48 : 58, r: 12, t: 30 + (legCN - 1) * 16, b: 38 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [n > 1 ? 1 : 0.5, n > 1 ? n : 1.5], y: [0, ymax], xlabel: 'permintaan ke-', ylabel: narrow ? '' : 'biaya kumulatif (USD)', theme, yfmt: (v) => '$' + Plot.fmt(v), xthin: true });
      const xs = res.cumT.map((_, i) => i + 1);
      Plot.line(ctx, xs, res.cumT, sx, sy, { color: theme.muted, width: 2, dash: [5, 4], clip: a });
      Plot.line(ctx, xs, res.cumD, sx, sy, { color: theme.accent, width: 2.4, clip: a });
      const every = Math.max(1, Math.ceil(n / 60));
      res.ev.forEach((e, i) => { if (i % every && i !== n - 1 && e !== 1) return; if (e === 0) return; Plot.dot(ctx, sx(i + 1), sy(res.cumD[i]), n > 80 ? 2 : 3.2, e === 1 ? theme.red : theme.green); });
      Plot.legendWrap(ctx, legC, 12, 16, w - 24, theme);
    }, { height: 290 });
    const tokP = Plot.mount(r('tok'), ({ ctx, w, h, theme }) => {
      if (!fd) { Plot.text(ctx, 'memuat tokenizer o200k…', 10, 22, { theme, size: 12, color: theme.muted }); return; }
      const t = tok(), lab = SCN[scn].label, size = w < 520 ? 11 : 12, maxW = w - 16;
      const mk = (ids) => t.tokens(ids).map((q, k) => ({ text: q.text == null ? '�' : q.text, color: k < fd.i ? theme.green : theme.red }));
      const A = mk(fd.ea), B = mk(fd.eb);
      let y = 18;
      Plot.text(ctx, Plot.fitText(ctx, [`Versi 1 (${lab[0]}): ${fd.na} token`, `V1: ${fd.na} token`], maxW, { size: 12, weight: 650, theme }), 8, y, { theme, size: 12, weight: 650, color: theme.ink2 });
      const r1 = Plot.tokens(ctx, A, 8, y + 8, maxW, { theme, size, pad: 3, gap: 2, rowGap: 3, alpha: 0.2 });
      y += 8 + r1.height + 22;
      Plot.text(ctx, Plot.fitText(ctx, [`Versi 2 (${lab[1]}): ${fd.nb} token`, `V2: ${fd.nb} token`], maxW, { size: 12, weight: 650, theme }), 8, y, { theme, size: 12, weight: 650, color: theme.ink2 });
      const r2 = Plot.tokens(ctx, B, 8, y + 8, maxW, { theme, size, pad: 3, gap: 2, rowGap: 3, alpha: 0.2 });
      y += 8 + r2.height + 20;
      Plot.text(ctx, Plot.fitText(ctx, [`hijau = ${fd.i} token awalan identik (bisa dibaca dari cache) · merah = dihitung dan ditulis ulang`, `${fd.i} token identik (hijau)`], maxW, { size: 11.5, theme }), 8, y, { theme, size: 11.5, color: theme.muted });
      const need = y + 10; if (Math.abs(need - h) > 3) requestAnimationFrame(() => tokP.setHeight(need));
    }, { height: 260 });
    const update = () => {
      const mk = c('model').value, m = CACHE_MODELS[mk], ttl = segVal(c('ttl')) || 'a', P = +c('P').value, n = +c('n').value, gap = +c('gap').value;
      res = M27.cacheSim(mk, ttl, P, n, gap);
      setOut(c('P'), nf(P)); setOut(c('n'), nf(n)); setOut(c('gap'), nfx(gap, 1) + ' menit');
      cost.redraw();
      const hem = res.hemat, out = [stat(usd(res.tanpa), `tanpa cache (${n} permintaan)`), stat(usd(res.dengan), 'dengan cache', 'acc'), stat((hem >= 0 ? '' : '−') + nf(Math.abs(hem), 2) + '%', hem >= 0 ? 'hemat' : 'LEBIH MAHAL', hem >= 0 ? 'good' : 'bad'), stat(`${res.writes} / ${res.reads}`, 'tulis / baca'), stat(res.w > 1 ? nfx(res.breakeven, 4) : '—', res.w > 1 ? `titik impas n* (w ${nfx(res.w, 2)}, c ${nfx(res.c, 3)})` : 'titik impas (tanpa tarif tulis)', 'cyan')];
      if (res.on) out.push(stat(`${nf(ttft(P + 500), 1)} → ${nf(ttft(500), 1)} dtk`, 'waktu ke token pertama, ilustratif'));
      r('out').innerHTML = out.join('');
      const warn = !res.on && P > 0 ? `<p class="small mb0" style="color:var(--red)"><b>Di bawah minimum ${nf(m.min)} token:</b> diproses tanpa cache, tanpa error.</p>` : '';
      const ttlNote = gap > res.ttlMin && res.on ? `<p class="small mb0" style="color:var(--red)">Jeda ${nfx(gap, 1)} menit &gt; TTL ${res.ttlName}: setiap permintaan menulis ulang.</p>` : '';
      const longNote = res.L ? `<p class="small mb0">P + sufiks melewati ambang ${nf(m.long.thr)}: tarif panjang $${nfx(m.long.pIn, 2)}/$${nfx(m.long.pOut, 2)} dipakai.</p>` : '';
      r('info').innerHTML = `<h4>${esc(m.name)}</h4><p class="small mb0">${m.rule}</p>${warn}${ttlNote}${longNote}<p class="small muted mb0" style="margin-top:6px">Latensi rujukan (Anthropic, beta 14 Agu 2024, era Claude 3.5 Sonnet): 100K token 11,5 → 2,4 dtk; many-shot 10K 1,6 → 1,1 dtk; 10 giliran ±10 → ±2,5 dtk. Angka "ilustratif" di readout = 2,4 dtk + 0,091 ms × token tak ter-cache.</p>`;
    };
    const updTok = () => { scn = segVal(c('scn')) || 'awal'; const [a, b] = SCN[scn].pair(); fd = M27.firstDiff(a, b); tokP.redraw(); };
    c('model').addEventListener('change', () => { rebuildTTL(); update(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') update(); }, 16));
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c=ttl]')) update(); if (e.target.closest('[data-c=scn]')) updTok(); });
    rebuildTTL(); update();
    setTimeout(() => { try { updTok(); } catch (err) { console.error(err); } }, 30);
  });

  /* =====================================================================
     LAB — Simulator Compaction (simulasi deterministik, kembar code/compaction_sim.py)
     ===================================================================== */
  const cu = (t) => 60 + ((37 * t) % 90), ca = (t) => 180 + ((53 * t) % 240), cr = (t) => (t % 4 === 0 ? 900 : 0), ctt = (t) => cu(t) + ca(t) + cr(t);
  const CFACTS = [['F1', 1, 'Nama pengguna: Sari', 3, 8, 29], ['F2', 2, 'Anggaran total Rp12 juta', 3, 10, 25], ['F3', 3, 'Alergi kacang', 3, 6, 27], ['F4', 5, 'Lebih suka kereta daripada pesawat', 2, 10, 22], ['F5', 7, 'Berangkat 14 Februari', 3, 8, 28], ['F6', 9, 'Hotel dekat Malioboro', 2, 8, 24], ['F7', 12, 'Kode booking KA-7731', 2, 9, 30], ['F8', 15, 'Tidak suka tempat ramai', 1, 8, 26], ['F9', 18, 'Ingin mencoba gudeg', 1, 7, 23], ['F10', 20, 'Dua anak ikut', 2, 6, 29]];
  M27.turnTokens = ctt; M27.cu = cu; M27.ca = ca;
  /** Strategi: penuh | potong | ringkas | catatan. Identik dengan compaction_sim.simulate (integer). */
  M27.compSim = (strategy, { L = 4000, k = 3, cap = 40, thr = 2 } = {}) => {
    let win = [], summ = [], notes = [];
    const log = [], states = [], surv = {}, sumW = () => win.reduce((s2, j) => s2 + ctt(j), 0);
    for (let t = 1; t <= 30; t++) {
      let extra = 0;
      if (strategy === 'ringkas' && summ.length) extra = 60 + summ.reduce((s2, f) => s2 + f[4], 0);
      if (strategy === 'catatan' && notes.length) extra = 30 + notes.reduce((s2, f) => s2 + f[4], 0);
      const hist = sumW(), inp = 600 + extra + hist + cu(t);
      log.push(inp); states.push({ win: win.slice(), summ: summ.map((f) => f[0]), notes: notes.map((f) => f[0]), extra, hist, inp });
      CFACTS.forEach((f) => { if (f[5] === t) surv[f[0]] = win.includes(f[1]) || summ.includes(f) || notes.includes(f); });
      win.push(t);
      if (strategy === 'catatan') { CFACTS.forEach((f) => { if (f[1] === t && f[3] >= thr) notes.push(f); }); win = win.slice(-k); }
      else if (strategy === 'potong') { while (sumW() > L) win.shift(); }
      else if (strategy === 'ringkas' && sumW() > L) {
        const old = win.slice(0, Math.max(0, win.length - k)); win = win.slice(-k);
        const cand = summ.concat(old.flatMap((j) => CFACTS.filter((f) => f[1] === j))).sort((x, y) => y[3] - x[3] || x[1] - y[1]);
        summ = []; let used = 0; cand.forEach((f) => { if (used + f[4] <= cap) { summ.push(f); used += f[4]; } });
        summ.sort((x, y) => x[1] - y[1]);
      }
    }
    const lostAt = {};
    CFACTS.forEach((f) => { lostAt[f[0]] = null; for (let t = f[1] + 1; t <= 30; t++) { const sx = states[t - 1]; if (!(sx.win.includes(f[1]) || sx.summ.includes(f[0]) || sx.notes.includes(f[0]))) { lostAt[f[0]] = t; break; } } });
    return { log, states, surv, lostAt, total: log.reduce((a, b) => a + b, 0), maks: Math.max(...log), selamat: Object.values(surv).filter(Boolean).length };
  };
  VAI.lab('lab-compaction', (el) => {
    const { c, r } = kit(el);
    let res = null, full = M27.compSim('penuh'), pick = null, badges = [];
    const st = () => ({ strat: segVal(c('strat')) || 'ringkas', L: +c('L').value, k: +c('k').value, cap: +c('cap').value, thr: +(segVal(c('thr')) || 2), turn: +c('turn').value });
    const PRI = (th) => ({ 3: th.accent, 2: th.cyan, 1: th.muted });
    const tl = Plot.mount(r('tl'), ({ ctx, w, h, theme }) => {
      if (!res) return;
      const s = st(), x0 = 10, bw = w - 20, total = 18630, T = s.turn, sx = res.states[T - 1], pri = PRI(theme), fs = w < 520 ? 11 : 12;
      Plot.text(ctx, Plot.fitText(ctx, [`Konteks saat giliran ${T}: ${nf(sx.inp)} token input`, `Giliran ${T}: ${nf(sx.inp)} token`], bw, { size: fs + 0.5, weight: 650, theme }), x0, 16, { theme, size: fs + 0.5, weight: 650, color: theme.ink2 });
      const y = 28, bh = 26; let x = x0; const pos = {};
      for (let t = 1; t <= 30; t++) {
        const ww = (bw * ctt(t)) / total; pos[t] = [x, ww];
        let fill = null, alpha = 1;
        if (t < T) { if (sx.win.includes(t)) { fill = theme.orange; alpha = 0.85; } else { fill = theme.muted; alpha = 0.22; } }
        else if (t === T) { fill = theme.accent; alpha = 0.5; }
        if (fill) { ctx.fillStyle = fill; ctx.globalAlpha = alpha; ctx.fillRect(x + 0.5, y, Math.max(1, ww - 1), bh); ctx.globalAlpha = 1; }
        else { ctx.strokeStyle = theme.line2; ctx.lineWidth = 1; ctx.strokeRect(x + 1, y + 0.5, Math.max(1, ww - 2), bh - 1); }
        x += ww;
      }
      Plot.text(ctx, '1', x0, y + bh + 12, { theme, size: 10.5, color: theme.muted }); Plot.text(ctx, '30', x0 + bw, y + bh + 12, { theme, size: 10.5, color: theme.muted, align: 'right' });
      // lencana fakta, merata, dengan garis ke gilirannya
      const by = y + bh + 40, bwid = Math.min(54, (bw - 9 * 4) / 10), gap = (bw - 10 * bwid) / 9, bhh = 22; badges = [];
      CFACTS.forEach((f, i) => {
        const bx = x0 + i * (bwid + gap), [tx, tw] = pos[f[1]], ok = res.surv[f[0]], selp = pick === f[0];
        ctx.strokeStyle = selp ? theme.ink : theme.line2; ctx.lineWidth = selp ? 1.6 : 1; ctx.beginPath(); ctx.moveTo(tx + tw / 2, y + bh); ctx.lineTo(bx + bwid / 2, by); ctx.stroke();
        ctx.fillStyle = ok ? pri[f[3]] : theme.muted; ctx.globalAlpha = ok ? 0.85 : 0.3; Plot.rrect(ctx, bx, by, bwid, bhh, 5); ctx.fill(); ctx.globalAlpha = 1;
        if (selp) { ctx.strokeStyle = theme.ink; ctx.lineWidth = 2; Plot.rrect(ctx, bx - 1, by - 1, bwid + 2, bhh + 2, 6); ctx.stroke(); }
        Plot.text(ctx, f[0] + (ok ? ' ✓' : ' ×'), bx + bwid / 2, by + 15, { theme, size: bwid < 40 ? 10 : 11.5, weight: 700, align: 'center', color: ok ? theme.bg : theme.ink2 });
        badges.push({ x: bx, y: by, w: bwid, h: bhh, id: f[0] });
      });
      let yy = by + bhh + 20;
      const ex = s.strat === 'ringkas' ? `ringkasan (${sx.summ.length ? sx.summ.join(', ') : 'kosong'}) + overhead ${sx.extra ? 60 : 0}` : s.strat === 'catatan' ? `catatan.md (${sx.notes.length ? sx.notes.join(', ') : 'kosong'}) + overhead ${sx.extra ? 30 : 0}` : s.strat === 'potong' ? `hanya giliran yang muat L = ${nf(s.L)}` : 'semua giliran dikirim ulang';
      Plot.text(ctx, Plot.fitText(ctx, [`isi tambahan: ${ex}`, ex], bw, { size: 11.5, theme }), x0, yy, { theme, size: 11.5, color: theme.ink2 });
      const legItems = [{ label: 'verbatim di konteks', color: theme.orange, mark: 'box' }, { label: 'sudah dibuang', color: theme.line2, mark: 'box' }, { label: 'giliran sekarang', color: theme.accent, mark: 'box' }, { label: 'fakta penting 3', color: theme.accent, mark: 'dot' }, { label: 'penting 2', color: theme.cyan, mark: 'dot' }, { label: 'penting 1', color: theme.muted, mark: 'dot' }];
      const lr = Plot.legendWrap(ctx, legItems, x0, yy + 18, bw, theme);
      const need = yy + 14 + lr * 16; if (Math.abs(need - h) > 3) requestAnimationFrame(() => tl.setHeight(need));
    }, { height: 170 });
    const tk = Plot.mount(r('tok'), ({ ctx, w, h, theme }) => {
      if (!res) return;
      const s = st(), legT = [{ label: `tanpa compaction (total ${nf(full.total)})`, color: theme.muted }, { label: `${s.strat} (total ${nf(res.total)})`, color: theme.accent }], legTN = Plot.legendRows(ctx, legT, w - 24, theme).length;
      const a = Plot.area(w, h, { l: w < 520 ? 44 : 56, r: 12, t: 28 + (legTN - 1) * 16, b: 36 }), ymax = Math.max(...full.log) * 1.06;
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, 30], y: [0, ymax], xlabel: 'giliran', ylabel: w < 520 ? '' : 'token input', theme });
      const xs = full.log.map((_, i) => i + 1);
      ctx.save(); ctx.beginPath(); ctx.moveTo(sx(1), sy(0)); xs.forEach((x, i) => ctx.lineTo(sx(x), sy(full.log[i]))); ctx.lineTo(sx(30), sy(0)); ctx.closePath(); ctx.fillStyle = theme.muted; ctx.globalAlpha = 0.18; ctx.fill(); ctx.restore();
      Plot.line(ctx, xs, full.log, sx, sy, { color: theme.muted, width: 1.4, clip: a });
      Plot.line(ctx, xs, res.log, sx, sy, { color: theme.accent, width: 2.4, clip: a });
      Plot.vline(ctx, a, sx(s.turn), theme.ink2, [3, 3]);
      Plot.legendWrap(ctx, legT, 12, 16, w - 24, theme);
    }, { height: 220 });
    const info = () => {
      const s = st(), rows = CFACTS.map((f) => { const ok = res.surv[f[0]], la = res.lostAt[f[0]], sel = pick === f[0]; return `<tr${sel ? ' style="background:var(--accent-soft)"' : ''} data-f="${f[0]}"><td><b>${f[0]}</b> ${esc(f[2])}</td><td>${ok ? '✓' : '×'}</td><td class="small">${la ? 'hilang sejak g' + la : 'tetap ada'}</td></tr>`; }).join('');
      const p = pick ? CFACTS.find((f) => f[0] === pick) : null;
      const head = p ? `<p class="small mb0"><b>${p[0]}</b> "${esc(p[2])}" (penting ${p[3]}) muncul di giliran ${p[1]} dan ditanya lagi di giliran ${p[5]}: <b>${res.surv[p[0]] ? 'selamat' : 'hilang'}</b>${res.lostAt[p[0]] ? `; sudah tidak ada di konteks sejak giliran ${res.lostAt[p[0]]}` : ''}.</p>` : '<p class="small muted mb0">Klik lencana atau baris untuk melihat kapan sebuah fakta hilang.</p>';
      r('info').innerHTML = `<h4>10 fakta</h4>${head}<table style="margin-top:6px">${rows}</table>`;
    };
    const update = () => {
      const s = st(); showBy(el, s.strat);
      res = M27.compSim(s.strat, s);
      setOut(c('L'), nf(s.L)); setOut(c('k'), String(s.k)); setOut(c('cap'), nf(s.cap) + ' token'); setOut(c('turn'), String(s.turn));
      tl.redraw(); tk.redraw(); info();
      const red = 100 * (1 - res.total / full.total);
      r('out').innerHTML = [stat(`${res.selamat}/10`, 'fakta selamat saat ditanya', res.selamat === 10 ? 'good' : res.selamat <= 3 ? 'bad' : 'acc'), stat(nf(res.total), `total input 30 giliran (${red >= 0 ? '−' : '+'}${nf(Math.abs(red), 0)}% vs penuh)`, 'cyan'), stat(nf(res.maks), 'input maksimum per giliran'), stat(nf(res.states[s.turn - 1].inp), `input giliran ${s.turn}`)].join('');
    };
    r('tl').addEventListener('click', (e) => { const p = tl.pos(e), b = badges.find((q) => p.x >= q.x && p.x <= q.x + q.w && p.y >= q.y && p.y <= q.y + q.h); if (b) { pick = pick === b.id ? null : b.id; tl.redraw(); info(); } });
    r('tl').addEventListener('mousemove', (e) => { const p = tl.pos(e); r('tl').style.cursor = badges.some((q) => p.x >= q.x && p.x <= q.x + q.w && p.y >= q.y && p.y <= q.y + q.h) ? 'pointer' : ''; });
    r('info').addEventListener('click', (e) => { const tr = e.target.closest('tr[data-f]'); if (tr) { pick = pick === tr.dataset.f ? null : tr.dataset.f; tl.redraw(); info(); } });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') update(); }, 16));
    el.addEventListener('change', (e) => { if (e.target.closest('.seg')) update(); });
    update();
  });

  /* ---------- selftest: nilai acuan dari riset R27 §7 dan skrip code/ (Python), bukan dari kode lab ini ---------- */
  M27.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    // lab-anggaran-konteks (vektor uji §7.1)
    const ag = M27.budget('opus', BUDGET_PRESETS.agent);
    row('lab-anggaran-konteks', 'Opus 5.6 agent coding: tool', ag.tools, 56568, 0);
    row('lab-anggaran-konteks', 'Opus 5.6 agent coding: terpakai', ag.used, 197068, 0);
    row('lab-anggaran-konteks', 'Opus 5.6 agent coding: sisa', ag.free, 802932, 0);
    const as = M27.budget('astra', Object.assign({}, BUDGET_PRESETS.agent, { bash: false, editor: false, docs: 120000 }));
    row('lab-anggaran-konteks', 'Astra + dokumen 120.000: input', as.input, 275484, 0);
    row('lab-anggaran-konteks', 'Astra: peringatan tarif panjang (1 = ya)', as.warn.includes('long') ? 1 : 0, 1, 0);
    const hk = M27.budget('haiku', BUDGET_PRESETS.chat), hk2 = M27.budget('haiku', Object.assign({}, BUDGET_PRESETS.chat, { docs: 63000 }));
    row('lab-anggaran-konteks', 'Haiku 5.5 chatbot: input (tanpa peringatan)', hk.input + (hk.warn.length ? 1e9 : 0), 97286, 0);
    row('lab-anggaran-konteks', 'Haiku 5.5 dokumen 63.000: input > 100K', hk2.warn.includes('long') ? hk2.input : -1, 100286, 0);
    row('lab-anggaran-konteks', 'Qwen2.5-0.5B lokal: sisa', M27.budget('qwen', BUDGET_PRESETS.lokal).free, 10768, 0);
    row('lab-anggaran-konteks', 'stories260K: sisa (512 penuh)', M27.budget('s260', BUDGET_PRESETS.mini).free, 0, 0);
    // lab-prompt-caching (vektor uji §7.3)
    const c1 = M27.cacheSim('opus', 'a', 50000, 20, 2);
    row('lab-prompt-caching', 'Opus 5 menit: tanpa cache $', c1.tanpa, 4.36, 1e-9);
    row('lab-prompt-caching', 'Opus 5 menit: dengan cache $', c1.dengan, 0.8, 1e-9);
    row('lab-prompt-caching', 'Opus 5 menit: hemat %', c1.hemat, 81.65, 0.005);
    row('lab-prompt-caching', 'jeda 6 menit (> TTL): dengan cache $', M27.cacheSim('opus', 'a', 50000, 20, 6).dengan, 5.36, 1e-9);
    row('lab-prompt-caching', 'TTL 1 jam, jeda 6: dengan cache $', M27.cacheSim('opus', 'b', 50000, 20, 6).dengan, 0.95, 1e-9);
    row('lab-prompt-caching', 'Astra 30 menit: dengan cache $', M27.cacheSim('astra', 'a', 50000, 20, 2).dengan, 1.6, 1e-9);
    row('lab-prompt-caching', 'Luna 30 menit: dengan cache $', M27.cacheSim('luna', 'a', 50000, 20, 2).dengan, 0.02475, 1e-9);
    row('lab-prompt-caching', 'Gemini Carbon implisit: dengan cache $', M27.cacheSim('carbon', 'a', 50000, 20, 2).dengan, 0.75, 1e-9);
    row('lab-prompt-caching', 'titik impas w 2, c 0,1', M27.breakeven(2, 0.1), 2.1111, 1e-4);
    row('lab-prompt-caching', 'titik impas w 2,5, c 0,05', M27.breakeven(2.5, 0.05), 2.5789, 1e-4);
    row('lab-prompt-caching', 'P = 500 < minimum 512: tanpa cache (1 = tidak aktif)', M27.cacheSim('opus', 'a', 500, 20, 2).on ? 0 : 1, 1, 0);
    try {
      const d1 = M27.firstDiff(...SCN.awal.pair()), d2 = M27.firstDiff(...SCN.akhir.pair()), d3 = M27.firstDiff(...SCN.spasi.pair());
      row('lab-prompt-caching', 'o200k jam di awal: token identik (dari 77)', d1.i + (d1.na === 77 ? 0 : 1000), 14, 0);
      row('lab-prompt-caching', 'o200k jam di akhir: token identik (dari 77)', d2.i, 75, 0);
      row('lab-prompt-caching', 'o200k spasi ganda: indeks beda (61 vs 62 token)', d3.i + (d3.na === 61 && d3.nb === 62 ? 0 : 1000), 42, 0);
    } catch (e) { row('lab-prompt-caching', 'tokenizer o200k dimuat: ' + e.message, 0, 1, 0); }
    // lab-compaction (vektor uji §7.4)
    [['penuh', {}, 287385, 18900, 10], ['potong', {}, 112935, 4677, 1], ['ringkas', {}, 97321, 4346, 6], ['catatan', {}, 76093, 3162, 8], ['ringkas', { cap: 80 }, 97785, 4346, 10], ['potong', { L: 8000 }, 197415, 8702, 3]].forEach(([s2, o, tot, mx, sv]) => {
      const q = M27.compSim(s2, o), lab = s2 + (o.cap ? ' cap 80' : o.L ? ' L 8.000' : '');
      row('lab-compaction', `${lab}: total input`, q.total, tot, 0);
      row('lab-compaction', `${lab}: input maks / fakta selamat`, q.maks * 100 + q.selamat, mx * 100 + sv, 0);
    });
    row('lab-compaction', 'u(1..5) = 97,134,81,118,65', [1, 2, 3, 4, 5].map(cu).join(',') === '97,134,81,118,65' ? 1 : 0, 1, 0);
    row('lab-compaction', 'total riwayat 30 giliran', Array.from({ length: 30 }, (_, i) => ctt(i + 1)).reduce((a, b) => a + b, 0), 18630, 0);
    // lab-sensitivitas-prompt (vektor uji §7.5, sidecar)
    const s1 = M27.spFind('urutan', 'F1', [4, 0, 5, 1]), s2 = M27.spFind('urutan', 'F1', [1, 0, 5, 4]), sb = M27.spFind('urutan', 'F4', [1, 4, 0, 5]), sw = M27.spFind('urutan', 'F2', [0, 1, 4, 5]);
    row('lab-sensitivitas-prompt', 'F1 [4,0,5,1]: benar', s1.benar, 47, 0);
    row('lab-sensitivitas-prompt', 'F1 [4,0,5,1]: massa label', s1.massa_label, 0.8791, 1e-4);
    row('lab-sensitivitas-prompt', 'F1 [1,0,5,4]: prediksi positif', s2.frac_pred_positif, 0.4167, 1e-4);
    const mc = M27.spMc(sb, sw);
    row('lab-sensitivitas-prompt', 'F4 [1,4,0,5] vs F2 [0,1,4,5]: b01', mc.b01 * 10 + mc.b10, 60, 0);
    row('lab-sensitivitas-prompt', 'McNemar eksak p', mc.p, 0.03125, 1e-9);
    row('lab-sensitivitas-prompt', 'Wilson 43/48 bawah (%)', M27.wilson(43).lo * 100, 77.8, 0.05);
    row('lab-sensitivitas-prompt', 'Wilson 48/48 bawah (%)', M27.wilson(48).lo * 100, 92.6, 0.05);
    row('lab-sensitivitas-prompt', 'zero-shot F5: benar', M27.spFind('zeroshot', 'F5', []).benar, 45, 0);
    row('lab-sensitivitas-prompt', 'k = 8 dua urutan: 43 vs 48', M27.spFind('jumlah', 'F1', [4, 5, 3, 1, 0, 2, 6, 7]).benar * 100 + M27.spFind('jumlah', 'F1', [4, 6, 0, 5, 7, 3, 1, 2]).benar, 4348, 0);
    const f1p = M27.spVariants().filter((v) => v.exp === 'urutan' && v.fmt === 'F1' && v.last === 'positif');
    row('lab-sensitivitas-prompt', 'F1 contoh terakhir positif: akurasi rata-rata %', (100 * mean(f1p.map((v) => v.benar))) / 48, 97.57, 0.01);
    // lab-posisi-konteks-3d (vektor uji §7.2)
    row('lab-posisi-konteks-3d', 'posisi relatif 20 dok, indeks 2', M27.relPos(20)[2], 0.4737, 1e-4);
    row('lab-posisi-konteks-3d', 'GPT-3.5 16K, 20 dok, x = 0,5', M27.rowAt('GPT-3.5-Turbo (16K)', 20, 0.5), 54.23, 0.005);
    row('lab-posisi-konteks-3d', 'GPT-3.5 16K, x = 0, 2.200 token', M27.surf('GPT-3.5-Turbo (16K)', 0, 2200), 76.207, 0.001);
    row('lab-posisi-konteks-3d', 'kedalaman U GPT-3.5 30 dok', M27.uDepth('GPT-3.5-Turbo (16K)')[2], 22.9, 1e-9);
    row('lab-posisi-konteks-3d', 'kedalaman U Claude-1.3 20 dok', M27.uDepth('Claude-1.3 (100K)')[1], 4.1, 1e-9);
    row('lab-posisi-konteks-3d', 'MiMo-v2-Flash tengah 64K (with_solutions)', M27.zhang('with_solutions', 'MiMo-v2-Flash').tengah[2], 8, 0);
    row('lab-posisi-konteks-3d', 'DeepSeek-V4-Pro tengah 8K (questions_only_v2)', M27.zhang('questions_only_v2', 'DeepSeek-V4-Pro').tengah[0], 68, 0);
    return out;
  };
})();
