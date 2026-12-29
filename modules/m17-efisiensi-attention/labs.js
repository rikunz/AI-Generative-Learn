/* =========================================================================
   M17 · Efisiensi Attention — lab interaktif.
   Sumber angka: (1) dihitung di browser dari rumus (kalkulator, jendela, flash, mainan sink);
   (2) aset nyata: stories260K dijalankan dengan LM (lab-gqa-3d, lab-mla), gpt2-attn (lab-attention-sink),
       nanowhale-artefak (lab-mla), konfig-model (lab-kalkulator-kv);
   (3) data bersumber bertanggal: sidecar research/data/R17-efisiensi-attention.json (preset, data pembanding).
   Selftest: VAI.m17.selftest() → [{lab, name, got, exp, tol, pass}] terhadap vektor uji R17 §7 dan skrip code/.
   ========================================================================= */
(function () {
  'use strict';
  const M17 = (VAI.m17 = VAI.m17 || {});
  const GIB = 2 ** 30, MIB = 2 ** 20, KIB = 1024;
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  /** angka gaya Indonesia: koma desimal, titik ribuan, minus tipografis */
  const nf = (v, d = 2) => { if (v == null || !isFinite(v)) return '–'; const s = Math.abs(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }); return (v < 0 && s !== '0' ? '−' : '') + s; };
  const fx = (v, d) => { const r = Math.abs(v) < 0.5 * 10 ** -d ? 0 : v; const s = Math.abs(r).toFixed(d).replace('.', ','); return (r < 0 ? '−' : '') + s; };
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const sci = (v, d = 1) => { if (v === 0) return '0'; const e = Math.floor(Math.log10(Math.abs(v))); if (e >= -3 && e < 5) return nf(v, Math.max(d, 2 - e)); const m = v / 10 ** e; return fx(m, d) + '·10' + String(e).split('').map((ch) => SUP[ch]).join(''); };
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const segVal = (seg) => seg.dataset.value || (seg.querySelector('button.on') || seg.querySelector('button')).dataset.value;
  const setSeg = (seg, v) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === String(v); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = String(v); };
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const dig = (v) => (v < 10 ? 3 : v < 100 ? 2 : v < 1000 ? 1 : 0);
  /** memori: biner (KiB/MiB/GiB/TiB) atau desimal (kB/MB/GB/TB) */
  const mem = (b, unit = 'gib') => {
    if (unit === 'gb') { const U = [[1e12, 'TB'], [1e9, 'GB'], [1e6, 'MB'], [1e3, 'kB']]; for (const [s, n] of U) if (b >= 0.5 * s) return nf(b / s, dig(b / s)) + ' ' + n; return nf(b, 0) + ' byte'; }
    const U = [[2 ** 40, 'TiB'], [GIB, 'GiB'], [MIB, 'MiB'], [KIB, 'KiB']];
    for (const [s, n] of U) if (b >= 0.5 * s) return nf(b / s, dig(b / s)) + ' ' + n;
    return nf(b, 0) + ' byte';
  };
  const fmtT = (t) => (t >= 1048576 ? nf(t / 1048576, 2) + 'M' : t >= 1024 ? nf(t / 1024, 1) + 'K' : String(t));

  /* =====================================================================
     DATA & INTI KALKULATOR (dipakai hero, kalkulator, jendela, selftest)
     Sumber: sidecar R17 kv_presets (config.json resmi, 24 Des 2026). groups = [[n_layer, n_kv, d_k, d_v, W|null]],
     mla = [L, d_c, d_R]. param = jumlah parameter (bobot bf16 = param × 2); gib = bobot bf16 dari tabel riset.
     ===================================================================== */
  const PRESETS = [
    { id: 'llama31-8b', nama: 'Llama 3.1 8B', tipe: 'GQA 32/8', H: 32, groups: [[32, 8, 128, 128, null]], param: 8030261248, ctx: 131072, cfg: 'llama-3.1-8b' },
    { id: 'llama2-7b', nama: 'Llama 2 7B', tipe: 'MHA 32/32', H: 32, groups: [[32, 32, 128, 128, null]], param: 6738415616, ctx: 4096 },
    { id: 'qwen3-8b', nama: 'Qwen3-8B', tipe: 'GQA 32/8', H: 32, groups: [[36, 8, 128, 128, null]], param: 8190735360, ctx: 40960 },
    { id: 'mistral7b-v01', nama: 'Mistral 7B v0.1', tipe: 'GQA 32/8 + jendela 4.096 (semua layer)', H: 32, groups: [[32, 8, 128, 128, 4096]], gib: 13.49, ctx: 32768 },
    { id: 'mistral7b-v03', nama: 'Mistral 7B v0.3', tipe: 'GQA 32/8, tanpa jendela', H: 32, groups: [[32, 8, 128, 128, null]], param: 7248023552, ctx: 32768, cfg: 'mistral-7b-v0.3' },
    { id: 'gpt2', nama: 'GPT-2 small', tipe: 'MHA 12/12', H: 12, groups: [[12, 12, 64, 64, null]], param: 124439808, ctx: 1024, cfg: 'gpt2-small' },
    { id: 'smollm2-135m', nama: 'SmolLM2-135M', tipe: 'GQA 9/3', H: 9, groups: [[30, 3, 64, 64, null]], param: 134515008, ctx: 8192, cfg: 'smollm2-135m' },
    { id: 'stories260k', nama: 'stories260K (model kursus)', tipe: 'GQA 8/4', H: 8, groups: [[5, 4, 8, 8, null]], param: 260032, ctx: 512 },
    { id: 'qwen3-235b', nama: 'Qwen3-235B-A22B', tipe: 'GQA 64/4, MoE', H: 64, groups: [[94, 4, 128, 128, null]], gib: 437.9, ctx: 40960, moe: true },
    { id: 'gemma2-9b', nama: 'Gemma 2 9B', tipe: 'GQA, lokal : global 1 : 1, W 4.096', groups: [[21, 8, 256, 256, 4096], [21, 8, 256, 256, null]], ctx: 8192 },
    { id: 'gemma3-27b', nama: 'Gemma 3 27B', tipe: 'GQA 32/16, 5 : 1, W 1.024', groups: [[52, 16, 128, 128, 1024], [10, 16, 128, 128, null]], ctx: 131072 },
    { id: 'gemma4-31b', nama: 'Gemma 4 31B', tipe: 'GQA, 5 : 1, W 1.024, global 4 KV × 512', groups: [[50, 16, 256, 256, 1024], [10, 4, 512, 512, null]], param: 31273088876, ctx: 262144, cfg: 'gemma-4-31b-it' },
    { id: 'gemma4-e2b', nama: 'Gemma 4 E2B', tipe: 'MQA, 4 : 1, W 512, 20 layer berbagi KV', groups: [[12, 1, 256, 256, 512], [3, 1, 512, 512, null]], ctx: 131072, cfg: 'gemma-4-e2b-it' },
    { id: 'gptoss-20b', nama: 'gpt-oss-20b', tipe: 'GQA 64/8, 1 : 1, W 128, MoE', groups: [[12, 8, 64, 64, 128], [12, 8, 64, 64, null]], param: 20914757184, ctx: 131072, cfg: 'gpt-oss-20b', moe: true, kecil: 'MXFP4 untuk expert' },
    { id: 'gptoss-120b', nama: 'gpt-oss-120b', tipe: 'GQA 64/8, 1 : 1, W 128, MoE', groups: [[18, 8, 64, 64, 128], [18, 8, 64, 64, null]], gib: 217.61, ctx: 131072, moe: true, kecil: 'MXFP4 untuk expert' },
    { id: 'deepseek-v2', nama: 'DeepSeek-V2', tipe: 'MLA 512 + 64, MoE', mla: [60, 512, 64], param: 236e9, ctx: 163840, moe: true },
    { id: 'deepseek-v3', nama: 'DeepSeek-V3', tipe: 'MLA 512 + 64, MoE', mla: [61, 512, 64], param: 671e9, ctx: 163840, cfg: 'deepseek-v3', moe: true, kecil: 'FP8' },
    { id: 'kimi-k2', nama: 'Kimi K2', tipe: 'MLA 512 + 64, MoE', mla: [61, 512, 64], ctx: 131072, cfg: 'kimi-k2-instruct', moe: true },
  ];
  const preset = (id) => PRESETS.find((p) => p.id === id);
  const bobotB = (p) => (p.param ? p.param * 2 : p.gib ? p.gib * GIB : null);
  /** bentuk varian hipotetis untuk preset GQA/MHA satu kelompok tanpa jendela */
  const varOK = (p) => !p.mla && p.groups.length === 1 && p.groups[0][4] == null && !!p.H;
  const variant = (p, v) => {
    if (!v || v === 'asli' || !varOK(p)) return p;
    const [L, , dk] = p.groups[0];
    if (v === 'mha') return Object.assign({}, p, { groups: [[L, p.H, dk, dk, null]] });
    if (v === 'mqa') return Object.assign({}, p, { groups: [[L, 1, dk, dk, null]] });
    if (v === 'mla') return Object.assign({}, p, { groups: null, mla: [L, 4 * dk, dk / 2] });   // d_c = 4 d_h, d_R = d_h/2 (DeepSeek-V2)
    return p;
  };
  /** byte KV cache: MLA = B·T·L·(d_c + d_R)·b; lainnya = B·b·Σ n·kv·(dk+dv)·min(T, W) */
  const cacheBytes = (p, T, b = 2, B = 1, noWin = false) => {
    if (p.mla) return B * T * p.mla[0] * (p.mla[1] + p.mla[2]) * b;
    let s = 0; for (const [n, kv, dk, dv, W] of p.groups) s += n * kv * (dk + dv) * (W == null || noWin ? T : Math.min(T, W));
    return B * s * b;
  };
  /** T terkecil dengan cache ≥ bobot (pencarian biner, jendela dihitung); null = tidak pernah */
  const tImpas = (p, w, b = 2, B = 1, noWin = false) => {
    if (!w || cacheBytes(p, 1e12, b, B, noWin) < w) return null;
    let lo = 1, hi = 1e12; while (lo < hi) { const mid = Math.floor((lo + hi) / 2); if (cacheBytes(p, mid, b, B, noWin) >= w) hi = mid; else lo = mid + 1; }
    const c0 = cacheBytes(p, lo - 1, b, B, noWin), c1 = cacheBytes(p, lo, b, B, noWin);   // cache linear di antara dua bilangan bulat
    return lo - 1 + (w - c0) / (c1 - c0 || 1);
  };
  /** kelompok cache langsung dari config.json (aset konfig-model): layer_types, sliding_window, global_*, num_kv_shared_layers, kv_lora_rank */
  const groupsFromConfig = (config) => {
    const c = config.text_config || config;
    const L = c.num_hidden_layers || c.n_layer;
    if (c.kv_lora_rank) return { mla: [L, c.kv_lora_rank, c.qk_rope_head_dim] };
    const H = c.num_attention_heads || c.n_head, d = c.hidden_size || c.n_embd, kv = c.num_key_value_heads || H, hd = c.head_dim || d / H;
    const lt = c.layer_types || Array(L).fill(c.sliding_window ? 'sliding_attention' : 'full_attention');
    const nStore = L - (c.num_kv_shared_layers || 0), map = new Map();
    for (let i = 0; i < nStore; i++) {
      const loc = lt[i] === 'sliding_attention';
      const g = loc ? [kv, hd, hd, c.sliding_window] : [c.num_global_key_value_heads || kv, c.global_head_dim || hd, c.global_head_dim || hd, null];
      const key = g.join('|'); map.set(key, (map.get(key) || [0, ...g]).map((x, j) => (j === 0 ? x + 1 : x)));
    }
    return { groups: Array.from(map.values()) };
  };
  const konfig = (id) => { const a = VAI.assets && VAI.assets['konfig-model']; return a && id ? a.paket_konfigurasi.model.find((m) => m.id === id) : null; };
  const sameGroups = (a, b) => JSON.stringify((a || []).map((g) => g.map((x) => (x == null ? null : x))).sort()) === JSON.stringify((b || []).map((g) => g.map((x) => (x == null ? null : x))).sort());
  /** preset dengan kelompok dari config aset bila tersedia (sama dengan tabel riset; diuji selftest) */
  const fromAsset = (p) => { const k = konfig(p.cfg); if (!k) return p; const g = groupsFromConfig(k.config); return Object.assign({}, p, g.mla ? { mla: g.mla, groups: null } : { groups: g.groups, mla: null }); };
  M17._core = { PRESETS, cacheBytes, tImpas, groupsFromConfig, variant };

  /* model 260K bersama (LM), dimuat sekali */
  let MODEL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  /* 256 token greedy dari [1, 403, 407, 261, 378] (sidecar R17 kv_lowrank_260k.ids; LM greedy mereproduksinya, diuji selftest) */
  const IDS256 = [1,403,407,261,378,432,383,286,261,376,298,315,421,395,317,426,338,401,396,267,337,410,408,419,292,411,322,265,282,295,433,426,385,328,432,358,394,261,370,432,352,266,268,388,426,338,391,266,267,337,335,312,432,398,312,286,267,414,270,333,415,426,13,438,310,439,419,357,336,432,313,438,310,432,278,316,439,419,298,414,267,265,282,295,433,426,436,317,286,296,418,269,279,292,416,439,413,409,416,327,263,415,294,267,400,426,338,336,432,313,442,391,267,337,335,364,420,268,388,432,398,359,280,303,439,413,272,417,264,312,426,436,13,438,310,286,296,418,269,279,292,416,439,413,409,416,327,263,415,294,267,400,426,338,336,432,313,442,439,423,262,304,420,422,432,317,426,359,279,292,416,439,413,409,416,327,263,415,294,267,400,426,436,13,438,310,279,292,416,439,413,391,267,281,421,427,311,357,432,384,358,336,432,313,442,439,423,262,304,420,422,432,357,426,359,279,292,416,439,413,409,416,327,263,415,294,267,400,426,436,320,285,357,336,432,313,455,289,439,413,263,304,420,422,432,317,426,410,448,411,280,303,281,421,427,364];

  /* =====================================================================
     HERO — Llama 3.1 8B: KV cache vs T untuk MHA / GQA-8 (asli) / MLA hipotetis / MQA, garis bobot 14,96 GiB.
     ===================================================================== */
  VAI.lab('hero-m17', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Memori KV cache Llama 3.1 8B terhadap panjang konteks untuk MHA, GQA, MLA hipotetis, dan MQA, dibanding bobot model');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'Llama 3.1 8B · bf16 · batch 1 · dari config.json'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), base = preset('llama31-8b'), W = bobotB(base);
    const VAR = [['mha', 'MHA (32 KV head)', '--red'], ['asli', 'GQA-8 (dirilis)', '--accent'], ['mla', 'MLA (hipotetis)', '--violet'], ['mqa', 'MQA (1 KV head)', '--cyan']];
    let w = 300, h = 300, u = Math.log2(131072), dir = 1, running = !reduced(), visible = true, last = 0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const theme = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const T = Math.round(2 ** u), narrow = w < 420;
      Plot.text(ctx, Plot.fitText(ctx, ['KV cache satu sekuens vs panjang konteks', 'KV cache vs konteks'], w - 20, { size: 13, weight: 700, theme }), 12, 22, { theme, size: 13, weight: 700, color: theme.ink });
      const items = VAR.map(([v, lab, c]) => ({ label: lab, color: VAI.css(c) || theme.accent }));
      const rows = Plot.legendRows(ctx, items, w - 24, theme).length;
      Plot.legendWrap(ctx, items, 12, 42, w - 24, theme);
      const yS = 42 + 16 * rows + 6, a = Plot.area(w, h, { l: narrow ? 44 : 52, r: 14, t: yS + 16, b: 56 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1024, 1048576], y: [0.01, 1000], xlog: true, ylog: true, theme, xticks: [1024, 8192, 65536, 1048576], xfmt: fmtT, yfmt: (v) => Plot.fmt(v) });
      Plot.text(ctx, 'GiB', a.x0 + 6, a.y0 + 13, { theme, size: 11, mono: true });
      const xs = []; for (let e = 10; e <= 20.001; e += 0.1) xs.push(2 ** e);
      // garis bobot
      ctx.save(); ctx.setLineDash([6, 5]); ctx.strokeStyle = theme.ink2; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(a.x0, sy(W / GIB)); ctx.lineTo(a.x1, sy(W / GIB)); ctx.stroke(); ctx.restore();
      Plot.text(ctx, 'bobot 14,96 GiB', a.x0 + 6, sy(W / GIB) - 6, { theme, size: 11.5, color: theme.ink2 });
      VAR.forEach(([v, , c]) => { const p = variant(base, v); Plot.line(ctx, xs, xs.map((t) => cacheBytes(p, t) / GIB), sx, sy, { color: VAI.css(c) || theme.accent, width: v === 'asli' ? 3 : 1.8, dash: v === 'asli' ? null : [5, 4], clip: a }); });
      // penanda T saat ini pada kurva GQA asli
      const cur = cacheBytes(base, T), X = sx(T), Y = sy(cur / GIB);
      ctx.save(); ctx.strokeStyle = theme.line2; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(X, a.y0); ctx.lineTo(X, a.y1); ctx.stroke(); ctx.restore();
      Plot.dot(ctx, X, Y, 5.5, theme.accent, theme.bg);
      const lebih = cur > W;
      Plot.text(ctx, Plot.fitText(ctx, [`T = ${nf(T, 0)} token → GQA-8: ${mem(cur)}${lebih ? ' > bobot' : ''}`, `T ${fmtT(T)} → ${mem(cur)}`], w - 24, { size: 12.5, weight: 700, theme }), 12, yS + 4, { theme, size: 12.5, weight: 700, color: lebih ? theme.accent : theme.ink2 });
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    const loop = (now) => {
      if (!running || !visible) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now;
      u += dir * dt * 0.9; if (u > 20) { u = 20; dir = -1; } if (u < 10) { u = 10; dir = 1; }
      draw(); requestAnimationFrame(loop);
    };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) { last = 0; requestAnimationFrame(loop); } }).observe(el);
    size(); draw(); if (running) requestAnimationFrame(loop);
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Kalkulator KV Cache (2D, kalkulator)
     ===================================================================== */
  VAI.lab('lab-kalkulator-kv', (el) => {
    const { c, r } = kit(el); let st = null, changed = 'model';
    const sel = c('model');
    sel.innerHTML = PRESETS.map((p) => `<option value="${p.id}"${p.id === 'llama31-8b' ? ' selected' : ''}>${esc(p.nama)} · ${esc(p.tipe)}</option>`).join('');
    const barP = Plot.mount(r('bar'), ({ ctx, w, theme }) => {
      if (!st) return;
      const items = []; if (st.w) items.push({ label: 'bobot bf16', value: st.w, color: theme.ink2 }); items.push({ label: 'KV cache', value: st.cache, color: theme.accent });
      Plot.text(ctx, st.w ? (st.cache > st.w ? `cache = ${nf(st.cache / st.w, 2)} × bobot` : `cache = ${nf(100 * st.cache / st.w, 1)}% bobot`) : 'bobot model ini tidak dicek di riset', 8, 16, { theme, size: 12.5, weight: 650, color: st.w && st.cache > st.w ? theme.accent : theme.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w - 8, y0: 28, y1: 28 + items.length * 34 }, items, { max: Math.max(st.cache, st.w || 0), labelW: 92, rowH: 26, gap: 8, fmt: (v) => mem(v, st.unit), theme });
    }, { height: 104 });
    const curveP = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const p = st.p, Tmin = 256, Tmax = 1048576, ub = st.unit === 'gb' ? 1e9 : GIB, uLab = st.unit === 'gb' ? 'GB' : 'GiB';
      const xs = []; for (let e = 8; e <= 20.001; e += 0.125) xs.push(2 ** e);
      const ys = xs.map((t) => cacheBytes(p, t, st.b, st.B, st.noWin) / ub);
      let lo = Math.min(...ys), hi = Math.max(...ys); if (st.w) { lo = Math.min(lo, st.w / ub); hi = Math.max(hi, st.w / ub); }
      const y0 = 10 ** Math.floor(Math.log10(lo * 0.8)), y1 = 10 ** Math.ceil(Math.log10(hi * 1.2));
      const items = [{ label: 'KV cache', color: theme.accent }]; if (st.w) items.push({ label: 'bobot bf16', color: theme.ink2, dash: [6, 5] }); items.push({ label: 'konteks resmi', color: theme.yellow, dash: [3, 4] });
      const rows = Plot.legendRows(ctx, items, w - 70, theme).length;
      const a = Plot.area(w, h, { l: 56, r: 14, t: 14 + 16 * rows, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [Tmin, Tmax], y: [y0, y1], xlog: true, ylog: true, theme, xticks: [256, 1024, 4096, 16384, 65536, 262144, 1048576], xfmt: fmtT, xthin: true, xlabel: 'panjang konteks T (token, skala log)' });
      Plot.text(ctx, uLab, a.x0 + 6, a.y0 + 13, { theme, size: 11, mono: true });
      Plot.legendWrap(ctx, items, a.x0 + 4, 14, w - 70, theme);
      if (st.w) { ctx.save(); ctx.setLineDash([6, 5]); ctx.strokeStyle = theme.ink2; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(a.x0, sy(st.w / ub)); ctx.lineTo(a.x1, sy(st.w / ub)); ctx.stroke(); ctx.restore(); }
      if (st.ctx >= Tmin && st.ctx <= Tmax) Plot.vline(ctx, a, sx(st.ctx), theme.yellow, [3, 4]);
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.accent, width: 2.6, clip: a });
      if (st.tStar && st.tStar >= Tmin && st.tStar <= Tmax) { Plot.dot(ctx, sx(st.tStar), sy(st.w / ub), 5, theme.green, theme.bg); Plot.text(ctx, 'impas', sx(st.tStar) + 7, sy(st.w / ub) + 15, { theme, size: 11, color: theme.green }); }
      Plot.dot(ctx, sx(st.T), sy(st.cache / ub), 5.5, theme.accent, theme.bg);
    }, { height: 250 });
    const update = () => {
      const base0 = preset(sel.value), base = fromAsset(base0), v = varOK(base) ? segVal(c('var')) : 'asli';
      const p = variant(base, v), T = 2 ** +c('T').value, B = 2 ** +c('B').value, b = +segVal(c('dt')), unit = segVal(c('unit'));
      const hasWin = !p.mla && p.groups.some((g) => g[4] != null), noWin = hasWin && c('nowin').checked;
      const cache = cacheBytes(p, T, b, B, noWin), perTok = cacheBytes(p, 1, b, 1, true), w = bobotB(base0), tStar = w ? tImpas(p, w, b, B, noWin) : null;
      st = { p, T, B, b, unit, noWin, cache, perTok, w, tStar, ctx: base0.ctx };
      show(r('varbox'), varOK(base)); show(r('winbox'), hasWin);
      c('T').parentElement.querySelector('output').textContent = nf(T, 0);
      // baris rumus dengan faktor yang baru diubah menyala
      const on = (k) => (k === changed ? ' on' : '');
      let f;
      if (p.mla) f = `<span class="f${on('T')}">T ${nf(T, 0)}</span> × <span class="f${on('model') || on('var')}">L ${p.mla[0]}</span> × (<span class="f${on('model') || on('var')}">d<sub>c</sub> ${p.mla[1]}</span> + <span class="f${on('model') || on('var')}">d<sub>R</sub> ${p.mla[2]}</span>) × <span class="f${on('dt')}">b ${nf(b, 1)}</span> × <span class="f${on('B')}">B ${B}</span>`;
      else if (p.groups.length === 1 && (p.groups[0][4] == null || noWin)) { const [L, kv, dk] = p.groups[0]; f = `2 × <span class="f${on('model')}">L ${L}</span> × <span class="f${on('var') || on('model')}">n<sub>kv</sub> ${kv}</span> × <span class="f${on('model')}">d<sub>h</sub> ${dk}</span> × <span class="f${on('dt')}">b ${nf(b, 1)}</span> = ${nf(perTok, 0)} byte/token × <span class="f${on('T')}">T ${nf(T, 0)}</span> × <span class="f${on('B')}">B ${B}</span>`; }
      else f = p.groups.map(([n, kv, dk, dv, W]) => `[${n} layer × ${kv} KV × (${dk} + ${dv}) × <span class="f${on('T') || on('nowin')}">${W == null || noWin ? 'T ' + nf(T, 0) : 'min(T, ' + nf(W, 0) + ')'}</span>]`).join(' + ') + ` × <span class="f${on('dt')}">b ${nf(b, 1)}</span> × <span class="f${on('B')}">B ${B}</span>`;
      r('formula').innerHTML = f + ` <span class="eq">= ${mem(cache, unit)}</span>`;
      const warns = [];
      if (T > base0.ctx) warns.push(`T melewati konteks resmi model ini (${nf(base0.ctx, 0)} token): angkanya hitungan rumus, bukan pemakaian yang didukung.`);
      if (base0.moe) warns.push('Model MoE: bobot = parameter total, bukan parameter aktif per token.');
      if (base0.kecil) warns.push(`Bobot dirilis dalam format lebih kecil (${base0.kecil}); kolom bf16 hanya pembanding.`);
      if (v !== 'asli') warns.push(`Varian "${v === 'mha' ? 'MHA setara' : v.toUpperCase()}" adalah hitungan hipotetis pada dimensi yang sama, bukan model yang dirilis.${v === 'mla' ? ' MLA memakai d<sub>c</sub> = 4·d<sub>h</sub>, d<sub>R</sub> = d<sub>h</sub>/2 seperti DeepSeek-V2.' : ''}`);
      if (b === 0.5) warns.push('Cache 4-bit (M38): dalam praktik ada skala per blok, jadi byte nyata sedikit di atas 0,5 per elemen.');
      r('warn').innerHTML = warns.join('<br>');
      // panel config
      const k = konfig(base0.cfg);
      if (k) {
        const cf = k.config.text_config || k.config, rowsH = [];
        const add = (n, val) => { if (val !== undefined && val !== null) rowsH.push(`<tr><td><code>${n}</code></td><td><code>${esc(Array.isArray(val) ? val.length + ' layer' : val)}</code></td></tr>`); };
        add(cf.num_hidden_layers != null ? 'num_hidden_layers' : 'n_layer', cf.num_hidden_layers != null ? cf.num_hidden_layers : cf.n_layer);
        add(cf.num_attention_heads != null ? 'num_attention_heads' : 'n_head', cf.num_attention_heads != null ? cf.num_attention_heads : cf.n_head);
        add('num_key_value_heads', cf.num_key_value_heads); add('head_dim', cf.head_dim); add('sliding_window', cf.sliding_window);
        if (cf.layer_types) { const nS = cf.layer_types.filter((t) => t === 'sliding_attention').length; rowsH.push(`<tr><td><code>layer_types</code></td><td><code>${nS} sliding + ${cf.layer_types.length - nS} full</code></td></tr>`); }
        add('num_global_key_value_heads', cf.num_global_key_value_heads); add('global_head_dim', cf.global_head_dim); add('num_kv_shared_layers', cf.num_kv_shared_layers || undefined);
        add('kv_lora_rank', cf.kv_lora_rank); add('qk_rope_head_dim', cf.qk_rope_head_dim);
        const ok = base.mla ? JSON.stringify(base.mla) === JSON.stringify(base0.mla) : sameGroups(base.groups, base0.groups);
        r('cfg').innerHTML = `<h4>Dibaca dari config.json (aset konfig-model)</h4><table>${rowsH.join('')}</table><p class="small muted mb0">Kelompok cache dari config: <code>${esc(JSON.stringify(base.mla || base.groups))}</code> ${ok ? '= tabel riset R17' : '≠ tabel riset (lapor)'}.</p>`;
      } else r('cfg').innerHTML = `<h4>${esc(base0.nama)}</h4><p class="small mb0">Kelompok cache dari tabel riset R17 (config.json resmi, 24 Des 2026): <code>${esc(JSON.stringify(base.mla || base.groups))}</code>.</p>`;
      r('out').innerHTML = stat(mem(perTok, unit), 'per token (semua layer)') + stat(mem(cache, unit), `cache · T ${fmtT(T)} · B ${B}`, 'acc') + stat(st.w ? mem(st.w, unit) : '–', 'bobot bf16 (asumsi)') + stat(st.w ? nf(cache / st.w, 2) + '×' : '–', 'cache ÷ bobot', st.w && cache > st.w ? 'bad' : '') + stat(tStar ? nf(tStar, 0) : st.w ? 'tidak pernah' : '–', 'T impas (cache = bobot)', 'cyan');
      barP.redraw(); curveP.redraw();
    };
    el.addEventListener('input', (e) => { if (e.target.dataset.c) { changed = e.target.dataset.c; update(); } });
    el.addEventListener('change', (e) => { const t = e.target.closest('[data-c]'); if (t) { changed = t.dataset.c === 'unit' ? changed : t.dataset.c; update(); } });
    update();
  });

  /* =====================================================================
     LAB 2 — MHA → GQA → MQA (3D, V3.box/line/label + heatPlane pola nyata)
     ===================================================================== */
  const gqaMap = (H, kv) => Array.from({ length: H }, (_, h) => Math.floor(h / (H / kv)));
  const gqaNums = (kv, T, b) => ({ map: gqaMap(8, kv), elem: 2 * kv * 8, perTok: 5 * 2 * kv * 8 * b, cache: 5 * 2 * kv * 8 * b * T, paramKV: 2 * 64 * kv * 8, pola: 8 });
  M17._gqaNums = gqaNums;
  let PAT16 = null;
  const patterns16 = () => {
    if (PAT16) return PAT16;
    const m = model(), ids = IDS256.slice(0, 16), res = m.run(ids, { capture: ['attn_pattern'] }), Tm = m.cfg.T;
    PAT16 = { tokens: m.tok.tokens(ids).map((t) => t.text), P: res.acts.attn_pattern.map((layer) => layer.map((A) => Array.from({ length: 16 }, (_, i) => Array.from({ length: 16 }, (_, j) => (j <= i ? A[i * Tm + j] : 0))))) };
    return PAT16;
  };
  VAI.lab('lab-gqa-3d', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: el.querySelector('.v3-host').clientHeight || 480, grid: { size: 12, div: 12, y: -0.05 }, camera: [5, 4, 9], help: 'Seret: putar · Scroll: zoom · Arahkan ke balok: rincian' });
    const PAL = ['--cyan', '--accent', '--green', '--orange', '--violet', '--yellow', '--red', '--muted'];
    const yQ = (h) => 0.5 + (7 - h) * 0.62, XQ = -2.6, XK = 0.9, XV = 1.75;
    let kvNow = 4, Tnow = 512, kvBoxes = [], lines = [], planes = [], labs = [], qBoxes = [], anim = null;
    const depth = (T) => 0.25 + 3.0 * (T / 512);
    const info = () => {
      const kv = +segVal(c('kv')), T = +c('T').value, b = +segVal(c('dt')), n = gqaNums(kv, T, b), pola = c('pola').checked;
      let extra = '';
      if (pola) { const P = patterns16().P[+c('layer').value]; let s = 0, cnt = 0; for (let i = 1; i < 16; i++) for (let j = 0; j <= i; j++) { s += Math.abs(P[0][i][j] - P[1][i][j]); cnt++; } extra = `<tr><td>selisih rata-rata |pola head 0 − head 1| (layer ${+c('layer').value})</td><td><code>${fx(s / cnt, 4)}</code></td></tr><tr><td colspan="2" class="small muted">Head 0 dan 1 berbagi KV head 0 pada konfigurasi asli, tetapi polanya berbeda.${kv !== 4 ? ' Pola nyata selalu dari konfigurasi asli (4 KV head); slider hanya mengubah balok dan angka memori.' : ''}</td></tr>`; }
      r('info').innerHTML = `<h4>${kv === 8 ? 'MHA' : kv === 1 ? 'MQA' : 'GQA-' + kv} · grup g = ${8 / kv}</h4><table><tr><td>peta query head → KV head</td><td><code>[${n.map.join(', ')}]</code></td></tr><tr><td>pola attention per layer</td><td><code>8 (tetap)</code></td></tr><tr><td>elemen cache per token per layer</td><td><code>2 × ${kv} × 8 = ${n.elem}</code></td></tr><tr><td>parameter W<sub>K</sub> + W<sub>V</sub> per layer</td><td><code>2 × 64 × ${kv} × 8 = ${nf(n.paramKV, 0)}</code></td></tr>${extra}</table>`;
      r('out').innerHTML = stat('8', 'pola attention / layer', 'acc') + stat(nf(n.elem, 0), 'elemen cache / token / layer') + stat(nf(n.perTok, 0) + ' B', `per token (5 layer, ${b === 4 ? 'fp32' : 'bf16'})`) + stat(nf(n.cache, 0) + ' B', `cache untuk T = ${nf(T, 0)}`, 'cyan') + stat(nf(n.paramKV, 0), 'param W_K + W_V / layer');
      show(r('layerbox'), pola);
    };
    if (!v) { info(); el.addEventListener('input', info); el.addEventListener('change', info); return; }
    // balok query: selalu 8; warnanya mengikuti grup yang berbagi K dan V (dibangun ulang tiap jumlah KV head berubah)
    const buildQ = (kv) => { qBoxes.forEach((b) => b.parent.remove(b)); qBoxes = Array.from({ length: 8 }, (_, h) => v.box({ size: [0.5, 0.42, 0.5], pos: [XQ, yQ(h), 0], color: PAL[gqaMap(8, kv)[h] % 8], opacity: 0.95, tip: `<b>query head ${h}</b>Memakai KV head ${gqaMap(8, kv)[h]}. Selalu ada 8 query head; tiap head punya query sendiri, jadi pola attention sendiri.` })); };
    for (let h = 0; h < 8; h++) labs.push(v.label('q' + h, [XQ - 0.55, yQ(h), 0], { cls: 'plain small' }));
    v.label('8 query head', [XQ, 5.55, 0], { cls: 'small' });
    const kvLabel = v.label('K · V', [(XK + XV) / 2, 5.55, 0], { cls: 'small' });
    const targetY = (kv, j) => { const g = 8 / kv; let s = 0; for (let h = j * g; h < (j + 1) * g; h++) s += yQ(h); return s / g; };
    const build = (kv, fromY) => {
      kvBoxes.forEach((o) => { o.k.parent.remove(o.k); o.v.parent.remove(o.v); o.lab.remove(); }); lines.forEach((l) => l.parent.remove(l));
      kvBoxes = []; lines = []; buildQ(kv);
      const d = depth(Tnow);
      for (let j = 0; j < kv; j++) {
        const y0 = fromY ? fromY[j] : targetY(kv, j), col = PAL[j % 8];
        const tip = `<b>KV head ${j}</b>Dipakai query head ${gqaMap(8, kv).map((g, h) => (g === j ? h : null)).filter((x) => x != null).join(', ')}.<br>Panjang balok ∝ T (token di cache).`;
        const kb = v.box({ size: [0.36, 0.34, d], pos: [XK, y0, d / 2 - 0.25], color: '--violet', opacity: 0.9, tip, edgeColor: col, edgeOpacity: 0.9 });
        const vb = v.box({ size: [0.36, 0.34, d], pos: [XV, y0, d / 2 - 0.25], color: '--green', opacity: 0.85, tip, edgeColor: col, edgeOpacity: 0.9 });
        kvBoxes.push({ k: kb, v: vb, j, y: y0, ty: targetY(kv, j), lab: v.label(kv <= 4 || j % 2 === 0 ? `KV${j}` : '', [XV + 0.55, y0, 0], { cls: 'plain small' }) });
      }
      for (let h = 0; h < 8; h++) { const j = gqaMap(8, kv)[h], o = kvBoxes[j]; lines.push(v.line([[XQ + 0.25, yQ(h), 0], [XK - 0.18, o.y, 0]], { color: PAL[j % 8], opacity: 0.85 })); lines[h].userData = { h, j }; }
      kvLabel.set(kv === 8 ? '8 K · 8 V (MHA)' : kv === 1 ? '1 K · 1 V (MQA)' : `${kv} K · ${kv} V`);
    };
    const place = () => {
      kvBoxes.forEach((o) => { o.k.position.y = o.y; o.v.position.y = o.y; o.lab.pos.y = o.y; });
      lines.forEach((l) => { const o = kvBoxes[l.userData.j], pa = l.geometry.attributes.position; pa.setY(1, o.y); pa.needsUpdate = true; });
    };
    v.onFrame((dt) => { if (!anim) return; anim.t = Math.min(1, anim.t + dt / 0.6); const e = anim.t < 0.5 ? 2 * anim.t * anim.t : 1 - (-2 * anim.t + 2) ** 2 / 2; kvBoxes.forEach((o) => { o.y = anim.from[o.j] + (o.ty - anim.from[o.j]) * e; }); place(); if (anim.t >= 1) anim = null; });
    const setKV = (kv) => {
      if (kv === kvNow) return;
      const oldY = gqaMap(8, kvNow).map((g) => kvBoxes[g].y), g = 8 / kv, from = [];
      for (let j = 0; j < kv; j++) { let s = 0; for (let h = j * g; h < (j + 1) * g; h++) s += oldY[h]; from.push(s / g); }   // balok baru lahir dari posisi rata-rata balok lama grupnya
      kvNow = kv; build(kv, from); anim = reduced() ? null : { t: 0, from }; if (!anim) { kvBoxes.forEach((o) => { o.y = o.ty; }); place(); }
    };
    const setT = (T) => { Tnow = T; const d = depth(T); kvBoxes.forEach((o) => { [o.k, o.v].forEach((bx) => { bx.scale.z = d / bx.geometry.parameters.depth; bx.position.z = d / 2 - 0.25; }); }); };
    const setPola = () => {
      planes.forEach((p) => p.parent.remove(p)); planes = [];
      if (!c('pola').checked) return;
      const P = patterns16(), l = +c('layer').value;
      for (let h = 0; h < 8; h++) planes.push(v.heatPlane(P.P[l][h], { size: [0.58, 0.58], pos: [XQ - 1.3, yQ(h), 0], rot: [0, 0.5, 0], cmap: 'magma', vmin: 0, vmax: 1, tip: (i, j, val) => `<b>head ${h}, layer ${l}</b>${esc(P.tokens[i])} → ${esc(P.tokens[j])}: ${fx(val, 3)}` }));
    };
    build(4); v.fit(null, el.querySelector('.v3-host').clientWidth < 520 ? 1.28 : 1.06, [0.5, 0.42, 0.9]);   // layar sempit: ruang untuk label HTML di tepi
    el.addEventListener('change', (e) => { const t = e.target.closest('[data-c]'); if (!t) return; if (t.dataset.c === 'kv') setKV(+segVal(c('kv'))); if (t.dataset.c === 'pola') setPola(); info(); });
    el.addEventListener('input', (e) => { const n = e.target.dataset.c; if (n === 'T') setT(+c('T').value); if (n === 'layer') setPola(); info(); });
    info();
  });

  /* =====================================================================
     LAB 3 — KV Laten Low-rank (2D, model nyata)
     ===================================================================== */
  const KVD = 32, HS = 8;
  /** RoPE pasangan bertetangga pada matriks T × 32 (konvensi llama2.c / LM): sudut pos / 10000^((i mod 8)/8) */
  const ropeMat = (Mx) => Mx.map((row, p) => { const o = new Float64Array(row.length); for (let i = 0; i < row.length; i += 2) { const hd = i % HS, a = p / 10000 ** (hd / HS), cs = Math.cos(a), sn = Math.sin(a); o[i] = row[i] * cs - row[i + 1] * sn; o[i + 1] = row[i] * sn + row[i + 1] * cs; } return o; });
  /** attention causal stories260K: 8 query head, head h memakai KV head h >> 1; q (T×64), k, v (T×32) → (T×64) */
  const attend260 = (q, k, v) => {
    const T = q.length, O = Array.from({ length: T }, () => new Float64Array(64)), sc = 1 / Math.sqrt(HS), att = new Float64Array(T);
    for (let h = 0; h < 8; h++) { const qo = h * HS, ko = (h >> 1) * HS;
      for (let i = 0; i < T; i++) { let mx = -Infinity; for (let j = 0; j <= i; j++) { let s = 0; for (let e = 0; e < HS; e++) s += q[i][qo + e] * k[j][ko + e]; s *= sc; att[j] = s; if (s > mx) mx = s; }
        let z = 0; for (let j = 0; j <= i; j++) { att[j] = Math.exp(att[j] - mx); z += att[j]; }
        for (let e = 0; e < HS; e++) { let s = 0; for (let j = 0; j <= i; j++) s += att[j] * v[j][ko + e]; O[i][qo + e] = s / z; } } }
    return O;
  };
  const frob = (A, B) => { let s = 0; for (let i = 0; i < A.length; i++) for (let j = 0; j < A[i].length; j++) { const d = B ? A[i][j] - B[i][j] : A[i][j]; s += d * d; } return Math.sqrt(s); };
  const recon = (sv, r) => sv.U.map((u) => { const o = new Float64Array(sv.V.length); for (let k = 0; k < r; k++) { const a = u[k] * sv.S[k]; if (!a) continue; for (let j = 0; j < sv.V.length; j++) o[j] += a * sv.V[j][k]; } return o; });
  const energi = (S) => { const t = S.reduce((a, s) => a + s * s, 0); let c = 0; return S.map((s) => (c += s * s) / t); };
  const rankFrac = (E, f) => { for (let i = 0; i < E.length; i++) if (E[i] >= f - 1e-12) return i + 1; return E.length; };
  let KV260 = null;
  const data260 = () => {
    if (KV260) return KV260;
    const m = model(), res = m.run(IDS256, { capture: ['q', 'k_pre', 'k', 'v'] }), T = IDS256.length, rows = (a, w) => Array.from({ length: T }, (_, i) => Float64Array.from(a.subarray(i * w, (i + 1) * w)));
    KV260 = Array.from({ length: m.cfg.L }, (_, l) => { const q = rows(res.acts.q[l], 64), kpre = rows(res.acts.k_pre[l], KVD), kpost = rows(res.acts.k[l], KVD), v = rows(res.acts.v[l], KVD); return { q, kpre, kpost, v, O: attend260(q, kpost, v), svd: {} }; });
    return KV260;
  };
  const svdOf = (Lr, mode) => { if (!Lr.svd[mode]) { const Mx = mode === 'gabung' ? Lr.kpre.map((r, i) => Float64Array.from([...r, ...Lr.v[i]])) : Lr[mode]; Lr.svd[mode] = Object.assign(IMG.la.svd(Mx), { M: Mx }); } return Lr.svd[mode]; };
  /** galat keluaran attention layer l bila matriks mode dimampatkan ke rank r (sama dengan code/mla_lowrank.py) */
  const galat260 = (l, mode, r) => {
    const Lr = data260()[l], sv = svdOf(Lr, mode), Mr = recon(sv, r); let k = Lr.kpost, v = Lr.v;
    if (mode === 'kpre') k = ropeMat(Mr); else if (mode === 'kpost') k = Mr; else if (mode === 'v') v = Mr; else if (mode === 'gabung') { k = ropeMat(Mr.map((row) => row.subarray(0, KVD))); v = Mr.map((row) => row.subarray(KVD)); }
    return { out: frob(attend260(Lr.q, k, v), Lr.O) / frob(Lr.O), rec: frob(Mr, sv.M) / frob(sv.M), Mr, sv };
  };
  const gaussMat = (n, d) => { const g = IMG.rng(0); return Array.from({ length: n }, () => Array.from({ length: d }, () => g.normal())); };   // array biasa: IMG.la.T memetakan baris lewat .map
  const RAND = {};
  const randSvd = (n, d) => (RAND[n + 'x' + d] = RAND[n + 'x' + d] || IMG.la.svd(gaussMat(n, d)));
  /* nanowhale: K (= V) int8 per token × skala, bobot attention uint8 (8 head × T × T) */
  let NW = null;
  const dataNW = () => {
    if (NW) return NW;
    const a = VAI.assets['nanowhale-artefak'], b64 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(i); return u; };
    NW = a.kv.kalimat.map((kal) => ({ text: kal.text, T: kal.T, layers: kal.layers.map((L) => { const q = new Int8Array(b64(L.kv_q).buffer), at = b64(L.att_u8), T = kal.T, D = q.length / T;
      const K = Array.from({ length: T }, (_, i) => Array.from({ length: D }, (_, j) => q[i * D + j] * L.kv_scale[i]));   // T < D: svd mentranspos, jadi baris harus array biasa
      const P = Array.from({ length: 8 }, (_, h) => Array.from({ length: T }, (_, i) => Float64Array.from({ length: T }, (_, j) => at[(h * T + i) * T + j] / 255)));
      return { K, P, svd: null }; }) }));
    return NW;
  };
  const pv = (P, V) => P.map((Ph) => Ph.map((row) => { const o = new Float64Array(V[0].length); for (let j = 0; j < row.length; j++) { const a = row[j]; if (!a) continue; for (let e = 0; e < o.length; e++) o[e] += a * V[j][e]; } return o; })).flat();
  const galatNW = (s, l, r) => { const L = dataNW()[s].layers[l]; if (!L.svd) L.svd = Object.assign(IMG.la.svd(L.K), { M: L.K }); const Mr = recon(L.svd, r), O = pv(L.P, L.K), Or = pv(L.P, Mr); return { out: frob(Or, O) / frob(O), rec: frob(Mr, L.K) / frob(L.K), Mr, sv: L.svd }; };
  M17._mla = { galat260, galatNW, data260, svdOf, randSvd, energi, rankFrac, dataNW };

  VAI.lab('lab-mla', (el) => {
    const { c, r } = kit(el); let st = null;
    const specP = Plot.mount(r('spec'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 46, r: 10, t: 30, b: 34 }), n = st.S.length, nR = st.Sr ? st.Sr.length : 0, N = Math.max(n, nR);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.5, N + 0.5], y: [1e-4, 1], ylog: true, theme, xticks: Plot.ticks(1, N, 4).filter((t) => t >= 1), xlabel: 'indeks nilai singular i' });
      Plot.text(ctx, 'σᵢ / σ₁', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const bw = Math.max(1.5, (a.w / N) * 0.7);
      st.S.forEach((s, i) => { const v = Math.max(1e-4, s / st.S[0]); ctx.fillStyle = i < st.r ? theme.accent : theme.line2; ctx.fillRect(sx(i + 1) - bw / 2, sy(v), bw, a.y1 - sy(v)); });
      if (st.Sr) Plot.line(ctx, st.Sr.map((_, i) => i + 1), st.Sr.map((s) => Math.max(1e-4, s / st.Sr[0])), sx, sy, { color: theme.ink2, width: 1.6, dash: [4, 3], clip: a });
      Plot.legend(ctx, [{ label: 'nyata', color: theme.accent, mark: 'box' }].concat(st.Sr ? [{ label: 'acak', color: theme.ink2, dash: [4, 3] }] : []), Math.max(a.x0, w - 150), 16, theme);
    }, { height: 210 });
    const enP = Plot.mount(r('energi'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 46, r: 10, t: 30, b: 34 }), N = Math.max(st.E.length, st.Er ? st.Er.length : 0);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, N], y: [0, 1], theme, xlabel: 'rank r', yfmt: (v) => Plot.fmt(v) });
      Plot.text(ctx, 'energi kumulatif', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      [0.9, 0.99].forEach((f) => { ctx.save(); ctx.strokeStyle = theme.yellow; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(a.x0, sy(f)); ctx.lineTo(a.x1, sy(f)); ctx.stroke(); ctx.restore(); });
      Plot.text(ctx, '90%', a.x1 - 4, sy(0.9) + 13, { theme, size: 10.5, align: 'right', color: theme.yellow });
      if (st.Er) Plot.line(ctx, [0, ...st.Er.map((_, i) => i + 1)], [0, ...st.Er], sx, sy, { color: theme.ink2, width: 1.6, dash: [4, 3], clip: a });
      Plot.line(ctx, [0, ...st.E.map((_, i) => i + 1)], [0, ...st.E], sx, sy, { color: theme.accent, width: 2.6, clip: a });
      Plot.vline(ctx, a, sx(st.r), theme.cyan, [2, 3]);
      Plot.text(ctx, `r = ${st.r}`, Math.min(sx(st.r) + 4, a.x1 - 40), a.y1 - 8, { theme, size: 11, color: theme.cyan, mono: true });
    }, { height: 210 });
    const heatP = Plot.mount(r('heat'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const gap = 18, pw = (w - gap - 16) / 2, top = 22, ph = h - top - 8;
      let mx = 0; st.M.forEach((row) => row.forEach((v) => { mx = Math.max(mx, Math.abs(v)); }));
      const img = (Mx, x0) => { const R = Mx.length, C = Mx[0].length, off = document.createElement('canvas'); off.width = C; off.height = R; const g = off.getContext('2d'), id = g.createImageData(C, R); for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) { const cc = Plot.cmap('diverge', 0.5 + 0.5 * Mx[i][j] / (mx || 1)), p = (i * C + j) * 4; id.data[p] = cc[0]; id.data[p + 1] = cc[1]; id.data[p + 2] = cc[2]; id.data[p + 3] = 255; } g.putImageData(id, 0, 0); ctx.save(); ctx.imageSmoothingEnabled = R > ph; ctx.drawImage(off, x0, top, pw, ph); ctx.restore(); ctx.strokeStyle = theme.line2; ctx.strokeRect(x0 + 0.5, top + 0.5, pw - 1, ph - 1); };
      img(st.M, 8); img(st.Mr, 8 + pw + gap);
      Plot.text(ctx, `asli (${st.M.length} × ${st.M[0].length})`, 8, 15, { theme, size: 11.5, color: theme.ink2 });
      Plot.text(ctx, `rekonstruksi rank ${st.r}`, 8 + pw + gap, 15, { theme, size: 11.5, color: theme.ink2 });
    }, { height: 200 });
    const update = () => {
      const src = c('src').value, nw = src !== '260k', l = +c('layer').value;
      const lmax = nw ? 7 : 4; if (+c('layer').max !== lmax) { c('layer').max = lmax; if (l > lmax) c('layer').value = lmax; VAI.refreshControls(el); }
      const mode = nw ? 'kv' : c('mode').value, Tn = nw ? dataNW()[+src.slice(2)].T : 256, cols = nw ? 96 : mode === 'gabung' ? 64 : 32, rmax = nw ? Tn : cols;
      if (+c('r').max !== rmax) { c('r').max = rmax; if (+c('r').value > rmax) c('r').value = Math.min(8, rmax); VAI.refreshControls(el); }
      const rr = +c('r').value, L = +c('layer').value;
      show(r('modebox'), !nw);
      const g = nw ? galatNW(+src.slice(2), L, rr) : galat260(L, mode, rr);
      const E = energi(g.sv.S), rs = c('acak').checked ? randSvd(nw ? Tn : 256, cols) : null, Er = rs ? energi(rs.S) : null;
      st = { S: g.sv.S, Sr: rs ? rs.S : null, E, Er, r: rr, M: g.sv.M, Mr: g.Mr };
      const r90 = rankFrac(E, 0.9), r99 = rankFrac(E, 0.99), full = nw ? 96 : 64;
      const kept = nw ? rr : mode === 'gabung' ? rr : rr + KVD, memTxt = nw ? `${rr} vs 96 angka (K = V disimpan sekali)` : mode === 'gabung' ? `laten ${rr} vs K + V ${full} angka` : `${mode === 'v' ? 'K 32 + V ' + rr : 'K ' + rr + ' + V 32'} vs ${full} angka`;
      r('out').innerHTML = stat(fx(g.out, 3), 'galat keluaran attention', 'acc') + stat(fx(g.rec, 3), 'galat rekonstruksi matriks') + stat(`${r90} / ${r99}`, 'rank 90% / 99% energi') + (Er ? stat(`${rankFrac(Er, 0.9)} / ${rankFrac(Er, 0.99)}`, 'acak berukuran sama') : '') + stat(nf(100 * kept / full, 1) + '%', `memori per token per layer: ${memTxt}`, 'cyan');
      const modeTxt = { kpre: 'K <b>sebelum</b> RoPE dimampatkan, lalu diputar: inilah yang dimungkinkan jalur posisi terpisah MLA.', kpost: 'K yang <b>sudah</b> diputar RoPE dimampatkan: rotasi bergantung posisi menyebar energinya.', v: 'Hanya V yang dimampatkan; K tetap.', gabung: '[K pra | V] dimampatkan bersama ke satu laten (seperti c<sup>KV</sup>), lalu K diputar.', kv: 'nanowhale: satu tensor 96 dimensi dipakai sebagai K dan V. Galat keluaran = ‖P V<sub>r</sub> − P V‖ / ‖P V‖ dengan P bobot attention 8 head dari aset.' }[mode];
      r('info').innerHTML = `<h4>${nw ? 'nanowhale-100m · ' + Tn + ' token × 96' : 'stories260K · 256 token × ' + cols}</h4><p class="small">${modeTxt}</p><h4>MLA sungguhan</h4><p class="small mb0">DeepSeek-V3 menyimpan 512 + 64 = <b>576</b> angka per token per layer; MHA berdimensi sama butuh 128 × (192 + 128) = <b>40.960</b>. Proyeksi latennya dilatih sejak awal.</p>`;
      specP.redraw(); enP.redraw(); heatP.redraw();
    };
    const go = VAI.debounce(update, 30);
    el.addEventListener('input', (e) => { if (e.target.dataset.c === 'r') update(); else go(); });
    el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     LAB 4 — Jendela lokal & layer global (2D)
     ===================================================================== */
  /** jangkauan setelah tiap layer: R_l[i] = OR R_{l−1}[j] untuk j yang dilihat i; first[i][j] = layer pertama terjangkau */
  const reach = (T, W, pola, konv = 'hf') => {
    const Lc = pola.length; let R = Array.from({ length: T }, (_, i) => { const a = new Uint8Array(T); a[i] = 1; return a; });
    const first = Array.from({ length: T }, (_, i) => { const a = new Int16Array(T).fill(-1); a[i] = 0; return a; }), minj = [];
    for (let l = 1; l <= Lc; l++) {
      const glob = pola[l - 1] === 'G', N = Array.from({ length: T }, () => new Uint8Array(T));
      for (let i = 0; i < T; i++) { const j0 = glob ? 0 : Math.max(0, i - (konv === 'mistral' ? W : W - 1)); for (let j = j0; j <= i; j++) { const src = R[j], dst = N[i]; for (let k = 0; k <= j; k++) if (src[k]) dst[k] = 1; } for (let k = 0; k < T; k++) if (N[i][k] && first[i][k] < 0) first[i][k] = l; }
      R = N; minj.push(R.map((row) => row.indexOf(1)));
    }
    return { R, first, minj };
  };
  const polaDari = (s, L) => { const p = (s || 'L').toUpperCase().replace(/[^LG]/g, '') || 'L'; return Array.from({ length: L }, (_, i) => p[i % p.length]).join(''); };
  M17._reach = reach;
  const REAL = {
    L: () => { const v1 = preset('mistral7b-v01'), v3 = preset('mistral7b-v03'); return `Mistral 7B v0.1 pada 32.768 token: <b>${mem(cacheBytes(v1, 32768))}</b>; v0.3 tanpa jendela: ${mem(cacheBytes(v3, 32768))}.`; },
    LG: () => { const p = preset('gptoss-20b'); return `gpt-oss-20b pada 131.072 token: <b>${mem(cacheBytes(p, 131072))}</b>; bila semua layer global: ${mem(cacheBytes(p, 131072, 2, 1, true))}.`; },
    LLLLLG: () => { const p = preset('gemma3-27b'); return `Gemma 3 27B pada 131.072 token: <b>${mem(cacheBytes(p, 131072))}</b>; bila semua 62 layer global: ${mem(cacheBytes(p, 131072, 2, 1, true))}.`; },
    LLLLG: () => { const p = preset('gemma4-e2b'); return `Gemma 4 E2B pada 131.072 token: <b>${mem(cacheBytes(p, 131072))}</b> (hanya 15 dari 35 layer menyimpan cache; 20 layer memakai ulang KV).`; },
    G: () => `Llama 3.1 8B (semua global) pada 131.072 token: <b>${mem(cacheBytes(preset('llama31-8b'), 131072))}</b>.`,
  };
  VAI.lab('lab-sliding-window', (el) => {
    const { c, r } = kit(el); let st = null;
    const gridP = Plot.mount(r('grid'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const T = st.T, size = Math.min(w - 50, h - 40), cs = size / T, x0 = 40, y0 = 26;
      Plot.text(ctx, Plot.fitText(ctx, [`siapa memengaruhi siapa setelah ${st.L} layer (baris = query, kolom = key)`, `jangkauan setelah ${st.L} layer (baris = query)`], w - 16, { size: 11.5, theme }), 8, 15, { theme, size: 11.5, color: theme.ink2 });
      for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) { const f = st.first[i][j]; ctx.fillStyle = f < 0 ? theme.panel2 : Plot.rgb(Plot.cmap('viridis', st.L ? f / st.L : 0)); ctx.fillRect(x0 + j * cs, y0 + i * cs, Math.ceil(cs) - (cs > 6 ? 1 : 0), Math.ceil(cs) - (cs > 6 ? 1 : 0)); }
      ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.strokeRect(x0, y0 + st.i * cs, (st.i + 1) * cs, cs);
      [0, Math.floor((T - 1) / 2), T - 1].forEach((t) => { Plot.text(ctx, String(t), x0 - 5, y0 + t * cs + cs / 2 + 4, { theme, size: 10, align: 'right', mono: true }); Plot.text(ctx, String(t), x0 + t * cs + cs / 2, y0 + T * cs + 13, { theme, size: 10, align: 'center', mono: true }); });
      const lx = x0 + size + 2; if (w - lx > 40) { const hb = Math.min(size, 160); for (let k = 0; k <= 40; k++) { ctx.fillStyle = Plot.rgb(Plot.cmap('viridis', k / 40)); ctx.fillRect(lx + 4, y0 + hb - (k / 40) * hb, 10, hb / 40 + 1); } Plot.text(ctx, 'layer 0', lx + 18, y0 + hb, { theme, size: 10 }); Plot.text(ctx, `layer ${st.L}`, lx + 18, y0 + 10, { theme, size: 10 }); }
    }, { height: 380 });
    const sideP = Plot.mount(r('side'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const half = w < 560 ? w : (w - 20) / 2, rowH = Math.max(8, Math.min(16, 150 / st.L));
      Plot.text(ctx, `tangga jangkauan query ${st.i}`, 8, 15, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      const a1 = { x0: 64, x1: half - 10, y0: 26 }, sx = (j) => a1.x0 + (j / Math.max(1, st.i)) * (a1.x1 - a1.x0);
      st.minj.forEach((mj, l) => { const y = a1.y0 + l * (rowH + 3), m = mj[st.i]; Plot.text(ctx, `${st.pola[l]} ${l + 1}`, a1.x0 - 8, y + rowH - 2, { theme, size: 10.5, align: 'right', mono: true, color: st.pola[l] === 'G' ? theme.accent : theme.ink2 }); ctx.fillStyle = st.pola[l] === 'G' ? theme.accent : theme.violet; ctx.globalAlpha = 0.85; ctx.fillRect(sx(m), y, Math.max(2, sx(st.i) - sx(m)), rowH); ctx.globalAlpha = 1; Plot.text(ctx, `≥ ${m}`, Math.min(sx(m) + 3, a1.x1 - 30), y + rowH - 2, { theme, size: 10, mono: true, color: theme.bg }); });
      const ox = w < 560 ? 0 : half + 20, oy = w < 560 ? a1.y0 + st.L * (rowH + 3) + 26 : 0;
      Plot.text(ctx, 'slot cache per layer', ox + 8, oy + 15, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      const bw = Math.max(4, Math.min(22, (w - ox - 30) / st.L - 4)), hb = 110, base = oy + 30 + hb;
      st.pola.split('').forEach((p, l) => { const v = p === 'G' ? st.T : Math.min(st.T, st.W), hh = (v / st.T) * hb, x = ox + 16 + l * (bw + 4); ctx.fillStyle = p === 'G' ? theme.accent : theme.ink2; ctx.globalAlpha = 0.8; ctx.fillRect(x, base - hh, bw, hh); ctx.globalAlpha = 1; });
      Plot.text(ctx, `lokal: min(T, W) = ${Math.min(st.T, st.W)} · global: T = ${st.T}`, ox + 8, base + 16, { theme, size: 10.5, color: theme.ink2 });
    }, { height: 230 });
    const update = () => {
      const T = +c('T').value, W = +c('W').value, L = +c('L').value, sel = c('pola').value, konv = segVal(c('konv'));
      if (+c('i').max !== T - 1) { c('i').max = T - 1; if (+c('i').value > T - 1) c('i').value = T - 1; VAI.refreshControls(el); }
      show(r('custombox'), sel === 'custom');
      const pola = polaDari(sel === 'custom' ? c('custom').value : sel, L), i = +c('i').value, res = reach(T, W, pola, konv);
      const hb = Math.max(st && st.T === T ? 0 : 0, 0); void hb;
      st = { T, W, L, pola, i, first: res.first, minj: res.minj };
      const m = res.minj[L - 1][i], allL = !pola.includes('G'), wv = konv === 'mistral' ? W : W - 1;
      const slot = pola.split('').reduce((s, p) => s + (p === 'G' ? T : Math.min(T, W)), 0);
      gridP.setHeight(Math.min(380, Math.max(240, (gridP.w || 380) - 10)));
      sideP.setHeight((sideP.w || 600) < 560 ? 26 + L * (Math.max(8, Math.min(16, 150 / L)) + 3) + 190 : 190);
      r('out').innerHTML = stat(nf(i - m, 0), `jangkauan query ${i} (token ≥ ${m})`, 'acc') + (allL ? stat(`${L} × ${wv} = ${L * wv}`, konv === 'mistral' ? 'L · W (paper Mistral)' : 'L · (W − 1)') : stat('seluruh prefiks', 'sesudah layer global pertama')) + stat(nf(slot, 0), 'total slot cache semua layer', 'cyan') + stat(nf(L * T, 0), 'bila semua layer global') + stat(nf((L * T) / slot, 2) + '×', 'penghematan cache');
      const real = REAL[sel];
      r('info').innerHTML = `<h4>Pola: <code>${pola}</code></h4><p class="small">L = lokal (jendela ${W}${konv === 'mistral' ? ' + 1 posisi' : ' kunci termasuk diri sendiri'}), G = global.</p>` + (real ? `<h4>Model nyata dengan pola ini</h4><p class="small mb0">${real()}</p>` : '<p class="small mb0">Pola kustom: tidak dipetakan ke model nyata.</p>');
      gridP.redraw(); sideP.redraw();
    };
    el.addEventListener('input', VAI.debounce(update, 20));
    el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     LAB 5 — FlashAttention: hasil sama, urutan hitung beda (2D, simulasi)
     ===================================================================== */
  const KASUS = [{ seed: 1, T: 8, d: 4, Br: 4, Bc: 4, causal: false }, { seed: 1, T: 8, d: 4, Br: 2, Bc: 2, causal: false }, { seed: 7, T: 8, d: 4, Br: 3, Bc: 3, causal: true }, { seed: 42, T: 12, d: 4, Br: 4, Bc: 4, causal: true }, { seed: 42, T: 12, d: 4, Br: 12, Bc: 12, causal: true }, { seed: 2026, T: 16, d: 8, Br: 4, Bc: 8, causal: false }];
  const qkv = (seed, T, d) => { const g = IMG.rng(seed), mk = () => Array.from({ length: T }, () => Array.from({ length: d }, () => g.normal())); const Q = mk(), K = mk(), V = mk(); return { Q, K, V }; };
  const naiveAttn = (Q, K, V, causal) => {
    const T = Q.length, d = Q[0].length, sc = 1 / Math.sqrt(d), S = Q.map((q, i) => K.map((k, j) => (causal && j > i ? -Infinity : q.reduce((s, x, e) => s + x * k[e], 0) * sc)));
    const O = S.map((row) => { const mx = Math.max(...row), p = row.map((s) => Math.exp(s - mx)), z = p.reduce((a, b) => a + b, 0); return V[0].map((_, e) => p.reduce((s, pj, j) => s + pj * V[j][e], 0) / z); });
    return { S, O };
  };
  /** generator langkah FlashAttention-2 (blok baris luar); f32 = Math.fround di setiap operasi */
  function* flashSteps(Q, K, V, Br, Bc, causal, f32) {
    const T = Q.length, d = Q[0].length, R = f32 ? Math.fround : (x) => x, sc = R(1 / Math.sqrt(d)), O = Array.from({ length: T }, () => new Array(d).fill(0));
    for (let i0 = 0; i0 < T; i0 += Br) {
      const br = Math.min(Br, T - i0), m = new Array(br).fill(-Infinity), l = new Array(br).fill(0), acc = Array.from({ length: br }, () => new Array(d).fill(0));
      for (let j0 = 0; j0 < T; j0 += Bc) {
        const bc = Math.min(Bc, T - j0);
        if (causal && j0 > i0 + br - 1) { yield { i0, j0, br, bc, skip: true, m, l, O }; continue; }
        for (let r = 0; r < br; r++) {
          const s = []; for (let cI = 0; cI < bc; cI++) { const ii = i0 + r, jj = j0 + cI; if (causal && jj > ii) { s.push(-Infinity); continue; } let t = 0; for (let e = 0; e < d; e++) t = R(t + R(Q[ii][e] * K[jj][e])); s.push(R(t * sc)); }
          const mNew = Math.max(m[r], ...s), alpha = isFinite(m[r]) ? R(Math.exp(R(m[r] - mNew))) : 0, p = s.map((x) => (x === -Infinity ? 0 : R(Math.exp(R(x - mNew)))));
          l[r] = R(R(alpha * l[r]) + p.reduce((a, b) => R(a + b), 0));
          for (let e = 0; e < d; e++) { let t = R(alpha * acc[r][e]); for (let cI = 0; cI < bc; cI++) t = R(t + R(p[cI] * V[j0 + cI][e])); acc[r][e] = t; }
          m[r] = mNew;
        }
        const last = j0 + Bc >= T || (causal && j0 + Bc > i0 + br - 1);
        if (last) for (let r = 0; r < br; r++) O[i0 + r] = acc[r].map((x) => R(x / l[r]));
        yield { i0, j0, br, bc, skip: false, m: m.slice(), l: l.slice(), O, done: last };
      }
    }
    return O;
  }
  const flashRun = (Q, K, V, Br, Bc, causal, f32) => { const it = flashSteps(Q, K, V, Br, Bc, causal, f32); let n = 0, sk = 0, res; while (!(res = it.next()).done) { if (res.value.skip) sk++; else n++; } return { O: res.value, dihitung: n, dilewati: sk }; };
  const maxDiff = (A, B) => { let m = 0; for (let i = 0; i < A.length; i++) for (let j = 0; j < A[i].length; j++) m = Math.max(m, Math.abs(A[i][j] - B[i][j])); return m; };
  const ROW = { s: [1, 3, 2, 5], V: [[1, 0], [0, 1], [1, 1], [2, 0]] };
  const rowTrace = () => { let m = -Infinity, l = 0, o = [0, 0]; const tr = []; for (const [a, b] of [[0, 2], [2, 4]]) { const sb = ROW.s.slice(a, b), mN = Math.max(m, ...sb), al = isFinite(m) ? Math.exp(m - mN) : 0, p = sb.map((x) => Math.exp(x - mN)); l = al * l + p[0] + p[1]; o = o.map((x, e) => al * x + p[0] * ROW.V[a][e] + p[1] * ROW.V[a + 1][e]); m = mN; tr.push({ blok: sb, m, alpha: al, p, l, o: o.slice() }); } return { tr, out: o.map((x) => x / l) }; };
  M17._flash = { KASUS, qkv, naiveAttn, flashRun, maxDiff, rowTrace };

  VAI.lab('lab-flash', (el) => {
    const { c, r } = kit(el); let st = null, timer = null;
    const cfg = () => { const k = +c('kasus').value; if (k < 6) return KASUS[k]; const T = +c('T').value; return { seed: 1, T, d: 4, Br: Math.min(+c('Br').value, T), Bc: Math.min(+c('Bc').value, T), causal: c('causal').checked }; };
    const naifP = Plot.mount(r('naif'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      if (st.mode === 'row') { // skor satu baris sebagai batang, dua blok
        Plot.text(ctx, 'satu baris skor, dua blok', 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
        const a = Plot.area(w, h, { l: 34, r: 10, t: 30, b: 30 }), { sx, sy } = Plot.axes(ctx, a, { x: [-0.5, 3.5], y: [0, 6], theme, xticks: [0, 1, 2, 3], xfmt: (v) => 's' + (v + 1) });
        ROW.s.forEach((s, j) => { const blk = j < 2 ? 0 : 1, on = st.rowStep > blk; ctx.fillStyle = blk ? theme.violet : theme.cyan; ctx.globalAlpha = on ? 0.9 : 0.3; ctx.fillRect(sx(j) - 16, sy(s), 32, a.y1 - sy(s)); ctx.globalAlpha = 1; Plot.text(ctx, String(s), sx(j), sy(s) - 5, { theme, size: 12, align: 'center', mono: true }); });
        Plot.text(ctx, 'blok 1', sx(0.5), a.y1 + 26, { theme, size: 11, align: 'center', color: theme.cyan }); Plot.text(ctx, 'blok 2', sx(2.5), a.y1 + 26, { theme, size: 11, align: 'center', color: theme.violet });
        return;
      }
      const T = st.T, size = Math.min(w - 24, h - 40), cs = size / T, x0 = 12, y0 = 28;
      Plot.text(ctx, Plot.fitText(ctx, [`naif: matriks skor penuh, ${T}×${T} = ${T * T} sel sekaligus`, `naif: ${T * T} sel`], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      let mx = 0; st.S.forEach((row) => row.forEach((v) => { if (isFinite(v)) mx = Math.max(mx, Math.abs(v)); }));
      for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) { const v = st.S[i][j]; ctx.fillStyle = isFinite(v) ? Plot.rgb(Plot.cmap('diverge', 0.5 + 0.5 * v / (mx || 1))) : theme.panel2; ctx.fillRect(x0 + j * cs, y0 + i * cs, cs - 1, cs - 1); }
    }, { height: 300 });
    const flashP = Plot.mount(r('flash'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      if (st.mode === 'row') {
        const t = st.trace.tr, k = st.rowStep;
        Plot.text(ctx, 'statistik berjalan', 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
        const lines = k === 0 ? ['m = −∞, ℓ = 0, o = [0; 0]', 'klik Langkah'] : [`m = ${nf(t[k - 1].m, 0)}${k === 2 ? ` (α = e^${3 - 5} = ${fx(t[1].alpha, 6)})` : ''}`, `ℓ = ${fx(t[k - 1].l, 6)}`, `o = [${fx(t[k - 1].o[0], 6)}; ${fx(t[k - 1].o[1], 6)}]`].concat(k === 2 ? [`o / ℓ = [${fx(st.trace.out[0], 6)}; ${fx(st.trace.out[1], 6)}]`] : []);
        lines.forEach((s, i) => Plot.text(ctx, Plot.fitText(ctx, [s], w - 16, { size: 13, mono: true, theme }), 8, 48 + i * 26, { theme, size: 13, mono: true, color: i === 3 ? theme.accent : theme.ink }));
        return;
      }
      const T = st.T, size = Math.min(w - 24, h - 40), cs = size / T, x0 = 12, y0 = 28;
      Plot.text(ctx, Plot.fitText(ctx, [`per blok: ubin ${st.Br}×${st.Bc} + 2×${st.Br} statistik = ${st.Br * st.Bc + 2 * st.Br} sel`, `ubin ${st.Br}×${st.Bc}`], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      ctx.strokeStyle = theme.line; for (let i = 0; i <= T; i++) { ctx.beginPath(); ctx.moveTo(x0, y0 + i * cs); ctx.lineTo(x0 + T * cs, y0 + i * cs); ctx.stroke(); ctx.beginPath(); ctx.moveTo(x0 + i * cs, y0); ctx.lineTo(x0 + i * cs, y0 + T * cs); ctx.stroke(); }
      st.hist.forEach((s, k) => { const X = x0 + s.j0 * cs, Y = y0 + s.i0 * cs, W2 = s.bc * cs, H2 = s.br * cs; if (s.skip) { ctx.save(); ctx.strokeStyle = theme.muted; ctx.globalAlpha = 0.5; for (let q = -H2; q < W2; q += 6) { ctx.beginPath(); ctx.moveTo(X + Math.max(0, q), Y + Math.max(0, -q)); ctx.lineTo(X + Math.min(W2, q + H2), Y + Math.min(H2, H2 - (q + H2 - Math.min(W2, q + H2)))); ctx.stroke(); } ctx.restore(); } else { ctx.fillStyle = theme.accent; ctx.globalAlpha = k === st.hist.length - 1 ? 0.55 : 0.18; ctx.fillRect(X + 1, Y + 1, W2 - 2, H2 - 2); ctx.globalAlpha = 1; } if (k === st.hist.length - 1) { ctx.strokeStyle = theme.accent; ctx.lineWidth = 2.5; ctx.strokeRect(X + 1, Y + 1, W2 - 2, H2 - 2); ctx.lineWidth = 1; } });
      for (let i = 0; i < T; i++) if (st.rowsDone[i]) { ctx.fillStyle = theme.cyan; ctx.fillRect(x0 + T * cs + 4, y0 + i * cs + 2, 6, cs - 4); }
    }, { height: 300 });
    const reset = () => {
      if (timer) { clearInterval(timer); timer = null; c('run').textContent = 'Jalankan'; }
      const mode = segVal(c('mode')), k = cfg(), f32 = segVal(c('prec')) === '32';
      show(r('kasusbox'), mode === 'mat'); show(r('bebas'), mode === 'mat' && +c('kasus').value === 6); show(r('presbox'), mode === 'mat');
      if (mode === 'row') { st = { mode, rowStep: 0, trace: rowTrace() }; render(); return; }
      const { Q, K, V } = qkv(k.seed, k.T, k.d), nv = naiveAttn(Q, K, V, k.causal);
      st = Object.assign({ mode, f32, Q, K, V, S: nv.S, On: nv.O, it: flashSteps(Q, K, V, k.Br, k.Bc, k.causal, f32), hist: [], rowsDone: new Array(k.T).fill(false), done: false, cur: null }, k);
      const tiles = Math.ceil(k.T / k.Br) * Math.ceil(k.T / k.Bc); st.total = tiles;
      render();
    };
    const step = () => {
      if (!st) return;
      if (st.mode === 'row') { st.rowStep = Math.min(2, st.rowStep + 1); render(); return st.rowStep < 2; }
      if (st.done) return false;
      const res = st.it.next();
      if (res.done) { st.done = true; st.Of = res.value; render(); return false; }
      st.cur = res.value; st.hist.push({ i0: res.value.i0, j0: res.value.j0, br: res.value.br, bc: res.value.bc, skip: res.value.skip });
      if (res.value.done) for (let q = 0; q < res.value.br; q++) st.rowsDone[res.value.i0 + q] = true;
      if (st.hist.length === st.total) { const fin = st.it.next(); st.done = true; st.Of = fin.value; }
      render(); return !st.done;
    };
    const render = () => {
      if (st.mode === 'row') {
        const t = st.trace.tr;
        r('stat').innerHTML = `<table class="m17-steps-t"><thead><tr><th>langkah</th><th>m</th><th>α</th><th>e^(s−m)</th><th>ℓ</th><th>o</th></tr></thead><tbody>${t.map((s, i) => `<tr class="${st.rowStep === i + 1 ? 'on' : ''}"><td>blok ${i + 1} = [${s.blok.join(', ')}]</td><td>${st.rowStep > i ? nf(s.m, 0) : '·'}</td><td>${st.rowStep > i ? (i ? fx(s.alpha, 6) : '—') : '·'}</td><td>${st.rowStep > i ? '[' + s.p.map((x) => fx(x, 6)).join('; ') + ']' : '·'}</td><td>${st.rowStep > i ? fx(s.l, 6) : '·'}</td><td>${st.rowStep > i ? '[' + s.o.map((x) => fx(x, 6)).join('; ') + ']' : '·'}</td></tr>`).join('')}</tbody></table>`;
        r('out').innerHTML = stat(st.rowStep === 2 ? `[${fx(st.trace.out[0], 6)}; ${fx(st.trace.out[1], 6)}]` : '–', 'keluaran o / ℓ', 'acc') + stat('[1,718495; 0,153828]', 'softmax penuh × V') + stat(`${st.rowStep} / 2`, 'blok diproses');
      } else {
        const memN = st.T * st.T, memF = st.Br * st.Bc + 2 * st.Br, nDone = st.hist.filter((s) => !s.skip).length, nSkip = st.hist.filter((s) => s.skip).length;
        const diff = st.done ? maxDiff(st.On, st.Of) : null;
        const cur = st.cur && !st.cur.skip ? `<div class="m17-vec">blok baris ${st.cur.i0 / st.Br + 1}, blok kolom ${Math.floor(st.cur.j0 / st.Bc) + 1}<br><b>m</b> = [${st.cur.m.map((x) => (isFinite(x) ? fx(x, 3) : '−∞')).join('; ')}]<br><b>ℓ</b> = [${st.cur.l.map((x) => fx(x, 3)).join('; ')}]</div>` : st.cur && st.cur.skip ? '<div class="m17-vec">ubin di kanan diagonal: dilewati (causal)</div>' : '<div class="m17-vec">klik Langkah atau Jalankan</div>';
        r('stat').innerHTML = cur + (st.done ? `<div class="m17-vec">O baris 0 = [${st.Of[0].map((x) => fx(x, 6)).join('; ')}]<br>O baris ${st.T - 1} = [${st.Of[st.T - 1].map((x) => fx(x, 6)).join('; ')}]</div>` : '');
        r('out').innerHTML = stat(diff == null ? '–' : sci(diff, 1), 'maks |O naif − O per blok|', 'acc') + stat(nf(memN, 0), 'memori kerja naif (T²)') + stat(nf(memF, 0), 'memori kerja per blok', memF < memN ? 'good' : 'bad') + stat(`${nDone} / ${nSkip}`, 'ubin dihitung / dilewati') + stat(fx(st.Q[0][0], 6), 'Q[0][0] (cek RNG)', 'cyan');
      }
      naifP.redraw(); flashP.redraw();
    };
    c('step').addEventListener('click', () => step());
    c('run').addEventListener('click', () => {
      if (timer) { clearInterval(timer); timer = null; c('run').textContent = 'Jalankan'; return; }
      if (st && ((st.mode === 'row' && st.rowStep >= 2) || st.done)) reset();
      c('run').textContent = 'Jeda';
      timer = setInterval(() => { if (!step()) { clearInterval(timer); timer = null; c('run').textContent = 'Jalankan'; } }, reduced() ? 60 : 280);
    });
    c('reset').addEventListener('click', reset);
    el.addEventListener('change', (e) => { const t = e.target.closest('[data-c]'); if (t && !['step', 'run', 'reset'].includes(t.dataset.c)) reset(); });
    el.addEventListener('input', (e) => { if (['T', 'Br', 'Bc'].includes(e.target.dataset.c)) { const T = +c('T').value; ['Br', 'Bc'].forEach((n) => { if (+c(n).max !== T) { c(n).max = T; if (+c(n).value > T) c(n).value = T; } }); VAI.refreshControls(el); reset(); } });
    new IntersectionObserver((e) => { if (!e[e.length - 1].isIntersecting && timer) { clearInterval(timer); timer = null; c('run').textContent = 'Jalankan'; } }).observe(el);
    reset(); while (step());   // tampilan awal: kasus pertama sudah selesai dihitung
  });

  /* =====================================================================
     LAB 6 — Ke mana attention dibuang (2D, aset gpt2-attn)
     ===================================================================== */
  // data pembanding dari sidecar R17 sink_gpt2 (inferensi CPU GPT-2 rev 607a30d, 24 Des 2026)
  const NOBOS = [[0.373,0.0033,0.3541,0.0411,0.1524,0.0756,0.3155,0.2083,0.2394,0.3475,0.3019,0.3031],[0.26,0.3244,0.3382,0.5231,0.5089,0.4182,0.5565,0.4864,0.5053,0.619,0.0015,0.1607],[0.3825,0.706,0.1718,0.2794,0.4505,0.2608,0.6043,0.2449,0.2861,0.2104,0.3687,0.7177],[0.856,0.6199,0.208,0.5096,0.8541,0.6624,0.271,0.2975,0.3466,0.5352,0.6599,0.4206],[0.5547,0.5338,0.8105,0.4263,0.7118,0.7196,0.5665,0.296,0.7268,0.6164,0.8783,0.0806],[0.7681,0.911,0.5151,0.5806,0.5659,0.8338,0.6456,0.7905,0.7509,0.8445,0.6427,0.7315],[0.5004,0.7478,0.842,0.7321,0.5822,0.7013,0.7664,0.5816,0.4979,0.8609,0.8555,0.684],[0.6116,0.8628,0.9418,0.7179,0.7837,0.7467,0.8191,0.7888,0.6523,0.7885,0.8616,0.8019],[0.8303,0.8624,0.6998,0.8145,0.7841,0.6191,0.651,0.643,0.6343,0.7696,0.7105,0.7728],[0.7884,0.8907,0.8443,0.5549,0.8593,0.8501,0.9063,0.7844,0.7566,0.9247,0.7279,0.9182],[0.7763,0.8721,0.8435,0.7855,0.7273,0.7332,0.8769,0.6827,0.8974,0.6843,0.8535,0.7622],[0.2738,0.7777,0.8257,0.6187,0.7412,0.8297,0.852,0.7992,0.0002,0.8677,0.5938,0.617]];
  const VNORM = [0.85, 0.655, 0.402, 0.37, 0.18, 0.216, 0.113, 0.093, 0.091, 0.088, 0.122, 0.129];
  let SINK = null;
  const sinkData = () => {
    if (SINK) return SINK;
    const a = VAI.assets['gpt2-attn'], b64 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(i); return u; };
    SINK = a.sentences.map((s) => ({ key: s.key, text: s.text, T: s.T, tokens: s.tokens, u: b64(s.data) }));
    return SINK;
  };
  const att = (s, l, h, i, j) => s.u[(l * 12 + h) * s.T * (s.T + 1) / 2 + i * (i + 1) / 2 + j] / 255;
  /** porsi attention ke token pertama: rata-rata A[i][0] untuk i ≥ i0, lalu rata-rata kalimat terpilih */
  const shareMat = (i0, which) => { const S = sinkData(), list = which == null ? S : [S[which]], M = Array.from({ length: 12 }, () => new Array(12).fill(0)); for (const s of list) for (let l = 0; l < 12; l++) for (let h = 0; h < 12; h++) { let t = 0, n = 0; for (let i = i0; i < s.T; i++) { t += att(s, l, h, i, 0); n++; } M[l][h] += t / n / list.length; } return M; };
  const baseline = (i0, which) => { const S = sinkData(), list = which == null ? S : [S[which]]; let b = 0; for (const s of list) { let t = 0, n = 0; for (let i = i0; i < s.T; i++) { t += 1 / (i + 1); n++; } b += t / n / list.length; } return b; };
  const sinkToy = (s, b) => { const e = s.map(Math.exp), eb = b == null ? 0 : Math.exp(b), z = eb + e.reduce((x, y) => x + y, 0); return { p: e.map((x) => x / z), sisa: eb / z }; };
  M17._sink = { shareMat, baseline, sinkToy, sinkData, att };

  VAI.lab('lab-attention-sink', (el) => {
    const { c, r } = kit(el); let st = null, selLH = [9, 9];
    const S = sinkData();
    c('kal').innerHTML = '<option value="all">semua 16 kalimat</option>' + S.map((s, k) => `<option value="${k}">${esc(s.key)} · ${esc(s.text.length > 34 ? s.text.slice(0, 33) + '…' : s.text)}</option>`).join('');
    let geo = null;
    const heatP = Plot.mount(r('heat'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      Plot.text(ctx, st.nobos ? 'porsi ke token pertama · tanpa BOS (R17)' : 'porsi ke token pertama (layer × head)', 8, 15, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      const a = { x0: 4, y0: 24, x1: w - 6, y1: h - 6 };
      geo = Plot.matrix(ctx, a, st.M, { rowLabels: st.M.map((_, l) => 'L' + l), colLabels: st.M[0].map((_, hh) => String(hh)), vmin: 0, vmax: 1, cmap: 'viridis', values: w > 520, digits: 2, highlight: selLH, theme, labelSize: 10.5 });
      ctx.save(); ctx.strokeStyle = theme.ink; ctx.lineWidth = 1; ctx.setLineDash([2, 2]);
      for (let l = 0; l < 12; l++) for (let hh = 0; hh < 12; hh++) if (st.M[l][hh] > st.thr && !(l === selLH[0] && hh === selLH[1])) ctx.strokeRect(geo.x0 + hh * geo.cw + 2, geo.y0 + l * geo.ch + 2, geo.cw - 4, geo.ch - 4);
      ctx.restore();
    }, { height: 300 });
    r('heat').addEventListener('click', (e) => { if (!geo) return; const p = heatP.pos(e), cell = geo.cell(p.x, p.y); if (cell) { selLH = cell; update(); } });
    const lineP = Plot.mount(r('line'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const items = [{ label: 'porsi ke token pertama', color: theme.accent }, { label: 'attention seragam', color: theme.ink2, dash: [5, 4] }, { label: 'norma value tok 0 ÷ lain', color: theme.cyan }];
      const rows = Plot.legendRows(ctx, items, w - 50, theme).length;
      const a = Plot.area(w, h, { l: 40, r: 10, t: 12 + 16 * rows, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 11], y: [0, 1], theme, xticks: [0, 2, 4, 6, 8, 10], xlabel: 'layer' });
      Plot.legendWrap(ctx, items, a.x0 + 4, 14, w - 50, theme);
      const xs = st.perLayer.map((_, l) => l);
      ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = theme.ink2; ctx.beginPath(); ctx.moveTo(a.x0, sy(st.base)); ctx.lineTo(a.x1, sy(st.base)); ctx.stroke(); ctx.restore();
      Plot.line(ctx, xs, VNORM, sx, sy, { color: theme.cyan, width: 1.8 });
      Plot.line(ctx, xs, st.perLayer, sx, sy, { color: theme.accent, width: 2.6 });
      st.perLayer.forEach((v, l) => Plot.dot(ctx, sx(l), sy(v), l === selLH[0] ? 5 : 3, theme.accent));
    }, { height: 300 });
    const mapP = Plot.mount(r('map'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const s = S[st.mapIdx], T = s.T, [l, hh] = selLH, Mx = Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, j) => (j <= i ? att(s, l, hh, i, j) : 0)));
      const lab = s.tokens.map((t) => t.replace('<|endoftext|>', '⟨awal⟩').replace(/^ /, '·').replace(/\n/g, '↵'));
      Plot.text(ctx, Plot.fitText(ctx, [`head ${l}.${hh} pada kalimat "${s.key}": baris = query, kolom = key`, `head ${l}.${hh} · "${s.key}"`], w - 16, { size: 11.5, weight: 650, theme }), 8, 15, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      const side = Math.min(w - 8, h - 30), a = { x0: 4, y0: 22, x1: 4 + side, y1: 22 + side - 4 };
      const g2 = Plot.matrix(ctx, a, Mx, { rowLabels: lab, colLabels: lab, mask: (i, j) => j > i, vmin: 0, vmax: 1, cmap: 'magma', theme, labelSize: 10, maxLabel: 9, colRotate: 'auto' });
      ctx.strokeStyle = theme.accent; ctx.lineWidth = 2.4; ctx.strokeRect(g2.x0 + 1, g2.y0 + 1, g2.cw - 2, g2.ch * T - 2);
      let sh = 0; for (let i = 1; i < T; i++) sh += Mx[i][0] / (T - 1);
      st.mapShare = sh;
    }, { height: 420 });
    const toyP = Plot.mount(r('toyc'), ({ ctx, w, theme }) => {
      if (!st) return;
      const t = st.toy, items = t.p.map((p, k) => ({ label: `token ${k + 1}`, value: p, color: theme.violet })).concat(t.b == null ? [] : [{ label: 'dibuang', value: t.sisa, color: theme.muted }]);
      Plot.hbars(ctx, { x0: 0, x1: w, y0: 4, y1: 4 + items.length * 24 }, items, { max: 1, labelW: 70, rowH: 20, gap: 4, fmt: (v) => fx(v, 4), theme });
    }, { height: 104 });
    const update = () => {
      const nobos = c('nobos').checked, i0 = +segVal(c('i0')), kal = c('kal').value, which = kal === 'all' ? null : +kal, thr = +c('thr').value;
      show(r('kalbox'), !nobos); show(r('i0box'), !nobos);
      const Mx = nobos ? NOBOS : shareMat(i0, which), all = Mx.flat(), mean = all.reduce((a, b) => a + b, 0) / all.length;
      const base = nobos ? baseline(1, null) : baseline(i0, which), perLayer = Mx.map((row) => row.reduce((a, b) => a + b, 0) / 12);
      const s3 = [+c('s0').value, +c('s1').value, +c('s2').value], pakai = c('pakaisink').checked, b = pakai ? +c('b').value : null;
      show(r('bbox'), pakai);
      const toy = Object.assign(sinkToy(s3, b), { b });
      const mapIdx = which == null || nobos ? S.findIndex((s) => s.key === 'panjang') : which;
      let topL = 0; perLayer.forEach((v, l) => { if (v > perLayer[topL]) topL = l; });
      st = { M: Mx, nobos, thr, base, perLayer, toy, mapIdx };
      mapP.setHeight(Math.min(420, Math.round((mapP.w || 400) + 24))); heatP.redraw(); lineP.redraw(); mapP.redraw(); toyP.redraw();
      requestAnimationFrame(() => {
        r('out').innerHTML = stat(fx(mean, 4), 'rata-rata 144 head', 'acc') + stat(fx(base, 4), 'bila attention seragam') + stat(String(all.filter((v) => v > thr).length), `head > ${fx(thr, 2)}`, 'cyan') + stat(`L${topL} · ${fx(perLayer[topL], 3)}`, 'layer dengan sink terkuat') + stat(fx(Mx[selLH[0]][selLH[1]], 3), `head ${selLH[0]}.${selLH[1]} (terpilih)`) + stat(fx(toy.sisa, 4), 'mainan: porsi dibuang ke sink');
      });
    };
    el.addEventListener('input', VAI.debounce(update, 16));
    el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari riset R17 §7 dan skrip code/ (bukan dari kode lab ini)
     ===================================================================== */
  M17.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const L8 = preset('llama31-8b');
    // lab-kalkulator-kv (R17 §7.1)
    row('lab-kalkulator-kv', 'Llama 3.1 8B, 131.072 token, bf16 (byte)', cacheBytes(L8, 131072), 17179869184, 0);
    row('lab-kalkulator-kv', 'titik impas Llama 3.1 8B ≈ 122.532', tImpas(L8, bobotB(L8)), 122532, 1);
    row('lab-kalkulator-kv', 'varian MHA setara (GiB)', cacheBytes(variant(L8, 'mha'), 131072) / GIB, 64, 1e-9);
    row('lab-kalkulator-kv', 'varian MQA (GiB)', cacheBytes(variant(L8, 'mqa'), 131072) / GIB, 2, 1e-9);
    row('lab-kalkulator-kv', 'MLA hipotetis: byte per token', cacheBytes(variant(L8, 'mla'), 1), 36864, 0);
    row('lab-kalkulator-kv', 'GPT-2 small, 1.024 token (byte)', cacheBytes(preset('gpt2'), 1024), 37748736, 0);
    row('lab-kalkulator-kv', 'DeepSeek-V3, 131.072 token (byte)', cacheBytes(preset('deepseek-v3'), 131072), 9210691584, 0);
    row('lab-kalkulator-kv', 'Mistral v0.1 vs v0.3 @32.768: rasio 8×', cacheBytes(preset('mistral7b-v03'), 32768) / cacheBytes(preset('mistral7b-v01'), 32768), 8, 1e-12);
    row('lab-kalkulator-kv', 'gpt-oss-20b, 131.072 token (byte)', cacheBytes(preset('gptoss-20b'), 131072), 3224371200, 0);
    row('lab-kalkulator-kv', 'gpt-oss-20b abaikan jendela (GiB)', cacheBytes(preset('gptoss-20b'), 131072, 2, 1, true) / GIB, 6, 1e-9);
    row('lab-kalkulator-kv', 'Llama 3.1 8B, 32.768 token, batch 8 (GiB)', cacheBytes(L8, 32768, 2, 8) / GIB, 32, 1e-9);
    const asetOK = PRESETS.filter((p) => p.cfg && konfig(p.cfg)).map((p) => { const g = groupsFromConfig(konfig(p.cfg).config); return g.mla ? JSON.stringify(g.mla) === JSON.stringify(p.mla) : sameGroups(g.groups, p.groups); });
    row('lab-kalkulator-kv', 'kelompok cache dari config aset = tabel riset (9 model)', asetOK.filter(Boolean).length, 9, 0);
    // lab-gqa-3d (R17 §7.2)
    const g8 = gqaNums(8, 512, 4), g4 = gqaNums(4, 512, 4), g2 = gqaNums(2, 512, 4), g1 = gqaNums(1, 512, 4);
    row('lab-gqa-3d', 'n_kv 4: peta [0,0,1,1,2,2,3,3]', g4.map.join(',') === '0,0,1,1,2,2,3,3' ? 1 : 0, 1, 0);
    row('lab-gqa-3d', 'n_kv 2: peta [0,0,0,0,1,1,1,1]', g2.map.join(',') === '0,0,0,0,1,1,1,1' ? 1 : 0, 1, 0);
    row('lab-gqa-3d', 'n_kv 8: cache fp32 T 512 (byte)', g8.cache, 1310720, 0);
    row('lab-gqa-3d', 'n_kv 4: cache fp32 T 512 (byte)', g4.cache, 655360, 0);
    row('lab-gqa-3d', 'n_kv 1: cache fp32 T 512 (byte)', g1.cache, 163840, 0);
    row('lab-gqa-3d', 'n_kv 4 bf16: byte per token', gqaNums(4, 1, 2).perTok, 640, 0);
    row('lab-gqa-3d', 'param W_K + W_V per layer (8/4/2/1)', g8.paramKV + g4.paramKV + g2.paramKV + g1.paramKV, 8192 + 4096 + 2048 + 1024, 0);
    row('lab-gqa-3d', 'terukur DynamicCache n_kv 4, T 100, fp32 (byte)', gqaNums(4, 100, 4).cache, 128000, 0);
    // lab-mla (R17 §7.3; skrip code/mla_lowrank.py float64; toleransi ±0,01 untuk float32 browser)
    const m = model(), g = LM.generate(m, [1, 403, 407, 261, 378], { steps: 251, temperature: 0, stopAtBos: false });
    row('lab-mla', 'LM greedy mereproduksi 256 id sidecar', g.ids.filter((id, i) => id === IDS256[i]).length, 256, 0);
    const D = data260(), E = (l, mo) => energi(svdOf(D[l], mo).S);
    row('lab-mla', 'layer 0 K pra-RoPE rank 90% (= 1)', rankFrac(E(0, 'kpre'), 0.9), 1, 0);
    row('lab-mla', 'layer 0 K pasca-RoPE rank 90% (= 4)', rankFrac(E(0, 'kpost'), 0.9), 4, 0);
    row('lab-mla', 'layer 0 V rank 90% / 99% (16 / 27)', rankFrac(E(0, 'v'), 0.9) * 100 + rankFrac(E(0, 'v'), 0.99), 1627, 0);
    row('lab-mla', 'layer 4 K pra rank 99% (= 10)', rankFrac(E(4, 'kpre'), 0.99), 10, 0);
    row('lab-mla', 'galat keluaran L0 K pra r 8 (0,228)', galat260(0, 'kpre', 8).out, 0.228, 0.01);
    row('lab-mla', 'galat keluaran L0 K pra r 16 (0,126)', galat260(0, 'kpre', 16).out, 0.1258, 0.01);
    row('lab-mla', 'galat keluaran L0 K pasca r 16 (0,635)', galat260(0, 'kpost', 16).out, 0.635, 0.01);
    row('lab-mla', 'galat keluaran L2 V r 16 (0,343)', galat260(2, 'v', 16).out, 0.3427, 0.01);
    row('lab-mla', 'galat keluaran L2 V r 24 (0,137)', galat260(2, 'v', 24).out, 0.1371, 0.01);
    row('lab-mla', 'r = 32 (penuh) → galat ≈ 0', galat260(1, 'kpost', 32).out, 0, 1e-6);
    const Rr = energi(randSvd(256, 64).S);
    row('lab-mla', 'Gauss 256×64 IMG.rng(0): rank 90% di 48–50', rankFrac(Rr, 0.9), 49, 1);
    row('lab-mla', 'nanowhale K = V: rank penuh → galat ≈ 0', galatNW(0, 3, 19).out, 0, 1e-6);
    // lab-sliding-window (R17 §7.4)
    const r1 = reach(16, 4, 'LLLLL');
    row('lab-sliding-window', 'T16 W4 lokal: query 15 per layer ≥ 12, 9, 6, 3, 0', r1.minj.map((mj) => mj[15]).join(',') === '12,9,6,3,0' ? 1 : 0, 1, 0);
    row('lab-sliding-window', 'T32 W4 L4 lokal: query 31 ≥ 19', reach(32, 4, 'LLLL').minj[3][31], 19, 0);
    const r3 = reach(32, 4, 'LG');
    row('lab-sliding-window', 'pola 1:1: layer 1 ≥ 28, layer 2 ≥ 0', r3.minj[0][31] * 100 + r3.minj[1][31], 2800, 0);
    row('lab-sliding-window', 'W ≥ T: satu layer = causal penuh', reach(16, 16, 'L').minj[0][15], 0, 0);
    row('lab-sliding-window', 'konvensi Mistral: L4 W4 → jangkauan 16', 31 - reach(32, 4, 'LLLL', 'mistral').minj[3][31], 16, 0);
    row('lab-sliding-window', 'rumus L(W−1): L 32, W 4.096', 32 * 4095, 131040, 0);
    row('lab-sliding-window', 'Mistral v0.1 @32.768: 0,5 GiB', cacheBytes(preset('mistral7b-v01'), 32768) / GIB, 0.5, 1e-12);
    // lab-flash (R17 §7.5 sidecar flash_vektor_uji; code/flash_blok.py)
    const tr = rowTrace();
    row('lab-flash', 'dua blok: ℓ setelah blok 2 = 1,203438', tr.tr[1].l, 1.203438, 1e-6);
    row('lab-flash', 'dua blok: keluaran[0] = 1,718495', tr.out[0], 1.718495, 1e-6);
    const EXP = [{ q: 0.965974, o0: [-0.056908, 0.024144, 0.452111, 0.766074], oL: [-0.004993, -0.06243, 0.098731, 0.195265], mem: 24, n: 4, sk: 0 }, { q: 0.965974, mem: 8, n: 16, sk: 0 }, { q: 2.759373, o0: [0.805431, -0.443594, -2.034825, -0.387224], oL: [1.139225, -0.21971, -0.346876, -0.216217], mem: 15, n: 6, sk: 3 }, { q: -0.956162, o0: [0.573507, -0.390939, -2.150402, 0.335166], oL: [0.282537, -0.327448, -0.019211, 0.271082], mem: 24, n: 6, sk: 3 }, { q: -0.956162, mem: 168, n: 1, sk: 0 }, { q: -0.450678, mem: 40, n: 8, sk: 0 }];
    KASUS.forEach((k, ix) => {
      const { Q, K, V } = qkv(k.seed, k.T, k.d), nv = naiveAttn(Q, K, V, k.causal), f = flashRun(Q, K, V, k.Br, k.Bc, k.causal, false), e = EXP[ix], tag = `seed ${k.seed} ubin ${k.Br}×${k.Bc}`;
      row('lab-flash', `${tag}: Q[0][0]`, Q[0][0], e.q, 1e-6);
      row('lab-flash', `${tag}: maks |naif − per blok| float64 ≤ 1e-15`, maxDiff(nv.O, f.O), 0, 1e-15);
      row('lab-flash', `${tag}: memori kerja per blok`, k.Br * k.Bc + 2 * k.Br, e.mem, 0);
      row('lab-flash', `${tag}: ubin dihitung, dilewati`, f.dihitung * 100 + f.dilewati, e.n * 100 + e.sk, 0);
      if (e.o0) { row('lab-flash', `${tag}: O baris 0 [0]`, f.O[0][0], e.o0[0], 1e-6); row('lab-flash', `${tag}: O baris akhir [3]`, f.O[k.T - 1][3], e.oL[3], 1e-6); }
    });
    { const k = KASUS[0], { Q, K, V } = qkv(k.seed, k.T, k.d), nv = naiveAttn(Q, K, V, false), d32 = maxDiff(nv.O, flashRun(Q, K, V, 4, 4, false, true).O); row('lab-flash', 'float32: selisih 10⁻⁹…10⁻⁶ (bukan 0, bukan besar)', d32 > 1e-9 && d32 < 1e-6 ? 1 : 0, 1, 0); }
    // lab-attention-sink (R17 §7.6)
    const SM = shareMat(1, null), all = SM.flat(), mean = all.reduce((a, b) => a + b, 0) / 144, per = SM.map((rw) => rw.reduce((a, b) => a + b, 0) / 12);
    row('lab-attention-sink', 'rata-rata 144 head (uint8) = 0,6061', mean, 0.6061, 5e-4);
    row('lab-attention-sink', 'layer 0 = 0,2820', per[0], 0.282, 5e-4);
    row('lab-attention-sink', 'layer 9 = 0,8157', per[9], 0.8157, 5e-4);
    row('lab-attention-sink', 'layer 11 = 0,6533', per[11], 0.6533, 5e-4);
    row('lab-attention-sink', 'head > 0,5 = 102 (±2)', all.filter((v) => v > 0.5).length, 102, 2);
    row('lab-attention-sink', 'head > 0,8 = 35 (±2)', all.filter((v) => v > 0.8).length, 35, 2);
    row('lab-attention-sink', 'baseline seragam = 0,1687', baseline(1, null), 0.1687, 1e-4);
    row('lab-attention-sink', 'query i ≥ 4 = 0,5529', shareMat(4, null).flat().reduce((a, b) => a + b, 0) / 144, 0.5529, 1e-3);
    row('lab-attention-sink', 'tanpa BOS (data R17) = 0,6074', NOBOS.flat().reduce((a, b) => a + b, 0) / 144, 0.6074, 5e-4);
    row('lab-attention-sink', 'mainan [2,1,0] tanpa sink p₁ = 0,665241', sinkToy([2, 1, 0], null).p[0], 0.665241, 1e-6);
    row('lab-attention-sink', 'mainan [2,1,0] b = 0 sisa = 0,082595', sinkToy([2, 1, 0], 0).sisa, 0.082595, 1e-6);
    row('lab-attention-sink', 'mainan [2,1,0] b = 3 sisa = 0,643914', sinkToy([2, 1, 0], 3).sisa, 0.643914, 1e-6);
    row('lab-attention-sink', 'mainan [−4,−5,−6] b = 0 sisa = 0,973205', sinkToy([-4, -5, -6], 0).sisa, 0.973205, 1e-6);
    return out;
  };
})();
