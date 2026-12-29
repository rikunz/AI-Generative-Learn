/* =========================================================================
   M13 GPT dari Nol — lab interaktif.
   Sumber angka: (1) model stories260K yang berjalan di browser (LM, aset nyata), (2) hitungan di browser
   (TXT.mini, rumus), (3) data bersumber di data.js (VAI.data.m13.lab: paritas PyTorch, rekaman run R13, preset jadwal).
   Lab 'GPT Mainan Belajar' memutar REKAMAN run acuan (LM.tiny belum tersedia di library).
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 });
  const nfx = (v, d = 4) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  /** 3,3·10⁻⁴ gaya Indonesia */
  const sci = (v, d = 2) => {
    if (v === 0) return '0'; if (!isFinite(v)) return '—';
    const a = Math.abs(v); if (a >= 0.01 && a < 1e4) return nf(v, d + 1);
    let e = Math.floor(Math.log10(a)), m = +(v / 10 ** e).toFixed(d);
    if (Math.abs(m) >= 10) { e += 1; m = +(v / 10 ** e).toFixed(d); }
    const ms = nf(m, d); return (ms === '1' ? '' : ms + '·') + '10' + String(e).split('').map((ch) => SUP[ch]).join('');
  };
  const vis = (s) => String(s).replace(/ /g, '·').replace(/\n/g, '↵');
  const LAB = () => VAI.data.m13.lab;
  let MODEL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  const pieceRaw = (id) => { const m = model(); return id === 1 ? '<s>' : m.tok.vocab[id]; };
  /** batang horizontal top-k tanpa sudut membulat (nilai ±0 tetap rapi) */
  const bars = (ctx, a, items, o) => {
    const t = o.theme, lw = o.labelW, rh = o.rowH, gap = o.gap, mx = o.max || 1, bw = Math.max(10, a.x1 - a.x0 - lw - 64);
    items.forEach((it, i) => {
      const y = a.y0 + i * (rh + gap), ww = Math.max(1.5, (bw * Math.max(0, it.value)) / mx);
      Plot.text(ctx, Plot.fitText(ctx, [String(it.label), String(it.label).slice(0, 9) + '…'], lw - 10, { size: 12, mono: true, theme: t }), a.x0 + lw - 8, y + rh / 2 + 4, { align: 'right', size: 12, mono: true, color: it.hl ? t.ink : t.ink2, theme: t });
      ctx.globalAlpha = 0.9; ctx.fillStyle = it.color; ctx.fillRect(a.x0 + lw, y + 2, ww, rh - 4); ctx.globalAlpha = 1;
      Plot.text(ctx, o.fmt(it.value), a.x0 + lw + ww + 6, y + rh / 2 + 4, { size: 11.5, theme: t });
    });
  };

  /* ---------- Bahasa Mini: aliran training '… </s>' tanpa <s> (sama dengan prepare_mini.py) ---------- */
  let STREAM = null;
  const stream = () => {
    if (STREAM) return STREAM;
    const V = TXT.mini.VOCAB, idx = new Map(V.map((w, i) => [w, i])), out = [];
    for (const s of TXT.mini.corpus(20000, 1)) { for (const w of s) out.push(idx.get(w)); out.push(1); }
    return (STREAM = Int32Array.from(out));
  };

  /* =====================================================================
     HERO — stories260K membangkitkan cerita token demi token (dihitung di browser)
     ===================================================================== */
  VAI.lab('hero-m13', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Animasi: model 260 ribu parameter membangkitkan teks token demi token; batang = tiga kandidat teratas tiap langkah.'); el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let w = 300, h = 300, raf = 0, visible = false, last = 0, acc = 0, hold = 0, seed = 1948, st = null;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const start = () => { const m = model(), ids = m.tok.encode('Once upon a time'), cache = m.newCache(); let lg = null; for (const t of ids) lg = m.step(t, cache); st = { ids, n0: ids.length, cache, lg, rng: LM.rng(seed), steps: [], done: false }; };
    const step = () => {
      const m = model(); if (st.done) return;
      const pr = LM.sample.process(st.lg, { temperature: 0.8, topK: 20 }), nx = LM.sample.pick(pr, st.rng), top = LM.sample.top(pr, 3);
      st.steps.push({ id: nx, p: pr[nx], top });
      if (nx === 1 || st.steps.length >= 40 || st.cache.pos >= m.cfg.T) { st.done = true; return; }
      st.ids.push(nx); st.lg = m.step(nx, st.cache);
    };
    const rr = (x, y, ww, hh, r) => { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + ww, y, x + ww, y + hh, r); ctx.arcTo(x + ww, y + hh, x, y + hh, r); ctx.arcTo(x, y + hh, x, y, r); ctx.arcTo(x, y, x + ww, y, r); ctx.closePath(); };
    const draw = () => {
      if (!st) return;
      const css = VAI.css, ink = css('--ink'), mut = css('--muted'), accC = css('--accent'), cyan = css('--cyan'), line = css('--line-2'), mono = css('--font-mono') || 'monospace', m = model();
      ctx.clearRect(0, 0, w, h);
      const pad = 14, fs = Math.max(12.5, Math.min(17, w / 26));
      ctx.textBaseline = 'middle'; ctx.font = `600 11.5px ${mono}`; ctx.fillStyle = mut;
      const head = [`stories260K · ${nf(m.cfg.nParams, 0)} parameter · seed ${seed} · T 0,8 · top-k 20`, `stories260K · seed ${seed} · T 0,8 · top-k 20`, `260K · seed ${seed} · T 0,8`].find((q) => ctx.measureText(q).width <= w - 2 * pad) || `seed ${seed}`;
      ctx.fillText(head, pad, pad + 6);
      // teks: prompt (cyan) + token terpilih (aksen, makin pekat makin yakin)
      ctx.font = `500 ${fs}px ${mono}`;
      const toks = []; for (let i = 1; i < st.n0; i++) toks.push({ t: m.tok.piece(st.ids[i - 1], st.ids[i]), pr: true });
      st.steps.forEach((s, k) => { if (s.id === 1) return; toks.push({ t: m.tok.piece(st.ids[st.n0 + k - 1], s.id), p: s.p }); });
      let x = pad, y = pad + 32; const lh = fs + 9, maxY = h - 118;
      for (const tk of toks) {
        const parts = tk.t.split('\n');
        parts.forEach((part, pi) => {
          if (pi > 0) { x = pad; y += lh; }
          if (!part) return;
          const tw = ctx.measureText(part).width;
          if (x + tw > w - pad && x > pad) { x = pad; y += lh; }
          if (y > maxY) return;
          if (!tk.pr) { ctx.globalAlpha = 0.08 + 0.3 * tk.p; ctx.fillStyle = accC; rr(x - 1, y - lh / 2 + 2, tw + 2, lh - 4, 4); ctx.fill(); ctx.globalAlpha = 1; }
          ctx.fillStyle = tk.pr ? cyan : ink; ctx.fillText(part, x, y); x += tw;
        });
      }
      // p token terpilih per langkah (keyakinan model saat memilih)
      const ys1 = h - 122, ys0 = Math.max(y + lh, ys1 - 56), bwS = (w - 2 * pad) / 40;
      if (ys1 - ys0 > 18) {
        ctx.font = `500 11px ${mono}`; ctx.fillStyle = mut; ctx.fillText('p token terpilih per langkah', pad, ys0 - 2);
        st.steps.forEach((q, k) => { const hh = Math.max(1.5, (ys1 - ys0 - 10) * q.p); ctx.globalAlpha = k === st.steps.length - 1 ? 1 : 0.6; ctx.fillStyle = accC; ctx.fillRect(pad + k * bwS + 1, ys1 - hh, Math.max(1, bwS - 2), hh); });
        ctx.globalAlpha = 1;
      }
      // tiga kandidat langkah terakhir
      const s = st.steps[st.steps.length - 1], y0 = h - 100;
      ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(pad, y0 - 10); ctx.lineTo(w - pad, y0 - 10); ctx.stroke();
      ctx.font = `600 11.5px ${mono}`; ctx.fillStyle = mut;
      ctx.fillText(s ? `langkah ${st.steps.length}: forward → logit → sampling → tempel` : 'forward → logit → sampling → tempel', pad, y0 + 4);
      if (s) {
        const lw = Math.min(96, w * 0.28), bw = w - pad * 2 - lw - 64;
        s.top.forEach((c, i) => {
          const yy = y0 + 26 + i * 22, chosen = c.id === s.id, lab = JSON.stringify(c.id === 1 ? '<s>' : m.tok.vocab[c.id]);
          ctx.font = `500 12px ${mono}`; ctx.textAlign = 'right'; ctx.fillStyle = chosen ? ink : mut; ctx.fillText(lab.length > 12 ? lab.slice(0, 11) + '…' : lab, pad + lw - 8, yy); ctx.textAlign = 'left';
          ctx.globalAlpha = chosen ? 0.95 : 0.5; ctx.fillStyle = chosen ? accC : cyan; rr(pad + lw, yy - 7, Math.max(2, bw * c.p), 14, 3); ctx.fill(); ctx.globalAlpha = 1;
          ctx.fillStyle = mut; ctx.fillText(nfx(c.p, 3), pad + lw + Math.max(2, bw * c.p) + 6, yy);
        });
      }
    };
    const loop = (now) => {
      if (!visible) return; raf = requestAnimationFrame(loop);
      const dt = Math.min(0.1, (now - last) / 1000 || 0.016); last = now;
      if (st.done) { hold += dt; if (hold > 2.6) { hold = 0; seed++; start(); draw(); } return; }
      acc += dt; if (acc < 0.11) return; acc = 0; step(); draw();
    };
    size(); start();
    if (reduce) { while (!st.done) step(); }
    draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (visible && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     Lab — Shape Tracer (kalkulator): shape dan parameter tiap baris forward
     ===================================================================== */
  const PRESET_SHAPE = {
    'gpt2-small': { V: 50257, Tmax: 1024, L: 12, H: 12, K: 12, d: 768, dff: 3072, style: 'gpt2', bias: true, tie: true, B: 1, T: 8 },
    stories260k: { V: 512, Tmax: 512, L: 5, H: 8, K: 4, d: 64, dff: 172, style: 'llama', bias: false, tie: true, B: 1, T: 5 },
    mini: { V: 88, Tmax: 32, L: 2, H: 2, K: 2, d: 32, dff: 128, style: 'gpt2', bias: true, tie: true, B: 16, T: 32 },
    smoke: { V: 88, Tmax: 16, L: 2, H: 2, K: 2, d: 16, dff: 64, style: 'gpt2', bias: true, tie: true, B: 16, T: 16 },
  };
  const normP = (c) => (c.style === 'gpt2' ? (c.bias ? 2 : 1) * c.d : c.d);
  /** baris kode forward: kind (warna), shape(c), params(c) per kemunculan, perL (dikali L) */
  const SHAPE_LINES = (c) => {
    const hd = c.d / c.H, qkv = (c.H + 2 * c.K) * hd, ll = c.style === 'llama';
    return [
      { code: 'idx = batch_token_ids', cm: '(B, T) long', kind: 'token', shape: [c.B, c.T], params: 0, name: 'idx', what: 'ID token dari tokenizer. Tidak ada parameter.' },
      { code: 'x = wte(idx)', cm: 'lookup baris tabel V × d', kind: 'embed', shape: [c.B, c.T, c.d], params: c.V * c.d, name: 'transformer.wte', what: 'Embedding token: tiap ID memilih satu baris vektor d dimensi.' },
      ll ? { code: 'x = x            # posisi lewat RoPE', cm: 'tanpa wpe', kind: 'other', shape: [c.B, c.T, c.d], params: 0, name: '(tanpa wpe)', what: 'Preset llama tidak punya tabel posisi; posisi masuk lewat rotasi q dan k di attention.', off: true }
        : { code: 'x = x + wpe(arange(T))', cm: 'posisi terlatih', kind: 'embed', shape: [c.B, c.T, c.d], params: c.Tmax * c.d, name: 'transformer.wpe', what: 'Embedding posisi terlatih, ukuran T_max × d; T tidak boleh melebihi T_max.' },
      { code: 'for block in h:            # × L', cm: '', kind: 'other', shape: null, params: 0, name: 'transformer.h', what: `ModuleList berisi ${c.L} blok identik; parameter baris di dalam loop dikali ${c.L}.` },
      { code: '    a = ln_1(x)', cm: ll ? 'RMSNorm' : 'LayerNorm', kind: 'norm', shape: [c.B, c.T, c.d], params: normP(c), perL: true, name: 'h[i].ln_1', what: 'Pre-norm sebelum attention. LayerNorm punya γ dan β (2d bila bias); RMSNorm hanya γ (d).' },
      { code: '    qkv = c_attn(a)', cm: '(H + 2K)·d_head', kind: 'attn', shape: [c.B, c.T, qkv], params: c.d * qkv + (c.bias ? qkv : 0), perL: true, name: 'h[i].attn.c_attn', what: `Satu Linear untuk q, k, v sekaligus: ${c.H} query head + 2 × ${c.K} KV head, masing-masing ${hd} dimensi.` },
      { code: '    q, k, v = split(qkv).view', cm: 'q (B,H,T,hd); k, v (B,K,T,hd)', kind: 'attn', shape: [c.B, c.H, c.T, hd], shape2: [c.B, c.K, c.T, hd], params: 0, name: 'q / k, v', what: c.K < c.H ? `GQA: ${c.H / c.K} query head berbagi satu KV head.` : 'MHA: tiap query head punya k dan v sendiri.' },
      ll ? { code: '    q, k = rope(q), rope(k)', cm: 'pasangan (2i, 2i+1)', kind: 'norm', shape: [c.B, c.H, c.T, hd], shape2: [c.B, c.K, c.T, hd], params: 0, name: 'RoPE', what: 'Rotasi q dan k sesuai posisi; tanpa parameter, shape tidak berubah.' }
        : { code: '    # (gpt2: tanpa RoPE)', cm: '', kind: 'other', shape: null, params: 0, name: '(tanpa RoPE)', what: 'Preset gpt2 sudah memasukkan posisi lewat wpe.', off: true },
      { code: '    att = softmax(q @ k.T / sqrt(hd) + mask)', cm: 'skor', kind: 'attn', shape: [c.B, c.H, c.T, c.T], params: 0, name: 'skor attention', what: 'Matriks skor T × T per head dengan causal mask: memori tumbuh kuadratik terhadap T.' },
      { code: '    y = merge_heads(att @ v)', cm: 'gabung head', kind: 'attn', shape: [c.B, c.T, c.d], params: 0, name: 'att @ v', what: 'Tiap head menimbang value; head digabung kembali menjadi d.' },
      { code: '    x = x + c_proj(y)', cm: 'residual 1', kind: 'attn', shape: [c.B, c.T, c.d], params: c.d * c.d + (c.bias ? c.d : 0), perL: true, name: 'h[i].attn.c_proj', what: 'Proyeksi keluaran attention, lalu DITAMBAHKAN ke residual stream.' },
      { code: '    m = ln_2(x)', cm: ll ? 'RMSNorm' : 'LayerNorm', kind: 'norm', shape: [c.B, c.T, c.d], params: normP(c), perL: true, name: 'h[i].ln_2', what: 'Pre-norm sebelum FFN.' },
      ll ? { code: '    u = silu(w1(m)) * w3(m)', cm: 'SwiGLU', kind: 'ffn', shape: [c.B, c.T, c.dff], params: 2 * c.d * c.dff + (c.bias ? 2 * c.dff : 0), perL: true, name: 'h[i].mlp.w1, w3', what: 'Dua Linear d → d_ff (gerbang dan nilai), dikalikan elemen demi elemen.' }
        : { code: '    u = gelu(c_fc(m))', cm: 'naik ke d_ff', kind: 'ffn', shape: [c.B, c.T, c.dff], params: c.d * c.dff + (c.bias ? c.dff : 0), perL: true, name: 'h[i].mlp.c_fc', what: 'Linear d → d_ff lalu GELU (tanh).' },
      { code: ll ? '    x = x + w2(u)' : '    x = x + c_proj(u)', cm: 'residual 2', kind: 'ffn', shape: [c.B, c.T, c.d], params: c.dff * c.d + (c.bias ? c.d : 0), perL: true, name: ll ? 'h[i].mlp.w2' : 'h[i].mlp.c_proj', what: 'Linear d_ff → d, lalu ditambahkan ke residual stream.' },
      { code: 'x = ln_f(x)', cm: 'norm akhir', kind: 'norm', shape: [c.B, c.T, c.d], params: normP(c), name: 'transformer.ln_f', what: 'Norm akhir sesudah blok terakhir (tambahan GPT-2).' },
      { code: 'logits = lm_head(x)', cm: c.tie ? 'berbagi bobot wte' : 'bobot sendiri', kind: 'logit', shape: [c.B, c.T, c.V], params: c.tie ? 0 : c.V * c.d, name: 'lm_head', what: c.tie ? 'Weight tying: memakai tensor wte, jadi 0 parameter tambahan.' : 'Tanpa tying: matriks V × d sendiri.' },
      { code: 'loss = cross_entropy(logits, targets)', cm: 'skalar', kind: 'logit', shape: [], params: 0, name: 'loss', what: 'Rata-rata −ln p(token benar) atas B·T posisi, ignore_index=-100.' },
    ];
  };
  const shapeStr = (s) => (s == null ? '—' : s.length === 0 ? 'skalar' : '(' + s.map((v) => nf(v, 0)).join(', ') + ')');
  const shapeTotals = (c) => { const L = SHAPE_LINES(c); let tot = 0; const grp = { embed: 0, attn: 0, ffn: 0, norm: 0, logit: 0 }; L.forEach((l) => { const p = (l.params || 0) * (l.perL ? c.L : 1); tot += p; if (grp[l.kind] != null) grp[l.kind] += p; }); return { tot, grp, perBlock: L.filter((l) => l.perL).reduce((s, l) => s + l.params, 0) }; };
  VAI.lab('lab-shape-tracer', (el) => {
    const { c, r } = kit(el); let cfg = null, lines = [], sel = 5, warn = '';
    const KCOL = { token: '--yellow', embed: '--cyan', attn: '--violet', ffn: '--green', norm: '--muted', logit: '--accent', other: '--muted' };
    const plot = Plot.mount(r('shape'), ({ ctx, w, theme }) => {
      if (!cfg) return;
      const rows = lines.filter((l) => l.shape && l.shape.length), rowH = 17, top = 22, lw = Math.min(150, w * 0.34), x0 = lw + 6, bwMax = Math.max(40, w - x0 - 128);
      Plot.text(ctx, 'lebar dimensi terakhir (skala log)', 8, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      const widths = rows.map((l) => l.shape[l.shape.length - 1]), lmax = Math.log10(Math.max(...widths, 10)) || 1;
      rows.forEach((l, i) => {
        const y = top + i * rowH, wv = l.shape[l.shape.length - 1], on = l === lines[sel], bw = Math.max(3, (Math.log10(Math.max(1, wv)) / lmax) * bwMax);
        Plot.text(ctx, Plot.fitText(ctx, [l.name, l.name.replace('transformer.', ''), l.name.slice(0, 14)], lw - 6, { size: 11, mono: true, theme }), lw - 2, y + 12, { theme, size: 11, mono: true, align: 'right', color: on ? theme.ink : theme.muted });
        ctx.globalAlpha = on ? 0.95 : l.off ? 0.25 : 0.55; ctx.fillStyle = VAI.css(KCOL[l.kind]) || theme.muted; ctx.fillRect(x0, y + 3, bw, rowH - 6); ctx.globalAlpha = 1;
        if (on) { ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.strokeRect(x0 - 1, y + 2, bw + 2, rowH - 4); }
        Plot.text(ctx, nf(wv, 0), x0 + bw + 6, y + 12, { theme, size: 11, mono: true, color: on ? theme.ink : theme.muted });
      });
      // porsi parameter
      const yb = top + rows.length * rowH + 22, t = shapeTotals(cfg), seg = [['embedding', t.grp.embed, '--cyan'], ['attention', t.grp.attn, '--violet'], ['FFN', t.grp.ffn, '--green'], ['norm', t.grp.norm, '--muted'], ['lm_head', t.grp.logit, '--accent']].filter((s) => s[1] > 0);
      Plot.text(ctx, `porsi parameter (total ${nf(t.tot, 0)})`, 8, yb - 6, { theme, size: 12, weight: 650, color: theme.ink2 });
      let x = 8; const W = w - 16;
      seg.forEach(([nm, v, col]) => { const ww = (v / t.tot) * W; ctx.fillStyle = VAI.css(col); ctx.globalAlpha = 0.8; ctx.fillRect(x, yb + 2, Math.max(1, ww - 1), 16); ctx.globalAlpha = 1; x += ww; });
      const items = seg.map(([nm, v, col]) => { const pc = (100 * v) / t.tot; return { label: `${nm} ${pc < 0.1 ? '< 0,1' : nf(pc, 1)}%`, color: VAI.css(col), mark: 'box' }; });
      Plot.legendWrap(ctx, items, 8, yb + 38, w - 16, theme);
    }, { height: 400 });
    const readCustom = () => { const g = (k) => r('custom').querySelector(`[data-k=${k}]`); const o = {}; ['V', 'Tmax', 'L', 'H', 'K', 'd', 'dff'].forEach((k) => { o[k] = Math.max(1, Math.round(+g(k).value || 1)); }); o.style = g('style').value; o.bias = g('bias').value === '1'; o.tie = g('tie').value === '1'; return o; };
    const renderCode = () => {
      r('code').innerHTML = lines.map((l, i) => `<div class="cl${i === sel ? ' on' : ''}${l.off ? ' off' : ''}" data-i="${i}" role="button" tabindex="0"><i>${i + 1}</i><span>${esc(l.code)}${l.cm ? `  <span class="cm"># ${esc(l.cm)}</span>` : ''}</span></div>`).join('');
    };
    const update = () => {
      const p = c('preset').value;
      const base = p === 'custom' ? readCustom() : Object.assign({}, PRESET_SHAPE[p]);
      r('custom').style.display = p === 'custom' ? '' : 'none';
      const Tmax = base.Tmax, tSl = c('T'), tMax = Math.min(Tmax, 4096);
      if (+tSl.max !== tMax) { tSl.max = tMax; if (+tSl.value > tMax) tSl.value = tMax; }
      base.B = +c('B').value; base.T = Math.min(+tSl.value, tMax);
      warn = '';
      if (base.d % base.H) warn = `d = ${base.d} tidak habis dibagi H = ${base.H}.`;
      else if (base.H % base.K || base.K > base.H) warn = `H = ${base.H} harus kelipatan K = ${base.K}.`;
      else if (base.style === 'llama' && (base.d / base.H) % 2) warn = 'RoPE butuh d_head genap.';
      cfg = base; lines = SHAPE_LINES(cfg); sel = Math.min(sel, lines.length - 1);
      VAI.refreshControls(el); renderCode(); plot.setHeight(22 + lines.filter((l) => l.shape && l.shape.length).length * 17 + 96);
      const L = lines[sel], t = shapeTotals(cfg), mem = L.shape && L.shape.length ? L.shape.reduce((a, b) => a * b, 1) * 4 : 0;
      r('info').innerHTML = warn ? `<h4 class="red">Konfigurasi tidak sah</h4><p>${esc(warn)}</p>` : `<h4><code>${esc(L.name)}</code></h4><p class="mb0">${esc(L.what)}</p><table><tr><td>shape</td><td><code>${shapeStr(L.shape)}</code>${L.shape2 ? ` / <code>${shapeStr(L.shape2)}</code>` : ''}</td></tr><tr><td>parameter</td><td><code>${nf(L.params, 0)}${L.perL ? ` × ${cfg.L} = ${nf(L.params * cfg.L, 0)}` : ''}</code></td></tr><tr><td>aktivasi fp32</td><td><code>${mem ? nf(mem, 0) + ' byte' : '—'}</code></td></tr></table>`;
      const over = cfg.T > cfg.Tmax;
      r('out').innerHTML = stat(nf(t.tot, 0), 'parameter total', 'acc') + stat(nf(t.perBlock, 0), 'per blok') + stat(nf((100 * t.grp.embed) / t.tot, 1) + '%', 'porsi embedding', 'cyan') + stat(shapeStr(lines[lines.length - 2].shape), 'shape logits') + (over ? stat('T > T_max', 'konteks melebihi block_size', 'bad') : '');
      plot.redraw();
    };
    r('code').addEventListener('click', (e) => { const d = e.target.closest('.cl'); if (!d) return; sel = +d.dataset.i; update(); });
    r('code').addEventListener('keydown', (e) => { if (e.key === 'Enter') { const d = e.target.closest('.cl'); if (d) { sel = +d.dataset.i; update(); } } });
    c('up').addEventListener('click', () => { sel = Math.max(0, sel - 1); update(); });
    c('down').addEventListener('click', () => { sel = Math.min(lines.length - 1, sel + 1); update(); });
    c('preset').addEventListener('change', () => { const p = c('preset').value; if (p !== 'custom') { c('B').value = PRESET_SHAPE[p].B; c('T').max = Math.min(PRESET_SHAPE[p].Tmax, 4096); c('T').value = PRESET_SHAPE[p].T; } update(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target !== c('preset')) update(); }, 30));
    el.addEventListener('change', (e) => { if (e.target.closest('[data-role=custom]')) update(); });
    update();
  });

  /* =====================================================================
     Lab — Dari teks ke batch (x, y): aliran Bahasa Mini + jendela mulberry32
     ===================================================================== */
  const batchOf = (seed, B, T) => { const S = stream(), N = S.length, rng = LM.rng(seed), starts = [], x = [], y = []; for (let b = 0; b < B; b++) { const s = Math.floor(rng.uniform() * (N - T)); starts.push(s); x.push(Array.from(S.subarray(s, s + T))); y.push(Array.from(S.subarray(s + 1, s + 1 + T))); } return { starts, x, y, N }; };
  VAI.lab('lab-batch-target', (el) => {
    const { c, r } = kit(el), V = TXT.mini.VOCAB; let st = null, col = -1, xyHit = null;
    const tape = Plot.mount(r('tape'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const row = st.row, s0 = st.b.starts[row], T = st.T, S = stream(), a = Math.max(0, s0 - 3), z = Math.min(S.length, s0 + T + 4), toks = [];
      for (let i = a; i < z; i++) { const inX = i >= s0 && i < s0 + T, inY = i >= s0 + 1 && i < s0 + 1 + T; toks.push({ text: V[S[i]], id: S[i], color: inX && inY ? theme.cyan : inX ? theme.cyan : inY ? theme.accent : theme.muted }); }
      const head = Plot.fitText(ctx, [`aliran train.bin, posisi ${nf(a, 0)}–${nf(z - 1, 0)} · cyan = jendela x baris ${row} · merah muda = token target terakhir`, `posisi ${nf(a, 0)}–${nf(z - 1, 0)} · cyan = x baris ${row} · merah muda = target terakhir`, `posisi ${nf(a, 0)}–${nf(z - 1, 0)} · baris ${row}`], w - 16, { size: 11.5, theme });
      Plot.text(ctx, head, 8, 14, { theme, size: 11.5, color: theme.ink2 });
      const res = Plot.tokens(ctx, toks, 8, 24, w - 16, { theme, showIds: true, size: 12 }), need = Math.ceil(res.height) + 34; if (Math.abs(need - h) > 2) requestAnimationFrame(() => tape.setHeight(need));
    }, { height: 90 });
    const xy = Plot.mount(r('xy'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const { B, T } = st, lw = 26, cw = (w - lw - 8) / T, ch = 22, gap = 34, y0 = 20, y1 = y0 + B * ch + gap, words = cw >= 46, ids = cw >= 16;
      const grid = (M, y, lab) => {
        Plot.text(ctx, lab, 4, y - 6, { theme, size: 12, weight: 650, color: theme.ink2 });
        M.forEach((rowA, b) => rowA.forEach((t, k) => {
          const X = lw + k * cw, Y = y + b * ch, on = b === st.row, hit = on && k === col;
          ctx.fillStyle = on ? (lab[0] === 'x' ? 'rgba(62,199,233,0.18)' : 'rgba(242,95,180,0.16)') : theme.panel2 || theme.panel; ctx.fillRect(X + 0.5, Y + 0.5, cw - 1, ch - 1);
          if (hit || (lab[0] === 'y' && on && k === col)) { ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.strokeRect(X + 1, Y + 1, cw - 2, ch - 2); }
          if (lab[0] === 'x' && on && col >= 0 && k <= col) { ctx.fillStyle = 'rgba(62,199,233,0.25)'; ctx.fillRect(X + 0.5, Y + 0.5, cw - 1, ch - 1); }
          const txt = words ? V[t] : ids ? String(t) : '';
          if (txt) Plot.text(ctx, Plot.fitText(ctx, [txt, txt.slice(0, 5) + '…'], cw - 4, { size: 11, mono: true, theme }), X + cw / 2, Y + 15, { theme, size: 11, mono: true, align: 'center', color: on ? theme.ink : theme.muted });
        }));
        for (let b = 0; b < B; b++) Plot.text(ctx, String(b), lw - 6, y + b * ch + 15, { theme, size: 10.5, mono: true, align: 'right' });
      };
      grid(st.b.x, y0, 'x (input)'); grid(st.b.y, y1, 'y (target = x digeser 1)');
      xyHit = { lw, cw, ch, y0, y1, B, T };
      if (!ids) Plot.text(ctx, 'sel terlalu sempit untuk teks: lihat daftar pasangan di bawah', lw, y1 + B * ch + 16, { theme, size: 11 });
      const need = y1 + B * ch + (ids ? 8 : 24); if (Math.abs(need - h) > 2) requestAnimationFrame(() => xy.setHeight(need));
    }, { height: 260 });
    const update = () => {
      const B = +c('B').value, T = +c('T').value, seed = Math.max(0, Math.round(+c('seed').value || 0)), rowSl = c('row');
      rowSl.max = B - 1; if (+rowSl.value > B - 1) rowSl.value = B - 1; VAI.refreshControls(el);
      const b = batchOf(seed, B, T), row = +rowSl.value; if (col >= T) col = -1;
      st = { B, T, b, row, seed };
      const xr = b.x[row], yr = b.y[row];
      r('pairs').innerHTML = `<div class="small muted" style="margin-bottom:4px">Baris ${row} (start ${nf(b.starts[row], 0)}): ${T} soal "konteks → target"</div>` + xr.map((_, t) => `<div${t === col ? ' style="background:var(--accent-soft)"' : ''}>${t}: <span class="ctx">${esc(xr.slice(0, t + 1).map((i) => V[i]).join(' '))}</span> → <b>${esc(V[yr[t]])}</b></div>`).join('');
      r('info').innerHTML = col >= 0 ? `<h4>Posisi ${col} di baris ${row}</h4><p class="mb0">Causal mask: posisi ini melihat ${col + 1} token (<code>${esc(xr.slice(0, col + 1).map((i) => V[i]).join(' '))}</code>) dan harus menebak <code>${esc(V[yr[col]])}</code>. Token sesudahnya tidak terlihat.</p>` : '<h4>Klik sel x</h4><p class="mb0">Klik sel di matriks x untuk melihat konteks yang boleh dilihat posisi itu (causal mask).</p>';
      r('out').innerHTML = stat(nf(b.N, 0), 'token aliran N', 'cyan') + stat(nf(B * T, 0), 'contoh per batch (B × T)', 'acc') + stat(nf(b.N - T, 0), 'posisi awal mungkin (N − T)') + stat(b.starts.slice(0, 4).map((s) => nf(s, 0)).join(' · ') + (B > 4 ? ' …' : ''), 'posisi awal');
      tape.redraw(); xy.redraw();
    };
    r('xy').addEventListener('click', (e) => { if (!xyHit) return; const p = xy.pos(e), k = Math.floor((p.x - xyHit.lw) / xyHit.cw); let b = Math.floor((p.y - xyHit.y0) / xyHit.ch); if (b < 0 || b >= xyHit.B) { b = Math.floor((p.y - xyHit.y1) / xyHit.ch); if (b < 0 || b >= xyHit.B) return; } if (k < 0 || k >= xyHit.T) return; c('row').value = b; col = k; update(); });
    c('reroll').addEventListener('click', () => { c('seed').value = Math.round(+c('seed').value || 0) + 1; col = -1; update(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('row') || e.target === c('T') || e.target === c('B')) col = -1; update(); }, 40));
    update();
  });

  /* =====================================================================
     Lab — Anatomi jadwal training (kalkulator)
     ===================================================================== */
  // throughput dan harga: hanya yang bersumber atau diturunkan dari angka bersumber (label di src-date)
  const JADWAL_EXTRA = [{ tps: Math.round(294912e6 / (4 * 86400)), price: 0, note: 'diturunkan dari ±4 hari (README)' }, { tps: 1851852, price: 14, note: 'diturunkan: 10 miliar token / 90 menit' }, { tps: Math.round(81920000 / 180), price: 0, note: 'diturunkan dari ±3 menit (README)' }, { tps: 0, price: 0, note: 'lama training tidak disebut' }, { tps: 38600, price: 0, note: 'rekaman R13: 3.000 langkah 39,8 detik di CPU' }];
  const lrAt = (it, o) => { const { warmup: w, steps: S, lrmax: mx, lrmin: mn, rumus } = o; if (it < w) return rumus === 'llama2c' ? (mx * it) / w : (mx * (it + 1)) / (w + 1); if (it > S) return mn; const r = S > w ? (it - w) / (S - w) : 1; return mn + 0.5 * (1 + Math.cos(Math.PI * r)) * (mx - mn); };
  const jadwalCalc = (o) => { const tps = o.B * o.T * o.K * o.G, total = tps * o.steps, epoch = o.data > 0 ? total / o.data : null, dur = o.tps > 0 ? total / o.tps : null, cost = dur != null && o.price > 0 ? (dur / 3600) * o.price : null; return { tps, total, epoch, dur, cost }; };
  const presetJadwal = (i) => { const r = LAB().jadwal[i], ex = JADWAL_EXTRA[i]; return { B: r.B, T: r.T, K: r.akumulasi, G: r.gpu, steps: r.langkah, warmup: r.warmup, lrmax: r.lr_max, lrmin: r.lr_min, data: r.token_dataset || 0, tps: ex.tps, price: ex.price, rumus: r.rumus_lr === 'lr_llama2c' ? 'llama2c' : 'nanogpt', note: ex.note, nama: r.nama }; };
  VAI.lab('lab-anatomi-training', (el) => {
    const { c, r } = kit(el), grid = r('grid'), inp = (k) => grid.querySelector(`[data-k=${k}]`); let o = null;
    const lrP = Plot.mount(r('lr'), ({ ctx, w, h, theme }) => {
      if (!o) return;
      const a = Plot.area(w, h, { l: 62, r: 12, t: 22, b: 36 }), S = Math.max(1, o.steps), ys = o.lrmax * 1.1 || 1e-3;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, S], y: [0, ys], xlabel: 'langkah', theme, xthin: true, yfmt: (v) => sci(v, 1) });
      const xs = [], yv = []; for (let i = 0; i <= 400; i++) { const it = Math.round((i / 400) * S); xs.push(it); yv.push(lrAt(it, o)); }
      if (o.warmup > 0 && o.warmup < S) { const wx = [], wy = []; for (let i = 0; i <= 60; i++) { const it = (i / 60) * o.warmup; wx.push(it); wy.push(lrAt(Math.floor(it), o)); } Plot.line(ctx, wx, wy, sx, sy, { color: theme.accent, width: 2, clip: a }); Plot.vline(ctx, a, sx(o.warmup), theme.yellow, [4, 4]); Plot.text(ctx, 'akhir warmup', sx(o.warmup) + 4, a.y0 + 12, { theme, size: 11, color: theme.yellow }); }
      Plot.line(ctx, xs, yv, sx, sy, { color: theme.accent, width: 2, clip: a });
      const p = o.probe, lp = lrAt(p, o); Plot.dot(ctx, sx(p), sy(lp), 5, theme.cyan, theme.bg);
      Plot.text(ctx, `lr(${nf(p, 0)}) = ${sci(lp, 2)}`, Math.min(sx(p) + 8, a.x1 - 120), Math.max(a.y0 + 26, sy(lp) - 8), { theme, size: 11.5, color: theme.cyan, weight: 650 });
      Plot.text(ctx, Plot.fitText(ctx, [`jadwal lr (${o.rumus === 'llama2c' ? 'llama2.c: lr·t/w' : 'nanoGPT: lr·(t+1)/(w+1)'} lalu cosine)`, `jadwal lr: ${o.rumus === 'llama2c' ? 'llama2.c' : 'nanoGPT'} + cosine`, 'jadwal lr'], w - a.x0 - 8, { size: 12, weight: 650, theme }), a.x0, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
    }, { height: 250 });
    const tokP = Plot.mount(r('tok'), ({ ctx, w, theme }) => {
      if (!o) return;
      const R = jadwalCalc(o), x0 = 12, W = w - 24, y = 38;
      Plot.text(ctx, 'token yang dilihat vs ukuran dataset', x0, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      ctx.fillStyle = theme.panel2 || theme.panel; ctx.fillRect(x0, y, W, 26);
      if (R.epoch != null) {
        const ep = R.epoch, seen = Math.min(1, (o.probe * R.tps) / R.total || 0);
        ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.75; ctx.fillRect(x0, y, W * seen, 26); ctx.globalAlpha = 1;
        if (ep <= 120) { ctx.strokeStyle = theme.bg; ctx.lineWidth = ep > 40 ? 1 : 2; for (let k = 1; k < ep; k++) { const xx = x0 + (k / ep) * W; ctx.beginPath(); ctx.moveTo(xx, y); ctx.lineTo(xx, y + 26); ctx.stroke(); } }
        Plot.text(ctx, Plot.fitText(ctx, [`garis = batas epoch · total ${nf(ep, 3)} epoch`, `total ${nf(ep, 3)} epoch`], W, { size: 11.5, theme }), x0, y + 44, { theme, size: 11.5 });
        Plot.text(ctx, `sampai langkah ${nf(o.probe, 0)}: ${nf(ep * seen, 2)} epoch`, x0, y + 60, { theme, size: 11.5 });
      } else Plot.text(ctx, 'token dataset tidak diketahui → epoch tidak bisa dihitung (bukan 0)', x0 + 8, y + 17, { theme, size: 11.5, color: theme.ink2 });
      Plot.text(ctx, Plot.fitText(ctx, [`token/detik: ${o.tps > 0 ? nf(o.tps, 0) + ' (' + o.note + ')' : o.note}`, `token/detik: ${o.tps > 0 ? nf(o.tps, 0) : '—'}`], W, { size: 11.5, theme }), x0, y + 78, { theme, size: 11.5, color: theme.muted });
    }, { height: 124 });
    const fill = (i) => { o = presetJadwal(i); o.note = JADWAL_EXTRA[i].note; ['B', 'T', 'K', 'G', 'steps', 'warmup', 'lrmax', 'lrmin', 'data', 'tps', 'price'].forEach((k) => { inp(k).value = o[k]; }); setSeg(o.rumus); probeSetup(Math.round(o.warmup + (o.steps - o.warmup) / 2)); };
    const setSeg = (v) => { c('rumus').querySelectorAll('button').forEach((b) => { const on = b.dataset.value === v; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); c('rumus').dataset.value = v; };
    const probeSetup = (val) => { const S = Math.max(1, o.steps), sl = c('probe'), step = [1000, 500, 100, 50, 25, 10, 5, 1].find((s) => S % s === 0 && S / s >= 40) || 1; sl.min = 0; sl.max = S; sl.step = step; sl.value = Math.min(S, Math.round(val / step) * step); VAI.refreshControls(el); };
    const read = () => { const g = (k) => Math.max(0, +inp(k).value || 0); o = Object.assign(o, { B: Math.max(1, Math.round(g('B'))), T: Math.max(1, Math.round(g('T'))), K: Math.max(1, Math.round(g('K'))), G: Math.max(1, Math.round(g('G'))), steps: Math.max(1, Math.round(g('steps'))), warmup: Math.round(g('warmup')), lrmax: g('lrmax'), lrmin: g('lrmin'), data: g('data'), tps: g('tps'), price: g('price'), rumus: c('rumus').dataset.value || 'nanogpt' }); if (o.tps !== presetJadwal(+c('preset').value).tps) o.note = 'diisi sendiri'; };
    const render = () => {
      o.probe = +c('probe').value; const R = jadwalCalc(o);
      const durS = R.dur == null ? '—' : R.dur >= 86400 ? nf(R.dur / 86400, 2) + ' hari' : R.dur >= 3600 ? nf(R.dur / 3600, 2) + ' jam' : R.dur >= 60 ? nf(R.dur / 60, 1) + ' menit' : nf(R.dur, 1) + ' detik';
      r('out').innerHTML = stat(nf(R.tps, 0), 'token per langkah', 'acc') + stat(nf(R.total, 0), 'total token') + stat(R.epoch == null ? '—' : nf(R.epoch, 3), 'epoch', 'cyan') + stat(durS, 'durasi (perkiraan)') + stat(R.cost == null ? '—' : '$' + nf(R.cost, 2), 'biaya (perkiraan)') + stat(sci(lrAt(o.probe, o), 3), `lr di langkah ${nf(o.probe, 0)}`);
      lrP.redraw(); tokP.redraw();
    };
    c('preset').addEventListener('change', () => { fill(+c('preset').value); render(); });
    c('rumus').addEventListener('change', () => { o.rumus = c('rumus').dataset.value; render(); });
    grid.addEventListener('input', VAI.debounce(() => { const S0 = o.steps; read(); if (o.steps !== S0) probeSetup(Math.round(o.warmup + (o.steps - o.warmup) / 2)); render(); }, 120));
    c('probe').addEventListener('input', VAI.rafThrottle(render));
    fill(0); render();
  });

  /* =====================================================================
     Lab — GPT mainan belajar: REKAMAN run acuan R13 + hitungan eksak Bahasa Mini di browser
     ===================================================================== */
  VAI.lab('lab-gpt-mainan-live', (el) => {
    const { c, r } = kit(el), R = LAB().rekaman, V = TXT.mini.VOCAB, snaps = Object.keys(R.snapshot).map(Number).sort((a, b) => a - b);
    const floor = TXT.mini.entropyRate().nats;   // 1,071977 (v1, eksak praterhitung)
    const probeToks = { T4: R.probe.T4.split(' '), T3: R.probe.T3.split(' ') };
    const oracle = {}; Object.entries(probeToks).forEach(([k, toks]) => { oracle[k] = toks.concat(['</s>']).map((t, i) => TXT.mini.nextDist(toks.slice(0, i))[V.indexOf(t)]); });
    const QROW = { T4: 6, T3: 5 }, KEYCOL = { T4: 3, T3: 1 };   // baris query "membaca" → kolom "buku" pertama; "itu" → "kucing"
    let stepNow = 0, playing = false, raf = 0, last = 0, visible = true, probe = 'T4';
    const lrNow = (it) => lrAt(it, { warmup: R.warmup, steps: R.langkah, lrmax: R.lr_max, lrmin: R.lr_min, rumus: 'nanogpt' });
    const valAt = (s) => { let v = R.val[0]; for (const p of R.val) if (p[0] <= s) v = p; return v; };
    const snapAt = (s) => { let k = snaps[0]; for (const q of snaps) if (q <= s) k = q; return k; };
    const lossP = Plot.mount(r('loss'), ({ ctx, w, h, theme }) => {
      const items = [{ label: 'loss train (per langkah)', color: theme.ink2 }, { label: 'NLL validasi (per 100)', color: theme.cyan }], rows = Plot.legendRows(ctx, items, w - 60, theme).length;
      const a = Plot.area(w, h, { l: 46, r: 12, t: 30 + 16 * (rows - 1), b: 34 }), { sx, sy } = Plot.axes(ctx, a, { x: [0, R.langkah], y: [0.8, 4.8], xlabel: 'langkah', theme, xthin: true });
      Plot.line(ctx, null, R.train, sx, sy, { color: theme.muted, width: 1, alpha: 0.12, clip: a });
      Plot.line(ctx, null, R.train.slice(0, Math.max(1, Math.floor(stepNow) + 1)), sx, sy, { color: theme.ink2, width: 1, alpha: 0.75, clip: a });
      const vv = R.val.filter((p) => p[0] <= stepNow); Plot.line(ctx, vv.map((p) => p[0]), vv.map((p) => p[1]), sx, sy, { color: theme.cyan, width: 2.4, clip: a }); vv.forEach((p) => Plot.dot(ctx, sx(p[0]), sy(p[1]), 2.6, theme.cyan));
      const hl = (y, col, dash, lab) => { ctx.save(); ctx.strokeStyle = col; ctx.setLineDash(dash); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(a.x0, sy(y)); ctx.lineTo(a.x1, sy(y)); ctx.stroke(); ctx.restore(); Plot.text(ctx, lab, a.x1 - 4, sy(y) - 5, { theme, size: 11, align: 'right', color: col }); };
      hl(R.lnV, theme.muted, [5, 4], `ln 88 = ${nfx(R.lnV, 3)}`); hl(R.oracle, theme.green, [], `lantai oracle val ${nfx(R.oracle, 3)}`); hl(floor, theme.green, [2, 3], '');
      Plot.vline(ctx, a, sx(stepNow), theme.accent, [3, 3]);
      Plot.legendWrap(ctx, items, a.x0 + 6, 16, w - 60, theme);
    }, { height: 270 });
    const attP = Plot.mount(r('att'), ({ ctx, w, h, theme }) => {
      const sn = R.snapshot[snapAt(stepNow)][probe], toks = ['</s>'].concat(probeToks[probe]), n = toks.length, gw = (w - 18) / 2, gh = (h - 40) / 2;
      Plot.text(ctx, `attention probe ${probe} · snapshot langkah ${nf(snapAt(stepNow), 0)}`, 6, 13, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      for (let l = 0; l < 2; l++) for (let hh = 0; hh < 2; hh++) {
        const x = 6 + hh * (gw + 6), y = 22 + l * (gh + 8), M = sn.att[l][hh];
        Plot.text(ctx, `L${l} H${hh}`, x, y + 10, { theme, size: 10.5, mono: true });
        Plot.matrix(ctx, { x0: x, y0: y + 14, x1: x + gw, y1: y + gh }, M, { cmap: 'viridis', vmin: 0, vmax: 1, mask: (rr, cc) => cc > rr, highlight: [QROW[probe], KEYCOL[probe]], theme, gridLines: false });
      }
    }, { height: 300 });
    const pP = Plot.mount(r('p'), ({ ctx, w, h, theme }) => {
      const sn = R.snapshot[snapAt(stepNow)][probe], pc = sn.p_correct, toks = probeToks[probe].concat(['</s>']), n = pc.length, a = Plot.area(w, h, { l: 34, r: 8, t: 30, b: 58 }), bw = a.w / n;
      const { sy } = Plot.axes(ctx, a, { x: [0, n], y: [0, 1], theme, xticks: [], yticks: [0, 0.5, 1] });
      Plot.text(ctx, 'P(token benar): model (batang) vs eksak (garis)', 4, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      pc.forEach((p, i) => { const X = a.x0 + i * bw; ctx.fillStyle = i === QROW[probe] ? theme.accent : theme.violet; ctx.globalAlpha = 0.85; ctx.fillRect(X + bw * 0.15, sy(p), bw * 0.7, a.y1 - sy(p)); ctx.globalAlpha = 1; ctx.strokeStyle = theme.green; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X + bw * 0.08, sy(oracle[probe][i])); ctx.lineTo(X + bw * 0.92, sy(oracle[probe][i])); ctx.stroke(); Plot.text(ctx, toks[i].length > 7 ? toks[i].slice(0, 6) + '…' : toks[i], X + bw / 2, a.y1 + 8, { theme, size: 10, mono: true, rotate: Math.PI / 3, color: theme.muted }); });
    }, { height: 300 });
    const read = () => {
      const s = Math.floor(stepNow), sn = snapAt(s), v = valAt(s), pT = probe === 'T4' ? R.pBuku[sn] : R.pMengeong[sn];
      r('out').innerHTML = stat(nf(s, 0), 'langkah', 'acc') + stat(nfx(R.train[Math.min(R.train.length - 1, s)], 4), 'loss train langkah ini') + stat(nfx(v[1], 4), `NLL validasi (langkah ${nf(v[0], 0)})`, 'cyan') + stat(nfx(v[1] - R.oracle, 3), 'selisih ke lantai oracle') + stat(nfx(pT, 4), probe === 'T4' ? 'P("buku" kedua)' : 'P("mengeong")', 'good');
      r('info').innerHTML = `<h4>Snapshot langkah ${nf(sn, 0)}</h4><p class="mb0">lr saat ini ${sci(lrNow(s), 2)} (warmup ${R.warmup}, cosine ke ${sci(R.lr_min, 1)}). Probe ${probe}: <code>${esc(R.probe[probe])}</code>. Peluang eksak (garis hijau) dihitung di browser dari Bahasa Mini; batang = model rekaman.</p>`;
    };
    const redraw = () => { lossP.redraw(); attP.redraw(); pP.redraw(); read(); c('step').value = Math.round(stepNow / 50) * 50; VAI.refreshControls(el); };
    const loop = (now) => { if (!playing || !visible) return; const dt = Math.min(0.1, (now - last) / 1000 || 0.016); last = now; stepNow = Math.min(R.langkah, stepNow + dt * +c('speed').value); redraw(); if (stepNow >= R.langkah) { playing = false; c('play').textContent = 'Putar'; return; } raf = requestAnimationFrame(loop); };
    c('play').addEventListener('click', () => { if (stepNow >= R.langkah) stepNow = 0; playing = !playing; c('play').textContent = playing ? 'Jeda' : 'Putar'; if (playing) { last = performance.now(); raf = requestAnimationFrame(loop); } });
    c('reset').addEventListener('click', () => { playing = false; c('play').textContent = 'Putar'; stepNow = 0; redraw(); });
    c('step').addEventListener('input', () => { stepNow = +c('step').value; playing = false; c('play').textContent = 'Putar'; redraw(); });
    c('probe').addEventListener('change', () => { probe = c('probe').dataset.value; redraw(); });
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && playing) { last = performance.now(); raf = requestAnimationFrame(loop); } }).observe(el);
    redraw();
  });

  /* =====================================================================
     Lab — Pembangkit teks 260K: temperature, top-k, seed; top-10 tiap langkah; token/detik
     ===================================================================== */
  VAI.lab('lab-pembangkit-teks', (el) => {
    const { c, r } = kit(el); let run = null, job = 0, sel = 0, prevKey = null, prevText = null, same = null;
    const topP = Plot.mount(r('top'), ({ ctx, w, theme }) => {
      if (!run || !run.steps.length) { Plot.text(ctx, 'tekan Bangkitkan', 10, 20, { theme, size: 12 }); return; }
      const s = run.steps[Math.min(sel, run.steps.length - 1)], m = model();
      Plot.text(ctx, Plot.fitText(ctx, [`langkah ${sel + 1}: 10 kandidat teratas sesudah T = ${nf(run.T, 2)}${run.k ? ', top-k ' + run.k : ''} (terpilih: ${JSON.stringify(pieceRaw(s.id))})`, `langkah ${sel + 1}: top-10 (T = ${nf(run.T, 2)}${run.k ? ', k ' + run.k : ''}) · terpilih ${JSON.stringify(pieceRaw(s.id))}`, `langkah ${sel + 1}: top-10`], w - 16, { size: 11.5, weight: 650, theme }), 8, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      bars(ctx, { x0: 0, x1: w, y0: 24 }, s.top.map((t) => ({ label: JSON.stringify(pieceRaw(t.id)), value: t.p, color: t.id === s.id ? theme.accent : theme.violet, hl: t.id === s.id })), { max: 1, labelW: Math.min(120, w * 0.32), rowH: 20, gap: 4, fmt: (v) => nfx(v, 4), theme });
    }, { height: 272 });
    const show = () => {
      if (!run) return; const m = model(), parts = [];
      for (let i = 1; i < run.n0; i++) parts.push(`<span class="pr">${esc(m.tok.piece(run.ids[i - 1], run.ids[i]))}</span>`);
      run.steps.forEach((s, k) => { if (s.id === 1) { parts.push(`<span data-k="${k}" class="${k === sel ? 'sel' : ''}" title="BOS: cerita selesai">⏎&lt;s&gt;</span>`); return; } const t = m.tok.piece(run.ids[run.n0 + k - 1], s.id), a = Math.round(10 + 55 * s.p); parts.push(`<span data-k="${k}" class="${k === sel ? 'sel' : ''}" style="background:color-mix(in srgb, var(--accent) ${a}%, transparent)" title="p = ${nfx(s.p, 4)}">${esc(t).replace(/\n/g, '↵<br>')}</span>`); });
      r('gen').innerHTML = parts.join('');
      const gen = run.steps.length, mean = gen ? run.steps.reduce((a, s) => a + s.p, 0) / gen : 0, ss = run.steps[Math.min(sel, gen - 1)];
      r('out').innerHTML = stat(nf(gen, 0), 'token dibangkitkan', 'acc') + stat(run.done ? nf(gen / Math.max(1e-6, run.ms / 1000), 0) : '…', 'token per detik (komputasi)') + stat(nfx(mean, 3), 'rata-rata p token terpilih', 'cyan') + stat(ss ? nfx(ss.H, 4) + ' nat' : '—', `entropy mentah langkah ${sel + 1}`) + stat(same == null ? '—' : same ? 'identik ✓' : 'berbeda', 'vs run sebelumnya (setelan sama)', same ? 'good' : '');
      topP.redraw();
    };
    const go = () => {
      const m = model(), prompt = c('prompt').value, T = +c('T').value, k = +c('k').value, seed = Math.round(+c('seed').value || 0), n = +c('n').value, my = ++job;
      const ids = m.tok.encode(prompt), cache = m.newCache(); let lg = null; for (const t of ids) lg = m.step(t, cache);
      run = { ids, n0: ids.length, steps: [], T, k, ms: 0, done: false }; sel = 0; same = null;
      const rng = LM.rng(seed), key = [prompt, T, k, seed, n].join('|');
      const tick = () => {
        if (my !== job) return; const t0 = performance.now();
        while (performance.now() - t0 < 12 && !run.done) {
          const raw = LM.sample.softmax(lg), pr = LM.sample.process(lg, { temperature: T, topK: k }), nx = LM.sample.pick(pr, rng);
          run.steps.push({ id: nx, p: pr[nx], H: LM.sample.entropy(raw), top: LM.sample.top(pr, 10) });
          if (nx === 1 || run.steps.length >= n || cache.pos >= m.cfg.T) { run.done = true; break; }
          run.ids.push(nx); lg = m.step(nx, cache);
        }
        run.ms += performance.now() - t0;
        if (run.done) { const text = m.tok.decode(run.ids.slice(run.n0)); same = prevKey === key ? text === prevText : null; prevKey = key; prevText = text; }
        show(); if (!run.done) requestAnimationFrame(tick);
      };
      tick();
    };
    r('gen').addEventListener('click', (e) => { const s = e.target.closest('[data-k]'); if (!s) return; sel = +s.dataset.k; show(); });
    c('gen').addEventListener('click', go); c('again').addEventListener('click', go);
    c('prompt').addEventListener('change', go);
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') go(); }, 250));
    go();
  });

  /* =====================================================================
     Lab — KV cache: greedy N token tanpa vs dengan cache pada stories260K (komputasi nyata, dipecah per frame)
     ===================================================================== */
  const kvTheory = (L0, N) => { let full = 0, tri = 0, cached = 0; const F = [], TR = [], C = []; for (let t = 0; t < N; t++) { const m = L0 + t; full += m * m; tri += (m * (m + 1)) / 2; cached += m; F.push(full); TR.push(tri); C.push(cached); } return { F, TR, C, full, tri, cached }; };
  VAI.lab('lab-kv-cache', (el) => {
    const { c, r } = kit(el); let res = null, job = 0, prog = 0;
    const cfgN = () => { const m = model(), p = c('prompt').value, L0 = m.tok.encode(p).length; return { N: Math.min(+c('N').value, m.cfg.T - L0 + 1), L0, prompt: p }; };
    const opsP = Plot.mount(r('ops'), ({ ctx, w, h, theme }) => {
      const { N, L0 } = cfgN(), th = kvTheory(L0, N), lg = c('log').checked, a = Plot.area(w, h, { l: 62, r: 12, t: 46, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, N], y: lg ? [1, Math.max(10, th.full)] : [0, th.full * 1.05], ylog: lg, xlabel: 'token ke-t yang dibangkitkan', theme, xthin: true });
      const xs = th.F.map((_, i) => i + 1);
      Plot.line(ctx, xs, th.F, sx, sy, { color: theme.red, width: 2, clip: a }); Plot.line(ctx, xs, th.TR, sx, sy, { color: theme.orange, width: 1.6, dash: [5, 4], clip: a }); Plot.line(ctx, xs, th.C, sx, sy, { color: theme.cyan, width: 2.2, clip: a });
      const nar = w < 560, items = [{ label: nar ? `tanpa cache Σm² = ${nf(th.full, 0)}` : `tanpa cache, matriks penuh Σm² = ${nf(th.full, 0)}`, color: theme.red }, { label: nar ? `segitiga LM = ${nf(th.tri, 0)}` : `tanpa cache, segitiga (yang dihitung LM) = ${nf(th.tri, 0)}`, color: theme.orange, dash: [5, 4] }, { label: `dengan cache Σm = ${nf(th.cached, 0)}`, color: theme.cyan }];
      Plot.legendWrap(ctx, items, a.x0, 14, a.w, theme);
    }, { height: 300 });
    const kvP = Plot.mount(r('kv'), ({ ctx, w, theme }) => {
      const { N, L0 } = cfgN(), x0 = 12, W = w - 24, m = model();
      Plot.text(ctx, 'waktu terukur di browser ini (komputasi saja)', x0, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      if (res && res.done) {
        const mx = Math.max(res.tA, res.tB), bars = [['tanpa cache', res.tA, theme.red], ['dengan cache', res.tB, theme.cyan]];
        bars.forEach(([lab, t, col], i) => { const y = 28 + i * 28, bw = Math.max(2, (t / mx) * (W - 200)); Plot.text(ctx, lab, x0 + 100, y + 14, { theme, size: 12, align: 'right', color: theme.ink2 }); ctx.fillStyle = col; ctx.globalAlpha = 0.8; ctx.fillRect(x0 + 108, y + 2, bw, 18); ctx.globalAlpha = 1; Plot.text(ctx, nf(t, 1) + ' ms', x0 + 114 + bw, y + 15, { theme, size: 11.5 }); });
      } else Plot.text(ctx, res && !res.done ? `menghitung… ${Math.round(prog * 100)}%` : 'tekan "Jalankan keduanya"', x0 + 8, 46, { theme, size: 12 });
      // memori dan isi cache (5 layer × posisi)
      const pos = res && res.done ? res.pos : L0 + N - 1, bytes = pos * 2 * m.cfg.L * m.cfg.KV * m.cfg.hs * 4, full = m.cfg.T * 2 * m.cfg.L * m.cfg.KV * m.cfg.hs * 4, y2 = 96;
      Plot.text(ctx, Plot.fitText(ctx, [`memori KV cache: ${nf(pos, 0)} posisi × 1.280 byte = ${nf(bytes, 0)} byte (maks ${nf(full, 0)})`, `KV cache: ${nf(pos, 0)} × 1.280 B = ${nf(bytes, 0)} B`, `${nf(bytes, 0)} byte`], W, { size: 12, weight: 650, theme }), x0, y2, { theme, size: 12, weight: 650, color: theme.ink2 });
      ctx.fillStyle = theme.panel2 || theme.panel; ctx.fillRect(x0, y2 + 8, W, 12); ctx.fillStyle = theme.violet; ctx.fillRect(x0, y2 + 8, (W * bytes) / full, 12);
      const chh = 9, Wp = W - 30;
      for (let l = 0; l < m.cfg.L; l++) { const yy = y2 + 32 + l * (chh * 2 + 6); Plot.text(ctx, `h.${l}`, x0, yy + 9, { theme, size: 10, mono: true }); ctx.fillStyle = theme.panel2 || theme.panel; ctx.fillRect(x0 + 30, yy, Wp, chh * 2 - 1); for (let kv = 0; kv < 2; kv++) { ctx.fillStyle = kv ? theme.green : theme.violet; ctx.globalAlpha = 0.75; ctx.fillRect(x0 + 30, yy + kv * chh, Math.max(1, (Wp * pos) / m.cfg.T), chh - 1); ctx.globalAlpha = 1; } }
      Plot.text(ctx, Plot.fitText(ctx, [`pita K (ungu) dan V (hijau) per layer: panjang = posisi tersimpan dari maks ${m.cfg.T}`, `K (ungu), V (hijau): posisi dari maks ${m.cfg.T}`], W, { size: 11, theme }), x0, y2 + 32 + m.cfg.L * (chh * 2 + 6) + 6, { theme, size: 11 });
    }, { height: 280 });
    const read = () => {
      const { N, L0 } = cfgN(), th = kvTheory(L0, N);
      r('info').innerHTML = `<h4>Teori untuk N = ${N} (prompt ${L0} token)</h4><table><tr><td>Σm² (matriks penuh)</td><td><code>${nf(th.full, 0)}</code></td></tr><tr><td>Σm (dengan cache)</td><td><code>${nf(th.cached, 0)}</code></td></tr><tr><td>rasio skor</td><td><code>${nfx(th.full / th.cached, 1)}</code></td></tr><tr><td>token proyeksi tanpa / dengan</td><td><code>${nf(N * L0 + (N * (N - 1)) / 2, 0)} / ${nf(L0 + N - 1, 0)}</code></td></tr></table>`;
      if (res && res.done) r('out').innerHTML = stat(res.same ? 'token identik ✓' : 'BERBEDA', `${nf(res.n, 0)} token greedy`, res.same ? 'good' : 'bad') + stat(res.maxd === 0 ? '0' : sci(res.maxd, 2), '|Δlogit| maks') + stat(nf(res.tA, 1) + ' ms', 'tanpa cache') + stat(nf(res.tB, 1) + ' ms', 'dengan cache', 'cyan') + stat('×' + nf(res.tA / Math.max(res.tB, 0.01), 1), 'rasio waktu', 'acc') + stat('×' + nf(res.macsA / res.macsB, 1), 'rasio MAC (dihitung LM)');
      else if (!res) r('out').innerHTML = '';
      r('bar').style.width = Math.round((res && res.done ? 1 : prog) * 100) + '%';
    };
    const runBoth = () => {
      const m = model(), { N, L0, prompt } = cfgN(), my = ++job, order = c('order').dataset.value || 'AB', ids0 = m.tok.encode(prompt);
      res = { done: false, n: N }; prog = 0; read(); opsP.redraw(); kvP.redraw();
      const A = { ids: ids0.slice(), logs: [], t: 0, macs: 0, i: 0 }, B = { ids: ids0.slice(), logs: [], t: 0, cache: null, lg: null, i: 0 };
      const work = Math.max(1, N * L0 + (N * (N - 1)) / 2 + N + L0);
      const stepA = () => { const rr = m.run(A.ids), last = rr.last(); A.macs += rr.macs; A.logs.push(Float32Array.from(last)); A.ids.push(argmax(last)); A.i++; };
      const stepB = () => { if (!B.cache) { B.cache = m.newCache(); for (const t of ids0) B.lg = m.step(t, B.cache); } const lg = B.lg; B.logs.push(Float32Array.from(lg)); const nx = argmax(lg); B.ids.push(nx); B.i++; if (B.i < N) B.lg = m.step(nx, B.cache); };
      const phases = order === 'AB' ? ['A', 'B'] : ['B', 'A'];
      let ph = 0;
      const tick = () => {
        if (my !== job) return;
        const t0 = performance.now();
        while (performance.now() - t0 < 12 && ph < 2) {
          const which = phases[ph], s0 = performance.now();
          if (which === 'A') { stepA(); A.t += performance.now() - s0; if (A.i >= N) ph++; } else { stepB(); B.t += performance.now() - s0; if (B.i >= N) ph++; }
        }
        const doneW = A.i * L0 + (A.i * (A.i - 1)) / 2 + B.i; prog = Math.min(0.99, doneW / work);
        if (ph >= 2) {
          let maxd = 0; for (let i = 0; i < N; i++) { const a = A.logs[i], b = B.logs[i]; for (let j = 0; j < a.length; j++) { const d = Math.abs(a[j] - b[j]); if (d > maxd) maxd = d; } }
          res = { done: true, n: N, same: A.ids.join() === B.ids.join(), maxd, tA: A.t, tB: B.t, macsA: A.macs, macsB: B.cache.macs, pos: B.cache.pos };
          read(); kvP.redraw(); return;
        }
        read(); kvP.redraw(); requestAnimationFrame(tick);
      };
      tick();
    };
    c('run').addEventListener('click', runBoth);
    c('stop').addEventListener('click', () => { job++; res = null; prog = 0; read(); kvP.redraw(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('N')) { job++; res = null; prog = 0; } read(); opsP.redraw(); kvP.redraw(); }, 60));
    el.addEventListener('change', (e) => { if (e.target === c('prompt') || e.target === c('order')) { job++; res = null; prog = 0; read(); opsP.redraw(); kvP.redraw(); } });
    read(); opsP.redraw(); kvP.redraw();
    runBoth();
  });

  /* =====================================================================
     Lab 3D — Menelusuri satu token menembus model (lab utama)
     ===================================================================== */
  VAI.lab('lab-telusur-token-3d', (el) => {
    const { c, r } = kit(el), m = model(), cfg = m.cfg, MAXP = 12;
    const v = V3.create(el.querySelector('.v3-host'), { height: el.querySelector('.v3-host').clientHeight || 520, grid: false, camera: [2, 3.5, 13], help: 'Seret: putar · Scroll: zoom · Klik lantai: nilai tensor' });
    let ids = m.tok.encode(c('prompt').value), run = null, stage = -1, stageTimer = 0, flows = [], lastCell = null, rngTake = LM.rng(1948), planes = [];
    // tahap: 0 wte; 1+2l attn; 2+2l mlp; 11 ln_f; 12 logit
    const STAGES = [{ key: 'embed', name: 'wte', code: 'x = transformer.wte(idx)', kind: '--cyan' }];
    for (let l = 0; l < cfg.L; l++) { STAGES.push({ key: 'attn_out', l, name: `h.${l} attn`, code: `x = x + transformer.h.${l}.attn(transformer.h.${l}.ln_1(x))`, kind: '--violet' }); STAGES.push({ key: 'mlp_act', l, name: `h.${l} mlp`, code: `x = x + transformer.h.${l}.mlp(transformer.h.${l}.ln_2(x))`, kind: '--green' }); }
    STAGES.push({ key: 'final_norm', name: 'ln_f', code: 'x = transformer.ln_f(x)', kind: '--muted' }, { key: 'logit', name: 'logit', code: 'logits = lm_head(x)  →  softmax(logits / T)', kind: '--accent' });
    const DY = 0.6, DX = 1.2, TILE = 0.74;
    const yOf = (s) => s * DY;
    const compute = () => {
      if (ids.length > cfg.T) ids = ids.slice(ids.length - cfg.T);
      const t0 = performance.now(), rr = m.run(ids, { capture: ['embed', 'attn_out', 'mlp_act', 'resid_post', 'final_norm', 'attn_pattern'] }), ms = performance.now() - t0;
      const n = ids.length, last = rr.last(), lens = [];
      for (let l = 0; l < cfg.L; l++) { const lo = m.lens(rr.acts.resid_post[l].subarray((n - 1) * cfg.dim, n * cfg.dim)), p = LM.sample.softmax(lo), b = argmax(p); lens.push({ id: b, p: p[b] }); }
      const argm = []; for (let p = 0; p < n; p++) argm.push(argmax(rr.at(p)));
      run = { rr, n, last: Float32Array.from(last), lens, argm, ms };
    };
    const vecAt = (stg, p) => { const a = run.rr.acts, w = stg.key === 'mlp_act' ? cfg.hidden : cfg.dim; const src = stg.l != null ? a[stg.key][stg.l] : a[stg.key]; return src.subarray(p * w, (p + 1) * w); };
    const tileM = (vec) => { const n = vec.length, cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols), M = []; for (let i = 0; i < rows; i++) { const row = []; for (let j = 0; j < cols; j++) { const k = i * cols + j; row.push(k < n ? vec[k] : 0); } M.push(row); } return M; };
    const probs = () => LM.sample.softmax(run.last, Math.max(0.05, +c('T').value));
    const pieceAt = (p) => (p === 0 ? '<s>' : m.tok.vocab[ids[p]]);
    const build = (fit) => {
      planes = STAGES.map(() => []); if (!v) return;
      v.clear(); flows.forEach((f) => f.stop()); flows = [];
      const n = run.n, p0 = Math.max(0, n - MAXP), shown = n - p0, x0 = -((shown - 1) * DX) / 2, focus = +c('layer').value, head = +c('head').value, tP = probs();
      const narrow = (el.querySelector('.v3-host').clientWidth || 600) < 560, short = (stg) => (stg.l != null ? stg.l + (stg.key === 'attn_out' ? 'a' : 'm') : stg.name);
      const xOf = (p) => x0 + (p - p0) * DX;
      // tabung residual per posisi
      for (let p = p0; p < n; p++) v.tube([[xOf(p), yOf(0), -0.2], [xOf(p), yOf(STAGES.length - 1), -0.2]], { radius: 0.035, color: '--cyan', opacity: 0.55 });
      // lantai: satu tile 2D per posisi (vektor sebagai bujur sangkar berwarna)
      STAGES.forEach((stg, s) => {
        if (stg.key === 'logit') return;
        const dim = stg.l != null && focus >= 0 && stg.l !== focus;
        for (let p = p0; p < n; p++) {
          const vec = vecAt(stg, p); let mx = 0; for (const x of vec) mx = Math.max(mx, Math.abs(x));
          const M = tileM(vec);
          const plane = v.heatPlane(M, { pos: [xOf(p), yOf(s), 0], size: [TILE, DY * 0.76], cmap: 'diverge', vmin: -mx, vmax: mx, border: stg.kind, tip: (rr2, cc, val) => { lastCell = { s, p, k: rr2 * M[0].length + cc }; return `<b>${esc(stg.name)}</b> · posisi ${p} (${esc(JSON.stringify(pieceAt(p)))})<br>indeks ${rr2 * M[0].length + cc}: <code>${nfx(val, 4)}</code>`; }, onClick: () => select(s, p) });
          plane.userData.dim = dim; planes[s].push(plane);
        }
        v.label(narrow ? short(stg) : stg.name, [xOf(p0) - TILE / 2 - (narrow ? 0.42 : 0.62), yOf(s), 0], { cls: 'plain small' });
      });
      // logit lens di kanan tiap blok + argmax tiap posisi
      run.lens.forEach((ln, l) => v.label(narrow ? `${JSON.stringify(m.tok.vocab[ln.id])} ${nfx(ln.p, 2)}` : `→ ${JSON.stringify(m.tok.vocab[ln.id])} ${nfx(ln.p, 2)}`, [xOf(n - 1) + TILE / 2 + (narrow ? 1.2 : 0.78), yOf(2 + 2 * l), 0], { cls: narrow ? 'plain small' : 'small' }));
      if (c('argmax').checked) for (let p = p0; p < n - 1; p++) v.label(JSON.stringify(m.tok.vocab[run.argm[p]]), [xOf(p), yOf(STAGES.length - 1), 0], { cls: 'plain small' });
      // token di bawah
      for (let p = p0; p < n; p++) v.label(vis(pieceAt(p)), [xOf(p), yOf(0) - 0.55, 0], { cls: 'plain small' });
      // busur attention: head terpilih, layer fokus (atau semua layer, hanya query terakhir)
      const pts = (s) => { const a = []; for (let p = p0; p < n; p++) a.push([xOf(p), yOf(s) + TILE * 0.42, 0.05]); return a; };
      for (let l = 0; l < cfg.L; l++) {
        if (focus >= 0 && l !== focus) continue;
        const P = run.rr.acts.attn_pattern[l][head], W = [];
        for (let q = p0; q < n; q++) { if (focus < 0 && q !== n - 1) continue; for (let k = p0; k <= q; k++) W.push({ i: q - p0, j: k - p0, w: P[q * cfg.T + k] }); }
        v.arcs(pts(1 + 2 * l), W, { min: 0.06, height: 0.5, radius: 0.05, color: '--violet', tip: (i, j, w) => `h.${l} head ${head}: posisi ${i + p0} → ${j + p0}: ${nfx(w, 3)}` });
      }
      // logit → p: token teratas posisi terakhir sebagai batang (tinggi ∝ p) di atas kolom terakhir
      const top = LM.sample.top(tP, 3), yL = yOf(STAGES.length - 1), hgt = 0.12 + 0.6 * top[0].p;
      v.box({ size: [0.5, hgt, 0.5], pos: [xOf(n - 1), yL - 0.24 + hgt / 2, 0], color: '--accent', opacity: 0.92, tip: `<b>p sesudah softmax(logit / T)</b><br>${top.map((t) => `${esc(JSON.stringify(m.tok.vocab[t.id]))} ${nfx(t.p, 4)}`).join('<br>')}`, onClick: () => select(STAGES.length - 1, n - 1) });
      v.label(`${JSON.stringify(m.tok.vocab[top[0].id])} ${nfx(top[0].p, 2)}`, [xOf(n - 1), yL + hgt + 0.02, 0], { cls: 'small' });
      v.label(narrow ? 'p' : 'logit → p', [xOf(p0) - TILE / 2 - (narrow ? 0.42 : 0.62), yL, 0], { cls: 'plain small' });
      // jangkar tak terlihat: kotak pembatas kamera ikut mencakup label HTML (kiri, kanan, atas)
      [[xOf(p0) - TILE / 2 - 1.15, yOf(0) - 0.7], [xOf(n - 1) + TILE / 2 + (narrow ? 2.4 : 1.6), yOf(0)], [xOf(n - 1), yL + hgt + 0.35]].forEach((q) => v.sphere({ r: 0.01, pos: [q[0], q[1], 0], color: '--muted', opacity: 0 }));
      if (c('mode').dataset.value === 'jalan') flows.push(v.flow([[xOf(n - 1), yOf(0), -0.2], [xOf(n - 1), yL, -0.2]], { packets: 4, speed: 0.28, radius: 0.07, color: '--accent', tube: false }));
      if (fit) v.fit(null, 1.05, [0.18, 0.32, 1]);
      applyStage();
    };
    const applyStage = () => { planes.forEach((arr, s) => arr.forEach((pl) => { const on = stage < 0 || stage === s, op = pl.userData.dim ? 0.18 : on ? 1 : 0.32; pl.material.transparent = op < 1; pl.material.opacity = op; })); };
    const select = (s, p) => {
      const stg = STAGES[s], n = run.n;
      if (stg.key === 'logit') { const tP = probs(), top = LM.sample.top(tP, 8); r('info').innerHTML = `<h4><code>lm_head</code> → logit (1, ${n}, ${cfg.V})</h4><p>Posisi terakhir, T = ${nf(+c('T').value, 2)}:</p><table>${top.map((t) => `<tr><td><code>${esc(JSON.stringify(m.tok.vocab[t.id]))}</code></td><td>p ${nfx(t.p, 4)}</td><td>logit ${nfx(run.last[t.id], 3)}</td></tr>`).join('')}</table>`; return; }
      const vec = vecAt(stg, p); let ss = 0, mn = Infinity, mx = -Infinity; for (const x of vec) { ss += x * x; mn = Math.min(mn, x); mx = Math.max(mx, x); }
      const w = vec.length, name = stg.key === 'embed' ? 'transformer.wte(idx)' : stg.key === 'final_norm' ? 'transformer.ln_f(x)' : stg.key === 'attn_out' ? `transformer.h.${stg.l}.attn.c_proj(·)` : `silu(h.${stg.l}.mlp.w1(m)) * h.${stg.l}.mlp.w3(m)`;
      let extra = '';
      if (stg.key === 'attn_out') { const head = +c('head').value, P = run.rr.acts.attn_pattern[stg.l][head], row = []; for (let k = 0; k <= p; k++) row.push(nfx(P[p * cfg.T + k], 3)); extra = `<p class="small mb0">Head ${head} (KV head ${Math.floor(head / 2)}, GQA) pada posisi ${p}: softmax(q·k/√8) = [${row.join('; ')}]</p>`; }
      r('info').innerHTML = `<h4><code>${esc(name)}</code></h4><table><tr><td>shape</td><td><code>(1, ${n}, ${w})</code></td></tr><tr><td>posisi</td><td><code>${p} ${esc(JSON.stringify(pieceAt(p)))}</code></td></tr><tr><td>8 nilai pertama</td><td><code>${Array.from(vec.slice(0, 8), (x) => nfx(x, 3)).join(' ')}</code></td></tr><tr><td>norma · min · maks</td><td><code>${nfx(Math.sqrt(ss), 3)} · ${nfx(mn, 3)} · ${nfx(mx, 3)}</code></td></tr></table>${extra}`;
    };
    const describe = () => {
      if (stage < 0) { r('info').innerHTML = '<h4>Klik lantai mana pun</h4><p class="mb0">Setiap bujur sangkar adalah satu vektor (64 nilai; 172 untuk mlp) di satu posisi. Biru negatif, merah positif. Tekan "Tahap berikutnya" untuk berjalan dari <code>wte</code> sampai logit.</p>'; return; }
      const stg = STAGES[stage], n = run.n, w = stg.key === 'mlp_act' ? cfg.hidden : stg.key === 'logit' ? cfg.V : cfg.dim;
      r('info').innerHTML = `<h4>Tahap ${stage + 1}/${STAGES.length}: ${esc(stg.name)}</h4><p><code>${esc(stg.code)}</code></p><p class="mb0">Shape keluaran <code>(1, ${n}, ${w})</code>.${stg.l != null && stg.key === 'attn_out' ? ` Di dalamnya: c_attn (1, ${n}, 128) → q (1, 8, ${n}, 8), k, v (1, 4, ${n}, 8) → RoPE → skor (1, 8, ${n}, ${n}).` : ''}${stg.l != null && stg.key === 'mlp_act' ? ` Logit lens sesudah blok ini: ${esc(JSON.stringify(m.tok.vocab[run.lens[stg.l].id]))} (${nfx(run.lens[stg.l].p, 3)}).` : ''}</p>`;
    };
    const topCanvas = Plot.mount(r('top'), ({ ctx, w, theme }) => {
      if (!run) return; const tP = probs(), top = LM.sample.top(tP, 10);
      Plot.text(ctx, `10 token berikutnya teratas (T = ${nf(+c('T').value, 2)})`, 8, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      bars(ctx, { x0: 0, x1: w, y0: 24 }, top.map((t, i) => ({ label: JSON.stringify(m.tok.vocab[t.id]), value: t.p, color: i === 0 ? theme.accent : theme.violet, hl: i === 0 })), { max: 1, labelW: Math.min(110, w * 0.32), rowH: 18, gap: 4, fmt: (x) => nfx(x, 4), theme });
    }, { height: 250 });
    const attCanvas = Plot.mount(r('att'), ({ ctx, w, h, theme }) => {
      if (!run) return; const l = Math.max(0, +c('layer').value), head = +c('head').value, n = run.n, p0 = Math.max(0, n - MAXP), M = [];
      for (let q = p0; q < n; q++) { const row = []; for (let k = p0; k < n; k++) row.push(k <= q ? run.rr.acts.attn_pattern[l][head][q * cfg.T + k] : 0); M.push(row); }
      const labs = []; for (let p = p0; p < n; p++) labs.push(vis(pieceAt(p)));
      Plot.text(ctx, `attention h.${l} head ${head} (KV head ${Math.floor(head / 2)})`, 8, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      Plot.matrix(ctx, { x0: 4, y0: 22, x1: w - 6, y1: h - 6 }, M, { cmap: 'viridis', vmin: 0, vmax: 1, mask: (a, b) => b > a, rowLabels: labs, colLabels: labs, colRotate: 'auto', values: M.length <= 6, digits: 2, theme });
    }, { height: 250 });
    const readout = () => { const tP = probs(), b = argmax(tP); r('out').innerHTML = stat(nf(cfg.nParams, 0), 'parameter', 'acc') + stat(nf(run.n, 0), 'token di konteks') + stat(`${JSON.stringify(m.tok.vocab[b])} ${nfx(tP[b], 4)}`, 'token berikutnya teratas', 'cyan') + stat(nfx(run.last[b], 3), 'logit-nya') + stat(nf(run.ms, 1) + ' ms', 'forward + tangkap aktivasi'); };
    const refresh = (rebuild = true, fit = false) => { if (rebuild) build(fit); else applyStage(); describe(); topCanvas.redraw(); attCanvas.redraw(); readout(); };
    const fromPrompt = () => { ids = m.tok.encode(c('prompt').value); if (ids.length > 64 + 1) ids = ids.slice(0, 65); compute(); stage = -1; refresh(true, true); };
    c('prompt').addEventListener('change', fromPrompt);
    c('next').addEventListener('click', () => { stage = (stage + 1) % STAGES.length; refresh(false); });
    c('take').addEventListener('click', () => { const T = +c('T').value, pr = T === 0 ? null : LM.sample.softmax(run.last, T), nx = T === 0 ? argmax(run.last) : LM.sample.pick(pr, rngTake); if (nx === 1) { VAI.toast('Model memilih BOS: cerita selesai'); return; } if (ids.length >= cfg.T) { VAI.toast('Konteks penuh (512 token)'); return; } ids.push(nx); c('prompt').value = m.tok.decode(ids); compute(); refresh(true, ids.length - 1 <= MAXP); });
    c('mode').addEventListener('change', () => { if (c('mode').dataset.value === 'jalan' && stage < 0) stage = 0; refresh(true); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('head') || e.target === c('T')) refresh(true); }, 120));
    el.addEventListener('change', (e) => { if (e.target === c('layer') || e.target === c('argmax')) refresh(); });
    v.onFrame((dt) => { if (c('mode').dataset.value !== 'jalan') return; stageTimer += dt; if (stageTimer > 1.1) { stageTimer = 0; stage = (stage + 1) % STAGES.length; refresh(false); } });
    compute(); refresh(true, true);
  });

  /* ---------- selftest: nilai acuan dari riset/PyTorch (bukan dari kode lab ini) ---------- */
  (VAI.m13 = VAI.m13 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [], m = model(), P = LAB().paritas.prompt;
    // lab-telusur-token-3d: paritas logit JS vs PyTorch (code/stories260k_torch.py)
    const lastOf = (pp) => m.run(m.tok.encode(pp)).last();
    let maxd = 0; P.forEach((pp) => { const L = lastOf(pp.prompt); pp.logits_last.forEach((x, i) => { maxd = Math.max(maxd, Math.abs(L[i] - x)); }); });
    const L0 = lastOf('Once upon a time'), p0 = LM.sample.softmax(L0);
    out.push(row('lab-telusur-token-3d', 'encode "Once upon a time" = [1,403,407,261,378]', m.tok.encode('Once upon a time').join(',') === '1,403,407,261,378' ? 1 : 0, 1, 0));
    out.push(row('lab-telusur-token-3d', 'max|Δlogit| JS vs PyTorch, 3 prompt × 512', maxd, 0, 1e-3));
    out.push(row('lab-telusur-token-3d', 'p(",") sesudah "Once upon a time"', p0[432], 0.968794, 2e-3), row('lab-telusur-token-3d', 'logit "," = 17,7994', L0[432], 17.7994, 1e-3));
    const att = m.run(m.tok.encode('Once upon a time'), { capture: ['attn_pattern'] }).acts.attn_pattern[0][0], T = m.cfg.T, ref = [0.0256, 0.0161, 0.0457, 0.3095, 0.6031];
    out.push(row('lab-telusur-token-3d', 'attention lapis 0 head 0, baris 4 (maks |Δ|)', Math.max(...ref.map((x, k) => Math.abs(att[4 * T + k] - x))), 0, 2e-4));
    const tom = m.run(m.tok.encode('Tom had a red ball')), argm = []; for (let p = 0; p < tom.n; p++) argm.push(m.tok.vocab[argmax(tom.at(p))]);
    out.push(row('lab-telusur-token-3d', 'argmax per posisi "Tom had a red ball" (posisi " a" → " big")', argm.join('|') === P[1].argmax.join('|') ? 1 : 0, 1, 0));
    const pl = LM.sample.softmax(lastOf('Lily and Ben were')); out.push(row('lab-telusur-token-3d', 'p(" play") sesudah "Lily and Ben were"', pl[m.tok.id(' play')], 0.359289, 2e-3));
    // lab-pembangkit-teks: temperature, top-k, entropy, greedy, determinisme seed
    const t1 = LM.sample.process(L0, { temperature: 1 }), t05 = LM.sample.process(L0, { temperature: 0.5 }), t2 = LM.sample.process(L0, { temperature: 2 }), k5 = LM.sample.process(L0, { temperature: 1, topK: 5 });
    out.push(row('lab-pembangkit-teks', 'T = 1: p(" there") = 0,0287', t1[383], 0.0287, 2e-4), row('lab-pembangkit-teks', 'T = 1: entropy 0,1564 nat', LM.sample.entropy(t1), 0.1564, 1e-3));
    out.push(row('lab-pembangkit-teks', 'T = 0,5: p(",") = 0,9991', t05[432], 0.9991, 2e-4), row('lab-pembangkit-teks', 'T = 2: entropy 2,0033 nat', LM.sample.entropy(t2), 2.0033, 2e-3));
    out.push(row('lab-pembangkit-teks', 'top-k 5 dinormalisasi: p(",") = 0,9705', k5[432], 0.9705, 2e-4));
    const g = LM.generate(m, 'Once upon a time', { steps: 24, temperature: 0 }), want = ', there was a little girl named Lily. She loved to play outside in the park.';
    out.push(row('lab-pembangkit-teks', 'greedy: "Once upon a time, there was a little girl named Lily. She loved to play outside…"', g.text.startsWith(want.slice(0, 60)) ? 1 : 0, 1, 0));
    const s1 = LM.generate(m, 'Tom had a red ball', { steps: 30, temperature: 0.8, topK: 20, seed: 7 }).text, s2 = LM.generate(m, 'Tom had a red ball', { steps: 30, temperature: 0.8, topK: 20, seed: 7 }).text;
    out.push(row('lab-pembangkit-teks', 'seed sama + konteks sama = teks sama', s1 === s2 ? 1 : 0, 1, 0));
    // lab-batch-target
    const b = batchOf(1948, 4, 8), S = stream();
    out.push(row('lab-batch-target', 'N = 142.615 token', S.length, 142615, 0), row('lab-batch-target', 'start = [39668, 112148, 130936, 123366]', b.starts.join(',') === '39668,112148,130936,123366' ? 1 : 0, 1, 0));
    out.push(row('lab-batch-target', 'baris 0: x = [2,1,14,9,79,39,2,1], y = [1,14,9,79,39,2,1,13]', b.x[0].join(',') === '2,1,14,9,79,39,2,1' && b.y[0].join(',') === '1,14,9,79,39,2,1,13' ? 1 : 0, 1, 0));
    out.push(row('lab-batch-target', 'baris 2: x = membeli sepeda . dia melihat sepeda itu .', b.x[2].join(',') === '55,24,2,75,58,24,69,2' ? 1 : 0, 1, 0), row('lab-batch-target', '20 token pertama aliran', Array.from(S.subarray(0, 20)).join(',') === '4,55,22,2,75,58,22,69,2,1,44,82,48,83,84,49,2,1,9,55' ? 1 : 0, 1, 0));
    // lab-shape-tracer
    const tot = (o) => shapeTotals(Object.assign({}, o)).tot, g2 = SHAPE_LINES(Object.assign({}, PRESET_SHAPE['gpt2-small'])), s260 = SHAPE_LINES(Object.assign({}, PRESET_SHAPE.stories260k));
    out.push(row('lab-shape-tracer', 'total GPT-2 small = 124.439.808', tot(PRESET_SHAPE['gpt2-small']), 124439808, 0), row('lab-shape-tracer', 'total stories260K = 260.032', tot(PRESET_SHAPE.stories260k), 260032, 0));
    out.push(row('lab-shape-tracer', 'total mini = 29.312', tot(PRESET_SHAPE.mini), 29312, 0), row('lab-shape-tracer', 'total smoke = 8.256', tot(PRESET_SHAPE.smoke), 8256, 0));
    out.push(row('lab-shape-tracer', 'GPT-2 V = 50.304 (padding nanoGPT) = 124.475.904', tot(Object.assign({}, PRESET_SHAPE['gpt2-small'], { V: 50304 })), 124475904, 0));
    out.push(row('lab-shape-tracer', 'GPT-2 c_attn (1, 8, 2304); skor (1, 12, 8, 8)', g2[5].shape.join(',') === '1,8,2304' && g2[8].shape.join(',') === '1,12,8,8' ? 1 : 0, 1, 0), row('lab-shape-tracer', '260K q (1,8,5,8), k (1,4,5,8), w1 (1,5,172)', s260[6].shape.join(',') === '1,8,5,8' && s260[6].shape2.join(',') === '1,4,5,8' && s260[12].shape.join(',') === '1,5,172' ? 1 : 0, 1, 0));
    // lab-anatomi-training
    const J = (i) => jadwalCalc(presetJadwal(i)), o0 = presetJadwal(0), o3 = presetJadwal(3);
    out.push(row('lab-anatomi-training', 'nanoGPT: 491.520 token/langkah', J(0).tps, 491520, 0), row('lab-anatomi-training', 'nanoGPT: 32,639 epoch', J(0).epoch, 32.639, 1e-3));
    out.push(row('lab-anatomi-training', 'nanoGPT lr(0) = 2,9985e-7', lrAt(0, o0), 2.9985e-7, 1e-10), row('lab-anatomi-training', 'nanoGPT lr(301.000) = 3,3e-4', lrAt(301000, o0), 3.3e-4, 1e-8));
    out.push(row('lab-anatomi-training', 'llm.c: 1,50 jam', J(1).dur / 3600, 1.5, 1e-3), row('lab-anatomi-training', 'llm.c: $21,00', J(1).cost, 21, 0.01));
    out.push(row('lab-anatomi-training', 'stories260K (llama2.c) lr(50.500) = 5e-4', lrAt(50500, o3), 5e-4, 1e-9), row('lab-anatomi-training', 'stories260K lr(0) = 0', lrAt(0, o3), 0, 0), row('lab-anatomi-training', 'mini: 10,770 epoch', J(4).epoch, 10.77, 1e-3));
    // lab-kv-cache
    const th = kvTheory(1, 64), th512 = kvTheory(1, 512);
    out.push(row('lab-kv-cache', 'N = 64: Σt² = 89.440', th.full, 89440, 0), row('lab-kv-cache', 'N = 64: Σt = 2.080 (rasio 43,0)', th.cached, 2080, 0), row('lab-kv-cache', 'N = 512: rasio 341,7', th512.full / th512.cached, 341.67, 0.01));
    out.push(row('lab-kv-cache', 'memori 1.280 byte/token (fp32)', 2 * m.cfg.L * m.cfg.KV * m.cfg.hs * 4, 1280, 0));
    const ids = m.tok.encode('Once upon a time'), A = ids.slice(), logsA = [];
    for (let i = 0; i < 12; i++) { const lg = m.run(A).last(); logsA.push(Float32Array.from(lg)); A.push(argmax(lg)); }
    const cache = m.newCache(); let lgB = null; for (const t of ids) lgB = m.step(t, cache); const B2 = ids.slice(); let dmax = 0;
    for (let i = 0; i < 12; i++) { for (let j = 0; j < lgB.length; j++) dmax = Math.max(dmax, Math.abs(lgB[j] - logsA[i][j])); const nx = argmax(lgB); B2.push(nx); if (i < 11) lgB = m.step(nx, cache); }
    out.push(row('lab-kv-cache', 'greedy 12 token: token identik dengan/tanpa cache', A.join() === B2.join() ? 1 : 0, 1, 0), row('lab-kv-cache', '|Δlogit| maks dengan vs tanpa cache (JS)', dmax, 0, 1e-4));
    // lab-gpt-mainan-live: rekaman + hitungan eksak Bahasa Mini
    const R = LAB().rekaman, V = TXT.mini.VOCAB;
    out.push(row('lab-gpt-mainan-live', 'parameter rekaman = 29.312', R.params, 29312, 0), row('lab-gpt-mainan-live', 'loss langkah pertama dalam 4,45–4,55', R.train[0], 4.5, 0.05));
    out.push(row('lab-gpt-mainan-live', 'NLL val langkah 3.000 = 1,1062', R.val[R.val.length - 1][1], 1.1062, 1e-4), row('lab-gpt-mainan-live', 'NLL val akhir > lantai oracle 1,0742', R.val[R.val.length - 1][1] > R.oracle ? 1 : 0, 1, 0));
    out.push(row('lab-gpt-mainan-live', 'P("buku" kedua) langkah 300 = 0,9289', R.pBuku['300'], 0.9289, 1e-4));
    out.push(row('lab-gpt-mainan-live', 'eksak: P("mengeong" | kucing yang melihat ayam itu) = 1', TXT.mini.nextDist(['kucing', 'yang', 'melihat', 'ayam', 'itu'])[V.indexOf('mengeong')], 1, 1e-9));
    out.push(row('lab-gpt-mainan-live', 'eksak: P("membaca" | … dia) = 0,5', TXT.mini.nextDist(['budi', 'membeli', 'buku', '.', 'dia'])[V.indexOf('membaca')], 0.5, 1e-9), row('lab-gpt-mainan-live', 'lantai entropy v1 = 1,071977', TXT.mini.entropyRate().nats, 1.071977, 1e-6));
    return out;
  };
})();
