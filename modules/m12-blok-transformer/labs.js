/* =========================================================================
   M12 · Blok Transformer — lab interaktif.
   Sumber angka: dihitung di browser (rumus, LM stories260K), atau praterhitung dari
   code/statistik_neuron_ffn.py (25 Des 2026) dan sidecar research/data/R12-blok-transformer.json.
   Selftest: VAI.m12.selftest() — vektor uji riset R12 §7 dan keluaran skrip code/.
   ========================================================================= */
(function () {
  'use strict';
  const { sqrt, exp, abs, max, min, round, floor, ceil, tanh, PI, log10 } = Math;
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const fx = (v, d = 2) => (Number.isFinite(+v) ? Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–');
  const fv = (v, d = 3) => (Number.isFinite(+v) ? Number(v).toLocaleString('id-ID', { maximumFractionDigits: d }) : '–');
  const int = (v) => Math.round(v).toLocaleString('id-ID');
  const pct = (v, d = 1) => fx(100 * v, d) + '%';
  const pctS = (v) => (v > 0 && v < 0.0001 ? '< 0,01%' : v > 0 && v < 0.001 ? fx(100 * v, 2) + '%' : pct(v, 1)); // porsi kecil (norm) tetap terlihat: 0,03%
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const showTok = (s) => String(s).replace(/\n/g, '↵');
  const rgba = (hex, a) => { const h = String(hex).trim(); if (h.startsWith('rgb')) return h.replace(/rgba?\(([^)]+)\)/, (m, inner) => `rgba(${inner.split(',').slice(0, 3).join(',')},${a})`); const n = h.replace('#', ''); const v = n.length === 3 ? n.split('').map((x) => x + x).join('') : n; return `rgba(${parseInt(v.slice(0, 2), 16)},${parseInt(v.slice(2, 4), 16)},${parseInt(v.slice(4, 6), 16)},${a})`; };
  const setSeg = (seg, val) => { if (!seg) return; seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === val; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = val; };
  const segVal = (seg) => (seg && (seg.dataset.value || (seg.querySelector('button.on') || {}).dataset?.value)) || '';

  /* ---------- model 260K (sekali per halaman) ---------- */
  let MODEL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  const COMP = ['emb', 'attn0', 'mlp0', 'attn1', 'mlp1', 'attn2', 'mlp2', 'attn3', 'mlp3', 'attn4', 'mlp4'];
  /** 11 komponen stream (embedding + keluaran tiap sublayer) di posisi p */
  const comps = (res) => { const out = [res.acts.embed]; for (let l = 0; l < res.acts.attn_out.length; l++) out.push(res.acts.attn_out[l], res.acts.mlp_out[l]); return out; };
  /** DLA: (g_final ⊙ c · 1/s) · E[t] untuk 11 komponen; 1/s = final_scale dibekukan dari stream lengkap */
  function dlaAt(m, res, p, t) {
    const d = m.cfg.dim, E = m.W.cls, g = m.W.rmsFinal, inv = res.acts.final_scale[p];
    return comps(res).map((cv) => { let s = 0; for (let i = 0; i < d; i++) s += g[i] * cv[p * d + i] * inv * E[t * d + i]; return s; });
  }
  const softmax = (z) => { let m = -Infinity; for (const v of z) if (v > m) m = v; let s = 0; const o = new Float64Array(z.length); for (let i = 0; i < z.length; i++) { o[i] = exp(z[i] - m); s += o[i]; } for (let i = 0; i < z.length; i++) o[i] /= s; return o; };
  const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  const vnorm = (a, o, d) => { let s = 0; for (let i = 0; i < d; i++) s += a[o + i] * a[o + i]; return sqrt(s); };

  /* =====================================================================
     HERO — logit "," sesudah "Once upon a time" = 11 sumbangan residual stream (LM, dihitung saat halaman dibuka)
     ===================================================================== */
  VAI.lab('hero-dla', (el) => {
    const cv = document.createElement('canvas'); el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const m = model(), ids = m.tok.encode('Once upon a time'), res = m.run(ids, { capture: ['embed', 'attn_out', 'mlp_out', 'final_scale'] });
    const p = ids.length - 1, logits = res.at(p), t = argmax(logits), pr = softmax(logits)[t], parts = dlaAt(m, res, p, t), total = logits[t];
    let w = 300, h = 300, clock = 0, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = round(w * dpr); cv.height = round(h * dpr); cv.style.width = w + 'px'; cv.style.height = h + 'px'; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const th = Plot.theme(), mono = th.mono, n = parts.length, CYC = 9;
      const k = reduce ? n : Math.min(n, floor(((clock % CYC) / CYC) * (n + 4)));
      ctx.clearRect(0, 0, w, h);
      const fs = Math.max(10.5, Math.min(13, w / 32)), top = 44, bottom = 52, rowH = (h - top - bottom) / n, lw = fs * 4.4, x0 = lw + 8, x1 = w - 58;
      ctx.fillStyle = th.ink; ctx.font = `650 ${fs + 1}px ${th.font}`; ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left';
      ctx.fillText('logit "," sesudah "Once upon a time"', 12, 22);
      ctx.fillStyle = th.muted; ctx.font = `500 ${fs - 1.5}px ${th.font}`; ctx.fillText('= jumlah 11 sumbangan stream (model 260K, dihitung di browser)', 12, 38);
      let lo = 0, hi = 0, run = 0; parts.forEach((v) => { run += v; lo = Math.min(lo, run); hi = Math.max(hi, run); });
      const sx = (v) => x0 + ((v - lo) / (hi - lo || 1)) * (x1 - x0);
      ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(sx(0) + 0.5, top - 2); ctx.lineTo(sx(0) + 0.5, top + n * rowH); ctx.stroke();
      run = 0;
      for (let i = 0; i < n; i++) {
        const y = top + i * rowH, v = parts[i], a = run, b = run + v, col = i === 0 ? th.cyan : i % 2 ? th.violet : th.green, on = i < k;
        ctx.fillStyle = th.ink2; ctx.font = `600 ${fs - 1}px ${mono}`; ctx.textAlign = 'right'; ctx.fillText(COMP[i], lw, y + rowH * 0.68);
        if (on) {
          ctx.globalAlpha = 0.9; ctx.fillStyle = col; ctx.fillRect(Math.min(sx(a), sx(b)), y + rowH * 0.18, Math.max(1.5, abs(sx(b) - sx(a))), rowH * 0.64); ctx.globalAlpha = 1;
          if (i < n - 1) { ctx.strokeStyle = th.line2; ctx.setLineDash([2, 2]); ctx.beginPath(); ctx.moveTo(sx(b), y + rowH * 0.82); ctx.lineTo(sx(b), y + rowH * 1.18); ctx.stroke(); ctx.setLineDash([]); }
          ctx.fillStyle = th.muted; ctx.font = `500 ${fs - 2}px ${mono}`; ctx.textAlign = 'left'; ctx.fillText((v >= 0 ? '+' : '−') + fx(abs(v), 2), Math.max(sx(a), sx(b)) + 5, y + rowH * 0.68);
        }
        run = b;
      }
      const done = k >= n, yb = h - bottom + 16;
      ctx.textAlign = 'left'; ctx.font = `700 ${fs + 2}px ${mono}`; ctx.fillStyle = done ? th.accent : th.muted;
      ctx.fillText(done ? `logit = ${fx(total, 2)}  ·  P(",") = ${fx(pr, 4)}` : `Σ sejauh ini = ${fx(parts.slice(0, k).reduce((s, v) => s + v, 0), 2)}`, 12, yb + 4);
      ctx.font = `500 ${fs - 1.5}px ${th.font}`; ctx.fillStyle = th.muted; ctx.fillText('cyan = embedding · ungu = attention · hijau = FFN', 12, yb + 24);
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 50) return; clock += Math.min(0.1, (now - last) / 1000 || 0.05); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Anatomi Satu Blok (3D): hitungan parameter dari config + aliran stream
     ===================================================================== */
  const swigluDff = (d, mult = 4) => { const hdim = floor((2 * 4 * d) / 3); return mult * floor((hdim + mult - 1) / mult); };
  /** parameter satu blok (algoritma R12 §7.1) */
  function blokParams({ d, h, kv, norm, ffn, bias, dffS }) {
    const hd = d / h, dff = ffn === 'gelu' ? 4 * d : dffS || swigluDff(d, 4);
    const attn = d * h * hd + 2 * d * kv * hd + h * hd * d + (bias ? h * hd + 2 * kv * hd + d : 0);
    const ffnP = ffn === 'gelu' ? 2 * d * dff + (bias ? dff + d : 0) : 3 * d * dff + (bias ? 2 * dff + d : 0);
    const nrm = 2 * (norm === 'ln' ? (bias ? 2 * d : d) : d);
    return { hd, dff, attn, ffn: ffnP, norm: nrm, total: attn + ffnP + nrm };
  }
  const BLOK_PRESET = {
    gpt2: { name: 'GPT-2 small', d: 768, h: 12, kv: 12, L: 12, ln: 'pre', norm: 'ln', ffn: 'gelu', bias: true },
    s260: { name: 'stories260K', d: 64, h: 8, kv: 4, L: 5, ln: 'pre', norm: 'rms', ffn: 'swiglu', bias: false, dffS: 172 },
  };
  VAI.lab('lab-blok-3d', (el) => {
    const { c, r } = kit(el), info = r('info'), out = r('out');
    const v = V3.create(el.querySelector('.v3-host'), { height: 480, camera: [3.6, 5.6, 11.5], target: [-0.9, 4.2, 0], grid: { size: 12, div: 12, y: -0.7 }, help: 'Seret: putar · Scroll: zoom · Klik komponen: rincian' });
    let st = null, P = null, off = null, sel = 'stream';
    const read = () => {
      const pr = BLOK_PRESET[c('preset').value];
      st = { ...pr, ln: segVal(c('ln')) || 'pre', norm: segVal(c('norm')) || pr.norm, ffn: segVal(c('ffn')) || pr.ffn, bias: c('bias').checked };
      P = blokParams(st);
    };
    const tex = (s) => s; // rumus ditulis dengan pembatas \( \) dan dirender VAI.renderMath
    const panel = (key) => {
      sel = key || sel;
      const d = st.d, hd = P.hd, normName = st.norm === 'ln' ? 'LayerNorm' : 'RMSNorm', post = st.ln === 'post';
      const normF = st.norm === 'ln' ? '\\(y = \\gamma \\odot \\dfrac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}' + (st.bias ? ' + \\beta' : '') + '\\)' : '\\(y = \\gamma \\odot \\dfrac{x}{\\sqrt{\\overline{x^2} + \\epsilon}}\\)';
      const normP = st.norm === 'ln' ? (st.bias ? 2 * d : d) : d;
      let h4 = '', body = '';
      if (sel === 'stream') { h4 = 'Residual stream'; body = `<dl class="m12-kv"><dt>shape</dt><dd>(B, T, ${int(d)})</dd><dt>parameter</dt><dd>0</dd></dl><p class="m12-note">Kanal yang dibaca dan ditambahi setiap sublayer. ${post ? 'Pada post-LN, norm di atas tabung menormalkan stream itu sendiri.' : 'Pada pre-LN, stream tidak pernah dinormalkan di jalur utama; norm akhir menyusul sesudah blok terakhir.'}</p>`; }
      else if (sel === 'norm1' || sel === 'norm2') { h4 = `${normName} ${sel === 'norm1' ? 'sebelum attention' : 'sebelum FFN'}${post ? ' (post-LN: sesudah ⊕)' : ''}`; body = `<p>${tex(normF)}</p><dl class="m12-kv"><dt>shape</dt><dd>(B, T, ${int(d)}) → (B, T, ${int(d)})</dd><dt>parameter</dt><dd>${int(normP)} = ${st.norm === 'ln' && st.bias ? '2d (γ, β)' : 'd (γ)'}</dd></dl><p class="m12-note">Statistik dihitung per token di sepanjang d; ε di dalam akar.</p>`; }
      else if (sel === 'attn') { h4 = `Attention (${st.h} head query, ${st.kv} head KV)`; body = `<p>\\(\\mathrm{softmax}\\big(QK^\\top/\\sqrt{d_h}\\big)V\\,W_O\\)</p><dl class="m12-kv"><dt>masuk</dt><dd>(B, T, ${int(d)})</dd><dt>Q</dt><dd>(B, ${st.h}, T, ${hd})</dd><dt>K, V</dt><dd>(B, ${st.kv}, T, ${hd})</dd><dt>keluar</dt><dd>(B, T, ${int(d)})</dd><dt>parameter</dt><dd>${int(P.attn)}</dd></dl><p class="m12-note">\\(d\\,h\\,d_h + 2\\,d\\,h_{kv}d_h + h\\,d_h\\,d\\)${st.bias ? ' + bias \\(h d_h + 2h_{kv}d_h + d\\)' : ''}. ${st.kv < st.h ? `GQA: ${st.h / st.kv} head query berbagi satu head KV (M17). ` : ''}${st.name === 'stories260K' ? 'Posisi masuk lewat RoPE yang memutar q dan k di dalam attention, tanpa parameter (M11). ' : 'GPT-2 memakai tabel posisi terlatih di embedding, bukan RoPE. '}Isi attention dibahas di M10.</p>`; }
      else if (sel === 'ffn' || sel === 'gate' || sel === 'up' || sel === 'down') {
        if (st.ffn === 'gelu') { h4 = 'FFN dua matriks + GELU'; body = `<p>\\(W_2\\,\\mathrm{GELU}(W_1 x${st.bias ? ' + b_1' : ''})${st.bias ? ' + b_2' : ''}\\)</p><dl class="m12-kv"><dt>shape</dt><dd>(B, T, ${int(d)}) → (B, T, ${int(P.dff)}) → (B, T, ${int(d)})</dd><dt>d_ff</dt><dd>${int(P.dff)} = 4d</dd><dt>parameter</dt><dd>${int(P.ffn)}</dd></dl><p class="m12-note">\\(2\\,d\\,d_{ff}\\)${st.bias ? ' + \\(d_{ff} + d\\)' : ''}.</p>`; }
        else { h4 = 'SwiGLU: gate ⊙ up → down'; body = `<p>\\(W_2\\big(\\mathrm{SiLU}(W_1x) \\odot W_3x\\big)\\)</p><dl class="m12-kv"><dt>gate W₁, up W₃</dt><dd>(${int(P.dff)} × ${int(d)}) masing-masing</dd><dt>down W₂</dt><dd>(${int(d)} × ${int(P.dff)})</dd><dt>d_ff</dt><dd>${int(P.dff)}${st.dffS ? ' (config: llama2.c, multiple_of 4)' : ' (8d/3 dibulatkan ke kelipatan 4)'}</dd><dt>parameter</dt><dd>${int(P.ffn)}</dd></dl><p class="m12-note">\\(3\\,d\\,d_{ff}\\)${st.bias ? ' + bias \\(2d_{ff} + d\\)' : ''}. Komponen yang diklik: ${sel === 'gate' ? 'gerbang SiLU' : sel === 'up' ? 'nilai linear' : sel === 'down' ? 'proyeksi turun' : 'FFN'}.</p>`; }
      } else if (sel === 'plus') { h4 = 'Penjumlahan residual ⊕'; body = `<p>\\(x \\leftarrow x + F(\\cdot)\\)</p><dl class="m12-kv"><dt>parameter</dt><dd>0</dd></dl><p class="m12-note">Tidak ada yang dihapus: keluaran sublayer ditambahkan ke stream. Paket cyan membesar di sini.</p>`; }
      info.innerHTML = `<h4>${h4}</h4>${body}`;
      VAI.renderMath(info);
    };
    const readout = () => { out.innerHTML = stat(int(P.attn), 'attention / blok') + stat(int(P.ffn), `FFN / blok (d_ff ${int(P.dff)})`, 'good') + stat(int(P.norm), 'dua norm / blok') + stat(int(P.total), 'total satu blok', 'acc') + stat(int(P.total * st.L), `× ${st.L} blok ${st.name}`, 'cyan'); };
    const build = () => {
      if (!v) return;
      if (off) { off(); off = null; }
      v.clear();
      const post = st.ln === 'post', swi = st.ffn === 'swiglu', narrow = el.clientWidth < 560, nName = st.norm === 'ln' ? 'LayerNorm' : 'RMSNorm';
      const X = -2.1, A = (from, to) => v.arrow(from, to, { color: '--muted', head: 0.16, headW: 0.1 });
      const L = (pts) => v.line(pts, { color: '--muted' });
      v.tube([[0, -0.5, 0], [0, 9.0, 0]], { radius: 0.07, color: '--cyan', opacity: 0.85, tip: '<b>Residual stream</b> (B, T, d)', onClick: () => panel('stream') });
      v.label(narrow ? 'x masuk' : 'stream x (B, T, d)', [0.45, -0.45, 0], { cls: 'plain small' });
      v.label(narrow ? 'x keluar' : 'x keluar → blok berikutnya', [0.45, 9.05, 0], { cls: 'plain small' });
      const plus = (y) => { v.sphere({ r: 0.2, pos: [0, y, 0], color: '--cyan', tip: '<b>⊕ penjumlahan residual</b><br>x ← x + F(·)', onClick: () => panel('plus') }); v.label('+', [0.42, y, 0], { cls: 'plain' }); };
      const normBox = (pos, key, onStream) => v.box({ size: onStream ? [1.15, 0.36, 1.15] : [1.5, 0.42, 0.9], pos, color: '--muted', opacity: onStream ? 0.45 : 0.6, tip: `<b>${nName}</b>${onStream ? ' di jalur utama (post-LN)' : ' di cabang baca (pre-LN)'}`, onClick: () => panel(key), label: narrow ? null : nName, labelCls: 'plain small', labelOffset: onStream ? [1.15, 0, 0] : [0, 0.42, 0] });
      // sublayer 1: attention
      if (!post) { L([[0, 0.55, 0], [X, 0.55, 0]]); A([X, 0.55, 0], [X, 1.08, 0]); normBox([X, 1.3, 0], 'norm1', false); A([X, 1.52, 0], [X, 2.06, 0]); }
      else { L([[0, 0.55, 0], [X, 0.55, 0]]); A([X, 0.55, 0], [X, 2.06, 0]); }
      v.box({ size: [1.7, 0.86, 1.1], pos: [X, 2.5, 0], color: '--violet', opacity: 0.9, tip: '<b>Attention</b><br>mencampur informasi antar token', onClick: () => panel('attn'), label: 'Attention', labelCls: 'plain small', labelOffset: [-1.62, 0, 0] });
      L([[X, 2.94, 0], [X, 3.45, 0]]); A([X, 3.45, 0], [-0.24, 3.45, 0]); plus(3.45);
      if (!narrow) { v.label('baca', [-1.05, 0.36, 0], { cls: 'plain small' }); v.label('tulis (+)', [-1.05, 3.66, 0], { cls: 'plain small' }); }
      if (post) normBox([0, 3.82, 0], 'norm1', true);
      // sublayer 2: FFN
      const yr = post ? 4.3 : 4.05;
      if (!post) { L([[0, yr, 0], [X, yr, 0]]); A([X, yr, 0], [X, 4.58, 0]); normBox([X, 4.8, 0], 'norm2', false); }
      else L([[0, yr, 0], [X, yr, 0]]);
      let ffnTop;
      if (!swi) {
        if (!post) A([X, 5.02, 0], [X, 5.53, 0]); else A([X, yr, 0], [X, 5.53, 0]);
        v.box({ size: [1.7, 0.9, 1.1], pos: [X, 6.0, 0], color: '--green', opacity: 0.9, tip: '<b>FFN</b> d → 4d → d, GELU', onClick: () => panel('ffn'), label: 'FFN · GELU', labelCls: 'plain small', labelOffset: [-1.78, 0, 0] });
        ffnTop = 6.45;
      } else {
        const y0 = post ? yr : 5.02;
        L([[X, y0, 0], [X, 5.25, 0]]); L([[-2.75, 5.25, 0], [-1.45, 5.25, 0]]); A([-2.75, 5.25, 0], [-2.75, 5.48, 0]); A([-1.45, 5.25, 0], [-1.45, 5.48, 0]);
        v.box({ size: [0.95, 0.7, 1.0], pos: [-2.75, 5.85, 0], color: '--green', opacity: 0.9, tip: '<b>gate</b> W₁, lalu SiLU', onClick: () => panel('gate'), label: narrow ? 'gate' : 'gate · SiLU', labelCls: 'plain small', labelOffset: [-0.95, 0, 0] });
        v.box({ size: [0.95, 0.7, 1.0], pos: [-1.45, 5.85, 0], color: '--green', opacity: 0.75, tip: '<b>up</b> W₃ (nilai linear)', onClick: () => panel('up'), label: 'up', labelCls: 'plain small', labelOffset: [0.78, 0, 0] });
        A([-2.75, 6.2, 0], [-2.22, 6.47, 0]); A([-1.45, 6.2, 0], [-1.98, 6.47, 0]);
        v.sphere({ r: 0.14, pos: [X, 6.55, 0], color: '--green', tip: '<b>⊙</b> perkalian elemen: gerbang × nilai', onClick: () => panel('gate') });
        A([X, 6.69, 0], [X, 6.8, 0]);
        v.box({ size: [1.7, 0.5, 1.1], pos: [X, 7.05, 0], color: '--green', opacity: 0.9, tip: '<b>down</b> W₂: d_ff → d', onClick: () => panel('down'), label: 'down', labelCls: 'plain small', labelOffset: [1.2, 0, 0] });
        ffnTop = 7.3;
      }
      L([[X, ffnTop, 0], [X, 7.85, 0]]); A([X, 7.85, 0], [-0.24, 7.85, 0]); plus(7.85);
      if (post) normBox([0, 8.22, 0], 'norm2', true);
      // paket isi stream: ukuran naik di setiap ⊕; di post-LN kembali kecil setelah norm di jalur utama
      const NP = 6, items = Array.from({ length: NP }, () => ({ pos: [0, 0, 0], color: '--cyan', r: 0.11, tip: 'isi stream satu token' }));
      const pk = v.spheres(items, { r: 0.11 });
      const rad = (y) => (post ? (y < 3.45 ? 0.11 : y < 3.82 ? 0.16 : y < 7.85 ? 0.11 : y < 8.22 ? 0.16 : 0.11) : (y < 3.45 ? 0.11 : y < 7.85 ? 0.155 : 0.2));
      let t0 = 0;
      const tick = (dt) => { t0 = (t0 + dt * 0.16) % 1; const pos = [], rr = []; for (let i = 0; i < NP; i++) { const u = (t0 + i / NP) % 1, y = -0.5 + 9.5 * u; pos.push([0, y, 0]); rr.push(rad(y)); } pk.setPositions(pos, rr); };
      tick(0);
      off = matchMedia('(prefers-reduced-motion: reduce)').matches ? null : v.onFrame(tick);
      v.fit(null, narrow ? 1.18 : 1.06, [0.32, 0.22, 1]);
    };
    const all = () => { read(); readout(); build(); panel(); };
    c('preset').addEventListener('change', () => { const pr = BLOK_PRESET[c('preset').value]; setSeg(c('ln'), pr.ln); setSeg(c('norm'), pr.norm); setSeg(c('ffn'), pr.ffn); c('bias').checked = pr.bias; all(); });
    ['ln', 'norm', 'ffn'].forEach((k) => c(k).addEventListener('change', all));
    c('bias').addEventListener('change', all);
    if (!v) info.insertAdjacentHTML('beforebegin', '');
    all();
  });

  /* =====================================================================
     Lab 2 — LayerNorm vs RMSNorm (A: vektor; B: simulasi gradien pre/post-LN, float64, backward manual)
     ===================================================================== */
  function normVec(x, eps) {
    const d = x.length, mu = x.reduce((s, v) => s + v, 0) / d, va = x.reduce((s, v) => s + (v - mu) ** 2, 0) / d, ms = x.reduce((s, v) => s + v * v, 0) / d;
    const sl = sqrt(va + eps), sr = sqrt(ms + eps);
    return { mu, va, ms, ln: x.map((v) => (sl > 0 ? (v - mu) / sl : NaN)), rms: x.map((v) => (sr > 0 ? v / sr : NaN)) };
  }
  /** simulasi mainan R12 §7.4: X = randn(N,d); W1 = randn(dff,d)/√d; W2 = randn(d,dff)/√dff; r = randn(d) (urutan tarik sama dengan llm_mini.rng.Rng) */
  function gradSim(seed, d, dff, N, L, eps = 1e-5) {
    const R = NN.rng(seed), randn = (n, s) => { const a = new Float64Array(n); for (let i = 0; i < n; i++) a[i] = R.normal() / s; return a; };
    const X = randn(N * d, 1), W1 = [], W2 = [];
    for (let l = 0; l < L; l++) { W1.push(randn(dff * d, sqrt(d))); W2.push(randn(d * dff, sqrt(dff))); }
    const rv = randn(d, 1);
    const LN = (h) => { const y = new Float64Array(N * d), sd = new Float64Array(N); for (let n = 0; n < N; n++) { let mu = 0; for (let i = 0; i < d; i++) mu += h[n * d + i]; mu /= d; let va = 0; for (let i = 0; i < d; i++) va += (h[n * d + i] - mu) ** 2; va /= d; const s = sqrt(va + eps); sd[n] = s; for (let i = 0; i < d; i++) y[n * d + i] = (h[n * d + i] - mu) / s; } return { y, sd }; };
    const LNb = (g, y, sd) => { const dx = new Float64Array(N * d); for (let n = 0; n < N; n++) { let mg = 0, mgy = 0; for (let i = 0; i < d; i++) { mg += g[n * d + i]; mgy += g[n * d + i] * y[n * d + i]; } mg /= d; mgy /= d; for (let i = 0; i < d; i++) dx[n * d + i] = (g[n * d + i] - mg - y[n * d + i] * mgy) / sd[n]; } return dx; };
    const lin1 = (u, w) => { const z = new Float64Array(N * dff); for (let n = 0; n < N; n++) for (let k = 0; k < dff; k++) { let s = 0; for (let i = 0; i < d; i++) s += u[n * d + i] * w[k * d + i]; z[n * dff + k] = s; } return z; };
    const lin2 = (a, w) => { const f = new Float64Array(N * d); for (let n = 0; n < N; n++) for (let i = 0; i < d; i++) { let s = 0; for (let k = 0; k < dff; k++) s += a[n * dff + k] * w[i * dff + k]; f[n * d + i] = s; } return f; };
    const relu = (z) => z.map((v) => (v > 0 ? v : 0));
    const back = (G, a, z, u, w1, w2) => { // G = grad keluaran sublayer (N×d) → {gW2, gW1, du}
      let g2 = 0, g1 = 0; const da = new Float64Array(N * dff), du = new Float64Array(N * d);
      for (let i = 0; i < d; i++) for (let k = 0; k < dff; k++) { let s = 0; for (let n = 0; n < N; n++) s += G[n * d + i] * a[n * dff + k]; g2 += s * s; }
      for (let n = 0; n < N; n++) for (let k = 0; k < dff; k++) { if (z[n * dff + k] <= 0) continue; let s = 0; for (let i = 0; i < d; i++) s += G[n * d + i] * w2[i * dff + k]; da[n * dff + k] = s; }
      for (let k = 0; k < dff; k++) for (let i = 0; i < d; i++) { let s = 0; for (let n = 0; n < N; n++) s += da[n * dff + k] * u[n * d + i]; g1 += s * s; }
      for (let n = 0; n < N; n++) for (let i = 0; i < d; i++) { let s = 0; for (let k = 0; k < dff; k++) s += da[n * dff + k] * w1[k * d + i]; du[n * d + i] = s; }
      return { g2: sqrt(g2), g1: sqrt(g1), du };
    };
    const loss = (o) => { let s = 0; for (let n = 0; n < N; n++) for (let i = 0; i < d; i++) s += o[n * d + i] * rv[i]; return s / N; };
    const dOut = () => { const g = new Float64Array(N * d); for (let n = 0; n < N; n++) for (let i = 0; i < d; i++) g[n * d + i] = rv[i] / N; return g; };
    // pre-LN: h = h + relu(LN(h) W1ᵀ) W2ᵀ; keluaran LN(h)
    let h = X.slice(); const cache = [];
    for (let l = 0; l < L; l++) { const { y: u, sd } = LN(h), z = lin1(u, W1[l]), a = relu(z), f = lin2(a, W2[l]); cache.push({ u, sd, z, a }); const hn = new Float64Array(N * d); for (let q = 0; q < N * d; q++) hn[q] = h[q] + f[q]; h = hn; }
    const fin = LN(h), lossPre = loss(fin.y);
    let dh = LNb(dOut(), fin.y, fin.sd); const preG2 = new Array(L), preG1 = new Array(L);
    for (let l = L - 1; l >= 0; l--) { const C = cache[l], b = back(dh, C.a, C.z, C.u, W1[l], W2[l]); preG2[l] = b.g2; preG1[l] = b.g1; const dx = LNb(b.du, C.u, C.sd); const nd = new Float64Array(N * d); for (let q = 0; q < N * d; q++) nd[q] = dh[q] + dx[q]; dh = nd; }
    // post-LN: h = LN(h + relu(h W1ᵀ) W2ᵀ); keluaran h
    h = X.slice(); const cp = [];
    for (let l = 0; l < L; l++) { const z = lin1(h, W1[l]), a = relu(z), f = lin2(a, W2[l]), s = new Float64Array(N * d); for (let q = 0; q < N * d; q++) s[q] = h[q] + f[q]; const { y, sd } = LN(s); cp.push({ hin: h, z, a, y, sd }); h = y; }
    const lossPost = loss(h);
    dh = dOut(); const postG2 = new Array(L), postG1 = new Array(L);
    for (let l = L - 1; l >= 0; l--) { const C = cp[l], ds = LNb(dh, C.y, C.sd), b = back(ds, C.a, C.z, C.hin, W1[l], W2[l]); postG2[l] = b.g2; postG1[l] = b.g1; const nd = new Float64Array(N * d); for (let q = 0; q < N * d; q++) nd[q] = ds[q] + b.du[q]; dh = nd; }
    return { pre: { loss: lossPre, gW2: preG2, gW1: preG1 }, post: { loss: lossPost, gW2: postG2, gW1: postG1 } };
  }
  VAI.lab('lab-norm', (el) => {
    const { c, r } = kit(el); let A = null, B = null; const cache = new Map();
    const pv = Plot.mount(r('vec'), ({ ctx, w, theme }) => {
      if (!A) return;
      const narrow = w < 560, half = narrow ? w : (w - 20) / 2, ph = 150, top = 26;
      const panelBars = (ox, oy, pw, title, series, ymax, legend) => {
        Plot.text(ctx, title, ox + 8, oy + 16, { theme, size: 12, weight: 650, color: theme.ink2 });
        const a = { x0: ox + 40, x1: ox + pw - 8, y0: oy + top + (legend ? 16 : 0), y1: oy + top + ph }, mid = (a.y0 + a.y1) / 2, sy = (v) => mid - (v / ymax) * ((a.y1 - a.y0) / 2);
        ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0, mid + 0.5); ctx.lineTo(a.x1, mid + 0.5); ctx.stroke();
        Plot.text(ctx, fv(ymax, 2), a.x0 - 4, a.y0 + 8, { theme, size: 10.5, align: 'right', mono: true }); Plot.text(ctx, '0', a.x0 - 4, mid + 4, { theme, size: 10.5, align: 'right', mono: true }); Plot.text(ctx, '−' + fv(ymax, 2), a.x0 - 4, a.y1, { theme, size: 10.5, align: 'right', mono: true });
        const n = 4, gw = (a.x1 - a.x0) / n, k = series.length, bw = (gw * 0.78) / k;
        for (let i = 0; i < n; i++) {
          series.forEach((s, j) => { const val = s.v[i]; if (!Number.isFinite(val)) return; const x = a.x0 + i * gw + gw * 0.11 + j * bw, y = sy(Math.max(-ymax, Math.min(ymax, val))); ctx.fillStyle = s.color; ctx.globalAlpha = 0.88; ctx.fillRect(x, Math.min(y, mid), bw - 2, Math.abs(y - mid)); ctx.globalAlpha = 1; });
          Plot.text(ctx, `x${'₁₂₃₄'[i]}`, a.x0 + i * gw + gw / 2, a.y1 + 14, { theme, size: 11, align: 'center', mono: true });
        }
        if (legend) Plot.legend(ctx, series.map((s) => ({ label: s.label, color: s.color, mark: 'box' })), a.x0, oy + top + 6, theme);
      };
      const xm = Math.max(1, ...A.x.map((v) => abs(v)));
      panelBars(0, 0, half, 'input x', [{ v: A.x, color: theme.cyan, label: 'x' }], xm * 1.08, false);
      const nm = Math.max(1.6, ...A.ln.concat(A.rms).filter(Number.isFinite).map((v) => abs(v)) ) * 1.08;
      panelBars(narrow ? 0 : half + 20, narrow ? ph + top + 34 : 0, half, 'keluaran norm', [{ v: A.ln, color: theme.violet, label: 'LayerNorm' }, { v: A.rms, color: theme.green, label: 'RMSNorm' }], nm, true);
    }, { height: 216 });
    const pg = Plot.mount(r('grad'), ({ ctx, w, h, theme }) => {
      if (!B) return;
      const L = B.pre.gW2.length, ymax = Math.max(...B.pre.gW2, ...B.post.gW2) * 1.1;
      const narrowG = w < 520, a = Plot.area(w, h, { l: 46, r: 12, t: narrowG ? 44 : 30, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.5, L + 0.5], y: [0, ymax], xticks: L <= 12 ? Array.from({ length: L }, (_, i) => i + 1) : [1, ...Array.from({ length: floor(L / 6) }, (_, i) => (i + 1) * 6)], theme, xlabel: 'lapis (1 = dekat input, L = dekat keluaran)', ylabel: '‖∂L/∂W₂‖' });
      const bw = Math.max(1.5, (a.w / L) * 0.36);
      for (let l = 0; l < L; l++) { const x = sx(l + 1); ctx.fillStyle = theme.cyan; ctx.globalAlpha = 0.9; ctx.fillRect(x - bw - 0.5, sy(B.pre.gW2[l]), bw, a.y1 - sy(B.pre.gW2[l])); ctx.fillStyle = theme.orange; ctx.fillRect(x + 0.5, sy(B.post.gW2[l]), bw, a.y1 - sy(B.post.gW2[l])); ctx.globalAlpha = 1; }
      Plot.legend(ctx, [{ label: 'pre-LN', color: theme.cyan, mark: 'box' }, { label: 'post-LN', color: theme.orange, mark: 'box' }], a.x0 + 6, 18, theme);
      Plot.text(ctx, 'simulasi mainan, bukan training', narrowG ? a.x0 + 6 : a.x1, narrowG ? 34 : 18, { theme, size: 11, align: narrowG ? 'left' : 'right', color: theme.muted });
    }, { height: 250 });
    const compute = () => {
      const x = [0, 1, 2, 3].map((k) => +c('x' + k).value), eps = +c('eps').value;
      A = { x, ...normVec(x, eps), eps };
      const seed = +c('seed').value, L = +c('L').value, d = +c('d').value, key = `${seed}|${L}|${d}`;
      if (!cache.has(key)) cache.set(key, gradSim(seed, d, 2 * d, 8, L));
      B = cache.get(key);
      pv.setHeight(pv.w < 560 ? 2 * (150 + 26) + 48 : 216); pg.redraw();
      const und = !A.ln.every(Number.isFinite) || !A.rms.every(Number.isFinite);
      const lnTxt = A.ln.every(Number.isFinite) ? '[' + A.ln.map((v) => fx(v, 3)).join('; ') + ']' : 'tak terdefinisi (σ = 0, ε = 0)';
      const rmTxt = A.rms.every(Number.isFinite) ? '[' + A.rms.map((v) => fx(v, 3)).join('; ') + ']' : 'tak terdefinisi (x = 0, ε = 0)';
      const lnO = A.ln.every(Number.isFinite) ? A.ln : [0, 0, 0, 0], rmO = A.rms.every(Number.isFinite) ? A.rms : [0, 0, 0, 0];
      const pre1 = B.pre.gW2[0], preL = B.pre.gW2[L - 1], po1 = B.post.gW2[0], poL = B.post.gW2[L - 1];
      r('out').innerHTML = stat(lnTxt, 'LayerNorm(x)', und ? 'bad' : '') + stat(rmTxt, 'RMSNorm(x)') +
        stat(`${fx(A.mu, 3)} · ${fx(A.va, 3)}`, 'input: rata-rata · varians') + stat(`${fx(lnO.reduce((s, v) => s + v, 0) / 4, 3)} · ${fx(lnO.reduce((s, v) => s + v * v, 0) / 4, 6)}`, 'LN: rata-rata · rata-rata kuadrat', 'cyan') + stat(fx(rmO.reduce((s, v) => s + v * v, 0) / 4, 6), 'RMS: rata-rata kuadrat') +
        stat(`${fx(pre1, 2)} → ${fx(preL, 2)} (${fx(preL / pre1, 2)}×)`, `pre-LN ‖∂W₂‖ lapis 1 → ${L}`, 'cyan') + stat(`${fx(po1, 2)} → ${fx(poL, 2)} (${fx(poL / po1, 2)}×)`, `post-LN ‖∂W₂‖ lapis 1 → ${L}`, 'acc') + stat(`${fx(B.pre.loss, 4)} · ${fx(B.post.loss, 4)}`, 'loss pre · post');
    };
    const setX = (arr) => { arr.forEach((val, k) => { c('x' + k).value = Math.max(-50, Math.min(50, val)); }); VAI.refreshControls(el); compute(); };
    c('kali').addEventListener('click', () => setX([0, 1, 2, 3].map((k) => +c('x' + k).value * 10)));
    c('geser').addEventListener('click', () => setX([0, 1, 2, 3].map((k) => +c('x' + k).value + 10)));
    c('konst').addEventListener('click', () => setX([3, 3, 3, 3]));
    c('awal').addEventListener('click', () => setX([1, 2, 3, 4]));
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 3 — GELU vs SwiGLU: kurva aktivasi, permukaan gerbang, kalkulator kesetaraan
     ===================================================================== */
  /** erf: deret Taylor (|x| ≤ 3,5) atau asimtotik; cukup untuk 1e-12 di rentang lab */
  const erf = (x) => { const s = x < 0 ? -1 : 1, a = abs(x); if (a > 3.5) { let t = 1, sum = 1; for (let k = 1; k < 8; k++) { t *= -(2 * k - 1) / (2 * a * a); sum += t; } return s * (1 - (exp(-a * a) / (a * sqrt(PI))) * sum); } let term = a, sum = a, n = 0; while (abs(term) > 1e-17 * abs(sum) && n < 200) { n++; term *= (-a * a) / n; sum += term / (2 * n + 1); } return (s * 2 * sum) / sqrt(PI); };
  const gelu = (z) => 0.5 * z * (1 + erf(z / Math.SQRT2));
  const geluT = (z) => 0.5 * z * (1 + tanh(sqrt(2 / PI) * (z + 0.044715 * z * z * z)));
  const silu = (z) => z / (1 + exp(-z));
  const relu = (z) => (z > 0 ? z : 0);
  const golden = (f, a, b) => { const g = (sqrt(5) - 1) / 2; let c1 = b - g * (b - a), c2 = a + g * (b - a); for (let i = 0; i < 120; i++) { if (f(c1) < f(c2)) b = c2; else a = c1; c1 = b - g * (b - a); c2 = a + g * (b - a); } const x = (a + b) / 2; return [x, f(x)]; };
  const MIN_GELU = golden(gelu, -2, 0), MIN_SILU = golden(silu, -3, 0);
  const equiv = (d, m) => { const s = (8 * d) / 3, dff = swigluDff(d, m), r4 = 8 * d * d, sw = 3 * d * dff; return { s, dff, r4, sw, diff: sw / r4 - 1 }; };
  VAI.lab('lab-swiglu', (el) => {
    const { c, r } = kit(el); let st = null, pick = [3, 3];
    const pc = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 36, r: 10, t: 44, b: 40 }), { sx, sy } = Plot.axes(ctx, a, { x: [-4, 4], y: [-0.6, 4.1], theme, xlabel: 'z' });
      const xs = Array.from({ length: 321 }, (_, i) => -4 + i * 0.025);
      const S = [{ f: relu, color: theme.muted, label: 'ReLU', dash: [4, 3] }, { f: gelu, color: theme.violet, label: 'GELU' }, { f: geluT, color: theme.yellow, label: 'GELU tanh', dash: [2, 3] }, { f: silu, color: theme.green, label: 'SiLU' }];
      S.forEach((s) => Plot.line(ctx, xs, xs.map(s.f), sx, sy, { color: s.color, width: 2, dash: s.dash, clip: a }));
      Plot.vline(ctx, a, sx(st.z), theme.accent, [3, 3]);
      [[MIN_GELU, theme.violet], [MIN_SILU, theme.green]].forEach(([[mx, my], col]) => Plot.dot(ctx, sx(mx), sy(my), 4, col, theme.bg));
      const rows = Plot.legendRows(ctx, S.map((s) => ({ label: s.label, color: s.color, dash: s.dash })), w - 20, theme);
      rows.forEach((row, i) => Plot.legend(ctx, row, 12, 16 + i * 16, theme));
    }, { height: 280 });
    const pgt = Plot.mount(r('gate'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 40, r: 12, t: 30, b: 40 }), { sx, sy } = Plot.axes(ctx, a, { x: [-4, 4], y: [-4, 4], theme, xlabel: 'a (gerbang)', ylabel: 'b (nilai)' });
      const g = st.gate === 'gelu' ? gelu : silu, M = 16;
      // skala warna akar bertanda: nilai negatif kecil (kuadran kiri atas) tetap terlihat
      Plot.field(ctx, a, (x, y) => { const v = g(x) * y; return Math.sign(v) * sqrt(abs(v) / M); }, { x: [-4, 4], y: [-4, 4], res: 72, cmap: 'diverge', vmin: -1, vmax: 1, alpha: 0.9 });
      ctx.save(); ctx.strokeStyle = theme.ink; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(sx(0), a.y0); ctx.lineTo(sx(0), a.y1); ctx.moveTo(a.x0, sy(0)); ctx.lineTo(a.x1, sy(0)); ctx.stroke(); ctx.restore();
      Plot.dot(ctx, sx(pick[0]), sy(pick[1]), 5, theme.accent, theme.bg);
      Plot.text(ctx, Plot.fitText(ctx, [`${st.gate === 'gelu' ? 'GELU' : 'SiLU'}(a)·b · nol di a = 0 dan b = 0 · warna: akar bertanda`, `${st.gate === 'gelu' ? 'GELU' : 'SiLU'}(a)·b · nol di a = 0, b = 0`], w - a.x0 - 8, { theme, size: 11.5, weight: 650 }), a.x0 + 4, 18, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      pgt._a = a; pgt._sx = sx; pgt._sy = sy;
    }, { height: 280 });
    r('gate').addEventListener('click', (e) => { const a = pgt._a; if (!a) return; const { x, y } = pgt.pos(e); if (x < a.x0 || x > a.x1 || y < a.y0 || y > a.y1) return; pick = [-4 + ((x - a.x0) / a.w) * 8, 4 - ((y - a.y0) / a.h) * 8].map((v) => round(v * 20) / 20); compute(); });
    const calc = () => {
      const d = Math.max(1, floor(+c('d').value || 1)), m = +c('mult').value, q = equiv(d, m);
      r('calc').innerHTML = `<table class="m12-tbl"><tr><td>8d/3</td><td class="r">${fv(q.s, 2)}</td></tr><tr><td>d_ff (aturan llama2.c)</td><td class="r">${int(q.dff)}</td></tr><tr><td>FFN rasio 4: 8d²</td><td class="r">${int(q.r4)}</td></tr><tr><td>SwiGLU: 3·d·d_ff</td><td class="r">${int(q.sw)}</td></tr><tr class="tot"><td>selisih</td><td class="r">${q.diff >= 0 ? '+' : '−'}${fx(abs(q.diff) * 100, 2)}%</td></tr></table>`;
      return q;
    };
    const compute = () => {
      st = { z: +c('z').value, gate: segVal(c('gate')) || 'silu' };
      pc.redraw(); pgt.redraw(); const q = calc(), z = st.z, g = st.gate === 'gelu' ? gelu : silu;
      r('out').innerHTML = stat(fx(gelu(z), 4), `GELU(${fx(z, 2)})`) + stat(fx(geluT(z), 4), 'GELU tanh') + stat(fx(silu(z), 4), 'SiLU', 'good') + stat(fx(relu(z), 2), 'ReLU') +
        stat(fx(g(pick[0]) * pick[1], 3), `${st.gate === 'gelu' ? 'GELU' : 'SiLU'}(${fx(pick[0], 2)})·${fx(pick[1], 2)}`, 'acc') + stat(int(q.dff), `d_ff untuk d ${int(+c('d').value)}`, 'cyan');
    };
    const preset = (d, m) => { c('d').value = d; c('mult').value = String(m); compute(); };
    c('p1').addEventListener('click', () => preset(64, 4)); c('p2').addEventListener('click', () => preset(576, 64)); c('p3').addEventListener('click', () => preset(768, 256)); c('p4').addEventListener('click', () => preset(4096, 256));
    el.addEventListener('input', VAI.debounce(compute, 20));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 4 — FFN sebagai Memori: 24 neuron stories260K (praterhitung) + aktivasi dan value dihitung live
     Data FFN: code/statistik_neuron_ffn.py, korpus260k (300 cerita, 59.423 posisi), 25 Des 2026.
     N[i] = [lapis, neuron, agree10, maks, token pemicu berbeda di 50 teratas, 8 konteks [kiri, token, berikutnya, aktivasi], 8 value ↑, 5 value ↓]
     A[l] = agree10 × 50 untuk 172 neuron lapis l
     ===================================================================== */
  const FFN = {"N":[[0,132,1,2.747,1,[[" his friend, a dog, f","ou","nd",2.747],["an study! I f","ou","nd",2.737],["Look, Tim! I f","ou","nd",2.723],[" Amy said, \"I f","ou","nd",2.719],[". One day, Amy f","ou","nd",2.718],["ath. One day, he f","ou","nd",2.716],[" the bittle bow fan f","ou","nd",2.715],[" it close, I f","ou","nd",2.713]],[["ou",3.075],["9",1.724],["se",1.545],["nd",1.481],[" upon",1.413],["’",1.312],[" you",1.304],["'",1.232]],[["en",-0.471],["ce",-0.413],["ked",-0.344],[" S",-0.342],[" li",-0.34]]],[0,66,0.98,1.684,2,[[" candy every day."," Once"," upon",1.684],[" One day,"," upon"," a",1.51],[""," Once"," upon",1.433],[" One"," upon"," a",1.378],[""," upon"," a",1.373],[" Once"," upon"," a",1.156],["andy every day. Once"," upon"," a",0.992],[" was a nosy cat"," named"," T",0.801]],[[" Once",2.488],[" One",2.061],["\n<s>\n",1.873],[" named",1.608],[" she",1.478],[" upon",1.467],[" Lily",1.464],[" S",1.442]],[["or",-1.17],["z",-0.972],["ve",-0.738],["ke",-0.735],["R",-0.676]]],[0,79,0.96,4.281,1,[["bbit named Spot and"," S","p",4.281],[" They were looking for"," S","ar",4.226],[" a strong dog named"," S","p",4.142],[", there was a bird named"," S","u",4.132],[" day, in a dever named"," S","p",4.102],[", a boy named Timmy and"," S","am",4.042],[", a rabbit named"," S","p",4.009],[" a blue cat named"," S","am",4.006]],[[" S",1.784],["S",1.535],["N",1.476],["am",1.413],["u",1.357],["o",1.288],["om",1.257],["p",1.177]],[["<0xA5>",-1.534],["<0xE8>",-1.534],["<0xB9>",-1.533],["<0xB1>",-1.532],["<0xA4>",-1.531]]],[0,157,0.9,1.497,1,[["ong. The tiger st","ar","t",1.497],["og, so she hid st","ar","t",1.475],["The dragon st","ar","t",1.473],["n and the shadow st","ar","t",1.473],["d, the light st","ar","t",1.469],["ome, Timmy and Tom st","ar","t",1.466],[" day, a big rain st","ar","t",1.465],[" big ball. The ball st","ar","t",1.464]],[["her",1.182],["t",1.173],["ily",1.049],[" They",1.001],[" He",0.981],["end",0.946],[" She",0.907],["er",0.884]],[["C",-0.925],["D",-0.875],["J",-0.853],["ke",-0.734],["very",-0.724]]],[0,140,0.84,3.394,1,[[" Tom saw a big bird"," named"," Tim",3.394],[" best friend, the bird"," named"," T",2.991],["nd and saw a little bird"," named"," B",2.866],[" Lily met a birdy"," named"," M",2.834],["anized person"," named"," B",2.824],["\nTim saw a boy"," named"," Tim",2.778],[", a squirrel"," named"," Lily",2.765],[" and saw a small cat"," named"," ",2.747]],[[" named",2.136],[" upon",1.278],[" ",1.216],[" S",1.172],[" B",1.161],[" M",1.115],[" was",1.098],[" Timmy",1.054]],[["U",-1.098],["é",-0.777],["et",-0.7],["<0xE4>",-0.658],["<0xB5>",-0.657]]],[1,23,0.94,2.459,3,[["im. Then, a big s","q","u",2.459],["out. Lily cried and ","q","u",2.425],[" Tom's friend, a s","q","u",2.392],[" store. She saw a s","q","u",2.386],[". \"I found the s","q","u",2.368],[" on her nap and the s","q","u",2.364],["ezed.\nThe s","q","u",2.358],[" TV?\"\nThe ","q","u",2.328]],[["id",1.875],["“",1.766],["ith",1.412],["ay",1.288],["ed",1.195],["”",1.171],["ked",1.151],["k",1.15]],[["ll",-1.603],[" g",-0.816],[" l",-0.815],["t",-0.773],[" c",-0.758]]],[1,22,0.86,2.989,5,[["No, Tim! to wor","r","y",2.989],["o, let's wor","r","y",2.832],[", \"Don't wor","r","y",2.828],["ily, don't wor","r","y",2.801],[" I didn't wor","r","y",2.776],["ly. \n\"He","ll","o",2.448],[" see her. \"He","ll","o",2.428],[" big box. \"He","ll","o",2.4]],[["n",1.361],["un",1.229],["ing",0.991],["m",0.944],["very",0.881],["o",0.819],["y",0.647],["itt",0.646]],[["R",-0.891],["Z",-0.799],["G",-0.783],["’",-0.677],[" for",-0.636]]],[1,41,0.88,3.782,4,[[" the sun was very herth","ou","r",3.782],[" fruit is so th","ou","g",3.409],[" put on his ball and th","ou","g",3.394],["her potato. She th","ou","g",3.39],[" big leaf. She th","ou","g",3.388],[" to catch it. They th","ou","g",3.382],[" on the ocean in and th","ou","g",3.377],[" feel like he th","ou","g",3.373]],[["ay",1.114],["is",1.073],["nd",1.018],["id",0.982],["O",0.95],["ve",0.943],["an",0.943],["g",0.909]],[["<0x98>",-0.941],["<0xE7>",-0.938],["<0xB1>",-0.937],["<0x82>",-0.937],["<0xBA>",-0.936]]],[1,162,0.74,2.475,2,[[", don't! I p","oo","l",2.475],["ce, behind a c","oo","k",2.467],["uge ball. The c","oo","l",2.408],[" she decided to c","oo","k",2.352],["ose to be even c","oo","l",2.341],["k and he so over the c","oo","k",2.341],["un. He had many c","oo","l",2.338],[" mom and to pay for the c","oo","k",2.334]],[["ked",1.146],["ri",0.978],["k",0.933],["s",0.878],["ould",0.807],["r",0.799],["an",0.765],["ent",0.726]],[["1",-1.355],["itt",-1.267],["2",-1.245],["\n<s>\n",-1.201],["it",-1.125]]],[1,114,0.72,2.415,14,[["side, Fred","d","y",2.415],["eddy saw Fred","d","y",2.393],[" he asked Fred","d","y",2.372],[" the cat. Fred","d","y",2.341],[". One day, Fred","d","y",2.28],["ake it carefu","ll","y",2.246],["edie. Fred","d","y",2.233],["my put carefu","ll","y",2.14]],[["i",1.629],["y",1.481],["her",1.442],["or",1.359],["ay",1.355],["ut",1.292],["ou",1.268],["ime",1.242]],[["”",-0.881],[" happ",-0.778],["ver",-0.691],["+",-0.653],["p",-0.643]]],[2,121,0.96,3.098,1,[[" a ball helped M","a","x",3.098],["x said, \"No, M","a","x",3.021],[" with the game, and M","a","x",2.992],["at means?\" M","a","x",2.918],["rik looked at M","a","x",2.893],[" dog saw the dog, M","a","x",2.875],[" much fun!\" M","a","x",2.855],["ice. She asked M","a","x",2.843]],[["ver",1.191],["’",1.13],["3",0.988],["x",0.926],["+",0.911],["“",0.875],[" O",0.812],["ily",0.723]],[["ing",-1.928],["ou",-1.546],["oo",-1.398],["an",-1.343],[" happy",-1.103]]],[2,16,0.9,6.131,3,[["le with money. H","er"," mom",6.131],[" suncines. H","er"," p",6.043],[" of carrots. H","er"," mom",5.9],["ar for a walk. H","er"," mom",5.889],["ece of water. H","er"," mom",5.877],["out for dinner. H","er"," mom",5.71],[" own little door. H","er"," nam",5.615],[" with her owner. H","er"," f",5.584]],[[" mom",1.664],[" her",1.479],[" c",1.405],[" p",1.396],[" friend",1.359],[" ne",1.294],[" t",1.271],[" do",1.223]],[["4",-1.831],["<0xE0>",-1.831],["o",-1.831],["<0xFC>",-1.831],["Y",-1.831]]],[2,171,0.84,5.546,4,[["\nTim and his friends s","at"," in",5.546],[" to everyone. They s","at"," d",5.428],[" Ben nod. They s","at"," u",5.405],[" the evening. She s","at"," on",5.37],[" truck. Tom s","at"," on",5.34],["After that, they s","at"," a",5.292],[" please?\" Tim to","o","k",5.188],[" to the jar. He s","at"," on",5.176]],[[".",1.179],[" with",1.023],[" a",1.017],[" on",1.011],["k",0.922],["ing",0.92],[" for",0.899],[" very",0.888]],[["Q",-0.951],["H",-0.947],["M",-0.882],["very",-0.839],["P",-0.804]]],[2,10,0.74,3.941,3,[[" moves. Lily was sa","d"," be",3.941],["all. Lily felt sa","d"," that",3.909],[" her trick. She was sa","d"," and",3.904],["ried and felt sa","d",".",3.904],["\nBut Spot was sa","d",",",3.886],[" friend, Tom. Tim was sa","d"," and",3.868],["\" Mom felt sa","d",".",3.839],["\" Sam felt sa","d"," be",3.82]],[[" that",1.23],[" and",1.134],[" for",1.086],["u",1.077],[" friend",1.008],[" on",0.973],[".",0.966],[" a",0.941]],[["1",-1.672],["Z",-1.468],["2",-1.443],["z",-1.315],["<0xF0>",-1.276]]],[2,160,0.7,5.962,9,[[" and my fish wil","l"," be",5.962],["y hands so you wil","l"," be",5.792],["ut maybe I wil","l"," be",5.227],[" worry. I wil","l"," he",5.156],[", \"No, I wil","l"," he",5.076],["ar said, \"He wil","l"," t",5.013],["re and said, \"I wil","l"," ",4.925],["erly but she could n","ot"," f",4.692]],[[" f",1.531],[" play",1.502],[" be",1.472],[" l",1.469],[" g",1.365],[" c",1.353],[" st",1.313],[" s",1.303]],[["ith",-2.414],["O",-2.055],["V",-2.04],["Q",-1.967],["“",-1.944]]],[3,73,1,12.037,3,[[" one.\" \n\"O","k","ay",12.037],[", but Tom said, \"O","k","ay",11.87],[" \nLily said, \"O","k","ay",11.815],["miled and said, \"O","k","ay",11.357],["ack. is not o","k","ay",7.237],["lt. He said she was o","k","ay",6.896],[" honey would be o","k","ay",6.844],[".\n\"It's o","k","ay",6.817]],[["a",1.134],["ay",1.074],[" up",0.961],["ith",0.942],["b",0.874],["out",0.848],[" n",0.781],["\n<s>\n",0.753]],[["ve",-1.005],["q",-0.961],["ke",-0.89],["ime",-0.785],["end",-0.763]]],[3,75,1,9.888,5,[[" was getting bro","k","en",9.888],[" feeling bro","k","en",9.87],["oise. The bro","k","en",9.781],["h ate the bro","k","en",9.609],[" he had lost her bro","k","en",9.572],["ause it was bro","k","en",9.518],["pened it, bro","k","en",9.374],[" very cute and bro","k","en",9.371]],[["en",1.975],["ily",1.195],["in",1.18],["ld",0.911],["ve",0.904],["ent",0.845],["il",0.814],["ut",0.782]],[["nt",-1.527],["ri",-1.453],["r",-1.413],[" nam",-1.277],["it",-1.114]]],[3,133,1,12.271,3,[["But then, brig","h","t",12.271],["s might brig","h","t",10.959],[" The park was brig","h","t",10.886],[". She was by rig","h","t",9.714],[" them. He broug","h","t",9.553],[" a car. He boug","h","t",9.363],[" needle. He boug","h","t",9.217],["ily and her mom broug","h","t",9.016]],[["t",1.518],["n",1.007],["f",0.88],["ver",0.877],["ck",0.849],["at",0.846],["ad",0.826],["g",0.798]],[[" \"",-1.368],["“",-1.284],[" up",-1.129],["‘",-1.103],["itt",-1.031]]],[3,14,0.98,9.387,10,[["n, Lily remem","b","er",9.387],[" Sue remem","b","er",8.784],[" Lily, you remem","b","er",8.601],["ad. He remem","b","er",8.466],[" tree remem","b","er",8.228],[" She had never liked to ","ent","r",7.711],[", Joe and J","ent","y",7.426],["ked home, Lily wo","nd","er",6.895]],[["et",1.156],["er",1.151],["ime",0.984],["le",0.949],["y",0.942],["h",0.847],["r",0.786],["is",0.728]],[["Y",-1.469],["N",-1.241],["O",-1.215],["9",-1.076],["I",-1.044]]],[3,71,0.98,4.889,9,[[" saw something dis","g","u",4.889],[". They see pic","t","u",4.665],[" down. The pic","t","u",4.446],[" a cube on the o","ce","an",4.295],[" Tim. Tim had a pic","t","u",4.258],[" could make pic","t","u",4.234],["ed to cut the pic","t","u",4.177],[" at the mosqu","it","o",4.153]],[["an",1.454],["o",1.327],["p",1.25],["ut",1.218],["ad",1.204],["all",1.143],["u",1.093],["ou",0.978]],[["z",-1.28],[" h",-0.975],["W",-0.972],["G",-0.835],["Z",-0.817]]],[4,53,1,7.595,6,[[" made a beauti","f","u",7.595],[" could make pic","t","u",7.502],["g and saw a beauti","f","u",7.459],[" with many beauti","f","u",7.432],[" found a beauti","f","u",7.384],[", it's beauti","f","u",7.269],[", there was a beauti","f","u",7.181],[" that they were grace","f","u",7.077]],[["u",1.14],["$",0.634],["z",0.604],["id",0.593],[" be",0.531],["ig",0.475],[" pl",0.429],["es",0.382]],[["a",-1.624],[" up",-1.596],["ith",-1.586],["“",-1.415],["en",-1.409]]],[4,98,1,13.61,4,[[" would run and ju","m","p",13.61],["rownie ju","m","p",13.545],[" and couldn't ke","e","p",13.541],["all hat. He ju","m","p",13.129],[". Timmy loved to ju","m","p",13.022],[" rabbit ju","m","p",12.94],[" her it was too ind","e","p",12.855],["ht the bear ju","m","p",12.737]],[["p",2.078],["re",1.403],["ed",1.249],["pp",1.198],["er",1.154],["ld",1.145],["v",1.116],["b",0.945]],[["nt",-0.942],["T",-0.893],["ay",-0.877],["her",-0.839],["<0xEF>",-0.778]]],[4,16,0.98,7.623,1,[[". She liked to play out","s","id",7.623],["y named Tom went out","s","id",7.442],["ackyard. In","s","id",7.217],[", Max went out","s","id",6.944],[" Timmy loved to go out","s","id",6.936],["side. \nIn","s","id",6.715],[". She loved playing out","s","id",6.699],["augh and play out","s","id",6.277]],[["9",1.29],["id",1.251],["<0x81>",1.198],["<0xB7>",1.197],["<0xB0>",1.195],["<0xA3>",1.195],["<0x8D>",1.195],["<0x96>",1.194]],[["s",-1.272],["ot",-1.229],["a",-1.107],["ar",-1.025],[" lo",-1.004]]],[4,97,0.98,5.866,9,[[" best felt lon","e","l",5.866],[" a time, there was a lon","e","l",5.654],["ed and started to st","il","l",5.461],[" to show her anim","a","l",5.134],["e snacks, st","il","l",5.121],["abbit, anim","a","l",5.088],[" \"We like anim","a","l",4.936],["ocolate, st","il","l",4.902]],[["l",2.318],["r",1.63],["“",1.587],["et",1.25],["all",1.016],["”",0.977],["ould",0.932],["b",0.915]],[["Q",-1.726],[" ne",-1.103],[" y",-1.101],["P",-1.088],["U",-1.078]]]],"A":[[0,3,1,0,16,13,0,12,0,0,0,4,0,4,20,0,3,5,0,5,0,6,0,1,1,0,27,0,0,0,0,1,0,21,0,3,0,0,6,1,0,0,4,7,0,0,0,20,18,0,0,0,0,0,0,0,0,33,0,0,0,5,0,0,0,18,49,0,0,0,0,0,0,0,0,0,0,1,1,48,0,33,0,3,21,1,8,1,25,0,0,0,16,13,0,25,0,1,3,17,0,20,1,0,5,0,2,1,36,0,0,7,7,5,31,0,37,0,0,20,6,11,2,19,0,0,1,18,0,0,0,9,50,3,0,23,0,2,0,0,42,2,0,1,0,0,0,13,1,18,36,0,15,0,2,0,1,45,0,7,0,21,0,10,34,30,0,0,0,0,5,0],[15,0,0,5,0,10,0,0,0,5,2,0,3,17,26,35,14,4,3,0,0,1,43,47,0,3,0,0,0,0,0,10,3,0,0,0,0,6,22,0,2,44,0,9,4,4,1,4,6,8,1,5,7,0,0,13,20,0,0,3,28,24,0,4,0,0,22,24,8,0,2,0,0,0,2,7,0,0,3,2,0,1,0,4,6,0,3,29,3,0,10,0,0,3,0,3,0,2,1,0,0,0,0,0,4,6,0,0,1,0,11,0,0,3,36,23,16,15,14,5,0,0,9,2,1,4,5,15,1,0,11,0,0,2,11,2,2,0,0,0,1,8,15,0,1,19,6,11,0,0,3,7,29,0,0,9,15,12,3,28,1,22,37,6,0,8,3,11,10,9,0,0],[18,4,0,0,0,1,0,0,20,5,37,0,30,0,2,0,45,0,4,0,16,11,7,12,0,5,10,0,1,0,30,5,2,7,0,1,3,4,0,0,20,0,13,3,12,2,2,30,1,0,1,0,8,4,0,14,0,0,1,6,0,1,0,0,0,0,8,8,1,5,0,0,12,3,0,0,21,31,0,0,7,0,0,0,1,9,2,10,0,2,0,33,0,5,6,3,0,0,4,1,1,10,1,0,10,0,3,0,28,18,5,0,8,17,1,0,11,2,2,18,14,48,2,22,6,0,0,0,34,11,13,0,4,17,1,0,21,0,0,10,0,8,0,6,20,0,1,4,0,0,15,19,4,25,17,0,3,8,1,0,35,16,2,0,7,1,0,20,0,14,31,42],[28,10,14,0,0,1,5,8,26,19,31,42,6,46,49,6,21,19,11,1,7,2,3,0,35,11,6,12,3,9,0,12,0,48,2,25,12,0,21,7,3,8,7,39,8,23,1,3,2,1,1,13,1,26,23,37,22,0,16,19,14,4,2,1,0,19,0,0,7,4,1,49,0,50,4,50,1,1,1,1,5,2,6,18,2,7,9,1,10,4,0,0,28,42,39,0,17,0,4,10,0,22,9,0,2,2,14,22,0,5,47,1,14,0,5,12,30,48,4,23,33,0,7,22,0,0,16,9,7,3,17,0,0,50,4,12,4,26,2,13,1,20,0,0,0,13,7,6,0,29,16,16,1,2,1,38,0,0,0,22,11,0,49,15,0,3,0,3,8,0,3,23],[0,16,33,1,7,0,0,14,19,1,4,23,14,18,0,46,49,1,1,8,8,3,10,1,0,12,28,5,13,11,6,17,0,2,20,10,7,1,37,0,20,17,47,4,12,14,34,32,36,39,0,12,1,50,13,26,0,45,23,13,4,40,7,36,1,33,0,1,7,0,31,7,16,31,12,5,17,2,4,9,38,0,12,26,12,15,3,12,0,8,4,12,26,45,26,0,33,49,50,0,2,25,5,1,20,31,7,29,1,48,21,39,0,21,7,30,34,32,20,0,49,14,2,0,15,2,1,13,2,0,0,0,10,3,1,0,0,6,29,8,26,22,0,0,49,3,1,23,0,20,44,19,37,0,3,2,10,4,0,0,5,0,9,8,17,0,3,0,41,12,6,15]],"med":[0,0.04,0.04,0.12,0.19],"dist":[2,4.5,7,8,9],"median":0.06,"mean":0.1819,"p90":0.58,"pos":59423};
  /** proyeksi value neuron j lapis l ke vocabulary: E · (g_final ⊙ w2[:, j]) */
  function valueLogits(m, l, j) {
    const d = m.cfg.dim, H = m.cfg.hidden, V = m.cfg.V, w2 = m.layer(l).w2.data, g = m.W.rmsFinal, E = m.W.cls, col = new Float64Array(d), out = new Float64Array(V);
    for (let i = 0; i < d; i++) col[i] = g[i] * w2[i * H + j];
    for (let t = 0; t < V; t++) { let s = 0; for (let i = 0; i < d; i++) s += E[t * d + i] * col[i]; out[t] = s; }
    return out;
  }
  const tokDisplay = (m, id) => { const s = m.tok.vocab[id], b = /^<0x([0-9A-Fa-f]{2})>$/.exec(s); if (!b) return s; const v = parseInt(b[1], 16); return v === 10 ? '↵' : v >= 32 && v < 127 ? String.fromCharCode(v) : s; };
  /** aktivasi mlp_act (silu(w1·x̂)·(w3·x̂)) seluruh posisi untuk lapis l, neuron j */
  const actsOf = (res, l, j, H) => { const a = res.acts.mlp_act[l], n = res.n, o = new Float64Array(n); for (let p = 0; p < n; p++) o[p] = a[p * H + j]; return o; };
  VAI.lab('lab-ffn-memori', (el) => {
    const { c, r } = kit(el), m = model(), H = m.cfg.hidden;
    const sel = c('neuron');
    sel.innerHTML = [0, 1, 2, 3, 4].map((l) => `<optgroup label="Lapis ${l}">${FFN.N.map((n, i) => (n[0] === l ? `<option value="${i}">L${l} · n${n[1]} · agree10 ${fx(n[2], 2)}</option>` : '')).join('')}</optgroup>`).join('');
    sel.value = String(FFN.N.findIndex((n) => n[0] === 3 && n[1] === 14));
    let st = null;
    const tokP = Plot.mount(r('tok'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      // angka hanya untuk token yang aktivasinya berarti (≥ 25% maks korpus) agar label tidak bertumpuk
      const mx = Math.max(1e-6, st.nmax), toks = st.pieces.map((s, p) => { const a = st.act[p], pos = a >= 0, f = Math.min(1, abs(a) / mx), show = pos || st.neg, big = p > 0 && show && (abs(a) >= 0.25 * mx || p === st.pmax); return { text: p === 0 ? '<s>' : s, id: big ? fx(a, 1) : '', color: show && p > 0 ? rgba(pos ? theme.green : theme.red, 0.08 + 0.82 * f) : rgba(theme.muted, 0.1) }; });
      const res = Plot.tokens(ctx, toks, 8, 10, w - 16, { theme, showIds: true, size: 13, alpha: 1, active: st.pmax }), need = Math.max(60, Math.ceil(res.height) + 22);
      if (Math.abs(need - h) > 2) requestAnimationFrame(() => tokP.setHeight(need));
    }, { height: 90 });
    const valP = Plot.mount(r('val'), ({ ctx, w, theme }) => {
      if (!st) return;
      Plot.text(ctx, 'value: token didorong ↑ / ditekan ↓', 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const items = st.up.map(([t, v]) => ({ label: JSON.stringify(t).slice(1, -1).slice(0, 10), value: v, color: theme.accent })).concat(st.down.map(([t, v]) => ({ label: JSON.stringify(t).slice(1, -1).slice(0, 10), value: v, color: theme.cyan })));
      // nol di tengah area batang: positif ke kanan, negatif ke kiri; angka selalu di sisi seberang batang (tidak menimpa label token)
      const lw = 62, x0 = lw + 8, x1 = w - 8, mid = (x0 + x1) / 2, mp = Math.max(...items.map((it) => it.value)), mn = Math.max(...items.map((it) => -it.value)), sc = (mid - x0 - 2) / Math.max(mp, mn);
      items.forEach((it, i) => { const y = 26 + i * 17.5 + (i >= 8 ? 6 : 0), len = abs(it.value) * sc, posv = it.value >= 0; Plot.text(ctx, it.label, lw, y + 11, { theme, size: 11.5, mono: true, align: 'right', color: theme.ink2 }); ctx.fillStyle = it.color; ctx.globalAlpha = 0.85; ctx.fillRect(posv ? mid : mid - len, y + 2, Math.max(1, len), 12); ctx.globalAlpha = 1; Plot.text(ctx, fx(it.value, 2), posv ? mid - 4 : mid + 4, y + 12, { theme, size: 10.5, mono: true, align: posv ? 'right' : 'left', color: theme.muted }); });
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(mid + 0.5, 22); ctx.lineTo(mid + 0.5, 26 + 13 * 17.5 + 6); ctx.stroke();
    }, { height: 262 });
    const histP = Plot.mount(r('hist'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const narrow = w < 560, cols = narrow ? 3 : 5, rowsN = Math.ceil(5 / cols), pw = (w - 16) / cols, ph = (h - 30) / rowsN;
      Plot.text(ctx, Plot.fitText(ctx, [`agree10 seluruh 860 neuron (peluang acak 0,0195) · median ${fx(FFN.median, 2)}, rata-rata ${fx(FFN.mean, 2)}, persentil 90 ${fx(FFN.p90, 2)}`, `agree10 860 neuron · median ${fx(FFN.median, 2)} · acak 0,0195`, 'agree10 860 neuron'], w - 16, { theme, size: 11.5, weight: 650 }), 8, 15, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      for (let l = 0; l < 5; l++) {
        const ox = 8 + (l % cols) * pw, oy = 26 + floor(l / cols) * ph, a = { x0: ox + 26, x1: ox + pw - 8, y0: oy + 20, y1: oy + ph - 22 };
        const bins = new Array(10).fill(0); FFN.A[l].forEach((k) => { bins[Math.min(9, floor(k / 5))]++; });
        const bmax = Math.max(...bins), bw = (a.x1 - a.x0) / 10;
        Plot.text(ctx, narrow ? `L${l} · med ${fx(FFN.med[l], 2)}` : `lapis ${l} · median ${fx(FFN.med[l], 2)}`, ox + 4, oy + 12, { theme, size: narrow ? 10.5 : 11, color: theme.ink2 });
        bins.forEach((b, k) => { const hh = (b / bmax) * (a.y1 - a.y0); ctx.fillStyle = theme.violet; ctx.globalAlpha = 0.75; ctx.fillRect(a.x0 + k * bw + 1, a.y1 - hh, bw - 2, hh); ctx.globalAlpha = 1; });
        ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0, a.y1 + 0.5); ctx.lineTo(a.x1, a.y1 + 0.5); ctx.stroke();
        const xc = a.x0 + 0.0195 * (a.x1 - a.x0); ctx.strokeStyle = theme.red; ctx.setLineDash([3, 2]); ctx.beginPath(); ctx.moveTo(xc, a.y0); ctx.lineTo(xc, a.y1); ctx.stroke(); ctx.setLineDash([]);
        Plot.text(ctx, '0', a.x0, a.y1 + 13, { theme, size: 10, align: 'center', mono: true }); Plot.text(ctx, '1', a.x1, a.y1 + 13, { theme, size: 10, align: 'center', mono: true });
        Plot.text(ctx, String(bmax), a.x0 - 4, a.y0 + 8, { theme, size: 10, align: 'right', mono: true });
        if (st.layer === l) Plot.dot(ctx, a.x0 + st.agree * (a.x1 - a.x0), a.y1 - 4, 5, theme.accent, theme.bg);
      }
    }, { height: 168 });
    const compute = () => {
      const N = FFN.N[+sel.value], [l, j, agree, nmax, distinct, top, upPre, downPre] = N;
      const text = c('text').value.slice(0, 160), ids = m.tok.encode(text).slice(0, 96), res = m.run(ids, { capture: ['mlp_act'] }), act = actsOf(res, l, j, H);
      const pieces = m.tok.tokens(ids).map((t) => t.text);
      let pmax = -1; for (let p = 1; p < ids.length; p++) if (pmax < 0 || act[p] > act[pmax]) pmax = p;
      const vl = valueLogits(m, l, j), order = Array.from(vl.keys()).sort((a, b) => vl[b] - vl[a]);
      const up = order.slice(0, 8).map((t) => [tokDisplay(m, t), vl[t]]), down = order.slice(-5).reverse().map((t) => [tokDisplay(m, t), vl[t]]);
      st = { layer: l, agree, nmax, act, pieces, pmax, up, down, neg: c('neg').checked };
      const nh = Plot.tokensHeight(tokP.ctx, pieces.map((s) => ({ text: s, id: '0' })), Math.max(100, tokP.w - 16), { showIds: true, size: 13 }); tokP.setHeight(Math.max(60, Math.ceil(nh) + 22));
      tokP.redraw(); valP.redraw(); histP.setHeight(histP.w < 560 ? 236 : 168);
      r('key').innerHTML = `<h4>Key: 8 konteks korpus teratas</h4><ul class="m12-ctx">${top.map(([lf, tk, nx, a]) => `<li><span>${esc(showTok(lf.slice(-22)))}<mark>${esc(showTok(tk))}</mark> <span class="nx">→ ${esc(showTok(nx))}</span></span><span class="z">${fx(a, 2)}</span></li>`).join('')}</ul><p class="m12-note">Praterhitung atas korpus260k (300 cerita yang dibangkitkan model ini).</p>`;
      const nxt = pmax > 0 && pmax + 1 < ids.length ? pieces[pmax + 1] : null, rankNext = nxt != null ? order.indexOf(ids[pmax + 1]) + 1 : null;
      r('info').innerHTML = `<h4>L${l} · neuron ${j}</h4><dl class="m12-kv"><dt>agree10</dt><dd>${fx(agree, 2)} (median lapis ${fx(FFN.med[l], 2)})</dd><dt>pemicu berbeda</dt><dd>${distinct} token di 50 posisi teratas</dd><dt>aktivasi maks korpus</dt><dd>${fx(nmax, 3)}</dd></dl><p class="m12-note">${pmax > 0 ? `Di teksmu puncaknya ${fx(act[pmax], 3)} di <code>${esc(showTok(pieces[pmax]))}</code>${nxt != null ? `; token berikutnya <code>${esc(showTok(nxt))}</code> berperingkat ${rankNext} dari 512 di proyeksi value.` : '.'}` : 'Teks kosong: hanya BOS.'} Neuron di daftar ini dipilih karena mudah dibaca.</p>`;
      r('out').innerHTML = stat(pmax > 0 ? fx(act[pmax], 3) : '–', `aktivasi tertinggi di teks${pmax > 0 ? ` (${showTok(pieces[pmax])})` : ''}`, 'good') + stat(fx(nmax, 2), 'maks di korpus') + stat(`${esc(showTok(up[0][0]))} ${fx(up[0][1], 2)}`, 'value paling mendorong', 'acc') + stat(fx(agree, 2), `agree10 (acak 0,0195)`, 'cyan') + stat(int(ids.length), 'token (termasuk BOS)');
    };
    c('best').addEventListener('click', () => {
      const ids = m.tok.encode(c('text').value.slice(0, 160)).slice(0, 96), res = m.run(ids, { capture: ['mlp_act'] }); let best = 0, bv = -Infinity;
      FFN.N.forEach((n, i) => { const a = actsOf(res, n[0], n[1], H); for (let p = 1; p < ids.length; p++) { const v = a[p] / n[3]; if (v > bv) { bv = v; best = i; } } });
      sel.value = String(best); compute();
    });
    el.addEventListener('change', compute);
    c('text').addEventListener('input', VAI.debounce(compute, 180));
    compute();
  });

  /* =====================================================================
     Lab 5 & 6 — kalkulator parameter/FLOPs dan menara 3D (rumus R12 §2.6 / §7.6, preset dari config resmi 24 Des 2026)
     ===================================================================== */
  const PRESET = {
    'gpt2-small': { name: 'GPT-2 small', V: 50257, d: 768, L: 12, H: 12, KV: 12, hd: 64, dff: 3072, T: 1024, npos: 1024, pos: 'learned', norm: 'ln', ffn: 'mlp', bias: true, tied: true, qk: '0', official: 124439808, file: (c) => c.L * c.npos * c.npos, fileNote: '+ 12 buffer attn.bias [1, 1, 1024, 1024] di model.safetensors (metadata 137.022.720)' },
    stories260k: { name: 'stories260K', V: 512, d: 64, L: 5, H: 8, KV: 4, hd: 8, dff: 172, T: 512, npos: 512, pos: 'rope', norm: 'rms', ffn: 'gated', bias: false, tied: true, qk: '0', official: 260032, file: (c) => c.V * c.d, fileNote: '+ output.weight (tied) ikut tersimpan di state_dict stories260K.pt (48 tensor)' },
    'smollm2-135m': { name: 'SmolLM2-135M', V: 49152, d: 576, L: 30, H: 9, KV: 3, hd: 64, dff: 1536, T: 4096, npos: 8192, pos: 'rope', norm: 'rms', ffn: 'gated', bias: false, tied: true, qk: '0', official: 134515008, file: () => 0, fileNote: 'model.safetensors menyimpan 134.515.008 elemen (lm_head tidak disimpan)' },
    'qwen3-0.6b': { name: 'Qwen3-0.6B', V: 151936, d: 1024, L: 28, H: 16, KV: 8, hd: 128, dff: 3072, T: 4096, npos: 40960, pos: 'rope', norm: 'rms', ffn: 'gated', bias: false, tied: true, qk: 'head', official: 596049920, file: (c) => c.V * c.d, fileNote: '+ lm_head disimpan terpisah walau tie_word_embeddings: true (API: 751.632.384)' },
    'llama-3.1-8b': { name: 'Llama-3.1-8B', V: 128256, d: 4096, L: 32, H: 32, KV: 8, hd: 128, dff: 14336, T: 4096, npos: 131072, pos: 'rope', norm: 'rms', ffn: 'gated', bias: false, tied: false, qk: '0', official: 8030261248, file: () => 0, fileNote: 'index total_size 16.060.522.496 byte bf16 = 8.030.261.248 parameter' },
    'mistral-7b-v0.3': { name: 'Mistral-7B-v0.3', V: 32768, d: 4096, L: 32, H: 32, KV: 8, hd: 128, dff: 14336, T: 4096, npos: 32768, pos: 'rope', norm: 'rms', ffn: 'gated', bias: false, tied: false, qk: '0', official: 7248023552, file: () => 0, fileNote: 'index total_size 14.496.047.104 byte bf16 = 7.248.023.552 parameter' },
    'olmo-2-1124-7b': { name: 'OLMo-2-1124-7B', V: 100352, d: 4096, L: 32, H: 32, KV: 32, hd: 128, dff: 11008, T: 4096, npos: 4096, pos: 'rope', norm: 'rms', ffn: 'gated', bias: false, tied: false, qk: 'full', official: 7298617344, file: () => 0, fileNote: 'API safetensors.total (F32) = 7.298.617.344' },
    'qwen3-8b': { name: 'Qwen3-8B', V: 151936, d: 4096, L: 36, H: 32, KV: 8, hd: 128, dff: 12288, T: 4096, npos: 40960, pos: 'rope', norm: 'rms', ffn: 'gated', bias: false, tied: false, qk: 'head', official: 8190735360, file: () => 0, fileNote: 'API safetensors.total = 8.190.735.360' },
  };
  const KEYS = ['V', 'd', 'L', 'H', 'KV', 'hd', 'dff', 'T', 'npos', 'pos', 'norm', 'ffn', 'bias', 'tied', 'qk'];
  /** rumus kalkulator (R12 §7.6); semua bilangan bulat < 2⁵³ */
  function calc(c) {
    const { V, d, L, H, KV, hd, dff, T } = c, ln = c.norm === 'ln', gated = c.ffn === 'gated', bias = !!c.bias;
    const embed = V * d, pos = c.pos === 'learned' ? c.npos * d : 0;
    const attnL = d * H * hd + 2 * d * KV * hd + H * hd * d + (bias ? H * hd + 2 * KV * hd + d : 0);
    const ffnL = (gated ? 3 : 2) * d * dff + (bias ? (gated ? 2 * dff : dff) + d : 0);
    const normL = 2 * (ln ? (bias ? 2 * d : d) : d), qkL = c.qk === 'head' ? 2 * hd : c.qk === 'full' ? H * hd + KV * hd : 0;
    const fin = ln ? (bias ? 2 * d : d) : d, unemb = c.tied ? 0 : V * d;
    const total = embed + pos + L * (attnL + ffnL + normL + qkL) + fin + unemb;
    const matmul = d * H * hd + 2 * d * KV * hd + H * hd * d + (gated ? 3 : 2) * d * dff;
    const lin = 2 * L * matmul, une = 2 * d * V, att = 4 * L * T * H * hd;
    return { embed, pos, attnL, ffnL, normL, qkL, attn: L * attnL, ffn: L * ffnL, norms: L * normL + fin, qk: L * qkL, unemb, total, lin, une, att, flops: lin + une + att, kaplan: lin + 2 * L * T * H * hd, bytes: { fp32: total * 4, bf16: total * 2, int8: total, int4: total / 2 } };
  }
  const human = (b) => (b >= 2 ** 30 ? fx(b / 2 ** 30, 2) + ' GiB' : fx(b / 2 ** 20, 1) + ' MiB');
  const calcSegs = (R, theme) => [['embedding', R.embed, theme.cyan], ['posisi', R.pos, rgba(theme.cyan, 0.5)], ['attention', R.attn, theme.violet], ['FFN', R.ffn, theme.green], ['norm', R.norms + R.qk, theme.muted], ['unembedding', R.unemb, theme.accent]].filter((s) => s[1] > 0);
  const legendH = (plot, items) => Plot.legendRows(plot.ctx, items, Math.max(120, plot.w - 16), Plot.theme()).length;
  VAI.lab('lab-kalkulator-param', (el) => {
    const { c, r } = kit(el); let st = null, R = null, presetKey = 'gpt2-small';
    const bar = Plot.mount(r('bar'), ({ ctx, w, theme }) => {
      if (!R) return;
      const segs = calcSegs(R, theme);
      const x0 = 8, x1 = w - 8, y = 30, bh = 26; let x = x0;
      Plot.text(ctx, `porsi parameter · total ${int(R.total)}`, 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      segs.forEach(([name, v, col]) => { const ww = ((x1 - x0) * v) / R.total; ctx.fillStyle = col; ctx.globalAlpha = 0.88; ctx.fillRect(x, y, Math.max(0.5, ww - 1), bh); ctx.globalAlpha = 1; if (ww > 46) Plot.text(ctx, pctS(v / R.total), x + ww / 2, y + 17, { theme, size: 11, mono: true, align: 'center', color: '#111' }); x += ww; });
      Plot.legendWrap(ctx, segs.map(([name, v, col]) => ({ label: `${name} ${pctS(v / R.total)}`, color: col, mark: 'box' })), 8, y + bh + 22, w - 16, theme);
    }, { height: 96 });
    const fillControls = (p) => { KEYS.forEach((k) => { const e = c(k); if (!e) return; if (e.type === 'checkbox') e.checked = !!p[k]; else e.value = String(p[k]); }); };
    const read = () => { const o = {}; KEYS.forEach((k) => { const e = c(k); if (!e) return; o[k] = e.type === 'checkbox' ? e.checked : e.tagName === 'SELECT' && isNaN(+e.value) ? e.value : e.type === 'number' ? Math.max(1, floor(+e.value || 1)) : e.value; }); return o; };
    const matches = (o, p) => KEYS.every((k) => (k === 'T' ? true : k === 'npos' && p.pos !== 'learned' ? true : String(o[k]) === String(p[k])));
    const compute = () => {
      st = read(); R = calc(st);
      const npc = c('npos').closest('label'); if (npc) npc.style.display = st.pos === 'learned' ? '' : 'none';
      const p = PRESET[presetKey], same = p && matches(st, p), fileOn = c('file').checked, extra = same && fileOn ? p.file(st) : 0;
      const warn = st.H % st.KV ? '<p class="m12-note m12-bad">h tidak habis dibagi h_kv: GQA tidak sah.</p>' : '';
      const rows = [['Embedding V·d', R.embed], ['Posisi n_pos·d', R.pos], [`Attention L·${int(R.attnL)}`, R.attn], [`FFN L·${int(R.ffnL)}`, R.ffn], ['Norm (2/blok + akhir)', R.norms], ['QK-norm', R.qk], ['Unembedding (tidak tied)', R.unemb]].filter((x) => x[1] > 0);
      r('tbl').innerHTML = `<h4>Parameter ${same ? '· ' + esc(p.name) : '· config kustom'}</h4><table class="m12-tbl">${rows.map(([a, b]) => `<tr><td>${a}</td><td class="r">${int(b)}</td><td class="r">${pctS(b / R.total)}</td></tr>`).join('')}<tr class="tot"><td>Total rumus</td><td class="r">${int(R.total)}</td><td></td></tr>${same ? `<tr><td>Resmi</td><td class="r">${int(p.official)}</td><td class="r ${R.total === p.official ? 'm12-ok' : 'm12-bad'}">${R.total === p.official ? '✓ cocok' : '✗'}</td></tr>` : ''}${extra ? `<tr><td>Seperti di berkas</td><td class="r">${int(R.total + extra)}</td><td class="r">+${int(extra)}</td></tr>` : ''}</table>${same && fileOn ? `<p class="m12-note">${esc(p.fileNote)}</p>` : ''}${!same && p ? '<p class="m12-note">Config sudah diubah dari preset; angka resmi tidak dibandingkan.</p>' : ''}${warn}`;
      r('flops').innerHTML = `<h4>FLOPs forward per token (T = ${int(st.T)})</h4><table class="m12-tbl"><tr><td>linear 2·L·(bobot matmul)</td><td class="r">${int(R.lin)}</td></tr><tr><td>unembedding 2·d·V</td><td class="r">${int(R.une)}</td></tr><tr><td>attention 4·L·T·h·d_h</td><td class="r">${int(R.att)}</td></tr><tr class="tot"><td>total</td><td class="r">${int(R.flops)}</td></tr><tr><td>Kaplan (tanpa unembedding, konteks rata-rata)</td><td class="r">${int(R.kaplan)}</td></tr><tr><td>total ÷ 2N</td><td class="r">${fx(R.flops / (2 * R.total), 2)}</td></tr></table><h4 style="margin-top:10px">Memori bobot</h4><table class="m12-tbl"><tr><td>fp32</td><td class="r">${int(R.bytes.fp32)} B</td><td class="r">${human(R.bytes.fp32)}</td></tr><tr><td>bf16</td><td class="r">${int(R.bytes.bf16)} B</td><td class="r">${human(R.bytes.bf16)}</td></tr><tr><td>int8</td><td class="r">${int(R.bytes.int8)} B</td><td class="r">${human(R.bytes.int8)}</td></tr><tr><td>int4 (tanpa skala)</td><td class="r">${int(R.bytes.int4)} B</td><td class="r">${human(R.bytes.int4)}</td></tr></table>`;
      const th0 = Plot.theme(); bar.setHeight(86 + 16 * (legendH(bar, calcSegs(R, th0).map(([n, v, col]) => ({ label: `${n} ${pctS(v / R.total)}`, color: col, mark: 'box' }))) - 1));
      r('out').innerHTML = stat(int(R.total + extra), extra ? 'elemen di berkas' : 'parameter (rumus)', 'acc') + (same ? stat(R.total === p.official ? '✓ ' + int(p.official) : '✗ ' + int(p.official), 'angka resmi', R.total === p.official ? 'good' : 'bad') : '') + stat(int(R.flops), 'FLOPs / token', 'cyan') + stat(fx(R.flops / (2 * R.total), 2), 'FLOPs ÷ 2N') + stat(human(R.bytes.bf16), 'bobot bf16');
    };
    c('preset').addEventListener('change', () => { const k = c('preset').value; if (k !== 'custom') { presetKey = k; fillControls(PRESET[k]); } else presetKey = null; compute(); });
    el.addEventListener('change', (e) => { if (e.target !== c('preset')) compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target && e.target.type === 'number') compute(); }, 120));
    fillControls(PRESET['gpt2-small']); compute();
  });

  const towerSegs = (R, theme) => [['embedding', R.embed + R.pos, theme.cyan], ['attention', R.attn, theme.violet], ['FFN', R.ffn, theme.green], ['norm', R.norms + R.qk, theme.muted], ['unembedding', R.unemb, theme.accent]].filter((s) => s[1] > 0);
  VAI.lab('lab-menara-llm-3d', (el) => {
    const { c, r } = kit(el), info = r('info');
    const v = V3.create(el.querySelector('.v3-host'), { height: 440, camera: [6, 5, 8], target: [0, 2.5, 0], grid: { size: 14, div: 14, y: -0.02 }, help: 'Seret: putar · Scroll: zoom · Klik lantai: rincian' });
    let R = null, P = null;
    // satuan volume bersama: lempeng terbesar semua preset (embedding Qwen3-8B, 622.329.856) bersisi 3 pada tinggi lantai 0,12
    const HF = 0.12, GAP = 0.04, GLOBAL_MAX = Math.max(...Object.values(PRESET).map((p) => p.V * p.d));
    const share = Plot.mount(r('share'), ({ ctx, w, theme }) => {
      if (!R) return;
      const segs = towerSegs(R, theme);
      let x = 8; const x1 = w - 8;
      segs.forEach(([n, val, col]) => { const ww = ((x1 - 8) * val) / R.total; ctx.fillStyle = col; ctx.globalAlpha = 0.88; ctx.fillRect(x, 8, Math.max(0.5, ww - 1), 22); ctx.globalAlpha = 1; if (ww > 44) Plot.text(ctx, pctS(val / R.total), x + ww / 2, 23, { theme, size: 11, align: 'center', mono: true, color: '#111' }); x += ww; });
      Plot.legendWrap(ctx, segs.map(([n, val, col]) => ({ label: `${n} ${pctS(val / R.total)}`, color: col, mark: 'box' })), 8, 50, w - 16, theme);
    }, { height: 78 });
    const panel = (what) => {
      if (!what) { info.innerHTML = `<h4>${esc(P.name)}</h4><dl class="m12-kv"><dt>total rumus</dt><dd>${int(R.total)}</dd><dt>resmi</dt><dd>${int(P.official)} ${R.total === P.official ? '<span class="m12-ok">✓</span>' : '<span class="m12-bad">✗</span>'}</dd><dt>lantai</dt><dd>${P.L} × ${int(R.attnL + R.ffnL + R.normL + R.qkL)}</dd><dt>tied</dt><dd>${P.tied ? 'ya' : 'tidak'}</dd></dl>${P.name === 'Qwen3-0.6B' ? '<p class="m12-note">API Hugging Face menulis 751.632.384 karena <code>lm_head</code> disimpan terpisah walau tied; parameter unik 596.049.920.</p>' : '<p class="m12-note">Klik lantai, lempeng embedding, atau lempeng unembedding.</p>'}`; return; }
      if (what.k === 'floor') info.innerHTML = `<h4>Lantai ${what.i + 1} dari ${P.L}</h4><table class="m12-tbl"><tr><td>attention</td><td class="r">${int(R.attnL)}</td></tr><tr><td>FFN (${P.ffn === 'gated' ? 'SwiGLU' : 'GELU'})</td><td class="r">${int(R.ffnL)}</td></tr><tr><td>dua norm${R.qkL ? ' + QK-norm' : ''}</td><td class="r">${int(R.normL + R.qkL)}</td></tr><tr class="tot"><td>satu lantai</td><td class="r">${int(R.attnL + R.ffnL + R.normL + R.qkL)}</td></tr></table><p class="m12-note">FFN = ${fx(R.ffnL / R.attnL, 2)}× attention di lantai yang sama.</p>`;
      else if (what.k === 'emb') info.innerHTML = `<h4>Embedding V × d</h4><dl class="m12-kv"><dt>V × d</dt><dd>${int(P.V)} × ${int(P.d)} = ${int(R.embed)}</dd>${R.pos ? `<dt>posisi</dt><dd>${int(R.pos)}</dd>` : ''}<dt>porsi</dt><dd>${pct((R.embed + R.pos) / R.total, 1)}</dd></dl>`;
      else info.innerHTML = `<h4>Unembedding</h4><p>${P.tied ? 'Tied: memakai tabel embedding yang sama, 0 parameter tambahan (lempeng transparan).' : `Tidak tied: matriks sendiri ${int(R.unemb)} parameter (${pct(R.unemb / R.total, 1)}).`}</p>`;
    };
    const build = () => {
      if (!v) return;
      v.clear();
      const glob = segVal(c('scale')) === 'global', narrow = el.clientWidth < 560, lab = !narrow && !glob; // skala bersama: label per bagian disembunyikan, cukup satu label total
      const big = Math.max(R.embed + R.pos, R.ffnL, R.attnL, R.unemb), unit = 9 / (glob ? GLOBAL_MAX : big); // luas (sisi²) per parameter pada tinggi tetap → volume ∝ parameter
      const side = (p) => Math.max(0.006, sqrt(p * unit));
      const se = side(R.embed + R.pos), sa = side(R.attnL), sf = side(R.ffnL), gap = 0.12;
      v.box({ size: [se, HF, se], pos: [0, HF / 2, 0], color: '--cyan', opacity: 0.9, tip: `<b>embedding</b> ${int(R.embed + R.pos)}`, onClick: () => panel({ k: 'emb' }), label: lab ? 'embedding' : null, labelCls: 'plain small', labelOffset: [se / 2 + 0.6, 0, 0] });
      let y = HF + GAP;
      const W = sa + gap + sf, xa = -W / 2 + sa / 2, xf = W / 2 - sf / 2;
      for (let i = 0; i < P.L; i++) {
        const tipF = `<b>lantai ${i + 1}</b><br>attention ${int(R.attnL)} · FFN ${int(R.ffnL)}`;
        v.box({ size: [sa, HF, sa], pos: [xa, y + HF / 2, 0], color: '--violet', opacity: 0.92, edges: P.L <= 12, tip: tipF, onClick: () => panel({ k: 'floor', i }) });
        v.box({ size: [sf, HF, sf], pos: [xf, y + HF / 2, 0], color: '--green', opacity: 0.92, edges: P.L <= 12, tip: tipF, onClick: () => panel({ k: 'floor', i }) });
        v.box({ size: [W + 0.1, 0.012, Math.max(sa, sf) + 0.1], pos: [0, y + HF + 0.006, 0], color: '--muted', opacity: 0.5, edges: false });
        if (lab && ((i + 1) % 4 === 0 || P.L <= 6) && i < P.L - 1) v.label(`${i + 1}`, [-W / 2 - 0.3, y + HF / 2, Math.max(sa, sf) / 2 + 0.15], { cls: 'plain small' });
        y += HF + GAP;
      }
      const su = P.tied ? se : side(R.unemb);
      v.box({ size: [su, HF, su], pos: [0, y + HF / 2, 0], color: P.tied ? '--muted' : '--accent', opacity: P.tied ? 0.18 : 0.9, tip: P.tied ? '<b>unembedding</b>: berbagi bobot dengan embedding (0 parameter)' : `<b>unembedding</b> ${int(R.unemb)}`, onClick: () => panel({ k: 'unemb' }), label: lab ? (P.tied ? 'unembedding (berbagi bobot)' : 'unembedding') : null, labelCls: 'plain small', labelOffset: [0, HF / 2 + 0.28, 0] });
      if (lab) v.label(`${P.L} lantai`, [-W / 2 - 0.3, y - (HF + GAP) / 2, Math.max(sa, sf) / 2 + 0.15], { cls: 'plain small' });
      if (glob) v.label(`${P.name}: ${int(R.total)} parameter`, [0, y + HF + 0.35, 0], { cls: 'small' });
      if (P.tied) v.line([[se / 2 + 0.05, HF / 2, se / 2], [su / 2 + 0.25, y + HF / 2, su / 2]], { color: '--accent', dashed: true });
      if (glob) { const ref = new v.THREE.Box3(new v.THREE.Vector3(-1.6, 0, -1.6), new v.THREE.Vector3(1.6, 36 * (HF + GAP) + 2 * HF, 1.6)); v.fit(ref, 1.1, [0.7, 0.42, 0.9]); }
      else v.fit(null, 1.12, [0.7, 0.42, 0.9]);
    };
    const all = () => {
      P = PRESET[c('preset').value]; R = calc(P);
      share.setHeight(60 + 16 * legendH(share, towerSegs(R, Plot.theme()).map(([n, val, col]) => ({ label: `${n} ${pctS(val / R.total)}`, color: col, mark: 'box' })))); panel(null); build();
      r('out').innerHTML = stat(int(R.total), 'total rumus', 'acc') + stat(R.total === P.official ? '✓ cocok' : '✗', `resmi ${int(P.official)}`, R.total === P.official ? 'good' : 'bad') + stat(pct(R.ffn / R.total, 1), 'FFN', 'good') + stat(pct(R.attn / R.total, 1), 'attention') + stat(pct((R.embed + R.pos + R.unemb) / R.total, 1), 'embedding + unembedding', 'cyan');
    };
    el.addEventListener('change', all);
    all();
  });

  /* =====================================================================
     Lab 7 — Menelusuri Residual Stream (LM stories260K): norma, DLA 11 suku, logit lens, ablasi
     ===================================================================== */
  VAI.lab('lab-residual-stream', (el) => {
    const { c, r } = kit(el), m = model(), d = m.cfg.dim, V = m.cfg.V, Lz = m.cfg.L;
    const abl = new Set(); let st = null, pos = -1, target = null;
    r('abl').innerHTML = COMP.slice(1).map((k) => `<button type="button" class="${k.startsWith('attn') ? 'attn' : 'mlp'}" data-abl="${k}" aria-pressed="false">${k}</button>`).join('');
    const tokP = Plot.mount(r('tok'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const toks = st.pieces.map((s, p) => ({ text: p === 0 ? '<s>' : s, id: p, color: p === st.p ? theme.accent : theme.yellow }));
      const res = Plot.tokens(ctx, toks, 8, 10, w - 16, { theme, showIds: true, size: 13, active: st.p }); tokP._hit = res.hit;
      const need = Math.max(56, Math.ceil(res.height) + 20); if (Math.abs(need - h) > 2) requestAnimationFrame(() => tokP.setHeight(need));
    }, { height: 70 });
    r('tok').addEventListener('click', (e) => { if (!tokP._hit) return; const q = tokP.pos(e), i = tokP._hit(q.x, q.y); if (i >= 0) { pos = i; target = null; compute(); } });
    const heat = Plot.mount(r('heat'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const rows = ['L4', 'L3', 'L2', 'L1', 'L0', 'emb'], M = rows.map((_, k) => st.norms[5 - k]);
      Plot.text(ctx, Plot.fitText(ctx, ['norma residual stream per lapis (bawah = embedding, atas = sesudah lapis 4)', 'norma stream per lapis (bawah = embedding)', 'norma stream per lapis'], w - 16, { theme, size: 11.5, weight: 650 }), 8, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      const g = Plot.matrix(ctx, { x0: 8, y0: 22, x1: w - 8, y1: h - 4 }, M, { rowLabels: rows, colLabels: st.pieces.map((s, p) => (p === 0 ? '<s>' : s.replace(/ /g, '·'))), cmap: 'viridis', values: st.pieces.length <= 14, digits: 1, colRotate: 'auto', maxLabel: 8 });
      ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.strokeRect(g.x0 + st.p * g.cw + 1, g.y0 + 1, g.cw - 2, 6 * g.ch - 2); ctx.restore();
      heat._g = g;
    }, { height: 210 });
    r('heat').addEventListener('click', (e) => { const g = heat._g; if (!g) return; const q = heat.pos(e), cell = g.cell(q.x, q.y); if (cell) { pos = cell[1]; target = null; compute(); } });
    const dlaP = Plot.mount(r('dla'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 40, r: 8, t: 30, b: 30 }), vals = st.dla, lo = Math.min(0, ...vals) * 1.15 - 0.2, hi = Math.max(0.5, ...vals) * 1.15;
      const { sy } = Plot.axes(ctx, a, { x: [0, 11], y: [lo, hi], xticks: [], theme });
      const bw = a.w / 11;
      vals.forEach((v, i) => { const col = i === 0 ? theme.cyan : i % 2 ? theme.violet : theme.green, off = abl.has(COMP[i]), y0 = sy(0), y1 = sy(v); ctx.fillStyle = off ? theme.muted : col; ctx.globalAlpha = off ? 0.35 : 0.9; ctx.fillRect(a.x0 + i * bw + bw * 0.15, Math.min(y0, y1), bw * 0.7, Math.max(1, abs(y1 - y0))); ctx.globalAlpha = 1; Plot.text(ctx, COMP[i].replace('attn', 'a').replace('mlp', 'm'), a.x0 + i * bw + bw / 2, a.y1 + 14, { theme, size: 10.5, align: 'center', mono: true }); });
      Plot.text(ctx, `DLA ke ${JSON.stringify(st.tname)} · Σ ${fx(st.sum, 3)} = logit ${fx(st.logit, 3)}`, 8, 16, { theme, size: 11.5, weight: 650, color: theme.ink2 });
    }, { height: 230 });
    const lensP = Plot.mount(r('lens'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 40, r: 12, t: 30, b: 30 }), xs = [0, 1, 2, 3, 4, 5];
      const { sx, sy } = Plot.axes(ctx, a, { x: [-0.3, 5.3], y: [0, 1], xticks: xs, xfmt: (x) => (x === 0 ? 'emb' : 'L' + (x - 1)), theme });
      Plot.line(ctx, xs, st.lens, sx, sy, { color: theme.accent, width: 2.2 }); st.lens.forEach((p, i) => Plot.dot(ctx, sx(i), sy(p), 3.5, theme.accent, theme.bg));
      Plot.text(ctx, `logit lens: P(${JSON.stringify(st.tname)}) sesudah tiap lapis`, 8, 16, { theme, size: 11.5, weight: 650, color: theme.ink2 });
    }, { height: 230 });
    const compute = () => {
      let ids = m.tok.encode(c('text').value || '');
      if (ids.length > 64) { ids = ids.slice(0, 64); VAI.toast('Teks dipotong menjadi 64 token.'); }
      const n = ids.length, p = pos >= 0 && pos < n ? pos : n - 1;
      const ablate = [...abl].map((k) => ({ type: k.startsWith('attn') ? 'attn' : 'mlp', layer: +k.slice(-1), mode: 'zero' }));
      const res = m.run(ids, { capture: ['embed', 'attn_out', 'mlp_out', 'resid_post', 'final_scale'], ablate });
      const lg = res.at(p), pr = softmax(lg), order = Array.from(pr.keys()).sort((a, b) => pr[b] - pr[a]).slice(0, 5);
      const nextId = p + 1 < n ? ids[p + 1] : null, opts = [];
      if (nextId != null) opts.push(nextId); order.forEach((t) => { if (!opts.includes(t)) opts.push(t); });
      if (target == null || !opts.includes(target)) target = nextId != null ? nextId : order[0];
      if (!opts.includes(target)) opts.push(target);
      const piece = (t) => m.tok.piece(ids[p], t);
      c('target').innerHTML = opts.map((t) => `<option value="${t}" ${t === target ? 'selected' : ''}>${esc(JSON.stringify(piece(t)))}${t === nextId ? ' · token berikutnya di teks' : ''} · p ${fx(pr[t], 4)}</option>`).join('');
      const pieces = m.tok.tokens(ids).map((t) => t.text), dla = dlaAt(m, res, p, target), sum = dla.reduce((s, v) => s + v, 0);
      const norms = [[], [], [], [], [], []];
      for (let q = 0; q < n; q++) { norms[0].push(vnorm(res.acts.embed, q * d, d)); for (let l = 0; l < Lz; l++) norms[l + 1].push(vnorm(res.acts.resid_post[l], q * d, d)); }
      const lens = [m.lens(res.acts.embed.subarray(p * d, (p + 1) * d))].concat(res.acts.resid_post.map((rp) => m.lens(rp.subarray(p * d, (p + 1) * d)))).map((z) => softmax(z)[target]);
      st = { pieces, p, dla, sum, logit: lg[target], tname: piece(target), norms, lens };
      const th = Plot.tokensHeight(tokP.ctx, pieces.map((s) => ({ text: s, id: 99 })), Math.max(100, tokP.w - 16), { showIds: true, size: 13 }); tokP.setHeight(Math.max(56, Math.ceil(th) + 20));
      heat.setHeight(n > 14 ? 250 : 210); tokP.redraw(); heat.redraw(); dlaP.redraw(); lensP.redraw();
      const t1 = order[0];
      r('info').innerHTML = `<h4>Posisi ${p} · <code>${esc(JSON.stringify(p === 0 ? '<s>' : pieces[p]))}</code></h4><dl class="m12-kv"><dt>target</dt><dd>${esc(JSON.stringify(piece(target)))} (peringkat ${Array.from(pr.keys()).sort((a, b) => pr[b] - pr[a]).indexOf(target) + 1})</dd><dt>top-1</dt><dd>${esc(JSON.stringify(piece(t1)))} · ${fx(pr[t1], 4)}</dd><dt>norma stream</dt><dd>${fx(norms[0][p], 3)} → ${fx(norms[5][p], 3)}</dd></dl>${p === 0 ? '<p class="m12-note">Posisi BOS adalah posisi khusus: normanya besar (8,2 sesudah lapis 0 di korpus) dan tidak dipakai untuk rata-rata.</p>' : `<p class="m12-note">${abl.size ? `${abl.size} sublayer dimatikan: ${[...abl].join(', ')}.` : 'Semua sublayer aktif.'} Ablasi = keluaran sublayer dinolkan di semua posisi.</p>`}`;
      r('out').innerHTML = stat(fx(pr[target], 4), `P(${JSON.stringify(piece(target))})`, 'acc') + stat(fx(lg[target], 3), 'logit target') + stat(fx(sum, 3), 'Σ 11 sumbangan DLA', 'cyan') + stat(`${JSON.stringify(piece(t1))} ${fx(pr[t1], 3)}`, 'top-1') + stat(String(abl.size), 'sublayer dimatikan', abl.size ? 'bad' : '');
      r('abl').querySelectorAll('button').forEach((b) => { const on = abl.has(b.dataset.abl); b.classList.toggle('off', on); b.setAttribute('aria-pressed', on); });
    };
    r('abl').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; const k = b.dataset.abl; if (abl.has(k)) abl.delete(k); else abl.add(k); compute(); });
    c('reset').addEventListener('click', () => { abl.clear(); compute(); });
    c('target').addEventListener('change', () => { target = +c('target').value; compute(); });
    c('text').addEventListener('input', VAI.debounce(() => { pos = -1; target = null; compute(); }, 200));
    compute();
  });

  /* ---------- selftest: nilai acuan dari riset R12 §7 / sidecar dan keluaran code/*.py (bukan dari kode lab) ---------- */
  (VAI.m12 = VAI.m12 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Number.isFinite(got) && abs(got - exp) <= tol });
    const out = [];
    // hero + lab-residual-stream (R12 §7.3)
    const m = model(), ids = m.tok.encode('Once upon a time');
    out.push(row('lab-residual-stream', 'encode "Once upon a time" = [1,403,407,261,378]', ids.join(',') === '1,403,407,261,378' ? 1 : 0, 1, 0));
    const res = m.run(ids, { capture: ['embed', 'attn_out', 'mlp_out', 'resid_post', 'final_scale'] }), p = ids.length - 1, comma = m.tok.id(','), pr = softmax(res.at(p));
    out.push(row('lab-residual-stream', 'P(",") sesudah prompt', pr[comma], 0.9688, 0.002), row('lab-residual-stream', 'logit ","', res.at(p)[comma], 17.7994, 0.002));
    const dla = dlaAt(m, res, p, comma), dlaExp = [0.428, 0.513, 1.387, 0.201, 3.003, 0.786, 1.965, 1.119, 4.175, -0.249, 4.472];
    dla.forEach((v, i) => out.push(row('lab-residual-stream', `DLA ${COMP[i]}`, v, dlaExp[i], 0.002)));
    out.push(row('lab-residual-stream', 'Σ DLA = logit', dla.reduce((s, v) => s + v, 0) - res.at(p)[comma], 0, 1e-4));
    const ablExp = { attn0: 0.9164, mlp0: 0.0392, attn1: 0.9868, mlp1: 0.9253, attn2: 0.9698, mlp2: 0.946, attn3: 0.9188, mlp3: 0.6056, attn4: 0.9873, mlp4: 0.7958 };
    Object.entries(ablExp).forEach(([k, e]) => { const r2 = m.run(ids, { ablate: [{ type: k.startsWith('attn') ? 'attn' : 'mlp', layer: +k.slice(-1), mode: 'zero' }] }); out.push(row('lab-residual-stream', `ablasi ${k} → P(",")`, softmax(r2.at(p))[comma], e, 0.002)); });
    const d = m.cfg.dim, nrm = [vnorm(res.acts.embed, p * d, d)].concat(res.acts.resid_post.map((a) => vnorm(a, p * d, d)));
    [2.736, 4.019, 5.484, 7.332, 10.628, 12.686].forEach((e, i) => out.push(row('lab-residual-stream', `norma stream ${i ? 'post' + (i - 1) : 'embed'}`, nrm[i], e, 0.002)));
    const lensExp = [0.0, 0.0, 0.0001, 0.6643, 0.8874, 0.9688], lensGot = [m.lens(res.acts.embed.subarray(p * d, (p + 1) * d))].concat(res.acts.resid_post.map((a) => m.lens(a.subarray(p * d, (p + 1) * d)))).map((z) => softmax(z)[comma]);
    lensExp.forEach((e, i) => out.push(row('lab-residual-stream', `logit lens P(",") ${i ? 'post' + (i - 1) : 'embed'}`, lensGot[i], e, 0.002)));
    [['Tom had a red ball', '.', 12.218], ['Lily and Ben went to the park', '.', 14.3161]].forEach(([s, tk, e]) => { const q = m.tok.encode(s); out.push(row('lab-residual-stream', `logit ${JSON.stringify(tk)} sesudah "${s}"`, m.run(q).last()[m.tok.id(tk)], e, 0.002)); });
    // lab-blok-3d (R12 §7.1)
    const B = (o) => blokParams(Object.assign({ d: 768, h: 12, kv: 12 }, o)).total;
    out.push(row('lab-blok-3d', 'GPT-2: LN + GELU + bias', B({ norm: 'ln', ffn: 'gelu', bias: true }), 7087872, 0), row('lab-blok-3d', 'RMSNorm + GELU + bias', B({ norm: 'rms', ffn: 'gelu', bias: true }), 7086336, 0), row('lab-blok-3d', 'RMSNorm + SwiGLU(2.048) + bias', B({ norm: 'rms', ffn: 'swiglu', bias: true }), 7087360, 0), row('lab-blok-3d', 'RMSNorm + SwiGLU tanpa bias', B({ norm: 'rms', ffn: 'swiglu', bias: false }), 7079424, 0), row('lab-blok-3d', 'LN + SwiGLU(2.048) + bias', B({ norm: 'ln', ffn: 'swiglu', bias: true }), 7088896, 0), row('lab-blok-3d', 'stories260K satu lapis', blokParams({ d: 64, h: 8, kv: 4, norm: 'rms', ffn: 'swiglu', bias: false, dffS: 172 }).total, 45440, 0));
    // lab-norm (R12 §7.4)
    const A1 = normVec([1, 2, 3, 4], 1e-5), A2 = normVec([11, 12, 13, 14], 1e-5), A3 = normVec([2, -1, 0.5, 4.5], 1e-5), A4 = normVec([10, 20, 30, 40], 1e-5);
    out.push(row('lab-norm', 'LN([1,2,3,4])₁', A1.ln[0], -1.341635, 1e-6), row('lab-norm', 'RMS([1,2,3,4])₄', A1.rms[3], 1.460593, 1e-6), row('lab-norm', 'RMS([11..14])₁', A2.rms[0], 0.876501, 1e-6), row('lab-norm', 'LN([2,−1,0,5,4,5])₁', A3.ln[0], 0.246183, 1e-6), row('lab-norm', 'LN([10,20,30,40])₁ (efek ε)', A4.ln[0], -1.341641, 1e-6), row('lab-norm', 'RMS([3,3,3,3])', normVec([3, 3, 3, 3], 1e-5).rms[0], 0.999999, 1e-6));
    const s7 = gradSim(7, 4, 4, 2, 2);
    out.push(row('lab-norm', 'sim seed 7 kecil: loss pre', s7.pre.loss, 1.37135, 1e-5), row('lab-norm', 'sim seed 7: ‖dW2‖ pre lapis 2', s7.pre.gW2[1], 1.506441, 1e-5), row('lab-norm', 'sim seed 7: loss post', s7.post.loss, 0.779449, 1e-5), row('lab-norm', 'sim seed 7: ‖dW2‖ post lapis 1', s7.post.gW2[0], 2.504135, 1e-5), row('lab-norm', 'sim seed 7: ‖dW1‖ post lapis 1', s7.post.gW1[0], 3.570795, 1e-5));
    const s1 = gradSim(1, 32, 64, 8, 24);
    out.push(row('lab-norm', 'seed 1, L 24: pre lapis 1', s1.pre.gW2[0], 10.828322, 1e-4), row('lab-norm', 'seed 1, L 24: pre lapis 24', s1.pre.gW2[23], 7.182522, 1e-4), row('lab-norm', 'seed 1, L 24: post lapis 1', s1.post.gW2[0], 9.134504, 1e-4), row('lab-norm', 'seed 1, L 24: post lapis 24', s1.post.gW2[23], 25.610529, 1e-4), row('lab-norm', 'seed 1, L 24: loss post', s1.post.loss, 0.391202, 1e-5));
    // lab-swiglu (R12 §7.7)
    [[-3, -0.00405, 1e-5], [-1, -0.158655, 1e-6], [-0.5, -0.154269, 1e-6], [0.5, 0.345731, 1e-6], [1, 0.841345, 1e-6], [3, 2.99595, 1e-5]].forEach(([z, e, tol]) => out.push(row('lab-swiglu', `GELU(${z})`, gelu(z), e, tol)));
    out.push(row('lab-swiglu', 'GELU tanh(1)', geluT(1), 0.841192, 1e-6));
    [[-3, -0.142278], [-1, -0.268941], [1, 0.731059], [3, 2.857722]].forEach(([z, e]) => out.push(row('lab-swiglu', `SiLU(${z})`, silu(z), e, 1e-6)));
    [[1, 1, 0.731059], [-1, 2, -0.537883], [2, -0.5, -0.880797], [3, 3, 8.573167], [-3, -3, 0.426833]].forEach(([a, b, e]) => out.push(row('lab-swiglu', `SiLU(${a})·${b}`, silu(a) * b, e, 1e-6)));
    out.push(row('lab-swiglu', 'min GELU', MIN_GELU[1], -0.169971, 1e-6), row('lab-swiglu', 'argmin GELU', MIN_GELU[0], -0.7518, 1e-4), row('lab-swiglu', 'min SiLU', MIN_SILU[1], -0.278465, 1e-6), row('lab-swiglu', 'argmin SiLU', MIN_SILU[0], -1.2785, 1e-4));
    out.push(row('lab-swiglu', 'd 64 · m 4 → d_ff', equiv(64, 4).dff, 172, 0), row('lab-swiglu', 'd 64: SwiGLU 33.024', equiv(64, 4).sw, 33024, 0), row('lab-swiglu', 'd 576 · m 64 → 1.536', equiv(576, 64).dff, 1536, 0), row('lab-swiglu', 'd 768 · m 256: 4.718.592 = 4.718.592', equiv(768, 256).sw - equiv(768, 256).r4, 0, 0), row('lab-swiglu', 'd 4.096 · m 256 → 11.008', equiv(4096, 256).dff, 11008, 0), row('lab-swiglu', 'd 4.096: SwiGLU 135.266.304', equiv(4096, 256).sw, 135266304, 0));
    // lab-ffn-memori (R12 §7.5; data: code/statistik_neuron_ffn.py)
    const H = m.cfg.hidden, peak = (s, l, j) => { const q = m.tok.encode(s), rr = m.run(q, { capture: ['mlp_act'] }), a = actsOf(rr, l, j, H); let b = 1; for (let k = 2; k < q.length; k++) if (a[k] > a[b]) b = k; return [a[b], m.tok.vocab[q[b]]]; };
    [['Once upon a time, Lily saw a beautiful bird.', 4, 53, 7.196, 'f'], ['Once upon a time, Lily saw a beautiful bird.', 0, 66, 1.433, ' Once'], ['Her mom said, "Okay, you can go outside."', 2, 16, 3.441, 'er'], ['Her mom said, "Okay, you can go outside."', 3, 73, 10.221, 'k'], ['Her mom said, "Okay, you can go outside."', 4, 16, 5.865, 's'], ['Tom will be happy to remember the bright sun.', 2, 160, 2.752, 'l'], ['Tom will be happy to remember the bright sun.', 3, 14, 8.657, 'b'], ['Tom will be happy to remember the bright sun.', 3, 133, 8.276, 'h']].forEach(([s, l, j, e, tk]) => { const [v, t] = peak(s, l, j); out.push(row('lab-ffn-memori', `L${l} n${j} puncak di ${JSON.stringify(tk)}`, t === tk ? v : NaN, e, 0.002)); });
    const vl = valueLogits(m, 3, 14), topT = argmax(vl);
    out.push(row('lab-ffn-memori', 'value L3 n14: token teratas "et"', m.tok.vocab[topT] === 'et' ? vl[topT] : NaN, 1.156, 0.002));
    const medL = FFN.A.map((a) => { const s = a.slice().sort((x, y) => x - y); return (s[85] + s[86]) / 100; });
    out.push(row('lab-ffn-memori', 'median agree10 lapis 4 (data embed)', medL[4], 0.19, 1e-9), row('lab-ffn-memori', 'median agree10 lapis 0 (data embed)', medL[0], 0.0, 1e-9), row('lab-ffn-memori', 'median agree10 860 neuron', (() => { const s = FFN.A.flat().sort((x, y) => x - y); return (s[429] + s[430]) / 100; })(), 0.06, 1e-9));
    // lab-kalkulator-param & lab-menara-llm-3d (R12 §7.2, §7.6; sidecar preset_model)
    Object.values(PRESET).forEach((pp) => out.push(row('lab-kalkulator-param', `${pp.name}: rumus = resmi`, calc(pp).total, pp.official, 0)));
    const g2 = calc(PRESET['gpt2-small']), g128 = calc(Object.assign({}, PRESET['gpt2-small'], { T: 128 }));
    out.push(row('lab-kalkulator-param', 'GPT-2 FLOPs/token T 1.024', g2.flops, 284812800, 0), row('lab-kalkulator-param', 'GPT-2 linear', g2.lin, 169869312, 0), row('lab-kalkulator-param', 'GPT-2 unembedding', g2.une, 77194752, 0), row('lab-kalkulator-param', 'GPT-2 attention', g2.att, 37748736, 0), row('lab-kalkulator-param', 'GPT-2 Kaplan', g2.kaplan, 188743680, 0), row('lab-kalkulator-param', 'GPT-2 T 128', g128.flops, 251782656, 0), row('lab-kalkulator-param', 'GPT-2 fp32 byte', g2.bytes.fp32, 497759232, 0), row('lab-kalkulator-param', 'Llama-3.1-8B bf16 byte', calc(PRESET['llama-3.1-8b']).bytes.bf16, 16060522496, 0));
    out.push(row('lab-kalkulator-param', 'jebakan GPT-2 di berkas', g2.total + PRESET['gpt2-small'].file(PRESET['gpt2-small']), 137022720, 0), row('lab-kalkulator-param', 'jebakan Qwen3-0.6B tersimpan', calc(PRESET['qwen3-0.6b']).total + PRESET['qwen3-0.6b'].file(PRESET['qwen3-0.6b']), 751632384, 0), row('lab-kalkulator-param', 'jebakan stories260K .pt', calc(PRESET.stories260k).total + PRESET.stories260k.file(PRESET.stories260k), 292800, 0));
    const sh = (k, f) => { const q = calc(PRESET[k]); return f(q) / q.total; };
    out.push(row('lab-menara-llm-3d', 'GPT-2 porsi embedding', sh('gpt2-small', (q) => q.embed), 0.3102, 5e-5), row('lab-menara-llm-3d', 'GPT-2 porsi posisi', sh('gpt2-small', (q) => q.pos), 0.0063, 5e-5), row('lab-menara-llm-3d', 'GPT-2 porsi attention', sh('gpt2-small', (q) => q.attn), 0.2278, 5e-5), row('lab-menara-llm-3d', 'GPT-2 porsi FFN', sh('gpt2-small', (q) => q.ffn), 0.4554, 5e-5), row('lab-menara-llm-3d', 'Llama porsi FFN', sh('llama-3.1-8b', (q) => q.ffn), 0.702, 5e-5), row('lab-menara-llm-3d', 'Llama porsi unembedding', sh('llama-3.1-8b', (q) => q.unemb), 0.0654, 5e-5), row('lab-menara-llm-3d', 'Qwen3-0.6B porsi attention', sh('qwen3-0.6b', (q) => q.attn), 0.2955, 5e-5), row('lab-menara-llm-3d', 'Mistral porsi FFN', sh('mistral-7b-v0.3', (q) => q.ffn), 0.7777, 5e-5), row('lab-menara-llm-3d', 'stories260K porsi FFN', sh('stories260k', (q) => q.ffn), 0.635, 5e-5));
    return out;
  };
})();
