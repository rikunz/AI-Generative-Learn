/* =========================================================================
   M10 — Self-Attention & Multi-Head Attention: hero + 7 lab + VAI.m10.selftest.
   Sumber angka: dihitung di browser (Lab 10.1–10.5, 10.7) atau aset nyata gpt2-attn (hero, Lab 10.6).
   Vektor uji: research/R10-self-attention.md §7 dan sidecar; skrip pembanding di modules/m10-self-attention/code/.
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const id = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 });
  const fx = (v, d = 3) => (Object.is(v, -0) ? 0 : Number(v)).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const cssv = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const rngOf = (seed) => (window.IMG && IMG.rng ? IMG.rng(seed) : null);
  /** pengamat visibilitas: cb(true/false) saat elemen masuk/keluar layar */
  const watch = (el, cb) => { const io = new IntersectionObserver((e) => cb(e[e.length - 1].isIntersecting), { rootMargin: '60px' }); io.observe(el); return io; };
  /** softmax satu baris dengan daftar posisi sah; baris tanpa posisi sah → nol semua (perilaku SDPA), flag kosong */
  const softmaxMasked = (s, ok) => { let m = -Infinity; for (let j = 0; j < s.length; j++) if (ok(j) && s[j] > m) m = s[j]; const p = new Array(s.length).fill(0); if (m === -Infinity) return { p, empty: true }; let z = 0; for (let j = 0; j < s.length; j++) if (ok(j)) { p[j] = Math.exp(s[j] - m); z += p[j]; } for (let j = 0; j < s.length; j++) p[j] /= z; return { p, empty: false }; };
  const entropy = (p) => { let h = 0; for (const v of p) if (v > 0) h -= v * Math.log(v); return h; };

  /* ---------- aset GPT-2: dekode base64 uint8 sekali per kalimat ---------- */
  const ASSET = () => (window.VAI && VAI.assets ? VAI.assets['gpt2-attn'] : null);
  const decoded = {};
  const sentBytes = (s) => { if (!decoded[s.key]) { const bin = atob(s.data), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); decoded[s.key] = u; } return decoded[s.key]; };
  const findSent = (key) => ASSET().sentences.find((s) => s.key === key);
  /** baris query i (kolom 0..i) untuk layer l, head h → bobot float (q/255) */
  const attnRow = (s, l, h, i) => { const T = s.T, tri = (T * (T + 1)) / 2, off = (l * 12 + h) * tri + (i * (i + 1)) / 2, u = sentBytes(s), r = new Array(i + 1); for (let j = 0; j <= i; j++) r[j] = u[off + j] / 255; return r; };
  const attnRowU8 = (s, l, h, i) => { const T = s.T, tri = (T * (T + 1)) / 2, off = (l * 12 + h) * tri + (i * (i + 1)) / 2, u = sentBytes(s); return Array.from(u.subarray(off, off + i + 1)); };
  const tokLabel = (t, short) => { if (t === '<|endoftext|>') return '⟨awal⟩'; if (t === '\n') return '↵'; if (t === ' ') return '␣'; const s = t.replace(/\n/g, '↵'); return short ? s.trim() || s.replace(/ /g, '␣') : s.replace(/^ /, '·'); };

  /* =====================================================================
     HERO — GPT-2 sungguhan: empat head bergantian pada satu kalimat (aset gpt2-attn)
     ===================================================================== */
  VAI.lab('hero-m10', (el) => {
    if (!ASSET()) { el.innerHTML = '<p class="cap">Aset gpt2-attn belum dimuat.</p>'; return; }
    const s = findSent('koreferensi'), T = s.T;
    const HEADS = [
      { l: 4, h: 11, cap: 'Head 4.11: setiap token melihat token sebelumnya (bobot rata-rata 1,00 di kalimat ini)' },
      { l: 0, h: 1, cap: 'Head 0.1: setiap token melihat dirinya sendiri (0,94)' },
      { l: 5, h: 1, cap: 'Head 5.1: hampir semua bobot jatuh ke token pertama ⟨awal⟩ (1,00)' },
      { l: 4, h: 3, q: 9, cap: 'Head 4.3: " it" melihat " animal" dengan bobot 0,92' },
    ];
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Peta attention GPT-2 small untuk kalimat The animal didn\'t cross the street because it was too tired: garis dari token kiri (query) ke token kanan (key); empat head bergantian, klik untuk head berikutnya.');
    cv.style.cursor = 'pointer';
    el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let w = 300, h = 300, k = 0, timer = 0, visible = false;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const wrap = (txt, maxW, font) => { ctx.save(); ctx.font = font; const words = txt.split(' '), lines = ['']; words.forEach((wd) => { const t = lines[lines.length - 1] ? lines[lines.length - 1] + ' ' + wd : wd; if (ctx.measureText(t).width > maxW && lines[lines.length - 1]) lines.push(wd); else lines[lines.length - 1] = t; }); ctx.restore(); return lines; };
    const draw = () => {
      const theme = Plot.theme(), hd = HEADS[k];
      ctx.clearRect(0, 0, w, h);
      const capFont = `500 12.5px ${theme.font}`, capLines = wrap(hd.cap, w - 24 - 52, capFont), capH = 16 * capLines.length + 12;
      const top = 30, rowH = (h - top - capH - 6) / T, fs = Math.max(9.5, Math.min(13, rowH * 0.66)), lw = Math.min(118, w * 0.3), xl = lw, xr = w - lw;
      Plot.text(ctx, 'query', 12, 18, { theme, size: 11, color: theme.muted });
      Plot.text(ctx, 'key', w - 12, 18, { theme, size: 11, color: theme.muted, align: 'right' });
      Plot.text(ctx, `GPT-2 small · head ${hd.l}.${hd.h}`, w / 2, 18, { theme, size: 12.5, weight: 650, color: theme.ink, align: 'center' });
      ctx.save(); ctx.lineCap = 'round';
      for (let i = 0; i < T; i++) {
        const row = attnRow(s, hd.l, hd.h, i), dim = hd.q != null && hd.q !== i;
        for (let j = 0; j <= i; j++) { const a = row[j]; if (a < 0.03) continue; ctx.strokeStyle = theme.violet; ctx.globalAlpha = dim ? 0.08 + 0.22 * a : 0.15 + 0.85 * a; ctx.lineWidth = dim ? 0.6 + a : 1 + 3.2 * a; ctx.beginPath(); ctx.moveTo(xl + 6, top + (i + 0.5) * rowH); ctx.lineTo(xr - 6, top + (j + 0.5) * rowH); ctx.stroke(); }
      }
      ctx.restore();
      for (let i = 0; i < T; i++) { const lab = tokLabel(s.tokens[i], true), hi = hd.q === i, y = top + (i + 0.5) * rowH + fs * 0.35; Plot.text(ctx, lab, xl, y, { theme, size: fs, mono: true, align: 'right', color: hi ? theme.accent : theme.ink2, weight: hi ? 700 : 500 }); Plot.text(ctx, lab, xr, y, { theme, size: fs, mono: true, color: theme.ink2 }); }
      const cy = h - capH + 4;
      ctx.save(); ctx.fillStyle = theme.panel2; ctx.globalAlpha = 0.92; ctx.fillRect(0, cy - 6, w, capH + 6); ctx.restore();
      capLines.forEach((ln, i) => Plot.text(ctx, ln, 12, cy + 12 + i * 16, { theme, size: 12.5, color: theme.ink2 }));
      HEADS.forEach((_, i) => Plot.dot(ctx, w - 14 - (HEADS.length - 1 - i) * 12, cy + 8, 3.5, i === k ? theme.accent : theme.line2));
    };
    const restart = () => { clearInterval(timer); if (!reduce && visible) timer = setInterval(() => { k = (k + 1) % HEADS.length; draw(); }, 3600); };
    cv.addEventListener('click', () => { k = (k + 1) % HEADS.length; draw(); restart(); });
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    watch(el, (v) => { visible = v; if (v) restart(); else clearInterval(timer); });
    size(); draw();
  }, { eager: true });

  /* =====================================================================
     Lab 10.1 — Kalkulator Q, K, V (2D)
     ===================================================================== */
  const QKV_TOK = ['budi', 'makan', 'nasi', 'di', 'rumah'];
  const QKV_DEF = { Q: [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], K: [[1, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0]], V: [[2, 0, 0, 1], [0, 2, 0, 1], [0, 0, 2, 1]] };
  /** inti lab (dipakai selftest): S = mul·QKᵀ, S' = S/√d (opsional), mask kausal (opsional, diagonal opsional), A = softmax, O = AV */
  function qkvCompute(Q, K, V, o = {}) {
    const T = Q.length, d = Q[0].length, mul = o.mul == null ? 1 : o.mul, sc = o.scale === false ? 1 : 1 / Math.sqrt(d);
    const S = Q.map((q) => K.map((k) => mul * q.reduce((a, v, i) => a + v * k[i], 0)));
    const Sp = S.map((r) => r.map((v) => v * sc));
    const ok = (i, j) => !o.causal || j < i || (j === i && !o.nodiag);
    const A = [], empty = [];
    Sp.forEach((r, i) => { const res = softmaxMasked(r, (j) => ok(i, j)); A.push(res.p); empty.push(res.empty); });
    const O = A.map((a) => V[0].map((_, c) => a.reduce((acc, w, j) => acc + w * V[j][c], 0)));
    return { S, Sp, A, O, empty, ok };
  }
  VAI.lab('lab-qkv-kalkulator', (el) => {
    const { c, r } = kit(el);
    let M = null, T = 3, step = 5, row = 0, st = null;
    const clone = (m) => m.map((x) => x.slice());
    const reset = () => { M = { Q: clone(QKV_DEF.Q), K: clone(QKV_DEF.K), V: clone(QKV_DEF.V) }; T = 3; row = 0; step = 5; c('causal').checked = false; c('nodiag').checked = false; c('scale').checked = true; c('mul').value = 1; VAI.refreshControls(el); buildGrid(); compute(); };
    const buildGrid = () => {
      r('grid').innerHTML = ['Q', 'K', 'V'].map((nm) => `<div class="m10-mat ${nm.toLowerCase()}"><h5>${nm}${nm === 'Q' ? ' (query)' : nm === 'K' ? ' (key)' : ' (value)'}</h5><table>${M[nm].map((rw, i) => `<tr><th title="${QKV_TOK[i]}">${QKV_TOK[i]}</th>${rw.map((v, j) => `<td><input type="number" step="0.5" min="-5" max="5" value="${v}" data-m="${nm}" data-i="${i}" data-j="${j}" aria-label="${nm} ${QKV_TOK[i]} dimensi ${j}"></td>`).join('')}</tr>`).join('')}</table></div>`).join('');
      c('row').innerHTML = QKV_TOK.slice(0, T).map((t, i) => `<option value="${i}"${i === row ? ' selected' : ''}>${i} · ${t}</option>`).join('');
    };
    r('grid').addEventListener('input', (e) => { const t = e.target; if (!t.dataset.m) return; let v = parseFloat(String(t.value).replace(',', '.')); if (!isFinite(v)) v = 0; v = Math.max(-5, Math.min(5, v)); M[t.dataset.m][+t.dataset.i][+t.dataset.j] = v; compute(); });
    const STEPS = ['1 · skor QKᵀ', '2 · bagi √d', '3 · mask', '4 · softmax → A', '5 · O = AV'];
    const matP = Plot.mount(r('mat'), ({ ctx, w, theme }) => {
      if (!st) return;
      const n = st.T, two = w < 700, cols = two ? 2 : 4, gap = 14, pw = (w - gap * (cols - 1)) / cols, ch = Math.min(38, Math.max(26, pw / (n + 1.6))), mh = 20 + n * ch + 4, ph = 22 + mh;
      const digA = pw / (n + 1.6) > 44 ? 3 : 2, toks = QKV_TOK.slice(0, n), lab = (s) => (pw < 170 ? s.slice(0, 4) : s);
      const panels = [
        { t: 'skor QKᵀ' + (st.mul !== 1 ? ` (× ${id(st.mul, 1)})` : ''), M: st.S, need: 1, cm: 'magma', dig: 1 },
        { t: (st.scale ? 'skor / √4' : 'skor (tanpa bagi √d)') + (st.causal ? ' + mask' : ''), M: st.Sp, need: 2, cm: 'magma', dig: 2, masked: st.causal && step >= 3 },
        { t: 'bobot A = softmax', M: st.A, need: 4, cm: 'viridis', dig: digA, vmin: 0, vmax: 1, masked: st.causal },
        { t: 'keluaran O = AV', M: st.O, need: 5, cm: 'viridis', dig: digA, cols: ['d0', 'd1', 'd2', 'd3'] },
      ];
      st.cells = [];
      panels.forEach((p, k) => {
        const x0 = (k % cols) * (pw + gap), y0 = Math.floor(k / cols) * (ph + 10);
        Plot.text(ctx, p.t, x0 + 2, y0 + 14, { theme, size: 12, weight: 650, color: step >= p.need ? theme.ink2 : theme.faint });
        const a = { x0, y0: y0 + 20, x1: x0 + pw, y1: y0 + 20 + mh };
        if (step < p.need) { ctx.save(); ctx.strokeStyle = theme.line2; ctx.setLineDash([4, 4]); ctx.strokeRect(a.x0 + 0.5, a.y0 + 0.5, pw - 1, mh - 1); ctx.restore(); Plot.text(ctx, `langkah ${p.need}`, x0 + pw / 2, a.y0 + mh / 2 + 4, { theme, size: 12, align: 'center', color: theme.faint }); st.cells.push(null); return; }
        const mask = p.masked ? (i, j) => !st.ok(i, j) : null;
        const res = Plot.matrix(ctx, a, p.M, { rowLabels: toks.map(lab), colLabels: (p.cols || toks).map(lab), values: true, digits: p.dig, cmap: p.cm, vmin: p.vmin, vmax: p.vmax, mask, highlight: null, labelSize: 11, theme });
        if (mask) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (!st.ok(i, j)) Plot.text(ctx, k === 1 ? '−∞' : '0', res.x0 + j * res.cw + res.cw / 2, res.y0 + i * res.ch + res.ch / 2 + 4, { theme, size: 11, align: 'center', mono: true, color: theme.muted });
        ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.strokeRect(res.x0 + 1, res.y0 + row * res.ch + 1, res.cw * (p.cols ? 4 : n) - 2, res.ch - 2); ctx.restore();
        st.cells.push(res);
      });
      st.panelH = (two ? 2 : 1) * (ph + 10);
    }, { height: 200 });
    r('mat').addEventListener('click', (e) => { if (!st || !st.cells) return; const p = matP.pos(e); for (const cl of st.cells) { if (!cl) continue; const hit = cl.cell(p.x, p.y); if (hit) { row = hit[0]; c('row').value = row; compute(); return; } } });
    const TOKCOL = (theme) => [theme.cyan, theme.orange, theme.green, theme.yellow, theme.accent];
    const mixP = Plot.mount(r('mix'), ({ ctx, w, theme }) => {
      if (!st) return;
      const i = row, a = st.A[i], n = st.T, cols = TOKCOL(theme), toks = QKV_TOK.slice(0, n);
      Plot.text(ctx, `keluaran baris "${toks[i]}" = Σ bobot × value`, 4, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const lx = 4; let cx = lx; const ly = 34;
      toks.forEach((t, j) => { const s = `${t} ${fx(a[j], 3)}`; ctx.save(); ctx.font = `500 12px ${theme.mono}`; const tw = ctx.measureText(s).width; ctx.restore(); if (cx + tw + 26 > w) return; ctx.fillStyle = cols[j]; ctx.fillRect(cx, ly - 10, 12, 12); Plot.text(ctx, s, cx + 16, ly, { theme, size: 12, mono: true, color: theme.ink2 }); cx += tw + 30; });
      const top = 46, rh = 24, x0 = 44, x1 = w - 70;
      let lo = 0, hi = 0; for (let k2 = 0; k2 < 4; k2++) { let pos = 0, neg = 0; for (let j = 0; j < n; j++) { const v = a[j] * M.V[j][k2]; if (v > 0) pos += v; else neg += v; } hi = Math.max(hi, pos); lo = Math.min(lo, neg); }
      hi = Math.max(hi, 1); const span = hi - lo || 1, sx = (v) => x0 + ((v - lo) / span) * (x1 - x0), zx = sx(0);
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(zx + 0.5, top - 4); ctx.lineTo(zx + 0.5, top + 4 * rh); ctx.stroke();
      for (let k2 = 0; k2 < 4; k2++) {
        const y = top + k2 * rh; let pos = 0, neg = 0;
        Plot.text(ctx, `d${k2}`, x0 - 8, y + rh / 2 + 4, { theme, size: 12, mono: true, align: 'right', color: theme.ink2 });
        for (let j = 0; j < n; j++) { const v = a[j] * M.V[j][k2]; if (Math.abs(v) < 1e-9) continue; ctx.fillStyle = cols[j]; ctx.globalAlpha = 0.85; if (v > 0) { ctx.fillRect(sx(pos), y + 4, sx(pos + v) - sx(pos), rh - 8); pos += v; } else { ctx.fillRect(sx(neg + v), y + 4, sx(neg) - sx(neg + v), rh - 8); neg += v; } ctx.globalAlpha = 1; }
        Plot.text(ctx, fx(st.O[i][k2], 3), x1 + 6, y + rh / 2 + 4, { theme, size: 12, mono: true, color: theme.ink });
      }
    }, { height: 150 });
    const compute = () => {
      const nT = T, Q = M.Q.slice(0, nT), K = M.K.slice(0, nT), V = M.V.slice(0, nT);
      const causal = c('causal').checked, nodiag = causal && c('nodiag').checked, scale = c('scale').checked, mul = +c('mul').value;
      r('nodiag-wrap').style.display = causal ? '' : 'none';
      const res = qkvCompute(Q, K, V, { causal, nodiag, scale, mul });
      if (row >= nT) row = nT - 1;
      st = Object.assign(res, { T: nT, causal, scale, mul });
      r('steps').innerHTML = STEPS.map((s, k) => `<span class="${k < step ? 'on' : ''}">${s}</span>`).join('');
      const w = matP.w || 600, two = w < 700, cols = two ? 2 : 4, pw = (w - 14 * (cols - 1)) / cols, ch = Math.min(38, Math.max(26, pw / (nT + 1.6))), ph = 22 + 20 + nT * ch + 4;
      matP.setHeight((two ? 2 : 1) * (ph + 10));
      mixP.redraw();
      const a = res.A[row], emptyAny = res.empty.some(Boolean);
      r('out').innerHTML = stat(`[${a.map((v) => fx(v, 3)).join('; ')}]`, `bobot baris ${QKV_TOK[row]}`, 'acc') + stat(fx(a.reduce((x, y) => x + y, 0), 3), 'Σ bobot') + stat(`[${res.O[row].map((v) => fx(v, 3)).join('; ')}]`, `keluaran o_${QKV_TOK[row]}`, 'cyan') + stat(fx(entropy(a), 3) + ' nat', 'entropy baris (maks ln T)') + (emptyAny ? stat('baris kosong', 'SDPA → 0 · softmax naif → NaN', 'red') : '');
    };
    c('step').addEventListener('click', () => { step = step >= 5 ? 1 : step + 1; compute(); });
    c('all').addEventListener('click', () => { step = 5; compute(); });
    c('add').addEventListener('click', () => { if (T >= 5) { VAI.toast('Maksimal 5 token'); return; } ['Q', 'K', 'V'].forEach((nm) => { if (M[nm].length <= T) M[nm].push([0, 0, 0, 0]); else M[nm][T] = [0, 0, 0, 0]; }); T++; buildGrid(); compute(); });
    c('del').addEventListener('click', () => { if (T <= 2) { VAI.toast('Minimal 2 token'); return; } T--; ['Q', 'K', 'V'].forEach((nm) => { M[nm] = M[nm].slice(0, T); }); buildGrid(); compute(); });
    c('reset').addEventListener('click', reset);
    c('row').addEventListener('change', () => { row = +c('row').value; compute(); });
    ['causal', 'nodiag', 'scale'].forEach((n) => c(n).addEventListener('change', compute));
    c('mul').addEventListener('input', VAI.debounce(compute, 16));
    reset();
  });

  /* =====================================================================
     Lab 10.2 — Mengapa dibagi akar d (simulasi; RNG kursus seed 2017 di-reset per d_k)
     ===================================================================== */
  const DKS = [4, 8, 16, 32, 64, 128, 256, 512, 1024];
  /** simulasi R10 §7.3: 200 percobaan × 16 key; q lalu K baris demi baris dari rng.normal() */
  function simAkar(dk, trials = 200, T = 16, seed = 2017) {
    const g = rngOf(seed), raw = new Float64Array(trials * T), out = { dk, raw: { H: 0, pmax: 0, J: 0, frac: 0 }, scaled: { H: 0, pmax: 0, J: 0, frac: 0 }, pRaw: [], pSc: [] };
    const q = new Float64Array(dk), sc = 1 / Math.sqrt(dk);
    const metr = (s, acc) => { let m = -Infinity; for (const v of s) if (v > m) m = v; const p = s.map((v) => Math.exp(v - m)), z = p.reduce((a, b) => a + b, 0); for (let i = 0; i < p.length; i++) p[i] /= z; let H = 0, pm = 0; for (const v of p) { if (v > 0) H -= v * Math.log(v); if (v > pm) pm = v; } acc.H += H; acc.pmax += pm; acc.J += jacFro(p); acc.frac += pm > 0.99 ? 1 : 0; return p; };
    for (let t = 0; t < trials; t++) {
      for (let a = 0; a < dk; a++) q[a] = g.normal();
      const s = new Array(T);
      for (let j = 0; j < T; j++) { let acc = 0; for (let a = 0; a < dk; a++) acc += g.normal() * q[a]; s[j] = acc; raw[t * T + j] = acc; }
      out.pRaw.push(metr(s, out.raw)); out.pSc.push(metr(s.map((v) => v * sc), out.scaled));
    }
    ['raw', 'scaled'].forEach((k) => { for (const m of ['H', 'pmax', 'J', 'frac']) out[k][m] /= trials; });
    let mu = 0; for (const v of raw) mu += v; mu /= raw.length; let vr = 0; for (const v of raw) vr += (v - mu) * (v - mu);
    out.sdRaw = Math.sqrt(vr / raw.length); out.sdScaled = out.sdRaw * sc; out.scores = raw;
    return out;
  }
  /** ‖diag(p) − ppᵀ‖_F secara langsung (16 × 16) */
  function jacFro(p) { let s = 0; for (let i = 0; i < p.length; i++) for (let j = 0; j < p.length; j++) { const v = (i === j ? p[i] : 0) - p[i] * p[j]; s += v * v; } return Math.sqrt(s); }
  VAI.lab('lab-akar-d', (el) => {
    const { c, r } = kit(el), cache = {};
    let st = null;
    const get = (dk) => (cache[dk] = cache[dk] || simAkar(dk));
    const histP = Plot.mount(r('hist'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const showRaw = c('raw').checked, two = showRaw, narrow = w < 640, pw = two && !narrow ? (w - 16) / 2 : w, ph = two && narrow ? (h - 10) / 2 : h;
      const draw = (x0, y0, ww, hh, vals, range, color, title) => {
        const a = { x0: x0 + 40, y0: y0 + 24, x1: x0 + ww - 10, y1: y0 + hh - 30 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
        const hg = Plot.histogram(vals, { bins: 50, range, density: true });
        const { sx, sy } = Plot.axes(ctx, a, { x: range, y: [0, hg.max * 1.1 || 1], theme, xticks: 5, yticks: 3, yfmt: (v) => Plot.fmt(v) });
        ctx.save(); ctx.fillStyle = color; ctx.globalAlpha = 0.8; hg.x.forEach((xv, i) => { const x = sx(xv - hg.w / 2), x2 = sx(xv + hg.w / 2), y = sy(hg.y[i]); ctx.fillRect(x, y, Math.max(1, x2 - x - 1), a.y1 - y); }); ctx.restore();
        Plot.text(ctx, title, x0 + 4, y0 + 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      };
      const sc = 1 / Math.sqrt(st.dk), scaled = Array.from(st.scores, (v) => v * sc);
      if (two) { draw(0, 0, pw, ph, st.scores, [-100, 100], theme.red, `skor mentah q·k (sd ${fx(st.sdRaw, 2)})`); draw(narrow ? 0 : pw + 16, narrow ? ph + 10 : 0, pw, ph, scaled, [-5, 5], theme.violet, `skor / √d_k (sd ${fx(st.sdScaled, 2)})`); }
      else draw(0, 0, w, h, scaled, [-5, 5], theme.violet, `skor / √d_k (sd ${fx(st.sdScaled, 2)})`);
    }, { height: 200 });
    const barsP = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const showRaw = c('raw').checked, groups = [{ t: 'entropy (nat)', k: 'H', max: 2.9, ref: Math.log(16) }, { t: '‖J‖_F', k: 'J', max: 0.4 }, { t: '% jenuh', k: 'frac', max: 1, pct: true }];
      const gw = w / 3;
      groups.forEach((g, gi) => {
        const x0 = gi * gw, a = { x0: x0 + 12, x1: x0 + gw - 12, y0: 30, y1: h - 34 };
        Plot.text(ctx, g.t, x0 + gw / 2, 16, { theme, size: 12, weight: 650, color: theme.ink2, align: 'center' });
        const items = showRaw ? [['tanpa', st.raw[g.k], theme.red], ['dengan', st.scaled[g.k], theme.violet]] : [['dengan', st.scaled[g.k], theme.violet]];
        const bw = (a.x1 - a.x0) / items.length;
        items.forEach(([lb, v, col], i) => { const hh = ((a.y1 - a.y0) * Math.min(v, g.max)) / g.max, x = a.x0 + i * bw + bw * 0.15; ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(x, a.y1 - hh, bw * 0.7, hh); ctx.globalAlpha = 1; Plot.text(ctx, g.pct ? id(v * 100, 1) + '%' : fx(v, 3), x + bw * 0.35, a.y1 - hh - 4, { theme, size: 11, align: 'center', mono: true, color: theme.ink }); Plot.text(ctx, lb, x + bw * 0.35, a.y1 + 15, { theme, size: 11, align: 'center', color: theme.muted }); });
        ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0, a.y1 + 0.5); ctx.lineTo(a.x1, a.y1 + 0.5); ctx.stroke();
        if (g.ref) { const y = a.y1 - ((a.y1 - a.y0) * g.ref) / g.max; ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = theme.muted; ctx.beginPath(); ctx.moveTo(a.x0, y); ctx.lineTo(a.x1, y); ctx.stroke(); ctx.restore(); Plot.text(ctx, 'ln 16', a.x1, y - 3, { theme, size: 10, align: 'right', color: theme.muted }); }
      });
    }, { height: 200 });
    const trialP = Plot.mount(r('trial'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const t = +c('trial').value, showRaw = c('raw').checked, pr = st.pRaw[t], ps = st.pSc[t];
      const a = { x0: 34, x1: w - 8, y0: 26, y1: h - 26 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      Plot.text(ctx, `16 bobot, percobaan ${t + 1}`, 6, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const { sy } = Plot.axes(ctx, a, { x: [0, 16], y: [0, 1], theme, xticks: [], yticks: [0, 0.5, 1], grid: true });
      const bw = a.w / 16;
      for (let j = 0; j < 16; j++) { const x = a.x0 + j * bw; if (showRaw) { ctx.fillStyle = theme.red; ctx.globalAlpha = 0.8; ctx.fillRect(x + bw * 0.1, sy(pr[j]), bw * 0.38, a.y1 - sy(pr[j])); } ctx.fillStyle = theme.violet; ctx.globalAlpha = 0.85; ctx.fillRect(x + (showRaw ? bw * 0.52 : bw * 0.2), sy(ps[j]), bw * (showRaw ? 0.38 : 0.6), a.y1 - sy(ps[j])); ctx.globalAlpha = 1; }
      Plot.legend(ctx, showRaw ? [{ label: 'tanpa pembagi', color: theme.red, mark: 'box' }, { label: 'dengan', color: theme.violet, mark: 'box' }] : [{ label: 'dengan pembagi', color: theme.violet, mark: 'box' }], a.x0, h - 6, theme);
    }, { height: 200 });
    const compute = () => {
      const dk = DKS[+c('dk').value]; r('dkout').textContent = id(dk, 0);
      st = get(dk);
      const narrow = histP.w < 640; histP.setHeight(c('raw').checked && narrow ? 380 : 200);
      barsP.redraw(); trialP.redraw();
      const showRaw = c('raw').checked;
      r('out').innerHTML = (showRaw ? stat(fx(st.sdRaw, 3), 'sd skor mentah (teori √d_k = ' + fx(Math.sqrt(dk), 1) + ')', 'red') + stat(fx(st.raw.H, 4) + ' nat', 'entropy tanpa pembagi') + stat(fx(st.raw.pmax, 3), 'bobot maks rata-rata, tanpa') + stat(id(st.raw.frac * 100, 1) + '%', 'baris jenuh tanpa (p_maks > 0,99)', 'red') : '') + stat(fx(st.scaled.H, 4) + ' nat', 'entropy dengan pembagi', 'acc') + stat(fx(st.scaled.J, 4), '‖J‖_F dengan pembagi') + (showRaw ? stat(fx(st.raw.J, 4), '‖J‖_F tanpa pembagi') : '') + stat(id(st.scaled.frac * 100, 1) + '%', 'baris jenuh dengan pembagi');
      r('info').innerHTML = `<h4>d<sub>k</sub> = ${id(dk, 0)}</h4><p class="small mb0">Varians teori q·k = d<sub>k</sub> = ${id(dk, 0)}, jadi sd ≈ ${fx(Math.sqrt(dk), 1)}. Sesudah dibagi √d<sub>k</sub> sd ≈ 1 untuk semua d<sub>k</sub>. Entropy maksimum 16 posisi = ln 16 = 2,773 nat; ‖J‖<sub>F</sub> softmax seragam = 0,242 (gradien terbesar ada di keadaan "setengah yakin", bukan di ujung yang rata).</p>`;
    };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('trial')) { trialP.redraw(); return; } compute(); }, 40));
    el.addEventListener('change', (e) => { if (e.target === c('raw')) compute(); });
    compute();
  });

  /* =====================================================================
     Lab 10.3 — Causal mask & kebocoran masa depan (rantai Markov 3 token, hitungan eksak)
     ===================================================================== */
  const MK_P = [[0.1, 0.6, 0.3], [0.5, 0.1, 0.4], [0.3, 0.3, 0.4]];
  const mkPi = () => { let p = [1 / 3, 1 / 3, 1 / 3]; for (let it = 0; it < 2000; it++) p = [0, 1, 2].map((j) => p.reduce((a, v, i) => a + v * MK_P[i][j], 0)); const z = p[0] + p[1] + p[2]; return p.map((v) => v / z); };
  const MK_PI = mkPi();
  /** loss training dengan head penyontek bobot w ke posisi t+1 (target = x_{t+1}) */
  const lossTrain = (w) => { let L = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) L -= MK_PI[i] * MK_P[i][j] * Math.log(w + (1 - w) * MK_P[i][j]); return L; };
  /** loss saat generasi: token t+1 belum ada, bobot w jatuh ke token sendiri */
  const lossGen = (w) => { let L = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) L -= MK_PI[i] * MK_P[i][j] * Math.log(w * (i === j ? 1 : 0) + (1 - w) * MK_P[i][j]); return L; };
  const mkSample = (n, seed) => { const g = rngOf(seed), pick = (p) => { const u = g.uniform(); let a = 0; for (let k = 0; k < 3; k++) { a += p[k]; if (u < a) return k; } return 2; }, x = [pick(MK_PI)]; while (x.length < n) x.push(pick(MK_P[x[x.length - 1]])); return x; };
  VAI.lab('lab-causal-mask', (el) => {
    const { c, r } = kit(el), seq = mkSample(12, 10), TOK = 'abc', H = lossTrain(0);
    let gen = false;
    const matP = Plot.mount(r('mat'), ({ ctx, w, h, theme }) => {
      const mask = c('mask').checked, wv = mask ? 0 : +c('w').value, n = 12;
      const A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (j === i ? (i < n - 1 ? 1 - wv : 1) : j === i + 1 ? wv : 0)));
      Plot.text(ctx, mask ? 'bobot attention · dengan causal mask' : `bobot attention · tanpa mask, w = ${fx(wv, 2)}`, 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      const side = Math.min(w - 8, h - 30), a = { x0: 4, y0: 22, x1: 4 + side, y1: 22 + side };
      const res = Plot.matrix(ctx, a, A, { rowLabels: seq.map((t) => TOK[t]), colLabels: seq.map((t) => TOK[t]), vmin: 0, vmax: 1, cmap: 'viridis', mask: mask ? (i, j) => j > i : null, labelSize: 11, theme });
      if (!mask && wv > 0) { ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; for (let i = 0; i < n - 1; i++) ctx.strokeRect(res.x0 + (i + 1) * res.cw + 1, res.y0 + i * res.ch + 1, res.cw - 2, res.ch - 2); ctx.restore(); }
    }, { height: 300 });
    const lossP = Plot.mount(r('loss'), ({ ctx, w, h, theme }) => {
      const mask = c('mask').checked, wv = mask ? 0 : +c('w').value;
      const a = Plot.area(w, h, { l: 44, r: 10, t: 30, b: 36 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 0.99], y: [0, 5], theme, xlabel: 'bobot menyontek w', ylabel: 'loss (nat/token)', xticks: 5, yticks: 5 });
      const xs = Array.from({ length: 100 }, (_, k) => (k * 0.99) / 99);
      Plot.line(ctx, xs, xs.map(lossTrain), sx, sy, { color: theme.accent, width: 2.2, clip: a });
      if (gen) Plot.line(ctx, xs, xs.map(lossGen), sx, sy, { color: theme.red, width: 2.2, clip: a });
      ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = theme.muted; ctx.beginPath(); ctx.moveTo(a.x0, sy(H)); ctx.lineTo(a.x1, sy(H)); ctx.stroke(); ctx.restore();
      Plot.text(ctx, 'lantai jujur 0,983', a.x1 - 4, sy(H) - 5, { theme, size: 11, align: 'right', color: theme.muted });
      Plot.dot(ctx, sx(wv), sy(lossTrain(wv)), 5, theme.accent, theme.bg);
      if (gen) Plot.dot(ctx, sx(wv), sy(Math.min(5, lossGen(wv))), 5, theme.red, theme.bg);
      const items = [{ label: 'loss training', color: theme.accent }]; if (gen) items.push({ label: 'loss saat generasi', color: theme.red });
      Plot.legend(ctx, items, a.x0 + 4, 16, theme);
    }, { height: 300 });
    const compute = () => {
      const mask = c('mask').checked, wv = mask ? 0 : +c('w').value, lt = lossTrain(wv), lg = lossGen(wv);
      r('wctrl').style.display = mask ? 'none' : '';
      matP.redraw(); lossP.redraw();
      const below = lt < H - 1e-9;
      r('out').innerHTML = stat(fx(lt, 3) + ' nat', 'loss training', below ? 'red' : 'acc') + stat(fx(H, 3) + ' nat', 'lantai jujur (entropy rate)') + (gen ? stat(fx(lg, 3) + ' nat', 'loss saat generasi', lg > H + 1e-9 ? 'red' : '') : '') + stat(mask ? 'jujur' : below ? 'menyontek' : 'jujur', mask ? 'mask memaksa w = 0' : 'status model', below ? 'red' : 'cyan');
      r('info').innerHTML = `<h4>Barisan contoh (12 token)</h4><p class="mb0"><code>${seq.map((t) => TOK[t]).join(' ')}</code></p><p class="small muted mb0">Rantai Markov P = [[0,1; 0,6; 0,3], [0,5; 0,1; 0,4], [0,3; 0,3; 0,4]], distribusi stasioner π = [${MK_PI.map((v) => fx(v, 3)).join('; ')}]. Model jujur: p = P(·|x<sub>t</sub>). Penyontek: p = w·onehot(x<sub>t+1</sub>) + (1−w)·P(·|x<sub>t</sub>).</p>`;
    };
    c('gen').addEventListener('click', () => { gen = !gen; c('gen').textContent = gen ? 'Sembunyikan generasi' : 'Coba generasi'; compute(); });
    c('mask').addEventListener('change', compute);
    c('w').addEventListener('input', VAI.debounce(compute, 16));
    compute();
  });

  /* =====================================================================
     Lab 10.4 — Head berbeda, tugas berbeda (bobot rancangan tangan, d = 10, h = 2)
     ===================================================================== */
  /** bobot R10 §7.5; W berbentuk (in = 10, out = 10), Q = X·W_Q; kolom 0–4 head 1, 5–9 head 2 */
  function mhWeights(b1, b2, g) {
    const z = () => Array.from({ length: 10 }, () => new Array(10).fill(0)), WQ = z(), WK = z(), WV = z();
    for (let t = 1; t <= 5; t++) WQ[4 + t][t - 1] = b1;
    for (let j = 0; j <= 4; j++) WK[4 + j][j] = 1;
    for (let a = 0; a < 4; a++) WV[a][a] = 1;
    for (let a = 0; a < 4; a++) { WQ[a][5 + a] = b2; WQ[a][9] = 1; WK[a][5 + a] = 1; }
    for (let j = 0; j <= 5; j++) WK[4 + j][9] = -g * j;
    for (let j = 0; j <= 4; j++) WV[4 + j][5 + j] = 1;
    return { WQ, WK, WV };
  }
  function mhaHand(seq, b1 = 16, b2 = 48, g = 8, off1 = false, off2 = false) {
    const T = seq.length, W = mhWeights(b1, b2, g), X = Array.from(seq, (ch, t) => { const x = new Array(10).fill(0); x['ABCD'.indexOf(ch)] = 1; x[4 + t] = 1; return x; });
    const mm = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
    const Q = mm(X, W.WQ), K = mm(X, W.WK), V = mm(X, W.WV), out = { T, raw: [], A: [], Y: X.map(() => new Array(10).fill(0)) };
    for (let hh = 0; hh < 2; hh++) {
      const sl = (v) => v.slice(5 * hh, 5 * hh + 5), raw = Q.map((q) => K.map((k) => sl(q).reduce((s, v, i) => s + v * sl(k)[i], 0)));
      const A = raw.map((r, i) => softmaxMasked(r.map((v) => v / Math.sqrt(5)), (j) => j <= i).p);
      out.raw.push(raw); out.A.push(A);
      if ((hh === 0 && off1) || (hh === 1 && off2)) continue;
      for (let i = 0; i < T; i++) for (let e = 0; e < 5; e++) out.Y[i][5 * hh + e] = A[i].reduce((s, w, j) => s + w * V[j][5 * hh + e], 0);
    }
    return out;
  }
  VAI.lab('lab-multihead-subruang', (el) => {
    const { c, r } = kit(el);
    let seq = 'ABCABD', st = null;
    const heatP = (role, hh) => Plot.mount(r(role), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const off = hh === 0 ? c('off1').checked : c('off2').checked, row = +c('row').value, toks = seq.split('').map((ch, i) => `${i}:${ch}`);
      Plot.text(ctx, hh === 0 ? 'head 1 · token sebelumnya' : 'head 2 · salinan paling awal', 4, 14, { theme, size: 12, weight: 650, color: off ? theme.faint : theme.ink2 });
      const side = Math.min(w - 8, h - 26), a = { x0: 4, y0: 22, x1: 4 + side, y1: 22 + side };
      const res = Plot.matrix(ctx, a, st.A[hh], { rowLabels: toks, colLabels: toks, values: true, digits: 2, vmin: 0, vmax: 1, cmap: hh === 0 ? 'viridis' : 'magma', mask: (i, j) => j > i, highlight: null, labelSize: 11, theme });
      ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.strokeRect(res.x0 + 1, res.y0 + row * res.ch + 1, res.cw * st.T - 2, res.ch - 2); ctx.restore();
      if (off) { ctx.save(); ctx.fillStyle = theme.bg; ctx.globalAlpha = 0.72; ctx.fillRect(a.x0, a.y0, side, side); ctx.restore(); Plot.text(ctx, 'head dimatikan: keluarannya dinolkan', a.x0 + side / 2, a.y0 + side / 2, { theme, size: 12, align: 'center', color: theme.ink }); }
    }, { height: 300 });
    const h1P = heatP('h1', 0), h2P = heatP('h2', 1);
    const yP = Plot.mount(r('y'), ({ ctx, w, theme }) => {
      if (!st) return;
      const toks = seq.split('').map((ch, i) => `${i}:${ch}`), narrow = w < 560, gap = 18, pw = narrow ? w : (w - gap) * 0.45, pw2 = narrow ? w : (w - gap) * 0.55;
      const n = st.T, chh = 22, mh = 20 + n * chh;
      Plot.text(ctx, 'keluaran head 1 → "token sebelumnya"', 2, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.matrix(ctx, { x0: 0, y0: 20, x1: pw, y1: 20 + mh }, st.Y.map((r0) => r0.slice(0, 4)), { rowLabels: toks, colLabels: ['A', 'B', 'C', 'D'], values: true, digits: 2, vmin: 0, vmax: 1, cmap: 'viridis', labelSize: 11, theme });
      const x2 = narrow ? 0 : pw + gap, y2 = narrow ? 30 + mh : 0;
      Plot.text(ctx, 'keluaran head 2 → "posisi salinan"', x2 + 2, y2 + 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.matrix(ctx, { x0: x2, y0: y2 + 20, x1: x2 + pw2, y1: y2 + 20 + mh }, st.Y.map((r0) => r0.slice(5, 10)), { rowLabels: toks, colLabels: ['pos0', 'pos1', 'pos2', 'pos3', 'pos4'], values: true, digits: 2, vmin: 0, vmax: 1, cmap: 'magma', labelSize: 11, theme });
    }, { height: 180 });
    const compute = () => {
      const raw = (c('seq').value || '').toUpperCase().replace(/[^A-D]/g, '').slice(0, 6);
      if (!raw.length) { r('out').innerHTML = stat('–', 'ketik 1–6 huruf A–D', 'red'); return; }
      if (raw !== seq) { seq = raw; const keep = Math.min(+c('row').value || 0, seq.length - 1); c('row').innerHTML = seq.split('').map((ch, i) => `<option value="${i}"${i === keep ? ' selected' : ''}>baris ${i} · ${ch}</option>`).join(''); }
      const b1 = +c('b1').value, b2 = +c('b2').value, g = +c('g').value, row = +c('row').value;
      st = mhaHand(seq, b1, b2, g, c('off1').checked, c('off2').checked);
      const n = st.T, wv = h1P.w || 300, side = Math.min(wv - 8, 22 + n * 40), hh = side + 26;
      h1P.setHeight(hh); h2P.setHeight(hh);
      const narrow = (yP.w || 600) < 560, mh = 20 + n * 22; yP.setHeight(narrow ? 2 * (mh + 20) + 12 : mh + 22);
      const sq5 = Math.sqrt(5), tr = (k) => st.raw[k][row].slice(0, row + 1);
      const argmax = (arr) => arr.reduce((b, v, i) => (v > arr[b] ? i : b), 0), a1 = st.A[0][row].slice(0, row + 1), a2 = st.A[1][row].slice(0, row + 1), j1 = argmax(a1), j2 = argmax(a2);
      const rows = [['token j', ...seq.slice(0, row + 1).split('').map((ch, j) => `${j}:${ch}`)], ['h1 skor mentah', ...tr(0).map((v) => fx(v, 1))], ['h1 skor / √5', ...tr(0).map((v) => fx(v / sq5, 4))], ['h1 bobot', ...a1.map((v) => fx(v, 4))], ['h2 skor mentah', ...tr(1).map((v) => fx(v, 1))], ['h2 skor / √5', ...tr(1).map((v) => fx(v / sq5, 4))], ['h2 bobot', ...a2.map((v) => fx(v, 4))]];
      r('trace').innerHTML = `<table class="m10-trace"><thead><tr>${rows[0].map((x) => `<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.slice(1).map((rw, k) => `<tr>${rw.map((x, j) => `<td class="${j > 0 && ((k === 2 && j - 1 === j1) || (k === 5 && j - 1 === j2)) ? 'max' : ''}">${x}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
      h1P.redraw(); h2P.redraw(); yP.redraw();
      const broken = b2 < 4 * g, y1 = st.Y[row].slice(0, 4), y2 = st.Y[row].slice(5, 10), t1 = argmax(y1), t2 = argmax(y2);
      r('out').innerHTML = stat(`posisi ${j1} (${fx(a1[j1], 3)})`, `head 1, baris ${row}: melihat`, 'acc') + stat(`posisi ${j2} (${fx(a2[j2], 3)})`, `head 2, baris ${row}: melihat`, 'cyan') + stat(c('off1').checked ? 'mati' : `${'ABCD'[t1]} (${fx(y1[t1], 2)})`, 'keluaran head 1 = token sebelumnya') + stat(c('off2').checked ? 'mati' : `pos ${t2} (${fx(y2[t2], 2)})`, 'keluaran head 2 = posisi salinan') + stat(broken ? 'rusak' : 'sehat', broken ? 'β₂ < 4γ: token lain menyaingi salinan' : 'β₂ ≥ 4γ', broken ? 'red' : '');
    };
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    c('row').innerHTML = seq.split('').map((ch, i) => `<option value="${i}"${i === 3 ? ' selected' : ''}>baris ${i} · ${ch}</option>`).join('');
    compute();
  });

  /* =====================================================================
     Lab 10.5 — Biaya kuadratik attention (kalkulator; BigInt untuk byte persis)
     ===================================================================== */
  function biaya(T, d, h, L = 1, B = 1, bytes = 2) {
    const elem = h * T * T, mem = BigInt(h) * BigInt(T) * BigInt(T) * BigInt(bytes) * BigInt(B) * BigInt(L);
    return { elem, mem, memHead: BigInt(T) * BigInt(T) * BigInt(bytes), proj: 8 * T * d * d, attn: 4 * T * T * d, rnn: 4 * T * d * d, ratio: T / (2 * d), impas: 2 * d };
  }
  const human = (b) => { const n = typeof b === 'bigint' ? Number(b) : b, U = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB', 'EiB']; let k = 0, v = n; while (v >= 1024 && k < U.length - 1) { v /= 1024; k++; } return `${id(v, v < 10 ? 2 : v < 100 ? 1 : 0)} ${U[k]}`; };
  const big = (b) => b.toString().replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  const sci = (v) => { if (v < 1e6) return id(v, 0); const e = Math.floor(Math.log10(v)), m = v / 10 ** e; return `${fx(m, 2)}·10${String(e).split('').map((ch) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+ch]).join('')}`; };
  VAI.lab('lab-kompleksitas', (el) => {
    const { c, r } = kit(el);
    const P = () => ({ T: 2 ** +c('t').value, d: +c('d').value, h: +c('h').value, L: +c('L').value, B: +c('B').value, bytes: +(c('prec').dataset.value || 2) });
    const memP = Plot.mount(r('mem'), ({ ctx, w, h, theme }) => {
      const p = P(), a = Plot.area(w, h, { l: 58, r: 12, t: 30, b: 38 });
      const memOf = (T) => p.h * T * T * p.bytes * p.B * p.L;                 // float untuk kurva (T boleh pecahan)
      const ymin = Math.max(1, memOf(16) / 4), ymax = Math.max(memOf(2 ** 20) * 4, 1e12);
      const { sx, sy } = Plot.axes(ctx, a, { x: [16, 2 ** 20], y: [ymin, ymax], xlog: true, ylog: true, theme, xlabel: 'panjang konteks T', ylabel: 'byte', xfmt: (v) => Plot.fmt(v), yfmt: (v) => Plot.fmt(v) });
      const xs = []; for (let k = 4; k <= 20; k += 0.25) xs.push(2 ** k);
      Plot.line(ctx, xs, xs.map(memOf), sx, sy, { color: theme.violet, width: 2.4, clip: a });
      [[16 * 2 ** 30, 'RAM laptop 16 GiB', theme.cyan], [80 * 2 ** 30, 'GPU 80 GiB', theme.orange]].forEach(([v, lb, col]) => { if (v < ymin || v > ymax) return; ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(a.x0, sy(v)); ctx.lineTo(a.x1, sy(v)); ctx.stroke(); ctx.restore(); Plot.text(ctx, lb, a.x0 + 4, sy(v) - 4, { theme, size: 11, color: col }); });
      [1024, 8192, 131072, 1048576].forEach((T) => { ctx.save(); ctx.strokeStyle = theme.line2; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(sx(T), a.y0); ctx.lineTo(sx(T), a.y1); ctx.stroke(); ctx.restore(); });
      Plot.dot(ctx, sx(p.T), sy(memOf(p.T)), 6, theme.accent, theme.bg);
      Plot.text(ctx, `memori semua matriks attention (h = ${p.h}, L = ${p.L}, B = ${p.B})`, a.x0, 18, { theme, size: 12, weight: 650, color: theme.ink2 });
    }, { height: 260 });
    const flP = Plot.mount(r('flops'), ({ ctx, w, theme }) => {
      const p = P(), b = biaya(p.T, p.d, p.h, p.L, p.B, p.bytes), items = [['proyeksi 8Td²', b.proj, theme.green], ['skor + campur 4T²d', b.attn, theme.violet], ['RNN 4Td²', b.rnn, theme.muted]];
      const lw = Math.min(150, w * 0.36), x0 = lw, x1 = w - 92, lmin = Math.log10(Math.min(...items.map((x) => x[1]))) - 1, lmax = Math.log10(Math.max(...items.map((x) => x[1]))) + 0.2;
      Plot.text(ctx, 'FLOPs per layer per sekuens (skala log)', 4, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      items.forEach(([lb, v, col], i) => { const y = 28 + i * 30, len = ((Math.log10(v) - lmin) / (lmax - lmin)) * (x1 - x0); Plot.text(ctx, lb, x0 - 8, y + 15, { theme, size: 12, align: 'right', color: theme.ink2 }); ctx.fillStyle = col; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x0, y + 3, Math.max(2, len), 20, 3); ctx.fill(); ctx.globalAlpha = 1; Plot.text(ctx, sci(v), x0 + Math.max(2, len) + 6, y + 17, { theme, size: 12, mono: true, color: theme.ink }); });
    }, { height: 124 });
    const compute = () => {
      const p = P(), b = biaya(p.T, p.d, p.h, p.L, p.B, p.bytes);
      r('tout').textContent = id(p.T, 0);
      memP.redraw(); flP.redraw();
      r('out').innerHTML = stat(big(b.mem) + ' byte', `semua matriks attention (${human(b.mem)})`, 'acc') + stat(big(b.memHead) + ' byte', `satu head, satu layer (${human(b.memHead)})`) + stat(sci(b.elem), 'elemen per layer h·T²') + stat(sci(b.attn) + ' vs ' + sci(b.proj), 'FLOPs skor+campur vs proyeksi', b.attn > b.proj ? 'red' : 'cyan') + stat(id(b.ratio, 2) + '×', 'rasio = T / (2d)') + stat(id(b.impas, 0), 'T impas = 2d') + stat('1 vs ' + id(p.T, 0), 'langkah berurutan: attention vs RNN');
    };
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 10.6 — Busur attention GPT-2 (3D, aset nyata) + tampilan 2D gaya BertViz
     ===================================================================== */
  const GAL = [
    { b: '4.11 token sebelumnya', s: 'panjang', l: 4, h: 11, q: 9, mode: 'semua', info: 'previous-token head (Wang dkk. 2022, App. D)' },
    { b: '5.5 induction', s: 'induksi', l: 5, h: 5, q: 12, info: 'induction head (Wang dkk. 2022, App. H; konsep Olsson dkk. 2022): melihat token <b>sesudah</b> kemunculan sebelumnya' },
    { b: '3.0 duplicate', s: 'nama-berulang', l: 3, h: 0, q: 10, info: 'duplicate-token head (Wang dkk. 2022, App. C)' },
    { b: '8.6 S-inhibition', s: 'ioi', l: 8, h: 6, q: 14, info: 'S-inhibition head (Wang dkk. 2022 §3.2): dari akhir melihat " John" kedua' },
    { b: '9.9 name mover', s: 'ioi', l: 9, h: 9, q: 14, info: 'name mover (Wang dkk. 2022 §3.1): menyalin nama ke posisi akhir' },
    { b: '10.7 copy suppression', s: 'ioi', l: 10, h: 7, q: 14, info: 'negative name mover / copy suppression (Wang dkk. 2022; McDougall dkk. 2023)' },
    { b: '5.7 token pertama', s: 'fakta', l: 5, h: 7, q: 6, info: 'pola terukur, bukan peran terdokumentasi; terkait attention sink (M17)' },
    { b: '4.3 kata benda sebelumnya?', s: 'koreferensi', l: 4, h: 3, q: 9, info: 'pengamatan, bukan peran terdokumentasi (satu kalimat bukan bukti)' },
  ];
  const HEADCOL = (h, theme) => `hsl(${Math.round((h * 360) / 12 + 200) % 360}, ${theme.dark ? 72 : 62}%, ${theme.dark ? 64 : 42}%)`;
  const SC_NAMES = { prev: 'token sebelumnya', first: 'token pertama', diag: 'diri sendiri', induction: 'induksi', duplicate: 'duplikat' };
  const scoreRank = (k, idx) => { const arr = ASSET().scores[k], v = arr[idx]; return { v, rank: 1 + arr.filter((x) => x > v).length }; };
  VAI.lab('lab-attention-arcs-3d', (el) => {
    const { c, r } = kit(el), AS = ASSET();
    if (!AS) { r('info').textContent = 'Aset gpt2-attn tidak termuat.'; return; }
    const S = AS.sentences;
    c('sent').innerHTML = S.map((s, i) => `<option value="${i}">${esc(s.key)} · ${esc(s.text.length > 34 ? s.text.slice(0, 33) + '…' : s.text)}</option>`).join('');
    c('head').innerHTML = Array.from({ length: 12 }, (_, h) => `<option value="${h}">${h}</option>`).join('') + '<option value="all">semua (12 warna)</option>';
    let q = 9, galIdx = 0, v = null;
    r('gal').innerHTML = GAL.map((g, i) => `<button type="button" data-g="${i}">${esc(g.b)}</button>`).join('');
    const host = r('v3');
    const state = () => ({ s: S[+c('sent').value], l: +c('layer').value, head: c('head').value, mode: c('mode').dataset.value || 'dari', thr: +c('thr').value, bv: c('bv').checked });
    const listFor = (st, h) => { const T = st.s.T, out = []; if (st.mode === 'dari') { attnRow(st.s, st.l, h, q).forEach((w, j) => out.push({ i: q, j, w })); } else if (st.mode === 'ke') { for (let i = q; i < T; i++) out.push({ i, j: q, w: attnRow(st.s, st.l, h, i)[q] }); } else { for (let i = 0; i < T; i++) attnRow(st.s, st.l, h, i).forEach((w, j) => out.push({ i, j, w })); } return out; };
    const tokText = (st, i) => tokLabel(st.s.tokens[i]);
    const build3d = (st) => {
      if (!v) { v = V3.create(host, { height: host.clientWidth < 600 ? 300 : 420, grid: false, camera: [0, 3, 11], help: 'Seret: putar · Scroll: zoom · Klik bola token: pilih baris' }); if (!v) return; }
      v.clear();
      const T = st.s.T, sp = 1, pts = Array.from({ length: T }, (_, i) => [(i - (T - 1) / 2) * sp, 0, 0]), theme = Plot.theme();
      v.spheres(pts.map((p, i) => ({ pos: p, color: i === q ? '--accent' : '--yellow', r: i === q ? 0.13 : 0.09, tip: `<b>${esc(tokText(st, i))}</b> · posisi ${i}` })), { onClick: (i) => { q = i; refresh(); } });
      const narrow = host.clientWidth < 620;
      pts.forEach((p, i) => { if (narrow && i !== q && (i % 3 || Math.abs(i - q) < 2)) return; v.label(tokLabel(st.s.tokens[i], true), [p[0], -0.3 - (narrow ? 0 : (i % 2) * 0.3), 0], { cls: 'small' + (i === q ? '' : ' plain') }); });
      const heads = st.head === 'all' ? Array.from({ length: 12 }, (_, h) => h) : [+st.head];
      heads.forEach((h) => {
        const list = listFor(st, h), col = st.head === 'all' ? HEADCOL(h, theme) : '--violet', z = st.head === 'all' ? (h - 5.5) * 0.07 : 0, thr = Math.max(0.005, st.thr);
        list.forEach(({ i, j, w }) => {
          if (w < thr) return;
          const tip = `head ${st.l}.${h}<br><b>${esc(tokText(st, i))}</b> → <b>${esc(tokText(st, j))}</b>: ${fx(w, 3)}`;
          if (i === j) { v.sphere({ r: 0.05 + 0.12 * w, pos: [pts[i][0], 0.28 + 0.12 * w, z], color: col, opacity: 0.35 + 0.6 * w, tip }); return; }
          const a = [pts[j][0], 0.05, z], b = [pts[i][0], 0.05, z], d = Math.abs(i - j), hh = 0.35 + 0.55 * Math.sqrt(d);
          v.tube([a, [(a[0] + b[0]) / 2, hh, z], b], { radius: Math.max(0.008, 0.075 * w), color: col, opacity: Math.min(1, 0.25 + 0.75 * w), segments: 28, tip });
        });
      });
      v.fit(null, 1.08, [0, 0.32, 1]);
    };
    const bvP = Plot.mount(r('bv'), ({ ctx, w, h, theme }) => {
      const st = state(); if (!st.bv) return;
      const T = st.s.T, top = 24, rowH = (h - top - 8) / T, fs = Math.max(10, Math.min(13, rowH * 0.6)), lw = Math.min(130, w * 0.32), xl = lw, xr = w - lw;
      Plot.text(ctx, st.mode === 'ke' ? 'query (semua yang melihat)' : 'query', 6, 14, { theme, size: 11, color: theme.muted });
      Plot.text(ctx, 'key', w - 6, 14, { theme, size: 11, color: theme.muted, align: 'right' });
      const heads = st.head === 'all' ? Array.from({ length: 12 }, (_, hh) => hh) : [+st.head];
      ctx.save(); ctx.lineCap = 'round';
      heads.forEach((hh) => { listFor(st, hh).forEach(({ i, j, w: a }) => { if (a < Math.max(0.005, st.thr)) return; ctx.strokeStyle = st.head === 'all' ? HEADCOL(hh, theme) : theme.violet; ctx.globalAlpha = 0.15 + 0.8 * a; ctx.lineWidth = 0.8 + 3 * a; ctx.beginPath(); ctx.moveTo(xl + 6, top + (i + 0.5) * rowH); ctx.lineTo(xr - 6, top + (j + 0.5) * rowH); ctx.stroke(); }); });
      ctx.restore();
      for (let i = 0; i < T; i++) { const lb = tokLabel(st.s.tokens[i], true), on = i === q; Plot.text(ctx, lb, xl, top + (i + 0.5) * rowH + fs * 0.35, { theme, size: fs, mono: true, align: 'right', color: on && st.mode !== 'ke' ? theme.accent : theme.ink2, weight: on ? 700 : 500 }); Plot.text(ctx, lb, xr, top + (i + 0.5) * rowH + fs * 0.35, { theme, size: fs, mono: true, color: on && st.mode === 'ke' ? theme.accent : theme.ink2, weight: on ? 700 : 500 }); }
      bvP._rows = { top, rowH, xl, xr };
    }, { height: 360 });
    r('bv').addEventListener('click', (e) => { const g = bvP._rows; if (!g) return; const p = bvP.pos(e), i = Math.floor((p.y - g.top) / g.rowH); if (i >= 0 && i < state().s.T) { q = i; refresh(); } });
    const refresh = () => {
      const st = state(), T = st.s.T;
      if (q >= T) q = T - 1;
      if (st.head === 'all' && st.mode === 'semua') { VAI.toast('Mode "semua baris" hanya untuk satu head; beralih ke "dari token"'); const b = c('mode').querySelector('[data-value="dari"]'); if (b) b.click(); return; }
      host.style.display = st.bv ? 'none' : ''; r('bv').style.display = st.bv ? '' : 'none';
      r('toks').innerHTML = st.s.tokens.map((t, i) => `<button type="button" data-i="${i}" class="${i === q ? 'on' : ''}" title="posisi ${i}">${esc(tokLabel(t))}</button>`).join('');
      if (st.bv) bvP.redraw(); else build3d(st);
      const hSel = st.head === 'all' ? null : +st.head, idx = hSel == null ? null : st.l * 12 + hSel;
      let topList = [];
      if (hSel != null) { if (st.mode === 'ke') { for (let i = q; i < T; i++) topList.push([i, attnRow(st.s, st.l, hSel, i)[q]]); } else topList = attnRow(st.s, st.l, hSel, q).map((w, j) => [j, w]); topList.sort((a, b) => b[1] - a[1]); }
      const g = GAL[galIdx], galOn = g && g.s === st.s.key && g.l === st.l && g.h === hSel;
      Array.from(r('gal').children).forEach((b, i) => b.classList.toggle('on', galOn && i === galIdx));
      let html = `<h4>${hSel == null ? `Layer ${st.l} · semua head` : `Head ${st.l}.${hSel}`}</h4>`;
      if (galOn) html += `<p class="small" style="margin:0 0 6px">${g.info}</p>`;
      if (idx != null) {
        html += '<table>' + Object.keys(SC_NAMES).map((k) => { const sr = scoreRank(k, idx); return `<tr><td>skor ${SC_NAMES[k]}</td><td><code>${fx(sr.v, 3)}</code> · #${sr.rank}</td></tr>`; }).join('') + '</table><p class="small muted" style="margin:6px 0 0">Skor terukur pada 8 barisan token acak berulang (peringkat dari 144 head).</p>';
        if (st.s.key === 'ioi') { const dla = AS.ioi.dla[idx]; html += `<p class="small" style="margin:6px 0 0">Kontribusi langsung ke logit(" Mary") − logit(" John"): <b class="${dla < 0 ? 'm10-warn' : 'm10-ok'}">${dla > 0 ? '+' : ''}${fx(dla, 3)}</b></p>`; }
      } else html += '<p class="small mb0">12 warna = 12 head. Pilih satu head untuk melihat skor polanya.</p>';
      r('info').innerHTML = html;
      const row = attnRow(st.s, st.l, hSel == null ? 0 : hSel, q), sum = row.reduce((a, b) => a + b, 0);
      r('out').innerHTML = (hSel == null ? stat(`${12} head`, `${st.mode === 'ke' ? 'ke' : 'dari'} ${tokLabel(st.s.tokens[q])}`, 'acc') : stat(topList.slice(0, 3).map(([j, w]) => `${tokLabel(st.s.tokens[j])} ${fx(w, 3)}`).join(' · '), st.mode === 'ke' ? `yang paling melihat ${tokLabel(st.s.tokens[q])}` : `dilihat ${tokLabel(st.s.tokens[q])} (top-3)`, 'acc')) + (hSel != null && st.mode !== 'ke' ? stat(fx(sum, 3), 'Σ baris (uint8, ±0,002/sel)') + stat(fx(entropy(row.map((x) => x / sum)), 3) + ' nat', 'entropy baris') + stat(fx(row[0], 3), 'bobot ke ⟨awal⟩') : '') + stat(`${st.s.T} token`, 'termasuk ⟨awal⟩');
    };
    const applyGal = (i) => { const g = GAL[i]; galIdx = i; c('sent').value = String(S.findIndex((s) => s.key === g.s)); c('layer').value = g.l; c('head').value = String(g.h); q = g.q; const b = c('mode').querySelector(`[data-value="${g.mode || 'dari'}"]`); if (b && !b.classList.contains('on')) { b.click(); } VAI.refreshControls(el); refresh(); };
    r('gal').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) applyGal(+b.dataset.g); });
    r('toks').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { q = +b.dataset.i; refresh(); } });
    c('sent').addEventListener('change', () => { q = state().s.T - 1; refresh(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('layer') || e.target === c('thr')) refresh(); }, 60));
    ['head', 'bv'].forEach((n) => c(n).addEventListener('change', refresh));
    c('mode').addEventListener('change', refresh);
    if (host.clientWidth && host.clientWidth < 600) c('bv').checked = true;   // layar sempit: mulai dari tampilan 2D (label 3D bertumpuk)
    window.addEventListener('vai:theme', () => { if (v && !state().bv) refresh(); });
    applyGal(0);
  });

  /* =====================================================================
     Lab 10.7 — Attention belajar mencari (training live: satu head, gradien manual, Adam)
     ===================================================================== */
  const BL = { V: 8, NL: 4, L: 6, T: 7, DH: 8 };
  /** rekaman acuan code/belajar_attention.py (= sidecar R10 belajar_A/B): loss pada langkah 1, 10, 20, … */
  const BL_REF = { A: [1.4188, 1.3528, 1.1845, 0.9216, 0.1419, 0.0101, 0.0005, 0.0002, 0, 0.0001, 0, 0, 0, 0.0001, 0, 0, 0, 0, 0.0001, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0001, 0, 0, 0, 0, 0, 0, 0, 0], B: [1.8073, 1.8285, 1.7615, 1.8519, 1.7826, 1.7272, 1.5965, 1.442, 1.1043, 0.7975, 0.3701, 0.1197, 0.0338, 0.0169, 0.0099, 0.0065, 0.0056, 0.005, 0.004, 0.0035, 0.0033, 0.0029, 0.0031, 0.0025, 0.0026, 0.0024, 0.0022, 0.0021, 0.0019, 0.0018, 0.0017] };
  const blDims = (task) => ({ d: BL.V + (task === 'A' ? BL.NL : 0) + BL.T, nOut: task === 'A' ? BL.NL : BL.L, steps: task === 'A' ? 400 : 300 });
  /** satu contoh: Fisher–Yates parsial (6 kunci beda), label (tugas A), posisi target m — urutan tarikan sama dengan Python */
  function blExample(g, task) { const pool = [0, 1, 2, 3, 4, 5, 6, 7]; for (let i = 0; i < BL.L; i++) { const j = g.int(i, BL.V - 1); const t = pool[i]; pool[i] = pool[j]; pool[j] = t; } const keys = pool.slice(0, BL.L), labels = task === 'A' ? Array.from({ length: BL.L }, () => g.int(0, BL.NL - 1)) : null, m = g.int(0, BL.L - 1); return { keys, labels, m }; }
  function blBatch(g, n, task) {
    const { d } = blDims(task), nl = task === 'A' ? BL.NL : 0, X = new Float64Array(n * BL.T * d), y = new Int32Array(n), ms = new Int32Array(n), ex = [];
    for (let b = 0; b < n; b++) { const e = blExample(g, task), o = b * BL.T * d; for (let t = 0; t < BL.L; t++) { X[o + t * d + e.keys[t]] = 1; if (task === 'A') X[o + t * d + BL.V + e.labels[t]] = 1; X[o + t * d + BL.V + nl + t] = 1; } X[o + BL.L * d + e.keys[e.m]] = 1; X[o + BL.L * d + BL.V + nl + BL.L] = 1; y[b] = task === 'A' ? e.labels[e.m] : e.m; ms[b] = e.m; ex.push(e); }
    return { X, y, m: ms, n, ex };
  }
  function blInit(task, seed = 7) { const { d, nOut } = blDims(task), g = rngOf(seed), mat = (r0, c0) => { const a = new Float64Array(r0 * c0); for (let i = 0; i < r0 * c0; i++) a[i] = g.normal() * 0.3; return a; }; return { WQ: mat(d, BL.DH), WK: mat(d, BL.DH), WV: mat(d, BL.DH), Wout: mat(BL.DH, nOut), bout: new Float64Array(nOut) }; }
  function blForward(P, B, task) {
    const { d, nOut } = blDims(task), T = BL.T, DH = BL.DH, n = B.n, sq = Math.sqrt(DH);
    const q = new Float64Array(n * DH), K = new Float64Array(n * T * DH), Vv = new Float64Array(n * T * DH), a = new Float64Array(n * T), o = new Float64Array(n * DH), pz = new Float64Array(n * nOut);
    let loss = 0;
    for (let b = 0; b < n; b++) {
      const xo = b * T * d;
      for (let t = 0; t < T; t++) for (let e = 0; e < DH; e++) { let sk = 0, sv = 0; for (let x = 0; x < d; x++) { const xv = B.X[xo + t * d + x]; if (xv) { sk += xv * P.WK[x * DH + e]; sv += xv * P.WV[x * DH + e]; } } K[(b * T + t) * DH + e] = sk; Vv[(b * T + t) * DH + e] = sv; }
      for (let e = 0; e < DH; e++) { let s = 0; for (let x = 0; x < d; x++) { const xv = B.X[xo + (T - 1) * d + x]; if (xv) s += xv * P.WQ[x * DH + e]; } q[b * DH + e] = s; }
      let mx = -Infinity; const sc = new Array(T);
      for (let t = 0; t < T; t++) { let s = 0; for (let e = 0; e < DH; e++) s += K[(b * T + t) * DH + e] * q[b * DH + e]; sc[t] = s / sq; if (sc[t] > mx) mx = sc[t]; }
      let z = 0; for (let t = 0; t < T; t++) { a[b * T + t] = Math.exp(sc[t] - mx); z += a[b * T + t]; } for (let t = 0; t < T; t++) a[b * T + t] /= z;
      for (let e = 0; e < DH; e++) { let s = 0; for (let t = 0; t < T; t++) s += a[b * T + t] * Vv[(b * T + t) * DH + e]; o[b * DH + e] = s; }
      let zm = -Infinity; const lg = new Array(nOut);
      for (let k = 0; k < nOut; k++) { let s = P.bout[k]; for (let e = 0; e < DH; e++) s += o[b * DH + e] * P.Wout[e * nOut + k]; lg[k] = s; if (s > zm) zm = s; }
      let zz = 0; for (let k = 0; k < nOut; k++) { pz[b * nOut + k] = Math.exp(lg[k] - zm); zz += pz[b * nOut + k]; } for (let k = 0; k < nOut; k++) pz[b * nOut + k] /= zz;
      loss -= Math.log(pz[b * nOut + B.y[b]]);
    }
    return { loss: loss / n, q, K, Vv, a, o, pz };
  }
  function blBackward(P, B, task, c0) {
    const { d, nOut } = blDims(task), T = BL.T, DH = BL.DH, n = B.n, sq = Math.sqrt(DH);
    const g = { WQ: new Float64Array(P.WQ.length), WK: new Float64Array(P.WK.length), WV: new Float64Array(P.WV.length), Wout: new Float64Array(P.Wout.length), bout: new Float64Array(nOut) };
    for (let b = 0; b < n; b++) {
      const dz = new Array(nOut); for (let k = 0; k < nOut; k++) dz[k] = (c0.pz[b * nOut + k] - (k === B.y[b] ? 1 : 0)) / n;
      const dout = new Array(DH).fill(0);
      for (let e = 0; e < DH; e++) for (let k = 0; k < nOut; k++) { g.Wout[e * nOut + k] += c0.o[b * DH + e] * dz[k]; dout[e] += dz[k] * P.Wout[e * nOut + k]; }
      for (let k = 0; k < nOut; k++) g.bout[k] += dz[k];
      const da = new Array(T); let sAd = 0;
      for (let t = 0; t < T; t++) { let s = 0; for (let e = 0; e < DH; e++) s += c0.Vv[(b * T + t) * DH + e] * dout[e]; da[t] = s; sAd += c0.a[b * T + t] * s; }
      const xo = b * T * d, dq = new Array(DH).fill(0);
      for (let t = 0; t < T; t++) {
        const at = c0.a[b * T + t], ds = at * (da[t] - sAd);
        for (let e = 0; e < DH; e++) { dq[e] += (ds * c0.K[(b * T + t) * DH + e]) / sq; const dK = (ds * c0.q[b * DH + e]) / sq, dV = at * dout[e]; for (let x = 0; x < d; x++) { const xv = B.X[xo + t * d + x]; if (xv) { g.WK[x * DH + e] += xv * dK; g.WV[x * DH + e] += xv * dV; } } }
      }
      for (let x = 0; x < d; x++) { const xv = B.X[xo + (T - 1) * d + x]; if (xv) for (let e = 0; e < DH; e++) g.WQ[x * DH + e] += xv * dq[e]; }
    }
    return g;
  }
  /** pelatih: data IMG.rng(8) berkelanjutan, Adam (β 0,9/0,999, ε 1e-8, koreksi bias); probe IMG.rng(9) × 4 */
  function blTrainer(task, lr = 0.05) {
    const P = blInit(task), mom = {}, vel = {}, keys = ['WQ', 'WK', 'WV', 'Wout', 'bout'];
    keys.forEach((k) => { mom[k] = new Float64Array(P[k].length); vel[k] = new Float64Array(P[k].length); });
    const gd = rngOf(8), probe = blBatch(rngOf(9), 4, task), tr = { task, P, step: 0, lr, losses: [], probeHist: [], probe, first: null };
    tr.stepOnce = () => {
      const B = blBatch(gd, 32, task), c0 = blForward(P, B, task), g = blBackward(P, B, task, c0); tr.step++;
      const t = tr.step, b1c = 1 - 0.9 ** t, b2c = 1 - 0.999 ** t;
      keys.forEach((k) => { const p = P[k], m = mom[k], v = vel[k], gg = g[k]; for (let i = 0; i < p.length; i++) { m[i] = 0.9 * m[i] + 0.1 * gg[i]; v[i] = 0.999 * v[i] + 0.001 * gg[i] * gg[i]; p[i] -= (tr.lr * (m[i] / b1c)) / (Math.sqrt(v[i] / b2c) + 1e-8); } });
      tr.losses.push(c0.loss); if (tr.first == null) tr.first = c0.loss;
      const cp = blForward(P, probe, task), nOut = blDims(task).nOut;
      let ok = 0; const rows = []; for (let b = 0; b < 4; b++) { let am = 0; for (let k = 1; k < nOut; k++) if (cp.pz[b * nOut + k] > cp.pz[b * nOut + am]) am = k; ok += am === probe.y[b] ? 1 : 0; rows.push(Array.from(cp.a.subarray(b * BL.T, (b + 1) * BL.T))); }
      tr.probeHist.push(rows); tr.probeOk = ok;
      return c0.loss;
    };
    tr.evaluate = (n = 1000) => { const E = blBatch(rngOf(123), n, task), ce = blForward(P, E, task), nOut = blDims(task).nOut; let ok = 0, att = 0; for (let b = 0; b < n; b++) { let am = 0; for (let k = 1; k < nOut; k++) if (ce.pz[b * nOut + k] > ce.pz[b * nOut + am]) am = k; ok += am === E.y[b] ? 1 : 0; att += ce.a[b * BL.T + E.m[b]]; } return { loss: ce.loss, acc: ok / n, cocok: att / n }; };
    return tr;
  }
  VAI.lab('lab-attention-belajar', (el) => {
    const { c, r } = kit(el);
    let tr = null, running = false, visible = true, ev = null;
    const task = () => c('task').dataset.value || 'A';
    const lossP = Plot.mount(r('loss'), ({ ctx, w, h, theme }) => {
      if (!tr) return;
      const a = Plot.area(w, h, { l: 42, r: 10, t: 26, b: 34 }), max = blDims(tr.task).steps, ys = tr.losses;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, max], y: [0, 2], theme, xlabel: 'langkah', ylabel: 'loss (nat)', xticks: 4, yticks: 4 });
      const ref = BL_REF[tr.task]; Plot.line(ctx, ref.map((_, i) => (i ? i * 10 : 1)), ref, sx, sy, { color: theme.muted, width: 1.4, dash: [4, 4], clip: a });
      if (ys.length) Plot.line(ctx, ys.map((_, i) => i + 1), ys.map((v) => Math.min(2, v)), sx, sy, { color: theme.accent, width: 2, clip: a });
      Plot.legendWrap(ctx, [{ label: 'live di browser', color: theme.accent }, { label: 'acuan Python', color: theme.muted, dash: [4, 4] }], a.x0 + a.w * 0.34, a.y0 + a.h * 0.5, a.w * 0.64, theme);
      const lnK = Math.log(blDims(tr.task).nOut); ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = theme.muted; ctx.beginPath(); ctx.moveTo(a.x0, sy(lnK)); ctx.lineTo(a.x1, sy(lnK)); ctx.stroke(); ctx.restore();
      Plot.text(ctx, `ln ${blDims(tr.task).nOut} = ${fx(lnK, 3)} (tebakan acak)`, a.x1 - 4, sy(lnK) - 4, { theme, size: 10.5, align: 'right', color: theme.muted });
      Plot.text(ctx, `tugas ${tr.task} · langkah ${tr.step}`, a.x0, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
    }, { height: 230 });
    const nowP = Plot.mount(r('now'), ({ ctx, w, h, theme }) => {
      if (!tr) return;
      const pi = +c('probe').value, row = tr.probeHist.length ? tr.probeHist[tr.probeHist.length - 1][pi] : null, m = tr.probe.m[pi];
      const a = { x0: 34, x1: w - 8, y0: 26, y1: h - 40 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      Plot.text(ctx, `bobot query → 7 posisi (probe ${pi + 1})`, 4, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const { sy } = Plot.axes(ctx, a, { x: [0, 7], y: [0, 1], theme, xticks: [], yticks: [0, 0.5, 1] });
      const bw = a.w / 7;
      for (let t = 0; t < 7; t++) { const v0 = row ? row[t] : 1 / 7, x = a.x0 + t * bw; ctx.fillStyle = t === m ? theme.accent : theme.violet; ctx.globalAlpha = row ? 0.85 : 0.3; ctx.fillRect(x + bw * 0.15, sy(v0), bw * 0.7, a.y1 - sy(v0)); ctx.globalAlpha = 1; Plot.text(ctx, t < 6 ? `p${t}` : 'q', x + bw / 2, a.y1 + 14, { theme, size: 11, align: 'center', mono: true, color: t === m ? theme.accent : theme.muted }); if (row) Plot.text(ctx, fx(v0, 2), x + bw / 2, sy(v0) - 4, { theme, size: 10.5, align: 'center', mono: true, color: theme.ink }); }
      Plot.text(ctx, `target: posisi ${m}${tr.task === 'A' ? ` (label ${tr.probe.y[pi]})` : ''}`, a.x0, h - 8, { theme, size: 11.5, color: theme.accent });
    }, { height: 230 });
    const mapP = Plot.mount(r('map'), ({ ctx, w, h, theme }) => {
      if (!tr) return;
      const pi = +c('probe').value, max = blDims(tr.task).steps, m = tr.probe.m[pi], x0 = 44, x1 = w - 8, y0 = 22, y1 = h - 22, rh = (y1 - y0) / 7, cw = (x1 - x0) / max;
      Plot.text(ctx, `peta bobot probe ${pi + 1} sepanjang training (baris = posisi, kolom = langkah)`, 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      for (let t = 0; t < 7; t++) { Plot.text(ctx, t < 6 ? `p${t}` : 'q', x0 - 6, y0 + (t + 0.5) * rh + 4, { theme, size: 11, align: 'right', mono: true, color: t === m ? theme.accent : theme.muted }); ctx.fillStyle = theme.panel2; ctx.fillRect(x0, y0 + t * rh, x1 - x0, rh - 1); }
      tr.probeHist.forEach((rows, s) => { for (let t = 0; t < 7; t++) { const cc = Plot.cmap('viridis', rows[pi][t]); ctx.fillStyle = Plot.rgb(cc); ctx.fillRect(x0 + s * cw, y0 + t * rh, Math.ceil(cw), rh - 1); } });
      ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.5; ctx.strokeRect(x0 + 0.5, y0 + m * rh + 0.5, x1 - x0 - 1, rh - 2);
      Plot.text(ctx, '0', x0, h - 6, { theme, size: 10.5, mono: true, color: theme.muted }); Plot.text(ctx, String(max), x1, h - 6, { theme, size: 10.5, mono: true, align: 'right', color: theme.muted });
    }, { height: 170 });
    const info = () => {
      const pi = +c('probe').value, e = tr.probe.ex[pi];
      const ctxs = e.keys.map((k, t) => (tr.task === 'A' ? `(k${k}, ℓ${e.labels[t]})` : `k${k}`)).join(' ');
      r('info').innerHTML = `<h4>Probe ${pi + 1}</h4><p class="small" style="margin:0 0 4px">konteks p0–p5: <code>${ctxs}</code></p><p class="small mb0">query q membawa kunci <code>k${e.keys[e.m]}</code> → target ${tr.task === 'A' ? `label <b>ℓ${e.labels[e.m]}</b> (dari posisi ${e.m})` : `posisi <b>${e.m}</b>`}</p>`;
    };
    const read = () => {
      const pi = +c('probe').value, last = tr.probeHist.length ? tr.probeHist[tr.probeHist.length - 1][pi][tr.probe.m[pi]] : null;
      r('out').innerHTML = stat(id(tr.step, 0) + ' / ' + blDims(tr.task).steps, 'langkah', 'acc') + stat(tr.losses.length ? fx(tr.losses[tr.losses.length - 1], 4) : '–', 'loss batch') + stat(tr.step ? `${tr.probeOk}/4` : '–', 'probe benar') + stat(last == null ? '–' : fx(last, 3), 'bobot ke posisi cocok (probe)', 'cyan') + (ev ? stat(`${id(ev.acc * 100, 1)}% · ${fx(ev.cocok, 4)}`, 'evaluasi 1.000 contoh: akurasi · bobot ke posisi cocok', ev.cocok < 0.1 ? 'red' : '') : '') + stat(id(Object.values(tr.P).reduce((s, a) => s + a.length, 0), 0), 'parameter');
    };
    const redraw = () => { lossP.redraw(); nowP.redraw(); mapP.redraw(); read(); };
    const reset = () => { running = false; c('run').textContent = 'Mulai'; ev = null; tr = blTrainer(task(), +c('lr').value); info(); redraw(); };
    const loop = () => {
      if (!running || !visible) return;
      const max = blDims(tr.task).steps, k = +c('speed').value;
      tr.lr = +c('lr').value;
      for (let i = 0; i < k && tr.step < max; i++) tr.stepOnce();
      if (tr.step >= max) { running = false; c('run').textContent = 'Selesai · ulangi untuk melatih lagi'; ev = tr.evaluate(); redraw(); return; }
      redraw(); requestAnimationFrame(loop);
    };
    watch(el, (vv) => { visible = vv; if (vv && running) requestAnimationFrame(loop); });
    c('run').addEventListener('click', () => { if (tr.step >= blDims(tr.task).steps) { reset(); } running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('reset').addEventListener('click', reset);
    c('task').addEventListener('change', reset);
    c('probe').addEventListener('change', () => { info(); redraw(); });
    reset();
  });

  /* ---------- selftest: nilai acuan dari riset R10 §7 / skrip Python, bukan dari kode lab ini ---------- */
  (VAI.m10 = VAI.m10 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const maxd = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
    const out = [];
    // Lab 10.1
    const D = QKV_DEF, r1 = qkvCompute(D.Q, D.K, D.V), r2 = qkvCompute(D.Q, D.K, D.V, { causal: true });
    out.push(row('lab-qkv-kalkulator', 'A baris budi = [0,307196; 0,186324; 0,506480] (selisih maks)', maxd(r1.A[0], [0.307196, 0.186324, 0.50648]), 0, 1e-6));
    out.push(row('lab-qkv-kalkulator', 'O baris budi = [0,614392; 0,372647; 1,012961; 1] (selisih maks)', maxd(r1.O[0], [0.614392, 0.372647, 1.012961, 1]), 0, 1e-6));
    out.push(row('lab-qkv-kalkulator', 'causal: A baris makan = [0,268941; 0,731059; 0]', maxd(r2.A[1], [0.268941, 0.731059, 0]), 0, 1e-6));
    out.push(row('lab-qkv-kalkulator', 'causal: O baris budi = v_budi [2; 0; 0; 1]', maxd(r2.O[0], [2, 0, 0, 1]), 0, 1e-12));
    const rz = qkvCompute(D.Q.map((x) => x.map(() => 0)), D.K, D.V);
    out.push(row('lab-qkv-kalkulator', 'Q = 0 → baris seragam ⅓, O budi = 0,6667', maxd(rz.O[0].slice(0, 3), [2 / 3, 2 / 3, 2 / 3]), 0, 1e-9));
    out.push(row('lab-qkv-kalkulator', 'pengali Q = 10: A budi = [0,006693; 0,000045; 0,993262]', maxd(qkvCompute(D.Q, D.K, D.V, { mul: 10 }).A[0], [0.006693, 0.000045, 0.993262]), 0, 1e-6));
    const Q4 = [[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1]], K4 = [[1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]], I4 = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 1 : 0))), r4 = qkvCompute(Q4, K4, I4, { causal: true });
    out.push(row('lab-qkv-kalkulator', '4 token causal: A baris 3 = [0,1425; 0,2350; 0,2350; 0,3875]', maxd(r4.A[3], [0.1425, 0.235, 0.235, 0.3875]), 0, 1e-4));
    out.push(row('lab-qkv-kalkulator', 'larang diagonal: baris 0 kosong → keluaran 0 (SDPA)', qkvCompute(D.Q, D.K, D.V, { causal: true, nodiag: true }).O[0].reduce((a, b) => a + Math.abs(b), 0), 0, 0));
    // Lab 10.2
    const g0 = rngOf(2017), five = [g0.normal(), g0.normal(), g0.normal(), g0.normal(), g0.normal()];
    out.push(row('lab-akar-d', 'paritas IMG.rng(2017): 5 normal pertama (selisih maks)', maxd(five, [0.71617201131, 0.061789826125, -0.384444721827, 0.229256267386, -1.124299669028]), 0, 1e-10));
    const s64 = simAkar(64), s1k = simAkar(1024);
    out.push(row('lab-akar-d', 'd_k = 64: sd skor mentah (R10: 8,106)', s64.sdRaw, 8.105954, 1e-3));
    out.push(row('lab-akar-d', 'd_k = 64: entropy tanpa / dengan pembagi (0,3898 / 2,3370)', Math.abs(s64.raw.H - 0.3898) + Math.abs(s64.scaled.H - 2.337), 0, 2e-3));
    out.push(row('lab-akar-d', 'd_k = 64: % jenuh tanpa pembagi (0,31)', s64.raw.frac, 0.31, 1e-9));
    out.push(row('lab-akar-d', 'd_k = 1.024: entropy / p_maks / ‖J‖ tanpa (0,1250 / 0,9493 / 0,0714)', Math.abs(s1k.raw.H - 0.125) + Math.abs(s1k.raw.pmax - 0.9493) + Math.abs(s1k.raw.J - 0.0714), 0, 3e-3));
    out.push(row('lab-akar-d', 'd_k = 1.024: % jenuh tanpa / dengan (0,69 / 0)', Math.abs(s1k.raw.frac - 0.69) + s1k.scaled.frac, 0, 1e-9));
    out.push(row('lab-akar-d', 'd_k = 1.024: entropy dan ‖J‖ dengan pembagi (2,3656 / 0,3063)', Math.abs(s1k.scaled.H - 2.3656) + Math.abs(s1k.scaled.J - 0.3063), 0, 2e-3));
    out.push(row('lab-akar-d', '‖J‖_F softmax seragam 16 posisi (R10: 0,2421)', jacFro(new Array(16).fill(1 / 16)), 0.2421, 1e-4));
    // Lab 10.3
    out.push(row('lab-causal-mask', 'π stasioner = [0,304348; 0,326087; 0,369565]', maxd(MK_PI, [0.304348, 0.326087, 0.369565]), 0, 1e-6));
    out.push(row('lab-causal-mask', 'loss_train(0) = lantai jujur 0,983321', lossTrain(0), 0.983321, 1e-6));
    out.push(row('lab-causal-mask', 'loss_train(0,5 / 0,9 / 0,99) = 0,359445 / 0,061698 / 0,005993', Math.abs(lossTrain(0.5) - 0.359445) + Math.abs(lossTrain(0.9) - 0.061698) + Math.abs(lossTrain(0.99) - 0.005993), 0, 3e-6));
    out.push(row('lab-causal-mask', 'loss_generasi(0,5 / 0,9 / 0,99) = 1,340105 / 2,534839 / 4,338246', Math.abs(lossGen(0.5) - 1.340105) + Math.abs(lossGen(0.9) - 2.534839) + Math.abs(lossGen(0.99) - 4.338246), 0, 3e-6));
    // Lab 10.4
    const m1 = mhaHand('ABCABD');
    out.push(row('lab-multihead-subruang', 'ABCABD head 1 baris 3 = [0,0008; 0,0008; 0,9977; 0,0008]', maxd(m1.A[0][3].slice(0, 4), [0.000779, 0.000779, 0.997664, 0.000779]), 0, 1e-5));
    out.push(row('lab-multihead-subruang', 'ABCABD head 2 baris 3: skor mentah [48; −8; −16; 24]', maxd(m1.raw[1][3].slice(0, 4), [48, -8, -16, 24]), 0, 1e-12));
    out.push(row('lab-multihead-subruang', 'ABCABD head 2 baris 3 → posisi 0 (bobot 1,000)', m1.A[1][3][0], 0.999978, 1e-5));
    out.push(row('lab-multihead-subruang', 'ABCABD head 2 baris 5 = [0,0272; 0,0008; …; 0,9721]', Math.abs(m1.A[1][5][0] - 0.027159) + Math.abs(m1.A[1][5][5] - 0.97206), 0, 2e-5));
    const m2 = mhaHand('AABB'), m3 = mhaHand('DCBAD');
    out.push(row('lab-multihead-subruang', 'AABB head 2 baris 1 / baris 3 = 0,9728 ke salinan awal', Math.abs(m2.A[1][1][0] - 0.9728) + Math.abs(m2.A[1][3][2] - 0.9728), 0, 2e-4));
    out.push(row('lab-multihead-subruang', 'DCBAD head 2 baris 4 → posisi 0 (1,0)', m3.A[1][4][0], 1, 1e-4));
    // Lab 10.5
    out.push(row('lab-kompleksitas', 'memori fp16 T = 1.024 / 8.192 / 131.072 / 1.048.576 (byte persis)', [1024, 8192, 131072, 1048576].every((T, k) => biaya(T, 768, 1).mem === [2097152n, 134217728n, 34359738368n, 2199023255552n][k]) ? 1 : 0, 1, 0));
    const f1 = biaya(1024, 768, 12), f2 = biaya(8192, 768, 12), f3 = biaya(1536, 768, 12);
    out.push(row('lab-kompleksitas', 'FLOPs T = 1.024, d = 768: 4.831.838.208 / 3.221.225.472 / 2.415.919.104', Math.abs(f1.proj - 4831838208) + Math.abs(f1.attn - 3221225472) + Math.abs(f1.rnn - 2415919104), 0, 0));
    out.push(row('lab-kompleksitas', 'FLOPs T = 8.192: 38.654.705.664 / 206.158.430.208', Math.abs(f2.proj - 38654705664) + Math.abs(f2.attn - 206158430208), 0, 0));
    out.push(row('lab-kompleksitas', 'impas T = 1.536 = 2d: kedua suku 7.247.757.312', Math.abs(f3.proj - 7247757312) + Math.abs(f3.attn - 7247757312), 0, 0));
    out.push(row('lab-kompleksitas', 'GPT-2 small T = 1.024, h = 12, L = 12, fp16 = 301.989.888 byte', Number(biaya(1024, 768, 12, 12, 1, 2).mem), 301989888, 0));
    // Lab 10.6
    const A = ASSET();
    if (A) {
      const vec = [['panjang', 4, 11, 9, [0, 0, 0, 0, 0, 0, 0, 0, 255, 0]], ['induksi', 5, 5, 12, [8, 0, 0, 232, 1, 0, 0, 0, 0, 13, 0, 0, 0]], ['ioi', 9, 9, 14, [46, 4, 170, 1, 18, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0]], ['ioi', 8, 6, 14, [34, 0, 8, 1, 8, 0, 0, 1, 1, 0, 201, 0, 1, 1, 0]], ['nama-berulang', 3, 0, 10, [25, 224, 0, 0, 0, 1, 0, 0, 0, 0, 5]], ['pengulangan-acak', 5, 5, 10, [8, 1, 0, 2, 244, 0, 0, 0, 0, 0, 1]]];
      vec.forEach(([k, l, h, i, exp]) => out.push(row('lab-attention-arcs-3d', `aset ${k}, head ${l}.${h}, baris ${i} = vektor uji R10 (uint8)`, maxd(attnRowU8(findSent(k), l, h, i), exp), 0, 0)));
      out.push(row('lab-attention-arcs-3d', 'total byte uint8 16 kalimat = 278.208', A.sentences.reduce((s, x) => s + sentBytes(x).length, 0), 278208, 0));
      out.push(row('lab-attention-arcs-3d', 'skor previous-token 4.11 = 0,983 (peringkat 1)', A.scores.prev[4 * 12 + 11] + (scoreRank('prev', 59).rank === 1 ? 0 : 9), 0.983, 1e-9));
      out.push(row('lab-attention-arcs-3d', 'DLA IOI head 10.7 = −2,248; 9.9 = +2,125', Math.abs(A.ioi.dla[10 * 12 + 7] + 2.248) + Math.abs(A.ioi.dla[9 * 12 + 9] - 2.125), 0, 1e-9));
    }
    // Lab 10.7
    const e0 = blExample(rngOf(8), 'A');
    out.push(row('lab-attention-belajar', 'paritas data IMG.rng(8): kunci [1,5,3,6,2,4], label [3,0,2,0,2,0], m = 3', e0.keys.join() === '1,5,3,6,2,4' && e0.labels.join() === '3,0,2,0,2,0' && e0.m === 3 ? 1 : 0, 1, 0));
    const P0 = blInit('A');
    out.push(row('lab-attention-belajar', 'paritas init IMG.rng(7): W_Q[0][0..2] = 0,827811896; 0,339594336; −0,020415407', maxd(Array.from(P0.WQ.subarray(0, 3)), [0.827811896, 0.339594336, -0.020415407]), 0, 1e-9));
    const B0 = blBatch(rngOf(8), 32, 'A'), c0 = blForward(P0, B0, 'A'), g0b = blBackward(P0, B0, 'A', c0), eps = 1e-6, P1 = blInit('A'), P2 = blInit('A');
    P1.WQ[0] += eps; P2.WQ[0] -= eps;
    const num = (blForward(P1, B0, 'A').loss - blForward(P2, B0, 'A').loss) / (2 * eps);
    out.push(row('lab-attention-belajar', 'gradien manual dL/dW_Q[0][0] = beda hingga (relatif)', Math.abs(num - g0b.WQ[0]) / Math.max(1e-12, Math.abs(num)), 0, 1e-5));
    const trA = blTrainer('A'); for (let s = 0; s < 400; s++) trA.stepOnce(); const evA = trA.evaluate();
    out.push(row('lab-attention-belajar', 'tugas A: loss langkah 1 = 1,4188', trA.first, 1.4188, 1e-3));
    out.push(row('lab-attention-belajar', 'tugas A: loss langkah 50 = 0,0101', trA.losses[49], 0.0101, 2e-3));
    out.push(row('lab-attention-belajar', 'tugas A: evaluasi akurasi 1,0 dan bobot ke posisi cocok 0,9365', Math.abs(evA.acc - 1) + Math.abs(evA.cocok - 0.9365), 0, 3e-3));
    const trB = blTrainer('B'); for (let s = 0; s < 300; s++) trB.stepOnce(); const evB = trB.evaluate();
    out.push(row('lab-attention-belajar', 'tugas B: loss langkah 1 = 1,8073', trB.first, 1.8073, 1e-3));
    out.push(row('lab-attention-belajar', 'tugas B: akurasi 1,0 tetapi bobot ke posisi cocok 0,0025', Math.abs(evB.acc - 1) + Math.abs(evB.cocok - 0.0025), 0, 3e-3));
    return out;
  };
})();
