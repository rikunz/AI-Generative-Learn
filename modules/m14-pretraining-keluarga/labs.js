/* =========================================================================
   M14 · Paradigma Pretraining — lab interaktif.
   - lab-tiga-objektif, lab-mask-visibilitas, hero: dihitung di browser. RNG mulberry32 (TXT.rng) identik dengan
     project/llm_mini/rng.py, jadi keputusan acak sama persis dengan code/tiga_objektif.py.
   - lab-isi-kata, lab-icl: aset nyata praterhitung (assets/models/fillmask-contoh.js, icl-kurva.js), dibuat
     code/fillmask_cpu.py, code/icl_cpu.py, code/buat_aset.py (inferensi CPU 25 Des 2026, bukan training).
   - lab-pohon-keluarga-3d: 68 simpul + 72 garis bersumber dari riset R14 (sidecar pohon_keluarga, 24 Des 2026).
   Selftest: VAI.m14.selftest().
   ========================================================================= */
(function () {
  'use strict';
  VAI.m14 = VAI.m14 || {};
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  /** angka gaya Indonesia: koma desimal, titik ribuan, minus tipografis */
  const nf = (v, d = 2) => { if (!isFinite(v)) return '–'; const s = Math.abs(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }); return (v < 0 && s !== '0' ? '−' : '') + s; };
  /** desimal tetap: fx(0.5, 3) → "0,500" */
  const fx = (v, d) => { const r = Math.abs(v) < 0.5 * 10 ** -d ? 0 : v; const s = Math.abs(r).toFixed(d).replace('.', ','); return (r < 0 ? '−' : '') + s; };
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const BULAN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'];
  const tgl = (iso) => { const [y, m, d] = String(iso).split('-').map(Number); return `${d} ${BULAN[m - 1]} ${y}`; };
  /** akurasi kelipatan 1/80 ditulis persis (maks. 4 desimal): 0,8125 · 0,975 · 1 */
  const acc = (v) => nf(v, 4);
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* =====================================================================
     Inti tiga objektif (kembar code/tiga_objektif.py; dipakai hero, lab, selftest)
     ===================================================================== */
  const TOKRE = /[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu;
  const tokenize = (s) => String(s).match(TOKRE) || [];
  const rnd = (x) => Math.floor(x + 0.5);
  const pyRound = (x) => { const f = Math.floor(x), d = x - f; if (Math.abs(d - 0.5) < 1e-12) return f % 2 === 0 ? f : f + 1; return Math.round(x); };
  const VOCAB = ['rumah', 'buku', 'air', 'jalan', 'merah', 'besar', 'makan', 'tidur', 'pohon', 'kota', 'hujan', 'kucing', 'the', 'dog', 'river', 'green', 'small', 'run', 'book', 'city', 'rain', 'table', 'happy', 'blue'];
  const shuffle = (a, rng) => { for (let i = a.length - 1; i > 0; i--) { const j = rng.int(0, i); const t = a[i]; a[i] = a[j]; a[j] = t; } return a; };
  /** masked LM gaya create_pretraining_data.py: jumlah target pasti, keputusan 80/10/10 dalam urutan acak */
  const mlmBert = (tokens, seed, p = 0.15, maxPred = 20) => {
    const rng = TXT.rng(seed), n = tokens.length, num = Math.min(maxPred, Math.max(1, rnd(n * p)));
    const cand = shuffle(Array.from({ length: n }, (_, i) => i), rng), out = tokens.slice(), dec = {};
    for (const idx of cand.slice(0, num)) {
      if (rng.uniform() < 0.8) { out[idx] = '[MASK]'; dec[idx] = 'MASK'; }
      else if (rng.uniform() < 0.5) dec[idx] = 'tetap';
      else { const w = VOCAB[rng.int(0, VOCAB.length - 1)]; out[idx] = w; dec[idx] = 'acak:' + w; }
    }
    return { num: Math.min(num, n), raw: Math.max(1, rnd(n * p)), dec, out };
  };
  /** partisi acak num item menjadi k segmen (setara _random_segmentation T5); segmen kosong di akhir bila k > num */
  const segment = (num, k, rng) => { const marks = shuffle(Array.from({ length: Math.max(0, num - 1) }, (_, i) => (i < k - 1 ? 1 : 0)), rng), lens = [1]; for (const m of marks) { if (m) lens.push(1); else lens[lens.length - 1]++; } while (lens.length < k) lens.push(0); return lens; };
  /** span corruption T5 (random_roll = false) */
  const spanT5 = (tokens, seed, d = 0.15, m = 3) => {
    const rng = TXT.rng(seed), n = tokens.length;
    if (n < 2) return { err: 'butuh minimal 2 token' };
    const nN = Math.min(Math.max(rnd(n * d), 1), n - 1), nS = Math.max(rnd(nN / m), 1);
    const noise = segment(nN, nS, rng), keep = segment(n - nN, nS, rng), inp = [], tgt = [], mask = [];
    let i = 0;
    for (let s = 0; s < nS; s++) {
      for (let q = 0; q < keep[s]; q++) { inp.push({ t: tokens[i + q], k: 'keep', pos: i + q }); mask.push(0); }
      i += keep[s];
      inp.push({ t: `<extra_id_${s}>`, k: 'sen' }); tgt.push({ t: `<extra_id_${s}>`, k: 'sen' });
      for (let q = 0; q < noise[s]; q++) { tgt.push({ t: tokens[i + q], k: 'noise', pos: i + q }); mask.push(1); }
      i += noise[s];
    }
    inp.push({ t: '</s>', k: 'eos' }); tgt.push({ t: '</s>', k: 'eos' });
    return { nN, nS, noise, keep, inp, tgt, mask };
  };
  const counts = (T, p = 0.15, d = 0.15, m = 3) => { const nN = Math.min(Math.max(rnd(T * d), 1), T - 1), nS = Math.max(rnd(nN / m), 1); return { T, causal: T, mlm: Math.max(1, rnd(T * p)), nN, nS, t5t: nN + nS + 1, t5i: T - nN + nS + 1 }; };
  VAI.m14.core = { tokenize, mlmBert, spanT5, counts };

  /* ---------- visibilitas attention ---------- */
  const VIS = {
    encoder: () => 1,
    decoder: (i, j) => (j <= i ? 1 : 0),
    prefix: (i, j, P) => (j < P || j <= i ? 1 : 0),
  };
  const mat = (R, C, f) => Array.from({ length: R }, (_, i) => Array.from({ length: C }, (_, j) => f(i, j)));
  const sum = (M) => M.reduce((a, row) => a + row.reduce((b, v) => b + v, 0), 0);
  const visCount = (arch, T, S, P) => {
    if (arch === 'encdec') return sum(mat(S, S, VIS.encoder)) + sum(mat(T, T, VIS.decoder)) + sum(mat(T, S, VIS.encoder));
    if (arch === 'prefix') return sum(mat(T, T, (i, j) => VIS.prefix(i, j, P)));
    return sum(mat(T, T, VIS[arch]));
  };

  /* =====================================================================
     HERO — satu kalimat, tiga objektif; seed MLM berganti tiap 2,6 detik
     ===================================================================== */
  const HERO_TOK = tokenize('Thank you for inviting me to your party last week .');
  VAI.lab('hero-m14', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Kalimat Thank you for inviting me to your party last week dalam tiga baris: causal LM menandai semua 11 token sebagai target, masked LM hanya 2 token, span corruption T5 menutup 2 token terakhir');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; el.appendChild(cap);
    const ctx = cv.getContext('2d'); let w = 300, h = 300, seed = 1, visible = true, timer = 0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const layout = (toks, fs, maxW) => { ctx.font = `600 ${fs}px ${Plot.theme().mono}`; const pad = Math.round(fs * 0.45), gap = Math.round(fs * 0.35), out = []; let x = 0, line = 0; toks.forEach((t) => { const tw = ctx.measureText(t.label).width + 2 * pad; if (x + tw > maxW && x > 0) { line++; x = 0; } out.push({ ...t, x, line, w: tw }); x += tw + gap; }); return { boxes: out, lines: line + 1 }; };
    const draw = () => {
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const mlm = mlmBert(HERO_TOK, seed), sp = spanT5(HERO_TOK, seed), T = HERO_TOK.length;
      const rows = [
        { title: `Causal LM: ${T} target`, color: th.accent, toks: HERO_TOK.map((t) => ({ label: t, kind: 'tgt' })) },
        { title: `Masked LM: ${mlm.num} target (seed ${seed})`, color: th.red, toks: HERO_TOK.map((t, i) => { const d = mlm.dec[i]; return { label: d ? (d === 'MASK' ? '[MASK]' : d === 'tetap' ? t : d.slice(5)) : t, kind: d ? (d === 'MASK' ? 'mask' : d === 'tetap' ? 'keep' : 'rand') : 'off' }; }) },
        { title: `Span T5: ${sp.nN} token asli + ${sp.nS} sentinel + EOS`, color: th.green, toks: HERO_TOK.map((t, i) => ({ label: t, kind: sp.mask[i] ? 'noise' : 'off' })) },
      ];
      const maxW = w - 28; let fs = 14; let lay = rows.map((r) => layout(r.toks, fs, maxW));
      const need = () => 40 + rows.length * 30 + lay.reduce((a, l) => a + l.lines * (fs + 16), 0) + 40;
      while (fs > 10 && need() > h) { fs--; lay = rows.map((r) => layout(r.toks, fs, maxW)); }
      let y = 26;
      Plot.text(ctx, Plot.fitText(ctx, ['Satu kalimat, tiga objektif: siapa yang menyumbang loss?', 'Satu kalimat, tiga objektif'], w - 24, { size: 13, weight: 700, theme: th }), 14, y, { theme: th, size: 13, weight: 700, color: th.ink });
      y += 16;
      rows.forEach((r, ri) => {
        y += 20; Plot.text(ctx, r.title, 14, y, { theme: th, size: 12.5, weight: 700, color: r.color }); y += 8;
        const bh = fs + 12;
        lay[ri].boxes.forEach((b) => {
          const bx = 14 + b.x, by = y + b.line * (bh + 6);
          const col = { tgt: th.accent, mask: th.red, rand: th.orange, keep: th.yellow, noise: th.green, off: th.line2 }[b.kind];
          ctx.save(); ctx.globalAlpha = b.kind === 'off' ? 0.5 : 0.22; ctx.fillStyle = b.kind === 'off' ? th.panel2 : col; Plot.rrect(ctx, bx, by, b.w, bh, 5); ctx.fill(); ctx.restore();
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = b.kind === 'off' ? 1 : 1.6; if (b.kind === 'keep') ctx.setLineDash([3, 2]); Plot.rrect(ctx, bx + 0.5, by + 0.5, b.w - 1, bh - 1, 5); ctx.stroke(); ctx.restore();
          Plot.text(ctx, b.label, bx + b.w / 2, by + bh / 2 + fs * 0.36, { theme: th, size: fs, mono: true, weight: 600, align: 'center', color: b.kind === 'off' ? th.muted : th.ink });
        });
        y += lay[ri].lines * (bh + 6);
      });
      y += 18;
      Plot.text(ctx, Plot.fitText(ctx, [`target per kalimat: ${T} · ${mlm.num} · ${sp.nN} (+${sp.nS + 1}) — causal LM memakai setiap token`, `target: ${T} · ${mlm.num} · ${sp.nN} (+${sp.nS + 1})`], w - 24, { size: 12.5, weight: 700, theme: th }), 14, Math.min(y, h - 12), { theme: th, size: 12.5, weight: 700, color: th.ink2 });
      cap.textContent = reduced() ? 'animasi dimatikan (reduced motion)' : 'seed masked LM berganti tiap 2,6 detik';
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    const tick = () => { if (!visible || reduced()) return; seed = seed % 999 + 1; draw(); };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; }).observe(el);
    size(); draw();
    timer = setInterval(tick, 2600);
  }, { eager: true });

  /* =====================================================================
     Lab — Satu Kalimat, Tiga Objektif (2D)
     ===================================================================== */
  const KUCING = 'Kucing hitam itu tidur di atas kursi kayu yang sudah tua .';
  const PARAGRAF = 'Pada tahun 2018 para peneliti menemukan bahwa model yang dilatih menebak kata yang hilang dari jutaan kalimat bisa disesuaikan untuk hampir semua tugas bahasa . Sejak itu , pretraining menjadi langkah pertama hampir setiap model bahasa modern , dari BERT sampai model terbuka terbaru .';
  VAI.lab('lab-tiga-objektif', (el) => {
    const { c, r } = kit(el); let st = null;
    const chip = (t, cls, sub) => `<span class="m14-tok ${cls}"><b>${esc(t)}</b>${sub != null ? `<i>${esc(sub)}</i>` : ''}</span>`;
    let bar = null;
    bar = Plot.mount(r('bar'), ({ ctx, w, theme }) => {
      if (!st) return;
      const TS = [128, 512, 1024], cs = TS.map((T) => counts(T, st.p, st.d, st.m)), mx = 1024, lw = Math.min(118, w * 0.3), x0 = lw, x1 = w - 52;
      Plot.text(ctx, 'target per sekuens (tanpa batas max_pred)', 0, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      const items = [['causal LM', 'causal', theme.accent], ['masked LM', 'mlm', theme.red], ['T5 (asli + sentinel + EOS)', 't5t', theme.green]];
      let y = 26;
      cs.forEach((q) => {
        Plot.text(ctx, `T = ${nf(q.T, 0)}`, 0, y + 22, { theme, size: 12, mono: true, weight: 650, color: theme.ink });
        items.forEach(([lab, key, col], k) => { const v = q[key], bw = Math.max(1, ((x1 - x0) * v) / mx); ctx.fillStyle = col; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x0, y + k * 11, bw, 9, 2); ctx.fill(); ctx.globalAlpha = 1; Plot.text(ctx, nf(v, 0), x0 + bw + 5, y + k * 11 + 8.5, { theme, size: 10.5, mono: true }); });
        y += 42;
      });
      const leg = items.map(([lab, , col]) => ({ label: lab, color: col, mark: 'box' }));
      const nl = Plot.legendWrap(ctx, leg, 0, y + 6, w, theme), need = Math.ceil(y + 14 + 16 * nl);
      if (bar && Math.abs(need - bar.h) > 2) requestAnimationFrame(() => bar.setHeight(need));
    }, { height: 196 });
    const compute = () => {
      const text = c('text').value, toks = tokenize(text), T = toks.length;
      const seed = Math.max(0, Math.floor(+c('seed').value || 0)), p = +c('p').value, d = +c('d').value, m = +c('m').value, maxp = Math.max(1, Math.floor(+c('maxp').value || 1));
      st = { p, d, m };
      if (!T) { r('big').innerHTML = '<span>Ketik kalimat dulu.</span>'; r('rows').innerHTML = ''; r('out').innerHTML = stat('0', 'token'); return; }
      const ml = mlmBert(toks, seed, p, maxp), sp = spanT5(toks, seed, d, m);
      const rows = [];
      rows.push(`<div class="m14-row"><h4>Causal LM <small>setiap posisi menebak token berikutnya; konteks = &lt;bos&gt; + token di kirinya</small></h4><div class="m14-toks">${toks.map((t, i) => chip(t, 'tgt', i)).join('')}</div></div>`);
      rows.push(`<div class="m14-row"><h4>Masked LM <small>input sesudah aturan 80/10/10; label hanya di posisi terpilih</small></h4><div class="m14-toks">${toks.map((t, i) => { const dd = ml.dec[i]; if (!dd) return chip(t, 'noloss', i); if (dd === 'MASK') return chip('[MASK]', 'mask', `${i} · ${t}`); if (dd === 'tetap') return chip(t, 'keep', `${i} · tetap`); return chip(dd.slice(5), 'rand', `${i} · ${t}`); }).join('')}</div></div>`);
      if (sp.err) rows.push(`<div class="m14-row"><h4>Span corruption T5</h4><p class="m14-note">Span corruption ${sp.err}: dengan satu token, T5 tidak mengorupsi apa pun.</p></div>`);
      else {
        rows.push(`<div class="m14-row"><h4>Span corruption T5: input encoder <small>${sp.nN} token noise dalam ${sp.nS} span diganti sentinel</small></h4><div class="m14-toks">${sp.inp.map((q) => chip(q.t, q.k === 'sen' ? 'sen' : q.k === 'eos' ? 'eos' : 'noloss', q.k === 'keep' ? q.pos : q.k === 'sen' ? 'sentinel' : 'EOS')).join('')}</div></div>`);
        rows.push(`<div class="m14-row"><h4>Span corruption T5: target decoder <small>${sp.tgt.length} token = ${sp.nN} asli + ${sp.nS} sentinel + 1 EOS</small></h4><div class="m14-toks">${sp.tgt.map((q) => chip(q.t, q.k === 'sen' ? 'sen' : q.k === 'eos' ? 'eos' : 'noise', q.k === 'noise' ? q.pos : q.k === 'sen' ? 'sentinel' : 'EOS')).join('')}</div></div>`);
      }
      const notes = [];
      if (!sp.err && sp.nS === 1) notes.push('Hanya satu span: tanpa <code>random_roll</code>, segmen bersih datang dulu, jadi noise <b>selalu</b> jatuh di ujung kalimat (peringatan docstring T5). Naikkan densitas noise atau pakai contoh panjang.');
      const x2 = T * p * 2; if (Math.abs(x2 - Math.round(x2)) < 1e-9 && Math.round(x2) % 2 === 1) notes.push(`Pembulatan setengah: T × p = ${nf(T * p, 2)}. Lab memakai ⌊x + 0,5⌋ = ${rnd(T * p)}; kode asli BERT (Python <code>round</code>, ke genap) memilih ${Math.max(1, pyRound(T * p))}.`);
      if (ml.raw > maxp) notes.push(`Batas max_pred aktif: rumus memberi ${ml.raw} target, dibatasi ${maxp}.`);
      if (T === 1) notes.push('T = 1: masked LM tetap memilih 1 posisi (aturan <code>max(1, …)</code>).');
      r('rows').innerHTML = rows.join('') + (notes.length ? `<p class="m14-note">${notes.join('<br>')}</p>` : '');
      const t5txt = sp.err ? 'T5: butuh ≥ 2 token' : `T5: ${sp.nN} token asli (+${sp.nS} sentinel +1 EOS = ${sp.tgt.length})`;
      r('big').innerHTML = `<span class="a">Causal LM: ${T} target</span><span class="r">Masked LM: ${ml.num}</span><span class="v">${t5txt}</span>`;
      r('out').innerHTML = stat(nf(T, 0), 'token (T)', 'acc') + stat(`${nf((100 * ml.num) / T, 1)} %`, 'porsi target masked LM') + stat(`×${nf(T / ml.num, 1)}`, 'target causal / masked', 'cyan') + stat(sp.err ? '–' : nf(sp.inp.length, 0), 'panjang input encoder T5');
      bar.redraw();
    };
    c('next').addEventListener('click', () => { c('seed').value = Math.max(0, Math.floor(+c('seed').value || 0)) + 1; compute(); });
    c('long').addEventListener('click', () => { c('text').value = PARAGRAF; compute(); });
    c('reset').addEventListener('click', () => { c('text').value = KUCING; c('seed').value = 42; c('p').value = 0.15; c('d').value = 0.15; c('m').value = 3; c('maxp').value = 20; VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce(compute, 60));
    compute();
  });

  /* =====================================================================
     Lab — Siapa Boleh Melihat Siapa (2D)
     ===================================================================== */
  const SRC = ['budi', 'makan', 'nasi', 'di', 'warung', 'kemarin', 'sore', 'bersama', 'adik', 'dan', 'ibunya', '.'];
  const TGT = ['budi', 'ate', 'rice', 'at', 'the', 'stall', 'yesterday', 'afternoon', 'with', 'his', 'sister', 'and'];
  VAI.lab('lab-mask-visibilitas', (el) => {
    const { c, r } = kit(el); let st = { arch: 'encoder', T: 6, P: 3, S: 6, sel: { panel: 'main', i: 2, j: 4 }, cmp: false }, rects = [];
    const panelsOf = () => {
      const { arch, T, S, P } = st;
      if (arch === 'encdec') return [
        { id: 'enc', title: `self encoder (${S} × ${S})`, R: S, C: S, rows: SRC.slice(0, S), cols: SRC.slice(0, S), f: () => 1, cross: false },
        { id: 'dec', title: `self decoder (${T} × ${T})`, R: T, C: T, rows: TGT.slice(0, T), cols: TGT.slice(0, T), f: VIS.decoder, cross: false },
        { id: 'cross', title: `cross (${T} × ${S})`, R: T, C: S, rows: TGT.slice(0, T), cols: SRC.slice(0, S), f: () => 1, cross: true },
      ];
      const f = arch === 'prefix' ? (i, j) => VIS.prefix(i, j, P) : VIS[arch];
      return [{ id: 'main', title: { encoder: 'self-attention encoder (penuh)', decoder: 'self-attention decoder (kausal)', prefix: `prefix LM (P = ${P})` }[arch] + ` · ${T} × ${T}`, R: T, C: T, rows: SRC.slice(0, T), cols: SRC.slice(0, T), f, cross: false }];
    };
    let plot = null;
    plot = Plot.mount(r('mat'), ({ ctx, w, theme }) => {
      const ps = panelsOf(), narrow = w < 700, lw = 74, colH = 64; rects = [];
      ctx.font = `500 11px ${theme.mono}`;
      const cols = narrow || ps.length === 1 ? 1 : ps.length, gapX = 26, pw = (w - (cols - 1) * gapX) / cols;
      const maxC = Math.max(...ps.map((p) => p.C)), cell = Math.max(10, Math.min(36, (Math.min(pw, ps.length === 1 ? 520 : pw) - lw - 6) / maxC));
      let x = 0, y = 0, rowH = 0, hTot = 0;
      ps.forEach((p, k) => {
        if (k > 0 && cols === 1) { y += rowH + 22; x = 0; }
        const mx = x + lw, my = y + 22 + colH, wd = p.C * cell, ht = p.R * cell;
        Plot.text(ctx, p.title, x, y + 14, { theme, size: 12, weight: 650, color: p.cross ? theme.accent : theme.ink2 });
        p.cols.forEach((s, j) => { ctx.save(); ctx.translate(mx + j * cell + cell / 2 + 3, my - 5); ctx.rotate(-Math.PI / 3); Plot.text(ctx, s.length > 9 ? s.slice(0, 8) + '…' : s, 0, 0, { theme, size: 11, mono: true, color: theme.ink2 }); ctx.restore(); });
        p.rows.forEach((s, i) => Plot.text(ctx, s.length > 9 ? s.slice(0, 8) + '…' : s, mx - 6, my + i * cell + cell / 2 + 4, { theme, size: 11, mono: true, align: 'right', color: theme.ink2 }));
        for (let i = 0; i < p.R; i++) for (let j = 0; j < p.C; j++) {
          const v = p.f(i, j), X = mx + j * cell, Y = my + i * cell;
          if (v) { ctx.fillStyle = p.cross ? theme.accent : theme.violet; ctx.globalAlpha = 0.78; ctx.fillRect(X + 1, Y + 1, cell - 2, cell - 2); ctx.globalAlpha = 1; }
          else { ctx.fillStyle = theme.panel2; ctx.fillRect(X + 1, Y + 1, cell - 2, cell - 2); ctx.save(); ctx.beginPath(); ctx.rect(X + 1, Y + 1, cell - 2, cell - 2); ctx.clip(); ctx.strokeStyle = theme.line2; ctx.lineWidth = 1; for (let q = -cell; q < cell; q += 5) { ctx.beginPath(); ctx.moveTo(X + q, Y + cell); ctx.lineTo(X + q + cell, Y); ctx.stroke(); } ctx.restore(); }
        }
        if (st.arch === 'prefix' && st.P > 0) { ctx.save(); ctx.strokeStyle = theme.yellow; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.6; ctx.strokeRect(mx + 0.5, my + 0.5, Math.min(st.P, p.C) * cell - 1, Math.min(st.P, p.R) * cell - 1); ctx.restore(); }
        const s = st.sel; if (s.panel === p.id && s.i < p.R && s.j < p.C) { ctx.save(); ctx.strokeStyle = theme.ink; ctx.lineWidth = 2.4; ctx.strokeRect(mx + s.j * cell + 1, my + s.i * cell + 1, cell - 2, cell - 2); ctx.restore(); }
        Plot.text(ctx, `${nf(sum(mat(p.R, p.C, p.f)), 0)} tautan`, mx, my + ht + 16, { theme, size: 12, weight: 650, color: p.cross ? theme.accent : theme.violet });
        rects.push({ p, mx, my, cell });
        const used = lw + wd; rowH = Math.max(rowH, 22 + colH + ht + 24); hTot = Math.max(hTot, y + 22 + colH + ht + 24);
        if (cols > 1) x += pw + gapX; else x = 0; void used;
      });
      const need = Math.ceil(hTot + 4); if (plot && Math.abs(need - plot.h) > 2) requestAnimationFrame(() => plot.setHeight(need));
    }, { height: 360 });
    const explain = () => {
      const s = st.sel, ps = panelsOf(), p = ps.find((q) => q.id === s.panel) || ps[0];
      if (!p || s.i >= p.R || s.j >= p.C) return '<p class="small muted mb0">Klik satu sel di matriks.</p>';
      const v = p.f(s.i, s.j), qi = p.rows[s.i], kj = p.cols[s.j];
      let why;
      if (p.id === 'cross') why = 'cross-attention: kalimat sumber sudah diketahui seluruhnya, jadi setiap posisi decoder boleh membaca setiap posisi encoder. Yang ditebak hanya target.';
      else if (p.id === 'enc' || st.arch === 'encoder') why = 'masked LM: jawaban sudah dihapus dari input, jadi melihat ke kanan tidak membocorkan apa pun.';
      else if (st.arch === 'prefix' && s.j < st.P) why = `prefix LM: token ke-${s.j + 1} berada di prefix (P = ${st.P}) yang dianggap input, jadi boleh dilihat dari mana pun.`;
      else why = v ? 'causal LM: token itu ada di masa lalu (atau dirinya sendiri); konteks kiri selalu boleh.' : 'causal LM: token itu adalah masa depan yang sedang ditebak oleh posisi sebelumnya; melihatnya berarti menyontek.';
      return `<h4>${esc(p.title.split(' (')[0].split(' · ')[0])}</h4><p class="mb0">Token ke-${s.i + 1} ("${esc(qi)}") <b style="color:var(${v ? '--green' : '--red'})">${v ? 'boleh' : 'tidak boleh'}</b> melihat token ke-${s.j + 1} ("${esc(kj)}"). Alasan: ${why}</p>`;
    };
    const cmpTable = () => {
      const { T, S, P } = st, enc = T * T, rows = [['Encoder', 'T²', enc], ['Decoder', 'T(T+1)/2', (T * (T + 1)) / 2], [`Encoder–decoder (S = ${S})`, 'S² + T(T+1)/2 + T·S', S * S + (T * (T + 1)) / 2 + T * S], [`Prefix LM (P = ${Math.min(P, T)})`, 'P² + (T(T+1) − P(P+1))/2', visCount('prefix', T, S, Math.min(P, T))]];
      return `<h4 style="margin-top:10px">Bandingkan biaya (T = ${T})</h4><table><thead><tr><th>Arsitektur</th><th>Rumus</th><th class="r">Tautan</th></tr></thead><tbody>${rows.map(([a, f, v]) => `<tr><td>${a}</td><td><code>${f}</code></td><td class="r">${nf(v, 0)}</td></tr>`).join('')}</tbody></table><p class="small muted mb0">Bloknya sama untuk keempatnya; hanya matriks 0/1 ini yang berubah.</p>`;
    };
    const compute = () => {
      st.arch = c('arch').dataset.value || 'encoder'; st.T = +c('T').value; st.S = +c('S').value;
      const Pin = c('P'); Pin.max = st.T; if (+Pin.value > st.T) Pin.value = st.T; st.P = +Pin.value;
      el.querySelectorAll('[data-show]').forEach((x) => { x.style.display = x.dataset.show === st.arch ? '' : 'none'; });
      VAI.refreshControls(el);
      const ps = panelsOf(); if (!ps.some((q) => q.id === st.sel.panel)) st.sel = { panel: ps[st.arch === 'encdec' ? 1 : 0].id, i: Math.min(2, st.T - 1), j: Math.min(4, st.T - 1) };
      const n = visCount(st.arch, st.T, st.S, st.P), full = st.arch === 'encdec' ? st.S * st.S + st.T * st.T + st.T * st.S : st.T * st.T;
      const brk = st.arch === 'encdec' ? `${nf(st.S * st.S, 0)} + ${nf((st.T * (st.T + 1)) / 2, 0)} + ${nf(st.T * st.S, 0)}` : { encoder: 'T²', decoder: 'T(T+1)/2', prefix: 'P² + (T(T+1) − P(P+1))/2' }[st.arch];
      r('out').innerHTML = stat(nf(n, 0), 'tautan attention', 'acc') + stat(brk, st.arch === 'encdec' ? 'self enc + self dec + cross' : 'rumus') + stat(`${nf((100 * n) / full, 1)} %`, 'dari matriks penuh', 'cyan') + stat(nf(full - n, 0), 'sel dimask');
      r('info').innerHTML = explain() + (st.cmp ? cmpTable() : '');
      plot.redraw();
    };
    r('mat').addEventListener('click', (e) => {
      const q = plot.pos(e);
      for (const R of rects) { const j = Math.floor((q.x - R.mx) / R.cell), i = Math.floor((q.y - R.my) / R.cell); if (i >= 0 && i < R.p.R && j >= 0 && j < R.p.C) { st.sel = { panel: R.p.id, i, j }; r('info').innerHTML = explain() + (st.cmp ? cmpTable() : ''); plot.redraw(); return; } }
    });
    c('cmp').addEventListener('click', () => { st.cmp = !st.cmp; c('cmp').textContent = st.cmp ? 'Sembunyikan perbandingan' : 'Bandingkan biaya'; compute(); });
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c=arch]')) { st.sel = { panel: 'x', i: 0, j: 0 }; } compute(); });
    el.addEventListener('input', VAI.debounce(compute, 30));
    compute();
  });

  /* =====================================================================
     Lab — Isi Kata yang Hilang (2D, aset nyata fillmask-contoh)
     ===================================================================== */
  VAI.lab('lab-isi-kata', (el) => {
    const { c, r } = kit(el), A = VAI.assets && VAI.assets['fillmask-contoh'];
    if (!A) { r('info').innerHTML = '<p class="mb0">Aset <code>fillmask-contoh</code> tidak termuat.</p>'; return; }
    const K = Object.fromEntries(A.kalimat.map((k) => [k.id, k]));
    const sel = c('kal');
    const grp = (lang, label) => `<optgroup label="${label}">${A.kalimat.filter((k) => k.bahasa === lang).map((k) => `<option value="${k.id}">${k.pasangan ? '⇄ ' : ''}${esc(k.teks)}</option>`).join('')}</optgroup>`;
    sel.innerHTML = grp('en', 'English (BERT-base, mmBERT, GPT-2)') + grp('id', 'Bahasa Indonesia (BERT-base, mmBERT)');
    sel.value = 'en03';
    let st = null;
    const bars = (canvas, title, items, hi) => Plot.mount(canvas, ({ ctx, w, theme }) => {
      if (!st) return; const d = items(); if (!d) return;
      Plot.text(ctx, Plot.fitText(ctx, [d.title, d.short || d.title], w - 4, { size: 12.5, weight: 650, theme }), 0, 15, { theme, size: 12.5, weight: 650, color: theme.ink2 });
      if (d.msg) { Plot.text(ctx, d.msg, 0, 44, { theme, size: 12.5, color: theme.muted }); return; }
      const lw = Math.min(150, Math.max(90, w * 0.3));
      Plot.hbars(ctx, { x0: 0, x1: w, y0: 26, y1: 26 + 10 * 25 }, d.rows.map((q) => ({ label: q.label, value: q.p, color: q.hit ? theme.green : d.color(theme), note: q.note })), { max: d.rows[0].p, labelW: lw, rowH: 20, gap: 5, fmt: (v) => fx(v, 3), theme });
    }, { height: 290 });
    const lower = (s) => String(s).toLowerCase();
    const rowsOf = (top, harap) => top.map(([teks, token, p]) => ({ label: teks.length > 16 ? teks.slice(0, 15) + '…' : teks, p, hit: harap && lower(teks) === harap, note: /^##/.test(teks) ? '(potongan kata)' : '' }));
    const encP = bars(r('enc'), '', () => { const m = A.model[st.mi], h = m.hasil[st.id]; return { title: `${m.label}: 10 tebakan teratas (konteks kiri + kanan)`, short: `${m.label.split(' ')[0]}: 10 teratas`, rows: rowsOf(h.top, st.k.harapan), color: (t) => t.violet }; });
    const decP = bars(r('dec'), '', () => { const g = A.gpt2.hasil[st.id]; if (!g) return { title: 'GPT-2 (hanya konteks kiri)', msg: 'GPT-2 hanya dihitung untuk kalimat Inggris (model ini dilatih pada teks Inggris).' }; return { title: `GPT-2: hanya melihat "${g.kiri}"`, short: 'GPT-2 (kiri saja)', rows: rowsOf(g.top, st.k.harapan), color: (t) => t.orange }; });
    const compute = () => {
      const id = sel.value, k = K[id], mi = +(c('model').dataset.value || 0), m = A.model[mi], h = m.hasil[id], g = A.gpt2.hasil[id], showG = c('gpt').checked;
      st = { id, k, mi };
      const [kiri, kanan] = k.teks.split('___');
      r('sent').innerHTML = `<span class="${showG && g ? 'm14-left' : ''}">${esc(kiri)}</span><span class="m14-blank">${esc(m.mask_token)}</span>${esc(kanan)}`;
      r('dec').style.display = showG ? '' : 'none';
      c('pair').closest('.btn-row').style.display = k.pasangan ? '' : 'none';
      const har = h.harapan, at = h.di_top10;
      const harTxt = !har.satu_token ? `acuan "${esc(k.harapan)}" tidak satu token di ${m.label.split(' ')[0]} (${har.n_token} token), jadi peluangnya tidak bisa dibaca dari satu posisi` : `acuan "${esc(k.harapan)}": p ${fx(har.p, 3)}, peringkat ${nf(har.peringkat, 0)} dari ${nf(m.vocab, 0)}`;
      const atTxt = at && (!har.satu_token || at.bentuk !== k.harapan) ? ` · di 10 teratas sebagai "${esc(at.bentuk)}" (${fx(at.p, 3)}, peringkat ${at.peringkat_top10}; dicocokkan tanpa peka huruf)` : at ? ' · masuk 10 teratas' : ' · tidak masuk 10 teratas';
      const mass = h.top.reduce((a, q) => a + q[2], 0);
      r('info').innerHTML = `<h4>${esc(m.label)}</h4><table><tbody><tr><td>kelas</td><td><code>${esc(m.kelas)}</code></td></tr><tr><td>parameter</td><td class="r">${nf(m.n_param, 0)}</td></tr><tr><td>vocabulary</td><td class="r">${nf(m.vocab, 0)}</td></tr><tr><td>token mask</td><td><code>${esc(m.mask_token)}</code></td></tr><tr><td>lisensi</td><td>${esc(String(m.license).toUpperCase().replace('APACHE-2.0', 'Apache-2.0'))}</td></tr></tbody></table><p class="small mb0" style="margin-top:6px">${harTxt}${atTxt}.</p>${k.pasangan ? `<p class="small muted mb0">Pasangan minimal: "${esc(K[k.pasangan].teks)}"</p>` : ''}`;
      const t1 = h.top[0];
      r('out').innerHTML = stat(`${esc(t1[0])} · ${fx(t1[2], 3)}`, 'tebakan teratas encoder', 'acc') + stat(fx(mass, 3), 'massa 10 teratas') + stat(at ? `#${at.peringkat_top10}` : har.satu_token ? `#${nf(har.peringkat, 0)}` : '–', 'peringkat jawaban acuan', 'cyan') + stat(g && showG ? `${esc(g.top[0][0])} · ${fx(g.top[0][2], 3)}` : '–', 'tebakan teratas GPT-2');
      r('src').innerHTML = `Hasil inferensi CPU, <b>praterhitung</b> ${tgl(A.meta.tanggal)} dengan <code>code/fillmask_cpu.py</code> (transformers ${esc(A.meta.versi.transformers)}, torch ${esc(A.meta.versi.torch)}, float32). Model: google-bert/bert-base-uncased (Apache-2.0), jhu-clsp/mmBERT-small (MIT), openai-community/gpt2 (MIT). Kalimat ditulis untuk kursus.`;
      encP.redraw(); decP.redraw();
    };
    c('pair').addEventListener('click', () => { const k = K[sel.value]; if (k && k.pasangan) { sel.value = k.pasangan; compute(); } });
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab — Belajar dari Contoh di Prompt (2D, aset nyata icl-kurva)
     ===================================================================== */
  const KS = [0, 1, 2, 4, 8];
  const MOD = { smol: 'HuggingFaceTB/SmolLM2-135M', gpt2: 'openai-community/gpt2' };
  const MNAME = { smol: 'SmolLM2-135M', gpt2: 'GPT-2' };
  VAI.lab('lab-icl', (el) => {
    const { c, r } = kit(el), A = VAI.assets && VAI.assets['icl-kurva'];
    if (!A) { r('info').innerHTML = '<p class="mb0">Aset <code>icl-kurva</code> tidak termuat.</p>'; return; }
    let st = null;
    const col = (t, m) => (m === 'smol' ? t.accent : t.cyan);
    const plot = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const ms = st.models, leg = ms.map((m) => ({ label: MNAME[m], color: col(theme, m) }));
      const nRows = Plot.legendRows(ctx, leg, w - 70, theme).length;
      const a = Plot.area(w, h, { l: 58, r: 14, t: 22 + 16 * nRows, b: 40 });
      const sx = (i) => a.x0 + (i / (KS.length - 1)) * a.w, sy = Plot.scale(0, 1, a.y1, a.y0);
      Plot.axes(ctx, a, { x: [0, KS.length - 1], y: [0, 1], xticks: [0, 1, 2, 3, 4], xfmt: (v) => String(KS[Math.round(v)]), yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: (v) => fx(v, 2), xlabel: 'jumlah contoh k di prompt', ylabel: 'akurasi', theme });
      ctx.save(); ctx.strokeStyle = theme.yellow; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(sx(st.ki), a.y0); ctx.lineTo(sx(st.ki), a.y1); ctx.stroke(); ctx.restore();
      ms.forEach((m) => {
        const K = A.model[MOD[m]].kurva[st.task], color = col(theme, m);
        if (st.ci) { ctx.save(); ctx.fillStyle = color; ctx.globalAlpha = 0.16; ctx.beginPath(); K.forEach((q, i) => (i ? ctx.lineTo(sx(i), sy(q.ci95[1])) : ctx.moveTo(sx(i), sy(q.ci95[1])))); for (let i = K.length - 1; i >= 0; i--) ctx.lineTo(sx(i), sy(K[i].ci95[0])); ctx.closePath(); ctx.fill(); ctx.restore(); }
        Plot.line(ctx, [0, 1, 2, 3, 4], K.map((q) => q.akurasi), (v) => sx(v), sy, { color, width: 2.4 });
        K.forEach((q, i) => Plot.dot(ctx, sx(i), sy(q.akurasi), i === st.ki ? 5.5 : 3.8, color, i === st.ki ? theme.ink : null));
      });
      Plot.legendWrap(ctx, leg, a.x0 + 4, 16, w - 70, theme);
    }, { height: 300 });
    const okOut = (out, acuan) => { const o = out.replace(/^\s+/, ''); return acuan.split('|').some((x) => o.startsWith(x)); };
    const compute = () => {
      const task = c('task').value, mv = c('model').dataset.value || 'smol', ki = +c('k').value, k = KS[ki], item = +(c('item').dataset.value || 0), ci = c('ci').checked;
      const models = mv === 'both' ? ['smol', 'gpt2'] : [mv];
      st = { task, models, ki, ci };
      c('k').parentElement.querySelector('output').textContent = `k = ${k}`;
      // prompt nyata (seed contoh 0) + keluaran greedy 6 token
      const ex = (m) => A.model[MOD[m]].contoh[task].find((q) => q.item === item && q.k === k);
      const e0 = ex(models[0]), lines = e0.prompt.split('\n');
      let html = lines.map((ln, i) => (i < lines.length - 1 ? `<span class="ex">${esc(ln)}</span>` : `<span class="q">${esc(ln)}</span>`)).join('\n');
      models.forEach((m) => { const e = ex(m), ok = okOut(e.keluaran, e.acuan); html += `\n<span class="${ok ? 'ok' : 'no'}">${models.length > 1 ? `[${MNAME[m]}] ` : ''}${esc(JSON.stringify(e.keluaran))}</span>`; });
      html += `\n<span class="ex">acuan: ${esc(e0.acuan.split('|').join(' / '))} · prompt = sampel contoh pertama (seed 0)</span>`;
      r('prompt').innerHTML = html;
      const P = A.protokol;
      r('info').innerHTML = `<h4>Kondisi pengukuran</h4><p class="small mb0">Format <code>X =&gt; Y</code> tanpa deskripsi tugas; k ∈ {${P.k.join(', ')}}; ${P.seed_per_item} sampel contoh acak per item untuk k &gt; 0 (n = 80 prompt), k = 0 → n = 40. Skor: benar bila argmax di <b>setiap</b> token jawaban acuan tepat (teacher forcing); jawaban ganda benar bila salah satunya. CI 95 %: bootstrap persentil atas 40 item (2.000 resample).</p>` +
        `<table style="margin-top:6px"><thead><tr><th>k</th>${models.map((m) => `<th class="r">${models.length > 1 ? (m === 'smol' ? 'Smol' : 'GPT-2') : MNAME[m]}: akurasi</th><th class="r">log-prob</th>`).join('')}</tr></thead><tbody>${KS.map((kk, i) => `<tr${i === ki ? ' style="background:var(--yellow-soft)"' : ''}><td>${kk}</td>${models.map((m) => { const q = A.model[MOD[m]].kurva[task][i]; return `<td class="r">${acc(q.akurasi)}</td><td class="r">${fx(q.logprob_jawaban, 2)}</td>`; }).join('')}</tr>`).join('')}</tbody></table><p class="small muted mb0">log-prob = rata-rata log-peluang jawaban acuan; naik walau akurasi tetap 0 berarti model mendekat tanpa sampai.</p>`;
      r('out').innerHTML = models.map((m) => { const q = A.model[MOD[m]].kurva[task][ki], all = q.ci95[0] === 1 && q.ci95[1] === 1; return stat(acc(q.akurasi), `${MNAME[m]}: akurasi pada k = ${k}`, m === 'smol' ? 'acc' : 'cyan') + stat(all ? `n = ${q.n_prompt}, semua benar` : `[${acc(q.ci95[0])}; ${acc(q.ci95[1])}]`, `${MNAME[m]}: CI 95 % (n = ${q.n_prompt})`); }).join('');
      const ms = A.model[MOD.smol], mg = A.model[MOD.gpt2];
      r('src').innerHTML = `Hasil inferensi CPU, <b>praterhitung</b> ${tgl(A.meta.tanggal)} dengan <code>code/icl_cpu.py</code> (transformers ${esc(A.meta.versi.transformers)}, float32). HuggingFaceTB/SmolLM2-135M (Apache-2.0, ${nf(ms.n_param, 0)} parameter) dan openai-community/gpt2 (MIT, ${nf(mg.n_param, 0)} parameter). Tugas dan item ditulis untuk kursus; bukan benchmark.`;
      plot.redraw();
    };
    el.addEventListener('change', compute);
    el.addEventListener('input', VAI.debounce(compute, 30));
    compute();
  });

  /* =====================================================================
     Lab — Pohon Keluarga Model (3D)
     ===================================================================== */
  const POHON = { sumber: "arXiv (judul/tanggal dicek 2026-12-24), API Hugging Face (createdAt, lisensi, unduhan 30 hari), R01 §6 (lanskap 2025–2026)", tanggal: "2026-12-24",
    simpul: [
      {"id":"transformer2017","nama":"Transformer","tahun":2017,"bulan":6,"org":"Google","jenis":"encoder-decoder","akses":"riset","status":"sejarah","sumber":"https://arxiv.org/abs/1706.03762","verifikasi":"AX","catatan":"akar ketiga cabang"},
      {"id":"ulmfit2018","nama":"ULMFiT","tahun":2018,"bulan":1,"org":"Howard & Ruder (fast.ai)","jenis":"pra-transformer","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/1801.06146","verifikasi":"AX","catatan":"LSTM; pretrain lalu fine-tune bertahap"},
      {"id":"elmo2018","nama":"ELMo","tahun":2018,"bulan":2,"org":"AI2 & UW","jenis":"pra-transformer","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/1802.05365","verifikasi":"AX","catatan":"biLSTM; representasi kontekstual"},
      {"id":"gpt1_2018","nama":"GPT-1","tahun":2018,"bulan":6,"org":"OpenAI","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://openai.com/index/language-unsupervised/","verifikasi":"PDF","catatan":"bobot di HF openai-community/openai-gpt (MIT)"},
      {"id":"bert2018","nama":"BERT","tahun":2018,"bulan":10,"org":"Google","jenis":"encoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/1810.04805","verifikasi":"AX+HF","catatan":"bert-base-uncased 27,7 juta unduhan/30 hari (24 Des 2026)"},
      {"id":"gpt2_2019","nama":"GPT-2","tahun":2019,"bulan":2,"org":"OpenAI","jenis":"decoder","akses":"terbuka","status":"dipakai","sumber":"https://openai.com/index/better-language-models/","verifikasi":"PDF+HF","catatan":"gpt2 27,6 juta unduhan/30 hari"},
      {"id":"roberta2019","nama":"RoBERTa","tahun":2019,"bulan":7,"org":"Facebook AI","jenis":"encoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/1907.11692","verifikasi":"AX+HF","catatan":"MIT"},
      {"id":"albert2019","nama":"ALBERT","tahun":2019,"bulan":9,"org":"Google","jenis":"encoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/1909.11942","verifikasi":"AX","catatan":""},
      {"id":"distilbert2019","nama":"DistilBERT","tahun":2019,"bulan":10,"org":"Hugging Face","jenis":"encoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/1910.01108","verifikasi":"AX+HF","catatan":"Apache-2.0"},
      {"id":"t5_2019","nama":"T5","tahun":2019,"bulan":10,"org":"Google","jenis":"encoder-decoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/1910.10683","verifikasi":"AX+HF","catatan":"t5-small 15,6 juta unduhan/30 hari"},
      {"id":"bart2019","nama":"BART","tahun":2019,"bulan":10,"org":"Facebook AI","jenis":"encoder-decoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/1910.13461","verifikasi":"AX+HF","catatan":"encoder ala BERT + decoder ala GPT"},
      {"id":"xlmr2019","nama":"XLM-R","tahun":2019,"bulan":11,"org":"Facebook AI","jenis":"encoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/1911.02116","verifikasi":"AX+HF","catatan":"multibahasa termasuk Indonesia; MIT"},
      {"id":"mbart2020","nama":"mBART","tahun":2020,"bulan":1,"org":"Facebook AI","jenis":"encoder-decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2001.08210","verifikasi":"AX","catatan":"denoising multibahasa"},
      {"id":"electra2020","nama":"ELECTRA","tahun":2020,"bulan":3,"org":"Google & Stanford","jenis":"encoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2003.10555","verifikasi":"AX","catatan":"replaced token detection"},
      {"id":"gpt3_2020","nama":"GPT-3","tahun":2020,"bulan":5,"org":"OpenAI","jenis":"decoder","akses":"tertutup","status":"sejarah","sumber":"https://arxiv.org/abs/2005.14165","verifikasi":"AX","catatan":"175B; API saja"},
      {"id":"deberta2020","nama":"DeBERTa","tahun":2020,"bulan":6,"org":"Microsoft","jenis":"encoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/2006.03654","verifikasi":"AX","catatan":""},
      {"id":"indobert2020","nama":"IndoBERT (IndoNLU)","tahun":2020,"bulan":9,"org":"IndoNLU (Wilie dkk.)","jenis":"encoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/2009.05387","verifikasi":"AX+HF","catatan":"MIT; 193 ribu unduhan/30 hari"},
      {"id":"mt5_2020","nama":"mT5","tahun":2020,"bulan":10,"org":"Google","jenis":"encoder-decoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/2010.11934","verifikasi":"AX","catatan":""},
      {"id":"debertav3_2021","nama":"DeBERTaV3","tahun":2021,"bulan":11,"org":"Microsoft","jenis":"encoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/2111.09543","verifikasi":"AX+HF","catatan":"objektif gaya ELECTRA"},
      {"id":"instructgpt2022","nama":"InstructGPT","tahun":2022,"bulan":3,"org":"OpenAI","jenis":"decoder","akses":"tertutup","status":"sejarah","sumber":"https://arxiv.org/abs/2203.02155","verifikasi":"R01","catatan":"post-training (M22, M24)"},
      {"id":"palm2022","nama":"PaLM","tahun":2022,"bulan":4,"org":"Google","jenis":"decoder","akses":"tertutup","status":"berhenti","sumber":"https://arxiv.org/abs/2204.02311","verifikasi":"AX","catatan":"'decoder-only setup'; Google beralih ke Gemini (R01)"},
      {"id":"opt2022","nama":"OPT","tahun":2022,"bulan":5,"org":"Meta AI","jenis":"decoder","akses":"terbuka","status":"berhenti","sumber":"https://arxiv.org/abs/2205.01068","verifikasi":"AX+HF","catatan":"tanpa penerus; opt-125m masih 5,5 juta unduhan/30 hari (uji)"},
      {"id":"ul2_2022","nama":"UL2","tahun":2022,"bulan":5,"org":"Google","jenis":"encoder-decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2205.05131","verifikasi":"AX","catatan":"campuran denoiser"},
      {"id":"flant5_2022","nama":"Flan-T5","tahun":2022,"bulan":10,"org":"Google","jenis":"encoder-decoder","akses":"terbuka","status":"dipakai","sumber":"https://arxiv.org/abs/2210.11416","verifikasi":"AX+HF","catatan":"instruction-tuned T5"},
      {"id":"bloom2022","nama":"BLOOM","tahun":2022,"bulan":11,"org":"BigScience","jenis":"decoder","akses":"terbuka","status":"berhenti","sumber":"https://arxiv.org/abs/2211.05100","verifikasi":"R01+HF","catatan":"176B, 46 bahasa; tanpa penerus"},
      {"id":"chatgpt2022","nama":"ChatGPT","tahun":2022,"bulan":11,"org":"OpenAI","jenis":"decoder","akses":"tertutup","status":"sejarah","sumber":"https://openai.com/index/chatgpt/","verifikasi":"R01","catatan":""},
      {"id":"llama2023","nama":"LLaMA","tahun":2023,"bulan":2,"org":"Meta","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2302.13971","verifikasi":"AX","catatan":""},
      {"id":"gpt4_2023","nama":"GPT-4","tahun":2023,"bulan":3,"org":"OpenAI","jenis":"tidak dipublikasikan","akses":"tertutup","status":"sejarah","sumber":"https://arxiv.org/abs/2303.08774","verifikasi":"AX","catatan":"resmi: 'Transformer-based model pre-trained to predict the next token in a document' (objektif causal LM); arsitektur rinci tidak dipublikasikan"},
      {"id":"claude2023","nama":"Claude","tahun":2023,"bulan":null,"org":"Anthropic","jenis":"tidak dipublikasikan","akses":"tertutup","status":"aktif","sumber":"https://platform.claude.com/docs/en/models/overview","verifikasi":"R01","catatan":"arsitektur tidak dipublikasikan; konteks 100K diumumkan 2023-05-11"},
      {"id":"pythia2023","nama":"Pythia","tahun":2023,"bulan":4,"org":"EleutherAI","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2304.01373","verifikasi":"AX+HF","catatan":"checkpoint training publik (M16, M41)"},
      {"id":"llama2_2023","nama":"Llama 2","tahun":2023,"bulan":7,"org":"Meta","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2307.09288","verifikasi":"R01+HF","catatan":"lisensi llama2"},
      {"id":"qwen2023","nama":"Qwen","tahun":2023,"bulan":9,"org":"Alibaba","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2309.16609","verifikasi":"AX","catatan":""},
      {"id":"mistral7b2023","nama":"Mistral 7B","tahun":2023,"bulan":10,"org":"Mistral AI","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2310.06825","verifikasi":"AX","catatan":"Apache-2.0"},
      {"id":"gemini2023","nama":"Gemini 1.0","tahun":2023,"bulan":12,"org":"Google","jenis":"decoder","akses":"tertutup","status":"aktif","sumber":"https://arxiv.org/abs/2312.11805","verifikasi":"AX+R01","catatan":"resmi: 'build on top of Transformer decoders'"},
      {"id":"deepseekllm2024","nama":"DeepSeek LLM","tahun":2024,"bulan":1,"org":"DeepSeek","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2401.02954","verifikasi":"AX","catatan":""},
      {"id":"mixtral2024","nama":"Mixtral 8x7B","tahun":2024,"bulan":1,"org":"Mistral AI","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2401.04088","verifikasi":"R01","catatan":"MoE (M19)"},
      {"id":"olmo2024","nama":"OLMo","tahun":2024,"bulan":2,"org":"AI2","jenis":"decoder","akses":"terbuka","status":"tidak dicek","sumber":"https://arxiv.org/abs/2402.00838","verifikasi":"AX","catatan":"data dan kode terbuka"},
      {"id":"gemma2024","nama":"Gemma","tahun":2024,"bulan":2,"org":"Google","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2403.08295","verifikasi":"AX+HF","catatan":"repo google/gemma-2b 2024-02-08"},
      {"id":"llama3_2024","nama":"Llama 3","tahun":2024,"bulan":7,"org":"Meta","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2407.21783","verifikasi":"R01","catatan":"405B, 15,6T token"},
      {"id":"o1_2024","nama":"o1","tahun":2024,"bulan":9,"org":"OpenAI","jenis":"tidak dipublikasikan","akses":"tertutup","status":"sejarah","sumber":"https://developers.openai.com/api/docs/changelog.md","verifikasi":"R01","catatan":"reasoning model (M25)"},
      {"id":"smollm2_2024","nama":"SmolLM2","tahun":2024,"bulan":10,"org":"Hugging Face","jenis":"decoder","akses":"terbuka","status":"dipakai","sumber":"https://huggingface.co/HuggingFaceTB/SmolLM2-135M","verifikasi":"HF","catatan":"Apache-2.0; dipakai lab-icl"},
      {"id":"modernbert2024","nama":"ModernBERT","tahun":2024,"bulan":12,"org":"Answer.AI & LightOn","jenis":"encoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2412.13663","verifikasi":"AX+HF","catatan":"2T token, konteks 8.192"},
      {"id":"dsv3_2024","nama":"DeepSeek-V3","tahun":2024,"bulan":12,"org":"DeepSeek","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2412.19437","verifikasi":"R01","catatan":"671B/37B aktif"},
      {"id":"r1_2025","nama":"DeepSeek-R1","tahun":2025,"bulan":1,"org":"DeepSeek","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2501.12948","verifikasi":"R01","catatan":"MIT"},
      {"id":"neobert2025","nama":"NeoBERT","tahun":2025,"bulan":2,"org":"chandar-lab","jenis":"encoder","akses":"terbuka","status":"tidak dicek","sumber":"https://arxiv.org/abs/2502.19587","verifikasi":"AX+HF","catatan":"MIT"},
      {"id":"eurobert2025","nama":"EuroBERT","tahun":2025,"bulan":3,"org":"EuroBERT (Boizard dkk.)","jenis":"encoder","akses":"terbuka","status":"tidak dicek","sumber":"https://arxiv.org/abs/2503.05500","verifikasi":"AX+HF","catatan":"Apache-2.0"},
      {"id":"llama4_2025","nama":"Llama 4","tahun":2025,"bulan":4,"org":"Meta","jenis":"decoder","akses":"terbuka","status":"berhenti","sumber":"https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct","verifikasi":"R01","catatan":"rilis Llama terakhir di org meta-llama (R01)"},
      {"id":"qwen3_2025","nama":"Qwen3","tahun":2025,"bulan":4,"org":"Alibaba","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2505.09388","verifikasi":"R01","catatan":"Apache-2.0"},
      {"id":"t5gemma2025","nama":"T5Gemma","tahun":2025,"bulan":4,"org":"Google","jenis":"encoder-decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2504.06225","verifikasi":"AX+HF","catatan":"diadaptasi dari decoder Gemma 2; lisensi Gemma (gated)"},
      {"id":"ettin2025","nama":"Ettin (encoder + decoder)","tahun":2025,"bulan":7,"org":"JHU (Weller dkk.)","jenis":"encoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2507.11412","verifikasi":"AX+HF","catatan":"pasangan encoder/decoder 17M–1B; MIT; ICLR 2026"},
      {"id":"kimik2_2025","nama":"Kimi K2","tahun":2025,"bulan":7,"org":"Moonshot AI","jenis":"decoder","akses":"terbuka","status":"sejarah","sumber":"https://arxiv.org/abs/2507.20534","verifikasi":"R01","catatan":"1T/32B aktif"},
      {"id":"gptoss2025","nama":"gpt-oss","tahun":2025,"bulan":8,"org":"OpenAI","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2508.10925","verifikasi":"R01","catatan":"Apache-2.0"},
      {"id":"gpt5_2025","nama":"GPT-5","tahun":2025,"bulan":8,"org":"OpenAI","jenis":"tidak dipublikasikan","akses":"tertutup","status":"sejarah","sumber":"https://developers.openai.com/api/docs/changelog.md","verifikasi":"R01","catatan":""},
      {"id":"mmbert2025","nama":"mmBERT","tahun":2025,"bulan":9,"org":"JHU CLSP (Marone dkk.)","jenis":"encoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2509.06888","verifikasi":"AX+HF","catatan":"MIT; >1.800 bahasa; dipakai lab-isi-kata"},
      {"id":"t5gemma2_2025","nama":"T5Gemma 2","tahun":2025,"bulan":12,"org":"Google","jenis":"encoder-decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2512.14856","verifikasi":"AX+HF","catatan":"dari Gemma 3; multimodal; 270M-270M s.d. 4B-4B"},
      {"id":"qwen35_2026","nama":"Qwen3.5","tahun":2026,"bulan":2,"org":"Alibaba","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://huggingface.co/Qwen/Qwen3.5-397B-A17B","verifikasi":"R01","catatan":""},
      {"id":"gemma4_2026","nama":"Gemma 4","tahun":2026,"bulan":4,"org":"Google","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2607.02770","verifikasi":"R01","catatan":"Apache-2.0"},
      {"id":"dsv4_2026","nama":"DeepSeek-V4","tahun":2026,"bulan":4,"org":"DeepSeek","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2606.19348","verifikasi":"R01","catatan":"1,6T/49B aktif; MIT"},
      {"id":"kimik3_2026","nama":"Kimi K3","tahun":2026,"bulan":6,"org":"Moonshot AI","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://arxiv.org/abs/2607.24653","verifikasi":"R01","catatan":"2,8T/104B aktif"},
      {"id":"lfm25enc2026","nama":"LFM2.5-Encoder","tahun":2026,"bulan":7,"org":"Liquid AI","jenis":"encoder","akses":"terbuka","status":"aktif","sumber":"https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M","verifikasi":"HF","catatan":"lisensi other; 15 bahasa"},
      {"id":"mistral_l4_2026","nama":"Mistral Large 4","tahun":2026,"bulan":9,"org":"Mistral AI","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B","verifikasi":"R01","catatan":""},
      {"id":"ultrabert2026","nama":"UltraBERT","tahun":2026,"bulan":10,"org":"DMIS Lab","jenis":"encoder","akses":"terbuka","status":"aktif","sumber":"https://huggingface.co/dmis-lab/UltraBERT-150M","verifikasi":"HF","catatan":"Apache-2.0; konteks 32K; Inggris"},
      {"id":"gemini4_2026","nama":"Gemini 4 (Carbon, Neon, Helium)","tahun":2026,"bulan":11,"org":"Google","jenis":"tidak dipublikasikan","akses":"tertutup","status":"aktif","sumber":"https://ai.google.dev/gemini-api/docs/models","verifikasi":"R01","catatan":"arsitektur generasi ini tidak dipublikasikan"},
      {"id":"claude5_2026","nama":"Claude Fable 5.2 / Opus 5.6","tahun":2026,"bulan":12,"org":"Anthropic","jenis":"tidak dipublikasikan","akses":"tertutup","status":"aktif","sumber":"https://platform.claude.com/docs/en/models/overview","verifikasi":"R01","catatan":""},
      {"id":"nandibert2026","nama":"NandiBERT","tahun":2026,"bulan":11,"org":"FrontiersMind","jenis":"encoder","akses":"terbuka","status":"aktif","sumber":"https://huggingface.co/FrontiersMind/NandiBERT-150M","verifikasi":"HF","catatan":"Apache-2.0; mencantumkan id dan ms"},
      {"id":"sealion5_2026","nama":"SEA-LION v5","tahun":2026,"bulan":11,"org":"AI Singapore","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://huggingface.co/aisingapore/Qwen-SEA-LION-v5-27B","verifikasi":"R01","catatan":"post-train dari Qwen/Gemma/Nemotron"},
      {"id":"qwen4_2026","nama":"Qwen4-35B-A3B","tahun":2026,"bulan":12,"org":"Alibaba","jenis":"decoder","akses":"terbuka","status":"aktif","sumber":"https://huggingface.co/Qwen/Qwen4-35B-A3B","verifikasi":"R01","catatan":"Apache-2.0"},
      {"id":"gpt63_2026","nama":"GPT-6.3 Astra","tahun":2026,"bulan":12,"org":"OpenAI","jenis":"tidak dipublikasikan","akses":"tertutup","status":"aktif","sumber":"https://developers.openai.com/api/docs/models","verifikasi":"R01","catatan":""}
    ],
    garis: [{"dari":"transformer2017","ke":"gpt1_2018","jenis":"desain"},{"dari":"transformer2017","ke":"bert2018","jenis":"desain"},{"dari":"transformer2017","ke":"t5_2019","jenis":"desain"},{"dari":"ulmfit2018","ke":"gpt1_2018","jenis":"desain"},{"dari":"elmo2018","ke":"bert2018","jenis":"desain"},{"dari":"gpt1_2018","ke":"bert2018","jenis":"desain"},{"dari":"bert2018","ke":"roberta2019","jenis":"penerus"},{"dari":"bert2018","ke":"albert2019","jenis":"penerus"},{"dari":"bert2018","ke":"distilbert2019","jenis":"bobot"},{"dari":"bert2018","ke":"electra2020","jenis":"desain"},{"dari":"roberta2019","ke":"xlmr2019","jenis":"desain"},{"dari":"roberta2019","ke":"deberta2020","jenis":"desain"},{"dari":"deberta2020","ke":"debertav3_2021","jenis":"penerus"},{"dari":"electra2020","ke":"debertav3_2021","jenis":"desain"},{"dari":"bert2018","ke":"indobert2020","jenis":"desain"},{"dari":"bert2018","ke":"modernbert2024","jenis":"desain"},{"dari":"modernbert2024","ke":"mmbert2025","jenis":"desain"},{"dari":"modernbert2024","ke":"ettin2025","jenis":"desain"},{"dari":"bert2018","ke":"neobert2025","jenis":"desain"},{"dari":"bert2018","ke":"eurobert2025","jenis":"desain"},{"dari":"modernbert2024","ke":"ultrabert2026","jenis":"desain"},{"dari":"modernbert2024","ke":"nandibert2026","jenis":"desain"},{"dari":"bert2018","ke":"lfm25enc2026","jenis":"desain"},{"dari":"bert2018","ke":"bart2019","jenis":"desain"},{"dari":"gpt2_2019","ke":"bart2019","jenis":"desain"},{"dari":"bart2019","ke":"mbart2020","jenis":"penerus"},{"dari":"t5_2019","ke":"mt5_2020","jenis":"penerus"},{"dari":"t5_2019","ke":"ul2_2022","jenis":"desain"},{"dari":"t5_2019","ke":"flant5_2022","jenis":"bobot"},{"dari":"ul2_2022","ke":"t5gemma2025","jenis":"desain"},{"dari":"gemma2024","ke":"t5gemma2025","jenis":"bobot"},{"dari":"t5gemma2025","ke":"t5gemma2_2025","jenis":"penerus"},{"dari":"gpt1_2018","ke":"gpt2_2019","jenis":"penerus"},{"dari":"gpt2_2019","ke":"gpt3_2020","jenis":"penerus"},{"dari":"gpt3_2020","ke":"instructgpt2022","jenis":"bobot"},{"dari":"instructgpt2022","ke":"chatgpt2022","jenis":"penerus"},{"dari":"chatgpt2022","ke":"gpt4_2023","jenis":"penerus"},{"dari":"gpt4_2023","ke":"o1_2024","jenis":"penerus"},{"dari":"o1_2024","ke":"gpt5_2025","jenis":"penerus"},{"dari":"gpt5_2025","ke":"gpt63_2026","jenis":"penerus"},{"dari":"gpt3_2020","ke":"gptoss2025","jenis":"desain"},{"dari":"gpt3_2020","ke":"palm2022","jenis":"desain"},{"dari":"palm2022","ke":"gemini2023","jenis":"penerus"},{"dari":"gemini2023","ke":"gemini4_2026","jenis":"penerus"},{"dari":"gemini2023","ke":"gemma2024","jenis":"desain"},{"dari":"gemma2024","ke":"gemma4_2026","jenis":"penerus"},{"dari":"gpt3_2020","ke":"opt2022","jenis":"desain"},{"dari":"gpt3_2020","ke":"bloom2022","jenis":"desain"},{"dari":"gpt3_2020","ke":"llama2023","jenis":"desain"},{"dari":"opt2022","ke":"llama2023","jenis":"penerus"},{"dari":"llama2023","ke":"llama2_2023","jenis":"penerus"},{"dari":"llama2_2023","ke":"llama3_2024","jenis":"penerus"},{"dari":"llama3_2024","ke":"llama4_2025","jenis":"penerus"},{"dari":"gpt3_2020","ke":"pythia2023","jenis":"desain"},{"dari":"llama2023","ke":"mistral7b2023","jenis":"desain"},{"dari":"mistral7b2023","ke":"mixtral2024","jenis":"penerus"},{"dari":"mixtral2024","ke":"mistral_l4_2026","jenis":"penerus"},{"dari":"llama2023","ke":"qwen2023","jenis":"desain"},{"dari":"qwen2023","ke":"qwen3_2025","jenis":"penerus"},{"dari":"qwen3_2025","ke":"qwen35_2026","jenis":"penerus"},{"dari":"qwen35_2026","ke":"qwen4_2026","jenis":"penerus"},{"dari":"qwen35_2026","ke":"sealion5_2026","jenis":"bobot"},{"dari":"llama2023","ke":"deepseekllm2024","jenis":"desain"},{"dari":"deepseekllm2024","ke":"dsv3_2024","jenis":"penerus"},{"dari":"dsv3_2024","ke":"r1_2025","jenis":"bobot"},{"dari":"dsv3_2024","ke":"dsv4_2026","jenis":"penerus"},{"dari":"dsv3_2024","ke":"kimik2_2025","jenis":"desain"},{"dari":"kimik2_2025","ke":"kimik3_2026","jenis":"penerus"},{"dari":"llama2023","ke":"olmo2024","jenis":"desain"},{"dari":"llama2023","ke":"smollm2_2024","jenis":"desain"},{"dari":"gpt3_2020","ke":"claude2023","jenis":"desain"},{"dari":"claude2023","ke":"claude5_2026","jenis":"penerus"}] };
  // tata letak: X = cabang (+ slot organisasi 4 kolom), Y = waktu, Z = akses (riset depan, terbuka tengah, tertutup belakang) + baris slot organisasi
  const JENIS_X = { 'pra-transformer': -3.4, encoder: -1.9, 'encoder-decoder': -0.4, decoder: 1.5, 'tidak dipublikasikan': 3.5 };
  const AKSES_Z = { terbuka: 0, tertutup: -1.7, riset: 0.9 };
  const YS = 0.78;
  const JCOL = { encoder: '--cyan', decoder: '--orange', 'encoder-decoder': '--green', 'pra-transformer': '--muted', 'tidak dipublikasikan': '--violet' };
  const JNAMA = { encoder: 'encoder', decoder: 'decoder', 'encoder-decoder': 'encoder–decoder', 'pra-transformer': 'pra-Transformer', 'tidak dipublikasikan': 'tidak dipublikasikan' };
  const VERIF = { AX: 'arXiv', HF: 'Hugging Face', PDF: 'PDF paper', R01: 'riset R01 (lanskap)' };
  const hash = (s, salt) => { let h = 2166136261 ^ salt; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return ((h >>> 0) % 10007) / 10007; };
  const tAt = (n) => n.tahun + (n.bulan ? (n.bulan - 1) / 12 : 0.5);
  /** filter murni (dipakai lab dan selftest) */
  const filterNodes = (o) => POHON.simpul.filter((n) => (o.jenis === 'semua' || n.jenis === o.jenis) && (o.akses === 'semua' || n.akses === o.akses) && (!o.aktif || n.status === 'aktif') && n.tahun <= o.tahun);
  const LABEL_UTAMA = ['transformer2017', 'bert2018', 'gpt2_2019', 't5_2019', 'gpt3_2020', 'llama2023', 'gpt4_2023', 'modernbert2024', 'mmbert2025', 't5gemma2_2025', 'qwen4_2026', 'dsv4_2026', 'gpt63_2026'];
  const LABEL_SEMPIT = ['transformer2017', 'bert2018', 't5_2019', 'gpt3_2020', 'llama2023', 'gpt63_2026'];
  VAI.lab('lab-pohon-keluarga-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const narrowNow = () => host.clientWidth < 600;
    const v = V3.create(host, { height: narrowNow() ? 460 : 540, grid: false, camera: [3, 3, 9], help: 'Seret: putar · Scroll: zoom · Klik bola: kartu bersumber' });
    const BYID = Object.fromEntries(POHON.simpul.map((n) => [n.id, n]));
    const slot = {}, seen = {}, pos = {};
    POHON.simpul.slice().sort((a, b) => tAt(a) - tAt(b)).forEach((n) => { const key = n.jenis + '|' + n.org; if (!(key in slot)) { seen[n.jenis] = seen[n.jenis] || 0; slot[key] = seen[n.jenis]++; } });
    POHON.simpul.forEach((n) => { const k = slot[n.jenis + '|' + n.org]; pos[n.id] = [JENIS_X[n.jenis] + ((k % 4) - 1.5) * 0.34, (tAt(n) - 2017) * YS, AKSES_Z[n.akses] + (Math.floor(k / 4) - 1) * 0.45]; });
    r('legend').innerHTML = Object.entries(JNAMA).map(([k, nm]) => `<span><i style="background:var(${JCOL[k]})"></i>${nm}</span>`).join('') + '<span><i class="hollow" style="color:var(--orange)"></i>tertutup (transparan)</span><span><b style="color:var(--red)">✕</b> berhenti</span>';
    let selId = null;
    const card = (n) => {
      const par = POHON.garis.filter((g) => g.ke === n.id).map((g) => `${esc(BYID[g.dari].nama)} (${g.jenis})`), anak = POHON.garis.filter((g) => g.dari === n.id).map((g) => `${esc(BYID[g.ke].nama)} (${g.jenis})`);
      return `<h4>${esc(n.nama)}</h4><div class="tags"><span class="badge">${n.tahun}${n.bulan ? '-' + String(n.bulan).padStart(2, '0') : ''}</span><span class="badge" style="color:var(${JCOL[n.jenis]})">${JNAMA[n.jenis]}</span><span class="badge">${esc(n.akses)}</span><span class="badge${n.status === 'berhenti' ? ' red' : ''}">${esc(n.status)}</span></div><p class="mb0"><b>Organisasi:</b> ${esc(n.org)}</p>${n.catatan ? `<p class="mb0"><b>Catatan:</b> ${esc(n.catatan)}</p>` : ''}<p class="mb0"><b>Induk:</b> ${par.length ? par.join(', ') : '–'}<br><b>Anak:</b> ${anak.length ? anak.join(', ') : '–'}</p><p class="small mb0"><a href="${esc(n.sumber)}" target="_blank" rel="noopener">${esc(n.sumber)}</a><br>verifikasi: ${esc(n.verifikasi.split('+').map((x) => VERIF[x] || x).join(' + '))}</p>`;
    };
    const opt = () => ({ jenis: c('jenis').value, akses: c('akses').value, aktif: c('aktif').checked, tahun: +c('tahun').value });
    const readout = (vis, ne) => { const by = {}; vis.forEach((n) => { by[n.jenis] = (by[n.jenis] || 0) + 1; }); r('out').innerHTML = stat(nf(vis.length, 0), 'simpul tampil (dari 68)', 'acc') + stat(['decoder', 'encoder', 'encoder-decoder', 'tidak dipublikasikan', 'pra-transformer'].map((k) => `${by[k] || 0}`).join(' · '), 'dec · enc · enc–dec · tdk dipubl. · pra') + stat(nf(ne, 0), 'garis keturunan tampil', 'cyan') + stat(nf(vis.filter((n) => n.status === 'berhenti').length, 0), 'keluarga berhenti'); };
    if (!v) { const vis = filterNodes(opt()); readout(vis, 0); r('info').innerHTML = '<p class="mb0">WebGL tidak tersedia; filter dan hitungan tetap berjalan.</p>'; el.addEventListener('change', () => readout(filterNodes(opt()), 0)); return; }
    const curve = (a, b) => { const pts = []; for (let k = 0; k <= 14; k++) { const t = k / 14, mt = 1 - t; const m1 = [a[0], a[1] + (b[1] - a[1]) * 0.5, a[2]], m2 = [b[0], a[1] + (b[1] - a[1]) * 0.5, b[2]]; pts.push([0, 1, 2].map((q) => mt * mt * mt * a[q] + 3 * mt * mt * t * m1[q] + 3 * mt * t * t * m2[q] + t * t * t * b[q])); } return pts; };
    let first = true, fitBox = null;
    const build = () => {
      v.clear();
      const o = opt(), vis = filterNodes(o), ids = new Set(vis.map((n) => n.id)), narrow = narrowNow();
      // sumbu waktu dan label cabang
      const ext = [];
      for (let yr = 2017; yr <= o.tahun; yr++) { const y = (yr - 2017) * YS; v.line([[-4.4, y, -2.7], [4.4, y, -2.7]], { color: '--line-2', opacity: 0.45 }); v.line([[-4.4, y, 0], [-4.0, y, 0]], { color: '--line-2', opacity: 0.9 }); if (!narrow || yr % 2 === 1) { v.label(String(yr), [-4.85, y, 0], { cls: 'plain small' }); ext.push([-5.2, y, 0]); } }
      const cab = narrow ? [['pra', -2], ['enc', -1], ['enc–dec', 0], ['dec', 1], ['?', 1.6]] : [['pra-Transformer', -2], ['encoder', -1], ['enc–dec', 0], ['decoder', 1], ['tdk dipubl.', 1.6]];
      cab.forEach(([s, x]) => { const p = [JENIS_X[{ '-2': 'pra-transformer', '-1': 'encoder', 0: 'encoder-decoder', 1: 'decoder', 1.6: 'tidak dipublikasikan' }[x]], -0.4, 0.6]; v.label(s, p, { cls: 'plain small' }); ext.push([p[0], -0.7, p[2]]); });
      // garis
      let ne = 0;
      POHON.garis.forEach((g) => {
        if (!ids.has(g.dari) || !ids.has(g.ke)) return; ne++;
        const pts = curve(pos[g.dari], pos[g.ke]), hot = selId && (g.dari === selId || g.ke === selId), color = hot ? '--accent' : '--muted';
        if (g.jenis === 'penerus') v.tube(pts, { radius: hot ? 0.022 : 0.014, color, opacity: hot ? 1 : 0.7 });
        else v.line(pts, { color, dashed: g.jenis === 'bobot', dash: 0.08, gap: 0.06, opacity: hot ? 1 : 0.6 });
      });
      // simpul
      const labelSet = new Set(vis.length <= (narrow ? 10 : 18) ? vis.map((n) => n.id) : narrow ? LABEL_SEMPIT : LABEL_UTAMA);
      if (selId) { labelSet.add(selId); if (!narrow) POHON.garis.forEach((g) => { if (g.dari === selId) labelSet.add(g.ke); if (g.ke === selId) labelSet.add(g.dari); }); }
      vis.forEach((n) => {
        const p = pos[n.id], closed = n.akses === 'tertutup', isSel = n.id === selId;
        v.sphere({ r: isSel ? 0.15 : 0.1, pos: p, color: JCOL[n.jenis], opacity: closed ? 0.35 : 1, tip: `<b>${esc(n.nama)}</b> · ${n.tahun}<br>${esc(n.org)} · ${JNAMA[n.jenis]} · ${esc(n.akses)} · ${esc(n.status)}`, onClick: () => { selId = n.id; r('info').innerHTML = card(n); build(); } });
        if (n.status === 'berhenti') v.label('<b style="color:var(--red)">✕</b>', [p[0] + 0.16, p[1] + 0.12, p[2]], { cls: 'plain small', html: true });
        const cut = narrow ? 11 : 22;
        // label cabang encoder digeser ke kiri (kolom pra-Transformer kosong sesudah 2018) agar tidak menumpuk dengan label encoder–decoder
        if (labelSet.has(n.id)) v.label(n.nama.length > cut ? n.nama.slice(0, cut - 1) + '…' : n.nama, [p[0] - (n.jenis === 'encoder' && !narrow ? 0.75 : 0), p[1] + 0.2, p[2]], { cls: 'small' });
      });
      readout(vis, ne);
      fitBox = new v.THREE.Box3(); POHON.simpul.forEach((n) => fitBox.expandByPoint(new v.THREE.Vector3(...pos[n.id]))); ext.forEach((p) => fitBox.expandByPoint(new v.THREE.Vector3(...p)));
      if (first) { v.fit(fitBox, 1.04, [0.25, 0.15, 1]); first = false; }
    };
    c('samping').addEventListener('click', () => v.fit(fitBox, 1.04, [0.02, 0.04, 1]));
    c('atas').addEventListener('click', () => v.fit(fitBox, 1.04, [0.02, 1, 0.12]));
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c]') && e.target.type !== 'range') build(); });
    c('tahun').addEventListener('input', VAI.debounce(build, 120));
    selId = 't5gemma2025'; r('info').innerHTML = card(BYID[selId]);
    build();
  });

  /* =====================================================================
     selftest — nilai acuan dari riset R14 §7 / code/tiga_objektif.py, bukan dari kode lab ini
     ===================================================================== */
  VAI.m14.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol = 0) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    const decStr = (dec) => Object.keys(dec).map(Number).sort((a, b) => a - b).map((k) => `${k}:${dec[k]}`).join(',');
    const kuc = tokenize(KUCING), thx = tokenize('Thank you for inviting me to your party last week .'), mdl = tokenize('Model bahasa belajar menebak kata berikutnya dari jutaan kalimat , lalu kemampuan itu dipakai untuk menerjemahkan , meringkas , dan menjawab pertanyaan .'), par = tokenize(PARAGRAF);
    // lab-tiga-objektif (vektor uji R14 §7.2)
    row('lab-tiga-objektif', 'kucing T = 12', kuc.length, 12);
    row('lab-tiga-objektif', 'kucing seed 1: MLM {4: MASK, 10: MASK}', decStr(mlmBert(kuc, 1).dec), '4:MASK,10:MASK');
    row('lab-tiga-objektif', 'kucing seed 42: MLM {0: MASK, 2: acak:tidur}', decStr(mlmBert(kuc, 42).dec), '0:MASK,2:acak:tidur');
    row('lab-tiga-objektif', 'kucing seed 2026: MLM {2, 10: MASK}', decStr(mlmBert(kuc, 2026).dec), '2:MASK,10:MASK');
    row('lab-tiga-objektif', 'kucing seed 1: target T5 (4 token)', spanT5(kuc, 1).tgt.map((q) => q.t).join(' '), '<extra_id_0> tua . </s>');
    row('lab-tiga-objektif', 'thank seed 42: MLM {0: acak:tidur, 9: MASK}', decStr(mlmBert(thx, 42).dec), '0:acak:tidur,9:MASK');
    row('lab-tiga-objektif', 'thank seed 1: MLM {8, 9: MASK}', decStr(mlmBert(thx, 1).dec), '8:MASK,9:MASK');
    row('lab-tiga-objektif', 'kalimat 23 token seed 2026: MLM', decStr(mlmBert(mdl, 2026).dec), '8:MASK,17:MASK,22:acak:book');
    row('lab-tiga-objektif', 'kalimat 23 token: target T5', spanT5(mdl, 2026).tgt.map((q) => q.t).join(' '), '<extra_id_0> menjawab pertanyaan . </s>');
    const s7 = spanT5(par, 7);
    row('lab-tiga-objektif', 'paragraf 45 token seed 7: noise 7, span 2', `${par.length}/${s7.nN}/${s7.nS}/${s7.noise.join(',')}/${s7.keep.join(',')}`, '45/7/2/6,1/5,33');
    row('lab-tiga-objektif', 'paragraf seed 7: MLM 7 target', decStr(mlmBert(par, 7).dec), '12:acak:small,19:MASK,22:MASK,31:MASK,36:MASK,38:MASK,43:MASK');
    row('lab-tiga-objektif', 'kucing seed 3, d = 0,5, m = 2: input T5', spanT5(kuc, 3, 0.5, 2).inp.map((q) => q.t).join(' '), 'Kucing hitam <extra_id_0> atas kursi <extra_id_1> yang sudah <extra_id_2> </s>');
    row('lab-tiga-objektif', 'T = 2: target T5', spanT5(['halo', 'dunia'], 1).tgt.map((q) => q.t).join(' '), '<extra_id_0> dunia </s>');
    row('lab-tiga-objektif', 'kasus tepi span > token bersih (a b c, seed 1, d 0,5, m 1)', spanT5(['a', 'b', 'c'], 1, 0.5, 1).inp.map((q) => q.t).join(' ') + ' | ' + spanT5(['a', 'b', 'c'], 1, 0.5, 1).tgt.map((q) => q.t).join(' '), 'a <extra_id_0> <extra_id_1> </s> | <extra_id_0> b <extra_id_1> c </s>');
    row('lab-tiga-objektif', 'T = 1: MLM 1 target, span galat', `${mlmBert(['halo'], 1).num}/${spanT5(['halo'], 1).err}`, '1/butuh minimal 2 token');
    const c568 = counts(568), c512 = counts(512);
    row('lab-tiga-objektif', 'L = 568 → target T5 114, input 512', `${c568.t5t}/${c568.t5i}`, '114/512');
    row('lab-tiga-objektif', 'T = 512 → MLM 77, T5 target 104', `${c512.mlm}/${c512.t5t}`, '77/104');
    row('lab-tiga-objektif', 'T = 30: lab 5 vs Python round 4', `${rnd(30 * 0.15)}/${pyRound(30 * 0.15)}`, '5/4');
    // lab-mask-visibilitas (R14 §7.1)
    row('lab-mask-visibilitas', 'encoder T = 6 → 36', visCount('encoder', 6, 6, 0), 36);
    row('lab-mask-visibilitas', 'decoder T = 6 → 21', visCount('decoder', 6, 6, 0), 21);
    row('lab-mask-visibilitas', 'encoder–decoder S = T = 6 → 93', visCount('encdec', 6, 6, 0), 93);
    row('lab-mask-visibilitas', 'prefix LM T = 6, P = 3 → 24', visCount('prefix', 6, 6, 3), 24);
    row('lab-mask-visibilitas', 'prefix baris 0 = [1,1,1,0,0,0]', mat(6, 6, (i, j) => VIS.prefix(i, j, 3))[0].join(','), '1,1,1,0,0,0');
    row('lab-mask-visibilitas', 'decoder T = 12 → 78', visCount('decoder', 12, 12, 0), 78);
    row('lab-mask-visibilitas', 'prefix P = T = 6 → 36 (= encoder)', visCount('prefix', 6, 6, 6), 36);
    row('lab-mask-visibilitas', 'prefix P = 0 → decoder (21)', visCount('prefix', 6, 6, 0), 21);
    row('lab-mask-visibilitas', 'cross S = 10, T = 4 → 40', sum(mat(4, 10, VIS.encoder)), 40);
    // lab-isi-kata (nilai sidecar R14 §7.3)
    const F = VAI.assets['fillmask-contoh'], b = F.model[0].hasil, mm = F.model[1].hasil, g = F.gpt2.hasil;
    row('lab-isi-kata', 'BERT en03: market 0,719', b.en03.top[0][0] === 'market' ? b.en03.top[0][2] : -1, 0.719, 0.0006);
    row('lab-isi-kata', 'BERT en04: hospital 0,777', b.en04.top[0][0] === 'hospital' ? b.en04.top[0][2] : -1, 0.777, 0.0006);
    row('lab-isi-kata', 'GPT-2 en03 = en04 (identik), hospital 0,088', JSON.stringify(g.en03.top) === JSON.stringify(g.en04.top) && g.en03.top[0][0] === 'hospital' ? g.en03.top[0][2] : -1, 0.088, 0.0006);
    row('lab-isi-kata', 'BERT en02: cat peringkat 2 (0,101)', b.en02.top[1][0] === 'cat' ? b.en02.top[1][2] : -1, 0.101, 0.0006);
    row('lab-isi-kata', 'mmBERT id02: dokter 0,300', mm.id02.top[0][0] === 'dokter' ? mm.id02.top[0][2] : -1, 0.300, 0.0006);
    row('lab-isi-kata', 'mmBERT id07: pesawat 0,339', mm.id07.top[0][0] === 'pesawat' ? mm.id07.top[0][2] : -1, 0.339, 0.0006);
    row('lab-isi-kata', 'BERT id01: ##pa 0,049 (potongan WordPiece)', b.id01.top[0][0] === '##pa' ? b.id01.top[0][2] : -1, 0.049, 0.0006);
    row('lab-isi-kata', 'BERT en11 france 0,951; mmBERT France 0,915', `${b.en11.top[0][0]} ${fx(b.en11.top[0][2], 3)} / ${mm.en11.top[0][0]} ${fx(mm.en11.top[0][2], 3)}`, 'france 0,951 / France 0,915');
    // lab-icl (nilai sidecar R14 §7.4)
    const I = VAI.assets['icl-kurva'], sm = I.model[MOD.smol].kurva, gp = I.model[MOD.gpt2].kurva;
    row('lab-icl', 'SmolLM2 kata-kedua k = 0 → 0', sm['kata-kedua'][0].akurasi, 0, 1e-9);
    row('lab-icl', 'SmolLM2 kata-kedua k = 1 → 0,8125 [0,7125; 0,9]', `${sm['kata-kedua'][1].akurasi}/${sm['kata-kedua'][1].ci95.join(';')}`, '0.8125/0.7125;0.9');
    row('lab-icl', 'GPT-2 antonim k = 8 → 0,100 [0,025; 0,1878]', `${gp.antonim[4].akurasi}/${gp.antonim[4].ci95.join(';')}`, '0.1/0.025;0.1878');
    row('lab-icl', 'SmolLM2 ibu-kota k = 1, item 0: keluaran', I.model[MOD.smol].contoh['ibu-kota'].find((q) => q.item === 0 && q.k === 1).keluaran, ' Paris\nGermany => Berlin\n');
    row('lab-icl', 'GPT-2 ibu-kota k = 1, item 0: menyalin', I.model[MOD.gpt2].contoh['ibu-kota'].find((q) => q.item === 0 && q.k === 1).keluaran, ' France\n\nGermany => Germany');
    row('lab-icl', 'semua en-ke-id = 0 (kedua model)', [...sm['en-ke-id'], ...gp['en-ke-id']].reduce((a, q) => a + q.akurasi, 0), 0, 1e-9);
    row('lab-icl', 'SmolLM2 en-ke-id log-prob −17,60 → −7,14', `${fx(sm['en-ke-id'][0].logprob_jawaban, 2)} → ${fx(sm['en-ke-id'][4].logprob_jawaban, 2)}`, '−17,60 → −7,14');
    // lab-pohon-keluarga-3d (R14 §7.5)
    const cnt = (key) => { const o = {}; POHON.simpul.forEach((n) => { o[n[key]] = (o[n[key]] || 0) + 1; }); return o; };
    const cj = cnt('jenis'), ca = cnt('akses'), cs = cnt('status');
    row('lab-pohon-keluarga-3d', '68 simpul, 72 garis', `${POHON.simpul.length}/${POHON.garis.length}`, '68/72');
    row('lab-pohon-keluarga-3d', 'per jenis: dec 33, enc 17, enc–dec 9, tdk dipubl. 7, pra 2', `${cj.decoder}/${cj.encoder}/${cj['encoder-decoder']}/${cj['tidak dipublikasikan']}/${cj['pra-transformer']}`, '33/17/9/7/2');
    row('lab-pohon-keluarga-3d', 'per akses: terbuka 55, tertutup 12, riset 1', `${ca.terbuka}/${ca.tertutup}/${ca.riset}`, '55/12/1');
    row('lab-pohon-keluarga-3d', 'per status: aktif 26, sejarah 22, dipakai 13, berhenti 4, tidak dicek 3', `${cs.aktif}/${cs.sejarah}/${cs.dipakai}/${cs.berhenti}/${cs['tidak dicek']}`, '26/22/13/4/3');
    row('lab-pohon-keluarga-3d', 'T5Gemma: induk UL2 (desain) + Gemma (bobot)', POHON.garis.filter((q) => q.ke === 't5gemma2025').map((q) => `${q.dari}:${q.jenis}`).sort().join(','), 'gemma2024:bobot,ul2_2022:desain');
    row('lab-pohon-keluarga-3d', 'Llama 4: berhenti, tanpa anak', `${POHON.simpul.find((n) => n.id === 'llama4_2025').status}/${POHON.garis.filter((q) => q.dari === 'llama4_2025').length}`, 'berhenti/0');
    row('lab-pohon-keluarga-3d', 'filter aktif + encoder → 6 simpul', filterNodes({ jenis: 'encoder', akses: 'semua', aktif: true, tahun: 2026 }).map((n) => n.id).sort().join(','), ['modernbert2024', 'ettin2025', 'mmbert2025', 'lfm25enc2026', 'ultrabert2026', 'nandibert2026'].sort().join(','));
    row('lab-pohon-keluarga-3d', 'tahun ≤ 2019 → 12 simpul', filterNodes({ jenis: 'semua', akses: 'semua', aktif: false, tahun: 2019 }).length, 12);
    return out;
  };
})();
