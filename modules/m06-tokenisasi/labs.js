/* =========================================================================
   M06 — Tokenisasi: dari Karakter ke BPE · lab interaktif + VAI.m06.selftest()
   Semua angka dihitung di browser (TXT.bpe, TXT.tok, TXT.utf8, LM) atau berasal dari aset/riset bertanggal:
   - tok-gpt2 / tok-modern: tabel peringkat r50k_base / o200k_base (identik tiktoken; uji paritas 1.513 baris)
   - tabel-token-bahasa: hitung riset M06 pada NTREX-128 (24 Des 2026)
   - JEB (lab-jebakan-token): praterhitung riset M06 (tiktoken 0.14.0 + tokenizer.json resmi), 24 Des 2026
   Vektor uji selftest: research/R06-tokenisasi.md §7 dan sidecar.
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const fx = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const fi = (v) => Math.round(Number(v)).toLocaleString('id-ID');
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const later = (fn, ms) => setTimeout(fn, ms || 0);
  const hex2 = (b) => b.toString(16).toUpperCase().padStart(2, '0');
  const U2B = new Map(TXT.bpe.B2U.map((ch, b) => [ch, b]));
  const BASEID = new Map(TXT.bpe.BASE.map((ch, i) => [ch, i]));
  const DEC = new TextDecoder('utf-8', { fatal: true });
  /** Plot.tokens menaruh ID di bawah chip; chip satu-dua karakter dengan ID 5–6 digit membuat ID bertumpuk → lebarkan dengan NBSP */
  const padId = (text, id) => { const need = Math.ceil(String(id).length * 0.74) + 1 - Array.from(text).length; if (need <= 0) return text; const l = Math.floor(need / 2), r = need - l; return '\u00a0'.repeat(l) + text + '\u00a0'.repeat(r); };
  const ENC = new TextEncoder();

  /* ---------- data bersama ---------- */
  const KORPUS = 'ibu membacakan cerita. ayah memainkan musik. kakak meminjamkan bukunya. adik memasukkan mainannya. cerita itu dibacakan. musik itu dimainkan. bukunya dipinjamkan. mainannya dimasukkan. bacaan itu menyenangkan. permainannya menyenangkan.';
  const bahasaMini = () => TXT.mini.corpus(300, 1).map((s) => s.join(' ')).join(' ');
  const AFX = new Set(['an', 'kan', 'nya', 'di', 'Ġdi', 'Ġme', 'Ġmem', 'Ġmen', 'Ġmeng', 'Ġmeny', 'Ġber', 'Ġter', 'Ġpe', 'Ġpem', 'Ġpen', 'Ġpeng', 'Ġper', 'Ġke', 'Ġse', 'lah', 'kah', 'annya']);
  /** tampilan string byte-level: bila byte-nya UTF-8 sah → teks (spasi → Ġ atau ␣), bila tidak → string byte-level apa adanya */
  const showTok = (s, vis) => { const by = Uint8Array.from(Array.from(s), (ch) => U2B.get(ch)); try { const t = DEC.decode(by); return { text: t.replace(/ /g, vis ? '␣' : 'Ġ').replace(/\n/g, vis ? '↵' : 'Ċ').replace(/\t/g, '→'), ok: true }; } catch (e) { return { text: s, ok: false }; } };
  const TOK = {};
  const ASET = { r50k: 'tok-gpt2', o200k: 'tok-modern' };
  const getTok = (k) => TOK[k] || (TOK[k] = TXT.tok.load(VAI.assets[ASET[k]]));
  /** muat tokenizer tanpa membekukan UI terlalu lama: satu per tick */
  const loadToks = (keys, done) => { const todo = keys.filter((k) => !TOK[k]); if (!todo.length) { done(); return; } later(() => { getTok(todo[0]); loadToks(keys, done); }, 20); };

  /* =====================================================================
     HERO — " dimainkannya" dibangun merge demi merge (BPE 10 merge korpus mini, dihitung di browser)
     ===================================================================== */
  VAI.lab('hero-m06', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Animasi: kata " dimainkannya" mulai dari 13 byte lalu digabung merge demi merge oleh BPE yang dilatih pada korpus mini, sampai menjadi 6 token dengan ID 220, 263, 76, 262, 257, 265.'); el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let w = 300, h = 300, clock = 0, last = 0, raf = 0, vis = false, data = null;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const build = () => {
      const tr = TXT.bpe.train(KORPUS, { merges: 10 }), word = ' dimainkannya';
      const rank = new Map(tr.merges.map(([a, b], i) => [a * 1048576 + b, i]));
      let s = Array.from(TXT.bpe.pretokenize(word)[0], (ch) => BASEID.get(ch));
      const frames = [{ s: s.slice(), r: -1, at: [] }];
      for (;;) { let best = Infinity, bi = -1; for (let i = 0; i < s.length - 1; i++) { const r = rank.get(s[i] * 1048576 + s[i + 1]); if (r !== undefined && r < best) { best = r; bi = i; } } if (bi < 0) break; const [a, b] = tr.merges[best], nid = tr.mergeIds[best], o = [], at = []; for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === a && s[i + 1] === b) { at.push(o.length); o.push(nid); i++; } else o.push(s[i]); } s = o; frames.push({ s: s.slice(), r: best, at }); }
      data = { tr, frames, trace: tr.trace };
    };
    const PER = 1.25, HOLD = 3.2;
    const rr = (x, y, ww, hh, r) => { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + ww, y, x + ww, y + hh, r); ctx.arcTo(x + ww, y + hh, x, y + hh, r); ctx.arcTo(x, y + hh, x, y, r); ctx.arcTo(x, y, x + ww, y, r); ctx.closePath(); };
    const draw = () => {
      const T = Plot.theme(); ctx.clearRect(0, 0, w, h); if (!data) return;
      const pad = 14, F = data.frames, n = F.length, total = n * PER + HOLD;
      const t = reduce ? total - 0.01 : clock % total, fi_ = Math.min(n - 1, Math.floor(t / PER)), fr = F[fi_];
      ctx.textBaseline = 'middle';
      ctx.font = `650 12px ${T.font}`; ctx.fillStyle = T.muted;
      const head = ['BPE di browser: 10 merge dari korpus mini 236 byte', 'BPE: 10 merge korpus mini', 'BPE 10 merge'];
      ctx.fillText(head.find((q) => ctx.measureText(q).width <= w - 2 * pad) || head[2], pad, pad + 4);
      // teks + jumlah token
      const fs0 = Math.max(13, Math.min(18, w / 26)), word = '" dimainkannya"'; ctx.font = `600 ${fs0}px ${T.mono}`; ctx.fillStyle = T.ink; ctx.fillText(word, pad, pad + 32);
      const wx = pad + ctx.measureText(word).width + 14; ctx.font = `600 12px ${T.font}`; ctx.fillStyle = fi_ === n - 1 ? T.accent : T.muted;
      ctx.fillText(fi_ === 0 ? '13 byte = 13 token' : `${fr.s.length} token${fi_ === n - 1 ? ' (selesai)' : ''}`, wx, pad + 32);
      // chip token
      const toks = fr.s.map((id) => data.tr.vocab[id]), cw = toks.map((q) => Math.max(1, Array.from(q).length));
      const unitMax = (w - 2 * pad - (toks.length - 1) * 5 - toks.length * 8) / cw.reduce((a, b) => a + b, 0), unit = Math.max(8, Math.min(24, unitMax)), fs = Math.max(10, Math.min(16, unit * 0.7));
      let x = pad; const y = pad + 58, ch = Math.max(28, fs * 2.1);
      ctx.font = `600 ${fs}px ${T.mono}`;
      toks.forEach((q, i) => {
        const ww = cw[i] * unit + 8, isNew = fr.at.includes(i), af = AFX.has(q), merged = Array.from(q).length > 1;
        ctx.globalAlpha = isNew ? 0.42 : 0.2; ctx.fillStyle = isNew ? T.accent : af ? T.green : merged ? T.cyan : T.yellow; rr(x, y, ww, ch, 6); ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = isNew ? T.accent : af ? T.green : T.line2; ctx.lineWidth = isNew ? 2 : 1; rr(x + 0.5, y + 0.5, ww - 1, ch - 1, 6); ctx.stroke();
        ctx.fillStyle = T.ink; ctx.textAlign = 'center'; ctx.fillText(q.replace(/Ġ/g, '␣'), x + ww / 2, y + ch / 2 + 1);
        ctx.fillStyle = isNew ? T.accent : T.muted; ctx.font = `500 ${Math.max(9.5, Math.min(12, fs * 0.74))}px ${T.mono}`; ctx.fillText(String(fr.s[i]), x + ww / 2, y + ch + 12); ctx.font = `600 ${fs}px ${T.mono}`; ctx.textAlign = 'left';
        x += ww + 5;
      });
      // label merge
      const ly = y + ch + 40, lfs = Math.max(12, Math.min(14.5, w / 32)); ctx.font = `600 ${lfs}px ${T.mono}`;
      if (fr.r >= 0) { const tr = data.trace[fr.r], q = `merge #${fr.r}: ${tr.pair[0]} + ${tr.pair[1]} → ${tr.new}  (${tr.count}× di korpus)`.replace(/Ġ/g, '␣'); ctx.fillStyle = T.accent; ctx.fillText(Plot.fitText(ctx, [q, q.replace(/ di korpus/, ''), `#${fr.r}: ${tr.new.replace(/Ġ/g, '␣')}`], w - 2 * pad, { size: lfs, mono: true, weight: 600, theme: T }), pad, ly); }
      else { ctx.fillStyle = T.muted; ctx.fillText(Plot.fitText(ctx, ['mulai dari byte: tiap byte = satu token', 'tiap byte = satu token'], w - 2 * pad, { size: lfs, mono: true, weight: 600, theme: T }), pad, ly); }
      // daftar merge (peringkat, pasangan, hitungan di korpus)
      const footH = 40, listTop = ly + 30, rows = data.trace.length, cols = 2, colW = (w - 2 * pad) / cols, perCol = Math.ceil(rows / cols), rh = Math.max(15, Math.min(34, (h - listTop - footH) / perCol));
      ctx.font = `500 ${Math.min(14, rh * 0.56)}px ${T.mono}`; ctx.fillStyle = T.muted;
      const used = new Set(F.slice(1, fi_ + 1).map((f) => f.r));
      data.trace.forEach((tr, k) => { const cx = pad + Math.floor(k / perCol) * colW, cy = listTop + (k % perCol) * rh; const on = fr.r === k, u = used.has(k); if (on) { ctx.save(); ctx.globalAlpha = 0.14; ctx.fillStyle = T.accent; rr(cx - 4, cy - rh / 2 + 1, colW - 8, rh - 2, 5); ctx.fill(); ctx.restore(); } ctx.fillStyle = on ? T.accent : u ? T.ink : T.muted; ctx.fillText(`#${k}  ${tr.pair[0]} + ${tr.pair[1]}  ${tr.count}×`.replace(/Ġ/g, '␣') + (u && !on ? '  ✓' : ''), cx, cy); });
      // ringkasan korpus
      const st = data.trace[data.trace.length - 1]; ctx.font = `500 11.5px ${T.font}`; ctx.fillStyle = T.ink2;
      const sum = [`korpus mini: 236 → ${st.tokens} token setelah 10 merge (${fx(st.ratio, 4)} byte/token)`, `korpus: 236 → ${st.tokens} token`]; ctx.fillText(sum.find((q) => ctx.measureText(q).width <= w - 2 * pad) || sum[1], pad, h - 28);
      ctx.font = `500 11px ${T.font}`; ctx.fillStyle = T.muted; const foot = ['✓ = merge yang dipakai kata ini · BPE ≠ morfologi: akar "main" terbelah', '✓ = dipakai kata ini']; ctx.fillText(foot.find((q) => ctx.measureText(q).width <= w - 2 * pad) || foot[1], pad, h - 11);
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 33) return; clock += Math.min(0.1, (now - last) / 1000 || 0.033); last = now; draw(); };
    size(); build(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Dari Huruf ke Byte (2D, HTML): grapheme → code point → byte UTF-8, normalisasi
     ===================================================================== */
  const SEG = typeof Intl !== 'undefined' && Intl.Segmenter ? new Intl.Segmenter('id', { granularity: 'grapheme' }) : null;
  const graphemes = (s) => (SEG ? Array.from(SEG.segment(s), (x) => x.segment) : Array.from(s));
  /** analisis satu teks: {g (grapheme), cp, bytes, u16, hex} */
  const utf8Info = (s) => ({ g: graphemes(s).length, cp: Array.from(s).length, bytes: ENC.encode(s).length, u16: s.length, hex: Array.from(ENC.encode(s), hex2).join(' ') });
  /** pola bit satu byte: k = posisi di urutan, n = panjang urutan → [penanda, sisa] */
  const bitSplit = (b, k, n) => { const s = b.toString(2).padStart(8, '0'), m = k > 0 ? 2 : n === 1 ? 1 : n + 1; return [s.slice(0, m), s.slice(m)]; };
  VAI.lab('lab-utf8', (el) => {
    const { c, r } = kit(el);
    const render = () => {
      const raw = c('text').value.slice(0, 200), form = c('form').value, s = form === 'asli' ? raw : raw.normalize(form), bits = c('bits').checked;
      const gs = graphemes(s);
      r('view').innerHTML = gs.length ? gs.map((g) => {
        const cps = Array.from(g), space = /^\s+$/.test(g);
        return `<div class="m06-g" title="grapheme: ${cps.length} code point, ${ENC.encode(g).length} byte"><div class="gl${space ? ' sp' : ''}">${space ? '␣ spasi' : esc(g)}</div><div class="cps">${cps.map((ch) => {
          const cp = ch.codePointAt(0), by = Array.from(ENC.encode(ch)), n = by.length;
          return `<div class="m06-cp"><div class="h">U+${cp.toString(16).toUpperCase().padStart(4, '0')}</div><div class="bs">${by.map((b, k) => { const [mk, rest] = bitSplit(b, k, n); return `<span class="m06-b b${n}">${bits ? `<span class="mk">${mk}</span>${rest}` : hex2(b)}</span>`; }).join('')}</div></div>`;
        }).join('')}</div></div>`;
      }).join('') : '<p class="muted">Teks kosong: 0 grapheme, 0 code point, 0 byte.</p>';
      const inf = utf8Info(s);
      r('out').innerHTML = stat(fi(inf.g), 'grapheme (huruf yang tampak)', 'acc') + stat(fi(inf.cp), 'code point · len() Python') + stat(fi(inf.bytes), 'byte UTF-8', 'cyan') + stat(fi(inf.u16), 'unit UTF-16 · .length JS');
      const rows = ['asli', 'NFC', 'NFD', 'NFKC', 'NFKD'].map((f) => { const t = f === 'asli' ? raw : raw.normalize(f), ii = utf8Info(t); return { f, t, ii, diff: t !== raw }; });
      r('forms').innerHTML = `<h4>Bentuk normalisasi teks asli</h4><table class="m06-forms"><thead><tr><th>bentuk</th><th>cp</th><th>byte</th><th class="m">byte awal (hex)</th></tr></thead><tbody>${rows.map((x) => `<tr class="${x.f === form ? 'on' : ''} ${x.diff ? 'diff' : ''}"><td>${x.f}</td><td>${x.ii.cp}</td><td>${x.ii.bytes}</td><td class="m">${esc(x.ii.hex.split(' ').slice(0, 6).join(' '))}${x.ii.bytes > 6 ? ' …' : ''}</td></tr>`).join('')}</tbody></table><p class="small muted mb0">Tanda ≠ = bentuk itu mengubah urutan code point teks asli.</p>`;
      const notes = [];
      if (/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(^|[^\uD800-\uDBFF])[\uDC00-\uDFFF]/.test(s)) notes.push('<span class="m06-warn">Ada surrogate tunggal (tempelan rusak): TextEncoder menggantinya dengan U+FFFD (EF BF BD).</span>');
      if (!SEG) notes.push('Browser ini tidak punya Intl.Segmenter: grapheme dihitung per code point.');
      if (/[\u{1F1E6}-\u{1F1FF}]/u.test(s)) notes.push('Bendera = dua regional indicator; sebagian sistem (mis. Windows) menampilkannya sebagai dua huruf, bukan gambar bendera.');
      if (s.includes('\u200D')) notes.push('U+200D (zero width joiner) menyambung emoji menjadi satu grapheme; jumlah grapheme emoji ZWJ bergantung versi Unicode browser.');
      r('note').innerHTML = notes.join(' ') || 'Kotak luar = satu grapheme. Kotak kuning = code point. Chip = byte UTF-8.';
    };
    r('presets').addEventListener('click', (e) => { const b = e.target.closest('button[data-p]'); if (!b) return; c('text').value = b.dataset.p; render(); });
    el.addEventListener('input', VAI.debounce(render, 40));
    el.addEventListener('change', render);
    render();
  });

  /* =====================================================================
     Lab 2 — BPE Trainer langkah demi langkah (2D): TXT.bpe.trainer + cermin segmentasi untuk tabel pasangan
     ===================================================================== */
  /** cermin keadaan trainer: kata unik (string byte-level) → segmentasi ID, diperbarui merge demi merge */
  const makeMirror = (text, dispLimit) => {
    const pre = TXT.bpe.pretokenize(text), f = new Map();
    pre.forEach((w) => f.set(w, (f.get(w) || 0) + 1));
    const words = Array.from(f, ([w, n]) => ({ w, f: n, s: Array.from(w, (ch) => BASEID.get(ch)) }));
    const disp = pre.slice(0, dispLimit).map((w) => Array.from(w, (ch) => BASEID.get(ch)));
    const apply = (a, b, nid) => { const one = (s) => { if (s.length < 2) return s; const o = []; for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === a && s[i + 1] === b) { o.push(nid); i++; } else o.push(s[i]); } return o; }; words.forEach((x) => { x.s = one(x.s); }); for (let i = 0; i < disp.length; i++) disp[i] = one(disp[i]); };
    const pairs = () => { const cnt = new Map(); for (const x of words) for (let i = 0; i < x.s.length - 1; i++) { const k = x.s[i] * 1048576 + x.s[i + 1]; cnt.set(k, (cnt.get(k) || 0) + x.f); } return Array.from(cnt, ([k, n]) => ({ a: Math.floor(k / 1048576), b: k % 1048576, n })).sort((p, q) => q.n - p.n || p.a - q.a || p.b - q.b); };
    return { words, disp, apply, pairs, nPre: pre.length };
  };
  /** encode dengan pencatatan pohon (untuk gambar pohon merge): simpul {id, kids, lvl, x} */
  const encodeTree = (tr, text, maxLeaves) => {
    const rank = new Map(tr.merges.map(([a, b], i) => [a * 1048576 + b, i])), roots = []; let leaf = 0, maxLvl = 0, cut = false;
    for (const w of TXT.bpe.pretokenize(text)) {
      const chars = Array.from(w); if (leaf + chars.length > maxLeaves) { cut = true; break; }
      let s = chars.map((ch) => ({ id: BASEID.get(ch), kids: null, lvl: 0, x: leaf++ }));
      for (;;) { let best = Infinity; for (let i = 0; i < s.length - 1; i++) { const r = rank.get(s[i].id * 1048576 + s[i + 1].id); if (r !== undefined && r < best) best = r; } if (best === Infinity) break; const [a, b] = tr.merges[best], nid = tr.mergeIds[best], o = []; for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i].id === a && s[i + 1].id === b) { const nd = { id: nid, kids: [s[i], s[i + 1]], lvl: Math.max(s[i].lvl, s[i + 1].lvl) + 1, x: (s[i].x + s[i + 1].x) / 2, rank: best }; maxLvl = Math.max(maxLvl, nd.lvl); o.push(nd); i++; } else o.push(s[i]); } s = o; }
      roots.push(...s);
    }
    return { roots, leaves: leaf, maxLvl, cut, ids: roots.map((q) => q.id) };
  };
  VAI.lab('lab-bpe-trainer', (el) => {
    const { c, r } = kit(el);
    let tr = null, mir = null, sat = false, auto = false, timer = 0, visible = true, gen = 0;
    const source = () => { const v = c('src').value; return v === 'mini' ? KORPUS : v === 'bm' ? bahasaMini() : (c('paste').value || '').slice(0, 20000); };
    const vis = () => c('vis').checked;
    const pairsP = Plot.mount(r('pairs'), ({ ctx, w, theme }) => {
      if (!mir) return;
      const P = mir.pairs(), top = P.slice(0, 10), ties = P.filter((p) => p.n === (P[0] || {}).n).length;
      const lab = (p) => (showTok(tr.vocab[p.a], vis()).text + '+' + showTok(tr.vocab[p.b], vis()).text);
      Plot.text(ctx, Plot.fitText(ctx, sat || !P.length ? ['tidak ada pasangan tersisa (jenuh)'] : ['pasangan teratas sekarang (merge berikutnya disorot)', 'pasangan teratas (berikutnya disorot)'], w - 10, { size: 12, weight: 650, theme }), 6, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      if (!P.length) return;
      Plot.hbars(ctx, { x0: 0, x1: w, y0: 24, y1: 24 + 10 * 21 }, top.map((p, i) => ({ label: lab(p), value: p.n, color: i === 0 ? theme.accent : p.n === P[0].n ? theme.yellow : theme.cyan })), { max: P[0].n, labelW: Math.min(104, w * 0.32), rowH: 18, gap: 3, fmt: (v) => String(v), theme, highlight: 0 });
      const p0 = P[0], p1 = P[1], ids = (p) => `(${p.a}, ${p.b})`;
      const m1 = ties > 1 ? [`seri ${ties} arah · ${lab(p0)} ${ids(p0)} menang atas ${lab(p1)} ${ids(p1)}: ID terkecil`, `seri ${ties} arah · menang: ID ${ids(p0)} terkecil`, `seri ${ties} · ID terkecil`] : [`berikutnya: ${lab(p0)} = ID ${ids(p0)} · tanpa seri`, 'tanpa seri'];
      Plot.text(ctx, Plot.fitText(ctx, m1, w - 8, { size: 11.5, theme }), 6, 24 + 10 * 21 + 14, { theme, size: 11.5, color: ties > 1 ? theme.yellow : theme.muted });
    }, { height: 262 });
    const curveP = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!tr) return;
      const ys = [1].concat(tr.trace.map((t) => t.ratio)), K = ys.length - 1, xMax = Math.max(10, K), yMax = Math.max(1.6, ys[K] * 1.12);
      const a = Plot.area(w, h, { l: 44, r: 12, t: 22, b: 34 }), { sx, sy } = Plot.axes(ctx, a, { x: [0, xMax], y: [1, yMax], xlabel: 'jumlah merge', theme, yfmt: (v) => fx(v, 1) });
      Plot.text(ctx, 'byte per token (rasio kompresi)', a.x0, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.line(ctx, null, ys, sx, sy, { color: theme.accent, width: 2, clip: a });
      Plot.dot(ctx, sx(K), sy(ys[K]), 4.5, theme.accent, theme.bg);
      Plot.text(ctx, fx(ys[K], 4), Math.min(sx(K) + 6, a.x1 - 44), sy(ys[K]) - 8, { theme, size: 11.5, mono: true, color: theme.ink });
    }, { height: 262 });
    const corpP = Plot.mount(r('corpus'), ({ ctx, w, h, theme }) => {
      if (!mir) return;
      const toks = []; mir.disp.forEach((s) => s.forEach((id) => { const st = tr.vocab[id], sh = showTok(st, vis()); toks.push({ text: sh.text, warn: !sh.ok, color: AFX.has(st) ? theme.green : Array.from(st).length > 1 ? theme.cyan : theme.muted }); }));
      { const part = mir.disp.length < mir.nPre ? ` (${mir.disp.length} dari ${fi(mir.nPre)} pra-token pertama)` : ''; Plot.text(ctx, Plot.fitText(ctx, [`korpus dengan batas token sekarang${part} · hijau = imbuhan, cyan = token gabungan`, `korpus sekarang${part} · hijau = imbuhan`, 'korpus · hijau = imbuhan'], w - 10, { size: 11.5, weight: 600, theme }), 6, 14, { theme, size: 11.5, weight: 600, color: theme.ink2 }); }
      const res = Plot.tokens(ctx, toks, 6, 24, w - 12, { theme, size: 12, pad: 3, gap: 2, rowGap: 4, visibleSpace: false, alpha: 0.2 }), need = Math.ceil(res.height) + 32;
      if (Math.abs(need - h) > 2) requestAnimationFrame(() => corpP.setHeight(need));
    }, { height: 160 });
    const treeP = Plot.mount(r('tree'), ({ ctx, w, h, theme }) => {
      if (!tr) return;
      const T = encodeTree(tr, c('test').value || ' ', 40), L = T.leaves;
      Plot.text(ctx, `pohon merge kata uji: ${L} byte → ${T.roots.length} token${T.cut ? ' (40 byte pertama)' : ''}`, 6, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      if (!L) return;
      const cw = Math.max(14, Math.min(46, (w - 12) / L)), x0 = 6 + Math.max(0, (w - 12 - cw * L) / 2), rowH = 30, base = h - 22, fs = Math.max(9.5, Math.min(13, cw * 0.42));
      const X = (x) => x0 + (x + 0.5) * cw, Y = (lvl) => base - lvl * rowH;
      const drawNode = (nd, isRoot) => {
        if (nd.kids) nd.kids.forEach((k) => { ctx.strokeStyle = theme.line2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X(nd.x), Y(nd.lvl) + 9); ctx.lineTo(X(k.x), Y(k.lvl) - 9); ctx.stroke(); drawNode(k, false); });
        const st = tr.vocab[nd.id], sh = showTok(st, vis()); ctx.font = `600 ${fs}px ${theme.mono}`; const tw = Math.max(cw - 3, ctx.measureText(sh.text).width + 8);
        const col = isRoot ? theme.yellow : AFX.has(st) ? theme.green : nd.kids ? theme.line2 : theme.panel2;
        ctx.globalAlpha = isRoot ? 0.3 : 0.22; ctx.fillStyle = AFX.has(st) ? theme.green : col; Plot.rrect(ctx, X(nd.x) - tw / 2, Y(nd.lvl) - 9, tw, 18, 4); ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = AFX.has(st) ? theme.green : isRoot ? theme.yellow : theme.line2; ctx.lineWidth = 1; Plot.rrect(ctx, X(nd.x) - tw / 2 + 0.5, Y(nd.lvl) - 8.5, tw - 1, 17, 4); ctx.stroke();
        ctx.fillStyle = theme.ink; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(sh.text, X(nd.x), Y(nd.lvl) + 0.5);
        if (nd.kids && cw >= 30) { ctx.fillStyle = theme.muted; ctx.font = `500 9.5px ${theme.mono}`; ctx.fillText('#' + nd.rank, X(nd.x) + tw / 2 + 9, Y(nd.lvl) - 6); }
        ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
      };
      T.roots.forEach((rt) => { drawNode(rt, true); ctx.fillStyle = theme.accent; ctx.font = `600 10.5px ${theme.mono}`; ctx.textAlign = 'center'; ctx.fillText(String(rt.id), X(rt.x), Y(rt.lvl) - 13); ctx.textAlign = 'left'; });
      const need = 30 + (T.maxLvl + 1) * rowH + 28; if (Math.abs(need - h) > 2) requestAnimationFrame(() => treeP.setHeight(need));
    }, { height: 150 });
    const refresh = () => {
      if (!tr) return;
      const st = tr.stats(), last = tr.trace[tr.trace.length - 1];
      pairsP.redraw(); curveP.redraw(); corpP.redraw(); treeP.redraw();
      const newT = tr.vocab.slice(256);
      r('vocab').innerHTML = `<h4>Vocabulary: 256 byte + ${newT.length} token baru</h4>` + (newT.length ? `<div class="m06-chips">${newT.slice(-60).map((t, i, arr) => `<span class="m06-chip${AFX.has(t) ? ' af' : ''}${i === arr.length - 1 ? ' new' : ''}">${esc(showTok(t, vis()).text)}</span>`).join('')}</div>${newT.length > 60 ? `<p class="small muted mb0">menampilkan 60 token terakhir dari ${newT.length}</p>` : ''}` : '<p class="small muted mb0">Belum ada merge. Klik "1 merge".</p>');
      r('out').innerHTML = stat(fi(st.merges) + (sat ? ' (jenuh)' : ''), 'merge', 'acc') + stat(fi(st.vocab), 'vocabulary (256 + merge)') + stat(fi(st.tokens), 'total token korpus', 'cyan') + stat(fx(st.ratio, 4), 'byte per token') + stat(last ? esc(`${showTok(last.pair[0], vis()).text} + ${showTok(last.pair[1], vis()).text} → ${showTok(last.new, vis()).text}`) + ` (${last.count})` : '—', 'merge terakhir (jumlah)');
      if (+c('target').value !== st.merges && st.merges <= 300) { c('target').value = st.merges; VAI.refreshControls(el); }
    };
    const stepOnce = () => { if (sat) return null; const info = tr.step(); if (!info) { sat = true; return null; } mir.apply(info.ids[0], info.ids[1], info.newId); return info; };
    const rebuild = () => { gen++; stopAuto(); const text = source(); sat = false; tr = TXT.bpe.trainer(text); mir = makeMirror(text, c('src').value === 'mini' ? 1000 : 70); refresh(); };
    const stopAuto = () => { auto = false; clearTimeout(timer); c('auto').textContent = 'Otomatis'; };
    const tick = () => { if (!auto) return; if (!visible) { timer = setTimeout(tick, 300); return; } const info = stepOnce(); refresh(); if (!info || tr.stats().merges >= 300) { stopAuto(); return; } timer = setTimeout(tick, 1000 / +c('speed').value); };
    c('one').addEventListener('click', () => { stopAuto(); stepOnce(); refresh(); });
    c('ten').addEventListener('click', () => { stopAuto(); for (let i = 0; i < 10; i++) if (!stepOnce()) break; refresh(); });
    c('auto').addEventListener('click', () => { if (auto) { stopAuto(); return; } auto = true; c('auto').textContent = 'Jeda'; tick(); });
    c('reset').addEventListener('click', rebuild);
    c('src').addEventListener('change', () => { r('pastebox').style.display = c('src').value === 'paste' ? '' : 'none'; if (c('src').value === 'paste' && !c('paste').value) c('paste').value = KORPUS + ' adik bermain bola. kakak bersepeda.'; rebuild(); });
    c('paste').addEventListener('input', VAI.debounce(() => { if (c('src').value === 'paste') rebuild(); }, 450));
    c('target').addEventListener('input', VAI.debounce(() => { stopAuto(); const k = +c('target').value; if (k < tr.stats().merges) { const keep = k; rebuild(); for (let i = 0; i < keep; i++) if (!stepOnce()) break; } else { while (tr.stats().merges < k) if (!stepOnce()) break; } refresh(); }, 60));
    c('test').addEventListener('input', VAI.debounce(refresh, 120));
    c('vis').addEventListener('change', refresh);
    c('speed').addEventListener('input', () => {});
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; }).observe(el);
    rebuild();
  });

  /* =====================================================================
     Lab 3 — Tokenizer Explorer (2D, aset nyata): TXT.tok r50k_base vs o200k_base
     ===================================================================== */
  const NAMA = { r50k: 'GPT-2 r50k_base', o200k: 'o200k_base' };
  VAI.lab('lab-tokenizer-explorer', (el) => {
    const { c, r } = kit(el);
    let res = null; const MAXSHOW = 400;
    const hits = {};
    const mk = (role) => { const p = Plot.mount(r(role), ({ ctx, w, h, theme }) => {
      if (!res) { Plot.text(ctx, 'memuat tokenizer… (dekompresi aset di browser)', 8, 20, { theme, size: 12.5, color: theme.muted }); return; }
      const R = res[role]; if (!R) return;
      Plot.text(ctx, `${NAMA[R.k]} · ${fi(R.ids.length)} token${R.ids.length > MAXSHOW ? ` (menampilkan ${MAXSHOW} pertama)` : ''}`, 6, 14, { theme, size: 12, weight: 650, color: R.k === 'o200k' ? theme.cyan : theme.accent });
      const out = Plot.tokens(ctx, R.chips, 6, 24, w - 12, { theme, size: 13, showIds: c('ids').checked, visibleSpace: c('sp').checked, active: R.active });
      hits[role] = out; const need = Math.max(70, Math.ceil(out.height) + 34); if (Math.abs(need - h) > 2) requestAnimationFrame(() => p.setHeight(need));
    }, { height: 110 }); return p; };
    const PA = mk('a'), PB = mk('b');
    const chipsOf = (tk, ids) => tk.tokens(ids.slice(0, MAXSHOW)).map((t) => { const lab = c('hex').checked ? t.bytes.map(hex2).join(' ') : t.text === null ? '⟨' + t.bytes.map(hex2).join(' ') + '⟩' : t.text; return { text: c('ids').checked ? padId(lab, t.id) : lab, id: t.id, warn: t.text === null, bytes: t.bytes, raw: t.text }; });
    const compute = () => {
      const text = c('text').value.slice(0, 20000), cmp = c('cmp').checked, ks = cmp ? ['r50k', 'o200k'] : [c('tok').value];
      r('selbox').style.display = cmp ? 'none' : '';
      res = {}; ks.forEach((k, i) => { const tk = getTok(k), ids = tk.encode(text); res[i === 0 ? 'a' : 'b'] = { k, ids, chips: chipsOf(tk, ids), active: -1 }; });
      r('b').style.display = cmp ? '' : 'none';
      PA.redraw(); if (cmp) PB.redraw();
      const price = Math.max(0, +c('price').value || 0), nb = ENC.encode(text).length, ncp = Array.from(text).length;
      let html = stat(fi(ncp), 'karakter (code point)') + stat(fi(nb), 'byte UTF-8');
      ks.forEach((k, i) => { const R = res[i === 0 ? 'a' : 'b']; html += stat(fi(R.ids.length), `token ${NAMA[k]}`, k === 'o200k' ? 'cyan' : 'acc') + stat(R.ids.length ? fx(nb / R.ids.length, 2) : '–', `byte/token ${k === 'o200k' ? 'o200k' : 'GPT-2'}`) + stat('$' + fx((R.ids.length * price) / 1e6 * 1000, 4), `biaya contoh per 1.000 teks ini (${k === 'o200k' ? 'o200k' : 'GPT-2'})`); });
      r('out').innerHTML = html;
    };
    const hover = (role) => (e) => { if (!res || !res[role] || !hits[role]) return; const pt = (role === 'a' ? PA : PB).pos(e), i = hits[role].hit(pt.x, pt.y), R = res[role]; if (i === R.active) return; R.active = i; (role === 'a' ? PA : PB).redraw(); if (i < 0) return; const ch = R.chips[i]; r('hover').innerHTML = `<b>${NAMA[R.k]}</b> · token ke-${i + 1} · ID <code>${ch.id}</code> · byte <code>${ch.bytes.map(hex2).join(' ')}</code> · ${ch.raw === null ? '<span class="m06-warn">potongan UTF-8 tak lengkap</span>' : 'teks <code>' + esc(JSON.stringify(ch.raw)) + '</code>'}`; };
    ['a', 'b'].forEach((role) => { r(role).addEventListener('mousemove', hover(role)); r(role).addEventListener('click', hover(role)); });
    r('presets').addEventListener('click', (e) => { const b = e.target.closest('button[data-p]'); if (!b) return; c('text').value = b.dataset.p; compute(); });
    c('text').addEventListener('input', VAI.debounce(compute, 300));
    el.addEventListener('change', (e) => { if (e.target !== c('text')) compute(); });
    c('price').addEventListener('input', VAI.debounce(compute, 200));
    PA.redraw();
    loadToks(['r50k', 'o200k'], compute);
  });

  /* =====================================================================
     Lab 4 — Karakter vs Kata vs Subword (2D): TXT.bpe dilatih per frame, cermin teks uji
     ===================================================================== */
  const WORDRE = /[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu;
  /** statistik karakter dan kata (latih 90% code point awal, uji sisanya) */
  const granStats = (text) => {
    const cps = Array.from(text), cut = Math.floor(0.9 * cps.length), train = cps.slice(0, cut).join(''), test = cps.slice(cut).join('');
    const cv = new Set(cps.slice(0, cut)), ctest = cps.slice(cut), coov = ctest.filter((ch) => !cv.has(ch)).length;
    const wtr = train.toLowerCase().match(WORDRE) || [], wte = test.toLowerCase().match(WORDRE) || [], wv = new Set(wtr), oovList = [];
    let woov = 0; for (const w of wte) if (!wv.has(w)) { woov++; if (!oovList.includes(w) && oovList.length < 10) oovList.push(w); }
    return { train, test, char: { V: cv.size, lenTr: cut, lenTe: ctest.length, oov: coov }, word: { V: wv.size, lenTr: wtr.length, lenTe: wte.length, oov: woov, list: oovList } };
  };
  /** encode satu potongan dengan k merge pertama (peringkat < k) */
  const encodeK = (tr, text, k) => { const rank = new Map(); for (let i = 0; i < Math.min(k, tr.merges.length); i++) rank.set(tr.merges[i][0] * 1048576 + tr.merges[i][1], i); const out = []; for (const w of TXT.bpe.pretokenize(text)) { let s = Array.from(w, (ch) => BASEID.get(ch)); for (;;) { let best = Infinity, bi = -1; for (let i = 0; i < s.length - 1; i++) { const r = rank.get(s[i] * 1048576 + s[i + 1]); if (r !== undefined && r < best) { best = r; bi = i; } } if (bi < 0) break; const [a, b] = tr.merges[best], nid = tr.mergeIds[best], o = []; for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === a && s[i + 1] === b) { o.push(nid); i++; } else o.push(s[i]); } s = o; } out.push(...s); } return out; };
  const GRAN = {};
  /** latih BPE per potongan waktu; onProg(k) dipanggil tiap frame; done() saat jenuh atau maxK */
  const granTrain = (key, text, maxK, onProg, done) => {
    if (GRAN[key] && GRAN[key].done) { done(GRAN[key]); return () => {}; }
    const st = GRAN[key] || (GRAN[key] = (() => { const S = granStats(text), tr = TXT.bpe.trainer(S.train), mt = makeMirror(S.test, 0); const tok0 = tr.stats().tokens, te0 = mt.words.reduce((a, x) => a + x.s.length * x.f, 0); return { S, tr, mt, trainTok: [tok0], testTok: [te0], done: false }; })());
    let stop = false;
    const run = () => {
      if (stop) return; const t0 = performance.now();
      while (performance.now() - t0 < 22) { if (st.tr.stats().merges >= maxK) { st.done = true; break; } const info = st.tr.step(); if (!info) { st.done = true; break; } st.mt.apply(info.ids[0], info.ids[1], info.newId); st.trainTok.push(info.tokens); st.testTok.push(st.mt.words.reduce((a, x) => a + x.s.length * x.f, 0)); }
      onProg(st); if (st.done) done(st); else requestAnimationFrame(run);
    };
    requestAnimationFrame(run);
    return () => { stop = true; };
  };
  VAI.lab('lab-granularitas', (el) => {
    const { c, r } = kit(el);
    let st = null, cancel = () => {}, curKey = '';
    const keyOf = () => { const v = c('src').value; return v === 'paste' ? 'paste:' + (c('paste').value || '').length + ':' + (c('paste').value || '').slice(0, 40) : v; };
    const textOf = () => { const v = c('src').value; return v === 'uu' ? VAI.assets['teks-uu28-2014'].text : v === 'mini' ? bahasaMini() : (c('paste').value || '').slice(0, 20000); };
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!st) { Plot.text(ctx, 'menyiapkan teks…', 10, 20, { theme, size: 12.5, color: theme.muted }); return; }
      const S = st.S, K = st.tr.stats().merges, k = Math.min(+c('k').value, K), logy = c('logy').checked;
      const pts = []; for (let i = 0; i <= K; i += (K > 400 ? 10 : 1)) pts.push([256 + i, st.testTok[i]]); pts.push([256 + K, st.testTok[K]]);
      const xs = [S.char.V, S.word.V, 256, 256 + K].filter((v) => v > 0), ys = [S.char.lenTe, S.word.lenTe, st.testTok[0], st.testTok[K]].filter((v) => v > 0);
      const xr = [Math.max(1, Math.min(...xs) * 0.7), Math.max(...xs) * 1.5], yr = logy ? [Math.max(1, Math.min(...ys) * 0.7), Math.max(...ys) * 1.4] : [0, Math.max(...ys) * 1.12];
      const a = Plot.area(w, h, { l: 56, r: 14, t: 30, b: 38 }), { sx, sy } = Plot.axes(ctx, a, { x: xr, y: yr, xlog: true, ylog: logy, xlabel: 'ukuran vocabulary V (skala log)', theme, yfmt: (v) => Plot.fmt(v) });
      Plot.text(ctx, 'panjang teks uji (token)', a.x0, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.line(ctx, pts.map((p) => p[0]), pts.map((p) => p[1]), sx, sy, { color: theme.accent, width: 2, clip: a });
      const mark = (x, y, col, label, dy) => { Plot.dot(ctx, sx(x), sy(y), 6, col, theme.bg); const lx = Math.min(Math.max(sx(x), a.x0 + 4), a.x1 - 4); Plot.text(ctx, label, lx, sy(y) + dy, { theme, size: 11.5, weight: 650, color: col, align: sx(x) > a.x0 + a.w * 0.6 ? 'right' : 'left' }); };
      mark(S.char.V, S.char.lenTe, theme.cyan, `karakter (V ${fi(S.char.V)})`, -10);
      mark(S.word.V, S.word.lenTe, theme.violet, `kata (V ${fi(S.word.V)}, OOV ${fx(100 * S.word.oov / Math.max(1, S.word.lenTe), 1)}%)`, 18);
      if (st.testTok[k] != null) mark(256 + k, st.testTok[k], theme.accent, `BPE k = ${fi(k)}`, -10);
      Plot.legend(ctx, [{ label: 'kurva BPE (k = 0 … ' + fi(K) + ')', color: theme.accent }], a.x0 + 8, a.y1 - 10, theme);
    }, { height: 300 });
    const read = () => {
      if (!st) return; const S = st.S, K = st.tr.stats().merges, k = Math.min(+c('k').value, K);
      const V = 256 + k, te = st.testTok[k], trn = st.trainTok[k];
      r('out').innerHTML = stat(`V ${fi(S.char.V)} · ${fi(S.char.lenTe)}`, `karakter: vocabulary · token uji (OOV ${fi(S.char.oov)})`, 'cyan') + stat(`V ${fi(S.word.V)} · ${fi(S.word.lenTe)}`, `kata: vocabulary · token uji (OOV ${fi(S.word.oov)} = ${fx(100 * S.word.oov / Math.max(1, S.word.lenTe), 2)}%)`) + stat(te != null ? `V ${fi(V)} · ${fi(te)}` : '…', `BPE k = ${fi(k)}: vocabulary · token uji (OOV 0)`, 'acc') + stat(te != null ? fx(S.test.length ? ENC.encode(S.test).length / te : 0, 3) : '…', 'BPE: byte per token (uji)') + stat(trn != null ? fi(trn) : '…', 'BPE: token latih');
      const noSpace = S.word.lenTr > 0 && (S.train.match(/\s/g) || []).length < S.train.length / 40;
      r('oov').innerHTML = `<h4>Contoh kata uji yang OOV bagi tokenizer kata${noSpace ? ' <span class="m06-warn">(teks hampir tanpa spasi: "kata" tidak bermakna)</span>' : ''}</h4>` + (S.word.list.length ? `<table class="m06-forms"><thead><tr><th>kata</th><th class="m">BPE k = ${fi(k)} (dengan spasi di depan)</th></tr></thead><tbody>${S.word.list.map((wd) => { const ids = encodeK(st.tr, ' ' + wd, k); return `<tr><td>${esc(wd)}</td><td class="m">${ids.map((i) => esc(showTok(st.tr.vocab[i], true).text)).join(' | ')}</td></tr>`; }).join('')}</tbody></table>` : '<p class="small muted mb0">Tidak ada OOV: semua kata uji sudah muncul di data latih (kosakata tertutup).</p>');
      const sat = st.done && K < +c('k').value;
      r('prog').textContent = st.done ? (sat ? `BPE jenuh pada ${fi(K)} merge (V ${fi(256 + K)}): semua pra-token latih sudah satu token.` : `BPE dilatih di browser sampai ${fi(K)} merge.`) : `melatih BPE di browser: ${fi(K)} merge…`;
    };
    const start = () => {
      cancel(); const key = keyOf(); curKey = key; const text = textOf();
      st = null; plot.redraw();
      later(() => { if (curKey !== key) return; cancel = granTrain(key, text, 4000, (s) => { if (curKey !== key) return; st = s; plot.redraw(); read(); }, (s) => { if (curKey !== key) return; st = s; plot.redraw(); read(); }); }, 30);
    };
    c('src').addEventListener('change', () => { r('pastebox').style.display = c('src').value === 'paste' ? '' : 'none'; if (c('src').value === 'paste' && !c('paste').value) c('paste').value = 'Ketik atau tempel teks di sini. Kata yang muncul di 10% akhir tetapi tidak di 90% awal dihitung sebagai OOV bagi tokenizer kata, sedangkan BPE byte-level tidak pernah gagal karena selalu bisa mundur ke byte.'; start(); });
    c('paste').addEventListener('input', VAI.debounce(() => { if (c('src').value === 'paste') start(); }, 600));
    c('k').addEventListener('input', VAI.debounce(() => { plot.redraw(); read(); }, 30));
    c('logy').addEventListener('change', () => plot.redraw());
    start();
  });

  /* =====================================================================
     Lab 5 — Biaya Token Bahasa Indonesia (2D, aset tabel-token-bahasa)
     ===================================================================== */
  const LANG = { eng: 'Inggris', ind: 'Indonesia', msa: 'Melayu', fil: 'Filipino', vie: 'Vietnam', hin: 'Hindi', arb: 'Arab', tha: 'Thai', zho: 'Mandarin', jpn: 'Jepang' };
  const TKN = { gpt2_r50k: 'GPT-2', cl100k: 'cl100k', o200k: 'o200k', 'qwen3.5': 'Qwen3.5', gemma4: 'Gemma 4', deepseek_v4: 'DeepSeek-V4', xlmr: 'XLM-R', indobert: 'IndoBERT' };
  const NOSPACE = new Set(['tha', 'zho', 'jpn']);
  const premium = (A, t, l) => A.token[t][l] / A.token[t].eng;
  VAI.lab('lab-token-indonesia', (el) => {
    const { c, r } = kit(el), A = VAI.assets['tabel-token-bahasa'];
    const kata = A.morfologi.kata; c('kata').innerHTML = kata.map((k, i) => `<option value="${i}"${k.kata === 'mempertanggungjawabkan' ? ' selected' : ''}>${k.kata}</option>`).join('');
    const checked = () => Array.from(r('toks').querySelectorAll('input:checked')).map((x) => x.dataset.t);
    const metricVal = (m, t, l) => (m === 'premium' ? premium(A, t, l) : m === 'tpw' ? A.token[t][l] / A.korpus[l].words_ws : A.token[t][l] / A.korpus[l].chars);
    const hatch = (ctx, col) => { const p = document.createElement('canvas'); p.width = p.height = 8; const g = p.getContext('2d'); g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); g.moveTo(0, 8); g.lineTo(8, 0); g.stroke(); return ctx.createPattern(p, 'repeat'); };
    const bars = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      const m = c('metric').value, T = checked(), langs = A.bahasa.filter((l) => !(m === 'tpw' && NOSPACE.has(l))); if (!T.length) { Plot.text(ctx, 'centang minimal satu tokenizer', 10, 20, { theme, size: 12.5, color: theme.muted }); return; }
      const pal = [theme.accent, theme.cyan, theme.yellow, theme.violet, theme.green, theme.orange, theme.ink2, theme.red], col = (t) => pal[A.tokenizer.indexOf(t) % pal.length];
      const items = T.map((t) => ({ label: TKN[t], color: col(t), mark: 'box' })), rows = Plot.legendRows(ctx, items, w - 60, theme).length;
      const vmax = Math.max(...langs.flatMap((l) => T.map((t) => metricVal(m, t, l)))) * 1.08;
      const a = Plot.area(w, h, { l: 44, r: 8, t: 16 + 16 * rows, b: 40 }), { sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, vmax], xticks: [], theme, yfmt: (v) => fx(v, v < 10 ? 1 : 0) });
      Plot.legendWrap(ctx, items, a.x0, 13, w - 60, theme);
      const gw = a.w / langs.length, bw = Math.max(2, (gw * 0.82) / T.length);
      langs.forEach((l, i) => {
        const gx = a.x0 + i * gw; if (l === 'ind') { ctx.save(); ctx.globalAlpha = 0.12; ctx.fillStyle = theme.yellow; ctx.fillRect(gx, a.y0, gw, a.h); ctx.restore(); }
        T.forEach((t, j) => { const v = metricVal(m, t, l), x = gx + gw * 0.09 + j * bw, y = sy(v); ctx.fillStyle = col(t); ctx.globalAlpha = 0.9; ctx.fillRect(x, y, bw - 1, a.y1 - y); ctx.globalAlpha = 1; const u = t === 'indobert' && A.indobertUNK[l] && A.indobertUNK[l].unk_rate > 0.05; if (u) { ctx.fillStyle = hatch(ctx, theme.bg); ctx.fillRect(x, y, bw - 1, a.y1 - y); } });
        Plot.text(ctx, gw < 46 ? l : LANG[l], gx + gw / 2, a.y1 + 14, { theme, size: 11, align: 'center', color: l === 'ind' ? theme.ink : theme.muted, weight: l === 'ind' ? 700 : 500 });
      });
      if (m === 'premium') { ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = theme.muted; ctx.beginPath(); ctx.moveTo(a.x0, sy(1)); ctx.lineTo(a.x1, sy(1)); ctx.stroke(); ctx.restore(); }
      Plot.text(ctx, { premium: 'premium terhadap Inggris (1 = sama)', tpw: 'token per kata (dipisah spasi)', tpc: 'token per karakter' }[m] + (T.includes('indobert') ? ' · arsir = IndoBERT dengan >5% [UNK]' : ''), a.x0, a.y1 + 32, { theme, size: 11, color: theme.muted });
    }, { height: 300 });
    const morf = Plot.mount(r('morf'), ({ ctx, w, h, theme }) => {
      const k = kata[+c('kata').value], rowsT = [['r50k_base', 'GPT-2'], ['o200k_base', 'o200k'], ['qwen3.5', 'Qwen3.5'], ['gemma4', 'Gemma 4'], ['indobert', 'IndoBERT']];
      Plot.text(ctx, Plot.fitText(ctx, [`"${k.kata}" dipecah lima tokenizer (spasi di depan = posisi tengah kalimat; IndoBERT tanpa spasi)`, `"${k.kata}" dipecah lima tokenizer`, `"${k.kata}"`], w - 10, { size: 11.5, weight: 650, theme }), 6, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      let y = 26; const narrow = w < 480, lw = narrow ? 6 : Math.min(110, w * 0.26);
      rowsT.forEach(([key, nm]) => { const pieces = k[key] || [], toks = pieces.map((p) => ({ text: p.replace(/^[Ġ▁ ]/, '␣'), color: /^(##)?(kan|an|nya|i)$|^[Ġ▁ ]?(mem|men|meng|meny|me|ber|di|ter|pe|pem|pen|peng|per|ke|se|memper)$/.test(p) ? theme.green : theme.cyan })); Plot.text(ctx, `${nm} (${pieces.length})`, 6, y + (narrow ? 10 : 15), { theme, size: 12, mono: true, color: theme.ink2 }); if (narrow) y += 16; const res = Plot.tokens(ctx, toks, lw, y, w - lw - 6, { theme, size: 12.5, visibleSpace: false }); y += Math.max(26, res.height) + 8; });
      const avg = A.morfologi.rataRata, l1 = `rata-rata 26 kata: GPT-2 ${fx(avg.r50k_base, 2)} · o200k ${fx(avg.o200k_base, 2)} · Qwen3.5 ${fx(avg['qwen3.5'], 2)}`, l2 = `Gemma 4 ${fx(avg.gemma4, 2)} · IndoBERT ${fx(avg.indobert, 2)} token`;
      if (narrow) { Plot.text(ctx, l1, 6, y + 12, { theme, size: 11, color: theme.muted }); Plot.text(ctx, l2, 6, y + 28, { theme, size: 11, color: theme.muted }); y += 16; } else Plot.text(ctx, l1 + ' · ' + l2, 6, y + 12, { theme, size: 11, color: theme.muted });
      const need = y + 24; if (Math.abs(need - h) > 2) requestAnimationFrame(() => morf.setHeight(need));
    }, { height: 230 });
    const calc = () => {
      const T = checked(), N = Math.max(1, +c('words').value || 1000), price = Math.max(0, +c('price').value || 0), W = +c('win').value;
      if (!T.length) { r('calc').innerHTML = '<p class="small muted mb0">Centang minimal satu tokenizer.</p>'; r('out').innerHTML = ''; return; }
      const rows = T.map((t) => { const p = premium(A, t, 'ind'), tok = (N * A.token[t].ind) / A.korpus.ind.words_ws; return { t, p, tok, cost: (tok / 1e6) * price, ctxEq: Math.floor((W * A.token[t].eng) / A.token[t].ind) }; });
      const best = rows.reduce((a, b) => (b.p < a.p ? b : a)), worst = rows.reduce((a, b) => (b.p > a.p ? b : a));
      r('calc').innerHTML = `<h4>Kalkulator: ${fi(N)} kata Indonesia · harga contoh $${fx(price, 2)} per 1 juta token · jendela ${fi(W)} token</h4><table class="m06-calc"><thead><tr><th>tokenizer</th><th>premium</th><th>token</th><th>biaya</th><th>isi setara Inggris</th></tr></thead><tbody>${rows.map((x) => `<tr class="${rows.length > 1 && x === best ? 'best' : rows.length > 1 && x === worst ? 'worst' : ''}"><td>${TKN[x.t]}${x.t === 'indobert' ? '*' : ''}</td><td>${fx(x.p, 3)}×</td><td>${fx(x.tok, 1)}</td><td>$${fx(x.cost, 6)}</td><td>${fi(x.ctxEq)}</td></tr>`).join('')}</tbody></table><p class="small muted mb0">token = kata × (token Indonesia / kata Indonesia NTREX); isi setara = jendela × token Inggris / token Indonesia (dibulatkan ke bawah).${T.includes('indobert') ? ' *IndoBERT: WordPiece khusus Indonesia; murah untuk Indonesia, tetapi bahasa lain banyak [UNK].' : ''}</p>`;
      r('out').innerHTML = stat(`${TKN[best.t]} ${fx(best.p, 2)}×`, 'premium Indonesia terendah', 'acc') + stat(`${TKN[worst.t]} ${fx(worst.p, 2)}×`, 'premium Indonesia tertinggi') + stat(fi(worst.tok - best.tok), `selisih token untuk ${fi(N)} kata`, 'cyan') + stat(fi(best.ctxEq - worst.ctxEq), 'selisih isi konteks setara (token)');
    };
    const all = () => { bars.redraw(); morf.redraw(); calc(); };
    el.addEventListener('change', all);
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'number') calc(); }, 150));
    all();
  });

  /* =====================================================================
     Lab 6 — Dari ID ke Baris Embedding (3D): V3.heatPlane + pita one-hot + baris terangkat
     ===================================================================== */
  const MODE_A = () => Array.from({ length: 6 }, (_, i) => Array.from({ length: 4 }, (_, j) => Math.round(((i * 4 + j) / 10 - 1) * 10) / 10));
  let LM260 = null;
  const lm260 = () => (LM260 = LM260 || LM.load(VAI.weights['stories260k']));
  const rowOf = (W, t) => (Array.isArray(W) ? W[t].slice() : Array.from(W.data.subarray(t * W.d, (t + 1) * W.d)));
  /** one-hot × W dihitung eksplisit (untuk animasi dan selftest) */
  const oneHotTimes = (W, V, d, t) => { const out = new Float64Array(d); for (let i = 0; i < V; i++) { const e = i === t ? 1 : 0, row = Array.isArray(W) ? W[i] : W.data.subarray(i * d, (i + 1) * d); for (let j = 0; j < d; j++) out[j] += e * row[j]; } return Array.from(out); };
  const rgbCss = (cmapv) => `rgb(${cmapv[0]},${cmapv[1]},${cmapv[2]})`;
  VAI.lab('lab-embedding-lookup-3d', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: 440, grid: { size: 10, div: 10 }, camera: [3.5, 3.2, 7], help: 'Seret: putar · Scroll: zoom · Arahkan ke bidang: nilai sel' });
    if (!v) { r('info').innerHTML = '<p>Visual 3D tidak tersedia. Rumusnya tetap: baris ke-t dari E = one-hot e_t × E.</p>'; }
    let anim = null, curMode = '';
    const state = () => {
      const mode = c('mode').value;
      if (mode === 'A') { const W = MODE_A(); return { mode, W, V: 6, d: 4, t: +c('id').value, ids: null, pos: 0 }; }
      const m = lm260(), ids = m.tok.encode(c('txt').value || 'Once upon a time'), pos = Math.min(+c('pos').value, ids.length - 1);
      return { mode, W: { data: m.W.tok, d: m.cfg.dim }, V: m.cfg.V, d: m.cfg.dim, t: ids[pos], ids, pos, pieces: ids.map((i) => (i === 1 ? '<s>' : m.tok.vocab[i])) };
    };
    const build = (S) => {
      if (!v) return; v.clear();
      const W2 = S.mode === 'A' ? S.W : Array.from({ length: S.V }, (_, i) => Array.from(S.W.data.subarray(i * S.d, (i + 1) * S.d)));
      const amax = Math.max(...W2.map((rw) => Math.max(...rw.map(Math.abs)))) || 1;
      const pw = S.mode === 'A' ? 2.4 : 3.2, ph = S.mode === 'A' ? 3.0 : 6.0, cy = ph / 2 + 0.25, top = cy + ph / 2, chh = ph / S.V, cww = pw / S.d;
      v.heatPlane(W2, { size: [pw, ph], pos: [0, cy, 0], cmap: 'diverge', vmin: -amax, vmax: amax, tip: (rr, cc, val) => `<b>E[${rr}, ${cc}]</b> = ${fx(val, S.mode === 'A' ? 1 : 4)}` });
      v.label(S.mode === 'A' ? 'E (V × d) = 6 × 4' : 'E (V × d) = 512 × 64', [0, top + 0.35, 0], { cls: 'small' });
      // pita one-hot
      const sx = -pw / 2 - 0.55;
      if (S.mode === 'A') { for (let i = 0; i < S.V; i++) v.box({ size: [0.36, chh * 0.86, 0.12], pos: [sx, top - (i + 0.5) * chh, 0], color: i === S.t ? '--accent' : '--line-2', opacity: i === S.t ? 1 : 0.55, tip: `e_t[${i}] = ${i === S.t ? 1 : 0}` }); }
      else { v.box({ size: [0.2, ph, 0.06], pos: [sx, cy, 0], color: '--line-2', opacity: 0.5, edges: false, tip: 'one-hot panjang 512: semua nol kecuali satu' }); v.box({ size: [0.36, Math.max(0.05, chh * 3), 0.14], pos: [sx, top - (S.t + 0.5) * chh, 0], color: '--accent', tip: `e_t[${S.t}] = 1` }); }
      v.label('one-hot (V)', [sx, top + 0.35, 0], { cls: 'plain small' });
      // penanda baris dan baris terangkat
      const ry = top - (S.t + 0.5) * chh;
      v.box({ size: [pw + 0.06, Math.max(0.04, chh), 0.02], pos: [0, ry, 0.02], color: '--accent', opacity: 0.35, edges: true, tip: `baris ${S.t}` });
      const row = rowOf(S.W, S.t), lift = 1.1, bh = S.mode === 'A' ? 0.36 : 0.22;
      row.forEach((val, j) => { const u = (val + amax) / (2 * amax); v.box({ size: [cww * 0.9, bh, 0.18], pos: [-pw / 2 + (j + 0.5) * cww, ry, lift], color: rgbCss(Plot.cmap('diverge', u)), edges: S.mode === 'A', tip: `E[${S.t}, ${j}] = ${fx(val, S.mode === 'A' ? 1 : 4)}` }); });
      v.line([[-pw / 2, ry, 0.05], [-pw / 2, ry, lift]], { color: '--accent', dashed: true }); v.line([[pw / 2, ry, 0.05], [pw / 2, ry, lift]], { color: '--accent', dashed: true });
      v.label(`E[${S.t}] (d = ${S.d})`, [pw / 2 + 0.35, ry, lift], { cls: 'small' });
      if (S.mode === 'A') row.forEach((val, j) => v.label(fx(val, 1), [-pw / 2 + (j + 0.5) * cww, ry - bh / 2 - 0.2, lift + 0.12], { cls: 'small' }));
      v.arrow([pw / 2 + 0.2, ry - 0.45, lift], [pw / 2 + 1.1, ry - 0.45, lift], { color: '--cyan' });
      v.label('residual stream', [pw / 2 + 0.65, ry - 0.72, lift], { cls: 'plain small' });
      S.sweep = v.box({ size: [pw + 0.14, Math.max(0.05, chh), 0.08], pos: [0, top - 0.5 * chh, 0.05], color: '--yellow', opacity: 0.0, edges: false });
      S.geo = { top, chh };
      if (curMode !== S.mode) { v.fit(null, 1.1, [0.55, 0.32, 1]); curMode = S.mode; }
    };
    const fmtRow = (row, mode) => ('[' + (mode === 'A' ? row.map((x) => fx(x, 1)).join('; ') : row.slice(0, 4).map((x) => fx(x, 3)).join('; ') + '; …') + ']').replace(/-/g, '−');
    const info = (S, sweepRow, acc) => {
      const row = rowOf(S.W, S.t), oh = oneHotTimes(S.W, S.V, S.d, S.t), diff = Math.max(...row.map((x, j) => Math.abs(x - oh[j]))), flop = 2 * S.V * S.d;
      r('out').innerHTML = stat(fi(S.t), 'token ID t', 'acc') + stat(esc(fmtRow(row, S.mode)), `baris E[t] (d = ${S.d})`, 'cyan') + stat(`0 vs ${fi(flop)}`, 'FLOP: lookup vs one-hot × E (2·V·d)') + stat(fx(diff, 1), 'selisih maks. lookup vs one-hot × E');
      let h = '';
      if (S.mode === 'A') h += `<h4>one-hot e<sub>${S.t}</sub> = [${Array.from({ length: S.V }, (_, i) => (i === S.t ? '<b>1</b>' : '0')).join(', ')}]</h4><p class="small mb0">e<sub>t</sub><sup>⊤</sup>E = Σ<sub>i</sub> e<sub>t</sub>[i] · E[i] = 1 · E[${S.t}] + 0 · (5 baris lain) = ${esc(fmtRow(row, 'A'))}</p>`;
      else h += `<h4>"${esc(c('txt').value)}" → ID [${S.ids.join(', ')}]</h4><p class="small mb0">${S.ids.map((id, i) => `<code${i === S.pos ? ' style="color:var(--accent)"' : ''}>${esc(JSON.stringify(S.pieces[i]))} = ${id}</code>`).join(' ')}</p><p class="small muted mb0">Baris terpilih = ${esc(JSON.stringify(S.pieces[S.pos]))} (ID ${S.t}); 4 nilai pertama dari 64.</p>`;
      if (sweepRow != null) h += `<p class="small mb0" style="margin-top:6px">Sapuan baris ${sweepRow}: e<sub>t</sub>[${sweepRow}] = ${sweepRow === S.t ? '<b>1</b> → tambah E[' + S.t + ']' : '0 → kontribusi nol'} · jumlah berjalan ${esc(fmtRow(acc, S.mode))}</p>`;
      r('info').innerHTML = h;
    };
    let S = null;
    const refresh = () => {
      const mode = c('mode').value; r('idbox').style.display = mode === 'A' ? '' : 'none'; r('txtbox').style.display = mode === 'B' ? '' : 'none'; r('posbox').style.display = mode === 'B' ? '' : 'none';
      if (mode === 'B') { const m = lm260(), n = m.tok.encode(c('txt').value || 'Once upon a time').length; const ps = c('pos'); ps.max = String(Math.max(0, n - 1)); if (+ps.value > n - 1) ps.value = String(n - 1); VAI.refreshControls(el); }
      if (anim) { cancelAnimationFrame(anim.raf); anim = null; }
      S = state(); build(S); info(S);
    };
    const runAnim = () => {
      if (!S || !v) return; if (anim) cancelAnimationFrame(anim.raf);
      const acc = new Array(S.d).fill(0); let row = -1, t0 = performance.now();
      const perSec = (S.mode === 'A' ? 1.2 : 60) * (+c('speed').value / 4);
      anim = { raf: 0 };
      const stepA = (now) => {
        const target = Math.min(S.V - 1, Math.floor(((now - t0) / 1000) * perSec));
        while (row < target) { row++; if (row === S.t) { const rw = rowOf(S.W, S.t); for (let j = 0; j < S.d; j++) acc[j] += rw[j]; } }
        if (S.sweep) { S.sweep.material.opacity = 0.45; S.sweep.position.y = S.geo.top - (row + 0.5) * S.geo.chh; }
        info(S, row, acc);
        if (row < S.V - 1) anim.raf = requestAnimationFrame(stepA); else { if (S.sweep) S.sweep.material.opacity = 0; anim = null; info(S, S.V - 1, acc); }
      };
      anim.raf = requestAnimationFrame(stepA);
    };
    c('anim').addEventListener('click', runAnim);
    c('mode').addEventListener('change', refresh);
    c('id').addEventListener('input', VAI.debounce(refresh, 40));
    c('pos').addEventListener('input', VAI.debounce(refresh, 40));
    c('txt').addEventListener('input', VAI.debounce(refresh, 300));
    refresh();
  });

  /* =====================================================================
     Lab 7 — Jebakan Tokenisasi (2D, aset nyata + praterhitung riset)
     ===================================================================== */
  /* praterhitung riset M06 (sidecar jebakan_token): token dan ID per tokenizer, 24 Des 2026 */
  const JEB = {"angka":[{"t":"12345678","k":{"r50k":[["123","45","678"],[10163,2231,30924]],"cl100k":[["123","456","78"],[4513,10961,2495]],"o200k":[["123","456","78"],[7633,19354,4388]],"qwen":[["1","2","3","4","5","6","7","8"],[16,17,18,19,20,21,22,23]],"gemma":[["1","2","3","4","5","6","7","8"],[236770,236778,236800,236812,236810,236825,236832,236828]],"ds":[["123","456","78"],[6895,18009,2597]]}},{"t":" 12345678","k":{"r50k":[[" 123","45","678"],[17031,2231,30924]],"cl100k":[[" ","123","456","78"],[220,4513,10961,2495]],"o200k":[[" ","123","456","78"],[220,7633,19354,4388]],"qwen":[["Ġ","1","2","3","4","5","6","7","8"],[220,16,17,18,19,20,21,22,23]],"gemma":[["▁","1","2","3","4","5","6","7","8"],[236743,236770,236778,236800,236812,236810,236825,236832,236828]],"ds":[["Ġ","123","456","78"],[223,6895,18009,2597]]}},{"t":"2026","k":{"r50k":[["20","26"],[1238,2075]],"cl100k":[["202","6"],[2366,21]],"o200k":[["202","6"],[1323,21]],"qwen":[["2","0","2","6"],[17,15,17,21]],"gemma":[["2","0","2","6"],[236778,236771,236778,236825]],"ds":[["202","6"],[939,24]]}},{"t":" 2026","k":{"r50k":[[" 20","26"],[1160,2075]],"cl100k":[[" ","202","6"],[220,2366,21]],"o200k":[[" ","202","6"],[220,1323,21]],"qwen":[["Ġ","2","0","2","6"],[220,17,15,17,21]],"gemma":[["▁","2","0","2","6"],[236743,236778,236771,236778,236825]],"ds":[["Ġ","202","6"],[223,939,24]]}},{"t":"3,14159","k":{"r50k":[["3",",","14","159"],[18,11,1415,19707]],"cl100k":[["3",",","141","59"],[18,11,9335,2946]],"o200k":[["3",",","141","59"],[18,11,16926,4621]],"qwen":[["3",",","1","4","1","5","9"],[18,11,16,19,16,20,24]],"gemma":[["3",",","1","4","1","5","9"],[236800,236764,236770,236812,236770,236810,236819]],"ds":[["3",",","141","59"],[21,14,9926,3318]]}},{"t":"1.000.000","k":{"r50k":[["1",".","000",".","000"],[16,13,830,13,830]],"cl100k":[["1",".","000",".","000"],[16,13,931,13,931]],"o200k":[["1",".","000",".","000"],[16,13,1302,13,1302]],"qwen":[["1",".","0","0","0",".","0","0","0"],[16,13,15,15,15,13,15,15,15]],"gemma":[["1",".","0","0","0",".","0","0","0"],[236770,236761,236771,236771,236771,236761,236771,236771,236771]],"ds":[["1",".","000",".","000"],[19,16,1320,16,1320]]}},{"t":"Rp150.000","k":{"r50k":[["R","p","150",".","000"],[49,79,8628,13,830]],"cl100k":[["Rp","150",".","000"],[62830,3965,13,931]],"o200k":[["Rp","150",".","000"],[99586,5215,13,1302]],"qwen":[["Rp","1","5","0",".","0","0","0"],[59647,16,20,15,13,15,15,15]],"gemma":[["Rp","1","5","0",".","0","0","0"],[108847,236770,236810,236771,236761,236771,236771,236771]],"ds":[["Rp","150",".","000"],[101450,4980,16,1320]]}}],"spasi":[{"t":"halo","k":{"r50k":[["h","alo"],[71,7335]],"cl100k":[["hal","o"],[12130,78]],"o200k":[["halo"],[141376]],"qwen":[["hal","o"],[11527,78]],"gemma":[["halo"],[95519]],"ds":[["hal","o"],[8604,81]]}},{"t":" halo","k":{"r50k":[[" h","alo"],[289,7335]],"cl100k":[[" halo"],[71812]],"o200k":[[" halo"],[111421]],"qwen":[["Ġhalo"],[68318]],"gemma":[["▁halo"],[34391]],"ds":[["Ġhalo"],[77095]]}},{"t":"Halo","k":{"r50k":[["H","alo"],[39,7335]],"cl100k":[["H","alo"],[39,12812]],"o200k":[["Halo"],[193254]],"qwen":[["H","alo"],[39,12169]],"gemma":[["Halo"],[65112]],"ds":[["H","alo"],[42,17198]]}},{"t":" Halo","k":{"r50k":[[" Halo"],[18597]],"cl100k":[[" Halo"],[46349]],"o200k":[[" Halo"],[99475]],"qwen":[["ĠHalo"],[43740]],"gemma":[["▁Halo"],[64642]],"ds":[["ĠH","alo"],[437,17198]]}},{"t":"HALO","k":{"r50k":[["H","AL","O"],[39,1847,46]],"cl100k":[["HAL","O"],[32814,46]],"o200k":[["HAL","O"],[61281,46]],"qwen":[["HAL","O"],[30674,46]],"gemma":[["HAL","O"],[38360,236806]],"ds":[["H","AL","O"],[42,2570,49]]}},{"t":"Indonesia","k":{"r50k":[["Ind","ones","ia"],[5497,1952,544]],"cl100k":[["Ind","onesia"],[1451,57772]],"o200k":[["Indonesia"],[162936]],"qwen":[["Indonesia"],[205898]],"gemma":[["Indonesia"],[107566]],"ds":[["Indonesia"],[110338]]}},{"t":" Indonesia","k":{"r50k":[[" Indonesia"],[16256]],"cl100k":[[" Indonesia"],[24922]],"o200k":[[" Indonesia"],[24664]],"qwen":[["ĠIndonesia"],[23220]],"gemma":[["▁Indonesia"],[14478]],"ds":[["ĠIndonesia"],[17302]]}},{"t":" indonesia","k":{"r50k":[[" ind","ones","ia"],[773,1952,544]],"cl100k":[[" indonesia"],[85478]],"o200k":[[" indonesia"],[126522]],"qwen":[["Ġindonesia"],[81466]],"gemma":[["▁indonesia"],[91629]],"ds":[["Ġind","ones","ia"],[1126,3408,601]]}},{"t":" INDONESIA","k":{"r50k":[[" IND","ONES","IA"],[24413,39677,3539]],"cl100k":[[" IND","ONES","IA"],[19877,61389,5987]],"o200k":[[" IND","ONES","IA"],[37642,109201,7068]],"qwen":[["ĠINDONESIA"],[207023]],"gemma":[["▁IND","ONES","IA"],[18524,74030,5299]],"ds":[["ĠIND","ONES","IA"],[38915,105272,8305]]}}],"salah_ketik":[{"t":" pemerintah","k":{"r50k":[[" p","emer","int","ah"],[279,24677,600,993]],"cl100k":[[" p","emer","int","ah"],[281,41996,396,1494]],"o200k":[[" pemerintah"],[126501]],"qwen":[["Ġpemerintah"],[171900]],"gemma":[["▁pemerintah"],[74692]],"ds":[["Ġpemerintah"],[102632]]}},{"t":" pemerinth","k":{"r50k":[[" p","emer","inth"],[279,24677,9304]],"cl100k":[[" p","emer","inth"],[281,41996,48121]],"o200k":[[" pemer","inth"],[88270,25536]],"qwen":[["Ġpemer","inth"],[155499,45452]],"gemma":[["▁pemer","inth"],[50255,27401]],"ds":[["Ġpemer","inth"],[67343,26305]]}},{"t":" pmerintah","k":{"r50k":[[" p","mer","int","ah"],[279,647,600,993]],"cl100k":[[" p","mer","int","ah"],[281,1195,396,1494]],"o200k":[[" p","mer","intah"],[275,1159,76647]],"qwen":[["Ġp","mer","intah"],[280,1134,152265]],"gemma":[["▁p","mer","intah"],[510,1042,45124]],"ds":[["Ġp","mer","intah"],[280,1336,64624]]}},{"t":" pemerintahh","k":{"r50k":[[" p","emer","int","ah","h"],[279,24677,600,993,71]],"cl100k":[[" p","emer","int","ah","h"],[281,41996,396,1494,71]],"o200k":[[" pemerintah","h"],[126501,71]],"qwen":[["Ġpemerintah","h"],[171900,71]],"gemma":[["▁pemerintah","h"],[74692,236754]],"ds":[["Ġpemerintah","h"],[102632,74]]}}],"hitung_huruf":[{"t":" strawberry","k":{"r50k":[[" strawberry"],[41236]],"cl100k":[[" strawberry"],[73700]],"o200k":[[" strawberry"],[101830]],"qwen":[["Ġstrawberry"],[70135]],"gemma":[["▁strawberry"],[35324]],"ds":[["Ġstrawberry"],[79430]]}},{"t":" mengerjakan","k":{"r50k":[[" men","ger","j","ak","an"],[1450,1362,73,461,272]],"cl100k":[[" m","enger","j","akan"],[296,10214,73,19818]],"o200k":[[" meng","er","jakan"],[8283,259,183373]],"qwen":[["Ġmengerjakan"],[209006]],"gemma":[["▁mengerjakan"],[174267]],"ds":[["Ġmeng","er","j","akan"],[9435,264,76,7568]]}},{"t":" kelapa","k":{"r50k":[[" ke","l","apa"],[885,75,32678]],"cl100k":[[" kel","apa"],[49328,18826]],"o200k":[[" kel","apa"],[20006,7063]],"qwen":[["Ġkelapa"],[213426]],"gemma":[["▁kel","apa"],[12361,8621]],"ds":[["Ġkel","apa"],[23334,13894]]}},{"t":" Mississippi","k":{"r50k":[[" Mississippi"],[13797]],"cl100k":[[" Mississippi"],[29538]],"o200k":[[" Mississippi"],[48355]],"qwen":[["ĠMississippi"],[27509]],"gemma":[["▁Mississippi"],[33946]],"ds":[["ĠMississippi"],[31329]]}}],"spasi_akhir":[{"t":"Ibu kota Indonesia adalah","k":{"r50k":[["I","bu"," k","ota"," Indonesia"," ad","al","ah"],[40,11110,479,4265,16256,512,282,993]],"cl100k":[["I","bu"," k","ota"," Indonesia"," adalah"],[40,20218,597,6217,24922,38660]],"o200k":[["I","bu"," kota"," Indonesia"," adalah"],[40,9936,66562,24664,18014]],"qwen":[["I","bu","Ġkota","ĠIndonesia","Ġadalah"],[40,19044,172069,23220,36316]],"gemma":[["I","bu","▁kota","▁Indonesia","▁adalah"],[236777,6489,57225,14478,10419]],"ds":[["I","bu","Ġkota","ĠIndonesia","Ġadalah"],[43,14066,100545,17302,13816]]}},{"t":"Ibu kota Indonesia adalah ","k":{"r50k":[["I","bu"," k","ota"," Indonesia"," ad","al","ah"," "],[40,11110,479,4265,16256,512,282,993,220]],"cl100k":[["I","bu"," k","ota"," Indonesia"," adalah"," "],[40,20218,597,6217,24922,38660,220]],"o200k":[["I","bu"," kota"," Indonesia"," adalah"," "],[40,9936,66562,24664,18014,220]],"qwen":[["I","bu","Ġkota","ĠIndonesia","Ġadalah","Ġ"],[40,19044,172069,23220,36316,220]],"gemma":[["I","bu","▁kota","▁Indonesia","▁adalah","▁"],[236777,6489,57225,14478,10419,236743]],"ds":[["I","bu","Ġkota","ĠIndonesia","Ġadalah","Ġ"],[43,14066,100545,17302,13816,223]]}}],"glitch":[{"t":" SolidGoldMagikarp","k":{"r50k":[[" SolidGoldMagikarp"],[43453]],"cl100k":[[" Solid","Gold","Mag","ik","arp"],[22925,26509,34015,1609,8035]],"o200k":[[" Solid","Gold","Mag","ik","arp"],[35764,30717,20101,507,11784]],"qwen":[["ĠSolid","Gold","Mag","ik","arp"],[21451,24629,31823,1524,7628]],"gemma":[["▁Solid","Gold","Mag","ik","arp"],[26361,21713,22092,727,8598]],"ds":[["ĠSolid","Gold","Mag","ik","arp"],[32768,37231,39599,635,9705]]}},{"t":" petertodd","k":{"r50k":[[" petertodd"],[37444]],"cl100k":[[" pet","ert","odd"],[6896,531,14898]],"o200k":[[" pet","ert","odd"],[5716,805,18303]],"qwen":[["Ġpet","ert","odd"],[6541,517,14137]],"gemma":[["▁pet","ert","odd"],[4493,907,19808]],"ds":[["Ġpet","ert","odd"],[6875,997,19512]]}},{"t":" davidjl","k":{"r50k":[[" davidjl"],[23282]],"cl100k":[[" davidjl"],[99944]],"o200k":[[" david","jl"],[134317,42627]],"qwen":[["Ġdavidjl"],[95425]],"gemma":[["▁david","jl"],[87821,54691]],"ds":[["Ġd","avid","jl"],[283,22406,87647]]}},{"t":"SolidGoldMagikarp","k":{"r50k":[["Solid","GoldMagikarp"],[46933,42202]],"cl100k":[["Solid","Gold","Mag","ik","arp"],[47041,26509,34015,1609,8035]],"o200k":[["Solid","Gold","Mag","ik","arp"],[64600,30717,20101,507,11784]],"qwen":[["Solid","Gold","Mag","ik","arp"],[44408,24629,31823,1524,7628]],"gemma":[["Solid","Gold","Mag","ik","arp"],[58632,21713,22092,727,8598]],"ds":[["Solid","Gold","Mag","ik","arp"],[86442,37231,39599,635,9705]]}}]};
  const JNAMA = { r50k: 'GPT-2', cl100k: 'cl100k', o200k: 'o200k', qwen: 'Qwen3.5', gemma: 'Gemma 4', ds: 'DeepSeek-V4' };
  const JEXPL = {
    angka: '<b>Angka panjang.</b> GPT-2 memotong angka menurut merge yang kebetulan ada, jadi digit yang sama jatuh di posisi token berbeda antarbilangan. o200k dan DeepSeek-V4 memotong per tiga digit dari kiri; Qwen3.5 dan Gemma 4 per digit. Pemotongan teratur memudahkan pola aritmetika dipelajari.',
    spasi: '<b>Spasi di depan dan kapitalisasi.</b> "halo", " halo", "Halo", " Halo" adalah token berbeda dengan ID berbeda; model harus belajar sendiri bahwa maknanya sama. Kata di awal teks (tanpa spasi) dan huruf kapital semua sering terpecah lebih banyak.',
    salah_ketik: '<b>Salah ketik.</b> Satu huruf salah mengubah seluruh deret token: " pemerintah" satu token di o200k, tetapi " pemerinth" dan " pmerintah" menjadi potongan-potongan lain yang tidak mirip dari sisi ID.',
    hitung_huruf: '<b>Menghitung huruf.</b> Kata umum seperti " strawberry" adalah satu token: model menerima satu ID, bukan sepuluh huruf. Menjawab "berapa huruf r?" menuntut pengetahuan ejaan yang tersimpan di bobot.',
    spasi_akhir: '<b>Spasi di akhir prompt.</b> Regex menempelkan spasi ke kata berikutnya, jadi spasi di akhir prompt menjadi token spasi tersendiri. Di data latih token itu jarang mendahului kata, sehingga model berada di keadaan yang tidak biasa.',
    glitch: '<b>Glitch token.</b> " SolidGoldMagikarp" satu token di vocabulary GPT-2 tetapi hampir tidak ada di data training model, sehingga embedding-nya nyaris tidak terlatih. Sudut pertahanan: deteksi token kurang terlatih dari bobot dan tokenizer (Land &amp; Bartolo 2024), lalu saring atau tangani di masukan.',
  };
  const JDEF = { angka: '12345678 + 87654321 = 99999999', spasi: 'halo Halo  halo HALO', salah_ketik: ' pemerintah pemerinth pmerintah', hitung_huruf: 'Berapa huruf r dalam strawberry?', spasi_akhir: 'Ibu kota Indonesia adalah ', glitch: ' SolidGoldMagikarp davidjl' };
  VAI.lab('lab-jebakan-token', (el) => {
    const { c, r } = kit(el);
    let cat = 'angka', tryRes = null;
    const cards = Plot.mount(r('cards'), ({ ctx, w, h, theme }) => {
      const ex = JEB[cat], keys = c('all').checked ? ['r50k', 'cl100k', 'o200k', 'qwen', 'gemma', 'ds'] : ['r50k', 'o200k'];
      const cols = w >= 640 ? 2 : 1, colW = (w - 6) / cols, lw = Math.min(92, colW * 0.3);
      /** satu kartu contoh di (x0, y0) selebar cw; kembalikan tingginya */
      const card = (e, x0, y0, cw) => {
        let y = y0; Plot.text(ctx, JSON.stringify(e.t).replace(/ /g, '·'), x0 + 6, y + 13, { theme, size: 12.5, weight: 700, mono: true, color: theme.ink }); y += 22;
        const nar = cw < 470;
        keys.forEach((k) => { const [toks, ids] = e.k[k], chips = toks.map((q, i) => ({ text: padId(q.replace(/^[Ġ▁]/, ' '), ids[i]), id: ids[i], color: k === 'o200k' ? theme.cyan : k === 'r50k' ? theme.accent : theme.violet })); Plot.text(ctx, `${JNAMA[k]} (${toks.length})`, x0 + 6, y + (nar ? 9 : 14), { theme, size: 11.5, mono: true, color: theme.ink2 }); if (nar) y += 15; const rs = Plot.tokens(ctx, chips, x0 + (nar ? 6 : lw), y, cw - (nar ? 6 : lw) - 10, { theme, size: 12, showIds: true, pad: 4 }); y += Math.max(30, rs.height) + 6; });
        return y - y0 + 8;
      };
      let y = 6;
      for (let i = 0; i < ex.length; i += cols) { let hh = 0; for (let j = 0; j < cols && i + j < ex.length; j++) hh = Math.max(hh, card(ex[i + j], j * colW, y, colW)); y += hh; }
      const need = y + 4; if (Math.abs(need - h) > 2) requestAnimationFrame(() => cards.setHeight(need));
    }, { height: 300 });
    const tryP = Plot.mount(r('try'), ({ ctx, w, h, theme }) => {
      if (!tryRes) { Plot.text(ctx, 'memuat tokenizer… (dekompresi aset di browser)', 8, 20, { theme, size: 12.5, color: theme.muted }); return; }
      let y = 4; const nar = w < 470, lw = nar ? 6 : Math.min(92, w * 0.24);
      Plot.text(ctx, 'coba sendiri (dihitung di browser):', 6, y + 12, { theme, size: 11.5, weight: 650, color: theme.ink2 }); y += 20;
      tryRes.forEach((R) => { Plot.text(ctx, `${JNAMA[R.k]} (${R.ids.length})`, 6, y + (nar ? 9 : 14), { theme, size: 11.5, mono: true, color: theme.ink2 }); if (nar) y += 15; const rs = Plot.tokens(ctx, R.chips.slice(0, 200), lw, y, w - lw - 6, { theme, size: 12, showIds: true, pad: 4 }); y += Math.max(30, rs.height) + 8; });
      const need = y + 4; if (Math.abs(need - h) > 2) requestAnimationFrame(() => tryP.setHeight(need));
    }, { height: 120 });
    const doTry = () => {
      const s = c('try').value.slice(0, 200), sel = c('tk').value, ks = sel === 'both' ? ['r50k', 'o200k'] : [sel];
      tryRes = ks.map((k) => { const tk = getTok(k), ids = tk.encode(s); return { k, ids, chips: tk.tokens(ids).map((t) => ({ text: padId(t.text === null ? '⟨' + t.bytes.map(hex2).join(' ') + '⟩' : t.text, t.id), id: t.id, warn: t.text === null, color: k === 'o200k' ? Plot.theme().cyan : Plot.theme().accent })) }; });
      tryP.redraw();
      const g = tryRes.find((x) => x.k === 'r50k'), o = tryRes.find((x) => x.k === 'o200k');
      r('out').innerHTML = (g ? stat(fi(g.ids.length), 'token GPT-2 (coba sendiri)', 'acc') : '') + (o ? stat(fi(o.ids.length), 'token o200k (coba sendiri)', 'cyan') : '') + stat(fi(Array.from(s).length), 'karakter') + stat(fi(ENC.encode(s).length), 'byte UTF-8');
    };
    const setCat = (k) => { cat = k; el.querySelectorAll('[data-c=cat] button').forEach((b) => b.classList.toggle('on', b.dataset.v === k)); r('expl').innerHTML = JEXPL[k] + ' <a href="#s-dampak">Penjelasan di bagian dampak.</a>'; cards.redraw(); };
    el.querySelector('[data-c=cat]').addEventListener('click', (e) => { const b = e.target.closest('button[data-v]'); if (!b) return; setCat(b.dataset.v); c('try').value = JDEF[b.dataset.v]; if (TOK.r50k && TOK.o200k) doTry(); });
    c('all').addEventListener('change', () => cards.redraw());
    c('try').addEventListener('input', VAI.debounce(() => { if (TOK.r50k && TOK.o200k) doTry(); }, 200));
    c('tk').addEventListener('change', () => { if (TOK.r50k && TOK.o200k) doTry(); });
    setCat('angka');
    loadToks(['r50k', 'o200k'], doTry);
  });

  /* ---------- selftest: nilai acuan dari riset R06 §7 / sidecar, bukan dari kode lab ---------- */
  (VAI.m06 = VAI.m06 || {}).selftest = () => {
    const out = [], row = (lab, name, got, exp, tol = 0) => ({ lab, name, got, exp, tol, pass: typeof exp === 'number' ? Math.abs(got - exp) <= tol : got === exp });
    const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    // lab-utf8 (R06 §7.1)
    const e = TXT.utf8('é');
    out.push(row('lab-utf8', 'é (U+00E9) → byte C3 A9', e.hex, 'C3 A9'), row('lab-utf8', '€ → E2 82 AC', TXT.utf8('€').hex, 'E2 82 AC'));
    const fam = utf8Info('\u{1F468}\u200D\u{1F469}\u200D\u{1F467}');
    out.push(row('lab-utf8', '👨‍👩‍👧: cp/byte/UTF-16 = 5/18/8', `${fam.cp}/${fam.bytes}/${fam.u16}`, '5/18/8'), row('lab-utf8', 'é NFD → 65 CC 81 (3 byte, 2 cp)', `${utf8Info('e\u0301').hex}|${utf8Info('e\u0301').cp}`, '65 CC 81|2'), row('lab-utf8', 'NFKC ﬁ²Ａ → fi2A', 'ﬁ²Ａ'.normalize('NFKC'), 'fi2A'), row('lab-utf8', 'pola bit byte awal € = 1110', bitSplit(0xe2, 0, 3)[0], '1110'));
    // lab-bpe-trainer (R06 §7.2)
    const tr = TXT.bpe.train(KORPUS, { merges: 10 });
    out.push(row('lab-bpe-trainer', '10 merge korpus mini', tr.trace.map((t) => t.new).join(','), 'an,kan,Ġm,in,ny,Ġme,ain,di,it,nya'), row('lab-bpe-trainer', 'jumlah merge', tr.trace.map((t) => t.count).join(','), '16,10,10,7,7,6,5,5,5,5'), row('lab-bpe-trainer', 'jumlah seri', tr.trace.map((t) => t.ties).join(','), '1,2,1,2,1,1,5,3,2,1'), row('lab-bpe-trainer', 'total token per langkah', tr.trace.map((t) => t.tokens).join(','), '220,210,200,193,186,180,175,170,165,160'), row('lab-bpe-trainer', 'rasio akhir 1,4750', tr.stats().ratio, 1.475, 1e-12));
    out.push(row('lab-bpe-trainer', 'encode " dimainkannya"', tr.encode(' dimainkannya').join(','), '220,263,76,262,257,265'), row('lab-bpe-trainer', 'pohon kata uji = encode', encodeTree(tr, ' dimainkannya', 40).ids.join(','), '220,263,76,262,257,265'), row('lab-bpe-trainer', 'encode "Ibu memainkan musik!"', tr.encode('Ibu memainkan musik!').join(','), '40,65,84,261,76,262,257,258,84,82,72,74,0'));
    const t2 = TXT.bpe.trainer(KORPUS), mir = makeMirror(KORPUS, 0); let consistent = true; for (let i = 0; i < 30; i++) { const top = mir.pairs()[0], info = t2.step(); if (!info) break; if (!top || top.a !== info.ids[0] || top.b !== info.ids[1]) consistent = false; mir.apply(info.ids[0], info.ids[1], info.newId); }
    out.push(row('lab-bpe-trainer', 'tabel pasangan cermin = merge trainer (30 langkah)', consistent ? 1 : 0, 1));
    const bm = TXT.bpe.train(bahasaMini(), { merges: 10 });
    out.push(row('lab-bpe-trainer', 'Bahasa Mini rasio 10 merge 1,29153', bm.stats().ratio, 1.29153, 5e-6));
    // lab-tokenizer-explorer (R06 §7.3)
    const g = getTok('r50k'), o = getTok('o200k');
    out.push(row('lab-tokenizer-explorer', 'r50k "Selamat pagi, Indonesia!"', g.encode('Selamat pagi, Indonesia!').join(','), '48767,321,265,279,18013,11,16256,0'), row('lab-tokenizer-explorer', 'o200k "Selamat pagi, Indonesia!"', o.encode('Selamat pagi, Indonesia!').join(','), '28059,16873,154622,11,24664,0'), row('lab-tokenizer-explorer', 'o200k "Harga: Rp150.000 (2026)"', o.encode('Harga: Rp150.000 (2026)').join(','), '147664,25,76668,5215,13,1302,350,1323,21,8'), row('lab-tokenizer-explorer', 'r50k 🙂👍🏽', g.encode('🙂👍🏽').join(','), '8582,25081,41840,235,8582,237,121'), row('lab-tokenizer-explorer', 'teks bawaan: 19 vs 12 token', `${g.encode('Selamat pagi, Indonesia! Saya sedang belajar tokenisasi.').length}/${o.encode('Selamat pagi, Indonesia! Saya sedang belajar tokenisasi.').length}`, '19/12'));
    // lab-granularitas (R06 §7.4)
    const S = granStats(VAI.assets['teks-uu28-2014'].text);
    out.push(row('lab-granularitas', 'karakter V / uji', `${S.char.V}/${S.char.lenTe}/${S.char.oov}`, '74/10992/0'), row('lab-granularitas', 'kata V / latih / uji / OOV', `${S.word.V}/${S.word.lenTr}/${S.word.lenTe}/${S.word.oov}`, '1598/16856/2055/103'), row('lab-granularitas', 'OOV pertama', S.word.list.slice(0, 5).join(','), 'pemilihan,kreasi,dimasukan,mengalihwujudkan,merubah'));
    const tu = TXT.bpe.train(S.train, { merges: 100 }), mu = makeMirror(S.test, 0); tu.trace.forEach((t) => mu.apply(t.ids[0], t.ids[1], t.newId));
    out.push(row('lab-granularitas', 'BPE k = 100: V / latih / uji', `${tu.vocab.length}/${tu.stats().tokens}/${mu.words.reduce((a, x) => a + x.s.length * x.f, 0)}`, '356/51484/6032'), row('lab-granularitas', 'encodeK k = 100 = cermin (uji)', encodeK(tu, S.test, 100).length, 6032));
    // lab-token-indonesia (R06 §7.5)
    const A = VAI.assets['tabel-token-bahasa'];
    out.push(row('lab-token-indonesia', 'premium o200k 1,27140', premium(A, 'o200k', 'ind'), 1.2714, 5e-5), row('lab-token-indonesia', 'konteks 1.000.000 → 786.532', Math.floor(1e6 * A.token.o200k.eng / A.token.o200k.ind), 786532), row('lab-token-indonesia', 'GPT-2 premium 2,03708', premium(A, 'gpt2_r50k', 'ind'), 2.03708, 5e-6), row('lab-token-indonesia', '1.000 kata → o200k 1.641,8 token', 1000 * A.token.o200k.ind / A.korpus.ind.words_ws, 1641.8, 0.05), row('lab-token-indonesia', 'rata-rata token kata berimbuhan r50k 4,38', A.morfologi.rataRata.r50k_base, 4.3846, 1e-3));
    // lab-embedding-lookup-3d (R06 §7.6)
    const W = MODE_A();
    out.push(row('lab-embedding-lookup-3d', 'ID 3 → [0,2; 0,3; 0,4; 0,5]', eq(W[3], [0.2, 0.3, 0.4, 0.5]) ? 1 : 0, 1), row('lab-embedding-lookup-3d', 'ID 0 → [−1,0; −0,9; −0,8; −0,7]', eq(W[0], [-1, -0.9, -0.8, -0.7]) ? 1 : 0, 1), row('lab-embedding-lookup-3d', 'ID 5 → [1,0; 1,1; 1,2; 1,3]', eq(W[5], [1, 1.1, 1.2, 1.3]) ? 1 : 0, 1), row('lab-embedding-lookup-3d', 'one-hot × W = lookup (batch [3,0,3])', Math.max(...[3, 0, 3].flatMap((t) => oneHotTimes(W, 6, 4, t).map((x, j) => Math.abs(x - W[t][j])))), 0, 1e-12));
    const m = lm260();
    out.push(row('lab-embedding-lookup-3d', 'tokenizer 512: "Once upon a time" = [1,403,407,261,378]', m.tok.encode('Once upon a time').join(','), '1,403,407,261,378'), row('lab-embedding-lookup-3d', 'Mode B: 2·V·d = 65.536 FLOP', 2 * m.cfg.V * m.cfg.dim, 65536), row('lab-embedding-lookup-3d', 'Mode B: one-hot × E = lookup (ID 403)', Math.max(...oneHotTimes({ data: m.W.tok, d: m.cfg.dim }, m.cfg.V, m.cfg.dim, 403).map((x, j) => Math.abs(x - m.W.tok[403 * m.cfg.dim + j]))), 0, 1e-12));
    // lab-jebakan-token (R06 §7.7)
    out.push(row('lab-jebakan-token', 'o200k halo / ␣halo / Halo / ␣Halo', ['halo', ' halo', 'Halo', ' Halo'].map((s) => o.encode(s).join(',')).join('|'), '141376|111421|193254|99475'), row('lab-jebakan-token', 'r50k " SolidGoldMagikarp" = [43453]', g.encode(' SolidGoldMagikarp').join(','), '43453'), row('lab-jebakan-token', 'o200k "12345678" = 123|456|78', o.tokens(o.encode('12345678')).map((t) => t.text).join('|'), '123|456|78'), row('lab-jebakan-token', 'r50k "2026" = [1238, 2075]', g.encode('2026').join(','), '1238,2075'), row('lab-jebakan-token', 'data praterhitung o200k "12345678" = encode di browser', JEB.angka[0].k.o200k[1].join(','), o.encode('12345678').join(',')), row('lab-jebakan-token', 'teks bawaan "coba sendiri": 12 vs 13 token', `${g.encode(JDEF.angka).length}/${o.encode(JDEF.angka).length}`, '12/13'));
    return out;
  };
})();
