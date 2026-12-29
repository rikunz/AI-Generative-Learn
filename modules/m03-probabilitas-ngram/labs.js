/* =========================================================================
   M03 · Probabilitas, Teori Informasi & Language Model N-gram — lab interaktif.
   Semua angka dihitung di browser: TXT.mini (Bahasa Mini v1, distribusi eksak), TXT.ngram (MLE/add-k/KN),
   TXT.softmax/entropy, dan aset teks-uu28-2014. Vektor uji: research/R03-probabilitas-ngram.md §7.
   ========================================================================= */
(function () {
  'use strict';
  const M = TXT.mini, VOCAB = M.VOCAB, STOI = new Map(VOCAB.map((t, i) => [t, i]));
  const LN2 = Math.LN2, FLOOR_BIT = 1.546536, FLOOR_PPL = 2.921149, FLOOR_CHAR_PPL = 1.271534;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const fx = (v, d = 3) => (Number.isNaN(v) ? 'NaN' : !isFinite(v) ? (v > 0 ? '∞' : '−∞') : Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−'));
  const fn0 = (v) => Number(v).toLocaleString('id-ID');
  const pct = (v, d = 1) => fx(100 * v, d) + '%';
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const big = (v) => { if (v < 1e6) return fn0(Math.round(v)); const e = Math.floor(Math.log10(v)), m = v / 10 ** e; return fx(m, 2) + '·10' + String(e).split('').map((ch) => SUP[ch]).join(''); };
  const log2 = (x) => Math.log(x) / LN2;
  const later = (fn, ms) => setTimeout(fn, ms || 0);
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  /** judul kanvas: kandidat pertama yang muat di lebar kanvas (label kanvas dicek di 390 px) */
  const ttl = (ctx, cands, w, theme, y) => Plot.text(ctx, Plot.fitText(ctx, cands, w - 16, { size: 12, weight: 650, theme }), 8, y || 15, { size: 12, weight: 650, theme, color: theme.ink2 });

  /* ---------- sumber bersama ---------- */
  let LANG_READY = false;
  const lang = () => { if (!LANG_READY) { M.language(); LANG_READY = true; } return M.language(); };
  const tokId = (t) => (STOI.has(t) ? STOI.get(t) : -1);
  /** langkah chain rule: [{tok, p}] untuk token (sudah termasuk '</s>' bila diminta); berhenti setelah p = 0 pertama */
  const chainSteps = (tokens) => { lang(); const pre = [], out = []; for (const t of tokens) { const i = tokId(t), p = i < 0 ? 0 : M.nextDist(pre)[i]; out.push({ tok: t, p, unknown: i < 0 }); if (!(p > 0)) break; pre.push(t); } return out; };
  const parseTokens = (s) => String(s || '').toLowerCase().replace(/([.?])/g, ' $1 ').split(/\s+/).filter(Boolean).filter((t) => t !== '<s>');
  let PREFIX_COUNTS = null;
  /** jumlah awalan berbeda per kedalaman t = 1..11 (token sesudah <s>, termasuk </s>) dari kalimat terurut */
  const prefixCounts = () => {
    if (PREFIX_COUNTS) return PREFIX_COUNTS;
    const S = lang().sent, cnt = new Array(12).fill(0); let prev = null;
    for (const s of S) { const a = s.ids; let l = 0; if (prev) { const L = Math.min(a.length, prev.length); while (l < L && a[l] === prev[l]) l++; } for (let t = l + 1; t <= a.length; t++) cnt[t]++; prev = a; }
    return (PREFIX_COUNTS = cnt.slice(1));
  };
  let MINI_DATA = null;
  const miniData = () => (MINI_DATA = MINI_DATA || { train: M.corpus(20000, 1), test: M.corpus(2000, 2) });
  const MINI_KN = {};
  /** model KN Bahasa Mini orde n (latih corpus(20000, 1), vocab penuh V = 87); smoothing boleh diubah sementara oleh pemanggil */
  const miniLM = (n) => (MINI_KN[n] = MINI_KN[n] || TXT.ngram(n, { smoothing: 'kn', d: 0.75 }).fit(miniData().train, VOCAB));
  /** siapkan model 1..nmax satu per tick; onStep(k) untuk progres */
  const prepMini = (nmax, onStep, done) => { let n = 1; const step = () => { while (n <= nmax && MINI_KN[n]) n++; if (n > nmax) { done(); return; } onStep(n); later(() => { miniLM(n); n++; step(); }, 16); }; step(); };
  const withSmooth = (lm, sm, k, fn) => { const s0 = lm.smoothing, k0 = lm.k; lm.smoothing = sm; if (k != null) lm.k = k; try { return fn(); } finally { lm.smoothing = s0; lm.k = k0; } };

  /* =====================================================================
     HERO — tangga surprisal: kalimat Bahasa Mini token demi token, peluang eksak dan jumlah bit
     ===================================================================== */
  const HERO_SENTS = ['budi makan nasi .', 'kucing yang makan nasi itu mengeong .', 'hewan budi adalah anjing .', 'budi membeli buku . dia membaca buku itu .', 'dua tambah tiga sama dengan lima .'];
  VAI.lab('hero-m03', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Animasi: kalimat Bahasa Mini dibangun token demi token; tiap langkah menurunkan tangga sebesar kejutan token (bit), dan hasil kali peluangnya adalah peluang kalimat.'); el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let w = 300, h = 300, data = null, clock = 0, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const PER = 0.95, HOLD = 2.6;
    const rr = (x, y, ww, hh, r) => { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + ww, y, x + ww, y + hh, r); ctx.arcTo(x + ww, y + hh, x, y + hh, r); ctx.arcTo(x, y + hh, x, y, r); ctx.arcTo(x, y, x + ww, y, r); ctx.closePath(); };
    const draw = () => {
      const T = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const pad = 16, mono = T.mono;
      if (!data) { ctx.fillStyle = T.muted; ctx.font = `500 13px ${mono}`; ctx.fillText('menghitung peluang eksak Bahasa Mini…', pad, pad + 14); return; }
      const total = data.reduce((a, s) => a + s.steps.length * PER + HOLD, 0);
      let t = reduce ? data[0].steps.length * PER + 0.01 : clock % total, si = 0;
      while (si < data.length - 1 && t > data[si].steps.length * PER + HOLD) { t -= data[si].steps.length * PER + HOLD; si++; }
      const S = data[si], L = S.steps.length, shown = Math.min(L, Math.floor(t / PER) + 1), ph = Math.min(1, (t - (shown - 1) * PER) / (PER * 0.55)), done = t >= L * PER;
      ctx.textBaseline = 'middle';
      ctx.fillStyle = T.muted; ctx.font = `600 11.5px ${T.font}`; { const cands = ['P(kalimat) = hasil kali peluang token · Bahasa Mini v1, peluang eksak', 'P(kalimat) = hasil kali peluang token (Bahasa Mini v1)', 'P(kalimat) = Π p · Bahasa Mini v1']; ctx.fillText(cands.find((t) => ctx.measureText(t).width <= w - 2 * pad) || cands[2], pad, pad + 2); }
      // chip token
      const fs = Math.max(12, Math.min(14.5, w / 30)); ctx.font = `600 ${fs}px ${mono}`;
      let x = pad, y = pad + 30; const chipH = 24;
      ctx.fillStyle = T.muted; ctx.font = `500 11px ${mono}`; ctx.fillText('<s>', x, y); x += ctx.measureText('<s>').width + 8; ctx.font = `600 ${fs}px ${mono}`;
      for (let k = 0; k < shown; k++) { const wd = S.steps[k].tok, tw = ctx.measureText(wd).width + 14; if (x + tw > w - pad) { x = pad; y += chipH + 6; } const cur = k === shown - 1 && !done; ctx.globalAlpha = 0.2; ctx.fillStyle = cur ? T.accent : T.yellow; rr(x, y - chipH / 2, tw, chipH, 6); ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = cur ? T.accent : T.line2; ctx.lineWidth = 1; rr(x + 0.5, y - chipH / 2 + 0.5, tw - 1, chipH - 1, 6); ctx.stroke(); ctx.fillStyle = T.ink; ctx.fillText(wd, x + 7, y + 1); x += tw + 6; }
      // tangga
      const top = y + chipH / 2 + 26, bot = h - 40, x0 = pad + 34, x1 = w - pad - 6;
      const maxB = Math.max(S.bits, FLOOR_BIT * L) * 1.08, sy = (b) => top + (b / maxB) * (bot - top), colW = (x1 - x0) / L;
      ctx.strokeStyle = T.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, top); ctx.lineTo(x0, bot); ctx.stroke();
      ctx.fillStyle = T.muted; ctx.font = `500 10.5px ${mono}`; ctx.textAlign = 'right'; [0, Math.round(maxB / 2), Math.floor(maxB)].forEach((b) => ctx.fillText(String(-b).replace('-', '−'), x0 - 5, sy(b))); ctx.textAlign = 'left';
      ctx.save(); ctx.translate(pad + 2, (top + bot) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText('log₂ P (bit)', 0, 0); ctx.restore();
      ctx.setLineDash([5, 4]); ctx.strokeStyle = T.cyan; ctx.beginPath(); ctx.moveTo(x0, sy(0)); ctx.lineTo(x0 + L * colW, sy(FLOOR_BIT * L)); ctx.stroke(); ctx.setLineDash([]);
      let cum = 0; const fsS = Math.max(10, Math.min(12, colW * 0.36));
      for (let k = 0; k < shown; k++) {
        const st = S.steps[k], b = -log2(st.p), grow = k === shown - 1 && !done && !reduce ? ph : 1, xa = x0 + k * colW, nb = cum + b * grow;
        ctx.strokeStyle = T.ink2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(xa, sy(cum)); ctx.lineTo(xa + colW * 0.5, sy(cum)); ctx.stroke();
        ctx.fillStyle = T.accent; ctx.globalAlpha = 0.85; ctx.fillRect(xa + colW * 0.5 - 4, sy(cum), 8, Math.max(1.5, sy(nb) - sy(cum))); ctx.globalAlpha = 1;
        ctx.strokeStyle = T.ink2; ctx.beginPath(); ctx.moveTo(xa + colW * 0.5, sy(nb)); ctx.lineTo(xa + colW, sy(nb)); ctx.stroke();
        ctx.fillStyle = T.ink2; ctx.font = `500 ${fsS}px ${mono}`; ctx.textAlign = 'center';
        if (colW > 30) { ctx.fillText(fx(st.p, st.p >= 0.995 ? 0 : 3), xa + colW * 0.5, sy(cum) - 9); ctx.fillStyle = b > 0.01 ? T.accent : T.muted; ctx.fillText(b > 0.01 ? fx(b, 1) : '0', xa + colW * 0.5 + (b > 0.01 ? 0 : 0), sy(nb) + 11); }
        ctx.textAlign = 'left'; cum = nb;
      }
      ctx.font = `600 ${Math.max(11.5, Math.min(13.5, w / 40))}px ${mono}`; ctx.fillStyle = done ? T.accent : T.muted;
      const P = S.steps.slice(0, shown).reduce((a, s) => a * s.p, 1);
      const sumB = S.steps.slice(0, shown).reduce((acc2, st2) => acc2 + log2(st2.p), 0);
      ctx.fillText(`Π p = ${P < 1e-3 ? P.toExponential(2).replace('.', ',').replace('e-', '·10^−') : fx(P, 4)}   Σ log₂ p = ${fx(sumB, 2)} bit`, pad, h - 22);
      ctx.fillStyle = T.cyan; ctx.font = `500 10.5px ${T.font}`; ctx.textAlign = 'right'; ctx.fillText('garis putus: lantai 1,55 bit/token', w - pad, h - 8); ctx.textAlign = 'left';
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 33) return; clock += Math.min(0.1, (now - last) / 1000 || 0.033); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce && data) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    later(() => { data = HERO_SENTS.map((s) => { const steps = chainSteps(parseTokens(s).concat(['</s>'])); return { steps, bits: steps.reduce((a, st) => a - log2(st.p), 0) }; }); draw(); if (vis && !reduce) { last = performance.now(); cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); } }, 260);
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Pohon probabilitas kalimat (3D): X = sebaran saudara, Y = −bit kumulatif, Z = posisi token
     ===================================================================== */
  const CONTOH = ['budi makan nasi .', 'kucing yang makan nasi itu mengeong .', 'dua tambah tiga sama dengan lima .', 'hewan budi adalah anjing .', 'budi membeli buku . dia membaca buku itu .'];
  const greedyPath = () => { lang(); const pre = []; for (let s = 0; s < 14; s++) { const d = M.nextDist(pre); let b = 0; for (let i = 1; i < d.length; i++) if (d[i] > d[b]) b = i; const t = VOCAB[b]; if (t === '</s>') break; pre.push(t); } return pre; };
  /** bangun pohon best-first: anak top-K + simpul "lainnya"; jalur terpilih selalu diekspansi lebih dulu */
  const buildTree = (D, K, sel, budget) => {
    lang();
    const root = { tok: '<s>', prefix: [], p: 1, P: 1, bits: 0, depth: 0, kids: [], onSel: true };
    const frontier = [root]; let count = 1, truncated = 0; const perDepth = new Array(D + 1).fill(0); perDepth[0] = 1;
    while (frontier.length) {
      let bi = 0; for (let i = 1; i < frontier.length; i++) { const a = frontier[i], b = frontier[bi]; if ((a.onSel && !b.onSel) || (a.onSel === b.onSel && a.P > b.P)) bi = i; }
      const nd = frontier.splice(bi, 1)[0];
      if (nd.depth >= D || nd.tok === '</s>' || nd.other) continue;
      const dist = M.nextDist(nd.prefix), items = [];
      for (let i = 0; i < dist.length; i++) if (dist[i] > 0) items.push([i, dist[i]]);
      items.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
      const kids = items.slice(0, K), selTok = nd.onSel && nd.depth < sel.length ? sel[nd.depth] : null;
      if (selTok && !kids.some((k) => VOCAB[k[0]] === selTok)) { const it = items.find((k) => VOCAB[k[0]] === selTok); if (it) kids.push(it); }
      const rest = items.filter((x) => !kids.includes(x)), restMass = rest.reduce((a, x) => a + x[1], 0), need = kids.length + (rest.length ? 1 : 0);
      if (!nd.onSel && count + need > budget) { truncated++; continue; }
      for (const [i, p] of kids) { const ch = { tok: VOCAB[i], prefix: nd.prefix.concat([VOCAB[i]]), p, P: nd.P * p, bits: nd.bits - log2(p), depth: nd.depth + 1, kids: [], parent: nd, onSel: !!(selTok && VOCAB[i] === selTok) }; nd.kids.push(ch); frontier.push(ch); count++; perDepth[ch.depth]++; }
      if (rest.length) { const o = { tok: `lainnya (${rest.length})`, other: true, nOther: rest.length, prefix: nd.prefix, p: restMass, P: nd.P * restMass, bits: nd.bits - log2(restMass), depth: nd.depth + 1, kids: [], parent: nd }; nd.kids.push(o); count++; perDepth[o.depth]++; }
    }
    return { root, count, truncated, perDepth };
  };
  VAI.lab('lab-pohon-kalimat-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const narrow = () => el.clientWidth < 620;
    const v = V3.create(host, { height: narrow() ? 380 : 460, grid: false, camera: [6, 4, 14], help: 'Seret: putar · Scroll: zoom · Klik simpul: pilih jalurnya' });
    let sel = parseTokens(c('kal').value), tree = null, ci = 0, building = false;
    const unit = () => c('unit').value, lf = (p) => (unit() === 'bit' ? log2(p) : Math.log(p)), U = () => (unit() === 'bit' ? 'bit' : 'nat');
    // grafik awalan per kedalaman
    const chart = Plot.mount(r('prefix'), ({ ctx, w, h, theme }) => {
      if (!tree) return;
      const pc = prefixCounts(), a = Plot.area(w, h, { l: 52, r: 12, t: 30, b: 34 }), D = +c('depth').value;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.5, 11.5], y: [1, 2e5], ylog: true, xticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], theme, xlabel: 'kedalaman t (posisi token)' });
      const bw = Math.max(4, (a.w / 11) * 0.6);
      pc.forEach((n, i) => { const t = i + 1, x = sx(t); ctx.fillStyle = t <= D ? theme.accent : theme.line2; ctx.globalAlpha = t <= D ? 0.85 : 0.9; ctx.fillRect(x - bw / 2, sy(n), bw, a.y1 - sy(n)); ctx.globalAlpha = 1; if (w > 430 || t % 2 === 1) Plot.text(ctx, fn0(n), x, sy(n) - 4, { align: 'center', size: 10, mono: true, theme, color: theme.ink2 }); });
      tree.perDepth.forEach((n, t) => { if (t < 1 || !n) return; const x = sx(t); ctx.strokeStyle = theme.cyan; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(x - bw / 2 - 2, sy(n)); ctx.lineTo(x + bw / 2 + 2, sy(n)); ctx.stroke(); });
      const title = Plot.fitText(ctx, ['awalan berbeda per kedalaman di Bahasa Mini (total 120.377 kalimat) · garis cyan = simpul digambar', 'awalan berbeda per kedalaman · cyan = digambar', 'awalan per kedalaman'], w - 16, { size: 12, weight: 650, theme });
      Plot.text(ctx, title, 8, 16, { size: 12, weight: 650, theme, color: theme.ink2 });
    }, { height: 210 });
    // tabel langkah + readout
    const paintInfo = () => {
      const hasEnd = sel.length && sel[sel.length - 1] === '</s>', toks = hasEnd ? sel : sel.concat(['</s>']), steps = chainSteps(toks);
      let lp = 0, ok = true, zeroAt = -1;
      const rows = steps.map((s, k) => { if (!(s.p > 0)) { ok = false; zeroAt = k; } else lp += lf(s.p); const cls = !(s.p > 0) ? 'zero' : s.p >= 0.9999999 ? 'det' : ''; return `<tr class="${cls}"><td>${k + 1}</td><td>${esc(s.tok)}</td><td>${s.unknown ? 'bukan token' : fx(s.p, 6)}</td><td>${s.p > 0 ? fx(lf(s.p), 3) : '−∞'}</td></tr>`; }).join('');
      let note = '';
      if (zeroAt >= 0) { const s = steps[zeroAt]; note = s.tok === '</s>' && zeroAt === toks.length - 1 ? `<p class="m03-warn mb0">Kalimat belum selesai: P(&lt;/s&gt;) = 0 setelah awalan ini. Hasil kali di bawah adalah peluang awalan saja.</p>` : `<p class="m03-warn mb0">Langkah ${zeroAt + 1} ("${esc(s.tok)}") ${s.unknown ? 'bukan token Bahasa Mini' : 'tidak mungkin dalam Bahasa Mini'}: hasil kali berhenti di nol.</p>`; }
      r('info').innerHTML = `<h4>Langkah chain rule</h4><div class="table-wrap"><table class="m03-steps"><thead><tr><th>t</th><th>token</th><th>p</th><th>log (${U()})</th></tr></thead><tbody>${rows}</tbody></table></div>${note}<p class="m03-small mb0">Baris abu-abu: token deterministik (p = 1, 0 ${U()}).</p>`;
      const valid = zeroAt < 0, prefixOnly = zeroAt === toks.length - 1 && steps[zeroAt].tok === '</s>';
      const P = valid ? Math.exp(steps.reduce((a, s) => a + Math.log(s.p), 0)) : prefixOnly ? Math.exp(steps.slice(0, -1).reduce((a, s) => a + Math.log(s.p), 0)) : 0;
      const sumL = valid || prefixOnly ? lp : -Infinity, nTok = valid ? steps.length : prefixOnly ? steps.length - 1 : steps.length;
      const pplTok = valid ? Math.pow(2, -steps.reduce((a, s) => a + log2(s.p), 0) / steps.length) : NaN;
      r('out').innerHTML = stat(P === 0 ? '0' : P < 1e-4 ? P.toExponential(3).replace('.', ',').replace('e-', '·10^−') : fx(P, 6), valid ? 'P(kalimat) = Π p' : prefixOnly ? 'P(awalan)' : 'P = 0 (mustahil)', valid ? 'acc' : 'bad') + stat(fx(sumL, 3) + ' ' + U(), 'Σ log p') + stat(valid ? fx(pplTok, 3) : '–', 'perplexity per token (2^(−Σlog₂p/N))', 'cyan') + stat(fn0(nTok), 'token terprediksi') + stat(tree ? fn0(tree.count) : '–', 'simpul digambar (maks 1.500)') + stat(fn0(lang().size), 'kalimat berbeda di bahasa');
    };
    // gambar 3D
    let lastFit = '';
    const draw3d = () => {
      if (!v || !tree) return;
      v.clear();
      const THREE = v.THREE, T = Plot.theme(), nodes = [], edges = [], small = narrow();
      // tata letak pohon klasik: X = posisi token (kiri → kanan), Y = sebaran saudara, Z = −bit kumulatif (makin tak mungkin, makin jauh)
      let leaf = 0; const place = (nd) => { if (!nd.kids.length) { nd.lx = leaf++; return nd.lx; } const xs = nd.kids.map(place); nd.lx = (xs[0] + xs[xs.length - 1]) / 2; return nd.lx; };
      place(tree.root);
      const D = +c('depth').value, H = small ? 8 : 9.5, dx = small ? 1.7 : 2.4, sz = 0.3, sy = (y) => (leaf > 1 ? (0.5 - y / (leaf - 1)) * H : 0);
      let maxBits = 1; const walk = (nd) => { if (!nd.other && nd.bits > maxBits) maxBits = nd.bits; nd.kids.forEach(walk); }; walk(tree.root);
      const pos = (nd) => [nd.depth * dx, sy(nd.lx), -Math.min(nd.bits, 40) * sz];
      const colOf = (nd) => { if (nd.other) return T.muted; const u = Math.min(1, nd.bits / Math.max(6, maxBits)), cc = Plot.cmap('viridis', 1 - 0.85 * u); return `rgb(${cc[0]},${cc[1]},${cc[2]})`; };
      const rec = (nd) => { nodes.push(nd); nd.kids.forEach((ch) => { edges.push([nd, ch]); rec(ch); }); }; rec(tree.root);
      // cabang = silinder instanced; jari-jari ∝ p bersyarat; simpul "lainnya" tipis abu-abu
      const geo = new THREE.CylinderGeometry(1, 1, 1, 7, 1), mat = new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0.05 });
      const im = new THREE.InstancedMesh(geo, mat, Math.max(1, edges.length)), m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), va = new THREE.Vector3(), vb = new THREE.Vector3(), mid = new THREE.Vector3(), dir = new THREE.Vector3(), scl = new THREE.Vector3(), colr = new THREE.Color();
      edges.forEach(([a, b], i) => { va.set(...pos(a)); vb.set(...pos(b)); dir.subVectors(vb, va); const L = dir.length(); dir.normalize(); q.setFromUnitVectors(up, dir); mid.addVectors(va, vb).multiplyScalar(0.5); const rad = b.other ? 0.006 : (b.onSel ? 0.022 : 0.005) + 0.055 * b.p; scl.set(rad, L, rad); m4.compose(mid, q, scl); im.setMatrixAt(i, m4); colr.set(b.onSel ? T.accent : colOf(b)); im.setColorAt(i, colr); });
      im.instanceMatrix.needsUpdate = true; if (im.instanceColor) im.instanceColor.needsUpdate = true; im.frustumCulled = false; v.root.add(im);
      const fmtP = (p) => (p < 1e-4 ? p.toExponential(2).replace('.', ',') : fx(p, 4));
      const sph = v.spheres(nodes.map((nd) => ({ pos: pos(nd), r: nd.depth === 0 ? 0.11 : nd.onSel ? 0.085 : nd.other ? 0.035 : 0.045, color: nd.depth === 0 ? '--ink' : nd.onSel ? '--accent' : nd.other ? '--muted' : colOf(nd), tip: nd.depth === 0 ? '<b>&lt;s&gt;</b>akar: awal kalimat' : `<b>${esc(nd.prefix.slice(-4).join(' '))}${nd.other ? ' · ' + esc(nd.tok) : ''}</b>${nd.other ? `${nd.nOther} token lain digabung, massa ${fx(nd.p, 4)}` : `p bersyarat ${fx(nd.p, 4)}`}<br>P(awalan) = ${fmtP(nd.P)} · ${fx(nd.bits, 2)} bit` })), { onClick: (i) => { const nd = nodes[i]; if (!nd || nd.depth === 0 || nd.other) return; sel = nd.prefix.slice(); c('kal').value = sel.filter((t) => t !== '</s>').join(' '); rebuild(); } });
      sph.mesh.frustumCulled = false;
      // label: anak akar (yang bukan "lainnya") dan jalur terpilih
      const lab = new Set(); tree.root.kids.forEach((ch, i) => { if (!ch.other && (!small || i < 5)) lab.add(ch); });
      nodes.forEach((nd) => { if (nd.onSel && nd.depth > 0) lab.add(nd); });
      lab.forEach((nd) => { const p = pos(nd); v.label(nd.tok, [p[0], p[1] + 0.26, p[2]], { cls: 'small' + (nd.onSel ? '' : ' plain') }); });
      v.label('<s>', [-0.45, 0, 0], { cls: 'small' });
      for (let d = 1; d <= D; d++) if (!small || d === 1 || d === D) v.label(`t = ${d}`, [d * dx, -H / 2 - 0.6, 0], { cls: 'small plain' });
      const key = `${D}|${c('k').value}|${small}`;
      // kotak pembatas dihitung dari posisi simpul: Box3.setFromObject tidak memperhitungkan matriks instance
      if (key !== lastFit) { const box = new THREE.Box3(), pv = new THREE.Vector3(); nodes.forEach((nd) => box.expandByPoint(pv.set(...pos(nd)))); for (let d = 1; d <= D; d++) box.expandByPoint(pv.set(d * dx, -H / 2 - 0.9, 0)); box.expandByScalar(0.3); v.fit(box, 1.04, [0.32, 0.22, 1]); lastFit = key; }
    };
    const rebuild = () => {
      if (building) return; building = true;
      try {
        const D = +c('depth').value, K = +c('k').value;
        tree = buildTree(D, K, sel.filter((t) => STOI.has(t)), 1500);
        paintInfo(); draw3d(); chart.redraw();
      } finally { building = false; }
    };
    const fromInput = () => { sel = parseTokens(c('kal').value); rebuild(); };
    c('kal').addEventListener('change', fromInput);
    c('kal').addEventListener('input', VAI.debounce(fromInput, 350));
    c('greedy').addEventListener('click', () => { sel = greedyPath(); c('kal').value = sel.join(' '); rebuild(); });
    c('contoh').addEventListener('click', () => { ci = (ci + 1) % CONTOH.length; c('kal').value = CONTOH[ci]; fromInput(); });
    const rebuildD = VAI.debounce(rebuild, 60);
    el.addEventListener('input', (e) => { if (e.target.type === 'range') rebuildD(); });
    c('unit').addEventListener('change', paintInfo);
    window.addEventListener('vai:theme', () => draw3d());
    r('info').innerHTML = '<p class="m03-small">Menghitung distribusi eksak Bahasa Mini…</p>';
    later(rebuild, 30);
  });

  /* =====================================================================
     Lab 2 — Entropy, cross-entropy, KL (2D, batang bisa diseret)
     ===================================================================== */
  const SYM = ['nasi', 'roti', 'sate', 'ikan', 'pisang', 'bola', 'buku', 'kunci'];
  const dyadic = (n) => { const p = []; for (let i = 0; i < n - 1; i++) p.push(1 / 2 ** (i + 1)); p.push(1 / 2 ** (n - 1)); return p; };
  const qBase = (n) => [0.7].concat(new Array(n - 1).fill(0.3 / (n - 1)));
  const info = (p, q, base) => ({ Hp: TXT.entropy(p, base), Hq: TXT.entropy(q, base), Hpq: TXT.crossEntropy(p, q, base), Hqp: TXT.crossEntropy(q, p, base), KLpq: TXT.kl(p, q, base), KLqp: TXT.kl(q, p, base) });
  VAI.lab('lab-entropi', (el) => {
    const { c, r } = kit(el); let p = dyadic(4), q = qBase(4), drag = null, LAY = null;
    const EPS = 0.001;
    const base = () => (c('unit').value === 'bit' ? 2 : Math.E), U = () => c('unit').value;
    const layout = (w) => { const narrow = w < 560, half = narrow ? w : (w - 18) / 2; return { narrow, half, h1: 230, panels: [{ x0: 0, y0: 0, key: 'p' }, { x0: narrow ? 0 : half + 18, y0: narrow ? 236 : 0, key: 'q' }] }; };
    const bars = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      const L = layout(w), n = p.length;
      L.panels.forEach((P) => {
        const d = P.key === 'p' ? p : q, col = P.key === 'p' ? theme.cyan : theme.accent, a = { x0: P.x0 + 36, x1: P.x0 + L.half - 6, y0: P.y0 + 44, y1: P.y0 + L.h1 - 26 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
        Plot.text(ctx, P.key === 'p' ? 'p (kenyataan)' : 'q (model)', P.x0 + 8, P.y0 + 16, { size: 12.5, weight: 700, theme, color: col });
        Plot.text(ctx, `surprisal −log ${U() === 'bit' ? '₂' : 'e'} di atas batang (${U()})`, P.x0 + L.half - 8, P.y0 + 16, { size: 10.5, theme, align: 'right' });
        ctx.strokeStyle = theme.line; ctx.beginPath(); for (const v of [0, 0.5, 1]) { const y = a.y1 - v * a.h; ctx.moveTo(a.x0, y + 0.5); ctx.lineTo(a.x1, y + 0.5); } ctx.stroke();
        [0, 0.5, 1].forEach((v) => Plot.text(ctx, fx(v, 1), a.x0 - 6, a.y1 - v * a.h + 4, { size: 10.5, mono: true, theme, align: 'right' }));
        const bw = a.w / n;
        d.forEach((v, i) => { const x = a.x0 + i * bw + bw * 0.16, ww = bw * 0.68, hh = v * a.h; ctx.fillStyle = col; ctx.globalAlpha = drag && drag.key === P.key && drag.i === i ? 1 : 0.82; ctx.fillRect(x, a.y1 - hh, ww, Math.max(1, hh)); ctx.globalAlpha = 1; const sp = v > 0 ? -Math.log(v) / Math.log(base()) : Infinity; Plot.text(ctx, fx(v, 3), x + ww / 2, a.y1 - hh - 18, { size: 10.5, mono: true, theme, align: 'center', color: theme.ink }); Plot.text(ctx, isFinite(sp) ? fx(sp, 2) : '∞', x + ww / 2, a.y1 - hh - 5, { size: 10, mono: true, theme, align: 'center' }); Plot.text(ctx, SYM[i], x + ww / 2, a.y1 + 15, { size: Math.min(11.5, bw / 4.2), mono: true, theme, align: 'center', color: theme.ink2 }); });
        P.a = a; P.bw = bw;
      });
      LAY = L;
    }, { height: 230 });
    const stack = Plot.mount(r('stack'), ({ ctx, w, h, theme }) => {
      const I = info(p, q, base()), a = Plot.area(w, h, { l: 52, r: 16, t: 34, b: 30 });
      const fin = [I.Hpq, I.Hqp].filter(isFinite), ymax = Math.max(1, ...fin, I.Hp, I.Hq) * 1.15;
      const { sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, ymax], xticks: [], theme, ylabel: U() });
      const cols = [[I.Hp, I.KLpq, I.Hpq, 'data p, model q', 'H(p)', 'KL(p‖q)', 'H(p,q)'], [I.Hq, I.KLqp, I.Hqp, 'data q, model p', 'H(q)', 'KL(q‖p)', 'H(q,p)']];
      const bw = Math.min(140, a.w * 0.26);
      cols.forEach(([H, KL, CE, lab, hl, kl, ce], i) => {
        const cx = a.x0 + a.w * (i ? 0.72 : 0.28), x = cx - bw / 2;
        ctx.fillStyle = theme.cyan; ctx.globalAlpha = 0.8; ctx.fillRect(x, sy(H), bw, a.y1 - sy(H)); ctx.globalAlpha = 1;
        if (isFinite(KL)) { ctx.fillStyle = theme.accent; ctx.fillRect(x, sy(H + KL), bw, sy(H) - sy(H + KL)); Plot.text(ctx, `${ce} = ${fx(CE, 3)}`, cx, sy(H + KL) - 8, { align: 'center', size: 11.5, weight: 650, mono: true, theme, color: theme.ink }); }
        else { Plot.arrow(ctx, cx, sy(H) - 4, cx, a.y0 + 4, theme.red, 9, 2); Plot.text(ctx, `${ce} = ∞`, cx + 8, a.y0 + 14, { size: 11.5, weight: 650, mono: true, theme, color: theme.red }); }
        Plot.text(ctx, `${hl} ${fx(H, 3)}`, cx, Math.min(a.y1 - 8, sy(H / 2) + 4), { align: 'center', size: 11, mono: true, theme, color: theme.ink });
        Plot.text(ctx, lab, cx, a.y1 + 16, { align: 'center', size: 11, theme, color: theme.ink2 });
        if (isFinite(KL) && KL > 0) Plot.text(ctx, Plot.fitText(ctx, [`${kl} ${fx(KL, 3)}`, `KL ${fx(KL, 3)}`, fx(KL, 3)], w - (x + bw + 6) - 4, { size: 10.5, mono: true, theme }), x + bw + 6, (sy(H) + sy(H + KL)) / 2 + 4, { size: 10.5, mono: true, theme, color: theme.accent });
      });
      ttl(ctx, ['H + KL = cross-entropy; bagian merah muda (KL) ≥ 0', 'H + KL = cross-entropy (KL ≥ 0)', 'H + KL = H(p,q)'], w, theme, 16);
    }, { height: 230 });
    const renorm = (d, i, val) => { const n = d.length, allow = c('nol').checked, lo = allow ? 0 : EPS, hi = 1 - (allow ? 0 : EPS * (n - 1)); val = Math.max(lo, Math.min(hi, val)); const rest = d.reduce((a, x, j) => (j === i ? a : a + x), 0), out = d.slice(); out[i] = val; for (let j = 0; j < n; j++) if (j !== i) out[j] = rest > 0 ? (d[j] / rest) * (1 - val) : (1 - val) / (n - 1); if (!allow) { for (let j = 0; j < n; j++) out[j] = Math.max(EPS, out[j]); const s = out.reduce((a, x) => a + x, 0); for (let j = 0; j < n; j++) out[j] /= s; } return out; };
    const paint = () => {
      const hh = bars.w < 560 ? 470 : 230; if (bars.h !== hh) bars.setHeight(hh); else bars.redraw(); stack.redraw();
      const I = info(p, q, base()), b2 = info(p, q, 2), u = U();
      r('out').innerHTML = stat(fx(I.Hp, 4) + ' ' + u, 'H(p)', 'cyan') + stat(fx(I.Hpq, 4) + ' ' + u, 'H(p,q) ≥ H(p)', 'acc') + stat(fx(I.KLpq, 4) + ' ' + u, 'KL(p‖q)') + stat(fx(I.KLqp, 4) + ' ' + u, 'KL(q‖p)') + stat(fx(I.Hq, 4) + ' ' + u, 'H(q)') + stat(fx(I.Hqp, 4) + ' ' + u, 'H(q,p)') + stat(fx(2 ** b2.Hp, 4), 'perplexity p = 2^H(p)', 'good') + stat(fx(2 ** b2.Hpq, 4), 'perplexity model q pada data p');
      const m = p.map((x, i) => (x + q[i]) / 2), ac = TXT.kl(p, q, base()), ab = TXT.kl(p, m, base()), bc = TXT.kl(m, q, base()), viol = ac > ab + bc + 1e-12;
      const bern = p.length === 2 && Math.abs(p[0] - 0.9) < 1e-9 && Math.abs(q[0] - 0.1) < 1e-9;
      r('info').innerHTML = `<h4>Ketaksamaan segitiga</h4><p class="mb0">Titik tengah m = (p + q)/2${bern ? ' = B = (0,5; 0,5)' : ''}.</p><table><tr><td>KL(p‖q)</td><td><code>${fx(ac, 4)}</code></td></tr><tr><td>KL(p‖m) + KL(m‖q)</td><td><code>${fx(ab, 4)} + ${fx(bc, 4)} = ${fx(ab + bc, 4)}</code></td></tr></table><p class="mb0 ${viol ? 'm03-warn' : ''}">${!isFinite(ac) ? 'KL tak hingga: q memberi 0 pada kejadian nyata.' : viol ? 'Dilanggar: jalan memutar lewat m lebih "pendek". KL bukan jarak.' : 'Tidak dilanggar untuk pasangan ini.'}</p>`;
    };
    const setPreset = () => {
      const pr = c('preset').value; let n = +c('n').value;
      if (pr === 'segitiga') { n = 2; c('n').value = 2; p = [0.9, 0.1]; q = [0.1, 0.9]; }
      else if (pr === 'seragam') { p = dyadic(n); q = new Array(n).fill(1 / n); }
      else if (pr === 'sama') { p = dyadic(n); q = p.slice(); }
      else { p = dyadic(n); q = qBase(n); }
      VAI.refreshControls(el); paint();
    };
    const hit = (e) => { const L = LAY; if (!L) return null; const { x, y } = bars.pos(e); for (const P of L.panels) { const a = P.a; if (!a) continue; if (x >= a.x0 && x <= a.x1 && y >= a.y0 - 30 && y <= a.y1 + 18) { const i = Math.min(p.length - 1, Math.max(0, Math.floor((x - a.x0) / P.bw))); return { key: P.key, i, a }; } } return null; };
    const setFrom = (e) => { if (!drag) return; const { y } = bars.pos(e), a = drag.a, val = (a.y1 - y) / a.h; if (drag.key === 'p') p = renorm(p, drag.i, val); else q = renorm(q, drag.i, val); paint(); };
    const cv = r('bars');
    cv.style.touchAction = 'none'; cv.style.cursor = 'ns-resize';
    cv.addEventListener('pointerdown', (e) => { drag = hit(e); if (drag) { cv.setPointerCapture(e.pointerId); setFrom(e); } });
    cv.addEventListener('pointermove', VAI.rafThrottle((e) => setFrom(e)));
    const end = () => { if (drag) { drag = null; paint(); } };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    c('n').addEventListener('input', () => { if (c('preset').value === 'segitiga') c('preset').value = 'dasar'; setPreset(); });
    c('preset').addEventListener('change', setPreset);
    c('unit').addEventListener('change', paint);
    c('nol').addEventListener('change', () => { if (!c('nol').checked) { p = renorm(p, 0, p[0]); q = renorm(q, 0, q[0]); } paint(); });
    c('swap').addEventListener('click', () => { const t = p; p = q; q = t; paint(); });
    paint();
  });

  /* =====================================================================
     Lab 3 — Softmax & temperature (naif vs stabil, float32 vs float64)
     ===================================================================== */
  const TEMPS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5];
  const SM_PRESET = {
    dasar: { toks: ['nasi', 'roti', 'sate'], z: [2, 1, 0.1] },
    dia: { toks: ['membaca', 'melihat', 'membuka', 'mengejar'], z: [Math.log(0.5), Math.log(0.5), -Infinity, -Infinity] },
    empat: { toks: ['nol', 'satu', 'dua', 'tiga'], z: [3, 3, 3, 3] },
  };
  const naiveSoftmax = (z, T, f32) => { const e = z.map((v) => (f32 ? Math.fround(Math.exp(Math.fround(v / T))) : Math.exp(v / T))); let s = 0; for (const v of e) s = f32 ? Math.fround(s + v) : s + v; return { e, s, p: e.map((v) => v / s) }; };
  const naiveLSE = (z, f32) => { let s = 0; for (const v of z) s = f32 ? Math.fround(s + Math.fround(Math.exp(v))) : s + Math.exp(v); return Math.log(s); };
  VAI.lab('lab-softmax-temperatur', (el) => {
    const { c, r } = kit(el); let st = null, sampleSeed = 1, sampled = null;
    const sliderBox = r('sliders');
    // slider T memakai indeks ke TEMPS (nilai persis 0,05 … 0,5 / 1 / 2 … 5)
    const T = () => TEMPS[+c('t').value] || 1;
    const paintT = () => { const o = c('t').parentElement.querySelector('output'); if (o) o.textContent = String(T()).replace('.', ','); };
    const makeSliders = () => {
      const pr = SM_PRESET[c('preset').value];
      sliderBox.innerHTML = pr.toks.map((t, i) => (isFinite(pr.z[i]) ? `<label class="ctrl"><span>logit "${esc(t)}"</span><output></output><input type="range" data-z="${i}" min="-10" max="10" step="0.1" value="${(Math.round(pr.z[i] * 10) / 10).toFixed(1)}"></label>` : `<div class="ctrl"><span>logit "${esc(t)}"</span><output>−∞</output><small>peluang nol menurut tata bahasa (tetap −∞ pada T berapa pun)</small></div>`)).join('');
      VAI.refreshControls(sliderBox);
    };
    const logits = () => { const pr = SM_PRESET[c('preset').value], sh = +c('shift').value; return pr.z.map((z0, i) => { const s = sliderBox.querySelector(`[data-z="${i}"]`); return (s ? +s.value : z0) + sh; }); };
    const bars = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      if (!st) return;
      const narrow = w < 560, half = narrow ? w : (w - 20) / 2, n = st.p.length, rowH = 24, gap = 6, top = 30;
      const panel = (ox, oy, title, vals, isNaive) => {
        Plot.text(ctx, title, ox + 8, oy + 16, { size: 12, weight: 650, theme, color: isNaive ? theme.red : theme.ink2 });
        const items = vals.map((v, i) => ({ label: st.toks[i], value: Number.isFinite(v) ? v : 0, color: !Number.isFinite(v) ? theme.red : i === st.top ? theme.accent : theme.violet, note: Number.isNaN(v) ? 'NaN' : !Number.isFinite(v) ? '∞' : '' }));
        Plot.hbars(ctx, { x0: ox, x1: ox + half, y0: oy + top, y1: oy + top + n * (rowH + gap) }, items, { max: 1, labelW: 74, rowH, gap, fmt: (v) => fx(v, 4), theme });
      };
      panel(0, 0, `stabil (log-sum-exp), T = ${fx(st.T, st.T < 0.1 ? 2 : 1)}`, st.p, false);
      const nv = st.naive.p.map((v) => (Number.isNaN(v) ? NaN : v));
      panel(narrow ? 0 : half + 20, narrow ? top + n * (rowH + gap) + 18 : 0, st.naiveBad ? `naif: ${st.naiveBad}` : `naif (${st.f32 ? 'float32' : 'float64'}) — sama`, nv, !!st.naiveBad);
    }, { height: 170 });
    const curve = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 52, r: 14, t: 26, b: 36 }), Hmax = Math.log(st.p.filter((_, i) => isFinite(st.z[i])).length || 1);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.05, 5], y: [0, Math.max(0.1, Hmax * 1.12)], xlog: true, xticks: [0.05, 0.1, 0.2, 0.5, 1, 2, 5], theme, xlabel: 'temperature T (skala log)', ylabel: 'H (nat)' });
      const xs = [], ys = []; for (let i = 0; i <= 120; i++) { const t = 0.05 * Math.pow(100, i / 120); xs.push(t); ys.push(TXT.entropy(TXT.softmax(st.z, t))); }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.cyan, width: 2, clip: a });
      ctx.setLineDash([4, 4]); ctx.strokeStyle = theme.muted; ctx.beginPath(); ctx.moveTo(a.x0, sy(Hmax)); ctx.lineTo(a.x1, sy(Hmax)); ctx.stroke(); ctx.setLineDash([]);
      Plot.text(ctx, `ln ${Math.round(Math.exp(Hmax))} = ${fx(Hmax, 3)} (seragam)`, a.x1 - 4, sy(Hmax) - 5, { align: 'right', size: 10.5, mono: true, theme });
      Plot.dot(ctx, sx(st.T), sy(st.H), 5.5, theme.accent, theme.bg);
      ttl(ctx, ['entropy vs temperature: naik monoton, peringkat token tetap', 'entropy vs temperature (naik monoton)', 'H vs T'], w, theme);
    }, { height: 260 });
    const compute = () => {
      const z = logits(), t = T(), f32 = c('f32').checked, pr = SM_PRESET[c('preset').value];
      const p = Array.from(TXT.softmax(z, t)), naive = naiveSoftmax(z, t, f32);
      const naiveBad = naive.p.some(Number.isNaN) ? 'NaN (∞/∞)' : naive.e.some((v) => v === Infinity) ? 'meluap ke ∞' : '';
      let top = 0; p.forEach((v, i) => { if (v > p[top]) top = i; });
      const H = TXT.entropy(p), lse = TXT.logsumexp(z), lseN = naiveLSE(z, f32);
      st = { z, T: t, f32, p, naive, naiveBad, top, H, toks: pr.toks };
      const n = p.length; bars.setHeight(bars.w < 560 ? 2 * (30 + n * 30) + 22 : 30 + n * 30 + 12); bars.redraw(); curve.redraw();
      r('out').innerHTML = stat(esc(pr.toks[top]) + ' · ' + fx(p[top], 4), 'argmax (token terbesar)', 'acc') + stat(fx(H, 4) + ' nat', 'entropy H') + stat(fx(H / LN2, 4) + ' bit', 'entropy H (bit)') + stat(fx(Math.exp(H), 3), 'perplexity e^H', 'cyan') + stat(fx(lse, 6), 'log-sum-exp stabil (T = 1)', 'good') + stat(Number.isNaN(lseN) ? 'NaN' : fx(lseN, 6), `log-sum-exp naif (${f32 ? 'float32' : 'float64'})`, isFinite(lseN) ? '' : 'bad') + stat(fx(p.reduce((a, b) => a + b, 0), 6), 'Σ p');
      const zs = z.map((v) => fx(v, 2)).join('; ');
      r('info').innerHTML = `<h4>Logit saat ini</h4><p class="mb0"><code>[${zs}]</code></p><p class="m03-small mb0">ambang exp: float32 88,7228 · float64 709,7827</p>${sampled ? `<h4 style="margin-top:8px">20 sampel (seed ${sampled.seed})</h4><p class="mb0"><code>${sampled.list.map(esc).join(' ')}</code></p><p class="m03-small mb0">${sampled.counts}</p>` : ''}`;
      paintT();
    };
    makeSliders();
    VAI.refreshControls(el); paintT();
    const computeD = VAI.debounce(compute, 16);
    el.addEventListener('input', (e) => { if (e.target.type !== 'range') return; if (e.target === c('t')) { sampled = null; paintT(); } computeD(); });
    c('preset').addEventListener('change', () => { makeSliders(); sampled = null; compute(); });
    c('shift').addEventListener('change', compute);
    c('f32').addEventListener('change', compute);
    c('sample').addEventListener('click', () => { const rng = TXT.rng(sampleSeed), p = st.p, list = [], cnt = new Array(p.length).fill(0); for (let k = 0; k < 20; k++) { const u = rng.uniform(); let acc = 0, j = 0; for (; j < p.length; j++) { acc += p[j]; if (u < acc) break; } j = Math.min(j, p.length - 1); list.push(st.toks[j]); cnt[j]++; } sampled = { seed: sampleSeed, list, counts: st.toks.map((t, i) => `${t} ${cnt[i]}`).join(' · ') }; sampleSeed++; compute(); });
    compute();
  });

  /* =====================================================================
     Lab 4 — Mesin Shannon: generator n-gram (Bahasa Mini, UU 28/2014, teks tempelan)
     ===================================================================== */
  const SEPK = '\u0001';
  const wordsOf = (text) => text.toLowerCase().match(/[a-z]+(?:-[a-z]+)*/g) || [];
  const charsOf = (text) => text.toLowerCase().replace(/\n/g, ' ').replace(/[^a-z ]/g, '').replace(/ +/g, ' ');
  const UU = () => VAI.assets && VAI.assets['teks-uu28-2014'];
  const CORP = {};
  /** korpus untuk lab Shannon: {mode:'sent'|'stream', train, test, vocab, V, full(stream), str(char)} */
  const shannonCorpus = (kor, level, pasteText) => {
    const key = kor + '|' + level + (kor === 'tempel' ? '|' + (pasteText || '').length + (pasteText || '').slice(0, 40) : '');
    if (CORP[key]) return CORP[key];
    let C = null;
    if (kor === 'mini' && level === 'word') { const d = miniData(); C = { mode: 'sent', train: d.train, test: d.test, vocab: VOCAB, mini: true }; }
    else {
      let text;
      if (kor === 'mini') text = M.corpus(3000, 1).map((s) => s.join(' ')).join('\n') + '\n';
      else if (kor === 'uu') text = UU() ? UU().text : '';
      else text = pasteText || '';
      let seq, testSeq, trainSeq;
      if (kor === 'mini') { seq = Array.from(text); trainSeq = seq; testSeq = Array.from(M.corpus(300, 2).map((s) => s.join(' ')).join('\n') + '\n'); }
      else { seq = level === 'char' ? Array.from(charsOf(text)) : wordsOf(text); const cut = Math.floor(seq.length * 0.9); trainSeq = seq.slice(0, cut); testSeq = seq.slice(cut); }
      const vocab = Array.from(new Set(seq.concat(testSeq)));
      C = { mode: 'stream', full: seq, train: [trainSeq], test: [testSeq], trainSeq, vocab, V: new Set(seq).size, char: level === 'char', mini: kor === 'mini' };
    }
    C.models = {}; C.ppl = {}; C.stats = null; C.tables = {}; C.ngramSets = {}; C.samples = {};
    return (CORP[key] = C);
  };
  const corpusLM = (C, n) => { if (C.mode === 'sent') return miniLM(n); return (C.models[n] = C.models[n] || TXT.ngram(n, { smoothing: 'kn', d: 0.75 }).fit(C.train, C.vocab)); };
  /** statistik konteks unik / n-gram unik per orde (aliran penuh; Bahasa Mini kata: per kalimat dengan padding) */
  const corpusStats = (C, n) => {
    C.stats = C.stats || {};
    if (C.stats[n]) return C.stats[n];
    let res;
    if (C.mode === 'sent') { const s = miniLM(n).stats(); res = { ctx: s.contexts, ng: s.ngrams, V: s.V }; }
    else {
      const seq = C.full, ctx = new Set(), ng = new Set();
      if (C.char) { const s = seq.join(''); for (let i = 0; i + n <= s.length; i++) { ng.add(s.substr(i, n)); ctx.add(s.substr(i, n - 1)); } }
      else for (let i = 0; i + n <= seq.length; i++) { const g = seq.slice(i, i + n); ng.add(g.join(SEPK)); ctx.add(g.slice(0, -1).join(SEPK)); }
      res = { ctx: ctx.size, ng: ng.size, V: C.V };
    }
    return (C.stats[n] = res);
  };
  /** perplexity uji + proporsi token uji berpeluang nol (MLE) */
  const corpusPPL = (C, n, sm, k) => {
    const key = `${n}|${sm}|${sm === 'addk' ? k : ''}`;
    if (C.ppl[key] != null) return C.ppl[key];
    let res;
    if (n === 0) { const V = C.mode === 'sent' ? 87 : corpusLM(C, 1).V; res = { ppl: V, zero: 0 }; }
    else {
      const lm = corpusLM(C, n);
      res = withSmooth(lm, sm, k, () => {
        if (sm !== 'mle') return { ppl: lm.perplexity(C.test), zero: 0 };
        let zero = 0, N = 0, nll = 0;
        for (const s of C.test) { const t = new Array(n - 1).fill('<s>').concat(s, ['</s>']); for (let i = n - 1; i < t.length; i++) { const pr = lm.prob(t[i], n > 1 ? t.slice(i - n + 1, i) : []); N++; if (pr === 0) zero++; else nll -= Math.log(pr); } }
        return { ppl: zero ? Infinity : Math.exp(nll / N), zero: zero / N };
      });
    }
    return (C.ppl[key] = res);
  };
  /** tabel hitungan aliran untuk generasi gaya Shannon: konteks → [token, hitungan] (urutan kemunculan pertama) */
  const streamTable = (C, n) => {
    if (C.tables[n]) return C.tables[n];
    const seq = C.trainSeq, m = new Map(), kk = n - 1;
    for (let i = kk; i < seq.length; i++) { const cx = kk ? seq.slice(i - kk, i).join(SEPK) : ''; let e = m.get(cx); if (!e) m.set(cx, (e = new Map())); e.set(seq[i], (e.get(seq[i]) || 0) + 1); }
    const tab = new Map(); m.forEach((e, cx) => { const arr = Array.from(e), tot = arr.reduce((a, x) => a + x[1], 0); tab.set(cx, { arr, tot }); });
    return (C.tables[n] = tab);
  };
  const ngramSet = (C, m) => { if (C.ngramSets[m]) return C.ngramSets[m]; const s = new Set(), seq = C.full; if (C.char) { const str = seq.join(''); for (let i = 0; i + m <= str.length; i++) s.add(str.substr(i, m)); } else for (let i = 0; i + m <= seq.length; i++) s.add(seq.slice(i, i + m).join(SEPK)); return (C.ngramSets[m] = s); };
  /** generasi aliran: orde 0 seragam; orde n ≥ 1 sampling MLE, konteks awal = posisi acak di korpus (membuka buku di halaman acak) */
  const genStream = (C, n, len, rng) => {
    const voc = C.vocab, out = []; let backoff = 0;
    if (n === 0) { for (let i = 0; i < len; i++) out.push(voc[Math.floor(rng.uniform() * voc.length)]); return { out, backoff, start: 0 }; }
    const seq = C.trainSeq, kk = n - 1;
    if (kk > 0) { const st = Math.floor(rng.uniform() * (seq.length - kk)); for (let i = 0; i < kk; i++) out.push(seq[st + i]); }
    while (out.length < len) {
      let used = kk, e = null;
      while (used >= 0) { const cx = used ? out.slice(out.length - used).join(SEPK) : ''; e = streamTable(C, used + 1).get(cx); if (e) break; used--; }
      if (used < kk) backoff++;
      const u = rng.uniform() * e.tot; let acc = 0, tok = e.arr[e.arr.length - 1][0];
      for (const [t, cn] of e.arr) { acc += cn; if (u < acc) { tok = t; break; } }
      out.push(tok);
    }
    return { out, backoff, start: kk };
  };
  const markCopies = (C, toks, n) => { const m = Math.max(n, 1) + (C.char ? 8 : 3), set = ngramSet(C, m), cp = new Array(toks.length).fill(false); for (let i = m - 1; i < toks.length; i++) { const g = C.char ? toks.slice(i - m + 1, i + 1).join('') : toks.slice(i - m + 1, i + 1).join(SEPK); if (set.has(g)) for (let j = i - m + 1; j <= i; j++) cp[j] = true; } return { cp, m }; };
  let TRAIN_SET = null, VALID_SET = null;
  const trainSet = () => (TRAIN_SET = TRAIN_SET || new Set(miniData().train.map((s) => s.join(' '))));
  /** semua 120.377 kalimat Bahasa Mini (tanpa </s>) untuk cek "valid menurut tata bahasa" O(1) */
  const validSet = () => (VALID_SET = VALID_SET || new Set(lang().sent.map((s) => s.ids.slice(0, -1).map((i) => VOCAB[i]).join(' '))));
  /** 1.000 sampel MLE (rng mulberry32 seed 7) per orde: % valid menurut tata bahasa dan % salinan persis korpus latih */
  const MINI_SAMPLES = {};
  const miniSampleStats = (n) => {
    if (MINI_SAMPLES[n]) return MINI_SAMPLES[n];
    const lm = miniLM(n), rng = TXT.rng(7), set = trainSet(), ok = validSet(); let valid = 0, copy = 0;
    withSmooth(lm, 'mle', null, () => { for (let i = 0; i < 1000; i++) { const k = lm.sample(rng, 30).join(' '); if (ok.has(k)) valid++; if (set.has(k)) copy++; } });
    return (MINI_SAMPLES[n] = { valid: valid / 1000, copy: copy / 1000 });
  };
  const legendTop = (ctx, items, w, theme) => Plot.legendRows(ctx, items, w - 16, theme).length;
  VAI.lab('lab-shannon-ngram', (el) => {
    const { c, r } = kit(el); let pasteText = '', job = 0, curC = null, gen = null, lm1Vocab = null;
    const params = () => ({ kor: c('korpus').value, level: c('level').value, n: +c('orde').value, sm: c('smooth').value, k: +c('k').value, seed: +c('seed').value, len: +c('len').value });
    const kLabel = (k) => 'add-' + fx(k, 2).replace(/,?0+$/, '');
    const ctxPlot = Plot.mount(r('ctx'), ({ ctx, w, h, theme }) => {
      if (!curC || !curC.statsShown) return;
      const P = params(), rows = [];
      for (let n = 1; n <= 5; n++) { const s = curC.statsShown[n]; if (s) rows.push([n, Math.pow(s.V, n - 1), s.ctx]); }
      if (!rows.length) return;
      const items = [{ label: 'konteks mungkin Vⁿ⁻¹', color: theme.line2, mark: 'box' }, { label: 'konteks unik yang muncul', color: theme.accent, mark: 'box' }], nl = legendTop(ctx, items, w, theme);
      const a = Plot.area(w, h, { l: 52, r: 10, t: 26 + 16 * nl, b: 34 }), ymax = Math.max(10, ...rows.map((x) => x[1]), ...rows.map((x) => x[2])) * 3;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.5, 5.5], y: [1, ymax], ylog: true, xticks: [1, 2, 3, 4, 5], theme, xlabel: 'orde n' });
      const bw = Math.max(5, (a.w / 5) * 0.28);
      rows.forEach(([n, poss, seen]) => { const x = sx(n), on = n === P.n; ctx.fillStyle = theme.line2; ctx.fillRect(x - bw - 1, sy(Math.max(1, poss)), bw, a.y1 - sy(Math.max(1, poss))); ctx.fillStyle = theme.accent; ctx.globalAlpha = on ? 1 : 0.6; ctx.fillRect(x + 1, sy(Math.max(1, seen)), bw, a.y1 - sy(Math.max(1, seen))); ctx.globalAlpha = 1; if (on) { ctx.strokeStyle = theme.ink; ctx.lineWidth = 1; ctx.strokeRect(x - bw - 3, a.y0, 2 * bw + 6, a.h); } });
      Plot.legendWrap(ctx, items, 8, 32, w - 16, theme);
      ttl(ctx, ['ledakan konteks (skala log)', 'konteks (log)'], w, theme);
    }, { height: 250 });
    const pplPlot = Plot.mount(r('ppl'), ({ ctx, w, h, theme }) => {
      if (!curC || !curC.curve) return;
      const P = params(), cv = curC.curve, all = [];
      ['mle', 'addk', 'kn'].forEach((sm) => (cv[sm] || []).forEach((v) => { if (v != null && isFinite(v)) all.push(v); }));
      const floor = curC.mode === 'sent' ? FLOOR_PPL : curC.mini && curC.char ? FLOOR_CHAR_PPL : null;
      if (floor) all.push(floor);
      if (!all.length) return;
      const ser = [['kn', theme.green, 'Kneser–Ney'], ['addk', theme.cyan, kLabel(P.k)], ['mle', theme.red, 'MLE']], items = ser.map(([, col, lab]) => ({ label: lab, color: col })).concat(floor ? [{ label: 'lantai', color: theme.accent, dash: [5, 4] }] : []), nl = legendTop(ctx, items, w, theme);
      const a = Plot.area(w, h, { l: 52, r: 10, t: 26 + 16 * nl, b: 34 }), ymin = Math.max(1, Math.min(...all) * 0.8), ymax = Math.max(...all) * 1.6;
      const { sx, sy } = Plot.axes(ctx, a, { x: [-0.3, 5.3], y: [ymin, ymax], ylog: true, xticks: [0, 1, 2, 3, 4, 5], theme, xlabel: 'orde (0 = seragam)' });
      ser.forEach(([sm, col]) => { const ys = (cv[sm] || []).map((v) => (v != null && isFinite(v) ? v : null)); Plot.line(ctx, [0, 1, 2, 3, 4, 5], ys, sx, sy, { color: col, width: sm === P.sm ? 2.6 : 1.4, clip: a, dash: sm === 'mle' ? [3, 3] : null }); ys.forEach((v, i) => { if (v != null) Plot.dot(ctx, sx(i), sy(v), sm === P.sm && i === P.n ? 5 : 2.6, col); else if ((cv[sm] || [])[i] === Infinity) Plot.text(ctx, '∞', sx(i), a.y0 + 12, { align: 'center', size: 12, weight: 700, theme, color: col }); }); });
      if (floor) { ctx.setLineDash([5, 4]); ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(a.x0, sy(floor)); ctx.lineTo(a.x1, sy(floor)); ctx.stroke(); ctx.setLineDash([]); Plot.text(ctx, `lantai ${fx(floor, curC.mode === 'sent' ? 3 : 4)}`, a.x1 - 4, sy(floor) + 13, { align: 'right', size: 10.5, mono: true, theme, color: theme.accent }); }
      Plot.legendWrap(ctx, items, 8, 32, w - 16, theme);
      ttl(ctx, ['perplexity data uji (skala log)', 'perplexity uji'], w, theme);
    }, { height: 250 });
    const renderGen = () => {
      const box = r('gen');
      if (!curC || !gen) { box.textContent = '…'; return; }
      if (gen.empty) { box.innerHTML = `<span class="m03-warn">${esc(gen.empty)}</span>`; return; }
      if (curC.mode === 'sent') {
        box.innerHTML = gen.sents.map((g) => `<span class="sent">${g.valid ? '<span class="ok" title="valid menurut tata bahasa">✓</span>' : '<span class="no" title="tidak mungkin dalam Bahasa Mini">✗</span>'} ${g.copy ? '<span class="cp" title="salinan persis kalimat korpus latih">⧉ ' + esc(g.s.join(' ')) + '</span>' : esc(g.s.join(' '))}</span>`).join('');
        return;
      }
      const t = gen.out, cp = gen.cp, sep = curC.char ? '' : ' ';
      let html = '';
      if (gen.start) html += `<span class="sp" title="konteks awal: disalin dari posisi acak korpus (membuka buku di halaman acak)">⟦${esc(t.slice(0, gen.start).join(sep))}⟧</span>${sep}`;
      for (let i = gen.start; i < t.length; i++) { const raw = curC.char && t[i] === '\n' ? '↵ ' : t[i]; html += (cp[i] ? `<span class="cp">${esc(raw)}</span>` : esc(raw)) + sep; }
      box.innerHTML = html;
    };
    const readout = () => {
      const P = params(); if (!curC || !gen || gen.empty) return;
      const V = curC.mode === 'sent' ? 87 : curC.V, s = P.n >= 1 ? corpusStats(curC, P.n) : null, pr = corpusPPL(curC, P.n, P.sm, P.k);
      let out = stat(fx(pr.ppl, 3), `perplexity uji (${P.sm === 'kn' ? 'Kneser–Ney' : P.sm === 'addk' ? kLabel(P.k) : 'MLE'})`, isFinite(pr.ppl) ? 'acc' : 'bad');
      if (P.sm === 'mle' && P.n > 0) out += stat(pct(pr.zero, 2), 'token uji berpeluang 0', pr.zero > 0 ? 'bad' : '');
      out += stat(fn0(V), 'V (tipe token)') + stat(s ? fn0(s.ctx) : '–', 'konteks unik') + stat(fn0(s ? s.ng : V), 'n-gram unik (ukuran tabel)') + stat(P.n >= 1 ? big(Math.pow(V, P.n - 1)) : '1', 'konteks mungkin Vⁿ⁻¹', 'cyan');
      if (curC.mode === 'sent') { const ms = P.n >= 1 ? MINI_SAMPLES[P.n] : { valid: 0, copy: 0 }; out += stat(ms ? pct(ms.valid, 1) : '…', 'kalimat valid (1.000 sampel, seed 7)', 'good') + stat(ms ? pct(ms.copy, 1) : '…', 'salinan persis korpus latih (1.000 sampel)'); }
      else { const tail = gen.cp.slice(gen.start); out += stat(pct(tail.filter(Boolean).length / Math.max(1, tail.length), 0), `token tersalin (jendela ${gen.m} ${curC.char ? 'karakter' : 'kata'})`) + (gen.backoff ? stat(fn0(gen.backoff), 'kali mundur orde') : ''); }
      r('out').innerHTML = out;
    };
    const generate = () => {
      const P = params(), rng = TXT.rng(P.seed * 1009 + P.n);
      if (curC.mode === 'sent') {
        const sents = [], set = trainSet(), ok = validSet(), lm = P.n >= 1 ? miniLM(P.n) : null; let used = 0;
        while (used < P.len && sents.length < 40) {
          let s;
          if (!lm) { s = []; for (let i = 0; i < 20; i++) { const t = lm1Vocab[Math.floor(rng.uniform() * lm1Vocab.length)]; if (t === '</s>') break; s.push(t); } }
          else s = withSmooth(lm, 'mle', null, () => lm.sample(rng, 30));
          const k = s.join(' '); sents.push({ s, valid: ok.has(k), copy: set.has(k) }); used += s.length + 1;
        }
        gen = { sents };
      } else {
        const g = genStream(curC, P.n, P.len * (curC.char ? 4 : 1), rng), mk = markCopies(curC, g.out, P.n);
        gen = { out: g.out, cp: mk.cp, m: mk.m, backoff: g.backoff, start: g.start };
      }
    };
    /** kurva PPL semua orde dan statistik konteks, satu orde per tick; lalu 1.000 sampel untuk orde aktif */
    const background = (myJob) => {
      const P = params(), C = curC; C.curve = C.curve && C.curve.k === P.k ? C.curve : { k: P.k, mle: [], addk: [], kn: [] }; C.statsShown = C.statsShown || {};
      let n = 0;
      const step = () => {
        if (myJob !== job) return;
        if (n > 5) {
          pplPlot.redraw();
          if (C.mode === 'sent' && P.n >= 1 && !MINI_SAMPLES[P.n]) later(() => { if (myJob !== job) return; miniSampleStats(P.n); readout(); }, 30);
          return;
        }
        for (const sm of ['mle', 'addk', 'kn']) C.curve[sm][n] = corpusPPL(C, n, sm, P.k).ppl;
        if (n >= 1) C.statsShown[n] = corpusStats(C, n);
        pplPlot.redraw(); ctxPlot.redraw(); n++; later(step, 8);
      };
      step();
    };
    const tooShort = (C) => C.mode === 'stream' && C.full.length < (C.char ? 200 : 40);
    const run = () => {
      const P = params(), myJob = ++job;
      show(r('pastewrap'), P.kor === 'tempel'); show(r('pastebtn'), P.kor === 'tempel'); show(r('kwrap'), P.sm === 'addk');
      const at = r('atrib');
      if (P.kor === 'uu' && UU()) at.innerHTML = `<span class="sd-k">Sumber</span> ${esc(UU().atribusi)} <span class="sd-k">Tanggal</span> diunduh 24 Des 2026`;
      else if (P.kor === 'mini') at.innerHTML = `<span class="sd-k">Sumber</span> Bahasa Mini v1 (TXT.mini), dihitung di browser: ${P.level === 'word' ? 'latih corpus(20000, 1), uji corpus(2000, 2)' : 'latih corpus(3000, 1), uji corpus(300, 2), kalimat dipisah akhir baris'}`;
      else at.innerHTML = '<span class="sd-k">Sumber</span> teks tempelanmu: 90% awal untuk latih, 10% akhir untuk uji; tidak disimpan';
      r('gen').innerHTML = '<span class="sp">menghitung…</span>';
      later(() => {
        if (myJob !== job) return;
        const go = () => {
          if (myJob !== job) return;
          curC = shannonCorpus(P.kor, P.level, pasteText);
          if (!lm1Vocab) lm1Vocab = miniLM(1).vocab;
          if (tooShort(curC)) { gen = { empty: 'Terlalu sedikit data: tempel teks Indonesia minimal 200 karakter, lalu klik "Pakai teks ini".' }; renderGen(); r('out').innerHTML = ''; pplPlot.redraw(); ctxPlot.redraw(); return; }
          generate(); renderGen(); readout(); background(myJob);
        };
        if (P.kor === 'mini' && P.level === 'word') prepMini(5, (k) => { r('gen').innerHTML = `<span class="sp">menyiapkan model n-gram Bahasa Mini (orde ${k}/5)…</span>`; }, go); else go();
      }, 20);
    };
    const runD = VAI.debounce(run, 80), runK = VAI.debounce(run, 180);
    el.addEventListener('input', (e) => { if (e.target.type !== 'range') return; if (e.target === c('k')) runK(); else runD(); });
    el.addEventListener('change', (e) => { if (e.target.tagName === 'SELECT') run(); });
    c('pakai').addEventListener('click', () => { pasteText = c('paste').value || ''; if (pasteText.length < 200) VAI.toast('Teks terlalu pendek: minimal 200 karakter.'); run(); });
    run();
  });

  /* =====================================================================
     Lab 5 — Prediksi berikutnya vs kebenaran (KN orde 1–4/5 vs distribusi eksak)
     ===================================================================== */
  const PRED_COL = (T) => [T.muted, T.cyan, T.green, T.yellow, T.violet];
  const klBits = (truth, q) => { let d = 0; for (let i = 0; i < truth.length; i++) if (truth[i] > 0) d += truth[i] * log2(truth[i] / q[i]); return d; };
  const modelDist = (n, prefix) => { const lm = miniLM(n), q = new Float64Array(VOCAB.length); withSmooth(lm, 'kn', null, () => { for (let i = 1; i < VOCAB.length; i++) q[i] = lm.prob(VOCAB[i], prefix); }); return q; };
  VAI.lab('lab-prediksi-berikutnya', (el) => {
    const { c, r } = kit(el); let prefix = [], ready = false, st = null;
    const orders = () => (c('o5').checked ? [1, 2, 3, 4, 5] : [1, 2, 3, 4]);
    const barsP = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const toks = st.top, ords = orders(), cols = PRED_COL(theme);
      const items = [{ label: 'kebenaran', color: theme.ink, mark: 'box' }].concat(ords.map((n) => ({ label: `KN-${n}`, color: cols[n - 1], mark: 'box' }))), nl = legendTop(ctx, items, w, theme);
      const a = Plot.area(w, h, { l: 44, r: 10, t: 30 + 16 * nl, b: 44 });
      let vmax = 0.05; toks.forEach((ti) => { if (st.truth) vmax = Math.max(vmax, st.truth[ti]); ords.forEach((n) => { vmax = Math.max(vmax, st.q[n][ti]); }); });
      const { sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, Math.min(1, vmax * 1.15)], xticks: [], theme, ylabel: 'peluang' });
      const gw = a.w / toks.length, nb = 1 + ords.length, bw = Math.min(14, (gw * 0.84) / nb);
      toks.forEach((ti, g) => {
        const gx = a.x0 + g * gw + (gw - nb * bw) / 2;
        const vals = [st.truth ? st.truth[ti] : 0].concat(ords.map((n) => st.q[n][ti]));
        vals.forEach((v, j) => { ctx.fillStyle = j === 0 ? theme.ink : cols[ords[j - 1] - 1]; ctx.globalAlpha = j === 0 ? 0.9 : 0.85; ctx.fillRect(gx + j * bw, sy(v), bw - 1, a.y1 - sy(v)); ctx.globalAlpha = 1; });
        const lab = VOCAB[ti]; Plot.text(ctx, Plot.fitText(ctx, [lab, lab.slice(0, 6), lab.slice(0, 4)], gw - 2, { size: 11, mono: true, theme }), a.x0 + g * gw + gw / 2, a.y1 + 15, { align: 'center', size: 11, mono: true, theme, color: theme.ink2 });
      });
      Plot.legendWrap(ctx, items, 8, 34, w - 16, theme);
      ttl(ctx, st.truth ? ['token berikutnya: kebenaran vs n-gram', 'kebenaran vs n-gram'] : ['awalan tidak mungkin: hanya tebakan n-gram', 'awalan mustahil'], w, theme);
    }, { height: 280 });
    const ribbon = Plot.mount(r('ribbon'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 44, r: 10, t: 42, b: 40 }), ords = orders(), cols = PRED_COL(theme), L = st.rib.toks.length;
      if (!L) { Plot.text(ctx, 'surprisal per token muncul setelah awalan berisi token', 8, 18, { size: 12, theme }); return; }
      const all = [FLOOR_BIT * 1.2, 2]; st.rib.truth.forEach((v) => isFinite(v) && all.push(v)); ords.forEach((n) => st.rib.q[n].forEach((v) => all.push(v)));
      const { sx, sy } = Plot.axes(ctx, a, { x: [-0.5, L - 0.5], y: [0, Math.max(...all) * 1.1], xticks: [], theme, ylabel: 'bit' });
      ords.forEach((n) => Plot.line(ctx, st.rib.q[n].map((_, i) => i), st.rib.q[n], sx, sy, { color: cols[n - 1], width: 1.6 }));
      ords.forEach((n) => st.rib.q[n].forEach((v, i) => Plot.dot(ctx, sx(i), sy(v), 2.4, cols[n - 1])));
      st.rib.truth.forEach((v, i) => { if (isFinite(v)) Plot.dot(ctx, sx(i), sy(v), 4, theme.ink); });
      Plot.line(ctx, st.rib.truth.map((_, i) => i), st.rib.truth.map((v) => (isFinite(v) ? v : null)), sx, sy, { color: theme.ink, width: 2 });
      ctx.setLineDash([5, 4]); ctx.strokeStyle = theme.accent; ctx.beginPath(); ctx.moveTo(a.x0, sy(FLOOR_BIT)); ctx.lineTo(a.x1, sy(FLOOR_BIT)); ctx.stroke(); ctx.setLineDash([]);
      Plot.text(ctx, 'lantai 1,5465', a.x0 + 6, sy(FLOOR_BIT) + 13, { size: 10.5, mono: true, theme, color: theme.accent });
      const step = Math.max(1, Math.ceil(L / Math.max(1, Math.floor(a.w / 46))));
      st.rib.toks.forEach((t, i) => { if (i % step === 0) Plot.text(ctx, Plot.fitText(ctx, [t, t.slice(0, 5)], (a.w / L) * step - 2, { size: 10.5, mono: true, theme }), sx(i), a.y1 + 14, { align: 'center', size: 10.5, mono: true, theme, color: theme.ink2 }); });
      ttl(ctx, ['surprisal tiap token awalan (−log₂ p)', 'surprisal (bit)'], w, theme);
    }, { height: 220 });
    const update = () => {
      if (!ready) return;
      const ords = orders(), valid = M.logprob(prefix) > -Infinity, done = prefix.length && prefix[prefix.length - 1] === '</s>';
      const truth = valid && !done ? M.nextDist(prefix) : null, q = {};
      ords.forEach((n) => { q[n] = done ? new Float64Array(VOCAB.length) : modelDist(n, prefix); });
      // token yang ditampilkan: dukungan kebenaran (urut peluang), lalu tebakan teratas model
      const score = new Map();
      if (truth) truth.forEach((v, i) => { if (v > 0) score.set(i, 10 + v); });
      ords.forEach((n) => q[n].forEach((v, i) => { if (i > 0) score.set(i, Math.max(score.get(i) || 0, v)); }));
      const top = Array.from(score.entries()).sort((x, y) => y[1] - x[1]).slice(0, el.clientWidth < 640 ? 5 : 8).map((x) => x[0]);
      // surprisal awalan
      const rib = { toks: [], truth: [], q: {} }; ords.forEach((n) => (rib.q[n] = []));
      const pre = []; for (const t of prefix) { const i = tokId(t); if (i < 0) break; const tp = M.nextDist(pre)[i]; rib.toks.push(t); rib.truth.push(tp > 0 ? -log2(tp) : Infinity); ords.forEach((n) => { const lm = miniLM(n); rib.q[n].push(-log2(withSmooth(lm, 'kn', null, () => lm.prob(t, pre)))); }); pre.push(t); }
      st = { truth, q, top, rib };
      barsP.redraw(); ribbon.redraw();
      r('prefix').innerHTML = `<span class="bos">&lt;s&gt;</span> ${prefix.map(esc).join(' ')}${valid ? '' : ' <span class="m03-warn">(awalan tidak mungkin dalam Bahasa Mini)</span>'}`;
      const chips = r('chips');
      if (truth) { const opts = []; truth.forEach((v, i) => { if (v > 0) opts.push([i, v]); }); opts.sort((x, y) => y[1] - x[1]); chips.innerHTML = opts.map(([i, v]) => `<button type="button" data-tok="${esc(VOCAB[i])}">${esc(VOCAB[i])}<small>${fx(v, v < 0.01 ? 3 : 2)}</small></button>`).join(''); }
      else chips.innerHTML = `<span class="m03-small">${done ? 'Kalimat selesai. Hapus token atau ulang.' : 'Tidak ada lanjutan yang mungkin.'}</span>`;
      let out = '';
      if (truth) { out += stat(fx(TXT.entropy(Array.from(truth), 2), 3) + ' bit', 'entropy kebenaran H', 'good'); ords.forEach((n) => { out += stat(fx(klBits(truth, q[n]), 4), `KL(kebenaran‖KN-${n}) bit`, n === 4 ? 'acc' : ''); }); }
      else out += stat('–', valid ? 'kalimat selesai' : 'KL tidak terdefinisi (awalan mustahil)', 'bad');
      if (rib.toks.length) { const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length; ords.forEach((n) => { out += stat(fx(avg(rib.q[n]), 3), `rata-rata surprisal awalan KN-${n} (bit)`, 'cyan'); }); }
      r('out').innerHTML = out;
      if (truth) { const best = top[0], t = VOCAB[best]; r('info').innerHTML = `<h4>Token teratas kebenaran: <code>${esc(t)}</code> ${fx(truth[best], 4)}</h4><table>${ords.map((n) => `<tr><td>KN-${n}</td><td><code>${fx(q[n][best], 4)}</code></td></tr>`).join('')}</table><p class="m03-small mb0">KN dilatih pada corpus(20000, 1), d = 0,75, V = 87. KL dalam bit; q(w) &gt; 0 selalu karena interpolasi seragam.</p>`; }
      else r('info').innerHTML = `<p class="mb0">${valid ? 'Kalimat sudah ditutup &lt;/s&gt;.' : 'Kebenaran tidak terdefinisi untuk awalan yang mustahil; n-gram tetap menebak.'}</p>`;
    };
    const setPrefix = (arr) => { prefix = arr.slice(); c('free').value = prefix.filter((t) => t !== '</s>').join(' '); update(); };
    r('chips').addEventListener('click', (e) => { const b = e.target.closest('[data-tok]'); if (!b) return; setPrefix(prefix.concat([b.dataset.tok])); });
    c('preset').addEventListener('change', () => setPrefix(parseTokens(c('preset').value)));
    c('back').addEventListener('click', () => setPrefix(prefix.slice(0, -1)));
    c('reset').addEventListener('click', () => { c('preset').value = ''; setPrefix([]); });
    c('free').addEventListener('change', () => { prefix = parseTokens(c('free').value); update(); });
    c('free').addEventListener('input', VAI.debounce(() => { prefix = parseTokens(c('free').value); update(); }, 400));
    c('o5').addEventListener('change', update);
    window.addEventListener('vai:theme', () => { barsP.redraw(); ribbon.redraw(); });
    r('prefix').innerHTML = '<span class="sp">menyiapkan distribusi eksak dan model n-gram…</span>';
    later(() => { lang(); prepMini(5, (k) => { r('prefix').innerHTML = `<span class="m03-small">menyiapkan model Kneser–Ney (orde ${k}/5)…</span>`; }, () => { ready = true; setPrefix(parseTokens(c('preset').value)); }); }, 40);
  });

  /* =====================================================================
     Lab 6 — Hukum Zipf & ekor panjang (log–log, fit kuadrat terkecil, cakupan)
     ===================================================================== */
  const zipfStats = (tokens) => {
    const z = TXT.zipf(tokens), f = z.ranked.map((x) => x.f), N = z.tokens, V = z.types;
    const fit = (lo, hi) => { hi = Math.min(hi, V); let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0; for (let r = lo; r <= hi; r++) { const x = Math.log10(r), y = Math.log10(f[r - 1]); sx += x; sy += y; sxx += x * x; sxy += x * y; m++; } const slope = (m * sxy - sx * sy) / (m * sxx - sx * sx || 1); return { slope, intercept: (sy - slope * sx) / m, lo, hi, m }; };
    const cum = new Float64Array(V); let acc = 0; f.forEach((v, i) => { acc += v; cum[i] = acc / N; });
    const hapax = f.filter((v) => v === 1).length;
    return { z, f, N, V, fit, cum, hapax };
  };
  const ZIPF = {};
  VAI.lab('lab-zipf', (el) => {
    const { c, r } = kit(el); let S = null, pasteText = '';
    const range = () => { const v = c('range').value; return v === 'all' ? [1, Infinity] : v === '1-1000' ? [1, 1000] : [10, 1000]; };
    const loglog = Plot.mount(r('loglog'), ({ ctx, w, h, theme }) => {
      if (!S) return;
      const [lo, hi] = range(), F = S.fit(lo, hi), V = S.V;
      const items = [{ label: `fit r ${fn0(F.lo)}–${fn0(F.hi)}: kemiringan ${fx(F.slope, 3)}`, color: theme.accent }, { label: 'Zipf ideal f₁/r', color: theme.muted, dash: [5, 4] }, { label: 'hapax (f = 1)', color: theme.red, mark: 'dot' }], nl = legendTop(ctx, items, w, theme);
      const a = Plot.area(w, h, { l: 56, r: 12, t: 28 + 16 * nl, b: 38 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, Math.max(10, V * 1.3)], y: [0.7, S.f[0] * 1.6], xlog: true, ylog: true, theme, xlabel: 'peringkat r (log)', ylabel: 'frekuensi f (log)' });
      if (c('ideal').checked) { ctx.setLineDash([5, 4]); ctx.strokeStyle = theme.muted; ctx.beginPath(); ctx.moveTo(sx(1), sy(S.f[0])); ctx.lineTo(sx(Math.max(10, V)), sy(S.f[0] / Math.max(10, V))); ctx.stroke(); ctx.setLineDash([]); }
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      S.f.forEach((v, i) => { const r0 = i + 1, inFit = r0 >= F.lo && r0 <= F.hi; ctx.fillStyle = v === 1 ? theme.red : inFit ? theme.cyan : theme.line2; ctx.globalAlpha = v === 1 ? 0.55 : 0.85; ctx.fillRect(sx(r0) - 1.6, sy(v) - 1.6, 3.2, 3.2); });
      ctx.globalAlpha = 1; ctx.strokeStyle = theme.accent; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(sx(F.lo), sy(10 ** (F.intercept + F.slope * Math.log10(F.lo)))); ctx.lineTo(sx(F.hi), sy(10 ** (F.intercept + F.slope * Math.log10(F.hi)))); ctx.stroke(); ctx.restore();
      Plot.legendWrap(ctx, items, 8, 34, w - 16, theme);
      ttl(ctx, ['peringkat vs frekuensi (log–log)', 'peringkat vs frekuensi'], w, theme);
    }, { height: 300 });
    const cov = Plot.mount(r('cov'), ({ ctx, w, h, theme }) => {
      if (!S) return;
      const a = Plot.area(w, h, { l: 56, r: 12, t: 28, b: 38 }), k = Math.min(+c('k').value, S.V);
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, Math.max(10, S.V)], y: [0, 1], xlog: true, theme, xlabel: 'k kata teratas (log)', ylabel: 'cakupan token', yfmt: (v) => Math.round(v * 100) + '%' });
      const xs = [], ys = []; for (let i = 0; i < S.V; i++) { xs.push(i + 1); ys.push(S.cum[i]); }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.green, width: 2, clip: a });
      Plot.dot(ctx, sx(k), sy(S.cum[k - 1]), 5.5, theme.accent, theme.bg);
      Plot.text(ctx, `${fn0(k)} kata teratas = ${pct(S.cum[k - 1], 1)} token`, Math.min(sx(k) + 8, a.x1 - 150), sy(S.cum[k - 1]) + 16, { size: 11, mono: true, theme, color: theme.accent });
      ttl(ctx, ['cakupan kumulatif'], w, theme);
    }, { height: 210 });
    const load = () => {
      const src = c('src').value;
      show(r('pastewrap'), src === 'tempel'); show(r('pastebtn'), src === 'tempel');
      let toks;
      if (src === 'uu') toks = ZIPF.uu = ZIPF.uu || wordsOf(UU() ? UU().text : '');
      else if (src === 'mini') toks = ZIPF.mini = ZIPF.mini || miniData().train.flat();
      else toks = wordsOf(pasteText);
      S = toks.length >= 10 ? zipfStats(toks) : null;
      paint();
    };
    const paint = () => {
      if (!S) { loglog.redraw(); cov.redraw(); r('out').innerHTML = stat('–', 'tempel teks minimal beberapa kalimat, lalu klik "Analisis teks ini"', 'bad'); r('info').innerHTML = ''; return; }
      const [lo, hi] = range(), F = S.fit(lo, hi), k = Math.min(+c('k').value, S.V);
      loglog.redraw(); cov.redraw();
      r('out').innerHTML = stat(fn0(S.N), 'token N') + stat(fn0(S.V), 'tipe V') + stat(fx(F.slope, 4), `kemiringan fit (r ${fn0(F.lo)}–${fn0(F.hi)})`, 'acc') + stat(pct(S.cum[k - 1], 1), `cakupan ${fn0(k)} kata teratas`, 'good') + stat(fn0(S.hapax), `hapax: ${pct(S.hapax / S.V, 1)} tipe, ${pct(S.hapax / S.N, 1)} token`, 'cyan') + (S.V < 10 ? stat('V < 10', 'fit tidak bermakna', 'bad') : '');
      r('info').innerHTML = `<h4>20 kata teratas</h4><ol>${S.z.ranked.slice(0, 20).map((x) => `<li>${esc(x.w)} <code>${fn0(x.f)}</code></li>`).join('')}</ol>`;
    };
    c('src').addEventListener('change', load);
    c('range').addEventListener('change', paint);
    c('ideal').addEventListener('change', paint);
    c('k').addEventListener('input', VAI.debounce(paint, 16));
    c('pakai').addEventListener('click', () => { pasteText = c('paste').value || ''; if (wordsOf(pasteText).length < 10) VAI.toast('Teks terlalu pendek untuk analisis Zipf.'); load(); });
    load();
  });

  /* ---------- selftest: nilai acuan dari riset R03 §7 dan skrip Python modul, bukan dari kode lab ---------- */
  (VAI.m03 = VAI.m03 || {}).selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    // lab 1: pohon
    const st1 = chainSteps(['budi', 'makan', 'nasi', '.', '</s>']), P1 = st1.reduce((a, s) => a * s.p, 1);
    row('lab-pohon-kalimat-3d', 'P(budi makan nasi .) (R03 §7.1)', P1, 0.000457333, 1e-9);
    row('lab-pohon-kalimat-3d', 'log₂ P(budi makan nasi .)', log2(P1), -11.094466, 1e-5);
    const st2 = chainSteps(parseTokens('budi membeli buku . dia membaca buku itu .').concat(['</s>']));
    row('lab-pohon-kalimat-3d', 'P(budi membeli buku . dia membaca buku itu .)', st2.reduce((a, s) => a * s.p, 1), 0.001171875, 1e-10);
    const pc = prefixCounts();
    row('lab-pohon-kalimat-3d', 'awalan berbeda kedalaman 8 = 95.735', pc[7], 95735, 0);
    row('lab-pohon-kalimat-3d', 'anak akar = 25', pc[0], 25, 0);
    row('lab-pohon-kalimat-3d', 'kalimat berbeda = 120.377', lang().size, 120377, 0);
    // lab 2: entropi
    const p = [0.5, 0.25, 0.125, 0.125], q = [0.7, 0.1, 0.1, 0.1], I = info(p, q, 2);
    row('lab-entropi', 'H(p) = 1,75 bit', I.Hp, 1.75, 1e-12);
    row('lab-entropi', 'H(p,q) = 1,918251 bit', I.Hpq, 1.918251, 1e-6);
    row('lab-entropi', 'KL(p‖q) = 0,168251 bit', I.KLpq, 0.168251, 1e-6);
    row('lab-entropi', 'KL(q‖p) = 0,143220 bit', I.KLqp, 0.14322, 1e-6);
    row('lab-entropi', 'KL(Bern 0,9 ‖ Bern 0,1) = 2,5359 bit', TXT.kl([0.9, 0.1], [0.1, 0.9], 2), 2.5359, 1e-4);
    row('lab-entropi', 'KL(A‖B) + KL(B‖C) = 1,2680 bit', TXT.kl([0.9, 0.1], [0.5, 0.5], 2) + TXT.kl([0.5, 0.5], [0.1, 0.9], 2), 1.268, 1e-4);
    // lab 3: softmax
    const s05 = TXT.softmax([2, 1, 0.1], 0.5);
    row('lab-softmax-temperatur', 'softmax T = 0,5 p₀ = 0,863777', s05[0], 0.863777, 1e-6);
    row('lab-softmax-temperatur', 'H(T = 0,5) = 0,453668 nat', TXT.entropy(s05), 0.453668, 1e-6);
    row('lab-softmax-temperatur', 'H(T = 2) = 1,026244 nat', TXT.entropy(TXT.softmax([2, 1, 0.1], 2)), 1.026244, 1e-6);
    row('lab-softmax-temperatur', 'lse([1000, 1001, 1002]) = 1002,4076059644', TXT.logsumexp([1000, 1001, 1002]), 1002.4076059644, 1e-9);
    row('lab-softmax-temperatur', 'softmax naif [1000..1002] = NaN (1 = ya)', naiveSoftmax([1000, 1001, 1002], 1, false).p.some(Number.isNaN) ? 1 : 0, 1, 0);
    row('lab-softmax-temperatur', 'exp(89) float32 naif = ∞ (1 = ya)', naiveSoftmax([88, 89], 1, true).e[1] === Infinity ? 1 : 0, 1, 0);
    row('lab-softmax-temperatur', 'lse([88, 89]) = 89,3132616875', TXT.logsumexp([88, 89]), 89.3132616875, 1e-9);
    row('lab-softmax-temperatur', 'lse([3, 3, 3, 3]) = 4,3862943611', TXT.logsumexp([3, 3, 3, 3]), 4.3862943611, 1e-9);
    // lab 4: Shannon
    const C = shannonCorpus('mini', 'word', '');
    [[2, 4.583], [3, 3.572], [5, 3.245]].forEach(([n, v]) => row('lab-shannon-ngram', `PPL KN orde ${n} = ${v} (R03)`, corpusPPL(C, n, 'kn', 1).ppl, v, 6e-4));
    row('lab-shannon-ngram', 'PPL add-1 orde 5 = 6,668', corpusPPL(C, 5, 'addk', 1).ppl, 6.668, 6e-4);
    row('lab-shannon-ngram', 'konteks unik orde 5 = 7.210', corpusStats(C, 5).ctx, 7210, 0);
    row('lab-shannon-ngram', 'n-gram unik orde 3 = 2.520', corpusStats(C, 3).ng, 2520, 0);
    row('lab-shannon-ngram', 'token uji MLE = 0 orde 5 = 4,17%', corpusPPL(C, 5, 'mle', 1).zero, 0.04168, 2e-4);
    const CU = shannonCorpus('uu', 'word', ''), CC = shannonCorpus('uu', 'char', '');
    row('lab-shannon-ngram', 'UU kata: konteks unik orde 4 = 9.218', corpusStats(CU, 4).ctx, 9218, 0);
    row('lab-shannon-ngram', 'UU karakter: n-gram unik orde 5 = 12.440', corpusStats(CC, 5).ng, 12440, 0);
    row('lab-shannon-ngram', 'UU karakter: V = 27', CC.V, 27, 0);
    // lab 5: prediksi
    const kl = (pre, n) => klBits(M.nextDist(pre), modelDist(n, pre));
    row('lab-prediksi-berikutnya', 'KL KN-4 "kucing yang makan nasi itu" = 2,2919', kl(parseTokens('kucing yang makan nasi itu'), 4), 2.2919, 1e-3);
    row('lab-prediksi-berikutnya', 'KL KN-4 "budi membeli buku . dia" = 0,0016', kl(parseTokens('budi membeli buku . dia'), 4), 0.0016, 2e-4);
    row('lab-prediksi-berikutnya', 'KL KN-3 "hewan budi adalah" = 0,0046', kl(parseTokens('hewan budi adalah'), 3), 0.0046, 2e-4);
    row('lab-prediksi-berikutnya', 'KL KN-4 "tiga tambah empat sama dengan" = 3,5962', kl(parseTokens('tiga tambah empat sama dengan'), 4), 3.5962, 1e-3);
    row('lab-prediksi-berikutnya', 'KL KN-1 awalan <s> = 2,3560', kl([], 1), 2.356, 1e-3);
    row('lab-prediksi-berikutnya', 'entropy rate eksak = 1,546536 bit', M.entropyRate().bits, 1.546536, 1e-6);
    // lab 6: Zipf
    const Z = zipfStats(wordsOf(UU().text));
    row('lab-zipf', 'UU: N = 14.327', Z.N, 14327, 0);
    row('lab-zipf', 'UU: V = 1.547', Z.V, 1547, 0);
    row('lab-zipf', 'UU: kemiringan semua = −1,2131', Z.fit(1, Infinity).slope, -1.2131, 1e-4);
    row('lab-zipf', 'UU: kemiringan 1–1.000 = −1,1690', Z.fit(1, 1000).slope, -1.169, 1e-4);
    row('lab-zipf', 'UU: cakupan 100 = 0,6192', Z.cum[99], 0.6192, 1e-4);
    row('lab-zipf', 'UU: hapax = 633', Z.hapax, 633, 0);
    const syn = zipfStats([].concat(...[['a', 120], ['b', 60], ['c', 40], ['d', 30]].map(([t, n]) => new Array(n).fill(t))));
    row('lab-zipf', 'sintetis 120/60/40/30: kemiringan −1', syn.fit(1, Infinity).slope, -1, 1e-9);
    const syn2 = zipfStats([].concat(...[['a', 8], ['b', 4], ['c', 2], ['d', 1]].map(([t, n]) => new Array(n).fill(t))));
    row('lab-zipf', 'sintetis 8/4/2/1: kemiringan −1,4590', syn2.fit(1, Infinity).slope, -1.459, 1e-4);
    return out;
  };
})();
