/* =========================================================================
   TEMPLATE labs.js — pola standar lab interaktif kursus Generative AI Engineering.
   Aturan:
   - Satu VAI.lab('<id>', (el) => {...}) per elemen <div class="lab" id="<id>">.
     Lab di-inisialisasi lazy (saat mendekati viewport) dan diisolasi try/catch.
   - Cari kontrol DI DALAM el lewat [data-c=…] / [data-role=…], jangan document.getElementById.
   - Komputasi nyata: TXT (teks, token, n-gram, Bahasa Mini), LM (Transformer 260K), VEC (vektor, PCA, HNSW),
     SIM (simulator, statistik), NN (MLP + training). Grafik: Plot (2D), V3 (3D). API lengkap: AUTHORING-GUIDE §7.
   - Plot.mount memanggil draw() SAAT ITU JUGA: awali draw dengan `if (!state) return;`.
   - Training live: tidak mulai sendiri, ada tombol jeda/ulang, berhenti saat lab keluar layar, ≤ 30 detik.
   - Jangan fetch() file lokal (diblokir di file://). Jangan alert(); pakai VAI.toast('pesan').
   - Sediakan VAI.mNN.selftest() yang mengembalikan [{lab, name, got, exp, tol, pass}] (≥ 3 baris per lab, vektor uji riset §7).
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const id = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }); // 1.234,5
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);

  /* =====================================================================
     Lab 1 — Kalkulator softmax (2D): batang logit bertanda + batang peluang (Plot.hbars), TXT.softmax/entropy
     ===================================================================== */
  const TOKENS = ['nasi', 'roti', 'pisang', 'sate', 'ikan'];
  VAI.lab('lab-softmax', (el) => {
    const { c, r } = kit(el), def = [2, 1, 0, -1, -2]; let st = null;
    const plot = Plot.mount(r('utama'), ({ ctx, w, theme }) => {
      if (!st) return;
      const narrow = w < 560, half = narrow ? w : (w - 24) / 2, rowH = 24, gap = 6, top = 30, mx = 5;
      // panel logit: batang dari garis nol, kiri negatif, kanan positif
      Plot.text(ctx, 'logit z', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const lw = 64, x0 = lw + (half - lw - 46) / 2, sc = (half - lw - 46) / 2 / mx;
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(x0, top - 4); ctx.lineTo(x0, top + 5 * (rowH + gap)); ctx.stroke();
      st.z.forEach((z, i) => { const y = top + i * (rowH + gap); Plot.text(ctx, TOKENS[i], lw - 8, y + rowH / 2 + 4, { theme, align: 'right', size: 12, mono: true, color: theme.ink2 }); ctx.fillStyle = z >= 0 ? theme.cyan : theme.orange; ctx.globalAlpha = 0.85; ctx.fillRect(z >= 0 ? x0 : x0 + z * sc, y + 3, Math.abs(z) * sc, rowH - 6); ctx.globalAlpha = 1; Plot.text(ctx, id(z, 1), z >= 0 ? x0 + z * sc + 4 : x0 + z * sc - 4, y + rowH / 2 + 4, { theme, size: 11, align: z >= 0 ? 'left' : 'right' }); });
      // panel peluang
      const ox = narrow ? 0 : half + 24, oy = narrow ? top + 5 * (rowH + gap) + 22 : 0;
      Plot.text(ctx, `peluang p (T = ${id(st.T, 2)})`, ox + 8, oy + 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.hbars(ctx, { x0: ox, x1: ox + half, y0: oy + top, y1: oy + top + 5 * (rowH + gap) }, st.p.map((p, i) => ({ label: TOKENS[i], value: p, color: i === st.top ? theme.accent : theme.violet })), { max: 1, labelW: 64, rowH, gap, fmt: (v) => id(v, 3), theme });
    }, { height: 200 });
    const compute = () => {
      const T = +c('T').value, z = [0, 1, 2, 3, 4].map((k) => +c('z' + k).value), p = Array.from(TXT.softmax(z, T)), H = TXT.entropy(p, 2);
      st = { T, z, p, top: p.indexOf(Math.max(...p)) };
      plot.setHeight(plot.w < 560 ? 2 * (30 + 5 * 30) + 36 : 200);
      plot.redraw();
      r('out').innerHTML = stat(TOKENS[st.top] + ' · ' + id(p[st.top], 3), 'token paling mungkin', 'acc') + stat(id(H, 3) + ' bit', 'entropi') + stat(id(2 ** H, 2), 'perplexity (2^H)', 'cyan') + stat(id(p.reduce((a, b) => a + b, 0), 6), 'Σ p');
    };
    c('shift').addEventListener('click', () => { [0, 1, 2, 3, 4].forEach((k) => { const s = c('z' + k); s.value = Math.min(5, +s.value + 3); }); VAI.refreshControls(el); compute(); });
    c('reset').addEventListener('click', () => { def.forEach((v, k) => { c('z' + k).value = v; }); c('T').value = 1; VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce(compute, 16));
    compute();
  });

  /* =====================================================================
     Lab 2 — Panah vektor 3D dan analogi (V3.arrows + VEC.analogy). Vektor mainan, label "ilustratif".
     ===================================================================== */
  const WORDS = ['raja', 'ratu', 'pria', 'wanita', 'pangeran', 'putri', 'kakek', 'nenek'];
  const VECS = [[0.9, 0.8, 0.7], [0.88, -0.76, 0.72], [0.1, 0.8, 0.5], [0.12, -0.82, 0.46], [0.8, 0.82, -0.6], [0.78, -0.8, -0.62], [0.05, 0.78, 0.95], [0.06, -0.8, 0.92]];
  const ANALOGIES = [['pria', 'raja', 'wanita'], ['wanita', 'ratu', 'pria'], ['raja', 'pangeran', 'ratu'], ['pria', 'kakek', 'wanita']];
  VAI.lab('lab-panah', (el) => {
    const { c, r } = kit(el), v = V3.create(el.querySelector('.v3-host'), { height: 420, grid: { size: 3, div: 6 }, camera: [2.2, 1.7, 2.5], help: 'Seret: putar · Scroll: zoom · Arahkan ke ujung panah: nilai' });
    if (!v) return;
    v.axes(1.2, { labels: false });
    v.label('kerajaan', [1.35, 0, 0], { cls: 'plain small' }); v.label('gender (+ maskulin)', [0, 1.35, 0], { cls: 'plain small' }); v.label('usia', [0, 0, 1.35], { cls: 'plain small' });
    let arrows = null, extra = [];
    const build = () => {
      const [a, b, cc] = ANALOGIES[+c('an').value].map((w) => WORDS.indexOf(w)), res = VEC.analogy(VECS, a, b, cc, { k: 3 }), tgt = VEC.lin([1, -1, 1], [VECS[b], VECS[a], VECS[cc]]);
      const show = c('all').checked ? WORDS.map((_, i) => i) : [a, b, cc, res[0].i];
      const items = show.map((i) => ({ v: VECS[i], label: WORDS[i], color: i === res[0].i ? '--green' : [a, b, cc].includes(i) ? '--cyan' : '--muted' }));
      items.push({ v: Array.from(tgt), label: `${WORDS[b]} − ${WORDS[a]} + ${WORDS[cc]}`, color: '--accent' });
      if (arrows) arrows.update(items); else arrows = v.arrows(items);
      extra.forEach((o) => { o.parent && o.parent.remove(o); o.geometry && o.geometry.dispose(); }); extra = [];
      extra.push(v.line([VECS[a], VECS[b]], { color: '--accent', dashed: true }), v.line([VECS[cc], Array.from(tgt)], { color: '--accent', dashed: true }));
      r('info').innerHTML = `<h4>${WORDS[a]} : ${WORDS[b]} :: ${WORDS[cc]} : ?</h4><table>${res.map((e, k) => `<tr><td>${k + 1}. ${WORDS[e.i]}</td><td><code>${id(e.s, 4)}</code></td></tr>`).join('')}</table><p class="small muted mb0">Skor 3CosAdd: cosine ke normalize(b̂ − â + ĉ), kata masukan dikecualikan.</p>`;
    };
    el.addEventListener('change', build);
    build(); v.fit(null, 1.08);
  });

  /* =====================================================================
     Lab 3 — Model nyata 260K (LM): generasi + top-5 token berikutnya (Plot.hbars) + logit lens per layer
     ===================================================================== */
  let MODEL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  VAI.lab('lab-lm260k', (el) => {
    const { c, r } = kit(el); let st = null;
    const tokP = Plot.mount(r('tok'), ({ ctx, w, h, theme }) => { if (!st) return; const res = Plot.tokens(ctx, st.chips, 8, 10, w - 16, { theme, showIds: true, size: 12.5 }), need = Math.max(60, Math.ceil(res.height) + 20); if (Math.abs(need - h) > 2) requestAnimationFrame(() => tokP.setHeight(need)); }, { height: 120 });
    const topP = Plot.mount(r('top'), ({ ctx, w, theme }) => { if (!st) return; Plot.text(ctx, 'peluang token berikutnya (sesudah prompt)', 8, 14, { theme, size: 12, weight: 650, color: theme.ink2 }); Plot.hbars(ctx, { x0: 0, x1: w, y0: 26, y1: 26 + 5 * 28 }, st.top5, { max: 1, labelW: 96, rowH: 22, fmt: (v) => id(v, 3), theme, highlight: 0 }); }, { height: 176 });
    const run = () => {
      const m = model(), prompt = c('prompt').value || 'Once upon a time', T = +c('T').value, n = +c('n').value, t0 = performance.now();
      const g = LM.generate(m, prompt, { steps: n, temperature: T, seed: 1948 }), ms = performance.now() - t0;
      const ids = m.tok.encode(prompt), runRes = m.run(ids, { capture: ['resid_post'] }), pr = LM.sample.softmax(runRes.last());
      const order = Array.from(pr.keys()).sort((a, b) => pr[b] - pr[a]).slice(0, 5);
      const last = ids[ids.length - 1], dim = m.cfg.dim, lens = [];
      for (let l = 0; l < m.cfg.L; l++) { const lo = m.lens(runRes.acts.resid_post[l].subarray((ids.length - 1) * dim, ids.length * dim)), p = LM.sample.softmax(lo); let b = 0; for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k; lens.push([l, m.tok.piece(last, b), p[b]]); }
      const all = g.ids, chips = all.map((t, k) => ({ text: k === 0 ? '<s>' : m.tok.piece(all[k - 1], t), id: t, color: k < g.prompt ? Plot.theme().cyan : Plot.theme().accent }));
      st = { chips, top5: order.map((t) => ({ label: JSON.stringify(m.tok.piece(last, t)), value: pr[t] })) };
      tokP.redraw(); topP.redraw();
      r('lens').innerHTML = `<h4>Logit lens (posisi terakhir)</h4><table>${lens.map(([l, tk, p]) => `<tr><td>sesudah layer ${l + 1}</td><td><code>${esc(JSON.stringify(tk))}</code> ${id(p, 3)}</td></tr>`).join('')}</table>`;
      r('out').innerHTML = stat(id(m.cfg.nParams, 0), 'parameter', 'acc') + stat(id(g.steps.length, 0), 'token baru') + stat(id(ms, 1) + ' ms', 'waktu generasi', 'cyan') + stat(T === 0 ? 'greedy' : 'T = ' + id(T, 1), 'mode sampling');
    };
    c('gen').addEventListener('click', run);
    el.addEventListener('change', (e) => { if (e.target.type === 'range' || e.target === c('prompt')) run(); });
    run();
  });

  /* =====================================================================
     Lab 4 — Training live: MLP dua bulan sabit (NN.mlp + NN.xent + Adam), batas keputusan dengan Plot.field
     ===================================================================== */
  const moons = (n, seed) => { const g = NN.rng(seed), X = new Float32Array(2 * n), y = new Int32Array(n); for (let i = 0; i < n; i++) { const k = i % 2, t = Math.PI * g.uniform(); let a = k ? 1 - Math.cos(t) : Math.cos(t), b = k ? 0.5 - Math.sin(t) : Math.sin(t); a += 0.12 * g.normal(); b += 0.12 * g.normal(); X[2 * i] = (a - 0.5) * 1.6; X[2 * i + 1] = (b - 0.25) * 1.6 * 1.4; y[i] = k; } return { X, y, n }; };
  const makeNet = (act, slope, drop) => NN.mlp([2, 16, 16, 2], { act, slope, dropout: drop, seed: 2 });
  VAI.lab('lab-mlp-live', (el) => {
    const { c, r } = kit(el), D = moons(240, 7); let net, step = 0, losses = [], running = false, visible = true, last = null;
    const lossP = Plot.linePlot(r('loss'), { series: [], xlabel: 'langkah', ylabel: 'loss', height: 280 });
    const probAt = (x, y) => { net.eval(); const o = net.forward(new Float32Array([x, y]), 1), e0 = Math.exp(o[0] - Math.max(o[0], o[1])), e1 = Math.exp(o[1] - Math.max(o[0], o[1])); net.train(); return e1 / (e0 + e1); };
    const plot = Plot.mount(r('data'), ({ ctx, w, h, theme }) => {
      if (!net) return;
      const a = Plot.area(w, h, { l: 30, r: 8, t: 26, b: 24 }), { sx, sy } = Plot.axes(ctx, a, { x: [-2.4, 2.4], y: [-2.4, 2.4], theme });
      Plot.field(ctx, a, probAt, { x: [-2.4, 2.4], y: [-2.4, 2.4], res: 48, cmap: 'diverge', vmin: 0, vmax: 1, alpha: 0.55 });
      Plot.scatter(ctx, D.X, sx, sy, { n: D.n, r: 2.6, colors: (i) => (D.y[i] ? theme.red : theme.cyan), alpha: 0.95, clip: a });
      Plot.legend(ctx, [{ label: 'kelas 0', color: theme.cyan, mark: 'dot' }, { label: 'kelas 1', color: theme.red, mark: 'dot' }], a.x0 + 4, 15, theme);
    }, { height: 280 });
    const read = () => { r('out').innerHTML = stat(id(step, 0), 'langkah', 'acc') + stat(last ? id(last.loss, 4) : '–', 'loss') + stat(last ? id(last.acc * 100, 1) + '%' : '–', 'akurasi latih', 'cyan') + stat(id(net.nParams, 0), 'parameter'); };
    const trainStep = () => { net.zero(); const Y = net.forward(D.X, D.n), l = NN.xent(Y, D.y, 2); net.backward(l.grad); net.adam({ lr: +c('lr').value }); step++; return l; };
    const reset = () => { running = false; c('run').textContent = 'Latih'; net = makeNet(c('act').value, +c('slope').value, +c('drop').value); step = 0; losses = []; last = null; lossP.update({ series: [] }); c('slope').closest('.ctrl').style.display = c('act').value === 'lrelu' ? '' : 'none'; plot.redraw(); read(); };
    const loop = () => {
      if (!running || !visible) return;
      for (let k = 0; k < 5; k++) { last = trainStep(); losses.push(last.loss); }
      if (step % 10 === 0) { lossP.update({ series: [{ y: losses.slice() }] }); plot.redraw(); read(); }
      if (step >= 600) { running = false; c('run').textContent = 'Lanjutkan'; lossP.update({ series: [{ y: losses.slice() }] }); plot.redraw(); read(); return; }
      requestAnimationFrame(loop);
    };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) requestAnimationFrame(loop); }).observe(el);
    c('run').addEventListener('click', () => { running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('reset').addEventListener('click', reset);
    el.addEventListener('change', (e) => { if (e.target !== c('run')) reset(); });
    reset();
  });

  /* ---------- selftest: dipakai QA. Nilai acuan dari riset/Python, bukan dari kode lab ini ---------- */
  (VAI.m04 = VAI.m04 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [];
    const p = TXT.softmax([2, 1, 0]);
    out.push(row('lab-softmax', 'softmax [2,1,0] p0 (torch: 0,6652)', p[0], 0.665241, 1e-6), row('lab-softmax', 'softmax T = 0,5 p0', TXT.softmax([2, 1, 0], 0.5)[0], 0.866813, 1e-6), row('lab-softmax', 'entropi seragam 5 token (bit)', TXT.entropy([0.2, 0.2, 0.2, 0.2, 0.2], 2), 2.321928, 1e-6));
    const an = (i) => { const [a, b, cc] = ANALOGIES[i].map((w) => WORDS.indexOf(w)); return VEC.analogy(VECS, a, b, cc, { k: 1 })[0]; };
    out.push(row('lab-panah', 'pria : raja :: wanita → ratu', an(0).i, WORDS.indexOf('ratu'), 0), row('lab-panah', 'skor 3CosAdd ratu', an(0).s, 0.934029, 1e-6), row('lab-panah', 'raja : pangeran :: ratu → putri (skor)', an(2).s, 0.994497, 1e-6));
    const m = model(), ids = m.tok.encode('Once upon a time'), pr = LM.sample.softmax(m.run(ids).last());
    out.push(row('lab-lm260k', 'parameter model 260K', m.cfg.nParams, 260032, 0), row('lab-lm260k', 'encode "Once upon a time" = [1,403,407,261,378]', ids.join(',') === '1,403,407,261,378' ? 1 : 0, 1, 0), row('lab-lm260k', 'p(",") sesudah prompt (R01)', pr[m.tok.id(',')], 0.9688, 0.002));
    const D = moons(240, 7), net = makeNet('lrelu', 0.01, 0); let l0 = null, l = null;
    for (let s = 0; s <= 100; s++) { net.zero(); const Y = net.forward(D.X, D.n); l = NN.xent(Y, D.y, 2); if (s === 0) l0 = l; if (s < 100) { net.backward(l.grad); net.adam({ lr: 0.01 }); } }
    out.push(row('lab-mlp-live', 'loss awal (seed 2, data seed 7)', l0.loss, 0.747441, 1e-3), row('lab-mlp-live', 'loss sesudah 100 langkah Adam', l.loss, 0.015882, 0.01), row('lab-mlp-live', 'akurasi sesudah 100 langkah', l.acc, 0.9958, 0.01));
    return out;
  };
})();
