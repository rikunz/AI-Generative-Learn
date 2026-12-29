/* =========================================================================
   M23 · Fine-tuning Efisien: LoRA, QLoRA & Model Merging — lab interaktif.
   Hero (W beku + B·A), lab-delta-w-3d (V3), lab-lora-rank (aset delta-finetune + SVD live stories260K lewat IMG.la),
   lab-memori-peft (kalkulator), lab-merging (task vector mainan), lab-lora-live (MLP beku + adapter LoRA dilatih di
   browser; NN belum punya adapter LoRA, jadi gradien A dan B diproyeksikan dari gradien bobot efektif NN.mlp).
   Semua angka dihitung di browser atau dari aset/rekaman bersumber; selftest memakai vektor uji R23 §7.
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const fx = (v, d = 2) => (Number.isFinite(+v) ? Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–');
  const nf = (v) => Math.round(v).toLocaleString('id-ID');
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const showIf = (el, name, on) => el.querySelectorAll(`[data-show=${name}]`).forEach((x) => { x.style.display = on ? '' : 'none'; });
  const reduced = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const GiB = 2 ** 30;

  /* ---------- statistik spektrum dari nilai singular menurun (sama dengan code/delta_bobot.py) ---------- */
  function spekStats(s) {
    const n = s.length, c = new Float64Array(n); let tot = 0, acc = 0;
    for (let i = 0; i < n; i++) tot += s[i] * s[i];
    for (let i = 0; i < n; i++) { acc += s[i] * s[i]; c[i] = tot > 0 ? acc / tot : 1; }
    const rq = (q) => { for (let i = 0; i < n; i++) if (c[i] >= q) return i + 1; return n; };
    const E = (r) => (r >= n ? 1 : c[Math.max(1, r) - 1]);
    const err = (r) => (r >= n ? 0 : Math.sqrt(Math.max(0, 1 - c[Math.max(1, r) - 1])));
    return { n, c, rq, E, err, r50: rq(0.5), r90: rq(0.9), r99: rq(0.99) };
  }

  /* =====================================================================
     HERO — W 4.096 × 4.096 beku + B (4.096 × r) · A (r × 4.096); jumlah parameter dihitung untuk r yang berganti
     ===================================================================== */
  VAI.lab('hero-m23', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Matriks W 4.096 × 4.096 diarsir (beku) ditambah pita B dan A; rank r berganti 1 sampai 64 dan jumlah parameter terlatih dihitung ulang');
    el.appendChild(cv);
    const ctx = cv.getContext('2d'), RS = [1, 2, 4, 8, 16, 32, 64], D = 4096, PER_R = 2621440; // Σ(in+out) semua linear × 32 lapis
    let w = 300, h = 300, k = 4, dir = 1, visible = true, timer = null;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const hatch = (x, y, ww, hh, col) => { ctx.save(); ctx.beginPath(); ctx.rect(x, y, ww, hh); ctx.clip(); ctx.strokeStyle = col; ctx.globalAlpha = 0.35; ctx.lineWidth = 1; for (let t = -hh; t < ww; t += 9) { ctx.beginPath(); ctx.moveTo(x + t, y + hh); ctx.lineTo(x + t + hh, y); ctx.stroke(); } ctx.restore(); };
    const draw = () => {
      const t = Plot.theme(), r = RS[k];
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Bekukan W, latih dua matriks sempit B dan A', 'Bekukan W, latih B dan A'], w - 24, { size: 14, weight: 700, theme: t }), w / 2, 26, { theme: t, align: 'center', size: 14, weight: 700, color: t.ink });
      Plot.text(ctx, Plot.fitText(ctx, ['q_proj Llama-3.1-8B (4.096 × 4.096) · lebar pita B dan A diperbesar', 'q_proj 4.096 × 4.096 · pita diperbesar'], w - 24, { size: 11.5, theme: t }), w / 2, 44, { theme: t, align: 'center', size: 11.5, color: t.muted });
      const textH = 92, avail = Math.max(60, h - 62 - textH), S = Math.max(50, Math.min(avail, (w - 70) / 2.25));
      const wB = Math.max(3, S * 0.34 * (r / 64)), total = S + 30 + wB + 10 + S, x0 = Math.max(8, (w - total) / 2), y0 = 62 + (avail - S) / 2;
      // W beku
      ctx.fillStyle = t.panel2; ctx.fillRect(x0, y0, S, S); hatch(x0, y0, S, S, t.muted); ctx.strokeStyle = t.muted; ctx.lineWidth = 1.2; ctx.strokeRect(x0 + 0.5, y0 + 0.5, S, S);
      Plot.text(ctx, 'W₀', x0 + S / 2, y0 + S / 2 + 2, { theme: t, align: 'center', size: 18, weight: 750, color: t.ink });
      Plot.text(ctx, 'beku', x0 + S / 2, y0 + S / 2 + 20, { theme: t, align: 'center', size: 11.5, color: t.muted });
      Plot.text(ctx, '+', x0 + S + 15, y0 + S / 2 + 6, { theme: t, align: 'center', size: 20, weight: 700, color: t.ink2 });
      // B tinggi dan A lebar
      const xb = x0 + S + 30, xa = xb + wB + 10, ya = y0 + S / 2 - wB / 2;
      ctx.fillStyle = t.accent; ctx.globalAlpha = 0.85; ctx.fillRect(xb, y0, wB, S); ctx.fillRect(xa, ya, S, wB); ctx.globalAlpha = 1;
      Plot.text(ctx, 'B', xb + wB / 2, y0 - 6, { theme: t, align: 'center', size: 13, weight: 700, color: t.accent });
      Plot.text(ctx, 'A', xa + S / 2, ya - 7, { theme: t, align: 'center', size: 13, weight: 700, color: t.accent });
      Plot.text(ctx, `${nf(D)} × ${r}`, xb + wB / 2, y0 + S + 15, { theme: t, align: 'center', size: 11, mono: true, color: t.muted });
      Plot.text(ctx, `${r} × ${nf(D)}`, xa + S / 2, ya + wB + 15, { theme: t, align: 'center', size: 11, mono: true, color: t.muted });
      // angka
      const p = r * (D + D), pct = (100 * p) / (D * D), all = r * PER_R, ty = h - textH + 22;
      Plot.text(ctx, `r = ${r}`, w / 2, ty, { theme: t, align: 'center', size: 20, weight: 800, color: t.accent });
      Plot.text(ctx, Plot.fitText(ctx, [`${r} × (4.096 + 4.096) = ${nf(p)} parameter terlatih (${fx(pct, pct < 1 ? 3 : 2)}% dari ${nf(D * D)})`, `${nf(p)} terlatih (${fx(pct, pct < 1 ? 3 : 2)}% dari ${nf(D * D)})`, `${nf(p)} terlatih · ${fx(pct, 2)}%`], w - 20, { size: 12.5, theme: t }), w / 2, ty + 24, { theme: t, align: 'center', size: 12.5, color: t.ink2 });
      Plot.text(ctx, Plot.fitText(ctx, [`seluruh model, semua lapis linear: ${nf(all)} (${fx((100 * all) / 8030261248, 3)}% dari 8,03 miliar)`, `semua linear: ${nf(all)} (${fx((100 * all) / 8030261248, 3)}%)`], w - 20, { size: 12, theme: t }), w / 2, ty + 44, { theme: t, align: 'center', size: 12, color: t.muted });
    };
    const tick = () => { if (!visible) return; k += dir; if (k >= RS.length - 1 || k <= 0) dir = -dir; draw(); };
    const start = () => { if (!timer && !reduced()) timer = setInterval(tick, 1700); };
    const stop = () => { clearInterval(timer); timer = null; };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible) start(); else stop(); }).observe(el);
    size(); draw(); start();
  }, { eager: true });

  /* =====================================================================
     Lab 1 — ΔW = B·A di ruang 3D (V3). Titik masukan di bola satuan, y = Wx + (α/r) B (A x).
     ===================================================================== */
  const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sc3 = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const nrm3 = (a) => Math.hypot(a[0], a[1], a[2]);
  const mv3 = (M, x) => M.map((row) => row[0] * x[0] + row[1] * x[1] + row[2] * x[2]);
  /** y = W x + (α/r) B (A x); A: r×3 (baris), B: 3×r (baris) */
  const loraApply3 = (W, A, B, alpha, x) => {
    const r = A.length, s = r ? alpha / r : 0, ax = A.map((row) => dot3(row, x)), dy = [0, 1, 2].map((i) => s * B[i].reduce((acc, bik, kk) => acc + bik * ax[kk], 0));
    return { y: add3(mv3(W, x), dy), dy };
  };
  const C30 = Math.cos(Math.PI / 6), S30 = Math.sin(Math.PI / 6);
  const W3 = { I: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], rot: [[C30, -S30, 0], [S30, C30, 0], [0, 0, 1]], diag: [[1.5, 0, 0], [0, 1, 0], [0, 0, 0.5]] };
  const DEF3 = () => ({ 1: { A: [[1, 0, 0]], B: [[0], [1], [0]] }, 2: { A: [[1, 0, 0], [0, 0, 1]], B: [[0, 0.5], [1, 0], [0, 0]] } });
  VAI.lab('lab-delta-w-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const v = V3.create(host, { height: host.clientHeight || 440, grid: { size: 4, div: 8, y: -1.7 }, camera: [2.6, 1.9, 2.9], help: 'Seret: putar · Scroll: zoom · Klik kanan: geser' });
    if (!v) return;
    const THREE = v.THREE, P = (p) => [p[1], p[2], p[0]]; // matematika (x, y, z) → three (y ke atas), tetap tangan kanan
    const g = NN.rng(23), X = [];
    for (let i = 0; i < 200; i++) { const a = [g.normal(), g.normal(), g.normal()], n = nrm3(a); X.push(sc3(a, 1 / n)); }
    let S = DEF3(), rnd = NN.rng(7);
    const col = (B, kk) => [B[0][kk], B[1][kk], B[2][kk]];
    const setCol = (B, kk, u) => { B[0][kk] = u[0]; B[1][kk] = u[1]; B[2][kk] = u[2]; };
    const plane = (normal, color, size = 3.4) => {
      const n = nrm3(normal); if (n < 1e-9) return null;
      const m = new THREE.Mesh(new THREE.PlaneGeometry(size, size), v.material({ color, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }));
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(...P(sc3(normal, 1 / n))));
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: v.col(color), transparent: true, opacity: 0.55 })));
      v.root.add(m); return m;
    };
    const build = () => {
      const rr = +c('r').dataset.value, alpha = +c('alpha').value, W = W3[c('W').value], st = S[rr];
      v.clear();
      [[[1.7, 0, 0], 'x'], [[0, 1.7, 0], 'y'], [[0, 0, 1.7], 'z']].forEach(([e, nm]) => { v.line([P(sc3(e, -1)), P(e)], { color: '--muted', opacity: 0.85 }); v.label(nm, P(sc3(e, 1.1)), { cls: 'small' }); });
      const Y0 = new Float32Array(600), Y1 = new Float32Array(600); const res = X.map((x) => loraApply3(W, st.A, st.B, alpha, x));
      X.forEach((x, i) => { const y0 = mv3(W, x), p0 = P(y0), p1 = P(res[i].y); Y0.set(p0, 3 * i); Y1.set(p1, 3 * i); });
      v.points(Y0, '--muted', { size: 0.05 }); v.points(Y1, '--green', { size: 0.065 });
      for (let i = 0; i < 30; i++) { const d = res[i].dy; if (nrm3(d) > 0.03) v.arrow(P(mv3(W, X[i])), P(res[i].y), { color: '--accent', head: 0.08, headW: 0.045 }); }
      const showP = c('nul').checked;
      if (rr === 1) {
        const b = col(st.B, 0), a = st.A[0], bn = nrm3(b);
        if (bn > 1e-9) { const u = sc3(b, 1.8 / bn); v.tube([P(sc3(u, -1)), P(u)], { radius: 0.014, color: '--accent' }); v.label('ruang kolom B', P(add3(sc3(u, 0.6), [0, 0, -0.4])), { cls: 'small' }); }
        if (showP && plane(a, '--cyan')) { const t = nrm3(cross3(a, [0, 0, 1])) > 0.2 ? cross3(a, [0, 0, 1]) : cross3(a, [0, 1, 0]), u1 = sc3(t, 1 / nrm3(t)); let u2 = cross3(sc3(a, 1 / nrm3(a)), u1); if (u2[2] < 0) u2 = sc3(u2, -1); const bh = bn > 1e-9 ? sc3(b, 1 / bn) : [0, 1, 0], side = dot3(u1, bh) > 0 ? -1 : 1; v.label('null(A)', P(add3(sc3(u2, 1.3), sc3(u1, 0.95 * side))), { cls: 'small' }); }
      } else {
        const b1 = col(st.B, 0), b2 = col(st.B, 1), nB = cross3(b1, b2), nA = cross3(st.A[0], st.A[1]);
        if (showP && plane(nB, '--cyan')) { const e1 = nrm3(b1) > 1e-9 ? sc3(b1, 1 / nrm3(b1)) : [1, 0, 0], e2r = cross3(nB, e1), e2 = nrm3(e2r) > 1e-9 ? sc3(e2r, 1 / nrm3(e2r)) : [0, 0, 1]; v.label('ruang kolom B', P(add3(sc3(e1, 1.2), sc3(e2, 1.2))), { cls: 'small' }); }
        if (nrm3(nA) > 1e-9) { const u = sc3(nA, 1.8 / nrm3(nA)); v.line([P(sc3(u, -1)), P(u)], { color: '--yellow', dashed: true, dash: 0.08, gap: 0.06 }); v.label('null(A)', P(sc3(u, 1.08)), { cls: 'small' }); }
      }
      // readout: seberapa jauh panah perubahan dari subruang B, dan masukan di null(A)
      let worst = 0;
      if (rr === 1) { const b = col(st.B, 0), bn = nrm3(b); res.forEach((q) => { const dn = nrm3(q.dy); if (dn > 1e-9 && bn > 1e-9) worst = Math.max(worst, (Math.acos(Math.min(1, Math.abs(dot3(q.dy, b)) / (dn * bn))) * 180) / Math.PI); }); }
      else { const nB = cross3(col(st.B, 0), col(st.B, 1)), nn = nrm3(nB); res.forEach((q) => { const dn = nrm3(q.dy); if (dn > 1e-9 && nn > 1e-9) worst = Math.max(worst, Math.abs(dot3(q.dy, nB)) / (dn * nn)); }); }
      const nullDir = rr === 1 ? (() => { const a = st.A[0], t = nrm3(cross3(a, [0, 0, 1])) > 0.2 ? cross3(a, [0, 0, 1]) : cross3(a, [0, 1, 0]); return sc3(t, 1 / nrm3(t)); })() : (() => { const t = cross3(st.A[0], st.A[1]), n = nrm3(t); return n > 1e-9 ? sc3(t, 1 / n) : [0, 0, 0]; })();
      const tNull = loraApply3(W, st.A, st.B, alpha, nullDir), t123 = loraApply3(W, st.A, st.B, alpha, [1, 2, 3]);
      const rankB = rr === 1 ? (nrm3(col(st.B, 0)) > 1e-9 ? 1 : 0) : nrm3(cross3(col(st.B, 0), col(st.B, 1))) > 1e-6 ? 2 : nrm3(col(st.B, 0)) + nrm3(col(st.B, 1)) > 1e-9 ? 1 : 0;
      const v3s = (p) => `(${p.map((q) => fx(Math.abs(q) < 5e-13 ? 0 : q, 2)).join('; ')})`;
      r('out').innerHTML = stat(fx(alpha / rr, 2), 'skala s = α/r', 'acc') +
        (rr === 1 ? stat(fx(worst, 1) + '°', 'sudut terbesar panah vs garis b') : stat(fx(worst, 4), 'jarak terjauh panah dari bidang B (relatif)')) +
        stat(fx(nrm3(tNull.dy), 3), '|Δ| untuk masukan di null(A)', 'cyan') + stat(v3s(t123.y), 'x = (1, 2, 3) → y') + stat(v3s(t123.dy), 'Δ untuk x = (1, 2, 3)') + stat(String(rankB), 'rank efektif B');
      const notes = []; if (alpha === 0) notes.push('α = 0: skala nol, jadi y = Wx untuk semua titik (identik dengan base).');
      if (rr === 2 && rankB === 1) notes.push('Dua kolom B sejajar: rank efektif hanya 1, perubahan kembali ke satu garis.');
      r('note').textContent = notes.join(' ');
    };
    const syncSlider = () => { const st = S[+c('r').dataset.value], b = col(st.B, 0); let az = (Math.atan2(b[1], b[0]) * 180) / Math.PI; if (az < 0) az += 360; c('bAz').value = Math.round(az / 5) * 5 % 360; VAI.refreshControls(el); };
    c('bAz').addEventListener('input', VAI.rafThrottle(() => { const st = S[+c('r').dataset.value], b = col(st.B, 0), rho = Math.hypot(b[0], b[1]) || 1, az = (+c('bAz').value * Math.PI) / 180; setCol(st.B, 0, [rho * Math.cos(az), rho * Math.sin(az), b[2]]); build(); }));
    c('acak').addEventListener('click', () => { const rr = +c('r').dataset.value, unit = () => { const a = [rnd.normal(), rnd.normal(), rnd.normal()], n = nrm3(a); return sc3(a, 1 / n); }; S[rr].A = Array.from({ length: rr }, unit); for (let kk = 0; kk < rr; kk++) setCol(S[rr].B, kk, unit()); syncSlider(); build(); });
    c('awal').addEventListener('click', () => { const rr = +c('r').dataset.value; S[rr] = DEF3()[rr]; c('alpha').value = 1; c('W').value = 'I'; syncSlider(); build(); });
    c('r').addEventListener('change', () => { syncSlider(); build(); });
    c('alpha').addEventListener('input', VAI.rafThrottle(build));
    c('W').addEventListener('change', build); c('nul').addEventListener('change', build);
    build();
    v.fit(new THREE.Box3(new THREE.Vector3(-1.45, -1.45, -1.45), new THREE.Vector3(1.45, 1.45, 1.45)), 1.0, [0.7, 0.45, 0.9]);
  });

  /* =====================================================================
     Lab 2 — Seberapa low-rank update fine-tuning? Aset delta-finetune + SVD live stories260K (IMG.la.svd)
     ===================================================================== */
  const LAYERS = ['L0', 'L7', 'L15', 'L22', 'L29'], MODS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'];
  const MODS_SHORT = ['q', 'k', 'v', 'o', 'gate', 'up', 'down'];
  const M260 = [['wq', 'wq L0 (64×64)'], ['wk', 'wk L0 (32×64)'], ['w1', 'w1 L0 (172×64)'], ['w2', 'w2 L0 (64×172)']];
  let MODEL260 = null; const svdCache = {};
  const model260 = () => (MODEL260 = MODEL260 || LM.load(VAI.weights['stories260k']));
  /** σ bobot lapis 0 model 260K (dan pembanding acak bernorma sama), dihitung SVD Jacobi di browser */
  function spek260(name) {
    if (svdCache[name]) return svdCache[name];
    const t = model260().layer(0)[name], [o, i] = t.shape, rows = Array.from({ length: o }, (_, a) => Array.from(t.data.subarray(a * i, (a + 1) * i)));
    const sW = IMG.la.svd(rows).S;
    const g = NN.rng(23), G = Array.from({ length: o }, () => Array.from({ length: i }, () => g.normal()));
    let nw = 0, ng = 0; rows.forEach((rw) => rw.forEach((q) => { nw += q * q; })); G.forEach((rw) => rw.forEach((q) => { ng += q * q; }));
    const k = Math.sqrt(nw / ng); G.forEach((rw) => { for (let j = 0; j < rw.length; j++) rw[j] *= k; });
    return (svdCache[name] = { shape: [o, i], w: sW, g: IMG.la.svd(G).S });
  }
  VAI.lab('lab-lora-rank', (el) => {
    const { c, r } = kit(el), DF = VAI.assets['delta-finetune'];
    if (!DF) throw new Error('aset delta-finetune tidak termuat');
    const row = Object.fromEntries(DF.ringkasan.map((q) => [q.n, q]));
    const sel = c('mat'), unggul = new Set(DF.unggulan);
    const og1 = document.createElement('optgroup'); og1.label = 'SmolLM2 ΔW · unggulan';
    DF.unggulan.forEach((n) => og1.appendChild(new Option(`${n} (${row[n].shape.join('×')})`, n)));
    const og2 = document.createElement('optgroup'); og2.label = 'SmolLM2 ΔW · 27 matriks lain';
    LAYERS.forEach((L) => MODS.forEach((m) => { const n = `${L}.${m}`; if (!unggul.has(n)) og2.appendChild(new Option(`${n} (${row[n].shape.join('×')})`, n)); }));
    const og3 = document.createElement('optgroup'); og3.label = 'Model 260K · bobot W (SVD di browser)';
    M260.forEach(([k, lab]) => og3.appendChild(new Option(`260K · ${lab}`, '260:' + k)));
    sel.append(og1, og2, og3); sel.value = 'L0.q_proj';
    let st = null, heatRes = null;
    const curr = () => {
      const v = sel.value;
      if (v.startsWith('260:')) { const q = spek260(v.slice(4)); return { name: '260K · ' + v.slice(4) + ' L0', shape: q.shape, d: null, w: spekStats(q.w), g: spekStats(q.g), sw: q.w, is260: true }; }
      const sp = DF.spektrum[v]; return { name: v, shape: row[v].shape, d: spekStats(sp.d), w: spekStats(sp.w), g: spekStats(sp.g), sd: sp.d, row: row[v] };
    };
    const rOf = (n) => Math.max(1, Math.min(n, Math.round(2 ** +c('rlog').value)));
    const kurva = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const metr = st.metrik, main = st.cur.d || st.cur.w, n = main.n, items = [];
      if (st.cur.d) items.push({ label: 'ΔW = W_instruct − W_base', color: theme.accent });
      if (st.cur.is260) items.push({ label: 'bobot W (bukan selisih)', color: theme.accent });
      if (st.cur.d && st.showW) items.push({ label: 'W base sendiri', color: theme.ink2 });
      if (st.showG) items.push({ label: 'acak (bentuk & norma sama)', color: theme.muted, dash: [5, 4] });
      const lr = Plot.legendRows(ctx, items, w - 60, theme).length;
      const a = Plot.area(w, h, { l: 46, r: 14, t: 44 + 16 * lr, b: 38 });
      Plot.text(ctx, Plot.fitText(ctx, [`${st.cur.name} · ${st.cur.shape.join(' × ')} · ${metr === 'E' ? 'energi kumulatif E(r)' : 'galat rank-r = √(1 − E)'}`, `${st.cur.name} · ${metr === 'E' ? 'E(r)' : 'galat'}`], w - 16, { size: 12.5, weight: 650, theme }), 8, 15, { theme, size: 12.5, weight: 650, color: theme.ink });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, n], y: [0, 1], xlog: true, xlabel: 'rank r (skala log)', theme, yticks: [0, 0.25, 0.5, 0.75, 1] });
      const xs = Array.from({ length: n }, (_, i) => i + 1), f = (S) => xs.map((q) => (metr === 'E' ? S.E(q) : S.err(q)));
      if (st.cur.d && st.showW) Plot.line(ctx, xs, f(st.cur.w), sx, sy, { color: theme.ink2, width: 1.6, clip: a });
      if (st.showG) Plot.line(ctx, xs, f(st.cur.g), sx, sy, { color: theme.muted, width: 1.6, dash: [5, 4], clip: a });
      Plot.line(ctx, xs, f(main), sx, sy, { color: theme.accent, width: 2.4, clip: a });
      if (metr === 'E') [['r₅₀', main.r50, 0.5], ['r₉₀', main.r90, 0.9], ['r₉₉', main.r99, 0.99]].forEach(([nm, q, e], j) => { const px = sx(q), py = sy(main.E(q)); Plot.dot(ctx, px, py, 3.5, theme.accent, theme.panel); Plot.text(ctx, `${nm} = ${q}`, px + 6, py + 13, { theme, size: 11, color: theme.ink2 }); });
      const rr = st.r; Plot.vline(ctx, a, sx(rr), theme.yellow, [4, 3]); Plot.text(ctx, `r = ${rr}`, Math.min(a.x1 - 30, sx(rr) + 4), a.y0 + 12, { theme, size: 11, mono: true, color: theme.yellow });
      Plot.legendWrap(ctx, items, 50, 36, w - 60, theme);
    }, { height: 280 });
    const heat = Plot.mount(r('heat'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const m = st.heatm, M = LAYERS.map((L) => MODS.map((mm) => { const n = `${L}.${mm}`; return m === 'r90' ? row[n].r90 : spekStats(DF.spektrum[n].d).err(Math.min(st.rHeat, Math.min(...row[n].shape))); }));
      Plot.text(ctx, Plot.fitText(ctx, [m === 'r90' ? 'r₉₀ ΔW per matriks (gelap = lebih low-rank) · klik sel' : `galat rank-${st.rHeat} ΔW per matriks (gelap = lebih low-rank) · klik sel`, m === 'r90' ? 'r₉₀ ΔW · klik sel' : `galat rank-${st.rHeat} · klik sel`], w - 16, { size: 12, weight: 650, theme }), 8, 14, { theme, size: 12, weight: 650, color: theme.ink });
      const hi = st.cur.row ? [LAYERS.indexOf(st.cur.name.split('.')[0]), MODS.indexOf(st.cur.name.split('.')[1])] : null;
      heatRes = Plot.matrix(ctx, { x0: 8, y0: 22, x1: w - 8, y1: h - 4 }, M, { rowLabels: LAYERS, colLabels: MODS_SHORT, values: true, digits: m === 'r90' ? 0 : 2, vmin: 0, vmax: m === 'r90' ? 410 : 1, cmap: 'viridis', highlight: hi, theme, colRotate: 'auto' });
    }, { height: 210 });
    r('heat').addEventListener('click', (e) => { if (!heatRes) return; const p = heat.pos(e), cell = heatRes.cell(p.x, p.y); if (!cell) return; sel.value = `${LAYERS[cell[0]]}.${MODS[cell[1]]}`; compute(); });
    const fungsi = Plot.mount(r('fungsi'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const F = DF.fungsional, lab = (q) => (q === 'full' ? 'penuh' : q === 'base_murni' ? 'base' : String(q));
      const a = Plot.area(w, h, { l: 46, r: 10, t: 30, b: 40 });
      Plot.text(ctx, Plot.fitText(ctx, ['Uji fungsional: KL(instruct ‖ varian) bila semua ΔW diganti rank-r', 'KL ke instruct bila ΔW → rank-r'], w - 16, { size: 12, weight: 650, theme }), 8, 15, { theme, size: 12, weight: 650, color: theme.ink });
      const { sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, 1.2], theme, xticks: [], yticks: [0, 0.3, 0.6, 0.9, 1.2], ylabel: 'nat/token' });
      const n = F.length, bw = a.w / n, near = st.near;
      F.forEach((q, i) => {
        const x = a.x0 + i * bw + bw * 0.18, ww = bw * 0.64, y = sy(q.kl), col = q.rank === 'base_murni' ? theme.muted : q.rank === near ? theme.accent : theme.violet;
        ctx.fillStyle = col; ctx.globalAlpha = q.rank === near ? 0.95 : 0.7; Plot.rrect(ctx, x, y, ww, sy(0) - y, 3); ctx.fill(); ctx.globalAlpha = 1;
        Plot.text(ctx, lab(q.rank), x + ww / 2, a.y1 + 14 + (bw <= 44 && i % 2 ? 12 : 0), { theme, size: bw <= 44 ? 10.5 : 11, mono: true, align: 'center', color: q.rank === near ? theme.ink : theme.ink2 });
        if (bw > 34) Plot.text(ctx, fx(q.kl, 2), x + ww / 2, y - 4, { theme, size: 10.5, align: 'center', color: theme.ink2 });
        if (bw > 44) Plot.text(ctx, fx(100 * q.top1_sama, 0) + '%', x + ww / 2, a.y1 + 28, { theme, size: 10, align: 'center', color: theme.muted });
      });
      if (bw > 44) Plot.text(ctx, 'top-1:', a.x0 - 4, a.y1 + 28, { theme, size: 10, align: 'right', color: theme.muted });
    }, { height: 230 });
    const compute = () => {
      const cur = curr(), main = cur.d || cur.w, rr = rOf(main.n);
      const near = cur.is260 ? null : [0, 1, 4, 16, 64, 128, 256].reduce((b, q) => (Math.abs(Math.log2(Math.max(q, 0.5)) - Math.log2(rr)) < Math.abs(Math.log2(Math.max(b, 0.5)) - Math.log2(rr)) ? q : b), 16);
      st = { cur, r: rr, rHeat: Math.max(1, Math.round(2 ** +c('rlog').value)), metrik: c('metrik').dataset.value, heatm: c('heatm').dataset.value, showW: c('showW').checked, showG: c('showG').checked, near };
      const out = c('rlog').parentElement.querySelector('output'); if (out) out.textContent = rr >= main.n ? `${rr} (penuh)` : String(rr);
      c('showW').closest('.toggle').style.display = cur.is260 ? 'none' : '';
      kurva.redraw(); heat.redraw(); fungsi.redraw();
      const full = rr >= main.n, E = main.E(rr), er = main.err(rr), F = DF.fungsional.find((q) => q.rank === near);
      if (cur.d) {
        r('out').innerHTML = stat(full ? 'rank penuh' : fx(100 * E, 1) + '%', `energi ΔW yang ditangkap rank-${rr}`, 'acc') + stat(fx(er, 3), `galat rank-${rr} ΔW`) + stat(`${main.r50} · ${main.r90} · ${main.r99}`, 'r₅₀ · r₉₀ · r₉₉ ΔW') +
          stat(fx(cur.g.err(rr), 3), `galat rank-${rr} matriks acak`, 'cyan') + stat(`${cur.w.r90}`, 'r₉₀ W base sendiri') + stat(fx(cur.row.rel, 3) + ' · ' + fx(cur.row.tetap, 2) + '%', '‖ΔW‖/‖W‖ · elemen tak berubah') +
          (F ? stat(`${fx(F.kl, 3)} · ${fx(100 * F.top1_sama, 1)}%`, `fungsional rank ${near}: KL · top-1 sama`) : '');
      } else {
        r('out').innerHTML = stat(fx(cur.sw[0], 3) + ' · ' + fx(cur.sw[1], 3), 'σ₁ · σ₂ bobot W', 'acc') + stat(String(main.r90), 'r₉₀ bobot W') + stat(full ? 'rank penuh' : fx(er, 3), `galat rank-${rr} W`) +
          stat(fx(cur.g.err(rr), 3), `galat rank-${rr} acak`, 'cyan') + stat(cur.shape.join(' × '), 'shape (out × in)');
      }
    };
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 3 — Memori full vs LoRA vs QLoRA (kalkulator; rumus R23 §2.5/§7.3, aktivasi kasar R16)
     ===================================================================== */
  const PRE = {
    smol: { name: 'SmolLM2-135M', d: 576, ff: 1536, L: 30, H: 9, hd: 64, KV: 3, V: 49152, N: 134515008 },
    q06: { name: 'Qwen3-0.6B', d: 1024, ff: 3072, L: 28, H: 16, hd: 128, KV: 8, V: 151936, N: 596049920 },
    llama8: { name: 'Llama-3.1-8B', d: 4096, ff: 14336, L: 32, H: 32, hd: 128, KV: 8, V: 128256, N: 8030261248 },
    q8: { name: 'Qwen3-8B', d: 4096, ff: 12288, L: 36, H: 32, hd: 128, KV: 8, V: 151936, N: 8190735360 },
    l65: { name: 'LLaMA-65B', d: 8192, ff: 22016, L: 80, H: 64, hd: 128, KV: 64, V: 32000, N: 65285660672 },
  };
  const TARGETS = { qv: ['q', 'v'], attn: ['q', 'k', 'v', 'o'], all: ['q', 'k', 'v', 'o', 'gate', 'up', 'down'] };
  const shapes = (p) => ({ q: [p.H * p.hd, p.d], k: [p.KV * p.hd, p.d], v: [p.KV * p.hd, p.d], o: [p.d, p.H * p.hd], gate: [p.ff, p.d], up: [p.ff, p.d], down: [p.d, p.ff] });
  /** memori (byte) tiga metode. o: {r, target, ad (byte/param adapter), opt ('adamw'|'sgdm'), dq, act, s, b, ckpt} */
  function memPeft(p, o) {
    const sh = shapes(p), tg = TARGETS[o.target], lin = p.L * Object.values(sh).reduce((a, [ou, i]) => a + ou * i, 0);
    const nLora = p.L * o.r * tg.reduce((a, k) => a + sh[k][0] + sh[k][1], 0), minDim = Math.min(...tg.map((k) => Math.min(...sh[k])));
    const ab = o.ad || 4, stAd = o.opt === 'sgdm' ? 4 : 8, stFull = o.opt === 'sgdm' ? 8 : 12, qc = o.dq === false ? 0.5 : 0.127;
    let act = 0;
    if (o.act) { const per = 32 * o.s * o.b * p.d; act = (o.ckpt ? 2 * o.s * o.b * p.d * p.L + per : per * p.L) + 4 * o.s * o.b * p.V; }
    const adW = ab * nLora, adG = ab * nLora, adO = stAd * nLora;
    const mk = (W, G, O) => ({ W, G, O, A: act, total: W + G + O + act });
    return { lin, nLora, minDim, N: p.N, full: mk(2 * p.N, 2 * p.N, stFull * p.N), lora: mk(2 * p.N + adW, adG, adO), qlora: mk((lin * (4 + qc)) / 8 + 2 * (p.N - lin) + adW, adG, adO), act };
  }
  VAI.lab('lab-memori-peft', (el) => {
    const { c, r } = kit(el); let st = null;
    const plot = Plot.mount(r('bar'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const m = st.m, M = [['Full FT', m.full, nf(m.N)], ['LoRA', m.lora, nf(m.nLora)], ['QLoRA', m.qlora, nf(m.nLora)]];
      const segs = [['bobot', 'W', theme.cyan], ['gradien', 'G', theme.red], ['optimizer', 'O', theme.violet], ['aktivasi', 'A', theme.yellow]];
      const items = segs.filter((q) => q[1] !== 'A' || st.act).map(([lab, , col]) => ({ label: lab, color: col, mark: 'box' })).concat([{ label: 'VRAM 24 / 48 / 80 GB', color: theme.muted, dash: [5, 4] }]);
      const lr = Plot.legendRows(ctx, items, w - 70, theme).length;
      const a = Plot.area(w, h, { l: 56, r: 12, t: 26 + 16 * lr, b: 52 });
      const mx = Math.max(...M.map((q) => q[1].total)) / GiB * 1.12, top = Math.max(mx, 8);
      Plot.text(ctx, Plot.fitText(ctx, [`${st.p.name} · r = ${st.o.r} · ${st.tLabel} · tanpa aktivasi kecuali dinyalakan`, `${st.p.name} · r = ${st.o.r}`], w - 16, { size: 12.5, weight: 650, theme }), 8, 15, { theme, size: 12.5, weight: 650, color: theme.ink });
      Plot.legendWrap(ctx, items, 60, 36, w - 70, theme);
      const { sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, top], theme, xticks: [], ylabel: 'GiB', yfmt: (q) => Plot.fmt(q) });
      [24, 48, 80].forEach((gb) => { const y = sy((gb * 1e9) / GiB); if (y > a.y0) { ctx.save(); ctx.strokeStyle = theme.muted; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(a.x0, y); ctx.lineTo(a.x1, y); ctx.stroke(); ctx.restore(); Plot.text(ctx, gb + ' GB', a.x1 - 2, y - 3, { theme, size: 10.5, align: 'right', color: theme.muted }); } });
      const bw = Math.min(110, a.w / 3 * 0.55);
      M.forEach(([nm, q, tr], i) => {
        const cx = a.x0 + (a.w / 3) * (i + 0.5), x = cx - bw / 2; let y = sy(0);
        segs.forEach(([, k, col]) => { const val = q[k] / GiB; if (val <= 0) return; const y2 = sy(val + (sy.inv ? 0 : 0)) ; const hh = sy(0) - sy(val); ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(x, y - hh, bw, Math.max(0.5, hh)); ctx.globalAlpha = 1; y -= hh; void y2; });
        Plot.text(ctx, fx(q.total / GiB, 2) + ' GiB', cx, Math.max(a.y0 + 10, y - 5), { theme, size: 11.5, weight: 700, align: 'center', color: theme.ink });
        Plot.text(ctx, nm, cx, a.y1 + 16, { theme, size: 12, weight: 650, align: 'center', color: theme.ink });
        Plot.text(ctx, Plot.fitText(ctx, [tr + ' terlatih', tr], a.w / 3 - 6, { size: 10.5, theme }), cx, a.y1 + 31, { theme, size: 10.5, align: 'center', color: theme.muted });
      });
    }, { height: 330 });
    const compute = () => {
      const p = PRE[c('preset').value], o = { r: 2 ** +c('rlog').value, target: c('target').value, ad: +c('ad').dataset.value, opt: c('opt').value, dq: c('dq').checked, act: c('act').checked, s: 2 ** +c('slog').value, b: 2 ** +c('blog').value, ckpt: c('ckpt').checked };
      showIf(el, 'act', o.act);
      const m = memPeft(p, o), tLabel = { qv: 'q, v', attn: 'attention', all: 'semua linear' }[o.target];
      st = { p, o, m, act: o.act, tLabel };
      plot.redraw();
      r('out').innerHTML = stat(fx(m.full.total / GiB, 2) + ' GiB', 'full fine-tuning') + stat(fx(m.lora.total / GiB, 2) + ' GiB', 'LoRA', 'acc') + stat(fx(m.qlora.total / GiB, 2) + ' GiB', 'QLoRA', 'cyan') +
        stat(nf(m.nLora), `parameter terlatih (${fx((100 * m.nLora) / p.N, 3)}%)`) + stat('×' + fx(m.full.total / m.qlora.total, 1), 'full ÷ QLoRA') + (o.act ? stat(fx(m.act / GiB, 2) + ' GiB', 'aktivasi + logit (perkiraan)') : '');
      const warns = [];
      if (o.r > m.minDim) warns.push(`r = ${o.r} melebihi dimensi terkecil matriks target (${m.minDim}): ΔW tidak lagi dibatasi rank, jadi adapter kehilangan sifat low-rank-nya.`);
      if (o.ad === 2) warns.push('Adapter bf16: bobot dan gradien adapter 2 byte; state optimizer tetap dihitung fp32 (asumsi umum).');
      r('warn').textContent = warns.join(' ');
    };
    el.addEventListener('input', VAI.debounce(compute, 20));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 4 — Menggabungkan dua adapter (task vector mainan, 12 koordinat; vektor uji R23 tv_merging)
     ===================================================================== */
  const MP = {
    p1: { t1: [0.9, -0.4, 0.05, 0.7, -0.6, 0.02, 0.3, -0.8, 0.1, 0.5, -0.05, 0.4], t2: [-0.7, -0.5, 0.6, 0.03, 0.4, -0.9, 0.35, 0.1, -0.02, 0.45, 0.6, -0.3], h1: [1, 0.5, 0.1, 1, 0.8, 0.1, 0.5, 1, 0.1, 0.6, 0.1, 0.5], h2: [0.8, 0.5, 1, 0.1, 0.6, 1, 0.5, 0.1, 0.1, 0.6, 0.9, 0.4] },
    p3: { h1: [3.266787658802178, 0.6452913893930229, 0.010082677959265983, 1.976204880016132, 1.4519056261343013, 0.001613228473482557, 0.3629764065335753, 2.5811655575720915, 0.04033071183706393, 1.008267795926598, 0.010082677959265983, 0.6452913893930229], h2: [2.058607289150299, 1.050309841403214, 1.5124461716206279, 0.0037811154290515697, 0.672198298498057, 3.403003886146413, 0.5146518222875748, 0.04201239365612856, 0.0016804957462451422, 0.8507509715366033, 1.5124461716206279, 0.37811154290515697] },
    p4: { t1: [1, 0, 0.8, 0, 0.03, -0.04, 0.02, -0.03, 0.05, -0.02, 0, 0.6], t2: [-0.03, 0.9, 0.04, -0.7, 0, 0.02, -0.05, 0.03, -0.02, 0.04, 0.8, 0.02], h1: [6.02997, 0.05, 3.87718, 0.05, 0.05538, 0.05957, 0.05239, 0.05538, 0.06495, 0.05239, 0.05, 2.20279], h2: [0.05554, 5.03794, 0.05985, 3.0674, 0.05, 0.05246, 0.06539, 0.05554, 0.05246, 0.05985, 3.99109, 0.05246] },
  };
  MP.p3.t1 = MP.p1.t1; MP.p3.t2 = MP.p1.t2;
  const mLoss = (th, t, h) => 0.5 * th.reduce((a, q, i) => a + h[i] * (q - t[i]) ** 2, 0);
  const mSign = (x) => (x > 0 ? 1 : x < 0 ? -1 : 0);
  const mTrim = (t, d) => { const k = Math.max(1, Math.round(d * t.length)), thr = t.map(Math.abs).sort((a, b) => b - a)[k - 1]; return t.map((q) => (Math.abs(q) >= thr ? q : 0)); };
  const mTies = (ts, d, how = 'total') => {
    const T = ts.map((t) => mTrim(t, d)), n = T[0].length, sign = [], th = [];
    for (let i = 0; i < n; i++) { let sv = how === 'total' ? T.reduce((a, t) => a + t[i], 0) : T.reduce((a, t) => a + mSign(t[i]), 0); let s = mSign(sv); if (s === 0) s = 1; sign.push(s); const ag = T.filter((t) => t[i] !== 0 && mSign(t[i]) === s); th.push(ag.length ? ag.reduce((a, t) => a + t[i], 0) / ag.length : 0); }
    return { th, T, sign };
  };
  const mDare = (t, mask, p) => t.map((q, i) => (mask[i] ? 0 : q / (1 - p)));
  const mMask = (n, p, seed) => { const g = NN.rng(seed); return Array.from({ length: n }, () => g.uniform() < p); };
  const loraCat = (b1, a1, b2, a2, w) => [[w * b1[0] * a1[0] + w * b2[0] * a2[0], w * b1[0] * a1[1] + w * b2[0] * a2[1]], [w * b1[1] * a1[0] + w * b2[1] * a2[0], w * b1[1] * a1[1] + w * b2[1] * a2[1]]];
  const loraLinear = (b1, a1, b2, a2, w) => { const s = Math.sqrt(w), B = [s * b1[0] + s * b2[0], s * b1[1] + s * b2[1]], A = [s * a1[0] + s * a2[0], s * a1[1] + s * a2[1]]; return [[B[0] * A[0], B[0] * A[1]], [B[1] * A[0], B[1] * A[1]]]; };
  VAI.lab('lab-merging', (el) => {
    const { c, r } = kit(el); let st = null, free = { t1: MP.p1.t1.slice(), t2: MP.p1.t2.slice() }, seed = 7, drag = null;
    const data = () => { const p = c('preset').value; if (p === 'free') return { t1: free.t1, t2: free.t2, h1: MP.p1.h1, h2: MP.p1.h2, free: true }; return MP[p]; };
    const merge = (D) => {
      const m = c('metode').value, lam = +c('lam').value, d = +c('dens').value, how = c('sign').dataset.value, p = +c('p').value, n = D.t1.length;
      if (m === 'avg') return { th: D.t1.map((q, i) => (q + D.t2[i]) / 2) };
      if (m === 'ta') return { th: D.t1.map((q, i) => lam * (q + D.t2[i])) };
      if (m === 'fisher') return { th: D.t1.map((q, i) => (D.h1[i] * q + D.h2[i] * D.t2[i]) / (D.h1[i] + D.h2[i])) };
      const t1 = m.startsWith('dare') ? mDare(D.t1, mMask(n, p, seed), p) : D.t1, t2 = m.startsWith('dare') ? mDare(D.t2, mMask(n, p, seed + 101), p) : D.t2;
      if (m === 'dare') return { th: t1.map((q, i) => (q + t2[i]) / 2), d1: t1, d2: t2 };
      const res = mTies([t1, t2], d, how); return Object.assign(res, { d1: t1, d2: t2 });
    };
    const geo = (w) => { const l = 54, rr = 10, rowH = 74, top = 30; return { l, rr, rowH, top, cw: (w - l - rr) / 12 }; };
    const bars = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      if (!st) return;
      const { l, rowH, top, cw } = geo(w), D = st.D, res = st.res, mx = Math.max(1, ...D.t1.map(Math.abs), ...D.t2.map(Math.abs), ...res.th.map(Math.abs));
      Plot.text(ctx, Plot.fitText(ctx, [st.D.free ? 'τ₁, τ₂ (seret batang untuk mengubah) dan θ hasil gabungan · × = konflik tanda' : 'τ₁, τ₂, dan θ hasil gabungan · cyan = positif, oranye = negatif, × = konflik tanda', 'τ₁, τ₂, θ · × = konflik tanda'], w - 12, { size: 12, weight: 650, theme }), 8, 14, { theme, size: 12, weight: 650, color: theme.ink });
      const rows = [['τ₁', D.t1, res.T ? res.T[0] : null], ['τ₂', D.t2, res.T ? res.T[1] : null], ['θ', res.th, null]];
      rows.forEach(([nm, vals, kept], ri) => {
        const y0 = top + ri * rowH + rowH / 2, half = rowH / 2 - 8;
        Plot.text(ctx, nm, 10, y0 + 4, { theme, size: 13, weight: 700, color: ri === 2 ? theme.accent : theme.ink2 });
        ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(l, y0 + 0.5); ctx.lineTo(w - 10, y0 + 0.5); ctx.stroke();
        vals.forEach((q, i) => {
          const x = l + i * cw + cw * 0.18, ww = cw * 0.64, hh = (Math.abs(q) / mx) * half, trimmed = kept && kept[i] === 0 && q !== 0;
          ctx.fillStyle = q >= 0 ? theme.cyan : theme.orange; ctx.globalAlpha = trimmed ? 0.22 : 0.9; ctx.fillRect(x, q >= 0 ? y0 - hh : y0, ww, Math.max(hh, q === 0 ? 0 : 1)); ctx.globalAlpha = 1;
          if (trimmed) { ctx.strokeStyle = q >= 0 ? theme.cyan : theme.orange; ctx.setLineDash([3, 2]); ctx.strokeRect(x + 0.5, (q >= 0 ? y0 - hh : y0) + 0.5, ww - 1, Math.max(1, hh - 1)); ctx.setLineDash([]); }
        });
      });
      for (let i = 0; i < 12; i++) {
        const x = l + i * cw + cw / 2;
        if (D.t1[i] * D.t2[i] < 0) Plot.text(ctx, '×', x, top - 2, { theme, size: 14, weight: 800, align: 'center', color: theme.red });
        Plot.text(ctx, String(i + 1), x, top + 3 * rowH + 12, { theme, size: 10.5, mono: true, align: 'center', color: theme.muted });
      }
    }, { height: 30 + 3 * 74 + 20 });
    const kontur = Plot.mount(r('kontur'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const [i, j] = st.ij, D = st.D, th = st.res.th, xs = [D.t1[i], D.t2[i], th[i], 0], ys = [D.t1[j], D.t2[j], th[j], 0];
      const x0 = Math.min(...xs) - 0.35, x1 = Math.max(...xs) + 0.35, y0 = Math.min(...ys) - 0.35, y1 = Math.max(...ys) + 0.35;
      const a = Plot.area(w, h, { l: 48, r: 10, t: 26, b: 34 });
      Plot.text(ctx, `kontur L₁ (cyan) dan L₂ (oranye) pada θ${i + 1}, θ${j + 1}`, 8, 15, { theme, size: 12, weight: 650, color: theme.ink });
      const { sx, sy } = Plot.axes(ctx, a, { x: [x0, x1], y: [y0, y1], theme, xlabel: `θ${i + 1}`, ylabel: `θ${j + 1}`, xticks: 4, yticks: 4 });
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      [[D.t1, D.h1, theme.cyan], [D.t2, D.h2, theme.orange]].forEach(([t, hh, col]) => { [0.02, 0.08, 0.2].forEach((lv) => { const rx = Math.sqrt((2 * lv) / Math.max(1e-6, hh[i])), ry = Math.sqrt((2 * lv) / Math.max(1e-6, hh[j])); ctx.strokeStyle = col; ctx.globalAlpha = 0.75; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.ellipse(sx(t[i]), sy(t[j]), Math.abs(sx(t[i] + rx) - sx(t[i])), Math.abs(sy(t[j] + ry) - sy(t[j])), 0, 0, Math.PI * 2); ctx.stroke(); ctx.globalAlpha = 1; }); });
      ctx.restore();
      Plot.dot(ctx, sx(0), sy(0), 3.5, theme.muted); Plot.text(ctx, 'base', sx(0) + 5, sy(0) - 5, { theme, size: 10.5, color: theme.muted });
      Plot.dot(ctx, sx(D.t1[i]), sy(D.t1[j]), 4.5, theme.cyan); Plot.text(ctx, 'τ₁', sx(D.t1[i]) + 6, sy(D.t1[j]) + 4, { theme, size: 11, weight: 700, color: theme.cyan });
      Plot.dot(ctx, sx(D.t2[i]), sy(D.t2[j]), 4.5, theme.orange); Plot.text(ctx, 'τ₂', sx(D.t2[i]) + 6, sy(D.t2[j]) + 4, { theme, size: 11, weight: 700, color: theme.orange });
      Plot.dot(ctx, sx(th[i]), sy(th[j]), 6, theme.accent, theme.panel); Plot.text(ctx, 'θ', sx(th[i]) - 12, sy(th[j]) - 6, { theme, size: 12, weight: 800, color: theme.accent });
    }, { height: 260 });
    const compute = () => {
      const D = data(), m = c('metode').value, res = merge(D), [i, j] = c('ij').value.split(',').map(Number);
      showIf(el, 'lam', m === 'ta'); showIf(el, 'dens', m === 'ties' || m === 'dareties'); showIf(el, 'sign', m === 'ties' || m === 'dareties'); showIf(el, 'p', m === 'dare' || m === 'dareties');
      st = { D, res, ij: [i, j] }; bars.redraw(); kontur.redraw();
      const L1 = mLoss(res.th, D.t1, D.h1), L2 = mLoss(res.th, D.t2, D.h2), z = new Array(12).fill(0), conf = D.t1.filter((q, k) => q * D.t2[k] < 0).length;
      r('out').innerHTML = stat(fx(L1, 4), 'L₁(θ) tugas 1', 'cyan') + stat(fx(L2, 4), 'L₂(θ) tugas 2', 'acc') + stat(fx(L1 + L2, 4), 'L₁ + L₂') +
        stat(`${fx(mLoss(z, D.t1, D.h1), 4)} · ${fx(mLoss(z, D.t2, D.h2), 4)}`, 'base θ₀ = 0: L₁ · L₂') + stat(`${fx(mLoss(D.t1, D.t2, D.h2), 4)} · ${fx(mLoss(D.t2, D.t1, D.h1), 4)}`, 'spesialis: L₂(τ₁) · L₁(τ₂)') +
        stat(`${conf} / 12`, 'koordinat konflik tanda') + (res.sign ? stat(res.sign.map((s) => (s > 0 ? '+' : '−')).join(''), 'tanda terpilih') : '');
      const b1 = [1, 0], a1 = [1, 0], b2 = [0, 1], a2 = [0, 1], E = loraCat(b1, a1, b2, a2, 0.5), Lm = loraLinear(b1, a1, b2, a2, 0.5), mat = (M) => `<table><tr><td><code>${fx(M[0][0], 2)}</code></td><td><code>${fx(M[0][1], 2)}</code></td></tr><tr><td><code>${fx(M[1][0], 2)}</code></td><td><code>${fx(M[1][1], 2)}</code></td></tr></table>`;
      r('lora').innerHTML = `<h4>Menggabungkan dua adapter LoRA</h4><p class="small mb0">b₁ = (1, 0)ᵀ, a₁ = (1, 0); b₂ = (0, 1)ᵀ, a₂ = (0, 1); bobot 0,5.</p><table><tr><td><b>eksak / <code>cat</code></b>${mat(E)}</td><td><b><code>linear</code> peft</b>${mat(Lm)}</td></tr></table><p class="small muted mb0">A dan B dijumlah terpisah dengan bobot √0,5 → suku silang b₁a₂ᵀ dan b₂a₁ᵀ muncul.</p>`;
    };
    const hitBar = (e) => { const p = bars.pos(e), { l, rowH, top, cw } = geo(bars.w), ri = Math.floor((p.y - top) / rowH), i = Math.floor((p.x - l) / cw); return ri >= 0 && ri < 2 && i >= 0 && i < 12 ? { ri, i, y0: top + ri * rowH + rowH / 2, half: rowH / 2 - 8 } : null; };
    const setDrag = (e) => { if (!drag) return; const p = bars.pos(e), mx = Math.max(1, ...free.t1.map(Math.abs), ...free.t2.map(Math.abs)); let val = (-(p.y - drag.y0) / drag.half) * mx; val = Math.max(-1, Math.min(1, Math.round(val * 20) / 20)); (drag.ri === 0 ? free.t1 : free.t2)[drag.i] = val; compute(); };
    r('bars').addEventListener('pointerdown', (e) => { if (c('preset').value !== 'free') return; const hb = hitBar(e); if (!hb) return; drag = hb; r('bars').setPointerCapture(e.pointerId); setDrag(e); });
    r('bars').addEventListener('pointermove', (e) => { if (drag) setDrag(e); });
    r('bars').addEventListener('pointerup', () => { drag = null; });
    c('seed').addEventListener('click', () => { seed += 2; compute(); });
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 5 — LoRA belajar, base tetap (training live). MLP 2–32–32–2 tanh (NN.mlp) dilatih pada A lalu dibekukan;
     adapter LoRA: W_eff = W0 + s·B·A ditulis ke layer.W, NN.mlp menghitung ∂L/∂W_eff, lalu
     ∂L/∂B = s·(∂L/∂W)·Aᵀ dan ∂L/∂A = s·Bᵀ·(∂L/∂W) (rumus §s-lora). Bias beku.
     ===================================================================== */
  const REK = {
    r1: { A: [0.9878, 0.918, 0.865, 0.8084, 0.7786, 0.7794, 0.7706, 0.7638, 0.7718, 0.7678, 0.7624, 0.7576, 0.7562], B: [0.8458, 0.8982, 0.9346, 0.9806, 0.985, 0.9914, 0.9918, 0.9914, 0.9908, 0.9956, 0.993, 0.9962, 0.9942] },
    r2: { A: [0.9878, 0.87, 0.8124, 0.758, 0.7434, 0.7302, 0.6988, 0.7392, 0.7166, 0.7386, 0.7372, 0.7212, 0.7318], B: [0.8458, 0.9234, 0.9684, 0.9826, 0.9856, 0.991, 0.9946, 0.9926, 0.99, 0.996, 0.9914, 0.9948, 0.9944] },
    r4: { A: [0.9878, 0.8386, 0.7422, 0.714, 0.7036, 0.6892, 0.6918, 0.695, 0.6932, 0.691, 0.6878, 0.6926, 0.6882], B: [0.8458, 0.934, 0.9724, 0.9744, 0.9844, 0.9884, 0.993, 0.9838, 0.99, 0.9954, 0.99, 0.9948, 0.9902] },
    r8: { A: [0.9878, 0.7434, 0.7464, 0.7304, 0.7266, 0.724, 0.7188, 0.7248, 0.7458, 0.7308, 0.7254, 0.7188, 0.7208], B: [0.8458, 0.9598, 0.9768, 0.9862, 0.9866, 0.9914, 0.988, 0.9866, 0.9888, 0.9872, 0.991, 0.9882, 0.987] },
    r16: { A: [0.9878, 0.7362, 0.6836, 0.6854, 0.6872, 0.6938, 0.7046, 0.746, 0.7564, 0.743, 0.7142, 0.7066, 0.6958], B: [0.8458, 0.9594, 0.9764, 0.985, 0.9792, 0.9832, 0.9902, 0.9862, 0.9894, 0.9852, 0.9928, 0.9886, 0.9878] },
    full: { A: [0.9878, 0.9198, 0.8674, 0.818, 0.7944, 0.772, 0.7618, 0.7524, 0.7518, 0.7424, 0.7392, 0.7318, 0.7278], B: [0.8458, 0.9314, 0.9688, 0.9838, 0.9924, 0.9902, 0.9928, 0.9842, 0.9942, 0.9948, 0.9948, 0.9942, 0.9936] },
    mix: { A: [0.9878, 0.966, 0.982, 0.9712, 0.9822, 0.9762, 0.9822, 0.9752, 0.9688, 0.9714, 0.96, 0.9704, 0.9844], B: [0.8458, 0.9254, 0.9548, 0.9764, 0.9744, 0.9776, 0.9838, 0.9772, 0.9888, 0.9936, 0.983, 0.9884, 0.9846] },
  };
  const LIVE_MODES = [['r1', 1, 'LoRA r1'], ['r2', 2, 'LoRA r2'], ['r4', 4, 'LoRA r4'], ['r8', 8, 'LoRA r8'], ['r16', 16, 'LoRA r16'], ['full', 0, 'full']];
  const modeColor = (t, k) => ({ r1: t.cyan, r2: t.violet, r4: t.yellow, r8: t.orange, r16: t.accent, full: t.ink2, mix: t.green })[k];
  function liveData(task, n, g) {
    const X = new Float32Array(2 * n), y = new Int32Array(n);
    for (let i = 0; i < n; i++) { const x1 = task === 'A' ? -3 + 2.5 * g.uniform() : 0.5 + 2.5 * g.uniform(), x2 = -2 + 4 * g.uniform(); X[2 * i] = x1; X[2 * i + 1] = x2; y[i] = task === 'A' ? (x2 > Math.sin(2 * x1) ? 1 : 0) : x2 > 1 - 0.6 * x1 ? 1 : 0; }
    return { X, y, n };
  }
  /** forward cepat tanpa alokasi buffer NN (untuk evaluasi dan peta) → logit selisih (kelas 1 − kelas 0) */
  const FL_A = new Float64Array(64), FL_B = new Float64Array(64);
  function fastLogit(net, x1, x2) {
    let a = FL_A, b = FL_B; a[0] = x1; a[1] = x2;
    const Ls = net.layers;
    for (let l = 0; l < Ls.length; l++) {
      const Y = Ls[l], W = Y.W, bb = Y.b, I = Y.i, O = Y.o, last = l === Ls.length - 1;
      for (let p = 0; p < O; p++) { let s = bb[p]; const off = p * I; for (let q = 0; q < I; q++) s += W[off + q] * a[q]; b[p] = last ? s : Math.tanh(s); }
      const t = a; a = b; b = t;
    }
    return a[1] - a[0];
  }
  const liveAcc = (net, D) => { let ok = 0; for (let i = 0; i < D.n; i++) if ((fastLogit(net, D.X[2 * i], D.X[2 * i + 1]) > 0 ? 1 : 0) === D.y[i]) ok++; return ok / D.n; };
  /** ∂L/∂B = s·G·Aᵀ (o×r) dan ∂L/∂A = s·Bᵀ·G (r×i) dari gradien bobot efektif G (o×i, baris-utama) */
  function loraProject(G, A, B, s, o, i, r, gA, gB) {
    for (let p = 0; p < o; p++) for (let k = 0; k < r; k++) { let acc = 0; for (let q = 0; q < i; q++) acc += G[p * i + q] * A[k * i + q]; gB[p * r + k] = s * acc; }
    for (let k = 0; k < r; k++) for (let q = 0; q < i; q++) { let acc = 0; for (let p = 0; p < o; p++) acc += B[p * r + k] * G[p * i + q]; gA[k * i + q] = s * acc; }
  }
  function loraAttach(net, r, alpha, g) {
    const s = alpha / r, ad = net.layers.map((Y) => { const A = new Float32Array(r * Y.i), bd = 1 / Math.sqrt(Y.i); for (let k = 0; k < A.length; k++) A[k] = (2 * g.uniform() - 1) * bd; const B = new Float32Array(Y.o * r); return { Y, W0: Float32Array.from(Y.W), A, B, gA: new Float32Array(A.length), gB: new Float32Array(B.length), mA: new Float32Array(A.length), vA: new Float32Array(A.length), mB: new Float32Array(B.length), vB: new Float32Array(B.length) }; });
    return { s, r, ad, t: 0, n: ad.reduce((acc, q) => acc + q.A.length + q.B.length, 0) };
  }
  function loraSync(L) { L.ad.forEach(({ Y, W0, A, B }) => { const o = Y.o, i = Y.i, r = L.r; for (let p = 0; p < o; p++) for (let q = 0; q < i; q++) { let acc = 0; for (let k = 0; k < r; k++) acc += B[p * r + k] * A[k * i + q]; Y.W[p * i + q] = W0[p * i + q] + L.s * acc; } }); }
  function loraAdam(L, lr) {
    L.t++; const b1 = 0.9, b2 = 0.999, eps = 1e-8, c1 = 1 - b1 ** L.t, c2 = 1 - b2 ** L.t;
    const up = (P, G, M, V) => { for (let k = 0; k < P.length; k++) { M[k] = b1 * M[k] + (1 - b1) * G[k]; V[k] = b2 * V[k] + (1 - b2) * G[k] * G[k]; P[k] -= (lr * (M[k] / c1)) / (Math.sqrt(V[k] / c2) + eps); } };
    L.ad.forEach((a) => loraProject(a.Y.gW, a.A, a.B, L.s, a.Y.o, a.Y.i, L.r, a.gA, a.gB));   // semua gradien dulu, baru update
    L.ad.forEach((a) => { up(a.A, a.gA, a.mA, a.vA); up(a.B, a.gB, a.mB, a.vB); });
    loraSync(L);
  }
  /** satu sesi lab: data + base terlatih pada A untuk satu seed */
  function liveSession(seed) {
    const g = NN.rng(1000 + seed);
    return { seed, g, XA: liveData('A', 2000, g), XB: liveData('B', 2000, g), TA: liveData('A', 1000, g), TB: liveData('B', 1000, g), base: NN.mlp([2, 32, 32, 2], { act: 'tanh', init: 'torch', seed }), preStep: 0 };
  }
  function liveBatch(S, g, mixPct, Xb, yb) {
    const nb = Math.round(128 * (1 - mixPct / 100)); let j = 0;
    const take = (D, n) => { for (let k = 0; k < n; k++, j++) { const i = Math.floor(g.uniform() * D.n); Xb[2 * j] = D.X[2 * i]; Xb[2 * j + 1] = D.X[2 * i + 1]; yb[j] = D.y[i]; } };
    take(S.XB, nb); take(S.XA, 128 - nb);
  }
  function livePretrain(S, steps) {
    const Xb = new Float32Array(256), yb = new Int32Array(128);
    for (let k = 0; k < steps && S.preStep < 1500; k++, S.preStep++) { for (let j = 0; j < 128; j++) { const i = Math.floor(S.g.uniform() * 2000); Xb[2 * j] = S.XA.X[2 * i]; Xb[2 * j + 1] = S.XA.X[2 * i + 1]; yb[j] = S.XA.y[i]; } S.base.zero(); const Y = S.base.forward(Xb, 128), l = NN.xent(Y, yb, 2); S.base.backward(l.grad); S.base.adam({ lr: 0.01 }); }
    if (S.preStep >= 1500 && S.accA0 == null) { S.accA0 = liveAcc(S.base, S.TA); S.accB0 = liveAcc(S.base, S.TB); }
    return S.preStep >= 1500;
  }
  function liveRun(S, key, rank, opt) {
    const net = S.base.clone(), L = rank ? loraAttach(net, rank, 2 * rank, NN.rng(S.seed * 31 + rank)) : null;
    return { key, rank, net, L, g: NN.rng(S.seed * 7919 + (rank || 99) * 31 + opt.mix), step: 0, n: L ? L.n : net.nParams, curve: [[0, S.accA0, S.accB0]], opt, Xb: new Float32Array(256), yb: new Int32Array(128), dead: false };
  }
  function liveStep(S, R) {
    liveBatch(S, R.g, R.opt.mix, R.Xb, R.yb); R.net.zero(); const Y = R.net.forward(R.Xb, 128), l = NN.xent(Y, R.yb, 2);
    if (!Number.isFinite(l.loss)) { R.dead = true; return; }
    R.net.backward(l.grad); if (R.L) loraAdam(R.L, R.opt.lr); else R.net.adam({ lr: R.opt.lr });
    R.step++; if (R.step % 25 === 0) R.curve.push([R.step, liveAcc(R.net, S.TA), liveAcc(R.net, S.TB)]);
  }
  VAI.lab('lab-lora-live', (el) => {
    const { c, r } = kit(el); let seed = 1, S = null, runs = [], running = false, visible = true, phase = 'idle', t0 = 0;
    const sel = () => LIVE_MODES.filter(([k]) => c('m_' + k).checked);
    const opts = () => ({ mix: +c('mix').dataset.value, lr: +c('lr').value, steps: +c('steps').value });
    const chart = (key) => Plot.mount(r(key), ({ ctx, w, h, theme }) => {
      const steps = opts().steps, isA = key === 'accA', items = sel().map(([k, , lab]) => ({ label: lab, color: modeColor(theme, k) })).concat([{ label: 'r4 + 20% A (rekaman)', color: theme.green, dash: [5, 4] }]);
      const lr = Plot.legendRows(ctx, items, w - 56, theme).length, a = Plot.area(w, h, { l: 44, r: 10, t: 30 + 16 * lr, b: 36 });
      Plot.text(ctx, isA ? 'akurasi tugas A (lama)' : 'akurasi tugas B (baru)', 8, 15, { theme, size: 12.5, weight: 700, color: theme.ink });
      Plot.legendWrap(ctx, items, a.x0, 34, w - 56, theme);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, steps], y: [0.5, 1], theme, xlabel: 'langkah adaptasi', yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1] });
      const xs = REK.r1.A.map((_, i) => i * 25);
      sel().forEach(([k]) => Plot.line(ctx, xs, REK[k][isA ? 'A' : 'B'], sx, sy, { color: modeColor(theme, k), width: 1.3, dash: [5, 4], alpha: 0.8, clip: a }));
      Plot.line(ctx, xs, REK.mix[isA ? 'A' : 'B'], sx, sy, { color: theme.green, width: 1.6, dash: [5, 4], clip: a });
      runs.forEach((R) => Plot.line(ctx, R.curve.map((q) => q[0]), R.curve.map((q) => q[isA ? 1 : 2]), sx, sy, { color: modeColor(theme, R.key), width: 2.4, clip: a }));
    }, { height: 280 });
    const chB = chart('accB'), chA = chart('accA');
    const peta = Plot.mount(r('peta'), ({ ctx, w, h, theme }) => {
      const a = Plot.area(w, h, { l: 34, r: 10, t: 26, b: 28 }), choice = c('peta').value, R = runs.find((q) => q.key === choice), net = R ? R.net : S && S.preStep >= 1500 ? S.base : null;
      Plot.text(ctx, Plot.fitText(ctx, [net ? `peta keputusan: ${R ? R.key + ' sesudah adaptasi' : 'base sesudah dilatih pada A'} · garis tebal = batas sebenarnya` : 'data uji dan batas sebenarnya (garis tebal) · klik Latih untuk melatih base', 'peta keputusan'], w - 12, { size: 12, weight: 650, theme }), 8, 15, { theme, size: 12, weight: 650, color: theme.ink });
      const { sx, sy } = Plot.axes(ctx, a, { x: [-3.2, 3.2], y: [-2.2, 2.2], theme, xticks: 7, yticks: 5 });
      if (net) Plot.field(ctx, a, (x, y) => 1 / (1 + Math.exp(-fastLogit(net, x, y))), { x: [-3.2, 3.2], y: [-2.2, 2.2], res: 72, cmap: 'diverge', vmin: 0, vmax: 1, alpha: 0.5 });
      const D = S || liveSession(seed), pts = (T) => { for (let i = 0; i < 260; i++) Plot.dot(ctx, sx(T.X[2 * i]), sy(T.X[2 * i + 1]), 2.1, T.y[i] ? theme.red : theme.cyan); };
      pts(D.TA); pts(D.TB);
      ctx.save(); ctx.strokeStyle = theme.dark ? '#ffffff' : '#111111'; ctx.lineWidth = 2; ctx.beginPath(); for (let x = -3; x <= -0.5; x += 0.02) { const px = sx(x), py = sy(Math.sin(2 * x)); x === -3 ? ctx.moveTo(px, py) : ctx.lineTo(px, py); } ctx.stroke();
      ctx.beginPath(); ctx.moveTo(sx(0.5), sy(1 - 0.3)); ctx.lineTo(sx(3), sy(1 - 1.8)); ctx.stroke(); ctx.restore();
      Plot.text(ctx, 'tugas A', sx(-1.75), a.y0 + 12, { theme, size: 11, weight: 700, align: 'center', color: theme.ink2 }); Plot.text(ctx, 'tugas B', sx(1.75), a.y0 + 12, { theme, size: 11, weight: 700, align: 'center', color: theme.ink2 });
    }, { height: 260 });
    const redraw = (withMap = true) => { chB.redraw(); chA.redraw(); if (withMap) peta.redraw(); };
    const readout = () => {
      if (!S || S.accA0 == null) { r('out').innerHTML = stat('belum dilatih', 'klik Latih', 'acc') + stat('0,988 · 0,846', 'rekaman base: acc A · acc B') + stat('0,984', 'rekaman r4 + 20% A: acc A @300'); return; }
      r('out').innerHTML = stat(`${fx(S.accA0, 3)} · ${fx(S.accB0, 3)}`, `base seed ${seed}: acc A · acc B`, 'acc') + runs.map((R) => { const lst = R.curve[R.curve.length - 1], q25 = R.curve.find((q) => q[0] === 25); return stat(`B ${fx(lst[2], 3)} · A ${fx(lst[1], 3)}`, `${R.key} @${lst[0]} · ${nf(R.n)} param` + (q25 && lst[0] > 25 ? ` · @25: B ${fx(q25[2], 3)} · A ${fx(q25[1], 3)}` : '')); }).join('') + (phase === 'done' ? stat(fx((performance.now() - t0) / 1000, 1) + ' s', 'waktu (browser ini)', 'cyan') : '');
    };
    const reset = (newSeed) => { running = false; phase = 'idle'; c('run').textContent = 'Latih'; if (newSeed) { seed++; S = null; } runs = []; r('warn').textContent = ''; const ps = c('peta'); ps.length = 1; readout(); redraw(); };
    const loop = () => {
      if (!running || !visible) return;
      const o = opts(), until = performance.now() + 14;
      if (phase === 'pre') { while (performance.now() < until) if (livePretrain(S, 60)) { phase = 'adapt'; runs = sel().map(([k, rank]) => liveRun(S, k, rank, o)); peta.redraw(); break; } r('out').innerHTML = stat(`${nf(S.preStep)} / 1.500`, 'pretraining base pada tugas A', 'acc'); }
      else if (phase === 'adapt') {
        while (performance.now() < until && runs.some((R) => R.step < o.steps && !R.dead)) runs.forEach((R) => { if (R.step < o.steps && !R.dead) liveStep(S, R); });
        if (runs.some((R) => R.dead)) r('warn').textContent = 'Loss menjadi NaN pada sebagian mode (learning rate terlalu besar); training mode itu dihentikan.';
        readout(); redraw(false);
        if (runs.every((R) => R.step >= o.steps || R.dead)) { phase = 'done'; running = false; c('run').textContent = 'Latih lagi'; const ps = c('peta'); ps.length = 1; runs.forEach((R) => ps.appendChild(new Option(`${R.key} sesudah adaptasi`, R.key))); ps.value = runs.find((R) => R.key === 'r16') ? 'r16' : runs.length ? runs[runs.length - 1].key : 'base'; readout(); redraw(); return; }
      }
      requestAnimationFrame(loop);
    };
    c('run').addEventListener('click', () => {
      if (running) { running = false; c('run').textContent = 'Lanjutkan'; return; }
      if (phase === 'idle' || phase === 'done') { if (!sel().length) { VAI.toast('Pilih minimal satu mode.'); return; } if (!S) S = liveSession(seed); runs = []; r('warn').textContent = ''; t0 = performance.now(); phase = S.preStep >= 1500 ? 'adapt' : 'pre'; if (phase === 'adapt') runs = sel().map(([k, rank]) => liveRun(S, k, rank, opts())); }
      running = true; c('run').textContent = 'Jeda'; requestAnimationFrame(loop);
    });
    c('reseed').addEventListener('click', () => reset(true));
    el.addEventListener('change', (e) => { if (e.target === c('peta')) { peta.redraw(); return; } if (e.target.closest('.btn-row')) return; reset(false); });
    el.addEventListener('input', (e) => { if (e.target === c('steps')) reset(false); });
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) requestAnimationFrame(loop); }).observe(el);
    readout(); redraw();
  });

  /* ---------- selftest (QA): nilai acuan dari riset R23 §7 / sidecar / skrip Python, bukan dari kode lab ini ---------- */
  (VAI.m23 = VAI.m23 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Number.isFinite(+got) && Math.abs(got - exp) <= tol });
    const out = [];
    // lab-delta-w-3d: tv_delta_w_3d
    const I = W3.I, A1 = [[1, 0, 0]], B1 = [[0], [1], [0]], A2 = [[1, 0, 0], [0, 0, 1]], B2 = [[0, 0.5], [1, 0], [0, 0]];
    const y = (A, B, al, x) => loraApply3(I, A, B, al, x).y;
    out.push(row('lab-delta-w-3d', 'r1 α1: x=(1,0,0) → y₂ = 1', y(A1, B1, 1, [1, 0, 0])[1], 1, 1e-12));
    out.push(row('lab-delta-w-3d', 'r1 α1: x=(0,1,0) ∈ null(A) → |Δ| = 0', nrm3(loraApply3(I, A1, B1, 1, [0, 1, 0]).dy), 0, 1e-12));
    out.push(row('lab-delta-w-3d', 'r1 α1: x=(1,2,3) → y₂ = 3', y(A1, B1, 1, [1, 2, 3])[1], 3, 1e-12));
    out.push(row('lab-delta-w-3d', 'r1 α2: x=(1,2,3) → y₂ = 4', y(A1, B1, 2, [1, 2, 3])[1], 4, 1e-12));
    out.push(row('lab-delta-w-3d', 'r2 α2: x=(0,0,1) → y₁ = 0,5', y(A2, B2, 2, [0, 0, 1])[0], 0.5, 1e-12));
    out.push(row('lab-delta-w-3d', 'r2 α2: x=(1,2,3) → y₁ = 2,5 (Δ = 1,5)', y(A2, B2, 2, [1, 2, 3])[0], 2.5, 1e-12));
    // lab-lora-rank: aset delta-finetune (numpy) dan SVD 260K di browser
    const DF = VAI.assets['delta-finetune'], sq = spekStats(DF.spektrum['L0.q_proj'].d), sd = spekStats(DF.spektrum['L15.down_proj'].d), sv = spekStats(DF.spektrum['L0.v_proj'].d);
    out.push(row('lab-lora-rank', 'L0.q_proj r₉₀ = 37 (dari σ)', sq.r90, 37, 1), row('lab-lora-rank', 'L0.q_proj galat rank-16 = 0,458', sq.err(16), 0.4577, 0.002), row('lab-lora-rank', 'L0.q_proj galat rank-64 = 0,234', sq.err(64), 0.2341, 0.002));
    out.push(row('lab-lora-rank', 'L0.q_proj r₅₀ = 5', sq.r50, 5, 0), row('lab-lora-rank', 'L0.q_proj acak galat rank-16 = 0,949', spekStats(DF.spektrum['L0.q_proj'].g).err(16), 0.9486, 0.002));
    out.push(row('lab-lora-rank', 'L15.down_proj r₉₀ = 349', sd.r90, 349, 1), row('lab-lora-rank', 'L15.down_proj galat rank-16 = 0,936', sd.err(16), 0.9358, 0.002), row('lab-lora-rank', 'L0.v_proj r₉₀ = 22, galat rank-16 0,360', sv.err(16), 0.3604, 0.002));
    const F = (k) => DF.fungsional.find((q) => q.rank === k);
    out.push(row('lab-lora-rank', 'fungsional rank 16: KL 0,3711', F(16).kl, 0.3711, 1e-4), row('lab-lora-rank', 'fungsional rank 64: KL 0,1495', F(64).kl, 0.1495, 1e-4), row('lab-lora-rank', 'base murni KL 1,1262', F('base_murni').kl, 1.1262, 1e-4));
    const q260 = spek260('wq'), s260 = spekStats(q260.w), w1 = spekStats(spek260('w1').w);
    out.push(row('lab-lora-rank', '260K wq L0 σ₁ = 10,8 (SVD Jacobi)', q260.w[0], 10.8, 0.01), row('lab-lora-rank', '260K wq L0 σ₂ = 4,638', q260.w[1], 4.638, 0.003), row('lab-lora-rank', '260K wq L0 r₉₀ = 14', s260.r90, 14, 0), row('lab-lora-rank', '260K wq L0 galat rank-8 = 0,414', s260.err(8), 0.414, 0.005), row('lab-lora-rank', '260K w1 L0 r₉₀ = 43', w1.r90, 43, 0));
    // lab-memori-peft: vektor uji 1–6 (adapter fp32, AdamW, DQ, tanpa aktivasi)
    const base = { r: 16, target: 'all', ad: 4, opt: 'adamw', dq: true, act: false };
    const mL = memPeft(PRE.llama8, base), m65 = memPeft(PRE.l65, Object.assign({}, base, { r: 64 })), mS = memPeft(PRE.smol, Object.assign({}, base, { r: 8, target: 'qv' }));
    out.push(row('lab-memori-peft', 'Llama-3.1-8B full = 119,66 GiB', mL.full.total / GiB, 119.66, 0.005), row('lab-memori-peft', 'Llama-3.1-8B LoRA r16 = 15,58 GiB', mL.lora.total / GiB, 15.5825, 0.005), row('lab-memori-peft', 'Llama-3.1-8B QLoRA r16 = 5,94 GiB (bobot 5,47)', mL.qlora.total / GiB, 5.9357, 0.005));
    out.push(row('lab-memori-peft', 'Llama-3.1-8B LoRA r16 terlatih = 41.943.040', mL.nLora, 41943040, 0), row('lab-memori-peft', 'LLaMA-65B QLoRA r64 = 44,01 GiB', m65.qlora.total / GiB, 44.0068, 0.005), row('lab-memori-peft', 'LLaMA-65B full = 972,83 GiB', m65.full.total / GiB, 972.832, 0.005));
    out.push(row('lab-memori-peft', 'SmolLM2 LoRA r8 q,v terlatih = 460.800', mS.nLora, 460800, 0));
    const ma = memPeft(PRE.llama8, Object.assign({}, base, { act: true, s: 2048, b: 1, ckpt: false })), mc = memPeft(PRE.llama8, Object.assign({}, base, { act: true, s: 2048, b: 1, ckpt: true }));
    out.push(row('lab-memori-peft', 'aktivasi 8B s2048 b1 tanpa ckpt = 8 + 0,98 GiB', ma.act / GiB, 8 + 1050673152 / GiB, 1e-6), row('lab-memori-peft', 'aktivasi 8B dengan ckpt = 0,75 + 0,98 GiB', mc.act / GiB, 0.75 + 1050673152 / GiB, 1e-6));
    // lab-merging: tv_merging
    const P1 = MP.p1, L12 = (th, D) => [mLoss(th, D.t1, D.h1), mLoss(th, D.t2, D.h2)];
    const avg = P1.t1.map((q, i) => (q + P1.t2[i]) / 2), ties05 = mTies([P1.t1, P1.t2], 0.5), fis = P1.t1.map((q, i) => (P1.h1[i] * q + P1.h2[i] * P1.t2[i]) / (P1.h1[i] + P1.h2[i]));
    const m1 = [false, false, false, true, true, false, true, false, false, true, true, true], m2 = [true, true, false, false, false, false, false, false, true, true, false, true];
    const dare = mDare(P1.t1, m1, 0.5).map((q, i) => (q + mDare(P1.t2, m2, 0.5)[i]) / 2);
    out.push(row('lab-merging', 'preset 1 rata-rata L₁ = 0,6288', L12(avg, P1)[0], 0.62878, 1e-4), row('lab-merging', 'preset 1 rata-rata L₂ = 0,5635', L12(avg, P1)[1], 0.56353, 1e-4));
    out.push(row('lab-merging', 'preset 1 TA λ=0,6 L₂ = 0,5272', L12(P1.t1.map((q, i) => 0.6 * (q + P1.t2[i])), P1)[1], 0.52724, 1e-4), row('lab-merging', 'preset 1 TIES d0,5 L₁ = 0,1024 (seri disimpan)', L12(ties05.th, P1)[0], 0.10238, 1e-4), row('lab-merging', 'preset 1 TIES d0,5 L₂ = 1,5164', L12(ties05.th, P1)[1], 1.5164, 1e-4));
    out.push(row('lab-merging', 'preset 1 Fisher L₁ = 0,4214', L12(fis, P1)[0], 0.42144, 1e-4), row('lab-merging', 'preset 1 DARE p0,5 (mask sidecar) L₁ = 0,8247', L12(dare, P1)[0], 0.8247, 1e-4));
    out.push(row('lab-merging', 'preset 1 tanda TIES = +−++−−+−++++', ties05.sign.map((s) => (s > 0 ? '+' : '−')).join('') === '+−++−−+−++++' ? 1 : 0, 1, 0), row('lab-merging', 'preset 1 konflik tanda = 7', P1.t1.filter((q, i) => q * P1.t2[i] < 0).length, 7, 0));
    const P4 = MP.p4, t403 = mTies([P4.t1, P4.t2], 0.3).th, P3 = MP.p3, t305 = mTies([P3.t1, P3.t2], 0.5).th;
    out.push(row('lab-merging', 'preset 4 TIES d0,3 L₁ = 0,04874', L12(t403, P4)[0], 0.04874, 1e-4), row('lab-merging', 'preset 4 rata-rata L₁ = 1,18449', L12(P4.t1.map((q, i) => (q + P4.t2[i]) / 2), P4)[0], 1.18449, 1e-4), row('lab-merging', 'preset 3 TIES d0,5 L₂ = 3,1147', L12(t305, P3)[1], 3.11472, 1e-3));
    const Lm = loraLinear([1, 0], [1, 0], [0, 1], [0, 1], 0.5), Ec = loraCat([1, 0], [1, 0], [0, 1], [0, 1], 0.5);
    out.push(row('lab-merging', 'LoRA 2×2 linear: suku silang = 0,5', Lm[0][1], 0.5, 1e-12), row('lab-merging', 'LoRA 2×2 eksak (cat): suku silang = 0', Ec[0][1], 0, 1e-12));
    // lab-lora-live: tv_lora_layer lewat jalur proyeksi gradien yang sama dengan training
    const W0 = [[1, 2], [0, -1], [0.5, 0.5]], x = [1, 3], tgt = [1, 0, 0], s = 2, Av = new Float32Array([0.1, -0.2]), Bv = new Float32Array(3);
    const fwd = (B) => W0.map((rw, p) => rw[0] * x[0] + rw[1] * x[1] + s * B[p] * (Av[0] * x[0] + Av[1] * x[1]));
    const gradW = (yv) => { const gv = yv.map((q, p) => q - tgt[p]); return Float32Array.from([0, 1, 2].flatMap((p) => [gv[p] * x[0], gv[p] * x[1]])); };
    let y0 = fwd(Bv), gA = new Float32Array(2), gB = new Float32Array(3);
    loraProject(gradW(y0), Av, Bv, s, 3, 2, 1, gA, gB);
    out.push(row('lab-lora-live', 'y₀ = W₀x = (7, −3, 2): y₀[0]', y0[0], 7, 1e-6), row('lab-lora-live', '∂L/∂B = (−6, 3, −2): [0]', gB[0], -6, 1e-5), row('lab-lora-live', '∂L/∂A = 0 saat B = 0 (maks |·|)', Math.max(Math.abs(gA[0]), Math.abs(gA[1])), 0, 0));
    for (let p = 0; p < 3; p++) Bv[p] -= 0.1 * gB[p];
    const y1 = fwd(Bv), loss1 = 0.5 * y1.reduce((acc, q, p) => acc + (q - tgt[p]) ** 2, 0); loraProject(gradW(y1), Av, Bv, s, 3, 2, 1, gA, gB);
    out.push(row('lab-lora-live', 'setelah SGD lr 0,1: loss = 19,845', loss1, 19.845, 1e-4), row('lab-lora-live', 'langkah 2: ∂L/∂A = (8,82; 26,46): [1]', gA[1], 26.46, 1e-3));
    const S = liveSession(1), net = S.base.clone();
    out.push(row('lab-lora-live', 'parameter LoRA r1 = 132', loraAttach(net, 1, 2, NN.rng(1)).n, 132, 0), row('lab-lora-live', 'parameter LoRA r16 = 2.112', loraAttach(net, 16, 32, NN.rng(1)).n, 2112, 0), row('lab-lora-live', 'parameter full = 1.218', net.nParams, 1218, 0));
    livePretrain(S, 1500);
    const run = (k, rank, mix) => { const R = liveRun(S, k, rank, { mix, lr: 0.01 }); for (let i = 0; i < 300; i++) liveStep(S, R); return R.curve[R.curve.length - 1]; };
    const e1 = run('r1', 1, 0), e16 = run('r16', 16, 0), emx = run('r4', 4, 20);
    out.push(row('lab-lora-live', 'base acc A ≈ 0,988 (±0,1)', S.accA0, 0.988, 0.1), row('lab-lora-live', 'r1 acc B @300 ≈ 0,994 (±0,1)', e1[2], 0.994, 0.1), row('lab-lora-live', 'r4 + 20% A: acc A @300 ≈ 0,984 (±0,1)', emx[1], 0.984, 0.1));
    out.push(row('lab-lora-live', 'r16 tanpa campuran lupa: acc A turun > 0,1 dari base', S.accA0 - e16[1] > 0.1 ? 1 : 0, 1, 0));
    return out;
  };
})();
