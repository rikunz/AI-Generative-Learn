/* =========================================================================
   M18 · Attention untuk Konteks Sejuta Token — lab interaktif + VAI.m18.selftest
   Semua angka dihitung di browser (rumus R18 §2.7, §7), kecuali kurva peluang kena lab indexer (praterhitung oleh
   code/sparse_attention_mini.py, 100 seed) dan data pola layer (config.json resmi: sidecar riset + aset konfig-model).
   RNG: VEC.rng(seed) = project/llm_mini/rng.py (mulberry32 + Box–Muller dengan spare), jadi vektor uji Python cocok.
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const idn = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 });
  const fx = (v, d) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const sci = (v, d = 2) => { if (v == null || !isFinite(v)) return '—'; if (v === 0) return '0'; let e = Math.floor(Math.log10(Math.abs(v))), m = v / 10 ** e; if (+m.toFixed(d) >= 10) { m /= 10; e += 1; } return `${fx(m, d)}·10${String(e).split('').map((c) => SUP[c]).join('')}`; };
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const segVal = (seg) => seg.dataset.value || (seg.querySelector('button.on') || seg.querySelector('button')).dataset.value;
  const setSeg = (seg, val) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === String(val); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = String(val); };
  const showCtrl = (node, on) => { const c = node.closest('.ctrl') || node; c.style.display = on ? '' : 'none'; };
  const GIB = 2 ** 30;
  const fmtT = (T) => (T >= 1048576 ? (T / 1048576) + 'M' : T >= 1024 ? (T / 1024) + 'K' : String(T));
  const pct = (x, d = 1) => fx(100 * x, d) + '%';

  /* =====================================================================
     Rumus jumlah pasangan per skema (R18 §7.1; posisi query i berbasis 1). Dipakai lab 3D, hero, dan selftest.
     ===================================================================== */
  const floorSum = (n, m) => { if (n <= 0) return 0; const q = Math.floor(n / m), r = n % m; return m * (q - 1) * q / 2 + q * (r + 1); }; // Σ_{i=1..n} floor(i/m)
  const sumMinW = (T, W) => (T <= W ? T * (T + 1) / 2 : W * (W + 1) / 2 + (T - W) * W);                                   // Σ min(i, W)
  const PAIRS = {
    penuh: (T) => T * (T + 1) / 2,
    jendela: (T, p) => sumMinW(T, p.W),
    topk: (T, p) => { const B = p.B, k = p.k; let s = 0; const nb = Math.ceil(T / B); for (let b = 0; b < nb; b++) { const cnt = Math.min(B, T - b * B); s += cnt * (cnt + 1) / 2 + cnt * B * Math.min(k - 1, b); } return s; },
    hca: (T, p) => floorSum(T, p.m) + sumMinW(T, p.W),
    csa: (T, p) => { const lim = p.kc * p.m - 1; return floorSum(Math.min(T, lim), p.m) + p.kc * Math.max(0, T - lim) + sumMinW(T, p.W); },
  };
  const PERQ = {   // entri yang dilihat SATU query di posisi T (decode)
    penuh: (T) => T, jendela: (T, p) => Math.min(T, p.W), topk: (T, p) => Math.min(T, p.B * p.k),
    hca: (T, p) => Math.floor(T / p.m) + Math.min(T, p.W), csa: (T, p) => Math.min(Math.floor(T / p.m), p.kc) + Math.min(T, p.W),
  };
  const REAL = { W: 128, B: 128, k: 16, m: 4, kc: 1024 };          // parameter nyata (DeepSeek-V4, MiniMax-M3); HCA memakai m′ = 128
  const realParams = (sch) => (sch === 'hca' ? Object.assign({}, REAL, { m: 128 }) : REAL);
  const SCH = [['penuh', 'penuh'], ['jendela', 'jendela'], ['topk', 'top-k blok'], ['hca', 'terkompresi'], ['csa', 'terkompresi + top-k']];

  /* =====================================================================
     HERO — entri yang dilihat satu query per layer vs panjang konteks (log–log), dihitung dengan PERQ
     ===================================================================== */
  VAI.lab('hero-m18', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Jumlah entri yang dilihat satu query per layer terhadap panjang konteks: attention penuh, jendela 128, top-k 2.048, CSA, HCA; layer linear tidak menyimpan token');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'dihitung dari rumus · parameter config resmi'; el.appendChild(cap);
    const ctx = cv.getContext('2d');
    const LINES = [['penuh', 'penuh (T)', '--violet'], ['hca', 'HCA (T/128 + 128)', '--red'], ['topk', 'top-k 2.048 (DSA, MSA)', '--green'], ['csa', 'CSA (1.024 + 128)', '--orange'], ['jendela', 'jendela 128', '--cyan']];
    let w = 300, h = 300, u = 20;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const theme = Plot.theme(), narrow = w < 420; ctx.clearRect(0, 0, w, h);
      const T = Math.round(2 ** u);
      Plot.text(ctx, Plot.fitText(ctx, ['Entri yang dilihat satu query per layer', 'Entri dilihat per query'], w - 20, { size: 13, weight: 700, theme }), 12, 22, { theme, size: 13, weight: 700, color: theme.ink });
      const items = LINES.map(([, lab, c]) => ({ label: narrow ? lab.split(' (')[0] : lab, color: VAI.css(c) || theme.accent }));
      const rows = Plot.legendRows(ctx, items, w - 24, theme).length;
      Plot.legendWrap(ctx, items, 12, 42, w - 24, theme);
      const yS = 42 + 16 * rows + 4, a = Plot.area(w, h, { l: narrow ? 46 : 54, r: 14, t: yS + 22, b: 72 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1024, 1048576], y: [64, 2e6], xlog: true, ylog: true, theme, xticks: [1024, 8192, 65536, 1048576], yticks: [100, 1000, 10000, 100000, 1000000], xfmt: fmtT, yfmt: (v) => Plot.fmt(v), xlabel: 'panjang konteks T (token)' });
      const xs = []; for (let e = 10; e <= 20.0001; e += 0.05) xs.push(2 ** e);
      LINES.forEach(([s, , c]) => { const p = realParams(s); Plot.line(ctx, xs, xs.map((t) => PERQ[s](Math.floor(t), p)), sx, sy, { color: VAI.css(c) || theme.accent, width: s === 'penuh' ? 2.6 : 2, dash: s === 'penuh' ? [6, 4] : null, clip: a }); });
      const X = sx(T); ctx.save(); ctx.strokeStyle = theme.line2; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(X, a.y0); ctx.lineTo(X, a.y1); ctx.stroke(); ctx.restore();
      LINES.forEach(([s, , c]) => Plot.dot(ctx, X, sy(PERQ[s](T, realParams(s))), 4, VAI.css(c) || theme.accent, theme.bg));
      const v = (s) => idn(PERQ[s](T, realParams(s)), 0);
      Plot.text(ctx, Plot.fitText(ctx, [`T = ${idn(T, 0)}: penuh ${v('penuh')} · CSA ${v('csa')} · HCA ${v('hca')} · linear: 0 token, state tetap`, `T ${fmtT(T)}: penuh ${v('penuh')} · CSA ${v('csa')} · linear 0`, `T ${fmtT(T)} · penuh ${v('penuh')}`], w - 24, { size: 12, weight: 650, theme }), 12, yS + 10, { theme, size: 12, weight: 650, color: theme.ink2 });
    };
    const fromX = (e) => { const r = cv.getBoundingClientRect(), a = Plot.area(w, h, { l: w < 420 ? 46 : 54, r: 14, t: 0, b: 0 }); const x = Math.max(a.x0, Math.min(a.x1, e.clientX - r.left)); u = 10 + 10 * (x - a.x0) / (a.x1 - a.x0); draw(); };
    cv.addEventListener('pointermove', fromX);
    cv.addEventListener('pointerleave', () => { u = 20; draw(); });
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    size(); draw();
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Pola Attention 3D: penuh, jendela, top-k blok, terkompresi (HCA), terkompresi + top-k (CSA)
     ===================================================================== */
  // Pola grid untuk T kecil (≤ 256). code per sel: 0 masa depan, 1 dibuang, 2 penuh, 3 posisi (jendela/blok lokal), 4 dipilih isi (blok)
  const gridPattern = (T, sch, p) => {
    const code = new Uint8Array(T * T), comp = new Int16Array(T * T).fill(-1), rank = new Int16Array(T * T).fill(-1), boxes = [];
    let count = 0;
    let sBlk = null, sGrp = null;
    if (sch === 'topk') { const nb = Math.ceil(T / p.B), r = VEC.rng(18); sBlk = new Float64Array(T * nb); for (let i = 0; i < T * nb; i++) sBlk[i] = r.uniform(); }
    if (sch === 'csa') { const ng = Math.floor(T / p.m), r = VEC.rng(19); sGrp = new Float64Array(T * Math.max(1, ng)); for (let i = 0; i < T * ng; i++) sGrp[i] = r.uniform(); }
    for (let i = 1; i <= T; i++) {
      const row = (i - 1) * T;
      for (let j = 1; j <= T; j++) code[row + j - 1] = j <= i ? 1 : 0;
      if (sch === 'penuh') { for (let j = 1; j <= i; j++) { code[row + j - 1] = 2; boxes.push({ i, j0: j, j1: j, kind: 'full' }); } count += i; continue; }
      if (sch === 'jendela' || sch === 'hca' || sch === 'csa') { const j0 = Math.max(1, i - p.W + 1); for (let j = j0; j <= i; j++) { code[row + j - 1] = 3; boxes.push({ i, j0: j, j1: j, kind: 'pos' }); } count += i - j0 + 1; }
      if (sch === 'topk') {
        const lb = Math.floor((i - 1) / p.B), nb = Math.ceil(T / p.B);
        for (let j = lb * p.B + 1; j <= i; j++) { code[row + j - 1] = 3; boxes.push({ i, j0: j, j1: j, kind: 'pos' }); }
        count += i - lb * p.B;
        const cand = Array.from({ length: lb }, (_, b) => b).sort((a, b) => (sBlk[(i - 1) * nb + b] - sBlk[(i - 1) * nb + a]) || (a - b)).slice(0, Math.max(0, p.k - 1));
        cand.forEach((b, rk) => { for (let j = b * p.B + 1; j <= (b + 1) * p.B; j++) { code[row + j - 1] = 4; rank[row + j - 1] = rk; boxes.push({ i, j0: j, j1: j, kind: 'sel' }); } count += p.B; });
      }
      if (sch === 'hca' || sch === 'csa') {
        const ng = Math.floor(i / p.m); let gs = Array.from({ length: ng }, (_, g) => g);
        if (sch === 'csa') { const NG = Math.floor(T / p.m); gs = gs.sort((a, b) => (sGrp[(i - 1) * NG + b] - sGrp[(i - 1) * NG + a]) || (a - b)).slice(0, p.kc); }
        gs.forEach((g) => { for (let j = g * p.m + 1; j <= (g + 1) * p.m; j++) comp[row + j - 1] = g; boxes.push({ i, j0: g * p.m + 1, j1: (g + 1) * p.m, kind: 'comp', g }); });
        count += gs.length;
      }
    }
    return { T, code, comp, rank, boxes, count, full: T * (T + 1) / 2 };
  };

  VAI.lab('lab-pola-sparsity-3d', (el) => {
    const { c, r } = kit(el);
    const narrow = () => el.clientWidth < 560;
    const v = V3.create(el.querySelector('.v3-host'), { height: narrow() ? 400 : 500, camera: [0, 9, 9], grid: false, help: 'Seret: putar · Scroll: zoom · Arahkan ke balok: alasan dihitung' });
    const KIND_COL = { full: '--violet', pos: '--cyan', sel: '--green', comp: '--orange' };
    const SIZE = 8;
    let pat = null, mesh = null, floor = null, labels = [], lastKey = '';
    const params = () => ({ sch: segVal(c('skema')), T: +c('tv').value, W: +c('W').value, B: +c('B').value, k: +c('k').value, m: +c('m').value, kc: +c('kc').value, te: 2 ** +c('te').value });
    const syncCtrls = (sch) => { showCtrl(c('W'), sch === 'jendela' || sch === 'hca' || sch === 'csa'); showCtrl(c('B'), sch === 'topk'); showCtrl(c('k'), sch === 'topk'); showCtrl(c('m'), sch === 'hca' || sch === 'csa'); showCtrl(c('kc'), sch === 'csa'); };
    const reason = (i, j) => {   // i, j berbasis 1
      const P = params(), T = pat.T, at = (i - 1) * T + (j - 1);
      if (i < 1 || j < 1 || i > T || j > T) return null;
      const cd = pat.code[at], g = pat.comp[at];
      if (cd === 0) return `<b>query ${i} · key ${j}</b>masa depan: ditutup mask causal (j &gt; i)`;
      if (cd === 2) return `<b>query ${i} · key ${j}</b>dihitung: attention penuh melihat semua j ≤ i`;
      if (cd === 3) return `<b>query ${i} · key ${j}</b>dihitung karena <b>posisi</b>: ${P.sch === 'topk' ? `blok lokal (blok yang memuat query; B = ${P.B})` : `di dalam jendela ${P.W} token terakhir (i − j = ${i - j} &lt; ${P.W})`}`;
      if (cd === 4) return `<b>query ${i} · key ${j}</b>dihitung karena <b>isi</b>: blok ${Math.floor((j - 1) / P.B) + 1} terpilih indexer (skor sintetis tertinggi ke-${pat.rank[at] + 1} dari blok lengkap sebelumnya)`;
      if (g >= 0) return `<b>query ${i} · key ${j}</b>diwakili <b>ringkasan</b>: entri terkompresi grup ${g + 1} (token ${g * P.m + 1}–${(g + 1) * P.m}), dihitung sebagai 1 entri${P.sch === 'csa' ? ', terpilih top-k' : ''}`;
      const why = P.sch === 'jendela' ? `di luar jendela ${P.W}` : P.sch === 'topk' ? 'bloknya tidak terpilih' : P.sch === 'csa' ? (j > Math.floor(i / P.m) * P.m ? 'grupnya belum lengkap dan di luar jendela' : 'entri grupnya tidak terpilih top-k') : 'grupnya belum lengkap dan di luar jendela';
      return `<b>query ${i} · key ${j}</b><span style="color:var(--muted)">dibuang: ${why}</span>`;
    };
    const readout = () => {
      const P = params(), sch = P.sch, rp = realParams(sch), te = P.te;
      const tot = PAIRS[sch](te, rp), full = PAIRS.penuh(te), pq = PERQ[sch](te, rp);
      r('out').innerHTML = stat(`${idn(pat.count, 0)} / ${idn(pat.full, 0)}`, `pasangan dihitung di grid T = ${pat.T} (${pct(pat.count / pat.full)})`, 'acc')
        + stat(idn(pq, 0), `entri per query di T = ${idn(te, 0)} (${sch === 'penuh' ? 'semua' : idn(te / pq, 0) + '× lebih sedikit'})`, 'cyan')
        + stat(pct(tot / full, tot / full < 0.01 ? 2 : 1), `pasangan prefill di T nyata: ${sci(tot)} dari ${sci(full)}`)
        + stat(sch === 'penuh' ? '—' : sch === 'jendela' ? 'W 128' : sch === 'topk' ? '128 × 16' : sch === 'hca' ? "m′ 128, W 128" : 'm 4, 1.024 + W 128', 'parameter nyata untuk readout');
      r('info').innerHTML = `<h4>Per query di T = ${idn(te, 0)}</h4><table>${SCH.map(([s, lab]) => { const q = PERQ[s](te, realParams(s)); return `<tr${s === sch ? ' style="color:var(--accent)"' : ''}><td>${lab}</td><td><code>${idn(q, 0)}</code></td><td>${s === 'penuh' ? '' : idn(te / q, 0) + '×'}</td></tr>`; }).join('')}</table><p class="small muted mb0">Readout memakai parameter nyata (W 128; top-k 16 × 128; CSA m 4, 1.024 entri; HCA m′ 128); grid memakai slider.</p>`;
      const out = c('te').closest('.ctrl').querySelector('output'); if (out) out.textContent = idn(te, 0);
    };
    const build = () => {
      const P = params(); syncCtrls(P.sch);
      const key = [P.sch, P.T, P.W, P.B, P.k, P.m, P.kc].join('|');
      if (key !== lastKey) { pat = gridPattern(P.T, P.sch, P); lastKey = key; if (v) draw3d(P); }
      readout();
    };
    const draw3d = (P) => {
      const THREE = v.THREE, T = pat.T, s = SIZE / T, hh = Math.max(0.18, Math.min(0.42, 3 * s)), hc = hh * 0.72;
      if (mesh) { v.root.remove(mesh); mesh.dispose(); mesh = null; }
      if (floor) { v.root.remove(floor); floor.geometry.dispose(); floor.material.map && floor.material.map.dispose(); floor.material.dispose(); floor = null; }
      labels.forEach((l) => l.remove()); labels = [];
      const th = Plot.theme();
      // lantai: segitiga bawah = pasangan yang ada (dibuang bila tidak bertiang), segitiga atas = masa depan
      const cv = document.createElement('canvas'); cv.width = T; cv.height = T; const g = cv.getContext('2d');
      g.fillStyle = th.bg; g.fillRect(0, 0, T, T); g.fillStyle = th.line2;
      for (let i = 0; i < T; i++) g.fillRect(0, i, i + 1, 1);
      floor = v.imagePlane(cv, { w: SIZE, h: SIZE, rot: [-Math.PI / 2, 0, 0], pos: [0, 0, 0], border: '--line-2', tip: (id, obj, hit) => hover(hit) });
      const geo = new THREE.BoxGeometry(1, 1, 1), mat = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 });
      mesh = new THREE.InstancedMesh(geo, mat, Math.max(1, pat.boxes.length));
      const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p3 = new THREE.Vector3(), sc = new THREE.Vector3(), cols = {};
      Object.keys(KIND_COL).forEach((k) => { cols[k] = v.col(KIND_COL[k]); });
      pat.boxes.forEach((b, n) => {
        const wcols = b.j1 - b.j0 + 1, isC = b.kind === 'comp', H = isC ? hc : hh;
        p3.set(((b.j0 - 1 + wcols / 2) / T - 0.5) * SIZE, H / 2, ((b.i - 0.5) / T - 0.5) * SIZE);
        sc.set(wcols * s - (isC ? s * 0.12 : s * 0.1), H, s * 0.9); m4.compose(p3, q, sc); mesh.setMatrixAt(n, m4); mesh.setColorAt(n, cols[b.kind]);
      });
      mesh.count = pat.boxes.length; mesh.frustumCulled = false; mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      v.root.add(mesh);
      const nw = narrow();
      labels.push(v.label(nw ? 'key j →' : 'key j (posisi token yang dilihat) →', [0, 0, SIZE / 2 + 0.55], { cls: 'small' }));
      labels.push(v.label(nw ? 'query i ↓' : 'query i: 1 di belakang → T di depan', [-SIZE / 2 - (nw ? 0.7 : 1.6), 0, 0], { cls: 'small' }));
      labels.push(v.label('masa depan (mask)', [SIZE * 0.22, 0.05, -SIZE * 0.25], { cls: 'small plain' }));
      const box = new THREE.Box3(new THREE.Vector3(-SIZE / 2 - (nw ? 0.9 : 2.2), 0, -SIZE / 2), new THREE.Vector3(SIZE / 2 + 0.2, hh, SIZE / 2 + 0.8));
      if (!draw3d.fitted || draw3d.fitted !== nw) { v.fit(box, nw ? 1.02 : 1.0, [0.0, 1.05, 0.95]); draw3d.fitted = nw; }
    };
    // hover analitik: telusuri sinar dari kamera ke titik lantai, cari tiang pertama yang ditembus
    const hover = (hit) => {
      if (!hit || !pat) return '';
      const cam = v.camera.position, pt = hit.point, T = pat.T, s = SIZE / T, hh = Math.max(0.18, Math.min(0.42, 3 * s)), hc = hh * 0.72;
      const d = { x: pt.x - cam.x, y: pt.y - cam.y, z: pt.z - cam.z };
      const cell = (X, Z) => [Math.floor((Z / SIZE + 0.5) * T) + 1, Math.floor((X / SIZE + 0.5) * T) + 1];
      for (let st = 0; st <= 24; st++) {
        const y = hh * (1 - st / 24), t = (y - cam.y) / d.y, X = cam.x + t * d.x, Z = cam.z + t * d.z, [i, j] = cell(X, Z);
        if (i < 1 || j < 1 || i > T || j > T) continue;
        const at = (i - 1) * T + (j - 1), cd = pat.code[at];
        if (cd >= 2 || (pat.comp[at] >= 0 && y <= hc)) return reason(i, j);
      }
      const [i, j] = cell(pt.x, pt.z); return reason(i, j) || '';
    };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.closest('[data-c]')) build(); }, 60));
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c]')) build(); });
    window.addEventListener('vai:theme', () => { if (v && pat) { lastKey = ''; build(); } });
    build();
  });

  /* =====================================================================
     Lab 2 — Indexer memilih blok: tugas jarum sintetis (port code/sparse_attention_mini.py)
     ===================================================================== */
  const D = 32, DV = 8, DIMAX = 32;
  const makeTask = (seed, T) => {
    const r = VEC.rng(seed), q = new Float64Array(D), K = new Float64Array(T * D), V = new Float64Array(T * DV), P = new Float64Array(DIMAX * D);
    let n = 0; for (let d = 0; d < D; d++) { q[d] = r.normal(); n += q[d] * q[d]; } n = Math.sqrt(n); for (let d = 0; d < D; d++) q[d] /= n;
    for (let j = 0; j < T; j++) { let s = 0; for (let d = 0; d < D; d++) { const x = r.normal(); K[j * D + d] = x; s += x * x; } s = Math.sqrt(s); for (let d = 0; d < D; d++) K[j * D + d] /= s; for (let d = 0; d < DV; d++) V[j * DV + d] = r.normal(); }
    const p = Math.floor(0.3 * T), z = new Float64Array(D); for (let d = 0; d < D; d++) z[d] = r.normal();
    let s = 0; const kp = new Float64Array(D); for (let d = 0; d < D; d++) { kp[d] = q[d] + 0.35 * z[d] / Math.sqrt(D); s += kp[d] * kp[d]; } s = Math.sqrt(s); for (let d = 0; d < D; d++) K[p * D + d] = kp[d] / s;
    for (let d = 0; d < DV; d++) V[p * DV + d] = d === 0 ? 3 : 0;
    for (let i = 0; i < DIMAX * D; i++) P[i] = r.normal() / Math.sqrt(D);
    return { q, K, V, p, P, T };
  };
  const attend = (tk, idx, s = 16) => { const { q, K, V } = tk, n = idx.length, sc = new Float64Array(n); let mx = -Infinity; for (let a = 0; a < n; a++) { const j = idx[a]; let dot = 0; for (let d = 0; d < D; d++) dot += K[j * D + d] * q[d]; sc[a] = s * dot; if (sc[a] > mx) mx = sc[a]; } let Z = 0; for (let a = 0; a < n; a++) { sc[a] = Math.exp(sc[a] - mx); Z += sc[a]; } const o = new Float64Array(DV); for (let a = 0; a < n; a++) { const w = sc[a] / Z, j = idx[a]; for (let d = 0; d < DV; d++) o[d] += w * V[j * DV + d]; sc[a] = w; } return { o, w: sc }; };
  const runIndexer = (tk, B = 64, k = 4, dI = 4, pool = 'max', local = true) => {
    const { q, K, P, p, T } = tk, all = Array.from({ length: T }, (_, j) => j), full = attend(tk, all);
    const Pq = new Float64Array(dI); for (let a = 0; a < dI; a++) { let s = 0; for (let d = 0; d < D; d++) s += P[a * D + d] * q[d]; Pq[a] = s; }
    const sc = new Float64Array(T); for (let j = 0; j < T; j++) { let s = 0; for (let a = 0; a < dI; a++) { let pk = 0; for (let d = 0; d < D; d++) pk += K[j * D + d] * P[a * D + d]; s += pk * Pq[a]; } sc[j] = s; }
    const nb = Math.ceil(T / B), bs = new Float64Array(nb);
    for (let b = 0; b < nb; b++) { const j0 = b * B, j1 = Math.min(T, (b + 1) * B); let m = pool === 'max' ? -Infinity : 0; for (let j = j0; j < j1; j++) m = pool === 'max' ? Math.max(m, sc[j]) : m + sc[j]; bs[b] = pool === 'max' ? m : m / (j1 - j0); }
    const raw = Float64Array.from(bs); if (local) bs[nb - 1] = Infinity;
    const order = Array.from({ length: nb }, (_, b) => b).sort((a, b2) => (bs[a] === bs[b2] ? a - b2 : bs[b2] > bs[a] ? 1 : -1));
    const sel = order.slice(0, Math.min(k, nb)).sort((a, b2) => a - b2), idx = [];
    sel.forEach((b) => { for (let j = b * B; j < Math.min(T, (b + 1) * B); j++) idx.push(j); });
    const sp = attend(tk, idx); let num = 0, den = 0; for (let d = 0; d < DV; d++) { num += (sp.o[d] - full.o[d]) ** 2; den += full.o[d] ** 2; }
    return { needleBlock: Math.floor(p / B), selected: sel, hit: sel.includes(Math.floor(p / B)), relErr: Math.sqrt(num / den), wNeedle: full.w[p], keys: idx.length, frac: idx.length / T, oFull: full.o, oSparse: sp.o, blockScore: raw, nb };
  };
  const K_OPTS = Array.from({ length: 64 }, (_, i) => i + 1).concat([128, 256, 512, 1024, 2048]);
  const HIT = { dI: [1, 2, 4, 8, 16, 32], k: [1, 2, 4, 8, 16], p: [[0, 0.06, 0.13, 0.22, 0.53], [0, 0.04, 0.12, 0.29, 0.55], [0, 0.04, 0.12, 0.28, 0.61], [0, 0.12, 0.33, 0.59, 0.85], [0, 0.49, 0.78, 0.90, 0.99], [0, 0.95, 0.99, 1.00, 1.00]] };

  VAI.lab('lab-indexer', (el) => {
    const { c, r } = kit(el); const cache = new Map(); let st = null;
    const task = (seed, T) => { const key = seed + '|' + T; if (!cache.has(key)) { if (cache.size > 6) cache.delete(cache.keys().next().value); cache.set(key, makeTask(seed, T)); } return cache.get(key); };
    const stripP = Plot.mount(r('strip'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const R = st.res, nb = R.nb, a = Plot.area(w, h, { l: 42, r: 12, t: 40, b: 30 });
      Plot.text(ctx, Plot.fitText(ctx, [`skor indexer per blok (${nb} blok × B ${st.B}; skor blok = ${st.pool === 'max' ? 'maksimum' : 'rata-rata'} token)`, `skor indexer per blok (${nb} blok)`], w - 16, { size: 12, weight: 650, theme }), 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const items = [{ label: 'terpilih', color: theme.green, mark: 'box' }, { label: 'blok lokal', color: theme.cyan, mark: 'box' }, { label: 'tidak terpilih', color: theme.line2, mark: 'box' }, { label: 'jarum', color: theme.red, mark: 'dot' }];
      Plot.legend(ctx, w < 520 ? items.slice(0, 3).concat([items[3]]).map((x) => Object.assign({}, x, { label: x.label.replace('tidak terpilih', 'lain') })) : items, 8, 33, theme);
      let mn = Infinity, mx = -Infinity; for (let b = 0; b < nb; b++) { mn = Math.min(mn, R.blockScore[b]); mx = Math.max(mx, R.blockScore[b]); }
      const lo = Math.min(0, mn), span = (mx - lo) || 1, bw = a.w / nb, sel = new Set(R.selected);
      ctx.strokeStyle = theme.line; ctx.beginPath(); ctx.moveTo(a.x0, a.y1 + 0.5); ctx.lineTo(a.x1, a.y1 + 0.5); ctx.stroke();
      for (let b = 0; b < nb; b++) { const hgt = Math.max(1, ((R.blockScore[b] - lo) / span) * (a.h - 8)); ctx.fillStyle = b === nb - 1 ? theme.cyan : sel.has(b) ? theme.green : theme.line2; ctx.fillRect(a.x0 + b * bw + (bw > 3 ? 0.5 : 0), a.y1 - hgt, Math.max(0.6, bw - (bw > 3 ? 1 : 0)), hgt); }
      const nx = a.x0 + (R.needleBlock + 0.5) * bw, ny = a.y1 - Math.max(1, ((R.blockScore[R.needleBlock] - lo) / span) * (a.h - 8)) - 9;
      Plot.dot(ctx, nx, ny, 5.5, theme.red, theme.bg);
      Plot.text(ctx, `jarum: blok ${R.needleBlock}`, Math.min(nx + 8, a.x1 - 90), Math.max(a.y0 + 10, ny - 6), { theme, size: 11.5, color: theme.red, weight: 650 });
      Plot.text(ctx, '0', a.x0 - 4, a.y1 + 14, { theme, size: 10.5, align: 'right', mono: true });
      Plot.text(ctx, `blok ${nb - 1}`, a.x1, a.y1 + 14, { theme, size: 10.5, align: 'right', mono: true });
      Plot.text(ctx, 'skor', 6, a.y0 + 10, { theme, size: 10.5 });
    }, { height: 200 });
    const vecP = Plot.mount(r('vec'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const R = st.res, a = Plot.area(w, h, { l: 34, r: 8, t: 36, b: 26 });
      Plot.text(ctx, 'keluaran o (8 dimensi)', 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.legend(ctx, [{ label: 'penuh', color: theme.violet, mark: 'box' }, { label: 'jarang', color: R.hit ? theme.green : theme.red, mark: 'box' }], 8, 31, theme);
      const M = Math.max(3.2, ...Array.from(R.oFull, Math.abs), ...Array.from(R.oSparse, Math.abs));
      const { sy } = Plot.axes(ctx, a, { x: [0, 8], y: [-M, M], theme, xticks: [], yticks: [-3, 0, 3] });
      const bw = a.w / 8;
      for (let d = 0; d < 8; d++) { [[R.oFull[d], theme.violet, 0], [R.oSparse[d], R.hit ? theme.green : theme.red, 1]].forEach(([val, col, k]) => { const y0 = sy(0), y1 = sy(val); ctx.fillStyle = col; ctx.fillRect(a.x0 + d * bw + bw * 0.12 + k * bw * 0.38, Math.min(y0, y1), bw * 0.36, Math.max(1, Math.abs(y1 - y0))); }); Plot.text(ctx, String(d), a.x0 + d * bw + bw / 2, a.y1 + 14, { theme, size: 10.5, align: 'center', mono: true }); }
    }, { height: 220 });
    const heatP = Plot.mount(r('heat'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      Plot.text(ctx, Plot.fitText(ctx, ['peluang blok jarum terpilih (100 seed, T 2.048, B 64, skor maks.)', 'peluang kena, skor maks. (100 seed, T 2.048, B 64)', 'peluang kena (skor maks., T 2.048)'], w - 12, { size: 12, weight: 650, theme }), 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const a = { x0: 8, y0: 24, x1: w - 8, y1: h - 18 }, ri = HIT.dI.indexOf(st.dI), ci = HIT.k.indexOf(st.k);
      Plot.matrix(ctx, a, HIT.p, { rowLabels: HIT.dI.map((d) => 'd_I ' + d), colLabels: HIT.k.map((k) => 'k ' + k), values: true, digits: 2, vmin: 0, vmax: 1, cmap: 'viridis', theme, highlight: st.pool === 'max' && ri >= 0 && ci >= 0 ? [ri, ci] : null, labelSize: 10.5 });
      Plot.text(ctx, 'praterhitung: code/sparse_attention_mini.py', 8, h - 4, { theme, size: 10.5 });
    }, { height: 220 });
    const compute = () => {
      const seed = +c('seed').value, T = +segVal(c('T')), B = +c('B').value, k = K_OPTS[+c('k').value], dI = +segVal(c('dI')), pool = segVal(c('pool'));
      const out = c('k').closest('.ctrl').querySelector('output'); if (out) out.textContent = idn(k, 0);
      const res = runIndexer(task(seed, T), B, k, dI, pool, true);
      st = { res, seed, T, B, k, dI, pool };
      stripP.redraw(); vecP.redraw(); heatP.redraw();
      const kb = res.keys;
      r('out').innerHTML = stat(res.hit ? 'ya' : 'tidak', `blok jarum (${res.needleBlock}) terpilih?`, res.hit ? 'good' : 'bad')
        + stat(fx(res.relErr, 3), 'galat relatif ‖o_jarang − o_penuh‖ / ‖o_penuh‖', res.relErr < 0.1 ? 'good' : 'bad')
        + stat(`${idn(kb, 0)} (${pct(res.frac, res.frac < 0.1 ? 2 : 1)})`, `kunci dihitung dari ${idn(T, 0)}`, 'cyan')
        + stat(fx(res.wNeedle, 3), 'bobot attention penuh pada jarum')
        + stat(`${fx(res.oFull[0], 3)} → ${fx(res.oSparse[0], 3)}`, 'dimensi 0 (value jarum = 3): penuh → jarang');
      const shown = res.selected.length <= 10 ? res.selected.join(', ') : res.selected.slice(0, 8).join(', ') + ` … (${res.selected.length} blok)`;
      const kB = B * k;
      r('info').innerHTML = `<h4>Blok terpilih</h4><p class="small mb0"><code>[${shown}]</code></p><h4>Anggaran kB = ${idn(kB, 0)} kunci</h4><table><tr><td>pada T = ${idn(T, 0)}</td><td><code>${pct(Math.min(1, kB / T), kB / T < 0.1 ? 2 : 1)}</code> konteks</td></tr><tr><td>pada T = 1.048.576</td><td><code>${pct(kB / 1048576, 2)}</code> konteks</td></tr></table><p class="small muted mb0">Anggaran nyata 2.048 kunci (DSA, MSA, QSA) berarti 50% konteks di T 4.096: tidak jarang lagi. Jarangnya baru terasa pada konteks panjang.</p>`;
    };
    const preset = (B, kIdx) => { c('B').value = B; c('k').value = kIdx; VAI.refreshControls(el); compute(); };
    c('pDef').addEventListener('click', () => preset(64, K_OPTS.indexOf(4)));
    c('pMsa').addEventListener('click', () => preset(128, K_OPTS.indexOf(16)));
    c('pDsa').addEventListener('click', () => preset(1, K_OPTS.indexOf(2048)));
    c('pQsa').addEventListener('click', () => preset(4, K_OPTS.indexOf(512)));
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 40));
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c]') && e.target.type !== 'range') compute(); });
    compute();
  });

  /* =====================================================================
     Lab 3 — Linear attention sebagai memori berukuran tetap (port code/delta_rule.py)
     ===================================================================== */
  const genPairs = (seed, N, d, dv) => { const r = VEC.rng(seed), K = [], V = []; for (let i = 0; i < N; i++) { const k = new Float64Array(d); let s = 0; for (let a = 0; a < d; a++) { k[a] = r.normal(); s += k[a] * k[a]; } s = Math.sqrt(s); for (let a = 0; a < d; a++) k[a] /= s; const v = new Float64Array(dv); for (let a = 0; a < dv; a++) v[a] = r.normal(); K.push(k); V.push(v); } return { K, V }; };
  const orthogonalize = (K, d) => { const O = K.map((k) => Float64Array.from(k)); for (let i = 0; i < Math.min(O.length, d); i++) { for (let j = 0; j < i; j++) { let dot = 0; for (let a = 0; a < d; a++) dot += O[i][a] * O[j][a]; for (let a = 0; a < d; a++) O[i][a] -= dot * O[j][a]; } let s = 0; for (let a = 0; a < d; a++) s += O[i][a] ** 2; s = Math.sqrt(s); for (let a = 0; a < d; a++) O[i][a] /= s; } return O; };
  // satu langkah tulis ke S (dv × dk, baris-mayor). mode: linear | delta | gated
  const writeStep = (S, k, v, mode, beta, alpha) => {
    const dv = v.length, dk = k.length;
    if (mode === 'gated' || (mode === 'linear' && alpha !== 1)) for (let i = 0; i < S.length; i++) S[i] *= alpha;
    if (mode === 'linear') { for (let a = 0; a < dv; a++) for (let b = 0; b < dk; b++) S[a * dk + b] += v[a] * k[b]; return; }
    const u = new Float64Array(dv); for (let a = 0; a < dv; a++) { let pr = 0; for (let b = 0; b < dk; b++) pr += S[a * dk + b] * k[b]; u[a] = beta * (v[a] - pr); }
    for (let a = 0; a < dv; a++) for (let b = 0; b < dk; b++) S[a * dk + b] += u[a] * k[b];
  };
  const readS = (S, k, dv) => { const dk = k.length, o = new Float64Array(dv); for (let a = 0; a < dv; a++) { let s = 0; for (let b = 0; b < dk; b++) s += S[a * dk + b] * k[b]; o[a] = s; } return o; };
  const readSoftmax = (K, V, n, i, s) => { const d = K[0].length, dv = V[0].length, w = new Float64Array(n); let mx = -Infinity; for (let j = 0; j < n; j++) { let dot = 0; for (let a = 0; a < d; a++) dot += K[i][a] * K[j][a]; w[j] = s * dot; if (w[j] > mx) mx = w[j]; } let Z = 0; for (let j = 0; j < n; j++) { w[j] = Math.exp(w[j] - mx); Z += w[j]; } const o = new Float64Array(dv); for (let j = 0; j < n; j++) for (let a = 0; a < dv; a++) o[a] += (w[j] / Z) * V[j][a]; return o; };
  const relErr1 = (o, v) => { let num = 0, den = 0; for (let a = 0; a < v.length; a++) { num += (o[a] - v[a]) ** 2; den += v[a] ** 2; } return num / den; };
  const recog = (R, V) => { let ok = 0; R.forEach((o, i) => { let best = -1, bj = -1; const no = Math.hypot(...o) || 1; V.forEach((v, j) => { const c = o.reduce((s, x, a) => s + x * v[a], 0) / (no * (Math.hypot(...v) || 1)); if (c > best) { best = c; bj = j; } }); if (bj === i) ok++; }); return ok / R.length; };
  /** simpan N pasangan pertama; kembalikan {S, Sprev, R (pembacaan semua i), per (galat per posisi), err, acc} */
  const memoryRun = (K, V, N, mode, prm) => {
    const d = K[0].length, dv = V[0].length;
    if (mode === 'softmax') { const R = []; for (let i = 0; i < N; i++) R.push(readSoftmax(K, V, N, i, prm.s)); const per = R.map((o, i) => relErr1(o, V[i])); return { S: null, Sprev: null, R, per, err: per.reduce((a, b) => a + b, 0) / N, acc: recog(R, V.slice(0, N)) }; }
    const S = new Float64Array(dv * d); let Sprev = null;
    for (let i = 0; i < N; i++) { if (i === N - 1) Sprev = Float64Array.from(S); writeStep(S, K[i], V[i], mode, prm.beta, mode === 'linear' ? 1 : prm.alpha); }
    const R = []; for (let i = 0; i < N; i++) R.push(readS(S, K[i], dv));
    const per = R.map((o, i) => relErr1(o, V[i]));
    return { S, Sprev, R, per, err: per.reduce((a, b) => a + b, 0) / N, acc: recog(R, V.slice(0, N)) };
  };
  /** kurva galat rata-rata untuk N = 1..Nmax (inkremental) */
  const memoryCurve = (K, V, Nmax, mode, prm) => {
    const d = K[0].length, dv = V[0].length, out = [];
    if (mode === 'softmax') { for (let n = 1; n <= Nmax; n++) { let e = 0; for (let i = 0; i < n; i++) e += relErr1(readSoftmax(K, V, n, i, prm.s), V[i]); out.push(e / n); } return out; }
    const S = new Float64Array(dv * d);
    for (let n = 1; n <= Nmax; n++) { writeStep(S, K[n - 1], V[n - 1], mode, prm.beta, mode === 'linear' ? 1 : prm.alpha); let e = 0; for (let i = 0; i < n; i++) e += relErr1(readS(S, K[i], dv), V[i]); out.push(e / n); }
    return out;
  };
  const MODES = [['linear', 'linear polos', '--yellow'], ['delta', 'delta rule', '--green'], ['gated', 'gated delta', '--cyan'], ['softmax', 'softmax (simpan semua)', '--violet']];
  const DEF = { beta: 1, alpha: 0.95, s: 8 };

  VAI.lab('lab-linear-attention', (el) => {
    const { c, r } = kit(el); let st = null; const curveCache = new Map();
    const prmOf = (mode, sel, ui) => (mode === sel ? ui : DEF);
    const heatP = Plot.mount(r('state'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const narrow = w < 520, gap = 18, top = 22;
      if (st.mode === 'softmax') {
        Plot.text(ctx, Plot.fitText(ctx, [`softmax tidak punya state: ia menyimpan ${st.N} key (dan ${st.N} value), memori tumbuh`, `softmax menyimpan ${st.N} key + value`], w - 12, { size: 12, weight: 650, theme }), 6, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
        const M = st.K.slice(0, st.N).map((k) => Array.from(k)); const hh = Math.min(h - top - 6, Math.max(40, st.N * 6));
        Plot.matrix(ctx, { x0: 6, y0: top, x1: Math.min(w - 6, 6 + (hh / st.N) * st.d * 1.0 + 60), y1: top + hh }, M, { cmap: 'diverge', vmin: -1, vmax: 1, theme, gridLines: false });
        return;
      }
      const S = st.run.S, d = st.d, dv = st.d, toM = (A) => Array.from({ length: dv }, (_, a) => Array.from({ length: d }, (_, b) => A[a * d + b]));
      const dS = new Float64Array(S.length), al = st.mode === 'gated' ? st.prm.alpha : 1; for (let i = 0; i < S.length; i++) dS[i] = S[i] - al * st.run.Sprev[i];
      let mx = 0; for (const x of S) mx = Math.max(mx, Math.abs(x)); mx = mx || 1;
      const side = narrow ? Math.min((w - 12 - gap) / 2, h - top - 22) : Math.min((w - 12 - gap) / 2, h - top - 22);
      Plot.text(ctx, Plot.fitText(ctx, [`state S (${dv} × ${d}) sesudah ${st.N} pasangan`, `state S (${dv} × ${d}), N = ${st.N}`, `S, N = ${st.N}`], side + 4, { size: 12, weight: 650, theme }), 6, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.matrix(ctx, { x0: 6, y0: top, x1: 6 + side, y1: top + side }, toM(S), { cmap: 'diverge', vmin: -mx, vmax: mx, theme, gridLines: d <= 16 });
      const x2 = 6 + side + gap;
      Plot.text(ctx, Plot.fitText(ctx, [st.mode === 'linear' ? 'tulisan terakhir: v kᵀ (tambah buta)' : 'tulisan terakhir: β(v − S k) kᵀ (koreksi)', 'tulisan terakhir'], w - x2 - 4, { size: 12, weight: 650, theme }), x2, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.matrix(ctx, { x0: x2, y0: top, x1: x2 + side, y1: top + side }, toM(dS), { cmap: 'diverge', vmin: -mx, vmax: mx, theme, gridLines: d <= 16 });
      Plot.text(ctx, `ukuran tetap: ${idn(d * dv, 0)} angka, berapa pun N`, 6, top + side + 15, { theme, size: 11.5 });
    }, { height: 260 });
    const curveP = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const items = MODES.map(([m, lab, col]) => ({ label: lab, color: VAI.css(col), dash: m === st.mode ? null : [5, 4] }));
      const rows = Plot.legendRows(ctx, items, w - 60, theme).length;
      const a = Plot.area(w, h, { l: 46, r: 12, t: 16 + 16 * rows + 6, b: 36 });
      Plot.legendWrap(ctx, items, a.x0, 14, w - a.x0 - 8, theme);
      const ymax = Math.max(0.5, ...st.curves.map((cv) => Math.max(...cv)));
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, 64], y: [0, Math.min(ymax * 1.05, 12)], theme, xlabel: 'N pasangan tersimpan', ylabel: 'galat relatif', xticks: [1, 8, 16, 24, 32, 48, 64].filter((x) => x <= 64) });
      const Xd = sx(st.d); ctx.save(); ctx.strokeStyle = theme.red; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(Xd, a.y0); ctx.lineTo(Xd, a.y1); ctx.stroke(); ctx.restore();
      Plot.text(ctx, `kapasitas ±d = ${st.d}`, Math.min(Xd + 5, a.x1 - 90), a.y0 + 12, { theme, size: 11.5, color: theme.red, weight: 650 });
      const xs = Array.from({ length: 64 }, (_, i) => i + 1);
      MODES.forEach(([m, , col], k) => Plot.line(ctx, xs, st.curves[k], sx, sy, { color: VAI.css(col), width: m === st.mode ? 3 : 1.5, dash: m === st.mode ? null : [5, 4], clip: a }));
      const Xn = sx(st.N); ctx.save(); ctx.strokeStyle = theme.ink2; ctx.globalAlpha = 0.5; ctx.beginPath(); ctx.moveTo(Xn, a.y0); ctx.lineTo(Xn, a.y1); ctx.stroke(); ctx.restore();
      const ksel = MODES.findIndex(([m]) => m === st.mode); Plot.dot(ctx, Xn, sy(st.curves[ksel][st.N - 1]), 4.5, VAI.css(MODES[ksel][2]), theme.bg);
    }, { height: 280 });
    const perP = Plot.mount(r('per'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 46, r: 12, t: 24, b: 30 }), per = st.run.per, n = per.length;
      const mlab = MODES.find(([m]) => m === st.mode)[1]; Plot.text(ctx, Plot.fitText(ctx, [`galat per pasangan (kiri = paling lama, kanan = paling baru), mode ${mlab}`, `galat per pasangan: kiri lama → kanan baru (${mlab})`, `galat per pasangan (lama → baru)`], w - 16, { size: 12, weight: 650, theme }), 8, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      const ym = Math.max(0.2, ...per) * 1.08, { sy } = Plot.axes(ctx, a, { x: [0, n], y: [0, ym], theme, xticks: [], yticks: 3 });
      const bw = a.w / n; per.forEach((e, i) => { ctx.fillStyle = e < 0.1 ? theme.green : e < 0.5 ? theme.yellow : theme.red; const y = sy(e); ctx.fillRect(a.x0 + i * bw + (bw > 4 ? 1 : 0), y, Math.max(1, bw - (bw > 4 ? 2 : 0)), a.y1 - y); });
      Plot.text(ctx, '1', a.x0 + bw / 2, a.y1 + 14, { theme, size: 10.5, align: 'center', mono: true }); Plot.text(ctx, String(n), a.x1 - bw / 2, a.y1 + 14, { theme, size: 10.5, align: 'center', mono: true });
    }, { height: 170 });
    const compute = () => {
      const d = +segVal(c('d')), N = +c('N').value, mode = segVal(c('mode')), orto = segVal(c('keys')) === 'orto';
      const ui = { beta: +c('beta').value, alpha: +c('alpha').value, s: +c('s').value };
      showCtrl(c('beta'), mode === 'delta' || mode === 'gated'); showCtrl(c('alpha'), mode === 'gated'); showCtrl(c('s'), mode === 'softmax');
      const gp = genPairs(18, 64, d, d), K = orto ? orthogonalize(gp.K, d) : gp.K, V = gp.V;
      const curves = MODES.map(([m]) => { const p = prmOf(m, mode, ui), key = [d, orto, m, p.beta, p.alpha, p.s].join('|'); if (!curveCache.has(key)) curveCache.set(key, memoryCurve(K, V, 64, m, p)); return curveCache.get(key); });
      const prm = prmOf(mode, mode, ui), run = memoryRun(K, V, N, mode, prm);
      st = { d, N, mode, orto, K, V, curves, prm, run };
      heatP.setHeight(mode === 'softmax' ? Math.max(120, Math.min(300, 30 + N * 6)) : (heatP.w < 520 ? Math.round((heatP.w - 30) / 2) + 44 : 260));
      curveP.redraw(); perP.redraw();
      const memState = d * d, memSm = N * (d + d);
      r('out').innerHTML = stat(fx(run.err, 3), `galat relatif rata-rata (N = ${N})`, run.err < 0.05 ? 'good' : run.err > 0.5 ? 'bad' : '')
        + stat(pct(run.acc, 0), 'pasangan dikenali (argmax kosinus)', 'cyan')
        + stat(mode === 'softmax' ? idn(memSm, 0) : idn(memState, 0), mode === 'softmax' ? `angka disimpan: N × (d + d_v), tumbuh` : 'angka di state: d × d_v, tetap', 'acc')
        + stat(N <= d ? `N ≤ d (${N} ≤ ${d})` : `N > d (${N} > ${d})`, orto ? 'key ortogonal sampai key ke-d' : 'key acak: interferensi sejak N = 2');
    };
    c('plus').addEventListener('click', () => { const s = c('N'); s.value = Math.min(64, +s.value + 1); VAI.refreshControls(el); compute(); });
    c('reset').addEventListener('click', () => { c('N').value = 1; VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 30));
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c]') && e.target.type !== 'range') compute(); });
    compute();
  });

  /* =====================================================================
     Lab 4 — Peta jenis layer dari config resmi (sidecar riset peta_layer + aset konfig-model)
     ===================================================================== */
  const PETA = [
    { id: 'gpt-oss-20b', name: 'gpt-oss-20b', repo: 'openai/gpt-oss-20b', sha: '6cee5e8', date: '2025-08-04', lic: 'apache-2.0', field: 'layer_types', L: 24, pola: 'SFSFSFSFSFSFSFSFSFSFSFSF', maxpos: 131072, note: 'sliding_window 128; berselang 1 : 1', aset: 'gpt-oss-20b', vendor: 'OpenAI' },
    { id: 'gemma4', name: 'Gemma 4 31B-it', repo: 'google/gemma-4-31B-it', sha: '842da37', date: '2026-03-11', lic: 'apache-2.0', field: 'text_config.layer_types', L: 60, pola: 'SSSSSF'.repeat(10), maxpos: 262144, note: 'sliding_window 1024; 5 lokal : 1 global', aset: 'gemma-4-31b-it', vendor: 'Google' },
    { id: 'qwen3next', name: 'Qwen3-Next-80B-A3B', repo: 'Qwen/Qwen3-Next-80B-A3B-Instruct', sha: '9c7f2fb', date: '2025-09-09', lic: 'apache-2.0', field: 'full_attention_interval (4)', L: 48, pola: 'LLLF'.repeat(12), maxpos: 262144, note: 'tanpa layer_types di config.json; transformers menurunkannya dari full_attention_interval', vendor: 'Qwen' },
    { id: 'qwen35', name: 'Qwen3.5-397B-A17B', repo: 'Qwen/Qwen3.5-397B-A17B', sha: '8472618', date: '2026-02-16', lic: 'apache-2.0', field: 'text_config.layer_types', L: 60, pola: 'LLLF'.repeat(15), maxpos: 262144, note: 'Gated DeltaNet 16 / 64 head × 128 + gated attention 2 KV head × 256', aset: 'qwen3.5-397b-a17b', vendor: 'Qwen' },
    { id: 'qwen4', name: 'Qwen4-35B-A3B', repo: 'Qwen/Qwen4-35B-A3B', sha: 'c93e56b', date: '2026-12-03', lic: 'apache-2.0', field: 'text_config.layer_types + indexer_*', L: 40, pola: 'LLLI'.repeat(10), maxpos: 1048576, note: 'layer "full_attention" memakai QSA: indexer 4 head × 128, micro-blok 4, anggaran 2.048 token', aset: 'qwen4-35b-a3b', vendor: 'Qwen' },
    { id: 'kimilinear', name: 'Kimi-Linear-48B-A3B', repo: 'moonshotai/Kimi-Linear-48B-A3B-Instruct', sha: 'e1df551', date: '2025-10-30', lic: 'mit', field: 'linear_attn_config.kda_layers / full_attn_layers (berbasis 1)', L: 27, pola: 'KKKF'.repeat(6) + 'KKF', maxpos: null, base1: true, note: 'layer F = MLA tanpa RoPE (NoPE); config tidak menulis max_position_embeddings', vendor: 'Moonshot' },
    { id: 'kimik3', name: 'Kimi K3', repo: 'moonshotai/Kimi-K3', sha: '0352df4', date: '2026-06-13', lic: 'other', field: 'text_config.linear_attn_config (berbasis 1)', L: 93, pola: 'KKKF'.repeat(23) + 'F', maxpos: 1048576, base1: true, note: '69 KDA + 24 MLA (mla_use_nope); layer 92 dan 93 (berbasis 1) sama-sama penuh', aset: 'kimi-k3', vendor: 'Moonshot' },
    { id: 'dsv32', name: 'DeepSeek-V3.2', repo: 'deepseek-ai/DeepSeek-V3.2', sha: 'a7e62ac', date: '2025-12-01', lic: 'mit', field: 'index_topk / index_n_heads (semua layer)', L: 61, pola: 'I'.repeat(61), maxpos: 163840, note: 'DSA di atas MLA; indexer 64 head × 128, top-2.048 token', vendor: 'DeepSeek' },
    { id: 'dsv4pro', name: 'DeepSeek-V4-Pro', repo: 'deepseek-ai/DeepSeek-V4-Pro', sha: 'b5968e9', date: '2026-04-22', lic: 'mit', field: 'compress_ratios (entri terakhir = layer MTP, dibuang)', L: 61, pola: 'HH' + 'CH'.repeat(29) + 'C', maxpos: 1048576, note: 'sliding_window 128 di semua layer; index_topk 1.024', vendor: 'DeepSeek' },
    { id: 'dsv4flash', name: 'DeepSeek-V4-Flash', repo: 'deepseek-ai/DeepSeek-V4-Flash', sha: '60d8d70', date: '2026-04-22', lic: 'mit', field: 'compress_ratios (entri terakhir = layer MTP, dibuang)', L: 43, pola: 'WW' + 'CH'.repeat(20) + 'C', maxpos: 1048576, note: 'sliding_window 128 di semua layer; index_topk 512', aset: 'deepseek-v4-flash', vendor: 'DeepSeek' },
    { id: 'm1', name: 'MiniMax-M1-80k', repo: 'MiniMaxAI/MiniMax-M1-80k', sha: '8d1494b', date: '2025-06-13', lic: 'apache-2.0', field: 'attn_type_list (0 lightning, 1 softmax)', L: 80, pola: 'NNNNNNNF'.repeat(10), maxpos: 10240000, note: 'satu blok softmax tiap tujuh blok lightning; max_position_embeddings di config 10.240.000', vendor: 'MiniMax' },
    { id: 'm2', name: 'MiniMax-M2', repo: 'MiniMaxAI/MiniMax-M2', sha: '2a61046', date: '2025-10-22', lic: 'other', field: 'attn_type_list (semua 1)', L: 62, pola: 'F'.repeat(62), maxpos: 196608, note: 'kembali ke attention penuh (blog MiniMax 29 Okt 2025)', vendor: 'MiniMax' },
    { id: 'm3', name: 'MiniMax-M3', repo: 'MiniMaxAI/MiniMax-M3', sha: '8f11016', date: '2026-06-02', lic: 'other', field: 'text_config.sparse_attention_config.sparse_attention_freq', L: 60, pola: 'FFF' + 'I'.repeat(57), maxpos: 1048576, note: 'MSA: blok 128, top-16 blok per grup GQA, 4 head indexer × 128, 1 blok lokal', aset: 'minimax-m3', vendor: 'MiniMax' },
    { id: 'mistral4', name: 'Mistral Large 4', repo: 'mistralai/Mistral-Large-4-1T-A52B', sha: '6c0166e', date: '2026-09-30', lic: 'other', field: 'text_config.layer_types + indexer_types', L: 72, pola: 'I'.repeat(72), maxpos: 1048576, idx: 'fffffffffffffffffssffssffssffssffssffssffssffssffssffssffssffssffssffssf', note: 'indexer full 44 / shared 28 (shared = memakai ulang top-k layer full sebelumnya); MLA kv_lora_rank 512', aset: 'mistral-large-4', vendor: 'Mistral' },
    { id: 'glm54', name: 'GLM-5.4', repo: 'zai-org/GLM-5.4', sha: 'e123c58', date: '2026-12-01', lic: 'other', field: 'text_config.layer_types + indexer_types', L: 78, pola: 'I'.repeat(78), maxpos: 1048576, idx: 'fff' + 'sssf'.repeat(18) + 'sss', note: 'indexer full 21 / shared 57; field loop_* belum dibaca dari kode; glm_loop belum ada di transformers 5.27.1', aset: 'glm-5.4', vendor: 'Zhipu (Z.ai)' },
    { id: 'nemotron', name: 'Nemotron-Cascade-3-30B-A3B', repo: 'nvidia/Nemotron-Labs-Cascade-3-30B-A3B', sha: '382ac0c', date: '2026-12-18', lic: 'other', field: 'hybrid_override_pattern', L: 52, pola: 'MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME', maxpos: 1048576, note: 'M = Mamba-2, E = MoE, * = attention (konvensi NemotronH); rincian SSM di M21', vendor: 'NVIDIA' },
  ];
  const LETTER = {
    F: ['attention penuh', '--violet', null], S: ['jendela geser (lokal)', '--cyan', null], W: ['jendela 128 saja (tanpa KV terkompresi)', '--cyan', 'strip'],
    L: ['linear: Gated DeltaNet', '--green', null], K: ['linear: KDA (gerbang per kanal)', '--green', 'strip'], N: ['linear: lightning attention', '--green', 'dot'],
    I: ['attention jarang ber-indexer', '--yellow', null], C: ['CSA: KV dimampatkan 4× + top-k', '--orange', null], H: ['HCA: KV dimampatkan 128×, padat', '--red', null],
    M: ['Mamba-2 (state-space model, M21)', '--accent', null], E: ['blok MoE tanpa mixer urutan', '--muted', null], '*': ['attention penuh (GQA)', '--violet', null],
  };
  const HF_TAFSIR = {   // tafsiran transformers 5.27.1 (code/introspeksi_arsitektur.py bagian B, dijalankan 25 Des 2026)
    F: 'full_attention', S: 'sliding_attention', W: 'sliding_attention', L: 'linear_attention', K: 'linear_attention', I: 'indexed_attention', C: 'compressed_sparse_attention', H: 'heavily_compressed_attention', M: 'linear_attention', E: 'moe', '*': 'full_attention',
  };
  const HF_GAGAL = { m1: 'model_type minimax_m1 tidak terdaftar di transformers 5.27.1', m2: 'tanpa layer_types (semua layer sejenis)', glm54: 'model_type glm_loop tidak terdaftar di transformers 5.27.1' };
  /** turunkan pola huruf dari config.json mentah di aset konfig-model (9 model) */
  const polaDariAset = (m) => {
    const A = VAI.assets && VAI.assets['konfig-model']; if (!A || !m.aset) return null;
    const ent = A.paket_konfigurasi.model.find((x) => x.id === m.aset); if (!ent) return null;
    const c = ent.config, tc = c.text_config || c;
    if (m.id === 'kimik3') { const la = tc.linear_attn_config, n = tc.num_hidden_layers, s = Array(n).fill('?'); la.kda_layers.forEach((i) => { s[i - 1] = 'K'; }); la.full_attn_layers.forEach((i) => { s[i - 1] = 'F'; }); return { pola: s.join(''), raw: `kda_layers [${la.kda_layers.slice(0, 6).join(', ')}, …] · full_attn_layers [${la.full_attn_layers.join(', ')}]` }; }
    if (m.id === 'dsv4flash') { const cr = c.compress_ratios; return { pola: cr.slice(0, -1).map((x) => (x === 0 ? 'W' : x === 4 ? 'C' : 'H')).join(''), raw: `compress_ratios [${cr.slice(0, 8).join(', ')}, …, ${cr.slice(-3).join(', ')}] (${cr.length} entri, ${tc.num_hidden_layers} layer)` }; }
    if (m.id === 'm3') { const f = tc.sparse_attention_config.sparse_attention_freq; return { pola: f.map((x) => (x ? 'I' : 'F')).join(''), raw: `sparse_attention_freq [${f.slice(0, 6).join(', ')}, …] · block_size ${tc.sparse_attention_config.sparse_block_size} · topk_blocks ${tc.sparse_attention_config.sparse_topk_blocks}` }; }
    const lt = tc.layer_types; if (!lt) return null;
    const hasIdx = tc.indexer_budget != null;
    const map = { sliding_attention: 'S', full_attention: hasIdx ? 'I' : 'F', linear_attention: 'L', indexed_attention: 'I' };
    return { pola: lt.map((t) => map[t] || '?').join(''), raw: `layer_types: ${Object.entries(lt.reduce((o, t) => { o[t] = (o[t] || 0) + 1; return o; }, {})).map(([t, n]) => `${n}× ${t}`).join(', ')}${hasIdx ? ` · indexer_budget ${tc.indexer_budget}, indexer_compress_ratio ${tc.indexer_compress_ratio}` : ''}${tc.indexer_types ? ` · indexer_types: ${tc.indexer_types.filter((x) => x === 'full').length} full / ${tc.indexer_types.filter((x) => x === 'shared').length} shared` : ''}` };
  };
  const countOf = (s) => s.split('').reduce((o, ch) => { o[ch] = (o[ch] || 0) + 1; return o; }, {});
  const ringkasPola = (s) => Object.entries(countOf(s)).map(([ch, n]) => `${n} ${ch}`).join(' : ');

  VAI.lab('lab-peta-layer', (el) => {
    const { c, r } = kit(el); let rows = [], hoverRow = -1, picked = 'qwen4';
    const patterns = {}; PETA.forEach((m) => { const d = polaDariAset(m); patterns[m.id] = d; });
    const stripes = {};
    const fillFor = (ctx, ch, theme) => { const [, col, pat] = LETTER[ch] || ['?', '--muted', null], base = VAI.css(col) || theme.muted; if (!pat) return base; const key = ch + base + theme.dark; if (!stripes[key]) { const cv = document.createElement('canvas'); cv.width = cv.height = 6; const g = cv.getContext('2d'); g.fillStyle = base; g.fillRect(0, 0, 6, 6); g.fillStyle = theme.dark ? 'rgba(0,0,0,.42)' : 'rgba(255,255,255,.55)'; if (pat === 'strip') { g.beginPath(); g.moveTo(0, 6); g.lineTo(6, 0); g.lineTo(6, 2); g.lineTo(2, 6); g.closePath(); g.fill(); g.fillRect(0, 0, 1.5, 1.5); } else { g.beginPath(); g.arc(3, 3, 1.4, 0, 6.3); g.fill(); } stripes[key] = ctx.createPattern(cv, 'repeat'); } return stripes[key]; };
    const order = () => { const mode = c('urut').value, only1m = c('only1m').checked; let list = PETA.filter((m) => !only1m || (m.maxpos != null && m.maxpos >= 1048576)); if (mode === 'tanggal') list.sort((a, b) => a.date.localeCompare(b.date)); else if (mode === 'layer') list.sort((a, b) => b.L - a.L); else list.sort((a, b) => a.vendor.localeCompare(b.vendor) || a.date.localeCompare(b.date)); return list; };
    const plot = Plot.mount(r('peta'), ({ ctx, w, h, theme }) => {
      const list = order(), narrow = w < 640, tafsir = c('hf').checked, labW = narrow ? 0 : 214, rowH = narrow ? 40 : 24, x0 = 8 + labW, bandW = w - x0 - (narrow ? 8 : 92), top = 8;
      rows = [];
      list.forEach((m, k) => {
        const y = top + k * rowH, by = narrow ? y + 17 : y + 4, bh = narrow ? 16 : 16, n = m.L, cw = bandW / n;
        const nameTxt = `${m.name} · ${m.date.slice(0, 7)} · ${m.lic}`;
        Plot.text(ctx, Plot.fitText(ctx, narrow ? [nameTxt, m.name] : [nameTxt, `${m.name} · ${m.date.slice(0, 7)}`, m.name], narrow ? w - 16 : labW - 8, { size: 11.5, theme, weight: m.id === picked ? 700 : 500 }), 8, narrow ? y + 12 : y + 16, { theme, size: 11.5, color: m.id === picked ? theme.accent : theme.ink2, weight: m.id === picked ? 700 : 500 });
        for (let i = 0; i < n; i++) { const ch = m.pola[i]; ctx.fillStyle = fillFor(ctx, ch, theme); ctx.fillRect(x0 + i * cw, by, Math.max(0.6, cw - (cw > 3 ? 0.8 : 0)), bh); }
        if (m.idx) { for (let i = 0; i < n; i++) if (m.idx[i] === 's') { ctx.fillStyle = theme.dark ? 'rgba(0,0,0,.45)' : 'rgba(255,255,255,.6)'; ctx.fillRect(x0 + i * cw, by + bh * 0.55, Math.max(0.6, cw - (cw > 3 ? 0.8 : 0)), bh * 0.45); } }
        if (tafsir && HF_GAGAL[m.id]) { ctx.save(); ctx.fillStyle = theme.dark ? 'rgba(11,13,18,.55)' : 'rgba(246,245,241,.6)'; ctx.fillRect(x0, by, bandW, bh); ctx.restore(); Plot.text(ctx, HF_GAGAL[m.id].startsWith('tanpa') ? 'tanpa layer_types' : 'tidak terdaftar', x0 + 6, by + 12, { theme, size: 10.5, color: theme.ink, weight: 650 }); }
        if (m.id === picked) { ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.5; ctx.strokeRect(x0 - 1.5, by - 1.5, bandW + 3, bh + 3); }
        if (!narrow) Plot.text(ctx, ringkasPola(m.pola).length > 12 ? `${m.L} layer` : ringkasPola(m.pola), w - 86, y + 16, { theme, size: 10.5, mono: true });
        rows.push({ m, y0: y, y1: y + rowH, by, bh, x0, cw });
      });
    }, { height: 420 });
    const resize = () => { const list = order(), narrow = plot.w < 640; plot.setHeight(16 + list.length * (narrow ? 40 : 24)); };
    const detail = () => {
      const m = PETA.find((x) => x.id === picked), d = patterns[m.id], cnt = countOf(m.pola), tafsir = c('hf').checked;
      const cocok = d ? (d.pola === m.pola ? '<span style="color:var(--green)">✓ cocok dengan config.json di aset konfig-model</span>' : '<span style="color:var(--red)">✗ beda dengan aset</span>') : '<span class="muted">config tidak ada di aset; pola dari sidecar riset (config.json resmi, salinan di code/config_resmi/)</span>';
      const it = (k, v) => `<div class="m18-kv"><span>${k}</span>${v}</div>`;
      r('info').innerHTML = `<h4>${esc(m.name)}</h4>${it('repo', `<code>${esc(m.repo)}</code> @ <code>${m.sha}</code>`)}${it('dibuat · lisensi', `${m.date} · ${esc(m.lic)}`)}${it('field', `<code>${esc(m.field)}</code>`)}${it('susunan', Object.entries(cnt).map(([ch, n]) => `${n} × ${esc(LETTER[ch][0])}${tafsir ? ` → <code>${HF_TAFSIR[ch]}</code>` : ''}`).join('<br>'))}${it('max_position_embeddings', m.maxpos ? idn(m.maxpos, 0) : '— (tidak ada di config)')}${d ? it('config mentah (aset)', `<code>${esc(d.raw)}</code>`) : ''}${tafsir && HF_GAGAL[m.id] ? it('transformers 5.27.1', esc(HF_GAGAL[m.id])) : ''}<p class="small mb0">${cocok}</p><p class="small muted mb0">${esc(m.note)}</p>`;
    };
    const readout = () => {
      const list = order(), types = (m) => new Set(m.pola.split('').filter((ch) => ch !== 'E')).size;
      const hyb = list.filter((m) => types(m) >= 2).length, pure = list.filter((m) => /^F+$/.test(m.pola)).length, lin = list.filter((m) => /[LKN]/.test(m.pola)).length, idx = list.filter((m) => /[IC]/.test(m.pola)).length;
      const asetOk = PETA.filter((m) => patterns[m.id]).filter((m) => patterns[m.id].pola === m.pola).length, asetN = PETA.filter((m) => patterns[m.id]).length;
      r('out').innerHTML = stat(idn(list.length, 0), 'model ditampilkan', 'acc') + stat(idn(hyb, 0), '≥ 2 jenis mixer (hibrida)') + stat(idn(pure, 0), 'seluruhnya attention penuh', 'cyan') + stat(idn(lin, 0) + ' / ' + idn(idx, 0), 'punya layer linear / ber-indexer') + stat(`${asetOk}/${asetN}`, 'pola sama dengan config di aset', asetOk === asetN ? 'good' : 'bad');
    };
    const tipEl = r('tip');
    const hit = (e) => { const p = plot.pos(e); return rows.find((rw) => p.y >= rw.by - 2 && p.y <= rw.by + rw.bh + 2 && p.x >= rw.x0 && p.x <= rw.x0 + rw.cw * rw.m.L) || null; };
    plot.canvas.addEventListener('pointermove', (e) => {
      const rw = hit(e); if (!rw) { tipEl.style.display = 'none'; return; }
      const p = plot.pos(e), i = Math.min(rw.m.L - 1, Math.floor((p.x - rw.x0) / rw.cw)), ch = rw.m.pola[i], tafsir = c('hf').checked;
      tipEl.innerHTML = `<b>${esc(rw.m.name)} · layer ${i}</b>${rw.m.base1 ? ` (config menulis ${i + 1}: berbasis 1)` : ''}<br>${esc(LETTER[ch][0])}${rw.m.idx ? ` · indexer ${rw.m.idx[i] === 'f' ? 'full' : 'shared'}` : ''}${tafsir ? `<br><code>${HF_GAGAL[rw.m.id] ? esc(HF_GAGAL[rw.m.id]) : HF_TAFSIR[ch]}</code>` : ''}<br><span style="color:var(--muted)">field: ${esc(rw.m.field)}</span>`;
      tipEl.style.display = 'block'; const box = el.querySelector('.lab-stage').getBoundingClientRect(), tw = tipEl.offsetWidth; let x = e.clientX - box.left + 14; if (x + tw > box.width - 6) x = e.clientX - box.left - tw - 14; tipEl.style.left = Math.max(4, x) + 'px'; tipEl.style.top = (e.clientY - box.top + 14) + 'px';
    });
    plot.canvas.addEventListener('pointerleave', () => { tipEl.style.display = 'none'; });
    plot.canvas.addEventListener('click', (e) => { const p = plot.pos(e), rw = rows.find((x) => p.y >= x.y0 && p.y < x.y1); if (rw) { picked = rw.m.id; plot.redraw(); detail(); } });
    const all = () => { resize(); plot.redraw(); detail(); readout(); };
    el.addEventListener('change', all);
    new ResizeObserver(() => resize()).observe(r('peta'));
    all();
  });

  /* =====================================================================
     Lab 5 — Biaya sejuta token (port code/biaya_sejuta.py)
     ===================================================================== */
  const L_ = {
    full: (T, nh, nkv, dh, b) => ({ cache: 2 * nkv * dh * b * T, flops: 4 * nh * dh * T }),
    sliding: (T, nh, nkv, dh, W, b) => { const n = Math.min(T, W); return { cache: 2 * nkv * dh * b * n, flops: 4 * nh * dh * n }; },
    mla: (T, nh, b) => ({ cache: (512 + 64) * b * T, flops: 2 * nh * (2 * 512 + 64) * T }),
    dsa: (T, nh, b) => ({ cache: (512 + 64) * b * T + 128 * T, flops: 2 * nh * (2 * 512 + 64) * Math.min(T, 2048) + 2 * 64 * 128 * T }),
    csa: (T, nh, k) => { const nc = Math.floor(T / 4); return { cache: nc * (576 + 128) + Math.min(T, 128) * 576, flops: 4 * nh * 512 * (Math.min(nc, k) + Math.min(T, 128)) + 2 * 64 * 128 * nc }; },
    hca: (T, nh) => { const nc = Math.floor(T / 128); return { cache: nc * 576 + Math.min(T, 128) * 576, flops: 4 * nh * 512 * (nc + Math.min(T, 128)) }; },
    swa4: (T, nh) => ({ cache: Math.min(T, 128) * 576, flops: 4 * nh * 512 * Math.min(T, 128) }),
    msa: (T, nh, nkv, dh, b) => ({ cache: 2 * nkv * dh * b * T + 128 * b * T, flops: 4 * nh * dh * Math.min(T, 2048) + 2 * 4 * 128 * T }),
    qsa: (T, nh, nkv, dh, b) => ({ cache: 2 * nkv * dh * b * T + 128 * b * Math.floor(T / 4), flops: 4 * nh * dh * Math.min(T, 2048 + 3) + 2 * 4 * 128 * Math.floor(T / 4) }),
    gdn: (T, Hv, conv) => ({ cache: Hv * 128 * 128 * 4 + conv * 3 * 2, flops: 7 * Hv * 128 * 128 }),
  };
  const PRESET = [
    { id: 'llama31_8b', label: 'Llama 3.1 8B (GQA penuh, acuan)', N: 8.03e9, ctx: 131072, layers: (T, b) => [[32, L_.full(T, 32, 8, 128, b)]] },
    { id: 'gemma4_31b', label: 'Gemma 4 31B (50 jendela + 10 penuh)', N: null, ctx: 262144, layers: (T, b) => [[50, L_.sliding(T, 32, 16, 256, 1024, b)], [10, L_.full(T, 32, 4, 512, b)]] },
    { id: 'qwen35_397b', label: 'Qwen3.5-397B-A17B (45 GDN + 15 penuh)', N: 17e9, ctx: 262144, layers: (T, b) => [[15, L_.full(T, 32, 2, 256, b)], [45, L_.gdn(T, 64, 2 * 16 * 128 + 64 * 128)]] },
    { id: 'qwen4_35b', label: 'Qwen4-35B-A3B (30 GDN + 10 QSA)', N: 3e9, ctx: 1048576, layers: (T, b) => [[10, L_.qsa(T, 16, 2, 256, b)], [30, L_.gdn(T, 32, 2 * 16 * 128 + 32 * 128)]] },
    { id: 'kimi_linear_48b', label: 'Kimi-Linear-48B-A3B (20 KDA + 7 MLA)', N: 3e9, ctx: null, layers: (T, b) => [[7, L_.mla(T, 32, b)], [20, L_.gdn(T, 32, 3 * 32 * 128)]] },
    { id: 'deepseek_v32', label: 'DeepSeek-V3.2 (61 DSA)', N: 37e9, ctx: 163840, layers: (T, b) => [[61, L_.dsa(T, 128, b)]] },
    { id: 'deepseek_v4_pro', label: 'DeepSeek-V4-Pro (30 CSA + 31 HCA)', N: 49e9, ctx: 1048576, v4: true, layers: (T) => [[31, L_.hca(T, 128)], [30, L_.csa(T, 128, 1024)]] },
    { id: 'deepseek_v4_flash', label: 'DeepSeek-V4-Flash (2 jendela + 21 CSA + 20 HCA)', N: 13e9, ctx: 1048576, v4: true, layers: (T) => [[2, L_.swa4(T, 64)], [21, L_.csa(T, 64, 512)], [20, L_.hca(T, 64)]] },
    { id: 'minimax_m3', label: 'MiniMax-M3 (3 penuh + 57 MSA)', N: null, ctx: 1048576, layers: (T, b) => [[3, L_.full(T, 64, 4, 128, b)], [57, L_.msa(T, 64, 4, 128, b)]] },
  ];
  const costOf = (id, T, bKV = 2) => { const p = PRESET.find((x) => x.id === id); let cache = 0, fl = 0; p.layers(T, bKV).forEach(([n, l]) => { cache += n * l.cache; fl += n * l.flops; }); return { cache, cacheGiB: cache / GIB, attn: fl, total: p.N ? fl + 2 * p.N : null, p }; };
  const msaAvg = (T) => { const sFull = 32768 * T * (T + 1) / 2, sMain = 32768 * (2048 * 2049 / 2 + (T - 2048) * 2048), sIdx = 1024 * T * (T + 1) / 2; return sFull / (sMain + sIdx); };
  const KLAIM = [
    { vendor: 'DeepSeek', model: 'DeepSeek-V4-Pro / V4-Flash', tgl: '26 Apr 2026', url: 'https://arxiv.org/abs/2606.19348', q: 'In the one-million-token context setting, DeepSeek-V4-Pro requires only 27% of single-token inference FLOPs and 10% of KV cache compared with DeepSeek-V3.2.', kond: 'konteks 1M; FLOPs dalam "equivalent FP8 FLOPs"; V4-Flash: 10% FLOPs dan 7% KV cache', cek: () => { const a = costOf('deepseek_v32', 1048576), p = costOf('deepseek_v4_pro', 1048576), f = costOf('deepseek_v4_flash', 1048576); return `model kasar: V4-Pro/V3.2 FLOPs ${fx(p.total / a.total, 2)}, cache ${fx(p.cache / a.cache, 2)}; V4-Flash ${fx(f.total / a.total, 2)} dan ${fx(f.cache / a.cache, 2)}. Pada 4K: V4-Pro/V3.2 FLOPs ${fx(costOf('deepseek_v4_pro', 4096).total / costOf('deepseek_v32', 4096).total, 2)}.`; } },
    { vendor: 'DeepSeek', model: 'DeepSeek-V4', tgl: '26 Apr 2026', url: 'https://arxiv.org/abs/2606.19348', q: 'Taking BF16 GQA8 … with a head dimension of 128 as the baseline … the KV cache size of DeepSeek-V4 series can be dramatically reduced to approximately 2% times of that baseline in the 1M-context setting.', kond: 'pembanding hipotetis GQA 8 KV head, d 128, bf16; konteks 1M', cek: () => `model kasar: V4-Pro vs GQA8 61 layer = ${pct(costOf('deepseek_v4_pro', 1048576).cache / (61 * 2 * 8 * 128 * 2 * 1048576), 2)}` },
    { vendor: 'MiniMax', model: 'MSA (model 109B; dirilis di MiniMax-M3)', tgl: '11 Jun 2026', url: 'https://arxiv.org/abs/2606.13392', q: 'MSA performs on par with GQA while reducing per-token attention compute by 28.4x at 1M context. Paired with our co-designed kernel, MSA achieves 14.2x prefill and 7.6x decoding wall-clock speedups on H800.', kond: 'model 109B dilatih dari nol 3T token; konteks 1M; kernel khusus; H800', cek: () => `dimensi MiniMax-M3, rata-rata prefill: ${fx(msaAvg(1e6), 1)}× (T = 10⁶), ${fx(msaAvg(1048576), 1)}× (T = 2²⁰); tanpa biaya indexer, dirata-rata dengan cara yang sama: 244× dan 256× (488× hanya untuk satu query di posisi 10⁶)` },
    { vendor: 'Moonshot AI', model: 'Kimi Linear 48B-A3B', tgl: '30 Okt 2025', url: 'https://arxiv.org/abs/2510.26692', q: 'reducing KV cache usage by up to 75% and achieving up to 6 times decoding throughput for a 1M context', kond: 'pembanding MLA penuh dengan resep training identik (1,4T token); TPOT 1,84 ms vs 11,48 ms pada 1M token', cek: () => 'tidak dicek ulang dengan model biaya (pembandingnya model MLA penuh internal yang tidak dirilis)' },
    { vendor: 'Alibaba Qwen', model: 'Qwen3-Next-80B-A3B', tgl: 'repo 9 Sep 2025', url: 'https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct', q: 'Qwen3-Next-80B-A3B-Base outperforms Qwen3-32B-Base on downstream tasks with 10% of the total training cost and with 10 times inference throughput for context over 32K tokens.', kond: 'pembanding model dense Qwen3-32B; konteks > 32K. Model card yang sama: "The efficiency or throughput improvement depends highly on the implementation." (dicek 25 Des 2026)', cek: () => 'tidak dicek; The Batch (17 Sep 2025) menulis 3× dan 10× tanpa menjelaskan asal angkanya' },
    { vendor: 'DeepSeek', model: 'DeepSeek-V3.2-Exp', tgl: '29 Sep 2025', url: 'https://api-docs.deepseek.com/news/news250929', q: 'API prices cut by 50%+!', kond: 'harga API adalah keputusan bisnis, bukan pengukuran biaya', cek: () => 'tidak sama dengan rasio FLOPs mana pun di model biaya' },
    { vendor: 'MiniMax', model: 'MiniMax-M1', tgl: '16 Jun 2025', url: 'https://arxiv.org/abs/2506.13585', q: 'compared to DeepSeek R1, M1 consumes less than 50% of the FLOPs at a generation length of 64K tokens, and approximately 25% of the FLOPs at a length of 100K tokens.', kond: 'FLOPs teoretis vs DeepSeek R1; panjang generasi 64K / 100K', cek: () => 'tidak dicek; MiniMax-M2 kemudian kembali ke attention penuh (bagian 8)' },
  ];

  VAI.lab('lab-biaya-sejuta', (el) => {
    const { c, r } = kit(el); let st = null;
    const opts = PRESET.map((p) => `<option value="${p.id}">${esc(p.label)}</option>`).join('');
    c('pa').innerHTML = opts; c('pb').innerHTML = opts; c('pa').value = 'deepseek_v4_pro'; c('pb').value = 'deepseek_v32';
    const xs = []; for (let e = 10; e <= 20.0001; e += 0.25) xs.push(Math.round(2 ** e));
    const chart = (role, key, ylabel, ylim) => Plot.mount(r(role), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const ia = { label: 'A: ' + st.A.p.label.split(' (')[0], color: theme.accent }, ib = { label: 'B: ' + st.B.p.label.split(' (')[0], color: theme.cyan }, io = { label: 'preset lain', color: theme.line2 };
      const items = [ia, ib, io], rows = Plot.legendRows(ctx, items, w - 56, theme).length;
      const a = Plot.area(w, h, { l: 52, r: 10, t: 20 + 16 * rows + 4, b: 36 });
      Plot.text(ctx, ylabel, 8, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.legendWrap(ctx, items, a.x0, 32, w - a.x0 - 8, theme);
      const { sx, sy } = Plot.axes(ctx, a, { x: [1024, 1048576], y: ylim, xlog: true, ylog: true, theme, xticks: [1024, 8192, 65536, 1048576], xfmt: fmtT, xlabel: 'panjang konteks T' });
      PRESET.forEach((p) => { if (p.id === st.A.p.id || p.id === st.B.p.id) return; if (key === 'total' && !p.N) return; Plot.line(ctx, xs, xs.map((t) => { const v = costOf(p.id, t, st.b)[key]; return key === 'cache' ? v * st.batch / GIB : v; }), sx, sy, { color: theme.line2, width: 1.2, clip: a }); });
      [[st.B, theme.cyan], [st.A, theme.accent]].forEach(([res, col]) => { if (key === 'total' && !res.p.N) return; Plot.line(ctx, xs, xs.map((t) => { const v = costOf(res.p.id, t, st.b)[key]; return key === 'cache' ? v * st.batch / GIB : v; }), sx, sy, { color: col, width: 2.8, clip: a }); });
      const X = sx(st.T); ctx.save(); ctx.strokeStyle = theme.ink2; ctx.globalAlpha = 0.5; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(X, a.y0); ctx.lineTo(X, a.y1); ctx.stroke(); ctx.restore();
      [[st.A, theme.accent], [st.B, theme.cyan]].forEach(([res, col]) => { const v = res[key]; if (v == null) return; Plot.dot(ctx, X, sy(key === 'cache' ? v * st.batch / GIB : v), 4.5, col, theme.bg); });
    }, { height: 280 });
    const cacheP = chart('cache', 'cache', 'cache satu batch (GiB, log)', [0.005, 20000]), flopP = chart('flops', 'attn', 'FLOPs mixer per token (log)', [1e8, 1e13]);
    const claims = () => { r('klaim').innerHTML = KLAIM.map((k) => `<div class="m18-claim"><b class="k">klaim vendor · ${esc(k.vendor)}</b><br><b>${esc(k.model)}</b><br><q>${esc(k.q)}</q><span class="c">${esc(k.kond)} · <a href="${k.url}" target="_blank" rel="noopener">sumber</a>, ${esc(k.tgl)}</span><span class="cek">Cek modul: ${esc(k.cek())}</span></div>`).join(''); };
    const compute = () => {
      const T = 2 ** +c('T').value, batch = +c('batch').value, b = segVal(c('byte')) === 'fp8' ? 1 : 2;
      const out = c('T').closest('.ctrl').querySelector('output'); if (out) out.textContent = idn(T, 0);
      const A = costOf(c('pa').value, T, b), B = costOf(c('pb').value, T, b);
      st = { T, batch, b, A, B };
      cacheP.redraw(); flopP.redraw();
      const warn = [A, B].filter((x) => x.p.ctx && T > x.p.ctx).map((x) => `${x.p.label.split(' (')[0]}: T di atas konteks config (${idn(x.p.ctx, 0)}), hitungan hipotetis`);
      const v4 = [A, B].filter((x) => x.p.v4 && b === 1).length ? 'Entri DeepSeek-V4 sudah campuran BF16 + FP8 (576 byte); pilihan byte KV tidak mengubahnya.' : '';
      r('honest').innerHTML = [...warn, v4].filter(Boolean).join(' · ');
      const ratio = (x, y) => (x != null && y != null ? fx(x / y, 2) : '—');
      r('out').innerHTML = stat(`${fx(A.cacheGiB * batch, A.cacheGiB * batch < 1 ? 3 : 2)} / ${fx(B.cacheGiB * batch, B.cacheGiB * batch < 1 ? 3 : 2)}`, `cache A / B (GiB, batch ${batch})`, 'acc')
        + stat(ratio(A.cache, B.cache), 'rasio cache A ÷ B', 'cyan')
        + stat(`${sci(A.attn)} / ${sci(B.attn)}`, 'FLOPs mixer per token A / B')
        + stat(A.total && B.total ? `${sci(A.total)} / ${sci(B.total)}` : '—', A.total && B.total ? 'total per token (mixer + 2·N aktif)' : 'total: N aktif resmi tidak tersedia')
        + stat(ratio(A.total, B.total), 'rasio total FLOPs A ÷ B', 'acc');
    };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 40));
    el.addEventListener('change', (e) => { if (e.target.closest('[data-c]') && e.target.type !== 'range') compute(); });
    claims(); compute();
  });

  /* =====================================================================
     selftest — nilai acuan dari riset R18 §7 / sidecar dan skrip Python modul (bukan dari kode lab ini)
     ===================================================================== */
  (VAI.m18 = VAI.m18 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [];
    // lab 1: jumlah pasangan (sidecar lab_pola_sparsity), per query, dan grid = rumus tertutup
    const V1 = [[{ T: 64, W: 8, B: 8, k: 2, m: 4, kc: 4 }, [2080, 484, 736, 980, 704]], [{ T: 256, W: 32, B: 16, k: 4, m: 8, kc: 8 }, [32896, 7696, 12928, 11696, 9464]], [{ T: 4096, W: 128, B: 128, k: 16, m: 4, kc: 512 }, [8390656, 516160, 6162432, 2612288, 2088512]]];
    V1.forEach(([p, ex]) => ['penuh', 'jendela', 'topk', 'hca', 'csa'].forEach((s, k) => out.push(row('lab-pola-sparsity-3d', `pasangan ${s} T ${p.T}`, PAIRS[s](p.T, p), ex[k], 0))));
    [['penuh', 1048576], ['jendela', 128], ['topk', 2048], ['csa', 1152], ['hca', 8320]].forEach(([s, ex]) => out.push(row('lab-pola-sparsity-3d', `per query ${s} T 1.048.576`, PERQ[s](1048576, realParams(s)), ex, 0)));
    out.push(row('lab-pola-sparsity-3d', 'per query HCA T 4.096 = 160', PERQ.hca(4096, realParams('hca')), 160, 0));
    ['topk', 'hca', 'csa'].forEach((s) => { const p = { W: 8, B: 8, k: 2, m: 4, kc: 4 }; out.push(row('lab-pola-sparsity-3d', `grid 3D ${s} T 64 = rumus`, gridPattern(64, s, p).count, PAIRS[s](64, p), 0)); });
    // lab 2: generator dan vektor uji (sidecar lab_indexer)
    const t7 = makeTask(7, 4096);
    out.push(row('lab-indexer', 'q[0] seed 7', t7.q[0], 0.427028, 1e-6), row('lab-indexer', 'K[0][0] seed 7', t7.K[0], 0.156251, 1e-6), row('lab-indexer', 'P[0][0] seed 7', t7.P[0], -0.174379, 1e-6));
    const r1 = runIndexer(t7, 64, 4, 4, 'max'), r2 = runIndexer(t7, 64, 4, 16, 'max'), r3 = runIndexer(t7, 64, 1, 4, 'max'), r4 = runIndexer(t7, 64, 64, 4, 'max');
    out.push(row('lab-indexer', 'seed 7 d_I 4: terpilih [29,31,44,63]', r1.selected.join(',') === '29,31,44,63' ? 1 : 0, 1, 0), row('lab-indexer', 'seed 7 d_I 4: galat', r1.relErr, 1.302099, 1e-5));
    out.push(row('lab-indexer', 'seed 7 d_I 16: terpilih [19,23,30,63]', r2.selected.join(',') === '19,23,30,63' ? 1 : 0, 1, 0), row('lab-indexer', 'seed 7 d_I 16: galat', r2.relErr, 0.036203, 1e-5), row('lab-indexer', 'seed 7 d_I 16: kena', r2.hit ? 1 : 0, 1, 0));
    out.push(row('lab-indexer', 'seed 7 k 1: galat', r3.relErr, 1.116242, 1e-5), row('lab-indexer', 'seed 7 k 64: galat 0', r4.relErr, 0, 1e-12), row('lab-indexer', 'bobot jarum penuh seed 7', r1.wNeedle, 0.962406, 1e-5));
    out.push(row('lab-indexer', 'o_full[0] seed 7', r2.oFull[0], 2.888639, 1e-5), row('lab-indexer', 'o_sparse[0] seed 7 d_I 16', r2.oSparse[0], 2.993062, 1e-5));
    const r5 = runIndexer(makeTask(11, 4096), 128, 16, 2, 'max'), r6 = runIndexer(makeTask(3, 2048), 32, 8, 4, 'max');
    out.push(row('lab-indexer', 'seed 11 B 128 k 16 d_I 2: galat', r5.relErr, 1.123301, 1e-5), row('lab-indexer', 'seed 3 T 2.048: terpilih', r6.selected.join(',') === '13,25,29,34,37,43,62,63' ? 1 : 0, 1, 0), row('lab-indexer', 'seed 3 T 2.048: galat', r6.relErr, 1.199027, 1e-5));
    // lab 3: delta rule (sidecar lab_linear_attention)
    out.push(row('lab-linear-attention', 'Rng(18) normal pertama', VEC.rng(18).normal(), -1.080655019435, 1e-11));
    const S = new Float64Array(4), k1 = [1, 0], k2 = [0, 1]; writeStep(S, k1, [1, 2], 'delta', 1, 1); writeStep(S, k2, [3, -1], 'delta', 1, 1);
    out.push(row('lab-linear-attention', 'S2 = [[1,3],[2,-1]]', Math.abs(S[0] - 1) + Math.abs(S[1] - 3) + Math.abs(S[2] - 2) + Math.abs(S[3] + 1), 0, 1e-12));
    const Sd = new Float64Array(4); writeStep(Sd, k1, [1, 2], 'delta', 1, 1); writeStep(Sd, [0.6, 0.8], [3, -1], 'delta', 1, 1); const rk1 = readS(Sd, k1, 2);
    out.push(row('lab-linear-attention', 'key [0,6;0,8]: delta ambil k1[0] = 2,44', rk1[0], 2.44, 1e-12));
    const Sb = Float64Array.from(S); writeStep(Sb, k1, [-2, 5], 'delta', 0.5, 1); out.push(row('lab-linear-attention', 'β 0,5 timpa: ambil k1[0] = −0,5', readS(Sb, k1, 2)[0], -0.5, 1e-12));
    const Sg = new Float64Array(4); writeStep(Sg, k1, [1, 2], 'delta', 1, 1); writeStep(Sg, k2, [3, -1], 'gated', 1, 0.5); out.push(row('lab-linear-attention', 'α 0,5: ambil k1[1] = 1', readS(Sg, k1, 2)[1], 1, 1e-12));
    const g = genPairs(18, 64, 16, 16), Ko = orthogonalize(g.K, 16), cap = (K, mode, N, prm) => memoryRun(K, g.V, N, mode, Object.assign({}, DEF, prm));
    out.push(row('lab-linear-attention', 'N 16 linear', cap(g.K, 'linear', 16).err, 1.1454, 1e-4), row('lab-linear-attention', 'N 16 delta', cap(g.K, 'delta', 16).err, 0.7334, 1e-4), row('lab-linear-attention', 'N 16 delta ortogonal', cap(Ko, 'delta', 16).err, 0, 1e-10));
    out.push(row('lab-linear-attention', 'N 16 gated 0,95', cap(g.K, 'gated', 16).err, 0.7358, 1e-4), row('lab-linear-attention', 'N 16 softmax s 8', cap(g.K, 'softmax', 16).err, 0.0031, 1e-4), row('lab-linear-attention', 'N 20 delta ortogonal', cap(Ko, 'delta', 20).err, 0.3814, 1e-4));
    out.push(row('lab-linear-attention', 'N 64 delta', cap(g.K, 'delta', 64).err, 1.7228, 1e-4), row('lab-linear-attention', 'N 64 softmax', cap(g.K, 'softmax', 64).err, 0.0172, 1e-4), row('lab-linear-attention', 'dikenali N 32 delta', cap(g.K, 'delta', 32).acc, 0.4375, 1e-9));
    out.push(row('lab-linear-attention', 'dikenali N 32 linear', cap(g.K, 'linear', 32).acc, 0.6875, 1e-9), row('lab-linear-attention', 'β 0,5 N 16', cap(g.K, 'delta', 16, { beta: 0.5 }).err, 0.5609, 1e-4));
    const p24 = cap(g.K, 'delta', 24).per; out.push(row('lab-linear-attention', 'N 24 posisi 0', p24[0], 1.205, 1e-3), row('lab-linear-attention', 'N 24 posisi 23', p24[23], 0, 1e-10));
    out.push(row('lab-linear-attention', 'kurva = run (delta N 16)', memoryCurve(g.K, g.V, 16, 'delta', DEF)[15], 0.7334, 1e-4));
    // lab 4: pola dari aset = sidecar; hitungan
    PETA.filter((m) => m.aset).forEach((m) => { const d = polaDariAset(m); out.push(row('lab-peta-layer', `pola aset = sidecar: ${m.name}`, d && d.pola === m.pola ? 1 : 0, 1, 0)); });
    const cnt = (id, ch) => countOf(PETA.find((m) => m.id === id).pola)[ch] || 0;
    out.push(row('lab-peta-layer', 'Qwen3.5 L 45', cnt('qwen35', 'L'), 45, 0), row('lab-peta-layer', 'Kimi K3 K 69', cnt('kimik3', 'K'), 69, 0), row('lab-peta-layer', 'V4-Pro H 31', cnt('dsv4pro', 'H'), 31, 0), row('lab-peta-layer', 'V4-Flash C 21', cnt('dsv4flash', 'C'), 21, 0));
    out.push(row('lab-peta-layer', 'Mistral L4 indexer full 44', (PETA.find((m) => m.id === 'mistral4').idx.match(/f/g) || []).length, 44, 0), row('lab-peta-layer', 'GLM-5.4 indexer shared 57', (PETA.find((m) => m.id === 'glm54').idx.match(/s/g) || []).length, 57, 0), row('lab-peta-layer', 'Nemotron * 6', cnt('nemotron', '*'), 6, 0));
    out.push(row('lab-peta-layer', 'Kimi-Linear F berbasis 0 terakhir = 26', PETA.find((m) => m.id === 'kimilinear').pola.lastIndexOf('F'), 26, 0), row('lab-peta-layer', 'hanya M2 seluruhnya penuh', PETA.filter((m) => /^F+$/.test(m.pola)).length, 1, 0));
    // lab 5: model biaya (sidecar biaya_skema.vektor_uji)
    const cb = (id, T) => costOf(id, T);
    out.push(row('lab-biaya-sejuta', 'llama31_8b 128K cache GiB', cb('llama31_8b', 131072).cacheGiB, 16, 1e-9), row('lab-biaya-sejuta', 'llama31_8b 128K total', cb('llama31_8b', 131072).total, 84779476736, 1));
    out.push(row('lab-biaya-sejuta', 'qwen35_397b 1M cache byte', cb('qwen35_397b', 1048576).cache, 32404316160, 0), row('lab-biaya-sejuta', 'qwen4_35b 1M cache byte', cb('qwen4_35b', 1048576).cache, 22210314240, 0));
    out.push(row('lab-biaya-sejuta', 'deepseek_v32 1M mixer', cb('deepseek_v32', 1048576).attn, 1082767966208, 0), row('lab-biaya-sejuta', 'deepseek_v4_pro 1M cache byte', cb('deepseek_v4_pro', 1048576).cache, 5687255040, 0));
    out.push(row('lab-biaya-sejuta', 'deepseek_v4_pro 4K total', cb('deepseek_v4_pro', 4096).total, 108863247360, 1), row('lab-biaya-sejuta', 'deepseek_v4_flash 1M mixer', cb('deepseek_v4_flash', 1048576).attn, 113799856128, 0), row('lab-biaya-sejuta', 'minimax_m3 1M cache byte', cb('minimax_m3', 1048576).cache, 144149839872, 0));
    out.push(row('lab-biaya-sejuta', 'kimi_linear_48b 1M mixer', cb('kimi_linear_48b', 1048576).attn, 511174508544, 0), row('lab-biaya-sejuta', 'gemma4_31b 128K cache byte', cb('gemma4_31b', 131072).cache, 11576279040, 0));
    [[4096, 0.964], [131072, 0.553], [1048576, 0.262]].forEach(([T, ex]) => out.push(row('lab-biaya-sejuta', `V4-Pro/V3.2 total FLOPs T ${T}`, cb('deepseek_v4_pro', T).total / cb('deepseek_v32', T).total, ex, 6e-4)));
    out.push(row('lab-biaya-sejuta', 'MSA rata-rata prefill T 10⁶ = 28,3×', msaAvg(1e6), 28.30, 0.01), row('lab-biaya-sejuta', 'V4-Pro vs GQA8 = 2,17%', cb('deepseek_v4_pro', 1048576).cache / (61 * 2 * 8 * 128 * 2 * 1048576), 0.0217, 5e-5));
    return out;
  };
})();
