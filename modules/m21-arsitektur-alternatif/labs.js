/* =========================================================================
   M21 · Di Luar Transformer Autoregresif — lab interaktif.
   Semua angka dihitung di browser:
   - DM: masked diffusion EKSAK atas Bahasa Mini v1 (TXT.mini.language(), 120.377 kalimat). Kembar Python:
     code/masked_diffusion_mini.py (cocok sampai 6 desimal; vektor uji R21 §7.1–7.2).
   - SSM skalar (R21 §7.3), kalkulator loop dari config/blog resmi (R21 §7.4), aset tabel-alternatif (R21 §7.5).
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 });
  const nfx = (v, d) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const M21 = (VAI.m21 = VAI.m21 || {});
  const css = (n) => VAI.css(n) || '#888';

  /* =====================================================================
     DM — masked diffusion eksak. Kanvas L = semua kalimat sepanjang L token (termasuk "."), p(x | L).
     State proses balik = (U, g): U bitmask posisi terbuka, g indeks grup kalimat yang cocok dengan token terbuka.
     ===================================================================== */
  const DM = (M21.DM = {});
  const CV = {};
  const VOC = () => TXT.mini.VOCAB;
  DM.canvas = (L) => {
    if (CV[L]) return CV[L];
    const sents = TXT.mini.language().sent.filter((s) => s.ids.length - 1 === L);
    const N = sents.length, S = new Uint8Array(N * L), P = new Float64Array(N);
    let Z = 0;
    sents.forEach((s, n) => { for (let i = 0; i < L; i++) S[n * L + i] = s.ids[i]; Z += s.p; });
    sents.forEach((s, n) => { P[n] = s.p / Z; });
    const NM = 1 << L, FULL = NM - 1, G = new Array(NM);
    for (let U = 0; U < NM; U++) {
      const of = new Int32Array(N), map = new Map(); let ng = 0;
      for (let n = 0; n < N; n++) {
        let key = 0;
        for (let i = 0; i < L; i++) if (U & (1 << i)) key = key * 128 + S[n * L + i];
        let g = map.get(key);
        if (g === undefined) { g = ng++; map.set(key, g); }
        of[n] = g;
      }
      const mass = new Float64Array(ng), cnt = new Int32Array(ng + 1);
      for (let n = 0; n < N; n++) { mass[of[n]] += P[n]; cnt[of[n] + 1]++; }
      for (let g = 0; g < ng; g++) cnt[g + 1] += cnt[g];
      const start = cnt.slice(), fill = cnt.slice(0, ng), mem = new Int32Array(N);
      for (let n = 0; n < N; n++) mem[fill[of[n]]++] = n;
      G[U] = { of, mass, start, mem, ng, map };
    }
    const cdf = new Float64Array(N); let acc = 0;
    for (let n = 0; n < N; n++) { acc += P[n]; cdf[n] = acc; }
    CV[L] = { L, N, S, P, NM, FULL, G, cdf, stamp: G.map((g) => new Int32Array(g.ng)), tick: 1 };
    return CV[L];
  };
  const bits = (U) => { let c = 0; while (U) { U &= U - 1; c++; } return c; };
  /** grup untuk token terbuka tok (array id, −1 = tertutup) di bitmask U; −1 bila tidak ada kalimat yang cocok */
  DM.groupOf = (cv, U, tok) => { let key = 0; for (let i = 0; i < cv.L; i++) if (U & (1 << i)) key = key * 128 + tok[i]; const g = cv.G[U].map.get(key); return g === undefined ? -1 : g; };
  /** marginal eksak tiap posisi tertutup: {i: Map(id → p)} */
  DM.marg = (cv, U, g) => {
    const { L, S, P, G } = cv, gr = G[U], out = {}, Z = gr.mass[g];
    for (let i = 0; i < L; i++) {
      if (U & (1 << i)) continue;
      const m = new Map();
      for (let k = gr.start[g]; k < gr.start[g + 1]; k++) { const n = gr.mem[k], w = S[n * L + i]; m.set(w, (m.get(w) || 0) + P[n]); }
      for (const [w, v] of m) m.set(w, v / Z);
      out[i] = m;
    }
    return out;
  };
  /** peluang maksimum dan entropi (nat) tiap posisi tertutup, lewat grup U∪{i} */
  DM.stats = (cv, U, g) => {
    const { L, G } = cv, gr = G[U], Z = gr.mass[g], res = [];
    for (let i = 0; i < L; i++) {
      if (U & (1 << i)) continue;
      const U2 = U | (1 << i), g2 = G[U2], st = cv.stamp[U2], tk = ++cv.tick;
      let mx = 0, H = 0;
      for (let k = gr.start[g]; k < gr.start[g + 1]; k++) {
        const h = g2.of[gr.mem[k]];
        if (st[h] === tk) continue;
        st[h] = tk;
        const p = g2.mass[h] / Z;
        if (p > mx) mx = p;
        if (p > 0) H -= p * Math.log(p);
      }
      res.push({ i, max: Math.min(1, mx), H: Math.max(0, H) });
    }
    return res;
  };
  /** jadwal LLaDA: ⌊n/k⌋ token per langkah, +1 untuk (n mod k) langkah pertama */
  DM.schedule = (n, k) => { const b = Math.floor(n / k), r = n % k, out = []; for (let j = 0; j < k; j++) out.push(j < r ? b + 1 : b); return out; };
  const EPS = 1e-12;
  DM.pickYakin = (st, c) => st.slice().sort((a, b) => (Math.abs(b.max - a.max) > EPS ? b.max - a.max : a.i - b.i)).slice(0, c).map((s) => s.i).sort((a, b) => a - b);
  DM.pickEB = (st, gamma) => {
    const ord = st.slice().sort((a, b) => (Math.abs(a.H - b.H) > EPS ? a.H - b.H : a.i - b.i)), acc = [];
    let cum = 0; // ΣH − H_terbesar = jumlah entropi token yang sudah diterima (urut naik)
    for (const s of ord) { if (acc.length && cum > gamma + EPS) break; cum += s.H; acc.push(s.i); }
    return acc.sort((a, b) => a - b);
  };
  const combos = (arr, c) => { const out = [], cur = []; const rec = (s) => { if (cur.length === c) { out.push(cur.slice()); return; } for (let j = s; j < arr.length; j++) { cur.push(arr[j]); rec(j + 1); cur.pop(); } }; rec(0); return out; };
  /** P(kalimat akhir sah) dan E[jumlah forward] EKSAK. order: 'acak' | 'kiri-kanan' | 'yakin' (k langkah) | 'eb' (γ) */
  const SOLVED = new Map();
  DM.solve = (L, order, k, gamma) => {
    const key = `${L}|${order}|${order === 'eb' ? gamma : k}`;
    if (SOLVED.has(key)) return SOLVED.get(key);
    const cv = DM.canvas(L), { G, FULL } = cv;
    const sc = order === 'eb' ? null : DM.schedule(L, k);
    const cum = sc ? sc.reduce((a, c, j) => { a.push(a[j] + c); return a; }, [0]) : null;
    const stepIdx = (U) => { const j = cum.indexOf(bits(U)); if (j < 0) throw new Error('state di luar jadwal'); return j; };
    const memoP = G.map((g) => new Float64Array(g.ng).fill(-1)), memoE = G.map((g) => new Float64Array(g.ng));
    const V = (U, g) => {
      if (U === FULL) return 1;
      if (memoP[U][g] >= 0) return memoP[U][g];
      const gr = G[U], Z = gr.mass[g], masked = [];
      for (let i = 0; i < L; i++) if (!(U & (1 << i))) masked.push(i);
      let sets;
      if (order === 'eb') sets = [[DM.pickEB(DM.stats(cv, U, g), gamma), 1]];
      else if (order === 'yakin') sets = [[DM.pickYakin(DM.stats(cv, U, g), sc[stepIdx(U)]), 1]];
      else if (order === 'kiri-kanan') sets = [[masked.slice(0, sc[stepIdx(U)]), 1]];
      else { const cm = combos(masked, sc[stepIdx(U)]); sets = cm.map((x) => [x, 1 / cm.length]); }
      let pv = 0, es = 0;
      for (const [A, w] of sets) {
        let UA = U; A.forEach((i) => { UA |= 1 << i; });
        const gA = G[UA], st = cv.stamp[UA], tk = ++cv.tick;
        for (let kk = gr.start[g]; kk < gr.start[g + 1]; kk++) {
          const n = gr.mem[kk], h = gA.of[n];
          if (st[h] === tk) continue;
          st[h] = tk;
          let pr = 1;
          for (const i of A) { const U2 = U | (1 << i); pr *= G[U2].mass[G[U2].of[n]] / Z; }
          const vp = V(UA, h);
          pv += w * pr * vp; es += w * pr * memoE[UA][h];
        }
      }
      memoP[U][g] = pv; memoE[U][g] = 1 + es;
      return pv;
    };
    const res = { pv: V(0, 0), steps: memoE[0][0] };
    SOLVED.set(key, res);
    return res;
  };
  /** entropi gabungan, jumlah entropi marginal, dan total correlation (nat) */
  DM.tc = (L) => { const cv = DM.canvas(L); let Hj = 0; for (let n = 0; n < cv.N; n++) if (cv.P[n] > 0) Hj -= cv.P[n] * Math.log(cv.P[n]); const Hm = DM.stats(cv, 0, 0).reduce((a, s) => a + s.H, 0); return { Hj, Hm, TC: Math.max(0, Hm - Hj), N: cv.N }; };
  /** NELBO eksak (bobot 1/t) satu kalimat (array id): Σ_M B(|M|, L−|M|+1) Σ_{i∈M} −log p(x_i | x_luar-M) */
  DM.nelbo = (ids) => {
    const L = ids.length, cv = DM.canvas(L), lf = (n) => { let s = 0; for (let j = 2; j <= n; j++) s += Math.log(j); return s; };
    const gOf = (U) => DM.groupOf(cv, U, ids);
    const gF = gOf(cv.FULL); if (gF < 0) return { nelbo: Infinity, nll: Infinity };
    let tot = 0;
    for (let M = 1; M <= cv.FULL; M++) {
      const Uc = cv.FULL & ~M, ZU = cv.G[Uc].mass[gOf(Uc)], kM = bits(M); let s = 0;
      for (let i = 0; i < L; i++) if (M & (1 << i)) { const U2 = Uc | (1 << i); s -= Math.log(cv.G[U2].mass[gOf(U2)] / ZU); }
      tot += Math.exp(lf(kM - 1) + lf(L - kM) - lf(L)) * s;
    }
    return { nelbo: tot, nll: -Math.log(cv.G[cv.FULL].mass[gF]) };
  };
  /** satu kalimat dari p(x | L) (CDF) */
  DM.sample = (L, rng) => { const cv = DM.canvas(L), u = rng.uniform(); let lo = 0, hi = cv.N - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (cv.cdf[m] < u) lo = m + 1; else hi = m; } return Array.from(cv.S.subarray(lo * L, lo * L + L)); };
  /** satu lintasan proses balik dari kanvas penuh [M]; token yang dibuka di satu langkah diambil SALING BEBAS */
  DM.trajectory = (L, k, order, rng, gamma) => {
    const cv = DM.canvas(L), steps = [], tok = new Array(L).fill(-1), sc = order === 'eb' ? null : DM.schedule(L, k);
    let U = 0, g = 0, valid = true, j = 0;
    while (U !== cv.FULL) {
      const st = DM.stats(cv, U, g), mg = DM.marg(cv, U, g), masked = st.map((s) => s.i);
      let A;
      if (order === 'eb') A = DM.pickEB(st, gamma);
      else if (order === 'yakin') A = DM.pickYakin(st, sc[j]);
      else if (order === 'kiri-kanan') A = masked.slice(0, sc[j]);
      else { const pool = masked.slice(); for (let q = pool.length - 1; q > 0; q--) { const r = Math.floor(rng.uniform() * (q + 1)); const t = pool[q]; pool[q] = pool[r]; pool[r] = t; } A = pool.slice(0, sc[j]).sort((a, b) => a - b); }
      const picked = {};
      for (const i of A) { const u = rng.uniform(); let acc = 0, w = -1; for (const [id, p] of mg[i]) { acc += p; w = id; if (u < acc) break; } picked[i] = w; tok[i] = w; }
      let U2 = U; A.forEach((i) => { U2 |= 1 << i; });
      const g2 = DM.groupOf(cv, U2, tok);
      steps.push({ U, g, st, mg, A, picked, invalid: g2 < 0 });
      U = U2;
      if (g2 < 0) { valid = false; break; }
      g = g2; j++;
    }
    return { L, k, order, steps, tok, valid, U };
  };
  const word = (id) => (id < 0 ? '[M]' : VOC()[id]);

  /* =====================================================================
     HERO — AR (1 token/forward) vs diffusion (k = 2, paling yakin), L = 5, distribusi eksak
     ===================================================================== */
  VAI.lab('hero-m21', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: autoregresif membuka satu token per forward pass, diffusion membuka beberapa token sekaligus; kalimat diffusion kadang tidak sah');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'Bahasa Mini · denoiser eksak · 1 ketukan = 1 forward pass'; el.appendChild(cap);
    const ctx = cv.getContext('2d');
    let w = 300, h = 300, round = 0, tick = 0, ar = null, df = null, ok = 0, tot = 0, pExact = null, running = !reduced(), visible = true, timer = 0, ready = false, counted = false;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const newRound = () => { ar = DM.trajectory(5, 5, 'kiri-kanan', TXT.rng(1948 + round)); df = DM.trajectory(5, 2, 'yakin', TXT.rng(7919 + round)); tick = 0; counted = false; };
    const row = (theme, y, label, sub, traj, upto, color, fs, bw, x0) => {
      Plot.text(ctx, label, x0, y - 8, { theme, size: fs, weight: 650, color: theme.ink });
      const tok = new Array(5).fill(-1); let bad = false;
      traj.steps.slice(0, upto).forEach((s) => { Object.keys(s.picked).forEach((i) => { tok[i] = s.picked[i]; }); if (s.invalid) bad = true; });
      const fresh = upto > 0 && traj.steps[upto - 1] ? Object.keys(traj.steps[upto - 1].picked).map(Number) : [];
      for (let i = 0; i < 5; i++) {
        const x = x0 + i * (bw + 6), open = tok[i] >= 0, col = bad && open ? theme.red : color;
        ctx.save(); ctx.globalAlpha = open ? 0.22 : 0.08; ctx.fillStyle = open ? col : theme.ink2; Plot.rrect(ctx, x, y, bw, 30, 6); ctx.fill(); ctx.restore();
        ctx.save(); ctx.strokeStyle = open ? col : theme.line2; ctx.lineWidth = fresh.includes(i) ? 2.4 : 1; if (!open) ctx.setLineDash([4, 3]); Plot.rrect(ctx, x + 0.5, y + 0.5, bw - 1, 29, 6); ctx.stroke(); ctx.restore();
        const t = open ? word(tok[i]) : '[M]';
        Plot.text(ctx, Plot.fitText(ctx, [t, t.slice(0, 5) + '…'], bw - 6, { size: fs, mono: true, theme }), x + bw / 2, y + 19.5, { theme, size: fs, mono: true, align: 'center', color: open ? theme.ink : theme.muted });
      }
      Plot.text(ctx, sub, x0, y + 48, { theme, size: fs - 1, color: bad ? theme.red : theme.muted });
    };
    const draw = () => {
      const theme = Plot.theme(); ctx.clearRect(0, 0, w, h);
      if (!ready) { Plot.text(ctx, 'menghitung distribusi eksak Bahasa Mini…', 16, 30, { theme, size: 13 }); return; }
      const fs = w < 420 ? 11.5 : 13, x0 = 16, bw = Math.min(96, (w - 32 - 24) / 5);
      Plot.text(ctx, Plot.fitText(ctx, ['Autoregresif vs diffusion pada Bahasa Mini (L = 5)', 'AR vs diffusion, L = 5'], w - 32, { size: fs + 1, weight: 700, theme }), x0, 26, { theme, size: fs + 1, weight: 700, color: theme.ink });
      const arUp = Math.min(tick, ar.steps.length), dfUp = Math.min(tick, df.steps.length);
      const top = Math.max(64, h * 0.22), gap = Math.max(84, (h - top - 70) / 2);
      row(theme, top, 'Autoregresif · 1 token per forward', `forward ${arUp} dari 5${arUp === 5 ? ' · selesai, kalimat sah' : ''}`, ar, arUp, theme.cyan, fs, bw, x0);
      const dDone = dfUp === df.steps.length;
      row(theme, top + gap, 'Diffusion · k = 2, paling yakin dulu', `forward ${dfUp} dari 2${dDone ? (df.valid ? ' · selesai, kalimat sah' : ' · TIDAK sah (token diambil saling bebas)') : ''}`, df, dfUp, theme.orange, fs, bw, x0);
      const msg = `diffusion sah ${ok} dari ${tot} putaran · eksak: ${pExact == null ? '…' : nf(pExact * 100, 1) + '%'}`;
      Plot.text(ctx, Plot.fitText(ctx, [msg, `sah ${ok}/${tot} · eksak ${pExact == null ? '…' : nf(pExact * 100, 1) + '%'}`], w - 32, { size: fs - 0.5, theme }), x0, top + 2 * gap + 4, { theme, size: fs - 0.5, color: theme.ink2 });
    };
    const loop = () => {
      clearTimeout(timer);
      if (!running || !visible || !ready) return;
      if (tick < 5) {
        tick++;
        if (tick === 5 && !counted) { tot++; if (df.valid) ok++; counted = true; } // satu putaran dihitung sekali
        draw(); timer = setTimeout(loop, tick < 5 ? 650 : 1900); return;
      }
      round++; newRound(); draw(); timer = setTimeout(loop, 650);
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) { clearTimeout(timer); timer = setTimeout(loop, 400); } }).observe(el);
    size(); draw();
    setTimeout(() => {
      DM.canvas(5); newRound(); pExact = DM.solve(5, 'yakin', 2).pv; ready = true;
      if (!running) tick = 5; // gerak dikurangi: tampilkan keadaan akhir satu putaran
      draw(); if (running) timer = setTimeout(loop, 500);
    }, 60);
  }, { eager: true });

  /* =====================================================================
     LAB — State Selektif (SSM skalar): a_t = exp(−Δ_t λ), b_t = Δ_t, w(j,t) = b_j Π_{s=j+1..t} a_s
     ===================================================================== */
  const SSM = (M21.SSM = {});
  SSM.weights = (D, lam) => { // matriks W[j][t] (t ≥ j) dan retensi R[j][t], di ruang log
    const T = D.length, cs = new Float64Array(T + 1);
    for (let t = 0; t < T; t++) cs[t + 1] = cs[t] + D[t];
    const W = [], R = [];
    for (let j = 0; j < T; j++) { const wr = new Float64Array(T), rr = new Float64Array(T); for (let t = j; t < T; t++) { const r = Math.exp(-lam * (cs[t + 1] - cs[j + 1])); rr[t] = r; wr[t] = D[j] * r; } W.push(wr); R.push(rr); }
    return { W, R };
  };
  SSM.halfLife = (a) => Math.log(0.5) / Math.log(a);
  const softplus = (x) => (x > 20 ? x : Math.log1p(Math.exp(x)));
  const SSM_WORDS = (() => { const out = []; TXT.mini.corpus(12, 7).forEach((s) => s.forEach((t) => out.push(t))); return out.slice(0, 24); })();
  const SSM_PRESET = {
    seragam: () => Array(24).fill(0.1),
    penting: () => [2].concat(Array(23).fill(0.05)),
    menimpa: () => [2, 0.05, 0.05, 0.05, 3].concat(Array(19).fill(0.05)),
    besar: () => Array(24).fill(1.0),
    otomatis: () => SSM_WORDS.map((wd) => { const e = TXT.mini.NAMA.includes(wd) ? 2 : TXT.mini.FUNGSI.includes(wd) || wd === '.' ? -3 : 0; return +softplus(e - 1).toFixed(2); }),
  };
  const SSM_INFO = {
    seragam: 'Semua token ditulis dan dilupakan sama: gerbang a = e^(−0,1) = 0,9048. Bobot token lama meluruh perlahan dan rata.',
    penting: 'Token 0 punya Δ = 2: menghapus state lama dan ditulis kuat (b = 2). Token sesudahnya Δ = 0,05: hampir dilewati, jadi token 0 bertahan lama.',
    menimpa: 'Seperti "token-0 penting", tetapi token 4 punya Δ = 3: gerbangnya e^(−3) = 0,0498 menghapus hampir seluruh state, termasuk token 0.',
    besar: 'Δ = 1 untuk semua token: setiap token menghapus sebagian besar state (a = 0,3679). State hampir hanya berisi token terakhir.',
    otomatis: 'Gerbang buatan tangan (ilustratif, bukan bobot terlatih): Δ = softplus(skor − 1) dengan skor nama +2, kata fungsi dan "." −3, kata lain 0. Nama ditulis kuat, kata fungsi dilewati.',
  };
  VAI.lab('lab-ssm-state', (el) => {
    const { c, r } = kit(el);
    let D = SSM_PRESET.penting(), st = null;
    let heatP = null, retP = null, memP = null;
    heatP = Plot.mount(r('heat'), ({ ctx, w, theme }) => {
      if (!st) return;
      const T = st.T, labels = SSM_WORDS.slice(0, T).map((wd, j) => `${j} ${wd}`), cols = Array.from({ length: T }, (_, t) => String(t));
      Plot.text(ctx, Plot.fitText(ctx, ['bobot token j (baris) di state h_t (kolom)', 'bobot w(j, t)'], w - 16, { size: 12, weight: 650, theme }), 8, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      const a = { x0: 0, y0: 22, x1: w - 4, y1: 22 + 20 + T * (w < 560 ? 14 : 16) };
      const M = st.W.map((row) => Array.from(row));
      const res = Plot.matrix(ctx, a, M, { rowLabels: labels, colLabels: cols, mask: (rr, cc) => cc < rr, vmin: 0, vmax: st.wmax, cmap: 'viridis', theme, labelSize: w < 560 ? 9.5 : 10.5, maxLabel: 11, colRotate: 'auto' });
      ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.setLineDash([5, 3]); ctx.strokeRect(res.x0 + 1, res.y0 + st.j * res.ch + 1, res.cw * T - 2, res.ch - 2); ctx.restore();
      ctx.save(); ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5; ctx.strokeRect(res.x0 + 5 * res.cw, res.y0, res.cw, res.ch * Math.min(6, T)); ctx.restore();
    }, { height: 300 });
    retP = Plot.mount(r('ret'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 44, r: 10, t: 26, b: 34 });
      Plot.text(ctx, Plot.fitText(ctx, [`retensi token ${st.j} ("${SSM_WORDS[st.j]}")`, `retensi token ${st.j}`], w - 12, { size: 12, weight: 650, theme }), 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, st.T - 1], y: [0, 1.05], theme, xlabel: 'waktu t', yticks: [0, 0.5, 1] });
      ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = theme.ink2; ctx.beginPath(); ctx.moveTo(a.x0, sy(0.5)); ctx.lineTo(a.x1, sy(0.5)); ctx.stroke(); ctx.restore();
      const xs = [], ys = []; for (let t = st.j; t < st.T; t++) { xs.push(t); ys.push(st.R[st.j][t]); }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.cyan, width: 2.4, clip: a });
      if (st.cross != null) Plot.dot(ctx, sx(st.cross), sy(st.R[st.j][st.cross]), 5, theme.accent, theme.bg);
    }, { height: 210 });
    memP = Plot.mount(r('mem'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const T = st.T, items = [{ label: 'SSM: 1 angka (state)', color: theme.cyan }, { label: 'attention: 2t (K + V)', color: theme.violet }];
      const rows = Plot.legendRows(ctx, items, w - 16, theme).length;
      const a = Plot.area(w, h, { l: 40, r: 10, t: 20 + 16 * rows, b: 34 });
      Plot.legendWrap(ctx, items, 8, 15, w - 16, theme);
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, T], y: [0, 2 * T], theme, xlabel: 'token yang sudah dibaca t' });
      const xs = Array.from({ length: T }, (_, i) => i + 1);
      Plot.line(ctx, xs, xs.map(() => 1), sx, sy, { color: theme.cyan, width: 2.4, clip: a });
      Plot.line(ctx, xs, xs.map((t) => 2 * t), sx, sy, { color: theme.violet, width: 2.4, clip: a });
    }, { height: 210 });
    const compute = () => {
      const T = +c('T').value, lam = +c('lam').value, j = Math.min(+c('j').value, T - 1);
      const Dt = D.slice(0, T), { W, R } = SSM.weights(Dt, lam);
      let wmax = 0; W.forEach((row) => row.forEach((v) => { if (v > wmax) wmax = v; }));
      let cross = null; for (let t = j + 1; t < T; t++) if (R[j][t] < 0.5) { cross = t; break; }
      const w5 = W.slice(0, 6).map((row) => row[5]);
      st = { T, lam, j, W, R, wmax: wmax || 1, cross, w5 };
      heatP.setHeight(22 + 20 + T * (heatP.w < 560 ? 14 : 16) + 10);
      retP.redraw(); memP.redraw();
      const ret5 = j + 5 < T ? R[j][j + 5] : null;
      r('out').innerHTML = stat(w5.map((v) => nfx(v, 4)).join(' · '), 'bobot token 0…5 di h₅', 'acc') +
        stat(ret5 == null ? '–' : nfx(ret5, 4), `retensi token ${j} sesudah 5 langkah`) +
        stat(cross == null ? `> ${T - 1 - j}` : nf(cross - j, 0), `langkah sampai retensi token ${j} < 0,5`, 'cyan') +
        stat('1 vs ' + nf(2 * T, 0), `angka per kanal: SSM vs attention di t = ${T}`);
      const p = c('preset').value, flat = p === 'seragam' || p === 'besar';
      r('info').innerHTML = `<h4>${esc(c('preset').selectedOptions[0].textContent)}</h4><p class="small mb0">${esc(SSM_INFO[p])}</p>` +
        (flat && lam > 0 ? `<p class="small mb0">Gerbang tetap a = ${nfx(Math.exp(-D[0] * lam), 4)} → waktu paruh rumus ln 2/(Δλ) = ${nf(SSM.halfLife(Math.exp(-D[0] * lam)), 2)} langkah.</p>` : '') +
        (lam === 0 ? '<p class="small mb0" style="color:var(--red)"><b>λ = 0: tidak ada yang dilupakan.</b> Gerbang = 1, state hanya menjumlah dan tumbuh tanpa batas; tidak stabil untuk urutan panjang.</p>' : '') +
        `<p class="small mb0 muted">Model nyata, diukur: Mamba mini menyimpan 5.122 elemen pada T = 16 maupun 64; Llama mini 2.048 → 8.192.</p>`;
    };
    const applyPreset = () => { D = SSM_PRESET[c('preset').value](); c('j').value = 0; c('d').value = Math.min(5, Math.max(0.01, D[0])); VAI.refreshControls(el); compute(); };
    c('preset').addEventListener('change', applyPreset);
    c('reset').addEventListener('click', applyPreset);
    c('j').addEventListener('input', () => { const j = +c('j').value; c('d').value = Math.min(5, Math.max(0.01, D[j])); VAI.refreshControls(el); compute(); });
    c('d').addEventListener('input', VAI.debounce(() => { D[+c('j').value] = +c('d').value; compute(); }, 16));
    c('lam').addEventListener('input', VAI.debounce(compute, 16));
    c('T').addEventListener('input', VAI.debounce(() => { c('j').max = +c('T').value - 1; if (+c('j').value > +c('T').value - 1) c('j').value = +c('T').value - 1; VAI.refreshControls(el); compute(); }, 16));
    c('j').max = +c('T').value - 1; VAI.refreshControls(el);
    compute();
  });

  /* =====================================================================
     LAB — Kiri-ke-Kanan vs Menyempurnakan Sekaligus (3D)
     ===================================================================== */
  VAI.lab('lab-ar-vs-diffusion-3d', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: el.clientWidth < 560 ? 320 : 440, grid: { size: 18, div: 18 }, camera: [6, 7, 12], help: 'Seret: putar · Scroll: zoom · Arahkan ke kolom: nilai' });
    let seed = 1948, rows = { ar: [], df: [] }, playTimer = 0, cur = null;
    const build = () => {
      const L = +c('L').value, k = Math.min(+c('k').value, L), order = c('order').value;
      const ar = DM.trajectory(L, L, 'kiri-kanan', TXT.rng(seed)), df = DM.trajectory(L, k, order, TXT.rng(seed + 7919));
      const exact = DM.solve(L, order, k).pv;
      cur = { L, k, order, ar, df, exact };
      if (v) {
        v.clear(); rows = { ar: [], df: [] };
        // posisi token di sumbu x, forward ke belakang (−z): baris awal di depan, kalimat jadi di belakang
        const narrow = el.clientWidth < 560, dx = 1.3, dz = 1.15, H = 2.4, off = (L - 1) * dx + 2.6;
        const heights = (traj, s) => { // keyakinan per posisi sesudah s langkah
          const out = [], tok = new Array(L).fill(-1); let bad = false;
          traj.steps.slice(0, s).forEach((st) => { Object.keys(st.picked).forEach((i) => { tok[i] = st.picked[i]; }); if (st.invalid) bad = true; });
          const next = traj.steps[s], conf = {};
          if (next) next.st.forEach((q) => { conf[q.i] = q.max; });
          for (let i = 0; i < L; i++) out.push({ open: tok[i] >= 0, tok: tok[i], h: tok[i] >= 0 ? 1 : conf[i] != null ? conf[i] : 0, bad });
          return out;
        };
        const block = (traj, nRows, x0, color, key, title) => {
          for (let s = 0; s <= nRows; s++) {
            if (s > traj.steps.length) break;
            const hs = heights(traj, s), meshes = [];
            hs.forEach((q, i) => {
              const hh = Math.max(0.05, q.h * H), col = q.bad && q.open ? '--red' : color;
              const m = v.box({ size: [0.8, hh, 0.8], pos: [x0 + i * dx, hh / 2, -s * dz], color: col, opacity: q.open ? 0.95 : 0.32, edges: true,
                tip: `<b>${title}</b><br>posisi ${i}, sesudah ${s} forward<br>${q.open ? `terbuka: <code>${esc(word(q.tok))}</code>` : `tertutup · keyakinan ${nfx(q.h, 4)}`}${q.bad && q.open ? '<br><b>kombinasi tidak sah</b>' : ''}` });
              meshes.push(m);
            });
            rows[key].push(meshes);
            // nomor forward di kiri tiap baris (ikut tersembunyi saat animasi)
            v.label(String(s), null, { follow: meshes[0], offset: [-0.95, -Math.max(0.05, hs[0].h * H) / 2 + 0.05, 0], cls: 'plain small' });
          }
          const last = Math.min(traj.steps.length, nRows), hs = heights(traj, last), lastRow = rows[key][last] || [];
          // label token kalimat akhir, tinggi berselang supaya kata panjang tidak bertumpuk
          if (!narrow) hs.forEach((q, i) => { if (q.open && lastRow[i]) v.label(word(q.tok), null, { follow: lastRow[i], offset: [0, Math.max(0.05, q.h * H) / 2 + (i % 2 ? 0.95 : 0.35), 0], cls: 'plain small' }); });
          v.label(title, [x0 + (L - 1) * dx / 2, H + 1.75, -last * dz], { cls: 'small' });
        };
        block(ar, L, 0, '--cyan', 'ar', narrow ? `AR: ${L} forward` : `autoregresif: ${L} forward`);
        block(df, k, off, '--orange', 'df', narrow ? `diffusion: ${k} fwd` : `diffusion: ${k} forward`);
        v.label(narrow ? 'posisi →' : 'posisi token →', [(L - 1) * dx / 2, 0, 1.15], { cls: 'plain small' });
        v.label('forward ↗', [-1.1, 0, 0.9], { cls: 'plain small' });
        const THREE = v.THREE, box = new THREE.Box3(new THREE.Vector3(-2.6, 0, -(Math.max(L, k) + 0.6) * dz), new THREE.Vector3(off + (L - 1) * dx + 0.8, H + 2.1, 1.5));
        v.fit(box, 1.04, [0.32, 0.78, 1.0]);
      }
      const sent = (t) => t.tok.map((id) => word(id)).join(' ');
      r('info').innerHTML = `<h4>Sampel (seed ${seed})</h4><table><tr><td>AR</td><td><code>${esc(sent(ar))}</code> · sah</td></tr><tr><td>diffusion</td><td><code>${esc(sent(df))}</code> · ${df.valid ? 'sah' : '<b style="color:var(--red)">tidak sah</b>'}</td></tr></table><p class="small mb0 muted">Jadwal diffusion: [${DM.schedule(L, k).join(', ')}]. Token di satu forward diambil saling bebas dari marginal eksak.</p>`;
      r('out').innerHTML = stat(`${L} vs ${k}`, 'forward berurutan: AR vs diffusion', 'acc') + stat(`${L} vs ${nf(k * L, 0)}`, 'token-pass: AR (KV cache) vs diffusion') +
        stat(nfx(exact, 4), `P(kalimat diffusion sah), eksak, urutan ${order === 'yakin' ? 'paling yakin' : 'acak'}`, exact > 0.99 ? 'good' : exact < 0.5 ? 'bad' : 'cyan') + stat('1,0000', 'P(kalimat AR sah)', 'good');
    };
    const show = (t) => { ['ar', 'df'].forEach((key) => rows[key].forEach((meshes, s) => meshes.forEach((m) => { m.visible = s <= t; }))); };
    const play = () => {
      clearTimeout(playTimer); if (!cur || !v) return;
      let t = 0; show(0);
      const stepf = () => { t++; show(t); if (t < cur.L) playTimer = setTimeout(stepf, 700); };
      playTimer = setTimeout(stepf, 700);
    };
    const syncK = () => { const L = +c('L').value; c('k').max = L; if (+c('k').value > L) c('k').value = L; VAI.refreshControls(el); };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('L')) syncK(); if (e.target.type === 'range') { clearTimeout(playTimer); build(); } }, 60));
    c('order').addEventListener('change', () => { clearTimeout(playTimer); build(); });
    c('seed').addEventListener('click', () => { clearTimeout(playTimer); seed++; build(); });
    c('play').addEventListener('click', play);
    syncK(); build();
  });

  /* =====================================================================
     LAB — Diffusion Teks dengan Denoiser Eksak (2D)
     ===================================================================== */
  const ORD_LABEL = { yakin: 'paling yakin', acak: 'acak', 'kiri-kanan': 'kiri-ke-kanan', eb: 'entropy-bound' };
  const GAMMAS = [0.01, 0.1, 0.5, 1, 2, 3];
  VAI.lab('lab-denoise-teks', (el) => {
    const { c, r } = kit(el);
    let seed = 1948, sentSeed = 21, st = null;
    const tokBoxes = (ctx, theme, items, x0, y, w, L) => {
      const gap = 6, bw = Math.min(124, (w - x0 - 8 - gap * (L - 1)) / L), fs = bw < 70 ? 11 : 12.5;
      items.forEach((it, i) => {
        const x = x0 + i * (bw + gap), col = it.kind === 'bad' ? theme.red : it.kind === 'mask' ? theme.ink2 : it.kind === 'new' ? theme.accent : theme.green;
        ctx.save(); ctx.globalAlpha = it.kind === 'mask' ? 0.07 : 0.2; ctx.fillStyle = col; Plot.rrect(ctx, x, y, bw, 28, 6); ctx.fill(); ctx.restore();
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = it.kind === 'new' ? 2.2 : 1; if (it.kind === 'mask') ctx.setLineDash([4, 3]); Plot.rrect(ctx, x + 0.5, y + 0.5, bw - 1, 27, 6); ctx.stroke(); ctx.restore();
        Plot.text(ctx, Plot.fitText(ctx, [it.text, it.text.slice(0, 5) + '…'], bw - 6, { size: fs, mono: true, theme }), x + bw / 2, y + 18.5, { theme, size: fs, mono: true, align: 'center', color: it.kind === 'mask' ? theme.muted : theme.ink });
        if (it.sub) Plot.text(ctx, it.sub, x + bw / 2, y + 41, { theme, size: 10.5, mono: true, align: 'center' });
      });
      return { bw, gap, fs };
    };
    const majuP = Plot.mount(r('maju'), ({ ctx, w, theme }) => {
      if (!st) return;
      const L = st.L, t = st.t, items = st.sent.map((id, i) => ({ text: st.u[i] < t ? '[M]' : word(id), kind: st.u[i] < t ? 'mask' : 'open', sub: 'u=' + nfx(st.u[i], 2) }));
      const nMask = st.u.filter((u) => u < t).length;
      const kal = st.sent.map((q) => word(q)).join(' ');
      Plot.text(ctx, Plot.fitText(ctx, [`Proses maju "${kal}" pada t = ${nfx(t, 2)}: di-mask bila u_i < t`, `"${kal}", t = ${nfx(t, 2)}`, `Maju, t = ${nfx(t, 2)}`], w - 16, { size: 12.5, weight: 650, theme }), 8, 16, { theme, size: 12.5, weight: 650, color: theme.ink2 });
      tokBoxes(ctx, theme, items, 8, 28, w, L);
      Plot.text(ctx, Plot.fitText(ctx, [`E[#mask] = L·t = ${nf(L * t, 2)} · ter-mask di contoh ini: ${nMask} · bobot loss 1/t = ${t > 0 ? nf(1 / t, 2) : '∞'}`, `E[#mask] ${nf(L * t, 2)} · mask ${nMask} · 1/t ${t > 0 ? nf(1 / t, 2) : '∞'}`], w - 16, { size: 12, theme }), 8, 96, { theme, size: 12, color: theme.ink2 });
    }, { height: 106 });
    let balikH = 190;
    const balikP = Plot.mount(r('balik'), ({ ctx, w, theme }) => {
      if (!st) return;
      const L = st.L, tr = st.traj, s = st.shown, done = s >= tr.steps.length;
      const tok = new Array(L).fill(-1); let bad = false;
      tr.steps.slice(0, s).forEach((q) => { Object.keys(q.picked).forEach((i) => { tok[i] = q.picked[i]; }); if (q.invalid) bad = true; });
      const fresh = s > 0 ? Object.keys(tr.steps[s - 1].picked).map(Number) : [];
      const head = done ? (tr.valid ? `selesai dalam ${tr.steps.length} forward · kalimat SAH` : `berhenti di forward ${tr.steps.length} · kombinasi TIDAK sah`) : `sesudah ${s} forward · berikutnya dibuka: posisi ${tr.steps[s].A.join(', ')}`;
      Plot.text(ctx, Plot.fitText(ctx, [`Proses balik (${ORD_LABEL[st.order]}${st.order === 'eb' ? ', γ = ' + nfx(st.gamma, 2) : ', k = ' + st.k}): ${head}`, head], w - 16, { size: 12.5, weight: 650, theme }), 8, 16, { theme, size: 12.5, weight: 650, color: done ? (tr.valid ? theme.green : theme.red) : theme.ink2 });
      const items = tok.map((id, i) => ({ text: id >= 0 ? word(id) : '[M]', kind: id >= 0 ? (bad ? 'bad' : fresh.includes(i) ? 'new' : 'open') : 'mask' }));
      const { bw, gap } = tokBoxes(ctx, theme, items, 8, 28, w, L);
      if (done) return;
      const next = tr.steps[s], wide = bw >= 100;
      Object.keys(next.mg).forEach((i) => {
        i = +i; const x = 8 + i * (bw + gap), top3 = Array.from(next.mg[i].entries()).sort((a, b) => b[1] - a[1]).slice(0, 3);
        const chosen = next.A.includes(i);
        if (chosen) { ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.strokeRect(x - 2, 26, bw + 4, 32); ctx.restore(); }
        top3.forEach(([id, p], q) => {
          const y = 66 + q * (wide ? 18 : 30);
          ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = chosen ? theme.accent : theme.violet; Plot.rrect(ctx, x, y, Math.max(2, bw * p), wide ? 14 : 5, 3); ctx.fill(); ctx.restore();
          if (wide) Plot.text(ctx, Plot.fitText(ctx, [`${word(id)} ${nfx(p, 2)}`, `${word(id).slice(0, 6)} ${nfx(p, 2)}`], bw - 4, { size: 10.5, mono: true, theme }), x + 3, y + 11, { theme, size: 10.5, mono: true, color: theme.ink });
          else { Plot.text(ctx, Plot.fitText(ctx, [word(id), word(id).slice(0, 5) + '…'], bw, { size: 10, mono: true, theme }), x, y + 15, { theme, size: 10, mono: true, color: theme.ink }); Plot.text(ctx, nfx(p, 2), x, y + 26, { theme, size: 10, mono: true }); }
        });
      });
    }, { height: balikH });
    const kurvaP = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const L = st.L, items = [{ label: 'acak', color: theme.cyan }, { label: 'kiri-ke-kanan', color: theme.yellow }, { label: 'paling yakin', color: theme.accent }, { label: 'entropy-bound (titik)', color: theme.violet, mark: 'dot' }];
      const rows = Plot.legendRows(ctx, items, w - 60, theme).length;
      const a = Plot.area(w, h, { l: 46, r: 14, t: 26 + 16 * rows, b: 38 });
      Plot.text(ctx, Plot.fitText(ctx, [`P(kalimat sah), eksak, L = ${L}`, `P(sah), L = ${L}`], w - 16, { size: 12.5, weight: 650, theme }), 8, 15, { theme, size: 12.5, weight: 650, color: theme.ink2 });
      Plot.legendWrap(ctx, items, 46, 33, w - 60, theme);
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, Math.max(2, L)], y: [0, 1.02], theme, xlabel: 'forward berurutan (k, atau E[langkah] untuk EB)', xticks: Array.from({ length: L }, (_, i) => i + 1), yticks: [0, 0.25, 0.5, 0.75, 1] });
      const ks = Array.from({ length: L }, (_, i) => i + 1);
      [['acak', theme.cyan], ['kiri-kanan', theme.yellow], ['yakin', theme.accent]].forEach(([o, col]) => {
        const ys = ks.map((k) => st.table[o][k - 1]);
        Plot.line(ctx, ks, ys, sx, sy, { color: col, width: o === st.order ? 3 : 1.8, clip: a });
        ks.forEach((k, q) => Plot.dot(ctx, sx(k), sy(ys[q]), o === st.order && k === st.k ? 6.5 : 3, col, o === st.order && k === st.k ? theme.ink : null));
      });
      st.eb.forEach((e) => Plot.dot(ctx, sx(e.steps), sy(e.pv), 4, theme.violet));
      if (st.order === 'eb') Plot.dot(ctx, sx(st.cur.steps), sy(st.cur.pv), 7, theme.violet, theme.ink);
    }, { height: 260 });
    const tables = {};
    const tableFor = (L) => {
      if (tables[L]) return tables[L];
      const t = { acak: [], 'kiri-kanan': [], yakin: [] };
      for (let k = 1; k <= L; k++) ['acak', 'kiri-kanan', 'yakin'].forEach((o) => t[o].push(k === L ? 1 : DM.solve(L, o, k).pv));
      const eb = GAMMAS.map((g) => Object.assign({ g }, DM.solve(L, 'eb', 0, g)));
      return (tables[L] = { t, eb, tc: DM.tc(L) });
    };
    const newSentence = () => { const rng = TXT.rng(sentSeed), L = +c('L').value; return { sent: DM.sample(L, rng), u: Array.from({ length: L }, () => rng.uniform()) }; };
    let fwd = null;
    const recompute = (keepShown) => {
      const L = +c('L').value, order = c('order').value, gamma = +c('gamma').value, k = Math.min(+c('k').value, L), t = +c('t').value;
      if (!fwd || fwd.sent.length !== L) fwd = newSentence();
      const T = tableFor(L), traj = DM.trajectory(L, k, order, TXT.rng(seed), gamma);
      const cur = order === 'eb' ? DM.solve(L, 'eb', 0, gamma) : (k === L ? { pv: 1, steps: L } : DM.solve(L, order, k));
      const shown = keepShown && st && st.traj && st.L === L && st.order === order ? Math.min(st.shown, traj.steps.length) : 0;
      st = { L, k, order, gamma, t, sent: fwd.sent, u: fwd.u, traj, shown, table: T.t, eb: T.eb, cur };
      c('gamma').closest('.ctrl').style.display = order === 'eb' ? '' : 'none';
      c('k').closest('.ctrl').style.display = order === 'eb' ? 'none' : '';
      const bwNow = Math.min(124, ((balikP.w || 600) - 16 - 6 * (L - 1)) / L);
      balikP.setHeight(66 + 3 * (bwNow >= 100 ? 18 : 30) + 6);
      majuP.redraw(); kurvaP.redraw();
      const ne = DM.nelbo(fwd.sent);
      r('out').innerHTML = stat(nfx(cur.pv, 4), `P(kalimat sah), eksak · ${ORD_LABEL[order]}`, cur.pv > 0.99 ? 'good' : cur.pv < 0.5 ? 'bad' : 'acc') +
        stat(order === 'eb' ? nfx(cur.steps, 4) : `${k} · [${DM.schedule(L, k).join(', ')}]`, order === 'eb' ? 'E[forward berurutan]' : 'forward · jadwal') +
        stat(nfx(T.tc.TC, 4) + ' nat', `total correlation, L = ${L} (${nf(T.tc.N, 0)} kalimat)`, 'cyan') +
        stat(`${nfx(ne.nelbo, 6)} = ${nfx(ne.nll, 6)}`, 'NELBO (bobot 1/t) = −log p(x|L), kalimat atas');
    };
    const redrawAll = () => { balikP.redraw(); majuP.redraw(); };
    const syncK = () => { const L = +c('L').value; c('k').max = L; if (+c('k').value > L) c('k').value = L; VAI.refreshControls(el); };
    c('L').addEventListener('change', () => { syncK(); fwd = null; recompute(false); balikP.redraw(); });
    c('order').addEventListener('change', () => { recompute(false); balikP.redraw(); });
    c('k').addEventListener('input', VAI.debounce(() => { recompute(false); balikP.redraw(); }, 40));
    c('gamma').addEventListener('input', VAI.debounce(() => { recompute(false); balikP.redraw(); }, 40));
    c('t').addEventListener('input', VAI.debounce(() => { st.t = +c('t').value; majuP.redraw(); }, 16));
    c('step').addEventListener('click', () => { if (st.shown < st.traj.steps.length) st.shown++; redrawAll(); });
    c('all').addEventListener('click', () => { st.shown = st.traj.steps.length; redrawAll(); });
    c('again').addEventListener('click', () => { seed++; recompute(false); balikP.redraw(); });
    c('sent').addEventListener('click', () => { sentSeed++; fwd = newSentence(); recompute(true); balikP.redraw(); });
    syncK(); recompute(false); balikP.redraw();
  });

  /* =====================================================================
     LAB — Kedalaman dari Pengulangan (kalkulator)
     ===================================================================== */
  const LOOP = (M21.LOOP = {});
  LOOP.PRESET = {
    inkling: { nama: 'Inkling 2 Mini', P: 6, R: 12, c: 3, K: 6, act: { nonloop: 2.4, perPass: 1.0 }, info: 'Terverifikasi dari blog resmi Thinking Machines (20 Nov 2026) dan kode <code>inkling2_loop</code> transformers 5.27.1: layer 6–17 dijalankan 3 kali; tiap pass mulai dari keluaran prelude + "message" bergerbang; tiap pass punya KV cache sendiri. Aktivasi bobot: 3,4B aktif (loop dihitung sekali) dan 5,4B per token (resmi); 1,0B per pass = turunan.' },
    glm: { nama: 'GLM-5.4', P: 26, R: 28, c: 2, K: 24, glm: true, info: 'Struktur dari config resmi <code>zai-org/GLM-5.4</code> (26 / 28 × 2 / 24). Semantik dari dokumen Z.ai: siklus 2 melanjutkan state siklus 1 lewat gerbang per iterasi; KV pass 2 = KV jarang pass 1 + jendela geser, jadi "salinan KV per pass" di readout adalah batas atas, bukan cara GLM-5.4. Pemetaan <code>loop_damp_gates</code> dan <code>loop_swa_window</code> 128 ke mekanisme itu = inferensi.' },
    huginn: { nama: 'Huginn-0125', P: 2, R: 4, c: 32, K: 2, info: 'Config <code>tomg-group-umd/huginn-0125</code>: prelude 2, blok rekuren 4, coda 2, <code>mean_recurrence</code> 32. Jumlah rekurensi r diacak saat training dan bisa diubah saat inferensi (r = 4 → 20 aplikasi layer; r = 64 → 260).' },
    ouro14: { nama: 'Ouro-1.4B', P: 0, R: 24, c: 4, K: 0, info: 'Config Ouro-1.4B: seluruh 24 layer diulang (<code>total_ut_steps</code> 4), dengan early exit (<code>early_exit_threshold</code> 1,0).' },
    ouro26: { nama: 'Ouro-2.6B', P: 0, R: 48, c: 4, K: 0, info: 'Config Ouro-2.6B: seluruh 48 layer diulang 4 kali.' },
    trm: { nama: 'TRM (bukan LLM)', P: 0, R: 2, c: 21, K: 0, info: 'TRM (arXiv 2510.04871, Tabel 1): jaringan 2 layer, T(n+1) = 3 × 7 = 21 aplikasi per langkah supervisi → 42 aplikasi layer, hingga 16 langkah supervisi. Model teka-teki 7M parameter, bukan LLM.' },
    bebas: { nama: 'bebas', info: 'Mode bebas: isi P, R, K sendiri. Kedalaman efektif = P + R·c + K; layer unik = P + R + K.' },
  };
  LOOP.calc = (P, R, cyc, K) => ({ unik: P + R + K, eff: P + R * cyc + K, ratio: (P + R * cyc + K) / Math.max(1, P + R + K) });
  VAI.lab('lab-loop-kedalaman', (el) => {
    const { c, r } = kit(el);
    let st = null;
    let towerP = null, curveP = null;
    const stack = (ctx, theme, x, yBase, bw, segs, scale) => { // segs: [{n, color, label}], bawah → atas
      let y = yBase;
      segs.forEach((sg) => {
        const hh = Math.max(sg.n > 0 ? 3 : 0, sg.n * scale);
        if (hh <= 0) return;
        ctx.save(); ctx.globalAlpha = 0.28; ctx.fillStyle = sg.color; ctx.fillRect(x, y - hh, bw, hh); ctx.restore();
        ctx.save(); ctx.strokeStyle = sg.color; ctx.lineWidth = 1.2; ctx.strokeRect(x + 0.5, y - hh + 0.5, bw - 1, hh - 1); ctx.restore();
        if (sg.label && hh >= 15) Plot.text(ctx, Plot.fitText(ctx, [sg.label, sg.short || sg.label], bw - 6, { size: 11, theme }), x + bw / 2, y - hh / 2 + 4, { theme, size: 11, align: 'center', color: theme.ink });
        y -= hh;
      });
      return y;
    };
    towerP = Plot.mount(r('tower'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const { P, R, K, cyc } = st, orange = css('--orange'), top = 40, base = h - 30, avail = base - top;
      const scale = avail / Math.max(1, st.eff), bw = Math.min(120, (w - 50) / 2);
      const x1 = 14, x2 = x1 + bw + 22;
      Plot.text(ctx, 'disimpan', x1 + bw / 2, 18, { theme, size: 12, weight: 650, align: 'center', color: theme.ink2 });
      Plot.text(ctx, `${nf(st.unik, 0)} layer`, x1 + bw / 2, 33, { theme, size: 11.5, mono: true, align: 'center' });
      Plot.text(ctx, 'dijalankan per token', x2 + bw / 2, 18, { theme, size: 12, weight: 650, align: 'center', color: theme.ink2 });
      Plot.text(ctx, `${nf(st.eff, 0)} aplikasi`, x2 + bw / 2, 33, { theme, size: 11.5, mono: true, align: 'center' });
      stack(ctx, theme, x1, base, bw, [{ n: P, color: theme.green, label: `prelude ${P}`, short: `P ${P}` }, { n: R, color: orange, label: `loop ${R} × ${cyc}`, short: `R ${R}` }, { n: K, color: theme.cyan, label: `coda ${K}`, short: `K ${K}` }], scale);
      const segs = [{ n: P, color: theme.green, label: `prelude ${P}`, short: `P ${P}` }];
      const showEach = R * scale >= 6 && cyc <= 64;
      if (showEach) for (let q = 0; q < cyc; q++) segs.push({ n: R, color: orange, label: q === 0 ? `pass 1 (${R})` : R * scale >= 15 ? `pass ${q + 1}` : '', short: `${q + 1}` });
      else segs.push({ n: R * cyc, color: orange, label: `loop ${R} × ${cyc}`, short: `${R}×${cyc}` });
      segs.push({ n: K, color: theme.cyan, label: `coda ${K}`, short: `K ${K}` });
      stack(ctx, theme, x2, base, bw, segs, scale);
      Plot.text(ctx, 'token masuk ↑', x1, h - 10, { theme, size: 11 });
    }, { height: 300 });
    curveP = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const cmax = Math.max(8, st.cyc + 2), items = [{ label: 'kedalaman efektif / layer unik', color: css('--orange') }, { label: 'parameter (layer unik)', color: theme.green }];
      const rows = Plot.legendRows(ctx, items, w - 56, theme).length;
      const a = Plot.area(w, h, { l: 44, r: 12, t: 16 + 16 * rows, b: 36 });
      Plot.legendWrap(ctx, items, 44, 13, w - 56, theme);
      const ymax = Math.max(2, LOOP.calc(st.P, st.R, cmax, st.K).ratio * 1.05);
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, cmax], y: [0, ymax], theme, xlabel: 'siklus c', ylabel: '× tanpa loop' });
      const xs = Array.from({ length: cmax }, (_, i) => i + 1);
      Plot.line(ctx, xs, xs.map((cc) => LOOP.calc(st.P, st.R, cc, st.K).ratio), sx, sy, { color: css('--orange'), width: 2.4, clip: a });
      Plot.line(ctx, xs, xs.map(() => 1), sx, sy, { color: theme.green, width: 2.4, dash: [6, 4], clip: a });
      Plot.dot(ctx, sx(st.cyc), sy(st.ratio), 6, css('--orange'), theme.ink);
    }, { height: 300 });
    const readNum = (n) => { const v = Math.round(+c(n).value); return Number.isFinite(v) ? Math.max(0, Math.min(100, v)) : 0; };
    const compute = () => {
      const P = readNum('P'), R = readNum('R'), K = readNum('K'), cyc = +c('c').value, pre = LOOP.PRESET[c('preset').value];
      ['P', 'R', 'K'].forEach((n) => { if (+c(n).value !== readNum(n)) c(n).value = readNum(n); });
      const z = LOOP.calc(P, R, cyc, K);
      st = Object.assign({ P, R, K, cyc }, z);
      towerP.redraw(); curveP.redraw();
      let extra = '';
      if (pre && pre.act) extra = stat(nf(pre.act.nonloop + pre.act.perPass * cyc, 1) + 'B', 'aktivasi bobot per token (Inkling: 2,4B + 1,0B × c)', 'cyan');
      else if (pre && pre.glm) extra = stat(`+${nf((cyc - 1) * R, 0)} × 128`, 'KV tambahan gaya Z.ai: layer loop × jendela geser (inferensi)', 'cyan');
      r('out').innerHTML = (z.unik === 0 ? stat('–', 'isi minimal satu layer') : '') + stat(nf(z.unik, 0), 'layer unik (parameter)', 'acc') + stat(nf(z.eff, 0), 'kedalaman efektif (aplikasi layer)', 'acc') + stat('×' + nfx(z.ratio, 3), 'FLOP/token & latensi serial vs tanpa loop') + stat(nf(z.eff, 0), 'salinan KV layer bila tiap pass punya cache (gaya Inkling)') + extra;
      r('info').innerHTML = `<h4>${esc(pre ? pre.nama : 'bebas')}</h4><p class="small mb0">${pre ? pre.info : ''}</p>`;
    };
    const applyPreset = () => { const p = LOOP.PRESET[c('preset').value]; if (p && p.P != null) { c('P').value = p.P; c('R').value = p.R; c('K').value = p.K; c('c').value = p.c; VAI.refreshControls(el); } compute(); };
    c('preset').addEventListener('change', applyPreset);
    ['P', 'R', 'K'].forEach((n) => c(n).addEventListener('input', VAI.debounce(() => { const p = LOOP.PRESET[c('preset').value]; if (p && p.P != null && (readNum('P') !== p.P || readNum('R') !== p.R || readNum('K') !== p.K)) c('preset').value = 'bebas'; compute(); }, 60)));
    c('c').addEventListener('input', VAI.debounce(compute, 16));
    applyPreset();
  });

  /* =====================================================================
     LAB — Riset atau Sudah Dikirim? (aset tabel-alternatif)
     ===================================================================== */
  const STATUS = ['riset', 'bobot-terbuka-riset', 'dikirim-hibrida', 'dikirim-api', 'dikirim-bobot-terbuka', 'eksperimental', 'tidak-diketahui'];
  const grpOf = (s) => (s.startsWith('dikirim') || s === 'eksperimental' ? 'hijau' : s === 'bobot-terbuka-riset' ? 'kuning' : s === 'riset' ? 'abu' : 'putus');
  const PS = (M21.PS = {});
  PS.rows = () => (VAI.assets['tabel-alternatif'] || { baris: [] }).baris;
  PS.filter = (rows, f) => rows.filter((b) => (!f.sumbu || b.sumbu === f.sumbu) && (!f.status || f.status.has(b.status)) && (!f.q || ['keluarga', 'gagasan', 'bukti'].some((k) => b[k].toLowerCase().includes(f.q.toLowerCase()))));
  const yearOf = (d) => { const [y, m, dd] = d.split('-').map(Number); return y + (m - 1) / 12 + (dd - 1) / 365; };
  VAI.lab('lab-peta-status', (el) => {
    const { c, r } = kit(el), rows = PS.rows();
    const chips = r('chips');
    chips.innerHTML = STATUS.map((s) => `<label class="toggle"><input type="checkbox" data-st="${s}" checked> ${s}</label>`).join('');
    let shown = rows, sel = null, stripP = null;
    const colOf = (theme, s) => { const g = grpOf(s); return g === 'hijau' ? theme.green : g === 'kuning' ? theme.yellow : theme.muted; };
    stripP = Plot.mount(r('strip'), ({ ctx, w, theme }) => {
      const n = shown.length, rh = 22, lw = w < 560 ? 0 : 230, a = { x0: lw + (lw ? 10 : 30), x1: w - 14, y0: 26 };
      const X = (t) => a.x0 + (t - 2018.5) / (2027 - 2018.5) * (a.x1 - a.x0);
      Plot.text(ctx, Plot.fitText(ctx, ['paper kunci (tanggal arXiv) → tanggal cek 24 Des 2026', 'paper kunci → 24 Des 2026'], w - 16, { size: 12, weight: 650, theme }), 8, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      for (let y = 2019; y <= 2026; y++) { const x = X(y); ctx.save(); ctx.strokeStyle = theme.line; ctx.beginPath(); ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y0 + Math.max(1, n) * rh); ctx.stroke(); ctx.restore(); if (w >= 420 || y % 2 === 1) Plot.text(ctx, String(y), x, a.y0 + Math.max(1, n) * rh + 14, { theme, size: 10.5, mono: true, align: 'center' }); }
      const cek = X(yearOf('2026-12-24'));
      ctx.save(); ctx.strokeStyle = theme.accent; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(cek, a.y0 - 4); ctx.lineTo(cek, a.y0 + Math.max(1, n) * rh); ctx.stroke(); ctx.restore();
      if (!n) { Plot.text(ctx, 'tidak ada baris yang cocok dengan filter', a.x0, a.y0 + 16, { theme, size: 12 }); return; }
      shown.forEach((b, i) => {
        const y = a.y0 + i * rh + rh / 2, col = colOf(theme, b.status);
        if (b.id === sel) { ctx.save(); ctx.globalAlpha = 0.14; ctx.fillStyle = theme.accent; ctx.fillRect(4, y - rh / 2, w - 8, rh); ctx.restore(); }
        if (lw) Plot.text(ctx, Plot.fitText(ctx, [b.keluarga, b.keluarga.slice(0, 30) + '…'], lw - 8, { size: 11, theme }), 8, y + 4, { theme, size: 11, color: theme.ink2 });
        const xs = b.paper.map((p) => X(yearOf(p.tanggal)));
        if (xs.length) { ctx.save(); ctx.strokeStyle = col; ctx.globalAlpha = 0.5; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(Math.min(...xs), y); ctx.lineTo(cek, y); ctx.stroke(); ctx.restore(); }
        xs.forEach((x) => Plot.dot(ctx, x, y, 4.5, col, theme.bg));
        if (!xs.length) { ctx.save(); ctx.strokeStyle = theme.muted; ctx.setLineDash([3, 3]); ctx.strokeRect(cek - 9, y - 6, 18, 12); ctx.restore(); }
        if (!lw) Plot.text(ctx, String(i + 1), 8, y + 4, { theme, size: 10.5, mono: true });
      });
    }, { height: 120 });
    const badge = (s) => { const g = grpOf(s), cls = g === 'hijau' ? 'green' : g === 'kuning' ? 'yellow' : ''; return `<span class="badge ${cls}"${g === 'putus' ? ' style="border:1px dashed var(--muted)"' : ''}>${esc(s)}</span>`; };
    const detail = () => {
      const b = rows.find((x) => x.id === sel);
      if (!b) { r('detail').innerHTML = '<p class="small mb0 muted">Klik satu baris tabel untuk melihat bukti, paper kunci, dan sumber primernya.</p>'; return; }
      r('detail').innerHTML = `<h4>${esc(b.keluarga)}</h4><p class="small">${esc(b.gagasan)}</p><p class="small"><b>Status:</b> ${badge(b.status)} · <b>bukti:</b> ${esc(b.label_bukti)}</p><p class="small">${esc(b.bukti)}</p>` +
        (b.paper.length ? `<table>${b.paper.map((p) => `<tr><td>${esc(p.judul)}</td><td><code>${esc(p.arxiv)}</code> · ${esc(p.tanggal)}</td></tr>`).join('')}</table>` : '') +
        `<p class="small mb0">${b.url ? `Sumber primer: <a href="${esc(b.url)}" target="_blank" rel="noopener">${esc(b.url)}</a>` : 'Tidak ada sumber resmi tentang arsitektur.'} · dicek ${esc(b.dicek)}</p>`;
    };
    const render = () => {
      const status = new Set(Array.from(chips.querySelectorAll('input[data-st]')).filter((x) => x.checked).map((x) => x.dataset.st));
      shown = PS.filter(rows, { sumbu: c('sumbu').value, status, q: c('q').value.trim() });
      if (sel && !shown.some((b) => b.id === sel)) sel = null;
      stripP.setHeight(26 + Math.max(1, shown.length) * 22 + 22);
      const sempit = el.clientWidth < 560;
      r('tabel').innerHTML = `<table><thead><tr><th>#</th><th>Keluarga</th>${sempit ? '' : '<th>Sumbu</th>'}<th>Status</th><th>Paper kunci</th></tr></thead><tbody>${shown.map((b, i) => `<tr data-id="${esc(b.id)}" tabindex="0" style="cursor:pointer${b.id === sel ? ';background:var(--accent-soft)' : ''}"><td>${i + 1}</td><td>${esc(b.keluarga)}</td>${sempit ? '' : `<td>${esc(b.sumbu)}</td>`}<td>${badge(b.status)}</td><td>${b.paper.length ? (() => { const ys = b.paper.map((p) => +p.tanggal.slice(0, 4)); const a0 = Math.min(...ys), a1 = Math.max(...ys); return a0 === a1 ? String(a0) : a0 + '–' + a1; })() : '–'}</td></tr>`).join('')}</tbody></table>`;
      const cnt = {}; shown.forEach((b) => { cnt[b.status] = (cnt[b.status] || 0) + 1; });
      const kirim = shown.filter((b) => grpOf(b.status) === 'hijau').length;
      r('out').innerHTML = stat(`${shown.length} dari ${rows.length}`, 'baris tampil', 'acc') + stat(nf(kirim, 0), 'dikirim-* + eksperimental', 'good') + STATUS.filter((s) => cnt[s]).map((s) => stat(nf(cnt[s], 0), s)).join('');
      detail();
    };
    r('tabel').addEventListener('click', (e) => { const tr = e.target.closest('tr[data-id]'); if (!tr) return; sel = tr.dataset.id; render(); });
    r('tabel').addEventListener('keydown', (e) => { if (e.key !== 'Enter') return; const tr = e.target.closest('tr[data-id]'); if (!tr) return; sel = tr.dataset.id; render(); });
    c('sumbu').addEventListener('change', render);
    chips.addEventListener('change', render);
    c('q').addEventListener('input', VAI.debounce(render, 80));
    render();
  });

  /* ---------- selftest: dipakai QA. Nilai acuan dari R21 §7 dan code/*.py, bukan dari kode lab ini ---------- */
  M21.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [], id = (w) => TXT.mini.encode([w])[0];
    // State Selektif (R21 §7.3)
    const w5 = (D) => SSM.weights(D, 1).W.slice(0, 6).map((r) => r[5]);
    out.push(row('lab-ssm-state', 'seragam 0,1: bobot token 0 di h5', w5(Array(6).fill(0.1))[0], 0.0607, 1e-4));
    out.push(row('lab-ssm-state', 'token-0 penting: bobot token 0', w5([2, 0.05, 0.05, 0.05, 0.05, 0.05])[0], 1.5576, 1e-4));
    out.push(row('lab-ssm-state', 'token-4 menimpa: bobot token 0', w5([2, 0.05, 0.05, 0.05, 3, 0.05])[0], 0.0815, 1e-4));
    out.push(row('lab-ssm-state', 'token-4 menimpa: bobot token 4', w5([2, 0.05, 0.05, 0.05, 3, 0.05])[4], 2.8537, 1e-4));
    out.push(row('lab-ssm-state', 'Δ besar semua: bobot token 3', w5(Array(6).fill(1))[3], 0.1353, 1e-4));
    out.push(row('lab-ssm-state', 'waktu paruh a = 0,99', SSM.halfLife(0.99), 68.97, 0.005));
    out.push(row('lab-ssm-state', 'waktu paruh a = 0,999', SSM.halfLife(0.999), 692.8, 0.05));
    out.push(row('lab-ssm-state', 'KV Llama-3.1-8B byte/token (2·32·8·128·2)', 2 * 32 * 8 * 128 * 2, 131072, 0));
    // enumerasi + 3D (R21 §7.0, §7.1)
    const cnt = (L) => DM.canvas(L).N;
    out.push(row('lab-ar-vs-diffusion-3d', 'jumlah kalimat L = 5 (tabel 7.0)', cnt(5), 4116, 0));
    out.push(row('lab-ar-vs-diffusion-3d', 'jumlah kalimat L = 6', cnt(6), 9648, 0));
    const cv5 = DM.canvas(5), s0 = DM.stats(cv5, 0, 0);
    out.push(row('lab-ar-vs-diffusion-3d', 'keyakinan L5 kosong, posisi 2', s0[2].max, 0.315, 1e-4));
    out.push(row('lab-ar-vs-diffusion-3d', 'keyakinan L5 kosong, posisi 3', s0[3].max, 0.1272, 1e-4));
    const tk = [id('hewan'), -1, -1, -1, -1], g1 = DM.groupOf(cv5, 1, tk), s1 = DM.stats(cv5, 1, g1);
    out.push(row('lab-ar-vs-diffusion-3d', 'keyakinan {0: hewan}, posisi 3', s1.find((q) => q.i === 3).max, 0.3333, 1e-4));
    const ne = DM.nelbo(['hewan', 'budi', 'adalah', 'anjing', '.'].map(id));
    out.push(row('lab-ar-vs-diffusion-3d', 'lintasan AR "hewan budi adalah anjing ." −Σlog', ne.nll, 3.657357, 1e-6));
    out.push(row('lab-ar-vs-diffusion-3d', 'P(sah) L5 paling yakin k = 2', DM.solve(5, 'yakin', 2).pv, 0.540929, 1e-6));
    out.push(row('lab-ar-vs-diffusion-3d', 'P(sah) L5 paling yakin k = 3', DM.solve(5, 'yakin', 3).pv, 0.88324, 1e-6));
    // denoise (R21 §7.2)
    out.push(row('lab-denoise-teks', 'P(sah) L5 k1 (semua sekaligus)', DM.solve(5, 'acak', 1).pv, 0.040827, 1e-6));
    out.push(row('lab-denoise-teks', 'P(sah) L5 k2 acak', DM.solve(5, 'acak', 2).pv, 0.305552, 1e-6));
    out.push(row('lab-denoise-teks', 'P(sah) L5 k2 kiri-kanan', DM.solve(5, 'kiri-kanan', 2).pv, 0.11901, 1e-6));
    out.push(row('lab-denoise-teks', 'P(sah) L4 k2 paling yakin', DM.solve(4, 'yakin', 2).pv, 0.984369, 1e-6));
    out.push(row('lab-denoise-teks', 'P(sah) L6 k2 paling yakin (lebih buruk dari acak)', DM.solve(6, 'yakin', 2).pv, 0.261073, 1e-6));
    out.push(row('lab-denoise-teks', 'P(sah) L6 k2 acak', DM.solve(6, 'acak', 2).pv, 0.512795, 1e-6));
    out.push(row('lab-denoise-teks', 'EB L5 γ 0,1: P(sah)', DM.solve(5, 'eb', 0, 0.1).pv, 1, 1e-9));
    out.push(row('lab-denoise-teks', 'EB L5 γ 0,1: E[langkah]', DM.solve(5, 'eb', 0, 0.1).steps, 3.7678, 1e-4));
    out.push(row('lab-denoise-teks', 'EB L5 γ 2: P(sah)', DM.solve(5, 'eb', 0, 2).pv, 0.771437, 1e-6));
    out.push(row('lab-denoise-teks', 'total correlation L5 (nat)', DM.tc(5).TC, 4.4279, 1e-4));
    out.push(row('lab-denoise-teks', 'total correlation L3 (nat)', DM.tc(3).TC, 0, 1e-9));
    out.push(row('lab-denoise-teks', 'NELBO "budi makan nasi ." = 5,523931', DM.nelbo(['budi', 'makan', 'nasi', '.'].map(id)).nelbo, 5.523931, 1e-6));
    // loop (R21 §7.4)
    const L = (p) => LOOP.calc(p.P, p.R, p.c, p.K);
    out.push(row('lab-loop-kedalaman', 'GLM-5.4 kedalaman efektif', L(LOOP.PRESET.glm).eff, 106, 0));
    out.push(row('lab-loop-kedalaman', 'GLM-5.4 layer unik', L(LOOP.PRESET.glm).unik, 78, 0));
    out.push(row('lab-loop-kedalaman', 'GLM-5.4 rasio', L(LOOP.PRESET.glm).ratio, 1.359, 0.001));
    out.push(row('lab-loop-kedalaman', 'Inkling 2 Mini efektif / unik', L(LOOP.PRESET.inkling).eff / L(LOOP.PRESET.inkling).unik, 2, 0));
    out.push(row('lab-loop-kedalaman', 'Inkling aktivasi c = 3 (B)', LOOP.PRESET.inkling.act.nonloop + 3 * LOOP.PRESET.inkling.act.perPass, 5.4, 1e-9));
    out.push(row('lab-loop-kedalaman', 'Huginn r = 32 efektif', L(LOOP.PRESET.huginn).eff, 132, 0));
    out.push(row('lab-loop-kedalaman', 'Ouro-1.4B efektif', L(LOOP.PRESET.ouro14).eff, 96, 0));
    out.push(row('lab-loop-kedalaman', 'TRM per langkah supervisi', L(LOOP.PRESET.trm).eff, 42, 0));
    // peta status (R21 §7.5)
    const rows = PS.rows(), by = (s) => rows.filter((b) => b.status === s).length;
    out.push(row('lab-peta-status', 'jumlah baris', rows.length, 16, 0));
    out.push(row('lab-peta-status', 'bobot-terbuka-riset', by('bobot-terbuka-riset'), 5, 0));
    out.push(row('lab-peta-status', 'dikirim-bobot-terbuka', by('dikirim-bobot-terbuka'), 3, 0));
    out.push(row('lab-peta-status', 'dikirim-hibrida', by('dikirim-hibrida'), 2, 0));
    out.push(row('lab-peta-status', 'filter sumbu "arah generasi"', PS.filter(rows, { sumbu: 'arah generasi' }).length, 4, 0));
    out.push(row('lab-peta-status', 'filter sumbu "memori"', PS.filter(rows, { sumbu: 'memori' }).length, 1, 0));
    out.push(row('lab-peta-status', 'cari "loop"', PS.filter(rows, { q: 'loop' }).length, 2, 0));
    return out;
  };
})();
