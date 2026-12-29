/* =========================================================================
   M36 · Generasi Gambar & Video di dalam LLM — lab interaktif
   hero-m36 · tabel-generasi-view · lab-tiga-pola-3d · lab-vq-gambar · lab-ar-gambar · lab-kepala-diffusion · lab-anggaran-video
   Semua angka dihitung di browser. RNG = IMG.rng (mulberry32), replika bit-per-bit project/llm_mini/rng.py,
   sehingga hasil identik dengan code/*.py. Vektor uji: research/R36-generasi-multimodal.md §7 + sidecar JSON.
   ========================================================================= */
(function () {
  'use strict';
  const M36 = (VAI.m36 = VAI.m36 || {});
  const { floor, ceil, sqrt, log, log2, exp, abs, min, max, round, PI, hypot, cos, sin } = Math;

  /* ---------- utilitas tampilan ---------- */
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
  const ni = (v) => Math.round(v).toLocaleString('id-ID');
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  const segSet = (seg, v) => { if (!seg) return; seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === String(v); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); }); seg.dataset.value = String(v); };
  const reduced = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const sci = (v, d = 2) => { if (v === 0) return '0'; const e = floor(Math.log10(abs(v))), m = v / 10 ** e; return nf(m, d) + '·10' + String(e).split('').map((ch) => SUP[ch]).join(''); };
  const watch = (el, cb) => { const io = new IntersectionObserver((es) => cb(es[es.length - 1].isIntersecting)); io.observe(el); return io; };

  /* ---------- warna token gambar (isi gambar, bukan warna antarmuka) ---------- */
  const TOK = [
    { nama: 'langit', c: '#7fb3e3', s: '.' }, { nama: 'matahari', c: '#f2c94c', s: 'o' }, { nama: 'awan', c: '#e9eef4', s: '~' },
    { nama: 'rumput', c: '#4f9a4a', s: '"' }, { nama: 'dinding', c: '#c8574b', s: '#' }, { nama: 'atap', c: '#6b2f27', s: '^' },
  ];

  /* =====================================================================
     INTI 1 — tiga pola (R36 §7.1)
     ===================================================================== */
  const tigaPola = (res, S, cfg, mode) => {
    const N = (res / 16) ** 2;
    return { N, a: { forward: N }, b: { langkahAR: mode === 'raster' ? N : 64, evalKepala: N * S }, c: { encoder: 1, dit: S * (cfg ? 2 : 1), tokenPerForward: N } };
  };
  M36.tigaPola = tigaPola;

  /* =====================================================================
     INTI 2 — tokenizer gambar mainan (R36 §7.2; identik code/vq_gambar_mainan.py)
     ===================================================================== */
  const IMG_N = 32;
  /** gambar sintetis 32×32×3 (HWC, Float64Array), urutan uniform y → x → kanal */
  const gambarSintetis = (seed = 36, amp = 0.06) => {
    const H = IMG_N, W = IMG_N, out = new Float64Array(H * W * 3), r = IMG.rng(seed);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const t = y / (H - 1), u = x / (W - 1);
      let c = [0.35 + 0.25 * t, 0.55 + 0.20 * t - 0.10 * u, 0.95 - 0.15 * t];
      if ((x - 23) ** 2 + (y - 8) ** 2 <= 25) c = [1.00, 0.85, 0.25];
      if (y >= 22 + floor(abs(x - 16) / 8)) c = [0.30, 0.62, 0.28];
      if (y >= 10 && y <= 14 && abs(2 * x - 19) <= 2 * y - 19) c = [0.45, 0.20, 0.18];
      if (x >= 6 && x <= 13 && y >= 15 && y <= 23) c = [0.80, 0.35, 0.30];
      if (x >= 9 && x <= 10 && y >= 19 && y <= 23) c = [0.35, 0.22, 0.15];
      for (let ch = 0; ch < 3; ch++) out[(y * W + x) * 3 + ch] = min(1, max(0, c[ch] + amp * (r.uniform() - 0.5)));
    }
    return out;
  };
  let IMG36 = null;
  const gambar = () => (IMG36 = IMG36 || gambarSintetis());
  /** patch p×p dalam urutan raster blok; isi (y, x, kanal) */
  const patches = (img, p) => {
    const nb = IMG_N / p, X = [];
    for (let by = 0; by < nb; by++) for (let bx = 0; bx < nb; bx++) {
      const v = new Float64Array(3 * p * p); let k = 0;
      for (let y = by * p; y < (by + 1) * p; y++) for (let x = bx * p; x < (bx + 1) * p; x++) for (let ch = 0; ch < 3; ch++) v[k++] = img[(y * IMG_N + x) * 3 + ch];
      X.push(v);
    }
    return X;
  };
  const d2 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; } return s; };
  const kmInit = (X, K) => {
    const C = [Float64Array.from(X[0])], D = X.map((x) => d2(x, C[0]));
    while (C.length < K) { let j = 0; for (let i = 1; i < D.length; i++) if (D[i] > D[j]) j = i; C.push(Float64Array.from(X[j])); for (let i = 0; i < D.length; i++) D[i] = min(D[i], d2(X[i], X[j])); }
    return C;
  };
  const kmAssign = (X, C) => { const a = new Int32Array(X.length); for (let i = 0; i < X.length; i++) { let b = 0, bd = d2(X[i], C[0]); for (let k = 1; k < C.length; k++) { const dd = d2(X[i], C[k]); if (dd < bd) { bd = dd; b = k; } } a[i] = b; } return a; };
  const kmUpdate = (X, a, C) => { const K = C.length, dim = X[0].length, S = Array.from({ length: K }, () => new Float64Array(dim)), n = new Int32Array(K); for (let i = 0; i < X.length; i++) { const k = a[i]; n[k]++; const s = S[k], x = X[i]; for (let j = 0; j < dim; j++) s[j] += x[j]; } return C.map((c, k) => (n[k] ? S[k].map((v) => v / n[k]) : c)); };
  const sama = (a, b) => { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; };
  /** k-means deterministik; return {C, a, it} (it = jumlah update sebelum penugasan stabil, sama dengan Python) */
  const kmeans = (X, K, iters = 50) => {
    let C = kmInit(X, K), a = null;
    for (let it = 1; it <= iters; it++) { const b = kmAssign(X, C); if (a && sama(a, b)) return { C, a: b, it: it - 1 }; a = b; C = kmUpdate(X, a, C); }
    return { C, a, it: iters };
  };
  const vqStats = (X, C, a, p, K) => {
    const N = X.length; let s = 0; for (let i = 0; i < N; i++) s += d2(X[i], C[a[i]]);
    const mse = s / (N * 3 * p * p), bit = N * log2(K);
    return { N, mse, psnr: mse > 0 ? 10 * Math.log10(1 / mse) : Infinity, bit, rasio: 24576 / bit, kode: new Set(a).size, angka: K * 3 * p * p };
  };
  const vq = (p, K) => { const X = patches(gambar(), p), r = kmeans(X, K); return Object.assign({ X, C: r.C, a: r.a, it: r.it, p, K }, vqStats(X, r.C, r.a, p, K)); };
  M36.vq = vq; M36.gambarSintetis = gambarSintetis;

  /* =====================================================================
     INTI 3 — n-gram atas token gambar (R36 §7.3; identik code/ar_token_gambar.py)
     ===================================================================== */
  const G = 8, NOL = 6, LANGIT = 0, MATAHARI = 1, AWAN = 2, RUMPUT = 3, DINDING = 4, ATAP = 5;
  const MODE = { bigram: ['raster', 2], trigram: ['raster', 3], '9gram': ['raster', 9], '2d': ['2d', 2], '2d_baris': ['2db', 2] };
  const MODE_LABEL = { bigram: 'bigram raster', trigram: 'trigram raster', '9gram': '9-gram raster', '2d': '2D (atas, kiri)', '2d_baris': '2D + nomor baris' };
  const adegan = (r) => {
    const g = Array.from({ length: G }, () => new Array(G).fill(LANGIT));
    const h = 4 + r.int(0, 2);
    for (let y = h; y < G; y++) for (let x = 0; x < G; x++) g[y][x] = RUMPUT;
    const adaM = r.uniform() < 0.7, sx = r.int(0, 7), sy = r.int(0, 1);
    if (adaM) g[sy][sx] = MATAHARI;
    const adaA = r.uniform() < 0.5, cx = r.int(0, 6), cy = r.int(1, 2);
    if (adaA) for (const x of [cx, cx + 1]) if (g[cy][x] === LANGIT) g[cy][x] = AWAN;
    const adaR = r.uniform() < 0.8, lebar = 2 + r.int(0, 1), hx = r.int(0, G - lebar);
    if (adaR) for (let x = hx; x < hx + lebar; x++) { g[h - 3][x] = ATAP; g[h - 2][x] = DINDING; g[h - 1][x] = DINDING; }
    return [].concat(...g);
  };
  let DATA = null;
  const dataset = () => { if (!DATA) { const r = IMG.rng(36); DATA = Array.from({ length: 200 }, () => adegan(r)); } return DATA; };
  const konteks = (g, i, mode, n) => {
    const y = floor(i / G), x = i % G;
    if (mode === '2d' || mode === '2db') { const a = y > 0 ? g[i - G] : NOL, k = x > 0 ? g[i - 1] : NOL; return mode === '2d' ? a + ',' + k : y + '|' + a + ',' + k; }
    const t = []; for (let k = n - 1; k >= 1; k--) t.push(i - k >= 0 ? g[i - k] : NOL); return t.join(',');
  };
  const TABS = {};
  const tabel = (nama) => {
    if (TABS[nama]) return TABS[nama];
    const [mode, n] = MODE[nama], tab = new Map();
    for (const g of dataset()) for (let i = 0; i < G * G; i++) { const key = konteks(g, i, mode, n); let c = tab.get(key); if (!c) { c = new Float64Array(6); tab.set(key, c); } c[g[i]]++; }
    return (TABS[nama] = tab);
  };
  const dist = (tab, key, alpha = 0.05, T = 1) => {
    const cnt = tab.get(key); let S = 0; if (cnt) for (let k = 0; k < 6; k++) S += cnt[k];
    let p = new Float64Array(6); for (let k = 0; k < 6; k++) p[k] = ((cnt ? cnt[k] : 0) + alpha) / (S + 6 * alpha);
    if (T !== 1) { let z = 0; const q = p.map((v) => v ** (1 / T)); for (let k = 0; k < 6; k++) z += q[k]; p = q.map((v) => v / z); }
    return p;
  };
  const pick = (p, u) => { let S = 0; for (let i = 0; i < p.length; i++) S += p[i]; let c = 0; for (let i = 0; i < p.length; i++) { c += p[i]; if (c > u * S) return i; } return p.length - 1; };
  const sampel = (nama, T, rng) => {
    const tab = tabel(nama), [mode, n] = MODE[nama], g = new Array(G * G).fill(0), trace = []; let lp = 0;
    for (let i = 0; i < G * G; i++) { const key = konteks(g, i, mode, n), p = dist(tab, key, 0.05, T), k = pick(p, rng.uniform()); g[i] = k; lp += log(p[k]); trace.push({ p, k, key, seen: tab.has(key), lp }); }
    return { g, lp, trace };
  };
  /** aturan dunia (sama dengan Python) + alasan pertama yang gagal */
  const sah = (g) => {
    const M = (y, x) => g[y * G + x], hs = new Set();
    for (let x = 0; x < G; x++) {
      const ys = []; for (let y = 0; y < G; y++) if (M(y, x) === RUMPUT) ys.push(y);
      if (!ys.length) return { ok: false, why: `kolom ${x + 1} tidak punya rumput` };
      if (ys.length !== G - ys[0] || ys.some((v, k) => v !== ys[0] + k)) return { ok: false, why: `rumput kolom ${x + 1} tidak menyambung sampai bawah` };
      hs.add(ys[0]);
    }
    if (hs.size !== 1) return { ok: false, why: 'horizon tidak sama di semua kolom' };
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
      const t = M(y, x);
      if (t === DINDING && (y + 1 >= G || (M(y + 1, x) !== DINDING && M(y + 1, x) !== RUMPUT))) return { ok: false, why: `dinding di baris ${y + 1}, kolom ${x + 1} tidak berdiri di atas dinding atau rumput` };
      if (t === ATAP && (y + 1 >= G || M(y + 1, x) !== DINDING)) return { ok: false, why: `atap di baris ${y + 1}, kolom ${x + 1} tidak tepat di atas dinding` };
    }
    return { ok: true, why: 'memenuhi semua aturan dunia' };
  };
  const STATS = {};
  const statistik = (nama, T) => {
    const key = nama + '@' + T; if (STATS[key]) return STATS[key];
    let ok = 0; const uniq = new Set(), samples = [];
    for (let s = 0; s < 100; s++) { const r = sampel(nama, T, IMG.rng(1000 + s)), v = sah(r.g); ok += v.ok ? 1 : 0; uniq.add(r.g.join('')); if (s < 12) samples.push({ g: r.g, ok: v.ok }); }
    return (STATS[key] = { ok, unik: uniq.size, samples });
  };
  M36.ar = { dataset, tabel, dist, sampel, sah, statistik, konteks };

  /* =====================================================================
     INTI 4 — diskret vs kepala diffusion (R36 §7.4; identik code/kepala_diffusion_mainan.py)
     ===================================================================== */
  const S_ = 0.09, MU = Array.from({ length: 8 }, (_, k) => [1.5 * cos((k * 2 * PI) / 8), 1.5 * sin((k * 2 * PI) / 8)]);
  let GMM = null;
  const gmm = () => (GMM = GMM || GEN.preset('gauss8'));
  const tepi = (B) => { const e = Array.from({ length: B + 1 }, (_, i) => -2 + (4 * i) / B); return { lo: [-Infinity].concat(e.slice(1, -1)), hi: e.slice(1, -1).concat([Infinity]), ctr: Array.from({ length: B }, (_, i) => (e[i] + e[i + 1]) / 2) }; };
  const phi = (z) => exp(-0.5 * z * z) / sqrt(2 * PI);
  /** ∫_a^b (x − c)² N(x; μ, s²) dx dan massa ∫_a^b N (momen parsial Gaussian, presisi ganda lewat SIM.normCdf) */
  const momen = (a, b, mu, s, c) => {
    const al = a === -Infinity ? -Infinity : (a - mu) / s, be = b === Infinity ? Infinity : (b - mu) / s, m = mu - c;
    const F = (z) => (z === Infinity ? [1, 0] : z === -Infinity ? [0, 0] : [SIM.normCdf(z), phi(z)]);
    const [Pb, pb] = F(be), [Pa, pa] = F(al), zb = isFinite(be) ? be * pb : 0, za = isFinite(al) ? al * pa : 0;
    const I2 = Pb - zb - (Pa - za), I1 = -(pb - pa), I0 = Pb - Pa;
    return [s * s * I2 + 2 * s * m * I1 + m * m * I0, I0];
  };
  const QCACHE = {};
  const kuantisasi = (B) => {
    if (QCACHE[B]) return QCACHE[B];
    const { lo, hi, ctr } = tepi(B), P = new Float64Array(B * B); let err = 0;
    for (let k = 0; k < 8; k++) {
      let ex = 0, ey = 0; const px = [], py = [];
      for (let i = 0; i < B; i++) { let r = momen(lo[i], hi[i], MU[k][0], S_, ctr[i]); ex += r[0]; px.push(r[1]); r = momen(lo[i], hi[i], MU[k][1], S_, ctr[i]); ey += r[0]; py.push(r[1]); }
      err += (ex + ey) / 8;
      for (let iy = 0; iy < B; iy++) for (let ix = 0; ix < B; ix++) P[iy * B + ix] += (px[ix] * py[iy]) / 8;
    }
    let H = 0, terisi = 0, pmax = 0; for (const v of P) { if (v > 0) H -= v * log2(v); if (v > 1e-6) terisi++; if (v > pmax) pmax = v; }
    return (QCACHE[B] = { B, err, P, H, terisi, pmax, ctr, delta: 4 / B });
  };
  let REF = null;
  const acuan = () => (REF = REF || gmm().sample(400, IMG.rng(12)).x);
  const sampelDiskret = (B, seed = 11) => { const q = kuantisasi(B), r = IMG.rng(seed), X = new Float32Array(800); for (let i = 0; i < 400; i++) { const j = pick(q.P, r.uniform()), iy = floor(j / B), ix = j % B; X[2 * i] = q.ctr[ix]; X[2 * i + 1] = q.ctr[iy]; } return X; };
  let SCHED = null;
  /** jalankan kepala flow/DDIM dari derau; rekam lintasan nT titik pertama */
  const jalankan = (met, S, X0, nT = 0) => {
    const g = gmm(), path = nT ? [Array.from(X0.subarray(0, 2 * nT))] : null, rec = ({ x }) => { if (path) path.push(Array.from(x.subarray(0, 2 * nT))); };
    if (met === 'ddim') { SCHED = SCHED || GEN.schedule('linear', 1000); const ts = GEN.timesteps(1000, S, 'trailing'); return { x: GEN.diffuse({ model: (X, n, a, b) => g.epsBatch(X, n, a, b), x: X0, acp: SCHED.acp, ts, method: 'ddim', eta: 0, onStep: rec }).x, path, ts }; }
    return { x: GEN.flow({ model: (X, n, t) => g.vBatch(X, n, t), x: X0, steps: S, method: 'euler', onStep: rec }).x, path };
  };
  const derau = (seed) => GEN.randn(800, IMG.rng(seed));
  const titik = (met, S, xy) => jalankan(met, S, Float32Array.from(xy)).x;
  M36.kd = { kuantisasi, sampelDiskret, jalankan, derau, acuan, titik };

  /* =====================================================================
     INTI 5 — token video (R36 §7.5; identik code/hitung_token_video.py)
     ===================================================================== */
  const video = ({ dur, fps, H, W, rs, rt, p, ar = false, d = 5120, S = 50, cfg = true }) => {
    let F = round(dur * fps), T;
    if (!ar) { F = rt > 1 ? rt * ceil((F - 1) / rt) + 1 : F; T = (F - 1) / rt + 1; } else T = ceil(F / rt);
    const h = floor(H / (rs * p)), w = floor(W / (rs * p)), N = T * h * w, attn = 4 * N * N * d, lin = 24 * N * d * d;
    return { F, T, h, w, N, attn, lin, porsi: attn / (attn + lin), rel: (N / 4096) ** 2, langkah: ar ? N : S * (cfg ? 2 : 1), dipotong: H % (rs * p) !== 0 || W % (rs * p) !== 0 };
  };
  M36.video = video;

  /* =====================================================================
     HERO — token gambar berikutnya (model 2D + baris, T = 1), dihitung langsung
     ===================================================================== */
  VAI.lab('hero-m36', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: model n-gram 2D menggambar adegan 8 kali 8 token demi token dalam urutan raster. Kanan: gambar yang sama sebagai 64 bilangan bulat, dan distribusi peluang 6 token untuk langkah terakhir.');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'n-gram 2D atas 6 token gambar · 64 langkah raster · dihitung di browser'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), seeds = [7, 1000, 1001, 1003, 1004, 1006, 1008, 1010, 1002, 1011];
    let w = 420, h = 320, si = 0, res = null, ok = null, pos = 0, hold = 0, last = 0, visible = true, raf = 0;
    const next = () => { res = sampel('2d_baris', 1, IMG.rng(seeds[si % seeds.length])); ok = sah(res.g).ok; si++; pos = reduced() ? 64 : 0; };
    const draw = () => {
      if (!res) return;
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const pad = 14, narrow = w < 440, capH = (cap.offsetHeight || 24) + 12, top = 34;
      Plot.text(ctx, Plot.fitText(ctx, ['Gambar sebagai token: tebak token berikutnya', 'Tebak token gambar berikutnya', 'Token berikutnya'], w * 0.62, { size: 13.5, weight: 700, theme: th }), pad, 22, { size: 13.5, weight: 700, color: th.ink, theme: th });
      Plot.text(ctx, `langkah ${pos}/64`, w - pad, 22, { size: 12, align: 'right', mono: true, theme: th, color: th.muted });
      const avail = h - top - capH, barsH = narrow ? 6 * 12 + 10 : 0, g = floor(min(narrow ? (w - 3 * pad) * 0.5 : (w - 3 * pad) * 0.52, avail - barsH) / 8) * 8, cs = g / 8;
      // grid gambar
      for (let i = 0; i < 64; i++) {
        const y = floor(i / 8), x = i % 8, X = pad + x * cs, Y = top + y * cs;
        if (i < pos) { ctx.fillStyle = TOK[res.g[i]].c; ctx.fillRect(X, Y, cs, cs); }
        else { ctx.fillStyle = th.panel2; ctx.fillRect(X + 1, Y + 1, cs - 2, cs - 2); }
      }
      ctx.strokeStyle = th.line2; ctx.lineWidth = 1; ctx.strokeRect(pad + 0.5, top + 0.5, g, g);
      if (pos < 64) { const y = floor(pos / 8), x = pos % 8; ctx.strokeStyle = th.accent; ctx.lineWidth = 2.5; ctx.strokeRect(pad + x * cs + 1.5, top + y * cs + 1.5, cs - 3, cs - 3); }
      else { Plot.text(ctx, ok ? '✓ sah' : '✗ tidak sah', narrow ? w - pad : pad + g / 2, narrow ? top + 24 + 8 * min(15, floor((w - 2 * pad - g - pad) / 8)) * 0.92 + 14 : top + g + 16, { size: 12, align: narrow ? 'right' : 'center', weight: 650, theme: th, color: ok ? th.green : th.red }); }
      // kanan: 64 bilangan bulat
      const rx = pad * 2 + g, rw = w - rx - pad, fs = narrow ? 11 : 12.5, dg = min(narrow ? 15 : 19, floor(rw / 8));
      Plot.text(ctx, 'isi gambar = 64 bilangan bulat', rx, top + 9, { size: 11.5, theme: th, color: th.ink2 });
      ctx.save(); ctx.font = `600 ${fs}px ${th.mono}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (let i = 0; i < 64; i++) { const y = floor(i / 8), x = i % 8, X = rx + x * dg + dg / 2, Y = top + 24 + y * (dg * 0.92); ctx.fillStyle = i === pos - 1 ? th.accent : i < pos ? th.ink : th.faint; ctx.fillText(i < pos ? String(res.g[i]) : '·', X, Y); }
      ctx.restore();
      // distribusi langkah terakhir
      const st = pos > 0 ? res.trace[pos - 1] : res.trace[0], bx = narrow ? pad : rx, by = narrow ? top + g + 6 : top + 30 + 8 * dg * 0.92, bw = narrow ? w - 2 * pad : rw, rh = narrow ? 12 : 15;
      const lab = narrow ? 58 : 66;
      if (!narrow) Plot.text(ctx, `p(token ${pos > 0 ? pos : 1}) · ${st.seen ? 'konteks dikenal' : 'konteks baru'}`, bx, by - 4, { size: 11, theme: th, color: th.muted });
      for (let k = 0; k < 6; k++) {
        const Y = by + 4 + k * rh, v = st.p[k], L = max(1, (bw - lab - 46) * v);
        Plot.text(ctx, TOK[k].nama, bx + lab - 6, Y + rh * 0.72, { size: 10.5, align: 'right', theme: th, color: pos > 0 && k === st.k ? th.ink : th.muted });
        ctx.fillStyle = pos > 0 && k === st.k ? th.accent : th.violet; ctx.globalAlpha = pos > 0 && k === st.k ? 0.95 : 0.45; ctx.fillRect(bx + lab, Y + 2, L, rh - 4); ctx.globalAlpha = 1;
        Plot.text(ctx, nf(v, 3), bx + lab + L + 4, Y + rh * 0.72, { size: 10, theme: th, mono: true });
      }
    };
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 420; h = el.clientHeight || 320; cv.width = round(w * dpr); cv.height = round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw(); };
    const loop = (now) => {
      raf = requestAnimationFrame(loop);
      if (now - last < 90) return; last = now;
      if (pos < 64) { pos++; draw(); } else if (++hold > 20) { hold = 0; next(); draw(); }
    };
    new ResizeObserver(size).observe(el);
    watch(el, (v) => { visible = v; cancelAnimationFrame(raf); if (visible && !reduced()) raf = requestAnimationFrame(loop); });
    window.addEventListener('vai:theme', draw);
    next(); size();
  }, { eager: true });

  /* =====================================================================
     TABEL ASET — peta model per pola (VAI.assets['tabel-generasi'])
     ===================================================================== */
  VAI.lab('tabel-generasi-view', (el) => {
    const A = VAI.assets && VAI.assets['tabel-generasi'];
    const rowsEl = el.querySelector('[data-role=rows]'), fEl = el.querySelector('[data-role=filter]');
    if (!A) { rowsEl.innerHTML = '<tr><td colspan="5">Aset tabel-generasi tidak termuat.</td></tr>'; return; }
    const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
    const kat = (b) => (!b.terbuka ? 'tutup' : /^b/.test(b.pola) ? 'b' : /^a/.test(b.pola) ? 'a' : /^c/.test(b.pola) ? 'c' : 'lain');
    const kelas = (b) => (/^b2/.test(b.pola) ? 'b2' : /^b/.test(b.pola) ? 'b' : /^a/.test(b.pola) ? 'a' : /^c/.test(b.pola) ? 'c' : 'x');
    const lencana = (b) => { const p = b.pola; if (/^tidak/.test(p)) return '—'; if (/^dinyatakan/.test(p)) return 'resmi'; const m = p.match(/^[a-z0-9/-]+/i); return m ? m[0] : p; };
    const F = [['semua', 'Semua'], ['a', '(a) diskret AR'], ['b', '(b) kepala / di dalam LLM'], ['c', '(c) LLM sebagai encoder'], ['lain', 'hibrida & lain'], ['tutup', 'tertutup']];
    let cur = 'semua';
    const render = () => {
      fEl.innerHTML = F.map(([k, t]) => { const n = k === 'semua' ? A.baris.length : A.baris.filter((b) => kat(b) === k).length; return `<button type="button" data-k="${k}" class="${k === cur ? 'on' : ''}" aria-pressed="${k === cur}">${t} · ${n}</button>`; }).join('');
      rowsEl.innerHTML = A.baris.filter((b) => cur === 'semua' || kat(b) === cur).map((b) => {
        const nama = /^https?:/.test(b.sumber) ? `<a href="${esc(b.sumber)}" target="_blank" rel="noopener">${esc(b.nama)}</a>` : esc(b.nama);
        return `<tr><td>${nama}<div class="small muted">${esc(b.organisasi)} · ${esc(b.tanggal)}</div></td><td><span class="pola ${kelas(b)}">${esc(lencana(b))}</span>${lencana(b) !== b.pola ? `<span class="pola-full">${esc(b.pola)}</span>` : ''}</td><td>${esc(b.ukuran)}</td><td>${esc(b.lisensi)}</td><td>${esc(b.inti)}<div class="small muted">${/^https?:/.test(b.sumber) ? '' : 'sumber: ' + esc(b.sumber) + ' · '}keyakinan: ${esc(b.keyakinan)}</div></td></tr>`;
      }).join('');
    };
    fEl.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; cur = b.dataset.k; render(); });
    render();
  });

  /* =====================================================================
     LAB 36.1 — Tiga pola generasi gambar (3D)
     ===================================================================== */
  VAI.lab('lab-tiga-pola-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const H = () => (window.innerWidth < 560 ? 270 : window.innerWidth < 900 ? 400 : 440);
    const v = V3.create(host, { height: H(), grid: { size: 18, div: 18, y: -0.01 }, camera: [2, 9, 12], help: window.innerWidth < 560 ? 'Seret: putar · Klik balok: detail' : 'Seret: putar · Scroll: zoom · Klik balok: peran dan shape' });
    const st = { res: 1024, S: 50, cfg: true, mode: 'mar', sel: 'llm_a', anim: !reduced() };
    const ZA = -3.0, ZB = 0, ZC = 3.0;
    // gambar keluaran: (a) rekonstruksi VQ mainan p 4, K 16; (b), (c) gambar sintetis kontinu
    const toCanvas = (arr) => { const cv = document.createElement('canvas'); cv.width = cv.height = IMG_N; const g = cv.getContext('2d'), id = g.createImageData(IMG_N, IMG_N); for (let i = 0; i < IMG_N * IMG_N; i++) { for (let k = 0; k < 3; k++) id.data[4 * i + k] = round(arr[3 * i + k] * 255); id.data[4 * i + 3] = 255; } g.putImageData(id, 0, 0); return cv; };
    const recon = () => { const q = vq(4, 16), out = new Float64Array(IMG_N * IMG_N * 3), nb = IMG_N / 4; q.a.forEach((k, i) => { const by = floor(i / nb), bx = i % nb, cc = q.C[k]; let j = 0; for (let y = by * 4; y < by * 4 + 4; y++) for (let x = bx * 4; x < bx * 4 + 4; x++) for (let ch = 0; ch < 3; ch++) out[(y * IMG_N + x) * 3 + ch] = cc[j++]; }); return out; };
    const BOX = [
      // id, baris, x, ukuran [w,h,d], warna, label lebar, label sempit
      ['prompt_a', 'a', -7.25, [0.8, 0.45, 0.8], '--yellow', 'Prompt', ''], ['tok_a', 'a', -5.55, [0.9, 0.55, 0.9], '--muted', 'Tokenizer', ''], ['llm_a', 'a', -3.6, [1.7, 1.2, 1.2], '--violet', 'LLM', 'LLM'],
      ['logit_a', 'a', -1.3, [1.0, 0.75, 0.9], '--accent', 'softmax K', 'softmax'], ['samp_a', 'a', 0.45, [0.85, 0.55, 0.8], '--accent', 'Sampling', ''], ['dec_a', 'a', 2.3, [0.95, 0.55, 0.9], '--muted', 'Decoder VQ', ''],
      ['prompt_b', 'b', -7.25, [0.8, 0.45, 0.8], '--yellow', '', ''], ['llm_b', 'b', -4.8, [1.7, 1.2, 1.2], '--violet', 'LLM', 'LLM'], ['z_b', 'b', -2.75, [0.5, 0.45, 0.5], '--cyan', 'z_i', ''],
      ['head_b', 'b', -1.0, [1.3, 0.75, 0.9], '--green', 'Kepala diffusion', 'kepala'], ['x_b', 'b', 0.75, [0.55, 0.45, 0.55], '--cyan', 'x_i', ''], ['dec_b', 'b', 2.3, [0.95, 0.55, 0.9], '--muted', 'Decoder VAE', ''],
      ['prompt_c', 'c', -7.25, [0.8, 0.45, 0.8], '--yellow', '', ''], ['llm_c', 'c', -4.8, [1.7, 1.2, 1.2], '--violet', 'LLM/VLM beku', 'LLM'], ['hid_c', 'c', -2.75, [0.6, 0.45, 0.6], '--cyan', 'L × d', ''],
      ['dit_c', 'c', -0.55, [2.0, 1.2, 1.2], '--green', 'DiT / MMDiT', 'DiT'], ['noise_c', 'c', -0.55, [1.3, 0.22, 0.45], '--muted', 'derau', ''], ['dec_c', 'c', 2.3, [0.95, 0.55, 0.9], '--muted', 'Decoder VAE', ''],
    ];
    const Z = { a: ZA, b: ZB, c: ZC };
    const info = (id) => {
      const s = st, t = tigaPola(s.res, s.S, s.cfg, s.mode), N = ni(t.N), side = s.res / 16, lat = s.res / 8;
      const M = {
        prompt_a: ['Prompt', 'Teks permintaan. Tokenizer teks memecahnya menjadi ID; shape <code>(L,)</code>. Di pola (a) prompt dan token gambar berada di urutan yang sama.'],
        tok_a: ['Tokenizer teks', 'BPE biasa. Pada Chameleon kosakata 65.536 token sudah termasuk 8.192 kode gambar: teks dan gambar berbagi satu tabel ID dan satu softmax.'],
        llm_a: ['LLM (pola a)', `Transformer kausal; satu forward per token gambar, dengan KV cache. Untuk ${s.res}²: ${side} × ${side} = <b>${N} token</b>, jadi ${N} forward berurutan.<br>Contoh terbuka: Janus-Pro 7B (VQ f16, K 16.384; 384² → 576 token), Chameleon (512² → 1.024 token, K 8.192), Emu3.5 (1024² → 4.096 token).`],
        logit_a: ['Kepala logit', 'Proyeksi linear ke K kode gambar lalu softmax. Shape per langkah <code>1 × K</code> (Janus: 1 × 16.384).'],
        samp_a: ['Sampling', `Temperature, top-k, top-p, CFG seperti teks (M26). Hasilnya satu bilangan bulat; diulang ${N} kali, satu token per langkah.`],
        dec_a: ['Decoder VQ', `Lookup codebook lalu konvolusi upsample: ${side} × ${side} indeks → ${s.res} × ${s.res} × 3 piksel (f = 16).`],
        img_a: ['Gambar (pola a)', 'Ilustrasi: rekonstruksi VQ mainan dari Lab 36.2 (patch 4, K 16). Nilai gambar lewat bottleneck diskret.'],
        prompt_b: ['Prompt', 'Token teks di awal urutan, seperti pola (a).'],
        llm_b: ['LLM (pola b)', `Transformer; keluaran di posisi i adalah vektor kondisi <code>z_i</code>, bukan logit. Mode ${s.mode === 'mar' ? 'MAR (bertopeng, urutan acak): <b>64 langkah AR</b> (default kode MAR)' : `raster: <b>${N} langkah AR</b>`}. NextStep-1: backbone AR 14 miliar parameter.`],
        z_b: ['z_i', 'Vektor kondisi per token. Pada MAR lebarnya sama dengan decoder (768–1.280). Gradien loss diffusion mengalir ke sini.'],
        head_b: ['Kepala diffusion', `MLP residual dengan AdaLN; default paper 3 blok × 1.024, MAR-H rilis 12 × 1.536. Dijalankan S = ${s.S} langkah per token → ${N} × ${s.S} = <b>${ni(t.b.evalKepala)} evaluasi</b>. NextStep-1: kepala flow 157 juta parameter.`],
        x_b: ['x_i kontinu', 'Nilai token: vektor laten VAE (MAR: 16 kanal). Tidak ada kuantisasi, tidak ada codebook.'],
        dec_b: ['Decoder VAE', `Laten kontinu ${side} × ${side} × C → ${s.res} × ${s.res} × 3 piksel.`],
        img_b: ['Gambar (pola b)', 'Ilustrasi: gambar sintetis Lab 36.2, nilai kontinu.'],
        prompt_c: ['Prompt', 'Satu-satunya masukan LLM di pola (c).'],
        llm_c: ['LLM/VLM beku (pola c)', 'Dijalankan <b>sekali</b> dan tidak mengambil sampel. Qwen-Image: Qwen2.5-VL-7B → L × 3.584; Z-Image: Qwen3-4B → L × 2.560; FLUX.2 [dev]: tiga lapis Mistral Small 3 → L × 15.360.'],
        hid_c: ['Hidden state L × d', 'Satu vektor per token prompt: kondisi bagi DiT lewat cross-attention atau joint attention (MMDiT).'],
        dit_c: ['DiT / MMDiT', `Memproses <b>semua</b> token gambar di setiap langkah: ${s.res}² dengan f8 + patch 2 → ${N} token × 64 angka. Qwen-Image MMDiT: 20,43 miliar parameter, 60 blok. Forward: S × ${s.cfg ? '2 (CFG)' : '1'} = <b>${t.c.dit}</b>.`],
        noise_c: ['Derau laten', `Titik awal sampler: derau Gaussian ${lat} × ${lat} × 16 (VAE f8, 16 kanal).`],
        dec_c: ['Decoder VAE', `${lat} × ${lat} × 16 → ${s.res} × ${s.res} × 3.`],
        img_c: ['Gambar (pola c)', 'Ilustrasi: gambar sintetis Lab 36.2, nilai kontinu.'],
      };
      const [judul, isi] = M[id] || M.llm_a;
      const warn = s.S === 1 && /_(b|c)$/.test(id) ? '<p class="small" style="color:var(--red)"><b>S = 1:</b> satu langkah denoising menghasilkan rata-rata yang kabur. Lihat <a href="#lab-kepala-diffusion">Lab 36.4</a>.</p>' : '';
      return `<h4>${judul}</h4><p class="small">${isi}</p>${warn}`;
    };
    let meshes = {}, flows = [];
    const flowSpeed = (n) => (st.anim ? 0.06 + 0.035 * Math.log10(max(1, n)) : 0);
    const build = () => {
      if (!v) return;
      v.clear(); flows.forEach((f) => f.stop()); flows = []; meshes = {};
      const narrow = host.clientWidth < 560;
      BOX.forEach(([id, row, x, size, color, lab, short]) => {
        const z = Z[row] + (id === 'noise_c' ? 0.95 : 0), y = id === 'noise_c' ? size[1] / 2 : size[1] / 2;
        const m = v.box({ size, pos: [x, y, z], color, opacity: id === 'llm_c' ? 0.38 : color === '--muted' ? 0.5 : 0.85, edgeColor: id === 'llm_c' ? '--violet' : undefined, edgeOpacity: id === 'llm_c' ? 0.9 : undefined, tip: `<b>${lab || 'Prompt'}</b>klik untuk detail`, onClick: () => { st.sel = id; select(); } });
        meshes[id] = m;
        const txt = narrow ? short : lab;
        if (txt) v.label(txt, [x, size[1] + (id === 'noise_c' ? 0.22 : 0.3), z], { cls: 'small' });
      });
      // gambar keluaran
      const imA = toCanvas(recon()), imB = toCanvas(gambar());
      [['img_a', 'a', imA], ['img_b', 'b', imB], ['img_c', 'c', imB]].forEach(([id, row, im]) => { meshes[id] = v.imagePlane(im, { w: 1.1, pos: [4.2, 0.62, Z[row]], tip: '<b>Gambar</b>klik untuk detail', onClick: () => { st.sel = id; select(); } }); });
      // tag baris
      [['(a) token<br>diskret AR', ZA], ['(b) AR + kepala<br>diffusion', ZB], ['(c) LLM sebagai<br>encoder', ZC]].forEach(([t, z]) => v.label(narrow ? t.slice(0, 3) : t, [narrow ? -8.35 : -9.2, 0.15, z], { cls: 'plain small', html: true }));
      // aliran utama (kiri → kanan) di depan balok
      const T3 = tigaPola(st.res, st.S, st.cfg, st.mode);
      [ZA, ZB, ZC].forEach((z) => flows.push(v.flow([[-7.25, 0.1, z + 0.62], [4.2, 0.1, z + 0.62]], { packets: 4, speed: flowSpeed(10), radius: 0.06, color: '--cyan', tubeColor: '--line-2' })));
      // loop: (a) sampling → LLM ; (b) kepala (kecil) dan x_i → LLM ; (c) DiT
      flows.push(v.flow([[0.45, 0.6, ZA], [0.45, 1.6, ZA], [-1.6, 2.15, ZA], [-3.6, 1.6, ZA], [-3.6, 1.25, ZA]], { packets: 4, speed: flowSpeed(T3.a.forward), radius: 0.07, color: '--violet' }));
      flows.push(v.flow([[-1.45, 0.8, ZB], [-1.25, 1.35, ZB], [-0.75, 1.35, ZB], [-0.55, 0.8, ZB]], { packets: 3, speed: flowSpeed(T3.b.evalKepala) * 1.6, radius: 0.06, color: '--green', closed: false }));
      flows.push(v.flow([[0.75, 0.5, ZB], [0.75, 1.75, ZB], [-2.0, 2.2, ZB], [-4.8, 1.6, ZB], [-4.8, 1.25, ZB]], { packets: 3, speed: flowSpeed(T3.b.langkahAR), radius: 0.07, color: '--violet' }));
      flows.push(v.flow([[-1.35, 1.25, ZC], [-1.05, 2.0, ZC], [-0.05, 2.0, ZC], [0.25, 1.25, ZC]], { packets: 4, speed: flowSpeed(T3.c.dit) * 1.3, radius: 0.07, color: '--green' }));
      const box = new v.THREE.Box3(new v.THREE.Vector3(narrow ? -8.9 : -9.9, -0.1, -4.0), new v.THREE.Vector3(4.9, 2.3, 3.8));
      v.fit(box, 1.0, [0.0, 1.75, 1.0]);
      select();
    };
    const select = () => {
      Object.entries(meshes).forEach(([id, m]) => { const s = id === st.sel ? 1.12 : 1; m.scale.set(s, s, s); });
      r('info').innerHTML = info(st.sel);
    };
    // batang skala log
    let bars = null; let bst = null;
    bars = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!bst) return;
      const rows = bst, lw = w < 520 ? 150 : 210, x0 = lw, x1 = w - 70, top = 26, rh = (h - top - 26) / rows.length, L = (v) => (Math.log10(max(1, v)) / 6) * (x1 - x0);
      Plot.text(ctx, 'evaluasi jaringan per gambar (skala log)', 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const every = (x1 - x0) / 6 < 34 ? 3 : 1; for (let e = 0; e <= 6; e++) { const X = x0 + (e / 6) * (x1 - x0); ctx.strokeStyle = theme.line; ctx.beginPath(); ctx.moveTo(X + 0.5, top - 4); ctx.lineTo(X + 0.5, h - 22); ctx.stroke(); if (e % every === 0) Plot.text(ctx, e === 0 ? '1' : '10' + SUP[e], X, h - 8, { theme, size: 10.5, align: 'center', mono: true }); }
      rows.forEach((rw, i) => {
        const Y = top + i * rh, bw = max(2, L(rw.v));
        Plot.text(ctx, Plot.fitText(ctx, [rw.label, rw.short], lw - 10, { size: 11.5, theme }), lw - 8, Y + rh / 2 + 4, { theme, size: 11.5, align: 'right', color: theme.ink2 });
        ctx.fillStyle = theme[rw.col]; ctx.globalAlpha = rw.dim ? 0.5 : 0.9; Plot.rrect(ctx, x0, Y + rh * 0.18, bw, rh * 0.64, 3); ctx.fill(); ctx.globalAlpha = 1;
        Plot.text(ctx, ni(rw.v), x0 + bw + 6, Y + rh / 2 + 4, { theme, size: 11.5, mono: true, color: theme.ink });
      });
    }, { height: 200 });
    const refresh = () => {
      const t = tigaPola(st.res, st.S, st.cfg, st.mode);
      bst = [
        { label: '(a) forward LLM berurutan', short: '(a) LLM', v: t.a.forward, col: 'violet' },
        { label: '(b) langkah AR backbone', short: '(b) AR', v: t.b.langkahAR, col: 'violet' },
        { label: '(b) evaluasi kepala kecil', short: '(b) kepala', v: t.b.evalKepala, col: 'green', dim: true },
        { label: '(c) forward encoder LLM', short: '(c) encoder', v: 1, col: 'violet' },
        { label: '(c) forward DiT', short: '(c) DiT', v: t.c.dit, col: 'green' },
      ];
      bars.redraw();
      r('out').innerHTML = stat(ni(t.N), `token gambar (${st.res}²)`, 'acc') + stat(ni(t.a.forward), '(a) forward LLM berurutan') + stat(`${ni(t.b.langkahAR)} · ${ni(t.b.evalKepala)}`, '(b) langkah AR · evaluasi kepala', 'cyan') + stat(`1 + ${ni(t.c.dit)}`, '(c) forward encoder + DiT', 'good');
      r('cap').innerHTML = `Belakang ke depan: pola (a), (b), (c). Busur ungu = loop LLM, busur hijau = loop denoising; kecepatan paket naik dengan log jumlah evaluasi. Batang: forward jaringan besar (ungu) dan evaluasi kepala kecil atau DiT (hijau). Setiap forward DiT memproses ${ni(t.N)} token sekaligus, sedangkan forward LLM di (a) hanya satu token baru.${st.S === 1 ? ' <b style="color:var(--red)">S = 1: pola (b) dan (c) tinggal satu langkah, hasilnya rata-rata yang kabur (Lab 36.4).</b>' : ''}`;
      if (v) { select(); }
    };
    const rebuildFlows = VAI.debounce(() => build(), 120);
    c('res').addEventListener('change', () => { st.res = +segVal(c('res')); refresh(); rebuildFlows(); });
    c('mode').addEventListener('change', () => { st.mode = segVal(c('mode')); refresh(); rebuildFlows(); });
    c('S').addEventListener('input', VAI.debounce(() => { st.S = +c('S').value; refresh(); rebuildFlows(); }, 30));
    c('cfg').addEventListener('change', () => { st.cfg = c('cfg').checked; refresh(); rebuildFlows(); });
    c('run').addEventListener('click', () => { st.anim = !st.anim; c('run').textContent = st.anim ? 'Jeda animasi' : 'Putar animasi'; build(); });
    if (!st.anim) c('run').textContent = 'Putar animasi';
    let lastNarrow = null;
    new ResizeObserver(() => { const n = host.clientWidth < 560; if (lastNarrow !== null && n !== lastNarrow) build(); lastNarrow = n; }).observe(host);
    window.addEventListener('vai:theme', () => build());
    build(); refresh();
  });

  /* =====================================================================
     LAB 36.2 — Gambar menjadi token diskret (2D)
     ===================================================================== */
  VAI.lab('lab-vq-gambar', (el) => {
    const { c, r } = kit(el);
    const st = { p: 4, K: 16, res: null, step: null, idx: true };
    const toImg = (arr) => { const cv = document.createElement('canvas'); cv.width = cv.height = IMG_N; const g = cv.getContext('2d'), id = g.createImageData(IMG_N, IMG_N); for (let i = 0; i < IMG_N * IMG_N; i++) { for (let k = 0; k < 3; k++) id.data[4 * i + k] = round(min(1, max(0, arr[3 * i + k])) * 255); id.data[4 * i + 3] = 255; } g.putImageData(id, 0, 0); return cv; };
    const rekon = (C, a, p) => { const out = new Float64Array(IMG_N * IMG_N * 3), nb = IMG_N / p; for (let i = 0; i < a.length; i++) { const by = floor(i / nb), bx = i % nb, cc = C[a[i]]; let j = 0; for (let y = by * p; y < (by + 1) * p; y++) for (let x = bx * p; x < (bx + 1) * p; x++) for (let ch = 0; ch < 3; ch++) out[(y * IMG_N + x) * 3 + ch] = cc[j++]; } return out; };
    const hue = (k) => `hsl(${(k * 137.508) % 360}, 58%, 60%)`;
    const cur = () => { const s = st.step; if (s) return { C: s.C, a: s.a, it: s.it, done: s.done, stats: vqStats(s.X, s.C, s.a, st.p, st.K) }; const q = st.res; return { C: q.C, a: q.a, it: q.it, done: true, stats: q }; };
    let panel = null;
    panel = Plot.mount(r('panels'), ({ ctx, w, h, theme }) => {
      if (!st.res) return;
      const k = cur(), four = w >= 620, gap = 14, s = floor(min(180, four ? (w - 5 * gap) / 4 : (w - 3 * gap) / 2)), cols = four ? 4 : 2, need = four ? s + 44 : 2 * s + 74;
      if (abs(need - h) > 2) { requestAnimationFrame(() => panel.setHeight(need)); return; }
      const xs = (i) => gap + (i % cols) * (s + gap) + (four ? (w - 4 * s - 5 * gap) / 2 : (w - 2 * s - 3 * gap) / 2), ys = (i) => 22 + floor(i / cols) * (s + 30);
      const titles = ['asli (32 × 32)', `rekonstruksi (${k.stats.kode} kode)`, `token (${IMG_N / st.p} × ${IMG_N / st.p})`, `codebook (K = ${st.K})`];
      titles.forEach((t, i) => Plot.text(ctx, Plot.fitText(ctx, [t, t.split(' (')[0]], s, { size: 12, theme }), xs(i) + s / 2, ys(i) - 7, { theme, size: 12, align: 'center', color: theme.ink2, weight: 600 }));
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(toImg(gambar()), xs(0), ys(0), s, s);
      ctx.drawImage(toImg(rekon(k.C, k.a, st.p)), xs(1), ys(1), s, s);
      // peta indeks
      const nb = IMG_N / st.p, cs = s / nb;
      for (let i = 0; i < k.a.length; i++) { const by = floor(i / nb), bx = i % nb; ctx.fillStyle = hue(k.a[i]); ctx.fillRect(xs(2) + bx * cs, ys(2) + by * cs, ceil(cs), ceil(cs)); }
      if (st.idx && cs >= 13) { ctx.save(); ctx.font = `600 ${min(13, cs * 0.5)}px ${theme.mono}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#10151d'; for (let i = 0; i < k.a.length; i++) { const by = floor(i / nb), bx = i % nb; ctx.fillText(String(k.a[i]), xs(2) + bx * cs + cs / 2, ys(2) + by * cs + cs / 2 + 0.5); } ctx.restore(); }
      else if (st.idx) Plot.text(ctx, 'sel terlalu kecil untuk angka', xs(2) + s / 2, ys(2) + s + 14, { theme, size: 10.5, align: 'center' });
      // codebook: K miniatur patch
      const kc = ceil(sqrt(st.K)), ms = (s - (kc - 1) * 3) / kc, p = st.p;
      for (let j = 0; j < st.K; j++) {
        const X = xs(3) + (j % kc) * (ms + 3), Y = ys(3) + floor(j / kc) * (ms + 3), cc = k.C[j], cv = document.createElement('canvas'); cv.width = cv.height = p; const g = cv.getContext('2d'), id = g.createImageData(p, p);
        for (let q = 0; q < p * p; q++) { for (let ch = 0; ch < 3; ch++) id.data[4 * q + ch] = round(min(1, max(0, cc[3 * q + ch])) * 255); id.data[4 * q + 3] = 255; }
        g.putImageData(id, 0, 0); ctx.drawImage(cv, X, Y, ms, ms); ctx.strokeStyle = hue(j); ctx.lineWidth = 2; ctx.strokeRect(X + 1, Y + 1, ms - 2, ms - 2);
      }
      [0, 1, 2, 3].forEach((i) => { ctx.strokeStyle = theme.line2; ctx.lineWidth = 1; ctx.strokeRect(xs(i) + 0.5, ys(i) + 0.5, s, s); });
    }, { height: 230 });
    let pita = null;
    pita = Plot.mount(r('pita'), ({ ctx, w, h, theme }) => {
      if (!st.res) return;
      const k = cur(), toks = Array.from(k.a, (v, i) => ({ text: String(v), color: i < 16 ? theme.accent : theme.cyan }));
      Plot.text(ctx, `${k.a.length} token · urutan raster blok`, 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const res = Plot.tokens(ctx, toks, 8, 24, w - 16, { theme, size: 12, alpha: 0.18, pad: 4, gap: 3 }), need = ceil(res.height) + 34;
      if (abs(need - h) > 2) requestAnimationFrame(() => pita.setHeight(need));
    }, { height: 90 });
    const render = () => {
      const k = cur(), s = k.stats, N = s.N;
      panel.redraw(); pita.redraw();
      const warn = st.K >= N ? `K = N = ${N}: setiap patch punya entri sendiri. MSE 0 karena codebook menghafal gambar ini.` : st.K >= N / 2 ? `K ≥ N/2: codebook mulai menghafal gambar ini (${st.K} entri untuk ${N} patch).` : '';
      r('warn').textContent = warn;
      r('out').innerHTML = stat(ni(N), 'token N', 'acc') + stat(nf(log2(st.K), 0), 'bit per token (log₂ K)') + stat(ni(s.bit), 'bit per gambar') + stat(nf(s.rasio, 1).replace(',0', '') + '×', 'rasio thd 24.576 bit', 'cyan') + stat(nf(s.mse, 6), 'MSE') + stat(isFinite(s.psnr) ? nf(s.psnr, 2) + ' dB' : '∞', 'PSNR', 'good') + stat(`${s.kode} / ${st.K}`, 'kode terpakai') + stat(k.done ? String(k.it) : `${k.it} …`, k.done ? 'iterasi k-means' : 'iterasi (belum stabil)') + stat(ni(s.angka), 'angka di codebook (K·3p²)');
      r('info').innerHTML = `<h4>Isi gambar setelah kuantisasi</h4><p class="small mb0">16 token pertama: <code>${Array.from(k.a.slice(0, 16)).join(' ')}</code></p><p class="small mb0">Gambar ${IMG_N} × ${IMG_N} × 3 = 3.072 angka kini menjadi ${N} bilangan bulat 0 … ${st.K - 1}. Setiap bilangan menunjuk satu entri codebook berisi ${3 * st.p * st.p} angka (patch ${st.p} × ${st.p} × 3).${st.step && !st.step.done ? ' Klik lagi untuk satu putaran k-means.' : ''}</p>`;
      c('step').textContent = st.step && !st.step.done ? `Langkah berikutnya (iterasi ${st.step.it + 1})` : 'Latih langkah demi langkah';
    };
    const recompute = () => {
      const N = (IMG_N / st.p) ** 2;
      c('K').querySelectorAll('button').forEach((b) => show(b, +b.dataset.value <= N));
      if (st.K > N) { st.K = N; segSet(c('K'), N); }
      st.res = vq(st.p, st.K); st.step = null; render();
    };
    c('p').addEventListener('change', () => { st.p = +segVal(c('p')); recompute(); });
    c('K').addEventListener('change', () => { st.K = +segVal(c('K')); recompute(); });
    c('idx').addEventListener('change', () => { st.idx = c('idx').checked; panel.redraw(); });
    c('step').addEventListener('click', () => {
      const X = st.res.X;
      if (!st.step || st.step.done) { const C = kmInit(X, st.K); st.step = { X, C, a: kmAssign(X, C), it: 0, done: false }; }
      else { const s = st.step, C = kmUpdate(X, s.a, s.C), a = kmAssign(X, C); s.it++; s.done = sama(a, s.a); s.C = C; s.a = a; }
      render();
    });
    c('done').addEventListener('click', () => { st.step = null; render(); });
    window.addEventListener('vai:theme', render);
    recompute();
  });

  /* =====================================================================
     LAB 36.3 — Menggambar token demi token (2D, simulasi)
     ===================================================================== */
  VAI.lab('lab-ar-gambar', (el) => {
    const { c, r } = kit(el);
    const st = { mode: '2d', T: 1, seed: 7, res: null, pos: 64, playing: false, ctx: true };
    let gridP = null, distP = null, galP = null, timer = 0, visible = true;
    const ctxCells = (i) => { const [mode, n] = MODE[st.mode], y = floor(i / G), x = i % G, out = []; if (mode === 'raster') { for (let k = 1; k < n; k++) if (i - k >= 0) out.push(i - k); } else { if (y > 0) out.push(i - G); if (x > 0) out.push(i - 1); } return out; };
    gridP = Plot.mount(r('grid'), ({ ctx, w, h, theme }) => {
      if (!st.res) return;
      const g = st.res.g, s = min(w - 24, h - 40), cs = s / 8, X0 = (w - s) / 2, Y0 = 28, nxt = st.pos < 64 ? st.pos : -1;
      Plot.text(ctx, `${MODE_LABEL[st.mode]} · T = ${nf(st.T, 1)} · seed ${st.seed}`, 10, 17, { theme, size: 12, weight: 650, color: theme.ink2 });
      for (let i = 0; i < 64; i++) {
        const y = floor(i / 8), x = i % 8, X = X0 + x * cs, Y = Y0 + y * cs;
        if (i < st.pos) { ctx.fillStyle = TOK[g[i]].c; ctx.fillRect(X, Y, cs, cs); }
        else { ctx.fillStyle = theme.panel2; ctx.fillRect(X + 1, Y + 1, cs - 2, cs - 2); }
      }
      ctx.strokeStyle = theme.line2; ctx.lineWidth = 1; ctx.strokeRect(X0 + 0.5, Y0 + 0.5, s, s);
      if (st.ctx && nxt >= 0) ctxCells(nxt).forEach((i) => { const y = floor(i / 8), x = i % 8; ctx.strokeStyle = theme.cyan; ctx.lineWidth = 2.5; ctx.strokeRect(X0 + x * cs + 2, Y0 + y * cs + 2, cs - 4, cs - 4); });
      if (nxt >= 0) { const y = floor(nxt / 8), x = nxt % 8; ctx.strokeStyle = theme.accent; ctx.lineWidth = 3; ctx.strokeRect(X0 + x * cs + 2, Y0 + y * cs + 2, cs - 4, cs - 4); }
      if (st.mode === '2d_baris' && st.ctx && nxt >= 0) Plot.text(ctx, `baris ${floor(nxt / 8) + 1}`, X0 - 4, Y0 + floor(nxt / 8) * cs + cs / 2 + 4, { theme, size: 10.5, align: 'right', color: theme.cyan });
      ctx.save(); ctx.font = `600 ${min(12, cs * 0.34)}px ${theme.mono}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (let i = 0; i < st.pos; i++) { const y = floor(i / 8), x = i % 8; ctx.fillStyle = g[i] === RUMPUT || g[i] === ATAP || g[i] === DINDING ? 'rgba(255,255,255,.85)' : 'rgba(16,21,29,.75)'; ctx.fillText(String(g[i]), X0 + x * cs + cs / 2, Y0 + y * cs + cs / 2 + 0.5); }
      ctx.restore();
    }, { aspect: 1.08, minHeight: 230 });
    distP = Plot.mount(r('dist'), ({ ctx, w, h, theme }) => {
      if (!st.res) return;
      const i = max(0, st.pos - 1), t = st.res.trace[i], chosen = st.pos > 0 ? t.k : -1;
      Plot.text(ctx, st.pos > 0 ? `langkah ${st.pos}: p(token | konteks)` : 'langkah 1: p(token | konteks)', 10, 17, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.text(ctx, t.seen ? 'konteks pernah terlihat di data' : 'konteks baru → seragam 1/6', 10, 34, { theme, size: 11, color: t.seen ? theme.muted : theme.orange });
      const a = { x0: 8, x1: w - 8, y0: 46, y1: h - 8 }, rh = min(30, (a.y1 - a.y0) / 6 - 4);
      Plot.hbars(ctx, a, Array.from(t.p, (v, k) => ({ label: TOK[k].nama, value: v, color: k === chosen ? theme.accent : theme.violet })), { max: 1, labelW: 74, rowH: rh, gap: 4, fmt: (v) => nf(v, 3), highlight: chosen >= 0 ? chosen : null, theme });
    }, { aspect: 1.08, minHeight: 230 });
    galP = Plot.mount(r('galeri'), ({ ctx, w, h, theme }) => {
      if (!st.res) return;
      const S = statistik(st.mode, st.T), D = dataset(), ts = w < 520 ? 34 : 42, gap = 10, per = max(1, floor((w - 16 + gap) / (ts + gap)));
      const rowsD = ceil(6 / per), rowsS = ceil(12 / per), need = 22 + rowsD * (ts + gap) + 26 + rowsS * (ts + 22) + 6;
      if (abs(need - h) > 2) { requestAnimationFrame(() => galP.setHeight(need)); return; }
      const thumb = (g, X, Y) => { const cs = ts / 8; for (let i = 0; i < 64; i++) { ctx.fillStyle = TOK[g[i]].c; ctx.fillRect(X + (i % 8) * cs, Y + floor(i / 8) * cs, ceil(cs), ceil(cs)); } ctx.strokeStyle = theme.line2; ctx.strokeRect(X + 0.5, Y + 0.5, ts, ts); };
      Plot.text(ctx, 'contoh data (6 dari 200 adegan)', 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      for (let j = 0; j < 6; j++) thumb(D[j], 8 + (j % per) * (ts + gap), 22 + floor(j / per) * (ts + gap));
      const y2 = 22 + rowsD * (ts + gap) + 18;
      Plot.text(ctx, `sampel model, seed 1000–1011 · ${MODE_LABEL[st.mode]}, T = ${nf(st.T, 1)}`, 8, y2 - 4, { theme, size: 12, weight: 650, color: theme.ink2 });
      S.samples.forEach((s, j) => { const X = 8 + (j % per) * (ts + gap), Y = y2 + 4 + floor(j / per) * (ts + 22); thumb(s.g, X, Y); Plot.text(ctx, s.ok ? '✓' : '✗', X + ts / 2, Y + ts + 14, { theme, size: 12, align: 'center', weight: 700, color: s.ok ? theme.green : theme.red }); });
    }, { height: 200 });
    const render = () => {
      gridP.redraw(); distP.redraw(); galP.redraw();
      const res = st.res, S = statistik(st.mode, st.T), i = st.pos - 1, t = i >= 0 ? res.trace[i] : null, v = sah(res.g), tab = tabel(st.mode);
      r('out').innerHTML = stat(`${st.pos}/64`, 'langkah raster', 'acc') + stat(t ? nf(t.p[t.k], 3) : '–', 'p(token terpilih)') + stat(t ? nf(t.lp, 2) : '0', 'log p kumulatif') + stat(st.pos < 64 ? 'belum selesai' : v.ok ? 'sah' : 'tidak sah', st.pos < 64 ? 'status' : v.why, st.pos < 64 ? '' : v.ok ? 'good' : 'bad') + stat(`${S.ok}/100`, `sah dari 100 sampel (T ${nf(st.T, 1)})`, 'cyan') + stat(`${S.unik}/100`, 'gambar unik') + stat(ni(tab.size), 'konteks berbeda di tabel');
      let ket = '';
      if (t) { const [mode] = MODE[st.mode], k = t.key.split('|'), pas = k[k.length - 1].split(',').map((q) => (+q === NOL ? 'kosong' : TOK[+q].nama)), cnt = tab.get(t.key); ket = `<p class="small mb0">Konteks langkah ${st.pos}: ${mode === 'raster' ? `${pas.length} token sebelumnya = (${pas.join(', ')})` : `atas = ${pas[0]}, kiri = ${pas[1]}${st.mode === '2d_baris' ? `, baris ${+k[0] + 1}` : ''}`} → <b>${TOK[t.k].nama}</b> (p ${nf(t.p[t.k], 3)}).</p><p class="small mb0">${cnt ? `Konteks ini muncul ${ni(cnt.reduce((a, b) => a + b, 0))} kali di 12.800 posisi data.` : 'Konteks ini tidak pernah muncul di data: model memakai distribusi seragam.'}</p>`; }
      r('info').innerHTML = `<h4>Mekanisme yang sama dengan teks</h4><p class="small">Satu distribusi atas 6 token, satu bilangan acak, satu token. Yang berubah antar mode hanya isi konteks.</p>${ket}`;
    };
    const resample = () => { st.res = sampel(st.mode, st.T, IMG.rng(st.seed)); };
    const stop = () => { st.playing = false; clearInterval(timer); c('play').textContent = 'Putar'; };
    const play = () => { if (st.pos >= 64) st.pos = 0; st.playing = true; c('play').textContent = 'Jeda'; clearInterval(timer); timer = setInterval(() => { if (!visible) return; st.pos++; render(); if (st.pos >= 64) stop(); }, reduced() ? 20 : 110); };
    c('mode').addEventListener('change', () => { stop(); st.mode = c('mode').value; resample(); st.pos = 64; render(); });
    c('T').addEventListener('input', VAI.debounce(() => { stop(); st.T = +(+c('T').value).toFixed(1); resample(); st.pos = 64; render(); }, 40));
    c('seed').addEventListener('change', () => { stop(); let s = floor(+c('seed').value); if (!isFinite(s) || s < 0) s = 0; if (s > 9999) s = 9999; c('seed').value = s; st.seed = s; resample(); st.pos = 64; render(); });
    c('step').addEventListener('click', () => { stop(); if (st.pos >= 64) st.pos = 0; st.pos++; render(); });
    c('play').addEventListener('click', () => (st.playing ? stop() : play()));
    c('reset').addEventListener('click', () => { stop(); st.pos = 0; render(); });
    c('ctx').addEventListener('change', () => { st.ctx = c('ctx').checked; gridP.redraw(); });
    watch(el, (vv) => { visible = vv; });
    window.addEventListener('vai:theme', render);
    resample(); render();
  });

  /* =====================================================================
     LAB 36.4 — Token diskret vs kepala diffusion (2D, simulasi)
     ===================================================================== */
  VAI.lab('lab-kepala-diffusion', (el) => {
    const { c, r } = kit(el);
    const st = { B: 8, S: 5, met: 'flow', traj: true, seed: 11 };
    const BS = [2, 4, 8, 16, 32, 64], SS = [1, 2, 3, 5, 10, 20, 50, 100];
    const cache = { dis: {}, gen: {} }; let pending = [], jobT = 0;
    const key = () => st.met + '@' + st.seed;
    const disc = (B) => { const k = B + '@' + st.seed; if (!cache.dis[k]) { const X = sampelDiskret(B, st.seed); cache.dis[k] = { X, e: GEN.energy(X, acuan(), 400) }; } return cache.dis[k]; };
    const gen = (S, withPath) => { const k = key() + '@' + S; let o = cache.gen[k]; if (!o || (withPath && !o.path)) { const res = jalankan(st.met, S, derau(st.seed), withPath ? 30 : 0); o = cache.gen[k] = { X: res.x, path: res.path, e: GEN.energy(res.x, acuan(), 400) }; } return o; };
    const axes = (ctx, w, h, theme, title) => {
      const a = Plot.area(w, h, { l: 30, r: 10, t: 26, b: 22 }), s = min(a.w, a.h), A = { x0: a.x0 + (a.w - s) / 2, y0: a.y0, w: s, h: s };
      A.x1 = A.x0 + s; A.y1 = A.y0 + s;
      const { sx, sy } = Plot.axes(ctx, A, { x: [-2, 2], y: [-2, 2], xticks: [-2, -1, 0, 1, 2], yticks: [-2, -1, 0, 1, 2], theme });
      Plot.text(ctx, Plot.fitText(ctx, title, w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      return { A, sx, sy };
    };
    const modes = (ctx, sx, sy, theme) => { ctx.save(); ctx.strokeStyle = theme.ink2; ctx.globalAlpha = 0.6; ctx.lineWidth = 1; MU.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(sx(x), sy(y), abs(sx(2 * S_) - sx(0)), 0, 2 * PI); ctx.stroke(); }); ctx.restore(); };
    let pA = null, pB = null, pC = null;
    pA = Plot.mount(r('A'), ({ ctx, w, h, theme }) => {
      const q = kuantisasi(st.B), d = disc(st.B), { A, sx, sy } = axes(ctx, w, h, theme, [`A · diskret: grid ${st.B} × ${st.B} = ${ni(st.B * st.B)} kelas (${2 * log2(st.B)} bit)`, `A · grid ${st.B}×${st.B} (${2 * log2(st.B)} bit)`]);
      const cw = A.w / st.B, cnt = new Map();
      ctx.save(); ctx.beginPath(); ctx.rect(A.x0, A.y0, A.w, A.h); ctx.clip();
      for (let iy = 0; iy < st.B; iy++) for (let ix = 0; ix < st.B; ix++) { const pv = q.P[iy * st.B + ix]; if (pv < 1e-9) continue; ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.08 + 0.6 * sqrt(pv / q.pmax); ctx.fillRect(A.x0 + ix * cw, A.y1 - (iy + 1) * cw, cw + 0.5, cw + 0.5); }
      ctx.globalAlpha = 1;
      if (st.B <= 16) { ctx.strokeStyle = theme.line2; ctx.lineWidth = 0.6; ctx.beginPath(); for (let i = 1; i < st.B; i++) { ctx.moveTo(A.x0 + i * cw, A.y0); ctx.lineTo(A.x0 + i * cw, A.y1); ctx.moveTo(A.x0, A.y0 + i * cw); ctx.lineTo(A.x1, A.y0 + i * cw); } ctx.stroke(); }
      Plot.scatter(ctx, acuan(), sx, sy, { r: 1.2, alpha: 0.35, color: theme.muted });
      for (let i = 0; i < 400; i++) { const k = d.X[2 * i] + ',' + d.X[2 * i + 1]; cnt.set(k, (cnt.get(k) || 0) + 1); }
      cnt.forEach((n, k) => { const [x, y] = k.split(',').map(Number); Plot.dot(ctx, sx(x), sy(y), min(cw * 0.46, 1.6 + 0.9 * sqrt(n)), theme.ink, theme.accent); });
      ctx.restore(); modes(ctx, sx, sy, theme);
    }, { aspect: 1, minHeight: 220 });
    pB = Plot.mount(r('B'), ({ ctx, w, h, theme }) => {
      const o = gen(st.S, st.traj), { A, sx, sy } = axes(ctx, w, h, theme, [`B · kepala ${st.met === 'flow' ? 'flow-Euler' : 'DDIM'}: S = ${st.S} langkah dari derau`, `B · ${st.met === 'flow' ? 'flow' : 'DDIM'}, S = ${st.S}`]);
      ctx.save(); ctx.beginPath(); ctx.rect(A.x0, A.y0, A.w, A.h); ctx.clip();
      Plot.scatter(ctx, acuan(), sx, sy, { r: 1.2, alpha: 0.35, color: theme.muted });
      if (st.traj && o.path) { ctx.strokeStyle = theme.violet; ctx.globalAlpha = 0.65; ctx.lineWidth = 1.1; for (let j = 0; j < 30; j++) { ctx.beginPath(); o.path.forEach((P, s) => { const x = sx(P[2 * j]), y = sy(P[2 * j + 1]); if (s) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.stroke(); } ctx.globalAlpha = 1; for (let j = 0; j < 30; j++) { ctx.strokeStyle = theme.violet; ctx.beginPath(); ctx.arc(sx(o.path[0][2 * j]), sy(o.path[0][2 * j + 1]), 2.2, 0, 2 * PI); ctx.stroke(); } }
      Plot.scatter(ctx, o.X, sx, sy, { r: 2.1, alpha: 0.85, color: theme.accent });
      ctx.restore(); modes(ctx, sx, sy, theme);
    }, { aspect: 1, minHeight: 220 });
    pC = Plot.mount(r('chart'), ({ ctx, w, h, theme }) => {
      const two = w >= 560, ph = two ? h : h / 2, pw = two ? w / 2 : w, yr = [0, 1.15];
      const panel = (ox, oy, title, xs, ys, cur, xr, xlog, xl, xfmt) => {
        const a0 = Plot.area(pw, ph, { l: 46, r: 14, t: 24, b: 36 }), a = { x0: ox + a0.x0, x1: ox + a0.x1, y0: oy + a0.y0, y1: oy + a0.y1, w: a0.w, h: a0.h };
        const { sx, sy } = Plot.axes(ctx, a, { x: xr, y: yr, xlog, xticks: xs, xthin: true, yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: (v) => nf(v, 2), xlabel: xl, xfmt, theme });
        Plot.text(ctx, title, ox + 8, oy + 15, { theme, size: 12, weight: 650, color: theme.ink2 });
        ctx.save(); ctx.strokeStyle = theme.muted; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(a.x0, sy(0.06514)); ctx.lineTo(a.x1, sy(0.06514)); ctx.stroke(); ctx.restore();
        ctx.save(); ctx.strokeStyle = theme.muted; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(a.x1 - 128, a.y0 + 9); ctx.lineTo(a.x1 - 108, a.y0 + 9); ctx.stroke(); ctx.restore(); Plot.text(ctx, 'data vs data 0,065', a.x1 - 102, a.y0 + 13, { theme, size: 10.5 });
        const pts = xs.map((x, i) => [x, ys[i]]).filter((q) => q[1] != null);
        P_line(ctx, pts, sx, sy, theme.accent);
        pts.forEach(([x, y]) => Plot.dot(ctx, sx(x), sy(y), x === cur ? 5.5 : 3, x === cur ? theme.accent : theme.panel, theme.accent));
        if (pts.length < xs.length) Plot.text(ctx, 'menghitung…', a.x0 + 8, a.y0 + 14, { theme, size: 11 });
      };
      const P_line = (ctx2, pts, sx, sy, col) => { if (pts.length < 2) return; ctx2.save(); ctx2.strokeStyle = col; ctx2.lineWidth = 1.6; ctx2.beginPath(); pts.forEach(([x, y], i) => (i ? ctx2.lineTo(sx(x), sy(y)) : ctx2.moveTo(sx(x), sy(y)))); ctx2.stroke(); ctx2.restore(); };
      const eA = BS.map((B) => { const k = B + '@' + st.seed; return cache.dis[k] ? cache.dis[k].e : null; }), eB = SS.map((S) => { const o = cache.gen[key() + '@' + S]; return o ? o.e : null; });
      panel(0, 0, 'A · diskret: energy distance vs bit', BS.map((B) => 2 * log2(B)), eA, 2 * log2(st.B), [1, 13], false, 'bit per titik (log₂ K)', (v) => String(v));
      panel(two ? pw : 0, two ? 0 : ph, `B · ${st.met === 'flow' ? 'flow' : 'DDIM'}: energy distance vs langkah`, SS, eB, st.S, [0.8, 130], true, 'langkah S (skala log)', (v) => String(v));
    }, { height: 250 });
    const sizeChart = () => { const two = r('chart').getBoundingClientRect().width >= 560; pC.setHeight(two ? 250 : 470); };
    const queue = () => { clearTimeout(jobT); pending = BS.map((B) => ['d', B]).concat(SS.map((S) => ['g', S])); const run = () => { const t0 = performance.now(); while (pending.length && performance.now() - t0 < 25) { const [k, v] = pending.shift(); if (k === 'd') disc(v); else gen(v, false); } pC.redraw(); if (pending.length) jobT = setTimeout(run, 16); else readout(); }; jobT = setTimeout(run, 30); };
    const readout = () => {
      const q = kuantisasi(st.B), d = disc(st.B), o = gen(st.S, st.traj), tp = titik(st.met, st.S, [0.5, -0.3]);
      r('out').innerHTML = stat(nf(q.err, 6), `A · galat kuantisasi eksak (Δ²/6 = ${nf(q.delta ** 2 / 6, 6)})`, 'acc') + stat(`${nf(q.H, 4)} bit`, `A · entropi kelas · ${ni(q.terisi)}/${ni(st.B * st.B)} sel terisi`) + stat(nf(d.e, 5), 'A · energy distance') + stat(nf(o.e, 5), 'B · energy distance', 'cyan') + stat(`${st.S} (${st.met === 'flow' ? 'flow' : 'DDIM'})`, 'B · langkah denoising') + stat('0,06514', 'data vs data (batas bawah)', 'good');
      r('info').innerHTML = `<h4>Titik uji (0,5; −0,3)</h4><p class="small mb0">Setelah ${st.S} langkah ${st.met === 'flow' ? 'flow-Euler' : 'DDIM'}: <b>(${nf(tp[0], 4)}; ${nf(tp[1], 4)})</b>.${st.S === 1 ? ' Satu langkah memetakan derau ke rata-rata data (0, 0): velocity eksak di t = 1 adalah x − E[x₀].' : ' Pusat mode terdekat: (1,0607; −1,0607).'}</p><p class="small mb0">Diskret B = ${st.B}: semua titik jatuh di ${ni(q.terisi)} pusat sel yang bermassa; galat ${nf(q.err, 6)} per titik tidak bisa diturunkan tanpa menambah bit.</p>`;
    };
    const redrawAll = () => { pA.redraw(); pB.redraw(); pC.redraw(); readout(); };
    c('B').addEventListener('change', () => { st.B = +segVal(c('B')); pA.redraw(); pC.redraw(); readout(); });
    c('S').addEventListener('change', () => { st.S = +segVal(c('S')); pB.redraw(); pC.redraw(); readout(); });
    c('met').addEventListener('change', () => { st.met = segVal(c('met')); pB.redraw(); queue(); readout(); });
    c('traj').addEventListener('change', () => { st.traj = c('traj').checked; pB.redraw(); });
    c('seed').addEventListener('click', () => { st.seed = st.seed === 11 ? 101 : st.seed + 1; c('seed').textContent = `Acak ulang derau (seed ${st.seed})`; redrawAll(); queue(); });
    new ResizeObserver(VAI.debounce(sizeChart, 60)).observe(r('chart'));
    window.addEventListener('vai:theme', redrawAll);
    sizeChart(); redrawAll(); queue();
  });

  /* =====================================================================
     LAB 36.5 — Anggaran token video (2D, kalkulator)
     ===================================================================== */
  VAI.lab('lab-anggaran-video', (el) => {
    const { c, r } = kit(el);
    const get = () => { const [H, W] = c('res').value.split('x').map(Number); return { dur: +c('dur').value, fps: +segVal(c('fps')), H, W, rs: +segVal(c('rs')), rt: +segVal(c('rt')), p: +segVal(c('p')), ar: segVal(c('mode')) === 'ar', d: +c('d').value, S: +c('S').value, cfg: c('cfg').checked }; };
    const set = (o) => { c('dur').value = o.dur; segSet(c('fps'), o.fps); c('res').value = o.H + 'x' + o.W; segSet(c('rs'), o.rs); segSet(c('rt'), o.rt); segSet(c('p'), o.p); segSet(c('mode'), o.ar ? 'ar' : 'dif'); if (o.d) c('d').value = o.d; VAI.refreshControls(el); };
    let cur = null, pBlok = null, pK = null, pP = null;
    const tf = (v) => nf(v / 1e12, 2) + ' TFLOP';
    pBlok = Plot.mount(r('blok'), ({ ctx, w, h, theme }) => {
      if (!cur) return;
      const o = cur.o, o1 = cur.o1, narrow = w < 560, boxW = narrow ? w - 24 : w * 0.56, Dmax = narrow ? 70 : 110, dep = max(4, (o.T / max(o.T, o1.T)) * Dmax), fw = min(boxW - Dmax - 20, 260), fh = fw * (o.h / max(1, o.w)), x0 = 16, y0 = 30 + Dmax * 0.6;
      Plot.text(ctx, `token ruang-waktu: T × h × w = ${ni(o.T)} × ${ni(o.h)} × ${ni(o.w)}`, 12, 18, { theme, size: 12.5, weight: 650, color: theme.ink2 });
      const dx = dep, dy = -dep * 0.6;
      ctx.save(); ctx.lineWidth = 1;
      ctx.fillStyle = theme.dark ? 'rgba(63,208,147,.16)' : 'rgba(12,138,92,.12)'; ctx.strokeStyle = theme.green;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + dx, y0 + dy); ctx.lineTo(x0 + dx + fw, y0 + dy); ctx.lineTo(x0 + fw, y0); ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x0 + fw, y0); ctx.lineTo(x0 + fw + dx, y0 + dy); ctx.lineTo(x0 + fw + dx, y0 + dy + fh); ctx.lineTo(x0 + fw, y0 + fh); ctx.closePath(); ctx.fill(); ctx.stroke();
      const nS = min(o.T, 48), stepS = o.T / nS; ctx.globalAlpha = 0.5; ctx.beginPath(); for (let k = 1; k < nS; k++) { const f = (k * stepS) / o.T, xx = x0 + fw + dx * f, yy = y0 + dy * f; ctx.moveTo(xx, yy); ctx.lineTo(xx, yy + fh); } ctx.stroke(); ctx.globalAlpha = 1;
      ctx.fillStyle = theme.dark ? 'rgba(63,208,147,.30)' : 'rgba(12,138,92,.22)'; ctx.fillRect(x0, y0, fw, fh); ctx.strokeRect(x0 + 0.5, y0 + 0.5, fw, fh);
      if (fw / o.w >= 3.5) { ctx.globalAlpha = 0.35; ctx.beginPath(); for (let i = 1; i < o.w; i++) { const xx = x0 + (i * fw) / o.w; ctx.moveTo(xx, y0); ctx.lineTo(xx, y0 + fh); } for (let j = 1; j < o.h; j++) { const yy = y0 + (j * fh) / o.h; ctx.moveTo(x0, yy); ctx.lineTo(x0 + fw, yy); } ctx.stroke(); ctx.globalAlpha = 1; }
      ctx.restore();
      Plot.text(ctx, `w = ${ni(o.w)}`, x0 + fw / 2, y0 + fh + 15, { theme, size: 11, align: 'center' }); Plot.text(ctx, `T = ${ni(o.T)}`, x0 + fw + dx + 6, y0 + dy + 12, { theme, size: 11 });
      const tx = narrow ? 16 : x0 + fw + Dmax + 34, ty = narrow ? y0 + fh + 40 : 54;
      Plot.text(ctx, `N = ${ni(o.N)} token`, tx, ty, { theme, size: narrow ? 18 : 22, weight: 750, color: theme.accent, mono: true });
      Plot.text(ctx, cur.g.ar ? `${ni(o.langkah)} langkah AR berurutan` : `${ni(o.langkah)} forward berurutan (S${cur.g.cfg ? ' × 2 CFG' : ''})`, tx, ty + 24, { theme, size: 12.5, color: theme.ink2 });
      Plot.text(ctx, `attention/lapis: ${tf(o.attn)}`, tx, ty + 44, { theme, size: 12.5, color: theme.ink2 });
      if (cur.g.rt > 1) { Plot.text(ctx, `tanpa kompresi temporal: ${ni(o1.N)} token`, tx, ty + 66, { theme, size: 11.5, color: theme.red }); Plot.text(ctx, `(${nf(o1.N / o.N, 2)}× token, ${nf(o1.attn / o.attn, 2)}× attention)`, tx, ty + 82, { theme, size: 11.5, color: theme.red }); }
      const need = narrow ? y0 + fh + 40 + 92 : max(y0 + fh + 26, 160);
      if (abs(need - h) > 2) requestAnimationFrame(() => pBlok.setHeight(need));
    }, { height: 210 });
    pK = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!cur) return;
      const g = cur.g, ds = Array.from({ length: 60 }, (_, i) => i + 1), ser = [1, 4, 8].map((rt) => ({ rt, y: ds.map((dur) => video(Object.assign({}, g, { dur, rt })).N) }));
      const all = ser.flatMap((s) => s.y), lo = max(1, min(...all)), hi = max(...all), a = Plot.area(w, h, { l: 50, r: 12, t: 40, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, 60], y: [lo * 0.8, hi * 1.25], ylog: true, xticks: [1, 10, 20, 30, 40, 50, 60], xlabel: 'durasi (detik)', theme });
      Plot.text(ctx, 'token N vs durasi', 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const cols = { 1: theme.red, 4: theme.green, 8: theme.cyan };
      ser.forEach((s) => Plot.line(ctx, ds, s.y, sx, sy, { color: cols[s.rt], width: s.rt === g.rt ? 3 : 1.5, clip: a }));
      Plot.legendWrap(ctx, ser.map((s) => ({ label: `r_t = ${s.rt}`, color: cols[s.rt] })), a.x0, 31, a.w, theme);
      Plot.dot(ctx, sx(g.dur), sy(cur.o.N), 5, theme.accent, theme.ink);
    }, { height: 230 });
    pP = Plot.mount(r('porsi'), ({ ctx, w, h, theme }) => {
      if (!cur) return;
      const rows = [['konfigurasi ini', cur.o], ['tanpa kompresi temporal', cur.o1]], x0 = 10, x1 = w - 10, top = 30;
      Plot.text(ctx, `FLOP per lapis (d = ${ni(cur.g.d)})`, 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const mx = max(cur.o.attn + cur.o.lin, cur.o1.attn + cur.o1.lin);
      rows.forEach(([lab, o], i) => {
        const Y = top + i * 82, tot = o.attn + o.lin, L = max(30, ((x1 - x0) * Math.log10(1 + tot / 1e9)) / Math.log10(1 + mx / 1e9)), la = L * o.porsi;
        Plot.text(ctx, `${lab}: ${tf(tot)}`, x0, Y + 12, { theme, size: 11.5, color: theme.ink2 });
        ctx.fillStyle = theme.violet; ctx.fillRect(x0, Y + 18, la, 22); ctx.fillStyle = theme.green; ctx.globalAlpha = 0.75; ctx.fillRect(x0 + la, Y + 18, L - la, 22); ctx.globalAlpha = 1;
        Plot.text(ctx, `attention ${nf(o.porsi * 100, 0)}% · linear ${nf((1 - o.porsi) * 100, 0)}%`, x0, Y + 56, { theme, size: 11, color: theme.muted });
      });
      Plot.text(ctx, 'panjang batang: skala log total FLOP', x0, h - 6, { theme, size: 10, color: theme.faint });
    }, { height: 230 });
    const render = () => {
      const g = get(), o = video(g), o1 = video(Object.assign({}, g, { rt: 1 }));
      cur = { g, o, o1 };
      show(r('Sw'), !g.ar); show(r('cfgw'), !g.ar);
      pBlok.redraw(); pK.redraw(); pP.redraw();
      const warn = []; if (o.dipotong) warn.push(`Resolusi tidak habis dibagi r_s · p = ${g.rs * g.p}: grid dipotong ke ${o.h} × ${o.w} (${nf(g.H / (g.rs * g.p), 1)} × ${nf(g.W / (g.rs * g.p), 1)} sebelum dibulatkan ke bawah).`);
      r('warn').textContent = warn.join(' ');
      r('out').innerHTML = stat(ni(o.F), g.ar ? 'frame' : 'frame (bentuk r_t·k + 1)') + stat(ni(o.T), 'frame laten T') + stat(`${ni(o.h)} × ${ni(o.w)}`, 'grid token per frame') + stat(ni(o.N), 'token N', 'acc') + stat(tf(o.attn), g.ar ? 'attention per lapis bila N diproses sekaligus' : 'attention per lapis (4N²d)', 'cyan') + stat(nf(o.porsi, 2), 'porsi attention per lapis') + stat(nf(o.rel, 2) + '×', 'attention relatif gambar 1024²') + stat(ni(o.langkah), g.ar ? 'langkah AR berurutan' : 'forward berurutan (diffusion)', g.ar ? 'bad' : 'good');
      r('info').innerHTML = `<h4>Hitungan</h4><p class="small mb0">F₀ = ${g.dur} × ${g.fps} = ${ni(round(g.dur * g.fps))} frame${g.ar ? '' : g.rt > 1 ? ` → bentuk ${g.rt}k + 1 = ${ni(o.F)}` : ''}; T = ${g.ar ? `⌈${ni(o.F)}/${g.rt}⌉` : `(${ni(o.F)} − 1)/${g.rt} + 1`} = ${ni(o.T)}.</p><p class="small mb0">h = ⌊${g.H}/${g.rs * g.p}⌋ = ${o.h}, w = ⌊${g.W}/${g.rs * g.p}⌋ = ${o.w}, N = ${ni(o.T)} · ${o.h} · ${o.w} = <b>${ni(o.N)}</b>.</p><p class="small mb0">Attention 4N²d = ${sci(o.attn, 3)} FLOP; linear 24Nd² = ${sci(o.lin, 3)} FLOP.</p>`;
    };
    c('pDef').addEventListener('click', () => { set({ dur: 5, fps: 24, H: 720, W: 1280, rs: 8, rt: 4, p: 2, ar: false, d: 5120 }); render(); });
    c('pWan').addEventListener('click', () => { set({ dur: 5, fps: 16, H: 720, W: 1280, rs: 8, rt: 4, p: 2, ar: false, d: 5120 }); render(); });
    c('pLtx').addEventListener('click', () => { set({ dur: 5, fps: 24, H: 512, W: 768, rs: 32, rt: 8, p: 1, ar: false, d: 4096 }); render(); });
    c('pEmu').addEventListener('click', () => { set({ dur: 5, fps: 24, H: 512, W: 512, rs: 8, rt: 4, p: 1, ar: true }); render(); });
    el.addEventListener('change', (e) => { if (!e.target.closest('.btn-row')) render(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') render(); }, 20));
    window.addEventListener('vai:theme', render);
    render();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari riset R36 §7 / sidecar (Python), bukan dari kode lab
     ===================================================================== */
  M36.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : abs(got - exp) <= tol });
    const out = [];
    // lab-tiga-pola-3d (§7.1)
    let t = tigaPola(1024, 50, true, 'mar');
    out.push(row('lab-tiga-pola-3d', '1024², S 50, CFG: (a) forward LLM', t.a.forward, 4096, 0), row('lab-tiga-pola-3d', '1024²: (b) evaluasi kepala', t.b.evalKepala, 204800, 0), row('lab-tiga-pola-3d', '1024²: (c) forward DiT', t.c.dit, 100, 0));
    t = tigaPola(256, 100, true, 'mar');
    out.push(row('lab-tiga-pola-3d', '256², S 100, MAR: evaluasi kepala', t.b.evalKepala, 25600, 0), row('lab-tiga-pola-3d', '256²: langkah AR MAR', t.b.langkahAR, 64, 0));
    t = tigaPola(512, 1, false, 'mar');
    out.push(row('lab-tiga-pola-3d', '512², S 1, tanpa CFG: (a) 1.024; (c) DiT 1', t.a.forward * 1000 + t.c.dit, 1024 * 1000 + 1, 0));
    // lab-vq-gambar (§7.2)
    const im = gambarSintetis();
    out.push(row('lab-vq-gambar', 'piksel (0,0) kanal 0', im[0], 0.37736950810998676, 1e-12), row('lab-vq-gambar', 'piksel (8,23) kanal 2', im[(8 * 32 + 23) * 3 + 2], 0.25887158447410913, 1e-12));
    let mean1 = 0; for (let i = 0; i < 1024; i++) mean1 += im[3 * i + 1]; out.push(row('lab-vq-gambar', 'rata-rata kanal 1', mean1 / 1024, 0.5771271837221488, 1e-12));
    let q = vq(4, 4); out.push(row('lab-vq-gambar', 'p 4, K 4: iterasi', q.it, 3, 0), row('lab-vq-gambar', 'p 4, K 4: MSE', q.mse, 0.01717391882708665, 1e-12));
    q = vq(4, 16); out.push(row('lab-vq-gambar', 'p 4, K 16: MSE', q.mse, 0.0024169690620489946, 1e-12), row('lab-vq-gambar', 'p 4, K 16: PSNR dB', q.psnr, 26.167289086603663, 1e-9));
    q = vq(2, 64); out.push(row('lab-vq-gambar', 'p 2, K 64: MSE', q.mse, 0.00020002958685064382, 1e-12), row('lab-vq-gambar', 'p 2, K 64: 8 token pertama', Array.from(q.a.slice(0, 8)).join(','), '0,0,0,50,50,50,32,32', 0));
    q = vq(2, 16); out.push(row('lab-vq-gambar', 'p 2, K 16: iterasi · bit', q.it * 10000 + q.bit, 2 * 10000 + 1024, 0));
    q = vq(8, 8); out.push(row('lab-vq-gambar', 'p 8, K 8: 8 token pertama', Array.from(q.a.slice(0, 8)).join(','), '0,0,5,0,0,6,2,3', 0));
    q = vq(8, 16); out.push(row('lab-vq-gambar', 'p 8, K 16 (K = N): MSE 0', q.mse, 0, 0));
    // lab-ar-gambar (§7.3)
    const D = dataset(), cnt = new Array(6).fill(0); D.forEach((g) => g.forEach((v) => cnt[v]++));
    out.push(row('lab-ar-gambar', 'hitung token dataset', cnt.join(','), '6586,140,154,4672,832,416', 0), row('lab-ar-gambar', 'adegan sah 200/200', D.filter((g) => sah(g).ok).length, 200, 0));
    out.push(row('lab-ar-gambar', 'konteks unik 2d_baris, 2d, bigram, trigram, 9gram', ['2d_baris', '2d', 'bigram', 'trigram', '9gram'].map((m) => tabel(m).size).join(','), '73,29,7,26,415', 0));
    out.push(row('lab-ar-gambar', 'adegan 1: matahari (1,0), awan (2,6) (2,7), horizon 5', D[1].join(''), '0000000010000000000000220000000000000000333333333333333333333333', 0));
    out.push(row('lab-ar-gambar', 'p_2d(dinding | atas dinding, kiri dinding)', dist(tabel('2d'), '4,4')[4], 0.999013, 1e-6), row('lab-ar-gambar', 'p_2d(dinding | atas atap, kiri kosong)', dist(tabel('2d'), '5,6')[4], 0.98927, 1e-5), row('lab-ar-gambar', 'bigram p(langit | langit)', dist(tabel('bigram'), '0')[0], 0.870451, 1e-6));
    let s = sampel('2d', 1, IMG.rng(7)); out.push(row('lab-ar-gambar', 'seed 7, 2d: log p', s.lp, -24.285741, 1e-6), row('lab-ar-gambar', 'seed 7, 2d: 16 token awal', s.g.slice(0, 16).join(','), '0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0', 0));
    s = sampel('bigram', 1, IMG.rng(7)); out.push(row('lab-ar-gambar', 'seed 7, bigram: log p', s.lp, -21.669781, 1e-6), row('lab-ar-gambar', 'seed 7, bigram: 16 token awal', s.g.slice(0, 16).join(','), '0,0,5,5,5,5,5,0,0,0,0,0,0,0,0,0', 0));
    s = sampel('2d_baris', 1, IMG.rng(7)); out.push(row('lab-ar-gambar', 'seed 7, 2d_baris: log p', s.lp, -10.368359, 1e-6), row('lab-ar-gambar', 'seed 7, 2d_baris: sah', sah(s.g).ok ? 1 : 0, 1, 0));
    out.push(row('lab-ar-gambar', 'sah/100 T 1: bigram, trigram, 9gram, 2d, 2d_baris', ['bigram', 'trigram', '9gram', '2d', '2d_baris'].map((m) => statistik(m, 1).ok).join(','), '4,4,7,60,85', 0));
    out.push(row('lab-ar-gambar', '2d_baris T 0,5: sah/unik', statistik('2d_baris', 0.5).ok + '/' + statistik('2d_baris', 0.5).unik, '99/18', 0), row('lab-ar-gambar', '2d_baris T 1,5: sah', statistik('2d_baris', 1.5).ok, 26, 0));
    // lab-kepala-diffusion (§7.4)
    out.push(row('lab-kepala-diffusion', 'galat eksak B 2', kuantisasi(2).err, 0.5730700459680995, 1e-9), row('lab-kepala-diffusion', 'galat eksak B 8', kuantisasi(8).err, 0.06520990397289195, 1e-9), row('lab-kepala-diffusion', 'galat eksak B 64', kuantisasi(64).err, 0.000651041680065899, 1e-9));
    out.push(row('lab-kepala-diffusion', 'entropi kelas B 8 (bit)', kuantisasi(8).H, 4.811535629827027, 1e-9), row('lab-kepala-diffusion', 'sel terisi B 64', kuantisasi(64).terisi, 960, 0));
    const fx = (S) => titik('flow', S, [0.5, -0.3]);
    out.push(row('lab-kepala-diffusion', 'flow S 1 dari (0,5; −0,3) → |x| ≈ 0', hypot(fx(1)[0], fx(1)[1]), 0, 1e-4), row('lab-kepala-diffusion', 'flow S 2: x', fx(2)[0], 0.511219, 1e-4), row('lab-kepala-diffusion', 'flow S 5: y', fx(5)[1], -0.907565, 1e-4), row('lab-kepala-diffusion', 'flow S 100: x', fx(100)[0], 1.04593, 1e-4), row('lab-kepala-diffusion', 'flow S 100: y', fx(100)[1], -0.950481, 1e-4));
    const dd = titik('ddim', 5, [0.5, -0.3]); out.push(row('lab-kepala-diffusion', 'DDIM S 5 dari (0,5; −0,3): x', dd[0], 0.87034, 1e-4), row('lab-kepala-diffusion', 'DDIM S 5: y', dd[1], -0.522318, 1e-4));
    const ref = acuan(), eg = (S) => GEN.energy(jalankan('flow', S, derau(11)).x, ref, 400);
    out.push(row('lab-kepala-diffusion', 'energy flow S 1', eg(1), 1.04957, 0.003), row('lab-kepala-diffusion', 'energy flow S 5', eg(5), 0.10438, 0.003), row('lab-kepala-diffusion', 'energy diskret B 8', GEN.energy(sampelDiskret(8, 11), ref, 400), 0.19763, 0.003), row('lab-kepala-diffusion', 'energy data vs data', GEN.energy(gmm().sample(400, IMG.rng(13)).x, ref, 400), 0.06514, 0.003));
    // lab-anggaran-video (§7.5)
    let o = video({ dur: 5, fps: 16, H: 720, W: 1280, rs: 8, rt: 4, p: 2, d: 5120 });
    out.push(row('lab-anggaran-video', 'Wan 2.1 720p: F, T, N', [o.F, o.T, o.N].join(','), '81,21,75600', 0), row('lab-anggaran-video', 'Wan 2.1: attention/lapis (rel)', o.attn / 1.17051e14, 1, 1e-5), row('lab-anggaran-video', 'Wan 2.1: porsi attention', o.porsi, 0.7111, 1e-4), row('lab-anggaran-video', 'Wan 2.1: relatif gambar 1024²', o.rel, 340.66, 0.01));
    o = video({ dur: 5, fps: 24, H: 720, W: 1280, rs: 8, rt: 4, p: 2, d: 5120 });
    out.push(row('lab-anggaran-video', '5 s @24 fps: F, T, N', [o.F, o.T, o.N].join(','), '121,31,111600', 0), row('lab-anggaran-video', '5 s @24 fps: attention (rel)', o.attn / 2.55069e14, 1, 1e-5), row('lab-anggaran-video', '5 s @24 fps: porsi', o.porsi, 0.7841, 1e-4));
    const o2 = video({ dur: 5, fps: 24, H: 720, W: 1280, rs: 8, rt: 1, p: 2, d: 5120 });
    out.push(row('lab-anggaran-video', 'r_t 1: F, T, N', [o2.F, o2.T, o2.N].join(','), '120,120,432000', 0), row('lab-anggaran-video', 'r_t 1: rasio attention thd r_t 4', o2.attn / o.attn, 14.98, 0.005), row('lab-anggaran-video', 'r_t 1: porsi', o2.porsi, 0.9336, 1e-4));
    o = video({ dur: 5, fps: 24, H: 720, W: 1280, rs: 16, rt: 4, p: 1, d: 2048 });
    out.push(row('lab-anggaran-video', 'r_s 16, p 1, d 2.048: N · porsi', o.N + o.porsi, 111600 + 0.9008, 1e-4));
    o = video({ dur: 5, fps: 24, H: 512, W: 768, rs: 32, rt: 8, p: 1, d: 4096 });
    out.push(row('lab-anggaran-video', 'LTX-2: F, T, N', [o.F, o.T, o.N].join(','), '121,16,6144', 0), row('lab-anggaran-video', 'LTX-2: attention (rel) · porsi', o.attn / 6.18475e11 + o.porsi, 1.2, 1e-4), row('lab-anggaran-video', 'LTX-2: relatif 1024²', o.rel, 2.25, 1e-9));
    o = video({ dur: 5, fps: 24, H: 512, W: 512, rs: 8, rt: 4, p: 1, ar: true });
    out.push(row('lab-anggaran-video', 'gaya Emu3: F, T, N, langkah', [o.F, o.T, o.N, o.langkah].join(','), '120,30,122880,122880', 0));
    return out;
  };
})();
