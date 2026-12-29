/* =========================================================================
   M28 · Embedding Modern & Vector Search — lab interaktif
   hero-m28 · lab-ruang-kalimat-3d · lab-kontrastif · lab-matryoshka · lab-hnsw-3d · lab-pq · lab-hybrid-rrf
   Sumber angka: dihitung di browser dari aset nyata (assets/models/kalimat-id-emb.js, korpus-mini-id.js:
   embedding int8 granite-embedding-311m-multilingual-r2, Apache-2.0) atau simulasi deterministik (RNG mulberry32
   = VEC.rng = project/llm_mini/rng.py). Data praterhitung (kurva granite-97m, PQ K = 256) diberi label.
   Vektor uji: riset R28 §7 + skrip modules/m28-embedding-vector-search/code/.
   ========================================================================= */
(function () {
  'use strict';
  const M28 = (VAI.m28 = VAI.m28 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const ni = (v) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: 0 });
  const nfx = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const cut = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);

  /* warna tema → [r, g, b] 0..1 (untuk V3.points yang memakai warna per titik) */
  const cssRgb = (() => { const cv = document.createElement('canvas').getContext('2d'); return (v) => { cv.fillStyle = '#000'; cv.fillStyle = VAI.css(v) || v; const s = cv.fillStyle; if (s[0] === '#') return [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16) / 255); const m = s.match(/[\d.]+/g) || [0, 0, 0]; return m.slice(0, 3).map((x) => +x / 255); }; })();
  /** teks kanvas terpotong agar muat maxW (pencarian biner panjang) */
  const fitStr = (ctx, s, maxW, font) => { ctx.save(); if (font) ctx.font = font; if (ctx.measureText(s).width <= maxW) { ctx.restore(); return s; } let lo = 0, hi = s.length; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (ctx.measureText(s.slice(0, m) + '…').width <= maxW) lo = m; else hi = m - 1; } ctx.restore(); return s.slice(0, lo) + '…'; };

  /* ---------------- data aset (dimuat sekali, lazy) ---------------- */
  let KAL = null, KOR = null;
  /** kalimat-id-emb: 400 kalimat + query lab; E = vektor satuan Float32Array (400 × 768) */
  const kal = () => {
    if (KAL) return KAL;
    const A = VAI.assets['kalimat-id-emb'];
    if (!A) throw new Error('aset kalimat-id-emb belum dimuat');
    const T = VEC.unpack(A.emb), QL = VEC.unpack(A.qemb);
    KAL = { A, T, QL, n: T.n, d: T.d, items: A.kalimat, pos: new Map(A.kalimat.map((k, i) => [k.id, i])) };
    return KAL;
  };
  /** korpus-mini-id: 300 paragraf fiktif Arunika + 60 pertanyaan + 10 query kata kunci */
  const kor = () => {
    if (KOR) return KOR;
    const A = VAI.assets['korpus-mini-id'];
    if (!A) throw new Error('aset korpus-mini-id belum dimuat');
    const P = VEC.unpack(A.par), Q = VEC.unpack(A.q), KQ = VEC.unpack(A.kq);
    const par = A.dokumen.flatMap((d) => d.paragraf), pid = new Map(A.paragraf_id.map((p, i) => [p, i]));
    const rel = A.pertanyaan.map((q) => q.relevan.map((r) => pid.get(r)));
    KOR = { A, P, Q, KQ, par, pid, rel, qa: A.pertanyaan.map((q, i) => i).filter((i) => rel[i].length) };
    return KOR;
  };
  /** skor dot product baris-baris E (n × d, satuan) terhadap vektor v (panjang ≥ d), memakai d dimensi pertama */
  const dots = (E, n, d, v, D = d) => { const s = new Float64Array(n); for (let i = 0; i < n; i++) { let t = 0; const o = i * D; for (let j = 0; j < d; j++) t += E[o + j] * v[j]; s[i] = t; } return s; };
  /** indeks k skor terbesar (seri → indeks kecil); exclude = indeks yang dilewati */
  const topk = (s, k, exclude = -1) => { const idx = []; for (let i = 0; i < s.length; i++) if (i !== exclude) idx.push(i); idx.sort((a, b) => s[b] - s[a] || a - b); return idx.slice(0, k); };
  const rowOf = (T, i) => T.E.subarray(i * T.d, (i + 1) * T.d);
  M28.data = { kal, kor };

  /* ---------------- eigen simetris cepat: tridiagonalisasi Householder + QL implisit (tred2/tql2, JAMA, domain publik) ----------------
     VEC.pca memakai Jacobi (±1,7 dtk untuk 300 titik, ±7 dtk untuk 400 di mesin pembuat). Lab Matryoshka butuh semua komponen,
     jadi dipakai algoritma O(n³) berkonstanta kecil ini; hasilnya dicek terhadap VEC.pca (lihat selftest). */
  const eigSym = (A0, n) => {
    const V = Array.from({ length: n }, (_, i) => Float64Array.from(A0.subarray(i * n, (i + 1) * n))), d = new Float64Array(n), e = new Float64Array(n);
    for (let j = 0; j < n; j++) d[j] = V[n - 1][j];
    for (let i = n - 1; i > 0; i--) {
      let scale = 0, h = 0;
      for (let k = 0; k < i; k++) scale += Math.abs(d[k]);
      if (scale === 0) { e[i] = d[i - 1]; for (let j = 0; j < i; j++) { d[j] = V[i - 1][j]; V[i][j] = 0; V[j][i] = 0; } }
      else {
        for (let k = 0; k < i; k++) { d[k] /= scale; h += d[k] * d[k]; }
        let f = d[i - 1], g = Math.sqrt(h); if (f > 0) g = -g;
        e[i] = scale * g; h -= f * g; d[i - 1] = f - g;
        for (let j = 0; j < i; j++) e[j] = 0;
        for (let j = 0; j < i; j++) { f = d[j]; V[j][i] = f; g = e[j] + V[j][j] * f; for (let k = j + 1; k <= i - 1; k++) { g += V[k][j] * d[k]; e[k] += V[k][j] * f; } e[j] = g; }
        f = 0; for (let j = 0; j < i; j++) { e[j] /= h; f += e[j] * d[j]; }
        const hh = f / (h + h); for (let j = 0; j < i; j++) e[j] -= hh * d[j];
        for (let j = 0; j < i; j++) { f = d[j]; g = e[j]; for (let k = j; k <= i - 1; k++) V[k][j] -= f * e[k] + g * d[k]; d[j] = V[i - 1][j]; V[i][j] = 0; }
      }
      d[i] = h;
    }
    for (let i = 0; i < n - 1; i++) {
      V[n - 1][i] = V[i][i]; V[i][i] = 1; const h = d[i + 1];
      if (h !== 0) { for (let k = 0; k <= i; k++) d[k] = V[k][i + 1] / h; for (let j = 0; j <= i; j++) { let g = 0; for (let k = 0; k <= i; k++) g += V[k][i + 1] * V[k][j]; for (let k = 0; k <= i; k++) V[k][j] -= g * d[k]; } }
      for (let k = 0; k <= i; k++) V[k][i + 1] = 0;
    }
    for (let j = 0; j < n; j++) { d[j] = V[n - 1][j]; V[n - 1][j] = 0; }
    V[n - 1][n - 1] = 1; e[0] = 0;
    // kolom V disimpan sebagai baris W[c] supaya rotasi QL menyentuh memori berurutan
    const W = Array.from({ length: n }, (_, c) => { const w = new Float64Array(n); for (let k = 0; k < n; k++) w[k] = V[k][c]; return w; });
    for (let i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0;
    let f = 0, tst1 = 0; const eps = 2 ** -52;
    for (let l = 0; l < n; l++) {
      tst1 = Math.max(tst1, Math.abs(d[l]) + Math.abs(e[l]));
      let m = l; while (m < n) { if (Math.abs(e[m]) <= eps * tst1) break; m++; }
      if (m > l) {
        let iter = 0;
        do {
          iter++;
          let g = d[l], p = (d[l + 1] - g) / (2 * e[l]), r = Math.hypot(p, 1); if (p < 0) r = -r;
          d[l] = e[l] / (p + r); d[l + 1] = e[l] * (p + r);
          const dl1 = d[l + 1]; let h = g - d[l];
          for (let i = l + 2; i < n; i++) d[i] -= h;
          f += h;
          p = d[m]; let c = 1, c2 = c, c3 = c; const el1 = e[l + 1]; let s = 0, s2 = 0;
          for (let i = m - 1; i >= l; i--) {
            c3 = c2; c2 = c; s2 = s; g = c * e[i]; h = c * p; r = Math.hypot(p, e[i]);
            e[i + 1] = s * r; s = e[i] / r; c = p / r; p = c * d[i] - s * g; d[i + 1] = h + s * (c * g + s * d[i]);
            const a = W[i], b = W[i + 1];
            for (let k = 0; k < n; k++) { const t = b[k]; b[k] = s * a[k] + c * t; a[k] = c * a[k] - s * t; }
          }
          p = (-s * s2 * c3 * el1 * e[l]) / dl1; e[l] = s * p; d[l] = c * p;
        } while (Math.abs(e[l]) > eps * tst1 && iter < 60);
      }
      d[l] += f; e[l] = 0;
    }
    const ord = Array.from({ length: n }, (_, i) => i).sort((a, b) => d[b] - d[a]);
    return { values: ord.map((i) => d[i]), vectors: ord.map((i) => W[i]) };
  };
  /** PCA lewat matriks Gram (n < d): komponen = Xcᵀu/‖·‖, tanda: entri |terbesar| positif (sama dengan VEC.pca). → {comps: Float64Array[], evr} */
  const pcaGram = (E, n, d) => {
    const mean = new Float64Array(d); for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += E[i * d + j];
    for (let j = 0; j < d; j++) mean[j] /= n;
    const Xc = new Float64Array(n * d); for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) Xc[i * d + j] = E[i * d + j] - mean[j];
    const G = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let k = i; k < n; k++) { let s = 0; const a = i * d, b = k * d; for (let j = 0; j < d; j++) s += Xc[a + j] * Xc[b + j]; G[i * n + k] = s; G[k * n + i] = s; }
    const eg = eigSym(G, n), total = eg.values.reduce((a, v) => a + Math.max(v, 0), 0), comps = [];
    for (let t = 0; t < n; t++) {
      if (eg.values[t] <= 1e-12 * eg.values[0]) break;
      const u = eg.vectors[t], v = new Float64Array(d);
      for (let i = 0; i < n; i++) { const ui = u[i]; if (ui === 0) continue; const o = i * d; for (let j = 0; j < d; j++) v[j] += ui * Xc[o + j]; }
      let nr = 0; for (let j = 0; j < d; j++) nr += v[j] * v[j]; nr = Math.sqrt(nr) || 1;
      let bi = 0; for (let j = 0; j < d; j++) { v[j] /= nr; if (Math.abs(v[j]) > Math.abs(v[bi])) bi = j; }
      if (v[bi] < 0) for (let j = 0; j < d; j++) v[j] = -v[j];
      comps.push(v);
    }
    return { comps, evr: eg.values.slice(0, comps.length).map((v) => v / total) };
  };
  /** proyeksi baris mentah E (n × d) ke komponen → Float64Array (n × nc) */
  const project = (E, n, d, comps) => { const nc = comps.length, out = new Float64Array(n * nc); for (let i = 0; i < n; i++) { const o = i * d; for (let t = 0; t < nc; t++) { const c = comps[t]; let s = 0; for (let j = 0; j < d; j++) s += E[o + j] * c[j]; out[i * nc + t] = s; } } return out; };
  M28.eigSym = eigSym; M28.pcaGram = pcaGram;

  /* =====================================================================
     HERO — query → 5 tetangga terdekat dari 400 kalimat, dihitung di 768 dimensi (berganti tiap ±4 detik)
     ===================================================================== */
  const TOPIK = ['kuliner', 'cuaca', 'transportasi', 'kesehatan', 'teknologi', 'pendidikan', 'olahraga', 'ekonomi', 'polisemi'];
  const TOPIK_WARNA = ['--orange', '--cyan', '--yellow', '--green', '--violet', '--accent', '--red', '--ink-2', '--muted'];
  VAI.lab('hero-m28', (el) => {
    const D = kal(), A = D.A, cv = document.createElement('canvas'), ctx = cv.getContext('2d');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Query berganti; lima kalimat terdekat dari 400 kalimat Indonesia dihitung dengan cosine di 768 dimensi dan disorot di peta UMAP');
    el.appendChild(cv);
    let w = 400, h = 320, qi = 0, visible = true, timer = 0, res = null;
    const U = A.umap3, n = D.n;
    let ux0 = Infinity, ux1 = -Infinity, uy0 = Infinity, uy1 = -Infinity;
    for (let i = 0; i < n; i++) { ux0 = Math.min(ux0, U[3 * i]); ux1 = Math.max(ux1, U[3 * i]); uy0 = Math.min(uy0, U[3 * i + 1]); uy1 = Math.max(uy1, U[3 * i + 1]); }
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const compute = () => { const t0 = performance.now(), qv = rowOf(D.QL, qi), s = dots(D.T.E, n, D.d, qv), top = topk(s, 5), ms = performance.now() - t0; res = { q: A.query_lab[qi], top: top.map((i) => ({ i, s: s[i] })), ms }; };
    const draw = () => {
      if (!res) return;
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const wide = w >= 560, fs = w < 420 ? 11.5 : 12.5, pad = 14;
      Plot.text(ctx, fitStr(ctx, 'Query → 5 tetangga terdekat dari 400 kalimat', w - 2 * pad, `700 ${fs + 1.5}px ${th.font}`), pad, 24, { theme: th, size: fs + 1.5, weight: 700, color: th.ink });
      Plot.text(ctx, fitStr(ctx, `"${res.q}"`, w - 2 * pad, `650 ${fs + 1}px ${th.font}`), pad, 46, { theme: th, size: fs + 1, weight: 650, color: th.accent });
      // peta UMAP (2 sumbu pertama)
      const mx = wide ? { x0: w * 0.55, x1: w - pad, y0: 62, y1: h - 40 } : { x0: pad, x1: w - pad, y0: 58, y1: Math.max(110, h - 5 * 17 - 52) };
      const sx = (v) => mx.x0 + ((v - ux0) / (ux1 - ux0)) * (mx.x1 - mx.x0), sy = (v) => mx.y1 - ((v - uy0) / (uy1 - uy0)) * (mx.y1 - mx.y0);
      const col = TOPIK_WARNA.map((c) => VAI.css(c) || th.muted);
      ctx.save(); ctx.globalAlpha = 0.38;
      for (let i = 0; i < n; i++) { ctx.fillStyle = col[TOPIK.indexOf(D.items[i].topik)]; ctx.fillRect(sx(U[3 * i]) - 1.5, sy(U[3 * i + 1]) - 1.5, 3, 3); }
      ctx.restore();
      const placed = []; res.top.forEach((t, r) => { const x = sx(U[3 * t.i]), y = sy(U[3 * t.i + 1]); ctx.beginPath(); ctx.arc(x, y, 6, 0, 6.2832); ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.stroke(); if (placed.every(([a, b]) => Math.hypot(a - x, b - y) > 16)) { placed.push([x, y]); Plot.text(ctx, String(r + 1), x + 8, y - 7, { theme: th, size: 11, weight: 700, color: th.ink }); } });
      // daftar tetangga
      const lx = pad, lw = wide ? w * 0.55 - 2 * pad : w - 2 * pad, ly0 = wide ? 76 : mx.y1 + 18, lh = wide ? 21 : 17;
      res.top.forEach((t, r) => {
        const it = D.items[t.i], head = `${r + 1}. ${nf(t.s, 4)} `;
        Plot.text(ctx, head, lx, ly0 + r * lh, { theme: th, size: fs - 0.5, mono: true, color: th.ink2 });
        ctx.save(); ctx.font = `500 ${fs - 0.5}px ${th.mono}`; const hw = ctx.measureText(head).width; ctx.restore();
        Plot.text(ctx, fitStr(ctx, it.teks, lw - hw - 4, `500 ${fs - 0.5}px ${th.font}`), lx + hw + 2, ly0 + r * lh, { theme: th, size: fs - 0.5, color: th.ink });
      });
      const foot = w < 520 ? `400 × 768 perkalian · ${nf(res.ms, 2)} ms di browser` : `400 × 768 perkalian · ${nf(res.ms, 2)} ms di browser · 10 juta: 7,68·10⁹ → perlu indeks`;
      Plot.text(ctx, fitStr(ctx, foot, w - 2 * pad, `500 ${fs - 1}px ${th.font}`), pad, h - 12, { theme: th, size: fs - 1, color: th.muted });
    };
    const next = () => { if (!visible || reduced()) return; qi = (qi + 1) % A.query_lab.length; compute(); draw(); };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; }).observe(el);
    window.addEventListener('vai:theme', draw);
    size(); compute(); draw();
    timer = setInterval(next, 4200);
    M28._heroTimer = timer;
  }, { eager: true });

  /* =====================================================================
     LAB 28.1 — Ruang kalimat 3D: tetangga 768-d vs tetangga di proyeksi 3D (UMAP | PCA)
     ===================================================================== */
  const VARIAN = ['asli', 'parafrasa', 'negasi', 'inggris', 'ganti', 'polisemi'];
  const VARIAN_LABEL = { asli: 'asli', parafrasa: 'parafrasa', negasi: 'negasi', inggris: 'Inggris', ganti: 'ganti', polisemi: 'polisemi' };
  const VARIAN_WARNA = { asli: '--cyan', parafrasa: '--green', negasi: '--red', inggris: '--violet', ganti: '--orange', polisemi: '--yellow' };
  /** tetangga 768-d: item = {kind:'s', i} (kalimat) atau {kind:'q', i} (query lab) → [{i, s}] */
  M28.neighbors = (item, k) => { const D = kal(), v = item.kind === 'q' ? rowOf(D.QL, item.i) : rowOf(D.T, item.i), s = dots(D.T.E, D.n, D.d, v); return topk(s, k, item.kind === 's' ? item.i : -1).map((i) => ({ i, s: s[i] })); };
  VAI.lab('lab-ruang-kalimat-3d', (el) => {
    const { c, r } = kit(el), D = kal(), A = D.A, n = D.n;
    const host = el.querySelector('.v3-host'), narrow = () => (host.clientWidth || 400) < 560;
    const v = V3.create(host, { height: narrow() ? 420 : 680, camera: [4, 3, 5], grid: false, help: 'Seret: putar · Scroll: zoom · Klik bola tetangga: pilih kalimat itu' });
    // koordinat 3D dinormalkan (pusat 0, skala ±3) untuk kedua proyeksi
    // pusatkan, putar ke sumbu utama (sumbu terpanjang → horizontal X, terpendek → vertikal Y) supaya awan mengisi kanvas lebar, skala ±3
    const norm3 = (F) => { const m = [0, 0, 0]; for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) m[j] += F[3 * i + j] / n; const C = new Float64Array(9); for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) C[3 * a + b] += (F[3 * i + a] - m[a]) * (F[3 * i + b] - m[b]) / n; const eg = VEC.eigSym(C, 3), ax = [eg.vectors[0], eg.vectors[2], eg.vectors[1]]; let s2 = 0; for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) s2 += (F[3 * i + j] - m[j]) ** 2; const sc = 1.6 / Math.sqrt(s2 / n / 3); const o = new Float32Array(3 * n); for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { let t = 0; for (let j = 0; j < 3; j++) t += (F[3 * i + j] - m[j]) * ax[k][j]; o[3 * i + k] = t * sc; } return o; };
    const POS = { umap: norm3(A.umap3), pca: norm3(A.pca3) };
    const st = { item: { kind: 's', i: D.pos.get('kuliner-00-asli') }, k: 5, proj: 'umap', warna: 'varian', pts: null, sph: null, objs: [], labels: [] };
    // dropdown: query lab dulu, lalu kalimat per topik
    const sel = c('item');
    sel.innerHTML = `<optgroup label="Query lab (bukan bagian dari 400 kalimat)">${A.query_lab.map((q, i) => `<option value="q:${i}">${esc(q)}</option>`).join('')}</optgroup>` +
      TOPIK.map((t) => `<optgroup label="${t}">${D.items.map((k, i) => (k.topik === t ? `<option value="s:${i}">${esc(cut(`${k.kelompok.replace(/^poli-/, '')} · ${VARIAN_LABEL[k.varian]} — ${k.teks}`, 78))}</option>` : '')).join('')}</optgroup>`).join('');
    sel.value = 's:' + st.item.i;
    const P3 = (i) => { const p = POS[st.proj]; return [p[3 * i], p[3 * i + 1], p[3 * i + 2]]; };
    const colors = () => { const rgb = new Float32Array(3 * n), cache = {}; for (let i = 0; i < n; i++) { const it = D.items[i], key = st.warna === 'varian' ? VARIAN_WARNA[it.varian] : TOPIK_WARNA[TOPIK.indexOf(it.topik)]; const cc = cache[key] || (cache[key] = cssRgb(key)); rgb.set(cc, 3 * i); } return rgb; };
    const legend = () => { r('legend').innerHTML = (st.warna === 'varian' ? VARIAN.map((x) => [VARIAN_LABEL[x], VARIAN_WARNA[x]]) : TOPIK.map((t, i) => [t, TOPIK_WARNA[i]])).map(([lab, cc]) => `<span><i style="background:var(${cc})"></i>${lab}</span>`).join(''); };
    const clearSel = () => { st.objs.forEach((o) => { if (o.parent) o.parent.remove(o); if (o.geometry) o.geometry.dispose(); }); st.objs = []; st.labels.forEach((l) => l.remove()); st.labels = []; };
    const jumpButtons = () => {
      const box = r('jump'); if (st.item.kind !== 's') { box.innerHTML = ''; show(box, false); return; }
      const it = D.items[st.item.i], sibs = D.items.map((k, i) => ({ k, i })).filter((o) => o.k.kelompok === it.kelompok && o.i !== st.item.i);
      box.innerHTML = sibs.map((o) => `<button class="btn sm" type="button" data-jump="${o.i}">${esc(it.varian === 'polisemi' ? 'makna lain' : VARIAN_LABEL[o.k.varian])}</button>`).join('');
      show(box, sibs.length > 0);
    };
    const select = () => {
      const it = st.item, nb = M28.neighbors(it, st.k), isS = it.kind === 's';
      // posisi 3D: kalimat = koordinat proyeksi; query = rata-rata posisi tetangganya (query tidak ikut diproyeksikan)
      let p0;
      if (isS) p0 = P3(it.i); else { p0 = [0, 0, 0]; nb.forEach((o) => { const q = P3(o.i); for (let j = 0; j < 3; j++) p0[j] += q[j] / nb.length; }); }
      let nb3 = [], ov = null;
      if (isS) { const dist = []; for (let j = 0; j < n; j++) if (j !== it.i) { const q = P3(j); dist.push([(q[0] - p0[0]) ** 2 + (q[1] - p0[1]) ** 2 + (q[2] - p0[2]) ** 2, j]); } dist.sort((a, b) => a[0] - b[0] || a[1] - b[1]); nb3 = dist.slice(0, st.k).map((x) => x[1]); const set3 = new Set(nb3); ov = nb.filter((o) => set3.has(o.i)).length; }
      if (v) {
        clearSel();
        const items = [{ pos: p0, color: '--accent', r: 0.11, tip: isS ? `<b>${esc(D.items[it.i].teks)}</b>` : `<b>query:</b> ${esc(A.query_lab[it.i])}` }]
          .concat(nb.map((o, q) => ({ pos: P3(o.i), color: '--ink', r: 0.07, tip: `<b>#${q + 1} · ${VARIAN_LABEL[D.items[o.i].varian]}</b> cos ${nf(o.s, 4)}<br>${esc(D.items[o.i].teks)}` })));
        if (st.sph) st.sph.update(items); else st.sph = v.spheres(items, { onClick: (q) => { if (q > 0 && st.nb && st.nb[q - 1]) pick({ kind: 's', i: st.nb[q - 1].i }); } });
        nb.forEach((o) => st.objs.push(v.line([p0, P3(o.i)], { color: '--accent', opacity: 0.85 })));
        if (isS) nb3.forEach((j) => st.objs.push(v.line([p0, P3(j)], { color: '--muted', dashed: true, opacity: 0.8, dash: 0.08, gap: 0.06 })));
        const p1 = P3(nb[0].i); st.labels.push(v.label(`#1 ${VARIAN_LABEL[D.items[nb[0].i].varian]}`, [p1[0], p1[1] - 0.34, p1[2]], { cls: 'small' }));
        st.labels.push(v.label(isS ? 'terpilih: ' + VARIAN_LABEL[D.items[it.i].varian] : 'query', [p0[0], p0[1] + 0.38, p0[2]], {}));
      }
      st.nb = nb;
      const set3 = new Set(nb3);
      const head = isS ? `<h4>${esc(D.items[it.i].teks)}</h4><p class="small muted mb0">${esc(D.items[it.i].kelompok)} · varian ${VARIAN_LABEL[D.items[it.i].varian]}${D.items[it.i].jenis_ganti ? ' (' + esc(D.items[it.i].jenis_ganti) + ')' : ''}</p>` : `<h4>query: ${esc(A.query_lab[it.i])}</h4><p class="small muted mb0">Query tidak termasuk 400 kalimat; posisi 3D-nya digambar di rata-rata posisi tetangganya.</p>`;
      r('info').innerHTML = head + `<ol class="m28-nl">${nb.map((o, q) => { const k = D.items[o.i]; return `<li><span class="rk">#${q + 1}</span> <span class="m28-badge v-${k.varian}">${VARIAN_LABEL[k.varian]}</span> <code>${nf(o.s, 4)}</code>${isS && set3.has(o.i) ? ' <span class="m28-badge" title="juga termasuk k tetangga di proyeksi 3D">juga di 3D</span>' : ''}<span class="tx">${esc(k.teks)}</span></li>`; }).join('')}</ol>`;
      const first = D.items[nb[0].i], same = isS && first.kelompok === D.items[it.i].kelompok;
      let parRank = '—';
      if (isS && D.items[it.i].varian === 'asli') { const all = M28.neighbors(it, n - 1), j = D.pos.get(D.items[it.i].kelompok + '-parafrasa'); parRank = '#' + (all.findIndex((o) => o.i === j) + 1); }
      r('out').innerHTML = stat(`${VARIAN_LABEL[first.varian]}${isS ? (same ? '' : ' (kelompok lain)') : ''} · ${nf(nb[0].s, 4)}`, 'tetangga #1 (768-d)', 'acc') +
        stat(isS ? `${ov}/${st.k}` : '—', `overlap 3D vs 768-d (${st.proj === 'umap' ? 'UMAP' : 'PCA'})`, 'cyan') +
        stat(parRank, 'peringkat parafrasa') +
        stat(st.proj === 'umap' ? '65%' : '37%', `rata-rata 10 tetangga bertahan di ${st.proj === 'umap' ? 'UMAP' : 'PCA'}-3D`) +
        `<p class="small muted mb0" style="flex-basis:100%">PCA-3D menjelaskan 14,6% varians; rata-rata 37% dari 10 tetangga terdekat bertahan (UMAP 65%; riset R28). Garis tebal = tetangga 768-d; putus-putus = tetangga di 3D.</p>`;
      jumpButtons();
    };
    const pick = (item) => { st.item = item; sel.value = (item.kind === 'q' ? 'q:' : 's:') + item.i; select(); };
    const build = () => {
      if (v) {
        if (st.pts) st.pts.set(POS[st.proj], colors()); else st.pts = v.points(POS[st.proj], colors(), { size: narrow() ? 0.16 : 0.14 });
      }
      legend(); select();
    };
    sel.addEventListener('change', () => { const [kd, i] = sel.value.split(':'); st.item = { kind: kd, i: +i }; select(); });
    r('jump').addEventListener('click', (e) => { const b = e.target.closest('[data-jump]'); if (b) pick({ kind: 's', i: +b.dataset.jump }); });
    c('k').addEventListener('input', VAI.debounce(() => { st.k = +c('k').value; select(); }, 30));
    el.addEventListener('change', (e) => { if (e.target === c('proj')) { st.proj = segVal(c('proj')); build(); } else if (e.target === c('warna')) { st.warna = segVal(c('warna')); build(); } });
    window.addEventListener('vai:theme', () => { if (st.pts) st.pts.set(POS[st.proj], colors()); });
    build();
    if (v) { const p = POS.umap, q = [0, 1, 2].map((j) => { const a = []; for (let i = 0; i < n; i++) a.push(p[3 * i + j]); a.sort((x, y) => x - y); return [a[Math.floor(0.02 * n)], a[Math.floor(0.98 * n)]]; }); v.fit(new v.THREE.Box3(new v.THREE.Vector3(q[0][0], q[1][0], q[2][0]), new v.THREE.Vector3(q[0][1], q[1][1], q[2][1])), 0.92, [0.35, 0.55, 1]); }
  });

  /* ---------------- selftest (diisi tiap lab) ---------------- */
  const ROWS = [];
  const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
  M28._tests = ROWS;
  ROWS.push(() => {
    const D = kal(), id = (s) => D.pos.get(s), out = [];
    const nb = M28.neighbors({ kind: 's', i: id('kuliner-00-asli') }, 4);
    out.push(row('lab-ruang-kalimat-3d', 'kuliner-00-asli #1 = negasi, cos 0,9945', nb[0].i === id('kuliner-00-negasi') ? nb[0].s : -1, 0.9945, 1e-4));
    out.push(row('lab-ruang-kalimat-3d', 'kuliner-00-asli: parafrasa #3 0,9619, Inggris #4 0,9429', nb[2].i === id('kuliner-00-parafrasa') && nb[3].i === id('kuliner-00-inggris') ? nb[2].s + nb[3].s : -1, 0.9619 + 0.9429, 2e-4));
    const tr = M28.neighbors({ kind: 's', i: id('transportasi-00-asli') }, 1)[0];
    out.push(row('lab-ruang-kalimat-3d', 'transportasi-00-asli #1 = ganti 0,9933', tr.i === id('transportasi-00-ganti') ? tr.s : -1, 0.9933, 1e-4));
    const bu = M28.neighbors({ kind: 's', i: id('poli-bunga-b') }, 1)[0];
    out.push(row('lab-ruang-kalimat-3d', 'poli-bunga-b #1 = ekonomi-03-asli 0,8889', bu.i === id('ekonomi-03-asli') ? bu.s : -1, 0.8889, 1e-4));
    const we = M28.neighbors({ kind: 'q', i: 8 }, 2);
    out.push(row('lab-ruang-kalimat-3d', '"the weather tomorrow" #1 cuaca-01-inggris 0,9242', we[0].i === id('cuaca-01-inggris') ? we[0].s : -1, 0.9242, 1e-4));
    out.push(row('lab-ruang-kalimat-3d', '"the weather tomorrow" #2 cuaca-01-parafrasa 0,8963', we[1].i === id('cuaca-01-parafrasa') ? we[1].s : -1, 0.8963, 1e-4));
    const mk = M28.neighbors({ kind: 'q', i: 0 }, 1)[0];
    out.push(row('lab-ruang-kalimat-3d', 'query makanan #1 kuliner-00-parafrasa 0,9218', mk.i === id('kuliner-00-parafrasa') ? mk.s : -1, 0.9218, 1e-4));
    const cnt = { negasi: 0, ganti: 0, parafrasa: 0, inggris: 0, lain: 0 }, cs = { negasi: [], parafrasa: [] };
    D.items.forEach((k, i) => { if (k.varian !== 'asli') return; const o = M28.neighbors({ kind: 's', i }, 1)[0], t = D.items[o.i]; cnt[t.kelompok === k.kelompok ? t.varian : 'lain']++; for (const vv of ['negasi', 'parafrasa']) { const j = id(k.kelompok + '-' + vv), a = rowOf(D.T, i), b = rowOf(D.T, j); let s = 0; for (let q = 0; q < D.d; q++) s += a[q] * b[q]; cs[vv].push(s); } });
    out.push(row('lab-ruang-kalimat-3d', 'tetangga-1 dari 80 kalimat asli = negasi (60)', cnt.negasi, 60, 0));
    out.push(row('lab-ruang-kalimat-3d', 'tetangga-1 = ganti (18), parafrasa (1), Inggris (1)', cnt.ganti * 100 + cnt.parafrasa * 10 + cnt.inggris, 1811, 0));
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    out.push(row('lab-ruang-kalimat-3d', 'cos rata-rata asli–negasi 0,9821', mean(cs.negasi), 0.9821, 1e-4));
    out.push(row('lab-ruang-kalimat-3d', 'cos rata-rata asli–parafrasa 0,9319', mean(cs.parafrasa), 0.9319, 1e-4));
    const ov10 = (F) => { let t = 0; for (let i = 0; i < D.n; i++) { const nb = M28.neighbors({ kind: 's', i }, 10).map((o) => o.i), d = []; for (let j = 0; j < D.n; j++) if (j !== i) d.push([(F[3 * j] - F[3 * i]) ** 2 + (F[3 * j + 1] - F[3 * i + 1]) ** 2 + (F[3 * j + 2] - F[3 * i + 2]) ** 2, j]); d.sort((x, y) => x[0] - y[0] || x[1] - y[1]); const s3 = new Set(d.slice(0, 10).map((x) => x[1])); t += nb.filter((x) => s3.has(x)).length / 10; } return t / D.n; };
    out.push(row('lab-ruang-kalimat-3d', 'rata-rata 10 tetangga bertahan di UMAP-3D 0,6492', ov10(D.A.umap3), 0.6492, 1e-4), row('lab-ruang-kalimat-3d', 'rata-rata 10 tetangga bertahan di PCA-3D 0,3725', ov10(D.A.pca3), 0.3725, 1e-4));
    return out;
  });

  /* =====================================================================
     LAB 28.2 — Kontrastif 2D: N pasangan sudut di lingkaran satuan, InfoNCE + gradient descent penuh (training live)
     Semua gradien analitik: ∂L/∂s_ij = (p_ij − δ_ij)/(Nτ), ∂s_ij/∂φ_i = −sin(φ_i − ψ_j), ∂s_ij/∂ψ_j = +sin(φ_i − ψ_j).
     ===================================================================== */
  const TAUS = [0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2];
  const LRS = [0.05, 0.1, 0.2, 0.3, 0.5, 1, 2];
  /** simulasi deterministik, sama dengan code/infonce_cek.py: φ_0, ψ_0, φ_1, ψ_1, … = 2π·VEC.rng(seed).uniform() */
  M28.kontrastif = (N, tau, lr, seed, sym = false) => {
    const rng = VEC.rng(seed), phi = new Float64Array(N), psi = new Float64Array(N);
    for (let i = 0; i < N; i++) { phi[i] = 2 * Math.PI * rng.uniform(); psi[i] = 2 * Math.PI * rng.uniform(); }
    const P = new Float64Array(N * N), Pc = new Float64Array(N * N), gphi = new Float64Array(N), gpsi = new Float64Array(N);
    const evalLG = () => {
      let L = 0;
      for (let i = 0; i < N; i++) {
        let mx = -Infinity; for (let j = 0; j < N; j++) { const z = Math.cos(phi[i] - psi[j]) / tau; P[i * N + j] = z; if (z > mx) mx = z; }
        let s = 0; for (let j = 0; j < N; j++) { const e = Math.exp(P[i * N + j] - mx); P[i * N + j] = e; s += e; }
        for (let j = 0; j < N; j++) P[i * N + j] /= s;
        L -= Math.log(P[i * N + i]);
      }
      L /= N;
      if (sym) {
        let Lc = 0;
        for (let j = 0; j < N; j++) {
          let mx = -Infinity; for (let i = 0; i < N; i++) { const z = Math.cos(phi[i] - psi[j]) / tau; Pc[i * N + j] = z; if (z > mx) mx = z; }
          let s = 0; for (let i = 0; i < N; i++) { const e = Math.exp(Pc[i * N + j] - mx); Pc[i * N + j] = e; s += e; }
          for (let i = 0; i < N; i++) Pc[i * N + j] /= s;
          Lc -= Math.log(Pc[j * N + j]);
        }
        L = 0.5 * (L + Lc / N);
      }
      gphi.fill(0); gpsi.fill(0);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        let G = (P[i * N + j] - (i === j ? 1 : 0)) / (N * tau);
        if (sym) G = 0.5 * (G + (Pc[i * N + j] - (i === j ? 1 : 0)) / (N * tau));
        const sn = Math.sin(phi[i] - psi[j]);
        gphi[i] -= G * sn; gpsi[j] += G * sn;
      }
      return L;
    };
    const o = { N, tau, lr, phi, psi, P, gphi, gpsi, t: 0, L: evalLG() };
    o.step = () => { for (let i = 0; i < N; i++) { phi[i] -= lr * gphi[i]; psi[i] -= lr * gpsi[i]; } o.t++; o.L = evalLG(); return o.L; };
    o.metrics = () => {
      let al = 0; for (let i = 0; i < N; i++) al += 1 - Math.cos(phi[i] - psi[i]);
      const Z = []; for (let i = 0; i < N; i++) Z.push([Math.cos(phi[i]), Math.sin(phi[i])]); for (let i = 0; i < N; i++) Z.push([Math.cos(psi[i]), Math.sin(psi[i])]);
      let s = 0, c2 = 0; for (let a = 0; a < 2 * N; a++) for (let b = 0; b < 2 * N; b++) { if (a === b) continue; const dx = Z[a][0] - Z[b][0], dy = Z[a][1] - Z[b][1]; s += Math.exp(-2 * (dx * dx + dy * dy)); c2++; }
      return { alignment: al / N, uniformity: Math.log(s / c2) };
    };
    return o;
  };
  /** loss bila N pasangan sejajar sempurna dan tersebar rata di lingkaran: −ln(e^{1/τ} / Σ_j e^{cos(2πj/N)/τ}) */
  const lantaiRata = (N, tau) => { let s = 0; for (let j = 0; j < N; j++) s += Math.exp((Math.cos((2 * Math.PI * j) / N) - 1) / tau); return Math.log(s); };
  VAI.lab('lab-kontrastif', (el) => {
    const { c, r } = kit(el);
    let sim = null, hist = [], running = false, visible = true, rise = 0;
    const prm = () => ({ N: +c('N').value, tau: TAUS[+c('tau').value], lr: LRS[+c('lr').value], seed: +c('seed').value, sym: c('sim').checked });
    const outs = () => { setOut(c('tau'), nfx(TAUS[+c('tau').value], 2)); setOut(c('lr'), nfx(LRS[+c('lr').value], 2)); };
    const pal = (th) => [th.accent, th.cyan, th.green, th.violet, th.yellow, th.orange, th.red, th.ink2];
    const circ = Plot.mount(r('circle'), ({ ctx, w, h, theme: th }) => {
      if (!sim) return;
      const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - 30, P2 = (a, rr = R) => [cx + rr * Math.cos(a), cy - rr * Math.sin(a)];
      Plot.text(ctx, `langkah ${sim.t} · N = ${sim.N} · τ = ${nfx(sim.tau, 2)}`, 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      ctx.strokeStyle = th.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 6.2832); ctx.stroke();
      const cols = pal(th);
      for (let i = 0; i < sim.N; i++) {
        const col = cols[i % cols.length], a = P2(sim.phi[i]), b = P2(sim.psi[i]);
        ctx.save(); ctx.globalAlpha = 0.45; ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.restore();
        // panah = langkah GD berikutnya (−lr·g, radian) di sepanjang lingkaran; dijepit 0,35 rad; hilang saat gradien ≈ 0
        [[sim.phi[i], sim.gphi[i]], [sim.psi[i], sim.gpsi[i]]].forEach(([ang, g]) => { const L = Math.max(-0.35, Math.min(0.35, -sim.lr * g)), a0 = P2(ang, R + 10), a1 = P2(ang + L, R + 10); if (Math.abs(L) > 0.01) Plot.arrow(ctx, a0[0], a0[1], a1[0], a1[1], th.muted, 5, 1.2); });
        Plot.dot(ctx, a[0], a[1], 5, col);
        ctx.beginPath(); ctx.arc(b[0], b[1], 5, 0, 6.2832); ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.stroke();
      }
      Plot.text(ctx, '● anchor   ○ positif   → arah langkah', 8, h - 8, { theme: th, size: 11, color: th.muted });
    }, { height: 300 });
    const lossP = Plot.mount(r('loss'), ({ ctx, w, h, theme: th }) => {
      if (!sim) return;
      const lnN = Math.log(sim.N), ymax = Math.max(lnN * 1.15, ...hist) * 1.05, a = Plot.area(w, h, { l: 44, r: 10, t: 26, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, Math.max(50, hist.length - 1)], y: [0, ymax], xlabel: 'langkah', theme: th });
      ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = th.yellow; ctx.beginPath(); ctx.moveTo(a.x0, sy(lnN)); ctx.lineTo(a.x1, sy(lnN)); ctx.stroke(); ctx.restore();
      Plot.text(ctx, `ln N = ${nf(lnN, 3)}`, a.x1 - 4, sy(lnN) - 5, { theme: th, size: 11, align: 'right', color: th.yellow });
      Plot.line(ctx, null, hist, sx, sy, { color: th.accent, width: 2, clip: a });
      Plot.text(ctx, 'loss InfoNCE', 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
    }, { height: 300 });
    const rowP = Plot.mount(r('row'), ({ ctx, w, h, theme: th }) => {
      if (!sim) return;
      const N = sim.N, cols = pal(th), a = { x0: 40, x1: w - 8, y0: 26, y1: h - 18 }, bw = (a.x1 - a.x0) / N;
      Plot.text(ctx, fitStr(ctx, 'softmax baris anchor 0: p₀ⱼ · positif = j 0 · negatif j didorong sebanding p₀ⱼ', w - 16, `650 12px ${th.font}`), 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(a.x0, a.y1 + 0.5); ctx.lineTo(a.x1, a.y1 + 0.5); ctx.stroke();
      Plot.text(ctx, '1', a.x0 - 6, a.y0 + 8, { theme: th, size: 10, align: 'right', mono: true }); Plot.text(ctx, '0', a.x0 - 6, a.y1, { theme: th, size: 10, align: 'right', mono: true });
      for (let j = 0; j < N; j++) { const p = sim.P[j], x = a.x0 + j * bw, hh = p * (a.y1 - a.y0); ctx.save(); ctx.globalAlpha = j === 0 ? 0.95 : 0.6; ctx.fillStyle = j === 0 ? th.accent : cols[j % cols.length]; ctx.fillRect(x + bw * 0.15, a.y1 - hh, Math.max(1, bw * 0.7), hh); ctx.restore(); }
      Plot.text(ctx, `peluang ke positif p₀₀ = ${nf(sim.P[0], 3)}`, a.x0 + 4, a.y0 + 12, { theme: th, size: 11.5, weight: 650, color: th.accent });
    }, { height: 120 });
    const read = () => {
      const m = sim.metrics(), lnN = Math.log(sim.N);
      r('out').innerHTML = stat(ni(sim.t), 'langkah', 'acc') + stat(nf(sim.L, 4), 'loss') + stat(nf(lnN, 4), 'ln N (tanpa belajar)', 'cyan') + stat(nf(m.alignment, 4), 'alignment (0 = pasangan berimpit)') + stat(nf(m.uniformity, 4), 'uniformity (makin negatif = makin tersebar)');
      r('info').innerHTML = `<p class="small mb0">Acuan geometri: bila ${sim.N} pasangan berimpit dan tersebar rata di lingkaran, loss = <b>${nf(lantaiRata(sim.N, sim.tau), 4)}</b>. Lingkaran makin "penuh" saat N besar, jadi acuan ini naik.</p>` + (rise >= 3 ? '<p class="small mb0" style="color:var(--red)">Loss naik 3 langkah berturut-turut: learning rate terlalu besar untuk τ ini (gradien bisa sampai 1/(Nτ)).</p>' : '');
    };
    const redraw = () => { circ.redraw(); lossP.redraw(); rowP.redraw(); read(); };
    const reset = () => { running = false; c('run').textContent = 'Latih'; const p = prm(); sim = M28.kontrastif(p.N, p.tau, p.lr, p.seed, p.sym); hist = [sim.L]; rise = 0; outs(); redraw(); };
    const oneStep = () => { const prev = sim.L; sim.step(); hist.push(sim.L); rise = sim.L > prev + 1e-12 ? rise + 1 : 0; };
    const loop = () => {
      if (!running || !visible) return;
      for (let k = 0; k < 2; k++) oneStep();
      redraw();
      if (sim.t >= 300) { running = false; c('run').textContent = 'Lanjutkan'; return; }
      requestAnimationFrame(loop);
    };
    new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; if (visible && running) requestAnimationFrame(loop); }).observe(el);
    c('run').addEventListener('click', () => { if (sim.t >= 300 && !running) { /* lanjut melewati 300 bila diminta */ } running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('step').addEventListener('click', () => { running = false; c('run').textContent = 'Lanjutkan'; oneStep(); redraw(); });
    c('reset').addEventListener('click', reset);
    el.addEventListener('input', (e) => { if (e.target.type === 'range') { outs(); reset(); } });
    el.addEventListener('change', (e) => { if (e.target === c('sim')) reset(); });
    reset();
  });
  ROWS.push(() => {
    const out = [], run = (N, tau, sym, steps) => { const s = M28.kontrastif(N, tau, 0.5, 1, sym), L = [s.L]; for (let t = 0; t < steps; t++) L.push(s.step()); return { s, L }; };
    const a = run(8, 0.5, false, 200);
    out.push(row('lab-kontrastif', 'N 8, τ 0,5: loss langkah 0 = 2,959765', a.L[0], 2.959765, 1e-5), row('lab-kontrastif', 'loss langkah 10 = 1,278287', a.L[10], 1.278287, 1e-5), row('lab-kontrastif', 'loss langkah 200 = 0,90346', a.L[200], 0.90346, 1e-5));
    const g0 = M28.kontrastif(8, 0.5, 0.5, 1).gphi[0];
    out.push(row('lab-kontrastif', '∂L/∂φ₀ awal = −0,195825 (analitik = beda hingga)', g0, -0.195825, 1e-6));
    out.push(row('lab-kontrastif', 'uniformity langkah 200 = −1,8674', a.s.metrics().uniformity, -1.8674, 2e-4));
    out.push(row('lab-kontrastif', 'τ 0,1: loss langkah 200 = 0,101653', run(8, 0.1, false, 200).L[200], 0.101653, 1e-5));
    out.push(row('lab-kontrastif', 'τ 1: loss langkah 200 = 1,315462', run(8, 1, false, 200).L[200], 1.315462, 1e-5));
    out.push(row('lab-kontrastif', 'N 32, τ 0,5: loss langkah 200 = 2,292124', run(32, 0.5, false, 200).L[200], 2.292124, 1e-5));
    const sy = run(8, 0.5, true, 200);
    out.push(row('lab-kontrastif', 'simetris: loss langkah 0 = 2,95126', sy.L[0], 2.95126, 1e-5), row('lab-kontrastif', 'simetris: loss langkah 200 = 0,903564', sy.L[200], 0.903564, 1e-5));
    return out;
  });

  /* =====================================================================
     LAB 28.3 — Matryoshka: potong d dimensi pertama vs PCA; granite-311m (MRL, dihitung) vs granite-97m (praterhitung)
     ===================================================================== */
  const DIMS = [32, 64, 128, 256, 384, 512, 768];
  /* granite-97m (bukan MRL): praterhitung riset R28 (uji_matryoshka.granite97m_bukan_mrl, 24 Des 2026); diulang builder dengan
     code/embed_korpus_cpu.py + code/matryoshka_cek.py (26 Des 2026), angka identik. Embedding 97m tidak dikirim sebagai aset. */
  const M97 = { dims: [32, 64, 128, 192, 256, 384], korpus: { potong: [0.5765, 0.6687, 0.7384, 0.7683, 0.7788, 0.7845], pca: [0.726, 0.7883, 0.7889, 0.7859, 0.7845, 0.7845] }, kalimat: { potong: [0.4723, 0.5732, 0.6898, 0.763, 0.8187, 1], pca: [0.788, 0.8795, 0.9375, 0.9808, 0.9938, 1] } };
  const nrmRows = (src, n, D, d, off = 0) => { const o = new Float64Array(n * d); for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < d; j++) { const x = src[i * D + off + j]; o[i * d + j] = x; s += x * x; } s = Math.sqrt(s) || 1; for (let j = 0; j < d; j++) o[i * d + j] /= s; } return o; };
  /** nDCG@10 atas pertanyaan terjawab: Pm (300 × d), Qm (55 × d) baris satuan */
  const ndcgAt = (Pm, Qm, d, rels) => { let tot = 0; rels.forEach((R, q) => { const s = dots(Pm, 300, d, Qm.subarray(q * d, (q + 1) * d)), top = topk(s, 10); let dcg = 0; top.forEach((p, i) => { if (R.has(p)) dcg += 1 / Math.log2(i + 2); }); let idcg = 0; for (let i = 0; i < Math.min(R.size, 10); i++) idcg += 1 / Math.log2(i + 2); tot += dcg / idcg; }); return tot / rels.length; };
  /** 10 tetangga (tanpa diri sendiri) untuk n baris satuan berdimensi d */
  const knn10 = (Xm, n, d) => { const out = []; for (let i = 0; i < n; i++) { const s = dots(Xm, n, d, Xm.subarray(i * d, (i + 1) * d)); out.push(topk(s, 10, i)); } return out; };
  const MAT = {};
  /** kurva 311m untuk (data, mode) di semua DIMS → number[] (di-cache) */
  M28.matCurve = (data, mode) => {
    const key = data + ':' + mode; if (MAT[key]) return MAT[key];
    const D = data === 'korpus' ? kor() : kal(), d0 = 768;
    if (data === 'korpus') {
      const rels = D.qa.map((i) => new Set(D.rel[i])), Qsel = new Float32Array(D.qa.length * d0); D.qa.forEach((qi, k) => Qsel.set(D.Q.E.subarray(qi * d0, (qi + 1) * d0), k * d0));
      if (mode === 'potong') MAT[key] = DIMS.map((d) => ndcgAt(nrmRows(D.P.E, 300, d0, d), nrmRows(Qsel, D.qa.length, d0, d), d, rels));
      else { const pc = MAT.pcaKorpus || (MAT.pcaKorpus = pcaGram(D.P.E, 300, d0)), nc = pc.comps.length, PP = project(D.P.E, 300, d0, pc.comps), QQ = project(Qsel, D.qa.length, d0, pc.comps); MAT[key] = DIMS.map((d) => { const dd = Math.min(d, nc); return ndcgAt(nrmRows(PP, 300, nc, dd), nrmRows(QQ, D.qa.length, nc, dd), dd, rels); }); }
    } else {
      const n = D.n, ex = MAT.exKal || (MAT.exKal = knn10(nrmRows(D.T.E, n, d0, d0), n, d0)), ov = (nb) => nb.reduce((a, l, i) => a + l.filter((x) => ex[i].includes(x)).length / 10, 0) / n;
      if (mode === 'potong') MAT[key] = DIMS.map((d) => ov(knn10(nrmRows(D.T.E, n, d0, d), n, d)));
      else { const pc = MAT.pcaKal || (MAT.pcaKal = pcaGram(D.T.E, n, d0)), nc = pc.comps.length, KK = project(D.T.E, n, d0, pc.comps); MAT[key] = DIMS.map((d) => { const dd = Math.min(d, nc); return ov(knn10(nrmRows(KK, n, nc, dd), n, dd)); }); }
    }
    return MAT[key];
  };
  VAI.lab('lab-matryoshka', (el) => {
    const { c, r } = kit(el); let st = null, busy = '';
    const lab = () => (st.data === 'korpus' ? 'nDCG@10' : 'overlap@10');
    const curve = Plot.mount(r('curve'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const items = [{ label: '311m potong (MRL)', color: th.accent }];
      if (st.mode !== 'potong') items.push({ label: '311m PCA', color: th.cyan, dash: [6, 4] });
      if (st.m97) { items.push({ label: '97m potong (bukan MRL, praterhitung)', color: th.orange }); if (st.mode !== 'potong') items.push({ label: '97m PCA', color: th.orange, dash: [3, 3] }); }
      ctx.save(); ctx.font = `500 12px ${th.font}`; const rows = Plot.legendRows(ctx, items, w - 60, th).length; ctx.restore();
      const a = Plot.area(w, h, { l: 50, r: 14, t: 18 + 16 * rows, b: 40 }), yr = st.data === 'korpus' ? [0.5, 0.92] : [0.4, 1.02];
      const { sx, sy } = Plot.axes(ctx, a, { x: [32, 768], y: yr, xlog: true, xticks: DIMS, xfmt: (v) => String(v), xlabel: 'dimensi d (skala log)', ylabel: lab(), theme: th });
      Plot.legendWrap(ctx, items, a.x0 + 4, 14, w - 60, th);
      const ser = (xs, ys, col, dash, wd) => { Plot.line(ctx, xs, ys, sx, sy, { color: col, width: wd || 2, dash, clip: a }); xs.forEach((x, i) => Plot.dot(ctx, sx(x), sy(ys[i]), 2.6, col)); };
      if (st.m97) { ser(M97.dims, M97[st.data].potong, th.orange, null, 1.6); if (st.mode !== 'potong') ser(M97.dims, M97[st.data].pca, th.orange, [3, 3], 1.4); }
      if (st.pca) ser(DIMS, st.pca, th.cyan, [6, 4]);
      ser(DIMS, st.potong, th.accent);
      const d = DIMS[st.di]; Plot.vline(ctx, a, sx(d), th.ink2, [3, 3]);
      Plot.dot(ctx, sx(d), sy(st.potong[st.di]), 5, th.accent, th.bg);
      if (busy) Plot.text(ctx, busy, a.x0 + a.w / 2, a.y0 + a.h / 2, { theme: th, size: 13, align: 'center', color: th.ink2, weight: 650 });
    }, { height: 290 });
    const bytes = Plot.mount(r('bytes'), ({ ctx, w, theme: th }) => {
      if (!st) return;
      const d = DIMS[st.di];
      Plot.text(ctx, fitStr(ctx, `byte per vektor pada d = ${d}; sejuta vektor float32 = ${nfx((4 * d * 1e6) / 1e9, 3)} GB (768-d: 3,072 GB)`, w - 16, `650 12px ${th.font}`), 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w, y0: 26, y1: 26 + 4 * 26 }, [{ label: '768 float32', value: 3072, color: th.muted }, { label: `${d} float32`, value: 4 * d, color: th.accent }, { label: `${d} int8`, value: d, color: th.cyan }, { label: `${d} biner`, value: d / 8, color: th.green }], { max: 3072, labelW: 96, rowH: 20, gap: 6, fmt: (v) => `${ni(v)} B`, theme: th });
    }, { height: 136 });
    const read = () => {
      const d = DIMS[st.di], full = st.potong[DIMS.length - 1], k97 = M97.dims.indexOf(d);
      r('out').innerHTML = stat(String(d), 'dimensi d', 'acc') + stat(nf(st.potong[st.di], 3), `311m potong · ${lab()} (${nf((100 * st.potong[st.di]) / full, 1)}% penuh)`, 'acc') + (st.pca ? stat(nf(st.pca[st.di], 3), `311m PCA · ${lab()}`, 'cyan') : '') + (k97 >= 0 ? stat(nf(M97[st.data].potong[k97], 3), `97m potong (praterhitung)`) : stat('—', '97m: tidak ada d ini')) + stat(`${ni(4 * d)} / ${ni(d)} / ${ni(d / 8)}`, 'byte float32 / int8 / biner');
      r('info').innerHTML = `<p class="small mb0">${st.data === 'korpus' ? 'nDCG@10 atas 55 pertanyaan terjawab, 300 paragraf korpus mini.' : 'Overlap 10 tetangga terdekat 400 kalimat terhadap hasil 768 dimensi.'} PCA dipasang pada himpunan yang sama (${st.data === 'korpus' ? 'paragraf' : 'kalimat'}), jadi ia sedikit diuntungkan. granite-97m berdimensi penuh 384, jadi kurvanya berhenti di 384.</p>`;
    };
    const sync = () => { st.di = +c('d').value; st.mode = segVal(c('mode')); st.data = segVal(c('data')); st.m97 = c('m97').checked; setOut(c('d'), String(DIMS[st.di])); };
    const update = () => {
      sync(); st.potong = M28.matCurve(st.data, 'potong');
      const needPca = st.mode !== 'potong', key = st.data + ':pca';
      st.pca = needPca && MAT[key] ? MAT[key] : null;
      curve.redraw(); bytes.redraw(); read();
      if (needPca && !MAT[key]) { busy = 'menghitung PCA di browser…'; curve.redraw(); setTimeout(() => { M28.matCurve(st.data, 'pca'); busy = ''; update(); }, 40); }
    };
    st = {}; sync(); st.potong = M28.matCurve(st.data, 'potong');
    el.addEventListener('input', VAI.debounce(update, 20));
    el.addEventListener('change', update);
    update();
  });
  ROWS.push(() => {
    const out = [], pk = M28.matCurve('korpus', 'potong'), want = { 32: 0.721, 64: 0.8332, 128: 0.8523, 256: 0.8624, 768: 0.8672 };
    for (const [d, v] of Object.entries(want)) out.push(row('lab-matryoshka', `311m potong d ${d}: nDCG@10 ${nf(v, 4)}`, pk[DIMS.indexOf(+d)], v, 5e-4));
    out.push(row('lab-matryoshka', '311m PCA d 64: nDCG@10 0,8639', M28.matCurve('korpus', 'pca')[1], 0.8639, 2e-3));
    const ov = M28.matCurve('kalimat', 'potong');
    out.push(row('lab-matryoshka', 'overlap kalimat 311m potong d 128 = 0,8155', ov[2], 0.8155, 1e-3), row('lab-matryoshka', 'overlap kalimat 311m potong d 256 = 0,8795', ov[3], 0.8795, 1e-3));
    const p3 = MAT.pcaKal || pcaGram(kal().T.E, 400, 768); MAT.pcaKal = p3;
    out.push(row('lab-matryoshka', 'PCA-3D kalimat menjelaskan 14,6% varians', p3.evr[0] + p3.evr[1] + p3.evr[2], 0.1458, 5e-4));
    return out;
  });


  /* =====================================================================
     LAB 28.4 — HNSW 3D: lapis bertumpuk, jejak pencarian, recall vs brute force (VEC.hnsw = code/hnsw_mainan.py)
     ===================================================================== */
  /** data 3D berkelompok, urutan RNG persis code/hnsw_mainan.py: 6 pusat 3·N(0,1), titik i = pusat(i mod 6) + 0,8·N(0,1), lalu nq query (sebaran 1,0) */
  M28.data3d = (N, nq = 20, seed = 2028) => {
    const rr = VEC.rng(seed), cen = Array.from({ length: 6 }, () => [3 * rr.normal(), 3 * rr.normal(), 3 * rr.normal()]), X = [], Q = [];
    for (let i = 0; i < N; i++) { const cc = cen[i % 6]; X.push([cc[0] + 0.8 * rr.normal(), cc[1] + 0.8 * rr.normal(), cc[2] + 0.8 * rr.normal()]); }
    for (let j = 0; j < nq; j++) { const cc = cen[j % 6]; Q.push([cc[0] + rr.normal(), cc[1] + rr.normal(), cc[2] + rr.normal()]); }
    return { X, Q };
  };
  /** rata-rata recall@k dan simpul dikunjungi atas semua query */
  M28.hnswSweep = (ix, X, Q, k, ef) => { let rec = 0, vis = 0; for (const q of Q) { const s = ix.search(q, { k, ef }), bf = VEC.hnsw.brute(X, q, k); rec += s.ids.filter((x) => bf.includes(x)).length / k; vis += s.visited; } return { recall: rec / Q.length, visited: vis / Q.length }; };
  const CL_WARNA = ['--cyan', '--green', '--violet', '--yellow', '--orange', '--ink-2'];
  VAI.lab('lab-hnsw-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host'), narrow = () => (host.clientWidth || 400) < 560;
    const v = V3.create(host, { height: narrow() ? 440 : 580, camera: [9, 8, 12], grid: false, help: 'Seret: putar · Scroll: zoom · tombol ↺: kembali ke sudut awal' });
    const st = { N: 300, M: 4, efc: 32, ef: 16, sel: 'heuristic', q: 0, D: null, ix: null, res: null, buildMs: 0, sweep: null, anim: null };
    const GAP = 3.2, S = 0.44, YS = 0.12, K = 5;
    const pos = (p, lc) => [p[0] * S, lc * GAP + p[1] * S * YS, p[2] * S];
    let dyn = [], dynLabels = [];
    const THREE = v ? v.THREE : null;
    const segs = (arr, color, opacity) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(arr), 3)); const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: v.col(color), transparent: true, opacity })); v.root.add(l); return l; };
    const clearDyn = () => { dyn.forEach((o) => { if (o.parent) o.parent.remove(o); o.traverse && o.traverse((q) => { if (q.geometry) q.geometry.dispose(); }); }); dyn = []; dynLabels.forEach((l) => l.remove()); dynLabels = []; };
    const drawStatic = () => {
      if (!v) return;
      v.clear(); dyn = []; dynLabels = [];
      const { X } = st.D, ix = st.ix, L = ix.L;
      let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
      X.forEach((p) => { x0 = Math.min(x0, p[0] * S); x1 = Math.max(x1, p[0] * S); z0 = Math.min(z0, p[2] * S); z1 = Math.max(z1, p[2] * S); });
      const rgbCl = CL_WARNA.map(cssRgb);
      for (let lc = 0; lc <= L; lc++) {
        const ids = X.map((_, i) => i).filter((i) => ix.level[i] >= lc), xyz = new Float32Array(3 * ids.length), rgb = new Float32Array(3 * ids.length);
        ids.forEach((i, k) => { xyz.set(pos(X[i], lc), 3 * k); rgb.set(rgbCl[i % 6], 3 * k); });
        v.box({ size: [x1 - x0 + 0.8, 0.02, z1 - z0 + 0.8], pos: [(x0 + x1) / 2, lc * GAP - 0.62, (z0 + z1) / 2], color: '--line-2', opacity: 0.1, edgeColor: '--line-2', edgeOpacity: 0.6 });
        v.points(xyz, rgb, { size: lc === 0 ? (st.N > 500 ? 0.07 : 0.09) : 0.13 + 0.03 * lc, opacity: lc === 0 ? 0.85 : 1 });
        const e = [], seen = new Set();
        ids.forEach((i) => ix.nb[i][lc].forEach((j) => { const key = Math.min(i, j) * 100000 + Math.max(i, j); if (seen.has(key)) return; seen.add(key); e.push(...pos(X[i], lc), ...pos(X[j], lc)); }));
        segs(e, '--muted', lc === 0 ? (st.N > 500 ? 0.06 : 0.1) : 0.32);
        v.label(narrow() ? `lapis ${lc}` : `lapis ${lc} · ${ids.length} simpul`, [x1 + 0.5, lc * GAP, z0], { cls: 'plain small' });
      }
      const vert = []; X.forEach((p, i) => { if (ix.level[i] >= 1) vert.push(...pos(p, 0), ...pos(p, ix.level[i])); });
      if (vert.length) segs(vert, '--line-2', 0.28);
      v.fit(new THREE.Box3(new THREE.Vector3(x0 - 0.5, -0.8, z0 - 0.5), new THREE.Vector3(x1 + 2.2, L * GAP + 0.6, z1 + 0.5)), 0.95);
    };
    const drawDyn = (upto = Infinity) => {
      if (!v) return;
      clearDyn();
      const { X, Q } = st.D, q = Q[st.q], res = st.res, L = st.ix.L;
      for (let lc = 0; lc <= L; lc++) dyn.push(v.sphere({ r: 0.1, pos: pos(q, lc), color: '--yellow', tip: `<b>query ${st.q}</b> · lapis ${lc}` }));
      dyn.push(v.line([pos(q, 0), pos(q, L)], { color: '--yellow', opacity: 0.6, dashed: true, dash: 0.15, gap: 0.1 }));
      let cnt = 0;
      res.trace.forEach(([lc, t], li) => {
        const path = (lc === 0 ? t.slice(0, 8) : t).filter(() => cnt++ < upto);
        if (path.length > 1) dyn.push(v.tube(path.map((i) => pos(X[i], lc)), { radius: 0.035, color: '--accent' }));
        path.forEach((i, k) => dyn.push(v.sphere({ r: k === 0 ? 0.1 : 0.07, pos: pos(X[i], lc), color: '--accent', tip: `<b>simpul ${i}</b> · lapis ${lc} · langkah ${k + 1}` })));
        if (li < res.trace.length - 1 && cnt <= upto) { const nx = res.trace[li + 1][1][0]; dyn.push(v.line([pos(X[nx], lc), pos(X[nx], res.trace[li + 1][0])], { color: '--accent', dashed: true, opacity: 0.9, dash: 0.12, gap: 0.08 })); }
      });
      if (upto >= cnt) {
        const bf = VEC.hnsw.brute(X, q, K);
        bf.forEach((i) => dyn.push(v.sphere({ r: 0.12, pos: pos(X[i], 0), color: res.ids.includes(i) ? '--green' : '--red', opacity: 0.85, tip: `<b>tetangga eksak ${i}</b>${res.ids.includes(i) ? ' · ditemukan' : ' · terlewat'}` })));
      }
      const ep = st.ix.ep; dynLabels.push(v.label(`entry ${ep}`, (() => { const p = pos(X[ep], L); return [p[0], p[1] + 0.45, p[2]]; })(), { cls: 'small' }));
    };
    const search = () => {
      const { X, Q } = st.D;
      st.res = st.ix.search(Q[st.q], { k: K, ef: st.ef });
      st.sweep = M28.hnswSweep(st.ix, X, Q, K, st.ef);
      drawDyn();
      const bf = VEC.hnsw.brute(X, Q[st.q], K), rec = st.res.ids.filter((x) => bf.includes(x)).length / K, hist = {};
      st.ix.level.forEach((l) => { hist[l] = (hist[l] || 0) + 1; });
      r('out').innerHTML = stat(`${st.res.visited} / ${ni(st.N)}`, `simpul dikunjungi (${nf((100 * st.res.visited) / st.N, 1)}%)`, 'acc') + stat(nf(rec, 2), `recall@5 query ${st.q}`, 'cyan') + stat(nf(st.sweep.recall, 2), 'recall@5 rata-rata 20 query') + stat(nf(st.sweep.visited, 1), 'dikunjungi rata-rata') + stat(`L = ${st.ix.L}`, `lapis maks · entry ${st.ix.ep}`) + stat(`${ni(st.buildMs)} ms`, 'waktu bangun graf');
      const geq = (k) => st.ix.level.filter((l) => l >= k).length;
      r('info').innerHTML = `<h4>Jejak query ${st.q}</h4><table class="m28-nb">${st.res.trace.map(([lc, t]) => `<tr><td style="white-space:nowrap">lapis ${lc}</td><td class="t m28-codes">${t.slice(0, 8).join(' → ')}${t.length > 8 ? ' …' : ''}</td></tr>`).join('')}</table>` +
        `<p class="small mb0" style="margin-top:6px">Lapis ≥ k, terukur vs harapan N·M⁻ᵏ: ${[1, 2, 3].filter((k) => k <= Math.max(1, st.ix.L)).map((k) => `≥${k}: ${geq(k)} vs ${nfx(st.N * st.M ** -k, 1)}`).join(' · ')}</p><p class="small muted mb0">Hijau = tetangga eksak yang ditemukan, merah = terlewat.</p>`;
    };
    const rebuild = () => {
      st.N = +segVal(c('N')); st.M = +c('M').value; st.efc = +c('efc').value; st.sel = segVal(c('sel'));
      if (st.anim) { clearInterval(st.anim); st.anim = null; }
      st.D = M28.data3d(st.N, 20);
      const t0 = performance.now(); st.ix = VEC.hnsw.build(st.D.X, { M: st.M, efConstruction: st.efc, seed: 7, select: st.sel }); st.buildMs = performance.now() - t0;
      drawStatic(); search();
    };
    const reSearch = () => { st.ef = +c('ef').value; st.q = +c('q').value; if (st.anim) { clearInterval(st.anim); st.anim = null; } search(); };
    c('anim').addEventListener('click', () => {
      if (st.anim) clearInterval(st.anim);
      const total = st.res.trace.reduce((a, [lc, t]) => a + (lc === 0 ? Math.min(8, t.length) : t.length), 0); let t = 0;
      drawDyn(0);
      st.anim = setInterval(() => { if (!host.isConnected) return; const rect = host.getBoundingClientRect(); if (rect.bottom < 0 || rect.top > innerHeight) return; t++; drawDyn(t); if (t > total) { clearInterval(st.anim); st.anim = null; } }, reduced() ? 40 : 260);
    });
    const deb = VAI.debounce(rebuild, 120), debS = VAI.debounce(reSearch, 30);
    el.addEventListener('input', (e) => { if (e.target === c('ef') || e.target === c('q')) debS(); else if (e.target === c('M') || e.target === c('efc')) deb(); });
    el.addEventListener('change', (e) => { if (e.target === c('N') || e.target === c('sel')) rebuild(); });
    window.addEventListener('vai:theme', () => { if (st.ix) { drawStatic(); drawDyn(); } });
    rebuild();
  });
  ROWS.push(() => {
    const out = [], { X, Q } = M28.data3d(300, 20), ix = VEC.hnsw.build(X, { M: 4, efConstruction: 32, seed: 7 }), hist = {};
    ix.level.forEach((l) => { hist[l] = (hist[l] || 0) + 1; });
    out.push(row('lab-hnsw-3d', 'titik 0 x = 4,758367 (data3d seed 2028)', X[0][0], 4.758367, 1e-6));
    out.push(row('lab-hnsw-3d', 'histogram lapis {0: 217, 1: 59, 2: 18, 3: 6}', JSON.stringify(hist) === '{"0":217,"1":59,"2":18,"3":6}' ? 1 : 0, 1, 0));
    out.push(row('lab-hnsw-3d', 'entry 101, L = 3', ix.ep * 10 + ix.L, 1013, 0));
    out.push(row('lab-hnsw-3d', 'tetangga lapis 0 titik 0 = [150, 48, 90, 12, 156, 180, 252, 258]', ix.nb[0][0].join(',') === '150,48,90,12,156,180,252,258' ? 1 : 0, 1, 0));
    const s = ix.search(Q[0], { k: 5, ef: 16 });
    out.push(row('lab-hnsw-3d', 'query 0, ef 16: top-5 [24, 168, 54, 42, 132]', s.ids.join(',') === '24,168,54,42,132' ? 1 : 0, 1, 0), row('lab-hnsw-3d', 'query 0: dikunjungi 57', s.visited, 57, 0));
    out.push(row('lab-hnsw-3d', 'jejak lapis 3 = [101, 109, 103]', s.trace[0][0] === 3 && s.trace[0][1].join(',') === '101,109,103' ? 1 : 0, 1, 0));
    const hh = M28.hnswSweep(ix, X, Q, 5, 16);
    out.push(row('lab-hnsw-3d', 'heuristik M 4 ef 16: recall@5 rata-rata 1,00', hh.recall, 1, 1e-9), row('lab-hnsw-3d', 'heuristik M 4 ef 16: dikunjungi rata-rata 55,8', hh.visited, 55.8, 0.05));
    out.push(row('lab-hnsw-3d', 'sederhana M 4 ef 16: recall@5 0,66', M28.hnswSweep(VEC.hnsw.build(X, { M: 4, efConstruction: 32, seed: 7, select: 'simple' }), X, Q, 5, 16).recall, 0.66, 1e-9));
    out.push(row('lab-hnsw-3d', 'heuristik M 2 ef 1: recall@5 0,86', M28.hnswSweep(VEC.hnsw.build(X, { M: 2, efConstruction: 32, seed: 7 }), X, Q, 5, 1).recall, 0.86, 1e-9));
    return out;
  });

  /* =====================================================================
     LAB 28.5 — Product quantization pada 300 vektor paragraf nyata: codebook k-means di browser, ADC, recall@10
     ===================================================================== */
  /* K = 256: praterhitung riset R28 (uji_pq), sengaja tidak dilatih di browser karena 300 titik untuk 256 centroid menghafal */
  const PQ_K256 = [[8, 0.885], [16, 0.8967], [32, 0.9067], [48, 0.9133], [96, 0.9233]];
  let PQD = null;
  const pqData = () => { if (PQD) return PQD; const D = kor(), Xp = { data: Float64Array.from(D.P.E), n: 300, d: 768 }, Xq = { data: Float64Array.from(D.Q.E), n: 60, d: 768 }; const exact = Array.from({ length: 60 }, (_, i) => topk(dots(Xp.data, 300, 768, Xq.data.subarray(i * 768, (i + 1) * 768)), 10)); PQD = { Xp, Xq, exact }; return PQD; };
  /** evaluasi PQ terlatih: galat rekonstruksi rata-rata dan recall@10 ADC terhadap pencarian eksak (60 pertanyaan) */
  M28.pqEval = (pq) => { const { Xp, Xq, exact } = pqData(), codes = VEC.pq.encode(pq, Xp), err = VEC.pq.error(pq, Xp, codes); let rec = 0; const tops = []; for (let i = 0; i < 60; i++) { const got = VEC.pq.search(pq, codes, Xq.data.subarray(i * 768, (i + 1) * 768), 10).map((e) => e.i); tops.push(got); rec += got.filter((x) => exact[i].includes(x)).length / 10; } return { codes, err, recall: rec / 60, tops }; };
  VAI.lab('lab-pq', (el) => {
    const { c, r } = kit(el), D = kor(), hist = new Map(); let st = { m: 16, K: 16, q: 0, pq: null, ev: null, ms: 0 }, job = null, busy = '';
    const qsel = c('q'); qsel.innerHTML = D.A.pertanyaan.map((q, i) => `<option value="${i}">${q.id} · ${esc(cut(q.teks, 60))}</option>`).join(''); qsel.value = '0';
    const band = Plot.mount(r('band'), ({ ctx, w, h, theme: th }) => {
      const { exact } = pqData(), top1 = exact[st.q][0];
      Plot.text(ctx, fitStr(ctx, `Paragraf ${D.A.paragraf_id[top1]} (top-1 eksak untuk ${D.A.pertanyaan[st.q].id}): 768 dimensi → ${st.m} subruang × ${768 / st.m}`, w - 16, `650 12px ${th.font}`), 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const x0 = 8, x1 = w - 8, bw = (x1 - x0) / st.m;
      for (let j = 0; j < st.m; j++) { ctx.fillStyle = j % 2 ? th.violet : th.cyan; ctx.globalAlpha = 0.35; ctx.fillRect(x0 + j * bw, 28, bw - (bw > 4 ? 1 : 0), 26); ctx.globalAlpha = 1; }
      if (busy || !st.ev) { Plot.text(ctx, busy || 'melatih…', w / 2, 46, { theme: th, size: 12, align: 'center', color: th.ink }); return; }
      const codes = st.ev.codes.subarray(top1 * st.m, (top1 + 1) * st.m);
      if (bw >= 18) for (let j = 0; j < st.m; j++) Plot.text(ctx, String(codes[j]), x0 + j * bw + bw / 2, 46, { theme: th, size: 11, align: 'center', mono: true, color: th.ink });
      const txt = `kode = [${Array.from(codes).join(', ')}] → ${nfx(st.pq.bytesPerVector, 1)} byte (float32: 3.072 byte)`;
      Plot.text(ctx, fitStr(ctx, txt, w - 16, `500 11.5px ${th.mono}`), 8, 74, { theme: th, size: 11.5, mono: true, color: th.ink2 });
      // galat per vektor paragraf ini
      const xh = VEC.pq.decode(st.pq, codes), xo = pqData().Xp.data.subarray(top1 * 768, (top1 + 1) * 768); let e = 0; for (let t = 0; t < 768; t++) e += (xo[t] - xh.data[t]) ** 2;
      Plot.text(ctx, `‖x − x̂‖² paragraf ini = ${nf(e, 4)} (rata-rata korpus ${nf(st.ev.err, 4)})`, 8, 94, { theme: th, size: 11.5, color: th.muted });
    }, { height: 104 });
    const sc = Plot.mount(r('scatter'), ({ ctx, w, h, theme: th }) => {
      const a = Plot.area(w, h, { l: 50, r: 16, t: 34, b: 40 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [2, 128], y: [0.3, 1], xlog: true, xticks: [2, 4, 8, 16, 32, 64, 128], xfmt: (v) => String(v), xlabel: 'byte per vektor (skala log)', ylabel: 'recall@10', theme: th });
      Plot.legend(ctx, [{ label: 'K 4', color: th.green, mark: 'dot' }, { label: 'K 16', color: th.cyan, mark: 'dot' }, { label: 'K 64', color: th.violet, mark: 'dot' }, { label: 'K 256 (riset, menghafal)', color: th.muted, mark: 'dot' }], a.x0 + 4, 16, th);
      PQ_K256.forEach(([m, rc]) => { ctx.beginPath(); ctx.arc(sx(m), sy(rc), 4.5, 0, 6.2832); ctx.strokeStyle = th.muted; ctx.lineWidth = 1.5; ctx.stroke(); });
      hist.forEach((hv) => { const col = hv.K === 4 ? th.green : hv.K === 16 ? th.cyan : th.violet; Plot.dot(ctx, sx(hv.bytes), sy(hv.recall), 4.5, col); if (w > 440) Plot.text(ctx, `${hv.m}×${hv.K}`, sx(hv.bytes) + 11, sy(hv.recall) + 4, { theme: th, size: 10.5, color: th.ink2 }); });
      if (st.ev) { ctx.beginPath(); ctx.arc(sx(st.pq.bytesPerVector), sy(st.ev.recall), 8, 0, 6.2832); ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.stroke(); }
    }, { height: 270 });
    const read = () => {
      if (!st.ev) { r('out').innerHTML = stat(busy || 'melatih…', 'status', 'acc'); return; }
      const by = st.pq.bytesPerVector;
      r('out').innerHTML = stat(`${nfx(by, 1)} B`, 'byte per vektor', 'acc') + stat(`${nfx(3072 / by, 1)}×`, 'kompresi vs float32') + stat(nf(st.ev.err, 4), 'galat rekonstruksi rata-rata', 'cyan') + stat(nf(st.ev.recall, 3), 'recall@10 (60 pertanyaan)', 'acc') + stat(`${nfx(by, 1)} MB`, 'memori kode 1 juta vektor') + stat(`${ni(st.ms)} ms`, `waktu latih ${st.m} codebook`);
      const { exact } = pqData(), ex = exact[st.q], got = st.ev.tops[st.q], id = (i) => D.A.paragraf_id[i];
      r('info').innerHTML = `<h4>${esc(D.A.pertanyaan[st.q].id)}: top-10 eksak vs PQ</h4><table class="m28-nb"><tr><td>#</td><td>eksak</td><td>PQ (ADC)</td></tr>${ex.map((e, k) => `<tr><td>${k + 1}</td><td class="m28-codes">${id(e)}</td><td class="m28-codes" style="color:${ex.includes(got[k]) ? 'var(--green)' : 'var(--red)'}">${id(got[k])}</td></tr>`).join('')}</table><p class="small mb0">Hijau = juga ada di top-10 eksak. Irisan query ini: ${got.filter((x) => ex.includes(x)).length}/10.</p>`;
    };
    const redraw = () => { band.redraw(); sc.redraw(); read(); };
    const train = () => {
      st.m = +c('m').value; st.K = +segVal(c('K')); st.q = +qsel.value;
      if (job) job.cancel();
      const key = st.m + 'x' + st.K;
      if (hist.has(key)) { const hv = hist.get(key); st.pq = hv.pq; st.ev = hv.ev; st.ms = hv.ms; busy = ''; redraw(); return; }
      const { Xp } = pqData(), m = st.m, Kc = st.K, dsub = 768 / m, books = []; let j = 0, cancelled = false; const t0 = performance.now();
      st.ev = null; busy = `melatih codebook 0/${m}…`; redraw();
      job = { cancel() { cancelled = true; } };
      const tick = () => {
        if (cancelled) return;
        const ts = performance.now();
        while (j < m && performance.now() - ts < 24) { const sub = new Float64Array(300 * dsub); for (let i = 0; i < 300; i++) for (let t = 0; t < dsub; t++) sub[i * dsub + t] = Xp.data[i * 768 + j * dsub + t]; books.push(VEC.kmeans({ data: sub, n: 300, d: dsub }, Kc, { iters: 25 }).C.data); j++; }
        if (j < m) { busy = `melatih codebook ${j}/${m}…`; band.redraw(); read(); requestAnimationFrame(tick); return; }
        const pq = { m, K: Kc, d: 768, dsub, codebooks: books, bytesPerVector: (m * Math.log2(Kc)) / 8 }, ev = M28.pqEval(pq), ms = performance.now() - t0;
        hist.set(key, { m, K: Kc, bytes: pq.bytesPerVector, recall: ev.recall, pq, ev, ms });
        st.pq = pq; st.ev = ev; st.ms = ms; busy = ''; job = null; redraw();
      };
      requestAnimationFrame(tick);
    };
    el.addEventListener('change', (e) => { if (e.target === qsel) { st.q = +qsel.value; redraw(); } else train(); });
    train();
  });
  ROWS.push(() => {
    const out = [], want = [[8, 16, 0.1404, 0.472], [16, 16, 0.1354, 0.538], [96, 16, 0.0889, 0.712], [8, 64, 0.0973, 0.625]];
    for (const [m, K, e, rc] of want) {
      const pq = VEC.pq.train(pqData().Xp, { m, K }), ev = M28.pqEval(pq);
      out.push(row('lab-pq', `m ${m}, K ${K}: galat ${nf(e, 4)} (±0,003)`, ev.err, e, 0.003), row('lab-pq', `m ${m}, K ${K}: recall@10 ${nf(rc, 3)} (±0,02)`, ev.recall, rc, 0.02));
      if (m === 8 && K === 16) out.push(row('lab-pq', 'kode paragraf 0 = [0×8], paragraf 1 = [0,0,0,0,14,0,0,0]', Array.from(ev.codes.slice(0, 16)).join(',') === '0,0,0,0,0,0,0,0,0,0,0,0,14,0,0,0' ? 1 : 0, 1, 0), row('lab-pq', 'byte per vektor m 8, K 16 = 4', pq.bytesPerVector, 4, 0));
    }
    return out;
  });

  /* =====================================================================
     LAB 28.6 — Hybrid: BM25 (dihitung langsung, TXT.bm25 = bm25s lucene) + dense (embedding praterhitung) + RRF
     ===================================================================== */
  let HYB = null;
  const hyb = () => {
    if (HYB) return HYB;
    const D = kor(), bm = TXT.bm25(D.par), qs = D.A.pertanyaan.map((q, i) => ({ id: q.id, teks: q.teks, tipe: q.tipe, rel: D.rel[i], vec: rowOf(D.Q, i), jawaban: q.jawaban }))
      .concat(D.A.query_kata_kunci.map((q, i) => ({ id: q.id, teks: q.query, tipe: 'kata kunci', rel: [D.pid.get(q.relevan)], vec: rowOf(D.KQ, i) })));
    HYB = { D, bm, qs };
    return HYB;
  };
  /** daftar BM25 (skor > 0, maks 100), dense (100 teratas), dan RRF (k) untuk query ke-qi; seri → indeks kecil */
  M28.hybridLists = (qi, k = 60) => {
    const { D, bm, qs } = hyb(), q = qs[qi], sb = bm.scores(q.teks), b = [];
    for (let i = 0; i < sb.length; i++) if (sb[i] > 0) b.push(i);
    b.sort((x, y) => sb[y] - sb[x] || x - y);
    const sd = dots(D.P.E, 300, 768, q.vec), d = topk(sd, 100), f = TXT.rrf([b.slice(0, 100), d], k).slice(0, 100);
    return { bm: b.slice(0, 100), sb, dense: d, sd, rrf: f.map((x) => x.id), rs: new Map(f.map((x) => [x.id, x.score])) };
  };
  const rankIn = (lst, rel) => { for (let i = 0; i < lst.length; i++) if (rel.includes(lst[i])) return i + 1; return null; };
  /** metrik global atas 55 pertanyaan terjawab */
  M28.hybridMetrics = (k = 60) => {
    const { qs } = hyb(), acc = { bm25: [], dense: [], rrf: [] };
    qs.forEach((q, qi) => {
      if (q.tipe === 'kata kunci' || !q.rel.length) return;
      const L = M28.hybridLists(qi, k);
      for (const [nm, lst] of [['bm25', L.bm], ['dense', L.dense], ['rrf', L.rrf]]) {
        const R = new Set(q.rel); let dcg = 0; lst.slice(0, 10).forEach((d, i) => { if (R.has(d)) dcg += 1 / Math.log2(i + 2); });
        let idcg = 0; for (let i = 0; i < Math.min(R.size, 10); i++) idcg += 1 / Math.log2(i + 2);
        const rk = rankIn(lst.slice(0, 10), q.rel);
        acc[nm].push({ ndcg: dcg / idcg, mrr: rk ? 1 / rk : 0, r5: lst.slice(0, 5).filter((x) => R.has(x)).length / R.size });
      }
    });
    const avg = (a, f) => a.reduce((s, x) => s + x[f], 0) / a.length;
    return Object.fromEntries(Object.entries(acc).map(([nm, a]) => [nm, { mrr: avg(a, 'mrr'), ndcg: avg(a, 'ndcg'), r5: avg(a, 'r5'), n: a.length }]));
  };
  VAI.lab('lab-hybrid-rrf', (el) => {
    const { c, r } = kit(el), H = hyb(), D = H.D, qsel = c('q'); let met = null;
    const grp = [['kata kunci', 'Kata kunci (kode, nama, angka)'], ['leksikal', 'Leksikal'], ['semantik', 'Semantik'], ['campuran', 'Campuran'], ['tidak-ada', 'Tak terjawab (sengaja tidak ada di korpus)']];
    qsel.innerHTML = grp.map(([t, lab]) => `<optgroup label="${lab}">${H.qs.map((q, i) => (q.tipe === t ? `<option value="${i}">${q.id} · ${esc(cut(q.teks, 64))}</option>` : '')).join('')}</optgroup>`).join('');
    qsel.value = String(H.qs.findIndex((q) => q.id === 'k09'));
    const hl = (text, toks) => { const set = new Set(toks); return esc(text).replace(/[\p{L}\p{N}_]+/gu, (w) => (w.length >= 2 && set.has(w.toLowerCase()) ? `<mark>${w}</mark>` : w)); };
    /** potongan teks mulai sedikit sebelum kata query pertama yang cocok, supaya sorotan terlihat walau baris dipotong */
    const snip = (text, toks) => { const set = new Set(toks), re = /[\p{L}\p{N}_]+/gu; let m; while ((m = re.exec(text))) { if (m[0].length >= 2 && set.has(m[0].toLowerCase())) { const st0 = Math.max(0, m.index - 24), sp = text.lastIndexOf(' ', st0); const from = st0 === 0 ? 0 : sp + 1; return (from > 0 ? '… ' : '') + text.slice(from); } } return text; };
    const mp = Plot.mount(r('metrik'), ({ ctx, w, h, theme: th }) => {
      if (!met) return;
      const groups = [['MRR@10', 'mrr'], ['nDCG@10', 'ndcg'], ['recall@5', 'r5']], cols = [th.yellow, th.cyan, th.accent], names = ['BM25', 'dense', 'RRF'];
      Plot.text(ctx, fitStr(ctx, `Metrik global, 55 pertanyaan terjawab (RRF k = ${c('k').value})`, w - 16, `650 12px ${th.font}`), 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      Plot.legend(ctx, names.map((nm, i) => ({ label: nm, color: cols[i], mark: 'box' })), 8, 34, th);
      const a = { x0: 40, x1: w - 8, y0: 46, y1: h - 22 }, gw = (a.x1 - a.x0) / 3, bw = Math.min(34, gw / 4.2), y = (v) => a.y1 - ((v - 0.6) / 0.4) * (a.y1 - a.y0);
      [0.6, 0.8, 1].forEach((t) => { ctx.strokeStyle = th.line; ctx.beginPath(); ctx.moveTo(a.x0, y(t)); ctx.lineTo(a.x1, y(t)); ctx.stroke(); Plot.text(ctx, nfx(t, 1), a.x0 - 6, y(t) + 4, { theme: th, size: 10.5, align: 'right', mono: true }); });
      groups.forEach(([lab, f], g) => {
        const gx = a.x0 + g * gw + gw / 2;
        ['bm25', 'dense', 'rrf'].forEach((nm, k) => { const v = met[nm][f], x = gx + (k - 1.5) * bw * 1.15; ctx.fillStyle = cols[k]; ctx.globalAlpha = 0.85; ctx.fillRect(x, y(v), bw, a.y1 - y(v)); ctx.globalAlpha = 1; if (gw > 120) Plot.text(ctx, nf(v, 3), x + bw / 2, y(v) - 4, { theme: th, size: 10, align: 'center', mono: true }); });
        Plot.text(ctx, lab, gx, a.y1 + 15, { theme: th, size: 11.5, align: 'center', color: th.ink2 });
      });
    }, { height: 200 });
    const render = () => {
      const qi = +qsel.value, k = +c('k').value, q = H.qs[qi], L = M28.hybridLists(qi, k), toks = TXT.words(q.teks);
      r('qtext').innerHTML = `<b>${q.id}</b> (${q.tipe}): ${esc(q.teks)} <span class="muted small">· token BM25: ${toks.map(esc).join(', ') || '—'}</span>`;
      const col = (title, lst, score, isBm) => `<div class="m28-col"><h4>${title}</h4><ol>${lst.slice(0, 10).map((p, i) => `<li class="${q.rel.includes(p) ? 'rel' : ''}"><span class="rk">${i + 1}</span><b class="m28-codes">${D.A.paragraf_id[p]}</b><span class="sc">${score(p)}</span><span class="tx" title="${esc(D.par[p])}">${isBm ? hl(snip(D.par[p], toks), toks) : esc(D.par[p])}</span></li>`).join('') || '<li>tidak ada dokumen dengan token yang cocok</li>'}</ol></div>`;
      r('cols').innerHTML = col('BM25 (leksikal)', L.bm, (p) => nf(L.sb[p], 3), true) + col('Dense (cosine)', L.dense, (p) => nf(L.sd[p], 4), false) + col(`RRF (k = ${k})`, L.rrf, (p) => nf(L.rs.get(p), 5), false);
      met = M28.hybridMetrics(k); mp.redraw();
      const rk = (lst) => { const v = rankIn(lst, q.rel); return v ? '#' + v : '> 100'; };
      if (q.rel.length) r('out').innerHTML = stat(rk(L.bm), 'peringkat relevan · BM25', '') + stat(rk(L.dense), 'peringkat relevan · dense', 'cyan') + stat(rk(L.rrf), 'peringkat relevan · RRF', 'acc') + stat(nf(met.rrf.mrr, 4), `MRR@10 global RRF (k = ${k})`, 'acc');
      else r('out').innerHTML = stat(nf(L.sd[L.dense[0]], 4), 'cosine top-1 dense', 'acc') + stat('0,9282', 'rata-rata top-1 pertanyaan terjawab') + stat('0,8512', 'minimum top-1 pertanyaan terjawab');
      r('info').innerHTML = q.rel.length ? `<p class="small mb0">Paragraf relevan: <b class="m28-codes">${q.rel.map((p) => D.A.paragraf_id[p]).join(', ')}</b>${q.jawaban ? `<br>Jawaban acuan: ${esc(q.jawaban)}` : ''}</p><p class="small muted mb0">Metrik global (55 pertanyaan): MRR@10 BM25 ${nf(met.bm25.mrr, 4)} · dense ${nf(met.dense.mrr, 4)} · RRF ${nf(met.rrf.mrr, 4)}.</p>`
        : `<p class="small mb0" style="color:var(--red)">Pertanyaan ini sengaja tidak punya jawaban di korpus. Retrieval tetap mengembalikan sesuatu: cosine top-1 ${nf(L.sd[L.dense[0]], 4)}, setara pertanyaan yang terjawab. Ambang cosine tidak bisa mendeteksi "jawaban tidak ada".</p>`;
    };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('k')) render(); }, 40));
    el.addEventListener('change', (e) => { if (e.target === qsel) render(); });
    render();
  });
  ROWS.push(() => {
    const out = [], H = hyb(), qi = (id) => H.qs.findIndex((q) => q.id === id), rk = (id) => { const L = M28.hybridLists(qi(id)), rel = H.qs[qi(id)].rel; return [rankIn(L.bm, rel), rankIn(L.dense, rel), rankIn(L.rrf, rel)].join('/'); };
    out.push(row('lab-hybrid-rrf', 'q04 peringkat BM25/dense/RRF = 1/3/1', rk('q04') === '1/3/1' ? 1 : 0, 1, 0), row('lab-hybrid-rrf', 'q16 = 12/1/1', rk('q16') === '12/1/1' ? 1 : 0, 1, 0), row('lab-hybrid-rrf', 'q27 = 8/1/1', rk('q27') === '8/1/1' ? 1 : 0, 1, 0), row('lab-hybrid-rrf', 'q52 = 20/13/10', rk('q52') === '20/13/10' ? 1 : 0, 1, 0));
    out.push(row('lab-hybrid-rrf', 'k09 = 1/23/1 (int8; float32 riset: dense 24)', rk('k09') === '1/23/1' ? 1 : 0, 1, 0), row('lab-hybrid-rrf', 'k04 = 1/4/2', rk('k04') === '1/4/2' ? 1 : 0, 1, 0));
    const m = M28.hybridMetrics(60);
    out.push(row('lab-hybrid-rrf', 'MRR@10 BM25 0,7071', m.bm25.mrr, 0.7071, 1e-4), row('lab-hybrid-rrf', 'MRR@10 dense 0,8394', m.dense.mrr, 0.8394, 1e-4), row('lab-hybrid-rrf', 'MRR@10 RRF 0,8806', m.rrf.mrr, 0.8806, 1e-4));
    out.push(row('lab-hybrid-rrf', 'nDCG@10 RRF 0,9002', m.rrf.ndcg, 0.9002, 1e-4), row('lab-hybrid-rrf', 'recall@5 BM25 / dense / RRF 0,8864 / 0,9227 / 0,9500', m.bm25.r5 + m.dense.r5 + m.rrf.r5, 0.8864 + 0.9227 + 0.95, 3e-4));
    out.push(row('lab-hybrid-rrf', 'BM25 tiga dokumen D1 = 0,401835 (TXT.bm25 = bm25s)', TXT.bm25(['Kucing hitam tidur di atas kasur.', 'Anjing dan kucing bermain di taman kota.', 'Harga kasur baru di toko itu sangat mahal.']).scores('kucing kasur')[0], 0.401835, 5e-7));
    return out;
  });

  M28.selftest = () => ROWS.flatMap((f) => { try { return f(); } catch (e) { return [{ lab: '?', name: 'error: ' + e.message, got: NaN, exp: 0, tol: 0, pass: false }]; } });
})();
