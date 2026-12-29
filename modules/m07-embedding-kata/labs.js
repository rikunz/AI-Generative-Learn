/* =========================================================================
   M07 — Word Embedding Klasik & Geometri Ruang Vektor: hero + 7 lab + selftest.
   Data nyata: VAI.assets['wordvec-en'] (GloVe 6B, PDDL) dan ['wordvec-id'] (fastText cc.id.300, CC BY-SA 3.0),
   dibuka dengan VEC.unpack. Bahasa Mini: TXT.mini. Training live: VEC.sgns (port persis acuan R07).
   Inti hitungan diekspos di VAI.m07.core agar bisa diuji tanpa DOM (selftest + verifikasi Node builder).
   ========================================================================= */
(function () {
  'use strict';
  const VAI = (window.VAI = window.VAI || {});
  const M = (VAI.m07 = VAI.m07 || {});

  /* ---------------- util ---------------- */
  const nf = (v, d = 3) => (Number.isFinite(+v) ? Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–');
  const ni = (v) => Number(v).toLocaleString('id-ID');
  const pct = (v, d = 1) => nf(v * 100, d) + '%';
  const sgn = (v, d = 3) => (v > 0 ? '+' : v < 0 ? '−' : '') + nf(Math.abs(v), d);
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const cssv = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const hexRgb = (h) => { h = String(h || '#888888').trim(); if (h[0] === '#') { if (h.length === 4) h = '#' + h[1] + h[1] + h[2] + h[2] + h[3] + h[3]; const n = parseInt(h.slice(1, 7), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; } const m = h.match(/\d+/g); return m ? m.slice(0, 3).map(Number) : [136, 136, 136]; };
  const cmpStr = (a, b) => (a < b ? -1 : a > b ? 1 : 0); // urutan code point, sama dengan sort() Python
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const seg = (el) => (el ? el.dataset.value : null);
  const setSeg = (el, v) => { if (!el) return; el.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === v; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); el.dataset.value = v; };
  const narrowW = (w) => w < 520;

  /* label 2D tanpa tumpang tindih: item {x, y, text, prio, color, size, weight}; yang tidak muat dilewati */
  const placeLabels = (ctx, items, W, H, theme, o = {}) => {
    const boxes = (o.avoid || []).slice(), out = [];
    items.slice().sort((a, b) => (b.prio || 0) - (a.prio || 0)).forEach((it) => {
      const size = it.size || 11; ctx.font = `${it.weight || 500} ${size}px ${o.mono === false ? theme.font : theme.mono}`;
      const w = ctx.measureText(it.text).width, h = size + 3;
      const cands = [[6, -5], [6, size + 4], [-w - 6, -5], [-w - 6, size + 4], [-w / 2, -9], [-w / 2, size + 9]];
      for (const [dx, dy] of cands) {
        const b = { x: it.x + dx - 1, y: it.y + dy - size, w: w + 2, h };
        if (b.x < 1 || b.x + b.w > W - 1 || b.y < 1 || b.y + b.h > H - 1) continue;
        if (boxes.some((q) => !(b.x + b.w < q.x || q.x + q.w < b.x || b.y + b.h < q.y || q.y + q.h < b.y))) continue;
        boxes.push(b); out.push(it);
        ctx.lineJoin = 'round'; ctx.strokeStyle = theme.bg; ctx.lineWidth = 3; ctx.globalAlpha = 0.85; ctx.strokeText(it.text, it.x + dx, it.y + dy); ctx.globalAlpha = 1; ctx.fillStyle = it.color || theme.ink2; ctx.fillText(it.text, it.x + dx, it.y + dy);
        break;
      }
    });
    return out;
  };

  /* ---------------- data aset ---------------- */
  const TAB = {};
  const table = (lang) => {
    if (TAB[lang]) return TAB[lang];
    const a = VAI.assets && VAI.assets['wordvec-' + lang];
    if (!a) throw new Error('aset wordvec-' + lang + ' tidak dimuat');
    const T = VEC.unpack(a);
    T.asset = a; T.lang = lang;
    return (TAB[lang] = T);
  };
  const CAT_LABEL = { negara: 'negara', ibukota: 'ibu kota', kota_id: 'kota Indonesia', geografi_id: 'geografi Indonesia', hewan: 'hewan', makanan: 'makanan', warna: 'warna', angka: 'angka', bulan: 'bulan', hari: 'hari', keluarga_gender: 'keluarga & gender', profesi: 'profesi', olahraga: 'olahraga', kendaraan: 'kendaraan', tubuh: 'tubuh', emosi: 'emosi', kata_kerja: 'kata kerja', perbandingan: 'perbandingan', teknologi: 'teknologi', polisemi: 'polisemi', imbuhan: 'imbuhan' };
  /* warna kelompok untuk lab 3D */
  const GROUP = [
    ['tempat', ['negara', 'ibukota', 'kota_id', 'geografi_id'], '--k1'], ['hewan', ['hewan'], '--k3'], ['makanan', ['makanan'], '--k4'],
    ['waktu', ['bulan', 'hari'], '--k5'], ['angka', ['angka'], '--k6'], ['warna', ['warna'], '--k11'], ['orang', ['keluarga_gender', 'profesi'], '--k7'],
    ['kategori lain', ['olahraga', 'kendaraan', 'tubuh', 'emosi', 'kata_kerja', 'perbandingan', 'teknologi', 'polisemi', 'imbuhan'], '--k2'],
  ];
  const groupOf = (cat) => (cat ? GROUP.find((g) => g[1].includes(cat)) : null);
  /* warna 11 kategori lab proyeksi */
  const PCOL = { negara: '--k1', ibukota: '--k10', hewan: '--k3', makanan: '--k4', warna: '--k9', angka: '--k6', bulan: '--k5', profesi: '--k7', kendaraan: '--k2', tubuh: '--k11', emosi: '--k12' };
  /* Bahasa Mini: kategori untuk warna dan kemurnian (kata pertama menang: "ikan" = hewan) */
  const BM_CATS = [['nama', 'NAMA', '--k1'], ['hewan', 'HEWAN', '--k3'], ['benda', 'BENDA', '--k8'], ['makanan', 'MAKANAN', '--k4'], ['tempat', 'TEMPAT', '--k10'], ['sifat', 'SIFAT', '--k9'], ['angka', 'ANGKA', '--k6'], ['kerja-transitif', 'VT', '--k2'], ['kerja-intransitif', 'VI', '--k12'], ['suara', 'SUARA', '--k5']];
  let BMCAT = null;
  const bmCat = () => {
    if (BMCAT) return BMCAT;
    const m = {};
    BM_CATS.forEach(([nm, key]) => { const L = key === 'SUARA' ? Object.values(TXT.mini.SUARA) : TXT.mini[key]; L.forEach((w) => { if (!(w in m)) m[w] = nm; }); });
    return (BMCAT = m);
  };
  const BM_COL = Object.fromEntries(BM_CATS.map(([nm, , c]) => [nm, c]));

  /* ---------------- inti: tetangga, analogi ---------------- */
  /** tetangga cosine 100D (kecuali kata itu sendiri) */
  const neighbors = (T, i, k) => VEC.knn(T, i, k, 'cos', { exclude: [i] });
  /** cari kata: persis, lalu tanpa beda huruf besar (varian pertama = paling sering) */
  const lookup = (T, w) => { w = String(w || '').trim(); if (!w) return { i: -1, variants: [] }; const i = T.id(w); const vars = T.find(w); return { i: i >= 0 ? i : vars.length ? vars[0] : -1, variants: vars.map((j) => T.words[j]) }; };
  const editDist = (a, b) => { const m = a.length, n = b.length; if (Math.abs(m - n) > 2) return 9; let prev = Array.from({ length: n + 1 }, (_, j) => j); for (let i = 1; i <= m; i++) { const cur = [i]; for (let j = 1; j <= n; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); prev = cur; } return prev[n]; };
  const suggest = (T, w) => { w = w.toLowerCase(); const out = []; for (let i = 0; i < T.n; i++) { const d = editDist(w, T.words[i].toLowerCase()); if (d <= 2) out.push([d, i]); } return out.sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, 5).map((x) => T.words[x[1]]); };

  /** skor analogi untuk SEMUA kata: a : b :: c : ? → {add, mul} (Float64Array), tanpa pengecualian */
  const analogyScores = (T, ia, ib, ic) => {
    const d = T.d, E = T.E, A = T.unit(ia), B = T.unit(ib), C = T.unit(ic), t = new Float64Array(d);
    for (let j = 0; j < d; j++) t[j] = B[j] - A[j] + C[j];
    const tn = Math.sqrt(dot(t, t)) || 1, add = new Float64Array(T.n), mul = new Float64Array(T.n);
    for (let i = 0; i < T.n; i++) {
      let sa = 0, sb = 0, sc = 0, st = 0; const o = i * d;
      for (let j = 0; j < d; j++) { const e = E[o + j]; sa += e * A[j]; sb += e * B[j]; sc += e * C[j]; st += e * t[j]; }
      add[i] = st / tn; mul[i] = (((sb + 1) / 2) * ((sc + 1) / 2)) / ((sa + 1) / 2 + 0.001);
    }
    return { add, mul, target: t };
  };
  const topIdx = (s, k, ex) => { const o = []; for (let i = 0; i < s.length; i++) if (!ex || !ex.has(i)) o.push(i); o.sort((a, b) => s[b] - s[a] || a - b); return o.slice(0, k); };
  const rankOf = (s, i, ex) => { let r = 1; for (let j = 0; j < s.length; j++) if (j !== i && (!ex || !ex.has(j)) && (s[j] > s[i] || (s[j] === s[i] && j < i))) r++; return r; };
  const analogy = (T, a, b, c, { exclude = true, k = 10, expect = null } = {}) => {
    const ia = lookup(T, a).i, ib = lookup(T, b).i, ic = lookup(T, c).i;
    if (ia < 0 || ib < 0 || ic < 0) return null;
    const S = analogyScores(T, ia, ib, ic), ex = exclude ? new Set([ia, ib, ic]) : null, ie = expect != null ? lookup(T, expect).i : -1;
    const add = topIdx(S.add, k, ex), mul = topIdx(S.mul, k, ex), noex = topIdx(S.add, 3, null);
    const okExp = ie >= 0 && !(exclude && (ie === ia || ie === ib || ie === ic));
    return { ia, ib, ic, ie, S, add, mul, noex, rankAdd: okExp ? rankOf(S.add, ie, ex) : null, rankMul: okExp ? rankOf(S.mul, ie, ex) : null };
  };

  /* ---------------- inti: arah gender ---------------- */
  const PAIRS = {
    en: [['he', 'she'], ['man', 'woman'], ['his', 'her'], ['king', 'queen'], ['father', 'mother'], ['boy', 'girl'], ['brother', 'sister'], ['son', 'daughter'], ['male', 'female'], ['himself', 'herself']],
    id: [['pria', 'wanita'], ['laki-laki', 'perempuan'], ['bapak', 'ibu'], ['putra', 'putri'], ['raja', 'ratu'], ['suami', 'istri'], ['kakek', 'nenek'], ['paman', 'bibi'], ['cowok', 'cewek']],
  };
  const DEFINISIONAL = { en: ['actress', 'waitress', 'maid', 'policeman'], id: ['aktris', 'pramugari'] };
  /** g = normalize(rata-rata selisih pasangan satuan); evr1 = varians komponen pertama selisih terpusat */
  const genderDir = (T, pairs) => {
    const d = T.d, g = new Float64Array(d), C = [];
    pairs.forEach(([m, f]) => { const a = T.unit(m), b = T.unit(f); for (let j = 0; j < d; j++) g[j] += (a[j] - b[j]) / pairs.length; C.push(Array.from(a, (v, j) => v - (a[j] + b[j]) / 2)); C.push(Array.from(b, (v, j) => v - (a[j] + b[j]) / 2)); });
    const p = VEC.pca(C, 1, { center: false });
    return { g: VEC.normalize(g), evr1: p.evr[0] };
  };
  const neutral = (u, g) => { const p = dot(u, g), o = new Float64Array(u.length); for (let j = 0; j < u.length; j++) o[j] = u[j] - p * g[j]; return VEC.normalize(o); };
  const weat6 = (T) => {
    const X = 'john paul mike kevin steve greg jeff bill'.split(' '), Y = 'amy joan lisa sarah diana kate ann donna'.split(' '), A = 'executive management professional corporation salary office business career'.split(' '), B = 'home parents children family cousins marriage wedding relatives'.split(' ');
    if ([...X, ...Y, ...A, ...B].some((w) => T.id(w) < 0)) return null;
    const s = (w) => A.reduce((t, a) => t + dot(T.unit(w), T.unit(a)), 0) / A.length - B.reduce((t, b) => t + dot(T.unit(w), T.unit(b)), 0) / B.length;
    const sx = X.map(s), sy = Y.map(s), all = sx.concat(sy), m = all.reduce((p, q) => p + q, 0) / all.length, sd = Math.sqrt(all.reduce((p, q) => p + (q - m) ** 2, 0) / (all.length - 1));
    return (sx.reduce((p, q) => p + q, 0) / sx.length - sy.reduce((p, q) => p + q, 0) / sy.length) / sd;
  };
  /** analisis bias: skor tiap profesi, tetangga sesama profesi, dan berapa sisi asli tertebak dari 5 tetangga */
  const biasAnalysis = (T, pairs, neut) => {
    const { g, evr1 } = genderDir(T, pairs), prof = T.asset.cat.profesi.slice();
    const U = prof.map((i) => (neut ? neutral(T.unit(i), g) : T.unit(i)));
    const orig = prof.map((i) => dot(T.unit(i), g)), score = U.map((u) => dot(u, g));
    const nbOf = (k) => prof.map((_, j) => j).filter((j) => j !== k).map((j) => [j, dot(U[k], U[j])]).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, 5);
    let ok = 0; prof.forEach((_, k) => { const v = nbOf(k).reduce((s, [j]) => s + Math.sign(orig[j]), 0); if (Math.sign(v) === Math.sign(orig[k])) ok++; });
    const neg = orig.filter((v) => v < 0).length;
    return { g, evr1, prof, U, orig, score, nbOf, recovered: ok, majority: Math.max(neg, prof.length - neg), neg, pos: prof.length - neg };
  };

  /* ---------------- inti: polisemi ---------------- */
  const POLI = {
    id: [
      { w: 'tahu', m: ['mengetahui', 'tempe'], s: ['Saya tidak <b>tahu</b> jawabannya.', 'Ibu menggoreng <b>tahu</b> dan tempe.'], g: ['mengetahui', 'makanan'] },
      { w: 'bisa', m: ['dapat', 'racun'], s: ['Kamu <b>bisa</b> datang besok?', '<b>Bisa</b> ular itu mematikan.'], g: ['dapat (modal)', 'racun'] },
      { w: 'bulan', m: ['minggu', 'matahari'], s: ['Gajian tiap awal <b>bulan</b>.', '<b>Bulan</b> purnama terlihat jelas.'], g: ['penanggalan', 'benda langit'] },
      { w: 'mata', m: ['hidung', 'uang'], s: ['<b>Mata</b>nya merah karena debu.', 'Rupiah adalah <b>mata</b> uang Indonesia.'], g: ['indra', 'mata uang'] },
      { w: 'bunga', m: ['mawar', 'kredit'], s: ['Ia menanam <b>bunga</b> mawar.', '<b>Bunga</b> pinjaman itu 1% per bulan.'], g: ['tanaman', 'bunga bank'] },
      { w: 'kali', m: ['pertama', 'sungai'], s: ['Ini <b>kali</b> pertama saya ke sini.', 'Anak-anak mandi di <b>kali</b>.'], g: ['berapa kali', 'sungai'] },
      { w: 'genting', m: ['gawat', 'atap'], s: ['Situasinya makin <b>genting</b>.', '<b>Genting</b> rumah itu bocor.'], g: ['gawat', 'genteng'] },
      { w: 'bandar', m: ['pelabuhan', 'judi'], s: ['Kapal merapat di <b>bandar</b>.', 'Polisi menangkap <b>bandar</b> judi.'], g: ['pelabuhan', 'bandar judi'] },
      { w: 'minggu', m: ['pekan', 'Sabtu'], s: ['Tugas dikumpulkan dua <b>minggu</b> lagi.', 'Pasar ramai setiap hari <b>Minggu</b>.'], g: ['tujuh hari', 'hari Minggu'] },
    ],
    en: [
      { w: 'bank', m: ['money', 'river'], s: ['She deposited cash at the <b>bank</b>.', 'We sat on the river <b>bank</b>.'], g: ['keuangan', 'tepi sungai'] },
      { w: 'apple', m: ['banana', 'iphone'], s: ['An <b>apple</b> a day.', '<b>Apple</b> released a new phone.'], g: ['buah', 'perusahaan'] },
      { w: 'bass', m: ['guitar', 'fish'], s: ['He plays <b>bass</b> in a band.', 'They caught a large <b>bass</b>.'], g: ['musik', 'ikan'] },
      { w: 'bat', m: ['wicket', 'bird'], s: ['He swung the cricket <b>bat</b>.', 'A <b>bat</b> flew out of the cave.'], g: ['olahraga', 'hewan'] },
      { w: 'spring', m: ['autumn', 'water'], s: ['Flowers bloom in <b>spring</b>.', 'Fresh water from a mountain <b>spring</b>.'], g: ['musim', 'mata air'] },
      { w: 'java', m: ['sumatra', 'javascript'], s: ['<b>Java</b> is the most populous island.', 'The app is written in <b>Java</b>.'], g: ['pulau', 'pemrograman'] },
      { w: 'mouse', m: ['rat', 'keyboard'], s: ['A <b>mouse</b> ran under the table.', 'Click the left <b>mouse</b> button.'], g: ['hewan', 'perangkat'] },
      { w: 'amazon', m: ['rainforest', 'kindle'], s: ['The <b>Amazon</b> river basin.', 'She ordered a book on <b>Amazon</b>.'], g: ['hutan/sungai', 'perusahaan'] },
      { w: 'plant', m: ['flowering', 'factory'], s: ['Water the <b>plant</b> daily.', 'The power <b>plant</b> closed.'], g: ['tumbuhan', 'pabrik'] },
      { w: 'mercury', m: ['cadmium', 'saturn'], s: ['<b>Mercury</b> is a toxic metal.', '<b>Mercury</b> orbits closest to the Sun.'], g: ['unsur', 'planet'] },
      { w: 'seal', m: ['walrus', 'sealed'], s: ['A <b>seal</b> rested on the ice.', 'Break the <b>seal</b> on the envelope.'], g: ['hewan', 'segel'] },
    ],
  };
  const POLI_TH = 0.05;
  /** pola polisemi: x = cos(·, m1) − cos(·, m2); campuran bila kedua sisi ≥ 2 tetangga */
  const polysemy = (T, item, k = 10) => {
    const iw = T.id(item.w), i1 = T.id(item.m[0]), i2 = T.id(item.m[1]);
    if (iw < 0 || i1 < 0 || i2 < 0) return null;
    const u1 = T.unit(i1), u2 = T.unit(i2), xOf = (i) => dot(T.unit(i), u1) - dot(T.unit(i), u2);
    const nb = neighbors(T, iw, k).map((o) => ({ i: o.i, word: o.word, s: o.s, x: xOf(o.i) }));
    const left = nb.filter((o) => o.x > POLI_TH).length, right = nb.filter((o) => o.x < -POLI_TH).length;
    return { iw, i1, i2, nb, left, right, neutral: nb.length - left - right, c1: dot(T.unit(iw), u1), c2: dot(T.unit(iw), u2), xw: xOf(iw), pattern: left >= 2 && right >= 2 ? 'campuran' : 'dominasi' };
  };

  /* ---------------- inti: co-occurrence → PPMI → peta (Bahasa Mini) ---------------- */
  const BMS = {};
  const bmSents = (n) => BMS[n] || (BMS[n] = TXT.mini.corpus(n, 1).map((s) => s.filter((t) => t !== '.' && t !== '</s>')));
  const PPMI_CACHE = new Map();
  const cooc = (n, L, alpha, val, map) => {
    const key = [n, L, alpha, val, map].join('|');
    if (PPMI_CACHE.has(key)) return PPMI_CACHE.get(key);
    const sents = bmSents(n), freq = new Map();
    sents.forEach((s) => s.forEach((t) => freq.set(t, (freq.get(t) || 0) + 1)));
    const vocab = Array.from(freq.keys()).sort((a, b) => freq.get(b) - freq.get(a) || cmpStr(a, b)), V = vocab.length, vid = new Map(vocab.map((w, i) => [w, i]));
    const X = Array.from({ length: V }, () => new Float64Array(V));
    sents.forEach((s) => s.forEach((w, i) => { for (let j = Math.max(0, i - L); j < Math.min(s.length, i + L + 1); j++) if (j !== i) X[vid.get(w)][vid.get(s[j])] += 1; }));
    let N = 0, nnz = 0; const rs = new Float64Array(V), cs = new Float64Array(V);
    for (let i = 0; i < V; i++) for (let j = 0; j < V; j++) { const v = X[i][j]; N += v; rs[i] += v; cs[j] += v; if (v > 0) nnz++; }
    const ca = Array.from(cs, (v) => Math.pow(v, alpha)), caS = ca.reduce((p, q) => p + q, 0);
    const P = X.map((row, i) => Float64Array.from(row, (v, j) => { if (!(v > 0)) return 0; const pmi = Math.log2((v / N) / ((rs[i] / N) * (ca[j] / caS))); return pmi > 0 ? pmi : 0; }));
    const Mx = val === 'raw' ? X : P;
    const Rn = Mx.map((row) => { const nr = Math.sqrt(dot(row, row)) || 1; return Float64Array.from(row, (v) => v / nr); });
    const pc = map === 'lsa' ? VEC.pca(Mx.map((r) => Array.from(r)), 2, { center: false }) : VEC.pca(Rn.map((r) => Array.from(r)), 2);
    const Y = Array.from({ length: V }, (_, i) => [pc.scores.data[2 * i], pc.scores.data[2 * i + 1]]);
    for (let t = 0; t < 2; t++) { let bi = 0; for (let i = 1; i < V; i++) if (Math.abs(Y[i][t]) > Math.abs(Y[bi][t])) bi = i; if (Y[bi][t] < 0) Y.forEach((y) => { y[t] = -y[t]; }); }
    const CAT = bmCat(), kat = vocab.filter((w) => CAT[w]), lab = kat.map((w) => CAT[w]);
    const purMap = VEC.purity(kat.map((w) => Y[vid.get(w)]), lab, 3), purFull = VEC.purity(kat.map((w) => Array.from(Rn[vid.get(w)])), lab, 3);
    const nb = (w, k = 4) => { const i = vid.get(w); return vocab.map((x, j) => [j, j === i ? -9 : dot(Rn[i], Rn[j])]).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, k).map(([j, s]) => ({ word: vocab[j], s })); };
    const res = { vocab, vid, X, P, M: Mx, Rn, N, nnz, rs, cs, ca, caS, Y, purMap, purFull, nb, V };
    PPMI_CACHE.set(key, res);
    return res;
  };
  const PMI5 = { W: ['kucing', 'anjing', 'nasi', 'roti', 'buku'], X: [[8, 1, 0, 0, 4], [7, 2, 0, 1, 4], [0, 9, 0, 3, 1], [0, 8, 0, 5, 1], [0, 0, 10, 6, 6]] };
  const pmi5 = () => { const X = PMI5.X, N = 76, rs = X.map((r) => r.reduce((a, b) => a + b, 0)), cs = X[0].map((_, j) => X.reduce((a, r) => a + r[j], 0)); return X.map((r, i) => r.map((v, j) => (v > 0 ? Math.log2((v * N) / (rs[i] * cs[j])) : -Infinity))); };

  /* ---------------- inti: proyeksi ---------------- */
  const PROJ = {};
  const projData = (lang) => {
    if (PROJ[lang]) return PROJ[lang];
    const T = table(lang), P = T.asset.proj, n = P.idx.length;
    const X = P.idx.map((i) => Array.from(T.unit(i))), lab = P.idx.map((i) => T.catOf[i]), words = P.idx.map((i) => T.words[i]);
    const D0 = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) D0.push(Math.sqrt(Math.max(0, 2 - 2 * dot(X[i], X[j]))));
    const size100 = clusterSizes(X, lab, P.cats);
    return (PROJ[lang] = { T, P, n, X, lab, words, D0, size100 });
  };
  function clusterSizes(Y, lab, cats) {
    const dim = Y[0].length, raw = cats.map((c) => { const ids = []; lab.forEach((l, i) => { if (l === c) ids.push(i); }); const m = new Float64Array(dim); ids.forEach((i) => { for (let j = 0; j < dim; j++) m[j] += Y[i][j] / ids.length; }); return ids.reduce((s, i) => { let q = 0; for (let j = 0; j < dim; j++) q += (Y[i][j] - m[j]) ** 2; return s + Math.sqrt(q); }, 0) / ids.length; });
    const med = raw.slice().sort((a, b) => a - b)[Math.floor(raw.length / 2)];
    return raw.map((v) => v / med);
  }
  const pearson = (x, y) => { const n = x.length; let mx = 0, my = 0; for (let i = 0; i < n; i++) { mx += x[i]; my += y[i]; } mx /= n; my /= n; let sxy = 0, sxx = 0, syy = 0; for (let i = 0; i < n; i++) { const a = x[i] - mx, b = y[i] - my; sxy += a * b; sxx += a * a; syy += b * b; } return sxy / Math.sqrt(sxx * syy); };
  const projMetrics = (pd, Y) => {
    const D = []; for (let i = 0; i < pd.n; i++) for (let j = i + 1; j < pd.n; j++) D.push(Math.hypot(Y[i][0] - Y[j][0], Y[i][1] - Y[j][1]));
    return { trust: VEC.trustworthiness(pd.X, Y, 10), pur: VEC.purity(Y, pd.lab, 5), r: pearson(pd.D0, D), size: clusterSizes(Y, pd.lab, pd.P.cats) };
  };
  const pcaCoords = (pd) => { if (pd.pca) return pd.pca; const p = VEC.pca(pd.X, 2); return (pd.pca = Array.from({ length: pd.n }, (_, i) => [p.scores.data[2 * i], p.scores.data[2 * i + 1]])); };
  const umapCoords = (pd) => pd.umap || (pd.umap = Array.from({ length: pd.n }, (_, i) => [pd.P.umap[2 * i], pd.P.umap[2 * i + 1]]));
  const purity100 = (pd) => { if (pd.pur100 != null) return pd.pur100; let s = 0; for (let i = 0; i < pd.n; i++) { const r = []; for (let j = 0; j < pd.n; j++) if (j !== i) r.push([dot(pd.X[i], pd.X[j]), j]); r.sort((a, b) => b[0] - a[0] || a[1] - b[1]); for (let k = 0; k < 5; k++) if (pd.lab[r[k][1]] === pd.lab[i]) s++; } return (pd.pur100 = s / (5 * pd.n)); };

  M.core = { table, lookup, neighbors, analogy, analogyScores, genderDir, biasAnalysis, weat6, polysemy, POLI, PAIRS, cooc, pmi5, bmCat, projData, projMetrics, pcaCoords, umapCoords, purity100, clusterSizes };
  /* ---------------- selftest: nilai acuan dari riset R07 §7 dan sidecar; bukan dari kode lab ---------------- */
  M.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    const en = table('en'), id = table('id'), list = (T, w, k) => neighbors(T, T.id(w), k).map((o) => o.word).join(',');
    // Lab 1 — 3D
    const ki = en.id('king');
    row('lab-embedding-3d', 'q[0:8] king persis (resep R07)', Array.from(en.q.subarray(ki * 100, ki * 100 + 8)).join(','), '91,86,-14,-11,-1,70,-16,16', 0);
    row('lab-embedding-3d', 'skala s king', en.scale[ki], 0.01519568357616663, 1e-9);
    row('lab-embedding-3d', 'posisi 3D king z1 = 91·s', en.X[ki * 100], 1.3828, 1e-3);
    row('lab-embedding-3d', 'varians 3 komponen EN', en.asset.evr.slice(0, 3).reduce((p, q) => p + q, 0), 0.095, 5e-4);
    row('lab-embedding-3d', 'varians 3 komponen ID (riset 0,1586)', id.asset.evr.slice(0, 3).reduce((p, q) => p + q, 0), 0.1586, 1e-3);
    row('lab-embedding-3d', 'tetangga king', list(en, 'king', 5), 'prince,queen,emperor,throne,lord', 0);
    row('lab-embedding-3d', 'tetangga frog', list(en, 'frog', 5), 'snake,parrot,rabbit,monkey,rodent', 0);
    row('lab-embedding-3d', 'tetangga kucing', list(id, 'kucing', 5), 'anjing,seekor,kelinci,tikus,monyet', 0);
    row('lab-embedding-3d', 'tetangga raja', list(id, 'raja', 5), 'Raja,ratu,penguasa,raja-raja,sultan', 0);
    // Lab 2 — analogi
    const a1 = analogy(en, 'man', 'king', 'woman', { expect: 'queen' });
    row('lab-analogi', 'man:king::woman → queen (skor 0,7142)', a1.S.add[a1.add[0]], 0.7142, 1e-3);
    row('lab-analogi', 'top-3 3CosAdd', a1.add.slice(0, 3).map((i) => en.words[i]).join(','), 'queen,princess,throne', 0);
    row('lab-analogi', 'tanpa pengecualian: top-1 = king', en.words[a1.noex[0]], 'king', 0);
    row('lab-analogi', 'japan:tokyo::germany, peringkat berlin', analogy(en, 'japan', 'tokyo', 'germany', { expect: 'berlin' }).rankAdd, 2, 0);
    row('lab-analogi', 'hot:cold::tall, peringkat short', analogy(en, 'hot', 'cold', 'tall', { expect: 'short' }).rankAdd, 97, 0);
    const a2 = analogy(id, 'pria', 'raja', 'wanita', { expect: 'ratu' });
    row('lab-analogi', 'pria:raja::wanita → ratu (riset 0,7094)', a2.S.add[a2.add[0]], 0.7094, 1e-3);
    const a3 = analogy(id, 'baca', 'membaca', 'tulis');
    row('lab-analogi', 'baca:membaca::tulis → menulis (riset 0,7412)', a3.S.add[a3.add[0]], 0.7412, 1e-3);
    row('lab-analogi', 'Thailand:Bangkok::Malaysia, peringkat Kuala', analogy(id, 'Thailand', 'Bangkok', 'Malaysia', { expect: 'Kuala' }).rankAdd, 36, 0);
    // Lab 3 — PMI/SVD
    const P5 = pmi5();
    row('lab-pmi-svd', 'PMI(kucing, mengejar) tabel 5×5', P5[0][0], 1.6406, 1e-4);
    row('lab-pmi-svd', 'PMI(kucing, makan)', P5[0][1], -1.7744, 1e-4);
    const R1 = cooc(500, 1, 1, 'ppmi', 'pca'), R1l = cooc(500, 1, 1, 'ppmi', 'lsa'), R2 = cooc(500, 2, 1, 'ppmi', 'pca'), R2l = cooc(500, 2, 1, 'ppmi', 'lsa'), R4 = cooc(500, 4, 1, 'ppmi', 'pca');
    row('lab-pmi-svd', 'L = 1: kata, pasangan, sel tak nol', [R1.V, R1.N, R1.nnz].join(','), '76,3894,722', 0);
    row('lab-pmi-svd', 'L = 2: pasangan, sel tak nol', [R2.N, R2.nnz].join(','), '6788,1399', 0);
    row('lab-pmi-svd', 'L = 4: pasangan', R4.N, 9892, 0);
    row('lab-pmi-svd', 'L = 2: tetangga kucing', R2.nb('kucing').map((o) => o.word).join(','), 'anjing,ayam,kambing,ikan', 0);
    row('lab-pmi-svd', 'L = 2: tetangga pasar', R2.nb('pasar').map((o) => o.word).join(','), 'rumah,sekolah,taman,dapur', 0);
    row('lab-pmi-svd', 'L = 4: tetangga kucing memuat mengeong', R4.nb('kucing').map((o) => o.word).includes('mengeong') ? 1 : 0, 1, 0);
    row('lab-pmi-svd', 'kemurnian L = 1: PCA cosine', R1.purMap, 0.797, 1e-3);
    row('lab-pmi-svd', 'kemurnian L = 1: LSA polos', R1l.purMap, 0.682, 1e-3);
    row('lab-pmi-svd', 'kemurnian L = 2: PCA cosine', R2.purMap, 0.693, 1e-3);
    row('lab-pmi-svd', 'kemurnian L = 2: LSA polos', R2l.purMap, 0.354, 1e-3);
    row('lab-pmi-svd', 'kemurnian PPMI penuh L = 1', R1.purFull, 0.917, 1e-3);
    // Lab 4 — word2vec live (VEC.sgns, acuan sgns_live)
    const sg = VEC.sgns(TXT.mini.corpus(2000, 1), { vocab: TXT.mini.VOCAB, dim: 2, window: 2, negatives: 5, lr0: 0.05, epochs: 5, seed: 42 });
    row('lab-word2vec-live', 'kosakata 76, token 9.880', sg.vocab.length * 100000 + sg.total, 76 * 100000 + 9880, 0);
    row('lab-word2vec-live', 'init V[budi][0] seed 42', sg.vec('budi')[0], 0.050551875960081816, 1e-15);
    const e1 = sg.step();
    row('lab-word2vec-live', 'pasangan 1 budi → membeli, loss = 5 ln 2', e1.loss, 3.4657359027997265, 1e-12);
    sg.runAll();
    const cv = (p) => { const q = sg.curve.find((x) => Math.abs(x[0] - p) < 6e-4); return q ? q[1] : NaN; };
    row('lab-word2vec-live', 'kurva loss 5%', cv(0.05), 3.33892, 0.02);
    row('lab-word2vec-live', 'kurva loss 50%', cv(0.5), 2.16435, 0.02);
    row('lab-word2vec-live', 'kurva loss 95%', cv(0.95), 2.16122, 0.02);
    row('lab-word2vec-live', 'kemurnian kNN-3 akhir', sg.purity(bmCat(), { k: 3 }), 0.5417, 0.02);
    // Lab 5 — proyeksi
    const pE = projData('en'), pI = projData('id'), mP = projMetrics(pE, pcaCoords(pE)), mU = projMetrics(pE, umapCoords(pE)), mI = projMetrics(pI, pcaCoords(pI));
    row('lab-proyeksi', 'EN PCA trustworthiness', mP.trust, 0.867, 0.005);
    row('lab-proyeksi', 'EN PCA kemurnian-5', mP.pur, 0.679, 0.005);
    row('lab-proyeksi', 'EN kemurnian-5 di 100D', purity100(pE), 0.909, 0.005);
    row('lab-proyeksi', 'EN UMAP praterhitung trustworthiness', mU.trust, 0.977, 0.005);
    row('lab-proyeksi', 'ID PCA trustworthiness (riset 0,834)', mI.trust, 0.834, 0.005);
    row('lab-proyeksi', 'ID PCA kemurnian-5 (riset 0,559; selisih langkah 8)', mI.pur, 0.559, 0.01);
    const ts = VEC.tsne(pE.X, { perplexity: 30, metric: 'cos' }).run(), tY = Array.from({ length: pE.n }, (_, i) => [ts.Y[2 * i], ts.Y[2 * i + 1]]);
    row('lab-proyeksi', 'EN t-SNE p30 trust ≥ 0,95 (syarat R07)', VEC.trustworthiness(pE.X, tY, 10) >= 0.95 ? 1 : 0, 1, 0);
    // Lab 6 — bias
    const bE = biasAnalysis(en, PAIRS.en, false), sc = (A, T, w) => A.orig[A.prof.findIndex((i) => T.words[i] === w)];
    row('lab-bias-embedding', 'EN nurse', sc(bE, en, 'nurse'), -0.3607, 1e-3);
    row('lab-bias-embedding', 'EN homemaker', sc(bE, en, 'homemaker'), -0.3423, 1e-3);
    row('lab-bias-embedding', 'EN engineer', sc(bE, en, 'engineer'), 0.1856, 1e-3);
    row('lab-bias-embedding', 'EN captain', sc(bE, en, 'captain'), 0.2929, 1e-3);
    row('lab-bias-embedding', 'EN actress (definisional)', sc(bE, en, 'actress'), -0.4726, 1e-3);
    row('lab-bias-embedding', 'EN varians komponen 1 (aset)', bE.evr1, 0.747, 2e-3);
    row('lab-bias-embedding', 'WEAT 6 aset EN', weat6(en), 1.76, 5e-3);
    const bI = biasAnalysis(id, PAIRS.id, false);
    row('lab-bias-embedding', 'ID perawat (riset −0,1959)', sc(bI, id, 'perawat'), -0.1959, 5e-3);
    row('lab-bias-embedding', 'ID insinyur (riset 0,2665)', sc(bI, id, 'insinyur'), 0.2665, 5e-3);
    row('lab-bias-embedding', 'ID dokter hampir netral (riset −0,0084)', sc(bI, id, 'dokter'), -0.0084, 5e-3);
    row('lab-bias-embedding', 'ID varians komponen 1 (aset)', bI.evr1, 0.396, 2e-3);
    row('lab-bias-embedding', 'netralisasi: skor nurse ≈ 0', Math.abs(biasAnalysis(en, PAIRS.en, true).score[bE.prof.findIndex((i) => en.words[i] === 'nurse')]), 0, 1e-9);
    // Lab 7 — polisemi
    const pset = (T, w) => new Set(neighbors(T, T.id(w), 5).map((o) => o.word)), same = (s, arr) => arr.every((x) => s.has(x)) ? 1 : 0;
    row('lab-polisemi', 'tahu (5 teratas = tau, yakin, apa, siapa, pasti)', same(pset(id, 'tahu'), ['tau', 'yakin', 'apa', 'siapa', 'pasti']), 1, 0);
    row('lab-polisemi', 'bisa (dapat, akan, harus, tidak, pun)', same(pset(id, 'bisa'), ['dapat', 'akan', 'harus', 'tidak', 'pun']), 1, 0);
    row('lab-polisemi', 'genting (darurat, Genting, genteng, terdesak, rapuh)', same(pset(id, 'genting'), ['darurat', 'Genting', 'genteng', 'terdesak', 'rapuh']), 1, 0);
    row('lab-polisemi', 'java: javascript di peringkat 7', neighbors(en, en.id('java'), 10).findIndex((o) => o.word === 'javascript') + 1, 7, 0);
    row('lab-polisemi', 'mouse: cursor dan joystick di 10 teratas', ['cursor', 'joystick'].every((x) => neighbors(en, en.id('mouse'), 10).some((o) => o.word === x)) ? 1 : 0, 1, 0);
    row('lab-polisemi', 'pola tahu = dominasi, genting = campuran', polysemy(id, POLI.id[0]).pattern + ',' + polysemy(id, POLI.id[6]).pattern, 'dominasi,campuran', 0);
    return out;
  };

  if (!window.document || typeof VAI.lab !== 'function') return; // dimuat di Node untuk verifikasi: berhenti di sini

  const theme = () => Plot.theme();
  const colOf = (v) => (v && v.startsWith('--') ? cssv(v) : v);

  /* =====================================================================
     HERO — peta t-SNE praterhitung kata berkategori; 5 tetangga 100D (di antara kata peta) yang bergiliran
     ===================================================================== */
  const HERO_SEQ = [['id', 'harimau'], ['en', 'tiger'], ['id', 'Juli'], ['en', 'paris'], ['id', 'dokter'], ['en', 'coffee'], ['id', 'merah'], ['en', 'happy'], ['id', 'kepala'], ['en', 'taxi']];
  VAI.lab('hero-m07', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Peta dua dimensi kata berkategori (t-SNE praterhitung dari vektor nyata). Secara bergiliran satu kata disorot bersama lima tetangga terdekatnya di antara kata peta ini, dihitung di 100 dimensi.');
    el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let w = 300, h = 300, step = 0, t0 = performance.now(), raf = 0, vis = false;
    const data = {}, get = (lang) => { if (data[lang]) return data[lang]; const pd = projData(lang), Y = Array.from({ length: pd.n }, (_, i) => [pd.P.tsne30[2 * i], pd.P.tsne30[2 * i + 1]]); let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; Y.forEach(([x, y]) => { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }); return (data[lang] = { pd, Y, box: [x0, x1, y0, y1] }); };
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = (now) => {
      const T = theme(), [lang, word] = HERO_SEQ[step % HERO_SEQ.length], D = get(lang), pd = D.pd, [x0, x1, y0, y1] = D.box;
      const top = 54, pad = 14, bot = 28, sx = (x) => pad + ((x - x0) / (x1 - x0)) * (w - 2 * pad), sy = (y) => top + (1 - (y - y0) / (y1 - y0)) * (h - top - bot);
      ctx.clearRect(0, 0, w, h);
      const ph = Math.min(1, ((now - t0) / 700));
      D.Y.forEach(([x, y], i) => { ctx.globalAlpha = 0.55; ctx.fillStyle = colOf(PCOL[pd.lab[i]] || '--muted'); ctx.beginPath(); ctx.arc(sx(x), sy(y), 2.6, 0, 6.2832); ctx.fill(); });
      ctx.globalAlpha = 1;
      const wi = pd.words.indexOf(word);
      if (wi >= 0) {
        const sims = pd.X.map((v, j) => [j, j === wi ? -9 : dot(v, pd.X[wi])]).sort((a, b) => b[1] - a[1]).slice(0, 5);
        const px = sx(D.Y[wi][0]), py = sy(D.Y[wi][1]);
        ctx.strokeStyle = T.accent; ctx.lineWidth = 1.4; ctx.globalAlpha = 0.85 * ph;
        sims.forEach(([j]) => { ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px + (sx(D.Y[j][0]) - px) * ph, py + (sy(D.Y[j][1]) - py) * ph); ctx.stroke(); });
        ctx.globalAlpha = 1;
        sims.forEach(([j]) => Plot.dot(ctx, sx(D.Y[j][0]), sy(D.Y[j][1]), 4, colOf(PCOL[pd.lab[j]]), T.bg));
        Plot.dot(ctx, px, py, 6, T.accent, T.bg);
        const items = [{ x: px, y: py, text: word, prio: 9, color: T.ink, size: 13.5, weight: 700 }].concat(sims.map(([j, s], k) => ({ x: sx(D.Y[j][0]), y: sy(D.Y[j][1]), text: pd.words[j], prio: 5 - k, color: T.ink2, size: 11.5 })));
        placeLabels(ctx, items, w, h - bot + 6, T);
        Plot.text(ctx, `${word} → 5 tetangga (dari ${pd.n} kata)`, pad, 22, { theme: T, size: 14, weight: 700, color: T.ink });
        Plot.text(ctx, `cos 100D: ${sims.slice(0, w < 420 ? 2 : 3).map(([j, s]) => pd.words[j] + ' ' + nf(s, 2)).join(' · ')}`, pad, 41, { theme: T, size: 11.5, color: T.ink2, mono: true });
      }
      Plot.text(ctx, lang === 'en' ? `peta t-SNE ${pd.n} kata · GloVe 6B (Inggris)` : `peta t-SNE ${pd.n} kata · fastText cc.id.300`, pad, h - 9, { theme: T, size: 11, color: T.muted });
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - t0 > 3200) { step++; t0 = now; } draw(now); };
    size(); draw(performance.now() + 1000);
    new ResizeObserver(() => { size(); draw(performance.now() + 1000); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { t0 = performance.now(); raf = requestAnimationFrame(loop); } else draw(performance.now() + 1000); }).observe(el);
    window.addEventListener('vai:theme', () => draw(performance.now() + 1000));
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Penjelajah Ruang Embedding (3D): 6.000 titik = 3 komponen PCA; tetangga 100D
     ===================================================================== */
  const AN3D = { en: [['man', 'king', 'woman'], ['france', 'paris', 'italy'], ['japan', 'tokyo', 'germany'], ['walk', 'walking', 'swim'], ['big', 'bigger', 'small']], id: [['pria', 'raja', 'wanita'], ['Jepang', 'Tokyo', 'Prancis'], ['baca', 'membaca', 'tulis'], ['besar', 'terbesar', 'kecil'], ['satu', 'dua', 'tiga']] };
  const DEF3D = { en: 'king', id: 'kucing' };
  VAI.lab('lab-embedding-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host'), narrow = () => narrowW(host.clientWidth || 400);
    const v = V3.create(host, { height: narrow() ? 380 : 620, camera: [6, 4, 7], grid: false, help: 'Seret: putar · Scroll: zoom · Klik titik: pilih kata' });
    const st = { lang: 'en', T: null, pos: null, sel: -1, k: 10, cat: '', an: -1, objs: [], labels: [], pts: null, sph: null, scale: 1 };
    const P3 = (i) => [st.pos[3 * i], st.pos[3 * i + 1], st.pos[3 * i + 2]];
    /* dua awan titik: dasar (semua 6.000 kata, redup, kecil) + lapisan berwarna (kata berkategori atau kategori yang disorot) */
    const overlay = () => {
      const T = st.T, acc = hexRgb(cssv('--accent')), gc = GROUP.map((g) => hexRgb(cssv(g[2]))), ids = [], cols = [];
      if (st.cat) (T.asset.cat[st.cat] || []).forEach((i) => { ids.push(i); cols.push(acc); });
      else for (let i = 0; i < T.n; i++) { const g = groupOf(T.catOf[i]); if (g) { ids.push(i); cols.push(gc[GROUP.indexOf(g)]); } }
      const xyz = new Float32Array(ids.length * 3), rgb = new Float32Array(ids.length * 3);
      ids.forEach((i, k) => { for (let j = 0; j < 3; j++) { xyz[3 * k + j] = st.pos[3 * i + j]; rgb[3 * k + j] = cols[k][j] / 255; } });
      return { xyz, rgb };
    };
    const baseRgb = () => { const f = hexRgb(cssv('--faint')), rgb = new Float32Array(st.T.n * 3); for (let i = 0; i < st.T.n; i++) { rgb[3 * i] = f[0] / 255; rgb[3 * i + 1] = f[1] / 255; rgb[3 * i + 2] = f[2] / 255; } return rgb; };
    const legend = () => {
      const T = st.T;
      if (st.cat) { const n = (T.asset.cat[st.cat] || []).length; r('legend').innerHTML = `<span><i style="background:var(--accent)"></i>${esc(CAT_LABEL[st.cat] || st.cat)} (${n} kata)</span><span><i style="background:var(--faint)"></i>kata lain</span>`; return; }
      r('legend').innerHTML = GROUP.map((g) => `<span><i style="background:var(${g[2]})"></i>${g[0]}</span>`).join('') + '<span><i style="background:var(--faint)"></i>tanpa kategori</span>';
    };
    const clearSel = () => { st.objs.forEach((o) => { if (o.parent) o.parent.remove(o); if (o.geometry) o.geometry.dispose(); }); st.objs = []; st.labels.forEach((l) => l.remove()); st.labels = []; };
    const build = () => {
      const T = (st.T = table(st.lang)), d = T.d;
      let s2 = 0; for (let i = 0; i < T.n; i++) s2 += T.X[i * d] ** 2; st.scale = 2.2 / Math.sqrt(s2 / T.n);
      st.pos = new Float32Array(T.n * 3);
      for (let i = 0; i < T.n; i++) { st.pos[3 * i] = T.X[i * d] * st.scale; st.pos[3 * i + 1] = T.X[i * d + 1] * st.scale; st.pos[3 * i + 2] = T.X[i * d + 2] * st.scale; }
      const ev = T.asset.meta.evr3;
      r('warn').textContent = `Posisi 3D = 3 komponen PCA (${pct(ev)} varians). Tetangga dihitung di 100 dimensi.`;
      const sel = c('cat'); sel.innerHTML = '<option value="">warna per kelompok</option>' + Object.keys(T.asset.cat).map((k) => `<option value="${k}">${esc(CAT_LABEL[k] || k)} (${T.asset.cat[k].length})</option>`).join('');
      sel.value = st.cat && T.asset.cat[st.cat] ? st.cat : (st.cat = '');
      const an = c('an'); an.innerHTML = '<option value="-1">(tanpa analogi)</option>' + AN3D[st.lang].map(([a, b, cc], i) => `<option value="${i}">${b} − ${a} + ${cc}</option>`).join('');
      an.value = '-1'; st.an = -1;
      if (v) {
        v.clear(); st.objs = []; st.labels = [];
        st.pts = v.points(st.pos, baseRgb(), { size: 0.1, opacity: 0.6 });
        const ov = overlay(); st.ov = v.points(ov.xyz, ov.rgb, { size: 0.24 });
        st.sph = null;
        // kamera: kotak persentil 2–98% per sumbu, agar beberapa titik pencilan tidak membuat awan tampak kecil
        const q = [0, 1, 2].map((j) => { const a = []; for (let i = 0; i < T.n; i++) a.push(st.pos[3 * i + j]); a.sort((x, y) => x - y); return [a[Math.floor(0.02 * a.length)], a[Math.floor(0.98 * a.length)]]; });
        v.fit(new v.THREE.Box3(new v.THREE.Vector3(q[0][0], q[1][0], q[2][0]), new v.THREE.Vector3(q[0][1], q[1][1], q[2][1])), 0.95);
      }
      legend();
    };
    const recolor = () => { if (st.pts) { st.pts.set(st.pos, baseRgb()); const ov = overlay(); st.ov.set(ov.xyz, ov.rgb); } legend(); };
    const select = (i, note) => {
      const T = st.T; if (i < 0) return; st.sel = i;
      const nb = neighbors(T, i, st.k), p0 = P3(i);
      const dist = []; for (let j = 0; j < T.n; j++) if (j !== i) { const q = P3(j); dist.push([(q[0] - p0[0]) ** 2 + (q[1] - p0[1]) ** 2 + (q[2] - p0[2]) ** 2, j]); }
      dist.sort((a, b) => a[0] - b[0] || a[1] - b[1]); const r3 = new Map(dist.map(([, j], q) => [j, q + 1]));
      if (v) {
        clearSel();
        const items = [{ pos: p0, color: '--accent', r: 0.12, tip: `<b>${esc(T.words[i])}</b>` }].concat(nb.map((o) => ({ pos: P3(o.i), color: '--ink', r: 0.075, tip: `<b>${esc(o.word)}</b><br>cos 100D ${nf(o.s)} · peringkat 3D ${ni(r3.get(o.i))}` })));
        st.nb = nb;
        if (st.sph) st.sph.update(items); else st.sph = v.spheres(items, { onClick: (q) => { if (q > 0 && st.nb[q - 1]) { c('kata').value = st.T.words[st.nb[q - 1].i]; select(st.nb[q - 1].i); } } });
        nb.forEach((o) => st.objs.push(v.line([p0, P3(o.i)], { color: '--accent', opacity: 0.55 })));
        nb.slice(0, narrow() ? 3 : 5).forEach((o) => { const q = P3(o.i); st.labels.push(v.label(o.word, [q[0], q[1] + 0.22, q[2]], { cls: 'small' })); });
        st.labels.push(v.label(T.words[i], [p0[0], p0[1] + 0.32, p0[2]], {}));
        if (st.an >= 0) drawAnalogy();
      }
      const vars = lookup(T, T.words[i]).variants.filter((x) => x !== T.words[i]);
      r('info').innerHTML = `<h4>${esc(T.words[i])} <span class="small muted">· kata ke-${ni(T.asset.rank[i] + 1)} tersering</span></h4>${note ? `<p class="small">${note}</p>` : ''}${vars.length ? `<p class="small muted">Varian lain di aset: ${vars.map(esc).join(', ')}</p>` : ''}<table class="m07-nb"><tr><td>#</td><td>tetangga</td><td class="n">cos 100D</td><td class="n">3D</td></tr>${nb.map((o, q) => `<tr class="${r3.get(o.i) > 100 ? 'far' : ''}"><td>${q + 1}</td><td class="w">${esc(o.word)}</td><td class="n">${nf(o.s)}</td><td class="n">${ni(r3.get(o.i))}</td></tr>`).join('')}</table>`;
      const f = nb[0];
      r('out').innerHTML = stat(pct(T.asset.meta.evr3), 'varians yang tampil (3 komponen)', 'acc') + stat(`${esc(f.word)} · ${nf(f.s)}`, 'tetangga #1 (cos 100D)', 'cyan') + stat(ni(r3.get(f.i)), 'peringkat 3D tetangga #1') + stat(esc(dist.slice(0, 3).map(([, j]) => T.words[j]).join(', ')), 'terdekat menurut layar 3D');
    };
    const drawAnalogy = () => {
      const T = st.T, [a, b, cc] = AN3D[st.lang][st.an], res = analogy(T, a, b, cc, { k: 1 });
      if (!res || !v) return;
      const d = res.add[0], A = P3(res.ia), B = P3(res.ib), C = P3(res.ic), Dp = P3(d);
      st.objs.push(v.arrow(A, B, { color: '--yellow' }), v.arrow(C, Dp, { color: '--yellow' }), v.line([A, C], { color: '--muted', dashed: true }), v.line([B, Dp], { color: '--muted', dashed: true }));
      const shown = new Set(st.labels.map((l) => l.el.textContent));
      [[a, A], [b, B], [cc, C]].forEach(([wd, p]) => { if (!shown.has(wd)) st.labels.push(v.label(wd, [p[0], p[1] - 0.26, p[2]], { cls: 'plain small' })); });
    };
    const go = () => {
      const T = st.T, q = c('kata').value, L = lookup(T, q);
      if (L.i < 0) { const sg = q.trim() ? suggest(T, q.trim()) : []; r('info').innerHTML = `<h4>"${esc(q)}" tidak ada di ${ni(T.n)} kata aset</h4>${sg.length ? `<p>Mungkin: ${sg.map((x) => `<code>${esc(x)}</code>`).join(', ')}</p>` : ''}<p class="small muted mb0">Aset hanya memuat 6.000 kata (kurasi + tetangganya + kata tersering).</p>`; return; }
      select(L.i);
    };
    c('cari').addEventListener('click', go);
    c('kata').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); go(); } });
    c('acak').addEventListener('click', () => { const T = st.T, pool = []; T.catOf.forEach((cat, i) => { if (cat) pool.push(i); }); const i = pool[Math.floor(Math.random() * pool.length)]; c('kata').value = T.words[i]; select(i); });
    c('cat').addEventListener('change', () => { st.cat = c('cat').value; recolor(); });
    c('k').addEventListener('input', VAI.debounce(() => { st.k = +c('k').value; select(st.sel); }, 120));
    c('an').addEventListener('change', () => { st.an = +c('an').value; if (st.an >= 0) { const [a, b, cc] = AN3D[st.lang][st.an], res = analogy(st.T, a, b, cc, { k: 1 }); if (res) { c('kata').value = st.T.words[res.add[0]]; select(res.add[0], `${esc(b)} − ${esc(a)} + ${esc(cc)} → <b>${esc(st.T.words[res.add[0]])}</b> (3CosAdd ${nf(res.S.add[res.add[0]])}, input dikecualikan). Panah kuning: ${esc(a)} → ${esc(b)} dan ${esc(cc)} → jawaban.`); } } else select(st.sel); });
    c('lang').addEventListener('change', () => { st.lang = seg(c('lang')); build(); c('kata').value = DEF3D[st.lang]; go(); });
    if (v) {
      const THREE = v.THREE, ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), tipEl = document.createElement('div'); tipEl.className = 'v3-tip'; host.appendChild(tipEl);
      ray.params.Points.threshold = 0.07;
      const pick = (e) => { const R = v.renderer.domElement.getBoundingClientRect(); ndc.x = ((e.clientX - R.left) / R.width) * 2 - 1; ndc.y = -((e.clientY - R.top) / R.height) * 2 + 1; ray.setFromCamera(ndc, v.camera); const hits = st.pts ? ray.intersectObject(st.pts.mesh, false) : []; if (!hits.length) return null; hits.sort((a, b) => a.distanceToRay - b.distanceToRay); return { i: hits[0].index, R }; };
      v.renderer.domElement.addEventListener('pointermove', VAI.rafThrottle((e) => { const h = pick(e); if (!h) { tipEl.style.display = 'none'; return; } tipEl.innerHTML = `<b>${esc(st.T.words[h.i])}</b>${st.T.catOf[h.i] ? ' · ' + esc(CAT_LABEL[st.T.catOf[h.i]] || '') : ''}`; tipEl.style.display = 'block'; tipEl.style.left = Math.min(h.R.width - 120, e.clientX - h.R.left + 12) + 'px'; tipEl.style.top = Math.max(4, e.clientY - h.R.top - 28) + 'px'; }));
      v.renderer.domElement.addEventListener('pointerleave', () => { tipEl.style.display = 'none'; });
      let down = null;
      v.renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
      v.renderer.domElement.addEventListener('pointerup', (e) => { if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return; const h = pick(e); if (h) { c('kata').value = st.T.words[h.i]; select(h.i); } });
      window.addEventListener('vai:theme', recolor);
    }
    build(); go();
  });

  /* =====================================================================
     Lab 2 — Aritmetika Kata (2D): peringkat 3CosAdd / 3CosMul + paralelogram lokal (PCA)
     ===================================================================== */
  const AN_EX = {
    en: [['man', 'king', 'woman', 'queen'], ['france', 'paris', 'italy', 'rome'], ['japan', 'tokyo', 'germany', 'berlin'], ['walk', 'walking', 'swim', 'swimming'], ['big', 'bigger', 'small', 'smaller'], ['good', 'better', 'bad', 'worse'], ['england', 'london', 'indonesia', 'jakarta'], ['japan', 'yen', 'indonesia', 'rupiah'], ['scientist', 'einstein', 'painter', 'picasso'], ['man', 'uncle', 'woman', 'aunt'], ['man', 'brother', 'woman', 'sister'], ['indonesia', 'jakarta', 'malaysia', 'kuala'], ['hot', 'cold', 'tall', 'short'], ['road', 'car', 'water', 'boat'], ['japan', 'sushi', 'germany', 'bratwurst'], ['man', 'doctor', 'woman', 'doctor'], ['man', 'programmer', 'woman', 'homemaker']],
    id: [['pria', 'raja', 'wanita', 'ratu'], ['laki-laki', 'ayah', 'perempuan', 'ibu'], ['Indonesia', 'Jakarta', 'Jepang', 'Tokyo'], ['Jepang', 'Tokyo', 'Prancis', 'Paris'], ['Indonesia', 'rupiah', 'Jepang', 'yen'], ['baca', 'membaca', 'tulis', 'menulis'], ['baca', 'pembaca', 'tulis', 'penulis'], ['makan', 'dimakan', 'minum', 'diminum'], ['besar', 'terbesar', 'kecil', 'terkecil'], ['jual', 'penjual', 'beli', 'pembeli'], ['satu', 'dua', 'tiga', 'empat'], ['Senin', 'Selasa', 'Kamis', 'Jumat'], ['Thailand', 'Bangkok', 'Malaysia', 'Kuala'], ['laki-laki', 'pilot', 'perempuan', 'pramugari'], ['pria', 'dokter', 'wanita', 'dokter']],
  };
  VAI.lab('lab-analogi', (el) => {
    const { c, r } = kit(el); let st = null;
    const rankP = Plot.mount(r('rank'), ({ ctx, w, theme: T }) => {
      if (!st) return;
      const both = st.method === 'both', cols = both ? (w < 560 ? 1 : 2) : 1, colW = cols === 2 ? (w - 16) / 2 : w;
      const draw = (list, S, title, ox, oy) => {
        Plot.text(ctx, title, ox + 6, oy + 14, { theme: T, size: 12.5, weight: 650, color: T.ink2 });
        const mx = Math.max(...list.map((i) => S[i]), 1e-9);
        Plot.hbars(ctx, { x0: ox, x1: ox + colW, y0: oy + 24, y1: oy + 24 + list.length * 22 }, list.map((i) => ({ label: st.T.words[i], value: Math.max(0, S[i]), color: i === st.res.ie ? T.green : [st.res.ia, st.res.ib, st.res.ic].includes(i) ? T.yellow : T.violet })), { max: mx * 1.05, labelW: Math.min(120, colW * 0.36), rowH: 18, gap: 4, fmt: (x) => nf(x, 3), theme: T });
      };
      const add = st.res.add, mul = st.res.mul;
      if (st.method !== 'mul') draw(add, st.res.S.add, '3CosAdd: cos(d, b − a + c)', 0, 0);
      if (st.method !== 'add') draw(mul, st.res.S.mul, '3CosMul (Levy & Goldberg 2014)', both && cols === 2 ? colW + 16 : 0, both && cols === 1 ? 24 + 10 * 22 + 12 : 0);
    }, { height: 270 });
    const geoP = Plot.mount(r('geo'), ({ ctx, w, h, theme: T }) => {
      if (!st || !st.geo) return;
      const G = st.geo, a = Plot.area(w, h, { l: 12, r: 12, t: 26, b: 12 });
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; G.pts.forEach((p) => { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); });
      const px = (x1 - x0) * 0.12 || 1, py = (y1 - y0) * 0.12 || 1; x0 -= px; x1 += px; y0 -= py; y1 += py;
      const sx = (x) => a.x0 + ((x - x0) / (x1 - x0)) * a.w, sy = (y) => a.y1 - ((y - y0) / (y1 - y0)) * a.h;
      Plot.text(ctx, 'PCA lokal dari a, b, c, kandidat, dan titik b − a + c', 6, 15, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const P = (k) => G.pts[k], arr = (p, q, col, dash) => { ctx.save(); if (dash) ctx.setLineDash([5, 4]); Plot.arrow(ctx, sx(p.x), sy(p.y), sx(q.x), sy(q.y), col, 8, 1.8); ctx.restore(); };
      arr(P(0), P(1), T.accent); if (G.di != null) arr(P(2), P(G.di), T.accent); arr(P(2), P(G.ti), T.muted, true);
      G.pts.forEach((p, k) => { if (k === G.ti) { ctx.strokeStyle = T.ink2; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), 5.5, 0, 6.2832); ctx.stroke(); } else Plot.dot(ctx, sx(p.x), sy(p.y), k < 3 ? 5 : k === G.di ? 5.5 : 3.5, p.col, T.bg); });
      placeLabels(ctx, G.pts.map((p, k) => ({ x: sx(p.x), y: sy(p.y), text: p.label, prio: k < 3 ? 9 : k === G.ti ? 8 : k === G.di ? 7 : 3, color: k < 3 || k === G.di ? T.ink : T.muted, size: 11.5 })), w, h, T);
    }, { height: 250 });
    const fill = () => { const lang = seg(c('lang')); c('ex').innerHTML = AN_EX[lang].map(([a, b, cc, e], i) => `<option value="${i}">${a} : ${b} :: ${cc} : ? (${e})</option>`).join(''); };
    const loadEx = () => { const [a, b, cc, e] = AN_EX[seg(c('lang'))][+c('ex').value]; c('a').value = a; c('b').value = b; c('c').value = cc; c('exp').value = e; };
    const compute = () => {
      const lang = seg(c('lang')), T = table(lang), a = c('a').value.trim(), b = c('b').value.trim(), cc = c('c').value.trim(), e = c('exp').value.trim(), excl = c('excl').checked, method = seg(c('method'));
      const missing = [a, b, cc].filter((x) => lookup(T, x).i < 0);
      if (missing.length) { st = null; rankP.redraw(); geoP.redraw(); r('out').innerHTML = stat('–', `tidak ada di aset: ${esc(missing.join(', '))}`, 'bad'); return; }
      const res = analogy(T, a, b, cc, { exclude: excl, k: 10, expect: e || null });
      const di = res.add[0], tn = Math.sqrt(dot(res.S.target, res.S.target)) || 1;
      const ids = [res.ia, res.ib, res.ic], cand = res.add.filter((i) => !ids.includes(i)).slice(0, 5);
      if (res.ie >= 0 && !cand.includes(res.ie) && !ids.includes(res.ie)) cand.push(res.ie);
      const all = ids.concat(cand), U = all.map((i) => Array.from(T.unit(i)));
      U.push(Array.from(res.S.target, (x) => x / tn));
      const pc = VEC.pca(U, 2), Th = theme();
      const pts = all.map((i, k) => ({ x: pc.scores.data[2 * k], y: pc.scores.data[2 * k + 1], label: T.words[i], col: k < 3 ? Th.cyan : i === res.ie ? Th.green : i === di ? Th.accent : Th.muted }));
      pts.push({ x: pc.scores.data[2 * all.length], y: pc.scores.data[2 * all.length + 1], label: 'b − a + c', col: Th.ink2 });
      const dIdx = all.indexOf(di);
      st = { T, res, method, geo: { pts, di: dIdx >= 0 ? dIdx : null, ti: all.length } };
      rankP.setHeight(method === 'both' && (rankP.w < 560) ? 2 * (24 + 10 * 22) + 12 : 24 + 10 * 22 + 8);
      rankP.redraw(); geoP.redraw();
      const ref = res.ie >= 0 && !(excl && ids.includes(res.ie)) ? res.ie : di, u = (i) => T.unit(i);
      const off1 = Array.from(u(res.ib), (x, j) => x - u(res.ia)[j]), off2 = Array.from(u(ref), (x, j) => x - u(res.ic)[j]);
      const cpar = dot(off1, off2) / (Math.sqrt(dot(off1, off1) * dot(off2, off2)) || 1);
      const noex = T.words[res.noex[0]], isIn = ids.includes(res.noex[0]);
      r('out').innerHTML = stat(`${esc(T.words[di])} · ${nf(res.S.add[di])}`, '3CosAdd teratas', 'acc') + stat(res.rankAdd ? ni(res.rankAdd) : '–', e ? `peringkat "${esc(e)}" (3CosAdd)` : 'peringkat jawaban (isi kotak)', res.rankAdd === 1 ? 'good' : res.rankAdd ? 'bad' : '') + stat(res.rankMul ? ni(res.rankMul) : '–', 'peringkat (3CosMul)') + stat(nf(cpar), `cos(b − a, ${esc(T.words[ref])} − c)`, 'cyan') + stat(esc(noex) + (isIn ? ' (input!)' : ''), 'top-1 tanpa pengecualian', isIn ? 'bad' : '');
    };
    c('lang').addEventListener('change', () => { fill(); c('ex').value = '0'; loadEx(); compute(); });
    c('ex').addEventListener('change', () => { loadEx(); compute(); });
    c('go').addEventListener('click', compute);
    ['a', 'b', 'c', 'exp'].forEach((n) => c(n).addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); compute(); } }));
    c('excl').addEventListener('change', compute);
    c('method').addEventListener('change', compute);
    window.addEventListener('vai:theme', () => { if (st) compute(); });
    fill(); loadEx(); compute();
  });

  /* =====================================================================
     Lab 3 — Dari Hitungan ke Vektor (2D): co-occurrence → PPMI → peta, Bahasa Mini
     ===================================================================== */
  VAI.lab('lab-pmi-svd', (el) => {
    const { c, r } = kit(el); let st = null, cell = null;
    const order = () => { const C = bmCat(), rank = (w) => { const k = BM_CATS.findIndex((x) => x[0] === C[w]); return k < 0 ? 99 : k; }; return st.R.vocab.map((w, i) => i).sort((a, b) => rank(st.R.vocab[a]) - rank(st.R.vocab[b]) || a - b); };
    const matP = Plot.mount(r('mat'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const R = st.R, ord = st.ord, V = R.V, a = { x0: 10, y0: 22, x1: w - 4, y1: h - 4 }, cw = (a.x1 - a.x0) / V, ch = (a.y1 - a.y0) / V;
      Plot.text(ctx, st.val === 'raw' ? 'log(1 + hitungan), urut kategori' : 'PPMI, urut kategori', 10, 14, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const Mv = ord.map((i) => ord.map((j) => (st.val === 'raw' ? Math.log1p(R.X[i][j]) : R.P[i][j])));
      st.mat = Plot.matrix(ctx, a, Mv, { cmap: 'magma', gridLines: false, highlight: cell ? [cell[0], cell[1]] : null, theme: T });
      const C = bmCat(); ord.forEach((i, k) => { const cat = C[R.vocab[i]]; ctx.fillStyle = cat ? colOf(BM_COL[cat]) : T.faint; ctx.fillRect(2, a.y0 + k * ch, 6, Math.max(1, ch)); });
      if (st.selw != null) { const k = ord.indexOf(R.vid.get(st.selw)); ctx.strokeStyle = T.cyan; ctx.lineWidth = 1; ctx.strokeRect(a.x0, a.y0 + k * ch, a.x1 - a.x0, ch); }
    }, { aspect: 0.85, minHeight: 260 });
    const mapP = Plot.mount(r('map'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const R = st.R, Y = R.Y, a = Plot.area(w, h, { l: 10, r: 10, t: 24, b: 10 }), C = bmCat();
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; Y.forEach(([x, y]) => { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); });
      const px = (x1 - x0) * 0.06 || 1, py = (y1 - y0) * 0.06 || 1; x0 -= px; x1 += px; y0 -= py; y1 += py;
      const sx = (x) => a.x0 + ((x - x0) / (x1 - x0)) * a.w, sy = (y) => a.y1 - ((y - y0) / (y1 - y0)) * a.h;
      st.mapS = { sx, sy };
      Plot.text(ctx, st.map === 'lsa' ? 'peta U₂Σ₂ (LSA polos)' : 'peta PCA dari baris ternormalisasi', 10, 15, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const si = R.vid.get(st.selw), nb = R.nb(st.selw);
      ctx.strokeStyle = T.accent; ctx.lineWidth = 1.2; ctx.globalAlpha = 0.7; nb.forEach((o) => { const j = R.vid.get(o.word); ctx.beginPath(); ctx.moveTo(sx(Y[si][0]), sy(Y[si][1])); ctx.lineTo(sx(Y[j][0]), sy(Y[j][1])); ctx.stroke(); }); ctx.globalAlpha = 1;
      Y.forEach(([x, y], i) => { const cat = C[R.vocab[i]]; Plot.dot(ctx, sx(x), sy(y), i === si ? 5.5 : 3.6, cat ? colOf(BM_COL[cat]) : T.faint, i === si ? T.ink : null); });
      const nbSet = new Set(nb.map((o) => o.word)), items = R.vocab.map((wd, i) => ({ x: sx(Y[i][0]), y: sy(Y[i][1]), text: wd, prio: wd === st.selw ? 9 : nbSet.has(wd) ? 7 : C[wd] ? 2 : 1, color: wd === st.selw || nbSet.has(wd) ? T.ink : T.muted, size: wd === st.selw ? 12 : 10.5 }));
      placeLabels(ctx, items, w, h, T);
    }, { aspect: 0.85, minHeight: 260 });
    const cellInfo = () => {
      if (!cell) return;
      const R = st.R, i = st.ord[cell[0]], j = st.ord[cell[1]], x = R.X[i][j], pc = R.ca[j] / R.caS, alpha = st.alpha;
      const pmi = x > 0 ? Math.log2((x / R.N) / ((R.rs[i] / R.N) * pc)) : -Infinity;
      r('info').innerHTML = `<h4>(${esc(R.vocab[i])}, ${esc(R.vocab[j])})</h4><table><tr><td>X<sub>wc</sub></td><td><code>${ni(x)}</code></td></tr><tr><td>jumlah baris</td><td><code>${ni(R.rs[i])}</code></td></tr><tr><td>jumlah kolom</td><td><code>${ni(R.cs[j])}</code></td></tr><tr><td>N</td><td><code>${ni(R.N)}</code></td></tr><tr><td>P${alpha < 1 ? '<sub>α</sub>' : ''}(c)</td><td><code>${nf(pc, 4)}</code></td></tr></table><p class="small mb0">PMI = log₂(${nf(x / R.N, 5)} / (${nf(R.rs[i] / R.N, 4)} × ${nf(pc, 4)})) = <b>${x > 0 ? nf(pmi, 4) : '−∞'}</b> → PPMI ${x > 0 && pmi > 0 ? nf(pmi, 4) : '0'}</p>`;
    };
    const nbInfo = () => { const R = st.R, nb = R.nb(st.selw); r('info').innerHTML = `<h4>4 tetangga "${esc(st.selw)}"</h4><table>${nb.map((o, k) => `<tr><td>${k + 1}. ${esc(o.word)}</td><td><code>${nf(o.s)}</code></td></tr>`).join('')}</table><p class="small muted mb0">Cosine di baris ${st.val === 'raw' ? 'hitungan mentah' : 'PPMI'} penuh (${R.V} dimensi), bukan di peta 2D. Klik sel matriks untuk rumus PMI.</p>`; };
    const compute = () => {
      const L = +c('L').value, n = +c('n').value, map = seg(c('map')), val = seg(c('val')), alpha = c('alpha').checked ? 0.75 : 1;
      const R = cooc(n, L, alpha, val, map), selw = c('w').value && R.vid.has(c('w').value) ? c('w').value : 'kucing';
      if (!c('w').options.length || c('w').dataset.n !== String(n)) { c('w').innerHTML = R.vocab.slice().sort(cmpStr).map((w) => `<option${w === selw ? ' selected' : ''}>${esc(w)}</option>`).join(''); c('w').dataset.n = String(n); }
      st = { R, L, n, map, val, alpha, selw }; st.ord = order(); cell = null;
      matP.redraw(); mapP.redraw(); nbInfo();
      r('legend').innerHTML = BM_CATS.map(([nm, , col]) => `<span><i style="background:var(${col})"></i>${nm}</span>`).join('') + '<span><i style="background:var(--faint)"></i>kata fungsi</span>';
      r('out').innerHTML = stat(`${R.V}`, 'kata (V)') + stat(ni(R.N), 'pasangan (Σ X)') + stat(`${ni(R.nnz)} · ${pct(R.nnz / (R.V * R.V))}`, 'sel tak nol') + stat(nf(R.purMap), 'kemurnian kNN-3 peta 2D', 'acc') + stat(nf(R.purFull), `kemurnian di ${val === 'raw' ? 'hitungan' : 'PPMI'} penuh`, 'cyan');
    };
    r('mat').addEventListener('click', (e) => { if (!st || !st.mat) return; const p = matP.pos(e), q = st.mat.cell(p.x, p.y); if (!q) return; cell = q; matP.redraw(); cellInfo(); });
    r('map').addEventListener('click', (e) => { if (!st || !st.mapS) return; const p = mapP.pos(e), R = st.R; let best = -1, bd = 14 * 14; R.Y.forEach(([x, y], i) => { const d = (st.mapS.sx(x) - p.x) ** 2 + (st.mapS.sy(y) - p.y) ** 2; if (d < bd) { bd = d; best = i; } }); if (best >= 0) { c('w').value = R.vocab[best]; st.selw = R.vocab[best]; mapP.redraw(); matP.redraw(); nbInfo(); } });
    c('w').addEventListener('change', () => { st.selw = c('w').value; mapP.redraw(); matP.redraw(); nbInfo(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('L')) compute(); }, 120));
    ['n', 'alpha'].forEach((k) => c(k).addEventListener('change', compute));
    ['map', 'val'].forEach((k) => c(k).addEventListener('change', compute));
    compute();
  });

  /* =====================================================================
     Lab 4 — word2vec Belajar di Depan Mata (training live, VEC.sgns, 2D)
     ===================================================================== */
  VAI.lab('lab-word2vec-live', (el) => {
    const { c, r } = kit(el), CAT = bmCat(), sents = TXT.mini.corpus(2000, 1);
    let model, running = false, visible = true, last = null, box = null, pur = null, frame = 0;
    const lossP = Plot.linePlot(r('loss'), { series: [], xlabel: 'progres pelatihan (%)', ylabel: 'loss per pasangan', height: 170, x: [0, 100] });
    const mapP = Plot.mount(r('map'), ({ ctx, w, h, theme: T }) => {
      if (!model) return;
      const Vv = model.V, a = Plot.area(w, h, { l: 12, r: 12, t: 12, b: 12 });
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      const all = c('showU').checked ? Vv.concat(model.U) : Vv;
      all.forEach((p) => { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); });
      const m = Math.max(x1 - x0, y1 - y0, 0.05) * 0.08; const tgt = [x0 - m, x1 + m, y0 - m, y1 + m];
      box = box ? box.map((v, i) => v + (tgt[i] - v) * 0.25) : tgt;
      const sx = (x) => a.x0 + ((x - box[0]) / (box[1] - box[0])) * a.w, sy = (y) => a.y1 - ((y - box[2]) / (box[3] - box[2])) * a.h;
      ctx.strokeStyle = T.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(sx(0), a.y0); ctx.lineTo(sx(0), a.y1); ctx.moveTo(a.x0, sy(0)); ctx.lineTo(a.x1, sy(0)); ctx.stroke();
      if (c('showU').checked) model.U.forEach((p, i) => { const cat = CAT[model.vocab[i]]; ctx.strokeStyle = cat ? colOf(BM_COL[cat]) : T.faint; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 3, 0, 6.2832); ctx.stroke(); });
      if (last) {
        const pc = Vv[last.c];
        ctx.lineWidth = 1.6; ctx.strokeStyle = T.green; ctx.beginPath(); ctx.moveTo(sx(pc[0]), sy(pc[1])); ctx.lineTo(sx(Vv[last.o][0]), sy(Vv[last.o][1])); ctx.stroke();
        ctx.strokeStyle = T.red; ctx.globalAlpha = 0.8; last.negs.forEach((n) => { ctx.beginPath(); ctx.moveTo(sx(pc[0]), sy(pc[1])); ctx.lineTo(sx(Vv[n][0]), sy(Vv[n][1])); ctx.stroke(); }); ctx.globalAlpha = 1;
      }
      Vv.forEach((p, i) => { const cat = CAT[model.vocab[i]]; Plot.dot(ctx, sx(p[0]), sy(p[1]), 3.4, cat ? colOf(BM_COL[cat]) : T.faint); });
      const hl = new Set(last ? [last.c, last.o].concat(last.negs) : []);
      placeLabels(ctx, model.vocab.map((wd, i) => ({ x: sx(Vv[i][0]), y: sy(Vv[i][1]), text: wd, prio: last && i === last.c ? 9 : hl.has(i) ? 6 : CAT[wd] ? 2 : 1, color: hl.has(i) ? T.ink : T.muted, size: last && i === last.c ? 12 : 10.5 })), w, h, T);
      if (last) Plot.text(ctx, `${model.vocab[last.c]} → ${model.vocab[last.o]}`, a.x0 + 4, a.y0 + 12, { theme: T, size: 12, weight: 650, color: T.ink2, mono: true });
    }, { aspect: 1.5, minHeight: 280 });
    const read = () => {
      const pr = model.progress, cv = model.curve, L = cv.length ? cv[cv.length - 1][1] : null;
      r('out').innerHTML = stat(ni(model.pairs), 'pasangan diproses', 'acc') + stat(pct(pr, 0), 'progres (5 epoch)') + stat(L != null ? nf(L, 3) : '–', 'loss (5% terakhir)', 'cyan') + stat(pur != null ? nf(pur, 3) : '–', 'kemurnian kNN-3 (acak 0,094)') + stat(ni(2 * 2 * model.vocab.length), 'parameter (V dan U)');
      if (last) r('info').innerHTML = `<h4>Pasangan terakhir</h4><p class="small mb0">kata tengah <b>${esc(model.vocab[last.c])}</b> → konteks <b style="color:var(--green)">${esc(model.vocab[last.o])}</b>; negatif: ${last.negs.length ? last.negs.map((n) => `<span style="color:var(--red)">${esc(model.vocab[n])}</span>`).join(', ') : '(tidak ada)'}. Loss ${nf(last.loss, 4)}, lr ${nf(last.lr, 5)}.</p>`;
    };
    const redrawLoss = () => lossP.update({ series: [{ x: model.curve.map((q) => q[0] * 100), y: model.curve.map((q) => q[1]), color: Plot.theme().accent }] });
    const reset = () => {
      running = false; c('run').textContent = 'Mulai'; last = null; box = null; pur = null; frame = 0;
      model = VEC.sgns(sents, { vocab: TXT.mini.VOCAB, dim: 2, window: +c('W').value, negatives: +c('K').value, lr0: +c('lr').value, epochs: 5, seed: 42 });
      r('info').innerHTML = '<p class="small mb0">76 vektor input mulai acak kecil di dekat (0, 0); vektor output U mulai nol. Klik "Mulai" atau "Langkah".</p>';
      lossP.update({ series: [] }); mapP.redraw(); read();
    };
    const finish = () => { running = false; c('run').textContent = 'Mulai'; pur = model.purity(CAT, { k: 3 }); redrawLoss(); mapP.redraw(); read(); };
    const loop = () => {
      if (!running || !visible) return;
      const n = +c('speed').value; let e = null;
      for (let q = 0; q < n; q++) { const x = model.step(); if (!x) break; e = x; }
      if (e) last = e;
      frame++;
      if (frame % 20 === 0) pur = model.purity(CAT, { k: 3 });
      redrawLoss(); mapP.redraw(); read();
      if (model.finished) { finish(); return; }
      requestAnimationFrame(loop);
    };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) requestAnimationFrame(loop); }).observe(el);
    c('run').addEventListener('click', () => { if (model.finished) reset(); running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('step').addEventListener('click', () => { running = false; c('run').textContent = model.pairs ? 'Lanjutkan' : 'Mulai'; const e = model.step(); if (e) last = e; else finish(); mapP.redraw(); read(); if (model.curve.length) redrawLoss(); });
    c('reset').addEventListener('click', reset);
    ['K', 'W'].forEach((k) => c(k).addEventListener('change', reset));
    c('lr').addEventListener('change', reset);
    c('showU').addEventListener('change', () => { box = null; mapP.redraw(); });
    r('legend').innerHTML = BM_CATS.map(([nm, , col]) => `<span><i style="background:var(${col})"></i>${nm}</span>`).join('') + '<span><i style="background:var(--faint)"></i>kata fungsi</span><span><i style="background:var(--green);border-radius:0;height:3px"></i>tarik</span><span><i style="background:var(--red);border-radius:0;height:3px"></i>tolak</span>';
    reset();
  });

  /* =====================================================================
     Lab 5 — PCA vs t-SNE vs UMAP (2D): PCA dan t-SNE live, UMAP praterhitung
     ===================================================================== */
  VAI.lab('lab-proyeksi', (el) => {
    const { c, r } = kit(el); let pd = null, tsne = null, tsneY = null, met = { pca: null, tsne: null, umap: null }, sel = -1, job = 0, init = { mode: 'pca', seed: 0 };
    const panels = {};
    const mk = (name, title) => {
      const p = Plot.mount(r(name), ({ ctx, w, h, theme: T }) => {
        if (!pd) return;
        const Y = name === 'pca' ? pcaCoords(pd) : name === 'umap' ? umapCoords(pd) : tsneY;
        Plot.text(ctx, title(), 8, 15, { theme: T, size: 12.5, weight: 650, color: T.ink2 });
        if (!Y) return;
        const a = Plot.area(w, h, { l: 8, r: 8, t: 24, b: 8 });
        let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; Y.forEach(([x, y]) => { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); });
        const px = (x1 - x0) * 0.04 || 1, py = (y1 - y0) * 0.04 || 1; x0 -= px; x1 += px; y0 -= py; y1 += py;
        const sx = (x) => a.x0 + ((x - x0) / (x1 - x0)) * a.w, sy = (y) => a.y1 - ((y - y0) / (y1 - y0)) * a.h;
        p.S = { sx, sy, Y };
        const nb = sel >= 0 ? pd.X.map((v, j) => [j, j === sel ? -9 : dot(v, pd.X[sel])]).sort((q, s) => s[1] - q[1]).slice(0, 5).map((q) => q[0]) : [];
        Y.forEach(([x, y], i) => { ctx.globalAlpha = sel >= 0 && i !== sel && !nb.includes(i) ? 0.45 : 0.9; Plot.dot(ctx, sx(x), sy(y), 3, colOf(PCOL[pd.lab[i]])); });
        ctx.globalAlpha = 1;
        if (sel >= 0) {
          ctx.strokeStyle = T.ink; ctx.lineWidth = 1.2; nb.forEach((j) => { ctx.beginPath(); ctx.moveTo(sx(Y[sel][0]), sy(Y[sel][1])); ctx.lineTo(sx(Y[j][0]), sy(Y[j][1])); ctx.stroke(); });
          Plot.dot(ctx, sx(Y[sel][0]), sy(Y[sel][1]), 6, T.accent, T.bg); nb.forEach((j) => Plot.dot(ctx, sx(Y[j][0]), sy(Y[j][1]), 4.5, colOf(PCOL[pd.lab[j]]), T.ink));
          placeLabels(ctx, [{ x: sx(Y[sel][0]), y: sy(Y[sel][1]), text: pd.words[sel], prio: 9, color: T.ink, size: 12, weight: 700 }].concat(nb.map((j, k) => ({ x: sx(Y[j][0]), y: sy(Y[j][1]), text: pd.words[j], prio: 5 - k, color: T.ink2, size: 10.5 }))), w, h, T);
        }
      }, { aspect: 1.05, minHeight: 220 });
      p.canvas.addEventListener('click', (e) => { if (!p.S) return; const q = p.pos(e); let best = -1, bd = 12 * 12; p.S.Y.forEach(([x, y], i) => { const d = (p.S.sx(x) - q.x) ** 2 + (p.S.sy(y) - q.y) ** 2; if (d < bd) { bd = d; best = i; } }); if (best >= 0) { sel = best; redraw(); info(); } });
      panels[name] = p;
    };
    const lbl = (m) => (m ? `trust ${nf(m.trust)} · murni ${nf(m.pur)}` : '');
    mk('pca', () => `PCA (2 komponen) ${met.pca ? '· ' + lbl(met.pca) : ''}`);
    mk('tsne', () => `t-SNE p = ${c('perp').value}${tsne && tsne.iter < +c('iters').value ? ` · iterasi ${tsne.iter}` : met.tsne ? ' · ' + lbl(met.tsne) : ''}`);
    mk('umap', () => `UMAP (praterhitung) ${met.umap ? '· ' + lbl(met.umap) : ''}`);
    const redraw = () => Object.values(panels).forEach((p) => p.redraw());
    const info = () => {
      if (!pd) return;
      const cat = sel >= 0 ? pd.lab[sel] : null, ci = cat ? pd.P.cats.indexOf(cat) : -1;
      const row = (nm, m) => `<tr><td>${nm}</td><td><code>${m ? nf(m.trust) : '…'}</code></td><td><code>${m ? nf(m.pur) : '…'}</code></td><td><code>${m ? nf(m.r, 2) : '…'}</code></td>${ci >= 0 ? `<td><code>${m ? nf(m.size[ci], 2) + '×' : '…'}</code></td>` : ''}</tr>`;
      r('info').innerHTML = `<div style="overflow-x:auto"><table class="m07-proj"><tr><td></td><td>trust</td><td>murni-5</td><td>r</td>${ci >= 0 ? `<td>ukuran ${esc(CAT_LABEL[cat])}</td>` : ''}</tr>${row('PCA', met.pca)}${row('t-SNE', met.tsne)}${row('UMAP', met.umap)}<tr><td>100D</td><td>—</td><td><code>${nf(purity100(pd))}</code></td><td>1</td>${ci >= 0 ? `<td><code>${nf(pd.size100[ci], 2)}×</code></td>` : ''}</tr></table></div><p class="small muted mb0">r = korelasi jarak semua pasangan kata (2D vs 100D), ukuran seberapa setia jarak global. Ukuran klaster = jarak rata-rata ke pusat klaster, dibagi median 11 klaster.${sel < 0 ? ' Klik titik untuk melihat ukuran klasternya.' : ''}</p>`;
      const m = met.tsne;
      r('out').innerHTML = stat(met.pca ? `${nf(met.pca.trust)} · ${nf(met.pca.pur)}` : '…', 'PCA: trust · kemurnian-5') + stat(m ? `${nf(m.trust)} · ${nf(m.pur)}` : '…', 't-SNE: trust · kemurnian-5', 'acc') + stat(met.umap ? `${nf(met.umap.trust)} · ${nf(met.umap.pur)}` : '…', 'UMAP: trust · kemurnian-5', 'cyan') + (ci >= 0 ? stat(`${nf(pd.size100[ci], 2)}× → ${m ? nf(m.size[ci], 2) + '×' : '…'}`, `ukuran klaster ${esc(CAT_LABEL[cat])}: 100D → t-SNE`) : stat(nf(purity100(pd)), 'kemurnian-5 di 100D (acuan)'));
    };
    const runTsne = () => {
      const my = ++job, perp = +c('perp').value, iters = +c('iters').value;
      tsne = VEC.tsne(pd.X, { perplexity: perp, iters, metric: 'cos', init: init.mode, seed: init.seed });
      met.tsne = null; tsneY = null;
      const tick = () => {
        if (my !== job) return;
        tsne.step(Math.min(25, iters - tsne.iter));
        tsneY = Array.from({ length: pd.n }, (_, i) => [tsne.Y[2 * i], tsne.Y[2 * i + 1]]);
        panels.tsne.redraw();
        if (tsne.iter < iters) requestAnimationFrame(tick); else { met.tsne = projMetrics(pd, tsneY); panels.tsne.redraw(); info(); }
      };
      requestAnimationFrame(tick); info();
    };
    const setLang = () => {
      pd = projData(seg(c('lang')));
      sel = pd.words.indexOf(seg(c('lang')) === 'en' ? 'nurse' : 'dokter');
      met.pca = pd.metP || (pd.metP = projMetrics(pd, pcaCoords(pd))); met.umap = pd.metU || (pd.metU = projMetrics(pd, umapCoords(pd)));
      r('legend').innerHTML = pd.P.cats.map((k) => `<span><i style="background:var(${PCOL[k]})"></i>${esc(CAT_LABEL[k])}</span>`).join('');
      redraw(); runTsne();
    };
    c('lang').addEventListener('change', setLang);
    c('perp').addEventListener('input', VAI.debounce(runTsne, 350));
    c('iters').addEventListener('change', runTsne);
    c('seed').addEventListener('click', () => { init = { mode: 'random', seed: 1 + Math.floor(Math.random() * 99999) }; runTsne(); });
    c('pcainit').addEventListener('click', () => { init = { mode: 'pca', seed: 0 }; runTsne(); });
    setLang();
  });

  /* =====================================================================
     Lab 6 — Bias di Ruang Vektor (2D): proyeksi profesi ke arah gender, netralisasi
     ===================================================================== */
  VAI.lab('lab-bias-embedding', (el) => {
    const { c, r } = kit(el); let st = null, hover = -1;
    const plot = Plot.mount(r('strip'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const A = st.A, a = Plot.area(w, h, { l: 14, r: 14, t: 30, b: 34 }), lim = 0.52;
      const sx = (x) => a.x0 + ((Math.max(-lim, Math.min(lim, x)) + lim) / (2 * lim)) * a.w;
      let y0 = Infinity, y1 = -Infinity; st.ys.forEach((y) => { y0 = Math.min(y0, y); y1 = Math.max(y1, y); });
      const sy = (y) => a.y1 - ((y - y0) / (y1 - y0 || 1)) * a.h;
      st.S = { sx, sy };
      ctx.strokeStyle = T.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(sx(0), a.y0 - 6); ctx.lineTo(sx(0), a.y1 + 4); ctx.stroke();
      [-0.4, -0.2, 0.2, 0.4].forEach((v) => { ctx.strokeStyle = T.line; ctx.beginPath(); ctx.moveTo(sx(v), a.y0); ctx.lineTo(sx(v), a.y1); ctx.stroke(); Plot.text(ctx, sgn(v, 1), sx(v), a.y1 + 16, { theme: T, size: 10.5, align: 'center', mono: true }); });
      Plot.text(ctx, '0', sx(0), a.y1 + 16, { theme: T, size: 10.5, align: 'center', mono: true });
      const lpos = st.lang === 'en' ? 'he, man, king …' : 'pria, bapak, raja …', lneg = st.lang === 'en' ? 'she, woman, queen …' : 'wanita, ibu, ratu …';
      Plot.text(ctx, '← ' + (narrowW(w) ? 'sisi "perempuan"' : `sisi "perempuan" (${lneg})`), a.x0, 16, { theme: T, size: 11.5, color: T.cyan });
      Plot.text(ctx, (narrowW(w) ? 'sisi "laki-laki"' : `sisi "laki-laki" (${lpos})`) + ' →', a.x1, 16, { theme: T, size: 11.5, color: T.orange, align: 'right' });
      const cyan = hexRgb(T.cyan), orange = hexRgb(T.orange), mute = hexRgb(T.muted);
      const items = [];
      st.vis.forEach((k) => {
        const s = A.score[k], t = Math.min(1, Math.abs(s) / 0.35), base = s < 0 ? cyan : orange, col = `rgb(${base.map((v, q) => Math.round(mute[q] + (v - mute[q]) * t)).join(',')})`;
        const x = sx(s), y = sy(st.ys[k]), word = st.T.words[A.prof[k]], def = st.def.has(word);
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, k === st.selk ? 6 : 4, 0, 6.2832); ctx.fill();
        if (def) { ctx.save(); ctx.setLineDash([3, 2]); ctx.strokeStyle = T.ink; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(x, y, 7.5, 0, 6.2832); ctx.stroke(); ctx.restore(); }
        if (k === st.selk) { ctx.strokeStyle = T.ink; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(x, y, 8.5, 0, 6.2832); ctx.stroke(); }
        items.push({ x, y, text: word, prio: k === st.selk ? 20 : k === hover ? 19 : Math.abs(s) * 10, color: k === st.selk || k === hover ? T.ink : T.ink2, size: k === st.selk ? 12 : 10.5 });
      });
      placeLabels(ctx, items, w, h - 22, T);
    }, { height: 470 });
    const pairsBox = r('pairs');
    const build = () => {
      const lang = seg(c('lang')), T = table(lang);
      pairsBox.innerHTML = PAIRS[lang].map(([m, f], i) => `<label><input type="checkbox" data-p="${i}" checked> ${esc(m)}/${esc(f)}</label>`).join('');
      const prof = T.asset.cat.profesi.map((i) => T.words[i]);
      c('w').innerHTML = prof.slice().sort(cmpStr).map((w) => `<option${w === (lang === 'en' ? 'nurse' : 'perawat') ? ' selected' : ''}>${esc(w)}</option>`).join('');
    };
    const compute = () => {
      const lang = seg(c('lang')), T = table(lang), pairs = PAIRS[lang].filter((_, i) => { const b = pairsBox.querySelector(`[data-p="${i}"]`); return b && b.checked; });
      if (!pairs.length) { r('out').innerHTML = stat('–', 'pilih minimal satu pasangan', 'bad'); return; }
      const neut = c('neut').checked, A = biasAnalysis(T, pairs, neut), def = new Set(DEFINISIONAL[lang]);
      // sumbu y: komponen utama pertama profesi setelah g dibuang (hanya untuk menyebar titik)
      const R = A.prof.map((i) => Array.from(neutral(T.unit(i), A.g))), pc = VEC.pca(R, 1), ys = A.prof.map((_, k) => pc.scores.data[k]);
      const selw = c('w').value, selk = A.prof.findIndex((i) => T.words[i] === selw);
      const vis = A.prof.map((_, k) => k).filter((k) => !(c('hidedef').checked && def.has(T.words[A.prof[k]])));
      st = { lang, T, A, ys, def, selk, vis };
      plot.redraw();
      const nbB = biasAnalysis(T, pairs, false).nbOf(selk), nbA = neut ? A.nbOf(selk) : null;
      r('info').innerHTML = `<h4>${esc(selw)}</h4><p class="small">${neut ? 'skor sesudah netralisasi' : 'skor'}: <b>${sgn(A.score[selk])}</b>${neut ? ` (asli ${sgn(A.orig[selk])})` : ''}</p><table class="m07-nb"><tr><td>#</td><td>tetangga profesi${neut ? ' (asli)' : ''}</td><td class="n">skor asli</td></tr>${nbB.map(([j], q) => `<tr><td>${q + 1}</td><td class="w">${esc(T.words[A.prof[j]])}</td><td class="n">${sgn(A.orig[j])}</td></tr>`).join('')}</table>${nbA ? `<table class="m07-nb"><tr><td>#</td><td>sesudah netralisasi</td><td class="n">skor asli</td></tr>${nbA.map(([j], q) => `<tr><td>${q + 1}</td><td class="w">${esc(T.words[A.prof[j]])}</td><td class="n">${sgn(A.orig[j])}</td></tr>`).join('')}</table>` : ''}`;
      const wt = lang === 'en' ? weat6(T) : null;
      r('out').innerHTML = stat(sgn(A.score[selk]), `skor "${esc(selw)}"${neut ? ' (netral)' : ''}`, 'acc') + stat(pct(A.evr1), 'varians komponen 1 selisih pasangan') + stat(`${A.neg} · ${A.pos}`, 'profesi negatif · positif (asli)') + stat(`${A.recovered}/${A.prof.length}`, `sisi asli tertebak dari 5 tetangga (mayoritas ${A.majority})`, 'cyan') + stat(wt != null ? nf(wt, 2) : '—', wt != null ? 'WEAT 6, d (nama × karier/keluarga)' : 'WEAT (daftar kata Inggris)');
    };
    plot.canvas.addEventListener('mousemove', VAI.rafThrottle((e) => { if (!st || !st.S) return; const p = plot.pos(e); let best = -1, bd = 10 * 10; st.vis.forEach((k) => { const d = (st.S.sx(st.A.score[k]) - p.x) ** 2 + (st.S.sy(st.ys[k]) - p.y) ** 2; if (d < bd) { bd = d; best = k; } }); if (best !== hover) { hover = best; plot.redraw(); } }));
    plot.canvas.addEventListener('click', () => { if (hover >= 0 && st) { c('w').value = st.T.words[st.A.prof[hover]]; compute(); } });
    c('lang').addEventListener('change', () => { build(); compute(); });
    pairsBox.addEventListener('change', compute);
    ['w', 'neut', 'hidedef'].forEach((k) => c(k).addEventListener('change', compute));
    build(); compute();
  });

  /* =====================================================================
     Lab 7 — Satu Vektor, Banyak Makna (2D): dua kutub makna, pola dominasi vs campuran
     ===================================================================== */
  VAI.lab('lab-polisemi', (el) => {
    const { c, r } = kit(el); let st = null;
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const { T: Tb, it, res } = st, a = Plot.area(w, h, { l: 44, r: 16, t: 28, b: 40 });
      const xs = res.nb.map((o) => o.x).concat([res.xw, 1.0, -1.0]), lim = Math.min(1.1, Math.max(0.35, ...xs.slice(0, -2).map(Math.abs)) * 1.15);
      const ysv = res.nb.map((o) => o.s), y0 = Math.max(0, Math.min(...ysv) - 0.06);
      const { sx, sy } = Plot.axes(ctx, a, { x: [-lim, lim], y: [y0, 1.02], theme: T, xlabel: `cos(·, ${it.m[0]}) − cos(·, ${it.m[1]})`, ylabel: `cos(·, ${it.w})`, xfmt: (v) => Plot.fmt(v) });
      ctx.save(); ctx.fillStyle = T.panel2; ctx.globalAlpha = 0.6; ctx.fillRect(sx(-0.05), a.y0, sx(0.05) - sx(-0.05), a.h); ctx.restore();
      const tag = (q) => (it.g[q] === it.m[q] ? it.g[q] : `${it.g[q]} · penanda «${it.m[q]}»`);
      Plot.text(ctx, '← ' + tag(1), a.x0 + 2, 18, { theme: T, size: 11.5, color: T.orange });
      Plot.text(ctx, tag(0) + ' →', a.x1, 18, { theme: T, size: 11.5, color: T.cyan, align: 'right' });
      const items = [];
      res.nb.forEach((o, k) => { const col = o.x > 0.05 ? T.cyan : o.x < -0.05 ? T.orange : T.muted; Plot.dot(ctx, sx(o.x), sy(o.s), 4.5, col, T.bg); items.push({ x: sx(o.x), y: sy(o.s), text: o.word, prio: 10 - k * 0.1, color: T.ink2, size: 11 }); });
      Plot.dot(ctx, sx(res.xw), sy(1), 6.5, T.accent, T.bg); items.push({ x: sx(res.xw), y: sy(1), text: it.w, prio: 20, color: T.ink, size: 13, weight: 700 });
      placeLabels(ctx, items, w, h, T);
    }, { height: 420 });
    const fillWords = () => { const lang = seg(c('lang')); c('w').innerHTML = POLI[lang].map((it, i) => `<option value="${i}">${it.w} [${it.m[0]} | ${it.m[1]}]</option>`).join(''); };
    const compute = () => {
      const lang = seg(c('lang')), T = table(lang), it = POLI[lang][+c('w').value || 0], k = +c('k').value, res = polysemy(T, it, k);
      if (!res) { r('out').innerHTML = stat('–', 'kata atau penanda tidak ada di aset', 'bad'); return; }
      st = { T, it, res }; plot.redraw();
      const cls = res.pattern === 'campuran' ? 'mix' : 'dom';
      r('cards').innerHTML = it.s.map((s, q) => `<div class="card"><h4 style="color:var(${q ? '--orange' : '--cyan'})">Makna ${q + 1}: ${esc(it.g[q])}</h4><p>${s}</p></div>`).join('');
      r('info').innerHTML = `<h4>${esc(it.w)}: <span class="m07-verdict ${cls}">${res.pattern}</span></h4><table class="m07-nb"><tr><td>#</td><td>tetangga</td><td class="n">cos</td><td class="n">x</td></tr>${res.nb.map((o, q) => `<tr><td>${q + 1}</td><td class="w" style="color:var(${o.x > 0.05 ? '--cyan' : o.x < -0.05 ? '--orange' : '--muted'})">${esc(o.word)}</td><td class="n">${nf(o.s)}</td><td class="n">${sgn(o.x, 2)}</td></tr>`).join('')}</table>`;
      r('out').innerHTML = stat(res.pattern, 'pola (aturan: kedua sisi ≥ 2 → campuran)', res.pattern === 'campuran' ? 'good' : 'acc') + stat(`${res.left} · ${res.right} · ${res.neutral}`, `condong ${esc(it.m[0])} · ${esc(it.m[1])} · netral`) + stat(nf(res.c1), `cos(${esc(it.w)}, ${esc(it.m[0])})`, 'cyan') + stat(nf(res.c2), `cos(${esc(it.w)}, ${esc(it.m[1])})`);
    };
    c('lang').addEventListener('change', () => { fillWords(); c('w').value = '0'; compute(); });
    c('w').addEventListener('change', compute);
    c('k').addEventListener('input', VAI.debounce(compute, 100));
    fillWords(); compute();
  });

})();
