/* =========================================================================
   M37 · World Model & Vision-Language-Action — lab interaktif
   hero-m37 · lab-world-model-grid · lab-token-aksi · lab-lengan-3d · lab-dua-sistem · lab-peta-embodied
   Sumber angka: dihitung di browser dari resep riset R37 §7 (RNG SIM.rng = mulberry32 = project/llm_mini/rng.py)
   dan aset nyata assets/models/tabel-embodied.js (sidecar R37, 30 baris bersumber, dicek 24 Des 2026).
   Inti komputasi murni ada di VAI.m37.{grid, tok, arm, dua, emb}; VAI.m37.selftest() mencocokkannya dengan
   vektor uji riset (Python: modules/m37-world-model-vla/code/*.py).
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m37 = VAI.m37 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 0) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const nfx = (v, d = 4) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const visibleObs = (el, cb) => { const io = new IntersectionObserver((es) => cb(es[es.length - 1].isIntersecting), { rootMargin: '80px' }); io.observe(el); return io; };
  const lab = (id, fn, o) => VAI.lab(id, fn, o);

  /* =====================================================================
     INTI KOMPUTASI (murni, tanpa DOM) — diuji selftest terhadap vektor riset R37 §7
     ===================================================================== */
  const npRound = (x) => SIM.npRound(x, 0); // round() Python: setengah ke genap (62,5 → 62)

  /* ---------- Lab 37.1: dunia kotak + world model tabular (R37 §7.1) ---------- */
  const MAP = ['....#G', '.#....', '.#.A#.', '..IA..', '.#IA#.', 'S..A..'];
  const GW = 6, GH = 6, ACT = [[0, -1], [1, 0], [0, 1], [-1, 0]], NAMA = '^>v<';
  const cellAt = (x, y) => MAP[y][x];
  const bebas = (x, y) => x >= 0 && x < GW && y >= 0 && y < GH && cellAt(x, y) !== '#';
  const START = [0, 5], GOAL = [5, 0];
  const isGoal = (s) => s[0] === GOAL[0] && s[1] === GOAL[1];
  const sk = (s) => s[1] * GW + s[0];                 // kunci keadaan (bilangan bulat)
  const FREE = []; for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) if (bebas(x, y) && !(x === GOAL[0] && y === GOAL[1])) FREE.push([x, y]);
  /** dinamika nyata (disembunyikan dari model): dinding, es (+1 kotak bila berhasil pindah), angin (naik 1), G menyerap */
  const realStep = (s, a) => {
    if (isGoal(s)) return s;
    let [x, y] = s; const [dx, dy] = ACT[a]; let moved = false;
    if (bebas(x + dx, y + dy)) { x += dx; y += dy; moved = true; }
    if (moved && cellAt(x, y) === 'I' && bebas(x + dx, y + dy)) { x += dx; y += dy; }
    if (!(x === GOAL[0] && y === GOAL[1]) && cellAt(x, y) === 'A' && bebas(x, y - 1)) y -= 1;
    return [x, y];
  };
  /** prior "fisika naif": tahu dinding, tidak tahu es dan angin */
  const naiveStep = (s, a) => { if (isGoal(s)) return s; const [x, y] = s, [dx, dy] = ACT[a]; return bebas(x + dx, y + dy) ? [x + dx, y + dy] : [x, y]; };
  /** koleksi n transisi; SELALU 4 tarikan RNG per sampel (s, a, u, v) agar urutan sama dengan Python */
  const collect = (n, seed, slip = 0) => {
    const r = SIM.rng(seed), data = [];
    for (let i = 0; i < n; i++) {
      const s = FREE[r.int(0, FREE.length - 1)], a = r.int(0, 3), u = r.uniform(), v = r.uniform();
      const aReal = u < slip ? (v < 0.5 ? (a + 1) % 4 : (a + 3) % 4) : a;
      data.push([s, a, realStep(s, aReal)]);
    }
    return data;
  };
  /** world model tabular: hitung transisi; argmax hitungan, seri → (x, y) terkecil; belum teramati → prior naif */
  const tabular = (data) => {
    const c = new Map();
    data.forEach(([s, a, s2]) => { const k = sk(s) * 4 + a; let d = c.get(k); if (!d) c.set(k, (d = new Map())); const k2 = sk(s2); d.set(k2, (d.get(k2) || 0) + 1); });
    const predict = (s, a) => {
      if (isGoal(s)) return s;
      const d = c.get(sk(s) * 4 + a); if (!d) return naiveStep(s, a);
      let best = -1, arg = null;
      d.forEach((cnt, k2) => { const p = [k2 % GW, Math.floor(k2 / GW)]; if (cnt > best || (cnt === best && (p[0] < arg[0] || (p[0] === arg[0] && p[1] < arg[1])))) { best = cnt; arg = p; } });
      return arg;
    };
    const seen = (s, a) => c.has(sk(s) * 4 + a);
    let nSeen = 0, nOk = 0;
    FREE.forEach((s) => { for (let a = 0; a < 4; a++) { if (seen(s, a)) nSeen++; const p = predict(s, a), q = realStep(s, a); if (p[0] === q[0] && p[1] === q[1]) nOk++; } });
    const seenCell = (s) => { let k = 0; for (let a = 0; a < 4; a++) if (seen(s, a)) k++; return k; };
    return { predict, seen, seenCell, nSeen, nOk, total: 4 * FREE.length };
  };
  /** rencana terpendek DI DALAM model (BFS, ekspansi aksi 0..3) */
  const bfsPlan = (model, start) => {
    const prev = new Map([[sk(start), null]]), q = [start]; let found = isGoal(start);
    for (let qi = 0; qi < q.length && !found; qi++) {
      const s = q[qi];
      for (let a = 0; a < 4; a++) { const s2 = model.predict(s, a), k = sk(s2); if (!prev.has(k)) { prev.set(k, [s, a]); q.push(s2); if (isGoal(s2)) found = true; } }
    }
    // Python memeriksa GOAL saat dikeluarkan dari antrean; hasil BFS sama karena G hanya ditambah sekali
    if (!prev.has(sk(GOAL))) return null;
    const plan = []; let k = sk(GOAL);
    while (prev.get(k) !== null) { const [s, a] = prev.get(k); plan.push(a); k = sk(s); }
    return plan.reverse();
  };
  const rollout = (step, s, plan) => { const tr = [s]; plan.forEach((a) => { s = step(s, a); tr.push(s); }); return tr; };
  const man = (p, q) => Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]);
  /** kurva galat: 300 urutan 12 aksi acak (seed 2024), rata-rata Manhattan(rollout model, rollout nyata) setelah k langkah */
  const errorCurve = (model, K = 12, Mn = 300, seed = 2024) => {
    const r = SIM.rng(seed), tot = new Float64Array(K + 1);
    for (let m = 0; m < Mn; m++) {
      const s0 = FREE[r.int(0, FREE.length - 1)], seq = []; for (let k = 0; k < K; k++) seq.push(r.int(0, 3));
      let pm = s0, pr = s0; seq.forEach((a, k) => { pm = model.predict(pm, a); pr = realStep(pr, a); tot[k + 1] += man(pm, pr); });
    }
    return Array.from(tot.slice(1), (t) => t / Mn);
  };
  /** MPC: rencanakan ulang dari keadaan NYATA tiap langkah, jalankan aksi pertama saja */
  const mpc = (model, start, maxSteps = 30) => {
    let s = start; const path = [s], acts = [];
    for (let i = 0; i < maxSteps && !isGoal(s); i++) { const plan = bfsPlan(model, s); if (!plan || !plan.length) break; acts.push(plan[0]); s = realStep(s, plan[0]); path.push(s); }
    return { path, acts };
  };
  /** satu skenario lengkap lab (dipakai lab, hero, dan selftest) */
  const gridRun = (n, seed, slip) => {
    const model = tabular(collect(n, seed, slip)), plan = bfsPlan(model, START);
    const pred = plan ? rollout(model.predict, START, plan) : null, real = plan ? rollout(realStep, START, plan) : null;
    let div = null; if (plan) for (let k = 0; k < pred.length; k++) if (man(pred[k], real[k])) { div = k; break; }
    return { model, plan, planStr: plan ? plan.map((a) => NAMA[a]).join('') : null, pred, real, div, mpc: mpc(model, START) };
  };
  M.grid = { MAP, FREE, START, GOAL, NAMA, realStep, naiveStep, collect, tabular, bfsPlan, rollout, errorCurve, mpc, run: gridRun, isGoal };

  /* ---------- Lab 37.2: aksi menjadi token (R37 §7.2) ---------- */
  const sinyal = (t) => 0.6 * Math.sin(2 * Math.PI * 0.5 * t) + 0.3 * Math.sin(2 * Math.PI * 1.3 * t + 0.7);
  /** gaya RT-1/RT-2: B interval seragam di [lo, hi]; nilai tepat hi masuk bin B−1 */
  const encode = (a, B, lo = -1, hi = 1) => Math.min(Math.floor((Math.min(hi, Math.max(lo, a)) - lo) / ((hi - lo) / B)), B - 1);
  const decode = (i, B, lo = -1, hi = 1) => lo + (i + 0.5) * ((hi - lo) / B);
  /** meniru prismatic/vla/action_tokenizer.py (OpenVLA): 256 TEPI linspace(−1, 1, 256) → 255 interval dan 255 pusat */
  const OV_EDGES = Array.from({ length: 256 }, (_, i) => (i === 255 ? 1 : -1 + i * (2 / 255)));
  const OV_CENT = Array.from({ length: 255 }, (_, i) => (OV_EDGES[i] + OV_EDGES[i + 1]) / 2);
  /** indeks pusat OpenVLA 0..254: np.digitize (bins[i-1] ≤ x < bins[i]) lalu dikurangi 1 dan dijepit */
  const openvlaIdx = (a) => { const x = Math.min(1, Math.max(-1, a)); let dig = 0; while (dig < 256 && OV_EDGES[dig] <= x) dig++; return Math.min(254, Math.max(0, dig - 1)); };
  const openvla = (a) => OV_CENT[openvlaIdx(a)];
  /** sampel t = k·(1/f), k < 2f (meniru np.arange(0, 2, 1/f)) → RMSE dan galat maks di titik sampel */
  const tokenStats = (f, B, ovla = false) => {
    const N = Math.round(2 * f), dt = 1 / f, ts = [], a = [], ah = [], idx = []; let se = 0, mx = 0;
    for (let k = 0; k < N; k++) { const t = k * dt, v = sinyal(t), i = ovla ? openvlaIdx(v) : encode(v, B), r = ovla ? OV_CENT[i] : decode(i, B), e = Math.abs(r - v); ts.push(t); a.push(v); ah.push(r); idx.push(i); se += e * e; if (e > mx) mx = e; }
    return { N, ts, a, ah, idx, rmse: Math.sqrt(se / N), maxErr: mx, batas: ovla ? 1 / 255 : 1 / B };
  };
  /** galat zero-order hold di antara sampel: grid halus 1000 Hz, t_s = floor(t·f)/f (R37 §11.1, zoh.py) */
  const zohRmse = (f, B, ovla = false, sig = sinyal, T = 2, fine = 1000) => {
    const n = Math.round(T * fine), st = 1 / fine; let se = 0;
    for (let k = 0; k < n; k++) { const tf = k * st, ts = Math.floor(tf * f) / f, v = sig(ts), e = (ovla ? openvla(v) : decode(encode(v, B), B)) - sig(tf); se += e * e; }
    return Math.sqrt(se / n);
  };
  const FAST = [{ dataset: 'BridgeV2', D: 7, f: 5, naif: 35, fast: 20 }, { dataset: 'DROID', D: 7, f: 15, naif: 105, fast: 29 }, { dataset: 'Bussing', D: 7, f: 20, naif: 140, fast: 28 }, { dataset: 'Shirt Fold', D: 14, f: 50, naif: 700, fast: 53 }];
  M.tok = { sinyal, encode, decode, openvla, tokenStats, zohRmse, FAST };

  /* ---------- Lab 37.3: lengan tiga sendi (R37 §7.3) ---------- */
  const L1 = 0.3, L2 = 0.35, L3 = 0.3, F_CTRL = 50, NSTEP = 200;
  const RANGE = [[-Math.PI, Math.PI], [-Math.PI / 2, Math.PI / 2], [-2.5, 0.5]];
  /** kinematika maju: θ1 yaw basis, θ2 pitch bahu, θ3 pitch siku → (x, y, z) ujung lengan, meter */
  const fk = (q) => { const r = L2 * Math.cos(q[1]) + L3 * Math.cos(q[1] + q[2]); return [r * Math.cos(q[0]), r * Math.sin(q[0]), L1 + L2 * Math.sin(q[1]) + L3 * Math.sin(q[1] + q[2])]; };
  /** titik sendi untuk menggambar: dasar, bahu, siku, ujung */
  const joints = (q) => { const c1 = Math.cos(q[0]), s1 = Math.sin(q[0]), e = L2 * Math.cos(q[1]), ez = L1 + L2 * Math.sin(q[1]); return [[0, 0, 0], [0, 0, L1], [e * c1, e * s1, ez], fk(q)]; };
  const reference = (n = NSTEP) => Array.from({ length: n }, (_, k) => { const t = k / F_CTRL; return [0.8 * Math.sin(2 * Math.PI * t / 4), 0.6 + 0.3 * Math.sin(2 * Math.PI * t / 2), -1.0 + 0.4 * Math.cos(2 * Math.PI * t / 4)]; });
  const quantJoint = (q, B) => q.map((v, j) => { const [lo, hi] = RANGE[j], d = (hi - lo) / B, i = Math.min(Math.floor((Math.min(hi, Math.max(lo, v)) - lo) / d), B - 1); return lo + (i + 0.5) * d; });
  /** token aksi: target sendi absolut dikuantisasi B bin, diperbarui f_tok kali per detik, ditahan (zero-order hold) */
  const srcTokens = (ref, B, fTok) => { const hold = npRound(F_CTRL / fTok); return ref.map((_, k) => quantJoint(ref[Math.floor(k / hold) * hold], B)); };
  /** gaya action expert: potongan kontinu 50 Hz (H = 50, dijalankan 25), tiap potongan + offset N(0, σ²) per sendi. BUKAN model flow matching. */
  const srcExpert = (ref, sigma, seed = 7, execute = 25) => {
    const r = SIM.rng(seed), out = new Array(ref.length);
    for (let c0 = 0; c0 < ref.length; c0 += execute) { const off = [r.normal(), r.normal(), r.normal()].map((v) => v * sigma); for (let k = c0; k < Math.min(ref.length, c0 + execute); k++) out[k] = ref[k].map((v, j) => v + off[j]); }
    return out;
  };
  /** galat ujung lengan (mm), RMS jerk beda hingga orde 3 (m/s³, 197 titik), loncatan maks antar-langkah (mm) */
  const armMetrics = (qx, qr) => {
    const p = qx.map(fk), pr = qr.map(fk), dt3 = (1 / F_CTRL) ** 3; let se = 0, mx = 0, js = 0, step = 0;
    p.forEach((v, k) => { const e = Math.hypot(v[0] - pr[k][0], v[1] - pr[k][1], v[2] - pr[k][2]); se += e; if (e > mx) mx = e; if (k) { const d = Math.hypot(v[0] - p[k - 1][0], v[1] - p[k - 1][1], v[2] - p[k - 1][2]); if (d > step) step = d; } });
    for (let k = 0; k + 3 < p.length; k++) { let s2 = 0; for (let c = 0; c < 3; c++) { const j = (p[k + 3][c] - 3 * p[k + 2][c] + 3 * p[k + 1][c] - p[k][c]) / dt3; s2 += j * j; } js += s2; }
    return { errMean: (se / p.length) * 1000, errMax: mx * 1000, jerk: Math.sqrt(js / (p.length - 3)), loncat: step * 1000, p, pr };
  };
  M.arm = { L1, L2, L3, F_CTRL, NSTEP, RANGE, fk, joints, reference, quantJoint, srcTokens, srcExpert, armMetrics };

  /* ---------- Lab 37.4: sistem lambat & sistem cepat (R37 §7.4) ---------- */
  /** mode potongan: rencana k diminta t_k = k/f1, dari pengamatan obs_k = round(k·f2/f1), tiba ceil((t_k + L)·f2 − 1e-9), berlaku obs_k ≤ j < obs_k + H */
  const chunkMode = (f1, L, f2, H, T = 10) => {
    const n = npRound(T * f2), plans = [];
    for (let k = 0; k / f1 < T; k++) { const obs = npRound((k * f2) / f1), arr = Math.ceil((k / f1 + L) * f2 - 1e-9); plans.push({ k, obs, arr, end: obs + H }); }
    const cover = new Int32Array(n).fill(-1); // indeks rencana terbaru yang berlaku di tick j (−1 = kosong)
    plans.forEach((p, i) => { for (let j = Math.max(0, p.arr); j < Math.min(n, p.end); j++) cover[j] = i; });
    const first = plans[0].arr; let kosong = 0, firstStarve = null;
    for (let j = first; j < n; j++) if (cover[j] < 0) { kosong++; if (firstStarve === null) firstStarve = j; }
    return { n, plans, cover, startup: first, frac: n > first ? kosong / (n - first) : 1, firstStarve: firstStarve === null ? null : firstStarve / f2, lhs: 1 / f1 + L, rhs: H / f2 };
  };
  /** mode laten: perencana tunggal, periode efektif P = max(1/f1, L) */
  const latentMode = (f1, L, f2) => { const P = Math.max(1 / f1, L); return { P, steps: f2 * P, ageMin: L, ageMax: P + L }; };
  M.dua = { chunkMode, latentMode };

  /* ---------- Lab 37.5: aset tabel-embodied ---------- */
  const embRows = () => ((VAI.assets && VAI.assets['tabel-embodied']) || { rows: [] }).rows;
  const embYear = (r) => +String(r.tanggal).slice(0, 4);
  const embFilter = (rows, o = {}) => rows.filter((r) => {
    if (o.jenis && o.jenis !== 'semua' && !String(r.jenis).toLowerCase().includes(o.jenis.toLowerCase())) return false;
    if (o.bobot === 'terbuka' && r.bobot !== 'terbuka') return false;
    if (o.bobot === 'tertutup' && !(r.bobot === 'terbatas' || r.bobot === 'tertutup')) return false;
    const y = embYear(r); if (o.y0 && y < o.y0) return false; if (o.y1 && y > o.y1) return false;
    if (o.q) { const q = o.q.toLowerCase(), hay = [r.nama, r.organisasi, r.jenis, r.keluaran, r.ukuran, r.lisensi].join(' ').toLowerCase(); if (!hay.includes(q)) return false; }
    return true;
  });
  /** tanggal "2026-11" diurutkan sebagai tanggal 1 */
  const embDate = (r) => { const p = String(r.tanggal).split('-').map(Number); return new Date(Date.UTC(p[0], (p[1] || 1) - 1, p[2] || 1)).getTime(); };
  M.emb = { rows: embRows, filter: embFilter, year: embYear, date: embDate };

  /* ---------- selftest: nilai acuan dari riset R37 §7 dan sidecar (Python), bukan dari kode ini ---------- */
  M.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol = 0) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    const G = M.grid, L = 'lab-world-model-grid';
    row(L, 'jumlah sel bebas (selain G)', G.FREE.length, 29);
    const r0 = G.run(0, 7, 0), r10 = G.run(10, 7, 0), r25 = G.run(25, 7, 0), r100 = G.run(100, 7, 0), r400 = G.run(400, 7, 0);
    row(L, 'n=0: prediksi benar /116', r0.model.nOk, 94); row(L, 'n=0: rencana', r0.planStr, '^^>>^^>>>^');
    row(L, 'n=0: akhir nyata', r0.real[r0.real.length - 1].join(','), '3,0'); row(L, 'n=0: menyimpang di langkah', r0.div, 4);
    row(L, 'n=0: MPC (langkah)', r0.mpc.path.length - 1, 8);
    row(L, 'n=10: teramati / benar', r10.model.nSeen * 1000 + r10.model.nOk, 10 * 1000 + 96); row(L, 'n=10: rencana', r10.planStr, '^^>>>^>>^');
    row(L, 'n=25: teramati / benar', r25.model.nSeen * 1000 + r25.model.nOk, 21 * 1000 + 100); row(L, 'n=25: akhir nyata (tiba)', r25.real[r25.real.length - 1].join(','), '5,0');
    row(L, 'n=100: teramati / benar', r100.model.nSeen * 1000 + r100.model.nOk, 67 * 1000 + 108); row(L, 'n=100: rencana', r100.planStr, '^^>>^>>^');
    row(L, 'n=400: teramati / benar', r400.model.nSeen * 1000 + r400.model.nOk, 111 * 1000 + 116);
    const five = G.collect(5, 7).map(([s, a, s2]) => `${s}|${a}|${s2}`).join(' ');
    row(L, 'lima sampel pertama seed 7', five, '0,0|0|0,0 2,3|1|3,2 3,3|2|3,3 5,4|2|5,5 5,1|2|5,2');
    const c0 = G.errorCurve(r0.model), c100 = G.errorCurve(r100.model);
    row(L, 'kurva galat n=0, k=1', c0[0], 0.2033, 5e-5); row(L, 'kurva galat n=0, k=12', c0[11], 1.26, 5e-5); row(L, 'kurva galat n=100, k=12', c100[11], 0.36, 5e-5);
    row(L, 'kurva galat n=400 semua 0', Math.max(...G.errorCurve(r400.model)), 0);
    const s50 = G.run(50, 7, 0.2), s200 = G.run(200, 7, 0.2);
    row(L, 'slip 0,2 n=50: benar /116', s50.model.nOk, 97); row(L, 'slip 0,2 n=50: rencana', s50.planStr, '^^>>^>>>^'); row(L, 'slip 0,2 n=200: benar /116', s200.model.nOk, 99);

    const T = M.tok, K = 'lab-token-aksi';
    row(K, 'B=8: titik uji → bin', [-1, -0.3, 0, 0.26, 0.999, 1].map((x) => T.encode(x, 8)).join(','), '0,2,4,5,7,7');
    row(K, 'B=8: 0,26 → 0,375', T.decode(T.encode(0.26, 8), 8), 0.375, 1e-12);
    [[5, 4, 0.108336, 0.180464], [5, 256, 0.002408, 0.003551], [10, 16, 0.037518, 0.05604], [20, 64, 0.007698, 0.013375], [50, 16, 0.034026, 0.061572], [50, 256, 0.002403, 0.003881]].forEach(([f, B, rm, mx]) => { const s = T.tokenStats(f, B); row(K, `f=${f}, B=${B}: RMSE`, s.rmse, rm, 1.5e-6); row(K, `f=${f}, B=${B}: galat maks`, s.maxErr, mx, 1.5e-6); });
    row(K, 'OpenVLA roundtrip', [-1, -0.5, 0, 0.3, 0.9999, 1].map((x) => T.openvla(x).toFixed(6)).join(','), '-0.996078,-0.501961,0.000000,0.298039,0.996078,0.996078');
    row(K, 'ZOH B=64 f=5 (grid 1000 Hz)', T.zohRmse(5, 64), 0.2164, 5e-5); row(K, 'ZOH B=64 f=50', T.zohRmse(50, 64), 0.0233, 5e-5);
    row(K, 'token/detik D=14, f=50 (FAST naif)', 14 * 50, 700);

    const A = M.arm, R = 'lab-lengan-3d', ref = A.reference();
    [[[0, 0, 0], [0.65, 0, 0.3]], [[0, Math.PI / 2, 0], [0, 0, 0.95]], [[Math.PI / 2, 0, -Math.PI / 2], [0, 0.35, 0]], [[0.5, 0.3, -0.8], [0.524481, 0.286525, 0.259604]], [[-1, 1, -2], [0.189752, -0.295522, 0.342074]]].forEach(([q, e]) => { const p = A.fk(q); row(R, `FK [${q.map((v) => +v.toFixed(4)).join(', ')}]`, Math.max(...p.map((v, i) => Math.abs(v - e[i]))), 0, 1e-6); });
    row(R, 'ref[100] = (0; 0,6; −1,4)', Math.max(Math.abs(ref[100][0]), Math.abs(ref[100][1] - 0.6), Math.abs(ref[100][2] + 1.4)), 0, 1e-9);
    row(R, 'RMS jerk referensi (m/s³)', A.armMetrics(ref, ref).jerk, 5.195, 5e-4);
    const mt = A.armMetrics(A.srcTokens(ref, 256, 5), ref);
    row(R, 'token B256 5 Hz: galat rata-rata (mm)', mt.errMean, 54.478, 5e-4); row(R, 'token B256 5 Hz: galat maks (mm)', mt.errMax, 173.8, 5e-4); row(R, 'token B256 5 Hz: RMS jerk', mt.jerk, 11319.151, 5e-3); row(R, 'token B256 5 Hz: loncatan maks (mm)', mt.loncat, 175.544, 5e-4);
    row(R, 'token B256 50 Hz: galat rata-rata (mm)', A.armMetrics(A.srcTokens(ref, 256, 50), ref).errMean, 4.502, 5e-4);
    row(R, 'token B64 10 Hz: galat rata-rata (mm)', A.armMetrics(A.srcTokens(ref, 64, 10), ref).errMean, 30.723, 5e-4);
    const me = A.armMetrics(A.srcExpert(ref, 0.02, 7), ref);
    row(R, 'expert σ 0,02: galat rata-rata (mm)', me.errMean, 19.065, 5e-4); row(R, 'expert σ 0,02: RMS jerk', me.jerk, 1558.807, 5e-3);
    row(R, 'expert σ 0: loncatan maks (mm)', A.armMetrics(A.srcExpert(ref, 0, 7), ref).loncat, 19.092, 5e-4);

    const D = M.dua, S = 'lab-dua-sistem';
    [[2, 0.073, 50, 50, 4, 0, null], [2, 0.086, 50, 50, 5, 0, null], [0.8, 0.073, 50, 50, 4, 0.2621, 1], [1, 0.073, 50, 50, 4, 0.0726, 1], [5, 0.25, 50, 50, 13, 0, null], [2, 0.6, 50, 50, 30, 0.1915, 1], [10, 0.0639, 120, 16, 8, 0.3322, 0.1333], [8, 0.15, 200, 50, 30, 0.198, 0.25]].forEach(([f1, Lt, f2, H, st, fr, fs]) => {
      const c = D.chunkMode(f1, Lt, f2, H), tag = `(${f1}; ${Lt}; ${f2}; ${H})`;
      row(S, `${tag} startup (tick)`, c.startup, st); row(S, `${tag} fraksi kosong`, c.frac, fr, 5e-5); row(S, `${tag} kosong pertama (s)`, c.firstStarve === null ? -1 : c.firstStarve, fs === null ? -1 : fs, 5e-5);
    });
    const lt = D.latentMode(8, 0.15, 200); row(S, 'laten (8; 0,15; 200): langkah per keputusan', lt.steps, 30, 1e-9); row(S, 'laten (10; 0,0639; 120): umur maks (s)', D.latentMode(10, 0.0639, 120).ageMax, 0.1639, 1e-9);

    const E = M.emb, P = 'lab-peta-embodied', rows = E.rows();
    row(P, 'jumlah baris aset', rows.length, 30); row(P, 'bobot "terbuka"', rows.filter((r) => r.bobot === 'terbuka').length, 12);
    row(P, 'bobot "tertutup" / "terbatas"', rows.filter((r) => r.bobot === 'tertutup').length * 100 + rows.filter((r) => r.bobot === 'terbatas').length, 9 * 100 + 4);
    row(P, 'jenis mengandung "VLA"', E.filter(rows, { jenis: 'VLA' }).length, 15); row(P, 'jenis mengandung "world model"', E.filter(rows, { jenis: 'world model' }).length, 11);
    row(P, 'jenis tepat "WAM"', rows.filter((r) => r.jenis === 'WAM').length, 2); row(P, 'tanggal 2026', E.filter(rows, { y0: 2026, y1: 2026 }).length, 8);
    row(P, 'terbuka dan tanggal ≥ 2025', E.filter(rows, { bobot: 'terbuka', y0: 2025 }).length, 9);
    return out;
  };

  /* =====================================================================
     Penggambar papan dunia kotak (dipakai hero dan Lab 37.1)
     ===================================================================== */
  const ARROW = ['↑', '→', '↓', '←'];
  /** jelaskan efek dunia nyata untuk satu langkah: dinding, es, angin */
  const explainStep = (s, a) => {
    let [x, y] = s; const [dx, dy] = ACT[a], out = []; let moved = false;
    if (bebas(x + dx, y + dy)) { x += dx; y += dy; moved = true; } else out.push('menabrak dinding atau tepi');
    if (moved && cellAt(x, y) === 'I' && bebas(x + dx, y + dy)) { x += dx; y += dy; out.push('es menggelincirkan agent satu kotak lagi'); }
    if (!(x === GOAL[0] && y === GOAL[1]) && cellAt(x, y) === 'A' && bebas(x, y - 1)) out.push('angin mendorongnya naik satu kotak');
    return out;
  };
  /** papan 6×6 di (x0, y0) berukuran bs piksel. o: { world (es/angin tampak), seen (fungsi sel → 0..4), theme } → cs */
  const drawBoard = (ctx, x0, y0, bs, o) => {
    const th = o.theme, cs = bs / GW;
    for (let y = 0; y < GH; y++) for (let x = 0; x < GW; x++) {
      const ch = cellAt(x, y), px = x0 + x * cs, py = y0 + y * cs;
      ctx.fillStyle = th.panel2; ctx.fillRect(px, py, cs, cs);
      if (o.seen) { const k = o.seen([x, y]); if (k) { ctx.globalAlpha = 0.1 + 0.13 * k; ctx.fillStyle = th.accent; ctx.fillRect(px, py, cs, cs); ctx.globalAlpha = 1; } }
      if (ch === '#') { ctx.fillStyle = th.dark ? th.line2 : th.faint; ctx.fillRect(px + 1, py + 1, cs - 2, cs - 2); }
      if (o.world && ch === 'I') { ctx.globalAlpha = 0.28; ctx.fillStyle = th.cyan; ctx.fillRect(px, py, cs, cs); ctx.globalAlpha = 0.6; ctx.strokeStyle = th.cyan; ctx.lineWidth = 1; ctx.beginPath(); for (let k = 1; k < 4; k++) { ctx.moveTo(px + (k * cs) / 4, py + cs - 3); ctx.lineTo(px + (k * cs) / 4 + cs / 6, py + 3); } ctx.stroke(); ctx.globalAlpha = 1; }
      if (o.world && ch === 'A') { ctx.save(); ctx.globalAlpha = 0.55; Plot.arrow(ctx, px + cs / 2, py + cs * 0.82, px + cs / 2, py + cs * 0.2, th.yellow, Math.max(5, cs * 0.22), Math.max(1.4, cs * 0.06)); ctx.restore(); }
      if (ch === 'S' || ch === 'G') { const fz = Math.max(10, cs * 0.3); if (ch === 'G') { ctx.globalAlpha = 0.18; ctx.fillStyle = th.green; ctx.fillRect(px, py, cs, cs); ctx.globalAlpha = 1; } Plot.text(ctx, ch, px + cs - 3, ch === 'G' ? py + fz + 1 : py + cs - 3, { theme: th, size: fz, weight: 750, align: 'right', color: ch === 'G' ? th.green : th.ink2 }); } // S kanan bawah, G kanan atas: tidak dilewati lintasan
    }
    ctx.strokeStyle = th.line2; ctx.lineWidth = 1;
    for (let k = 0; k <= GW; k++) { ctx.beginPath(); ctx.moveTo(x0 + k * cs + 0.5, y0); ctx.lineTo(x0 + k * cs + 0.5, y0 + bs); ctx.stroke(); ctx.beginPath(); ctx.moveTo(x0, y0 + k * cs + 0.5); ctx.lineTo(x0 + bs, y0 + k * cs + 0.5); ctx.stroke(); }
    return cs;
  };
  /** lintasan di papan; off = geser piksel agar dua lintasan berdampingan tidak saling menutup */
  const drawPath = (ctx, x0, y0, cs, path, n, o) => {
    if (!path || path.length < 2) return;
    const P = (s) => [x0 + (s[0] + 0.5) * cs + (o.off || 0), y0 + (s[1] + 0.5) * cs + (o.off || 0)];
    ctx.save(); ctx.strokeStyle = o.color; ctx.lineWidth = o.width || 2.5; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.globalAlpha = o.alpha == null ? 1 : o.alpha;
    if (o.dash) ctx.setLineDash(o.dash);
    ctx.beginPath(); const m = Math.min(path.length - 1, n); let p = P(path[0]); ctx.moveTo(p[0], p[1]);
    for (let k = 1; k <= m; k++) { p = P(path[k]); ctx.lineTo(p[0], p[1]); }
    ctx.stroke(); ctx.setLineDash([]);
    if (o.dots) for (let k = 1; k <= m; k++) { const q = P(path[k]); Plot.dot(ctx, q[0], q[1], o.dots, o.color); }
    ctx.restore();
  };
  const ringAt = (ctx, x0, y0, cs, s, color) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x0 + (s[0] + 0.5) * cs + 3, y0 + (s[1] + 0.5) * cs + 3, cs * 0.38, 0, 6.2832); ctx.stroke(); ctx.restore(); };
  const fmtS = (s) => `(${s[0]}, ${s[1]})`;

  /* =====================================================================
     HERO — dunia kotak: rencana open-loop di kepala model vs MPC (n = 0, prior "fisika naif")
     ===================================================================== */
  lab('hero-m37', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi dunia kotak 6 kali 6: rencana 10 langkah dari model yang benar pada 94 dari 116 pasangan menyimpang di langkah 4 dan berakhir di (3, 0); dengan rencana ulang tiap langkah (MPC) agent tiba di G dalam 8 langkah.');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), run = M.grid.run(0, 7, 0);
    const mpcPlans = []; { let s = START; for (let i = 0; i < run.mpc.acts.length; i++) { mpcPlans.push(rollout(run.model.predict, s, bfsPlan(run.model, s))); s = run.mpc.path[i + 1]; } }
    let w = 400, h = 320, phase = 0, t = 0, timer = 0, visible = true;
    const LEN = [run.plan.length, run.mpc.path.length - 1];
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); cap.textContent = w < 460 ? 'Dihitung di browser · Lab 37.1' : 'Dihitung di browser dari model tabular n = 0 · coba sendiri di Lab 37.1'; draw(); };
    function draw() {
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const narrow = w < 470, fs = narrow ? 12 : 13, pad = 14, capH = 34;
      Plot.text(ctx, Plot.fitText(ctx, ['Rencana di kepala model vs dunia nyata', 'Rencana model vs dunia nyata'], w - 2 * pad, { size: fs + 2, weight: 700, theme: th }), pad, 24, { theme: th, size: fs + 2, weight: 700, color: th.ink });
      const status = phase === 0 ? `Open-loop: rencana ${run.planStr} · langkah ${Math.min(t, LEN[0])}/${LEN[0]}` : `MPC: rencanakan ulang tiap langkah · langkah ${Math.min(t, LEN[1])}`;
      Plot.text(ctx, Plot.fitText(ctx, [status, phase === 0 ? `Open-loop · langkah ${Math.min(t, LEN[0])}/${LEN[0]}` : `MPC · langkah ${Math.min(t, LEN[1])}`], w - 2 * pad, { size: fs - 1, theme: th, mono: true }), pad, 44, { theme: th, size: fs - 1, color: th.muted, mono: true });
      const top = 56, textW = narrow ? 0 : Math.min(230, w * 0.42), bs = Math.max(120, Math.min(h - top - capH - (narrow ? 44 : 8), w - 2 * pad - textW - (narrow ? 0 : 18)));
      const bx = narrow ? (w - bs) / 2 : pad, by = top;
      const cs = drawBoard(ctx, bx, by, bs, { world: true, theme: th });
      if (phase === 0) {
        drawPath(ctx, bx, by, cs, run.pred, t, { color: th.violet, dash: [5, 4], off: -3, width: 2.4 });
        drawPath(ctx, bx, by, cs, run.real, t, { color: th.accent, off: 3, width: 3.2 });
        if (run.div !== null && t >= run.div) ringAt(ctx, bx, by, cs, run.real[run.div], th.red);
        const pos = run.real[Math.min(t, run.real.length - 1)]; Plot.dot(ctx, bx + (pos[0] + 0.5) * cs + 3, by + (pos[1] + 0.5) * cs + 3, cs * 0.16, th.accent, th.panel);
      } else {
        drawPath(ctx, bx, by, cs, run.real, 99, { color: th.muted, dash: [3, 4], off: 3, width: 1.6, alpha: 0.6 });
        const k = Math.min(t, LEN[1]);
        if (k < LEN[1] && mpcPlans[k]) drawPath(ctx, bx, by, cs, mpcPlans[k], 99, { color: th.violet, dash: [5, 4], off: -3, width: 2.2 });
        drawPath(ctx, bx, by, cs, run.mpc.path, k, { color: th.green, off: 3, width: 3.2 });
        const pos = run.mpc.path[k]; Plot.dot(ctx, bx + (pos[0] + 0.5) * cs + 3, by + (pos[1] + 0.5) * cs + 3, cs * 0.16, th.green, th.panel);
      }
      const lines = [
        [`model benar ${run.model.nOk}/116 pasangan (${nf((100 * run.model.nOk) / 116, 0)}%)`, th.ink2],
        [phase === 0 ? (t >= LEN[0] ? `open-loop berakhir di ${fmtS(run.real[run.real.length - 1])}: gagal` : 'ungu = dibayangkan, merah muda = nyata') : (t >= LEN[1] ? `MPC tiba di G dalam ${LEN[1]} langkah` : 'ungu = rencana baru dari posisi nyata'), phase === 0 && t >= LEN[0] ? th.red : phase === 1 && t >= LEN[1] ? th.green : th.muted],
      ];
      if (narrow) lines.forEach(([s, c], i) => Plot.text(ctx, Plot.fitText(ctx, [s], w - 2 * pad, { size: fs - 1, theme: th }), w / 2, by + bs + 16 + i * 16, { theme: th, size: fs - 1, align: 'center', color: c }));
      else {
        const tx = bx + bs + 18; let ty = by + 16;
        const leg = [[th.violet, 'rencana di kepala model', [5, 4]], [phase === 0 ? th.accent : th.green, phase === 0 ? 'lintasan nyata (open-loop)' : 'lintasan nyata (MPC)'], [th.red, 'langkah pertama menyimpang', null, true]];
        leg.forEach(([c, s, dash, ring]) => { ctx.save(); ctx.strokeStyle = c; ctx.lineWidth = ring ? 2 : 2.6; if (ring) { ctx.beginPath(); ctx.arc(tx + 8, ty - 4, 5, 0, 6.2832); ctx.stroke(); } else { if (dash) ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(tx, ty - 4); ctx.lineTo(tx + 18, ty - 4); ctx.stroke(); } ctx.restore(); Plot.text(ctx, Plot.fitText(ctx, [s], textW - 26, { size: 12, theme: th }), tx + 26, ty, { theme: th, size: 12, color: th.ink2 }); ty += 20; });
        ty += 8; Plot.text(ctx, 'es: tergelincir 1 kotak lagi', tx, ty, { theme: th, size: 12, color: th.cyan }); ty += 18; Plot.text(ctx, 'angin: terdorong naik 1 kotak', tx, ty, { theme: th, size: 12, color: th.yellow }); ty += 26;
        lines.forEach(([s, c]) => { Plot.text(ctx, Plot.fitText(ctx, [s, s.replace(' pasangan', '')], textW, { size: 12.5, weight: 650, theme: th }), tx, ty, { theme: th, size: 12.5, weight: 650, color: c }); ty += 20; });
      }
    }
    const loop = () => {
      clearTimeout(timer); if (!visible) return;
      if (t < LEN[phase]) { t++; draw(); timer = setTimeout(loop, 520); return; }
      draw(); timer = setTimeout(() => { phase = 1 - phase; t = 0; draw(); timer = setTimeout(loop, 700); }, 2200);
    };
    if (reduced()) { phase = 0; t = LEN[0]; }
    new ResizeObserver(size).observe(el);
    visibleObs(el, (v) => { visible = v; if (v && !reduced()) loop(); else clearTimeout(timer); });
    window.addEventListener('vai:theme', draw);
    size();
  }, { eager: true });

  /* =====================================================================
     Lab 37.1 — World Model di Dunia Kotak (2D, simulasi)
     ===================================================================== */
  const N_OPS = [0, 10, 25, 50, 100, 200, 400];
  lab('lab-world-model-grid', (el) => {
    const { c, r } = kit(el); let st = null, anim = null, gridP = null, curveP = null;
    const cache = new Map();
    const runFor = (n, seed, slip) => { const k = `${n}|${seed}|${slip}`; if (!cache.has(k)) { const ru = M.grid.run(n, seed, slip); ru.curve = M.grid.errorCurve(ru.model); cache.set(k, ru); } return cache.get(k); };
    const syncOut = () => setOut(c('n'), String(N_OPS[+c('n').value]));
    gridP = Plot.mount(r('grid'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const gap = 18, bs = Math.min(300, (w - gap) / 2), x1 = (w - 2 * bs - gap) / 2, x2 = x1 + bs + gap, y0 = 24, ru = st.ru;
      const narrow = bs < 220, need = Math.round(y0 + bs + (bs < 200 ? 54 : 40));
      if (Math.abs(need - h) > 2) requestAnimationFrame(() => gridP.setHeight(need));
      Plot.text(ctx, Plot.fitText(ctx, ['Dunia nyata (es, angin, dinding)', 'Dunia nyata'], bs, { size: 12.5, weight: 650, theme: th }), x1, 16, { theme: th, size: 12.5, weight: 650, color: th.ink });
      Plot.text(ctx, Plot.fitText(ctx, ['Di kepala model (arsiran = teramati)', 'Di kepala model'], bs, { size: 12.5, weight: 650, theme: th }), x2, 16, { theme: th, size: 12.5, weight: 650, color: th.violet });
      const cs = drawBoard(ctx, x1, y0, bs, { world: true, theme: th });
      drawBoard(ctx, x2, y0, bs, { world: false, theme: th, seen: ru.model.seenCell });
      const kOpen = Math.min(st.k, st.anim == null ? 99 : st.anim);
      if (st.mode === 'mpc') {
        const k = st.anim == null ? ru.mpc.path.length - 1 : Math.min(st.anim, ru.mpc.path.length - 1);
        if (ru.plan) drawPath(ctx, x1, y0, cs, ru.real, 99, { color: th.muted, dash: [3, 4], off: 3, width: 1.5, alpha: 0.55 });
        if (st.anim != null && k < ru.mpc.path.length - 1) { const s = ru.mpc.path[k], p = bfsPlan(ru.model, s); if (p) { const tr = rollout(ru.model.predict, s, p); drawPath(ctx, x1, y0, cs, tr, 99, { color: th.violet, dash: [5, 4], off: -3, width: 2.2 }); drawPath(ctx, x2, y0, cs, tr, 99, { color: th.violet, dash: [5, 4], off: -3, width: 2.2 }); } }
        drawPath(ctx, x1, y0, cs, ru.mpc.path, k, { color: th.green, off: 3, width: 3.2, dots: narrow ? 0 : 2.2 });
        const pos = ru.mpc.path[k]; Plot.dot(ctx, x1 + (pos[0] + 0.5) * cs + 3, y0 + (pos[1] + 0.5) * cs + 3, cs * 0.16, th.green, th.panel);
      } else if (ru.plan) {
        drawPath(ctx, x1, y0, cs, ru.pred, kOpen, { color: th.violet, dash: [5, 4], off: -3, width: 2.4 });
        drawPath(ctx, x2, y0, cs, ru.pred, kOpen, { color: th.violet, dash: [5, 4], off: -3, width: 2.4 });
        if (st.mode === 'nyata') {
          drawPath(ctx, x1, y0, cs, ru.real, kOpen, { color: th.accent, off: 3, width: 3.2 });
          if (ru.div !== null && kOpen >= ru.div) ringAt(ctx, x1, y0, cs, ru.real[ru.div], th.red);
          const pos = ru.real[Math.min(kOpen, ru.real.length - 1)]; Plot.dot(ctx, x1 + (pos[0] + 0.5) * cs + 3, y0 + (pos[1] + 0.5) * cs + 3, cs * 0.15, th.accent, th.panel);
        }
      }
      const ly = y0 + bs + 18, items = st.mode === 'mpc' ? [{ label: 'lintasan MPC', color: th.green }, { label: 'open-loop (pembanding)', color: th.muted, dash: [3, 4] }] : [{ label: 'rencana di kepala model', color: th.violet, dash: [5, 4] }].concat(st.mode === 'nyata' ? [{ label: 'lintasan nyata', color: th.accent }] : []);
      Plot.legendWrap(ctx, items, x1, ly, 2 * bs + gap, th);
    }, { height: 360 });
    curveP = Plot.mount(r('curve'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const ru = st.ru, cmp = runFor(400, st.seed, st.slip), c0 = runFor(0, st.seed, st.slip);
      const series = [{ y: ru.curve, color: th.accent, label: `n = ${st.n}` }];
      if (st.n !== 400) series.push({ y: cmp.curve, color: th.green, label: 'n = 400', dash: [6, 4] });
      if (st.n !== 0) series.push({ y: c0.curve, color: th.muted, label: 'n = 0', dash: [2, 4] });
      const rows = Plot.legendRows(ctx, series.map((s) => ({ label: s.label, color: s.color, dash: s.dash })), w - 70, th).length;
      const a = Plot.area(w, h, { l: 46, r: 14, t: 18 + 16 * rows, b: 38 }), ymax = Math.max(1.3, ...series.flatMap((s) => s.y)) * 1.05;
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, 12], y: [0, ymax], xticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], xlabel: 'panjang rollout k (langkah)', ylabel: 'galat (kotak)', theme: th });
      const xs = Array.from({ length: 12 }, (_, i) => i + 1);
      series.slice().reverse().forEach((s) => Plot.line(ctx, xs, s.y, sx, sy, { color: s.color, width: s === series[0] ? 2.6 : 1.8, dash: s.dash }));
      ru.curve.forEach((v, i) => Plot.dot(ctx, sx(i + 1), sy(v), i + 1 === st.k ? 4.5 : 2.4, th.accent));
      Plot.vline(ctx, a, sx(st.k), th.line2, [3, 3]);
      const v = ru.curve[st.k - 1], tx = sx(st.k) + (st.k > 9 ? -8 : 8);
      Plot.text(ctx, `k = ${st.k}: ${nf(v, 2)}`, tx, Math.max(a.y0 + 12, sy(v) - 10), { theme: th, size: 12, weight: 650, color: th.ink, align: st.k > 9 ? 'right' : 'left' });
      Plot.legendWrap(ctx, series.map((s) => ({ label: s.label, color: s.color, dash: s.dash })), a.x0, 14, w - 70, th);
    }, { height: 230 });
    const info = () => {
      const ru = st.ru;
      if (!ru.plan) return `<h4>Model tidak menemukan rencana</h4><p class="small mb0">Di dalam model, G tidak bisa dicapai dari S: data berderau membuat beberapa transisi tercatat salah dan "menutup" jalan. Prediksi benar ${ru.model.nOk}/116, lebih buruk dari prior tanpa data (94/116).</p>`;
      if (st.mode === 'rencana') return `<h4>Rencana di dalam model</h4><p class="small mb0"><code>${ru.planStr}</code> (${ru.plan.length} langkah). Menurut model, rencana ini tiba di G. Model tidak tahu apa pun yang tidak pernah ia amati. Klik "Jalankan di dunia nyata".</p>`;
      if (st.mode === 'mpc') { const m = ru.mpc, end = m.path[m.path.length - 1], ok = M.grid.isGoal(end), dev = m.path.slice(1).filter((s, i) => { const p = ru.model.predict(m.path[i], m.acts[i]); return p[0] !== s[0] || p[1] !== s[1]; }).length; return `<h4>MPC: ${m.path.length - 1} langkah, ${ok ? 'tiba di G' : 'berhenti di ' + fmtS(end)}</h4><p class="small mb0">Perencana dipanggil ${m.acts.length} kali, selalu dari keadaan nyata. ${dev} dari ${m.acts.length} langkah berbeda dari bayangan model, tetapi setiap kejutan langsung masuk ke rencana berikutnya, jadi galat tidak pernah bertumpuk.</p>`; }
      if (ru.div === null) return `<h4>Tidak ada penyimpangan</h4><p class="small mb0">Prediksi dan kenyataan sama di setiap langkah rencana <code>${ru.planStr}</code>. Untuk lintasan ini model sudah benar, walau ${116 - ru.model.nOk} pasangan lain masih salah.</p>`;
      const k = ru.div, s = ru.real[k - 1], a = ru.plan[k - 1], why = explainStep(s, a), end = ru.real[ru.real.length - 1], ok = M.grid.isGoal(end);
      return `<h4>Menyimpang di langkah ${k}</h4><p class="small mb0">Aksi ${ARROW[a]} dari ${fmtS(s)}: model membayangkan ${fmtS(ru.pred[k])}, dunia memberi ${fmtS(ru.real[k])} karena ${why.join(', lalu ')}. Sisa rencana dijalankan buta dari posisi yang salah dan berakhir di ${fmtS(end)}: ${ok ? 'kebetulan tetap tiba di G' : '<b>gagal</b>'}.</p>`;
    };
    const readout = () => {
      const ru = st.ru, end = ru.plan ? ru.real[ru.real.length - 1] : null, ok = end && M.grid.isGoal(end), mp = ru.mpc, mEnd = mp.path[mp.path.length - 1];
      r('out').innerHTML = stat(`${ru.model.nSeen}/116`, 'pasangan (s, a) teramati') + stat(`${ru.model.nOk}/116`, `prediksi benar (${nf((100 * ru.model.nOk) / 116, 0)}%)`, 'acc') + stat(ru.plan ? `<code>${ru.planStr}</code>` : '—', ru.plan ? `rencana (${ru.plan.length} langkah)` : 'tidak ada rencana') + stat(end ? `${fmtS(end)} ${ok ? '✓' : '✗'}` : '—', 'akhir nyata (open-loop)', end ? (ok ? 'good' : 'bad') : '') + stat(mp.acts.length ? `${mp.path.length - 1} ${M.grid.isGoal(mEnd) ? '→ G' : '→ ' + fmtS(mEnd)}` : '—', 'langkah MPC', M.grid.isGoal(mEnd) ? 'good' : 'bad') + stat(`${nf(ru.curve[st.k - 1], 2)}`, `galat setelah k = ${st.k} (kotak)`, 'cyan');
      r('info').innerHTML = info();
    };
    const stopAnim = () => { if (anim) { clearTimeout(anim); anim = null; } st.anim = null; };
    const compute = () => {
      const n = N_OPS[+c('n').value], seed = +c('seed').value, slip = +c('slip').value, k = +c('k').value;
      const mode = st ? st.mode : 'nyata';
      st = { n, seed, slip, k, mode, ru: runFor(n, seed, slip), anim: null };
      if (anim) { clearTimeout(anim); anim = null; }
      gridP.redraw(); curveP.redraw(); readout();
    };
    const animate = (mode) => {
      stopAnim(); st.mode = mode; const ru = st.ru, L = mode === 'mpc' ? ru.mpc.path.length - 1 : ru.plan ? ru.plan.length : 0;
      readout();
      if (reduced() || !L) { gridP.redraw(); return; }
      st.anim = 0; gridP.redraw();
      const tick = () => { st.anim++; gridP.redraw(); if (st.anim < L) anim = setTimeout(tick, 260); else { anim = null; st.anim = null; gridP.redraw(); } };
      anim = setTimeout(tick, 260);
    };
    c('plan').addEventListener('click', () => animate('rencana'));
    c('run').addEventListener('click', () => animate('nyata'));
    c('mpc').addEventListener('click', () => animate('mpc'));
    c('n').addEventListener('input', syncOut);
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.matches('input[type=range]')) compute(); }, 30));
    syncOut(); compute();
  });

  /* =====================================================================
     Lab 37.2 — Aksi menjadi Token (2D)
     ===================================================================== */
  lab('lab-token-aksi', (el) => {
    const { c, r } = kit(el); let st = null, sigP = null, barP = null;
    const fine = Array.from({ length: 401 }, (_, i) => (2 * i) / 400), fineV = fine.map(M.tok.sinyal);
    sigP = Plot.mount(r('sig'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const legItems = [{ label: 'lintasan kontinu', color: th.ink2 }, { label: 'sampel dikirim', color: th.ink, mark: 'dot' }, { label: 'aksi setelah decode (ditahan)', color: th.orange }];
      const nLeg = Plot.legendRows(ctx, legItems, w - 56, th).length, top = 14 + 16 * nLeg + 4;
      const s = st.s, a = Plot.area(w, 216 + top, { l: 44, r: 12, t: top, b: 34 });
      // potongan pertama: H langkah
      const tH = Math.min(2, st.H / st.f), { sx, sy } = Plot.axes(ctx, a, { x: [0, 2], y: [-1, 1], xlabel: 'waktu (detik)', ylabel: 'aksi a(t)', theme: th, yticks: [-1, -0.5, 0, 0.5, 1] });
      ctx.save(); ctx.globalAlpha = 0.09; ctx.fillStyle = th.orange; ctx.fillRect(sx(0), a.y0, sx(tH) - sx(0), a.h); ctx.restore();
      Plot.text(ctx, Plot.fitText(ctx, [`potongan pertama: H = ${st.H} langkah`, `H = ${st.H}`], Math.max(40, sx(tH) - sx(0) - 6), { size: 11, theme: th }), sx(0) + 4, a.y0 + 12, { theme: th, size: 11, color: th.orange });
      if (!st.ov && st.B <= 32) { ctx.save(); ctx.strokeStyle = th.line; ctx.setLineDash([2, 4]); for (let i = 1; i < st.B; i++) { const y = sy(-1 + (2 * i) / st.B); ctx.beginPath(); ctx.moveTo(a.x0, y); ctx.lineTo(a.x1, y); ctx.stroke(); } ctx.restore(); }
      Plot.line(ctx, fine, fineV, sx, sy, { color: th.ink2, width: 1.6 });
      ctx.save(); ctx.strokeStyle = th.orange; ctx.lineWidth = 2.2; ctx.beginPath();
      s.ts.forEach((t, k) => { const x0 = sx(t), x1 = sx(k + 1 < s.N ? s.ts[k + 1] : 2), y = sy(s.ah[k]); if (k === 0) ctx.moveTo(x0, y); else ctx.lineTo(x0, y); ctx.lineTo(x1, y); });
      ctx.stroke(); ctx.restore();
      const rr = s.N > 60 ? 1.8 : 2.8; s.ts.forEach((t, k) => Plot.dot(ctx, sx(t), sy(s.a[k]), rr, th.ink));
      Plot.legendWrap(ctx, legItems, a.x0, 14, w - 56, th);
      // pita token potongan pertama
      const n = Math.min(st.H, s.N), toks = s.idx.slice(0, n).map((i) => ({ text: String(i), color: th.orange }));
      const ty = a.y1 + 46; Plot.text(ctx, Plot.fitText(ctx, [`Token potongan pertama, 1 dimensi (${n} token; × D = ${st.D} dimensi → ${n * st.D} token)`, `Token potongan pertama (${n} × ${st.D} = ${n * st.D})`, `${n} × ${st.D} = ${n * st.D} token`], w - 12, { size: 12, weight: 650, theme: th }), 6, ty + 4, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const res = Plot.tokens(ctx, toks, 6, ty + 14, w - 12, { theme: th, size: 11.5, colors: [th.orange] });
      const need = Math.ceil(ty + 14 + res.height + 10); if (Math.abs(need - h) > 2) requestAnimationFrame(() => sigP.setHeight(need));
    }, { height: 330 });
    barP = Plot.mount(r('bars'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const narrow = w < 600, pw = narrow ? w : (w - 24) / 2, ph = 190, s = st.s;
      // panel galat (skala log)
      Plot.text(ctx, 'Galat (skala log)', 4, 14, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const a = { x0: 48, y0: 26, x1: pw - 8, y1: ph - 30 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      const { sy } = Plot.axes(ctx, a, { x: [0, 3], y: [1e-3, 0.5], ylog: true, xticks: [], theme: th, grid: true });
      const vals = [[s.rmse, 'RMSE sampel', th.orange], [s.maxErr, 'galat maks', th.yellow], [st.zoh, 'di antara sampel', th.red]];
      const bw = a.w / 3;
      vals.forEach(([v, lab0, col], i) => { const x = a.x0 + i * bw + bw * 0.2, y = sy(Math.max(1e-3, v)); ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = col; Plot.rrect(ctx, x, y, bw * 0.6, a.y1 - y, 3); ctx.fill(); ctx.restore(); Plot.text(ctx, nfx(v, 4), x + bw * 0.3, y - 4, { theme: th, size: 11, align: 'center', color: th.ink }); Plot.text(ctx, Plot.fitText(ctx, [lab0, lab0.split(' ')[0]], bw - 2, { size: 11, theme: th }), x + bw * 0.3, a.y1 + 15, { theme: th, size: 11, align: 'center' }); });
      const yb = sy(s.batas); ctx.save(); ctx.strokeStyle = th.ink2; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(a.x0, yb); ctx.lineTo(a.x1, yb); ctx.stroke(); ctx.restore();
      Plot.legend(ctx, [{ label: Plot.fitText(ctx, [`batas Δ/2 = ${nfx(s.batas, 6)}`, `Δ/2 = ${nfx(s.batas, 4)}`], pw - 170, { size: 12, theme: th }), color: th.ink2, dash: [5, 4] }], Math.max(120, pw - 190), 14, th);
      // panel token per detik
      const ox = narrow ? 0 : pw + 24, oy = narrow ? ph + 6 : 0;
      Plot.text(ctx, 'Token per detik (potongan 1 detik)', ox + 4, oy + 14, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const items = [{ label: `D ${st.D} × f ${st.f}`, value: st.D * st.f, color: th.orange, note: narrow || st.D * st.f > 400 ? 'naif' : 'naif (pilihanmu)' }];
      if (!st.fast) items.push({ label: '7 × 50 Hz', value: 350, color: th.muted, note: narrow ? '' : 'lengan tunggal' }, { label: '14 × 50 Hz', value: 700, color: th.muted, note: narrow ? '' : 'lengan ganda' }, { label: '7 × ±6 Hz', value: 42, color: th.muted, note: narrow ? 'OpenVLA' : 'OpenVLA (turunan)' });
      if (st.fast) M.tok.FAST.forEach((q) => { items.push({ label: `${q.dataset}`, value: q.naif, color: th.orange, note: 'naif' }); items.push({ label: 'FAST', value: q.fast, color: getComputedStyle(document.documentElement).getPropertyValue('--m37-exp').trim() || th.cyan, note: `(${nfx(q.naif / q.fast, 1)}×)` }); });
      const rowH = 18, gap = 4, hb = Plot.hbars(ctx, { x0: ox, x1: ox + pw - (narrow ? 0 : 60), y0: oy + 26, y1: oy + 26 + items.length * (rowH + gap) }, items, { max: Math.max(700, st.D * st.f), labelW: narrow ? 96 : 104, rowH, gap, fmt: (v) => nf(v, 0), theme: th });
      const need = Math.ceil(narrow ? ph + 6 + 30 + hb.height + 8 : Math.max(ph, 30 + hb.height + 8)); if (Math.abs(need - h) > 2) requestAnimationFrame(() => barP.setHeight(need));
    }, { height: 200 });
    const compute = () => {
      const B = 2 ** +c('b').value, f = +(c('f').dataset.value || 10), D = +c('d').value, H = +c('h').value, ov = c('ov').checked, fast = c('fast').checked;
      r('ctrl-b').style.display = ov ? 'none' : '';
      const s = M.tok.tokenStats(f, B, ov), zoh = M.tok.zohRmse(f, B, ov), Beff = ov ? 255 : B;
      st = { B: Beff, f, D, H, ov, fast, s, zoh };
      sigP.redraw(); barP.redraw();
      const dp = (v) => nf(v, v < 0.01 ? 6 : 4);
      r('out').innerHTML = stat(nf(s.rmse, 4), 'RMSE di titik sampel', 'acc') + stat(`${dp(s.maxErr)} ≤ ${dp(s.batas)}`, 'galat maks ≤ batas Δ/2') + stat(nf(zoh, 4), 'RMSE di antara sampel (ZOH, grid 1000 Hz)', 'bad') + stat(nf(D * f, 0), `token per detik (D·f = ${D} × ${f})`, 'cyan') + stat(nf(D * H, 0), `token per potongan (D·H = ${D} × ${H})`) + stat(nf(D * f * Math.log2(ov ? 256 : B), 0), `bit per detik (log₂ ${ov ? 256 : B} = ${Math.log2(ov ? 256 : B)} bit/token)`);
    };
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab 37.3 — Lengan Robot Mengikuti Aksi (3D, simulasi)
     Koordinat robot (x, y, z; z ke atas) → three.js (x, z, −y; Y ke atas)
     ===================================================================== */
  const cssVar = (n, fb) => (getComputedStyle(document.documentElement).getPropertyValue(n).trim() || fb);
  lab('lab-lengan-3d', (el) => {
    const { c, r } = kit(el), A = M.arm, ref = A.reference();
    const v = V3.create(el.querySelector('.v3-host'), { height: 400, grid: { size: 3, div: 12 }, camera: [2.2, 1.5, 1.8], help: 'Seret: putar · Scroll: zoom · Tombol rumah: sudut awal' });
    const THREE = v ? v.THREE : null, UP = THREE ? new THREE.Vector3(0, 1, 0) : null, tmpA = THREE ? new THREE.Vector3() : null, tmpB = THREE ? new THREE.Vector3() : null;
    let st = null, arms = [], playing = !reduced(), t = 0, lastPlot = 0, thetaP = null;
    const P = (p, oy) => [p[0], p[2], -(p[1] + oy)];
    const segVal = (n) => c(n).dataset.value;
    const setLink = (m, a, b) => { tmpA.set(a[0], a[1], a[2]); tmpB.set(b[0], b[1], b[2]); m.position.copy(tmpA).add(tmpB).multiplyScalar(0.5); const d = tmpB.sub(tmpA), L = d.length(); m.scale.set(1, Math.max(1e-6, L), 1); m.quaternion.setFromUnitVectors(UP, d.normalize()); };
    const poseArms = () => { const k = Math.floor(t) % A.NSTEP; arms.forEach((arm) => { const J = A.joints(arm.q[k]).map((p) => P(p, arm.oy)); for (let i = 0; i < 3; i++) setLink(arm.links[i], J[i], J[i + 1]); arm.dots.forEach((s, i) => s.position.set(J[i + 1][0], J[i + 1][1], J[i + 1][2])); }); };
    const build = () => {
      if (!v) return;
      v.clear(); arms = [];
      const narrow = el.clientWidth < 560, box = new THREE.Box3(), cyl = new THREE.CylinderGeometry(1, 1, 1, 14);
      st.srcs.forEach((s) => {
        const pref = ref.map((q) => P(A.fk(q), s.oy)), pex = s.q.map((q) => P(A.fk(q), s.oy));
        v.line(pref, { color: '--muted', dashed: true, dash: 0.025, gap: 0.018, opacity: 0.8 });
        v.line(pex, { color: s.color, opacity: 0.95 });
        v.box({ size: [0.2, 0.03, 0.2], pos: P([0, 0, 0.015], s.oy), color: '--line-2', edges: false });
        // tiap link: grup yang diskalakan sepanjang sumbunya (panjang) berisi silinder satuan berjari-jari tetap
        const linkObjs = [0.03, 0.024, 0.02].map((rad) => { const m = new THREE.Mesh(cyl, v.material({ color: s.color })); m.scale.set(rad, 1, rad); const g = new THREE.Group(); g.add(m); v.root.add(g); return g; });
        const dots = [0.034, 0.03, 0.04].map((rr, i) => v.sphere({ r: rr, pos: [0, 0, 0], color: i === 2 ? s.color : '--ink' }));
        arms.push({ q: s.q, oy: s.oy, links: linkObjs, dots });
        const lp = P([0, 0, 0.82], s.oy); v.label(narrow ? s.short : s.label, lp, { cls: 'small' });
        pref.concat(pex).forEach((p) => box.expandByPoint(new THREE.Vector3(p[0], p[1], p[2]))); box.expandByPoint(new THREE.Vector3(lp[0], lp[1] + 0.05, lp[2])); box.expandByPoint(new THREE.Vector3(0, 0, -s.oy));
      });
      poseArms();
      v.fit(box, narrow ? 1.12 : 1.02, st.srcs.length > 1 ? [1, 0.95, 0.28] : [1, 0.8, 0.55]);
    };
    if (v) v.onFrame((dt) => {
      if (!st) return;
      if (playing) t = (t + dt * A.F_CTRL * st.speed) % A.NSTEP;
      poseArms();
      const now = performance.now(); if (thetaP && now - lastPlot > 120) { lastPlot = now; thetaP.redraw(); }
    });
    thetaP = Plot.mount(r('theta'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const narrow = w < 560, pw = narrow ? w : w * 0.64, exp = cssVar('--m37-exp', th.cyan);
      const a = Plot.area(pw, 200, { l: 46, r: 10, t: 30, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 4], y: [-1, 1], xlabel: 'waktu (detik)', ylabel: 'θ1 (rad)', theme: th, yticks: [-1, -0.5, 0, 0.5, 1] });
      const ts = ref.map((_, k) => k / A.F_CTRL);
      Plot.line(ctx, ts, ref.map((q) => q[0]), sx, sy, { color: th.ink2, width: 1.6, dash: [5, 4] });
      st.srcs.forEach((s) => Plot.line(ctx, ts, s.q.map((q) => q[0]), sx, sy, { color: s.key === 'tok' ? th.orange : exp, width: 2, step: s.key === 'tok' }));
      Plot.vline(ctx, a, sx((Math.floor(t) % A.NSTEP) / A.F_CTRL), th.accent, [2, 3]);
      Plot.legendWrap(ctx, [{ label: 'acuan', color: th.ink2, dash: [5, 4] }].concat(st.srcs.map((s) => ({ label: s.key === 'tok' ? 'token' : 'expert', color: s.key === 'tok' ? th.orange : exp }))), a.x0, 14, a.w, th);
      // RMS jerk skala log
      const ox = narrow ? 0 : pw + 16, oy = narrow ? 210 : 0, bw0 = narrow ? w : w - pw - 16;
      Plot.text(ctx, 'RMS jerk (m/s³, skala log)', ox + 4, oy + 14, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const b = { x0: ox + 40, y0: oy + 26, x1: ox + bw0 - 6, y1: oy + 166 }; b.w = b.x1 - b.x0; b.h = b.y1 - b.y0;
      const bars = [['acuan', A.armMetrics(ref, ref).jerk, th.ink2]].concat(st.srcs.map((s) => [s.key === 'tok' ? 'token' : 'expert', s.m.jerk, s.key === 'tok' ? th.orange : exp]));
      const ys = Plot.axes(ctx, b, { x: [0, bars.length], y: [1, 1e5], ylog: true, xticks: [], theme: th }).sy, cw = b.w / bars.length;
      bars.forEach(([lab0, val, col], i) => { const x = b.x0 + i * cw + cw * 0.2, y = ys(Math.max(1, val)); ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = col; Plot.rrect(ctx, x, y, cw * 0.6, b.y1 - y, 3); ctx.fill(); ctx.restore(); Plot.text(ctx, nf(val, val < 100 ? 1 : 0), x + cw * 0.3, y - 4, { theme: th, size: 11, align: 'center', color: th.ink }); Plot.text(ctx, lab0, x + cw * 0.3, b.y1 + 15, { theme: th, size: 11, align: 'center' }); });
      const need = narrow ? 210 + 186 : 200; if (Math.abs(need - h) > 2) requestAnimationFrame(() => thetaP.setHeight(need));
    }, { height: 200 });
    const compute = () => {
      const src = segVal('src'), B = +segVal('b'), f = +segVal('f'), sigma = +c('sigma').value, speed = +c('speed').value;
      r('ctrl-b').style.display = src === 'exp' ? 'none' : ''; r('ctrl-f').style.display = src === 'exp' ? 'none' : ''; r('ctrl-s').style.display = src === 'tok' ? 'none' : '';
      const qTok = A.srcTokens(ref, B, f), qExp = A.srcExpert(ref, sigma, 7);
      const tok = { key: 'tok', q: qTok, m: A.armMetrics(qTok, ref), color: '--orange', label: `token (${B} bin, ${f} Hz)`, short: 'token' };
      const ex = { key: 'exp', q: qExp, m: A.armMetrics(qExp, ref), color: '--m37-exp', label: `expert (σ ${nfx(sigma, 3)})`, short: 'expert' };
      const srcs = src === 'both' ? [Object.assign(tok, { oy: -0.5 }), Object.assign(ex, { oy: 0.5 })] : [Object.assign(src === 'tok' ? tok : ex, { oy: 0 })];
      const prevKey = st ? st.key : '', key = `${src}|${B}|${f}|${sigma}`;
      st = { srcs, speed, key };
      if (key !== prevKey) build();
      const mm = (x) => nf(x, 1), out = [];
      srcs.forEach((s) => { const nm = s.key === 'tok' ? 'token' : 'expert', cls = s.key === 'tok' ? 'bad' : 'good'; out.push(stat(`${mm(s.m.errMean)} / ${mm(s.m.errMax)} mm`, `${nm}: galat ujung rata-rata / maks`, cls), stat(`${nf(s.m.jerk, s.m.jerk < 100 ? 1 : 0)} m/s³`, `${nm}: RMS jerk (acuan 5,2)`), stat(`${mm(s.m.loncat)} mm`, `${nm}: loncatan maks per 20 ms`)); });
      if (src !== 'exp') out.push(stat(nf(3 * f, 0), `token per detik di lab (3 sendi × ${f} Hz)`, 'cyan'));
      r('out').innerHTML = out.join('');
      const notes = [];
      if (src !== 'tok' && sigma === 0) notes.push('<b>σ = 0: batas ideal.</b> Potongan kontinu tanpa variasi identik dengan acuan: galat 0, jerk sama dengan acuan.');
      if (src !== 'exp' && f === 50 && B >= 64) notes.push(`<b>Token cepat juga bisa halus</b>, tetapi butuh D·50 token per detik: ${3 * 50} untuk 3 sendi di lab ini, 350 untuk lengan 7 dimensi.`);
      if (src !== 'exp' && f === 5) notes.push('Pada 5 Hz lengan oranye menahan perintah yang sama selama 10 langkah (200 ms), lalu melompat ke target baru: itu loncatan yang terlihat di grafik θ1 dan di jejak 3D.');
      if (src !== 'tok' && sigma > 0) notes.push(`Expert berganti potongan tiap 25 langkah (0,5 s). Di dalam potongan gerakannya mulus; galat datang dari offset acak σ = ${nfx(sigma, 3)} rad per potongan.`);
      r('info').innerHTML = `<h4>Apa yang terlihat</h4><p class="small mb0">${notes.join(' ')}</p>`;
      thetaP.redraw();
    };
    c('play').textContent = playing ? 'Jeda' : 'Putar';
    c('play').addEventListener('click', () => { playing = !playing; c('play').textContent = playing ? 'Jeda' : 'Putar'; });
    c('restart').addEventListener('click', () => { t = 0; playing = true; c('play').textContent = 'Jeda'; poseArms(); thetaP.redraw(); });
    el.addEventListener('change', (e) => { if (!e.target.closest || !e.target.closest('.btn-row')) compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.matches('input[type=range]')) compute(); }, 30));
    window.addEventListener('vai:theme', () => thetaP && thetaP.redraw());
    compute();
  });

  /* =====================================================================
     Lab 37.4 — Sistem Lambat & Sistem Cepat (2D, simulasi)
     ===================================================================== */
  const PRESET = {
    pi0: { f1: 2, L: 73, f2: 50, H: 50, mode: 'chunk', note: 'π0 pada robot 50 Hz: inferensi tiap 25 aksi (0,5 s), 73 ms on-board di RTX 4090 (arXiv 2410.24164).' },
    pi0off: { f1: 2, L: 86, f2: 50, H: 50, mode: 'chunk', note: 'π0 off-board: 86 ms termasuk 13 ms jaringan (arXiv 2410.24164).' },
    groot: { f1: 10, L: 63.9, f2: 120, H: 16, mode: 'chunk', note: 'GR00T N1: S2 10 Hz, S1 120 Hz, 63,9 ms per potongan 16 aksi di L40 (arXiv 2503.14734). Lab hanya meminjam angka ini; sistem nyata bisa menjalankan inferensi asinkron atau mengatur horizon eksekusi.' },
    helix: { f1: 8, L: 0, f2: 200, H: 50, mode: 'latent', note: 'Helix: S2 7–9 Hz (lab memakai 8), S1 200 Hz, antarmuka satu vektor laten (blog Figure). Latensi S2 tidak dinyatakan: L = 0 adalah titik awal, geser sendiri.' },
    gemini: { f1: 5, L: 250, f2: 50, H: 50, mode: 'chunk', note: 'Gemini Robotics: end-to-end ±250 ms, kendali efektif 50 Hz (arXiv 2503.20020). f₁ dan H tidak dinyatakan: lab memakai asumsi f₁ = 5 Hz dan H = 50.' },
  };
  lab('lab-dua-sistem', (el) => {
    const { c, r } = kit(el); let st = null, tP = null;
    const setSeg = (seg, val) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === val; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = val; };
    tP = Plot.mount(r('time'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const { f1, L, f2, H, mode } = st, exp = cssVar('--m37-exp', th.cyan), win = Math.min(6, Math.max(1.2, 3.2 / f1 + L));
      const a = { x0: 92, x1: w - 10, y0: 30, y1: 0 }; a.w = a.x1 - a.x0;
      const X = (s) => a.x0 + (s / win) * a.w, lane = (y, label) => Plot.text(ctx, Plot.fitText(ctx, label, 86, { size: 11.5, theme: th }), 4, y, { theme: th, size: 11.5, color: th.ink2 });
      // sumbu waktu (legenda di bawahnya, membungkus di layar sempit)
      const axisY = mode === 'chunk' ? a.y0 + 146 : a.y0 + 176;
      ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(a.x0, axisY + 0.5); ctx.lineTo(a.x1, axisY + 0.5); ctx.stroke();
      Plot.ticks(0, win, Math.max(3, Math.floor(a.w / 80))).forEach((s) => { ctx.strokeStyle = th.line; ctx.beginPath(); ctx.moveTo(X(s) + 0.5, a.y0 - 6); ctx.lineTo(X(s) + 0.5, axisY); ctx.stroke(); Plot.text(ctx, Plot.fmt(s) + ' s', X(s), axisY + 15, { theme: th, size: 11, align: 'center', mono: true }); });
      if (mode === 'chunk') {
        const sim = st.sim, ticksWin = Math.min(sim.n, Math.ceil(win * f2));
        lane(a.y0 + 14, ['perencana (S2)', 'perencana']);
        sim.plans.forEach((p) => { const t0 = p.k / f1; if (t0 > win) return; const x0 = X(t0), x1 = Math.max(x0 + 2, X(Math.min(win, t0 + L))); ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = th.violet; Plot.rrect(ctx, x0, a.y0 + 2, x1 - x0, 18, 3); ctx.fill(); ctx.restore(); });
        lane(a.y0 + 52, ['potongan (H)', 'potongan']);
        const rows = 4, rowH = 11;
        sim.plans.forEach((p, i) => { const s0 = p.obs / f2; if (s0 > win) return; const y = a.y0 + 34 + (i % rows) * (rowH + 3); const xo = X(s0), xa = X(Math.min(win, Math.max(s0, p.arr / f2))), xe = X(Math.min(win, p.end / f2)); ctx.save(); ctx.fillStyle = exp; ctx.globalAlpha = 0.25; ctx.fillRect(xo, y, Math.max(0, Math.min(xa, xe) - xo), rowH); ctx.globalAlpha = 0.85; if (xe > xa) ctx.fillRect(xa, y, xe - xa, rowH); ctx.restore(); });
        lane(a.y0 + 124, ['pengendali (S1)', 'pengendali']);
        const tw = a.w / ticksWin;
        for (let j = 0; j < ticksWin; j++) { const ok = sim.cover[j] >= 0, start = j < sim.startup; ctx.fillStyle = ok ? th.green : start ? th.muted : th.red; ctx.globalAlpha = start ? 0.5 : 0.9; ctx.fillRect(X(j / f2) + (tw > 3 ? 0.5 : 0), a.y0 + 104, Math.max(1, tw - (tw > 3 ? 1 : 0)), 30); }
        ctx.globalAlpha = 1;
      } else {
        const lt = st.lat, P = lt.P;
        lane(a.y0 + 14, ['perencana (S2)', 'perencana']);
        for (let t0 = 0; t0 <= win; t0 += P) { const x0 = X(t0), x1 = Math.max(x0 + 2, X(Math.min(win, t0 + Math.max(L, 0.004)))); ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = th.violet; Plot.rrect(ctx, x0, a.y0 + 2, x1 - x0, 18, 3); ctx.fill(); ctx.restore(); }
        lane(a.y0 + 70, ['umur rencana', 'umur']);
        // gergaji umur rencana: rencana dari pengamatan di t0 tiba di t0 + L, dipakai sampai rencana berikutnya tiba
        const ay0 = a.y0 + 34, ay1 = a.y0 + 134, amax = Math.max(0.05, P + L) * 1.15, Y = (v) => ay1 - (v / amax) * (ay1 - ay0);
        ctx.strokeStyle = th.line; ctx.beginPath(); ctx.moveTo(a.x0, Y(L)); ctx.lineTo(a.x1, Y(L)); ctx.moveTo(a.x0, Y(P + L)); ctx.lineTo(a.x1, Y(P + L)); ctx.stroke();
        ctx.save(); ctx.strokeStyle = exp; ctx.lineWidth = 2; ctx.beginPath(); let first = true;
        for (let t0 = 0; t0 <= win; t0 += P) { const ta = t0 + L, tb = Math.min(win, ta + P); if (ta > win) break; if (first) { ctx.moveTo(X(ta), Y(L)); first = false; } else ctx.lineTo(X(ta), Y(L)); ctx.lineTo(X(tb), Y(L + (tb - ta))); }
        ctx.stroke(); ctx.restore();
        Plot.text(ctx, `L = ${nfx(L, 3)} s`, a.x1 - 2, Y(L) - 4, { theme: th, size: 11, align: 'right', color: th.ink2 });
        Plot.text(ctx, `P + L = ${nfx(P + L, 3)} s`, a.x1 - 2, Y(P + L) - 4, { theme: th, size: 11, align: 'right', color: th.ink2 });
        lane(a.y0 + 160, ['pengendali (S1)', 'pengendali']);
        const ticksWin = Math.ceil(win * f2), tw = a.w / ticksWin;
        for (let j = 0; j < ticksWin; j++) { const start = j / f2 < L; ctx.fillStyle = start ? th.muted : th.green; ctx.globalAlpha = start ? 0.5 : 0.9; ctx.fillRect(X(j / f2) + (tw > 3 ? 0.5 : 0), a.y0 + 146, Math.max(1, tw - (tw > 3 ? 1 : 0)), 20); }
        ctx.globalAlpha = 1;
      }
      const legs = mode === 'chunk' ? [{ label: 'inferensi perencana', color: th.violet, mark: 'box' }, { label: 'potongan berlaku', color: exp, mark: 'box' }, { label: 'tick ada rencana', color: th.green, mark: 'box' }, { label: 'tick kosong', color: th.red, mark: 'box' }, { label: 'startup', color: th.muted, mark: 'box' }] : [{ label: 'inferensi perencana', color: th.violet, mark: 'box' }, { label: 'umur rencana yang dipakai', color: exp }, { label: 'tick (selalu ada vektor laten)', color: th.green, mark: 'box' }, { label: 'startup', color: th.muted, mark: 'box' }];
      const nl = Plot.legendWrap(ctx, legs, 8, axisY + 38, w - 16, th);
      const need = Math.ceil(axisY + 38 + 16 * (nl - 1) + 12); if (Math.abs(need - h) > 2) requestAnimationFrame(() => tP.setHeight(need));
    }, { height: 300 });
    const compute = () => {
      const f1 = +c('f1').value, L = +c('lat').value / 1000, f2 = +c('f2').value, H = +c('h').value, mode = c('mode').dataset.value || 'chunk';
      r('ctrl-h').style.display = mode === 'chunk' ? '' : 'none';
      st = { f1, L, f2, H, mode, sim: mode === 'chunk' ? M.dua.chunkMode(f1, L, f2, H) : null, lat: M.dua.latentMode(f1, L, f2) };
      tP.redraw();
      const ratio = f2 / f1;
      if (mode === 'chunk') {
        const s = st.sim, ok = s.lhs <= s.rhs + 1e-12;
        r('out').innerHTML = stat(nfx(ratio, 2), 'langkah kendali per keputusan (f₂/f₁)', 'cyan') + stat(`${nfx(s.lhs, 4)} ${ok ? '≤' : '>'} ${nfx(s.rhs, 4)} s`, '1/f₁ + L vs H/f₂', ok ? 'good' : 'bad') + stat(`${nf(100 * s.frac, 2)}%`, 'tick kosong (keadaan tunak)', s.frac > 0 ? 'bad' : 'good') + stat(`${s.startup} tick`, `startup (${nf((1000 * s.startup) / f2, 0)} ms, tidak dihitung)`) + stat(s.firstStarve === null ? '—' : `${nfx(s.firstStarve, 4)} s`, 'kosong pertama sesudah startup');
      } else {
        const lt = st.lat;
        r('out').innerHTML = stat(nfx(lt.steps, 2), `langkah per keputusan (f₂ · P, P = ${nfx(lt.P, 4)} s)`, 'cyan') + stat(`${nfx(lt.ageMin, 4)}–${nfx(lt.ageMax, 4)} s`, 'umur rencana yang dipakai [L, P + L]', lt.ageMax > 0.25 ? 'bad' : 'good') + stat('0%', 'tick kosong (selalu ada vektor laten terakhir)', 'good') + stat(nfx(ratio, 2), 'f₂/f₁');
      }
      const pv = c('preset').value, note = PRESET[pv] ? PRESET[pv].note : 'Atur sendiri. Ubah slider mana pun dan preset berganti ke "atur sendiri".';
      const cond = mode === 'chunk' ? (st.sim.lhs <= st.sim.rhs + 1e-12 ? 'Syarat terpenuhi: potongan berikutnya selalu tiba sebelum potongan lama habis.' : 'Syarat dilanggar: ada celah antara akhir potongan lama dan tibanya potongan baru, jadi pengendali kehabisan rencana.') : 'Antarmuka laten: Sistem 1 selalu memakai vektor terakhir, jadi tidak pernah kosong. Harga yang dibayar: maksud tugas yang dipakai berumur sampai P + L.';
      r('info').innerHTML = `<h4>${pv === 'manual' ? 'Atur sendiri' : c('preset').selectedOptions[0].textContent}</h4><p class="small">${note}</p><p class="small mb0">${cond}</p>`;
    };
    const applyPreset = () => {
      const p = PRESET[c('preset').value]; if (!p) { compute(); return; }
      c('f1').value = p.f1; c('lat').value = p.L; c('f2').value = p.f2; c('h').value = p.H; setSeg(c('mode'), p.mode);
      VAI.refreshControls(el); compute();
    };
    c('preset').addEventListener('change', applyPreset);
    c('mode').addEventListener('change', compute);
    el.addEventListener('input', (e) => { if (e.target.matches('input[type=range]') && c('preset').value !== 'manual') c('preset').value = 'manual'; });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.matches('input[type=range]')) compute(); }, 16));
    applyPreset();
  });

  /* =====================================================================
     Lab 37.5 — Peta Model Embodied (2D, aset nyata tabel-embodied)
     ===================================================================== */
  const kelompok = (r) => { const j = String(r.jenis); return /WAM/.test(j) ? 'WAM' : /world model/i.test(j) ? 'world model' : /VLA/.test(j) ? 'VLA' : 'lain'; };
  const LANES = ['world model', 'VLA', 'WAM', 'lain'];
  lab('lab-peta-embodied', (el) => {
    const { c, r } = kit(el), rows = M.emb.rows(); let st = null, lP = null;
    if (!rows.length) { r('out').innerHTML = '<div class="callout warn"><p>Aset <code>tabel-embodied</code> tidak termuat.</p></div>'; return; }
    const laneColor = (th, k) => ({ 'world model': th.violet, VLA: th.orange, WAM: cssVar('--m37-exp', th.cyan), lain: th.muted })[k];
    const yearFrac = (r0) => { const d = new Date(M.emb.date(r0)); return d.getUTCFullYear() + (d.getUTCMonth() + (d.getUTCDate() - 1) / 31) / 12; };
    const mark = (ctx, x, y, b, col, th) => {
      ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2;
      if (b === 'terbuka') { ctx.beginPath(); ctx.arc(x, y, 5.5, 0, 6.2832); ctx.fill(); }
      else if (b === 'terbatas') { ctx.beginPath(); ctx.arc(x, y, 5, 0, 6.2832); ctx.fillStyle = th.panel; ctx.fill(); ctx.stroke(); }
      else if (b === 'tertutup') { ctx.beginPath(); ctx.moveTo(x - 5, y - 5); ctx.lineTo(x + 5, y + 5); ctx.moveTo(x + 5, y - 5); ctx.lineTo(x - 5, y + 5); ctx.stroke(); }
      else { ctx.beginPath(); ctx.moveTo(x, y - 6); ctx.lineTo(x + 6, y); ctx.lineTo(x, y + 6); ctx.lineTo(x - 6, y); ctx.closePath(); ctx.fillStyle = th.panel; ctx.fill(); ctx.stroke(); }
      ctx.restore();
    };
    lP = Plot.mount(r('line'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const legItems = [{ label: 'world model', color: th.violet, mark: 'dot' }, { label: 'VLA', color: th.orange, mark: 'dot' }, { label: 'WAM', color: laneColor(th, 'WAM'), mark: 'dot' }, { label: 'lain', color: th.muted, mark: 'dot' }];
      const nLeg = Plot.legendRows(ctx, legItems, w - 16, th).length;
      Plot.legendWrap(ctx, legItems, 8, 16, w - 16, th);
      let sy0 = 16 + 16 * nLeg + 2; ctx.save(); ctx.font = `500 11.5px ${th.font}`; const shapes = [['terbuka', 'terbuka'], ['terbatas', 'terbatas'], ['tertutup', 'tertutup'], ['lain', 'kode saja / diumumkan / belum dicek']]; let sx0 = 8;
      shapes.forEach(([b, s]) => { const iw = 24 + ctx.measureText(s).width; if (sx0 > 8 && sx0 + iw > w - 8) { sx0 = 8; sy0 += 18; } mark(ctx, sx0 + 6, sy0 + 2, b, th.ink2, th); Plot.text(ctx, s, sx0 + 16, sy0 + 6, { theme: th, size: 11.5, color: th.ink2 }); sx0 += iw + 10; }); ctx.restore();
      const a = { x0: 92, x1: w - 14, y0: sy0 + 22, y1: sy0 + 22 + 4 * 46 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      const X = (yr) => a.x0 + ((yr - 2018) / (2027 - 2018)) * a.w, laneY = (k) => a.y0 + 23 + LANES.indexOf(k) * 46;
      for (let yr = 2018; yr <= 2027; yr++) { const x = Math.round(X(yr)) + 0.5; ctx.strokeStyle = th.line; ctx.beginPath(); ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y1); ctx.stroke(); if (yr < 2027 && (w > 520 || yr % 2 === 0)) Plot.text(ctx, String(yr), X(yr + 0.5), a.y1 + 15, { theme: th, size: 11, align: 'center', mono: true }); }
      LANES.forEach((k) => Plot.text(ctx, k, 6, laneY(k) + 4, { theme: th, size: 11.5, color: laneColor(th, k) }));
      const vis = new Set(st.list.map((r0) => r0.nama)), lastX = {};
      const ordered = rows.slice().sort((p, q) => M.emb.date(p) - M.emb.date(q));
      ordered.forEach((r0, i) => { const k = kelompok(r0), x = X(yearFrac(r0)), y = laneY(k) + ((i % 3) - 1) * 7; ctx.globalAlpha = vis.has(r0.nama) ? 1 : 0.14; mark(ctx, x, y, ['terbuka', 'terbatas', 'tertutup'].includes(r0.bobot) ? r0.bobot : 'lain', laneColor(th, k), th); ctx.globalAlpha = 1; });
      // label nama untuk baris yang tampil bila sempat (tanpa tumpang-tindih di lajur yang sama)
      if (st.list.length <= 16) { ctx.save(); ctx.font = `500 11px ${th.font}`; ordered.filter((r0) => vis.has(r0.nama)).forEach((r0, i) => { const k = kelompok(r0), x = X(yearFrac(r0)), tw = ctx.measureText(r0.nama).width, up = i % 2 === 0, key = k + (up ? 'u' : 'd'); if (lastX[key] != null && x - tw / 2 < lastX[key] + 6) return; if (x + tw / 2 > w - 4) return; lastX[key] = x + tw / 2; Plot.text(ctx, r0.nama, x, laneY(k) + (up ? -12 : 21), { theme: th, size: 11, align: 'center', color: th.ink2 }); }); ctx.restore(); }
      const need = Math.ceil(a.y1 + 26); if (Math.abs(need - h) > 2) requestAnimationFrame(() => lP.setHeight(need));
    }, { height: 300 });
    const bcls = (b) => (b === 'terbuka' ? 'b-terbuka' : b === 'tertutup' ? 'b-tertutup' : b === 'terbatas' ? 'b-terbatas' : 'b-lain');
    const compute = () => {
      let y0 = +c('y0').value, y1 = +c('y1').value;
      if (y0 > y1) { if (document.activeElement === c('y0')) { c('y1').value = y0; y1 = y0; } else { c('y0').value = y1; y0 = y1; } VAI.refreshControls(el); }
      const o = { jenis: c('jenis').value, bobot: c('bobot').value, y0, y1, q: c('q').value.trim() };
      const list = M.emb.filter(rows, o).sort((p, q) => (c('urut').dataset.value === 'desc' ? -1 : 1) * (M.emb.date(p) - M.emb.date(q)));
      st = { list }; lP.redraw();
      const nOpen = list.filter((x) => x.bobot === 'terbuka').length, nClosed = list.filter((x) => x.bobot === 'tertutup' || x.bobot === 'terbatas').length;
      r('out').innerHTML = stat(`${list.length}/${rows.length}`, 'baris tampil', 'acc') + stat(nOpen, 'bobot terbuka', 'good') + stat(nClosed, 'terbatas atau tertutup', 'bad') + stat(list.length - nOpen - nClosed, 'kode saja / diumumkan / belum dicek') + stat(list.length ? `${nf((100 * nOpen) / list.length, 0)}%` : '—', 'porsi bobot terbuka', 'cyan');
      renderTable();
      yP.redraw();
    };
    let compactNow = null;
    const renderTable = () => {
      const list = st ? st.list : [], compact = el.clientWidth < 640; compactNow = compact;
      const tab = r('tab'); tab.classList.toggle('m37-compact', compact);
      if (!list.length) { tab.innerHTML = '<p class="muted" style="margin:12px">Tidak ada baris yang cocok dengan filter.</p>'; return; }
      const link = (x) => `<a href="${esc(x.url)}" target="_blank" rel="noopener">sumber</a> <span class="small muted">· dicek ${esc(x.dicek)}</span>`;
      tab.innerHTML = compact
        ? `<table><thead><tr><th>Model</th><th>Bobot &amp; lisensi</th></tr></thead><tbody>${list.map((x) => `<tr><td><b>${esc(x.nama)}</b><span class="org">${esc(x.organisasi)} · ${esc(x.tanggal)} · ${esc(x.jenis)}</span><span class="org">${esc(x.keluaran)}</span><span class="org">ukuran: ${esc(x.ukuran)}</span></td><td><span class="${bcls(x.bobot)}">${esc(x.bobot)}</span><span class="org">${esc(x.lisensi)}</span><span class="org">${link(x)}</span></td></tr>`).join('')}</tbody></table>`
        : `<table><thead><tr><th>Model</th><th>Tanggal</th><th>Jenis</th><th>Keluaran / desain</th><th>Ukuran</th><th>Lisensi</th><th>Bobot</th><th>Sumber</th></tr></thead><tbody>${list.map((x) => `<tr><td class="nm">${esc(x.nama)}<span class="org">${esc(x.organisasi)}</span></td><td class="tg">${esc(x.tanggal)}</td><td>${esc(x.jenis)}</td><td class="ke">${esc(x.keluaran)}</td><td class="uk">${esc(x.ukuran)}</td><td class="li">${esc(x.lisensi)}</td><td class="${bcls(x.bobot)}">${esc(x.bobot)}</td><td><a href="${esc(x.url)}" target="_blank" rel="noopener">buka</a><br><span class="small muted">dicek ${esc(x.dicek)}</span></td></tr>`).join('')}</tbody></table>`;
    };
    new ResizeObserver(() => { if (st && (el.clientWidth < 640) !== compactNow) renderTable(); }).observe(el);
    // batang per tahun: model yang lolos filter, dipisah terbuka / terbatas+tertutup / lain
    const yP = Plot.mount(r('year'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      { const nl0 = Plot.legendRows(ctx, [{ label: 'terbuka' }, { label: 'terbatas atau tertutup' }, { label: 'kode saja / belum dicek' }], w - 16, th).length, need = 190 + 16 * (nl0 - 1); if (Math.abs(need - h) > 2) requestAnimationFrame(() => yP.setHeight(need)); }
      const years = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], cnt = years.map((y) => { const L0 = st.list.filter((x) => M.emb.year(x) === y); return [L0.filter((x) => x.bobot === 'terbuka').length, L0.filter((x) => x.bobot === 'terbatas' || x.bobot === 'tertutup').length, L0.filter((x) => !['terbuka', 'terbatas', 'tertutup'].includes(x.bobot)).length]; });
      const legs = [{ label: 'terbuka', color: th.green, mark: 'box' }, { label: 'terbatas atau tertutup', color: th.red, mark: 'box' }, { label: 'kode saja / belum dicek', color: th.muted, mark: 'box' }];
      Plot.text(ctx, 'Model per tahun (setelah filter)', 8, 14, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const nl = Plot.legendWrap(ctx, legs, 8, 32, w - 16, th);
      const a = Plot.area(w, 190 + 16 * (nl - 1), { l: 40, r: 10, t: 44 + 16 * (nl - 1), b: 26 }), mx = Math.max(4, ...cnt.map((v) => v[0] + v[1] + v[2]));
      const { sy } = Plot.axes(ctx, a, { x: [0, years.length], y: [0, mx], xticks: [], yticks: Math.min(mx, 4), yfmt: (v) => String(Math.round(v)), theme: th });
      const bw = a.w / years.length;
      years.forEach((y, i) => { let base = 0; cnt[i].forEach((v, j) => { if (!v) return; const y0 = sy(base), y1 = sy(base + v); ctx.fillStyle = [th.green, th.red, th.muted][j]; ctx.globalAlpha = 0.85; ctx.fillRect(a.x0 + i * bw + bw * 0.18, y1, bw * 0.64, y0 - y1); ctx.globalAlpha = 1; base += v; }); const tot = cnt[i][0] + cnt[i][1] + cnt[i][2]; if (tot) Plot.text(ctx, String(tot), a.x0 + i * bw + bw / 2, sy(tot) - 4, { theme: th, size: 11, align: 'center', color: th.ink }); Plot.text(ctx, w > 480 || i % 2 === 0 ? String(y) : '', a.x0 + i * bw + bw / 2, a.y1 + 15, { theme: th, size: 11, align: 'center', mono: true }); });
    }, { height: 190 });
    el.addEventListener('input', VAI.debounce(compute, 60));
    el.addEventListener('change', compute);
    compute();
  });
})();
