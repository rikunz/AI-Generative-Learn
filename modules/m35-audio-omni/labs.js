/* =========================================================================
   M35 · Audio, Speech & Model Omni Real-time — lab interaktif
   hero-m35 · lab-token-audio · lab-rvq · lab-thinker-talker · lab-duplex-3d · lab-latensi-suara · peta-omni (tabel)
   Sumber angka: dihitung di browser (rumus R35 §7; VEC.kmeans / VEC.rvq), data bersumber bertanggal dari sidecar
   research/data/R35-audio-omni.json (dibuka riset 24 Des 2026), dan aset assets/models/tabel-omni.js.
   Acuan Python yang dijalankan: code/hitung_token_audio.py, code/rvq_dari_nol.py, code/lab_vectors.py.
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m35 = VAI.m35 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 0) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const nfx = (v, d = 4) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c="${n}"]`), r: (n) => el.querySelector(`[data-role="${n}"]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const setSeg = (seg, v) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === String(v); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = String(v); };
  const visibleObs = (el, cb) => { const io = new IntersectionObserver((es) => cb(es[es.length - 1].isIntersecting), { rootMargin: '80px' }); io.observe(el); return io; };
  /** angka slider gaya Indonesia (titik ribuan, koma desimal) untuk semua range di el; fmt kustom lewat map */
  const syncOut = (el, custom = {}) => el.querySelectorAll('input[type=range][data-c]').forEach((r) => { const f = custom[r.dataset.c]; setOut(r, f ? f(+r.value) : nfx(+r.value, 2)); });
  const ms = (v, d = 0) => nf(v, d) + ' ms';
  const msx = (v) => nfx(v, 2) + ' ms';
  const dim = (hex, bg, a) => { const p = (h) => { h = h.trim(); if (h.startsWith('#')) { const n = h.length === 4 ? h.slice(1).split('').map((c) => parseInt(c + c, 16)) : [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); return n; } const m = h.match(/\d+(\.\d+)?/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128]; }; const x = p(hex), y = p(bg); return `rgb(${x.map((v, i) => Math.round(v * (1 - a) + y[i] * a)).join(',')})`; };

  /* =====================================================================
     Data bersumber (salinan sidecar R35; jangan disunting tangan)
     ===================================================================== */
  const PRESET = [
    { nama: 'SoundStream 6 kbps', fs: 24000, hop: 320, Q: 8, K: 1024, sem: false },
    { nama: 'EnCodec 24 kHz', fs: 24000, hop: 320, Q: 8, K: 1024, sem: false },
    { nama: 'Mimi (Moshi)', fs: 24000, hop: 1920, Q: 8, K: 2048, sem: true },
    { nama: 'DAC 44,1 kHz', fs: 44100, hop: 512, Q: 9, K: 1024, sem: false },
    { nama: 'Qwen3-Omni codec', fs: 24000, hop: 1920, Q: 16, K: 2048, sem: false, catatan: 'config juga memuat semantic_codebook_size 4.096; hubungannya dengan codebook 0 tidak dijelaskan paper, jadi bitrate di sini memakai asumsi semua K = 2.048' },
  ];
  const D_LIST = [0.5, 1, 2, 3, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600];
  const TPK = { id: 1.642, en: 1.234 };          // token per kata o200k (R06 §5.1)
  const QWEN = { 1: { t_pre: 72, ttft_th: 88, r_think: 75, ttft_ta: 57, r_talk: 140, t_mtp: 14, t_dec: 3 }, 4: { t_pre: 94, ttft_th: 468, r_think: 63, ttft_ta: 145, r_talk: 125, t_mtp: 16, t_dec: 5 }, 6: { t_pre: 100, ttft_th: 673, r_think: 53, ttft_ta: 376, r_talk: 110, t_mtp: 18, t_dec: 5 } };
  const VEKTOR = {
    token: [
      [{ fs: 24000, hop: 320, Q: 8, K: 1024, D: 1, tpk: 1.234, mode: 'flat' }, { f: 75, tps: 600, bitrate: 6000, nFrame: 75, nToken: 600, steps: 600, teks: 3.085, rasio: 194.4895 }],
      [{ fs: 24000, hop: 1920, Q: 8, K: 2048, D: 600, tpk: 1.642, mode: 'flat' }, { f: 12.5, tps: 100, bitrate: 1100, nFrame: 7500, nToken: 60000, steps: 100, teks: 2463, rasio: 24.3605 }],
      [{ fs: 24000, hop: 320, Q: 32, K: 1024, D: 1, tpk: 1.234, mode: 'flat' }, { f: 75, tps: 2400, bitrate: 24000, nFrame: 75, nToken: 2400, steps: 2400, teks: 3.085, rasio: 777.9579 }],
      [{ fs: 44100, hop: 512, Q: 9, K: 1024, D: 1, tpk: 1.234, mode: 'flat' }, { f: 86.1328125, tps: 775.1953125, bitrate: 7751.953125, nFrame: 87, nToken: 783, steps: 775.1953125, teks: 3.085, rasio: 253.8088 }],
      [{ fs: 24000, hop: 1920, Q: 8, K: 2048, D: 0.5, tpk: 1.234, mode: 'flat' }, { f: 12.5, tps: 100, bitrate: 1100, nFrame: 7, nToken: 56, steps: 100, teks: 1.5425, rasio: 36.3047 }],
      [{ fs: 24000, hop: 1920, Q: 8, K: 2048, D: 1, tpk: 1.234, mode: 'rq' }, { f: 12.5, tps: 100, bitrate: 1100, nFrame: 13, nToken: 104, steps: 12.5, teks: 3.085, rasio: 33.7115 }],
    ],
    rvqKecil: { mse0: 21.0, stages: [{ C: [[0.5, 0.5], [4.5, 4.5]], idx: [0, 0, 0, 0, 1, 1, 1, 1], mse: 0.5 }, { C: [[0.166667, 0.166667], [-0.5, -0.5]], idx: [1, 0, 0, 0, 1, 0, 0, 0], mse: 0.333333 }, { C: [[0, 0], [0, 0]], idx: [1, 0, 0, 0, 1, 0, 0, 0], mse: 0.333333 }] },
    lima: [[-4.189847007, -1.075019379], [2.415453827, -1.38293767], [-0.204405257, 2.933741144], [-2.030962319, -1.970721674], [2.091733845, -0.631596483]],
    mse0: 5.888756,
    kurva: { 2: [3.242364, 1.23013, 0.701605, 0.372415, 0.224819, 0.12029], 4: [0.869517, 0.331405, 0.113997, 0.044188, 0.019936, 0.00928], 8: [0.515855, 0.10409, 0.021114, 0.005189, 0.001082, 0.000236], 16: [0.260114, 0.021802, 0.002228, 0.000298, 3.4e-5, 3e-6] },
    c1k4: [[-2.715322, -0.995255], [-0.019117, 2.020731], [-1.418436, -1.130006], [2.100985, -0.959564]],
    idx5: [[0, 3, 1, 2, 3], [0, 3, 1, 0, 2], [0, 2, 2, 3, 0]],
    vq: [[16, 0.260114], [64, 0.047086]],
    latensi: [['berantai default (Pipecat)', 'b', {}, 1293], ['berantai, LLM TTFB 300', 'b', { llm: 300 }, 943], ['berantai, endpointing 800', 'b', { eot: 800 }, 1793], ['langsung, VAD 500 + Qwen3-Omni 234', 'l', {}, 937], ['langsung, VAD 200', 'l', { eot: 200 }, 637], ['full-duplex, EOT 0 + Moshi praktik 200', 'l', { eot: 0, model: 200 }, 403], ['langsung, VAD 500 + Qwen3-Omni 4 konkurensi 728', 'l', { model: 728 }, 1431]],
    tt: [['default 1 konkurensi', {}, 234.0, 21.1429, 0, 5034.0, true], ['4 konkurensi', QWEN[4], 728.0, 24.0, 0, 5528.0, true], ['6 konkurensi', QWEN[6], 1172.0, 27.0909, 0, 5972.0, true], ['C = 4', { C: 4 }, 297.4286, 21.1429, 0, 5097.4286, true], ['C = 4, L = 1', { C: 4, L: 1 }, 382.0, 21.1429, 0, 5182.0, true], ['n_lead = 5', { n_lead: 5 }, 287.3333, 21.1429, 0, 5087.3333, true], ['r_think = 2', { r_think: 2 }, 234.0, 21.1429, 3390.1429, 8424.1429, true], ['r_talk = 15', { r_talk: 15 }, 234.0, 80.6667, 39.3333, 5073.3333, false]],
    ready5: [231.0, 252.1429, 273.2857, 294.4286, 315.5714],
  };

  /* =====================================================================
     Inti hitungan (murni; dipakai lab dan selftest)
     ===================================================================== */
  /** Lab 35.1 — R35 §7.1. mode: flat | rq | delay */
  M.tokenAudio = ({ fs, hop, Q, K, D, kpm = 150, tpk = 1.234, mode = 'flat' }) => {
    const f = fs / hop, tps = f * Q, bitrate = f * Q * Math.log2(K), nFrame = Math.ceil(f * D - 1e-9), nToken = nFrame * Q;
    const steps = mode === 'flat' ? f * Q : f;                                  // langkah Transformer besar per detik
    const seq = mode === 'flat' ? nToken : mode === 'rq' ? nFrame : nFrame + Q - 1; // langkah berurutan untuk durasi D
    const teks = D * (kpm / 60) * tpk;
    return { f, tps, bitrate, nFrame, nToken, steps, seq, teks, rasio: nToken / teks };
  };
  /** Lab 35.2 — data sintetis R35 §7.2 (VEC.rng = mulberry32 + Box–Muller, sama dengan project/llm_mini/rng.py) */
  M.dataRVQ = (seed = 35, n = 300, sigma = 0.7) => {
    const r = VEC.rng(seed), P = [[-2, -1], [2, -1], [0, 2]], X = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) { const [cx, cy] = P[i % 3]; X[2 * i] = cx + sigma * r.normal(); X[2 * i + 1] = cy + sigma * r.normal(); }
    return { data: X, n, d: 2 };
  };
  M.DATA_KECIL = [[0, 0], [1, 0], [0, 1], [1, 1], [4, 4], [5, 4], [4, 5], [5, 5]];
  /** RVQ lengkap per tahap: VEC.rvq (k-means 'spread', 20 iterasi) + residual masuk/keluar tiap tahap */
  M.rvqDetail = (Xm, k, S = 6) => {
    const X = VEC.mat(Xm), res = VEC.rvq(X, k, S), n = X.n, R = Float64Array.from(X.data), stages = [];
    res.stages.forEach((st) => {
      const Rin = Float64Array.from(R), C = st.C.data, counts = new Array(k).fill(0);
      for (let i = 0; i < n; i++) { const j = st.idx[i]; counts[j]++; R[2 * i] -= C[2 * j]; R[2 * i + 1] -= C[2 * j + 1]; }
      let kembar = 0; const used = new Set();
      for (let a = 0; a < k; a++) { if (!counts[a]) { kembar++; continue; } for (let b = 0; b < a; b++) if (counts[b] && Math.hypot(C[2 * a] - C[2 * b], C[2 * a + 1] - C[2 * b + 1]) < 1e-9 && !used.has(a)) { kembar++; used.add(a); } }
      stages.push({ C, idx: st.idx, mse: st.mse, Rin, Rout: Float64Array.from(R), counts, mati: kembar });
    });
    return { X: X.data, n, k, mse0: res.mse0, stages };
  };
  M.vqFull = (Xm, K) => { const X = VEC.mat(Xm), km = VEC.kmeans(X, K, { iters: 20 }); return km.inertia / X.n; };
  /** Lab 35.3 (Thinker & Talker) — persis thinker_talker di code/lab_vectors.py */
  M.thinkerTalker = (p = {}) => {
    const { t_pre = 72, ttft_th = 88, r_think = 75, n_lead = 1, ttft_ta = 57, r_talk = 140, t_mtp = 14, C = 1, L = 0, t_dec = 3, s_text = 3.5, n_frame = 60, frame_ms = 80 } = p;
    const t_frame = 1000 / r_talk + t_mtp;
    const tText = (m) => t_pre + ttft_th + ((m - 1) * 1000) / r_think;
    const need = (k) => Math.max(1, Math.ceil((k * frame_ms) / 1000 * s_text - 1e-9)) + (n_lead - 1);
    const ready = new Float64Array(n_frame + 1);
    ready[1] = tText(need(1)) + ttft_ta + t_mtp;
    for (let k = 2; k <= n_frame; k++) ready[k] = Math.max(ready[k - 1], tText(need(k))) + t_frame;
    const play = [], gaps = []; let stall = 0, prev = null;
    for (let i = 1; i <= Math.ceil(n_frame / C); i++) {
      const dec = ready[Math.min(n_frame, (i + L) * C)] + t_dec;
      const start = prev === null ? dec : Math.max(dec, prev);
      if (prev !== null) { const g = Math.max(0, dec - prev); if (g > 0) { stall += g; gaps.push([prev, dec]); } }
      const dur = (Math.min(n_frame, i * C) - (i - 1) * C) * frame_ms;
      play.push([i, start, start + dur]); prev = start + dur;
    }
    const kEff = Math.min(n_frame, C * (1 + L));
    const parts = [['praproses', t_pre], ['TTFT Thinker', ttft_th], ['tunggu n_ℓ − 1 token', ((n_lead - 1) * 1000) / r_think], ['TTFT Talker', ttft_ta], ['MTP', t_mtp], ['frame potongan', (kEff - 1) * t_frame], ['decoder', t_dec]];
    const sum = parts.reduce((a, b) => a + b[1], 0), ttfa = play[0][1];
    if (ttfa - sum > 1e-6) parts.splice(6, 0, ['menunggu teks', ttfa - sum]);
    return { ttfa, t_frame, stall, selesai: prev, rt_ok: t_frame <= frame_ms, ready, play, gaps, nText: need(n_frame), tText, parts, n_frame };
  };
  /** Lab 35.5 (latensi) — waterfall: tiap tahap mulai saat tahap sebelumnya selesai */
  M.waterfall = (tahap) => { let t = 0; const bars = tahap.map(([nama, d, kat]) => { const b = { nama, mulai: t, akhir: t + d, d, kat }; t += d; return b; }); return { bars, total: t }; };
  M.berantai = ({ naik = 114, eot = 300, llm = 650, agg = 20, tts = 120, turun = 89 } = {}) => M.waterfall([['audio naik', naik, 'net'], ['endpointing + ASR', eot, 'eot'], ['LLM TTFB', llm, 'llm'], ['agregasi', agg, 'agg'], ['TTS TTFB', tts, 'tts'], ['audio turun', turun, 'net']]);
  M.langsung = ({ naik = 114, eot = 500, model = 234, turun = 89 } = {}) => M.waterfall([['audio naik', naik, 'net'], ['endpointing (VAD)', eot, 'eot'], ['model: audio pertama', model, 'llm'], ['audio turun', turun, 'net']]);
  M.agregasi = (n, laju) => (1000 * n) / Math.max(1, laju);
  /** Lab 35.4 (full-duplex) — skenario R35 §7.3 (Moshi: frame 80 ms, Q 8 per aliran, 1 token teks, tau 1) */
  const FRAME = 0.08, fr = (t) => Math.round(t / FRAME);
  const isi = (a, t0, t1) => { for (let k = fr(t0); k < Math.min(a.length, fr(t1)); k++) a[k] = 1; };
  M.duplex = (sk, { reaksi = 2, mode = 'full', vad = 0.5, deteksi = 3, panjang = 6.0 } = {}) => {
    const n = fr(panjang), user = new Uint8Array(n), model = new Uint8Array(n), info = { sk, mode };
    if (sk === 'giliran') { isi(user, 0.4, 2.4); const m0 = 2.4 + (mode === 'full' ? reaksi * FRAME : vad); isi(model, m0, m0 + 2.64); info.jeda = m0 - 2.4; info.mulai = m0; }
    else if (sk === 'sela') { isi(model, 0.4, 4.0); isi(user, 2.0, 3.6); const h = 2.0 + (mode === 'full' ? reaksi : deteksi) * FRAME; for (let k = fr(h); k < fr(4.0); k++) model[k] = 0; const m0 = 3.6 + (mode === 'full' ? 2 * FRAME : vad); isi(model, m0, m0 + 1.84); info.henti = h - 2.0; info.mulai = m0; }
    else { isi(user, 0.4, 4.4); if (mode === 'full') isi(model, 1.6, 1.84); const m0 = 4.4 + (mode === 'full' ? reaksi * FRAME : vad); isi(model, m0, m0 + 1.28); info.mulai = m0; }
    let ov = 0, nu = 0, nm = 0; for (let k = 0; k < n; k++) { nu += user[k]; nm += model[k]; if (user[k] && model[k]) ov++; }
    Object.assign(info, { n, tokPerStep: 17, tokTotal: n * 17, tokPerSec: 17 / FRAME, nUser: nu, nModel: nm, ovFrames: ov, overlap: ov * FRAME, latTeori: Math.round(1000 * (FRAME + FRAME)) });
    return { user, model, info };
  };
  /** Teks batin (R35 §7.3): kata ke-j di frame round(mulai/0,08), token berurutan, EPAD di frame sebelumnya bila masih PAD */
  M.monolog = (kata, n) => {
    const T = new Array(n).fill('PAD');
    kata.forEach(([t0, nt], j) => { const f0 = fr(t0); if (j > 0 && f0 - 1 >= 0 && f0 - 1 < n && T[f0 - 1] === 'PAD') T[f0 - 1] = 'EPAD'; for (let t = 0; t < nt; t++) if (f0 + t < n) T[f0 + t] = 'W'; });
    const pad = T.filter((x) => x === 'PAD').length, epad = T.filter((x) => x === 'EPAD').length, w = T.filter((x) => x === 'W').length;
    return { T, pad, epad, w, frac: pad / n };
  };
  const KATA_CONTOH = [[0.0, 1], [0.48, 2], [0.96, 1], [1.36, 2], [1.92, 1], [2.32, 3]];
  /** teks batin untuk lajur model: pola kata contoh (ilustratif) diulang per segmen bicara model; "mhm" pendek = 1 token */
  M.teksLajur = (model) => {
    const n = model.length, T = new Array(n).fill('PAD'), OFF = [0, 6, 12, 17, 24, 29], NT = [1, 2, 1, 2, 1, 3], PER = 34;
    let k = 0;
    while (k < n) {
      if (!model[k]) { k++; continue; }
      let e = k; while (e < n && model[e]) e++;
      if (e - k <= 4) T[k] = 'W';
      else for (let base = 0; k + base < e; base += PER) OFF.forEach((o, j) => { const f0 = k + base + o; if (f0 >= e) return; if ((base > 0 || j > 0) && T[f0 - 1] === 'PAD' && f0 - 1 >= k) T[f0 - 1] = 'EPAD'; for (let t = 0; t < NT[j]; t++) if (f0 + t < e) T[f0 + t] = 'W'; });
      k = e;
    }
    return T;
  };

  /* =====================================================================
     HERO — dua detik ucapan: token Mimi / EnCodec vs token teks (dihitung)
     ===================================================================== */
  VAI.lab('hero-m35', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi dua detik ucapan "Halo, apa kabar hari ini?": token codec Mimi bertambah 8 per frame 80 ms sampai 200, EnCodec sampai 1.200, sementara token teks hanya 8.');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; el.appendChild(cap);
    const ctx = cv.getContext('2d');
    const CODEC = [{ nama: 'Mimi (Moshi)', f: 12.5, Q: 8, sem: true }, { nama: 'EnCodec 6 kbps', f: 75, Q: 8, sem: false }];
    const DUR = 2.0, TOK = [['Halo', 0.4], [',', 0.4], [' apa', 0.8], [' kab', 1.2], ['ar', 1.2], [' hari', 1.6], [' ini', 2.0], ['?', 2.0]];
    const env = (t) => { const syl = [[0.18, 0.1, 0.9], [0.5, 0.09, 0.8], [0.78, 0.08, 1], [1.02, 0.07, 0.75], [1.3, 0.1, 0.95], [1.6, 0.08, 0.85], [1.86, 0.09, 0.7]]; let e = 0.04; for (const [c, w, a] of syl) e += a * Math.exp(-0.5 * ((t - c) / w) ** 2); return Math.min(1, e); };
    const WAVE = Array.from({ length: 900 }, (_, i) => { const t = (i / 899) * DUR; return env(t) * (Math.sin(2 * Math.PI * 41 * t) * 0.6 + Math.sin(2 * Math.PI * 97 * t + 0.7) * 0.3 + Math.sin(2 * Math.PI * 13 * t) * 0.1); });
    let w = 400, h = 320, ci = 0, t = 0, hold = 0, visible = true, raf = 0, last = 0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); cap.textContent = w < 430 ? 'gelombang sintetis · token dihitung' : 'gelombang sintetis (ilustratif) · token = frame selesai × Q · teks: o200k'; draw(); };
    function draw() {
      const th = Plot.theme(), cd = CODEC[ci], pad = 14, fs = w < 420 ? 11.5 : 12.5;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Dua detik ucapan: "Halo, apa kabar hari ini?"', 'Dua detik: "Halo, apa kabar hari ini?"', 'Dua detik ucapan'], w - 2 * pad, { size: fs + 2, weight: 700, theme: th }), pad, 24, { theme: th, size: fs + 2, weight: 700, color: th.ink });
      Plot.text(ctx, Plot.fitText(ctx, [`${cd.nama} · ${nfx(cd.f, 1)} frame/detik × ${cd.Q} codebook`, `${cd.nama} · ${nfx(cd.f, 1)} × ${cd.Q}`], w - 2 * pad, { size: fs, theme: th }), pad, 42, { theme: th, size: fs, color: cd.sem ? th.accent : th.orange, weight: 650 });
      // gelombang + playhead
      const wx0 = pad, wx1 = w - pad, wy = 72, wa = 17, ph = wx0 + (t / DUR) * (wx1 - wx0);
      ctx.save(); ctx.lineWidth = 1; ctx.strokeStyle = th.cyan; ctx.beginPath();
      WAVE.forEach((v, i) => { const x = wx0 + (i / (WAVE.length - 1)) * (wx1 - wx0), y = wy - v * wa; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
      ctx.fillStyle = th.panel; ctx.globalAlpha = 0.72; ctx.fillRect(ph, wy - wa - 3, wx1 - ph + 1, 2 * wa + 6); ctx.restore();
      ctx.strokeStyle = th.red; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(ph, wy - wa - 6); ctx.lineTo(ph, wy + wa + 6); ctx.stroke();
      // grid token
      const cols = Math.round(cd.f * DUR), done = Math.floor(cd.f * t + 1e-9), gy0 = 102, gy1 = h - 98, gw = wx1 - wx0, cw = gw / cols, rh = (gy1 - gy0) / cd.Q, gap = cw > 5 ? 1.5 : 0.4;
      for (let c = 0; c < cols; c++) for (let q = 0; q < cd.Q; q++) {
        const on = c < done; ctx.fillStyle = on ? (q === 0 && cd.sem ? th.accent : th.orange) : th.panel2; ctx.globalAlpha = on ? (q === 0 && cd.sem ? 0.95 : 0.78) : 1;
        ctx.fillRect(wx0 + c * cw + gap / 2, gy0 + q * rh + 1, Math.max(0.6, cw - gap), rh - 2); ctx.globalAlpha = 1;
      }
      if (cd.sem && w >= 380) Plot.text(ctx, 'baris 1 = semantik', wx1, gy0 - 6, { theme: th, size: 10.5, align: 'right', color: th.accent });
      // token teks
      const ty = h - 84; let x = pad;
      ctx.font = `500 ${fs}px ${th.mono}`;
      TOK.forEach(([p, ta]) => { const on = t + 1e-9 >= ta, lab = p.replace(/ /g, '␣'), tw = ctx.measureText(lab).width + 10; if (x + tw > w - pad) return; ctx.fillStyle = on ? th.yellow : th.panel2; ctx.globalAlpha = on ? 0.9 : 1; Plot.rrect(ctx, x, ty, tw, 20, 5); ctx.fill(); ctx.globalAlpha = 1; Plot.text(ctx, lab, x + 5, ty + 14.5, { theme: th, size: fs, mono: true, color: on ? th.bg : th.faint }); x += tw + 4; });
      // penghitung
      const nA = done * cd.Q, nT = TOK.filter(([, ta]) => t + 1e-9 >= ta).length, cy = h - 44;
      Plot.text(ctx, nf(nA), pad, cy, { theme: th, size: fs + 9, weight: 750, color: cd.sem ? th.accent : th.orange });
      const wa1 = ctx.measureText ? (() => { ctx.font = `750 ${fs + 9}px ${th.font}`; return ctx.measureText(nf(nA)).width; })() : 40;
      Plot.text(ctx, 'token audio', pad + wa1 + 6, cy, { theme: th, size: fs, color: th.ink2 });
      const rx = Math.max(w * 0.52, pad + wa1 + 90);
      Plot.text(ctx, String(nT), rx, cy, { theme: th, size: fs + 9, weight: 750, color: th.yellow });
      Plot.text(ctx, nT && nA ? `token teks · ×${nfx(nA / nT, 1)}` : 'token teks', rx + (nT >= 10 ? 26 : 16), cy, { theme: th, size: fs, color: th.ink2 });
    }
    const tick = (now) => {
      raf = 0; if (!visible) return;
      const dt = Math.min(0.1, (now - last) / 1000); last = now;
      if (hold > 0) { hold -= dt; if (hold <= 0) { ci = (ci + 1) % CODEC.length; t = 0; } }
      else { t = Math.min(DUR, t + dt * 0.5); if (t >= DUR) hold = 1.8; }
      draw(); raf = requestAnimationFrame(tick);
    };
    new ResizeObserver(size).observe(el);
    if (reduced()) t = DUR;
    visibleObs(el, (v) => { visible = v; if (v && !reduced() && !raf) { last = performance.now(); raf = requestAnimationFrame(tick); } });
    window.addEventListener('vai:theme', draw);
    size();
  }, { eager: true });

  /* =====================================================================
     Lab 35.1 — Berapa Token Satu Detik Suara? (2D, kalkulator)
     ===================================================================== */
  const durTeks = (d) => (d < 60 ? nfx(d, 1) + ' s' : nf(d / 60) + ' menit');
  VAI.lab('lab-token-audio', (el) => {
    const { c, r } = kit(el); let st = null;
    const pita = Plot.mount(r('pita'), ({ ctx, w, theme: th }) => {
      if (!st) return;
      const { a, p, Q, mode } = st, narrow = w < 560, lw = narrow ? 34 : 46, cols1 = Math.ceil(a.f - 1e-9), shift = mode === 'delay' ? Q - 1 : 0, cols = cols1 + shift;
      const top = 30, rowH = Math.max(3, Math.min(14, 168 / Q)), gw = w - lw - 8, cw = gw / Math.max(cols, 1), gapX = cw >= 5 ? 1.5 : 0, gapY = rowH >= 6 ? 1.5 : 0.5;
      Plot.text(ctx, Plot.fitText(ctx, [`1 detik = ${nfx(a.f, 4)} frame × ${Q} codebook = ${nfx(a.tps, 4)} token`, `1 s = ${nfx(a.f, 2)} × ${Q} = ${nfx(a.tps, 2)} token`], w - 8, { size: 12.5, weight: 650, theme: th }), 4, 16, { theme: th, size: 12.5, weight: 650, color: th.ink });
      for (let q = 0; q < Q; q++) {
        const y = top + q * rowH, off = mode === 'delay' ? q : 0, sem = q === 0 && p.sem;
        ctx.fillStyle = sem ? th.accent : th.orange;
        if (cw < 2) { ctx.globalAlpha = sem ? 0.9 : 0.7; ctx.fillRect(lw + off * cw, y + gapY / 2, cols1 * cw, rowH - gapY); ctx.globalAlpha = 1; }
        else for (let k = 0; k < cols1; k++) { const partial = k === cols1 - 1 && Math.abs(a.f - Math.round(a.f)) > 1e-9; ctx.globalAlpha = (sem ? 0.92 : 0.72) * (partial ? 0.45 : 1); ctx.fillRect(lw + (k + off) * cw + gapX / 2, y + gapY / 2, Math.max(0.8, cw - gapX), rowH - gapY); }
        ctx.globalAlpha = 1;
      }
      Plot.text(ctx, 'q₁', lw - 6, top + Math.min(rowH, 12) - 1, { theme: th, size: 10.5, align: 'right', mono: true });
      if (Q > 1) Plot.text(ctx, 'q' + String(Q).split('').map((d) => '₀₁₂₃₄₅₆₇₈₉'[+d]).join(''), lw - 6, top + Q * rowH - 2, { theme: th, size: 10.5, align: 'right', mono: true });
      const yb = top + Q * rowH + 16;
      if (mode === 'rq') { ctx.strokeStyle = th.violet; ctx.lineWidth = 2; ctx.beginPath(); for (let k = 0; k < cols1 && cw >= 3; k++) { const x = lw + k * cw + cw / 2; ctx.moveTo(x, top - 4); ctx.lineTo(x, top - 1); } ctx.stroke(); }
      const ket = mode === 'flat' ? [`diratakan: Transformer besar membangkitkan ${nfx(a.steps, 2)} token berurutan per detik`, `diratakan: ${nfx(a.steps, 2)} langkah/detik`]
        : mode === 'rq' ? [`RQ: 1 langkah Transformer besar per kolom (${nfx(a.steps, 2)}/detik); model kecil mengisi ${Q} token`, `RQ: ${nfx(a.steps, 2)} langkah besar/detik`]
          : [`delay pattern: baris q digeser q − 1 kolom; ${nfx(a.steps, 2)} langkah/detik + ${Q - 1} langkah ekor`, `delay: ${nfx(a.steps, 2)}/detik + ${Q - 1} ekor`];
      Plot.text(ctx, Plot.fitText(ctx, ket, w - 8, { size: 11.5, theme: th }), 4, yb, { theme: th, size: 11.5, color: mode === 'flat' ? th.ink2 : th.violet });
      if (p.sem) Plot.text(ctx, Plot.fitText(ctx, ['baris 1 (aksen) = token semantik, distilasi WavLM; baris lain = akustik', 'baris 1 = semantik'], w - 8, { size: 11, theme: th }), 4, yb + 16, { theme: th, size: 11, color: th.accent });
    }, { height: 240 });
    const band = Plot.mount(r('banding'), ({ ctx, w, theme: th }) => {
      if (!st) return;
      const narrow = w < 560, lw = narrow ? 118 : 250, x0 = lw + 6, x1 = w - (narrow ? 44 : 64), rowH = narrow ? 21 : 22, top = 22;
      const vmax = Math.max(1e4, st.a.tps * 2), sx = Plot.scale(1, vmax, x0, x1, true);
      Plot.text(ctx, 'token per detik (skala log)', 4, 14, { theme: th, size: 12, weight: 650, color: th.ink2 });
      [1, 10, 100, 1000, 10000, 100000].filter((v) => v <= vmax * 1.01).forEach((v) => { const x = sx(v); ctx.strokeStyle = th.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, top - 2); ctx.lineTo(x, top + st.rows.length * rowH); ctx.stroke(); Plot.text(ctx, Plot.fmt(v), x, top + st.rows.length * rowH + 13, { theme: th, size: 10.5, align: 'center', mono: true }); });
      st.rows.forEach((row, i) => {
        const y = top + i * rowH, col = th[row.col] || row.col;
        Plot.text(ctx, Plot.fitText(ctx, row.lab, lw - 2, { size: narrow ? 11 : 12, theme: th, weight: row.hi ? 650 : 500 }), lw, y + rowH / 2 + 4, { theme: th, size: narrow ? 11 : 12, align: 'right', color: row.hi ? th.ink : th.ink2, weight: row.hi ? 650 : 500 });
        ctx.globalAlpha = row.faint ? 0.45 : 0.9; ctx.fillStyle = col; Plot.rrect(ctx, x0, y + 4, Math.max(2, sx(row.v) - x0), rowH - 8, 3); ctx.fill(); ctx.globalAlpha = 1;
        if (row.lo) { ctx.strokeStyle = th.ink2; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(sx(row.lo), y + rowH / 2); ctx.lineTo(sx(row.hiV), y + rowH / 2); ctx.stroke(); }
        Plot.text(ctx, row.vl || nfx(row.v, 2), Math.min(sx(row.lo ? row.hiV : row.v) + 5, x1 + 2), y + rowH / 2 + 4, { theme: th, size: 11, mono: true, color: th.ink2 });
      });
    }, { height: 250 });
    const compute = () => {
      const pi = +c('preset').value, bebas = pi === 5;
      show(c('fs').closest('.ctrl'), bebas); show(c('hop').closest('.ctrl'), bebas);
      const p = bebas ? { nama: 'bebas', sem: false } : PRESET[pi], fs = +c('fs').value, hop = +c('hop').value, Q = +c('Q').value, K = 2 ** +c('K').value;
      const D = D_LIST[+c('D').value], bahasa = c('bahasa').dataset.value || 'id', kpm = +c('kpm').value, mode = c('mode').dataset.value || 'flat';
      const a = M.tokenAudio({ fs, hop, Q, K, D, kpm, tpk: TPK[bahasa], mode });
      const teks1 = (kpm / 60) * TPK[bahasa];
      st = { a, p, Q, mode, rows: [
        { lab: [`codec ini: ${p.nama}${bebas ? '' : ''}`, 'codec ini'], v: a.tps, col: p.sem ? 'accent' : 'orange', hi: true },
        { lab: [`teks ucapan, ${bahasa === 'id' ? 'Indonesia' : 'Inggris'} (o200k, ${kpm} kata/menit)`, `teks ${bahasa === 'id' ? 'ID' : 'EN'}`], v: teks1, col: 'yellow', hi: true },
        { lab: ['teks bahasa Inggris, paper Moshi (3–4)', 'teks Moshi 3–4'], v: 3.5, lo: 3, hiV: 4, vl: '3–4', col: 'yellow', faint: true },
        { lab: ['OpenAI Realtime, pengguna (penagihan)', 'OpenAI pengguna'], v: 10, col: 'muted' },
        { lab: ['OpenAI Realtime, asisten (penagihan)', 'OpenAI asisten'], v: 20, col: 'muted' },
        { lab: ['Gemini Live masuk (tersirat harga)', 'Gemini Live'], v: 27.7778, vl: '27,78', col: 'muted' },
        { lab: ['Gemini, pemahaman audio (dok.)', 'Gemini audio'], v: 32, col: 'muted' },
        { lab: ['acuan: Mimi Q = 8 (codec)', 'Mimi Q=8'], v: 100, col: 'orange', faint: true },
        { lab: ['acuan: EnCodec 6 kbps (codec)', 'EnCodec 6k'], v: 600, col: 'orange', faint: true },
      ] };
      pita.setHeight(30 + Q * Math.max(3, Math.min(14, 168 / Q)) + (p.sem ? 44 : 28));
      band.setHeight(22 + st.rows.length * (pita.w < 560 ? 21 : 22) + 22);
      syncOut(el, { hop: (v) => nf(v), K: (v) => nf(2 ** v), D: (v) => durTeks(D_LIST[v]), fs: (v) => nf(v), Q: (v) => nf(v), kpm: (v) => nf(v) });
      const modeLab = { flat: 'diratakan', rq: 'RQ (Depth)', delay: 'delay pattern' }[mode];
      r('out').innerHTML = stat(nfx(a.f, 4), 'frame per detik (f = f_s / H)')
        + stat(nfx(a.tps, 4), 'token per detik (f × Q)', 'acc')
        + stat(nfx(a.steps, 4), `langkah Transformer besar/detik (${modeLab})`, mode === 'flat' ? '' : 'cyan')
        + stat(nfx(a.bitrate, 2) + ' bps', 'bitrate (f × Q × log₂K)')
        + stat(nf(a.nToken), `token untuk ${durTeks(D)} (${nf(a.nFrame)} frame × ${Q})`, 'acc')
        + stat(nfx(a.teks, 2), `token teks isi yang sama (${bahasa === 'id' ? 'Indonesia' : 'Inggris'})`)
        + stat('×' + nfx(a.rasio, 2), 'rasio token audio : teks', 'bad')
        + (mode === 'delay' ? stat(nf(a.seq), `langkah berurutan untuk ${durTeks(D)} (frame + Q − 1)`, 'cyan') : '')
        + (pi === 4 ? `<p class="small muted" style="grid-column:1/-1;margin:4px 0 0">Qwen3-Omni: ${PRESET[4].catatan}.</p>` : '');
      pita.redraw(); band.redraw();
    };
    c('preset').addEventListener('change', () => { const pi = +c('preset').value; if (pi < 5) { const p = PRESET[pi]; c('fs').value = p.fs; c('hop').value = p.hop; c('Q').value = p.Q; c('K').value = Math.round(Math.log2(p.K)); } VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', (e) => { if (e.target.closest('.seg')) compute(); });
    compute();
  });

  /* =====================================================================
     Lab 35.2 — Residual Vector Quantization (2D)
     ===================================================================== */
  VAI.lab('lab-rvq', (el) => {
    const { c, r } = kit(el); let s = 1, cache = new Map(), vqCache = new Map(), cur = null;
    const PAL = (th, k) => { const base = [th.accent, th.cyan, th.yellow, th.violet, th.green, th.orange, th.red, th.ink2]; if (k <= 8) return base; return Array.from({ length: k }, (_, i) => `hsl(${Math.round((i * 360) / k + 330) % 360}, 70%, ${th.dark ? 62 : 42}%)`); };
    const getRun = () => {
      const data = c('data').value, k = +c('k').dataset.value || 4, seed = +c('seed').value, key = `${data}|${k}|${seed}`;
      if (!cache.has(key)) { if (cache.size > 12) cache.delete(cache.keys().next().value); cache.set(key, M.rvqDetail(data === 'kecil' ? M.DATA_KECIL : M.dataRVQ(seed), k, 6)); }
      return { run: cache.get(key), data, k, seed, key };
    };
    const vqAt = (key, X, K) => { const kk = key + '|' + K; if (!vqCache.has(kk)) vqCache.set(kk, M.vqFull(X, K)); return vqCache.get(kk); };
    const plot = Plot.mount(r('rvq'), ({ ctx, w, h, theme: th }) => {
      if (!cur) return;
      const { run, k, data } = cur, st = run.stages[s - 1], pal = PAL(th, k), wide = w >= 640, gap = 18, topH = wide ? 300 : (h - 2 * gap) / 3;
      const geo = (i) => (wide ? (i < 2 ? { x: i * ((w - gap) / 2 + gap), y: 0, pw: (w - gap) / 2, ph: topH } : { x: 0, y: topH + gap, pw: w, ph: h - topH - gap }) : { x: 0, y: i * (topH + gap), pw: w, ph: topH });
      let pw = 0, ph = 0; const panel = (i) => { const g = geo(i); pw = g.pw; ph = g.ph; return g; };
      const n = run.n, X = run.X, Rin = st.Rin, Rout = st.Rout, idx1 = run.stages[0].idx;
      const area = (o) => ({ x0: o.x + 40, y0: o.y + 26, x1: o.x + pw - 8, y1: o.y + ph - 28, w: pw - 48, h: ph - 54 });
      // panel 1: asli + rekonstruksi
      let o = panel(0), a = area(o);
      Plot.text(ctx, Plot.fitText(ctx, [`asli (abu-abu) vs rekonstruksi tahap ${s}`, `rekonstruksi tahap ${s}`], pw - 8, { size: 12, weight: 650, theme: th }), o.x + 4, o.y + 14, { theme: th, size: 12, weight: 650, color: th.ink });
      const R1 = data === 'kecil' ? { x: [-1, 6], y: [-1, 6] } : { x: [-5.5, 5.5], y: [-4.5, 5.2] };
      let ax = Plot.axes(ctx, a, { x: R1.x, y: R1.y, theme: th, xticks: 4, yticks: 4 });
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      ctx.strokeStyle = th.red; ctx.globalAlpha = 0.4; ctx.lineWidth = 1; ctx.beginPath();
      for (let i = 0; i < n; i++) { const xh = X[2 * i] - Rout[2 * i], yh = X[2 * i + 1] - Rout[2 * i + 1]; ctx.moveTo(ax.sx(X[2 * i]), ax.sy(X[2 * i + 1])); ctx.lineTo(ax.sx(xh), ax.sy(yh)); } ctx.stroke(); ctx.globalAlpha = 1;
      for (let i = 0; i < n; i++) Plot.dot(ctx, ax.sx(X[2 * i]), ax.sy(X[2 * i + 1]), n > 50 ? 1.8 : 3.5, th.muted);
      for (let i = 0; i < n; i++) { const xh = X[2 * i] - Rout[2 * i], yh = X[2 * i + 1] - Rout[2 * i + 1]; Plot.dot(ctx, ax.sx(xh), ax.sy(yh), n > 50 ? 2.6 : 5, pal[idx1[i] % pal.length]); }
      ctx.restore();
      // panel 2: residual masuk tahap s + codebook tahap s
      o = panel(1); a = area(o);
      let amax = 0; for (let i = 0; i < 2 * n; i++) amax = Math.max(amax, Math.abs(Rin[i])); for (let j = 0; j < 2 * k; j++) amax = Math.max(amax, Math.abs(st.C[j])); amax = (amax || 1) * 1.12;
      Plot.text(ctx, Plot.fitText(ctx, [`residual masuk tahap ${s} + codebook-nya (±${nfx(amax, 3)})`, `residual tahap ${s} (±${nfx(amax, 2)})`], pw - 8, { size: 12, weight: 650, theme: th }), o.x + 4, o.y + 14, { theme: th, size: 12, weight: 650, color: th.ink });
      ax = Plot.axes(ctx, a, { x: [-amax, amax], y: [-amax, amax], theme: th, xticks: 4, yticks: 4 });
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      for (let i = 0; i < n; i++) Plot.dot(ctx, ax.sx(Rin[2 * i]), ax.sy(Rin[2 * i + 1]), n > 50 ? 2.2 : 4.5, pal[st.idx[i] % pal.length]);
      for (let j = 0; j < k; j++) { const x = ax.sx(st.C[2 * j]), y = ax.sy(st.C[2 * j + 1]); ctx.save(); ctx.globalAlpha = st.counts[j] ? 1 : 0.5; ctx.fillStyle = th.bg; ctx.strokeStyle = th.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x - 6, y); ctx.lineTo(x, y - 6); ctx.lineTo(x + 6, y); ctx.lineTo(x, y + 6); ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore(); }
      ctx.restore();
      // panel 3: kurva MSE (log)
      o = panel(2); a = area(o); a.x0 = o.x + 52; a.w = a.x1 - a.x0;
      Plot.text(ctx, 'MSE per tahap (log)', o.x + 4, o.y + 14, { theme: th, size: 12, weight: 650, color: th.ink });
      const ys = [run.mse0, ...run.stages.map((q) => q.mse)], showVQ = c('vq').checked, vqPts = [];
      if (showVQ) for (let j = 1; j <= 6; j++) { const K = k ** j; if (K <= Math.min(256, n)) vqPts.push([j, vqAt(cur.key, cur.data === 'kecil' ? M.DATA_KECIL : M.dataRVQ(cur.seed), K)]); }
      const pos = ys.concat(vqPts.map((p) => p[1])).filter((v) => v > 0), ymin = Math.max(1e-7, Math.min(...pos) / 2), ymax = Math.max(...pos) * 2;
      ax = Plot.axes(ctx, a, { x: [0, 6], y: [ymin, ymax], ylog: true, theme: th, xticks: [0, 1, 2, 3, 4, 5, 6] });
      ctx.save(); ctx.strokeStyle = th.line2; ctx.setLineDash([3, 3]); ctx.beginPath(); ys.forEach((v, j) => { const x = ax.sx(j), y = ax.sy(Math.max(v, ymin)); j ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.restore();
      ctx.save(); ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.beginPath(); ys.slice(0, s + 1).forEach((v, j) => { const x = ax.sx(j), y = ax.sy(Math.max(v, ymin)); j ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.restore();
      ys.forEach((v, j) => Plot.dot(ctx, ax.sx(j), ax.sy(Math.max(v, ymin)), j === s ? 5 : 3.5, j <= s ? th.accent : th.line2, j === s ? th.ink : null));
      vqPts.forEach(([j, v]) => { const x = ax.sx(j), y = ax.sy(Math.max(v, ymin)); ctx.fillStyle = th.green; ctx.beginPath(); ctx.moveTo(x, y - 5.5); ctx.lineTo(x + 5.5, y); ctx.lineTo(x, y + 5.5); ctx.lineTo(x - 5.5, y); ctx.closePath(); ctx.fill(); });
      Plot.text(ctx, `tahap (bit = tahap × ${nfx(Math.log2(k), 0)})`, a.x0 + a.w / 2, a.y1 + 27, { theme: th, size: 11, align: 'center', color: th.ink2 });
      if (showVQ) Plot.legend(ctx, [{ label: 'RVQ', color: th.accent, mark: 'dot' }, { label: 'VQ penuh', color: th.green, mark: 'box' }], a.x0 + 4, a.y0 + 14, th);
    }, { height: 528 });
    const compute = () => {
      cur = getRun(); const { run, k, data } = cur, st = run.stages[s - 1];
      show(c('seed').closest('.ctrl'), data !== 'kecil');
      const narrow = plot.w < 640; plot.setHeight(narrow ? 3 * 250 + 36 : 300 + 18 + 210);
      syncOut(el, { seed: (v) => nf(v) });
      const bit = s * Math.log2(k), hapus1 = 1 - run.stages[0].mse / run.mse0, vqK = k ** s;
      const vqOn = c('vq').checked, vqVal = vqOn && vqK <= Math.min(256, run.n) ? vqAt(cur.key, data === 'kecil' ? M.DATA_KECIL : M.dataRVQ(cur.seed), vqK) : null;
      r('out').innerHTML = stat(`${s} / 6`, 'tahap RVQ', 'acc') + stat(nfx(bit, 0), 'bit per vektor (s · log₂k)') + stat(nf(st.mse, 4), `MSE sesudah tahap ${s} (awal ${nf(run.mse0, 4)})`, 'acc')
        + stat(nfx(hapus1 * 100, 1) + '%', 'error yang dihapus tahap 1 saja', 'good')
        + stat(`${nf(s * k)} vs ${vqK > 1e6 ? '10^' + nfx(Math.log10(vqK), 1) : nf(vqK)}`, 'entri codebook: RVQ (s·k) vs VQ penuh (kˢ)', 'cyan')
        + (vqOn ? stat(vqVal == null ? '—' : nfx(vqVal, 4), vqVal == null ? `VQ penuh tidak dihitung: ${nf(vqK)} centroid > min(256, N)` : `MSE VQ penuh ${nf(vqK)} centroid (bit sama)`) : '')
        + (st.mati ? stat(`${st.mati} entri`, `kode mati di tahap ${s}: entri tidak terpilih atau kembar; MSE tidak turun`, 'bad') : '');
      r('info').innerHTML = `<h4>MSE per tahap (k = ${k})</h4><table><tr class="muted"><td>tahap</td><td>bit</td><td>MSE</td><td>sisa</td></tr>${[['0', '0', run.mse0, 1]].concat(run.stages.map((q, j) => [String(j + 1), nfx((j + 1) * Math.log2(k), 0), q.mse, q.mse / (j ? run.stages[j - 1].mse : run.mse0)])).map(([t, b, m, rr], j) => `<tr${j === s ? ' style="color:var(--accent);font-weight:650"' : ''}><td>${t}</td><td>${b}</td><td><code>${nf(m, 4)}</code></td><td>${j ? nfx(rr * 100, 0) + '%' : ''}</td></tr>`).join('')}</table><p class="small muted mb0">20 iterasi k-means (tetap) per tahap, inisialisasi titik ke-⌊jN/k⌋; identik dengan <code>rvq_dari_nol.py</code>.</p>`;
      c('tambah').disabled = s >= 6; c('kurang').disabled = s <= 1;
      plot.redraw();
    };
    c('tambah').addEventListener('click', () => { s = Math.min(6, s + 1); compute(); });
    c('kurang').addEventListener('click', () => { s = Math.max(1, s - 1); compute(); });
    c('ulang').addEventListener('click', () => { s = 1; compute(); });
    el.addEventListener('change', (e) => { if (e.target === c('data')) s = 1; if (e.target.closest('[data-c]')) compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('seed')) compute(); }, 40));
    compute();
  });

  /* =====================================================================
     Lab 35.3 — Thinker & Talker (2D, simulasi)
     ===================================================================== */
  const TT_DEF = { t_pre: 72, ttft_th: 88, r_think: 75, n_lead: 1, ttft_ta: 57, r_talk: 140, t_mtp: 14, C: 1, L: 0, t_dec: 3, s_text: 3.5, n_frame: 60 };
  VAI.lab('lab-thinker-talker', (el) => {
    const { c, r } = kit(el); let res = null;
    const MAP = { C: 'C', L: 'L', nlead: 'n_lead', rth: 'r_think', rta: 'r_talk', tpre: 't_pre', ttfth: 'ttft_th', ttfta: 'ttft_ta', tmtp: 't_mtp', tdec: 't_dec', stext: 's_text', nframe: 'n_frame' };
    const params = () => { const p = {}; Object.entries(MAP).forEach(([k, v]) => { p[v] = +c(k).value; }); return p; };
    const setP = (p) => { Object.entries(MAP).forEach(([k, v]) => { if (p[v] != null) c(k).value = p[v]; }); };
    const COL = (th) => ({ praproses: th.cyan, 'TTFT Thinker': th.yellow, 'tunggu n_ℓ − 1 token': th.yellow, 'TTFT Talker': th.orange, MTP: th.accent, 'frame potongan': th.orange, 'menunggu teks': th.red, decoder: th.green });
    const urai = Plot.mount(r('urai'), ({ ctx, w, theme: th }) => {
      if (!res) return;
      const narrow = w < 560, x0 = 8, x1 = w - 8, xmax = Math.max(400, res.ttfa * 1.12), sx = (v) => x0 + (v / xmax) * (x1 - x0), y = 34, bh = 26, col = COL(th);
      Plot.text(ctx, Plot.fitText(ctx, [`audio pertama = ${nfx(res.ttfa, 2)} ms`, `TTFA ${nfx(res.ttfa, 2)} ms`], w - 16, { size: 12.5, weight: 650, theme: th }), 8, 18, { theme: th, size: 12.5, weight: 650, color: th.ink });
      let t = 0; const labs = [];
      res.parts.forEach(([nm, v]) => { if (v <= 1e-9) return; const xa = sx(t), xb = sx(t + v); ctx.fillStyle = col[nm] || th.muted; ctx.globalAlpha = 0.88; ctx.fillRect(xa, y, Math.max(1, xb - xa), bh); ctx.globalAlpha = 1; if (xb - xa > 26) Plot.text(ctx, nfx(v, v < 10 ? 1 : 0), (xa + xb) / 2, y + 17, { theme: th, size: 11, align: 'center', mono: true, color: th.bg }); labs.push([nm, v, (xa + xb) / 2]); t += v; });
      const ref = sx(234); ctx.strokeStyle = th.ink2; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(ref, y - 6); ctx.lineTo(ref, y + bh + 6); ctx.stroke(); ctx.setLineDash([]);
      Plot.text(ctx, '234 ms (Tabel 2)', ref + 4, y - 8, { theme: th, size: 10.5, color: th.ink2 });
      // legenda komponen (membungkus)
      const items = labs.map(([nm, v]) => ({ label: `${nm} ${nfx(v, v < 10 ? 1 : 0)}`, color: col[nm] || th.muted, mark: 'box' }));
      const rows = Plot.legendRows(ctx, items, w - 16, th); rows.forEach((rw, i) => Plot.legend(ctx, rw, 8, y + bh + 22 + i * 17, th));
      const need = y + bh + 22 + rows.length * 17; if (Math.abs(need - urai.h) > 3) requestAnimationFrame(() => urai.setHeight(need));
    }, { height: 110 });
    const lini = Plot.mount(r('lini'), ({ ctx, w, h, theme: th }) => {
      if (!res) return;
      const narrow = w < 560, lw = narrow ? 52 : 70, x0 = lw, x1 = w - 10, xmax = Math.max(res.selesai, res.ttfa) * 1.04, sx = (v) => x0 + (v / xmax) * (x1 - x0);
      const lanes = [['Thinker', 30], ['Talker', 64], ['audio', 98]];
      lanes.forEach(([nm, y]) => { Plot.text(ctx, nm, lw - 8, y + 4, { theme: th, size: 11.5, align: 'right', color: th.ink2 }); ctx.strokeStyle = th.line; ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke(); });
      for (let m = 1; m <= res.nText; m++) Plot.dot(ctx, sx(res.tText(m)), 30, 2.6, th.yellow);
      ctx.strokeStyle = th.orange; ctx.lineWidth = 1; ctx.beginPath(); for (let k = 1; k <= res.n_frame; k++) { const x = sx(res.ready[k]); ctx.moveTo(x, 56); ctx.lineTo(x, 72); } ctx.stroke();
      res.play.forEach(([i, a, b]) => { ctx.fillStyle = th.orange; ctx.globalAlpha = i % 2 ? 0.85 : 0.6; ctx.fillRect(sx(a), 88, Math.max(1, sx(b) - sx(a) - 0.5), 20); ctx.globalAlpha = 1; });
      res.gaps.forEach(([a, b]) => { ctx.fillStyle = th.red; ctx.fillRect(sx(a), 84, Math.max(1.5, sx(b) - sx(a)), 28); });
      const xt = sx(res.ttfa); ctx.strokeStyle = th.accent; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(xt, 18); ctx.lineTo(xt, 116); ctx.stroke();
      Plot.text(ctx, 'audio pertama', Math.min(xt + 4, x1 - 70), 16, { theme: th, size: 10.5, color: th.accent });
      Plot.axes(ctx, { x0, y0: 118, x1, y1: 122, w: x1 - x0, h: 4 }, { x: [0, xmax], y: [0, 1], theme: th, grid: false, yticks: [], xthin: true, xfmt: (v) => nf(v), xticks: narrow ? 4 : 7 });
      Plot.text(ctx, 'ms sejak akhir ucapan pengguna', x1, h - 4, { theme: th, size: 10.5, align: 'right', color: th.muted });
    }, { height: 160 });
    const compute = () => {
      res = M.thinkerTalker(params());
      syncOut(el, { C: (v) => nf(v), L: (v) => nf(v), nlead: (v) => nf(v), rth: (v) => nf(v), rta: (v) => nf(v), tpre: (v) => nf(v), ttfth: (v) => nf(v), ttfta: (v) => nf(v), tmtp: (v) => nf(v), tdec: (v) => nf(v), stext: (v) => nfx(v, 1), nframe: (v) => `${nf(v)} (${nfx(v * 0.08, 2)} s)` });
      const durasi = (+c('nframe').value) * 80;
      r('out').innerHTML = stat(msx(res.ttfa), 'audio pertama (TTFA)', 'acc')
        + stat(`${msx(res.t_frame)} <span class="m35-badge ${res.rt_ok ? 'ok' : 'no'}">${res.rt_ok ? 'real-time ✓' : 'real-time ✗'}</span>`, 'waktu membuat 1 frame (harus ≤ 80 ms)')
        + stat(msx(res.stall), `total tersendat (${nf(res.gaps.length)} celah)`, res.stall > 0 ? 'bad' : 'good')
        + stat(msx(res.selesai), `selesai diputar (ucapan ${nf(durasi)} ms)`)
        + stat(`${nfx(+c('rth').value, 0)} vs ${nfx(+c('stext').value, 1)}`, 'laju Thinker vs teks diucapkan (token/detik)', +c('rth').value > +c('stext').value ? 'cyan' : 'bad');
      urai.redraw(); lini.redraw();
    };
    c('preset').addEventListener('change', () => { setP(QWEN[+c('preset').dataset.value]); VAI.refreshControls(el); compute(); });
    c('reset').addEventListener('click', () => { setP(TT_DEF); setSeg(c('preset'), 1); VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce(compute, 16));
    compute();
  });

  /* =====================================================================
     Lab 35.4 — Aliran Full-duplex (3D, simulasi; V3)
     ===================================================================== */
  VAI.lab('lab-duplex-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const SX = 0.13, RAIL = [{ nama: 'pengguna', y: 0, z: 0 }, { nama: 'model', y: 1.45, z: 0.8 }, { nama: 'teks batin', y: 2.9, z: 1.6 }];
    const sempit = (host.clientWidth || el.clientWidth) < 560;
    const v = V3.create(host, { height: sempit ? 300 : 430, grid: false, camera: [5.6, 4.4, 9.4], target: [4.9, 1.4, 0.8], help: 'Seret: putar · Scroll: zoom · Arahkan ke lajur: detail langkah' });
    let sim = null, teks = null, t = 74, playing = false, visible = true, raf = 0, last = 0, mesh = null, marker = null, ovBoxes = [], samping = false;
    const N = 75, X = (k) => (k + 0.5) * SX, VIEW3D = [0.12, 0.5, 1.0];
    const state = () => ({ sk: c('sk').dataset.value || 'giliran', mode: c('mode').dataset.value || 'full', reaksi: +c('reaksi').value, tok: c('tok').checked });
    const colors = () => { const g = (n) => VAI.css(n); return { user: g('--cyan'), model: g('--orange'), sem: g('--accent'), txt: g('--yellow'), epad: g('--muted'), off: g('--line-2'), bg: g('--bg'), red: g('--red') }; };
    const stepInfo = (k) => {
      if (!sim) return '';
      const u = sim.user[k], m = sim.model[k], tx = teks[k], s = state();
      return `<b>langkah ${k + 1} · ${nf(k * 80)}–${nf((k + 1) * 80)} ms</b><br>pengguna: ${u ? 'bicara' : 'diam'} · model: ${m ? 'bicara' : 'diam'}<br>teks batin: ${tx === 'W' ? 'token kata' : tx}<br>${s.mode === 'full' ? '17 token diproses (8 + 8 + 1), juga saat diam' : 'half-duplex: aturan VAD memutuskan giliran'}`;
    };
    let rails = [];
    const build3d = () => {
      if (!v) return;
      const THREE = v.THREE, s = state(), cl = colors();
      if (!mesh) {
        const geo = new THREE.BoxGeometry(1, 1, 1), mat = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 });
        mesh = new THREE.InstancedMesh(geo, mat, N * 17); mesh.frustumCulled = false; v.root.add(mesh);
        RAIL.forEach((rl, i) => { v.label(sempit ? ['pengguna', 'model', 'teks'][i] : rl.nama, [sempit ? -0.45 : -0.62, rl.y + 0.12, rl.z], { cls: 'small' }); rails.push(v.box({ size: [N * SX, 1.0, 0.62], pos: [(N * SX) / 2, rl.y + 0.5, rl.z], color: i === 0 ? '--cyan' : i === 1 ? '--orange' : '--yellow', opacity: 0.0001, edges: false, depthWrite: false, tip: (id, obj, hit) => (hit ? stepInfo(Math.max(0, Math.min(N - 1, Math.floor(hit.point.x / SX)))) : '') })); });
        for (let sec = 1; sec <= 6; sec++) v.label(`${sec} s`, [sec * 12.5 * SX, -0.42, -0.6], { cls: 'plain small' });
        marker = v.box({ size: [0.02, 3.4, 2.1], pos: [0, 1.65, 0.8], color: '--red', opacity: 0.3, edges: false });
        const box = new THREE.Box3(new THREE.Vector3(sempit ? -1.05 : -1.35, -0.55, -0.7), new THREE.Vector3(N * SX + 0.25, 3.35, 2.0));
        v.fit(box, 1.0, VIEW3D); build3d.box = box;
      }
      const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p3 = new THREE.Vector3(), sc = new THREE.Vector3(), col = new THREE.Color();
      let n = 0;
      const put = (x, y, z, w, hgt, d, css, fut) => { p3.set(x, y, z); sc.set(w, hgt, d); m4.compose(p3, q, sc); mesh.setMatrixAt(n, m4); col.set(fut ? dim(css, cl.bg, 0.72) : css); mesh.setColorAt(n, col); n++; };
      for (let k = 0; k < N; k++) {
        const fut = k > t;
        if (!s.tok) {
          [[sim.user[k], cl.user, 0], [sim.model[k], cl.model, 1]].forEach(([on, css, ri]) => { const rl = RAIL[ri], hh = on ? 0.34 : 0.05; put(X(k), rl.y + hh / 2, rl.z, SX * 0.86, hh, 0.5, on ? css : cl.off, fut); });
          const tx = teks[k], hh = tx === 'W' ? 0.3 : tx === 'EPAD' ? 0.15 : 0.05; put(X(k), RAIL[2].y + hh / 2, RAIL[2].z, SX * 0.86, hh, 0.5, tx === 'W' ? cl.txt : tx === 'EPAD' ? cl.epad : cl.off, fut);
        } else {
          [[sim.user, cl.user, 0], [sim.model, cl.model, 1]].forEach(([arr, css, ri]) => { const rl = RAIL[ri]; for (let qq = 0; qq < 8; qq++) { const on = qq === 0 ? arr[k] : (k >= 1 && arr[k - 1]); put(X(k), rl.y + (7 - qq) * 0.112 + 0.05, rl.z, SX * 0.8, 0.095, 0.46, on ? (qq === 0 ? cl.sem : css) : cl.off, fut); } });
          const tx = teks[k]; put(X(k), RAIL[2].y + 0.05, RAIL[2].z, SX * 0.8, 0.095, 0.46, tx === 'W' ? cl.txt : tx === 'EPAD' ? cl.epad : cl.off, fut);
        }
      }
      mesh.count = n; mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      marker.position.x = X(t) + SX / 2;
      ovBoxes.forEach((b) => { b.parent && b.parent.remove(b); b.geometry && b.geometry.dispose(); }); ovBoxes = [];
      let k = 0; while (k < N) { if (sim.user[k] && sim.model[k]) { let e = k; while (e < N && sim.user[e] && sim.model[e]) e++; ovBoxes.push(v.box({ size: [(e - k) * SX, 0.02, 1.5], pos: [(k + (e - k) / 2) * SX, -0.02, 0.45], color: '--red', opacity: 0.5, edges: false })); k = e; } else k++; }
    };
    const readout = () => {
      const s = state(), i = sim.info, padFrac = teks.filter((x) => x === 'PAD').length / N;
      show(c('reaksi').closest('.ctrl'), s.mode === 'full');
      syncOut(el, { reaksi: (x) => `${nf(x)} (${nf(x * 80)} ms)`, t: (x) => `${nf(x + 1)} (${nfx((x + 1) * 0.08, 2)} s)` });
      const extra = s.sk === 'giliran' ? stat(nfx(i.jeda, 2) + ' s', `jeda giliran: model mulai ${nfx(i.mulai, 2)} s (${s.mode === 'full' ? 'reaksi model' : 'ambang hening VAD'})`, 'cyan')
        : s.sk === 'sela' ? stat(nfx(i.henti, 2) + ' s', s.mode === 'full' ? 'model berhenti setelah selaan dimulai' : 'VAD memotong respons setelah', 'cyan')
          : stat(nf(sim.model.reduce((a, x, k) => a + (x && sim.user[k] ? 1 : 0), 0)), 'frame suara model selama pengguna bicara', 'cyan');
      r('out').innerHTML = stat(nf(i.tokTotal), `token diproses (${nf(i.n)} langkah × 17, termasuk diam)`, 'acc') + stat(nfx(i.tokPerSec, 1), 'token per detik (17 / 0,08 s)')
        + stat(`${nf(i.nUser)} / ${nf(i.nModel)}`, 'frame bicara pengguna / model') + stat(nfx(i.overlap, 2) + ' s', `tumpang-tindih (${nf(i.ovFrames)} frame)`, i.ovFrames ? 'bad' : '') + extra
        + stat(nfx(padFrac * 100, 1) + '%', 'token teks batin = PAD (seluruh 6 s)') + stat(nf(i.latTeori) + ' ms', 'latensi teoretis Moshi (80 + τ·80)');
      r('info').innerHTML = `<h4>Langkah ${nf(t + 1)} dari 75</h4><p class="small mb0">${stepInfo(t).replace(/^<b>[^<]*<\/b><br>/, '')}</p>${s.mode === 'half' ? '<p class="small muted mb0">Half-duplex: respons mulai setelah hening 500 ms (contoh VAD OpenAI); selaan memotong respons setelah deteksi bicara 240 ms (ilustratif); backchannel tidak mungkin.</p>' : '<p class="small muted mb0">Full-duplex: tidak ada aturan giliran; perilaku skenario mengikuti sidecar R35 (Moshi bereaksi setelah n langkah).</p>'}`;
    };
    const compute = () => { const s = state(); sim = M.duplex(s.sk, { reaksi: s.reaksi, mode: s.mode }); teks = M.teksLajur(sim.model); build3d(); readout(); };
    const setT = (x) => { t = Math.max(0, Math.min(74, Math.round(x))); c('t').value = t; build3d(); readout(); };
    const tick = (now) => { raf = 0; if (!playing || !visible) return; const dt = Math.min(0.1, (now - last) / 1000); last = now; tick.acc = (tick.acc || 0) + dt * 12.5; if (tick.acc >= 1) { const stp = Math.floor(tick.acc); tick.acc -= stp; if (t >= 74) { playing = false; c('play').textContent = 'Putar'; return; } setT(t + stp); } raf = requestAnimationFrame(tick); };
    c('play').addEventListener('click', () => { playing = !playing; c('play').textContent = playing ? 'Jeda' : 'Putar'; if (playing) { if (t >= 74) setT(0); last = performance.now(); tick.acc = 0; if (!raf) raf = requestAnimationFrame(tick); } });
    c('samping').addEventListener('click', () => { if (!v) return; samping = !samping; v.fit(build3d.box, 1.0, samping ? [0.0, 0.16, 1] : VIEW3D); c('samping').textContent = samping ? 'Pandangan 3D' : 'Pandangan samping'; });
    el.addEventListener('change', (e) => { if (e.target.closest('.seg') || e.target === c('tok')) compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('reaksi')) compute(); else if (e.target === c('t')) { playing = false; c('play').textContent = 'Putar'; setT(+c('t').value); } }, 16));
    visibleObs(el, (vis) => { visible = vis; if (vis && playing && !raf) { last = performance.now(); raf = requestAnimationFrame(tick); } });
    window.addEventListener('vai:theme', () => build3d());
    compute();
  });

  /* =====================================================================
     Lab 35.5 — Waterfall Latensi Percakapan (2D, kalkulator)
     ===================================================================== */
  VAI.lab('lab-latensi-suara', (el) => {
    const { c, r } = kit(el); let st = null;
    const KAT = (th) => ({ net: th.muted, eot: th.violet, llm: th.orange, agg: th.yellow, tts: th.green });
    const plot = Plot.mount(r('wf'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const narrow = w < 560, lw = narrow ? 0 : 92, x0 = lw + 6, x1 = w - (narrow ? 52 : 70), tot = Math.max(st.b.total, st.l.total), xmax = Math.max(1600, Math.ceil((tot * 1.08) / 200) * 200), sx = (v) => x0 + (v / xmax) * (x1 - x0), kat = KAT(th);
      const rows = [['berantai', st.b], ['langsung', st.l]], top = 40, rowH = narrow ? 72 : 66, bh = 32;
      // pita aturan praktis + garis target
      const yA = top - 8, yB = top + rows.length * rowH - 8;
      ctx.save(); ctx.beginPath(); ctx.rect(sx(500), yA, sx(800) - sx(500), yB - yA); ctx.clip(); ctx.strokeStyle = th.violet; ctx.globalAlpha = 0.35; ctx.lineWidth = 1; ctx.beginPath(); for (let x = sx(500) - (yB - yA); x < sx(800); x += 7) { ctx.moveTo(x, yB); ctx.lineTo(x + (yB - yA), yA); } ctx.stroke(); ctx.restore();
      [[230, '230'], [500, '500'], [1500, '1.500']].forEach(([v, lb]) => { if (v > xmax) return; const x = sx(v); ctx.strokeStyle = th.ink2; ctx.setLineDash([4, 3]); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, yA); ctx.lineTo(x, yB); ctx.stroke(); ctx.setLineDash([]); Plot.text(ctx, lb, x, yA - 4, { theme: th, size: 10.5, align: 'center', mono: true, color: th.ink }); });
      Plot.text(ctx, narrow ? 'target (ms)' : 'garis target (ms):', x0 - (narrow ? 0 : 4), 14, { theme: th, size: 10.5, align: narrow ? 'left' : 'right', color: th.muted });
      rows.forEach(([nm, wf], i) => {
        const y = top + i * rowH + (narrow ? 16 : 0);
        Plot.text(ctx, nm, narrow ? x0 : lw, narrow ? y - 4 : y + bh / 2 + 4, { theme: th, size: 12, weight: 650, align: narrow ? 'left' : 'right', color: th.ink });
        wf.bars.forEach((b) => { const xa = sx(b.mulai), xb = sx(b.akhir); if (b.d <= 0) return; ctx.fillStyle = kat[b.kat]; ctx.globalAlpha = 0.85; ctx.fillRect(xa, y, Math.max(1, xb - xa - 1), bh); ctx.globalAlpha = 1; if (xb - xa > 30) Plot.text(ctx, xb - xa > 62 ? `${nf(b.d)} · ${nfx((100 * b.d) / wf.total, 0)}%` : nf(b.d), (xa + xb) / 2, y + 18, { theme: th, size: 10.5, align: 'center', mono: true, color: b.kat === 'net' ? th.bg : th.bg }); });
        Plot.text(ctx, `${nf(wf.total)} ms`, sx(wf.total) + 6, y + bh / 2 + 5, { theme: th, size: 12, weight: 700, color: wf.total > 1500 ? th.red : wf.total <= 500 ? th.green : th.ink });
      });
      const ya = top + rows.length * rowH + (narrow ? 12 : 0);
      [0, xmax / 4, xmax / 2, (3 * xmax) / 4, xmax].forEach((v) => Plot.text(ctx, nf(v), sx(v), ya + 6, { theme: th, size: 10.5, align: 'center', mono: true }));
      Plot.legendWrap(ctx, [{ label: 'audio/jaringan', color: kat.net, mark: 'box' }, { label: 'endpointing', color: kat.eot, mark: 'box' }, { label: 'LLM / model', color: kat.llm, mark: 'box' }, { label: 'agregasi', color: kat.agg, mark: 'box' }, { label: 'TTS', color: kat.tts, mark: 'box' }, { label: 'aturan praktis 500–800', color: th.violet }], 6, ya + 26, w - 12, th);
    }, { height: 230 });
    const vals = () => ({ b: { naik: +c('b-naik').value, eot: +c('b-eot').value, llm: +c('b-llm').value, agg: c('aggcalc').checked ? M.agregasi(+c('agg-n').value, +c('agg-r').value) : +c('b-agg').value, tts: +c('b-tts').value, turun: +c('b-turun').value }, l: { naik: +c('l-naik').value, eot: +c('l-eot').value, model: +c('l-model').value, turun: +c('l-turun').value } });
    const compute = () => {
      const arsi = c('arsi').dataset.value || 'b', calc = c('aggcalc').checked;
      el.querySelectorAll('[data-arsi-b]').forEach((n) => show(n, arsi === 'b')); el.querySelectorAll('[data-arsi-l]').forEach((n) => show(n, arsi === 'l'));
      if (arsi === 'b') { el.querySelectorAll('[data-agg-calc]').forEach((n) => show(n, calc)); el.querySelectorAll('[data-agg-slider]').forEach((n) => show(n, !calc)); }
      const v = vals(); st = { b: M.berantai(v.b), l: M.langsung(v.l), v };
      syncOut(el, Object.fromEntries(['b-naik', 'b-eot', 'b-llm', 'b-agg', 'agg-n', 'agg-r', 'b-tts', 'b-turun', 'l-naik', 'l-eot', 'l-model', 'l-turun'].map((k) => [k, (x) => nf(x)])));
      const narrow = plot.w < 560; plot.setHeight(narrow ? 40 + 2 * 72 + 12 + 26 + 3 * 16 + 18 : 40 + 2 * 66 + 26 + 2 * 16 + 18);
      const nonModel = (wf, kats) => wf.bars.filter((b) => kats.includes(b.kat)).reduce((a, b) => a + b.d, 0) / wf.total;
      const tot = Math.max(st.b.total, st.l.total);
      const tabel = (nm, wf) => `<div><h4>${nm}: ${nf(wf.total)} ms</h4><table>${wf.bars.map((b) => `<tr><td>${b.nama}</td><td><code>${nfx(b.d, 1)}</code> ms</td><td>${nfx((100 * b.d) / wf.total, 1)}%</td></tr>`).join('')}</table></div>`;
      r('rinci').innerHTML = `<div class="m35-rinci">${tabel('Berantai', st.b)}${tabel('Langsung', st.l)}</div><p class="small muted mb0">Kontribusi tiap tahap terhadap total. Target: 230 ms rata-rata jeda manusia, 500 ms "typical", 1.500 ms target praktis (primer Pipecat).</p>`;
      r('out').innerHTML = stat(ms(st.b.total), 'berantai: total voice-to-voice', 'acc') + stat(ms(st.l.total), 'langsung: total voice-to-voice', 'cyan')
        + stat((st.b.total - st.l.total < 0 ? '−' : '') + ms(Math.abs(st.b.total - st.l.total)), 'selisih (berantai − langsung)')
        + stat(nfx(100 * nonModel(st.b, ['net', 'eot']), 1) + '%', 'berantai: porsi endpointing + audio') + stat(nfx(100 * nonModel(st.l, ['net', 'eot']), 1) + '%', 'langsung: porsi endpointing + audio')
        + (calc ? stat(msx(v.b.agg), `agregasi = 1.000 × ${nf(+c('agg-n').value)} / ${nf(+c('agg-r').value)}`) : '')
        + (tot > 3000 ? stat('> 3 s', 'terasa putus: sumbu diperpanjang', 'bad') : '');
      plot.redraw();
    };
    const preset = (b, l) => { Object.entries(b || {}).forEach(([k, x]) => { c('b-' + k).value = x; }); Object.entries(l || {}).forEach(([k, x]) => { c('l-' + k).value = x; }); VAI.refreshControls(el); compute(); };
    c('p-pipecat').addEventListener('click', () => { c('aggcalc').checked = false; preset({ naik: 114, eot: 300, llm: 650, agg: 20, tts: 120, turun: 89 }, { naik: 114, eot: 500, model: 234, turun: 89 }); });
    c('p-q1').addEventListener('click', () => { setSeg(c('arsi'), 'l'); preset(null, { eot: 500, model: 234 }); });
    c('p-q4').addEventListener('click', () => { setSeg(c('arsi'), 'l'); preset(null, { eot: 500, model: 728 }); });
    c('p-q6').addEventListener('click', () => { setSeg(c('arsi'), 'l'); preset(null, { eot: 500, model: 1172 }); });
    c('p-moshi').addEventListener('click', () => { setSeg(c('arsi'), 'l'); preset(null, { eot: 0, model: 200 }); });
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', (e) => { if (e.target.closest('.seg') || e.target === c('aggcalc')) compute(); });
    compute();
  });

  /* =====================================================================
     Tabel interaktif peta omni (aset tabel-omni; bukan lab bernomor)
     ===================================================================== */
  const AKSES = { 'bobot-tersedia': ['bobot tersedia', 'a-bobot'], 'api-tertutup': ['API tertutup', 'a-api'], 'belum-ada': ['laporan saja / belum dicek', 'a-belum'] };
  const POLA = { 'full-duplex': 'full-duplex', 'thinker-talker': 'Thinker–Talker', 'speech-to-speech': 'speech-to-speech', 'turn-based': 'turn-based', 'audio-masuk': 'audio masuk → teks', lainnya: 'audio LLM / multimodal' };
  const BLN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'], tgl = (iso) => { const [y, m, d] = iso.split('-').map(Number); return `${d} ${BLN[m - 1]} ${y}`; };
  const srcLabel = (u) => (/arxiv\.org/.test(u) ? 'arXiv' : /huggingface\.co/.test(u) ? 'Hugging Face' : /openai\.com/.test(u) ? 'OpenAI' : /google/.test(u) ? 'Google' : 'sumber');
  VAI.lab('peta-omni', (el) => {
    const { c, r } = kit(el), A = VAI.assets && VAI.assets['tabel-omni'];
    if (!A) { r('isi').innerHTML = '<tr><td colspan="4">Aset tabel-omni tidak termuat.</td></tr>'; return; }
    const render = () => {
      const ak = c('akses').dataset.value || 'semua', po = c('pola').value;
      const rows = A.baris.filter((b) => (ak === 'semua' || b.akses === ak) && (po === 'semua' || b.pola === po));
      r('isi').innerHTML = rows.length ? rows.map((b) => `<tr><td>${esc(b.model)}<div class="m35-src">${b.sumber.map((u) => `<a href="${esc(u)}" target="_blank" rel="noopener">${srcLabel(u)}</a>`).join(' · ')}</div></td><td>${esc(b.organisasi)}<br><span class="small muted">${esc(b.tanggal)}</span></td><td>${esc(b.desain)}<br><span class="small muted">pola: ${POLA[b.pola] || b.pola}</span></td><td><span class="m35-akses ${AKSES[b.akses][1]}">${AKSES[b.akses][0]}</span><br><span class="small">${esc(b.lisensi)}</span><br><span class="small muted">bobot: ${esc(b.bobot)}</span></td></tr>`).join('') : '<tr><td colspan="4" class="muted">Tidak ada baris untuk kombinasi filter ini.</td></tr>';
      r('hit').textContent = `Menampilkan ${rows.length} dari ${A.baris.length} baris · dicek ${tgl(A.meta.tanggal)} · sumber dan lisensi aset: assets/models/tabel-omni.NOTICE.md`;
    };
    el.addEventListener('change', render);
    render();
  });

  /* =====================================================================
     Selftest — nilai acuan dari riset/Python (sidecar R35 §7), bukan dari kode lab ini
     ===================================================================== */
  M.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const rel = (x, e) => Math.max(1e-9, Math.abs(e) * 1e-6);
    // hero: 2 detik
    row('hero-m35', 'Mimi 2 s = 25 frame × 8 = 200 token', M.tokenAudio({ fs: 24000, hop: 1920, Q: 8, K: 2048, D: 2 }).nToken, 200, 0);
    row('hero-m35', 'EnCodec 6 kbps 2 s = 1.200 token', M.tokenAudio({ fs: 24000, hop: 320, Q: 8, K: 1024, D: 2 }).nToken, 1200, 0);
    row('hero-m35', 'teks 2 s Indonesia (150 kpm × 1,642) ≈ 8,21', M.tokenAudio({ fs: 24000, hop: 1920, Q: 8, K: 2048, D: 2, tpk: 1.642 }).teks, 8.21, 1e-9);
    // lab-token-audio
    VEKTOR.token.forEach(([inp, e], i) => {
      const g = M.tokenAudio(inp);
      row('lab-token-audio', `kasus ${i + 1}: f`, g.f, e.f, rel(g.f, e.f));
      row('lab-token-audio', `kasus ${i + 1}: token/detik`, g.tps, e.tps, rel(g.tps, e.tps));
      row('lab-token-audio', `kasus ${i + 1}: bitrate`, g.bitrate, e.bitrate, rel(g.bitrate, e.bitrate));
      row('lab-token-audio', `kasus ${i + 1}: frame dan token (D = ${inp.D})`, g.nFrame * 1e6 + g.nToken, e.nFrame * 1e6 + e.nToken, 0);
      row('lab-token-audio', `kasus ${i + 1}: langkah model/detik (${inp.mode})`, g.steps, e.steps, rel(g.steps, e.steps));
      row('lab-token-audio', `kasus ${i + 1}: rasio audio:teks`, g.rasio, e.rasio, 1e-4);
    });
    // lab-rvq
    const XL = M.dataRVQ(35);
    VEKTOR.lima.forEach(([x, y], i) => row('lab-rvq', `data titik ${i + 1} (paritas Rng)`, Math.abs(XL.data[2 * i] - x) + Math.abs(XL.data[2 * i + 1] - y), 0, 2e-9));
    const k4 = M.rvqDetail(XL, 4, 6);
    row('lab-rvq', 'MSE tahap 0 (data lab)', k4.mse0, VEKTOR.mse0, 1e-6);
    [2, 4, 8, 16].forEach((k) => { const rr = k === 4 ? k4 : M.rvqDetail(XL, k, 6); rr.stages.forEach((st, j) => row('lab-rvq', `k = ${k}, MSE tahap ${j + 1}`, st.mse, VEKTOR.kurva[k][j], 1e-6)); });
    let dc = 0; VEKTOR.c1k4.forEach(([x, y], j) => { dc = Math.max(dc, Math.abs(k4.stages[0].C[2 * j] - x), Math.abs(k4.stages[0].C[2 * j + 1] - y)); });
    row('lab-rvq', 'k = 4 codebook tahap 1 (selisih maks)', dc, 0, 1e-6);
    row('lab-rvq', 'k = 4 indeks 5 titik pertama tahap 1–3', VEKTOR.idx5.every((arr, s) => arr.every((v, i) => k4.stages[s].idx[i] === v)) ? 1 : 0, 1, 0);
    VEKTOR.vq.forEach(([K, e]) => row('lab-rvq', `VQ penuh ${K} centroid`, M.vqFull(XL, K), e, 1e-6));
    const kc = M.rvqDetail(M.DATA_KECIL, 2, 3), vk = VEKTOR.rvqKecil;
    row('lab-rvq', 'data kecil: MSE tahap 0', kc.mse0, vk.mse0, 1e-9);
    vk.stages.forEach((st, j) => { row('lab-rvq', `data kecil: MSE tahap ${j + 1}`, kc.stages[j].mse, st.mse, 1e-6); row('lab-rvq', `data kecil: indeks tahap ${j + 1}`, st.idx.every((v, i) => kc.stages[j].idx[i] === v) ? 1 : 0, 1, 0); });
    row('lab-rvq', 'data kecil tahap 3: entri kembar terdeteksi (kode mati)', kc.stages[2].mati >= 1 ? 1 : 0, 1, 0);
    // lab-thinker-talker
    VEKTOR.tt.forEach(([nm, ubah, ttfa, tf, stall, selesai, rt]) => {
      const g = M.thinkerTalker(ubah);
      row('lab-thinker-talker', `${nm}: TTFA`, g.ttfa, ttfa, 1e-3); row('lab-thinker-talker', `${nm}: t_frame`, g.t_frame, tf, 1e-3);
      row('lab-thinker-talker', `${nm}: tersendat`, g.stall, stall, 1e-3); row('lab-thinker-talker', `${nm}: selesai`, g.selesai, selesai, 1e-3); row('lab-thinker-talker', `${nm}: real-time`, g.rt_ok ? 1 : 0, rt ? 1 : 0, 0);
    });
    const g0 = M.thinkerTalker(); VEKTOR.ready5.forEach((e, i) => row('lab-thinker-talker', `default ready[${i + 1}]`, g0.ready[i + 1], e, 1e-3));
    row('lab-thinker-talker', 'uraian default berjumlah TTFA (72 + 88 + 57 + 14 + 3)', g0.parts.reduce((a, p) => a + p[1], 0), 234, 1e-9);
    // lab-duplex-3d
    const d1 = M.duplex('giliran').info, d2 = M.duplex('sela').info, d3 = M.duplex('sela', { reaksi: 4 }).info, d4 = M.duplex('backchannel').info;
    row('lab-duplex-3d', 'giliran: langkah', d1.n, 75, 0); row('lab-duplex-3d', 'giliran: token total', d1.tokTotal, 1275, 0); row('lab-duplex-3d', 'token per detik', d1.tokPerSec, 212.5, 1e-9);
    row('lab-duplex-3d', 'giliran: frame pengguna / model', d1.nUser * 100 + d1.nModel, 25 * 100 + 33, 0); row('lab-duplex-3d', 'giliran: overlap (s)', d1.overlap, 0, 1e-9); row('lab-duplex-3d', 'giliran: jeda (s)', d1.jeda, 0.16, 1e-9);
    row('lab-duplex-3d', 'sela: frame pengguna / model', d2.nUser * 100 + d2.nModel, 20 * 100 + 45, 0); row('lab-duplex-3d', 'sela: overlap (s)', d2.overlap, 0.16, 1e-9); row('lab-duplex-3d', 'sela: waktu berhenti (s)', d2.henti, 0.16, 1e-9);
    row('lab-duplex-3d', 'sela reaksi 4: frame model', d3.nModel, 47, 0); row('lab-duplex-3d', 'sela reaksi 4: overlap (s)', d3.overlap, 0.32, 1e-9);
    row('lab-duplex-3d', 'backchannel: frame pengguna / model', d4.nUser * 100 + d4.nModel, 50 * 100 + 19, 0); row('lab-duplex-3d', 'backchannel: overlap (s)', d4.overlap, 0.24, 1e-9);
    const mo = M.monolog(KATA_CONTOH, 42);
    row('lab-duplex-3d', 'teks batin contoh: PAD / EPAD / kata', mo.pad * 10000 + mo.epad * 100 + mo.w, 27 * 10000 + 5 * 100 + 10, 0); row('lab-duplex-3d', 'teks batin contoh: fraksi PAD', mo.frac, 0.6429, 1e-4);
    const h1 = M.duplex('giliran', { mode: 'half' }).info, h3 = M.duplex('backchannel', { mode: 'half' });
    row('lab-duplex-3d', 'half-duplex giliran: model mulai (s)', h1.mulai, 2.9, 1e-9); row('lab-duplex-3d', 'half-duplex giliran: jeda (s)', h1.jeda, 0.5, 1e-9);
    row('lab-duplex-3d', 'half-duplex backchannel: frame model selama pengguna bicara', h3.model.reduce((a, x, k) => a + (x && h3.user[k] ? 1 : 0), 0), 0, 0);
    row('lab-duplex-3d', 'latensi teoretis (ms)', d1.latTeori, 160, 0);
    // lab-latensi-suara
    VEKTOR.latensi.forEach(([nm, arsi, ubah, e]) => row('lab-latensi-suara', nm, arsi === 'b' ? M.berantai(ubah).total : M.langsung(ubah).total, e, 1e-9));
    row('lab-latensi-suara', 'agregasi 8 token @60 token/detik (ms)', M.agregasi(8, 60), 133.3333, 1e-4);
    // tabel peta omni
    const A = VAI.assets && VAI.assets['tabel-omni'];
    if (A) { const cnt = (k) => A.baris.filter((b) => b.akses === k).length; row('peta-omni', 'baris tabel-omni', A.baris.length, 17, 0); row('peta-omni', 'bobot tersedia', cnt('bobot-tersedia'), 10, 0); row('peta-omni', 'API tertutup', cnt('api-tertutup'), 5, 0); }
    return out;
  };
})();
