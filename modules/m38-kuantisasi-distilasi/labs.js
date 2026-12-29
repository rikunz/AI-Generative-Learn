/* =========================================================================
   M38 · Kuantisasi, Distilasi & Model Kecil — lab interaktif
   hero-m38 · lab-memori-bit · lab-kuantisasi-nyata · lab-sensitivitas-layer · lab-kisi-kuantisasi-3d · lab-distilasi
   Semua angka dihitung di browser:
   - kuantizer modul (quantMat) = resep R38 §7.0 dan project/llm_mini/quantize.py: float64, pembulatan ke genap (rne),
     grup per tensor logis (36 matriks) atau per baris. Saat build, LM.quant di lm.js menskalakan kelima layer sekaligus
     untuk per tensor; orchestrator memperbaikinya 26 Des 2026 dan kini hasilnya identik dengan kuantizer modul (dicek selftest per kanal).
   - model stories260K dijalankan dengan LM (lm.js); evaluasi 3 cerita × 199 token (ids sidecar R38) dikerjakan per
     frame (≤ 10 ms) supaya halaman tetap responsif.
   - training distilasi mainan (18 parameter) berjalan di browser, float64, identik dengan skrip R38 part3.py.
   VAI.m38.selftest() menguji inti setiap lab terhadap vektor uji R38 §7 dan paritas dengan Python (paritas_kuantisasi.py).
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m38 = VAI.m38 || {});

  /* sidecar R38 kuantisasi_260k.rows (kolom *_lab; numpy, 3 cerita evaluasi lab) — [emb?, skema, bit, gran T|C, kl, ppl, top1] */
  const REF_ROWS = [[0,"sym",8,"T",0.002381,3.705292,0.976431],[0,"sym",8,"C",0.000429,3.687823,0.986532],[0,"sym",6,"T",0.052843,3.873724,0.888889],[0,"sym",6,"C",0.006765,3.729813,0.961279],[0,"sym",5,"T",0.262193,4.897812,0.765993],[0,"sym",5,"C",0.028469,3.782132,0.905724],[0,"sym",4,"T",1.99644,27.12851,0.323232],[0,"sym",4,"C",0.176445,4.34343,0.801347],[0,"sym",3,"T",5.73951,1106.917,0.037037],[0,"sym",3,"C",1.82724,22.26244,0.341751],[0,"sym",2,"T",10.9321,202704.4,0.011785],[0,"sym",2,"C",7.8469,7917.735,0.005051],[0,"asym",8,"T",0.001994,3.711767,0.959596],[0,"asym",8,"C",0.000356,3.692878,0.984848],[0,"asym",6,"T",0.039897,3.888559,0.905724],[0,"asym",6,"C",0.005368,3.698815,0.962963],[0,"asym",5,"T",0.227097,4.680705,0.767677],[0,"asym",5,"C",0.024209,3.804356,0.910774],[0,"asym",4,"T",1.62815,18.66623,0.402357],[0,"asym",4,"C",0.121663,4.233056,0.821549],[0,"asym",3,"T",4.88789,459.3929,0.075758],[0,"asym",3,"C",0.969085,9.801651,0.530303],[0,"asym",2,"T",7.41542,5666.975,0.015152],[0,"asym",2,"C",4.79619,432.2796,0.065657],[0,"t","t","T",5.79136,1098.405,0.052189],[0,"t","t","C",4.63762,324.5111,0.053872],[1,"sym",8,"T",0.003059,3.695433,0.964646],[1,"sym",8,"C",0.000579,3.685652,0.981481],[1,"sym",6,"T",0.067239,3.873062,0.861953],[1,"sym",6,"C",0.009255,3.727205,0.956229],[1,"sym",5,"T",0.326538,5.2533,0.73569],[1,"sym",5,"C",0.041207,3.859459,0.882155],[1,"sym",4,"T",2.29604,36.71086,0.279461],[1,"sym",4,"C",0.222007,4.501465,0.76431],[1,"sym",3,"T",8.25123,13972.33,0.011785],[1,"sym",3,"C",2.285,36.35919,0.257576],[1,"sym",2,"T",9.71495,56752.37,0.001684],[1,"sym",2,"C",9.94203,71538.1,0.008418],[1,"asym",8,"T",0.002599,3.711448,0.957912],[1,"asym",8,"C",0.000472,3.693125,0.984848],[1,"asym",6,"T",0.049896,3.930687,0.872054],[1,"asym",6,"C",0.006787,3.715837,0.954545],[1,"asym",5,"T",0.266705,4.869489,0.747475],[1,"asym",5,"C",0.032724,3.86951,0.909091],[1,"asym",4,"T",1.89812,25.0358,0.326599],[1,"asym",4,"C",0.152832,4.388387,0.80303],[1,"asym",3,"T",6.00172,1334.457,0.053872],[1,"asym",3,"C",1.24436,13.14302,0.439394],[1,"asym",2,"T",9.40012,39962.29,0],[1,"asym",2,"C",6.4339,1965.824,0.043771],[1,"t","t","T",4.89505,463.6902,0.053872],[1,"t","t","C",3.94157,187.2179,0.06734]];
  const EVAL_IDS = [[1,385,328,432,383,286,261,268,414,422,395,405,263,415,414,401,396,267,280,327,322,265,352,414,287,426,346,394,261,259,388,270,277,372,322,261,349,412,315,335,282,414,304,261,416,288,412,421,419,395,410,454,414,411,426,368,323,281,391,266,267,272,417,264,265,270,277,372,267,344,294,426,346,349,295,413,266,267,259,412,421,433,267,405,426,342,279,411,429,292,266,267,352,412,271,426,368,414,430,263,377,267,345,259,411,316,415,267,268,425,422,265,352,412,435,302,432,398,265,416,281,263,377,279,327,416,269,272,414,306,327,266,265,270,277,372,426,346,259,325,266,267,410,354,411,427,312,272,271,415,432,398,281,286,267,414,268,346,279,292,416,439,413,409,416,327,263,415,294,267,400,426,410,454,414,415,416,416,422,410,276,412,421,417,451,266,366,381,297,309,284,414,276,322,265,270,277,372,426],[1,403,407,261,378,432,383,286,261,268,414,422,395,326,426,326,401,396,267,337,261,413,265,298,295,418,302,426,346,263,389,352,379,269,410,449,425,423,427,261,413,265,282,295,433,426,385,328,432,326,298,309,350,419,316,318,264,285,345,282,412,427,285,426,346,391,266,267,337,335,265,298,315,421,426,410,447,413,265,282,295,433,432,326,286,337,299,335,265,298,295,418,302,426,346,259,325,266,262,287,411,278,411,412,360,419,432,398,312,284,380,411,270,288,284,414,360,426,291,329,295,280,389,297,309,349,414,427,432,398,312,286,296,431,411,426,326,286,393,329,429,412,425,372,281,263,389,270,425,420,413,345,278,411,428,426,326,439,419,357,262,423,290,266,269,336,432,313,434,415,293,286,297,309,297,417,331,267,284,411,272,315,356,443,410,452,277,261,276,262,285,417,277,419,443,436,326,286,393],[1,403,407,261,378,432,383,286,261,297,417,331,269,401,396,322,261,259,420,412,271,426,291,262,415,314,427,277,419,268,420,414,429,429,414,421,417,269,259,292,422,265,270,287,406,426,385,328,432,261,370,352,412,271,349,295,413,266,267,279,325,360,311,279,303,331,426,410,291,352,412,431,413,336,432,313,434,415,303,433,364,432,280,415,414,429,414,421,294,411,268,420,303,402,426,436,291,410,325,402,284,303,262,423,290,266,269,349,295,413,266,267,272,411,411,421,393,426,274,415,293,378,432,265,352,412,430,430,275,280,389,278,290,427,353,411,269,272,414,306,327,265,268,421,414,340,419,426,368,323,265,416,432,265,352,412,430,430,275,336,432,313,442,279,289,439,413,409,416,327,263,415,294,439,419,322,429,420,266,417,430,305,267,352,412,331,432,329,415,417,264,261,280,347,433,417,411,426,436]];
  const GREEDY_REF = "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball.";
  /* sidecar R38 sensitivitas_260k (kl_lab) */
  const REF_SENS = {"4T":{"emb":0.185305,"wq0":0.015577,"wk0":0.04362,"wv0":0.004609,"wo0":0.010784,"w10":0.018194,"w20":0.041265,"w30":0.012806,"wq1":0.021579,"wk1":0.188584,"wv1":0.007068,"wo1":0.00553,"w11":0.022067,"w21":0.017691,"w31":0.015493,"wq2":0.014174,"wk2":0.032629,"wv2":0.009867,"wo2":0.003766,"w12":0.019951,"w22":0.019386,"w32":0.015545,"wq3":0.030219,"wk3":0.094263,"wv3":0.011225,"wo3":0.003953,"w13":0.036418,"w23":0.027816,"w33":0.026256,"wq4":0.015187,"wk4":0.051861,"wv4":0.015518,"wo4":0.005554,"w14":0.032791,"w24":0.041462,"w34":0.021723},"3T":{"emb":1.69659,"wq0":0.132948,"wk0":0.207996,"wv0":0.022958,"wo0":0.065897,"w10":0.161868,"w20":0.308697,"w30":0.11923,"wq1":0.241446,"wk1":0.248322,"wv1":0.034293,"wo1":0.033541,"w11":0.210909,"w21":0.104927,"w31":0.097521,"wq2":0.063543,"wk2":0.120116,"wv2":0.046665,"wo2":0.024221,"w12":0.163312,"w22":0.128703,"w32":0.101463,"wq3":0.103749,"wk3":0.243137,"wv3":0.038297,"wo3":0.026019,"w13":0.185783,"w23":0.159089,"w33":0.152005,"wq4":0.076375,"wk4":0.112689,"wv4":0.076245,"wo4":0.025258,"w14":0.158607,"w24":0.2487,"w34":0.102235},"2T":{"emb":6.01768,"wq0":0.355094,"wk0":0.568902,"wv0":0.259767,"wo0":0.299518,"w10":0.976605,"w20":0.928482,"w30":1.03965,"wq1":0.551969,"wk1":0.707717,"wv1":0.212489,"wo1":0.394947,"w11":0.937525,"w21":0.834627,"w31":0.918122,"wq2":0.14636,"wk2":0.244583,"wv2":0.121305,"wo2":0.102823,"w12":0.665824,"w22":0.589161,"w32":0.693147,"wq3":0.213418,"wk3":0.250895,"wv3":0.172823,"wo3":0.164715,"w13":0.64041,"w23":0.623114,"w33":0.712958,"wq4":0.177791,"wk4":0.187041,"wv4":0.19443,"wo4":0.147457,"w14":0.790511,"w24":0.731189,"w34":0.66181},"3C":{"emb":0.252278,"wq0":0.004585,"wk0":0.010814,"wv0":0.005717,"wo0":0.004347,"w10":0.019181,"w20":0.053281,"w30":0.018425,"wq1":0.005544,"wk1":0.046979,"wv1":0.015044,"wo1":0.004364,"w11":0.024844,"w21":0.029503,"w31":0.028439,"wq2":0.005499,"wk2":0.013035,"wv2":0.012683,"wo2":0.004588,"w12":0.027672,"w22":0.030208,"w32":0.027892,"wq3":0.008655,"wk3":0.021549,"wv3":0.017845,"wo3":0.007739,"w13":0.035966,"w23":0.040304,"w33":0.037312,"wq4":0.004882,"wk4":0.019582,"wv4":0.030386,"wo4":0.006974,"w14":0.047342,"w24":0.043433,"w34":0.039898}};
  const REF_LAYER = {"4T":{"emb":0.185305,"L0":0.221783,"L1":0.396034,"L2":0.128063,"L3":0.278832,"L4":0.193119},"3T":{"emb":1.69659,"L0":2.16792,"L1":1.40368,"L2":1.35683,"L3":1.24754,"L4":0.995229},"2T":{"emb":6.01768,"L0":3.52281,"L1":1.35781,"L2":0.734283,"L3":0.845009,"L4":0.939947}};
  const NF4 = [-1,-0.6961928009986877,-0.5250730514526367,-0.39491748809814453,-0.28444138169288635,-0.18477343022823334,-0.09105003625154495,0,0.07958029955625534,0.16093020141124725,0.24611230194568634,0.33791524171829224,0.44070982933044434,0.5626170039176941,0.7229568362236023,1];
  /* sidecar R38 histogram_kisi_260k: galat relatif acuan (numpy) per kelompok */
  const REF_GRID = {"emb":{"int4":[0.1772,0.1081],"nf4":[0.1175,0.0981],"fp4":[0.1169,0.111],"emp":[0.1422,null]},"L0":{"int4":[0.2495,0.1074],"nf4":[0.1585,0.0936],"fp4":[0.1577,0.1061],"emp":[0.2435,null]},"L1":{"int4":[0.2202,0.1069],"nf4":[0.1422,0.0923],"fp4":[0.1447,0.1068],"emp":[0.2233,null]},"L2":{"int4":[0.22,0.1093],"nf4":[0.1426,0.0916],"fp4":[0.1434,0.1051],"emp":[0.2293,null]},"L3":{"int4":[0.2245,0.1075],"nf4":[0.146,0.0916],"fp4":[0.1479,0.1053],"emp":[0.2229,null]},"L4":{"int4":[0.2318,0.1093],"nf4":[0.1487,0.0931],"fp4":[0.1501,0.1069],"emp":[0.2265,null]}};
  const DIST = { C: 6, sigma: 0.55, Xtr: [[1.795,0.076],[1.148,0.48],[1.247,0.84],[0.362,0.495],[0.55,1.582],[1.198,1.362],[0.206,0.585],[0.597,0.604],[-1.536,0.081],[-0.31,0.288],[-0.678,0.849],[-1.28,0.623],[-0.29,0.735],[-0.749,0.262],[-1.148,0.007],[-0.576,-0.851],[-0.75,-1.068],[-0.071,-1.452],[0.526,-1.272],[0.603,-0.893],[0.559,0.032],[-0.465,-0.49],[1.433,-1.372],[0.916,-1.183]], ytr: [0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5] };
  const PRESETS = [{"name":"stories260K","p":260032,"real":null},{"name":"SmolLM2-135M","p":134515008,"real":null},{"name":"Qwen3-0.6B (unik)","p":596049920,"real":null},{"name":"BitNet b1.58 2B4T (logis, anggapan 4/byte)","p":2412820480,"real":null},{"name":"gemma-4-E2B-it (tersimpan, termasuk encoder multimodal)","p":5123178051,"real":null},{"name":"Llama 3.1 8B","p":8030261248,"real":null},{"name":"gpt-oss-20b (logis)","p":20914757184,"real":13761264768},{"name":"Gemma 4 31B","p":31273088876,"real":null},{"name":"Qwen3-32B","p":32762123264,"real":null},{"name":"DeepSeek-V3 (tersimpan, termasuk MTP)","p":684489845504,"real":null}];

  /* ---------------------------------------------------------------- util */
  const fx = (v, d = 2) => (Number.isFinite(v) ? Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–');
  const fsig = (v, s = 3) => { if (!Number.isFinite(v)) return '–'; if (v === 0) return '0'; const d = Math.max(0, Math.min(7, s - 1 - Math.floor(Math.log10(Math.abs(v))))); return fx(v, d); };
  const fint = (v) => Number(Math.round(v)).toLocaleString('id-ID');
  const SUPD = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  /** angka sangat kecil: 1,5·10⁻¹¹; selain itu fsig */
  const fkecil = (v, s = 3) => { if (!Number.isFinite(v) || v === 0 || Math.abs(v) >= 1e-4) return fsig(v, s); const e = Math.floor(Math.log10(Math.abs(v))), m = v / 10 ** e; return fx(m, 1) + '·10' + String(e).split('').map((c) => SUPD[c]).join(''); };
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c="${n}"]`), r: (n) => el.querySelector(`[data-role="${n}"]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const raf = (f) => requestAnimationFrame(f);
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const onVisible = (el, cb) => { let vis = true; if ('IntersectionObserver' in window) new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cb && cb(vis); }, { rootMargin: '200px' }).observe(el); return () => vis; };

  /* ---------------------------------------------------------------- inti kuantisasi (paritas dengan Python) */
  /** pembulatan half-to-even, sama dengan torch.round / np.round */
  const rne = (x) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r; };
  /**
   * quantMat(src, rows, cols, bits, scheme, gran, off) — kuantisasi matriks (rows × cols, baris-utama) mulai indeks off.
   * scheme: 'sym' | 'asym' | 'ternary'; gran: 'tensor' (satu skala) | 'channel' (satu skala per baris).
   * → { q: Int32Array, xhat: Float64Array, s: Float64Array (per grup), z: Float64Array | null }
   */
  function quantMat(src, rows, cols, bits, scheme, gran, off = 0) {
    const n = rows * cols, q = new Int32Array(n), xh = new Float64Array(n);
    const G = gran === 'tensor' ? 1 : rows, len = n / G, S = new Float64Array(G), Z = scheme === 'asym' ? new Float64Array(G) : null;
    for (let g = 0; g < G; g++) {
      const a = off + g * len, b = a + len;
      if (scheme === 'sym') {
        const qmax = 2 ** (bits - 1) - 1; let mx = 0;
        for (let i = a; i < b; i++) { const v = Math.abs(src[i]); if (v > mx) mx = v; }
        let s = mx / qmax; if (s === 0) s = 1; S[g] = s;
        for (let i = a; i < b; i++) { const k = clamp(rne(src[i] / s), -qmax, qmax); q[i - off] = k; xh[i - off] = s * k; }
      } else if (scheme === 'asym') {
        const qmax = 2 ** bits - 1; let lo = Infinity, hi = -Infinity;
        for (let i = a; i < b; i++) { const v = src[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
        lo = Math.min(lo, 0); hi = Math.max(hi, 0);
        let s = (hi - lo) / qmax; if (s === 0) s = 1; S[g] = s;
        const z = clamp(rne(-lo / s), 0, qmax); Z[g] = z;
        for (let i = a; i < b; i++) { const k = clamp(rne(src[i] / s) + z, 0, qmax); q[i - off] = k; xh[i - off] = s * (k - z); }
      } else {
        let sum = 0; for (let i = a; i < b; i++) sum += Math.abs(src[i]);
        const gm = sum / len; S[g] = gm;
        for (let i = a; i < b; i++) { const k = clamp(rne(src[i] / (gm + 1e-8)), -1, 1); q[i - off] = k; xh[i - off] = gm * k; }
      }
    }
    return { q, xhat: xh, s: S, z: Z };
  }
  /** FNV-1a 32-bit atas kode q (int32 little-endian), sama dengan paritas_kuantisasi.py */
  const fnv1a = (q) => { let h = 0x811c9dc5; for (let i = 0; i < q.length; i++) { const k = q[i]; for (let j = 0; j < 4; j++) { h ^= (k >>> (8 * j)) & 255; h = Math.imul(h, 0x01000193) >>> 0; } } return h >>> 0; };
  /** 36 matriks logis stories260K (urutan llama2.c: emb, lalu per layer wq wk wv wo w1 w2 w3) */
  function tensorList(cfg) {
    const { dim, kvDim, hidden, L, V } = cfg, out = [{ name: 'emb', key: 'tok', type: 'emb', layer: -1, rows: V, cols: dim, off: 0 }];
    for (let l = 0; l < L; l++) out.push(
      { name: 'wq' + l, key: 'wq', type: 'wq', layer: l, rows: dim, cols: dim, off: l * dim * dim },
      { name: 'wk' + l, key: 'wk', type: 'wk', layer: l, rows: kvDim, cols: dim, off: l * kvDim * dim },
      { name: 'wv' + l, key: 'wv', type: 'wv', layer: l, rows: kvDim, cols: dim, off: l * kvDim * dim },
      { name: 'wo' + l, key: 'wo', type: 'wo', layer: l, rows: dim, cols: dim, off: l * dim * dim },
      { name: 'w1' + l, key: 'w1', type: 'w1', layer: l, rows: hidden, cols: dim, off: l * hidden * dim },
      { name: 'w2' + l, key: 'w2', type: 'w2', layer: l, rows: dim, cols: hidden, off: l * dim * hidden },
      { name: 'w3' + l, key: 'w3', type: 'w3', layer: l, rows: hidden, cols: dim, off: l * hidden * dim });
    return out;
  }
  /**
   * quantModel(base, {bits, scheme, gran, emb, names}) → {model, relErr, nq, groups}
   * names: Set nama logis yang dikuantisasi (null = semua; emb:false melewatkan embedding). Norm tidak disentuh.
   */
  function quantModel(base, o) {
    const W = Object.assign({}, base.W), copies = {}; let se = 0, ss = 0, nq = 0, groups = 0;
    for (const t of tensorList(base.cfg)) {
      if (o.names ? !o.names.has(t.name) : t.name === 'emb' && o.emb === false) continue;
      const src = base.W[t.key];
      if (!copies[t.key]) { copies[t.key] = Float32Array.from(src); W[t.key] = copies[t.key]; }
      const r = quantMat(src, t.rows, t.cols, o.bits, o.scheme, o.gran, t.off), dst = copies[t.key];
      for (let i = 0; i < r.xhat.length; i++) { const v0 = src[t.off + i], e = r.xhat[i] - v0; se += e * e; ss += v0 * v0; dst[t.off + i] = r.xhat[i]; }
      nq += t.rows * t.cols; groups += r.s.length;
    }
    if (base.cfg.shared) W.cls = W.tok;
    const m = LM.build(Object.assign({}, base.cfg), W); m.tok = base.tok;
    return { model: m, relErr: Math.sqrt(se / (ss || 1)), nq, groups };
  }

  /* ---------------------------------------------------------------- model, referensi, evaluasi per frame */
  let BASE = null;
  const base = () => (BASE = BASE || LM.load(VAI.weights['stories260k']));
  let REF = null, REF_GEN = null;
  /** referensi fp32: peluang per posisi (594 × 512, float64), −entropi, argmax, target */
  function* refGen(m) {
    const V = m.cfg.V, tot = EVAL_IDS.reduce((a, ids) => a + ids.length - 1, 0);
    const pref = new Float64Array(tot * V), hneg = new Float64Array(tot), amax = new Int32Array(tot), tgt = new Int32Array(tot);
    let n = 0, nll = 0;
    for (const ids of EVAL_IDS) {
      const cache = m.newCache();
      for (let p = 0; p < ids.length - 1; p++) {
        const z = m.step(ids[p], cache);
        let mx = -Infinity, a = 0; for (let i = 0; i < V; i++) if (z[i] > mx) { mx = z[i]; a = i; }
        let se = 0; for (let i = 0; i < V; i++) se += Math.exp(z[i] - mx);
        const lse = mx + Math.log(se), o = n * V; let h = 0;
        for (let i = 0; i < V; i++) { const lp = z[i] - lse, pr = Math.exp(lp); pref[o + i] = pr; h += pr * lp; }
        hneg[n] = h; amax[n] = a; tgt[n] = ids[p + 1]; nll -= z[ids[p + 1]] - lse; n++;
        if ((p & 7) === 7) yield n / tot;
      }
    }
    REF = { pref, hneg, amax, tgt, n, V, ppl: Math.exp(nll / n) };
  }
  function* needRef() { if (REF) return; if (!REF_GEN) REF_GEN = refGen(base()); while (!REF) { const r = REF_GEN.next(); if (r.done) break; yield r.value; } }
  /** KL(P_fp32 ‖ P_q) rata-rata per posisi, PPL, kesepakatan top-1 — sama dengan metrics() R38 §4.2 */
  function* evalGen(m) {
    yield* needRef();
    const { pref, hneg, amax, tgt, V } = REF, tot = REF.n; let n = 0, kl = 0, nll = 0, ag = 0;
    for (const ids of EVAL_IDS) {
      const cache = m.newCache();
      for (let p = 0; p < ids.length - 1; p++) {
        const z = m.step(ids[p], cache);
        let mx = -Infinity, a = 0; for (let i = 0; i < V; i++) if (z[i] > mx) { mx = z[i]; a = i; }
        let se = 0; for (let i = 0; i < V; i++) se += Math.exp(z[i] - mx);
        const lse = mx + Math.log(se), o = n * V; let cross = 0;
        for (let i = 0; i < V; i++) cross += pref[o + i] * (z[i] - lse);
        kl += hneg[n] - cross; nll -= z[tgt[n]] - lse; if (a === amax[n]) ag++; n++;
        if ((p & 7) === 7) yield n / tot;
      }
    }
    return { kl: kl / n, ppl: Math.exp(nll / n), top1: ag / n, n };
  }
  const runSync = (gen) => { let r; while (!(r = gen.next()).done); return r.value; };
  /** jalankan generator per frame (≤ budget ms); berhenti sementara bila visible() false; → {cancel()} */
  function runJob(gen, { budget = 10, visible = () => true, onProgress, onDone } = {}) {
    let dead = false, busy = 0;
    const tick = () => {
      if (dead) return;
      if (!visible()) { setTimeout(() => raf(tick), 300); return; }
      const s = performance.now(); let r;
      try { do { r = gen.next(); if (r.done) { dead = true; busy += performance.now() - s; if (onDone) onDone(r.value, busy); return; } } while (performance.now() - s < budget); }
      catch (e) { dead = true; console.error('[M38]', e); return; }
      busy += performance.now() - s;
      if (onProgress) onProgress(r.value);
      raf(tick);
    };
    raf(tick);
    return { cancel() { dead = true; } };
  }
  /** teks greedy 40 token dari "Once upon a time" → [{t, id}] tanpa BOS (sama dengan greedy() R38) */
  const greedyToks = (m) => { const g = LM.generate(m, 'Once upon a time', { steps: 40, temperature: 0 }); let prev = 1; return g.ids.slice(1).map((id) => { const t = m.tok.piece(prev, id); prev = id; return { t, id }; }); };
  M.quantMat = quantMat; M.rne = rne; M.fnv1a = fnv1a; M.tensorList = tensorList; M.quantModel = quantModel;

  /* ---------------------------------------------------------------- data format memori */
  const FORMATS = [
    { id: 'fp32', name: 'FP32', bpw: 32 }, { id: 'bf16', name: 'BF16', bpw: 16 }, { id: 'q8_0', name: 'Q8_0', bpw: 8.5 },
    { id: 'fp8', name: 'FP8 (+ skala blok ≈ 8)', short: 'FP8', bpw: 8 }, { id: 'q6_k', name: 'Q6_K (blok)', short: 'Q6_K', bpw: 6.5625 },
    { id: 'q5_k_m', name: 'Q5_K_M (rata-rata berkas)', short: 'Q5_K_M', bpw: 5.7036 }, { id: 'q4_k_m', name: 'Q4_K_M (rata-rata berkas)', short: 'Q4_K_M', bpw: 4.8944 },
    { id: 'q4_0', name: 'Q4_0', bpw: 4.5 }, { id: 'nvfp4', name: 'NVFP4', bpw: 4.5 }, { id: 'mxfp4', name: 'MXFP4', bpw: 4.25 },
    { id: 'iq4_xs', name: 'IQ4_XS (blok)', short: 'IQ4_XS', bpw: 4.25 }, { id: 'nf4', name: 'NF4 + double quant', short: 'NF4+DQ', bpw: 4.127 },
    { id: 'q3_k_m', name: 'Q3_K_M (rata-rata berkas)', short: 'Q3_K_M', bpw: 3.996 }, { id: 'q2_k', name: 'Q2_K (rata-rata berkas)', short: 'Q2_K', bpw: 3.1593 },
    { id: 'tq2_0', name: 'TQ2_0 (ternary)', short: 'TQ2_0', bpw: 2.0625 }, { id: 'ptq1_0', name: 'PTQ1_0 (ternary)', short: 'PTQ1_0', bpw: 1.75 },
    { id: 'tq1_0', name: 'TQ1_0 (ternary)', short: 'TQ1_0', bpw: 1.6875 }, { id: 'log23', name: 'ideal log₂3', short: 'log₂3', bpw: Math.log2(3) },
  ];
  const PRESET_NOTE = {
    0: 'Model lab modul ini. 260.032 parameter terlatih; norm (704 angka) ikut dihitung.',
    2: 'Hitungan unik. Berkas safetensors menyimpan 751.632.384 karena lm_head yang diikat (tied) ikut disimpan.',
    3: 'Hitungan logis dengan anggapan empat bobot ternary per byte (API HF: 328.775.680 BF16 + 521.011.200 U8). Model ini dilatih ternary, jadi format ternary memang formatnya.',
    4: 'Jumlah elemen tersimpan BF16, termasuk encoder multimodal.',
    6: 'Hitungan logis API (nilai FP4 dihitung satu per satu). Berkas rilis menyimpan expert dalam MXFP4 dan sisanya BF16, jadi jauh lebih kecil daripada BF16 penuh.',
    9: 'Jumlah tersimpan termasuk modul MTP (671B + 14B). MoE tetap harus memuat semua expert, walau hanya sebagian aktif per token.',
  };
  const bytesOf = (p, bpw) => (p * bpw) / 8;
  M.bytesOf = bytesOf; M.FORMATS = FORMATS;

  /* =====================================================================
     HERO — bit lebih sedikit: memori model 8B turun, kisi vektor contoh melebar (dihitung tiap frame)
     ===================================================================== */
  VAI.lab('hero-m38', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: jumlah bit per bobot berganti 8, 6, 4, 3, 2. Atas: ukuran bobot Llama 3.1 8B pada tiap jumlah bit. Bawah: enam angka contoh digeser ke kisi kuantisasi asimetris; jarak kisi dan galat membesar saat bit berkurang.');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'Llama 3.1 8B (bobot saja, tanpa skala) · vektor contoh, kuantisasi asimetris'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), X = [-1.3, -0.45, 0.07, 0.38, 0.91, 2.4], P8 = 8030261248, BITS = [8, 6, 4, 3, 2], ROWS = [16, 8, 6, 4, 3, 2];
    let w = 400, h = 320, k = 2, visible = true, tLast = 0;
    const qz = (b) => { const qmax = 2 ** b - 1, s = 3.7 / qmax, z = clamp(rne(1.3 / s), 0, qmax), q = X.map((x) => clamp(rne(x / s) + z, 0, qmax)); return { s, z, qmax, xh: q.map((v) => s * (v - z)) }; };
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw(); };
    const draw = () => {
      const th = Plot.theme(), b = BITS[k], r = qz(b), pad = 14, fs = w < 420 ? 11 : 12;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Bit lebih sedikit: memori turun, kisi melebar', 'Memori turun, kisi melebar'], w - 2 * pad, { size: fs + 2, weight: 700, theme: th }), pad, 22, { theme: th, size: fs + 2, weight: 700, color: th.ink });
      const capH = (cap.offsetHeight || 22) + 12, top = 34, lw = w < 420 ? 74 : 92, barH = (h - top - capH) * 0.52, rowH = barH / ROWS.length, x0 = pad + lw, x1 = w - pad - 70;
      ROWS.forEach((bb, i) => {
        const y = top + i * rowH, on = bb === b, gb = bytesOf(P8, bb) / 1e9, bw = ((x1 - x0) * bb) / 16;
        Plot.text(ctx, bb === 16 ? '16 bit (BF16)' : `${bb} bit`, x0 - 8, y + rowH * 0.62, { theme: th, size: fs, align: 'right', color: on ? th.ink : th.muted, weight: on ? 700 : 500 });
        ctx.save(); ctx.globalAlpha = on ? 0.95 : 0.35; ctx.fillStyle = on ? th.accent : th.cyan; Plot.rrect(ctx, x0, y + rowH * 0.18, Math.max(2, bw), rowH * 0.64, 4); ctx.fill(); ctx.restore();
        Plot.text(ctx, fx(gb, 2) + ' GB', x0 + bw + 6, y + rowH * 0.62, { theme: th, size: fs, color: on ? th.ink : th.muted, weight: on ? 700 : 500 });
      });
      // garis bilangan
      const ly = top + barH + (h - top - barH - capH) * 0.5, nx0 = pad + 10, nx1 = w - pad - 10, lo = -1.6, hi = 2.75, sx = (v) => nx0 + ((v - lo) / (hi - lo)) * (nx1 - nx0);
      ctx.strokeStyle = th.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(nx0, ly); ctx.lineTo(nx1, ly); ctx.stroke();
      ctx.strokeStyle = th.violet; ctx.globalAlpha = b >= 6 ? 0.45 : 0.95; ctx.lineWidth = b >= 6 ? 1 : 2;
      for (let q = 0; q <= r.qmax; q++) { const v = r.s * (q - r.z), x = sx(v); if (x < nx0 - 1 || x > nx1 + 1) continue; ctx.beginPath(); ctx.moveTo(x, ly - 10); ctx.lineTo(x, ly + 10); ctx.stroke(); }
      ctx.globalAlpha = 1; ctx.lineWidth = 1;
      Plot.text(ctx, `kisi ${b} bit: ${r.qmax + 1} level`, nx1, ly - 30, { theme: th, size: fs - 1, align: 'right', color: th.violet, weight: 650 });
      const zx = sx(0); ctx.strokeStyle = th.ink2; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(zx, ly - 10); ctx.lineTo(zx, ly + 10); ctx.stroke(); ctx.lineWidth = 1;
      Plot.text(ctx, '0', zx, ly + 24, { theme: th, size: fs - 1, align: 'center', color: th.muted });
      let emax = 0;
      X.forEach((x, i) => {
        const xa = sx(x), xb = sx(r.xh[i]), e = Math.abs(x - r.xh[i]); emax = Math.max(emax, e);
        ctx.strokeStyle = th.red; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(xa, ly - 16); ctx.lineTo(xb, ly - 16); ctx.stroke(); ctx.lineWidth = 1;
        Plot.dot(ctx, xa, ly - 16, 5, th.cyan); Plot.dot(ctx, xb, ly, 4.2, th.accent);
      });
      const t1 = `b = ${b} · s = ${fx(r.s, 4)} · galat maks ${fx(emax, 4)} ≤ s/2 = ${fx(r.s / 2, 4)}`;
      Plot.text(ctx, Plot.fitText(ctx, [t1, `b = ${b} · galat maks ${fx(emax, 3)} ≤ s/2 ${fx(r.s / 2, 3)}`], w - 2 * pad, { size: fs, theme: th }), pad, ly + 44, { theme: th, size: fs, color: th.ink2 });
    };
    const loop = (now) => { if (!visible) return; if (now - tLast > 2300) { k = (k + 1) % BITS.length; tLast = now; draw(); } raf(loop); };
    new ResizeObserver(size).observe(el); size();
    window.addEventListener('vai:theme', draw);
    if (reduced()) return;
    new IntersectionObserver((e) => { const v = e[e.length - 1].isIntersecting; if (v && !visible) { visible = true; raf(loop); } else if (!v) visible = false; }).observe(el);
    raf(loop);
  }, { eager: true });

  /* =====================================================================
     Lab — Kalkulator memori per bit (2D, kalkulator)
     ===================================================================== */
  VAI.lab('lab-memori-bit', (el) => {
    const { c, r } = kit(el);
    c('preset').innerHTML = PRESETS.map((p, i) => `<option value="${i}"${i === 5 ? ' selected' : ''}>${esc(p.name)}</option>`).join('') + '<option value="custom">bebas: geser jumlah parameter</option>';
    c('fmt').innerHTML = FORMATS.map((f) => `<option value="${f.id}"${f.id === 'q4_k_m' ? ' selected' : ''}>${esc(f.name)} · ${fx(f.bpw, f.bpw % 1 ? 4 : 0).replace(/0+$/, '').replace(/,$/, '')} bpw</option>`).join('');
    let st = null;
    const unitDiv = (u) => (u === 'GiB' ? 2 ** 30 : 1e9);
    const plot = Plot.mount(r('bars'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const narrow = w < 520, fs = narrow ? 11 : 12, lw = narrow ? 64 : 176, top = 34, rowH = narrow ? 19 : 20, gap = 3, x0 = lw + 8, x1 = w - (narrow ? 64 : 84);
      const ud = unitDiv(st.unit), usable = (st.ram * 2 ** 30 * 0.85) / ud, vals = FORMATS.map((f) => bytesOf(st.p, f.bpw) / ud), vmax = Math.max(vals[0], usable) * 1.04, sx = (v) => x0 + ((x1 - x0) * v) / vmax;
      Plot.text(ctx, Plot.fitText(ctx, [`Ukuran bobot ${st.name} (${st.unit})`, `Ukuran bobot (${st.unit})`], w - 16, { size: fs + 1, weight: 650, theme: th }), 8, 18, { theme: th, size: fs + 1, weight: 650, color: th.ink2 });
      FORMATS.forEach((f, i) => {
        const y = top + i * (rowH + gap), v = vals[i], on = f.id === st.fmt, fit = v <= usable;
        Plot.text(ctx, narrow ? f.short || f.name : f.name, x0 - 8, y + rowH * 0.7, { theme: th, size: fs, align: 'right', color: on ? th.ink : th.ink2, weight: on ? 700 : 500 });
        ctx.save(); ctx.globalAlpha = on ? 0.95 : 0.55; ctx.fillStyle = on ? th.accent : fit ? th.cyan : th.red; Plot.rrect(ctx, x0, y + 2, Math.max(1.5, sx(v) - x0), rowH - 4, 3); ctx.fill(); ctx.restore();
        const txt = (v >= 1000 ? fx(v, 0) : v >= 100 ? fx(v, 1) : v >= 0.01 ? fx(v, 2) : fsig(v, 2));
        Plot.text(ctx, txt, Math.min(sx(v) + 5, w - 8), y + rowH * 0.7, { theme: th, size: fs, color: on ? th.ink : th.muted, mono: true, align: sx(v) + 5 > w - 60 ? 'right' : 'left' });
      });
      const xr = sx(usable), yb = top + FORMATS.length * (rowH + gap);
      ctx.save(); ctx.strokeStyle = th.red; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(xr, top - 6); ctx.lineTo(xr, yb); ctx.stroke(); ctx.restore();
      Plot.text(ctx, `${fx(st.ram, 0)} GiB × 0,85`, clamp(xr, x0 + 40, w - 50), yb + 15, { theme: th, size: fs - 1, align: 'center', color: th.red });
    }, { height: 34 + FORMATS.length * 23 + 26 });
    const compute = () => {
      const pv = c('preset').value, custom = pv === 'custom';
      r('wrap-logp').style.display = custom ? '' : 'none';
      const p = custom ? Math.round(10 ** +c('logp').value) : PRESETS[+pv].p, name = custom ? 'model bebas' : PRESETS[+pv].name.replace(/ \(.*$/, '');
      const unit = c('unit').dataset.value || 'GB', ram = +c('ram').value, fmt = c('fmt').value, f = FORMATS.find((x) => x.id === fmt);
      st = { p, name, unit, ram, fmt };
      plot.setHeight(34 + FORMATS.length * ((plot.w < 520 ? 19 : 20) + 3) + 26);
      const ud = unitDiv(unit), b = bytesOf(p, f.bpw), usable = ram * 2 ** 30 * 0.85, bf = bytesOf(p, 16);
      const out = c('logp').closest('.ctrl').querySelector('output'); if (out) out.textContent = p >= 1e9 ? fx(p / 1e9, 2) + ' miliar' : p >= 1e6 ? fx(p / 1e6, 1) + ' juta' : fint(p);
      r('out').innerHTML = stat(fint(p), 'parameter', 'acc') + stat(fint(b) + ' B', `byte (${esc(f.short || f.name)})`) + stat(fx(b / ud, b / ud >= 100 ? 1 : 3) + ' ' + unit, 'ukuran bobot', 'cyan') + stat('×' + fx(bf / b, 2), 'lebih kecil dari BF16') + stat(b <= usable ? 'muat' : 'tidak muat', `di ${fx(ram, 0)} GiB (cadangan 15%)`, b <= usable ? 'good' : 'bad');
      const note = custom ? 'Jumlah parameter bebas (skala log). Rumus yang sama berlaku: byte = parameter × bpw ÷ 8.' : PRESET_NOTE[+pv] || 'Parameter dari API/config Hugging Face (sidecar R38).';
      const real = !custom && PRESETS[+pv].real ? `<p class="small mb0">Berkas rilis nyata: <b>${fx(PRESETS[+pv].real / ud, 2)} ${unit}</b> vs BF16 logis ${fx(bf / ud, 2)} ${unit}.</p>` : '';
      r('info').innerHTML = `<h4>${esc(custom ? 'Model bebas' : PRESETS[+pv].name)}</h4><p class="small">${note}</p>${real}<p class="small mb0">GiB = GB × 10⁹/2³⁰ = GB × 0,9313. KV cache dan aktivasi tidak termasuk (M17).</p>`;
      plot.redraw();
    };
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     Lab — Mengkuantisasi model sungguhan (2D, model nyata)
     ===================================================================== */
  const BITS_X = [8, 6, 5, 4, 3, 2, 't'];
  const refRow = (emb, scheme, bits, gran) => REF_ROWS.find((r) => r[0] === (emb ? 1 : 0) && r[1] === (bits === 't' ? 't' : scheme) && r[2] === bits && r[3] === (gran === 'tensor' ? 'T' : 'C'));
  /** ukuran bobot lab: kode + skala fp16 per grup (+ titik nol 8 bit untuk asym) + norm fp32 + embedding fp32 bila tidak dikuantisasi */
  const sizeOf = (cfg, nq, groups) => { const code = cfg.bits === 't' ? 1.6 : cfg.bits, extra = groups * (16 + (cfg.scheme === 'asym' ? 8 : 0)); const bits = code * nq + extra + 32 * (704 + (cfg.emb ? 0 : 32768)); return { bytes: bits / 8, bpw: code + extra / nq }; };
  /** gambar token sebagai teks mengalir, token yang berbeda diberi latar; kembalikan tinggi terpakai */
  function drawFlow(ctx, toks, diff, x, y, maxW, th, fs, draw) {
    ctx.save(); ctx.font = `500 ${fs}px ${th.mono}`; ctx.textBaseline = 'middle';
    const lh = fs + 8; let cx = x, cy = y + lh / 2;
    const words = []; toks.forEach((tk, i) => { const t = tk.t.replace(/\n/g, ' '); if (!words.length || /^\s/.test(t)) words.push([]); words[words.length - 1].push({ t, i }); });
    for (const wd of words) {
      const ww = wd.reduce((a, p) => a + ctx.measureText(p.t).width, 0);
      if (cx + ww > x + maxW && cx > x) { cx = x; cy += lh; }
      for (const p of wd) {
        const s = cx === x ? p.t.replace(/^\s+/, '') : p.t, tw = ctx.measureText(s).width;
        if (draw) { if (diff && diff[p.i]) { ctx.fillStyle = th.red; ctx.globalAlpha = 0.24; ctx.fillRect(cx, cy - lh / 2 + 2, tw, lh - 4); ctx.globalAlpha = 1; } ctx.fillStyle = diff && diff[p.i] ? th.ink : th.ink2; ctx.fillText(s, cx, cy); }
        cx += tw;
      }
    }
    ctx.restore();
    return cy + lh / 2 - y;
  }
  VAI.lab('lab-kuantisasi-nyata', (el) => {
    const { c, r } = kit(el), m0 = base(), cache = new Map(), vis = onVisible(el);
    const g0 = greedyToks(m0);
    let st = null, job = null, prog = 0;
    const cfgNow = () => { const b = c('bits').dataset.value, tern = b === 't'; return { bits: tern ? 't' : +b, scheme: tern ? 'ternary' : c('scheme').dataset.value || 'sym', gran: c('gran').dataset.value || 'channel', emb: c('emb').checked }; };
    const keyOf = (q) => `${q.emb ? 1 : 0}|${q.scheme}|${q.bits}|${q.gran}`;
    const label = (q) => (q.bits === 't' ? 'ternary absmean' : `${q.bits} bit ${q.scheme === 'asym' ? 'asimetris' : 'simetris'}`) + ` · ${q.gran === 'tensor' ? 'per tensor' : 'per kanal'}`;
    const teks = Plot.mount(r('teks'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const narrow = w < 640, fs = narrow ? 11.5 : 12.5, colW = narrow ? w - 24 : (w - 36) / 2, diff = st.gq.map((t, i) => !g0[i] || g0[i].id !== t.id);
      const head = (s, x, y, col) => Plot.text(ctx, Plot.fitText(ctx, [s, s.split(' · ')[0]], colW, { size: fs, weight: 700, theme: th }), x, y, { theme: th, size: fs, weight: 700, color: col });
      head('fp32 (model asli)', 12, 20, th.cyan);
      const h1 = drawFlow(ctx, g0, null, 12, 28, colW, th, fs, true);
      const xq = narrow ? 12 : 24 + colW, yq = narrow ? 28 + h1 + 24 : 20;
      head('terkuantisasi · ' + label(st.cfg), xq, yq, th.accent);
      const h2 = drawFlow(ctx, st.gq, diff, xq, yq + 8, colW, th, fs, true);
      const need = Math.ceil((narrow ? yq + 8 + h2 : 28 + Math.max(h1, h2)) + 12);
      if (Math.abs(need - h) > 2) raf(() => teks.setHeight(need));
    }, { height: 150 });
    const kurva = Plot.mount(r('kurva'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 58, r: 14, t: 30, b: 40 }), q = st.cfg, sch = q.scheme === 'ternary' ? 'sym' : q.scheme;
      const sx = (i) => a.x0 + ((i + 0.5) / BITS_X.length) * a.w, sy = Plot.scale(1e-4, 20, a.y1, a.y0, true);
      Plot.axes(ctx, a, { x: [0, 1], y: [1e-4, 20], ylog: true, xticks: [], theme: th, ylabel: 'KL (nats)' });
      BITS_X.forEach((b, i) => Plot.text(ctx, b === 't' ? 'tern.' : String(b), sx(i), a.y1 + 15, { theme: th, size: 11, align: 'center', mono: true, color: th.muted }));
      Plot.text(ctx, 'bit per bobot', a.x0 + a.w / 2, a.y1 + 32, { theme: th, size: 12, align: 'center', color: th.ink2 });
      [['tensor', th.red, [5, 4]], ['channel', th.cyan, null]].forEach(([g, col, dash]) => {
        const pts = BITS_X.map((b, i) => { const rr = refRow(q.emb, sch, b, g); return rr ? [sx(i), sy(Math.max(1e-4, rr[4]))] : null; });
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.6; if (dash) ctx.setLineDash(dash); ctx.globalAlpha = 0.85; ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke(); ctx.restore();
        BITS_X.forEach((b, i) => { const done = cache.get(keyOf({ emb: q.emb, scheme: b === 't' ? 'ternary' : q.scheme === 'ternary' ? 'sym' : q.scheme, bits: b, gran: g })); if (done) Plot.dot(ctx, sx(i), sy(Math.max(1e-4, done.kl)), 4.2, col); else { const p = pts[i]; ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(p[0], p[1], 3.4, 0, 6.283); ctx.stroke(); ctx.restore(); } });
      });
      const iA = BITS_X.indexOf(q.bits), cur = cache.get(keyOf(q)), rr = refRow(q.emb, sch, q.bits, q.gran), yv = sy(Math.max(1e-4, cur ? cur.kl : rr[4]));
      ctx.save(); ctx.strokeStyle = th.accent; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.arc(sx(iA), yv, 8, 0, 6.283); ctx.stroke(); ctx.restore();
      Plot.text(ctx, cur ? 'KL ' + fsig(cur.kl, 3) : 'menghitung…', clamp(sx(iA), a.x0 + 40, a.x1 - 40), yv - 13, { theme: th, size: 11.5, align: 'center', color: th.accent, weight: 650 });
      Plot.legend(ctx, [{ label: 'per tensor', color: th.red, dash: [5, 4] }, { label: 'per kanal', color: th.cyan }], a.x0 + 6, 18, th);
    }, { height: 250 });
    const readout = () => {
      const q = st.cfg, res = cache.get(keyOf(q)), rr = refRow(q.emb, q.scheme === 'ternary' ? 'sym' : q.scheme, q.bits, q.gran), sz = sizeOf(q, st.nq, st.groups);
      r('out').innerHTML = stat(res ? fsig(res.kl, 3) : '…', 'KL ke model asli (nats)', 'acc') + stat(res ? fx(res.ppl, res.ppl < 100 ? 3 : 1) : '…', `perplexity (asli ${fx(REF ? REF.ppl : 3.69397, 3)})`) + stat(res ? fx(100 * res.top1, 1) + '%' : '…', 'top-1 sama dengan asli', 'cyan') + stat(fx(100 * st.relErr, 1) + '%', 'galat bobot ‖W−Ŵ‖/‖W‖') + stat(fx(sz.bytes / 1000, 1) + ' KB', `bobot (fp32 1.040,1 KB) · ${fx(sz.bpw, 2)} bpw`);
      r('status').innerHTML = res
        ? `<h4>Dihitung di browser</h4><p class="small">${fint(res.n)} token, waktu hitung ${fx(res.ms / 1000, 2)} s (termasuk referensi fp32 bila baru pertama). Acuan numpy R38: KL ${fsig(rr[4], 3)} · PPL ${fx(rr[5], rr[5] < 100 ? 3 : 1)} · top-1 ${fx(100 * rr[6], 1)}%.</p><p class="small mb0">${q.bits === 't' ? 'Ternary: skema simetris/asimetris tidak berlaku.' : 'Ganti skala atau bit; hasil yang sudah dihitung disimpan.'}</p>`
        : `<h4>Menghitung…</h4><p class="small mb0">Model dijalankan pada 594 token evaluasi: ${fx(100 * prog, 0)}%.</p>`;
    };
    const update = () => {
      const q = cfgNow(); r('wrap-scheme').style.display = q.bits === 't' ? 'none' : '';
      const k = keyOf(q), qm = quantModel(m0, { bits: q.bits === 't' ? 2 : q.bits, scheme: q.scheme, gran: q.gran, emb: q.emb });
      st = { cfg: q, gq: greedyToks(qm.model), relErr: qm.relErr, nq: qm.nq, groups: qm.groups };
      teks.redraw(); kurva.redraw();
      if (job) { job.cancel(); job = null; }
      if (!cache.has(k)) { prog = 0; job = runJob(evalGen(qm.model), { visible: vis, onProgress: (p) => { prog = p; readout(); }, onDone: (res, ms) => { cache.set(k, Object.assign(res, { ms })); job = null; if (keyOf(st.cfg) === k) { readout(); kurva.redraw(); } } }); }
      readout();
    };
    el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     Lab — Layer mana yang paling peka? (2D, model nyata): satu tensor/layer dikuantisasi, KL keluaran
     ===================================================================== */
  const TYPE_COL = { emb: '--cyan', wq: '--violet', wk: '--violet', wv: '--violet', wo: '--violet', w1: '--green', w2: '--green', w3: '--green', L: '--yellow' };
  const TYPE_ALPHA = { emb: 0.9, wq: 0.95, wk: 0.75, wv: 0.55, wo: 0.38, w1: 0.95, w2: 0.68, w3: 0.42, L: 0.85 };
  const HEUR = (n) => n === 'emb' || /^wv\d$/.test(n) || /^w2\d$/.test(n);
  const DISP = (n) => (/^(wq|wk|wv|wo|w1|w2|w3)\d$/.test(n) ? n.slice(0, -1) + '₀₁₂₃₄'[+n.slice(-1)] : n);
  M.DISP = DISP;
  VAI.lab('lab-sensitivitas-layer', (el) => {
    const { c, r } = kit(el), m0 = base(), list = tensorList(m0.cfg), vis = onVisible(el), cache = new Map();
    let job = null, prog = 0, st = null, perluRender = false;
    const items = (mode) => (mode === 'layer' ? ['emb', 'L0', 'L1', 'L2', 'L3', 'L4'] : list.map((t) => t.name));
    const namesOf = (it) => (it === 'emb' ? new Set(['emb']) : /^L\d$/.test(it) ? new Set(list.filter((t) => t.layer === +it[1]).map((t) => t.name)) : new Set([it]));
    const refOf = (it, q) => { if (q.mode === 'layer') { const t = REF_LAYER[q.bits + 'T']; return q.gran === 'tensor' && t ? t[it] : undefined; } const t = REF_SENS[q.bits + (q.gran === 'tensor' ? 'T' : 'C')]; return t ? t[it] : undefined; };
    const cfgNow = () => ({ bits: +(c('bits').dataset.value || 3), gran: c('gran').dataset.value || 'tensor', mode: c('mode').dataset.value || 'tensor', sort: c('sort').dataset.value || 'pos', heur: c('heur').checked });
    const keyOf = (q) => `${q.bits}|${q.gran}|${q.mode}`;
    const plot = Plot.mount(r('bars'), ({ ctx, w, h, theme: th }) => {
      if (!st) return;
      const q = st.q, vals = st.vals, its = st.order, narrow = w < 520, fs = narrow ? 11 : 12, lw = narrow ? 40 : 52, top = 30, rowH = q.mode === 'layer' ? 34 : narrow ? 15 : 16, gap = q.mode === 'layer' ? 8 : 2;
      const all = its.map((it) => [vals.get(it), refOf(it, q)]).flat().filter((v) => Number.isFinite(v) && v > 0), lo = Math.pow(10, Math.floor(Math.log10(Math.min(...all, 1)) - 0.15)), hi = Math.pow(10, Math.ceil(Math.log10(Math.max(...all, 0.01)) + 0.05));
      const x0 = lw + 6, x1 = w - (narrow ? 50 : 66), sx = Plot.scale(lo, hi, x0, x1, true), yb = top + its.length * (rowH + gap);
      ctx.save(); ctx.strokeStyle = th.line; ctx.lineWidth = 1; Plot.logTicks(lo, hi).forEach((v) => { const x = Math.round(sx(v)) + 0.5; ctx.beginPath(); ctx.moveTo(x, top - 4); ctx.lineTo(x, yb); ctx.stroke(); Plot.text(ctx, Plot.fmt(v), x, yb + 14, { theme: th, size: 10.5, align: 'center', mono: true }); }); ctx.restore();
      const gl = `${q.bits} bit ${q.gran === 'tensor' ? 'per tensor' : 'per kanal'}`;
      Plot.text(ctx, Plot.fitText(ctx, [`KL bila hanya ${q.mode === 'layer' ? 'satu layer' : 'satu tensor'} dikuantisasi (${gl}, nats, log)`, `KL, ${q.mode === 'layer' ? '1 layer' : '1 tensor'} dikuantisasi (${gl})`, `KL (${gl}, log)`], w - 16, { size: fs, weight: 650, theme: th }), 8, 16, { theme: th, size: fs, weight: 650, color: th.ink2 });
      its.forEach((it, i) => {
        const y = top + i * (rowH + gap), v = vals.get(it), ref = refOf(it, q), ty = it === 'emb' ? 'emb' : /^L\d$/.test(it) ? 'L' : it.slice(0, 2), col = VAI.css(TYPE_COL[ty]) || th.violet;
        Plot.text(ctx, DISP(it), x0 - 6, y + rowH * 0.74, { theme: th, size: fs - (q.mode === 'layer' ? 0 : 1), align: 'right', mono: true, color: q.heur && HEUR(it) ? th.accent : th.ink2, weight: q.heur && HEUR(it) ? 700 : 500 });
        if (Number.isFinite(v)) { ctx.save(); ctx.globalAlpha = TYPE_ALPHA[ty] || 0.8; ctx.fillStyle = col; Plot.rrect(ctx, x0, y + 1, Math.max(1, sx(Math.max(v, lo)) - x0), rowH - 2, 2); ctx.fill(); ctx.restore(); if (q.mode === 'layer' || !narrow) Plot.text(ctx, fsig(v, 2), sx(Math.max(v, lo)) + 4, y + rowH * 0.74, { theme: th, size: 10.5, mono: true, color: th.muted }); }
        else if (Number.isFinite(ref)) { ctx.save(); ctx.globalAlpha = 0.7; ctx.strokeStyle = col; ctx.setLineDash([3, 3]); ctx.lineWidth = 1.2; Plot.rrect(ctx, x0 + 0.5, y + 1.5, Math.max(1, sx(Math.max(ref, lo)) - x0 - 1), rowH - 3, 2); ctx.stroke(); ctx.restore(); }
        else { ctx.save(); ctx.globalAlpha = 0.18; ctx.fillStyle = th.muted; ctx.fillRect(x0, y + 1, 18, rowH - 2); ctx.restore(); }
        if (Number.isFinite(ref)) { const xr = sx(Math.max(ref, lo)); ctx.save(); ctx.strokeStyle = th.ink; ctx.globalAlpha = 0.75; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(xr, y - 1); ctx.lineTo(xr, y + rowH + 1); ctx.stroke(); ctx.restore(); }
        if (q.heur && HEUR(it)) { ctx.save(); ctx.strokeStyle = th.accent; ctx.lineWidth = 1.4; ctx.strokeRect(x0 - 0.5, y + 0.5, x1 - x0 + 1, rowH - 1); ctx.restore(); }
      });
    }, { height: 30 + 36 * 18 + 24 });
    const status = () => {
      const q = st.q, vals = st.vals, its = items(q.mode), done = its.filter((it) => Number.isFinite(vals.get(it)));
      const byType = {}; done.forEach((it) => { const ty = it === 'emb' ? 'emb' : /^L/.test(it) ? it : it.slice(0, 2); (byType[ty] = byType[ty] || []).push(vals.get(it)); });
      const rows = q.mode === 'tensor' ? ['emb', 'wq', 'wk', 'wv', 'wo', 'w1', 'w2', 'w3'].filter((t) => byType[t]).map((t) => `<tr><td><code>${t}</code></td><td>${fsig(byType[t].reduce((a, b) => a + b, 0) / byType[t].length, 3)}</td></tr>`).join('') : '';
      r('status').innerHTML = (done.length < its.length ? `<h4>Menghitung ${done.length + 1}/${its.length}…</h4><p class="small">${fx(100 * prog, 0)}% dari 594 token untuk <code>${esc(DISP(its.find((it) => !Number.isFinite(vals.get(it))) || ''))}</code>. Batang garis putus dan garis tegak = nilai praterhitung numpy (pembanding).</p>` : `<h4>Selesai</h4><p class="small">${its.length} kuantisasi × 594 token, dihitung di browser.</p>`)
        + (rows ? `<table><tr><td><b>rata-rata per jenis</b></td><td></td></tr>${rows}</table>` : '') + (q.heur ? '<p class="small mb0">Bingkai merah muda: <code>emb</code> (= output), <code>wv</code> (attn_v), <code>w2</code> (ffn_down), tensor yang dinaikkan presisinya oleh campuran k-quant llama.cpp.</p>' : '');
    };
    const render = () => {
      const q = st.q, vals = st.vals, its = items(q.mode), done = its.filter((it) => Number.isFinite(vals.get(it)));
      st.order = q.sort === 'kl' ? its.slice().sort((a, b) => (vals.get(b) ?? refOf(b, q) ?? -1) - (vals.get(a) ?? refOf(a, q) ?? -1)) : its;
      plot.setHeight(30 + its.length * (q.mode === 'layer' ? 42 : (plot.w < 520 ? 17 : 18)) + 24);
      const vv = done.map((it) => [it, vals.get(it)]).sort((a, b) => b[1] - a[1]);
      r('out').innerHTML = vv.length >= 2
        ? stat(`${DISP(vv[0][0])} · ${fsig(vv[0][1], 3)}`, 'paling peka', 'bad') + stat(`${DISP(vv[vv.length - 1][0])} · ${fsig(vv[vv.length - 1][1], 2)}`, 'paling tahan', 'good') + stat('×' + fx(vv[0][1] / vv[vv.length - 1][1], 1), 'rasio maks/min', 'acc') + stat(`${done.length}/${its.length}`, 'dihitung di browser', 'cyan')
        : stat('…', 'menunggu minimal dua hasil') + stat(`${done.length}/${its.length}`, 'dihitung di browser', 'cyan');
      status();
      plot.redraw();
    };
    const update = () => {
      const q = cfgNow(), k = keyOf(q);
      if (!cache.has(k)) cache.set(k, new Map());
      st = { q, vals: cache.get(k), order: items(q.mode) };
      if (job) { job.cancel(); job = null; }
      const todo = items(q.mode).filter((it) => !Number.isFinite(st.vals.get(it)));
      if (todo.length) {
        const vals = st.vals;
        job = runJob((function* () { for (const it of todo) { const qm = quantModel(m0, { bits: q.bits, scheme: 'sym', gran: q.gran, names: namesOf(it) }); const res = yield* evalGen(qm.model); vals.set(it, res.kl); prog = 0; perluRender = true; yield -1; } })(), {
          visible: vis, onProgress: (p) => { if (p >= 0) prog = p; if (!st || st.vals !== vals) return; if (perluRender) { perluRender = false; render(); } else status(); }, onDone: () => { job = null; if (st && st.vals === vals) render(); },
        });
      }
      render();
    };
    el.addEventListener('change', (e) => { if (e.target === c('heur') || (e.target.closest && e.target.closest('[data-c="sort"]'))) { if (st) { st.q = cfgNow(); render(); } return; } update(); });
    update();
  });

  /* =====================================================================
     Lab 3D — Bobot di atas kisi kuantisasi: histogram per kelompok + level kisi INT4 / NF4 / FP4 / kuantil empiris
     ===================================================================== */
  const INT4 = Array.from({ length: 15 }, (_, k) => (k - 7) / 7);
  const FP4 = Array.from(new Set([0, 0.5, 1, 1.5, 2, 3, 4, 6].flatMap((v) => [v / 6, -v / 6]).map((v) => v + 0))).sort((a, b) => a - b);
  /** level terdekat (seri → indeks terkecil, seperti np.argmin) */
  const nearest = (x, g) => { let lo = 0, hi = g.length - 1; if (x <= g[0]) return g[0]; if (x >= g[hi]) return g[hi]; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (g[mid] <= x) lo = mid; else hi = mid; } return x - g[lo] <= g[hi] - x ? g[lo] : g[hi]; };
  /** kuantil linear seperti np.quantile pada array terurut */
  const quantile = (srt, p) => { const h = (srt.length - 1) * p, i = Math.floor(h), f = h - i; return i + 1 < srt.length ? srt[i] + f * (srt[i + 1] - srt[i]) : srt[i]; };
  const empGrid = (srt) => Array.from({ length: 16 }, (_, i) => quantile(srt, (i + 0.5) / 16));
  /** galat relatif ‖W − s·nearest(W/s)‖/‖W‖ satu tensor, skala absmax per tensor atau per blok 64 (float64) */
  function gridErr(src, off, n, grid, mode) {
    let se = 0, ss = 0; const B = mode === 'block64' ? 64 : n;
    for (let a = 0; a < n; a += B) {
      let s = 0; for (let i = a; i < a + B; i++) s = Math.max(s, Math.abs(src[off + i])); if (s === 0) s = 1;
      for (let i = a; i < a + B; i++) { const x = src[off + i], y = nearest(x / s, grid) * s; se += (y - x) * (y - x); ss += x * x; }
    }
    return Math.sqrt(se / ss);
  }
  let GRID_STATS = null;
  /** histogram 64 bin (w/absmax per tensor, float32, aturan bin numpy), kurtosis, fraksi |x| < 0,25, galat per kisi */
  function gridStats() {
    if (GRID_STATS) return GRID_STATS;
    const m = base(), list = tensorList(m.cfg), groups = [['emb', ['emb']]].concat([0, 1, 2, 3, 4].map((l) => ['L' + l, list.filter((t) => t.layer === l).map((t) => t.name)]));
    const out = groups.map(([g, names]) => {
      const ts = names.map((nm) => list.find((t) => t.name === nm)), counts = new Float64Array(64); let n = 0, s1 = 0, s2 = 0, quarter = 0; const all = [];
      const err = { int4: [0, 0], nf4: [0, 0], fp4: [0, 0], emp: [0, null] };
      ts.forEach((t) => {
        const src = m.W[t.key], N = t.rows * t.cols; let mx = 0;
        for (let i = 0; i < N; i++) mx = Math.max(mx, Math.abs(src[t.off + i]));
        const xs = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          const w = src[t.off + i], x = Math.fround(w / mx); xs[i] = x; all.push(x);
          let b = Math.floor((x + 1) * 32); if (b > 63) b = 63; if (b < 0) b = 0;
          if (x < -1 + b / 32) b--; else if (b < 63 && x >= -1 + (b + 1) / 32) b++;
          counts[b]++; n++; s1 += w; if (Math.abs(x) < 0.25) quarter++;
        }
        for (const [gname, grid] of [['int4', INT4], ['nf4', NF4], ['fp4', FP4]]) { err[gname][0] += gridErr(src, t.off, N, grid, 'tensor') / ts.length; err[gname][1] += gridErr(src, t.off, N, grid, 'block64') / ts.length; }
        err.emp[0] += gridErr(src, t.off, N, empGrid(Float64Array.from(xs).sort()), 'tensor') / ts.length;
      });
      const mean = s1 / n; let m2 = 0, m4 = 0; ts.forEach((t) => { const src = m.W[t.key]; for (let i = 0; i < t.rows * t.cols; i++) { const d = src[t.off + i] - mean, d2 = d * d; m2 += d2; m4 += d2 * d2; } }); m2 /= n; m4 /= n;
      const srt = Float64Array.from(all).sort();
      return { g, n, counts, frac: counts.map((v) => v / n), quarter: quarter / n, kurt: m4 / (m2 * m2), emp: empGrid(srt), err };
    });
    return (GRID_STATS = out);
  }
  M.nearest = nearest; M.gridStats = gridStats; M.INT4 = INT4; M.FP4 = FP4;
  const GRID_NAME = { int4: 'seragam INT4', nf4: 'kuantil NF4', fp4: 'float E2M1 (FP4)', emp: 'kuantil empiris' };
  const GROUP_NAME = ['embedding', 'layer 0', 'layer 1', 'layer 2', 'layer 3', 'layer 4'];
  const mixHex = (c1, c2, u) => { const p = (c) => { const m = /^#?([0-9a-f]{6})$/i.exec(c.trim()); if (m) { const v = parseInt(m[1], 16); return [v >> 16, (v >> 8) & 255, v & 255]; } const r = /rgba?\(([^)]+)\)/.exec(c); return r ? r[1].split(',').slice(0, 3).map(Number) : [128, 128, 128]; }; const a = p(c1), b = p(c2); return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * u)).join(',')})`; };
  VAI.lab('lab-kisi-kuantisasi-3d', (el) => {
    const { c, r } = kit(el), S = gridStats(), host = el.querySelector('.v3-host');
    const gridOf = (name, gi) => (name === 'int4' ? INT4 : name === 'nf4' ? NF4 : name === 'fp4' ? FP4 : S[gi].emp);
    const binC = (b) => -1 + (b + 0.5) / 32;
    const v = V3.create(host, { height: 400, camera: [5.2, 4.6, 8.4], grid: false, help: 'Seret: putar · Scroll: zoom · Arahkan ke irisan: isi bin' });
    let bars = null, planes = [], frame = null, labels = [];
    const HS = 30, XW = 4, depth = (k) => 2.5 - k;
    if (v) {
      const THREE = v.THREE, geo = new THREE.BoxGeometry(1, 1, 1), mat = new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0.05 });
      bars = new THREE.InstancedMesh(geo, mat, 6 * 64); bars.frustumCulled = false; v.root.add(bars);
      const m4 = new THREE.Matrix4(), qq = new THREE.Quaternion(), sc = new THREE.Vector3(), ps = new THREE.Vector3();
      S.forEach((G, k) => { for (let b = 0; b < 64; b++) { const hh = Math.max(0.004, G.frac[b] * HS); sc.set((2 * XW / 64) * 0.86, hh, 0.56); ps.set(binC(b) * XW, hh / 2, depth(k)); m4.compose(ps, qq, sc); bars.setMatrixAt(k * 64 + b, m4); bars.setColorAt(k * 64 + b, new THREE.Color(0x888888)); } });
      bars.instanceMatrix.needsUpdate = true;
      S.forEach((G, k) => {
        if (host.clientWidth >= 480 || k === 0 || k === 5) labels.push(v.label(k === 0 ? 'emb' : 'L' + (k - 1), [-XW - 0.55, 0.05, depth(k)], { cls: 'plain small' }));
        v.box({ size: [2 * XW, 2.8, 0.7], pos: [0, 1.4, depth(k)], color: '--muted', opacity: 0.0001, edges: false, depthWrite: false, tip: (id, obj, hit) => { if (!hit || !hit.point) return ''; const b = clamp(Math.floor((hit.point.x / XW + 1) * 32), 0, 63), gname = c('grid').value, g = gridOf(gname, k), nv = nearest(binC(b), g); return `<b>${GROUP_NAME[k]}</b>bin [${fx(-1 + b / 32, 3)}; ${fx(-1 + (b + 1) / 32, 3)})<br>${fint(G.counts[b])} bobot (${fx(100 * G.frac[b], 2)}%)<br>level terdekat ${fx(nv, 4)} · jarak ${fx(Math.abs(binC(b) - nv), 4)}`; } });
      });
      [-1, 0, 1].forEach((t) => labels.push(v.label(t === 0 ? '0' : t > 0 ? '+1' : '−1', [t * XW, -0.25, 3.25], { cls: 'plain small' })));
      labels.push(v.label('w / absmax tensor', [0, -0.62, 3.25], { cls: 'plain small' }));
      v.line([[-XW, 0, 3.05], [XW, 0, 3.05]], { color: '--line-2' });
    }
    const det = Plot.mount(r('detail'), ({ ctx, w, h, theme: th }) => {
      const k = +c('group').value, G = S[k], gname = c('grid').value, g = gridOf(gname, k), a = Plot.area(w, h, { l: 46, r: 12, t: 26, b: 30 }), ymax = Math.max(...G.frac) * 1.1;
      const { sx, sy } = Plot.axes(ctx, a, { x: [-1, 1], y: [0, ymax], theme: th, yfmt: (t) => fx(100 * t, 0) + '%' });
      ctx.save(); ctx.fillStyle = th.yellow; ctx.globalAlpha = 0.08; ctx.fillRect(sx(-0.25), a.y0, sx(0.25) - sx(-0.25), a.h); ctx.restore();
      for (let b = 0; b < 64; b++) { const d = Math.abs(binC(b) - nearest(binC(b), g)); ctx.fillStyle = mixHex(th.cyan, th.orange, clamp(d / 0.07, 0, 1)); const x = sx(-1 + b / 32), x2 = sx(-1 + (b + 1) / 32); ctx.fillRect(x + 0.5, sy(G.frac[b]), x2 - x - 1, a.y1 - sy(G.frac[b])); }
      ctx.save(); ctx.strokeStyle = th.accent; ctx.lineWidth = 1.3; g.forEach((lv) => { const x = Math.round(sx(lv)) + 0.5; ctx.beginPath(); ctx.moveTo(x, a.y0); ctx.lineTo(x, a.y1); ctx.stroke(); }); ctx.restore();
      Plot.text(ctx, Plot.fitText(ctx, [`${GROUP_NAME[k]} · ${GRID_NAME[gname]} · ${fx(100 * G.quarter, 1)}% bobot di |x| < 0,25 (pita kuning)`, `${GROUP_NAME[k]} · ${fx(100 * G.quarter, 0)}% di |x| < 0,25`], w - 16, { size: 12, weight: 650, theme: th }), 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
    }, { height: 210 });
    const paint = () => {
      const gname = c('grid').value, mode = c('scale').dataset.value || 'tensor', k = +c('group').value, mi = mode === 'tensor' ? 0 : 1;
      if (v) {
        const THREE = v.THREE, th = Plot.theme(), col = new THREE.Color();
        S.forEach((G, kk) => { const g = gridOf(gname, kk); for (let b = 0; b < 64; b++) { col.set(mixHex(th.cyan, th.orange, clamp(Math.abs(binC(b) - nearest(binC(b), g)) / 0.07, 0, 1))); if (kk !== k) col.lerp(new THREE.Color(th.panel), 0.35); bars.setColorAt(kk * 64 + b, col); } });
        bars.instanceColor.needsUpdate = true;
        planes.forEach((p) => { p.parent && p.parent.remove(p); p.geometry && p.geometry.dispose(); }); planes = [];
        if (gname === 'emp') S.forEach((G, kk) => G.emp.forEach((lv) => { planes.push(v.box({ size: [0.012, 1.6, 0.72], pos: [lv * XW, 0.8, depth(kk)], color: '--accent', opacity: 0.22, edges: false, depthWrite: false })); planes.push(v.line([[lv * XW, 0.006, depth(kk) - 0.36], [lv * XW, 0.006, depth(kk) + 0.36]], { color: '--accent', opacity: 0.95 })); }));
        else gridOf(gname, 0).forEach((lv) => { planes.push(v.box({ size: [0.012, 2.5, 6.1], pos: [lv * XW, 1.25, 0], color: '--accent', opacity: 0.06, edges: false, depthWrite: false })); planes.push(v.line([[lv * XW, 0.006, -3.05], [lv * XW, 0.006, 3.05]], { color: '--accent', opacity: 0.95 })); });
        if (frame) { frame.parent && frame.parent.remove(frame); }
        frame = v.line([[-XW - 0.1, 0.02, depth(k) - 0.4], [XW + 0.1, 0.02, depth(k) - 0.4], [XW + 0.1, 0.02, depth(k) + 0.4], [-XW - 0.1, 0.02, depth(k) + 0.4], [-XW - 0.1, 0.02, depth(k) - 0.4]], { color: '--accent' });
      }
      det.redraw();
      const g0 = gridOf(gname, 1), inQ = g0.filter((x) => Math.abs(x) < 0.25).length, errs = S.map((G) => G.err[gname][mi]), mean = errs.every(Number.isFinite) ? errs.reduce((a, b) => a + b, 0) / errs.length : NaN, base4 = S.map((G) => G.err.int4[mi]).reduce((a, b) => a + b, 0) / 6;
      r('tabel').innerHTML = `<h4>Galat relatif · ${GRID_NAME[gname]}</h4><table><tr><td><b>kelompok</b></td><td><b>per tensor</b></td><td><b>blok 64</b></td><td><b>INT4</b></td></tr>${S.map((G, kk) => `<tr${kk === k ? ' style="color:var(--accent)"' : ''}><td>${GROUP_NAME[kk]}</td><td>${fx(G.err[gname][0], 3)}</td><td>${G.err[gname][1] == null ? '—' : fx(G.err[gname][1], 3)}</td><td>${fx(G.err.int4[mi], 3)}</td></tr>`).join('')}</table><p class="small mb0">Kolom INT4 mengikuti skala aktif (${mode === 'tensor' ? 'per tensor' : 'blok 64'}).${gname === 'emp' ? ' Kuantil empiris hanya didefinisikan per tensor.' : ''}</p>`;
      r('out').innerHTML = stat(String(inQ) + ' level', 'di |x| < 0,25 (kisi aktif)', 'acc') + stat(Number.isFinite(mean) ? fx(mean, 3) : '—', `galat rata-rata (${mode === 'tensor' ? 'per tensor' : 'blok 64'})`, 'cyan') + stat(!Number.isFinite(mean) ? '—' : gname === 'int4' ? 'acuan' : (mean <= base4 ? '−' : '+') + fx(100 * Math.abs(1 - mean / base4), 0) + '%', 'galat dibanding INT4') + stat(fx(100 * S[k].quarter, 1) + '%', `bobot ${GROUP_NAME[k]} di |x| < 0,25`) + stat(fx(S[k].kurt, 2), `kurtosis ${GROUP_NAME[k]} (normal = 3)`);
    };
    el.addEventListener('change', paint);
    window.addEventListener('vai:theme', paint);
    paint();
    if (v) { const box = new v.THREE.Box3(new v.THREE.Vector3(-XW - 1.2, -0.9, -3.2), new v.THREE.Vector3(XW + 0.4, 2.8, 3.6)); v.fit(box, 1.0, [0.45, 0.5, 0.95]); }
  });

  /* =====================================================================
     Lab — Murid meniru guru (2D, training live): softmax linear dari label keras / soft label guru Bayes
     ===================================================================== */
  const MUx = Array.from({ length: 6 }, (_, c) => [Math.cos((2 * Math.PI * c) / 6), Math.sin((2 * Math.PI * c) / 6)]);
  const zGuru = (x, y) => MUx.map(([a, b]) => -((x - a) ** 2 + (y - b) ** 2) / (2 * DIST.sigma ** 2));
  const smx = (z, T = 1) => { const u = z.map((v) => v / T), m = Math.max(...u), e = u.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  const GRIDD = (() => { const g = [], N = 51; for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) g.push([-2.5 + (5 * i) / (N - 1), -2.5 + (5 * j) / (N - 1)]); const zs = g.map(([x, y]) => zGuru(x, y)), dens = zs.map((z) => z.reduce((a, v) => a + Math.exp(v), 0)), sd = dens.reduce((a, b) => a + b, 0); return { g, dens: dens.map((v) => v / sd), pg: zs.map((z) => smx(z)) }; })();
  const BAYES = GRIDD.dens.reduce((a, d, i) => a + d * Math.max(...GRIDD.pg[i]), 0);
  /** metrik murid pada grid berbobot densitas: akurasi harapan dan KL(guru ‖ murid) */
  function studentMetrics(W, b) {
    let acc = 0, kl = 0;
    for (let i = 0; i < GRIDD.g.length; i++) {
      const [x, y] = GRIDD.g[i], z = [0, 1, 2, 3, 4, 5].map((c) => W[c][0] * x + W[c][1] * y + b[c]), p = smx(z), pg = GRIDD.pg[i]; let am = 0;
      for (let c = 1; c < 6; c++) if (z[c] > z[am]) am = c;
      acc += GRIDD.dens[i] * pg[am];
      let s = 0; for (let c = 0; c < 6; c++) s += pg[c] * (Math.log(pg[c] + 1e-300) - Math.log(p[c] + 1e-300)); kl += GRIDD.dens[i] * s;
    }
    return { acc, kl };
  }
  /** satu langkah GD batch penuh (lr 0,5), sama dengan train() R38 part3.py */
  function gdStep(S, o) {
    const n = DIST.Xtr.length, GW = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], Gb = [0, 0, 0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const [x, y] = DIST.Xtr[i], z = [0, 1, 2, 3, 4, 5].map((c) => S.W[c][0] * x + S.W[c][1] * y + S.b[c]); let g;
      if (o.mode === 'hard') { const p = smx(z); g = p.map((v, c) => v - (c === DIST.ytr[i] ? 1 : 0)); }
      else { const ps = smx(z, o.T), pt = S.pt[i]; g = ps.map((v, c) => o.alpha * o.T * (v - pt[c])); if (o.alpha < 1) { const p = smx(z); g = g.map((v, c) => v + (1 - o.alpha) * (p[c] - (c === DIST.ytr[i] ? 1 : 0))); } }
      for (let c = 0; c < 6; c++) { const gc = g[c] / n; GW[c][0] += gc * x; GW[c][1] += gc * y; Gb[c] += gc; }
    }
    for (let c = 0; c < 6; c++) { S.W[c][0] -= 0.5 * GW[c][0]; S.W[c][1] -= 0.5 * GW[c][1]; S.b[c] -= 0.5 * Gb[c]; }
    S.step++;
  }
  const newStudent = (o) => ({ W: [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], b: [0, 0, 0, 0, 0, 0], step: 0, pt: DIST.Xtr.map(([x, y]) => smx(zGuru(x, y), o.T || 1)) });
  const wNorm = (W) => Math.sqrt(W.reduce((a, r) => a + r[0] * r[0] + r[1] * r[1], 0));
  /** jalankan training penuh (untuk pembanding dan selftest), catat metrik pada langkah tertentu */
  const trainRun = (o, steps = 400, every = 2) => { const S = newStudent(o), hist = [{ step: 0, ...studentMetrics(S.W, S.b) }]; while (S.step < steps) { gdStep(S, o); if (S.step % every === 0 || [10, 50, 100, 200, 400].includes(S.step)) hist.push({ step: S.step, ...studentMetrics(S.W, S.b) }); } return { S, hist }; };
  M.trainRun = trainRun; M.BAYES = BAYES;
  const CLASS_COL = (th) => [th.accent, th.yellow, th.green, th.cyan, th.violet, th.orange];
  VAI.lab('lab-distilasi', (el) => {
    const { c, r } = kit(el), vis = onVisible(el, (v) => { if (v && running && !looping) { looping = true; raf(loop); } });
    const base0 = trainRun({ mode: 'hard' });
    let S = null, hist = [], running = false, looping = false, sel = 0, opt = null;
    const optNow = () => ({ mode: c('mode').dataset.value || 'soft', T: +c('T').value, alpha: +c('alpha').value });
    const bidang = Plot.mount(r('bidang'), ({ ctx, w, h, theme: th }) => {
      if (!S) return;
      const a = Plot.area(w, h, { l: 34, r: 10, t: 12, b: 28 }), side = Math.min(a.w, a.h), ax = { x0: a.x0 + (a.w - side) / 2, y0: a.y0, w: side, h: side, x1: a.x0 + (a.w + side) / 2, y1: a.y0 + side };
      const { sx, sy } = Plot.axes(ctx, ax, { x: [-2.5, 2.5], y: [-2.5, 2.5], theme: th, xticks: [-2, -1, 0, 1, 2], yticks: [-2, -1, 0, 1, 2] });
      const cols = CLASS_COL(th), N = 90, cw = side / N;
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const x = -2.5 + ((i + 0.5) / N) * 5, y = 2.5 - ((j + 0.5) / N) * 5; let am = 0, best = -Infinity; for (let k = 0; k < 6; k++) { const z = S.W[k][0] * x + S.W[k][1] * y + S.b[k]; if (z > best) { best = z; am = k; } } ctx.fillStyle = cols[am]; ctx.globalAlpha = S.step === 0 ? 0.06 : 0.26; ctx.fillRect(ax.x0 + i * cw, ax.y0 + j * cw, cw + 0.6, cw + 0.6); }
      ctx.globalAlpha = 1;
      ctx.save(); ctx.strokeStyle = th.ink; ctx.globalAlpha = 0.7; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2;
      for (let k = 0; k < 6; k++) { const ang = (2 * Math.PI * (k + 0.5)) / 6; ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); ctx.lineTo(sx(3.6 * Math.cos(ang)), sy(3.6 * Math.sin(ang))); ctx.stroke(); }
      ctx.restore();
      ctx.save(); ctx.beginPath(); ctx.rect(ax.x0, ax.y0, ax.w, ax.h); ctx.clip();
      DIST.Xtr.forEach(([x, y], i) => { Plot.dot(ctx, sx(x), sy(y), i === sel ? 6.5 : 4.8, cols[DIST.ytr[i]], th.bg); if (i === sel) { ctx.strokeStyle = th.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sx(x), sy(y), 9.5, 0, 6.283); ctx.stroke(); } });
      ctx.restore();
      bidang._map = { sx, sy };
    }, { aspect: 1.15, minHeight: 240 });
    const kurva = Plot.mount(r('kurva'), ({ ctx, w, h, theme: th }) => {
      if (!S) return;
      const leg = [{ label: 'run aktif', color: th.accent }, { label: 'label keras', color: th.muted }, { label: 'batas Bayes', color: th.green, dash: [4, 4] }], nl = Plot.legendWrap(ctx, leg, 8, 14, w - 16, th), top = 10 + 16 * nl;
      const H1 = (h - top - 18 - 34 - 40) / 2, a1 = { x0: 48, x1: w - 10, y0: top + 18, y1: top + 18 + H1 }, a2 = { x0: 48, x1: w - 10, y0: top + 18 + H1 + 40, y1: h - 34 };
      a1.w = a1.x1 - a1.x0; a1.h = a1.y1 - a1.y0; a2.w = a2.x1 - a2.x0; a2.h = a2.y1 - a2.y0;
      const p1 = Plot.axes(ctx, a1, { x: [0, 400], y: [0.15, 0.68], theme: th, yticks: [0.2, 0.3, 0.4, 0.5, 0.6] });
      Plot.text(ctx, 'akurasi harapan', a1.x0 + 4, a1.y0 - 6, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
      ctx.save(); ctx.strokeStyle = th.green; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(a1.x0, p1.sy(BAYES)); ctx.lineTo(a1.x1, p1.sy(BAYES)); ctx.stroke(); ctx.restore();
      Plot.line(ctx, base0.hist.map((q) => q.step), base0.hist.map((q) => q.acc), p1.sx, p1.sy, { color: th.muted, width: 1.4, clip: a1 });
      if (hist.length > 1) Plot.line(ctx, hist.map((q) => q.step), hist.map((q) => q.acc), p1.sx, p1.sy, { color: th.accent, width: 2, clip: a1 });
      const p2 = Plot.axes(ctx, a2, { x: [0, 400], y: [1e-5, 1.5], ylog: true, theme: th, xlabel: 'langkah' });
      Plot.text(ctx, 'KL(guru ‖ murid)', a2.x0 + 4, a2.y0 - 8, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
      const cl = (arr) => arr.map((q) => Math.max(1e-5, q.kl));
      Plot.line(ctx, base0.hist.map((q) => q.step), cl(base0.hist), p2.sx, p2.sy, { color: th.muted, width: 1.4, clip: a2 });
      if (hist.length > 1) Plot.line(ctx, hist.map((q) => q.step), cl(hist), p2.sx, p2.sy, { color: th.accent, width: 2, clip: a2 });
    }, { height: 330 });
    const soft = Plot.mount(r('soft'), ({ ctx, w, h, theme: th }) => {
      if (!opt) return;
      const [x, y] = DIST.Xtr[sel], T = opt.mode === 'hard' ? 1 : opt.T, p = smx(zGuru(x, y), T), cols = CLASS_COL(th), a = Plot.area(w, h, { l: 40, r: 10, t: 24, b: 26 }), bw = a.w / 6;
      const { sy } = Plot.axes(ctx, a, { x: [0, 6], y: [0, 1], theme: th, xticks: [], yticks: [0, 0.5, 1] });
      Plot.text(ctx, Plot.fitText(ctx, [`soft label guru untuk titik #${sel + 1} (kelas ${DIST.ytr[sel]}) pada T = ${fx(T, 1)}; kotak garis = label keras`, `titik #${sel + 1} · T = ${fx(T, 1)}`], w - 12, { size: 11.5, weight: 650, theme: th }), 6, 14, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
      p.forEach((v, k) => { const x0 = a.x0 + k * bw + bw * 0.18, ww = bw * 0.64; ctx.fillStyle = cols[k]; ctx.globalAlpha = 0.85; ctx.fillRect(x0, sy(v), ww, a.y1 - sy(v)); ctx.globalAlpha = 1; if (k === DIST.ytr[sel]) { ctx.strokeStyle = th.ink; ctx.setLineDash([3, 3]); ctx.strokeRect(x0 - 2, sy(1), ww + 4, a.y1 - sy(1)); ctx.setLineDash([]); } Plot.text(ctx, fx(v, 3), x0 + ww / 2, sy(v) - 4, { theme: th, size: 10.5, align: 'center', mono: true, color: th.ink2 }); Plot.text(ctx, 'kelas ' + k, x0 + ww / 2, a.y1 + 15, { theme: th, size: 11, align: 'center', color: th.muted }); });
    }, { height: 170 });
    const readout = () => {
      const last = hist[hist.length - 1], best = hist.reduce((m, q) => Math.max(m, q.acc), 0);
      r('out').innerHTML = stat(String(S.step), 'langkah GD', 'acc') + stat(fx(last.acc, 4), 'akurasi harapan', 'cyan') + stat(fx(best, 4), 'akurasi terbaik run ini') + stat(fkecil(last.kl, 3), 'KL(guru ‖ murid)') + stat(fx(wNorm(S.W), 2), '‖W‖ murid') + stat(fx(BAYES, 4), 'batas Bayes', 'good');
      const [x, y] = DIST.Xtr[sel], pT = smx(zGuru(x, y), opt.mode === 'hard' ? 1 : opt.T);
      r('info').innerHTML = `<h4>${opt.mode === 'hard' ? 'Label keras' : opt.mode === 'soft' ? 'Soft label' : 'Campuran'}${opt.mode === 'hard' ? '' : ' · T = ' + fx(opt.T, 1)}${opt.mode === 'mix' ? ' · α = ' + fx(opt.alpha, 2) : ''}</h4><p class="small">Titik #${sel + 1} (${fx(x, 3)}; ${fx(y, 3)}), kelas ${DIST.ytr[sel]}: tetangga ${(DIST.ytr[sel] + 1) % 6} dan ${(DIST.ytr[sel] + 5) % 6} mendapat ${fx(pT[(DIST.ytr[sel] + 1) % 6], 3)} dan ${fx(pT[(DIST.ytr[sel] + 5) % 6], 3)}, kelas seberang ${(DIST.ytr[sel] + 3) % 6} hanya ${fsig(pT[(DIST.ytr[sel] + 3) % 6], 2)}.</p><p class="small mb0">Klik titik lain di bidang data. ${running ? 'Training berjalan…' : S.step >= 400 ? 'Selesai 400 langkah.' : 'Tekan Latih.'}</p>`;
    };
    const redrawAll = () => { bidang.redraw(); kurva.redraw(); soft.redraw(); readout(); };
    const reset = () => {
      running = false; c('run').textContent = 'Latih'; opt = optNow();
      r('wrap-T').style.display = opt.mode === 'hard' ? 'none' : ''; r('wrap-preset').style.display = opt.mode === 'hard' ? 'none' : ''; r('wrap-alpha').style.display = opt.mode === 'mix' ? '' : 'none';
      S = newStudent(opt.mode === 'hard' ? { T: 1 } : opt); hist = [{ step: 0, ...studentMetrics(S.W, S.b) }]; redrawAll();
    };
    const loop = () => {
      if (!running || !vis()) { looping = false; return; }
      for (let k = 0; k < 2 && S.step < 400; k++) { gdStep(S, opt.mode === 'hard' ? { mode: 'hard' } : opt.mode === 'soft' ? { mode: 'soft', T: opt.T, alpha: 1 } : { mode: 'soft', T: opt.T, alpha: opt.alpha }); if (S.step % 2 === 0 || [10, 50, 100, 200, 400].includes(S.step)) hist.push({ step: S.step, ...studentMetrics(S.W, S.b) }); }
      redrawAll();
      if (S.step >= 400) { running = false; looping = false; c('run').textContent = 'Latih ulang'; readout(); return; }
      raf(loop);
    };
    c('run').addEventListener('click', () => { if (S.step >= 400) reset(); running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running && !looping) { looping = true; raf(loop); } readout(); });
    c('reset').addEventListener('click', reset);
    ['t1', 't2', 't4', 't8'].forEach((id) => c(id).addEventListener('click', () => { c('T').value = id.slice(1); VAI.refreshControls(el); reset(); }));
    el.addEventListener('change', (e) => { if (e.target.closest && e.target.closest('.btn-row')) return; reset(); });
    r('bidang').addEventListener('click', (e) => { if (!bidang._map) return; const p = bidang.pos(e); let bi = -1, bd = 22 * 22; DIST.Xtr.forEach(([x, y], i) => { const d = (bidang._map.sx(x) - p.x) ** 2 + (bidang._map.sy(y) - p.y) ** 2; if (d < bd) { bd = d; bi = i; } }); if (bi >= 0) { sel = bi; bidang.redraw(); soft.redraw(); readout(); } });
    reset();
  });

  /* ---------------------------------------------------------------- selftest (vektor uji R38 §7 + paritas Python) */
  const PARITY = { wq0: { sym8_tensor: 1373674247, sym8_channel: 2186887632, sym4_tensor: 829945485, sym4_channel: 1280975620, sym3_channel: 486013998, asym4_channel: 1921551243, asym4_tensor: 770321308, ternary2_channel: 345173916 }, w20: { sym8_tensor: 2646127106, sym8_channel: 2766117379, sym4_tensor: 3858933154, sym4_channel: 2309970736, sym3_channel: 3000458849, asym4_channel: 3666076456, asym4_tensor: 3092344575, ternary2_channel: 3115048129 } };
  M.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    // lab-memori-bit
    const P8 = 8030261248;
    row('lab-memori-bit', 'Llama 3.1 8B FP32 (GB)', bytesOf(P8, 32) / 1e9, 32.121, 0.0006);
    row('lab-memori-bit', 'Llama 3.1 8B BF16 (GiB)', bytesOf(P8, 16) / 2 ** 30, 14.958, 0.0006);
    row('lab-memori-bit', 'Llama 3.1 8B Q4_K_M (GB)', bytesOf(P8, 4.8944) / 1e9, 4.913, 0.0006);
    row('lab-memori-bit', 'Llama 3.1 8B TQ1_0 (GiB)', bytesOf(P8, 1.6875) / 2 ** 30, 1.578, 0.0006);
    row('lab-memori-bit', 'stories260K BF16 (byte)', bytesOf(260032, 16), 520064, 0);
    row('lab-memori-bit', 'gpt-oss-20b BF16 logis (GB)', bytesOf(20914757184, 16) / 1e9, 41.83, 0.006);
    // lab-kuantisasi-nyata: rumus, paritas Python, model
    const x6 = [-1.3, -0.45, 0.07, 0.38, 0.91, 2.4], a4 = quantMat(x6, 1, 6, 4, 'asym', 'tensor'), s3 = quantMat(x6, 1, 6, 3, 'sym', 'tensor');
    row('lab-kuantisasi-nyata', 'asim 4 bit: q = 0,3,5,7,9,15; z = 5', String(Array.from(a4.q)) + '|' + a4.z[0], '0,3,5,7,9,15|5', 0);
    row('lab-kuantisasi-nyata', 'asim 4 bit: x̂(0,91) = 0,986667', a4.xhat[4], 0.986667, 1e-6);
    row('lab-kuantisasi-nyata', 'sim 3 bit: q = −2,−1,0,0,1,3', String(Array.from(s3.q)), '-2,-1,0,0,1,3', 0);
    row('lab-kuantisasi-nyata', 'rne: [2,5; −2,5; 3,5; −3,5; 7] → [2,−2,4,−4,7]', String(Array.from(quantMat([2.5, -2.5, 3.5, -3.5, 7], 1, 5, 4, 'sym', 'tensor').q)), '2,-2,4,-4,7', 0);
    const W24 = [0.02, -0.05, 0.03, 0.01, 1.2, -0.4, 0.8, -2], pt = quantMat(W24, 2, 4, 4, 'sym', 'tensor'), pc = quantMat(W24, 2, 4, 4, 'sym', 'channel'), rel0 = (r) => Math.sqrt([0, 1, 2, 3].reduce((a, i) => a + (r.xhat[i] - W24[i]) ** 2, 0) / [0, 1, 2, 3].reduce((a, i) => a + W24[i] ** 2, 0));
    row('lab-kuantisasi-nyata', 'baris kecil per tensor: galat 100%', rel0(pt), 1, 1e-9);
    row('lab-kuantisasi-nyata', 'baris kecil per kanal: galat 5,6%', rel0(pc), 0.056033, 1e-5);
    const m0 = base(), tl = tensorList(m0.cfg), tw = (nm) => tl.find((t) => t.name === nm);
    for (const nm of ['wq0', 'w20']) for (const [k, exp] of Object.entries(PARITY[nm])) { const [, sch, b, g] = /^(sym|asym|ternary)(\d)_(\w+)$/.exec(k), t = tw(nm); row('lab-kuantisasi-nyata', `paritas Python ${nm} ${k} (FNV kode q)`, fnv1a(quantMat(m0.W[t.key], t.rows, t.cols, +b, sch, g, t.off).q), exp, 0); }
    const lq = LM.quant(m0, { bits: 4, perChannel: true, scheme: 'sym', target: 'all' }).model, qm4 = quantModel(m0, { bits: 4, scheme: 'sym', gran: 'channel', emb: true }).model;
    let dmax = 0; for (const k of ['tok', 'wq', 'w2']) for (let i = 0; i < m0.W[k].length; i++) dmax = Math.max(dmax, Math.abs(lq.W[k][i] - qm4.W[k][i]));
    row('lab-kuantisasi-nyata', 'LM.quant per kanal = kuantizer modul (selisih maks)', dmax, 0, 0);
    const pr = LM.sample.softmax(m0.run(m0.tok.encode('Once upon a time')).last());
    row('lab-kuantisasi-nyata', 'fp32: logit "," sesudah "Once upon a time"', m0.run(m0.tok.encode('Once upon a time')).last()[m0.tok.id(',')], 17.7994, 0.002);
    row('lab-kuantisasi-nyata', 'fp32: p(",") (R01)', pr[m0.tok.id(',')], 0.9688, 0.002);
    runSync(needRef());
    row('lab-kuantisasi-nyata', 'PPL referensi fp32 (3 cerita)', REF.ppl, 3.693972, 0.001);
    const ev = (o) => runSync(evalGen(quantModel(m0, o).model));
    const e8 = ev({ bits: 8, scheme: 'sym', gran: 'channel', emb: true }), e4c = ev({ bits: 4, scheme: 'sym', gran: 'channel', emb: true }), e4t = ev({ bits: 4, scheme: 'sym', gran: 'tensor', emb: true }), et = ev({ bits: 2, scheme: 'ternary', gran: 'channel', emb: true });
    row('lab-kuantisasi-nyata', '8 bit per kanal: KL (acuan 0,000579)', e8.kl, 0.000579, Math.max(2e-5, 0.02 * 0.000579));
    row('lab-kuantisasi-nyata', '8 bit per kanal: PPL (acuan 3,6857)', e8.ppl, 3.685652, 0.01);
    row('lab-kuantisasi-nyata', '4 bit per kanal: KL (acuan 0,22201)', e4c.kl, 0.222007, 0.02 * 0.222007);
    row('lab-kuantisasi-nyata', '4 bit per kanal: top-1 (acuan 0,764)', e4c.top1, 0.76431, 0.005);
    row('lab-kuantisasi-nyata', '4 bit per tensor: PPL (acuan 36,7109)', e4t.ppl, 36.710863, 0.01 * 36.71);
    row('lab-kuantisasi-nyata', 'ternary per kanal: PPL (acuan 187,2179)', et.ppl, 187.217888, 0.01 * 187.2);
    const gtxt = greedyToks(m0).map((t) => t.t).join('');
    row('lab-kuantisasi-nyata', 'greedy fp32 = teks acuan R38', gtxt, GREEDY_REF, 0);
    const g8 = greedyToks(quantModel(m0, { bits: 8, scheme: 'sym', gran: 'channel', emb: true }).model).slice(0, 14).map((t) => t.id).join(','), g0 = greedyToks(m0).slice(0, 14).map((t) => t.id).join(',');
    row('lab-kuantisasi-nyata', 'greedy 8 bit per kanal = fp32 (10 token pertama sesudah prompt)', g8, g0, 0);
    // lab-sensitivitas-layer
    const sens = (names, bits, gran) => runSync(evalGen(quantModel(m0, { bits, scheme: 'sym', gran, names: new Set(names) }).model)).kl;
    row('lab-sensitivitas-layer', 'wk1 sendiri, 4 bit per tensor (acuan 0,1886)', sens(['wk1'], 4, 'tensor'), 0.188584, 0.02 * 0.188584);
    row('lab-sensitivitas-layer', 'emb sendiri, 4 bit per tensor (acuan 0,1853)', sens(['emb'], 4, 'tensor'), 0.185305, 0.02 * 0.185305);
    row('lab-sensitivitas-layer', 'wo2 sendiri, 4 bit per tensor (acuan 0,0038)', sens(['wo2'], 4, 'tensor'), 0.003766, 0.02 * 0.003766);
    row('lab-sensitivitas-layer', 'emb sendiri, 3 bit per kanal (acuan 0,2523)', sens(['emb'], 3, 'channel'), 0.252278, 0.02 * 0.252278);
    row('lab-sensitivitas-layer', 'layer 0 (7 matriks), 3 bit per tensor (acuan 2,1679)', sens(tl.filter((t) => t.layer === 0).map((t) => t.name), 3, 'tensor'), 2.167924, 0.02 * 2.167924);
    // lab-kisi-kuantisasi-3d
    const nn3 = (x) => [nearest(x, INT4), nearest(x, NF4), nearest(x, FP4)];
    row('lab-kisi-kuantisasi-3d', 'nearest(0,3): INT4 0,2857', nn3(0.3)[0], 0.285714, 1e-4); row('lab-kisi-kuantisasi-3d', 'nearest(0,3): NF4 0,3379', nn3(0.3)[1], 0.337915, 1e-4); row('lab-kisi-kuantisasi-3d', 'nearest(0,3): FP4 0,3333', nn3(0.3)[2], 0.333333, 1e-4);
    row('lab-kisi-kuantisasi-3d', 'nearest(−0,05): NF4 −0,0911', nn3(-0.05)[1], -0.09105, 1e-4); row('lab-kisi-kuantisasi-3d', 'nearest(0,6): FP4 0,6667', nn3(0.6)[2], 0.666667, 1e-4); row('lab-kisi-kuantisasi-3d', 'nearest(−0,42): FP4 −0,5', nn3(-0.42)[2], -0.5, 1e-9);
    const GS = gridStats();
    row('lab-kisi-kuantisasi-3d', 'histogram layer 0: total bobot', GS[1].counts.reduce((a, b) => a + b, 0), 45312, 0);
    row('lab-kisi-kuantisasi-3d', 'histogram layer 0: bin 30–33', Array.from(GS[1].counts.slice(30, 34)).join(','), '3488,3728,3749,3440', 0);
    row('lab-kisi-kuantisasi-3d', 'fraksi |x| < 0,25 embedding (0,760)', GS[0].quarter, 0.759979, 1e-5);
    row('lab-kisi-kuantisasi-3d', 'galat layer 1 INT4 per tensor (0,2202)', GS[2].err.int4[0], 0.22022, 2e-4); row('lab-kisi-kuantisasi-3d', 'galat layer 1 NF4 per tensor (0,1422)', GS[2].err.nf4[0], 0.14219, 2e-4); row('lab-kisi-kuantisasi-3d', 'galat layer 1 FP4 blok 64 (0,1068)', GS[2].err.fp4[1], 0.106789, 2e-4);
    row('lab-kisi-kuantisasi-3d', 'kurtosis layer 1 (12,47)', GS[2].kurt, 12.46628, 0.01);
    // lab-distilasi
    const s1 = smx(zGuru(1.795, 0.076), 1), s4 = smx(zGuru(1.795, 0.076), 4);
    row('lab-distilasi', 'soft label x₀ T = 1, kelas 0 (0,904443)', s1[0], 0.904443, 5e-6); row('lab-distilasi', 'soft label x₀ T = 4, kelas 1 (0,226348)', s4[1], 0.226348, 5e-6); row('lab-distilasi', 'soft label x₀ T = 4, kelas 3 (0,023161)', s4[3], 0.023161, 5e-6);
    row('lab-distilasi', 'batas Bayes (0,64197)', BAYES, 0.641968, 5e-6);
    const at = (run, s) => run.hist.find((q) => q.step === s);
    const hr = trainRun({ mode: 'hard' }, 400, 400), t1 = trainRun({ mode: 'soft', T: 1, alpha: 1 }, 400, 400), t4 = trainRun({ mode: 'soft', T: 4, alpha: 1 }, 100, 400), mx = trainRun({ mode: 'soft', T: 4, alpha: 0.5 }, 400, 400);
    row('lab-distilasi', 'label keras: akurasi langkah 100 (0,5469)', at(hr, 100).acc, 0.546902, 5e-4); row('lab-distilasi', 'label keras: akurasi langkah 400 (0,5371)', at(hr, 400).acc, 0.537089, 5e-4); row('lab-distilasi', 'label keras: KL langkah 400 (0,2953)', at(hr, 400).kl, 0.295289, 5e-4); row('lab-distilasi', 'label keras: ‖W‖ langkah 400 (9,92)', wNorm(hr.S.W), 9.921005, 5e-3);
    row('lab-distilasi', 'soft T = 1: akurasi langkah 400 (0,6418)', at(t1, 400).acc, 0.641826, 5e-4); row('lab-distilasi', 'soft T = 4: akurasi langkah 50 (0,6412)', at(t4, 50).acc, 0.641207, 5e-4);
    row('lab-distilasi', 'campuran T = 4, α = 0,5: akurasi langkah 400 (0,6320)', at(mx, 400).acc, 0.632032, 5e-4); row('lab-distilasi', 'campuran: KL langkah 400 (0,0218)', at(mx, 400).kl, 0.021772, 5e-4);
    // hero
    const hq = (() => { const qmax = 15, s = 3.7 / qmax, z = clamp(rne(1.3 / s), 0, qmax); return x6.map((x) => clamp(rne(x / s) + z, 0, qmax)).join(','); })();
    row('hero-m38', 'kisi hero 4 bit = tabel modul', hq, '0,3,5,7,9,15', 0);
    return out;
  };
})();
