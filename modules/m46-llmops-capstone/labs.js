/* =========================================================================
   M46 · LLMOps, Produk, Karier Riset & Capstone — lab interaktif.
   hero-m46 · lab-arsitektur-produksi-3d · lab-gerbang-regresi · lab-anggaran-bulanan · lab-pohon-keputusan
   · lab-ukuran-kanari · lab-kesiapan-produksi · lab-perencana-capstone
   Sumber angka: algoritma normatif research/R46-llmops-capstone.md §7 (sim3d, gerbang eksak + simulasi mulberry32,
   rekomendasi(), daftar periksa, estimator 6ND/F), rumus §2.5 (anggaran) dan §2.7 (kanari), harga bertanggal 24 Des 2026.
   Vektor uji: sidecar research/data/R46-llmops-capstone.json, diperiksa VAI.m46.selftest().
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m46 = VAI.m46 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }).replace('-', '−');
  const nfx = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d }).replace('-', '−');
  const usd = (v, d = 0) => '$' + nfx(v, d);
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`), o: (n) => el.querySelector(`[data-o=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const pctTxt = (p, d = 1) => (p == null || !isFinite(p) ? '—' : nfx(p * 100, d) + '%');
  const storeOK = (() => { try { const k = 'aigen.m46._uji'; localStorage.setItem(k, '1'); localStorage.removeItem(k); return true; } catch (e) { return false; } })();
  const download = (name, text, type) => { try { const b = new Blob([text], { type: type || 'text/plain' }), u = URL.createObjectURL(b), a = document.createElement('a'); a.href = u; a.download = name; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(u); a.remove(); }, 400); VAI.toast('Berkas ' + name + ' dibuat'); } catch (e) { VAI.toast('Gagal mengekspor'); } };
  const MODF = { M22: 'm22-instruction-tuning', M23: 'm23-peft-lora', M27: 'm27-prompting-konteks', M28: 'm28-embedding-vector-search', M29: 'm29-rag', M31: 'm31-tool-use-mcp', M32: 'm32-agent', M33: 'm33-harness-agent', M38: 'm38-kuantisasi-distilasi', M39: 'm39-inference-serving', M45: 'm45-ekonomi-model', M46: 'm46-llmops-capstone', M06: 'm06-tokenisasi', M11: 'm11-posisi', M12: 'm12-blok-transformer', M13: 'm13-gpt-dari-nol', M15: 'm15-data-llm', M16: 'm16-training-skala', M26: 'm26-decoding-sampling', M30: 'm30-halusinasi', M40: 'm40-evaluasi', M41: 'm41-interp-dasar', M42: 'm42-interp-fitur', M43: 'm43-safety-regulasi' };
  const modChip = (m) => (MODF[m] ? (m === 'M46' ? `<span class="m46-chip">${m}</span>` : `<a class="m46-chip" href="../${MODF[m]}/index.html">${m}</a>`) : `<span class="m46-chip">${m}</span>`);

  /* =====================================================================
     A. Simulasi arsitektur (R46 §7.1, acuan sim3d)
     ===================================================================== */
  const SCEN = {
    normal: { rate: 5, failA: 0.01, failB: 0.01, poison: 0 },
    penyedia_mati: { rate: 5, failA: 1, failB: 0.01, poison: 0 },
    lonjakan: { rate: 25, failA: 0.01, failB: 0.01, poison: 0 },
    dokumen_beracun: { rate: 5, failA: 0.01, failB: 0.01, poison: 0.2 },
  };
  const LAT = { ui: 20, gw: 5, orch: 10, retr: 85, modelA: 1700, modelB: 2100, guard: 15, timeout: 2000 };
  /** sim3d(skenario, seed, tangkapan guardrail, tick) → hitungan + p50/p95 (nearest-rank). 1 uniform per tick + 4 per permintaan. */
  M.sim3d = (scn, seed = 46, guardCatch = 0.7, ticks = 600, dt = 0.1) => {
    const P = typeof scn === 'string' ? SCEN[scn] : scn, rng = SIM.rng(seed);
    let tokens = 20, fails = 0, openUntil = -1;
    const cap = 20, refill = 10, cnt = { ok: 0, ok_fallback: 0, ditolak_429: 0, gagal: 0, racun_diblok: 0, racun_lolos: 0 }, lat = [];
    for (let t = 0; t < ticks; t++) {
      tokens = Math.min(cap, tokens + refill * dt);
      const n = Math.floor(P.rate * dt + rng.uniform());
      for (let k = 0; k < n; k++) {
        const u1 = rng.uniform(), u2 = rng.uniform(), u3 = rng.uniform(), u4 = rng.uniform();
        if (tokens < 1) { cnt.ditolak_429++; continue; }
        tokens -= 1;
        let L = LAT.ui + LAT.gw + LAT.orch + LAT.retr + LAT.guard, kind;
        const useA = t >= openUntil, okA = useA && u2 >= P.failA;
        if (useA && !okA) { fails++; L += LAT.timeout; if (fails >= 3) { openUntil = t + 100; fails = 0; } }
        else if (okA) fails = 0;
        if (okA) { L += LAT.modelA; kind = 'ok'; }
        else { if (u3 < P.failB) { cnt.gagal++; continue; } L += LAT.modelB; kind = 'ok_fallback'; }
        if (u1 < P.poison) { if (u4 < guardCatch) { cnt.racun_diblok++; continue; } cnt.racun_lolos++; lat.push(L); continue; }
        cnt[kind]++; lat.push(L);
      }
    }
    lat.sort((a, b) => a - b);
    const q = (p) => (lat.length ? lat[Math.max(0, Math.ceil(p * lat.length) - 1)] : null);
    const total = Object.values(cnt).reduce((a, b) => a + b, 0);
    return Object.assign({}, cnt, { total, p50: q(0.5), p95: q(0.95) });
  };

  /* =====================================================================
     B. Statistik gerbang regresi (R46 §2.3, §7.2)
     ===================================================================== */
  const ZOF = { 0.9: 1.644854, 0.95: 1.959964, 0.99: 2.575829 };
  M.cells = (pB, delta, d) => { const p10 = (d - delta) / 2, p01 = (d + delta) / 2, p11 = pB - p10; return { p11, p10, p01, p00: 1 - p11 - p10 - p01 }; };
  /** keputusan satu aturan dari hitungan (selisih = (c − b)/n, SE berpasangan pembagi n − 1) */
  M.decide = (rule, n, b, c, o = {}) => {
    const tau = o.tau == null ? 0.02 : o.tau, m = o.m == null ? 0.03 : o.m, z = o.z || 1.959964;
    const diff = (c - b) / n, v = ((b + c) - n * diff * diff) / (n - 1), se = Math.sqrt(Math.max(v, 0) / n), lo = diff - z * se, hi = diff + z * se;
    if (rule === 'naif') return c < b ? 'GAGAL' : 'LOLOS';
    if (rule === 'toleransi') return diff < -tau ? 'GAGAL' : 'LOLOS';
    if (rule === 'ci') return hi < 0 ? 'GAGAL' : 'LOLOS';
    if (rule === 'noninf') return lo > -m ? 'LOLOS' : 'GAGAL';
    return hi < 0 ? 'GAGAL' : lo > -m ? 'LOLOS' : 'RAGU';
  };
  M.ciOf = (n, b, c, z = 1.959964) => { const diff = (c - b) / n, v = ((b + c) - n * diff * diff) / (n - 1), se = Math.sqrt(Math.max(v, 0) / n); return { diff, se, lo: diff - z * se, hi: diff + z * se }; };
  const LF = [0];
  const lf = (n) => { while (LF.length <= n) LF.push(LF[LF.length - 1] + Math.log(LF.length)); return LF[n]; };
  const logC = (n, k) => lf(n) - lf(k) - lf(n - k);
  /** Peluang eksak semua aturan: K = b + c ~ Bin(n, d); b | K ~ Bin(K, p10/d). tiga = [LOLOS, RAGU, GAGAL] */
  M.exactAll = (n, pB, delta, d, o = {}) => {
    const tau = o.tau == null ? 0.02 : o.tau, m = o.m == null ? 0.03 : o.m, z = o.z || 1.959964;
    const { p10 } = M.cells(pB, delta, d), q = d > 0 ? p10 / d : 0, out = { naif: 0, toleransi: 0, ci: 0, noninf: 0, tiga: [0, 0, 0] };
    const lpd = Math.log(d), lqd = Math.log(1 - d), muK = n * d, sdK = Math.sqrt(n * d * (1 - d));
    const K0 = Math.max(0, Math.floor(muK - 10 * sdK - 2)), K1 = Math.min(n, Math.ceil(muK + 10 * sdK + 2));
    const lq = Math.log(q), l1q = Math.log(1 - q);
    for (let K = K0; K <= K1; K++) {
      const pk = Math.exp(logC(n, K) + (K ? K * lpd : 0) + (n - K ? (n - K) * lqd : 0));
      if (pk < 1e-15) continue;
      let b0 = 0, b1 = K;
      if (q <= 1e-15) b1 = 0; else if (q >= 1 - 1e-15) b0 = K;
      else { const mb = K * q, sb = Math.sqrt(K * q * (1 - q)); b0 = Math.max(0, Math.floor(mb - 10 * sb - 2)); b1 = Math.min(K, Math.ceil(mb + 10 * sb + 2)); }
      for (let b = b0; b <= b1; b++) {
        let w = 1;
        if (q > 1e-15 && q < 1 - 1e-15) { w = Math.exp(logC(K, b) + b * lq + (K - b) * l1q); if (w < 1e-16) continue; }
        const P = pk * w, c = K - b, diff = (c - b) / n, v = ((b + c) - n * diff * diff) / (n - 1), se = Math.sqrt(Math.max(v, 0) / n), lo = diff - z * se, hi = diff + z * se;
        if (c < b) out.naif += P;
        if (diff < -tau) out.toleransi += P;
        if (hi < 0) out.ci += P;
        if (!(lo > -m)) out.noninf += P;
        out.tiga[hi < 0 ? 2 : lo > -m ? 0 : 1] += P;
      }
    }
    return out;
  };
  /** Simulasi R run, satu aliran Rng(seed), satu uniform per soal (urut run lalu soal). Sinkron; dipakai selftest. */
  M.simulate = (n, pB, delta, d, R = 1000, seed = 46) => {
    const { p11, p10, p01 } = M.cells(pB, delta, d), t1 = p11, t2 = p11 + p10, t3 = t2 + p01, rng = SIM.rng(seed), bs = new Int32Array(R), cs = new Int32Array(R);
    let run1 = null;
    for (let r = 0; r < R; r++) {
      let both = 0, b = 0, c = 0;
      for (let i = 0; i < n; i++) { const u = rng.uniform(); if (u < t1) both++; else if (u < t2) b++; else if (u < t3) c++; }
      if (!run1) run1 = { keduanya: both, b, c, tidak: n - both - b - c };
      bs[r] = b; cs[r] = c;
    }
    return { bs, cs, run1 };
  };
  M.dRange = (pB, delta) => [Math.abs(delta), Math.min(2 * pB + delta, 2 * (1 - pB) - delta)];

  /* =====================================================================
     C. Rekomendasi tangga adaptasi (R46 §7.3, acuan rekomendasi())
     ===================================================================== */
  M.rekomendasi = (a) => {
    let utama = 'Prompt';
    const tambahan = [], alasan = [], modul = ['M27'];
    if (a.pengetahuan !== 'umum') { utama = 'RAG'; alasan.push('butuh pengetahuan yang tidak ada di bobot'); modul.push('M28', 'M29'); }
    if (a.tindakan === 'satu_tool') { tambahan.push('tool calling (workflow tetap)'); modul.push('M31'); }
    if (a.tindakan === 'banyak_langkah') {
      if (a.latensi === 'ketat') { tambahan.push('workflow tetap, bukan agent (latensi ketat)'); modul.push('M31'); }
      else { utama = utama === 'Prompt' ? 'Agent' : utama + ' + Agent'; alasan.push('tindakan banyak langkah dengan jalur tidak pasti'); modul.push('M31', 'M32', 'M33'); }
    }
    if (a.gaya === 'gagal_prompt') {
      if (a.data_label === 'ya' && a.volume !== 'rendah') { tambahan.push('fine-tuning model terbuka (LoRA)'); alasan.push('gaya/format gagal walau prompt optimal, volume cukup, data berlabel ada'); modul.push('M22', 'M23'); }
      else { tambahan.push('perbaiki prompt + contoh; kumpulkan data dulu (data flywheel)'); alasan.push('fine-tuning belum layak: data atau volume kurang'); }
    }
    if (a.volume === 'tinggi') { tambahan.push('routing + cache prefiks'); modul.push('M45', 'M46'); }
    if (a.latensi === 'ketat') { tambahan.push('model kecil/cache; hindari loop panjang'); modul.push('M38', 'M39'); }
    return { utama, tambahan, alasan, modul: [...new Set(modul)].sort((x, y) => +x.slice(1) - +y.slice(1)) };
  };

  /* =====================================================================
     D. Daftar periksa kesiapan produksi (R46 §7.4; rancangan kursus)
     ===================================================================== */
  const GROUPS = [
    { id: 'mutu', name: 'Mutu', items: [['M1', 1, 'Suite emas berversi dengan ≥ 1.000 soal berpasangan, atau alasan tertulis bila lebih kecil'], ['M2', 1, 'Gerbang regresi tiga hasil di CI'], ['M3', 0, 'Evaluasi daring tersampel di produksi'], ['M4', 0, 'Umpan balik pengguna terhubung ke ID jejak'], ['M5', 0, 'Juri model dikalibrasi terhadap label manusia (M40)'], ['M6', 0, 'Keluaran mentah setiap run evaluasi disimpan']] },
    { id: 'keselamatan', name: 'Keselamatan', items: [['S1', 1, 'Guardrail masuk dan keluar aktif (M43)'], ['S2', 1, 'Uji prompt injection, termasuk dokumen beracun di retrieval'], ['S3', 0, 'Red teaming sebelum rilis'], ['S4', 0, 'Izin tool minimal dan konfirmasi untuk aksi berisiko'], ['S5', 0, 'Jalur pelaporan penyalahgunaan']] },
    { id: 'biaya', name: 'Biaya', items: [['B1', 1, 'Anggaran bulanan + peringatan 50/80/100%'], ['B2', 0, 'Batas keras per kunci API di gateway'], ['B3', 0, 'Batas max_tokens dan batas langkah agent'], ['B4', 0, 'Atribusi biaya per fitur di jejak']] },
    { id: 'operasi', name: 'Operasi', items: [['O1', 1, 'ID model tersemat + pemeriksaan tanggal pensiun di CI (shutdown_date / halaman deprecations)'], ['O2', 1, 'Rencana rilis bertahap + pemicu rollback tertulis'], ['O3', 0, 'Fallback antar penyedia diuji, termasuk mutu model cadangan'], ['O4', 0, 'Retry hanya untuk galat sementara + circuit breaker'], ['O5', 0, 'Jejak per permintaan dengan konvensi OTel GenAI'], ['O6', 0, 'Runbook insiden dan daftar siapa yang dihubungi']] },
    { id: 'hukum', name: 'Hukum & privasi', items: [['H1', 1, 'Konten log default tidak dicatat atau disamarkan; retensi dibatasi'], ['H2', 0, 'Dasar pemrosesan data pribadi dan pemberitahuan ke pengguna (UU PDP, M43)'], ['H3', 0, 'Lisensi model, data, dan alat dicatat (termasuk non-OSI seperti Elastic-2.0)'], ['H4', 0, 'Ketentuan penggunaan vendor dan lokasi pemrosesan data diperiksa']] },
  ];
  M.GROUPS = GROUPS;
  const ALL_IDS = GROUPS.flatMap((g) => g.items.map((it) => it[0])), STAR_IDS = GROUPS.flatMap((g) => g.items.filter((it) => it[1]).map((it) => it[0]));
  /** evaluasi(dicentang: iterable id) → {kelompok: {id: persen}, total, status, bintangKurang} */
  M.kesiapan = (checked) => {
    const S = new Set(checked), kelompok = {};
    GROUPS.forEach((g) => { kelompok[g.id] = (100 * g.items.filter((it) => S.has(it[0])).length) / g.items.length; });
    const n = ALL_IDS.filter((id) => S.has(id)).length, kurang = STAR_IDS.filter((id) => !S.has(id));
    const status = n === ALL_IDS.length ? 'Siap rilis bertahap penuh' : kurang.length === 0 ? 'Siap kanari' : 'Belum siap';
    return { kelompok, total: (100 * n) / ALL_IDS.length, n, status, bintangKurang: kurang };
  };

  /* =====================================================================
     E. Estimator compute capstone (R46 §7.5) dan anggaran / kanari (§2.5, §2.7)
     ===================================================================== */
  M.jam = (N, D, F) => (N > 0 && D > 0 && F > 0 ? (6 * N * D) / F / 3600 : null);
  M.DEV = { cpu: { F: 52.7e9, label: 'CPU kursus (52,7 GFLOP/s)' }, cpu2: { F: 69.9e9, label: 'CPU kursus, model 6,9 juta (69,9 GFLOP/s)' }, h100: { peak: 989e12, label: '1×H100 SXM' }, a100: { peak: 312e12, label: '1×A100' } };
  M.flops = (dev, mfu) => { const d = M.DEV[dev]; return d.F || d.peak * Math.min(0.6, Math.max(0.1, mfu)); };
  M.evalCpuMenit = (soal = 200, ttft = 4.09, tpot = 0.0277, tok = 150) => (soal * (ttft + tok * tpot)) / 60;
  const PRICE = { opus: { inp: 4, out: 20, read: 0.05, name: 'Opus 5.6' }, sonnet: { inp: 2, out: 10, read: 0.05, name: 'Sonnet 5.6' }, haiku: { inp: 0.1, out: 0.5, read: 0.1, name: 'Haiku 5.5' } };
  M.perReq = (m, tin, tout, cached = 0) => { const p = PRICE[m], cc = Math.min(cached, tin); return ((tin - cc) * p.inp + cc * p.inp * p.read + tout * p.out) / 1e6; };
  M.routing = (kuat, r, e, tin, tout, cached) => { const ch = M.perReq('haiku', tin, tout, cached), ck = M.perReq(kuat, tin, tout, cached); return r * ch + (1 - r) * ck + r * e * ck; };
  M.nKanari = (a, b, k, alpha = 0.05, power = 0.8) => { const za = SIM.normInv(1 - alpha), zb = SIM.normInv(power), pbar = (b + k * a) / (1 + k); return (za * Math.sqrt(pbar * (1 - pbar) * (1 + 1 / k)) + zb * Math.sqrt(b * (1 - b) + (a * (1 - a)) / k)) ** 2 / (b - a) ** 2; };

  /* =====================================================================
     HERO — 20 PR bermutu sama melewati gerbang naif vs tiga hasil (simulasi nyata, Rng 46)
     ===================================================================== */
  VAI.lab('hero-m46', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Dua baris 20 kotak: keputusan gerbang naif dan gerbang tiga hasil untuk pull request bermutu sama');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'dihitung di browser · Rng(46)'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), n = 200, { p11, p10, p01 } = M.cells(0.8, 0, 0.1), t1 = p11, t2 = p11 + p10, t3 = t2 + p01, rng = SIM.rng(46);
    let w = 300, h = 300, batch = [], shown = 0, cum = { runs: 0, naif: 0, tiga: [0, 0, 0] }, visible = true, timer = 0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const newBatch = () => { batch = []; for (let r = 0; r < 20; r++) { let b = 0, c = 0; for (let i = 0; i < n; i++) { const u = rng.uniform(); if (u >= t1 && u < t2) b++; else if (u >= t2 && u < t3) c++; } batch.push({ b, c, naif: c < b, tiga: M.decide('tiga', n, b, c) }); } shown = 0; };
    const col = (T, k) => (k === 'GAGAL' ? T.red : k === 'RAGU' ? T.orange : T.green);
    const draw = () => {
      const T = Plot.theme(), L = 14, R = w - 14, narrow = w < 420;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, narrow ? '20 PR, mutu sama persis' : '20 pull request, mutu kandidat = dasar', L, 26, { theme: T, size: narrow ? 13.5 : 15, weight: 700, color: T.ink });
      Plot.text(ctx, 'n = 200 soal', R, 26, { theme: T, size: 12.5, color: T.accent, align: 'right', mono: true, weight: 700 });
      // dua grid 2 × 10 kotak (satu kotak = satu PR); ukuran kotak mengikuti ruang yang tersedia
      const gap = 6, cell = Math.max(12, Math.min(34, (R - L - 9 * gap) / 10, (h - 236) / 4.3)), gridW = 10 * cell + 9 * gap, x0 = L + Math.max(0, (R - L - gridW) / 2);
      const rows = [{ title: 'Gerbang naif: skor turun = GAGAL', key: 'naif' }, { title: 'Gerbang tiga hasil: CI 95%, m = 0,03', key: 'tiga' }];
      let y = 54;
      rows.forEach((row) => {
        Plot.text(ctx, Plot.fitText(ctx, [row.title, row.key === 'naif' ? 'Gerbang naif' : 'Gerbang tiga hasil'], R - L, { size: 12.5, theme: T, weight: 650 }), L, y, { theme: T, size: 12.5, weight: 650, color: T.ink2 });
        y += 9;
        let gagal = 0, ragu = 0;
        for (let i = 0; i < 20; i++) {
          const x = x0 + (i % 10) * (cell + gap), yy = y + Math.floor(i / 10) * (cell + gap), it = batch[i], on = i < shown;
          ctx.fillStyle = T.panel3; ctx.globalAlpha = 1; Plot.rrect(ctx, x, yy, cell, cell, 5); ctx.fill();
          if (on && it) { const k = row.key === 'naif' ? (it.naif ? 'GAGAL' : 'LOLOS') : it.tiga; if (k === 'GAGAL') gagal++; if (k === 'RAGU') ragu++; ctx.fillStyle = col(T, k); ctx.globalAlpha = 0.9; Plot.rrect(ctx, x, yy, cell, cell, 5); ctx.fill(); ctx.globalAlpha = 1; }
        }
        y += 2 * cell + gap + 17;
        const txt = row.key === 'naif' ? `merah palsu ${gagal}/${shown}` : `merah palsu ${gagal}/${shown} · RAGU ${ragu}/${shown}`;
        Plot.text(ctx, txt, L, y, { theme: T, size: 12, mono: true, color: gagal ? T.red : T.muted });
        y += 26;
      });
      const a = cum.runs ? cum.naif / cum.runs : 0, g3 = cum.runs ? cum.tiga[2] / cum.runs : 0, r3 = cum.runs ? cum.tiga[1] / cum.runs : 0;
      if (y + 14 < h - 34) Plot.text(ctx, Plot.fitText(ctx, [`kumulatif ${cum.runs} PR · naif GAGAL ${nf(a * 100, 1)}% (eksak 45,5%)`, `${cum.runs} PR · naif GAGAL ${nf(a * 100, 1)}%`], R - L, { size: 12, theme: T }), L, y, { theme: T, size: 12, color: T.ink2 });
      if (y + 32 < h - 34) Plot.text(ctx, Plot.fitText(ctx, [`tiga hasil GAGAL ${nf(g3 * 100, 1)}% · RAGU ${nf(r3 * 100, 1)}% (eksak 2,6% · 69,0%)`, `tiga hasil GAGAL ${nf(g3 * 100, 1)}% · RAGU ${nf(r3 * 100, 1)}%`], R - L, { size: 12, theme: T }), L, y + 18, { theme: T, size: 12, color: T.ink2 });
      Plot.legend(ctx, [{ label: 'GAGAL', color: T.red, mark: 'box' }, { label: 'RAGU', color: T.orange, mark: 'box' }, { label: 'LOLOS', color: T.green, mark: 'box' }], Math.max(L, R - 210), h - 40, T);
    };
    const tick = () => {
      if (!visible) return;
      if (shown < 20) { const it = batch[shown]; cum.runs++; if (it.naif) cum.naif++; cum.tiga[it.tiga === 'LOLOS' ? 0 : it.tiga === 'RAGU' ? 1 : 2]++; shown++; draw(); timer = setTimeout(tick, shown === 20 ? 2600 : 320); }
      else { newBatch(); draw(); timer = setTimeout(tick, 320); }
    };
    newBatch(); size();
    if (reduced()) { batch.forEach((it) => { cum.runs++; if (it.naif) cum.naif++; cum.tiga[it.tiga === 'LOLOS' ? 0 : it.tiga === 'RAGU' ? 1 : 2]++; }); shown = 20; draw(); }
    else { draw(); timer = setTimeout(tick, 500); }
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { const v = e[e.length - 1].isIntersecting; if (v && !visible && !reduced()) { visible = true; clearTimeout(timer); timer = setTimeout(tick, 320); } else if (!v) { visible = false; clearTimeout(timer); } }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Arsitektur produksi 3D
     ===================================================================== */
  const NODES = [
    { id: 'ui', name: 'Antarmuka', short: 'UI', pos: [0, 0, 0] },
    { id: 'gw', name: 'Gateway', short: 'GW', pos: [2, 0, 0] },
    { id: 'orch', name: 'Orkestrasi', short: 'Orkes.', pos: [4, 0, 0] },
    { id: 'guard', name: 'Guardrail', short: 'Guard', pos: [4, -1.6, 0.6] },
    { id: 'retr', name: 'Retrieval', short: 'Retr.', pos: [6, 1.5, -0.4] },
    { id: 'mA', name: 'Model A', short: 'A', pos: [6.2, 0, 0] },
    { id: 'mB', name: 'Model B', short: 'B', pos: [7.5, -0.7, 0.9] },
    { id: 'tool', name: 'Tool', short: 'Tool', pos: [6, -1.8, -1.3] },
    { id: 'store', name: 'Penyimpanan', short: 'Simpan', pos: [4, 1.5, -1] },
    { id: 'mon', name: 'Pemantauan', short: 'Pantau', pos: [2, 1.8, 0.8] },
  ];
  const NPOS = Object.fromEntries(NODES.map((nd) => [nd.id, nd.pos]));
  const INFO = {
    ui: ['menerima masukan, streaming jawaban, tombol umpan balik', 'TTFT yang dirasakan, laju umpan balik negatif, laju keluhan', 'stream terputus, masukan terlalu panjang, umpan balik tidak terhubung ke jejak', 'M39'],
    gw: ['API seragam, routing, retry, fallback, batas laju, anggaran, kunci API, log', 'laju error per penyedia, latensi p95, biaya per kunci', 'satu titik gagal, badai retry, kunci bocor, paket tercemar', 'M46'],
    orch: ['alur kerja atau loop agent, pengelolaan konteks, pemanggilan tool', 'langkah per tugas, laju selesai tugas', 'loop tak berujung, konteks kepanjangan, salah urutan', 'M27, M32–M33'],
    guard: ['memeriksa masukan dan keluaran sebelum diteruskan', 'laju blokir, blokir yang keliru, racun yang lolos', 'blokir berlebihan atau racun lolos; satu lapis jarang menangkap semua', 'M43'],
    retr: ['chunking, embedding, indeks, rerank', 'recall@k, latensi kueri, umur indeks', 'indeks basi, dokumen beracun (prompt injection tidak langsung), embedding berganti tanpa reindeks', 'M28–M29, M43'],
    mA: ['menghasilkan teks atau panggilan tool (penyedia utama)', 'mutu eval, TTFT/TPOT, token per permintaan', 'penyedia mati, 429, model dipensiunkan, perilaku berubah, bug infrastruktur penyedia', 'M39, M44–M45'],
    mB: ['penyedia cadangan untuk fallback', 'laju fallback, mutu jalur cadangan', 'gaya, batas konteks, dan harga berbeda dari A; jalur cadangan yang tidak pernah dievaluasi', 'M39, M45'],
    tool: ['aksi ke sistem luar (API, basis data, MCP)', 'laju error tool, latensi', 'argumen salah, efek samping ganda saat retry, izin berlebih', 'M31'],
    store: ['riwayat percakapan, cache, log, versi prompt', 'ukuran, retensi, laju hit cache', 'data pribadi tersimpan tanpa batas waktu, cache basi', 'M27, M43'],
    mon: ['jejak, metrik, evaluasi daring, keluhan, peringatan', 'cakupan jejak, waktu deteksi insiden', 'tidak ada jejak saat dibutuhkan; pemantau ikut menjatuhkan sistem (OpenAI, 11 Des 2024)', 'M46'],
  };
  const SRC = { normal: [], penyedia_mati: ['mA'], lonjakan: ['ui'], dokumen_beracun: ['retr'] };
  const HANDLE = { normal: [], penyedia_mati: ['gw'], lonjakan: ['gw'], dokumen_beracun: ['guard'] };
  const SCEN_NAME = { normal: 'lalu lintas normal', penyedia_mati: 'penyedia A mati', lonjakan: 'lonjakan', dokumen_beracun: 'dokumen beracun' };
  const ms = (v) => (v == null ? '—' : nf(v, 0) + ' ms');

  VAI.lab('lab-arsitektur-produksi-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const v = V3.create(host, { height: (host.clientWidth || 700) < 560 ? 340 : 430, camera: [3, 4, 10], grid: { size: 14, div: 14, y: -2.2 }, help: 'Seret: putar · Scroll: zoom · Klik kotak: tanggung jawab & mode gagal' });
    let flows = [], sel = 'mA', res = null, play = null, built = '';
    const P = () => ({ scen: c('scen').value, guard: +c('guard').value, seed: +c('seed').value, speed: +c('speed').value });
    const info = () => {
      const p = P(), I = INFO[sel], nd = NODES.find((x) => x.id === sel);
      const src = SRC[p.scen].includes(sel), hd = HANDLE[p.scen].includes(sel);
      const tag = src ? ' <span class="m46-chip" style="border-color:var(--red);color:var(--red)">sumber insiden</span>' : hd ? ' <span class="m46-chip" style="border-color:var(--green);color:var(--green)">menangani insiden</span>' : '';
      const extra = sel === 'mA' && p.scen === 'penyedia_mati' ? '<p class="small muted mb0">Sumber di sini adalah infrastruktur penyedia, bukan bobot model.</p>' : '';
      r('info').innerHTML = `<h4>${nd.name}${tag}</h4><table><tr><td><b>Tugas</b></td><td>${I[0]}</td></tr><tr><td><b>Metrik</b></td><td>${I[1]}</td></tr><tr><td><b>Mode gagal</b></td><td>${I[2]}</td></tr><tr><td><b>Modul</b></td><td>${I[3]}</td></tr></table>${extra}`;
    };
    const build = (p, R) => {
      if (!v) return;
      flows.forEach((f) => f.stop()); flows = []; v.clear();
      const narrow = (host.clientWidth || 600) < 560, th = v.THREE;
      NODES.forEach((nd) => {
        const src = SRC[p.scen].includes(nd.id), hd = HANDLE[p.scen].includes(nd.id);
        v.box({ size: [0.95, 0.55, 0.75], pos: nd.pos, color: src ? '--red' : hd ? '--green' : '--muted', opacity: src || hd ? 0.9 : 0.55, edgeColor: src ? '--red' : undefined, edgeOpacity: src ? 0.9 : undefined, tip: `<b>${nd.name}</b><br>${INFO[nd.id][0]}<br><i>klik untuk detail</i>`, onClick: () => { sel = nd.id; info(); }, label: narrow ? nd.short : nd.name, labelCls: 'small' });
      });
      const L = (a, b, o) => v.line([NPOS[a], NPOS[b]], Object.assign({ color: '--line-2', opacity: 0.9 }, o || {}));
      L('ui', 'gw'); L('gw', 'orch'); L('orch', 'guard'); L('orch', 'retr'); L('orch', 'mA'); L('orch', 'mB', { dashed: true, color: '--yellow', opacity: 0.6 }); L('orch', 'tool'); L('orch', 'store');
      ['ui', 'gw', 'orch'].forEach((k) => L(k, 'mon', { dashed: true, color: '--green', opacity: 0.45 }));
      const tot = Math.max(1, R.total), k = Math.max(1, Math.ceil(tot / 24)), pk = (x) => (x > 0 ? Math.max(1, Math.round(x / k)) : 0), sp = 0.22 * p.speed;
      const mid = (a, b, dy) => [(NPOS[a][0] + NPOS[b][0]) / 2, (NPOS[a][1] + NPOS[b][1]) / 2 + dy, (NPOS[a][2] + NPOS[b][2]) / 2];
      const F = (path, n, color, radius) => { if (n > 0) flows.push(v.flow(path, { packets: n, color, radius: radius || 0.07, speed: sp, tube: false })); };
      F([NPOS.ui, NPOS.gw, NPOS.orch, NPOS.mA], pk(R.ok), '--green');
      F([NPOS.ui, NPOS.gw, NPOS.orch, NPOS.mB], pk(R.ok_fallback), '--yellow');
      F([NPOS.ui, mid('ui', 'gw', 0.45), NPOS.gw], pk(R.ditolak_429), '--muted', 0.06);
      F([NPOS.ui, NPOS.gw, NPOS.orch, mid('orch', 'mB', -0.2), NPOS.mB], pk(R.gagal), '--red');
      F([NPOS.retr, NPOS.orch, NPOS.guard], pk(R.racun_diblok), '--violet', 0.06);
      F([NPOS.retr, NPOS.orch, NPOS.gw, NPOS.ui], R.racun_lolos > 0 ? Math.max(2, pk(R.racun_lolos)) : 0, '--violet', 0.12);
      flows.forEach((f) => f.pause(p.speed === 0));
      v.label(`1 paket ≈ ${k} permintaan`, [3.6, -2.15, 1.6], { cls: 'plain small' });
      const box = new th.Box3(); [[-0.8, -2.4, -1.8], [8.1, 2.6, 1.6], [3, -2.2, 1.7]].forEach((q) => box.expandByPoint(new th.Vector3(q[0], q[1], q[2])));
      v.fit(box, narrow ? 1.02 : 0.98, [0.28, 0.5, 1]);
      built = `${p.scen}|${p.seed}|${p.guard}`;
    };
    const readout = (R, tsec) => {
      r('out').innerHTML = stat(nf(R.total, 0), tsec < 60 ? `permintaan (detik ${nf(tsec, 1)} dari 60)` : 'permintaan dalam 60 dtk', 'acc') + stat(nf(R.ok, 0), 'ok lewat A', 'good') + stat(nf(R.ok_fallback, 0), 'ok lewat fallback B') + stat(nf(R.ditolak_429, 0), 'ditolak 429 (gateway)') + stat(nf(R.gagal, 0), 'gagal', R.gagal ? 'bad' : '') + stat(`${nf(R.racun_diblok, 0)} / ${nf(R.racun_lolos, 0)}`, 'racun diblok / lolos', R.racun_lolos ? 'bad' : '') + stat(ms(R.p50), 'latensi p50', 'cyan') + stat(ms(R.p95), 'latensi p95', 'cyan');
    };
    const summary = (p, R) => {
      const s = { normal: `Normal: ${nf(R.ok, 0)} lewat A, ${nf(R.ok_fallback, 0)} lewat fallback (A gagal acak 1%). Tidak ada kotak yang menjadi sumber insiden.`, penyedia_mati: `Sumber: infrastruktur penyedia A. Ditangani gateway (circuit breaker + fallback ke B): ${nf(R.ok_fallback, 0)} dari ${nf(R.total, 0)} tetap berhasil, tetapi p95 naik ke ${ms(R.p95)} karena timeout sebelum breaker membuka.`, lonjakan: `Sumber: lonjakan di antarmuka. Ditangani token bucket di gateway: ${nf(R.ditolak_429, 0)} dari ${nf(R.total, 0)} permintaan ditolak 429; yang dilayani tetap p95 ${ms(R.p95)}.`, dokumen_beracun: `Sumber: retrieval. Ditangani sebagian oleh guardrail: ${nf(R.racun_diblok, 0)} diblok, ${nf(R.racun_lolos, 0)} lolos sampai ke pengguna.` }[p.scen];
      const rows = Object.keys(SCEN).map((k) => { const x = M.sim3d(k, p.seed, p.guard); return `<tr${k === p.scen ? ' class="m46-hl"' : ''}><td>${SCEN_NAME[k]}</td><td class="n">${nf(x.ok, 0)}</td><td class="n">${nf(x.ok_fallback, 0)}</td><td class="n">${nf(x.ditolak_429, 0)}</td><td class="n">${nf(x.gagal, 0)}</td><td class="n">${nf(x.racun_diblok, 0)}</td><td class="n">${nf(x.racun_lolos, 0)}</td><td class="n">${nf(x.total, 0)}</td><td class="n">${ms(x.p50)}</td><td class="n">${ms(x.p95)}</td></tr>`; }).join('');
      r('all').innerHTML = `<p class="mb0" style="margin:0 0 8px">${s}</p><div class="table-wrap"><table class="m46-tbl"><thead><tr><th>Skenario (seed ${p.seed})</th><th class="n">ok A</th><th class="n">fallback</th><th class="n">429</th><th class="n">gagal</th><th class="n">racun diblok</th><th class="n">racun lolos</th><th class="n">total</th><th class="n">p50</th><th class="n">p95</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    };
    let lastScen = null;
    const update = () => {
      const p = P(); show(el.querySelector('[data-show]'), p.scen === 'dokumen_beracun');
      if (p.scen !== lastScen) { if (lastScen !== null && SRC[p.scen].length) sel = SRC[p.scen][0]; lastScen = p.scen; }
      res = M.sim3d(p.scen, p.seed, p.guard);
      if (play) { cancelAnimationFrame(play.raf); play = null; c('play').textContent = 'Putar ulang 60 detik'; }
      if (built !== `${p.scen}|${p.seed}|${p.guard}`) build(p, res); else flows.forEach((f) => { f.setSpeed(0.22 * p.speed); f.pause(p.speed === 0); });
      readout(res, 60); summary(p, res); info();
    };
    c('play').addEventListener('click', () => {
      const p = P(); if (play) { cancelAnimationFrame(play.raf); }
      const t0 = performance.now(); play = { raf: 0 }; c('play').textContent = 'Memutar…';
      const step = () => { const t = Math.min(60, ((performance.now() - t0) / 6000) * 60), R = M.sim3d(p.scen, p.seed, p.guard, Math.floor(t * 10)); readout(R, t); if (t < 60 && play) play.raf = requestAnimationFrame(step); else { play = null; c('play').textContent = 'Putar ulang 60 detik'; readout(res, 60); } };
      play.raf = requestAnimationFrame(step);
    });
    el.addEventListener('input', VAI.debounce(update, 60));
    el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     LAB 2 — Gerbang regresi di CI
     ===================================================================== */
  const RULES = ['naif', 'toleransi', 'ci', 'noninf', 'tiga'];
  const RULE_NAME = { naif: 'naif', toleransi: 'toleransi', ci: 'bukti regresi', noninf: 'non-inferioritas', tiga: 'tiga hasil' };
  VAI.lab('lab-gerbang-regresi', (el) => {
    const { c, r, o } = kit(el);
    let S = null, sim = null, oc = null, simJob = 0, ocJob = 0, ocKey = '';
    const params = () => {
      const delta = +c('delta').value / 100, pB = +c('pB').value, conf = c('conf').value;
      return { n: +c('n').value, delta, pB, d: +c('d').value, rule: c('rule').value, tau: +c('tau').value / 100, m: +c('m').value / 100, z: ZOF[conf], conf: +conf, R: +c('R').value, seed: +c('seed').value, k: +c('k').value };
    };
    const syncOut = () => { o('n').textContent = nf(+c('n').value, 0); o('delta').textContent = (+c('delta').value > 0 ? '+' : '') + nf(+c('delta').value, 1); o('d').textContent = nfx(+c('d').value, 2); o('tau').textContent = nf(+c('tau').value, 1); o('m').textContent = nf(+c('m').value, 1); };
    const colK = (T, k) => (k === 'GAGAL' ? T.red : k === 'RAGU' ? T.orange : T.green);
    const histP = Plot.mount(r('hist'), ({ ctx, w, h, theme: T }) => {
      if (!S || !sim) return;
      const narrowH = w <= 430, a = Plot.area(w, h, { l: 46, r: 12, t: narrowH ? 50 : 34, b: 38 }), se = Math.sqrt(S.d / S.n);
      let lo = Math.min(S.delta - 4.5 * se, -S.m - se, -0.01), hi = Math.max(S.delta + 4.5 * se, se + 0.005, 0.01);
      const kb = Math.max(1, Math.ceil(((hi - lo) / 46) * S.n)), step = kb / S.n, nb = Math.ceil((hi - lo) / step);
      lo = Math.floor(lo / step) * step; hi = lo + nb * step;
      const cnt = Array.from({ length: nb + 1 }, () => [0, 0, 0]);
      for (let i = 0; i < sim.done; i++) { const b = sim.bs[i], cc = sim.cs[i], x = (cc - b) / S.n, j = Math.min(nb, Math.max(0, Math.floor((x - lo) / step + 1e-9))), k = M.decide(S.rule, S.n, b, cc, S); cnt[j][k === 'LOLOS' ? 0 : k === 'RAGU' ? 1 : 2]++; }
      const ymax = Math.max(1, ...cnt.map((q) => q[0] + q[1] + q[2]));
      const { sx, sy } = Plot.axes(ctx, a, { x: [lo, hi], y: [0, ymax * 1.12], xfmt: (v) => nf(v * 100, 1), xlabel: 'selisih teramati (poin)', theme: T, xthin: true });
      cnt.forEach((q, j) => { const x0 = sx(lo + j * step), x1 = sx(lo + (j + 1) * step), bw = Math.max(1, x1 - x0 - 1); let y = 0; [0, 1, 2].forEach((t) => { if (!q[t]) return; ctx.fillStyle = colK(T, t === 0 ? 'LOLOS' : t === 1 ? 'RAGU' : 'GAGAL'); ctx.globalAlpha = 0.85; ctx.fillRect(x0, sy(y + q[t]), bw, sy(y) - sy(y + q[t])); ctx.globalAlpha = 1; y += q[t]; }); });
      const vl = (x, color, dash, lab) => { if (x < lo || x > hi) return; Plot.vline(ctx, a, sx(x), color, dash); if (lab) Plot.text(ctx, lab, sx(x) + 3, a.y0 + 11, { theme: T, size: 10.5, color }); };
      vl(0, T.ink, null, '0'); if (S.rule === 'noninf' || S.rule === 'tiga') vl(-S.m, T.muted, [4, 3], '−m'); if (S.rule === 'toleransi') vl(-S.tau, T.muted, [4, 3], '−τ');
      Plot.text(ctx, `${nf(sim.done, 0)} run · aturan ${RULE_NAME[S.rule]}${sim.done < S.R ? ' · menghitung…' : ''}`, a.x0, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const leg = S.rule === 'tiga' ? [{ label: 'GAGAL', color: T.red, mark: 'box' }, { label: 'RAGU', color: T.orange, mark: 'box' }, { label: 'LOLOS', color: T.green, mark: 'box' }] : [{ label: 'GAGAL', color: T.red, mark: 'box' }, { label: 'LOLOS', color: T.green, mark: 'box' }];
      if (!narrowH) Plot.legend(ctx, leg, a.x1 - (S.rule === 'tiga' ? 230 : 150), 16, T); else Plot.legend(ctx, leg, a.x0, 34, T);
    }, { height: 240 });
    const RC = (T) => ({ naif: T.yellow, toleransi: T.violet, ci: T.cyan, noninf: T.ink2, tiga: T.accent });
    const ocP = Plot.mount(r('oc'), ({ ctx, w, h, theme: T }) => {
      if (!S) return;
      const cols = RC(T), items = RULES.map((k) => ({ label: RULE_NAME[k] + (k === 'tiga' ? ' (GAGAL = bukti regresi)' : ''), color: cols[k] })).concat(S.rule === 'tiga' ? [{ label: 'tiga hasil (RAGU)', color: T.accent, dash: [5, 4] }] : []);
      const rows = Plot.legendRows(ctx, items, w - 60, T).length, a = Plot.area(w, h, { l: 46, r: 12, t: 14 + 16 * rows, b: 38 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [-0.1, 0.05], y: [0, 1], xfmt: (v) => nf(v * 100, 0), yfmt: (v) => nf(v, 1), xlabel: 'selisih sejati δ (poin)', theme: T });
      Plot.legendWrap(ctx, items, a.x0 + 4, 14, w - 60, T);
      const vl = (x, col, dash) => Plot.vline(ctx, a, sx(x), col, dash); vl(0, T.line2); vl(-S.m, T.line2, [3, 3]);
      if (oc && oc.pts.length) {
        const xs = oc.pts.map((p) => p.delta);
        RULES.forEach((k) => { if (k === S.rule) return; Plot.line(ctx, xs, oc.pts.map((p) => (k === 'tiga' ? p.tiga[2] : p[k])), sx, sy, { color: cols[k], width: 1.3, alpha: 0.45, clip: a }); });
        if (S.rule === 'tiga') Plot.line(ctx, xs, oc.pts.map((p) => p.tiga[1]), sx, sy, { color: T.accent, width: 2.2, dash: [5, 4], clip: a });
        Plot.line(ctx, xs, oc.pts.map((p) => (S.rule === 'tiga' ? p.tiga[2] : p[S.rule])), sx, sy, { color: cols[S.rule], width: 3, clip: a });
      }
      vl(S.delta, T.muted, [2, 3]);
      if (sim && sim.done) { const st = sim.stats; Plot.dot(ctx, sx(S.delta), sy(st.gagal / sim.done), 5, T.panel, cols[S.rule]); if (S.rule === 'tiga') Plot.dot(ctx, sx(S.delta), sy(st.ragu / sim.done), 4.5, T.panel, T.accent); }
      if (oc && oc.pending) Plot.text(ctx, 'menghitung kurva eksak…', a.x1 - 4, a.y0 + 14, { theme: T, size: 11, align: 'right' });
    }, { height: 270 });
    const stats = (s) => { let g = 0, rg = 0, l = 0; for (let i = 0; i < s.done; i++) { const k = M.decide(S.rule, S.n, s.bs[i], s.cs[i], S); if (k === 'GAGAL') g++; else if (k === 'RAGU') rg++; else l++; } s.stats = { gagal: g, ragu: rg, lolos: l }; };
    const readout = () => {
      if (!S || !sim) return;
      const ex = S.exact, pG = S.rule === 'tiga' ? ex.tiga[2] : ex[S.rule], pR = S.rule === 'tiga' ? ex.tiga[1] : 0, pL = 1 - pG - pR, st = sim.stats, Rd = Math.max(1, sim.done);
      const se = Math.sqrt(S.d / S.n), amb = S.z * se, mde = (S.z + 0.841621) * se, nstar = (4 * S.z * S.z * S.d) / (S.m * S.m);
      const lblG = S.delta >= 0 ? 'GAGAL (= gagal palsu)' : 'GAGAL', lblL = S.delta <= -S.m ? 'LOLOS (= lolos palsu)' : 'LOLOS';
      const acc = S.delta >= 0 ? 1 - (1 - pG) ** S.k : null;
      r('out').innerHTML = stat(`${nf(st.gagal, 0)}/${nf(sim.done, 0)}`, `${lblG} · eksak ${nfx(pG, 4)}`, S.delta >= 0 ? 'bad' : 'acc') + (S.rule === 'tiga' ? stat(`${nf(st.ragu, 0)}/${nf(sim.done, 0)}`, `RAGU · eksak ${nfx(pR, 4)}`) : '') + stat(`${nf(st.lolos, 0)}/${nf(sim.done, 0)}`, `${lblL} · eksak ${nfx(pL, 4)}`, S.delta <= -S.m ? 'bad' : 'good') + stat(nfx(amb * 100, 2) + ' poin', 'ambang tertandai z·√(d/n)', 'cyan') + stat(nfx(mde * 100, 2) + ' poin', 'MDE power 80%') + stat(nf(nstar, 1), 'n* = 4z²d/m²') + stat(acc == null ? '—' : acc > 0.9999 ? nfx(acc * 100, 4) + '%' : pctTxt(acc, 1), `≥ 1 merah palsu dalam ${S.k} PR`, acc != null && acc > 0.5 ? 'bad' : '');
      let msg;
      if (S.delta >= 0) msg = `Kandidat <b>tidak lebih buruk</b> (δ = ${S.delta > 0 ? '+' : ''}${nf(S.delta * 100, 1)} poin), tetapi gerbang <b>${RULE_NAME[S.rule]}</b> menolaknya ${pctTxt(pG)} kali. ${acc != null ? `Dengan ${S.k} PR seminggu, peluang tim melihat setidaknya satu merah palsu: <b>${acc > 0.9999 ? nfx(acc * 100, 4) + '%' : pctTxt(acc)}</b>.` : ''}${S.rule === 'tiga' ? ` RAGU ${pctTxt(pR)}: ${S.n < nstar ? `n masih di bawah n* ≈ ${nf(nstar, 0)}, jadi data sering belum cukup.` : 'n sudah di atas n*, jadi keputusan hampir selalu tegas.'}` : ''}`;
      else msg = `Kandidat <b>lebih buruk ${nf(-S.delta * 100, 1)} poin</b>. Gerbang <b>${RULE_NAME[S.rule]}</b> menangkapnya ${pctTxt(pG)} kali${S.rule === 'tiga' ? `, ragu ${pctTxt(pR)} kali,` : ''} dan meloloskannya ${pctTxt(pL)} kali. Penurunan sejati yang tertangkap 80% kali pada n ini: ±${nfx(mde * 100, 1)} poin.`;
      const vd = r('verdict'); vd.innerHTML = msg; vd.className = 'm46-verdict ' + (S.delta >= 0 ? (pG > 0.1 ? 'bad' : 'ok') : pL > 0.2 ? 'bad' : 'ok');
    };
    const runSim = () => {
      const job = ++simJob, s = { bs: new Int32Array(S.R), cs: new Int32Array(S.R), done: 0, stats: { gagal: 0, ragu: 0, lolos: 0 } };
      const { p11, p10, p01 } = M.cells(S.pB, S.delta, S.d), t1 = p11, t2 = p11 + p10, t3 = t2 + p01, rng = SIM.rng(S.seed);
      sim = s;
      const chunk = () => {
        if (job !== simJob) return;
        const t0 = performance.now();
        while (s.done < S.R && performance.now() - t0 < 12) { for (let q = 0; q < 50 && s.done < S.R; q++) { let b = 0, cc = 0; for (let i = 0; i < S.n; i++) { const u = rng.uniform(); if (u < t1) continue; if (u < t2) b++; else if (u < t3) cc++; } s.bs[s.done] = b; s.cs[s.done] = cc; s.done++; } }
        stats(s); histP.redraw(); ocP.redraw(); readout();
        if (s.done < S.R) requestAnimationFrame(chunk);
      };
      chunk();
    };
    const runOC = () => {
      const key = [S.n, S.pB, S.d, S.tau, S.m, S.z].join('|'); if (key === ocKey && oc && !oc.pending) return;
      ocKey = key; const job = ++ocJob, [dlo, dhi] = [-0.1, 0.05], grid = [];
      for (let x = dlo; x <= dhi + 1e-9; x += 0.005) { const dd = +x.toFixed(3), [a, b] = M.dRange(S.pB, dd); if (S.d >= a - 1e-12 && S.d <= b + 1e-12) grid.push(dd); }
      oc = { pts: [], pending: true };
      let i = 0;
      const chunk = () => {
        if (job !== ocJob) return;
        const t0 = performance.now();
        while (i < grid.length && performance.now() - t0 < 14) { const dd = grid[i++], e = M.exactAll(S.n, S.pB, dd, S.d, S); oc.pts.push(Object.assign({ delta: dd }, e)); }
        oc.pending = i < grid.length; ocP.redraw();
        if (oc.pending) requestAnimationFrame(chunk);
      };
      chunk();
    };
    const update = () => {
      syncOut();
      const p = params();
      el.querySelectorAll('[data-show]').forEach((nd) => show(nd, nd.dataset.show.split(' ').includes(p.rule)));
      const [dlo, dhi] = M.dRange(p.pB, p.delta);
      if (p.d < dlo - 1e-12 || p.d > dhi + 1e-12) { const nd = Math.min(Math.max(p.d, Math.ceil(dlo * 100 - 1e-9) / 100), Math.floor(dhi * 100 + 1e-9) / 100); c('d').value = nd; p.d = +c('d').value; VAI.refreshControls(el); syncOut(); VAI.toast('d disesuaikan ke ' + nfx(p.d, 2) + ' agar keempat sel tidak negatif'); }
      S = p; S.exact = M.exactAll(p.n, p.pB, p.delta, p.d, p);
      runOC(); runSim();
    };
    const preset = (n, delta) => { c('n').value = n; c('delta').value = delta; c('pB').value = 0.8; c('d').value = 0.1; VAI.refreshControls(el); update(); };
    c('p0').addEventListener('click', () => preset(200, 0)); c('p1').addEventListener('click', () => preset(200, -3)); c('p2').addEventListener('click', () => preset(2000, 0));
    el.addEventListener('input', (e) => { if (e.target.matches('input[type=range]')) syncOut(); });
    el.addEventListener('input', VAI.debounce(update, 90));
    el.addEventListener('change', (e) => { if (e.target.tagName === 'SELECT') update(); });
    update();
  });

  /* =====================================================================
     LAB (tambahan) — Kalkulator anggaran bulanan
     ===================================================================== */
  VAI.lab('lab-anggaran-bulanan', (el) => {
    const { c, r, o } = kit(el); let st = null;
    const syncOut = () => { o('V').textContent = nf(+c('V').value, 1) + ' juta'; o('r').textContent = nfx(+c('r').value, 2); o('e').textContent = nfx(+c('e').value, 2); o('cache').textContent = nf(+c('cache').value, 0); o('tout').textContent = nf(+c('tout').value, 0); o('tin').textContent = nf(+c('tin').value, 0); o('B').textContent = usd(+c('B').value); };
    const plot = Plot.mount(r('bars'), ({ ctx, w, theme: T }) => {
      if (!st) return;
      const narrow = w < 520;
      Plot.text(ctx, `Biaya per bulan · ${nf(st.V / 1e6, 1)} juta permintaan · ${nf(st.tin, 0)} masuk / ${nf(st.tout, 0)} keluar token`, 8, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const items = st.rows.map((x, i) => ({ label: narrow ? x.short : x.label, value: x.month, color: i === st.rows.length - 1 ? T.accent : i === 2 ? T.green : T.cyan }));
      Plot.hbars(ctx, { x0: 0, x1: w - 4, y0: 30, y1: 30 + items.length * 30 }, items, { max: Math.max(...items.map((x) => x.value)), labelW: narrow ? 92 : 170, rowH: 24, gap: 6, fmt: (v) => usd(v), theme: T, highlight: items.length - 1 });
      const bx = (st.B / Math.max(...items.map((x) => x.value))) * (w - 4 - (narrow ? 92 : 170) - 64) + (narrow ? 92 : 170);
      if (bx < w - 70) { ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = T.orange; ctx.beginPath(); ctx.moveTo(bx, 26); ctx.lineTo(bx, 34 + items.length * 30); ctx.stroke(); ctx.restore(); Plot.text(ctx, 'anggaran', bx + 4, 40 + items.length * 30, { theme: T, size: 10.5, color: T.orange }); }
    }, { height: 206 });
    const mixP = Plot.mount(r('mix'), ({ ctx, w, theme: T }) => {
      if (!st) return;
      const tot = st.mix[0] + st.mix[1] + st.mix[2], L = 8, R = w - 8, y = 30, hh = 22, cols = [T.green, T.cyan, T.orange], labs = ['model hemat (Haiku 5.5)', `${st.kn} langsung`, `eskalasi (bayar ${st.kn} lagi)`];
      Plot.text(ctx, `Komposisi biaya konfigurasimu · ${usd(tot)} per bulan`, L, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      let x = L; st.mix.forEach((v, i) => { const ww = tot > 0 ? ((R - L) * v) / tot : 0; if (ww <= 0) return; ctx.fillStyle = cols[i]; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x, y, Math.max(1, ww - 2), hh, 4); ctx.fill(); ctx.globalAlpha = 1; x += ww; });
      Plot.legendWrap(ctx, labs.map((t, i) => ({ label: `${t}: ${usd(st.mix[i])} (${tot > 0 ? nf((100 * st.mix[i]) / tot, 0) : 0}%)`, color: cols[i], mark: 'box' })), L, y + hh + 18, R - L, T);
    }, { height: 96 });
    const update = () => {
      syncOut();
      const V = +c('V').value * 1e6, r_ = +c('r').value, e = +c('e').value, cache = +c('cache').value, tout = +c('tout').value, tin = +c('tin').value, B = +c('B').value, kuat = c('kuat').value, kn = PRICE[kuat].name;
      const cK = M.perReq(kuat, tin, tout), cKc = M.perReq(kuat, tin, tout, cache), cH = M.perReq('haiku', tin, tout), cR = M.routing(kuat, r_, e, tin, tout, 0), cRc = M.routing(kuat, r_, e, tin, tout, cache);
      st = { V, tin, tout, B, kn, rows: [{ label: `Semua ${kn}`, short: kn, month: V * cK }, { label: `${kn} + cache`, short: '+ cache', month: V * cKc }, { label: 'Semua Haiku 5.5', short: 'Haiku 5.5', month: V * cH }, { label: 'Routing tanpa cache', short: 'routing', month: V * cR }, { label: 'Konfigurasimu', short: 'kamu', month: V * cRc }], mix: [V * r_ * M.perReq('haiku', tin, tout, cache), V * (1 - r_) * M.perReq(kuat, tin, tout, cache), V * r_ * e * M.perReq(kuat, tin, tout, cache)] };
      plot.redraw(); mixP.redraw();
      const mon = V * cRc, daily = mon / 30, esc_ = V * r_ * e * M.perReq(kuat, tin, tout, cache), day = (f) => { const d = (f * B) / daily; return d <= 30 ? 'hari ke-' + Math.ceil(d) : 'tidak tercapai'; };
      r('out').innerHTML = stat(usd(cRc, 6), 'biaya per permintaan', 'acc') + stat(usd(mon), 'per bulan') + stat(pctTxt(1 - cRc / cK, 1), `hemat vs semua ${kn}`, 'good') + stat(usd(esc_), 'porsi biaya eskalasi') + stat(pctTxt(mon / B, 0), 'dari anggaran') + stat(day(0.8), 'peringatan 80% (belanja rata)', mon > B ? 'bad' : 'cyan');
      r('verdict').innerHTML = `Konfigurasimu <b>${usd(mon)}</b> per bulan, ${pctTxt(1 - cRc / cK, 1)} lebih murah daripada semua ${kn} (${usd(V * cK)}). Eskalasi menyumbang ${usd(esc_)} (${pctTxt(esc_ / mon, 0)} dari tagihan). ${mon > B ? `Melebihi anggaran ${usd(B)}: peringatan 100% berbunyi di ${day(1)}.` : `Dalam anggaran ${usd(B)}; peringatan 50% di ${day(0.5)}.`} Semua penghematan ini baru sah bila gerbang regresi membuktikan mutu routing tidak turun.`;
      r('verdict').className = 'm46-verdict ' + (mon > B ? 'bad' : 'ok');
    };
    el.addEventListener('input', (e) => { if (e.target.matches('input[type=range]')) syncOut(); });
    el.addEventListener('input', VAI.debounce(update, 40)); el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     LAB 3 — Pohon keputusan prompt / RAG / fine-tuning / agent
     ===================================================================== */
  const QS = [
    { k: 'pengetahuan', t: 'Pengetahuan apa yang dibutuhkan jawaban?', opts: [['umum', 'Pengetahuan umum', 'sudah ada di bobot model'], ['pribadi_statis', 'Dokumen pribadi yang jarang berubah', 'manual produk, kebijakan lama'], ['pribadi_berubah', 'Dokumen pribadi yang sering berubah', 'harga, stok, aturan mingguan']] },
    { k: 'tindakan', t: 'Apakah aplikasi harus bertindak di sistem lain?', opts: [['tidak', 'Tidak', 'cukup menjawab'], ['satu_tool', 'Satu tool, langkahnya pasti', 'mis. cek ongkir lalu jawab'], ['banyak_langkah', 'Banyak langkah, jalurnya tidak pasti', 'mis. riset lalu memesan']] },
    { k: 'gaya', t: 'Gaya atau format keluaran?', opts: [['cukup_prompt', 'Sudah tercapai dengan prompt', 'contoh dan instruksi cukup'], ['gagal_prompt', 'Gagal walau prompt sudah dioptimalkan', 'format sering meleset']] },
    { k: 'volume', t: 'Volume permintaan?', opts: [['rendah', 'Rendah', 'puluhan sampai ratusan per hari'], ['sedang', 'Sedang', 'ribuan per hari'], ['tinggi', 'Tinggi', 'puluhan ribu ke atas per hari']] },
    { k: 'latensi', t: 'Syarat latensi?', opts: [['longgar', 'Longgar', 'beberapa detik tidak masalah'], ['ketat', 'Ketat', '< ±2 detik sampai jawaban (aturan praktis)']] },
    { k: 'data_label', t: 'Ada data berlabel berkualitas?', opts: [['ya', 'Ya', 'ratusan sampai ribuan contoh terverifikasi'], ['tidak', 'Tidak', 'belum ada atau belum diperiksa']] },
  ];
  const EXAMPLES = { ex1: ['pribadi_berubah', 'tidak', 'cukup_prompt', 'sedang', 'longgar', 'tidak'], ex2: ['umum', 'tidak', 'gagal_prompt', 'tinggi', 'ketat', 'ya'], ex3: ['pribadi_statis', 'banyak_langkah', 'cukup_prompt', 'sedang', 'ketat', 'tidak'] };
  VAI.lab('lab-pohon-keputusan', (el) => {
    const { c, r } = kit(el); let ans = {}, cur = 0;
    const plot = Plot.mount(r('ladder'), ({ ctx, w, theme: T }) => {
      const done = QS.every((q) => ans[q.k]), rec = done ? M.rekomendasi(ans) : null, steps = ['Prompt', 'RAG', 'Fine-tuning', 'Agent'], narrow = w < 520;
      const on = (s) => rec && (rec.utama === s || rec.utama.split(' + ').includes(s)), extra = (s) => rec && s === 'Fine-tuning' && rec.tambahan.some((t) => t.startsWith('fine-tuning'));
      const bw = (w - 16 - 3 * 8) / 4, base = 150;
      steps.forEach((s, i) => {
        const x = 8 + i * (bw + 8), hgt = 34 + i * 26, y = base - hgt;
        ctx.fillStyle = on(s) ? T.accent : T.panel3; ctx.globalAlpha = on(s) ? 0.85 : 1; Plot.rrect(ctx, x, y, bw, hgt, 6); ctx.fill(); ctx.globalAlpha = 1;
        if (extra(s)) { ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = T.accent; ctx.lineWidth = 2; Plot.rrect(ctx, x + 1, y + 1, bw - 2, hgt - 2, 6); ctx.stroke(); ctx.restore(); }
        Plot.text(ctx, Plot.fitText(ctx, [s, s === 'Fine-tuning' ? 'FT' : s], bw - 8, { size: 13, weight: 700, theme: T }), x + bw / 2, base - hgt / 2 + 5, { theme: T, size: 13, weight: 700, align: 'center', color: on(s) ? (T.dark ? '#1c0512' : '#ffffff') : T.ink2 });
        Plot.text(ctx, String(i), x + 6, y + 14, { theme: T, size: 10.5, mono: true, color: on(s) ? (T.dark ? '#1c0512' : '#ffffff') : T.muted });
      });
      const msg = !rec ? `jawab ${QS.length - Object.keys(ans).length} pertanyaan lagi untuk melihat rekomendasi` : rec.tambahan.length ? 'tambahan: ' + rec.tambahan.join(' · ') : 'tanpa tambahan';
      Plot.text(ctx, Plot.fitText(ctx, [msg, msg.slice(0, 60) + '…'], w - 16, { size: 12, theme: T }), 8, base + 22, { theme: T, size: 12, color: rec ? T.ink2 : T.muted });
      if (rec && rec.tambahan.some((t) => t.startsWith('fine-tuning'))) Plot.text(ctx, narrow ? 'garis putus = tambahan bersyarat' : 'garis putus = anak tangga sebagai tambahan bersyarat, bukan titik awal', 8, base + 40, { theme: T, size: 11, color: T.muted });
    }, { height: 200 });
    const render = () => {
      const done = QS.every((q) => ans[q.k]);
      const dots = `<div class="m46-dots">${QS.map((q, i) => `<span class="${ans[q.k] ? 'done' : ''}${i === cur && !done ? ' cur' : ''}"></span>`).join('')}</div>`;
      if (!done || cur < QS.length) {
        const q = QS[Math.min(cur, QS.length - 1)];
        r('card').innerHTML = `<div class="m46-q">${dots}<h4>${Math.min(cur, QS.length - 1) + 1}/${QS.length} · ${q.t}</h4><p>Pilih satu; kamu bisa kembali kapan saja.</p><div class="m46-opts">${q.opts.map(([v, lab, sub]) => `<button type="button" data-v="${v}" class="${ans[q.k] === v ? 'on' : ''}">${lab}<small>${sub}</small></button>`).join('')}</div></div>`;
      } else {
        const rec = M.rekomendasi(ans);
        r('card').innerHTML = `<div class="m46-q m46-rec">${dots}<h4>Mulai dari: ${rec.utama}</h4>${rec.tambahan.length ? `<p><b>Tambahan:</b></p><ul>${rec.tambahan.map((t) => `<li>${esc(t)}</li>`).join('')}</ul>` : '<p>Tanpa tambahan: berhenti di sini selama gerbang LOLOS dengan margin.</p>'}${rec.alasan.length ? `<p><b>Alasan:</b> ${rec.alasan.map(esc).join('; ')}.</p>` : '<p><b>Alasan:</b> tidak ada kebutuhan yang memicu anak tangga di atas prompt.</p>'}<p><b>Modul terkait:</b></p><div class="m46-chipset">${rec.modul.map(modChip).join('')}</div><p class="m46-note">Fine-tuning lewat API vendor tidak tersedia untuk model terbaru per 24 Des 2026 (FACTS); bila muncul di rekomendasi, artinya model terbuka.</p></div>`;
      }
      r('sum').innerHTML = `<h4>Jawabanmu</h4><table>${QS.map((q, i) => `<tr><td>${i + 1}. ${q.k.replace('_', ' ')}</td><td>${ans[q.k] ? esc(q.opts.find((x) => x[0] === ans[q.k])[1]) : '—'}</td></tr>`).join('')}</table>`;
      show(c('back'), cur > 0);
      plot.redraw();
    };
    r('card').addEventListener('click', (e) => { const b = e.target.closest('button[data-v]'); if (!b) return; ans[QS[cur].k] = b.dataset.v; cur = Math.min(QS.length, cur + 1); while (cur < QS.length && ans[QS[cur].k]) cur++; render(); });
    c('back').addEventListener('click', () => { cur = Math.max(0, Math.min(cur, QS.length) - 1); render(); });
    c('restart').addEventListener('click', () => { ans = {}; cur = 0; render(); });
    Object.keys(EXAMPLES).forEach((k) => c(k).addEventListener('click', () => { ans = {}; QS.forEach((q, i) => { ans[q.k] = EXAMPLES[k][i]; }); cur = QS.length; render(); }));
    render();
  });

  /* =====================================================================
     LAB (tambahan) — Ukuran dan durasi kanari
     ===================================================================== */
  VAI.lab('lab-ukuran-kanari', (el) => {
    const { c, r, o } = kit(el); let st = null;
    const syncOut = () => { o('a').textContent = nf(+c('a').value, 1) + '%'; o('b').textContent = nf(+c('b').value, 1) + '%'; o('vol').textContent = nf(+c('vol').value, 0) + ' rb'; };
    const plot = Plot.mount(r('curve'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 58, r: 14, t: 30, b: 40 }), x0 = st.a * 1.05, x1 = Math.max(st.a * 4, st.b * 1.3, st.a + 0.01), ys = [];
      const xs = []; for (let i = 0; i <= 80; i++) { const x = x0 + ((x1 - x0) * i) / 80; xs.push(x); ys.push(M.nKanari(st.a, x, st.k)); }
      const ymin = Math.max(10, Math.min(...ys) * 0.8), ymax = Math.max(...ys);
      const { sx, sy } = Plot.axes(ctx, a, { x: [x0, x1], y: [ymin, ymax], ylog: true, xfmt: (v) => nf(v * 100, 1) + '%', yfmt: (v) => (v >= 1e4 ? nf(v / 1e3, 0) + ' rb' : nf(v, 0)), xlabel: 'laju keluhan yang ingin terdeteksi b', theme: T });
      Plot.line(ctx, xs, ys, sx, sy, { color: T.accent, width: 2.4, clip: a });
      const ys1 = xs.map((x) => M.nKanari(st.a, x, 1)); Plot.line(ctx, xs, ys1, sx, sy, { color: T.cyan, width: 1.4, dash: [5, 4], clip: a });
      if (st.b > x0 && st.b < x1) { Plot.vline(ctx, a, sx(st.b), T.muted, [3, 3]); Plot.dot(ctx, sx(st.b), sy(st.n), 5, T.panel, T.accent); }
      Plot.text(ctx, `permintaan kanari dibutuhkan (skala log) · a = ${nf(st.a * 100, 1)}%`, a.x0, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      if (w > 460) Plot.legend(ctx, [{ label: `kanari ${nf(st.frac * 100, 0)}% (k = ${st.k})`, color: T.accent }, { label: 'lengan sama (k = 1)', color: T.cyan, dash: [5, 4] }], a.x1 - 300, a.y0 + 14, T);
    }, { height: 270 });
    const update = () => {
      syncOut();
      const a = +c('a').value / 100, b = +c('b').value / 100, frac = +c('frac').value, k = Math.round((1 - frac) / frac), vol = +c('vol').value * 1000;
      if (!(b > a)) { st = null; plot.redraw(); r('out').innerHTML = stat('—', 'b harus lebih besar dari a', 'bad'); return; }
      const n = M.nKanari(a, b, k), nt = Math.ceil(n), days = nt / (frac * vol);
      st = { a, b, k, frac, n };
      plot.redraw();
      const dur = days < 1 ? nf(days * 24, 1) + ' jam' : nf(days, 2) + ' hari';
      r('out').innerHTML = stat(nf(nt, 0), `permintaan kanari (k = ${k})`, 'acc') + stat(nf(Math.ceil(n * k), 0), 'permintaan kontrol') + stat(dur, `durasi pada ${nf(frac * 100, 0)}% lalu lintas`, 'cyan') + stat(pctTxt(1 - 0.05 ** (1 / nt), 2), `batas atas 95% bila 0 keluhan dari ${nf(nt, 0)}`) + stat(nf(Math.ceil(M.nKanari(a, b, 1)), 0), 'n per lengan bila sama besar');
    };
    el.addEventListener('input', (e) => { if (e.target.matches('input[type=range]')) syncOut(); });
    el.addEventListener('input', VAI.debounce(update, 40)); el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     LAB 4 — Daftar periksa kesiapan produksi
     ===================================================================== */
  const KEY_K = 'aigen.m46.kesiapan.v1';
  VAI.lab('lab-kesiapan-produksi', (el) => {
    const { c, r } = kit(el);
    let state = { versi: 1, dicentang: [], catatan: {}, diperbarui: null };
    const saved = storeOK ? VAI.store.get(KEY_K, null) : null;
    if (saved && saved.versi === 1 && Array.isArray(saved.dicentang)) state = Object.assign(state, saved, { dicentang: saved.dicentang.filter((id) => ALL_IDS.includes(id)) });
    const save = () => { state.diperbarui = new Date().toISOString(); if (storeOK) VAI.store.set(KEY_K, state); };
    const plot = Plot.mount(r('bars'), ({ ctx, w, theme: T }) => {
      const ev = M.kesiapan(state.dicentang), narrow = w < 520;
      Plot.text(ctx, `Butir dicentang per kelompok · total ${nf(ev.n, 0)}/25 = ${nf(ev.total, 1)}%`, 8, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      const lw = narrow ? 92 : 130, x0 = lw, x1 = w - 120;
      GROUPS.forEach((g, i) => { const y = 30 + i * 28, nb = g.items.filter((it) => it[1]).length, ok = g.items.filter((it) => it[1] && state.dicentang.includes(it[0])).length, v = ev.kelompok[g.id];
        Plot.text(ctx, narrow ? g.name.split(' ')[0] : g.name, lw - 8, y + 15, { theme: T, size: 12, align: 'right', color: T.ink2 });
        ctx.fillStyle = T.panel3; Plot.rrect(ctx, x0, y + 3, x1 - x0, 18, 4); ctx.fill();
        if (v > 0) { ctx.fillStyle = ok === nb ? T.green : T.orange; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x0, y + 3, ((x1 - x0) * v) / 100, 18, 4); ctx.fill(); ctx.globalAlpha = 1; }
        Plot.text(ctx, `${nf(v, 1)}% · ★ ${ok}/${nb}`, x1 + 8, y + 16, { theme: T, size: 12, mono: true, color: ok === nb ? T.green : T.muted }); });
    }, { height: 178 });
    const renderList = () => {
      r('list').innerHTML = GROUPS.map((g) => `<div class="m46-grp"><h4>${g.name}<small data-g-pct="${g.id}"></small></h4>${g.items.map(([id, star, txt]) => { const on = state.dicentang.includes(id); return `<div class="m46-item"><input type="checkbox" id="m46k-${id}" data-id="${id}" ${on ? 'checked' : ''}><label for="m46k-${id}"><span class="id">${id}</span>${star ? '<span class="star" title="penghambat">★</span>' : ''}${esc(txt)}</label>${on ? `<input type="text" data-note="${id}" value="${esc(state.catatan[id] || '')}" placeholder="bukti / catatan (opsional)" aria-label="Catatan untuk ${id}">` : ''}</div>`; }).join('')}</div>`).join('');
    };
    const update = () => {
      const ev = M.kesiapan(state.dicentang);
      GROUPS.forEach((g) => { const s = el.querySelector(`[data-g-pct="${g.id}"]`); if (s) s.textContent = nf(ev.kelompok[g.id], 1) + '%'; });
      plot.redraw();
      r('out').innerHTML = stat(ev.status, 'status', ev.status === 'Belum siap' ? 'bad' : 'good') + stat(`${nf(ev.n, 0)}/25 · ${nf(ev.total, 0)}%`, 'butir dicentang', 'acc') + stat(`${8 - ev.bintangKurang.length}/8`, 'penghambat ★ terpenuhi', ev.bintangKurang.length ? 'bad' : 'good') + stat(storeOK ? 'tersimpan' : 'tidak tersimpan', storeOK ? 'di browser ini' : 'localStorage tidak tersedia');
      const vd = r('verdict');
      vd.innerHTML = ev.status === 'Belum siap' ? `<b>Belum siap.</b> Penghambat yang belum ada buktinya: ${ev.bintangKurang.map((id) => `<b>${id}</b>`).join(', ')}. Persentase tinggi tidak menggantikan penghambat.` : ev.status === 'Siap kanari' ? `<b>Siap kanari.</b> Semua penghambat terpenuhi; ${25 - ev.n} butir lain masih kosong. Mulai dari kanari 1–5% dengan ukuran sampel yang dihitung.` : '<b>Siap rilis bertahap penuh.</b> Tetap naik bertahap (25% → 50% → 100%) dengan pemicu rollback yang sudah tertulis.';
      vd.className = 'm46-verdict ' + (ev.status === 'Belum siap' ? 'bad' : 'ok');
    };
    const md = () => { const ev = M.kesiapan(state.dicentang); return `# Daftar periksa kesiapan produksi\n\nStatus: **${ev.status}** · ${ev.n}/25 butir (${nf(ev.total, 1)}%) · diperbarui ${state.diperbarui || '-'}\n\n` + GROUPS.map((g) => `## ${g.name} (${nf(ev.kelompok[g.id], 1)}%)\n\n` + g.items.map(([id, star, txt]) => `- [${state.dicentang.includes(id) ? 'x' : ' '}] ${id}${star ? ' ★' : ''} ${txt}${state.catatan[id] ? `\n  - catatan: ${state.catatan[id]}` : ''}`).join('\n')).join('\n\n') + '\n\nSumber: M46 · lab-kesiapan-produksi (rancangan kursus, bukan standar eksternal).\n'; };
    r('list').addEventListener('change', (e) => { const cb = e.target.closest('input[type=checkbox][data-id]'); if (!cb) return; const id = cb.dataset.id; state.dicentang = cb.checked ? [...new Set([...state.dicentang, id])] : state.dicentang.filter((x) => x !== id); save(); renderList(); update(); });
    r('list').addEventListener('input', VAI.debounce((e) => { const t = e.target.closest('input[data-note]'); if (!t) return; state.catatan[t.dataset.note] = t.value; save(); }, 250));
    c('stars').addEventListener('click', () => { state.dicentang = [...new Set([...state.dicentang, ...STAR_IDS])]; save(); renderList(); update(); });
    c('clear').addEventListener('click', () => { state.dicentang = []; state.catatan = {}; save(); renderList(); update(); });
    c('md').addEventListener('click', () => download('kesiapan-produksi.md', md(), 'text/markdown'));
    c('json').addEventListener('click', () => download('kesiapan-produksi.json', JSON.stringify(state, null, 2), 'application/json'));
    c('doimp').addEventListener('click', () => {
      let j; try { j = JSON.parse(c('imp').value || ''); } catch (e) { VAI.toast('JSON tidak valid'); return; }
      if (!j || j.versi !== 1 || !Array.isArray(j.dicentang)) { VAI.toast('Format tidak dikenal: butuh {"versi": 1, "dicentang": [...]}'); return; }
      const unk = j.dicentang.filter((id) => !ALL_IDS.includes(id));
      state = { versi: 1, dicentang: j.dicentang.filter((id) => ALL_IDS.includes(id)), catatan: j.catatan && typeof j.catatan === 'object' ? j.catatan : {}, diperbarui: null };
      save(); renderList(); update(); VAI.toast(unk.length ? `Diimpor; id tak dikenal diabaikan: ${unk.join(', ')}` : 'Diimpor');
    });
    renderList(); update();
  });

  /* =====================================================================
     LAB 5 — Perencana capstone
     ===================================================================== */
  const CAPS = {
    A: { title: 'Capstone A · GPT mini Bahasa Indonesia', stages: ['A1 Data: subset FineWeb-2 ind_Latn, dedup + filter (data.py), datasheet', 'A2 Tokenizer BPE (tokenizer.py), bandingkan token/kata dengan o200k', 'A3 Model gaya Llama (model.py, rope.py, blocks.py)', 'A4 Training (train.py) + kurva loss train/val', 'A5 Evaluasi (eval.py): perplexity + 50–200 soal, Wilson CI, pembanding n-gram', 'A6 Generasi + kuantisasi int8; gerbang tiga hasil fp32 vs int8', 'A7 Serving (serve.py) di balik gateway_mini.py + jejak'], files: [['tokenizer.py', 'M06'], ['data.py', 'M15'], ['model.py', 'M13'], ['train.py', 'M13'], ['sample.py', 'M13'], ['rope.py', 'M11'], ['blocks.py', 'M12'], ['generate.py', 'M26'], ['eval.py', 'M40'], ['quantize.py', 'M38'], ['serve.py', 'M39']], rubric: [['kebenaran pipeline', 25], ['evaluasi & statistik', 20], ['reproduksibilitas', 15], ['laporan compute & efisiensi', 10], ['serving & operasi', 15], ['laporan & kejujuran', 15]], bukti: 'grafik loss, tabel eval ber-CI, 10 sampel teks + seed, endpoint streaming, laporan 2–4 halaman' },
    B: { title: 'Capstone B · Asisten RAG + agent', stages: ['B1 Spesifikasi + 200 soal berlabel (±20 tak terjawab, dokumen beracun buatan sendiri)', 'B2 Retrieval (retrieval.py) + RAG (rag.py), hibrida BM25', 'B3 Tool + agent berbatas langkah (tools.py, agent.py), context_budget.py', 'B4 Guardrail masuk/keluar (guardrail.py), sitasi wajib', 'B5 Evaluasi (eval.py) + gerbang tiga hasil di CI, kalibrasi', 'B6 Observability: jejak OTel GenAI, biaya (cost.py), laporan mingguan', 'B7 Gateway, versi prompt, kanari simulasi, uji rollback, serve.py'], files: [['retrieval.py', 'M28'], ['rag.py', 'M29'], ['tools.py', 'M31'], ['agent.py', 'M32'], ['harness.py', 'M33'], ['context_budget.py', 'M27'], ['guardrail.py', 'M43'], ['eval.py', 'M40'], ['calibration.py', 'M30'], ['cost.py', 'M45'], ['serve.py', 'M39']], rubric: [['mutu jawaban & evaluasi', 25], ['keselamatan & guardrail', 20], ['observability & biaya', 15], ['rilis & keandalan', 15], ['desain & kode', 10], ['laporan', 15]], bukti: 'laporan eval ber-CI sebelum/sesudah, 3 jejak, biaya per 1.000 permintaan, ekspor daftar kesiapan (semua ★), catatan insiden simulasi' },
    C: { title: 'Capstone C · Riset interpretability', stages: ['C1 Pertanyaan + hipotesis + prediksi yang bisa dibantah (ditulis dulu)', 'C2 Baseline adil: probe linear, ablasi acak, arah steering acak', 'C3 Eksperimen dengan hooks.py / sae.py atau SAE publik', 'C4 Kontrol dan ablation satu faktor', 'C5 Statistik: bootstrap CI, beberapa seed', 'C6 Laporan 4–8 halaman bergaya paper (subset NeurIPS Checklist)', 'C7 Rilis kode yang mereproduksi semua angka dengan satu perintah'], files: [['model.py', 'M13'], ['hooks.py', 'M41'], ['sae.py', 'M42'], ['eval.py', 'M40']], rubric: [['pertanyaan & hipotesis', 15], ['metode & baseline', 20], ['kontrol & ablation', 15], ['statistik & reproduksibilitas', 20], ['penulisan & hasil negatif', 20], ['etika & lisensi', 10]], bukti: 'laporan bergaya paper dengan CI, kode satu perintah, bagian hasil negatif dan batasan' },
  };
  const PRESETS = {
    A: { cpu: [['A · CPU · 1,87 juta param, 40 juta token', 1874688, 4e7, 'cpu'], ['A · CPU · 6,9 juta param, 30 juta token', 6901760, 3e7, 'cpu2']], gpu: [['A · GPU · GPT-2 small 124M, 2,5 miliar token, 1×H100', 124439808, 2.5e9, 'h100'], ['A · GPU · sama, di 1×A100', 124439808, 2.5e9, 'a100']] },
    C: { cpu: [['C · CPU · tanpa training besar (inferensi + SAE publik)', 0, 0, 'cpu']], gpu: [['C · GPU · latih SAE: 10⁸ token, d 768, 24.576 latent, 1×A100 MFU 0,30', -1, 0, 'a100']] },
  };
  const SAE_FLOP = 6 * (2 * 768 * 24576) * 1e8 + 2 * 124439808 * 1e8;
  const KEY_C = 'aigen.m46.capstone.v1';
  VAI.lab('lab-perencana-capstone', (el) => {
    const { c, r } = kit(el);
    let st = { versi: 1, capstone: 'A', jalur: 'cpu', tahapSelesai: { A: [], B: [], C: [] }, N: 1874688, D: 4e7, perangkat: 'cpu', mfu: 0.4, harga: [4.29, 4.79], catatan: '' };
    const saved = storeOK ? VAI.store.get(KEY_C, null) : null;
    if (saved && saved.versi === 1) st = Object.assign(st, saved, { tahapSelesai: Object.assign({ A: [], B: [], C: [] }, saved.tahapSelesai || {}) });
    const save = () => { if (storeOK) VAI.store.set(KEY_C, st); };
    const segSet = (seg, v) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === v; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = v; };
    const fillPresets = () => { const list = (PRESETS[st.capstone] || {})[st.jalur] || []; c('preset').innerHTML = list.map((p, i) => `<option value="${i}">${p[0]}</option>`).join('') + '<option value="x">atur sendiri</option>'; };
    const estimate = () => {
      if (st.capstone === 'B') return st.jalur === 'cpu' ? { kind: 'eval', jam: M.evalCpuMenit() / 60 } : { kind: 'api' };
      if (st.capstone === 'C' && st.N === 0) return { kind: 'none' };
      if (st.capstone === 'C' && st.N === -1) { const F = M.flops('a100', 0.3); return { kind: 'sae', jam: SAE_FLOP / F / 3600, F }; }
      const F = M.flops(st.perangkat, st.mfu), jam = M.jam(st.N, st.D, F), gpu = st.perangkat === 'h100' || st.perangkat === 'a100';
      return { kind: 'train', jam, F, gpu, cost: gpu && st.harga[0] > 0 && jam != null ? [jam * st.harga[0], jam * (st.harga[1] || st.harga[0])] : null };
    };
    const fmtJ = (j) => (j == null ? '—' : j < 1 ? nf(j * 60, 1) + ' menit' : nf(j, 2) + ' jam');
    const plot = Plot.mount(r('bars'), ({ ctx, w, theme: T }) => {
      const E = estimate(), narrow = w < 520;
      const ref = [{ label: narrow ? 'A · CPU' : 'A · CPU kursus', value: M.jam(1874688, 4e7, 52.7e9) }, { label: narrow ? 'A · H100' : 'A · 1×H100 (124M)', value: M.jam(124439808, 2.5e9, 989e12 * 0.4) }, { label: narrow ? 'A · A100' : 'A · 1×A100 (124M)', value: M.jam(124439808, 2.5e9, 312e12 * 0.4) }, { label: narrow ? 'B · eval' : 'B · eval CPU', value: M.evalCpuMenit() / 60 }, { label: narrow ? 'C · SAE' : 'C · SAE 1×A100', value: SAE_FLOP / M.flops('a100', 0.3) / 3600 }];
      const items = (E.jam != null ? [{ label: 'rencanamu', value: E.jam, color: T.accent }] : []).concat(ref.map((x) => ({ label: x.label, value: x.value, color: T.cyan })));
      const mx = Math.max(...items.map((x) => x.value));
      Plot.text(ctx, E.jam != null ? `Perkiraan waktu compute · rencanamu ${fmtJ(E.jam)}` : 'Perkiraan waktu compute (rencanamu: tidak ada training atau memakai API)', 8, 16, { theme: T, size: 12, weight: 650, color: T.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w - 4, y0: 28, y1: 28 + items.length * 28 }, items, { max: mx, labelW: narrow ? 76 : 150, rowH: 22, gap: 6, fmt: (v) => fmtJ(v), theme: T, highlight: E.jam != null ? 0 : undefined });
      Plot.text(ctx, narrow ? 'acuan: 6ND/F, R46 §7.5' : 'acuan (biru): A = GPT mini, B = satu run eval 200 soal, C = latih SAE; semua dari rumus 6ND/F atau waktu inferensi', 8, 28 + items.length * 28 + 14, { theme: T, size: 11, color: T.muted });
    }, { height: 216 });
    const renderPlan = () => {
      const C = CAPS[st.capstone], done = st.tahapSelesai[st.capstone];
      r('plan').innerHTML = `<h4 style="margin:6px 0 6px">${C.title}</h4><ol class="m46-stages">${C.stages.map((s, i) => `<li><input type="checkbox" id="m46c-${st.capstone}${i}" data-stage="${i}" ${done.includes(i) ? 'checked' : ''}><label for="m46c-${st.capstone}${i}">${esc(s)}</label></li>`).join('')}</ol><p class="m46-note"><b>Bukti selesai:</b> ${esc(C.bukti)}.</p><p class="m46-note" style="margin-top:8px"><b>Berkas llm_mini (modul pemilik):</b></p><div class="m46-chipset">${C.files.map(([f, m]) => `<span class="m46-chip"><code>${f}</code> ${m}</span>`).join('')}</div><p class="m46-note" style="margin-top:8px"><b>Rubrik (100 poin; nilai = Σ bobot × level/4):</b></p><div class="m46-chipset">${C.rubric.map(([k, b]) => `<span class="m46-chip">${esc(k)} <b>${b}</b></span>`).join('')}</div>`;
    };
    const readout = () => {
      const E = estimate(), done = st.tahapSelesai[st.capstone].length, nS = CAPS[st.capstone].stages.length;
      let main = '', extra = '';
      if (E.kind === 'train') { main = stat(fmtJ(E.jam), `6ND/F · F ${E.F >= 1e12 ? nf(E.F / 1e12, 1) + ' TFLOP/s' : nf(E.F / 1e9, 1) + ' GFLOP/s'}`, 'acc'); extra = E.gpu ? stat(E.cost ? `${usd(E.cost[0], 2)}–${usd(E.cost[1], 2)}` : '—', E.cost ? 'biaya (harga per jam × jam)' : st.perangkat === 'a100' ? 'harga A100 belum dicek kursus: isi sendiri' : 'isi harga per jam', 'cyan') : stat('tanpa GPU', 'listrik laptop tidak dihitung', 'good'); }
      else if (E.kind === 'eval') { main = stat(fmtJ(E.jam), '1 run eval 200 soal (llama-server + Qwen3-0.6B Q4_0)', 'acc'); extra = stat(fmtJ(E.jam * 2), 'dasar + kandidat', 'cyan'); }
      else if (E.kind === 'api') { main = stat('$0,04 / $1,60', 'per run 200 soal: Haiku 5.5 / Opus 5.6', 'acc'); extra = stat('1.000 + 200', 'token masuk + keluar per soal'); }
      else if (E.kind === 'sae') { main = stat(fmtJ(E.jam), `latih SAE: ${nf(SAE_FLOP / 1e16, 2)}·10¹⁶ FLOP, A100 MFU 0,30`, 'acc'); extra = stat('estimasi', 'belum termasuk I/O'); }
      else { main = stat('CPU cukup', 'stories260K + SAE publik GPT-2 small (diuji R42)', 'acc'); extra = stat('—', 'tidak ada training besar'); }
      r('out').innerHTML = main + extra + stat(`${done}/${nS}`, 'tahapan dicentang', done === nS ? 'good' : '') + stat(storeOK ? 'tersimpan' : 'tidak tersimpan', storeOK ? 'kunci aigen.m46.capstone.v1' : 'localStorage tidak tersedia');
    };
    const syncControls = () => {
      segSet(c('cap'), st.capstone); segSet(c('path'), st.jalur);
      el.querySelectorAll('[data-cap]').forEach((nd) => show(nd, nd.dataset.cap.split(' ').includes(st.capstone)));
      c('N').value = st.N > 0 ? st.N : ''; c('D').value = st.D > 0 ? st.D : ''; c('dev').value = st.perangkat; c('mfu').value = st.mfu; c('p1').value = st.harga[0] || ''; c('p2').value = st.harga[1] || ''; c('notes').value = st.catatan || '';
      el.querySelectorAll('[data-gpu]').forEach((nd) => show(nd, st.perangkat === 'h100' || st.perangkat === 'a100'));
      VAI.refreshControls(el);
    };
    const all = () => { syncControls(); renderPlan(); readout(); plot.redraw(); save(); };
    const applyPreset = (i) => { const p = ((PRESETS[st.capstone] || {})[st.jalur] || [])[i]; if (!p) return; st.N = p[1]; st.D = p[2]; st.perangkat = p[3]; if (p[3] === 'a100') { st.harga = [0, 0]; st.mfu = st.N === -1 ? 0.3 : 0.4; } else if (p[3] === 'h100') { st.harga = [4.29, 4.79]; st.mfu = 0.4; } };
    c('cap').addEventListener('change', (e) => { st.capstone = e.detail.value; fillPresets(); applyPreset(0); c('preset').value = '0'; all(); });
    c('path').addEventListener('change', (e) => { st.jalur = e.detail.value; fillPresets(); applyPreset(0); c('preset').value = '0'; all(); });
    c('preset').addEventListener('change', () => { if (c('preset').value !== 'x') applyPreset(+c('preset').value); all(); });
    ['N', 'D'].forEach((k) => c(k).addEventListener('input', VAI.debounce(() => { const v = Math.max(0, Math.round(+c(k).value || 0)); st[k] = v; c('preset').value = 'x'; renderPlan(); readout(); plot.redraw(); save(); }, 200)));
    c('dev').addEventListener('change', () => { st.perangkat = c('dev').value; if (st.perangkat === 'a100') st.harga = [0, 0]; if (st.perangkat === 'h100' && !st.harga[0]) st.harga = [4.29, 4.79]; if (st.N < 0) { st.N = 124439808; st.D = 2.5e9; } c('preset').value = 'x'; all(); });
    c('mfu').addEventListener('input', VAI.debounce(() => { st.mfu = +c('mfu').value; readout(); plot.redraw(); save(); }, 60));
    ['p1', 'p2'].forEach((k, i) => c(k).addEventListener('input', VAI.debounce(() => { st.harga[i] = Math.max(0, +c(k).value || 0); readout(); save(); }, 200)));
    c('notes').addEventListener('input', VAI.debounce(() => { st.catatan = c('notes').value; save(); }, 300));
    r('plan').addEventListener('change', (e) => { const cb = e.target.closest('input[data-stage]'); if (!cb) return; const i = +cb.dataset.stage, arr = st.tahapSelesai[st.capstone]; st.tahapSelesai[st.capstone] = cb.checked ? [...new Set([...arr, i])].sort((a, b) => a - b) : arr.filter((x) => x !== i); readout(); save(); });
    c('export').addEventListener('click', () => {
      const C = CAPS[st.capstone], E = estimate(), done = st.tahapSelesai[st.capstone];
      const est = E.kind === 'train' ? `${fmtJ(E.jam)} (6ND/F, N ${st.N}, D ${st.D}, ${M.DEV[st.perangkat].label}${E.gpu ? `, MFU ${st.mfu}` : ''})${E.cost ? `, biaya $${E.cost[0].toFixed(2)}–$${E.cost[1].toFixed(2)}` : ''}` : E.kind === 'eval' ? `${fmtJ(E.jam)} per run eval 200 soal (CPU)` : E.kind === 'sae' ? `${fmtJ(E.jam)} latih SAE di 1×A100 (estimasi)` : E.kind === 'api' ? 'API: ±$0,04 (Haiku 5.5) atau ±$1,60 (Opus 5.6) per run 200 soal, harga 24 Des 2026' : 'CPU cukup, tanpa training besar';
      const text = `# Rencana ${C.title}\n\nJalur: ${st.jalur.toUpperCase()} · estimasi compute: ${est}\n\n## Tahapan\n\n${C.stages.map((s, i) => `- [${done.includes(i) ? 'x' : ' '}] ${s}`).join('\n')}\n\n## Bukti selesai\n\n${C.bukti}\n\n## Rubrik (Σ bobot × level/4)\n\n${C.rubric.map(([k, b]) => `- ${k}: ${b}`).join('\n')}\n\n## Catatan\n\n${st.catatan || '-'}\n\nSumber: M46 · lab-perencana-capstone; rincian di project/capstone/README.md.\n`;
      download('rencana-capstone-' + st.capstone + '.md', text, 'text/markdown');
    });
    fillPresets();
    const list = (PRESETS[st.capstone] || {})[st.jalur] || [], idx = list.findIndex((p) => p[1] === st.N && p[2] === st.D && p[3] === st.perangkat);
    c('preset').value = idx >= 0 ? String(idx) : 'x';
    all();
  });

  /* ---------- selftest: vektor uji R46 §7 dan sidecar (bukan dari kode lab ini) ---------- */
  M.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol }), eq = (lab, name, got, exp) => out.push({ lab, name, got, exp, tol: 0, pass: got === exp });
    // Lab 1: sim3d seed 46, guard 0,7 (sidecar lab_arsitektur_3d)
    const n3 = M.sim3d('normal'), pm = M.sim3d('penyedia_mati'), lj = M.sim3d('lonjakan'), db = M.sim3d('dokumen_beracun');
    eq('lab-arsitektur-produksi-3d', 'normal ok/fallback/total = 285/3/288', `${n3.ok}/${n3.ok_fallback}/${n3.total}`, '285/3/288');
    eq('lab-arsitektur-produksi-3d', 'penyedia_mati fallback/gagal p50/p95 = 285/3 2235/4235', `${pm.ok_fallback}/${pm.gagal} ${pm.p50}/${pm.p95}`, '285/3 2235/4235');
    eq('lab-arsitektur-produksi-3d', 'lonjakan ok/fallback/429/total = 611/8/867/1486', `${lj.ok}/${lj.ok_fallback}/${lj.ditolak_429}/${lj.total}`, '611/8/867/1486');
    eq('lab-arsitektur-produksi-3d', 'dokumen_beracun ok/fallback/diblok/lolos = 222/2/55/9', `${db.ok}/${db.ok_fallback}/${db.racun_diblok}/${db.racun_lolos}`, '222/2/55/9');
    row('lab-arsitektur-produksi-3d', 'normal p95 = 1.835 ms', n3.p95, 1835, 0);
    row('lab-arsitektur-produksi-3d', 'tangkapan 1,0 → racun lolos 0', M.sim3d('dokumen_beracun', 46, 1).racun_lolos, 0, 0);
    // Lab 2: gerbang eksak + simulasi (sidecar gerbang_vektor, gerbang_tiga_hasil, keputusan_vektor)
    const e0 = M.exactAll(200, 0.8, 0, 0.1), e3 = M.exactAll(200, 0.8, -0.03, 0.1), e1k = M.exactAll(1000, 0.8, 0, 0.1), e5 = M.exactAll(500, 0.7, 0.02, 0.2), e2k = M.exactAll(2000, 0.8, 0, 0.1);
    row('lab-gerbang-regresi', 'eksak naif n200 δ0 (0,4552)', e0.naif, 0.4552, 6e-5); row('lab-gerbang-regresi', 'eksak toleransi n200 δ0 (0,1559)', e0.toleransi, 0.1559, 6e-5); row('lab-gerbang-regresi', 'eksak ci n200 δ0 (0,0260)', e0.ci, 0.026, 6e-5); row('lab-gerbang-regresi', 'eksak noninf n200 δ0 (0,7157)', e0.noninf, 0.7157, 6e-5);
    row('lab-gerbang-regresi', 'eksak ci n200 δ−0,03 (0,2740)', e3.ci, 0.274, 6e-5); row('lab-gerbang-regresi', 'eksak naif n1000 δ0 (0,4800)', e1k.naif, 0.48, 6e-5); row('lab-gerbang-regresi', 'eksak noninf n500 pB .7 δ+.02 d .2 (0,2935)', e5.noninf, 0.2935, 6e-5);
    row('lab-gerbang-regresi', 'tiga hasil n200 δ0 RAGU (0,6897)', e0.tiga[1], 0.6897, 6e-5); row('lab-gerbang-regresi', 'tiga hasil n1000 δ0 LOLOS (0,8510)', e1k.tiga[0], 0.851, 6e-5); row('lab-gerbang-regresi', 'tiga hasil n2000 δ0 RAGU (0,0000)', e2k.tiga[1], 0, 6e-5);
    const s0 = M.simulate(200, 0.8, 0, 0.1, 1000, 46), cntR = (s, rule) => { let g = 0; for (let i = 0; i < s.bs.length; i++) if (M.decide(rule, 200, s.bs[i], s.cs[i]) === 'GAGAL') g++; return g; };
    eq('lab-gerbang-regresi', 'sim seed 46 GAGAL naif/tol/ci/noninf = 443/144/18/715', [cntR(s0, 'naif'), cntR(s0, 'toleransi'), cntR(s0, 'ci'), cntR(s0, 'noninf')].join('/'), '443/144/18/715');
    eq('lab-gerbang-regresi', 'run1 (keduanya, b, c, tidak) = 151, 9, 11, 29', `${s0.run1.keduanya}, ${s0.run1.b}, ${s0.run1.c}, ${s0.run1.tidak}`, '151, 9, 11, 29');
    let rg = 0; for (let i = 0; i < 1000; i++) if (M.decide('tiga', 200, s0.bs[i], s0.cs[i]) === 'RAGU') rg++;
    row('lab-gerbang-regresi', 'sim tiga hasil RAGU n200 δ0 = 697', rg, 697, 0);
    const s3 = M.simulate(200, 0.8, -0.03, 0.1, 1000, 46); row('lab-gerbang-regresi', 'sim ci GAGAL n200 δ−0,03 = 269', cntR(s3, 'ci'), 269, 0);
    eq('lab-gerbang-regresi', 'keputusan (200,12,8)/(200,15,6)/(1000,52,42)/(78,21,21)/(2000,110,90)', [M.decide('tiga', 200, 12, 8), M.decide('tiga', 200, 15, 6), M.decide('tiga', 1000, 52, 42), M.decide('tiga', 78, 21, 21), M.decide('tiga', 2000, 110, 90)].join('/'), 'RAGU/GAGAL/LOLOS/RAGU/LOLOS');
    row('lab-gerbang-regresi', 'CI (1000,52,42) batas bawah −0,0290', M.ciOf(1000, 52, 42).lo, -0.029, 5e-5);
    row('lab-gerbang-regresi', 'n* = 4z²d/m² (1.707,3)', (4 * 1.959964 ** 2 * 0.1) / 0.03 ** 2, 1707.3, 0.05);
    // Lab anggaran (sidecar biaya_bulanan)
    row('lab-anggaran-bulanan', 'semua Opus 5.6 per bulan ($22.000)', 1e6 * M.perReq('opus', 3000, 500), 22000, 1e-6);
    row('lab-anggaran-bulanan', 'routing 70%/10% ($8.525)', 1e6 * M.routing('opus', 0.7, 0.1, 3000, 500, 0), 8525, 1e-6);
    row('lab-anggaran-bulanan', 'routing + cache 2.000 ($5.587)', 1e6 * M.routing('opus', 0.7, 0.1, 3000, 500, 2000), 5587, 1e-6);
    row('lab-anggaran-bulanan', 'Opus + cache 2.000 ($14.400)', 1e6 * M.perReq('opus', 3000, 500, 2000), 14400, 1e-6);
    // Lab 3: rekomendasi (sidecar pohon_keputusan)
    const V = (arr) => ({ pengetahuan: arr[0], tindakan: arr[1], gaya: arr[2], volume: arr[3], latensi: arr[4], data_label: arr[5] }), S = (x) => `${x.utama} | ${x.tambahan.join('; ')} | ${x.modul.join(',')}`;
    eq('lab-pohon-keputusan', 'vektor 1 (umum, …)', S(M.rekomendasi(V(['umum', 'tidak', 'cukup_prompt', 'rendah', 'longgar', 'tidak']))), 'Prompt |  | M27');
    eq('lab-pohon-keputusan', 'vektor 3 (RAG + Agent)', S(M.rekomendasi(V(['pribadi_statis', 'banyak_langkah', 'cukup_prompt', 'sedang', 'longgar', 'tidak']))), 'RAG + Agent |  | M27,M28,M29,M31,M32,M33');
    eq('lab-pohon-keputusan', 'vektor 4 (fine-tuning sebagai tambahan)', S(M.rekomendasi(V(['umum', 'tidak', 'gagal_prompt', 'tinggi', 'ketat', 'ya']))), 'Prompt | fine-tuning model terbuka (LoRA); routing + cache prefiks; model kecil/cache; hindari loop panjang | M22,M23,M27,M38,M39,M45,M46');
    eq('lab-pohon-keputusan', 'vektor 5 (workflow tetap, latensi ketat)', S(M.rekomendasi(V(['umum', 'banyak_langkah', 'gagal_prompt', 'rendah', 'ketat', 'tidak']))), 'Prompt | workflow tetap, bukan agent (latensi ketat); perbaiki prompt + contoh; kumpulkan data dulu (data flywheel); model kecil/cache; hindari loop panjang | M27,M31,M38,M39');
    eq('lab-pohon-keputusan', 'vektor 6 (RAG + tool + routing)', S(M.rekomendasi(V(['pribadi_berubah', 'satu_tool', 'cukup_prompt', 'tinggi', 'longgar', 'ya']))), 'RAG | tool calling (workflow tetap); routing + cache prefiks | M27,M28,M29,M31,M45,M46');
    // Lab kanari (sidecar rilis_bertahap)
    row('lab-ukuran-kanari', 'kanari 5% 0,5% → 1,0% = 1.711', Math.ceil(M.nKanari(0.005, 0.01, 19)), 1711, 0);
    row('lab-ukuran-kanari', 'kanari 1% 0,5% → 1,0% = 1.619', Math.ceil(M.nKanari(0.005, 0.01, 99)), 1619, 0);
    row('lab-ukuran-kanari', 'kanari 5% 1,0% → 1,2% = 17.210', Math.ceil(M.nKanari(0.01, 0.012, 19)), 17210, 0);
    row('lab-ukuran-kanari', 'lengan sama 1 sisi 2,0% → 3,0% = 3.013', Math.ceil(M.nKanari(0.02, 0.03, 1)), 3013, 0);
    // Lab 4: kesiapan (sidecar kesiapan_produksi)
    const k0 = M.kesiapan([]), k8 = M.kesiapan(['M1', 'M2', 'S1', 'S2', 'B1', 'O1', 'O2', 'H1']), kAll = M.kesiapan(ALL_IDS), kNoH1 = M.kesiapan(ALL_IDS.filter((x) => x !== 'H1'));
    eq('lab-kesiapan-produksi', 'kosong: Belum siap, ★ kurang 8', `${k0.status}, ${k0.bintangKurang.length}`, 'Belum siap, 8');
    eq('lab-kesiapan-produksi', '8 ★: Siap kanari, total 32%, kelompok 33,3/40/25/33,3/25', `${k8.status}, ${k8.total}%, ${['mutu', 'keselamatan', 'biaya', 'operasi', 'hukum'].map((g) => k8.kelompok[g].toFixed(1)).join('/')}`, 'Siap kanari, 32%, 33.3/40.0/25.0/33.3/25.0');
    eq('lab-kesiapan-produksi', 'semua 25: Siap rilis bertahap penuh', `${kAll.status}, ${kAll.total}%`, 'Siap rilis bertahap penuh, 100%');
    eq('lab-kesiapan-produksi', 'semua kecuali H1: Belum siap 96%, kurang [H1]', `${kNoH1.status}, ${kNoH1.total}%, [${kNoH1.bintangKurang.join(',')}]`, 'Belum siap, 96%, [H1]');
    // Lab 5: estimator (sidecar estimator_capstone)
    row('lab-perencana-capstone', 'A CPU 1.874.688 × 4·10⁷ @ 52,7 GFLOP/s = 2,37 jam', M.jam(1874688, 4e7, 52.7e9), 2.37, 0.005);
    row('lab-perencana-capstone', 'A GPU 124M × 2,5·10⁹ @ H100 MFU 0,40 = 1,31 jam', M.jam(124439808, 2.5e9, M.flops('h100', 0.4)), 1.31, 0.005);
    row('lab-perencana-capstone', 'sama di A100 MFU 0,40 = 4,15 jam', M.jam(124439808, 2.5e9, M.flops('a100', 0.4)), 4.15, 0.005);
    row('lab-perencana-capstone', 'A CPU 6.901.760 × 3·10⁷ @ 69,9 GFLOP/s = 4,94 jam', M.jam(6901760, 3e7, 69.9e9), 4.94, 0.005);
    row('lab-perencana-capstone', 'B CPU 200 soal = 27,5 menit', M.evalCpuMenit(), 27.5, 0.05);
    row('lab-perencana-capstone', 'biaya H100 batas bawah $5,62', M.jam(124439808, 2.5e9, M.flops('h100', 0.4)) * 4.29, 5.62, 0.005);
    row('lab-perencana-capstone', 'SAE A100 MFU 0,30 = 8,5 menit', (SAE_FLOP / M.flops('a100', 0.3)) / 60, 8.5, 0.05);
    return out;
  };
})();
