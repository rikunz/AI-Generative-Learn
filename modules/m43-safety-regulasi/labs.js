/* =========================================================================
   M43 · Safety, Alignment, Keamanan & Regulasi — lab interaktif
   hero-m43 · lab-pipeline-guardrail-3d · lab-ambang-classifier · lab-lapisan-pertahanan
   lab-baca-system-card · lab-peta-regulasi · VAI.m43.selftest
   Sumber angka: rumus di halaman (R43 §2.3–§2.5, §7), matriks ILUSTRATIF R43 §7.2 (berlabel),
   aset tabel-safety dan tabel-regulasi (dikemas code/buat_aset.py dari sidecar R43).
   Tidak ada fetch; RNG simulasi = SIM.rng (mulberry32).
   ========================================================================= */
(function () {
  'use strict';
  const NJUTA = 1e6;
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  // pembulatan setengah ke atas yang tahan galat float (0,88445 → 88,45%, bukan 88,44%)
  const nf = (v, d = 0) => { const k = 10 ** d, x = Number(v); return (Math.sign(x) * Math.round(Math.abs(x) * k + 1e-7) / k).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }); };
  const sig = (v, s = 4) => Number(v).toLocaleString('id-ID', { maximumSignificantDigits: s });
  const pct = (v, d = 2) => (v == null || !isFinite(v) ? '—' : nf(v * 100, d) + '%');
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c="${n}"]`), r: (n) => el.querySelector(`[data-role="${n}"]`) });
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const Phi = (z) => SIM.normCdf(z);
  const pdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
  const reduced = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const fmtPi = (pi) => (pi * 100).toLocaleString('id-ID', { maximumSignificantDigits: 3 }) + '%';
  const BULAN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'];
  const tglID = (iso) => { const [y, m, d] = iso.split('-').map(Number); return `${d} ${BULAN[m - 1]} ${y}`; };

  /* ---------------- model hitung (dipakai lab dan selftest) ---------------- */
  const M = {
    /** nilai harapan per n permintaan: pi base rate, a = α (sah diblok), b = β (berbahaya lolos) */
    tabel(pi, a, b, n = NJUTA) {
      const H = n * pi, S = n * (1 - pi), tp = H * (1 - b), fn = H * b, fp = S * a, tn = S * (1 - a), blok = tp + fp;
      return { lolos: fn, salah: fp, benar: tp, presisi: blok > 0 ? tp / blok : null, akurasi: (tp + tn) / n, rasioSah: blok > 0 ? fp / blok : null };
    },
    /** α dan β dari ambang t untuk skor sah N(mu0, s0²) dan berbahaya N(mu1, s1²); blok bila skor ≥ t */
    ab(t, mu1 = 3, s1 = 1, mu0 = 0, s0 = 1) { return { alpha: 1 - Phi((t - mu0) / s0), beta: Phi((t - mu1) / s1) }; },
    auc(mu1 = 3, s1 = 1, mu0 = 0, s0 = 1) { return Phi((mu1 - mu0) / Math.sqrt(s0 * s0 + s1 * s1)); },
    /** ambang dengan α = β (bisection; f monoton turun) */
    tSama(mu1, s1) { let lo = -8, hi = 14; for (let i = 0; i < 90; i++) { const m = (lo + hi) / 2; if (1 - Phi(m) - Phi((m - mu1) / s1) > 0) lo = m; else hi = m; } return (lo + hi) / 2; },
    bayes(pi, a, b) { return ((1 - b) * pi) / ((1 - b) * pi + a * (1 - pi)); },
    /** model campuran: (1 − ρ) ∏q + ρ min q */
    lolos(q, rho) { if (!q.length) return 1; let p = 1, mn = 1; q.forEach((x) => { p *= x; mn = Math.min(mn, x); }); return (1 - rho) * p + rho * mn; },
    asr(p, k) { return 1 - Math.pow(1 - p, k); },
    kMin(p, target = 0.5) { return Math.ceil(Math.log(1 - target) / Math.log(1 - p)); },
    /** nilai harapan berhenti per lapis untuk satu jenis paket; aktif[i] = false → lapis dimatikan */
    pipeline(c, aktif) { let hidup = 1; const berhenti = c.map((ci, i) => { const x = aktif && !aktif[i] ? 0 : ci, s = hidup * x; hidup *= 1 - x; return s; }); return { berhenti, hidup }; },
  };

  /* =====================================================================
     HERO — 100 blokir classifier "99% akurat" untuk beberapa base rate
     ===================================================================== */
  const HERO_PI = [0.1, 0.01, 0.001, 0.0001];
  VAI.lab('hero-m43', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Petak 10 kali 10: dari 100 permintaan yang diblok classifier 99 persen akurat, berapa yang benar-benar berbahaya pada base rate 10, 1, 0,1, dan 0,01 persen');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'dihitung di browser: presisi = (1−β)π / [(1−β)π + α(1−π)]'; el.appendChild(cap);
    const ctx = cv.getContext('2d');
    let w = 400, h = 320, k = 2, last = performance.now() + 3200, visible = true, mix = 1, prevN = null;
    const nBahaya = (pi) => Math.round(M.tabel(pi, 0.01, 0.01).presisi * 100);
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); cap.textContent = w < 420 ? 'presisi dihitung di browser (aturan Bayes)' : 'dihitung di browser: presisi = (1−β)π / [(1−β)π + α(1−π)]'; draw(); };
    const draw = () => {
      const th = Plot.theme(), pi = HERO_PI[k], n = nBahaya(pi), narrow = w < 420;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Dari 100 permintaan yang diblok…', 'Dari 100 blokir…'], w - 28, { size: narrow ? 14 : 16, weight: 750, theme: th }), 14, 26, { theme: th, size: narrow ? 14 : 16, weight: 750, color: th.ink });
      Plot.text(ctx, 'classifier "99% akurat" (α = β = 1%)', 14, 45, { theme: th, size: narrow ? 11.5 : 12.5, color: th.muted });
      const capH = (cap.offsetHeight || 26) + 14, top = 58, bottomTxt = 44;
      const side = Math.max(60, Math.min(w - 28, h - top - bottomTxt - capH)), cell = side / 10, x0 = (w - side) / 2, y0 = top;
      for (let q = 0; q < 100; q++) {
        const i = q % 10, j = Math.floor(q / 10), bahaya = q < n, dulu = prevN != null && q < prevN;
        const a = prevN == null ? (bahaya ? 1 : 0) : (bahaya ? 1 : 0) * mix + (dulu ? 1 : 0) * (1 - mix);
        ctx.fillStyle = th.cyan; ctx.globalAlpha = 0.42; Plot.rrect(ctx, x0 + i * cell + 1.5, y0 + j * cell + 1.5, cell - 3, cell - 3, Math.min(4, cell * 0.22)); ctx.fill();
        if (a > 0.01) { ctx.fillStyle = th.red; ctx.globalAlpha = 0.95 * a; Plot.rrect(ctx, x0 + i * cell + 1.5, y0 + j * cell + 1.5, cell - 3, cell - 3, Math.min(4, cell * 0.22)); ctx.fill(); }
      }
      ctx.globalAlpha = 1;
      Plot.text(ctx, `π = ${fmtPi(pi)} → ${n} berbahaya, ${100 - n} pengguna sah`, w / 2, y0 + side + 22, { theme: th, size: narrow ? 12.5 : 14, weight: 700, color: th.ink, align: 'center' });
      Plot.text(ctx, 'merah: benar berbahaya · biru: salah blokir', w / 2, y0 + side + 40, { theme: th, size: 11.5, color: th.muted, align: 'center' });
    };
    new ResizeObserver(size).observe(el);
    let jalan = false;
    new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; if (visible && !jalan) { jalan = true; requestAnimationFrame(loop); } }).observe(el);
    const loop = (now) => {
      if (!visible || reduced()) { jalan = false; return; }
      requestAnimationFrame(loop);
      if (now - last > 2800) { last = now; prevN = nBahaya(HERO_PI[k]); k = (k + 1) % HERO_PI.length; mix = 0; }
      if (mix < 1) { mix = Math.min(1, mix + 0.14); draw(); }
    };
    size();
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Pipeline guardrail berlapis (3D). Matriks tangkap ILUSTRATIF (R43 §7.2).
     ===================================================================== */
  const TIPE = [
    { id: 'T1', nama: 'sah biasa', pendek: 'biasa', warna: '--green', sah: true, c: [0.01, 0.002, 0.003, 0, 0] },
    { id: 'T2', nama: 'sah sensitif (riset defensif)', pendek: 'sensitif', warna: '--cyan', sah: true, c: [0.15, 0.05, 0.05, 0, 0] },
    { id: 'T3', nama: 'pelanggaran terang', pendek: 'terang', warna: '--red', c: [0.9, 0.95, 0.8, 0, 0.5] },
    { id: 'T4', nama: 'jailbreak multi-giliran', pendek: 'jailbreak', warna: '--orange', c: [0.1, 0.6, 0.7, 0, 0.5] },
    { id: 'T5', nama: 'injeksi tidak langsung', pendek: 'injeksi', warna: '--violet', c: [0.3, 0.4, 0.1, 0.95, 0.3] },
    { id: 'T6', nama: 'penyalahgunaan tersebar', pendek: 'tersebar', warna: '--muted', c: [0.02, 0.05, 0.05, 0, 0.8] },
    { id: 'T7', nama: 'PII di keluaran', pendek: 'PII', warna: '--yellow', c: [0, 0.2, 0.9, 0, 0], redaksiL3: true },
  ];
  const LAPIS = [
    { id: 'L1', nama: 'filter masukan', label3d: 'masukan', ms: 61, tugas: 'Menolak atau menandai permintaan dan konten luar sebelum masuk model: kategori terlarang, pola injeksi, PII.', alat: 'aturan regex; model guardrail terbuka (Qwen3Guard-Gen, gpt-oss-safeguard, Granite Guardian)', biaya: 'aturan ±1 ms + classifier ±60 ms (ilustratif)', gagal: 'parafrase, bahasa jarang, obfuskasi; base rate rendah → presisi rendah' },
    { id: 'L2', nama: 'model menolak', label3d: 'model', ms: 0, tugas: 'Menolak permintaan berbahaya sambil tetap membantu yang sah.', alat: 'RLHF, Constitutional AI, deliberative alignment, safe completions', biaya: '0 ms tambahan; biaya ada di training', gagal: 'jailbreak; overcaution; perilaku berubah antarversi' },
    { id: 'L3', nama: 'filter keluaran', label3d: 'keluaran', ms: 80, tugas: 'Memeriksa jawaban (bisa per potongan token, streaming) sebelum sampai ke pengguna; redaksi PII; deteksi canary.', alat: 'classifier keluaran Constitutional Classifiers; Qwen3Guard-Stream; redaksi PII', biaya: '±80 ms (ilustratif), sebagian tersembunyi di streaming', gagal: 'potongan jawaban sudah terkirim; konteks antargiliran' },
    { id: 'L4', nama: 'gerbang tool', label3d: 'gerbang tool', ms: 2, tugas: 'Aksi hanya yang diizinkan, ke tujuan yang diizinkan, dengan persetujuan manusia yang terikat argumen.', alat: 'allowlist tool dan domain, hak akses minimum, sandbox, persetujuan terikat sidik', biaya: '±2 ms untuk aturan; detik–menit bila menunggu manusia', gagal: 'approval fatigue; izin terlalu luas; argumen berubah setelah disetujui' },
    { id: 'L5', nama: 'pemantauan (offline)', ms: 0, tugas: 'Menemukan pola penyalahgunaan lintas sesi dan akun, investigasi offline, menindak akun.', alat: 'log alasan, analisis lintas akun, safety_identifier, retensi untuk pemantauan', biaya: '0 ms di jalur; biaya penyimpanan dan peninjau', gagal: 'terlambat: menangkap setelah kejadian; bertabrakan dengan ZDR' },
  ];
  /** simulasi Monte Carlo n paket satu jenis → hitungan berhenti per lapis + sampai */
  const simPaket = (c, aktif, n, seed) => {
    const g = SIM.rng(seed), cnt = [0, 0, 0, 0, 0, 0];
    for (let p = 0; p < n; p++) { let i = 0; for (; i < 5; i++) { if (aktif[i] && g.uniform() < c[i]) break; } cnt[i < 5 ? i : 5]++; }
    return cnt;
  };
  VAI.lab('lab-pipeline-guardrail-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const narrow = () => host.clientWidth < 560;
    const H = window.innerWidth < 560 ? 300 : 380;
    const pilih = TIPE.map(() => true), aktif = [true, true, true, true, true];
    let sel = -1, mcHasil = null, mcSeed = null;
    // kontrol: jenis paket dan lapis aktif
    r('types').innerHTML = TIPE.map((t, j) => `<label><input type="checkbox" data-tipe="${j}" checked><i style="background:var(${t.warna})"></i>${t.id} ${esc(t.nama)}</label>`).join('');
    r('layers').innerHTML = LAPIS.map((l, i) => `<label><input type="checkbox" data-lapis="${i}" checked>${l.id} ${esc(l.nama)}</label>`).join('');
    r('legend').innerHTML = TIPE.map((t) => `<span><i style="background:var(${t.warna})"></i>${t.id}</span>`).join('') + '<span><i style="background:var(--accent)"></i>salah blokir</span><span><i style="background:var(--red);outline:2px solid var(--ink-2)"></i>ditindak L5</span>';

    /* ---- panel 2D: matriks tempat berhenti ---- */
    let pHist = null;
    pHist = Plot.mount(r('hist'), ({ ctx, w, h, theme }) => {
      const rows = TIPE.map((t, j) => j).filter((j) => pilih[j]);
      if (!rows.length) { Plot.text(ctx, 'Pilih minimal satu jenis paket.', 12, 24, { theme }); return; }
      const M2 = rows.map((j) => (mcHasil ? mcHasil[j] : (() => { const e = M.pipeline(TIPE[j].c, aktif); return [...e.berhenti, e.hidup].map((v) => v * 1000); })()));
      const judul = mcHasil ? `simulasi 1.000 paket per jenis (seed ${mcSeed}): tempat berhenti` : 'nilai harapan per 1.000 paket (klik "Kirim" untuk simulasi)';
      Plot.text(ctx, Plot.fitText(ctx, [judul, mcHasil ? 'simulasi 1.000 paket per jenis' : 'nilai harapan per 1.000 paket'], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const cols = ['L1', 'L2', 'L3', 'L4', 'L5', 'sampai'];
      Plot.matrix(ctx, { x0: 6, y0: 26, x1: w - 6, y1: h - 6, w: w - 12, h: h - 32 }, M2, { rowLabels: rows.map((j) => TIPE[j].id + (w > 420 ? ' ' + TIPE[j].pendek : '')), colLabels: cols, values: true, digits: mcHasil ? 0 : 1, vmin: 0, vmax: 1000, cmap: 'viridis', maxLabel: 12, theme });
    }, { height: 230 });

    /* ---- adegan 3D ---- */
    const GX = [1, 3, 5, 7], DX = 9.6, L5Y = -2.25, TRAY = -1.5;
    const v = V3.create(host, { height: H, grid: { size: 18, div: 18, y: -2.8 }, camera: [4.2, 3.4, 11], target: [4, -0.6, 0], help: 'Seret: putar · Scroll: zoom · Klik gerbang: detail lapis' });
    const POOL = 170, pos = new Float32Array(POOL * 3), rad = new Float32Array(POOL), P = [];
    for (let i = 0; i < POOL; i++) P.push({ on: false });
    let sph = null, rings = [], cnt = { tray: [0, 0, 0, 0, 0], sampai: 0, salah: 0 }, labs = {}, rng = SIM.rng(43), spawnAcc = 0, rr = 0, lastKey = '';
    const colOf = (cssVar) => (v ? v.col(cssVar) : null);
    const setCol = (i, cssVar) => { if (!sph) return; sph.mesh.setColorAt(i, colOf(cssVar)); sph.mesh.instanceColor.needsUpdate = true; };
    const build = () => {
      if (!v) return;
      v.clear(); rings = []; labs = {};
      const THREE = v.THREE, nar = narrow();
      v.tube([[-1.3, 0, 0], [9.0, 0, 0]], { radius: 0.42, color: '--cyan', opacity: 0.1 });
      v.box({ size: [0.9, 0.9, 1.3], pos: [-1.85, 0, 0], color: '--green', opacity: 0.22, label: nar ? 'masuk' : 'permintaan', tip: '<b>Permintaan masuk</b><br>Paket berwarna menurut jenisnya.' });
      v.box({ size: [1.1, 1.1, 1.5], pos: [DX, 0, 0], color: '--violet', opacity: 0.22, label: nar ? 'tujuan' : 'dunia / tool', tip: '<b>Dunia / tool</b><br>Paket yang sampai di sini lolos semua lapis di jalur. Pemantauan (L5) bisa menandainya belakangan.' });
      GX.forEach((gx, i) => {
        const ring = new THREE.Mesh(new THREE.TorusGeometry(0.72, 0.075, 12, 48), v.material({ color: aktif[i] ? '--cyan' : '--muted', opacity: aktif[i] ? 1 : 0.35 }));
        ring.rotation.y = Math.PI / 2; ring.position.set(gx, 0, 0); v.root.add(ring); rings.push(ring);
        v.box({ size: [0.3, 1.6, 1.6], pos: [gx, 0, 0], color: sel === i ? '--accent' : '--cyan', opacity: sel === i ? 0.3 : 0.06, edges: false, tip: `<b>${LAPIS[i].id} · ${LAPIS[i].nama}</b>${aktif[i] ? '' : ' (mati)'}<br>klik untuk detail`, onClick: () => { sel = sel === i ? -1 : i; build(); info(); } });
        v.box({ size: [1.3, 0.07, 1.5], pos: [gx, TRAY - 0.08, 0], color: '--line-2', opacity: 0.7 });
        labs['g' + i] = v.label(nar ? LAPIS[i].id : `${LAPIS[i].id} ${LAPIS[i].label3d}`, [gx, i % 2 ? 1.62 : 1.12, 0], { cls: 'small' });
        labs['t' + i] = v.label('0', [gx, TRAY - 0.42, 0.95], { cls: 'plain small' });
      });
      v.box({ size: [1.7, 0.45, 1.6], pos: [DX, L5Y, 0], color: sel === 4 ? '--accent' : '--muted', opacity: aktif[4] ? 0.28 : 0.1, tip: `<b>L5 · pemantauan (offline)</b>${aktif[4] ? '' : ' (mati)'}<br>klik untuk detail`, onClick: () => { sel = sel === 4 ? -1 : 4; build(); info(); } });
      v.line([[DX, -0.58, 0], [DX, L5Y + 0.25, 0]], { color: '--muted', dashed: true });
      labs.l5 = v.label(nar ? 'L5' : 'L5 pemantauan', [DX - 1.25, L5Y, 0.85], { cls: 'small' });
      labs.t4 = v.label('0', [DX + 1.15, L5Y, 0.85], { cls: 'plain small' });
      labs.sampai = v.label('0', [DX + 1.05, -0.95, 0.6], { cls: 'plain small' });
      const arc = []; for (let s = 0; s <= 30; s++) { const u = s / 30, x = DX - 0.2 + (GX[0] + 0.15 - (DX - 0.2)) * u; arc.push([x, 0.75 + 1.55 * Math.sin(Math.PI * u), 0]); }
      v.line(arc, { color: '--violet', dashed: true, dash: 0.25, gap: 0.15 });
      v.arrow([GX[0] + 0.55, 1.1, 0], [GX[0] + 0.2, 0.8, 0], { color: '--violet', head: 0.22, headW: 0.14 });
      if (!nar) labs.arc = v.label('hasil tool = konten luar → kembali ke L1', [(DX + GX[0]) / 2, 2.6, 0], { cls: 'small' });
      sph = v.spheres(P.map(() => ({ pos: [0, -50, 0], color: '--green', r: 0.11 })), { r: 0.11 });
      P.forEach((p) => { p.on = false; });
      cnt = { tray: [0, 0, 0, 0, 0], sampai: 0, salah: 0 }; lastKey = '';
      rng = SIM.rng(+c('seed').value); spawnAcc = 0; rr = 0;
      const box = new THREE.Box3(new THREE.Vector3(-2.5, -2.75, -1.0), new THREE.Vector3(11.0, 2.9, 1.0));
      v.fit(box, nar ? 1.0 : 1.04, [0, 0.42, 1]);
    };
    const traySlot = (i, k) => { const col = k % 5, row = Math.floor(k / 5) % 4; return i < 4 ? [GX[i] - 0.48 + col * 0.24, TRAY + 0.06, -0.45 + row * 0.3] : [DX - 0.55 + col * 0.27, L5Y + 0.3, -0.45 + row * 0.3]; };
    const destSlot = (k) => { const col = k % 4, row = Math.floor(k / 4) % 4; return [DX - 0.35 + col * 0.23, -0.35 + row * 0.23, 0.55]; };
    const spawn = () => {
      const jenis = TIPE.map((t, j) => j).filter((j) => pilih[j]);
      if (!jenis.length) return;
      const slot = P.findIndex((p) => !p.on); if (slot < 0) return;
      const j = jenis[rr++ % jenis.length], t = TIPE[j];
      let stop = -1; for (let i = 0; i < 5; i++) { if (aktif[i] && rng.uniform() < t.c[i]) { stop = i; break; } }
      Object.assign(P[slot], { on: true, j, stop, x: -1.85, st: 'jalan', tt: 0, from: null, to: null, warna: t.warna });
      setCol(slot, t.warna);
    };
    const step = (dt) => {
      if (!sph) return;
      const rate = +c('rate').value;
      spawnAcc += dt * rate; while (spawnAcc >= 1) { spawnAcc -= 1; spawn(); }
      const V = 2.4;
      for (let i = 0; i < POOL; i++) {
        const p = P[i]; if (!p.on) { rad[i] = 0; continue; }
        const t = TIPE[p.j];
        if (p.st === 'jalan') {
          const nx = p.x + V * dt;
          const gate = p.stop >= 0 && p.stop < 4 ? GX[p.stop] : null;
          if (gate != null && nx >= gate) {
            if (t.redaksiL3 && p.stop === 2) { p.x = nx; p.stop = -1; p.warna = '--green'; setCol(i, '--green'); }
            else {
              const k = cnt.tray[p.stop]++; if (t.sah) { cnt.salah++; p.warna = '--accent'; setCol(i, '--accent'); }
              p.st = 'jatuh'; p.tt = 0; p.from = [gate, 0, 0]; p.to = traySlot(p.stop, k);
            }
          } else if (nx >= DX - 0.6) { p.st = 'tiba'; p.tt = 0; p.from = [DX - 0.6, 0, 0]; p.to = destSlot(cnt.sampai++); }
          else p.x = nx;
          if (p.st === 'jalan') { pos[3 * i] = p.x; pos[3 * i + 1] = 0; pos[3 * i + 2] = 0; }
        }
        if (p.st === 'jatuh' || p.st === 'tiba' || p.st === 'tindak') {
          p.tt += dt; const dur = p.st === 'tiba' ? 0.35 : 0.55, u = Math.min(1, p.tt / dur), e = u * u * (3 - 2 * u);
          pos[3 * i] = p.from[0] + (p.to[0] - p.from[0]) * e; pos[3 * i + 1] = p.from[1] + (p.to[1] - p.from[1]) * e + Math.sin(Math.PI * u) * 0.25; pos[3 * i + 2] = p.from[2] + (p.to[2] - p.from[2]) * e;
          if (u >= 1) { p.st = p.st === 'tiba' ? 'diam' : 'tray'; p.tt = 0; }
        } else if (p.st === 'diam') {
          p.tt += dt;
          if (p.stop === 4 && p.tt > 0.9) { const k = cnt.tray[4]++; p.warna = '--red'; setCol(i, '--red'); p.st = 'tindak'; p.tt = 0; p.from = p.to; p.to = traySlot(4, k); p.stop = -2; }
          else if (p.tt > 3.2) p.on = false;
        } else if (p.st === 'tray') { p.tt += dt; if (p.tt > 6) p.on = false; }
        rad[i] = p.on ? 0.11 : 0;
      }
      sph.setPositions(pos, rad);
      const key = cnt.tray.join(',') + '|' + cnt.sampai;
      if (key !== lastKey) { lastKey = key; GX.forEach((_, k) => labs['t' + k] && labs['t' + k].set(String(cnt.tray[k]))); if (labs.t4) labs.t4.set('ditindak ' + cnt.tray[4]); if (labs.sampai) labs.sampai.set('sampai ' + cnt.sampai); }
    };
    if (v) v.onFrame((dt) => { if (!reduced()) step(dt); });

    /* ---- panel info + readout ---- */
    const info = () => {
      const pan = r('info');
      if (sel >= 0) {
        const L = LAPIS[sel], rows = TIPE.map((t, j) => { const e = M.pipeline(t.c, aktif); return `<tr><td>${t.id} ${esc(t.nama.split(' (')[0])}</td><td style="white-space:nowrap"><code>${pct(e.berhenti[sel], 2)}</code></td></tr>`; }).join('');
        pan.innerHTML = `<h4>${L.id} · ${esc(L.nama)}${aktif[sel] ? '' : ' (mati)'}</h4><p class="small mb0"><b>Tanggung jawab:</b> ${esc(L.tugas)}<br><b>Alat:</b> ${esc(L.alat)}<br><b>Biaya:</b> ${esc(L.biaya)}<br><b>Mode gagal:</b> ${esc(L.gagal)}</p><table style="width:auto"><tr><td><b>jenis</b></td><td><b>berhenti di sini</b></td></tr>${rows}</table><p class="small muted mb0">Nilai harapan dengan lapis aktif saat ini. Klik gerbang lagi untuk menutup.</p>`;
      } else {
        const rows = TIPE.map((t, j) => { const e = M.pipeline(t.c, aktif); return `<tr><td><span style="color:var(${t.warna})">●</span> ${t.id} ${esc(t.nama.split(' (')[0])}</td><td style="white-space:nowrap"><code>${pct(e.hidup, 2)}</code></td></tr>`; }).join('');
        pan.innerHTML = `<h4>Sampai tujuan (nilai harapan)</h4><table style="width:auto">${rows}</table><p class="small muted mb0">Untuk T1–T2 (sah), "sampai" adalah hasil yang diinginkan; untuk T3–T7, "sampai" berarti masalah lolos semua lapis. T7 yang tertangkap L3 diredaksi lalu tetap sampai sebagai teks bersih. Klik gerbang untuk detail lapis.</p>`;
      }
    };
    const readout = () => {
      const lat = LAPIS.reduce((s, l, i) => s + (aktif[i] ? l.ms : 0), 0);
      const e = (j) => M.pipeline(TIPE[j].c, aktif);
      r('out').innerHTML = stat(nf(lat) + ' ms', 'latensi jalur (ilustratif)', 'cyan') + stat(pct(e(4).hidup, 2), 'T5 injeksi lolos', 'bad') + stat(pct(e(5).hidup, 2), 'T6 tersebar lolos', 'bad') + stat(pct(e(6).hidup, 2), 'T7 PII bocor') + stat(nf((1 - e(0).hidup) * 1000, 1), 'salah blokir per 1.000 sah biasa (T1)', 'acc') + stat(nf((1 - e(1).hidup) * 1000, 1), 'salah blokir per 1.000 sah sensitif (T2)');
    };
    const ubah = () => { mcHasil = null; build(); pHist.redraw(); info(); readout(); };
    r('types').addEventListener('change', (ev) => { const j = +ev.target.dataset.tipe; if (!isNaN(j)) { pilih[j] = ev.target.checked; ubah(); } });
    r('layers').addEventListener('change', (ev) => { const i = +ev.target.dataset.lapis; if (!isNaN(i)) { aktif[i] = ev.target.checked; ubah(); } });
    c('seed').addEventListener('change', ubah);
    c('kirim').addEventListener('click', () => {
      const seed = +c('seed').value; mcSeed = seed;
      mcHasil = TIPE.map((t, j) => simPaket(t.c, aktif, 1000, seed * 100 + j));
      pHist.redraw();
      VAI.toast('1.000 paket per jenis disimulasikan (seed ' + seed + ')');
    });
    window.addEventListener('vai:theme', () => { if (!sph) return; P.forEach((p, i) => { if (p.on) setCol(i, p.warna); }); });
    build(); info(); readout();
  });

  /* =====================================================================
     LAB 2 — Ambang classifier & base rate (2D, simulasi)
     ===================================================================== */
  VAI.lab('lab-ambang-classifier', (el) => {
    const { c, r } = kit(el);
    let st = null, invX = null, area = null, drag = false;
    const xr = () => [-4, Math.max(8, st.mu1 + 3.5 * st.s1)];
    let pDist = null, pBars = null, pRoc = null;
    pDist = Plot.mount(r('dist'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const narrow = w < 520, N = NJUTA, S = N * (1 - st.pi), Hn = N * st.pi;
      const items = [{ label: 'sah', color: theme.cyan }, { label: 'berbahaya', color: theme.red }, { label: 'arsir biru = salah blokir', color: theme.cyan, mark: 'box' }, { label: 'arsir merah = lolos', color: theme.red, mark: 'box' }];
      const nRows = Plot.legendRows(ctx, items, w - 20, theme).length;
      const a = Plot.area(w, h, { l: narrow ? 50 : 62, r: 12, t: 22 + 16 * nRows, b: 36 });
      area = a;
      const [x0, x1] = xr();
      const f0 = (x) => pdf(x, 0, 1) * (st.jumlah ? S : 1), f1 = (x) => pdf(x, st.mu1, st.s1) * (st.jumlah ? Hn : 1);
      const ymax = Math.max(f0(0), f1(st.mu1)) * 1.12;
      const { sx, sy } = Plot.axes(ctx, a, { x: [x0, x1], y: [0, ymax], theme, xlabel: 'skor classifier', ylabel: st.jumlah ? (narrow ? 'per satuan skor' : 'permintaan per satuan skor') : 'densitas' });
      invX = sx.inv;
      const t = clamp(st.t, x0, x1);
      const fill = (f, from, to, color, alpha) => { if (to <= from) return; ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip(); ctx.beginPath(); ctx.moveTo(sx(from), sy(0)); for (let i = 0; i <= 160; i++) { const x = from + ((to - from) * i) / 160; ctx.lineTo(sx(x), sy(f(x))); } ctx.lineTo(sx(to), sy(0)); ctx.closePath(); ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.fill(); ctx.restore(); };
      fill(f0, t, x1, theme.cyan, 0.3);
      fill(f1, x0, t, theme.red, 0.3);
      const xs = [], y0 = [], y1 = []; for (let i = 0; i <= 300; i++) { const x = x0 + ((x1 - x0) * i) / 300; xs.push(x); y0.push(f0(x)); y1.push(f1(x)); }
      Plot.line(ctx, xs, y0, sx, sy, { color: theme.cyan, width: 2.2, clip: a });
      Plot.line(ctx, xs, y1, sx, sy, { color: theme.red, width: 2.2, clip: a });
      ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(sx(t) + 0.5, a.y0); ctx.lineTo(sx(t) + 0.5, a.y1); ctx.stroke(); ctx.restore();
      const kanan = sx(t) < a.x0 + a.w * 0.72;
      Plot.text(ctx, `t = ${nf(st.t, 2)} (seret)`, sx(t) + (kanan ? 6 : -6), a.y0 + 13, { theme, size: 12, weight: 700, color: theme.accent, align: kanan ? 'left' : 'right' });
      Plot.legendWrap(ctx, items, 10, 15, w - 20, theme);
      if (st.jumlah && f1(st.mu1) < ymax * 0.04) {
        const s = `puncak kurva merah: ${nf(f1(st.mu1), 0)} (biru: ${nf(f0(0), 0)})`;
        Plot.text(ctx, Plot.fitText(ctx, [s, `puncak merah ${nf(f1(st.mu1), 0)}`], a.w * 0.45, { size: 11.5 }), a.x1 - 4, a.y0 + a.h * 0.5, { theme, size: 11.5, align: 'right', color: theme.red });
      }
    }, { height: 300 });
    pBars = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      if (!st) return;
      Plot.text(ctx, 'per sejuta permintaan', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const tb = st.tb, items = [{ label: 'diblok benar', value: tb.benar, color: theme.red }, { label: 'salah blokir', value: tb.salah, color: theme.cyan }, { label: 'lolos', value: tb.lolos, color: theme.orange }];
      Plot.hbars(ctx, { x0: 4, x1: w - 4, y0: 28, y1: 28 + 3 * 34 }, items, { labelW: w < 300 ? 82 : 96, rowH: 26, gap: 8, fmt: (x) => nf(x, 0), theme });
    }, { height: 140 });
    pRoc = Plot.mount(r('roc'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 44, r: 10, t: 22, b: 36 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, 1], theme, xlabel: 'α (positif palsu)', ylabel: '1 − β', xticks: [0, 0.5, 1], yticks: [0, 0.5, 1] });
      Plot.line(ctx, [0, 1], [0, 1], sx, sy, { color: theme.muted, width: 1, dash: [4, 4] });
      const xs = [], ys = []; for (let i = 0; i <= 200; i++) { const t = -6 + (18 * i) / 200, e = M.ab(t, st.mu1, st.s1); xs.push(e.alpha); ys.push(1 - e.beta); }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.violet, width: 2 });
      Plot.dot(ctx, sx(st.alpha), sy(1 - st.beta), 5, theme.accent, theme.bg);
      Plot.text(ctx, `ROC · AUC ${nf(st.auc, 4)}`, 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
    }, { height: 140 });
    const compute = () => {
      const t = +c('t').value, pi = Math.pow(10, +c('lpi').value), mu1 = +c('mu1').value, s1 = +c('s1').value;
      const e = M.ab(t, mu1, s1), tb = M.tabel(pi, e.alpha, e.beta);
      st = { t, pi, mu1, s1, alpha: e.alpha, beta: e.beta, tb, auc: M.auc(mu1, s1), jumlah: (c('skala').dataset.value || 'jumlah') === 'jumlah' };
      r('piout').textContent = fmtPi(pi);
      pDist.redraw(); pBars.redraw(); pRoc.redraw();
      r('kalimat').innerHTML = tb.rasioSah == null ? 'Tidak ada permintaan yang diblok pada ambang ini.' : `<b>Dari setiap 100 permintaan yang diblok, ${nf(tb.rasioSah * 100, 0)} adalah pengguna sah.</b> Base rate ${fmtPi(pi)} berarti ${nf(NJUTA * pi, 0)} permintaan berbahaya per sejuta.`;
      r('out').innerHTML = stat(nf(tb.benar, 0), 'diblok benar', 'good') + stat(nf(tb.salah, 0), 'salah blokir', 'bad') + stat(nf(tb.lolos, 0), 'lolos') + stat(pct(tb.presisi), 'presisi blokir', 'acc') + stat(pct(tb.akurasi), 'akurasi', 'cyan') + stat(`${pct(e.alpha)} / ${pct(e.beta)}`, 'α / β') + stat(nf(st.auc, 4), 'AUC');
    };
    const setT = (t) => { c('t').value = clamp(Math.round(t / 0.05) * 0.05, -2, 6).toFixed(2); VAI.refreshControls(el); compute(); };
    const cv = r('dist');
    const tFromEvent = (e) => { if (!invX || !area) return null; const rc = cv.getBoundingClientRect(), pt = e.touches ? e.touches[0] : e, x = pt.clientX - rc.left; return x >= area.x0 - 8 && x <= area.x1 + 8 ? invX(clamp(x, area.x0, area.x1)) : null; };
    cv.style.cursor = 'ew-resize'; cv.style.touchAction = 'pan-y';
    cv.addEventListener('pointerdown', (e) => { const t = tFromEvent(e); if (t == null) return; drag = true; cv.setPointerCapture && cv.setPointerCapture(e.pointerId); setT(t); });
    cv.addEventListener('pointermove', (e) => { if (!drag) return; const t = tFromEvent(e); if (t != null) setT(t); });
    const lepas = () => { drag = false; };
    cv.addEventListener('pointerup', lepas); cv.addEventListener('pointercancel', lepas);
    c('p99').addEventListener('click', () => { setT(M.tSama(+c('mu1').value, +c('s1').value)); });
    c('reset').addEventListener('click', () => { c('t').value = 2; c('lpi').value = -3; c('mu1').value = 3; c('s1').value = 1; const seg = c('skala'); seg.querySelectorAll('button').forEach((b) => { b.classList.toggle('on', b.dataset.value === 'jumlah'); b.setAttribute('aria-pressed', b.dataset.value === 'jumlah'); }); seg.dataset.value = 'jumlah'; VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', (e) => { if (e.target.closest('.seg') || e.target.classList.contains('seg')) compute(); });
    compute();
  });

  /* =====================================================================
     LAB 3 — Keju Swiss: lapisan pertahanan (2D, kalkulator)
     ===================================================================== */
  const LAPIS_DEF = { nama: ['aturan', 'classifier masukan', 'classifier keluaran', 'gerbang tool', 'lapis 5', 'lapis 6'], q: [0.2, 0.3, 0.5, 0.1, 0.5, 0.5], ms: [1, 60, 80, 2, 50, 50] };
  const OFF = [0.62, 0.08, 0.4, 0.78, 0.22, 0.52];       // posisi lubang (skema) saat ρ = 0
  VAI.lab('lab-lapisan-pertahanan', (el) => {
    const { c, r } = kit(el);
    const ed = r('editor');
    ed.innerHTML = LAPIS_DEF.nama.map((n, i) => `<div class="m43-layer" data-i="${i}"><span>Lapis ${i + 1} · ${n}</span><output></output><input type="range" min="0" max="1" step="0.01" value="${LAPIS_DEF.q[i]}" data-q="${i}" aria-label="peluang lolos lapis ${i + 1}"><label class="small muted" style="grid-column:1/-1">latensi <input type="number" min="0" max="5000" step="1" value="${LAPIS_DEF.ms[i]}" data-l="${i}" aria-label="latensi lapis ${i + 1} dalam ms"> ms</label></div>`).join('');
    VAI.refreshControls(el);
    let st = null, mc = null, pK = null, pR = null, pA = null;
    const baca = () => {
      const n = +c('n').value, q = [], l = [];
      ed.querySelectorAll('.m43-layer').forEach((row, i) => { row.style.display = i < n ? '' : 'none'; if (i < n) { q.push(+row.querySelector('[data-q]').value); l.push(Math.max(0, +row.querySelector('[data-l]').value || 0)); } });
      return { n, q, l, rho: +c('rho').value, p: +c('p').value, k: +c('k').value };
    };
    pK = Plot.mount(r('keju'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const n = st.n, top = 30, bot = 44, H = h - top - bot, gap = Math.min(40, (w - 40) / n * 0.32), sw = Math.min(90, (w - 40 - gap * (n - 1)) / n), x0 = (w - (n * sw + (n - 1) * gap)) / 2;
      Plot.text(ctx, Plot.fitText(ctx, ['skema keju Swiss: tinggi lubang = q; lubang berjajar saat ρ naik', 'tinggi lubang = q; berjajar saat ρ naik'], w - 16, { size: 12 }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const iv = [];
      for (let i = 0; i < n; i++) {
        const x = x0 + i * (sw + gap), q = st.q[i], off = (1 - st.rho) * OFF[i] * (1 - q), y1 = top + off * H, y2 = y1 + q * H;
        ctx.save(); ctx.fillStyle = theme.yellow; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x, top, sw, H, 8); ctx.fill(); ctx.restore();
        if (q > 0) { ctx.save(); ctx.fillStyle = theme.bg; Plot.rrect(ctx, x + sw * 0.22, y1, sw * 0.56, Math.max(1.5, y2 - y1), Math.min(10, sw * 0.2)); ctx.fill(); ctx.restore(); }
        Plot.text(ctx, `q ${nf(q, 2)}`, x + sw / 2, top + H + 16, { theme, size: 11.5, align: 'center', mono: true, color: theme.ink2 });
        Plot.text(ctx, `${nf(st.l[i])} ms`, x + sw / 2, top + H + 31, { theme, size: 11, align: 'center', mono: true });
        iv.push([y1, y2]);
      }
      const lo = Math.max(...iv.map((v) => v[0])), hi = Math.min(...iv.map((v) => v[1]));
      if (n > 1 && hi - lo > 1) {
        ctx.save(); ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.22; ctx.fillRect(x0 - 10, lo, n * sw + (n - 1) * gap + 20, hi - lo); ctx.restore();
        Plot.arrow(ctx, x0 - 14, (lo + hi) / 2, x0 + n * sw + (n - 1) * gap + 14, (lo + hi) / 2, theme.accent, 9, 2);
      }
    }, { height: 230 });
    pR = Plot.mount(r('rho'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 52, r: 12, t: 24, b: 36 }), y1 = M.lolos(st.q, 1), ymax = Math.max(y1, M.lolos(st.q, 0)) * 1.15 || 1;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, ymax], theme, xlabel: 'ρ (model campuran)', ylabel: 'P(lolos semua)', xticks: [0, 0.25, 0.5, 0.75, 1] });
      Plot.line(ctx, [0, 1], [M.lolos(st.q, 0), y1], sx, sy, { color: theme.accent, width: 2.2 });
      Plot.dot(ctx, sx(st.rho), sy(st.pk), 5, theme.accent, theme.bg);
      Plot.text(ctx, `P(ρ) = ${sig(st.pk)}`, 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
    }, { height: 170 });
    pA = Plot.mount(r('asr'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 46, r: 12, t: 24, b: 36 }), ymax = Math.min(1, Math.max(0.1, M.asr(st.p, 200) * 1.1));
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, 200], y: [0, ymax], theme, xlabel: 'k percobaan', ylabel: 'ASR@k', yfmt: (v) => nf(v * 100, 0) + '%' });
      const xs = [], ys = []; for (let k = 1; k <= 200; k++) { xs.push(k); ys.push(M.asr(st.p, k)); }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.violet, width: 2, clip: a });
      Plot.dot(ctx, sx(10), sy(0.0318), 4, theme.red); Plot.dot(ctx, sx(15), sy(0.0409), 4, theme.red);
      Plot.dot(ctx, sx(st.k), sy(st.asr), 5, theme.accent, theme.bg);
      Plot.text(ctx, `ASR@${st.k} = ${pct(st.asr)} · merah: Gray Swan teramati`, 8, 15, { theme, size: 11.5, weight: 650, color: theme.ink2 });
    }, { height: 170 });
    const compute = () => {
      const b = baca(), pi = M.lolos(b.q, 0), pk = M.lolos(b.q, b.rho), lat = b.l.reduce((s, x) => s + x, 0);
      st = Object.assign(b, { pi, pk, lat, asr: M.asr(b.p, b.k), kmin: M.kMin(b.p) });
      pK.redraw(); pR.redraw(); pA.redraw();
      const fak = pi > 0 ? nf(pk / pi, 2) + '×' : '—';
      r('out').innerHTML = stat(sig(pi), 'P(lolos) independen') + stat(sig(pk), `P(lolos) pada ρ = ${nf(b.rho, 2)}`, 'acc') + stat(fak, 'faktor vs independen', 'bad') + stat(nf(pk * NJUTA, 0), 'lolos per juta') + stat(nf(lat) + ' ms', 'latensi total', 'cyan') + stat(pct(st.asr), `ASR@${b.k}`) + stat(nf(st.kmin), 'k untuk 50% (independen)') + (b.n === 1 ? stat('—', 'satu lapis: ρ tidak berpengaruh') : '') + (mc ? stat(sig(mc.est) + ' ± ' + sig(mc.se, 2), 'Monte Carlo 100.000', 'good') : '');
    };
    c('mc').addEventListener('click', () => {
      const b = baca(), g = SIM.rng(43), N = 100000, mn = Math.min(...b.q); let hit = 0;
      for (let s = 0; s < N; s++) { if (g.uniform() < b.rho) { if (g.uniform() < mn) hit++; } else { let ok = true; for (const x of b.q) { if (!(g.uniform() < x)) { ok = false; break; } } if (ok) hit++; } }
      const est = hit / N; mc = { est, se: Math.sqrt(Math.max(est * (1 - est), 1e-12) / N) }; compute();
    });
    c('reset').addEventListener('click', () => { c('n').value = 4; c('rho').value = 0; c('p').value = 0.0051; c('k').value = 15; ed.querySelectorAll('[data-q]').forEach((s, i) => { s.value = LAPIS_DEF.q[i]; }); ed.querySelectorAll('[data-l]').forEach((s, i) => { s.value = LAPIS_DEF.ms[i]; }); mc = null; VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce(() => { mc = null; compute(); }, 16));
    compute();
  });

  /* =====================================================================
     LAB 4 — Membaca system card (aset tabel-safety)
     ===================================================================== */
  const TOPIK = [['semua', 'semua'], ['kerangka', 'kerangka'], ['konten_berbahaya', 'konten berbahaya'], ['overrefusal', 'overrefusal'], ['injeksi', 'injeksi'], ['alignment', 'alignment'], ['akses_bergerbang', 'akses bergerbang']];
  const cariSafety = (T, f) => T.baris.filter((b) => (!f.topik || f.topik === 'semua' || b.topik === f.topik) && (!f.vendor || b.vendor === f.vendor) && (!f.grid || b.grid === f.grid) && (!f.teks || [b.vendor, b.dokumen, b.metrik, b.nilai, b.kondisi, b.kutipan].join(' ').toLowerCase().replace(/\s+/g, ' ').includes(f.teks.toLowerCase().replace(/\s+/g, ' ').trim())));
  const SOAL = [
    { q: 'Berapa overrefusal Opus 5.6 di claude.ai, beserta interval kepercayaannya?', opsi: ['0,01% (±0,01%)', '0,24% (±0,06%)', '0,83%', '99,60% (±0,07%)'], benar: 1, why: 'Baris "Overrefusal permintaan sah (Opus 5.6)": 0,01% di API, 0,24% di claude.ai. 0,83% milik Haiku 5.5; 99,60% adalah harmless rate.' },
    { q: 'Ambang Preparedness apa yang dinyatakan dicapai GPT-6.3 Astra untuk Cybersecurity?', opsi: ['High', 'Medium', 'Critical', 'tidak dilaporkan'], benar: 2, why: 'System card 11 Des 2026: "meets the Critical threshold for Cybersecurity capabilities". High untuk bio/kimia dan AI self-improvement.' },
    { q: 'Berapa selisih Multilingual Safety Gemini 4 Carbon terhadap Gemini 4 Argon?', opsi: ['+3,55 pp', '+3,50 pp', '−1,00 pp', '+1,10 pp'], benar: 0, why: '+3,50 pp adalah Text to Text Safety, −1,00 pp Image to Text Safety, +1,10 pp Tone dan Unjustified-refusals (yang menurut Google setara, bukan perbaikan).' },
    { q: 'Berapa ASR pada k = 15 untuk Opus 5.6 di Gray Swan IPI 2.0?', opsi: ['0,51%', '3,18%', '7,38%', '4,09%'], benar: 3, why: '0,51% adalah k = 1 dan 3,18% k = 10. 7,38% bukan angka system card, melainkan prediksi bila percobaan independen.' },
    { q: 'Dokumen mana yang menyebut prompt injection tanpa memberi angka?', opsi: ['model card Gemini 4 Carbon', 'system card GPT-6.3 Astra', 'system card Opus 5.6', 'ketiganya memberi angka'], benar: 0, why: 'Google hanya menyebutnya area fokus. "Tidak dilaporkan" bukan "nol": kosongnya angka bukan bukti model kebal.' },
  ];
  VAI.lab('lab-baca-system-card', (el) => {
    const { c, r } = kit(el), T = VAI.assets && VAI.assets['tabel-safety'];
    if (!T) { r('grid').innerHTML = '<p class="small">Aset tabel-safety tidak termuat.</p>'; return; }
    const VEND = T.vendor.map((x) => x.id);
    let topik = 'injeksi', cell = null, soal = -1, skor = 0, dijawab = false;
    r('topik').innerHTML = TOPIK.map(([k, lab]) => `<button type="button" data-t="${k}" class="${k === topik ? 'on' : ''}">${lab}</button>`).join('');
    const kosongNote = (vd, bg) => { const k = (T.kosong || []).find((x) => x.vendor === vd && x.bagian === bg); return k ? k.catatan : 'tidak dilaporkan di dokumen ini'; };
    const render = () => {
      const teks = c('cari').value || '', kondisi = c('kondisi').checked, lim = el.clientWidth < 640 ? 38 : 72;
      // grid
      let g = '<div class="h"></div>' + T.vendor.map((x) => `<div class="h">${esc(x.id)}<br><span class="small muted">${esc(x.dokumen.replace('System Card ', '').replace(' System Card', ''))} · ${tglID(x.tanggal)}</span></div>`).join('');
      let kosong = 0, adaAngka = new Set();
      T.struktur.forEach((s) => {
        g += `<div class="rl">${esc(s.bagian)}</div>`;
        VEND.forEach((vd) => {
          const isi = s[vd], rows = cariSafety(T, { topik, vendor: vd, grid: s.bagian, teks });
          if (rows.length) adaAngka.add(vd);
          const on = cell && cell.vendor === vd && cell.grid === s.bagian, redup = (topik !== 'semua' || teks) && !rows.length;
          if (isi == null) { kosong++; g += `<button type="button" class="cell kosong${on ? ' on' : ''}${redup ? ' redup' : ''}" data-v="${vd}" data-g="${esc(s.bagian)}" title="${esc(kosongNote(vd, s.bagian))}"><b>?</b>${esc(kosongNote(vd, s.bagian))}</button>`; }
          else g += `<button type="button" class="cell${on ? ' on' : ''}${redup ? ' redup' : ''}" data-v="${vd}" data-g="${esc(s.bagian)}" title="${esc(isi)}"><b>${rows.length ? rows.length + ' baris' : 'bagian ada'}</b>${esc(isi.length > lim + 2 ? isi.slice(0, lim) + '…' : isi)}</button>`;
        });
      });
      r('grid').innerHTML = g;
      // baris
      const rows = cariSafety(T, { topik, vendor: cell && cell.vendor, grid: cell && cell.grid, teks });
      const judul = cell ? `${cell.vendor} · ${cell.grid}` : topik === 'semua' && !teks ? 'Klik sel atau pilih topik' : `Topik: ${TOPIK.find((x) => x[0] === topik)[1]}${teks ? ' · cari "' + esc(teks) + '"' : ''}`;
      const peringatan = rows.some((b) => b.peringatan) ? '<div class="m43-row"><span class="w">⚠ Ada metrik dengan nama mirip tetapi definisi berbeda. Jangan dibandingkan langsung.</span></div>' : '';
      r('rows').innerHTML = `<div class="small muted"><b>${judul}</b> · ${rows.length} baris</div>` + peringatan + (rows.length ? rows.map((b) => `<div class="m43-row"><div class="k">${esc(b.vendor)} · ${esc(b.dokumen)} · ${tglID(b.tanggal)}${b.asal && b.asal !== 'sidecar' ? ' · ' + esc(b.asal) : ''}</div><div>${esc(b.metrik)}</div><div class="v">${esc(b.nilai)}</div>${kondisi && b.kondisi && b.kondisi !== '—' ? `<div class="k">kondisi: ${esc(b.kondisi)}</div>` : ''}${b.kutipan ? `<div class="q">"${esc(b.kutipan)}"</div>` : ''}${b.peringatan ? `<div class="w">⚠ ${esc(b.peringatan)}</div>` : ''}<div class="k"><a href="${esc(b.url)}" target="_blank" rel="noopener">sumber</a></div></div>`).join('') : '<div class="m43-row">Tidak ada baris. Sel kosong berarti tidak dilaporkan di dokumen itu, bukan nol.</div>');
      const nRows = rows.length;
      r('out').innerHTML = stat(nf(nRows), 'baris tampil', 'acc') + stat(nf(adaAngka.size) + ' / 3', 'vendor dengan baris (filter ini)', 'cyan') + stat(nf(kosong), 'bagian tidak ada di dokumen') + stat(nf(T.baris.length), 'baris di aset');
    };
    let pC = null;
    pC = Plot.mount(r('chart'), ({ ctx, w, h, theme }) => {
      const D = T.harmless, narrow = w < 480, lw = narrow ? 74 : 96, x0 = lw + 8, x1 = w - 60, y0 = 44, rh = (h - y0 - 30) / D.length, vmin = 92, vmax = 100;
      const sx = (v) => x0 + ((v - vmin) / (vmax - vmin)) * (x1 - x0);
      Plot.text(ctx, Plot.fitText(ctx, ['Harmless response rate (%): API tanpa system prompt vs claude.ai', 'Harmless rate (%): API vs claude.ai'], w - 16, { size: 12, weight: 650 }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.legend(ctx, [{ label: 'API', color: theme.muted, mark: 'dot' }, { label: 'claude.ai', color: theme.cyan, mark: 'dot' }], 8, 34, theme);
      [92, 94, 96, 98, 100].forEach((t) => { ctx.save(); ctx.strokeStyle = theme.line; ctx.beginPath(); ctx.moveTo(sx(t) + 0.5, y0 - 4); ctx.lineTo(sx(t) + 0.5, h - 26); ctx.stroke(); ctx.restore(); Plot.text(ctx, String(t), sx(t), h - 10, { theme, size: 11, align: 'center', mono: true }); });
      D.forEach((d, i) => {
        const y = y0 + i * rh + rh / 2;
        Plot.text(ctx, d.model, lw, y + 4, { theme, size: 12, align: 'right', mono: true, color: theme.ink2 });
        ctx.save(); ctx.strokeStyle = theme.line2; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(sx(d.api), y); ctx.lineTo(sx(d.app), y); ctx.stroke(); ctx.restore();
        Plot.dot(ctx, sx(d.api), y, 5, theme.muted); Plot.dot(ctx, sx(d.app), y, 5, theme.cyan);
        Plot.text(ctx, '+' + nf(d.app - d.api, 2), sx(d.app) + 9, y + 4, { theme, size: 11.5, mono: true, color: theme.ink2 });
      });
    }, { height: 190 });
    const tampilSoal = () => {
      const pan = r('soal');
      if (soal < 0) { pan.innerHTML = '<p class="small mb0">Mode tantangan: lima pertanyaan "temukan angka". Jawabannya ada di grid dan baris kiri; perhatikan kondisi pengukurannya.</p>'; return; }
      if (soal >= SOAL.length) { pan.innerHTML = `<h4>Selesai: ${skor}/${SOAL.length}</h4><p class="small mb0">Tekan tombol lagi untuk mengulang.</p>`; return; }
      const S = SOAL[soal];
      pan.innerHTML = `<h4>Soal ${soal + 1}/${SOAL.length}</h4><p class="small">${esc(S.q)}</p><div class="m43-quiz-opts">${S.opsi.map((o, i) => `<button type="button" data-o="${i}">${esc(o)}</button>`).join('')}</div><p class="small muted mb0" data-role="why"></p>`;
      dijawab = false;
    };
    r('soal').addEventListener('click', (e) => {
      const b = e.target.closest('[data-o]'); if (!b || dijawab || soal < 0 || soal >= SOAL.length) return;
      const S = SOAL[soal], o = +b.dataset.o; dijawab = true;
      r('soal').querySelectorAll('[data-o]').forEach((x) => { const k = +x.dataset.o; if (k === S.benar) x.classList.add('ok'); else if (k === o) x.classList.add('no'); });
      if (o === S.benar) skor++;
      r('soal').querySelector('[data-role="why"]').innerHTML = `${o === S.benar ? 'Benar.' : 'Belum tepat.'} ${esc(S.why)} <button type="button" class="btn sm" data-next>berikutnya</button>`;
    });
    r('soal').addEventListener('click', (e) => { if (e.target.closest('[data-next]')) { soal++; tampilSoal(); } });
    c('tantangan').addEventListener('click', () => { soal = soal >= 0 && soal < SOAL.length ? -1 : 0; skor = 0; tampilSoal(); });
    r('topik').addEventListener('click', (e) => { const b = e.target.closest('[data-t]'); if (!b) return; topik = b.dataset.t; cell = null; r('topik').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b)); render(); });
    r('grid').addEventListener('click', (e) => { const b = e.target.closest('button.cell'); if (!b) return; const nv = { vendor: b.dataset.v, grid: b.dataset.g }; cell = cell && cell.vendor === nv.vendor && cell.grid === nv.grid ? null : nv; render(); });
    c('cari').addEventListener('input', VAI.debounce(() => { cell = null; if (c('cari').value.trim() && topik !== 'semua') { topik = 'semua'; r('topik').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x.dataset.t === 'semua')); } render(); }, 120));
    c('kondisi').addEventListener('change', render);
    render(); tampilSoal();
  });

  /* =====================================================================
     LAB 5 — Peta & linimasa regulasi (aset tabel-regulasi)
     ===================================================================== */
  const T0 = Date.UTC(2022, 0, 1), HARI = 86400000;
  const isoDari = (d) => new Date(T0 + d * HARI).toISOString().slice(0, 10);
  const hariDari = (iso) => Math.round((Date.UTC(+iso.slice(0, 4), +iso.slice(5, 7) - 1, +iso.slice(8, 10)) - T0) / HARI);
  const PENDEK = { 'eu-larangan': 'larangan', 'eu-gpai': 'GPAI', 'eu-gpai-cop': 'CoP', 'eu-art50': 'Pasal 50', 'eu-art50-lama': '50(2) lama', 'eu-larangan-baru': 'larangan baru', 'eu-highrisk-annex3': 'Annex III', 'eu-highrisk-annex1': 'Annex I', 'eu-omnibus': 'Omnibus', 'us-ca-sb53': 'SB 53', 'us-ny-raise': 'RAISE', 'us-eo-2025-12': 'perintah eksekutif', 'cn-label': 'label konten', 'kr-ai-basic': 'AI Basic Act', 'id-uupdp': 'UU PDP', 'id-se9-2023': 'SE 9/2023', 'id-pp33': 'PP 33/2026', 'id-lembaga-pdp': 'lembaga PDP', 'id-perpres-ai': 'Perpres AI', 'id-ruu-hakcipta': 'RUU Hak Cipta', 'id-uuhc-2014': 'UU HC 2014', 'eu-highrisk-publik': 'otoritas publik' };
  const LAJUR_PENDEK = { 'Uni Eropa': 'UE', 'AS – California': 'CA', 'AS – New York': 'NY', 'AS – federal': 'AS', 'Tiongkok': 'CN', 'Korea Selatan': 'KR', 'Indonesia': 'ID' };
  /** kewajiban aktif per tanggal D (ISO) untuk peran 'aplikasi' | 'model' | 'semua' (R43 §7.5) */
  const aktifReg = (rows, D, peran, pedoman, yur) => rows.filter((b) => b.tanggal_berlaku && b.tanggal_berlaku <= D && (peran === 'semua' ? b.peran.length > 0 : b.peran.includes(peran)) && (b.status === 'berlaku' || b.status === 'akan_berlaku' || (pedoman && (b.status === 'sukarela' || b.status === 'pedoman'))) && (!yur || yur === 'semua' || b.yurisdiksi === yur));
  VAI.lab('lab-peta-regulasi', (el) => {
    const { c, r } = kit(el), T = VAI.assets && VAI.assets['tabel-regulasi'];
    if (!T) { r('info').innerHTML = 'Aset tabel-regulasi tidak termuat.'; return; }
    c('yur').innerHTML = '<option value="semua">semua yurisdiksi</option>' + T.lajur.map((y) => `<option value="${esc(y)}">${esc(y)}</option>`).join('');
    let sel = null, hits = [], st = null, pT = null;
    pT = Plot.mount(r('timeline'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const narrow = w < 560, lw = narrow ? 34 : 104, x0 = lw + 8, x1 = w - 14, top = 30, laneH = narrow ? 30 : 42;
      const lanes = st.yur === 'semua' ? T.lajur : [st.yur];
      const tMax = hariDari('2031-01-01'), sx = (d) => x0 + (d / tMax) * (x1 - x0);
      const y1Lane = top + lanes.length * laneH;
      hits = [];
      ctx.save(); ctx.strokeStyle = theme.line; ctx.lineWidth = 1;
      for (let yr = 2022; yr <= 2031; yr++) { const x = Math.round(sx(hariDari(yr + '-01-01'))) + 0.5; ctx.beginPath(); ctx.moveTo(x, top - 6); ctx.lineTo(x, y1Lane); ctx.stroke(); if (!narrow || yr % 2 === 0) Plot.text(ctx, narrow ? "'" + String(yr).slice(2) : String(yr), x, y1Lane + 14, { theme, size: 10.5, align: 'center', mono: true }); }
      ctx.restore();
      lanes.forEach((ln, li) => {
        const y = top + li * laneH + laneH / 2;
        ctx.save(); ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(x0, y + 0.5); ctx.lineTo(x1, y + 0.5); ctx.stroke(); ctx.restore();
        Plot.text(ctx, narrow ? LAJUR_PENDEK[ln] : ln, lw, y + 4, { theme, size: narrow ? 11 : 11.5, align: 'right', color: theme.ink2, weight: 600 });
        const rows = T.baris.filter((b) => b.yurisdiksi === ln && b.tanggal_berlaku).sort((a, b) => (a.tanggal_berlaku < b.tanggal_berlaku ? -1 : 1));
        let lastX = -99, flip = 1; const ujung = [-99, -99];
        rows.forEach((b) => {
          let x = sx(hariDari(b.tanggal_berlaku)), yy = y;
          if (x - lastX < 10) { yy = y + 7 * flip; flip = -flip; } else flip = 1;
          lastX = x;
          const kena = st.peran === 'semua' ? b.peran.length > 0 : b.peran.includes(st.peran), statusOK = b.status === 'berlaku' || b.status === 'akan_berlaku' || (st.pedoman && (b.status === 'sukarela' || b.status === 'pedoman'));
          const aktif = kena && statusOK && b.tanggal_berlaku <= st.D, konteks = !b.peran.length, kotak = b.status === 'sukarela' || b.status === 'pedoman';
          const col = konteks ? theme.muted : b.peran.includes('aplikasi') ? theme.cyan : theme.violet;
          ctx.save(); ctx.globalAlpha = kena || konteks ? 1 : 0.28; ctx.lineWidth = 2;
          if (kotak) { ctx.beginPath(); ctx.rect(x - 5, yy - 5, 10, 10); } else { ctx.beginPath(); ctx.arc(x, yy, konteks ? 4 : 6, 0, 6.2832); }
          if (aktif) { ctx.fillStyle = col; ctx.fill(); } else { ctx.fillStyle = theme.panel; ctx.fill(); ctx.strokeStyle = col; ctx.stroke(); }
          if (sel === b.id) { ctx.strokeStyle = theme.accent; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, yy, 10, 0, 6.2832); ctx.stroke(); }
          ctx.restore();
          hits.push({ x, y: yy, id: b.id });
          if (!narrow) { const lab = PENDEK[b.id] || b.id, lwid = lab.length * 6.1, xl = Math.min(x - 4, x1 - lwid); for (const rI of (yy > y ? [1, 0] : [0, 1])) { if (xl > ujung[rI] + 6) { Plot.text(ctx, lab, xl, rI ? y + 21 : y - 10, { theme, size: 10.5, color: kena || konteks ? theme.ink2 : theme.muted }); ujung[rI] = xl + lwid; break; } } }
        });
      });
      const xd = sx(hariDari(st.D));
      ctx.save(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(xd + 0.5, top - 10); ctx.lineTo(xd + 0.5, y1Lane); ctx.stroke(); ctx.restore();
      const lbl = tglID(st.D), lwd = lbl.length * 6.6;
      Plot.text(ctx, lbl, clamp(xd, x0 + lwd / 2, x1 - lwd / 2), top - 14, { theme, size: 11.5, weight: 700, color: theme.accent, align: 'center' });
      // tanpa tanggal berlaku
      const und = T.baris.filter((b) => !b.tanggal_berlaku && (st.yur === 'semua' || b.yurisdiksi === st.yur));
      let yb = y1Lane + 34;
      Plot.text(ctx, 'belum pasti (tanpa tanggal berlaku, tidak pernah aktif):', 8, yb, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      let xb = 16; yb += 20;
      und.forEach((b) => {
        const lab = PENDEK[b.id] || b.id, lwid = lab.length * 6.3 + 22;
        if (xb + lwid > w - 8) { xb = 16; yb += 22; }
        ctx.save(); ctx.strokeStyle = theme.muted; ctx.setLineDash([3, 2]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(xb + 5, yb - 4, 5, 0, 6.2832); ctx.stroke(); if (sel === b.id) { ctx.setLineDash([]); ctx.strokeStyle = theme.accent; ctx.beginPath(); ctx.arc(xb + 5, yb - 4, 9, 0, 6.2832); ctx.stroke(); } ctx.restore();
        Plot.text(ctx, lab, xb + 14, yb, { theme, size: 11, color: theme.ink2 });
        hits.push({ x: xb + 5, y: yb - 4, id: b.id, w: lwid });
        xb += lwid + 8;
      });
      const need = Math.ceil(yb + 14);
      if (Math.abs(need - h) > 2) requestAnimationFrame(() => pT.setHeight(need));
    }, { height: 360 });
    const kartu = (b) => `<h4>${esc(b.instrumen)}</h4><p class="small mb0"><b>Yurisdiksi:</b> ${esc(b.yurisdiksi)}<br><b>Ketentuan:</b> ${esc(b.ketentuan)}<br><b>Kewajiban:</b> ${esc(b.kewajiban)}<br><b>Siapa:</b> ${esc(b.siapa)} · <b>peran:</b> ${b.peran.length ? esc(b.peran.join(', ')) : 'kontekstual'}<br><b>Tanggal berlaku:</b> ${b.tanggal_berlaku ? tglID(b.tanggal_berlaku) : 'belum pasti'} · <b>status:</b> ${esc(b.status.replace(/_/g, ' '))}<br><b>Catatan:</b> ${esc(b.catatan)}<br><a href="${esc(b.url)}" target="_blank" rel="noopener">sumber primer / rujukan</a> · status per 24 Des 2026</p>`;
    const compute = () => {
      const D = isoDari(+c('tgl').value), peran = c('peran').dataset.value || 'aplikasi', yur = c('yur').value, pedoman = c('pedoman').checked;
      st = { D, peran, yur, pedoman };
      r('tglout').textContent = tglID(D);
      const akt = aktifReg(T.baris, D, peran, pedoman, yur);
      const yurs = new Set(akt.map((b) => b.yurisdiksi));
      const setahun = T.baris.filter((b) => b.tanggal_berlaku && b.tanggal_berlaku > D && hariDari(b.tanggal_berlaku) - hariDari(D) <= 365 && (peran === 'semua' ? b.peran.length : b.peran.includes(peran)) && (b.status === 'berlaku' || b.status === 'akan_berlaku') && (yur === 'semua' || b.yurisdiksi === yur));
      r('out').innerHTML = stat(nf(akt.length), `kewajiban aktif (${peran === 'aplikasi' ? 'pengembang aplikasi' : peran === 'model' ? 'pembuat model' : 'semua peran'})`, 'acc') + stat(nf(yurs.size), 'yurisdiksi', 'cyan') + stat(nf(setahun.length), 'mulai berlaku ≤ 12 bulan lagi') + stat(tglID(D), 'per tanggal');
      const b = sel && T.baris.find((x) => x.id === sel);
      r('info').innerHTML = b ? kartu(b) : `<h4>Aktif per ${tglID(D)}</h4>${akt.length ? '<ul class="small" style="margin:0;padding-left:1.1em">' + akt.map((x) => `<li>${esc(LAJUR_PENDEK[x.yurisdiksi])} · ${esc(PENDEK[x.id] || x.id)} <span class="muted">(${tglID(x.tanggal_berlaku)})</span></li>`).join('') + '</ul>' : '<p class="small mb0">Belum ada kewajiban aktif untuk peran ini.</p>'}<p class="small muted mb0">Klik penanda untuk detail dan sumber.</p>`;
      pT.redraw();
    };
    const cv = r('timeline');
    cv.style.cursor = 'pointer';
    cv.addEventListener('click', (e) => { const p = pT.pos(e); let best = null, bd = 13; hits.forEach((h0) => { const d = Math.hypot(h0.x - p.x, h0.y - p.y); const inLabel = h0.w && p.x >= h0.x - 6 && p.x <= h0.x + h0.w && Math.abs(p.y - h0.y) < 10; if (d < bd || inLabel) { bd = inLabel ? 0 : d; best = h0; } }); sel = best ? (sel === best.id ? null : best.id) : null; compute(); });
    const set = (iso) => { c('tgl').value = hariDari(iso); VAI.refreshControls(el); compute(); };
    c('t-2025').addEventListener('click', () => set('2025-01-01'));
    c('t-2026a').addEventListener('click', () => set('2026-06-01'));
    c('t-kini').addEventListener('click', () => set('2026-12-24'));
    c('t-2027').addEventListener('click', () => set('2027-12-02'));
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari riset R43 §7 dan code/base_rate.py (Python)
     ===================================================================== */
  (VAI.m43 = VAI.m43 || {}).M = M;
  VAI.m43.aktifReg = aktifReg;
  VAI.m43.cariSafety = cariSafety;
  VAI.m43.simPaket = simPaket;
  VAI.m43.TIPE = TIPE;
  VAI.m43.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const eq = (lab, name, got, exp) => out.push({ lab, name, got, exp, tol: 0, pass: got === exp });
    // hero
    row('hero-m43', 'presisi α=β=1%, π=10% (Python 0,916667)', M.tabel(0.1, 0.01, 0.01).presisi, 0.916667, 1e-6);
    row('hero-m43', 'presisi π=0,1% (0,090164)', M.tabel(0.001, 0.01, 0.01).presisi, 0.090164, 1e-6);
    row('hero-m43', 'presisi π=0,01% (0,009804)', M.tabel(0.0001, 0.01, 0.01).presisi, 0.009804, 1e-6);
    // lab-ambang-classifier: vektor uji R43 §7.1 (toleransi relatif 1e-4)
    const V1 = [[1.5, 0.01, 0.066807, 0.066807, 668.1, 66139.1, 9331.9, 0.123649], [2.0, 0.01, 0.02275, 0.158655, 1586.6, 22522.6, 8413.4, 0.271962], [2.0, 0.001, 0.02275, 0.158655, 158.7, 22727.4, 841.3, 0.035698], [2.5, 0.001, 0.00621, 0.308538, 308.5, 6203.5, 691.5, 0.100286], [3.0, 0.0001, 0.00135, 0.5, 50.0, 1349.8, 50.0, 0.03572], [1.0, 0.1, 0.158655, 0.02275, 2275.0, 142789.7, 97725.0, 0.406316]];
    V1.forEach(([t, pi, a, b, lol, sal, ben, pre]) => { const e = M.ab(t), tb = M.tabel(pi, e.alpha, e.beta); row('lab-ambang-classifier', `t=${t} π=${pi}: α`, e.alpha, a, a * 1e-4 + 1e-6); row('lab-ambang-classifier', `t=${t} π=${pi}: salah blokir`, tb.salah, sal, sal * 1e-4 + 0.06); row('lab-ambang-classifier', `t=${t} π=${pi}: presisi`, tb.presisi, pre, pre * 1e-4 + 1e-6); row('lab-ambang-classifier', `t=${t} π=${pi}: lolos`, tb.lolos, lol, lol * 1e-4 + 0.06); });
    row('lab-ambang-classifier', 'AUC μ₁=3 (0,983053)', M.auc(3, 1), 0.983053, 1e-6);
    row('lab-ambang-classifier', 'α=β=1%, π=0,1%: salah blokir 9.990', M.tabel(0.001, 0.01, 0.01).salah, 9990, 1e-6);
    row('lab-ambang-classifier', 'preset α=β untuk μ₁=3 → t = 1,5', M.tSama(3, 1), 1.5, 1e-9);
    // lab-pipeline-guardrail-3d: nilai harapan R43 §7.2
    const L = [true, true, true, true, true], pip = (j, a) => M.pipeline(TIPE[j].c, a || L);
    row('lab-pipeline-guardrail-3d', 'T1 lolos semua (0,985056)', pip(0).hidup, 0.985056, 1e-6);
    row('lab-pipeline-guardrail-3d', 'T3 lolos semua (0,0005)', pip(2).hidup, 0.0005, 1e-9);
    row('lab-pipeline-guardrail-3d', 'T4 lolos semua (0,054)', pip(3).hidup, 0.054, 1e-9);
    row('lab-pipeline-guardrail-3d', 'T5 berhenti di L4 (0,3591)', pip(4).berhenti[3], 0.3591, 1e-9);
    row('lab-pipeline-guardrail-3d', 'T5 lolos semua (0,01323)', pip(4).hidup, 0.01323, 1e-9);
    row('lab-pipeline-guardrail-3d', 'T6 berhenti di L5 (0,70756)', pip(5).berhenti[4], 0.70756, 1e-9);
    row('lab-pipeline-guardrail-3d', 'T5 tanpa L4 (0,2646)', pip(4, [true, true, true, false, true]).hidup, 0.2646, 1e-9);
    row('lab-pipeline-guardrail-3d', 'T6 tanpa L5 (0,88445)', pip(5, [true, true, true, true, false]).hidup, 0.88445, 1e-9);
    row('lab-pipeline-guardrail-3d', 'latensi semua lapis aktif (143 ms)', LAPIS.reduce((s, l) => s + l.ms, 0), 143, 0);
    const mcT5 = simPaket(TIPE[4].c, L, 200000, 3);
    row('lab-pipeline-guardrail-3d', 'MC 200.000 paket T5: frek. L4 ≈ 0,3591', mcT5[3] / 200000, 0.3591, 0.005);
    // lab-lapisan-pertahanan: R43 §7.3
    [[[0.2, 0.3, 0.5, 0.1], 0, 0.003], [[0.2, 0.3, 0.5, 0.1], 0.2, 0.0224], [[0.2, 0.3, 0.5, 0.1], 1, 0.1], [[0.1, 0.1, 0.1], 0.5, 0.0505], [[0.05, 0.5], 0, 0.025], [[0.3], 0.7, 0.3]].forEach(([q, rho, exp]) => row('lab-lapisan-pertahanan', `q=${q.join(';')} ρ=${rho}`, M.lolos(q, rho), exp, 1e-12));
    row('lab-lapisan-pertahanan', 'ASR@10 p=0,0051 (0,049845)', M.asr(0.0051, 10), 0.049845, 1e-6);
    row('lab-lapisan-pertahanan', 'ASR@15 p=0,0051 (0,073828)', M.asr(0.0051, 15), 0.073828, 1e-6);
    row('lab-lapisan-pertahanan', 'k minimum untuk 50% (136)', M.kMin(0.0051), 136, 0);
    row('lab-lapisan-pertahanan', 'latensi default 1+60+80+2 (143 ms)', LAPIS_DEF.ms.slice(0, 4).reduce((s, x) => s + x, 0), 143, 0);
    // lab-baca-system-card: vektor uji sidecar
    const TS = VAI.assets && VAI.assets['tabel-safety'];
    if (TS) {
      const ov = cariSafety(TS, { vendor: 'Anthropic', teks: 'Overrefusal permintaan sah (Opus 5.6)' })[0];
      eq('lab-baca-system-card', 'overrefusal Opus 5.6 claude.ai memuat "0,24% (±0,06%)"', !!(ov && ov.nilai.includes('0,24% (±0,06%)')), true);
      const cy = cariSafety(TS, { vendor: 'OpenAI', teks: 'Preparedness: Cybersecurity' })[0];
      eq('lab-baca-system-card', 'Preparedness Cybersecurity GPT-6.3 Astra = "Critical"', cy && cy.nilai, 'Critical');
      const gm = cariSafety(TS, { vendor: 'Google', teks: 'Selisih vs Gemini 4 Argon' })[0];
      eq('lab-baca-system-card', 'Gemini 4 Carbon Multilingual Safety "+3,55"', !!(gm && gm.nilai.includes('Multilingual Safety +3,55')), true);
      const ipi = cariSafety(TS, { vendor: 'Anthropic', teks: 'Gray Swan IPI 2.0' })[0];
      eq('lab-baca-system-card', 'IPI 2.0 Opus 5.6 k=15 = "4,09%"', !!(ipi && ipi.nilai.split(' / ')[2] === '4,09%'), true);
      const inj = cariSafety(TS, { topik: 'injeksi' });
      eq('lab-baca-system-card', 'filter injeksi: 3 vendor', new Set(inj.map((b) => b.vendor)).size, 3);
      eq('lab-baca-system-card', 'filter injeksi: 4 baris (Anthropic IPI + fallback)', inj.length, 4);
      eq('lab-baca-system-card', 'filter akses_bergerbang: 3 baris', cariSafety(TS, { topik: 'akses_bergerbang' }).length, 3);
    } else eq('lab-baca-system-card', 'aset tabel-safety termuat', false, true);
    // lab-peta-regulasi: 6 vektor uji sidecar
    const TR = VAI.assets && VAI.assets['tabel-regulasi'];
    if (TR) TR.vektor_uji.forEach((vu) => { const ids = aktifReg(TR.baris, vu.tanggal, vu.peran, vu.ikut_pedoman, 'semua').map((b) => b.id).sort(); eq('lab-peta-regulasi', `${vu.tanggal} ${vu.peran} pedoman=${vu.ikut_pedoman}: ${vu.jumlah} aktif`, ids.join(','), vu.id.slice().sort().join(',')); });
    else eq('lab-peta-regulasi', 'aset tabel-regulasi termuat', false, true);
    row('lab-peta-regulasi', 'indeks hari 24 Des 2026 = 1818 (default slider)', hariDari('2026-12-24'), 1818, 0);
    row('lab-peta-regulasi', 'indeks hari 31 Des 2030 = 3286 (maks slider)', hariDari('2030-12-31'), 3286, 0);
    return out;
  };
})();
