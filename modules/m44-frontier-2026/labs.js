/* =========================================================================
   M44 · Bedah Model Frontier: Mengapa Mereka Kuat — lab interaktif
   hero-m44 · lab-enam-alasan-3d · lab-tier-keluarga · lab-matriks-keterbukaan
   lab-resmi-atau-spekulasi · lab-linimasa-rilis · VAI.m44.selftest
   Sumber angka: aset frontier-data (dikemas code/buat_aset.py dari sidecar R44, 24 Des 2026) dan
   tabel loss/AECI tulisan Anthropic (4 Des 2026) untuk hero. Tidak ada data ilustratif; tidak ada fetch.
   RNG pengacak kuis = SIM.rng (mulberry32), seed 44.
   ========================================================================= */
(function () {
  'use strict';
  const A = () => VAI.assets['frontier-data'];
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => (v == null || !isFinite(v) ? '—' : (Math.sign(v) * Math.round(Math.abs(v) * 10 ** d + 1e-7) / 10 ** d).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c="${n}"]`), r: (n) => el.querySelector(`[data-role="${n}"]`) });
  const BULAN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'];
  const tglID = (iso) => { const p = String(iso).split('-').map(Number); return p.length === 3 ? `${p[2]} ${BULAN[p[1] - 1]} ${p[0]}` : `${BULAN[p[1] - 1]} ${p[0]}`; };
  const tautan = (url) => `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(String(url).replace(/^https?:\/\//, ''))}</a>`;
  const potong = (s, n = 200) => (String(s).length > n ? String(s).slice(0, n - 1) + '…' : String(s));
  const reduced = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const LABEL_TEKS = { resmi: 'dinyatakan resmi', terukur: 'diukur pihak ketiga', spekulasi: 'spekulasi' };
  const chip = (lab, teks) => `<span class="claim claim-${lab}" title="${esc(LABEL_TEKS[lab])}">${esc(teks || lab)}</span>`;
  const DAY = 86400000, T0 = Date.UTC(2025, 0, 1);
  const hariKe = (iso) => Math.round((Date.parse(iso + 'T00:00:00Z') - T0) / DAY);
  const isoDari = (n) => new Date(T0 + n * DAY).toISOString().slice(0, 10);

  /* =====================================================================
     Inti hitung (dipakai lab DAN selftest)
     ===================================================================== */
  const TERBUKA = ['DeepSeek', 'Kimi (Moonshot)', 'Qwen (Alibaba)'];
  const TERTUTUP = ['GPT (OpenAI)', 'Claude (Anthropic)', 'Gemini (Google)'];
  const M = {
    H: { 0: 0.08, 1: 0.5, 2: 1.0 },                         // tinggi balok per kekuatan bukti (R44 §7.1)
    rata(E, kel, idx) { let s = 0, n = 0; kel.forEach((k) => idx.forEach((i) => { s += E.sel[k][i].kekuatan; n++; })); return n ? s / n : NaN; },
    total(E, k, idx) { return (idx || [0, 1, 2, 3, 4, 5]).reduce((a, i) => a + E.sel[k][i].kekuatan, 0); },
    INTI: ['arsitektur', 'jumlah_parameter', 'compute'],
    hitung(v) { const c = { rinci: 0, singkat: 0, tidak: 0 }; Object.values(v.sel).forEach((s) => { c[s.status]++; }); return c; },
    tidakInti(v) { return M.INTI.reduce((a, k) => a + (v.sel[k].status === 'tidak' ? 1 : 0), 0); },
    porsiTidak(rows, aspek) { let t = 0; rows.forEach((v) => aspek.forEach((a) => { if (v.sel[a].status === 'tidak') t++; })); return t / (rows.length * aspek.length); },
    BESAR: ['OpenAI', 'Anthropic', 'Google'],
    /** median jeda (hari) antar-TANGGAL UNIK rilis tertutup tiga vendor besar dalam [awal, akhir] */
    medianJeda(L, awal, akhir) {
      const t = [...new Set(L.filter((b) => M.BESAR.includes(b.vendor) && b.jenis === 'tertutup' && b.tanggal >= awal && b.tanggal <= akhir).map((b) => b.tanggal))].sort();
      const j = []; for (let i = 1; i < t.length; i++) j.push(hariKe(t[i]) - hariKe(t[i - 1]));
      j.sort((a, b) => a - b); const n = j.length;
      return { median: n ? (n % 2 ? j[(n - 1) / 2] : (j[n / 2 - 1] + j[n / 2]) / 2) : NaN, nTanggal: t.length, jeda: j, tanggal: t };
    },
    terbaru(L, vendor, t) { let r = null; L.forEach((b) => { if (b.vendor === vendor && b.jenis === 'tertutup' && b.tanggal <= t) r = b; }); return r; },
    terlewat(L, t, ikutTerbuka) { return L.filter((b) => b.tanggal > t && (ikutTerbuka || M.BESAR.includes(b.vendor))).length; },
    pwin: (ra, rb) => 1 / (1 + Math.pow(10, -(ra - rb) / 400)),
    campuran: (pi, po) => (3 * pi + po) / 4,
    /** Fisher–Yates dengan mulberry32 (SIM.rng) — deterministik */
    acak(arr, seed) { const g = SIM.rng(seed), a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(g.uniform() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; },
    skor(kunci, jawab) { let s = 0; kunci.forEach((k, i) => { if (jawab[i] === k) s++; }); return s; },
  };

  /* =====================================================================
     HERO — loss hampir diam, kemampuan melonjak (Anthropic, 4 Des 2026, mengutip loss OpenAI)
     ===================================================================== */
  const HERO = [ // urutan rilis: GPT-4o (Mei 2024), o1 (Des 2024), GPT-4.5 (Feb 2025), o3 (Apr 2025)
    { n: 'GPT-4o', L: 0.904, e: 127 }, { n: 'o1', L: 0.904, e: 142.5 }, { n: 'GPT-4.5', L: 0.876, e: 137 }, { n: 'o3', L: 0.902, e: 149 },
  ];
  VAI.lab('hero-m44', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Grafik: loss GPT-4o, o1, dan o3 hampir sama (0,904 sampai 0,902) tetapi AECI naik dari 127 ke 149; GPT-4.5 punya loss lebih rendah tetapi AECI 137');
    el.appendChild(cv);
    const ctx = cv.getContext('2d');
    let w = 400, h = 320, t0 = performance.now(), visible = true, jalan = false;
    const PER = 1.5, N = HERO.length, SIKLUS = (N + 3) * PER;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw(reduced() ? 99 : (performance.now() - t0) / 1000 % SIKLUS); };
    const draw = (t) => {
      const th = Plot.theme(), narrow = w < 430, k = Math.min(N, Math.floor(t / PER) + 1), fade = t >= N * PER ? 1 : Math.min(1, (t % PER) / 0.4);
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Loss hampir diam, kemampuan melonjak', 'Loss diam, kemampuan naik'], w - 24, { size: narrow ? 14 : 16, weight: 750, theme: th }), 12, 24, { theme: th, size: narrow ? 14 : 16, weight: 750, color: th.ink });
      Plot.text(ctx, Plot.fitText(ctx, ['loss OpenAI vs AECI Anthropic (4 Des 2026) · dinyatakan resmi', 'loss vs AECI · Anthropic, 4 Des 2026'], w - 24, { size: 11.5, theme: th }), 12, 42, { theme: th, size: 11.5, color: th.muted });
      const a = Plot.area(w, h, { l: narrow ? 40 : 46, r: narrow ? 16 : 26, t: 74, b: 82 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.912, 0.868], y: [120, 155], xticks: [0.91, 0.90, 0.89, 0.88, 0.87], yticks: [120, 130, 140, 150], xfmt: (v) => v.toFixed(2).replace('.', ','), theme: th });
      Plot.text(ctx, Plot.fitText(ctx, ['pretraining loss, dataset OpenAI (lebih rendah →)', 'pretraining loss (lebih rendah →)'], a.w, { size: 11.5, theme: th }), a.x0 + a.w / 2, a.y1 + 30, { theme: th, size: 11.5, align: 'center', color: th.ink2 });
      Plot.text(ctx, 'AECI', a.x0 - 6, a.y0 - 10, { theme: th, size: 11.5, align: 'right', color: th.ink2 });
      const P = HERO.map((p) => ({ ...p, x: sx(p.L), y: sy(p.e) }));
      // panah RL: GPT-4o → o1 → o3; angka kenaikan ditulis di KIRI panah (ruang kosong antara sumbu y dan titik)
      const arrow = (p, q, txt) => { Plot.arrow(ctx, p.x, p.y - 8, q.x, q.y + 9, th.accent, 7, 2); Plot.text(ctx, txt, Math.min(p.x, q.x) - 8, (p.y + q.y) / 2 + 4, { theme: th, size: 12, weight: 750, color: th.accent, align: 'right' }); };
      if (k >= 2) { ctx.globalAlpha = k === 2 ? fade : 1; arrow(P[0], P[1], '+15,5'); ctx.globalAlpha = 1; }
      if (k >= 4) { ctx.globalAlpha = k === 4 ? fade : 1; arrow(P[1], P[3], '+6,5'); ctx.globalAlpha = 1; }
      P.forEach((p, i) => {
        if (i >= k) return;
        ctx.globalAlpha = i === k - 1 ? fade : 1;
        Plot.dot(ctx, p.x, p.y, 6, i === 2 ? th.violet : th.cyan, th.panel);
        const kanan = i !== 2; // GPT-4.5 dekat tepi kanan: label di kiri titik
        Plot.text(ctx, `${p.n} ${String(p.e).replace('.', ',')}`, p.x + (kanan ? 11 : -11), p.y + 4, { theme: th, size: narrow ? 11 : 12, weight: 650, color: i === 2 ? th.violet : th.ink, align: kanan ? 'left' : 'right' });
        ctx.globalAlpha = 1;
      });
      // ringkasan di bawah sumbu (bukan overlay)
      if (k >= 4) { ctx.globalAlpha = k === 4 ? fade : 1; Plot.text(ctx, Plot.fitText(ctx, ['GPT-4o → o3: loss turun 0,002, AECI naik 22 (dari RL)', 'GPT-4o → o3: ΔL −0,002, ΔAECI +22'], w - 24, { size: 12, weight: 700, theme: th }), 12, h - 30, { theme: th, size: 12, weight: 700, color: th.accent }); ctx.globalAlpha = 1; }
      if (k >= 3) { ctx.globalAlpha = k === 3 ? fade : 1; Plot.text(ctx, Plot.fitText(ctx, ['GPT-4.5: loss 0,026 lebih rendah dari o3, AECI 12 di bawahnya', 'GPT-4.5: loss lebih rendah, AECI −12 dari o3'], w - 24, { size: 11.5, theme: th }), 12, h - 12, { theme: th, size: 11.5, color: th.violet }); ctx.globalAlpha = 1; }
    };
    new ResizeObserver(() => size()).observe(el);
    new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; if (visible && !jalan && !reduced()) { jalan = true; requestAnimationFrame(loop); } }).observe(el);
    let last = 0;
    const loop = (now) => { if (!visible || reduced()) { jalan = false; return; } requestAnimationFrame(loop); if (now - last < 33) return; last = now; draw((now - t0) / 1000 % SIKLUS); };
    size();
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Enam alasan × keluarga (3D, heatmap 2D sebagai alternatif/layar sempit)
     ===================================================================== */
  const PENDEK_KEL = { DeepSeek: 'DeepSeek', 'GPT (OpenAI)': 'GPT', 'Claude (Anthropic)': 'Claude', 'Gemini (Google)': 'Gemini', 'Kimi (Moonshot)': 'Kimi', 'Qwen (Alibaba)': 'Qwen' };
  const PENDEK_ALS = ['1 Pretraining', '2 RL', '3 Attention', '4 MoE', '5 Test-time', '6 Harness'];
  const STATUS_K = ['tidak diungkap', 'disebut singkat', 'terdokumentasi rinci'], SIMBOL = ['○', '◐', '●'];
  VAI.lab('lab-enam-alasan-3d', (el) => {
    const { c, r } = kit(el), E = A().enam_alasan, host = el.querySelector('.v3-host'), canvas = r('peta');
    const st = { urut: 'bawaan', tampil: [true, true, true, true, true, true], rata: false, mode: (el.clientWidth || 800) < 640 ? '2d' : '3d', pilih: null };
    let v = null, pm = null;
    const urutan = () => (st.urut === 'kelompok' ? [...TERBUKA, ...TERTUTUP] : E.keluarga.slice());
    const idxTampil = () => st.tampil.map((on, i) => (on ? i : -1)).filter((i) => i >= 0);
    r('alasan').innerHTML = E.alasan.map((a, i) => `<label title="${esc(a)} · ${esc(E.modul_pembahas[i])}"><input type="checkbox" data-i="${i}" checked>${PENDEK_ALS[i]}</label>`).join('');
    r('legend').innerHTML = `<span><i style="background:var(--accent)"></i>● rinci (2)</span><span><i style="background:color-mix(in srgb, var(--accent) 45%, transparent)"></i>◐ singkat (1)</span><span><i style="background:var(--panel-3);outline:1px solid var(--muted)"></i>○ tidak diungkap (0)</span><span>tinggi = kekuatan bukti, bukan kekuatan model</span>`;
    const info = () => {
      const p = st.pilih;
      if (!p) { r('info').innerHTML = `<h4>Klik balok atau sel</h4><p class="small mb0">Panel ini menampilkan kutipan dokumen primer, tautan, tanggal, dan modul yang membahas mekanismenya. Sumbu x: enam alasan. Sumbu z: keluarga model.</p>`; return; }
      const s = E.sel[p.kel][p.i];
      r('info').innerHTML = `<h4>${esc(PENDEK_KEL[p.kel])} × ${esc(E.alasan[p.i])}</h4><p class="small mb0"><b>${SIMBOL[s.kekuatan]} ${s.kekuatan} · ${STATUS_K[s.kekuatan]}</b> · ${TERBUKA.includes(p.kel) ? 'lab terbuka' : 'vendor tertutup'}</p><div class="m44-quote">${esc(potong(s.kutipan))}</div><p class="m44-src mb0">${tautan(s.url)} · ${tglID(s.tanggal)}<br>mekanisme dibahas di ${esc(E.modul_pembahas[p.i])}</p>`;
    };
    const readout = () => {
      const idx = idxTampil(), kel = urutan();
      const o34 = M.rata(E, TERBUKA, [2, 3]), t34 = M.rata(E, TERTUTUP, [2, 3]), o56 = M.rata(E, TERBUKA, [4, 5]), t56 = M.rata(E, TERTUTUP, [4, 5]);
      r('out').innerHTML = stat(nf(o34) + ' vs ' + nf(t34), 'rata-rata alasan 3–4: terbuka vs tertutup', 'acc') + stat(nf(o56) + ' vs ' + nf(t56), 'rata-rata alasan 5–6: terbuka vs tertutup', 'cyan')
        + stat(idx.length ? nf(M.rata(E, TERBUKA, idx)) + ' vs ' + nf(M.rata(E, TERTUTUP, idx)) : '—', `rata-rata ${idx.length} alasan tampil`)
        + stat(kel.map((k) => `${PENDEK_KEL[k]} ${M.total(E, k, idx)}`).join(' · '), 'total bukti per keluarga (alasan tampil)');
    };
    /* ---- tampilan 2D: heatmap dengan simbol ---- */
    const gambar2D = ({ ctx, w, h, theme }) => {
      if (st.mode !== '2d') return;
      const kel = urutan(), idx = idxTampil(), narrow = w < 520;
      const extra = st.rata ? 2 : 0, lw = narrow ? 64 : 88, top = 34, rowH = narrow ? 30 : 34;
      const cw = idx.length ? Math.min(92, (w - lw - 8) / idx.length) : 0;
      Plot.text(ctx, 'kekuatan bukti di dokumen primer (0–2)', 4, 14, { theme, size: 11.5, color: theme.muted });
      idx.forEach((i, k) => Plot.text(ctx, narrow ? String(i + 1) : PENDEK_ALS[i], lw + k * cw + cw / 2, top - 6, { theme, size: narrow ? 11.5 : 11, align: 'center', color: theme.ink2, weight: 650 }));
      const baris = kel.map((k) => ({ nama: PENDEK_KEL[k], kel: k })).concat(st.rata ? [{ nama: narrow ? 'rata ter.' : 'rata terbuka', rataDari: TERBUKA }, { nama: narrow ? 'rata ttp.' : 'rata tertutup', rataDari: TERTUTUP }] : []);
      baris.forEach((b, j) => {
        const y = top + j * rowH;
        Plot.text(ctx, b.nama, lw - 8, y + rowH / 2 + 4, { theme, size: 12, align: 'right', color: b.rataDari ? theme.ink2 : theme.ink, weight: b.rataDari ? 500 : 650 });
        idx.forEach((i, k) => {
          const x = lw + k * cw, val = b.rataDari ? M.rata(E, b.rataDari, [i]) : E.sel[b.kel][i].kekuatan;
          ctx.save();
          if (b.rataDari) { ctx.fillStyle = theme.panel2; } else if (val === 2) ctx.fillStyle = theme.accent; else if (val === 1) { ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.42; } else ctx.fillStyle = theme.panel3 || theme.panel2;
          Plot.rrect(ctx, x + 2, y + 2, cw - 4, rowH - 4, 5); ctx.fill(); ctx.restore();
          if (!b.rataDari && val === 0) { ctx.save(); ctx.strokeStyle = theme.muted; ctx.globalAlpha = 0.6; Plot.rrect(ctx, x + 2.5, y + 2.5, cw - 5, rowH - 5, 5); ctx.stroke(); ctx.restore(); }
          const sel = st.pilih && !b.rataDari && st.pilih.kel === b.kel && st.pilih.i === i;
          if (sel) { ctx.save(); ctx.strokeStyle = theme.ink; ctx.lineWidth = 2; Plot.rrect(ctx, x + 1.5, y + 1.5, cw - 3, rowH - 3, 6); ctx.stroke(); ctx.restore(); }
          const teks = b.rataDari ? nf(val) : `${SIMBOL[val]} ${val}`;
          Plot.text(ctx, teks, x + cw / 2, y + rowH / 2 + 4, { theme, size: 12, align: 'center', weight: 700, color: !b.rataDari && val === 2 ? '#fff' : !b.rataDari && val === 0 ? theme.muted : theme.ink });
        });
      });
      if (!idx.length) Plot.text(ctx, 'Centang minimal satu alasan.', lw, top + 20, { theme });
      void extra;
    };
    const tinggi2D = () => 34 + (6 + (st.rata ? 2 : 0)) * ((canvas.clientWidth || 600) < 520 ? 30 : 34) + 8;
    pm = Plot.mount(canvas, gambar2D, { height: tinggi2D() });
    canvas.addEventListener('click', (e) => {
      if (st.mode !== '2d') return;
      const p = pm.pos(e), w = pm.w, narrow = w < 520, lw = narrow ? 64 : 88, top = 34, rowH = narrow ? 30 : 34, idx = idxTampil(), cw = idx.length ? Math.min(92, (w - lw - 8) / idx.length) : 0;
      const j = Math.floor((p.y - top) / rowH), k = Math.floor((p.x - lw) / cw), kel = urutan();
      if (j >= 0 && j < kel.length && k >= 0 && k < idx.length) { st.pilih = { kel: kel[j], i: idx[k] }; info(); pm.redraw(); }
    });
    /* ---- tampilan 3D ---- */
    const bangun3D = () => {
      if (!v) { v = V3.create(host, { height: window.innerWidth < 560 ? 340 : 440, grid: { size: 12, div: 12, y: 0 }, camera: [9, 7, 12], target: [3.5, 1, 3.5], help: 'Seret: putar · Scroll: zoom · Klik balok: kutipan sumber' }); if (!v) return; }
      v.clear();
      const kel = urutan(), idx = idxTampil(), D = 1.4, narrow = host.clientWidth < 560;
      kel.forEach((k, j) => {
        idx.forEach((i) => {
          const s = E.sel[k][i], hh = M.H[s.kekuatan] * 3, sel = st.pilih && st.pilih.kel === k && st.pilih.i === i;
          v.box({ size: [1.0, hh, 1.0], pos: [i * D, hh / 2, j * D], color: s.kekuatan === 0 ? '--muted' : '--accent', opacity: s.kekuatan === 2 ? 0.95 : s.kekuatan === 1 ? 0.45 : 0.4, edgeColor: sel ? '--ink' : undefined, edgeOpacity: sel ? 1 : 0.28,
            tip: `<b>${esc(PENDEK_KEL[k])} × ${esc(PENDEK_ALS[i])}</b><br>${SIMBOL[s.kekuatan]} ${s.kekuatan} · ${STATUS_K[s.kekuatan]}<br>klik untuk kutipan`, onClick: () => { st.pilih = { kel: k, i }; info(); bangun3D(); pm.redraw(); } });
        });
        const xl = (idx.length ? Math.max(...idx) : 5) * D + 1.15, buka = TERBUKA.includes(k);
        v.label(`<span style="color:var(--${buka ? 'cyan' : 'violet'});font-weight:700">${esc(PENDEK_KEL[k])}</span>${narrow ? '' : `<span style="color:var(--muted)"> ${buka ? 'terbuka' : 'tertutup'}</span>`}`, [xl, 0.05, j * D], { cls: 'plain small', html: true });
      });
      idx.forEach((i) => v.label(narrow ? String(i + 1) : PENDEK_ALS[i], [i * D, 0.05, (kel.length - 1) * D + 1.2], { cls: 'small' }));
      if (st.rata && st.urut === 'kelompok') {
        [[TERBUKA, 0, '--cyan'], [TERTUTUP, 3, '--violet']].forEach(([grup, z0, col]) => idx.forEach((i) => {
          const m = M.rata(E, grup, [i]), y = Math.max(0.02, m * 1.5);
          v.box({ size: [1.3, 0.05, 3 * D - 0.2], pos: [i * D, y, (z0 + 1) * D], color: col, opacity: 0.55, edges: false, tip: `<b>rata-rata ${grup === TERBUKA ? 'terbuka' : 'tertutup'}</b><br>${esc(E.alasan[i])}: ${nf(m)}` });
          v.label(nf(m), [i * D, y + 0.28, (z0 + 1) * D], { cls: 'small' });
        }));
      }
      const THREE = v.THREE, box = new THREE.Box3(new THREE.Vector3(-0.7, 0, -0.7), new THREE.Vector3(5 * D + (narrow ? 1.9 : 3.0), 3.3, (kel.length - 1) * D + 1.7));
      v.fit(box, narrow ? 1.0 : 1.04, [0.42, 0.78, 1.0]);
    };
    const terapkanMode = () => {
      const is3 = st.mode === '3d' && V3.available();
      host.style.display = is3 ? '' : 'none';
      canvas.style.display = is3 ? 'none' : '';
      c('mode').textContent = is3 ? 'Tampilan 2D' : 'Tampilan 3D';
      if (!V3.available()) c('mode').closest('.btn-row').style.display = 'none';
      if (is3) bangun3D(); else { pm.setHeight(tinggi2D()); }
    };
    const ubah = () => { readout(); if (st.mode === '3d' && V3.available()) bangun3D(); else { pm.setHeight(tinggi2D()); } };
    c('urut').addEventListener('change', (e) => { st.urut = e.detail.value; ubah(); });
    r('alasan').addEventListener('change', (e) => { const i = +e.target.dataset.i; if (!isNaN(i)) { st.tampil[i] = e.target.checked; ubah(); } });
    c('rata').addEventListener('change', () => {
      st.rata = c('rata').checked;
      if (st.rata && st.urut !== 'kelompok') { st.urut = 'kelompok'; const seg = c('urut'); seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === 'kelompok'; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = 'kelompok'; VAI.toast('Urutan diganti ke terbuka | tertutup agar bidang rata-rata bisa digambar'); }
      ubah();
    });
    c('mode').addEventListener('click', () => { st.mode = st.mode === '3d' ? '2d' : '3d'; terapkanMode(); });
    info(); readout(); terapkanMode();
  });

  /* =====================================================================
     LAB 2 — Satu keluarga, banyak tier (scatter harga × ECI/Arena + kalkulator peluang menang)
     ===================================================================== */
  const PENDEK_MODEL = { 'gpt-6.3-astra': 'Astra', 'gpt-6.2-sol': 'Sol', 'gpt-6.1-terra': 'Terra', 'gpt-6-luna': 'Luna', 'claude-fable-5-2': 'Fable 5.2', 'claude-opus-5-6': 'Opus 5.6', 'claude-sonnet-5-6': 'Sonnet 5.6', 'claude-haiku-5-5': 'Haiku 5.5', 'gemini-4-carbon': 'Carbon', 'gemini-4-neon': 'Neon', 'gemini-helium': 'Helium', 'deepseek-v4-pro': 'V4-Pro', 'deepseek-flash': 'V4.1-Flash' };
  const KEL4 = ['OpenAI', 'Anthropic', 'Google', 'DeepSeek'], WARNA4 = { OpenAI: 'cyan', Anthropic: 'accent', Google: 'yellow', DeepSeek: 'green' };
  const usd = (v) => 'US$' + nf(v, Number.isInteger(v) ? 0 : 2);
  const hargaC = (v) => (Number.isInteger(v) ? String(v) : v.toLocaleString('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: 4 }));
  const kali = (q) => (q >= 10 ? String(Math.round(q)) : nf(q, 2).replace(/0$/, '').replace(/,$/, '')) + '×';
  VAI.lab('lab-tier-keluarga', (el) => {
    const { c, r } = kit(el), T = A().snapshot_tier.baris;
    const st = { sumbu: 'eci', kel: { OpenAI: true, Anthropic: true, Google: true, DeepSeek: true }, ci: true, hover: null, pilih: null };
    const denganArena = T.filter((b) => b.arena);
    const opsi = denganArena.map((b) => `<option value="${b.id_api}">${esc(b.model)}</option>`).join('');
    c('a').innerHTML = opsi; c('b').innerHTML = opsi; c('a').value = 'gpt-6.3-astra'; c('b').value = 'gpt-6-luna';
    r('kel').innerHTML = KEL4.map((k) => `<label><input type="checkbox" data-k="${k}" checked><i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--${WARNA4[k]})"></i>${k}</label>`).join('');
    r('legend').innerHTML = KEL4.map((k) => `<span><i style="background:var(--${WARNA4[k]});border-radius:50%"></i>${k}</span>`).join('') + '<span>garis = urutan tier dalam keluarga</span><span>sumbu x: log harga campuran 3:1</span>';
    let titik = [];
    const nilai = (b) => (st.sumbu === 'eci' ? b.eci && b.eci.eci : b.arena && b.arena.rating);
    const ci = (b) => (st.sumbu === 'eci' ? b.eci && b.eci.ci : b.arena && b.arena.ci95);
    let p = null;
    p = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      const narrow = w < 520, a = Plot.area(w, h, { l: narrow ? 46 : 58, r: narrow ? 10 : 18, t: 18, b: 44 });
      const yr = st.sumbu === 'eci' ? [150, 184] : [1410, 1570];
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.15, 24], y: yr, xlog: true, xticks: narrow ? [0.2, 1, 4, 16] : [0.2, 0.5, 1, 2, 4, 8, 16], xfmt: (v) => '$' + String(v).replace('.', ','), yfmt: (v) => v.toLocaleString('id-ID'), theme, yticks: st.sumbu === 'eci' ? [150, 160, 170, 180] : [1420, 1460, 1500, 1540] });
      Plot.text(ctx, 'harga campuran 3:1 (US$ per 1 juta token, skala log)', a.x0 + a.w / 2, a.y1 + 32, { theme, size: 11.5, align: 'center', color: theme.ink2 });
      Plot.text(ctx, st.sumbu === 'eci' ? 'ECI' : 'Arena', a.x0 + 4, a.y0 + 12, { theme, size: 11.5, color: theme.ink2, weight: 650 });
      titik = [];
      KEL4.forEach((k) => {
        if (!st.kel[k]) return;
        const rows = T.filter((b) => b.keluarga === k && nilai(b) != null).sort((x, y) => x.urutan - y.urutan), col = theme[WARNA4[k]];
        ctx.save(); ctx.strokeStyle = col; ctx.globalAlpha = 0.55; ctx.lineWidth = 1.6; ctx.beginPath();
        rows.forEach((b, i) => { const x = sx(b.harga_campuran_3_1), y = sy(nilai(b)); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.stroke(); ctx.restore();
        rows.forEach((b) => {
          const x = sx(b.harga_campuran_3_1), y = sy(nilai(b)), cc = ci(b);
          if (st.ci && cc) { ctx.save(); ctx.strokeStyle = col; ctx.globalAlpha = 0.7; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(x, sy(cc[0])); ctx.lineTo(x, sy(cc[1])); ctx.moveTo(x - 4, sy(cc[0])); ctx.lineTo(x + 4, sy(cc[0])); ctx.moveTo(x - 4, sy(cc[1])); ctx.lineTo(x + 4, sy(cc[1])); ctx.stroke(); ctx.restore(); }
          titik.push({ b, x, y, col });
        });
      });
      // label dengan penghindaran tabrakan sederhana
      const kotak = [], fs = narrow ? 10.5 : 11.5;
      ctx.save(); ctx.font = `600 ${fs}px ${theme.font}`;
      const urut = titik.slice().sort((x, y) => x.b.urutan - y.b.urutan || y.y - x.y);
      urut.forEach((t) => {
        const s = PENDEK_MODEL[t.b.id_api], tw = ctx.measureText(s).width;
        const cand = [[9, -7, 'left'], [9, 13, 'left'], [-9, -7, 'right'], [-9, 13, 'right'], [-tw / 2, -12, 'left'], [-tw / 2, 20, 'left']];
        let ok = null;
        for (const [dx, dy, al] of cand) {
          const x0 = al === 'right' ? t.x + dx - tw : t.x + dx, y0 = t.y + dy - fs, R = { x0, y0, x1: x0 + tw, y1: y0 + fs + 3 };
          if (R.x0 < a.x0 + 2 || R.x1 > a.x1 - 2 || R.y0 < a.y0 || R.y1 > a.y1) continue;
          if (kotak.some((q) => R.x0 < q.x1 && R.x1 > q.x0 && R.y0 < q.y1 && R.y1 > q.y0)) continue;
          if (titik.some((q) => q !== t && q.x > R.x0 - 4 && q.x < R.x1 + 4 && q.y > R.y0 - 4 && q.y < R.y1 + 4)) continue;
          ok = { R, x: al === 'right' ? t.x + dx : t.x + dx, y: t.y + dy, al }; break;
        }
        if (ok) { kotak.push(ok.R); t.lab = ok; }
      });
      ctx.restore();
      titik.forEach((t) => {
        const on = (st.hover && st.hover.b === t.b) || (st.pilih && st.pilih === t.b.id_api);
        Plot.dot(ctx, t.x, t.y, on ? 7 : 5.5, t.col, on ? theme.ink : theme.panel);
        if (t.lab) Plot.text(ctx, PENDEK_MODEL[t.b.id_api], t.lab.x, t.lab.y, { theme, size: narrow ? 10.5 : 11.5, weight: 600, align: t.lab.al, color: theme.ink });
      });
      if (st.sumbu === 'arena') Plot.text(ctx, Plot.fitText(ctx, ['tidak ada di snapshot Arena 23 Des 2026: Opus 5.6, Sonnet 5.6, V4.1-Flash', 'belum di Arena: Opus 5.6, Sonnet 5.6, V4.1-Flash'], a.w - 10, { size: 11, theme }), a.x1 - 4, a.y1 - 8, { theme, size: 11, align: 'right', color: theme.muted });
    }, { height: 360 });
    const terdekat = (e) => { const q = p.pos(e); let best = null, bd = 196; titik.forEach((t) => { const d = (t.x - q.x) ** 2 + (t.y - q.y) ** 2; if (d < bd) { bd = d; best = t; } }); return best; };
    const tampilInfo = (b) => {
      if (!b) { r('info').innerHTML = `<h4>Arahkan atau klik titik</h4><p class="small mb0">Detail model: ID API, tier, harga, ECI dengan CI 95%, rating Arena, catatan sumber.</p>`; return; }
      const ar = b.arena;
      r('info').innerHTML = `<h4>${esc(b.model)}</h4><p class="small mb0"><code>${esc(b.id_api)}</code> · ${esc(b.keluarga)} · tier ${esc(b.tier)}</p><table><tr><td>harga in / out</td><td><code>${usd(b.harga_input)} / ${usd(b.harga_output)}</code></td></tr><tr><td>campuran 3:1</td><td><code>${hargaC(b.harga_campuran_3_1)}</code></td></tr><tr><td>ECI [CI 95%]</td><td><code>${nf(b.eci.eci)} [${nf(b.eci.ci[0])}; ${nf(b.eci.ci[1])}]</code></td></tr><tr><td>Arena</td><td>${ar ? `<code>${nf(ar.rating)} ± ${nf((ar.ci95[1] - ar.ci95[0]) / 2)}</code> (#${ar.peringkat}, ${ar.suara.toLocaleString('id-ID')} suara)` : 'belum ada di snapshot 23 Des 2026'}</td></tr></table>${b.catatan ? `<p class="small muted mb0">${esc(b.catatan)}</p>` : ''}<p class="m44-src mb0">${tautan(b.url_harga)}</p>`;
    };
    r('plot').addEventListener('mousemove', (e) => { const t = terdekat(e); if ((t && t.b) !== (st.hover && st.hover.b)) { st.hover = t; p.redraw(); if (t) tampilInfo(t.b); } });
    r('plot').addEventListener('click', (e) => { const t = terdekat(e); if (t) { st.pilih = t.b.id_api; tampilInfo(t.b); p.redraw(); } });
    r('plot').addEventListener('mouseleave', () => { st.hover = null; p.redraw(); });
    const byId = (id) => T.find((b) => b.id_api === id);
    const readout = () => {
      const a = byId(c('a').value), b = byId(c('b').value), pw = M.pwin(a.arena.rating, b.arena.rating);
      const rasio = KEL4.map((k) => { const rows = T.filter((x) => x.keluarga === k).sort((x, y) => x.urutan - y.urutan), fl = rows[0], ch = rows.reduce((m, x) => (x.harga_input < m.harga_input ? x : m), rows[0]); return `${k} ${kali(fl.harga_input / ch.harga_input)}`; }).join(' · ');
      r('out').innerHTML = stat(nf(pw, 4), `P(${PENDEK_MODEL[a.id_api]} dipilih atas ${PENDEK_MODEL[b.id_api]})`, 'acc')
        + stat((a.arena.rating - b.arena.rating >= 0 ? '+' : '') + nf(a.arena.rating - b.arena.rating), 'selisih rating Arena', 'cyan')
        + stat((a.eci.eci - b.eci.eci >= 0 ? '+' : '') + nf(a.eci.eci - b.eci.eci), 'selisih ECI')
        + stat(kali(a.harga_campuran_3_1 / b.harga_campuran_3_1), 'rasio harga campuran A : B')
        + stat(rasio, 'harga input flagship : termurah per keluarga');
    };
    c('sumbu').addEventListener('change', (e) => { st.sumbu = e.detail.value; p.redraw(); });
    r('kel').addEventListener('change', (e) => { const k = e.target.dataset.k; if (k) { st.kel[k] = e.target.checked; p.redraw(); } });
    c('ci').addEventListener('change', () => { st.ci = c('ci').checked; p.redraw(); });
    c('a').addEventListener('change', readout); c('b').addEventListener('change', readout);
    tampilInfo(null); readout();
  });

  /* =====================================================================
     LAB 3 — Matriks keterbukaan: siapa mengungkap apa
     ===================================================================== */
  const ASPEK_TEKS = { arsitektur: 'arsitektur', jumlah_parameter: 'parameter', data: 'data', compute: 'compute', post_training: 'post-training', evaluasi: 'evaluasi', keselamatan: 'keselamatan' };
  const STATUS_TEKS = { rinci: 'terdokumentasi rinci', singkat: 'disebut singkat', tidak: 'tidak dipublikasikan' }, STATUS_SIM = { rinci: '●', singkat: '◐', tidak: '○' };
  VAI.lab('lab-matriks-keterbukaan', (el) => {
    const { c, r } = kit(el), MX = A().matriks_keterbukaan, ASP = MX.aspek;
    const st = { filter: 'semua', inti: true, urut: false, pilih: null };
    r('legend').innerHTML = `<span><i style="background:var(--accent)"></i>● rinci</span><span><i style="background:color-mix(in srgb, var(--accent) 42%, transparent)"></i>◐ singkat</span><span><i style="background:var(--panel-3);outline:1px solid var(--muted)"></i>○ tidak dipublikasikan</span><span>r / s / t = jumlah rinci / singkat / tidak per baris</span><span>kolom bersorot = tiga aspek inti</span>`;
    const baris = () => {
      let rows = MX.baris.filter((v) => st.filter === 'semua' || v.jenis === st.filter);
      if (st.urut) rows = rows.map((v, i) => ({ v, i, t: M.hitung(v).tidak })).sort((a, b) => b.t - a.t || a.i - b.i).map((o) => o.v);
      return rows;
    };
    let geo = null, p = null;
    p = Plot.mount(r('mat'), ({ ctx, w, h, theme }) => {
      const rows = baris(), narrow = w < 560, lw = narrow ? 92 : 168, sw = narrow ? 44 : 92, rowH = narrow ? 34 : 38;
      const cw = (w - lw - sw - 4) / ASP.length;
      ctx.save(); ctx.font = `600 11.5px ${theme.font}`; const maxLab = Math.max(...ASP.map((a) => ctx.measureText(ASPEK_TEKS[a]).width)); ctx.restore();
      const rot = maxLab > cw - 6, top = rot ? 16 + Math.ceil(maxLab * 0.62) : 30, need = top + rows.length * rowH + 8;
      if (p && Math.abs(need - h) > 2) { requestAnimationFrame(() => p.setHeight(need)); }
      ASP.forEach((a, k) => {
        const x = lw + k * cw, inti = st.inti && M.INTI.includes(a);
        if (inti) { ctx.save(); ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.1; ctx.fillRect(x + 1, 2, cw - 2, top - 4 + rows.length * rowH); ctx.restore(); }
        if (rot) { ctx.save(); ctx.translate(x + cw / 2 - 3, top - 6); ctx.rotate(-0.66); Plot.text(ctx, ASPEK_TEKS[a], 0, 0, { theme, size: 11.5, weight: inti ? 750 : 600, color: inti ? theme.accent : theme.ink2 }); ctx.restore(); }
        else Plot.text(ctx, ASPEK_TEKS[a], x + cw / 2, top - 10, { theme, size: 11.5, align: 'center', weight: inti ? 750 : 600, color: inti ? theme.accent : theme.ink2 });
      });
      Plot.text(ctx, 'r / s / t', lw + ASP.length * cw + sw / 2 + 2, top - 10, { theme, size: 11, align: 'center', color: theme.muted });
      rows.forEach((v, j) => {
        const y = top + j * rowH, cnt = M.hitung(v), terbuka = v.jenis === 'terbuka';
        const nama = narrow ? v.vendor.replace(' (bobot terbuka)', ' ·oss').replace('Alibaba Qwen', 'Qwen') : v.vendor.replace(' (bobot terbuka)', ' (terbuka)');
        Plot.text(ctx, nama, lw - 8, y + (narrow ? rowH / 2 + 4 : 15), { theme, size: narrow ? 11 : 12, align: 'right', weight: 700, color: theme.ink });
        const oss = v.vendor === 'OpenAI (bobot terbuka)', mdl = v.model.replace(' (terbuka)', '').replace(' (tertutup)', '');
        if (!narrow) Plot.text(ctx, Plot.fitText(ctx, oss ? [mdl + ' · vendor sama', mdl] : [mdl, v.model.split(' ')[0]], lw - 14, { size: 10.5, theme }), lw - 8, y + 30, { theme, size: 10.5, align: 'right', color: oss ? theme.accent : terbuka ? theme.cyan : theme.muted });
        ASP.forEach((a, k) => {
          const s = v.sel[a].status, x = lw + k * cw;
          ctx.save();
          if (s === 'rinci') ctx.fillStyle = theme.accent; else if (s === 'singkat') { ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.4; } else ctx.fillStyle = theme.panel3 || theme.panel2;
          Plot.rrect(ctx, x + 2, y + 3, cw - 4, rowH - 6, 5); ctx.fill(); ctx.restore();
          if (s === 'tidak') { ctx.save(); ctx.strokeStyle = theme.muted; ctx.globalAlpha = 0.55; Plot.rrect(ctx, x + 2.5, y + 3.5, cw - 5, rowH - 7, 5); ctx.stroke(); ctx.restore(); }
          if (st.pilih && st.pilih.v === v.vendor && st.pilih.a === a) { ctx.save(); ctx.strokeStyle = theme.ink; ctx.lineWidth = 2; Plot.rrect(ctx, x + 1.5, y + 2.5, cw - 3, rowH - 5, 6); ctx.stroke(); ctx.restore(); }
          Plot.text(ctx, STATUS_SIM[s], x + cw / 2, y + rowH / 2 + 5, { theme, size: 14, align: 'center', weight: 700, color: s === 'rinci' ? '#fff' : s === 'tidak' ? theme.muted : theme.ink });
        });
        Plot.text(ctx, narrow ? `${cnt.rinci}/${cnt.singkat}/${cnt.tidak}` : `${cnt.rinci} / ${cnt.singkat} / ${cnt.tidak}`, lw + ASP.length * cw + sw / 2 + 2, y + rowH / 2 + 4, { theme, size: 12, align: 'center', mono: true, color: cnt.tidak >= 3 ? theme.accent : theme.ink2, weight: 650 });
      });
      geo = { lw, cw, top, rowH, rows };
    }, { height: 360 });
    const info = () => {
      const q = st.pilih;
      if (!q) { r('info').innerHTML = `<h4>Klik sel</h4><p class="small mb0">Keterangan status, URL sumber, dan tanggal cek. Status "tidak" untuk keselamatan lab terbuka berarti tidak ditemukan di versi HTML laporan, bukan "tidak ada sama sekali".</p>`; return; }
      const v = MX.baris.find((x) => x.vendor === q.v), s = v.sel[q.a];
      r('info').innerHTML = `<h4>${esc(v.vendor)} × ${esc(ASPEK_TEKS[q.a])}</h4><p class="small mb0">${esc(v.model)}</p><p class="small mb0"><b>${STATUS_SIM[s.status]} ${STATUS_TEKS[s.status]}</b></p><div class="m44-quote">${esc(s.ket)}</div><p class="m44-src mb0">${tautan(s.url)} · dicek 24 Des 2026</p>`;
    };
    const readout = () => {
      const rows = baris(), all = MX.baris, by = (n) => all.find((v) => v.vendor === n);
      const t1 = ['OpenAI', 'Anthropic', 'Google'].map((n) => M.tidakInti(by(n))).join(' / '), t2 = ['DeepSeek', 'Moonshot', 'Z.ai'].map((n) => M.tidakInti(by(n))).join(' / ');
      const kes = rows.filter((v) => v.sel.keselamatan.status === 'tidak').length;
      r('out').innerHTML = stat(t1, '"tidak" pada 3 aspek inti: OpenAI / Anthropic / Google', 'acc') + stat(t2, '"tidak" pada 3 aspek inti: DeepSeek / Moonshot / Z.ai', 'cyan')
        + stat(nf(M.porsiTidak(rows, ASP) * 100, 1) + '%', `porsi sel "tidak" (${rows.length} baris tampil)`) + stat(`${kes} dari ${rows.length}`, 'baris tampil dengan keselamatan "tidak"');
    };
    r('mat').addEventListener('click', (e) => {
      if (!geo) return; const q = p.pos(e), j = Math.floor((q.y - geo.top) / geo.rowH), k = Math.floor((q.x - geo.lw) / geo.cw);
      if (j >= 0 && j < geo.rows.length && k >= 0 && k < ASP.length) { st.pilih = { v: geo.rows[j].vendor, a: ASP[k] }; info(); p.redraw(); }
    });
    const ubah = () => { p.redraw(); readout(); };
    c('filter').addEventListener('change', (e) => { st.filter = e.detail.value; ubah(); });
    c('inti').addEventListener('change', () => { st.inti = c('inti').checked; p.redraw(); });
    c('urut').addEventListener('change', () => { st.urut = c('urut').checked; ubah(); });
    info(); ubah();
  });

  /* =====================================================================
     LAB 4 — Resmi, terukur, atau spekulasi? (kuis klaim)
     ===================================================================== */
  const PASANGAN = { K015: 'K016', K016: 'K015', K007: 'K008', K008: 'K007', K046: 'K064', K064: 'K046', K052: 'K066', K066: 'K052', K073: 'K078', K078: 'K073', K036: 'K034', K034: 'K036', K041: 'K030', K028: 'K099', K099: 'K028', K095: 'K096', K096: 'K095', K043: 'K060', K060: 'K043', K035: 'K017' };
  const LBL = ['resmi', 'terukur', 'spekulasi'];
  const urutanKuis = (mode) => { const D = A(); if (mode === '15') return D.kuis_urutan.id.slice(); return M.acak(D.klaim_berlabel.baris.filter((b) => b.kuis).map((b) => b.id), 44); };
  VAI.lab('lab-resmi-atau-spekulasi', (el) => {
    const { c, r } = kit(el), D = A(), K = Object.fromEntries(D.klaim_berlabel.baris.map((b) => [b.id, b]));
    const st = { mode: '15', urut: urutanKuis('15'), idx: 0, jawab: {}, kel: true };
    let p = null;
    const kunci = () => st.urut.map((id) => K[id].label);
    const jawaban = () => st.urut.map((id) => st.jawab[id] || null);
    const gambar = ({ ctx, w, theme }) => {
      const n = st.urut.length, narrow = w < 520, col = { resmi: theme.cyan, terukur: theme.green, spekulasi: theme.orange };
      Plot.text(ctx, `kemajuan: ${Object.keys(st.jawab).length} / ${n} dijawab`, 4, 14, { theme, size: 11.5, color: theme.ink2, weight: 650 });
      const gap = 3, sw = Math.max(4, Math.min(30, (w - 8 - gap * (n - 1)) / n));
      st.urut.forEach((id, i) => {
        const x = 4 + i * (sw + gap), j = st.jawab[id], benar = K[id].label;
        ctx.save(); ctx.fillStyle = j ? (j === benar ? theme.green : theme.red) : theme.panel3 || theme.panel2; ctx.globalAlpha = j ? 0.85 : 1; Plot.rrect(ctx, x, 22, sw, 14, 3); ctx.fill(); ctx.restore();
        if (j) { ctx.fillStyle = col[benar]; ctx.fillRect(x, 38, sw, 3); }
        if (i === st.idx && st.idx < n) { ctx.save(); ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5; Plot.rrect(ctx, x - 1, 21, sw + 2, 16, 3); ctx.stroke(); ctx.restore(); }
      });
      // matriks kebingungan 3x3: baris = label benar, kolom = jawabanmu
      const cm = LBL.map(() => [0, 0, 0]);
      st.urut.forEach((id) => { const j = st.jawab[id]; if (j) cm[LBL.indexOf(K[id].label)][LBL.indexOf(j)]++; });
      const top = 62, lw = narrow ? 70 : 104, cell = Math.min(narrow ? 90 : 150, (w - lw - 16) / 3), ch = 30;
      Plot.text(ctx, Plot.fitText(ctx, ['matriks kebingungan: baris = label benar, kolom = jawabanmu', 'baris = label benar, kolom = jawabanmu', 'baris benar, kolom jawabanmu'], w - 8, { size: 11.5, weight: 650, theme }), 4, top - 6, { theme, size: 11.5, color: theme.ink2, weight: 650 });
      LBL.forEach((l, k) => Plot.text(ctx, narrow ? l.slice(0, 5) + '.' : l, lw + k * cell + cell / 2, top + 14, { theme, size: 11, align: 'center', color: col[l], weight: 700 }));
      const mx = Math.max(1, ...cm.flat());
      LBL.forEach((l, i) => {
        const y = top + 22 + i * ch;
        Plot.text(ctx, narrow ? l.slice(0, 5) + '.' : l, lw - 8, y + ch / 2 + 4, { theme, size: 11, align: 'right', color: col[l], weight: 700 });
        LBL.forEach((m, k) => {
          const x = lw + k * cell, v = cm[i][k];
          ctx.save(); ctx.fillStyle = i === k ? theme.green : theme.red; ctx.globalAlpha = v ? 0.15 + 0.6 * (v / mx) : 0.06; Plot.rrect(ctx, x + 2, y + 2, cell - 4, ch - 4, 5); ctx.fill(); ctx.restore();
          Plot.text(ctx, String(v), x + cell / 2, y + ch / 2 + 4, { theme, size: 12.5, align: 'center', mono: true, weight: 700, color: theme.ink });
        });
      });
    };
    p = Plot.mount(r('peta'), gambar, { height: 62 + 22 + 3 * 30 + 10 });
    const kartu = () => {
      const n = st.urut.length;
      if (st.idx >= n) {
        const skor = M.skor(kunci(), jawaban()), salah = st.urut.filter((id) => st.jawab[id] && st.jawab[id] !== K[id].label).slice(0, 3);
        r('kartu').innerHTML = `<div class="m44-meta">ringkasan · mode ${st.mode === '15' ? '15 soal' : 'semua kuis (45)'}</div><div class="m44-klaim">Skor: ${skor} / ${n}</div>${salah.length ? `<p class="small mb0">Klaim yang kamu keliru (maksimal tiga):</p><ul class="small">${salah.map((id) => `<li><b>${id}</b> ${esc(K[id].klaim)} → ${chip(K[id].label, LABEL_TEKS[K[id].label])}, kamu: ${esc(LABEL_TEKS[st.jawab[id]])}</li>`).join('')}</ul>` : '<p class="small">Semua benar. Coba mode "semua kuis (45)".</p>'}<div class="m44-pilih"><button type="button" class="btn sm primary" data-aksi="ulang">Ulang</button></div>`;
        return;
      }
      const id = st.urut[st.idx], b = K[id], j = st.jawab[id];
      let html = `<div class="m44-meta">Soal ${st.idx + 1} / ${n} · ${id}${st.kel ? ` · keluarga: <b>${esc(b.keluarga)}</b> · aspek: ${esc(b.aspek)}` : ''}</div><div class="m44-klaim">${esc(b.klaim)}</div>`;
      if (!j) html += `<div class="m44-pilih">${LBL.map((l) => `<button type="button" class="btn sm" data-jawab="${l}">${LABEL_TEKS[l]}</button>`).join('')}</div>`;
      else {
        const ok = j === b.label, pas = PASANGAN[id] && K[PASANGAN[id]];
        html += `<div class="m44-pita ${ok ? 'ok' : 'no'}"><h4>${ok ? 'Tepat' : 'Kurang tepat'}: ${chip(b.label, LABEL_TEKS[b.label])}${ok ? '' : ` <span class="small">(kamu: ${esc(LABEL_TEKS[j])})</span>`}</h4>`
          + (b.label === 'spekulasi' ? `<div class="m44-quote">${esc(b.kutipan)}</div>` : `<div class="m44-quote">"${esc(b.kutipan)}"</div><p class="small muted mb0">Kutipan asli dari sumber; klaim di atas adalah parafrase bahasa Indonesianya.</p>`)
          + `<p class="small mb0">${esc(b.penjelasan)}</p><p class="m44-src mb0">${esc(b.sumber)} · ${tglID(b.tanggal_sumber)} · ${tautan(b.url)}</p>`
          + (pas ? `<p class="small mb0" style="margin-top:6px"><b>Bandingkan ${pas.id}</b> ${chip(pas.label, LABEL_TEKS[pas.label])}: ${esc(pas.klaim)}</p>` : '') + `</div>`
          + `<div class="m44-pilih"><button type="button" class="btn sm primary" data-aksi="lanjut">${st.idx + 1 < n ? 'Soal berikutnya →' : 'Lihat ringkasan'}</button></div>`;
      }
      r('kartu').innerHTML = html;
    };
    const readout = () => {
      const ks = kunci(), jw = jawaban(), n = st.urut.length, dij = jw.filter(Boolean).length, skor = M.skor(ks, jw);
      const per = LBL.map((l) => { const id = st.urut.filter((x) => K[x].label === l && st.jawab[x]); const ok = id.filter((x) => st.jawab[x] === l).length; return `${l} ${ok}/${id.length}`; }).join(' · ');
      r('out').innerHTML = stat(`${skor} / ${n}`, 'skor', 'acc') + stat(`${dij} / ${n}`, 'dijawab', 'cyan') + stat(per, 'benar per label (yang sudah dijawab)') + stat(`${M.skor(ks, ks.map(() => 'resmi'))} / ${n}`, 'pembanding: tebakan selalu "resmi"');
      r('info').innerHTML = `<h4>Prosedur tiga label</h4><ol class="small mb0" style="padding-left:18px"><li>Ada dokumen vendor/lab pemilik yang memuatnya? → resmi</li><li>Diukur pihak luar, protokol terbuka, bertanggal? → terukur</li><li>Tidak keduanya → spekulasi; catat asal-usulnya</li></ol><p class="small muted mb0">Label benar per mode: ${LBL.map((l) => `${l} ${ks.filter((x) => x === l).length}`).join(', ')}.</p>`;
    };
    const semua = () => { kartu(); readout(); p.redraw(); };
    r('kartu').addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.jawab) { st.jawab[st.urut[st.idx]] = b.dataset.jawab; semua(); }
      else if (b.dataset.aksi === 'lanjut') { st.idx++; semua(); }
      else if (b.dataset.aksi === 'ulang') { st.idx = 0; st.jawab = {}; semua(); }
    });
    c('mode').addEventListener('change', (e) => { st.mode = e.detail.value; st.urut = urutanKuis(st.mode); st.idx = 0; st.jawab = {}; semua(); });
    c('kel').addEventListener('change', () => { st.kel = c('kel').checked; kartu(); });
    c('ulang').addEventListener('click', () => { st.idx = 0; st.jawab = {}; semua(); });
    semua();
  });

  /* =====================================================================
     LAB 5 — Linimasa rilis dua tahun
     ===================================================================== */
  const LAJUR = ['OpenAI', 'Anthropic', 'Google', 'Lab terbuka'], WARNA_V = { OpenAI: 'cyan', Anthropic: 'accent', Google: 'yellow', 'Lab terbuka': 'green' };
  const WIN = { 2025: ['2025-01-01', '2025-12-31'], 2026: ['2026-07-01', '2026-12-24'] };
  VAI.lab('lab-linimasa-rilis', (el) => {
    const { c, r } = kit(el), L = A().linimasa_rilis.baris;
    const st = { t: +c('t').value, win: '2026', terbuka: true, pilih: null };
    const lajur = (b) => (M.BESAR.includes(b.vendor) ? b.vendor : 'Lab terbuka');
    r('legend').innerHTML = LAJUR.map((l) => `<span><i style="background:var(--${WARNA_V[l]});border-radius:50%"></i>${l}</span>`).join('') + '<span>● tertutup · ◇ bobot terbuka</span><span>pita = jendela median jeda</span>';
    let geo = null, p = null;
    p = Plot.mount(r('lini'), ({ ctx, w, h, theme }) => {
      const narrow = w < 560, lanes = LAJUR.filter((l) => st.terbuka || l !== 'Lab terbuka');
      const a = { x0: narrow ? 64 : 92, x1: w - 10, y0: 26, y1: h - 30 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      const d0 = 0, d1 = hariKe('2026-12-31'), sx = (iso) => a.x0 + ((hariKe(iso) - d0) / (d1 - d0)) * a.w, laneH = a.h / lanes.length;
      // pita jendela
      const [w0, w1] = WIN[st.win];
      ctx.save(); ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.07; ctx.fillRect(sx(w0), a.y0, sx(w1) - sx(w0), a.h); ctx.restore();
      // sumbu bulan
      for (let y = 2025; y <= 2026; y++) for (let m = 0; m < 12; m++) {
        const iso = `${y}-${String(m + 1).padStart(2, '0')}-01`, x = sx(iso);
        ctx.save(); ctx.strokeStyle = m === 0 ? theme.line2 : theme.line; ctx.globalAlpha = m === 0 ? 1 : 0.6; ctx.beginPath(); ctx.moveTo(x + 0.5, a.y0); ctx.lineTo(x + 0.5, a.y1); ctx.stroke(); ctx.restore();
        if (m === 0) Plot.text(ctx, String(y), x + 3, a.y1 + 16, { theme, size: 11.5, mono: true, color: theme.ink2, weight: 650 });
        else if (!narrow && m % 3 === 0) Plot.text(ctx, BULAN[m], x + 3, a.y1 + 16, { theme, size: 10.5, color: theme.muted });
        else if (narrow && m === 6) Plot.text(ctx, 'Jul', x + 3, a.y1 + 16, { theme, size: 10.5, color: theme.muted });
      }
      lanes.forEach((l, i) => { const y = a.y0 + i * laneH; Plot.text(ctx, narrow && l === 'Lab terbuka' ? 'Terbuka' : l, a.x0 - 8, y + laneH / 2 + 4, { theme, size: 12, align: 'right', weight: 650, color: theme.ink }); ctx.save(); ctx.strokeStyle = theme.line; ctx.beginPath(); ctx.moveTo(a.x0, y + laneH + 0.5); ctx.lineTo(a.x1, y + laneH + 0.5); ctx.stroke(); ctx.restore(); });
      const tIso = isoDari(st.t), xt = sx(tIso);
      // titik
      const pts = [], seen = {};
      L.forEach((b) => {
        const l = lajur(b); const i = lanes.indexOf(l); if (i < 0) return;
        const key = l + b.tanggal; seen[key] = (seen[key] || 0) + 1;
        const x = sx(b.tanggal), y = a.y0 + i * laneH + laneH / 2 + (seen[key] - 1) * 7 - (l === 'Lab terbuka' ? 0 : 0);
        const lewat = b.tanggal > tIso, col = theme[WARNA_V[l]], on = st.pilih === b;
        ctx.save(); ctx.globalAlpha = lewat ? 1 : 0.38;
        if (b.jenis === 'terbuka') { ctx.strokeStyle = col; ctx.lineWidth = on ? 2.6 : 1.8; ctx.beginPath(); const s = on ? 7 : 5.5; ctx.moveTo(x, y - s); ctx.lineTo(x + s, y); ctx.lineTo(x, y + s); ctx.lineTo(x - s, y); ctx.closePath(); ctx.stroke(); }
        else Plot.dot(ctx, x, y, on ? 6.5 : 4.8, col, on ? theme.ink : null);
        ctx.restore();
        pts.push({ b, x, y });
      });
      // kursor tanggal
      ctx.save(); ctx.strokeStyle = theme.ink; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(xt, a.y0 - 6); ctx.lineTo(xt, a.y1); ctx.stroke(); ctx.restore();
      Plot.text(ctx, tglID(tIso), Math.min(Math.max(xt, a.x0 + 30), a.x1 - 30), a.y0 - 9, { theme, size: 11.5, align: 'center', weight: 700, color: theme.ink });
      // label model terbaru per vendor pada t
      M.BESAR.forEach((vn) => { const b = M.terbaru(L, vn, tIso), i = lanes.indexOf(vn); if (!b || i < 0) return; const x = sx(b.tanggal), y = a.y0 + i * laneH + laneH / 2 - 9; const s = narrow ? b.model.split(' / ')[0].replace('Claude ', '').replace('Gemini ', 'Gem. ') : b.model.split(' / ')[0]; ctx.save(); ctx.font = `650 11px ${theme.font}`; const tw = ctx.measureText(s).width; ctx.restore(); const left = x - tw - 6 > a.x0; Plot.text(ctx, s, left ? x - 6 : x + 6, y, { theme, size: 11, weight: 650, align: left ? 'right' : 'left', color: theme.ink }); });
      geo = { pts };
    }, { height: 300 });
    const info = () => {
      const b = st.pilih;
      if (!b) { r('info').innerHTML = `<h4>Klik titik</h4><p class="small mb0">Catatan rilis dan tautan changelog. Titik pudar = rilis sebelum tanggalmu; titik terang = rilis yang terlewat.</p>`; return; }
      r('info').innerHTML = `<h4>${esc(b.model)}</h4><p class="small mb0">${tglID(b.tanggal)} · ${esc(b.vendor)} · ${b.jenis === 'terbuka' ? 'bobot terbuka' : 'tertutup'}</p>${b.catatan ? `<div class="m44-quote">${esc(b.catatan)}</div>` : ''}<p class="m44-src mb0">${tautan(b.url)}</p>`;
    };
    const readout = () => {
      const tIso = isoDari(st.t), [w0, w1] = WIN[st.win], mj = M.medianJeda(L, w0, w1);
      const now = M.BESAR.map((v) => (M.terbaru(L, v, tIso) || {}).model || '—');
      const akhir = M.BESAR.map((v) => (M.terbaru(L, v, '2026-12-24') || {}).model || '—');
      r('out').innerHTML = stat(String(M.terlewat(L, tIso, st.terbuka)), `rilis terlewat sesudah ${tglID(tIso)}${st.terbuka ? '' : ' (tanpa lab terbuka)'}`, 'acc')
        + stat(nf(mj.median, mj.median % 1 ? 1 : 0) + ' hari', `median jeda, ${st.win === '2025' ? '2025' : '1 Jul–24 Des 2026'} (${mj.nTanggal} tanggal unik)`, 'cyan')
        + stat(now.join(' · '), `rilis terbaru per ${tglID(tIso)} (OpenAI · Anthropic · Google)`)
        + stat(akhir.join(' · '), 'rilis terbaru per 24 Des 2026');
      const out = c('t').parentElement.querySelector('output'); if (out) out.textContent = tglID(tIso);
    };
    r('lini').addEventListener('click', (e) => { if (!geo) return; const q = p.pos(e); let best = null, bd = 144; geo.pts.forEach((t) => { const d = (t.x - q.x) ** 2 + (t.y - q.y) ** 2; if (d < bd) { bd = d; best = t; } }); if (best) { st.pilih = best.b; info(); p.redraw(); } });
    c('t').addEventListener('input', VAI.rafThrottle(() => { st.t = +c('t').value; readout(); p.redraw(); }));
    c('win').addEventListener('change', (e) => { st.win = e.detail.value; readout(); p.redraw(); });
    c('terbuka').addEventListener('change', () => { st.terbuka = c('terbuka').checked; p.setHeight(st.terbuka ? 300 : 240); readout(); });
    info(); readout(); p.redraw();
  });

  /* =====================================================================
     Selftest — nilai acuan dari riset R44 §7 (vektor uji build_sidecar.py), bukan dari kode lab ini
     ===================================================================== */
  (VAI.m44 = VAI.m44 || {}).M = M;
  VAI.m44.selftest = () => {
    const D = A(), out = [];
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    // lab-enam-alasan-3d
    const E = D.enam_alasan;
    out.push(row('lab-enam-alasan-3d', 'rata-rata alasan 3–4, terbuka (R44: 2,0)', M.rata(E, TERBUKA, [2, 3]), 2.0, 1e-9));
    out.push(row('lab-enam-alasan-3d', 'rata-rata alasan 3–4, tertutup (R44: 0,1667)', M.rata(E, TERTUTUP, [2, 3]), 0.1667, 1e-4));
    out.push(row('lab-enam-alasan-3d', 'rata-rata alasan 5–6, terbuka / tertutup (R44: 1,5 / 2,0)', M.rata(E, TERBUKA, [4, 5]) * 10 + M.rata(E, TERTUTUP, [4, 5]), 17, 1e-9));
    out.push(row('lab-enam-alasan-3d', 'total kekuatan per keluarga (R44: 11,7,8,7,11,8)', E.keluarga.map((k) => M.total(E, k)).join(','), '11,7,8,7,11,8'));
    out.push(row('lab-enam-alasan-3d', 'tinggi balok 0/1/2 (R44: 0,08; 0,5; 1,0)', [0, 1, 2].map((k) => M.H[k]).join(';'), '0.08;0.5;1'));
    // lab-matriks-keterbukaan
    const MX = D.matriks_keterbukaan, by = (n) => MX.baris.find((v) => v.vendor === n), cnt = (n) => { const q = M.hitung(by(n)); return `r${q.rinci} s${q.singkat} t${q.tidak}`; };
    out.push(row('lab-matriks-keterbukaan', 'hitung status OpenAI (R44: tidak 3, singkat 2, rinci 2)', cnt('OpenAI'), 'r2 s2 t3'));
    out.push(row('lab-matriks-keterbukaan', 'hitung status Google (R44: singkat 5, tidak 1, rinci 1)', cnt('Google'), 'r1 s5 t1'));
    out.push(row('lab-matriks-keterbukaan', 'hitung status OpenAI bobot terbuka (R44: rinci 5, singkat 2)', cnt('OpenAI (bobot terbuka)'), 'r5 s2 t0'));
    out.push(row('lab-matriks-keterbukaan', '"tidak" inti OpenAI, Anthropic, Google (R44: 3,2,1)', ['OpenAI', 'Anthropic', 'Google'].map((n) => M.tidakInti(by(n))).join(','), '3,2,1'));
    out.push(row('lab-matriks-keterbukaan', '"tidak" inti DeepSeek, Moonshot, Z.ai (R44: 1,1,1)', ['DeepSeek', 'Moonshot', 'Z.ai'].map((n) => M.tidakInti(by(n))).join(','), '1,1,1'));
    out.push(row('lab-matriks-keterbukaan', 'porsi sel "tidak" seluruh matriks (R44: 0,2679)', M.porsiTidak(MX.baris, MX.aspek), 0.2679, 1e-4));
    // lab-linimasa-rilis
    const L = D.linimasa_rilis.baris, pv = {}; L.forEach((b) => { pv[b.vendor] = (pv[b.vendor] || 0) + 1; });
    out.push(row('lab-linimasa-rilis', 'baris per vendor (R44: OpenAI 17, Anthropic 20, Google 18, DeepSeek 5, Alibaba 4)', ['OpenAI', 'Anthropic', 'Google', 'DeepSeek', 'Alibaba', 'Moonshot', 'Z.ai', 'Meta', 'MiniMax', 'Mistral'].map((v) => pv[v]).join(','), '17,20,18,5,4,2,2,1,1,1'));
    out.push(row('lab-linimasa-rilis', 'median jeda 1 Jul–24 Des 2026 (R44: 6,0 hari)', M.medianJeda(L, '2026-07-01', '2026-12-24').median, 6.0, 1e-9));
    out.push(row('lab-linimasa-rilis', 'median jeda 2025 (R44: 16 hari)', M.medianJeda(L, '2025-01-01', '2025-12-31').median, 16, 1e-9));
    out.push(row('lab-linimasa-rilis', 'tanggal rilis unik 1 Jul–24 Des 2026 (R44: 21)', M.medianJeda(L, '2026-07-01', '2026-12-24').nTanggal, 21, 0));
    out.push(row('lab-linimasa-rilis', 'terbaru per 2026-10-01 (R44)', M.BESAR.map((v) => M.terbaru(L, v, '2026-10-01').model).join(' | '), 'GPT-6.1 Sol | Claude Sonnet 5.5 | Gemini 3.8 Flash (GA)'));
    out.push(row('lab-linimasa-rilis', 'terbaru per 2026-12-24 (R44)', M.BESAR.map((v) => M.terbaru(L, v, '2026-12-24').model).join(' | '), 'GPT-6.3 Astra | Claude Opus 5.6 / Sonnet 5.6 | Gemini Helium (GA)'));
    // lab-tier-keluarga
    const T = Object.fromEntries(D.snapshot_tier.baris.map((b) => [b.id_api, b])), as = T['gpt-6.3-astra'], lu = T['gpt-6-luna'];
    out.push(row('lab-tier-keluarga', 'rasio harga Astra:Luna input = output (R44: 80, 80)', as.harga_input / lu.harga_input + as.harga_output / lu.harga_output, 160, 1e-9));
    out.push(row('lab-tier-keluarga', 'harga campuran 3:1 Astra (R44: 16,0)', M.campuran(as.harga_input, as.harga_output), 16, 1e-12));
    out.push(row('lab-tier-keluarga', 'harga campuran 3:1 Haiku 5.5 (R44: 0,2)', M.campuran(T['claude-haiku-5-5'].harga_input, T['claude-haiku-5-5'].harga_output), 0.2, 1e-12));
    out.push(row('lab-tier-keluarga', 'selisih ECI Astra − Luna (R44: 17,8)', as.eci.eci - lu.eci.eci, 17.8, 1e-6));
    out.push(row('lab-tier-keluarga', 'pWin Astra vs Luna (R44: 0,6553)', M.pwin(as.arena.rating, lu.arena.rating), 0.6553, 5e-5));
    out.push(row('lab-tier-keluarga', 'pWin Fable 5.2 vs Haiku 5.5 (R44: 0,6154)', M.pwin(T['claude-fable-5-2'].arena.rating, T['claude-haiku-5-5'].arena.rating), 0.6154, 5e-5));
    out.push(row('lab-tier-keluarga', 'rasio harga Carbon:Helium input (R44: 2,6667)', T['gemini-4-carbon'].harga_input / T['gemini-helium'].harga_input, 2.6667, 5e-5));
    out.push(row('lab-tier-keluarga', 'log10(80) (R44: 1,9031)', Math.log10(80), 1.9031, 5e-5));
    // lab-resmi-atau-spekulasi
    const K = Object.fromEntries(D.klaim_berlabel.baris.map((b) => [b.id, b])), k15 = D.kuis_urutan.id.map((id) => K[id].label);
    out.push(row('lab-resmi-atau-spekulasi', 'kunci 15 soal = resmi, terukur, spekulasi ×5 (R44)', k15.join(','), Array(5).fill('resmi,terukur,spekulasi').join(',')));
    out.push(row('lab-resmi-atau-spekulasi', 'skor bila semua "resmi" (R44: 5/15)', M.skor(k15, k15.map(() => 'resmi')), 5, 0));
    const tukar = { resmi: 'terukur', terukur: 'resmi', spekulasi: 'spekulasi' };
    out.push(row('lab-resmi-atau-spekulasi', 'skor bila resmi dan terukur tertukar (R44: 5/15)', M.skor(k15, k15.map((x) => tukar[x])), 5, 0));
    out.push(row('lab-resmi-atau-spekulasi', 'skor bila semua benar (R44: 15/15)', M.skor(k15, k15), 15, 0));
    const lab = { resmi: 0, terukur: 0, spekulasi: 0 }, kz = { resmi: 0, terukur: 0, spekulasi: 0 }; D.klaim_berlabel.baris.forEach((b) => { lab[b.label]++; if (b.kuis) kz[b.label]++; });
    out.push(row('lab-resmi-atau-spekulasi', 'klaim per label seluruh tabel (R44: 71/21/20)', `${lab.resmi}/${lab.terukur}/${lab.spekulasi}`, '71/21/20'));
    out.push(row('lab-resmi-atau-spekulasi', 'klaim kuis per label (R44: resmi 24, spekulasi 14, terukur 7)', `${kz.resmi}/${kz.terukur}/${kz.spekulasi}`, '24/7/14'));
    out.push(row('lab-resmi-atau-spekulasi', 'acak 45 klaim (mulberry32 seed 44) adalah permutasi', urutanKuis('semua').slice().sort().join(',') === D.klaim_berlabel.baris.filter((b) => b.kuis).map((b) => b.id).sort().join(',') ? 1 : 0, 1, 0));
    // hero (tabel Anthropic 4 Des 2026)
    out.push(row('hero-m44', 'ΔAECI GPT-4o → o3 (R44: +22)', HERO[3].e - HERO[0].e, 22, 1e-9));
    out.push(row('hero-m44', 'ΔL GPT-4o → o3 (R44: −0,002)', HERO[3].L - HERO[0].L, -0.002, 1e-9));
    out.push(row('hero-m44', 'ΔL o3 → GPT-4.5 (R44: −0,026) dan ΔAECI (−12)', (HERO[2].L - HERO[3].L) * 1000 + (HERO[2].e - HERO[3].e), -26 - 12, 1e-6));
    return out;
  };
})();
