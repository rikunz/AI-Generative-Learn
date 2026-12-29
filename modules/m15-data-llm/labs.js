/* =========================================================================
   M15 · Data untuk LLM — hero, lima lab, simulasi Gambar 15.5, dan selftest.
   Sumber angka:
   - lab-pabrik-data-3d + hero: jejak per dokumen dari code/pipeline_mini.py (out/pipeline_trace.json, dipadatkan di
     bawah sebagai TRACE; ILUSTRATIF) + tiga titik jangkar RefinedWeb dan dua titik DCLM (bersumber, R15 §2.2).
   - lab-minhash: skema kursus FNV-1a → fmix32 → (a·h + b) mod 2³², a/b dari mulberry32 (seed 1948), dihitung di browser;
     vektor uji = code/minhash_dari_nol.py bagian 4 (= sidecar R15 minhash_lsh.skema_kursus).
   - lab-filter-ambang: model normal ILUSTRATIF (R15 §7.4), Φ dari SIM.normCdf (presisi tinggi).
   - lab-kontaminasi: TXT.mini.corpus(20000, 1) (kembar Python bahasa_mini) + 24 soal; kembar code/kontaminasi_mini.py.
   - lab-kalkulator-korpus: aritmetika dari preset bersumber (R15 §5.2, sidecar kalkulator_korpus).
   Selftest: VAI.m15.selftest().
   ========================================================================= */
(function () {
  'use strict';
  VAI.m15 = VAI.m15 || {};
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  /** angka gaya Indonesia: titik ribuan, koma desimal */
  const nf = (v, d = 0) => (isFinite(v) ? Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }) : '—');
  /** desimal tetap: fx(0.5, 3) → "0,500" */
  const fx = (v, d) => { if (!isFinite(v)) return '—'; const r = Math.abs(v) < 0.5 * 10 ** -d ? 0 : v; const [ip, dp] = Math.abs(r).toFixed(d).split('.'); return (r < 0 ? '−' : '') + ip.replace(/\B(?=(\d{3})+(?!\d))/g, '.') + (dp ? ',' + dp : ''); };
  /** buang nol di ujung desimal: "1,30" → "1,3", "2,00" → "2" */
  const trim0 = (s) => (s.includes(',') ? s.replace(/0+$/, '').replace(/,$/, '') : s);
  const pct = (v, d = 1) => fx(100 * v, d) + '%';
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  /** byte desimal: 62,4 TB */
  const bytesFmt = (b) => { if (!isFinite(b)) return '—'; const u = [[1e15, 'PB'], [1e12, 'TB'], [1e9, 'GB'], [1e6, 'MB'], [1e3, 'KB']]; for (const [k, n] of u) if (b >= k) { const x = b / k; return fx(x, x >= 100 ? 0 : x >= 10 ? 1 : 2) + ' ' + n; } return nf(b) + ' byte'; };
  /** jumlah token/kata besar: 15,6T · 294,9 miliar · 142.615 */
  const countFmt = (n) => { if (!isFinite(n)) return '—'; if (n >= 1e12) return trim0(fx(n / 1e12, n >= 1e13 ? 1 : 2)) + 'T'; if (n >= 1e9) return trim0(fx(n / 1e9, n >= 1e11 ? 1 : 2)) + ' miliar'; if (n >= 1e6) return trim0(fx(n / 1e6, 2)) + ' juta'; return nf(Math.round(n)); };
  const timeFmt = (s) => { if (!isFinite(s)) return '—'; if (s < 1) return fx(s * 1000, s < 0.01 ? 2 : 0) + ' ms'; if (s < 60) return fx(s, 1) + ' s'; if (s < 3600) return fx(s / 60, 1) + ' menit'; if (s < 172800) return fx(s / 3600, 1) + ' jam'; return fx(s / 86400, 1) + ' hari'; };

  /* =====================================================================
     DATA BERSAMA — jejak pipeline_mini.py (dijalankan 25 Des 2026, datasketch 2.1.0)
     labels: b baik · p pii · d duplikat · h hampir · e inggris · s spam · k pendek (urutan korpus)
     m: tahap dibuang (2 bahasa, 3 dedup persis, 4 dedup hampir, 5 filter kualitas, - lolos)
     q: alasan filter kualitas (w jumlah kata, t tanda baca akhir, s rasio simbol)
     ===================================================================== */
  const TRACE = {"labels":"behbebbbbpbpebhbedbbhkdkbhbbbedbpbebbhskbbpbkebbhhsbbbbbdsebbbdpbbbedhbbbsbbbspbbbbpbhbbhbkdbpbdpbebdeeebbdshbddsbebbbbekbpbbbbhbbshbkdshsebbbbbhdbhdebbbbbbdbbhbdbbbbdbbkpbhbpepppbedhsbbbsbsbkbbdkbhbsbebbbbbsbb","t":{"0.5":{"m":"-2--2-------2---2----542-4---2-4--2--452----52----44-----42--------24----3---4-----------454------2-4222--33-4--3-2---425----3-4--3444-3-32--43----4324---4343--23---434-4--4--2----2-43---343-4--4244-3-2--4443--","q":"---------------------t----------------s-----w---------------------------------------------w-----------------------------w-----------------------------------------------------------------------------------------","byte":[101036,64386,56852,49954,39587,38715,38244],"token":38370,"shard":10,"pii":45,"br":[25,5],"tolak":7},"0.6":{"m":"-2--2-------2---2----542-4---2-4--2--452----52----44-----42--------24----3---4-----------454------2-4222--33-4--3-2----25----3-4--3445-3-32--43----4324---4343--23---434-5-----2----2-43---343-5--4244-3-2--4443--","q":"---------------------t----------------s-----w---------------------------------------------w-----------------------------w------------w-----------------------------------w---------------------w------------------","byte":[101036,64386,56852,49954,40452,39280,38809],"token":38937,"shard":10,"pii":45,"br":[18,7],"tolak":2},"0.7":{"m":"-2--2-------2---2----542-4---2-4--2--452----52----44-----42--------24----3---4-----------454------2-4222--33-4--3-2----25----3-4--3445-3-32---3----4324---43-3--23---434-5-----2----2-43---343-5--424--3-2--4443--","q":"---------------------t----------------s-----w---------------------------------------------w-----------------------------w------------w-----------------------------------w---------------------w------------------","byte":[101036,64386,56852,49954,41250,40078,39607],"token":39738,"shard":10,"pii":45,"br":[14,9],"tolak":0},"0.8":{"m":"-2--2-------2---2----5-2-----2----2---52----52----4------42--------2-----3---4------------5-------2--222--33----3-2----25----3-4--3--5-3-32---3----432-----3-3--23----3--5-----2----2-43---343-5---2---3-2-----3--","q":"---------------------t----------------s-----w---------------------------------------------w-----------------------------w------------w-----------------------------------w---------------------w------------------","byte":[101036,64386,56852,49954,47401,46229,45758],"token":45910,"shard":12,"pii":45,"br":[9,13],"tolak":4},"0.9":{"m":"-2--2-------2---2----5-2-----2----2---52----52----4------42--------2-----3---4------------5-------2--222--33----3-2----25----3----3--5-3-32---3-----32-----3-3--23----3--5-----2----2--3---3-3-5---2---3-2-----3--","q":"---------------------t----------------s-----w---------------------------------------------w-----------------------------w------------w-----------------------------------w---------------------w------------------","byte":[101036,64386,56852,49954,48695,47523,47052],"token":47208,"shard":12,"pii":45,"br":[5,25],"tolak":0}}};
  const LAB = { b: 'baik', p: 'ber-PII', d: 'duplikat', h: 'hampir-duplikat', e: 'Inggris', s: 'spam', k: 'pendek' };
  const LCOL = { b: '--green', p: '--yellow', d: '--violet', h: '--orange', e: '--cyan', s: '--red', k: '--muted' };
  const LKEYS = ['b', 'p', 'd', 'h', 'e', 's', 'k'];
  const TAHAP = ['0 mentah (HTML)', '1 ekstrak teks', '2 deteksi bahasa', '3 dedup persis', '4 dedup hampir', '5 filter kualitas', '6 hapus PII'];
  /** jumlah dokumen per tahap 0..6 dari string m (dokumen hidup di tahap j bila tahap matinya > j) */
  const stageCounts = (m) => { const out = []; for (let j = 0; j <= 6; j++) { let n = 0; for (const ch of m) { const d = ch === '-' ? 9 : +ch; if (d > j) n++; } out.push(n); } return out; };
  const composition = (m, j) => { const o = {}; LKEYS.forEach((k) => (o[k] = 0)); for (let i = 0; i < m.length; i++) { const d = m[i] === '-' ? 9 : +m[i]; if (d > j) o[TRACE.labels[i]]++; } return o; };

  /* =====================================================================
     HERO — 210 dokumen korpus mainan menyusut tahap demi tahap (ambang 0,7)
     ===================================================================== */
  VAI.lab('hero-m15', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', '210 dokumen korpus mainan sebagai kotak berwarna; tiap tahap pipeline membuang sebagian sampai tersisa 131');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'korpus mainan pipeline_mini.py · ilustratif, dihitung'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), T = TRACE.t['0.7'], counts = stageCounts(T.m), N = TRACE.labels.length;
    const death = Array.from(T.m, (ch) => (ch === '-' ? 9 : +ch));
    let w = 300, h = 300, tt = 0, last = 0, running = !reduced(), visible = true; const STEP = 1.7;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const th = Plot.theme(), stage = running ? Math.floor(tt / STEP) % 9 : 8, s = Math.min(6, Math.max(0, stage - 1)), frac = running ? (tt % STEP) / STEP : 1;
      ctx.clearRect(0, 0, w, h);
      const top = 58, bot = 86, cols = 15, rows = 14, cell = Math.max(6, Math.min((w - 32) / cols, (h - top - bot) / rows)), gx = (w - cell * cols) / 2, gy = top + Math.max(0, (h - top - bot - cell * rows) / 2);
      Plot.text(ctx, Plot.fitText(ctx, [`tahap ${TAHAP[s]}`, TAHAP[s]], w - 24, { size: 13, weight: 650, theme: th }), 14, 24, { theme: th, size: 13, weight: 650, color: th.ink2 });
      Plot.text(ctx, `${counts[0]} → ${counts[s]} dokumen`, 14, 46, { theme: th, size: 17, weight: 750, color: th.accent });
      for (let i = 0; i < N; i++) {
        const x = gx + (i % cols) * cell, y = gy + Math.floor(i / cols) * cell, d = death[i], col = th[{ b: 'green', p: 'yellow', d: 'violet', h: 'orange', e: 'cyan', s: 'red', k: 'muted' }[TRACE.labels[i]]];
        const dead = d <= s, dying = d === s && stage >= 1 && stage <= 7;
        ctx.globalAlpha = dead ? (dying ? Math.max(0.12, 1 - frac * 1.6) : 0.12) : 0.92; ctx.fillStyle = col;
        Plot.rrect(ctx, x + 1, y + 1, cell - 2, cell - 2, Math.min(3, cell / 4)); ctx.fill();
        if (dying && frac < 0.7) { ctx.globalAlpha = 1; ctx.strokeStyle = th.red; ctx.lineWidth = 1.5; Plot.rrect(ctx, x + 1, y + 1, cell - 2, cell - 2, Math.min(3, cell / 4)); ctx.stroke(); }
      }
      ctx.globalAlpha = 1;
      const items = LKEYS.map((k) => ({ label: LAB[k], color: th[{ b: 'green', p: 'yellow', d: 'violet', h: 'orange', e: 'cyan', s: 'red', k: 'muted' }[k]], mark: 'box' }));
      Plot.legendWrap(ctx, items, 12, h - bot + 16, w - 24, th);
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    const loop = (now) => { if (!running || !visible) return; const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now; tt += dt; draw(); requestAnimationFrame(loop); };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) { last = 0; requestAnimationFrame(loop); } }).observe(el);
    size(); draw(); if (running) requestAnimationFrame(loop);
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Pabrik Pipeline Data (3D): paket = dokumen; jatuh ke tempat sampah stasiun tempat ia dibuang
     ===================================================================== */
  const STB = [
    { nama: 'Ambil', tujuan: 'Mengunduh arsip crawl (WARC/WET) dan menyaring URL.', param: 'Korpus mainan dibangkitkan generator, jadi tidak ada filter URL. Produksi: blocklist domain + skor URL (RefinedWeb); Llama 3 membuang domain berisi banyak PII dan konten dewasa.', kode: 'docs = make_corpus()     # 210 pasangan (label, html), seed 1948' },
    { nama: 'Ekstrak teks', tujuan: 'Mengubah HTML menjadi teks utama.', param: 'Buang &lt;script&gt;/&lt;style&gt;, tag blok jadi baris baru, tag lain dibuang. Produksi: trafilatura (RefinedWeb), resiliparse (DCLM).', kode: 'h = re.sub(r"(?is)<(script|style).*?</\\1>", " ", h)\nh = re.sub(r"(?i)</?(p|div|br|li|h[1-6])[^>]*>", "\\n", h)\nteks = html.unescape(re.sub(r"<[^>]+>", " ", h))' },
    { nama: 'Deteksi bahasa', tujuan: 'Menyimpan hanya teks berbahasa target.', param: 'Rasio kata fungsi Indonesia vs Inggris, minimal 0,05. Produksi: classifier fastText (CCNet, 176 bahasa).', kode: 'i = sum(x in ID_SW for x in w) / n   # kata fungsi Indonesia\ne = sum(x in EN_SW for x in w) / n\nreturn "id" if i > e and i >= 0.05 else ("en" if e > i else "lain")' },
    { nama: 'Dedup persis', tujuan: 'Membuang salinan persis.', param: 'sha256 teks yang dinormalkan (huruf kecil, spasi tunggal); dokumen pertama disimpan.', kode: 'hsh = hashlib.sha256(norm(t).encode("utf-8")).hexdigest()\nif hsh in seen: buang\nelse: seen.add(hsh)' },
    { nama: 'Dedup hampir', tujuan: 'Membuang hampir-duplikat dan templat.', param: 'Shingle 3 kata, MinHash K = 128, MinHashLSH(threshold) → (b, r), lalu verifikasi Jaccard eksak ≥ ambang.', kode: 'm = MinHash(num_perm=128)\nfor s in S: m.update(s.encode("utf-8"))\nfor c in lsh.query(m):\n    if jaccard(S, sh[c]) >= threshold: buang' },
    { nama: 'Filter kualitas', tujuan: 'Membuang teks rusak, spam, dan dokumen terlalu pendek.', param: '20–100.000 kata; panjang kata rata-rata 3–10; rasio simbol (#, ..., !) ≤ 0,1; baris berulang ≤ 30%; ≥ 50% baris berakhir tanda baca.', kode: 'if not (20 <= n <= 100_000): return False, "jumlah kata"\nif sum(t.count(s) for s in ["#", "...", "!"]) / n > 0.1:\n    return False, "rasio simbol"' },
    { nama: 'Hapus PII', tujuan: 'Mengganti data pribadi dengan tag.', param: 'Regex email, telepon 08xx/+62, NIK 16 digit → &lt;EMAIL&gt;, &lt;TELEPON&gt;, &lt;NIK&gt;. Dokumen tidak dibuang, isinya diubah.', kode: '("<EMAIL>", r"[\\w.+-]+@[\\w-]+\\.[\\w.]+")\n("<TELEPON>", r"(\\+62|0)8\\d{1,3}[- ]?\\d{3,4}[- ]?\\d{3,4}")\n("<NIK>", r"\\b\\d{16}\\b")' },
    { nama: 'Token + shard', tujuan: 'Teks → ID → berkas biner + manifest.', param: 'Tokenizer byte UTF-8 + EOS 256 (257 ID → uint16); shard 4.096 token lewat llm_mini.data.', kode: 'toks = [list(t.encode("utf-8")) + [256] for t in dok]\ndata.write_split(toks, out, "train", 4096, data.dtype_for_vocab(257))' },
  ];
  const GATE_A = [
    { nama: 'Ambil · ekstrak · bahasa', short: 'G1', keep: 96, sisa: '48%', info: 'Filter URL, ekstraksi trafilatura, deteksi bahasa fastText. Hasil RW-Raw = 48% dokumen Common Crawl; 58,20% dokumen CC terdeteksi Inggris.' },
    { nama: 'Filter dokumen & baris', short: 'G2', keep: 46, sisa: '23%', info: 'Penghapusan repetisi (heuristik Gopher), filter dokumen, koreksi per baris. Hasil RW-Filtered = 23%.' },
    { nama: 'Dedup fuzzy + persis', short: 'G3', keep: 22, sisa: '≈ 11%', info: 'MinHash 5-gram token GPT-2, 9.000 hash = 450 pita × 20 baris; lalu dedup substring persis. Paper: "nearly 90%" dokumen awal terbuang; ≈ 11% adalah pembulatan kursus.' },
  ];
  const GATE_C = [{ nama: 'Heuristik → dedup Bloom → fastText 10%', short: 'DCLM', keep: 3, sisa: '1,58%', info: 'DCLM-Pool 240T token (200 miliar dokumen, 370 TB gzip) → DCLM-Baseline 3,8T token: 3,8 / 240 = 1,58%. Tahap antara (Figure 4 paper) berupa gambar dan tidak dikutip; 200 bola × 1,58% ≈ 3 bola.' }];

  /** model pabrik untuk satu mode: stasiun (lajur belakang → depan, posisi x, lebar, posisi lintasan s) + nasib tiap paket */
  const PATH = { x0: -1.7, x1: 8.4, zb: -1.5, zf: 1.5 }, PLEN = (PATH.x1 - PATH.x0) * 2 + (PATH.zf - PATH.zb);
  const sOf = (row, x) => (row === 'b' ? x - PATH.x0 : (PATH.x1 - PATH.x0) + (PATH.zf - PATH.zb) + (PATH.x1 - x));
  const pathAt = (sv, y) => { const L1 = PATH.x1 - PATH.x0, L2 = PATH.zf - PATH.zb; if (sv <= L1) return [PATH.x0 + sv, y, PATH.zb]; if (sv <= L1 + L2) return [PATH.x1, y, PATH.zb + (sv - L1)]; return [PATH.x1 - (sv - L1 - L2), y, PATH.zf]; };
  const pabrikModel = (mode, thr) => {
    if (mode === 'B') {
      const T = TRACE.t[thr], xs = [0, 2.3, 4.6, 6.9, 6.9, 4.6, 2.3, 0];
      const st = STB.map((s, i) => { const row = i < 4 ? 'b' : 'f'; return { x: xs[i], row, w: 1.5, s: sOf(row, xs[i]), nama: s.nama, short: String(i + 1) }; });
      const fate = Array.from(T.m, (ch) => (ch === '-' ? -1 : +ch)), lab = Array.from(TRACE.labels);
      return { st, fate, lab, N: fate.length, T };
    }
    const G = mode === 'A' ? GATE_A : GATE_C, geo = mode === 'A' ? [['b', 1.4, 3.0], ['b', 6.0, 2.4], ['f', 4.6, 2.6]] : [['b', 3.4, 6.6]];
    const st = G.map((g, i) => ({ row: geo[i][0], x: geo[i][1], w: geo[i][2], s: sOf(geo[i][0], geo[i][1]), nama: g.nama, short: g.short })), fate = [], N = 200; let alive = N;
    G.forEach((g, i) => { const drop = alive - g.keep; for (let k = 0; k < drop; k++) fate.push(i); alive = g.keep; });
    while (fate.length < N) fate.push(-1);
    // sebar urutan: paket yang dibuang diselang-seling dengan yang lolos (deterministik)
    const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => ((a * 73) % N) - ((b * 73) % N));
    return { st, fate: order.map((i) => fate[i]), lab: null, N };
  };
  VAI.m15._pabrikModel = pabrikModel;

  VAI.lab('lab-pabrik-data-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const H = window.innerWidth < 560 ? 290 : window.innerWidth < 760 ? 340 : 430;
    const v = V3.create(host, { height: H, grid: { size: 18, div: 18, y: -1.0 }, camera: [3.4, 9, 9], target: [3.4, -0.3, 0], help: 'Seret: putar · Scroll: zoom · Klik stasiun: detail' });
    let mode = 'B', sel = -1, model = null, sph = null, labs = {}, P = [], tCycle = 0, T = 0;
    const thrVal = () => fx(+c('thr').value / 10, 1), thrKey = () => String(+c('thr').value / 10);
    const narrow = () => host.clientWidth < 560;
    const VX = 3.0, RATE = 32, Y0 = -0.3, LIFT = 0.55, MOVE = 0.35, BINZ = 3.05;
    const binSlot = (s, k) => { const layer = Math.floor(k / 20), q = k % 20, zc = s.row === 'b' ? -BINZ : BINZ; return [s.x - 0.42 + (q % 5) * 0.21, -0.82 + layer * 0.17, zc - 0.31 + Math.floor(q / 5) * 0.21]; };
    const pileSlot = (zc, k) => { const layer = Math.floor(k / 42), q = k % 42; return [-3.35 + (q % 7) * 0.19, -0.82 + layer * 0.17, zc - 0.55 + Math.floor(q / 7) * 0.19]; };
    const colorOf = (i) => (mode === 'B' && c('color').checked ? LCOL[model.lab[i]] : '--accent');
    const tipOf = (i) => { const f = model.fate[i], where = f < 0 ? 'lolos sampai akhir' : 'dibuang di ' + model.st[f].nama.toLowerCase(); return mode === 'B' ? `<b>Dokumen #${i}</b> · ${LAB[model.lab[i]]}<br>${where}${f === 5 ? ' (' + { w: 'jumlah kata', t: 'tanda baca akhir', s: 'rasio simbol' }[model.T.q[i]] + ')' : ''}` : `<b>Paket #${i}</b> (0,5% ${mode === 'A' ? 'dokumen' : 'token'})<br>${where}`; };
    const stLabel = (s, i, nar) => (nar ? s.short : (mode === 'B' ? `${i + 1} ${s.nama}` : s.nama));
    const build = () => {
      v.clear(); labs = {};
      model = pabrikModel(mode, thrKey());
      const st = model.st, nar = narrow(), Lx = PATH.x1 - PATH.x0;
      // ban berjalan: lajur belakang → belokan → lajur depan
      v.box({ size: [Lx + 0.7, 0.06, 0.7], pos: [(PATH.x0 + PATH.x1) / 2, Y0 - 0.12, PATH.zb], color: '--line-2', opacity: 0.9, edges: false });
      v.box({ size: [0.7, 0.06, PATH.zf - PATH.zb + 0.7], pos: [PATH.x1, Y0 - 0.12, 0], color: '--line-2', opacity: 0.9, edges: false });
      v.box({ size: [Lx + 0.7, 0.06, 0.7], pos: [(PATH.x0 + PATH.x1) / 2, Y0 - 0.12, PATH.zf], color: '--line-2', opacity: 0.9, edges: false });
      v.arrow([PATH.x1 + 0.55, Y0, PATH.zb + 0.4], [PATH.x1 + 0.55, Y0, PATH.zf - 0.4], { color: '--muted', head: 0.3, headW: 0.18 });
      v.box({ size: [1.5, 0.06, 1.3], pos: [-2.78, -0.92, PATH.zb], color: '--cyan', opacity: 0.25, edges: true, tip: mode === 'B' ? '<b>Korpus mentah</b><br>210 dokumen HTML buatan' : mode === 'A' ? '<b>Common Crawl</b><br>200 bola = 100% dokumen' : '<b>DCLM-Pool</b><br>200 bola = 240T token' });
      v.box({ size: [1.5, 0.06, 1.3], pos: [-2.78, -0.92, PATH.zf], color: '--green', opacity: 0.25, edges: true, tip: '<b>Keluaran</b><br>yang lolos semua stasiun' });
      labs.src = v.label(nar ? 'mentah' : (mode === 'B' ? 'korpus mentah' : mode === 'A' ? 'Common Crawl' : 'DCLM-Pool'), [-2.78, Y0, PATH.zb - 1.05], { cls: 'small' });
      st.forEach((s, i) => {
        const zs = s.row === 'b' ? PATH.zb : PATH.zf, zb = s.row === 'b' ? -BINZ : BINZ;
        v.box({ size: [s.w, 1.1, 1.2], pos: [s.x, 0.1, zs], color: '--cyan', opacity: sel === i ? 0.5 : 0.2, edgeColor: sel === i ? '--accent' : '--ink', edgeOpacity: sel === i ? 0.95 : 0.35, tip: `<b>${s.nama}</b><br>klik untuk detail`, onClick: () => { sel = sel === i ? -1 : i; build(); info(); } });
        v.box({ size: [Math.min(s.w, 1.25), 0.55, 1.0], pos: [s.x, -0.7, zb], color: '--red', opacity: 0.12, edgeColor: '--red', edgeOpacity: 0.5, tip: `<b>Tempat sampah</b> · ${s.nama}` });
        labs['st' + i] = v.label(stLabel(s, i, nar), [s.x, Y0, s.row === 'b' ? -0.5 : 0.5], { cls: 'small' });
        labs['bin' + i] = v.label('−0', [s.x, 0.15, zb], { cls: 'plain small' });
      });
      labs.out = v.label('0', [-2.78, Y0, PATH.zf - 1.05], { cls: 'small' });
      // paket
      P = []; const binCount = st.map(() => 0); let outCount = 0;
      for (let i = 0; i < model.N; i++) {
        const f = model.fate[i], tRel = i / RATE, sT = f < 0 ? PLEN : st[f].s, tReach = tRel + MOVE + sT / VX, slot = f < 0 ? pileSlot(PATH.zf, outCount++) : binSlot(st[f], binCount[f]++);
        P.push({ f, tRel, sT, tReach, slot, from: pathAt(sT, Y0), src: pileSlot(PATH.zb, model.N - 1 - i) });
      }
      tCycle = (model.N - 1) / RATE + MOVE + PLEN / VX + LIFT + 2.6;
      sph = v.spheres(P.map((p, i) => ({ pos: p.src, color: colorOf(i), tip: tipOf(i) })), { r: 0.08 });
      T = reduced() ? tCycle - 2.5 : 0;
      place(true);
      v.fit(null, 1.02, [0, 1.2, 1]);
    };
    const pos = new Float32Array(3 * 210), start = pathAt(0, Y0);
    let lastCounts = '';
    const place = (force) => {
      const st = model.st, cnt = st.map(() => 0); let out = 0;
      for (let i = 0; i < P.length; i++) {
        const p = P[i]; let q;
        if (T < p.tRel) q = p.src;
        else if (T < p.tRel + MOVE) { const u = (T - p.tRel) / MOVE; q = [p.src[0] + (start[0] - p.src[0]) * u, p.src[1] + (Y0 - p.src[1]) * u + Math.sin(Math.PI * u) * 0.35, p.src[2] + (start[2] - p.src[2]) * u]; }
        else if (T < p.tReach) q = pathAt((T - p.tRel - MOVE) * VX, Y0);
        else { const u = Math.min(1, (T - p.tReach) / LIFT), e = u * u * (3 - 2 * u); q = [p.from[0] + (p.slot[0] - p.from[0]) * e, Y0 + (p.slot[1] - Y0) * e + Math.sin(Math.PI * u) * 0.45, p.from[2] + (p.slot[2] - p.from[2]) * e]; if (p.f < 0) out++; else cnt[p.f]++; }
        pos[3 * i] = q[0]; pos[3 * i + 1] = q[1]; pos[3 * i + 2] = q[2];
      }
      sph.setPositions(pos.subarray(0, 3 * P.length));
      const key = cnt.join(',') + '|' + out;
      if (force || key !== lastCounts) { lastCounts = key; st.forEach((_, i) => labs['bin' + i].set('−' + cnt[i])); labs.out.set(mode === 'B' ? `lolos ${out} dok` : `lolos ${out} bola`); }
    };
    if (v) v.onFrame((dt) => { if (reduced() || !model) return; T += dt * +c('speed').value; if (T > tCycle) T = 0; place(false); });
    const info = () => {
      const pan = r('info');
      if (mode === 'B') {
        const T0 = TRACE.t[thrKey()], cnt = stageCounts(T0.m), masuk = [210, 210, 210, cnt[2], cnt[3], cnt[4], cnt[5], cnt[6]], sisa = [210, 210, cnt[2], cnt[3], cnt[4], cnt[5], cnt[6], cnt[6]];
        let h = `<h4>Stasiun · ambang ${thrVal()}</h4><table class="m15-st"><tr><th>Stasiun</th><th class="r">masuk</th><th class="r">buang</th><th class="r">sisa</th></tr>`;
        STB.forEach((s, i) => { h += `<tr class="${sel === i ? 'on' : ''}"><td>${i + 1} ${s.nama}</td><td class="r">${masuk[i]}</td><td class="r">${masuk[i] - sisa[i]}</td><td class="r">${sisa[i]}</td></tr>`; });
        h += '</table>';
        if (sel >= 0) {
          const s = STB[sel], drop = {}; LKEYS.forEach((k) => (drop[k] = 0));
          for (let i = 0; i < 210; i++) if (+T0.m[i] === sel) drop[TRACE.labels[i]]++;
          const parts = LKEYS.filter((k) => drop[k]).map((k) => `${drop[k]} ${LAB[k]}`).join(', ');
          let extra = '';
          if (sel === 1) extra = `<p class="small">Byte: ${nf(T0.byte[0])} → ${nf(T0.byte[1])} (${pct(1 - T0.byte[1] / T0.byte[0])} terbuang), dokumen tidak berkurang.</p>`;
          if (sel === 4) extra = `<p class="small">(b, r) = (${T0.br[0]}, ${T0.br[1]}); kandidat LSH yang ditolak verifikasi Jaccard: ${T0.tolak}.</p>`;
          if (sel === 5) { const q = { w: 0, t: 0, s: 0 }; for (let i = 0; i < 210; i++) if (T0.q[i] !== '-') q[T0.q[i]]++; extra = `<p class="small">Alasan: jumlah kata ${q.w}, tanda baca akhir ${q.t}, rasio simbol ${q.s}.</p>`; }
          if (sel === 6) extra = `<p class="small">${T0.pii} kemunculan diganti tag; byte ${nf(T0.byte[5])} → ${nf(T0.byte[6])}.</p>`;
          if (sel === 7) extra = `<p class="small">${nf(T0.token)} token (byte + EOS) → ${T0.shard} shard.</p>`;
          h += `<h4 style="margin-top:10px">${sel + 1} · ${s.nama}</h4><p class="small"><b>Tujuan:</b> ${s.tujuan}<br><b>Parameter:</b> ${s.param}</p><p class="small"><b>Dibuang:</b> ${parts || 'tidak ada'}</p>${extra}<pre>${esc(s.kode)}</pre>`;
        } else h += '<p class="small muted mb0">Klik stasiun di kanvas untuk tujuan, parameter, dan potongan kodenya.</p>';
        h += `<div class="m15-key">${LKEYS.map((k) => `<span><i style="background:var(${LCOL[k]})"></i>${LAB[k]}</span>`).join('')}</div>`;
        pan.innerHTML = h;
      } else {
        const G = mode === 'A' ? GATE_A : GATE_C;
        let h = `<h4>${mode === 'A' ? 'RefinedWeb · % dokumen Common Crawl' : 'DCLM · % token pool'}</h4><table class="m15-st"><tr><th>Gerbang</th><th class="r">bola sisa</th><th class="r">sisa</th></tr><tr><td>awal</td><td class="r">200</td><td class="r">100%</td></tr>`;
        G.forEach((g, i) => { h += `<tr class="${sel === i ? 'on' : ''}"><td>${g.nama}</td><td class="r">${g.keep}</td><td class="r">${g.sisa}</td></tr>`; });
        h += '</table>';
        h += sel >= 0 && G[sel] ? `<p class="small" style="margin-top:8px"><b>${G[sel].nama}:</b> ${G[sel].info}</p>` : `<p class="small muted">Angka per stasiun di dalam gerbang tidak dipublikasikan sebagai teks; hanya titik jangkar ini yang bersumber. Klik gerbang untuk detail.</p>`;
        pan.innerHTML = h;
      }
    };
    const readout = () => {
      const out = r('out');
      if (mode === 'B') {
        const T0 = TRACE.t[thrKey()], cnt = stageCounts(T0.m), comp = composition(T0.m, 6);
        out.innerHTML = stat(`${cnt[6]} / 210`, `dokumen tersisa (${pct(cnt[6] / 210)})`, 'acc') + stat(pct(T0.byte[6] / T0.byte[0]), `byte tersisa (${nf(T0.byte[6])})`, 'cyan') + stat(nf(T0.token), `token · ${T0.shard} shard`) + stat(`${comp.k} / 10`, 'dokumen pendek tersisa') + stat(`(${T0.br[0]}, ${T0.br[1]})`, 'pita × baris LSH');
      } else if (mode === 'A') out.innerHTML = stat('100% → 48% → 23% → ≈ 11%', 'dokumen RefinedWeb (bersumber)', 'acc') + stat('22 / 200', 'bola tersisa') + stat('"nearly 90%"', 'terbuang (keterangan Figure 2)');
      else out.innerHTML = stat('240T → 3,8T', 'token DCLM (bersumber)', 'acc') + stat('1,58%', 'token tersisa') + stat('3 / 200', 'bola tersisa');
      const src = r('src');
      if (mode === 'B') { src.dataset.sumber = 'code/pipeline_mini.py (seed 1948, Bahasa Mini corpus(3000, 7), datasketch 2.1.0)'; src.dataset.tanggal = 'dijalankan 25 Des 2026'; }
      else if (mode === 'A') { src.dataset.sumber = 'Penedo dkk. 2023, arXiv 2306.01116 §3 + keterangan Figure 2'; src.dataset.tanggal = 'dicek riset 24 Des 2026'; }
      else { src.dataset.sumber = 'Li dkk. 2024, arXiv 2406.11794 (DCLM)'; src.dataset.tanggal = 'dicek riset 24 Des 2026'; }
      src.innerHTML = `<span class="sd-k">Sumber</span><span>${esc(src.dataset.sumber)}</span><span class="sd-k">Tanggal</span><span>${esc(src.dataset.tanggal)}</span>`;
      r('cap').innerHTML = mode === 'B' ? 'Mode korpus mainan: 1 bola = 1 dokumen (<span class="m15-ilus">ilustratif</span>, dihitung <code>pipeline_mini.py</code>). Aliran: lajur belakang kiri → kanan, berbelok, lajur depan kanan → kiri. Kiri belakang: korpus mentah; kiri depan: yang lolos.' : mode === 'A' ? 'Mode RefinedWeb: 1 bola = 0,5% dokumen Common Crawl (<span class="m15-src">bersumber</span>). Tiga gerbang gabungan; isi tiap gerbang tidak punya angka terpisah.' : 'Mode DCLM: 1 bola = 0,5% token pool (<span class="m15-src">bersumber</span>). Hanya titik awal dan akhir yang dipublikasikan sebagai teks.';
      r('thrCtrl').style.display = mode === 'B' ? '' : 'none'; r('colorCtrl').style.display = mode === 'B' ? '' : 'none';
      r('thrOut').textContent = thrVal();
    };
    const refresh = () => { readout(); info(); if (v) build(); };
    c('mode').addEventListener('change', (e) => { mode = e.detail.value; sel = -1; refresh(); });
    c('thr').addEventListener('input', VAI.debounce(() => { r('thrOut').textContent = thrVal(); refresh(); }, 60));
    c('color').addEventListener('change', () => { if (v && sph) sph.update(P.map((p, i) => ({ pos: [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]], color: colorOf(i), tip: tipOf(i) }))); });
    c('replay').addEventListener('click', () => { T = 0; });
    window.addEventListener('vai:theme', () => { if (v && sph) sph.update(P.map((p, i) => ({ pos: [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]], color: colorOf(i), tip: tipOf(i) }))); });
    let lastNarrow = null;
    new ResizeObserver(() => { const n = narrow(); if (v && model && lastNarrow !== null && n !== lastNarrow) build(); lastNarrow = n; }).observe(host);
    refresh();
  });

  /* =====================================================================
     MinHash skema kursus (lab-minhash + selftest)
     ===================================================================== */
  const ENC = new TextEncoder();
  const fnv1a32 = (s) => { let h = 0x811c9dc5; for (const b of ENC.encode(s)) { h ^= b; h = Math.imul(h, 0x01000193) >>> 0; } return h >>> 0; };
  const fmix32 = (h) => { h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b) >>> 0; h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35) >>> 0; h ^= h >>> 16; return h >>> 0; };
  const PERM = new Map();
  /** a (ganjil) dan b dari mulberry32 versi uint32, urutan a0, b0, a1, b1, … (= perms_kursus Python); K kecil = awalan K besar */
  const perms = (K, seed) => {
    let e = PERM.get(seed);
    if (!e || e.A.length < K) {
      const g = TXT.rng(seed), n = Math.max(256, K), A = new Uint32Array(n), B = new Uint32Array(n);
      for (let k = 0; k < n; k++) { A[k] = (Math.round(g.uniform() * 4294967296) | 1) >>> 0; B[k] = Math.round(g.uniform() * 4294967296) >>> 0; }
      e = { A, B }; PERM.set(seed, e);
    }
    return e;
  };
  const sigOf = (sh, K, seed) => { const { A, B } = perms(K, seed), s = new Uint32Array(K).fill(0xffffffff); for (const x of sh) { const h = fmix32(fnv1a32(x)); for (let k = 0; k < K; k++) { const v = (Math.imul(A[k], h) + B[k]) >>> 0; if (v < s[k]) s[k] = v; } } return s; };
  const shinglesOf = (text, k, mode) => { const t = String(text).toLowerCase().split(/\s+/).filter(Boolean).join(' '), S = new Set(); if (mode === 'char') { for (let i = 0; i + k <= t.length; i++) S.add(t.slice(i, i + k)); } else { const w = t ? t.split(' ') : []; for (let i = 0; i + k <= w.length; i++) S.add(w.slice(i, i + k).join(' ')); } return S; };
  const jac = (A, B) => { let inter = 0; for (const x of A) if (B.has(x)) inter++; const uni = A.size + B.size - inter; return { inter, uni, j: uni ? inter / uni : NaN }; };
  const estOf = (a, b, K) => { let e = 0; for (let k = 0; k < K; k++) if (a[k] === b[k]) e++; return e / K; };
  const bandsEq = (a, b, bb, rr) => { let n = 0; for (let i = 0; i < bb; i++) { let ok = true; for (let j = i * rr; j < (i + 1) * rr; j++) if (a[j] !== b[j]) { ok = false; break; } if (ok) n++; } return n; };
  const sCurve = (s, b, r) => 1 - Math.pow(1 - Math.pow(s, r), b);
  VAI.m15._mh = { fnv1a32, fmix32, perms, sigOf, shinglesOf, jac, estOf, bandsEq, sCurve };
  const DOCS0 = ['budi membeli buku baru di pasar lalu dia membaca buku itu di rumah', 'budi membeli buku baru di pasar lalu dia membaca buku itu di taman', 'sari membeli buku baru di pasar lalu dia membaca buku itu di rumah', 'kucing hitam itu mengejar bola merah di taman sekolah'];
  const D5 = 'budi membeli buku baru di pasar lalu dia membaca buku itu di sekolah';
  const BR = { 16: ['8x2', '4x4', '2x8'], 32: ['16x2', '8x4', '4x8'], 64: ['16x4', '8x8', '4x16'], 128: ['32x4', '25x5', '16x8', '9x13', '8x16', '5x25'], 256: ['64x4', '32x8', '16x16', '8x32'] };
  const BR_DEF = { 16: '4x4', 32: '8x4', 64: '8x8', 128: '16x8', 256: '32x8' };

  VAI.lab('lab-minhash', (el) => {
    const { c, r } = kit(el); let docs = DOCS0.slice(), st = null;
    const docsBox = r('docs');
    const renderDocs = () => { docsBox.innerHTML = docs.map((d, i) => `<label><b>D${i + 1}</b><input type="text" maxlength="400" value="${esc(d)}" data-doc="${i}" aria-label="Teks dokumen D${i + 1}"></label>`).join(''); c('add').style.display = docs.length < 5 ? '' : 'none'; };
    const fillBR = (keep) => { const K = +c('K').value, sel = c('br'), cur = keep && BR[K].includes(sel.value) ? sel.value : BR_DEF[K]; sel.innerHTML = BR[K].map((o) => `<option value="${o}">${o.replace('x', ' × ')}</option>`).join(''); sel.value = cur; };
    const fillPairs = () => { const sel = c('pair'), cur = sel.value || '0-1', opts = []; for (let i = 0; i < docs.length; i++) for (let j = i + 1; j < docs.length; j++) opts.push(`${i}-${j}`); sel.innerHTML = opts.map((o) => { const [a, b] = o.split('-'); return `<option value="${o}">D${+a + 1}–D${+b + 1}</option>`; }).join(''); sel.value = opts.includes(cur) ? cur : '0-1'; };
    const kLimits = (reset) => { const m = c('mode').dataset.value || 'word', k = c('k'); if (m === 'char') { k.min = 3; k.max = 8; if (reset || +k.value < 3) k.value = 5; } else { k.min = 1; k.max = 5; if (reset || +k.value > 5) k.value = 3; } VAI.refreshControls(el); };
    const curveP = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 40, r: 12, t: 30, b: 34 }), { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, 1], xlabel: 'Jaccard s', theme, xticks: 5, yticks: 4 });
      Plot.text(ctx, Plot.fitText(ctx, [`kurva S: b = ${st.b}, r = ${st.r} (ambang ≈ ${fx(st.thr, 3)})`, `b = ${st.b}, r = ${st.r}`], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const xs = [], ys = []; for (let i = 0; i <= 200; i++) { xs.push(i / 200); ys.push(sCurve(i / 200, st.b, st.r)); }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.accent, width: 2.4, clip: a });
      Plot.vline(ctx, a, sx(st.thr), theme.muted, [4, 4]);
      const groups = new Map();
      st.pairs.forEach((p) => { if (!isFinite(p.j)) return; const k = p.j.toFixed(6); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(p); });
      groups.forEach((ps) => {
        const j = ps[0].j, x = sx(j), y = sy(sCurve(j, st.b, st.r)), selIn = ps.some((p) => p.key === st.selKey), right = x < a.x0 + a.w * 0.62, down = y < a.y0 + a.h * 0.4;
        ps.forEach((p) => Plot.dot(ctx, x, y, selIn ? 6 : 4.5, p.cand ? theme.green : theme.muted, selIn ? theme.ink : null));
        ps.forEach((p, k) => { const ly = down ? y + 16 + k * 13 : y - 8 - (ps.length - 1 - k) * 13; Plot.text(ctx, p.lab, right ? x + 8 : x - 8, ly, { theme, size: 10.5, mono: true, align: right ? 'left' : 'right', color: p.cand ? theme.green : theme.ink2, weight: p.key === st.selKey ? 700 : 500 }); });
      });
    }, { height: 250 });
    const barsP = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const p = st.sel, a = Plot.area(w, h, { l: 40, r: 10, t: 42, b: 34 });
      Plot.text(ctx, Plot.fitText(ctx, [`${p.lab}: estimasi Ĵ untuk K berbeda`, `${p.lab}: Ĵ per K`], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.text(ctx, Plot.fitText(ctx, [isFinite(p.j) ? `garis putus = J eksak ${fx(p.j, 4)} · pita ungu = ±1 simpangan baku` : 'J tidak terdefinisi (dua himpunan kosong)', isFinite(p.j) ? `J = ${fx(p.j, 4)} · ungu = ±1 sd` : 'J —'], w - 16, { size: 11, theme }), 8, 31, { theme, size: 11, color: theme.muted });
      const { sy } = Plot.axes(ctx, a, { x: [0, 5], y: [0, 1], xticks: [], theme, yticks: 4 });
      const Ks = [16, 32, 64, 128, 256], bw = a.w / 5;
      Ks.forEach((K, i) => {
        const x0 = a.x0 + i * bw + bw * 0.2, x1 = a.x0 + (i + 1) * bw - bw * 0.2, e = p.estK[i];
        if (isFinite(p.j)) { const sd = Math.sqrt(p.j * (1 - p.j) / K); ctx.fillStyle = theme.violet; ctx.globalAlpha = 0.16; ctx.fillRect(x0 - bw * 0.12, sy(Math.min(1, p.j + sd)), x1 - x0 + bw * 0.24, sy(Math.max(0, p.j - sd)) - sy(Math.min(1, p.j + sd))); ctx.globalAlpha = 1; }
        ctx.fillStyle = K === st.K ? theme.accent : theme.cyan; ctx.globalAlpha = K === st.K ? 0.95 : 0.6; Plot.rrect(ctx, x0, sy(e), x1 - x0, a.y1 - sy(e), 3); ctx.fill(); ctx.globalAlpha = 1;
        if (isFinite(e)) Plot.text(ctx, fx(e, 3), (x0 + x1) / 2, a.y1 - sy(e) > 22 ? a.y1 - 8 : sy(e) - 4, { theme, size: 10.5, mono: true, align: 'center', color: a.y1 - sy(e) > 22 ? '#111' : theme.ink2, weight: 650 });
        Plot.text(ctx, 'K=' + K, (x0 + x1) / 2, a.y1 + 15, { theme, size: 10.5, mono: true, align: 'center' });
      });
      if (isFinite(p.j)) { ctx.strokeStyle = theme.ink; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(a.x0, sy(p.j)); ctx.lineTo(a.x1, sy(p.j)); ctx.stroke(); ctx.setLineDash([]); }
    }, { height: 250 });
    let sigH = 120;
    const sigP = Plot.mount(r('sig'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const p = st.sel, K = st.K, b = st.b, rr = st.r, cw = Math.max(5, Math.min(14, Math.floor((w - 20) / Math.min(K, 64)) - 1)), gap = 6;
      Plot.text(ctx, Plot.fitText(ctx, [`tanda tangan ${p.lab}, K = ${K}: ${st.b} pita × ${st.r} baris (hijau = posisi sama, bingkai merah muda = pita identik)`, `${p.lab}: ${b} × ${rr}, hijau = sama`], w - 16, { size: 12, weight: 650, theme }), 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      let x = 8, y = 28; const rowH = cw + 10;
      const blocks = []; for (let i = 0; i < b; i++) blocks.push([i * rr, (i + 1) * rr, true]); if (b * rr < K) blocks.push([b * rr, K, false]);
      blocks.forEach(([s0, s1, isBand]) => {
        const bwid = (s1 - s0) * (cw + 1) + 3; if (x + bwid > w - 8) { x = 8; y += rowH; }
        let same = true; for (let k = s0; k < s1; k++) { const eq = p.sa[k] === p.sb[k]; if (!eq) same = false; ctx.fillStyle = eq ? theme.green : theme.panel2 || theme.line; ctx.globalAlpha = isBand ? (eq ? 0.85 : 1) : 0.35; ctx.fillRect(x + 2 + (k - s0) * (cw + 1), y + 2, cw, cw); }
        ctx.globalAlpha = 1; ctx.strokeStyle = isBand && same ? theme.accent : theme.line2; ctx.lineWidth = isBand && same ? 2 : 1; ctx.strokeRect(x + 0.5, y + 0.5, bwid, cw + 3);
        x += bwid + gap;
      });
      if (b * rr < K) Plot.text(ctx, `${K - b * rr} posisi sisa (redup) dipakai estimasi, tidak dipakai LSH`, 8, y + rowH + 12, { theme, size: 11 });
      const need = y + rowH + (b * rr < K ? 22 : 6); if (Math.abs(need - h) > 2) { sigH = need; requestAnimationFrame(() => sigP.setHeight(sigH)); }
    }, { height: 120 });
    const compute = () => {
      const mode = c('mode').dataset.value || 'word', k = +c('k').value, K = +c('K').value, [b, rr] = c('br').value.split('x').map(Number), seed = Math.max(0, Math.floor(+c('seed').value || 0));
      const sh = docs.map((d) => shinglesOf(d, k, mode)), sig = sh.map((s) => sigOf(s, 256, seed)), pairs = [];
      for (let i = 0; i < docs.length; i++) for (let j = i + 1; j < docs.length; j++) {
        const J = jac(sh[i], sh[j]), both0 = !sh[i].size && !sh[j].size, sa = sig[i], sb = sig[j];
        const be = both0 ? 0 : bandsEq(sa, sb, b, rr);
        pairs.push({ key: `${i}-${j}`, lab: `D${i + 1}–D${j + 1}`, inter: J.inter, uni: J.uni, j: both0 ? NaN : J.j, est: both0 ? NaN : estOf(sa, sb, K), estK: [16, 32, 64, 128, 256].map((KK) => (both0 ? NaN : estOf(sa, sb, KK))), bands: be, cand: !both0 && be > 0, sa, sb });
      }
      const selKey = c('pair').value || '0-1', sel = pairs.find((p) => p.key === selKey) || pairs[0];
      st = { mode, k, K, b, r: rr, seed, pairs, sel, selKey: sel.key, thr: Math.pow(1 / b, 1 / rr), sizes: sh.map((s) => s.size) };
      curveP.redraw(); barsP.redraw(); sigP.redraw();
      r('tbl').innerHTML = `<table class="m15-pairs"><thead><tr><th>Pasangan</th><th class="r">|A∩B| / |A∪B|</th><th class="r">J eksak</th><th class="r">Ĵ (K = ${K})</th><th class="r">pita identik</th><th>kandidat</th><th class="r">P(J)</th></tr></thead><tbody>${pairs.map((p) => `<tr class="${p.key === st.selKey ? 'sel' : ''}" data-pair="${p.key}" style="cursor:pointer"><td>${p.lab}</td><td class="r">${p.inter} / ${p.uni}</td><td class="r">${isFinite(p.j) ? fx(p.j, 4) : '—'}</td><td class="r">${isFinite(p.est) ? fx(p.est, 4) : '—'}</td><td class="r">${p.bands} / ${b}</td><td>${p.cand ? '<span class="m15-yes">ya</span>' : '<span class="m15-no">tidak</span>'}</td><td class="r">${isFinite(p.j) ? fx(sCurve(p.j, b, rr), 4) : '—'}</td></tr>`).join('')}</tbody></table><p class="small muted" style="margin:6px 0 0">Shingle per dokumen: ${st.sizes.map((n, i) => `D${i + 1} ${n}`).join(' · ')}. Klik baris untuk memilih pasangan.</p>`;
      const p = sel, sd = isFinite(p.j) ? Math.sqrt(p.j * (1 - p.j) / K) : NaN, n = docs.length;
      r('out').innerHTML = stat(isFinite(p.j) ? `${p.inter}/${p.uni} = ${fx(p.j, 4)}` : '—', `J eksak ${p.lab}`, 'acc') + stat(isFinite(p.est) ? fx(p.est, 4) : '—', `Ĵ MinHash (K = ${K}, sd ≈ ${isFinite(sd) ? fx(sd, 3) : '—'})`, 'cyan') + stat(`${p.bands} / ${b}`, p.cand ? 'pita identik → kandidat' : 'pita identik → bukan kandidat', p.cand ? 'good' : '') + stat(isFinite(p.j) ? fx(sCurve(p.j, b, rr), 3) : '—', `P(kandidat | J), b = ${b}, r = ${rr}`) + stat(`${b} tabel`, `lookup per dokumen vs ${n * (n - 1) / 2} pasangan brute force`);
    };
    renderDocs(); fillBR(false); fillPairs(); kLimits();
    docsBox.addEventListener('input', VAI.debounce((e) => { const i = +e.target.dataset.doc; if (!isNaN(i)) { docs[i] = e.target.value.slice(0, 400); compute(); } }, 120));
    c('mode').addEventListener('change', () => { kLimits(true); compute(); });
    c('K').addEventListener('change', () => { fillBR(true); compute(); });
    el.addEventListener('change', (e) => { if (e.target === c('br') || e.target === c('pair') || e.target === c('seed')) compute(); });
    c('k').addEventListener('input', VAI.debounce(compute, 40));
    c('seed').addEventListener('input', VAI.debounce(compute, 200));
    r('tbl').addEventListener('click', (e) => { const tr = e.target.closest('tr[data-pair]'); if (!tr) return; c('pair').value = tr.dataset.pair; compute(); });
    c('add').addEventListener('click', () => { if (docs.length < 5) { docs.push(D5); renderDocs(); fillPairs(); compute(); } });
    c('reset').addEventListener('click', () => { docs = DOCS0.slice(); renderDocs(); const seg = c('mode'); seg.querySelectorAll('button').forEach((bt) => { const on = bt.dataset.value === 'word'; bt.classList.toggle('on', on); bt.setAttribute('aria-pressed', on); }); seg.dataset.value = 'word'; c('k').value = 3; c('K').value = '128'; fillBR(false); c('seed').value = 1948; c('pair').value = '0-1'; fillPairs(); kLimits(); compute(); });
    compute();
  });

  /* =====================================================================
     LAB 4 — Ambang filter kualitas (simulasi ILUSTRATIF, R15 §7.4)
     ===================================================================== */
  const FP = { N: 10000, bad: { w: 0.7, mu: 0.4, sd: 0.15 }, good: [{ k: 'baku', w: 0.6, mu: 0.72, sd: 0.1 }, { k: 'informal', w: 0.25, mu: 0.57, sd: 0.12 }, { k: 'teknis', w: 0.15, mu: 0.65, sd: 0.12 }] };
  const lolos = (mu, sd, t) => 1 - SIM.normCdf((t - mu) / sd);
  const filterAt = (t) => {
    const N = FP.N, kb = N * FP.bad.w * lolos(FP.bad.mu, FP.bad.sd, t), kg = FP.good.map((g) => N * 0.3 * g.w * lolos(g.mu, g.sd, t)), KG = kg.reduce((a, b) => a + b, 0);
    const share = KG > 0 ? kg.map((x) => x / KG) : null, H = share ? -share.reduce((a, p) => a + (p > 0 ? p * Math.log(p) : 0), 0) / Math.log(3) : NaN;
    return { t, kb, kg, KG, presisi: KG + kb > 0 ? KG / (KG + kb) : NaN, recall: KG / (N * 0.3), terbuang: N * 0.3 - KG, total: (KG + kb) / N, share, H };
  };
  const topKThreshold = (k) => { let lo = -0.5, hi = 1.5; for (let it = 0; it < 80; it++) { const mid = (lo + hi) / 2; if (filterAt(mid).total * 100 > k) lo = mid; else hi = mid; } return (lo + hi) / 2; };
  const H0 = -FP.good.reduce((a, g) => a + g.w * Math.log(g.w), 0) / Math.log(3);
  VAI.m15._filter = { filterAt, topKThreshold, H0 };

  VAI.lab('lab-filter-ambang', (el) => {
    const { c, r } = kit(el); let st = null;
    const GC = (th) => [th.green, th.yellow, th.cyan];
    const densP = Plot.mount(r('dens'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const split = c('split').checked, rows = Plot.legendRows(ctx, split ? [{ label: 'buruk (70%)' }, { label: 'baik · baku' }, { label: 'baik · informal' }, { label: 'baik · teknis' }] : [{ label: 'buruk (70%)' }, { label: 'baik (30%)' }], w - 60, theme).length;
      const a = Plot.area(w, h, { l: 46, r: 12, t: 22 + 16 * rows, b: 34 });
      const dens = (mu, sd, n, x) => (n * Math.exp(-0.5 * ((x - mu) / sd) ** 2)) / (sd * Math.sqrt(2 * Math.PI));
      const series = [{ n: FP.N * FP.bad.w, list: [FP.bad], col: theme.muted, lab: 'buruk (70%)' }];
      if (split) FP.good.forEach((g, i) => series.push({ n: FP.N * 0.3 * g.w, list: [g], col: GC(theme)[i], lab: 'baik · ' + g.k }));
      else series.push({ n: FP.N * 0.3, list: FP.good, col: theme.green, lab: 'baik (30%)', mix: true });
      const xs = []; for (let i = 0; i <= 240; i++) xs.push(i / 240);
      const ysOf = (s) => xs.map((x) => (s.mix ? FP.good.reduce((acc, g) => acc + dens(g.mu, g.sd, FP.N * 0.3 * g.w, x), 0) : dens(s.list[0].mu, s.list[0].sd, s.n, x)));
      const all = series.map(ysOf), ymax = Math.max(...all.map((ys) => Math.max(...ys))) * 1.08;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1], y: [0, ymax], xlabel: 'skor kualitas', ylabel: 'dokumen per satuan skor', theme, xticks: 5, yticks: 4 });
      ctx.save(); ctx.beginPath(); ctx.rect(sx(st.t), a.y0, a.x1 - sx(st.t), a.h); ctx.clip();
      all.forEach((ys, i) => { ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); xs.forEach((x, k) => ctx.lineTo(sx(x), sy(ys[k]))); ctx.lineTo(sx(1), sy(0)); ctx.closePath(); ctx.fillStyle = series[i].col; ctx.globalAlpha = 0.18; ctx.fill(); });
      ctx.restore(); ctx.globalAlpha = 1;
      all.forEach((ys, i) => Plot.line(ctx, xs, ys, sx, sy, { color: series[i].col, width: 2, clip: a }));
      const tx = sx(Math.max(0, Math.min(1, st.t)));
      ctx.strokeStyle = theme.accent; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(tx, a.y0); ctx.lineTo(tx, a.y1); ctx.stroke();
      ctx.fillStyle = theme.accent; ctx.beginPath(); ctx.arc(tx, a.y0 + 8, 6, 0, 2 * Math.PI); ctx.fill();
      Plot.text(ctx, `t = ${fx(st.t, 2)}`, Math.min(a.x1 - 4, tx + 9), a.y0 + 12, { theme, size: 12, weight: 700, color: theme.accent, align: tx > a.x1 - 70 ? 'right' : 'left' });
      Plot.legendWrap(ctx, series.map((s) => ({ label: s.lab, color: s.col })), a.x0, 14, a.w, theme);
      st.sx = sx; st.a = a;
    }, { height: 280 });
    const shareP = Plot.mount(r('share'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const f = st.f, a = { x0: 92, x1: w - 14 }, rowsY = [30, 66], cols = GC(theme), lab = ['awal (semua baik)', 'baik yang lolos'];
      Plot.text(ctx, 'porsi gaya di antara dokumen baik', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      [FP.good.map((g) => g.w), f.share].forEach((sh, ri) => {
        const y = rowsY[ri]; Plot.text(ctx, Plot.fitText(ctx, [lab[ri], ri ? 'lolos' : 'awal'], a.x0 - 10, { size: 11.5, theme }), a.x0 - 8, y + 14, { theme, size: 11.5, align: 'right', color: theme.ink2 });
        if (!sh) { Plot.text(ctx, '— (tidak ada yang lolos)', a.x0, y + 14, { theme, size: 11.5 }); return; }
        let x = a.x0; sh.forEach((p, i) => { const wd = (a.x1 - a.x0) * p; ctx.fillStyle = cols[i]; ctx.globalAlpha = 0.85; ctx.fillRect(x, y, Math.max(0, wd - 1), 22); ctx.globalAlpha = 1; if (wd > 44) Plot.text(ctx, pct(p, p < 0.1 ? 1 : 0), x + wd / 2, y + 15, { theme, size: 11, align: 'center', color: '#111', weight: 650 }); x += wd; });
      });
      const H = f.H, mx = a.x1 - a.x0;
      Plot.text(ctx, 'entropi', a.x0 - 8, 118, { theme, size: 11.5, align: 'right', color: theme.ink2 });
      ctx.fillStyle = theme.line; ctx.fillRect(a.x0, 106, mx, 14);
      if (isFinite(H)) { ctx.fillStyle = theme.violet; ctx.fillRect(a.x0, 106, mx * H, 14); }
      ctx.strokeStyle = theme.ink; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(a.x0 + mx * H0, 102); ctx.lineTo(a.x0 + mx * H0, 124); ctx.stroke(); ctx.setLineDash([]);
      Plot.text(ctx, `${isFinite(H) ? fx(H, 3) : '—'} (awal ${fx(H0, 4)}, garis putus-putus)`, a.x0, 140, { theme, size: 11.5, color: theme.ink2 });
    }, { height: 150 });
    const compute = () => {
      const topk = c('topk').checked, t = topk ? topKThreshold(+c('k').value) : +c('t').value, f = filterAt(t);
      st = Object.assign(st || {}, { t, f });
      r('tCtrl').style.display = topk ? 'none' : ''; r('kCtrl').style.display = topk ? '' : 'none';
      densP.redraw(); shareP.redraw();
      const names = ['baku', 'informal', 'teknis'];
      r('info').innerHTML = `<h4>Lolos vs terbuang (nilai harapan)</h4><table><tr><th></th><th>lolos</th><th>terbuang</th></tr><tr><td>buruk</td><td>${fx(f.kb, 1)}</td><td>${fx(FP.N * 0.7 - f.kb, 1)}</td></tr>${f.kg.map((x, i) => `<tr><td>baik · ${names[i]}</td><td>${fx(x, 1)}</td><td>${fx(FP.N * 0.3 * FP.good[i].w - x, 1)}</td></tr>`).join('')}</table><p class="small muted mb0">${topk ? `Mode k% teratas: ambang hasil bisection t ≈ ${fx(t, 3)}.` : 'Nilai harapan dari luas ekor distribusi normal, jadi boleh berdesimal.'}</p>`;
      r('out').innerHTML = stat(pct(f.total, 2), 'lolos total', 'acc') + stat(fx(f.presisi, 4), 'presisi', 'good') + stat(fx(f.recall, 4), 'recall', 'cyan') + stat(fx(f.terbuang, 1), 'dokumen baik terbuang') + stat(f.share ? pct(f.share[1], 2) : '—', 'porsi informal di baik yang lolos (awal 25%)') + stat(isFinite(f.H) ? fx(f.H, 3) : '—', `entropi ternormalisasi (awal ${fx(H0, 4)})`);
    };
    const cv = r('dens'); let drag = false;
    const setFromX = (e) => { if (!st || !st.sx) return; const rect = cv.getBoundingClientRect(), x = e.clientX - rect.left, t = Math.max(0, Math.min(1, st.sx.inv(x))); c('topk').checked = false; c('t').value = Math.round(t * 100) / 100; VAI.refreshControls(el); compute(); };
    cv.addEventListener('pointerdown', (e) => { drag = true; cv.setPointerCapture(e.pointerId); setFromX(e); });
    cv.addEventListener('pointermove', (e) => { if (drag) setFromX(e); });
    cv.addEventListener('pointerup', () => { drag = false; });
    cv.style.cursor = 'ew-resize'; cv.style.touchAction = 'pan-y';
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 5 — Detektor kontaminasi (Bahasa Mini; kembar code/kontaminasi_mini.py)
     ===================================================================== */
  const PASANGAN = [[1, 2], [3, 4], [2, 5], [4, 4], [0, 7], [6, 3]];
  const CANARY = 'KANARI-BAHASA-MINI v1 036abae34c8320c7';
  let KN = null;
  /** soal, parafrase, korpus terenkode (1 karakter = 1 token) — dibangun sekali */
  const kontam = () => {
    if (KN) return KN;
    const M = TXT.mini, W = M.world, A = M.ANGKA, V = M.VOCAB, id = new Map(V.map((t, i) => [t, i]));
    const items = [], para = [];
    M.NAMA_DUNIA.forEach((nm) => { const w = W[nm]; items.push(`apa hewan ${nm} ? ${w.hewan} .`, `hewan ${nm} berwarna apa ? ${w.warna} .`, `${nm} tinggal di mana ? ${w.tempat} .`); para.push(`hewan ${nm} adalah apa ? ${w.hewan} .`, `berwarna apa hewan ${nm} ? ${w.warna} .`, `di mana ${nm} tinggal ? ${w.tempat} .`); });
    PASANGAN.forEach(([a, b]) => { items.push(`${A[a]} tambah ${A[b]} sama dengan apa ? ${A[a + b]} .`); para.push(`apa ${A[a]} tambah ${A[b]} ? ${A[a + b]} .`); });
    const enc = (toks) => toks.map((t) => String.fromCharCode(0x100 + id.get(t))).join('');
    const lines = M.corpus(20000, 1).map((s) => enc(s.concat(['</s>'])));
    KN = { items, para, enc: (s) => enc(s.split(' ')), lines, sets: new Map(), base: items.map((it) => { const e = enc(it.split(' ')); return lines.some((l) => l.includes(e)); }) };
    return KN;
  };
  const gramSet = (n) => { const K = kontam(); if (!K.sets.has(n)) { const S = new Set(); for (const l of K.lines) for (let i = 0; i + n <= l.length; i++) S.add(l.substr(i, n)); K.sets.set(n, S); } return K.sets.get(n); };
  /** status: array 24 dari 'bersih' | 'persis' | 'parafrase'; rule 'any' | 'cover' */
  const detectAll = (status, n, rule, tau) => {
    const K = kontam(), base = gramSet(n), leak = [];
    status.forEach((s, i) => { if (s === 'persis') leak.push(K.enc(K.items[i]) + String.fromCharCode(0x101)); else if (s === 'parafrase') leak.push(K.enc(K.para[i]) + String.fromCharCode(0x101)); });
    const leakSet = new Set(); for (const l of leak) for (let i = 0; i + n <= l.length; i++) leakSet.add(l.substr(i, n));
    return K.items.map((it, i) => {
      const e = K.enc(it), L = e.length, cov = new Array(L).fill(false);
      if (L < n) { const hit = K.base[i] || leak.some((l) => l.includes(e)); if (hit) cov.fill(true); }
      else for (let j = 0; j + n <= L; j++) { const g = e.substr(j, n); if (base.has(g) || leakSet.has(g)) for (let q = j; q < j + n; q++) cov[q] = true; }
      const c = cov.filter(Boolean).length / L;
      return { cov, c, det: rule === 'cover' ? c >= tau - 1e-9 : c > 0 };
    });
  };
  const skorKontam = (status, det, p, q) => { const acc = status.map((s) => (s === 'persis' ? 1 : s === 'parafrase' ? q : p)), keep = acc.filter((_, i) => !det[i].det); return { tampak: acc.reduce((a, b) => a + b, 0) / acc.length, bersih: keep.length ? keep.reduce((a, b) => a + b, 0) / keep.length : NaN, jujur: p, sisa: keep.length }; };
  VAI.m15._kontam = { kontam, detectAll, skorKontam };
  const PRESET_STATUS = () => Array.from({ length: 24 }, (_, i) => (i < 6 ? 'persis' : i < 12 ? 'parafrase' : 'bersih'));

  VAI.lab('lab-kontaminasi', (el) => {
    const { c, r } = kit(el); let status = PRESET_STATUS(), st = null;
    const scoreP = Plot.mount(r('score'), ({ ctx, w, theme }) => {
      if (!st) return;
      const s = st.s, items = [{ label: 'skor tampak', value: s.tampak, color: theme.red }, { label: 'buang terdeteksi', value: isFinite(s.bersih) ? s.bersih : 0, color: theme.orange, note: isFinite(s.bersih) ? `(${s.sisa} soal)` : '(— tidak ada sisa)' }, { label: 'kemampuan jujur', value: s.jujur, color: theme.green }];
      Plot.text(ctx, 'skor benchmark (model skor ilustratif)', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w - 30, y0: 26, y1: 26 + 3 * 30 }, items, { max: 1, labelW: Math.min(140, w * 0.36), rowH: 24, gap: 6, fmt: (v) => fx(v, 4), theme });
    }, { height: 124 });
    const compute = () => {
      const K = kontam(), n = +c('n').value, rule = c('rule').dataset.value || 'any', tau = +c('tau').value, p = +c('p').value, q = +c('q').value;
      const det = detectAll(status, n, rule, tau), s = skorKontam(status, det, p, q), nDet = det.filter((d) => d.det).length;
      st = { det, s };
      r('tauCtrl').style.display = rule === 'cover' ? '' : 'none';
      r('cards').innerHTML = K.items.map((it, i) => { const toks = it.split(' '), d = det[i]; return `<button type="button" class="m15-card ${status[i] === 'bersih' ? '' : status[i]}" data-i="${i}" aria-label="Soal ${i}, status ${status[i]}"><span class="hd"><span>#${i} · ${status[i] === 'bersih' ? 'bersih' : status[i] === 'persis' ? 'bocor persis' : 'bocor parafrase'}</span><span class="${d.det ? 'det' : ''}">${d.det ? '● terdeteksi' : '○ lolos'}${rule === 'cover' ? ' · ' + pct(d.c, 0) : ''}</span></span>${toks.map((t, j) => (d.cov[j] ? `<mark>${esc(t)}</mark>` : esc(t))).join(' ')}${status[i] === 'parafrase' ? `<span class="para">yang bocor: ${esc(K.para[i])}</span>` : ''}</button>`; }).join('');
      scoreP.redraw();
      const canaryIn = c('canary').checked && status.includes('persis');
      const cn = r('canary'); cn.className = 'm15-canary' + (canaryIn ? ' on' : '');
      cn.innerHTML = `Canary kursus <code>${CANARY}</code> · ${canaryIn ? '<b>ditemukan di korpus</b>: berkas benchmark ikut tersalin; seluruh benchmark harus dianggap bocor.' : (c('canary').checked ? 'tidak ditemukan: hanya bocoran persis yang membawa header berkas; parafrase tidak membawanya.' : 'tidak ditemukan (header tidak ikut bocor).')}`;
      const nP = status.filter((x) => x === 'persis').length, nQ = status.filter((x) => x === 'parafrase').length;
      r('out').innerHTML = stat(`${nDet} / 24`, `soal terdeteksi (n = ${n}, ${rule === 'cover' ? 'cakupan ≥ ' + fx(tau, 1) : '≥ 1 n-gram'})`, 'acc') + stat(`${nP} + ${nQ}`, 'bocor persis + parafrase') + stat(fx(s.tampak, 4), 'skor tampak', 'bad') + stat(isFinite(s.bersih) ? fx(s.bersih, 4) : '—', 'skor sesudah buang terdeteksi') + stat(fx(s.jujur, 2), 'kemampuan jujur p', 'good');
    };
    r('cards').addEventListener('click', (e) => { const b = e.target.closest('[data-i]'); if (!b) return; const i = +b.dataset.i; status[i] = status[i] === 'bersih' ? 'persis' : status[i] === 'persis' ? 'parafrase' : 'bersih'; compute(); });
    c('preset').addEventListener('click', () => { status = PRESET_STATUS(); compute(); });
    c('clean').addEventListener('click', () => { status = status.map(() => 'bersih'); compute(); });
    c('all').addEventListener('click', () => { status = status.map(() => 'persis'); compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 30));
    el.addEventListener('change', (e) => { if (e.target === c('canary') || e.target === c('rule')) compute(); });
    compute();
  });

  /* =====================================================================
     LAB 3 — Kalkulator korpus (aritmetika; preset bersumber)
     ===================================================================== */
  const PRESETS = [
    { nama: 'Bahasa Mini corpus(20000, 1)', short: 'Bahasa Mini', D: 142615, V: 88, U: 142615, T: 50000, braw: 4.4639, src: 'dijalankan (data.py, R13/R15)', note: '285.230 byte = 3 shard × ≤ 50.000 token. Byte teks per token 4,46 dihitung dari 636.624 byte teks / 142.615 token (kata + spasi/baris).' },
    { nama: 'FineWeb-Edu sample-10BT (build-nanogpt)', short: 'FineWeb-Edu 10BT', D: 1e10, V: 50257, U: 1e10, T: 1e8, thr: 0.5, src: 'github.com/karpathy/build-nanogpt fineweb.py', note: 'shard_size 10⁸ → 100 shard uint16, &lt;|endoftext|&gt; sebagai pembatas.' },
    { nama: 'llm.c GPT-2 124M (FineWeb 10B)', short: 'llm.c GPT-2', D: 1e10, V: 50257, U: 1e10, T: 1e8, tps: 1851852, src: 'github.com/karpathy/llm.c diskusi #481', note: '10¹⁰ token dalam 90 menit ≈ 1,85 juta token/detik.' },
    { nama: 'nanoGPT GPT-2 (OpenWebText)', short: 'nanoGPT OWT', D: 294.9e9, V: 50257, U: 9035582198, T: 1e8, src: 'nanoGPT config/train_gpt2.py + data/openwebtext/prepare.py (via R13)', note: '12 × 1.024 × 40 = 491.520 token/iterasi × 600.000 iterasi = 294,9 miliar token; OpenWebText 9.035.582.198 token unik.' },
    { nama: 'GPT-3 (token dilatih)', short: 'GPT-3', D: 300e9, V: 50257, U: 499e9, T: 1e8, src: 'arXiv 2005.14165 Tabel 2.2', note: 'Vocabulary 50.257 → uint16. Token unik = 410 + 19 + 12 + 55 + 3 = 499 miliar (lima sumber Tabel 2.2).', gpt3: true },
    { nama: 'FineWeb-Edu (skor ≥ 3)', short: 'FineWeb-Edu', D: 1.3e12, V: 50257, U: 1.3e12, T: 1e8, src: 'kartu HF HuggingFaceFW/fineweb-edu', note: 'token GPT-2 → uint16.' },
    { nama: 'DCLM-Baseline', short: 'DCLM-Baseline', D: 3.8e12, V: 50257, U: 3.8e12, T: 1e8, src: 'arXiv 2406.11794', note: 'tokenizer GPT-NeoX (vocabulary ±50K) → uint16; pilihan V = 50.257 di sini hanya menentukan lebar 2 byte.' },
    { nama: 'FineWeb (asli 15T)', short: 'FineWeb', D: 15e12, V: 50257, U: 15e12, T: 1e8, src: 'arXiv 2406.17557', note: 'kartu HF kini > 18,5T token.' },
    { nama: 'Llama 3 405B', short: 'Llama 3', D: 15.6e12, V: 128256, U: 15.6e12, T: 1e8, src: 'arXiv 2407.21783', note: 'vocabulary 128K → uint32. Token unik tidak dipublikasikan: U = D (anggap 1 epoch).' },
    { nama: 'DeepSeek-V3', short: 'DeepSeek-V3', D: 14.8e12, V: 129280, U: 14.8e12, T: 1e8, tps: 3160494, src: 'arXiv 2412.19437', note: '2,664 juta GPU-jam / 2.048 GPU = 1.300,8 jam dinding → 3,16 juta token/detik. Vocabulary 129.280 (config.json) → uint32.' },
    { nama: 'Kimi K2', short: 'Kimi K2', D: 15.5e12, V: 163840, U: 15.5e12, T: 1e8, src: 'arXiv 2507.20534', note: 'vocabulary 163.840 (config.json) → uint32.' },
    { nama: 'DeepSeek-V4 (> 32T, batas bawah)', short: 'DeepSeek-V4', D: 32e12, V: 129280, U: 32e12, T: 1e8, src: 'arXiv 2606.19348 (abstrak: > 32T)', note: 'angka adalah batas bawah dari abstrak.' },
    { nama: 'Qwen3 (±36T)', short: 'Qwen3', D: 36e12, V: 151936, U: 36e12, T: 1e8, src: 'arXiv 2505.09388', note: '"approximately 36 trillion tokens"; vocabulary Qwen3-8B 151.936 (config.json) → uint32.' },
  ];
  const GPT3_SRC = [['Common Crawl', 0.6, 410, 0.44], ['WebText2', 0.22, 19, 2.9], ['Books1', 0.08, 12, 1.9], ['Books2', 0.08, 55, 0.43], ['Wikipedia', 0.03, 3, 3.4]];
  const widthFor = (V) => (V <= 65536 ? 2 : 4);
  const calc = (s) => { const w = widthFor(s.V), tok = s.D * w, raw = s.D * s.braw, shards = s.D > 0 ? Math.ceil(s.D / s.T) : 0, tRead = s.thr > 0 ? tok / (s.thr * 1e9) : NaN, epoch = s.U > 0 ? s.D / s.U : NaN, cons = s.tps * w; return { w, tok, raw, shards, tRead, epoch, cons, ratio: s.thr * 1e9 / cons }; };
  VAI.m15._calc = { calc, widthFor, PRESETS, GPT3_SRC };

  VAI.lab('lab-kalkulator-korpus', (el) => {
    const { c, r } = kit(el); let st = { D: 15.6e12, U: 15.6e12, tps: 3160494, pi: 8 };
    const sel = c('preset'); sel.innerHTML = PRESETS.map((p, i) => `<option value="${i}">${esc(p.nama)}</option>`).join(''); sel.value = '8';
    const setOut = (role, txt) => { const o = r(role); if (o) o.textContent = txt; };
    const barP = Plot.mount(r('bar'), ({ ctx, w, h, theme }) => {
      if (!st.res) return;
      const R = st.res, other = st.res.w === 2 ? R.tok * 2 : R.tok / 2, mx = Math.max(R.raw, R.tok, other) * 1.02, a = { x0: 118, x1: w - 96 };
      Plot.text(ctx, 'penyimpanan', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const rows = [[`teks mentah (${fx(st.braw, 2)} B/tok)`, R.raw, theme.cyan], [`token ${R.w === 2 ? 'uint16' : 'uint32'} (${R.w} B)`, R.tok, theme.accent], [`kalau ${R.w === 2 ? 'uint32' : 'uint16'} (${R.w === 2 ? 4 : 2} B)`, other, theme.muted]];
      rows.forEach(([lab, val, col], i) => { const y = 28 + i * 28, wd = Math.max(1, (a.x1 - a.x0) * val / mx); Plot.text(ctx, Plot.fitText(ctx, [lab, lab.split(' (')[0]], a.x0 - 8, { size: 11.5, theme }), a.x0 - 8, y + 15, { theme, size: 11.5, align: 'right', color: theme.ink2 }); ctx.fillStyle = col; ctx.globalAlpha = i === 2 ? 0.4 : 0.85; Plot.rrect(ctx, a.x0, y, wd, 20, 3); ctx.fill(); ctx.globalAlpha = 1; Plot.text(ctx, bytesFmt(val), a.x0 + wd + 6, y + 15, { theme, size: 11.5, mono: true, color: theme.ink }); });
      // grid shard
      const sh = R.shards; let unit = 1; while (sh / unit > 200) unit *= 10;
      const nBox = Math.ceil(sh / unit), y0 = 28 + 3 * 28 + 18, cs = 9, per = Math.max(1, Math.floor((w - 16) / (cs + 2)));
      Plot.text(ctx, `${nf(sh)} shard · 1 kotak = ${nf(unit)} shard`, 8, y0, { theme, size: 12, weight: 650, color: theme.ink2 });
      for (let i = 0; i < nBox; i++) { const x = 8 + (i % per) * (cs + 2), y = y0 + 8 + Math.floor(i / per) * (cs + 2); ctx.fillStyle = theme.violet; ctx.globalAlpha = i === nBox - 1 && sh % unit ? 0.4 : 0.8; ctx.fillRect(x, y, cs, cs); }
      ctx.globalAlpha = 1;
      const need = y0 + 8 + Math.ceil(nBox / per) * (cs + 2) + 8; if (Math.abs(need - h) > 2) requestAnimationFrame(() => barP.setHeight(Math.max(150, need)));
    }, { height: 200 });
    const ladP = Plot.mount(r('ladder'), ({ ctx, w, h, theme }) => {
      if (!st.res) return;
      const a = Plot.area(w, h, { l: Math.min(190, w * 0.42), r: 16, t: 24, b: 30 }), lo = 1e5, hi = 1e14, sx = Plot.scale(lo, hi, a.x0, a.x1, true);
      Plot.text(ctx, 'tangga skala: token per preset (sumbu log)', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      [1e5, 1e8, 1e11, 1e14].forEach((v) => { ctx.strokeStyle = theme.line; ctx.beginPath(); ctx.moveTo(sx(v), a.y0); ctx.lineTo(sx(v), a.y1); ctx.stroke(); Plot.text(ctx, Plot.fmt(v), sx(v), a.y1 + 14, { theme, size: 10.5, mono: true, align: 'center' }); });
      const rowH = a.h / PRESETS.length;
      PRESETS.forEach((p, i) => { const y = a.y0 + i * rowH, on = i === st.pi; Plot.text(ctx, Plot.fitText(ctx, [p.nama, p.short], a.x0 - 8, { size: 10.5, theme }), a.x0 - 6, y + rowH / 2 + 4, { theme, size: 10.5, align: 'right', color: on ? theme.ink : theme.muted, weight: on ? 700 : 500 }); ctx.fillStyle = on ? theme.accent : theme.cyan; ctx.globalAlpha = on ? 0.95 : 0.45; ctx.fillRect(a.x0, y + rowH * 0.2, Math.max(1, sx(p.D) - a.x0), rowH * 0.6); ctx.globalAlpha = 1; });
      const xD = sx(Math.max(lo, Math.min(hi, st.D))); ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(xD, a.y0 - 4); ctx.lineTo(xD, a.y1); ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
    }, { height: 330 });
    const compute = () => {
      const p = PRESETS[st.pi];
      st.V = +c('V').value; st.thr = +c('thr').value; st.braw = +c('braw').value; st.T = +c('T').value;
      st.res = calc(st);
      const R = st.res;
      setOut('Dout', countFmt(st.D)); setOut('Uout', countFmt(st.U)); setOut('TPSout', countFmt(st.tps) + '/s');
      barP.redraw(); ladP.redraw();
      const ep = R.epoch;
      r('out').innerHTML = stat(bytesFmt(R.tok), `berkas token (lebar ${R.w} byte)`, 'acc') + stat(bytesFmt(R.raw), 'teks mentah ≈ D × byte/token', 'cyan') + stat(nf(R.shards), `shard × ${nf(st.T)} token`) + stat(timeFmt(R.tRead), `sekali baca pada ${fx(st.thr, 1)} GB/s`) + stat(isFinite(ep) ? fx(ep, ep < 10 ? 2 : 1) : '—', ep < 1 ? 'epoch (< 1: sebagian korpus tidak terlihat)' : ep > 4 ? 'epoch efektif (> 4: pengulangan kehilangan nilai)' : 'epoch efektif', ep > 4 ? 'bad' : '') + stat(fx(R.cons / 1e6, 2) + ' MB/s', `konsumsi training (${countFmt(st.tps)} token/s, ${st.tpsSrc}) · disk ${fx(R.ratio, 0)}× lebih cepat`, 'good');
      let h = `<h4>${esc(p.nama)}</h4><p class="small">${p.note}</p>`;
      if (p.gpt3) { h += `<table><tr><th>Sumber</th><th>bobot</th><th>token</th><th>w·D/U (hitung)</th><th>tabel resmi</th></tr>${GPT3_SRC.map(([n, wgt, U, off]) => `<tr><td>${n}</td><td>${pct(wgt, 0)}</td><td>${U} mld</td><td>${fx(wgt * st.D / (U * 1e9), 2)}</td><td>${fx(off, 2)}</td></tr>`).join('')}</table><p class="small muted mb0">Selisih (WebText2 3,47 vs 2,9; Wikipedia 3,0 vs 3,4) karena bobot GPT-3 adalah fraksi contoh, bukan fraksi token.</p>`; }
      r('info').innerHTML = h;
      const src = r('src'); src.dataset.sumber = p.src; src.innerHTML = `<span class="sd-k">Sumber</span><span>${esc(p.src)}</span><span class="sd-k">Tanggal</span><span>dicek 24 Des 2026</span>`;
    };
    const applyPreset = (i) => {
      const p = PRESETS[i]; st.pi = i; st.D = p.D; st.U = p.U;
      c('D').value = Math.log10(p.D).toFixed(2); c('U').value = Math.log10(p.U).toFixed(2); c('V').value = String(p.V); c('T').value = String(p.T);
      c('braw').value = p.braw || 3.94; if (p.thr) c('thr').value = p.thr; else if (+c('thr').value === 0.5 && !p.thr) c('thr').value = 2;
      if (p.tps) { st.tps = p.tps; st.tpsSrc = 'angka preset'; } else { st.tps = 3160494; st.tpsSrc = 'acuan DeepSeek-V3'; }
      c('tps').value = Math.log10(st.tps).toFixed(2);
      VAI.refreshControls(el); compute();
    };
    sel.addEventListener('change', () => applyPreset(+sel.value));
    c('D').addEventListener('input', VAI.debounce(() => { st.D = 10 ** +c('D').value; compute(); }, 30));
    c('U').addEventListener('input', VAI.debounce(() => { st.U = 10 ** +c('U').value; compute(); }, 30));
    c('tps').addEventListener('input', VAI.debounce(() => { st.tps = 10 ** +c('tps').value; st.tpsSrc = 'diatur manual'; compute(); }, 30));
    c('bEn').addEventListener('click', () => { c('braw').value = 3.94; VAI.refreshControls(el); compute(); });
    c('bId').addEventListener('click', () => { c('braw').value = 3.52; VAI.refreshControls(el); compute(); });
    el.addEventListener('change', (e) => { if (e.target === c('V') || e.target === c('T')) compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('thr') || e.target === c('braw')) compute(); }, 30));
    applyPreset(8);
  });

  /* =====================================================================
     GAMBAR 15.5 — simulasi Gaussian mainan: ganti vs akumulasi (ILUSTRATIF)
     ===================================================================== */
  const collapseSim = (seed, n = 25, G = 60) => {
    const g = TXT.rng(seed); let spare = null;
    const normal = () => { if (spare !== null) { const v = spare; spare = null; return v; } let u = 0; while (u === 0) u = g.uniform(); const v = g.uniform(), rr = Math.sqrt(-2 * Math.log(u)); spare = rr * Math.sin(2 * Math.PI * v); return rr * Math.cos(2 * Math.PI * v); };
    const fit = (xs) => { const m = xs.reduce((a, b) => a + b, 0) / xs.length; return [m, Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length)]; };
    const real = Array.from({ length: n }, normal);
    let data = real.slice(), pool = real.slice(); const sg = [], sa = [], mg = [], ma = [];
    for (let k = 0; k <= G; k++) {
      const [m1, s1] = fit(data), [m2, s2] = fit(pool); sg.push(s1); sa.push(s2); mg.push(m1); ma.push(m2);
      const nb = Array.from({ length: n }, () => m1 + s1 * normal()), na = Array.from({ length: n }, () => m2 + s2 * normal());
      data = nb; pool = pool.concat(na);
    }
    const tail = (m, s) => (s > 0 ? SIM.normCdf((-2 - m) / s) + 1 - SIM.normCdf((2 - m) / s) : 0);
    return { n, G, sg, sa, tailG: tail(mg[G], sg[G]), tailA: tail(ma[G], sa[G]) };
  };
  VAI.m15._collapse = collapseSim;
  VAI.lab('fig-collapse', (el) => {
    const { c, r } = kit(el); let seed = 1, res = null;
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!res) return;
      const items = [{ label: 'ganti (data lama dibuang)', color: theme.red }, { label: 'akumulasi (data asli disimpan)', color: theme.green }, { label: 'harapan teoretis ganti', color: theme.ink2, dash: [5, 4] }], rows = Plot.legendRows(ctx, items, w - 60, theme).length;
      const a = Plot.area(w, h, { l: 46, r: 14, t: 18 + 16 * rows, b: 36 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, res.G], y: [0, Math.max(1.4, ...res.sa, ...res.sg) * 1.05], xlabel: 'generasi', ylabel: 'σ̂ taksiran', theme, xticks: 6, yticks: 4 });
      const gs = res.sg.map((_, i) => i), ex = gs.map((g) => Math.sqrt(((res.n - 1) / res.n) ** g));
      Plot.line(ctx, gs, ex, sx, sy, { color: theme.ink2, width: 1.4, dash: [5, 4], clip: a });
      Plot.line(ctx, gs, res.sg, sx, sy, { color: theme.red, width: 2.2, clip: a });
      Plot.line(ctx, gs, res.sa, sx, sy, { color: theme.green, width: 2.2, clip: a });
      Plot.legendWrap(ctx, items, a.x0, 14, a.w, theme);
    }, { height: 260 });
    const run = () => { res = collapseSim(seed); plot.redraw(); r('out').innerHTML = stat(fx(res.sg[res.G], 3), `σ̂ ganti, generasi ${res.G}`, 'bad') + stat(fx(res.sa[res.G], 3), `σ̂ akumulasi, generasi ${res.G}`, 'good') + stat(pct(res.tailG, 2), 'P(|x| > 2) model ganti') + stat(pct(res.tailA, 2), 'P(|x| > 2) model akumulasi') + stat('4,55%', 'P(|x| > 2) distribusi asli') + stat(String(seed), 'seed simulasi'); };
    c('reseed').addEventListener('click', () => { seed = (seed % 9) + 1; run(); });
    run();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari riset R15 §7 dan skrip modul (bukan dari kode lab ini)
     ===================================================================== */
  VAI.m15.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const eqRow = (lab, name, got, exp) => ({ lab, name, got: String(got), exp: String(exp), tol: 0, pass: String(got) === String(exp) });
    const out = [];
    // --- pabrik
    out.push(eqRow('lab-pabrik-data-3d', 'mode B t = 0,7: dokumen per tahap', stageCounts(TRACE.t['0.7'].m).join(','), '210,210,186,167,139,131,131'));
    out.push(eqRow('lab-pabrik-data-3d', 'mode B t = 0,5 dan 0,9: tahap 4–6', stageCounts(TRACE.t['0.5'].m).slice(4).join(',') + '|' + stageCounts(TRACE.t['0.9'].m).slice(4).join(','), '131,126,126|164,156,156'));
    const comp = composition(TRACE.t['0.7'].m, 2);
    out.push(eqRow('lab-pabrik-data-3d', 'komposisi sesudah deteksi bahasa (b,p,d,h,e,s,k)', LKEYS.map((k) => comp[k]).join(','), '109,15,20,20,0,15,7'));
    out.push(eqRow('lab-pabrik-data-3d', 'byte, token, shard, PII (t = 0,7)', [TRACE.t['0.7'].byte.join('/'), TRACE.t['0.7'].token, TRACE.t['0.7'].shard, TRACE.t['0.7'].pii].join(' '), '101036/64386/56852/49954/41250/40078/39607 39738 10 45'));
    const mA = pabrikModel('A'), alive = [200]; [0, 1, 2].forEach((g) => alive.push(alive[alive.length - 1] - mA.fate.filter((f) => f === g).length));
    out.push(eqRow('lab-pabrik-data-3d', 'mode A: bola 200 → 96 → 46 → 22 (100 → 48 → 23 → ≈ 11%)', alive.join(','), '200,96,46,22'));
    out.push(row('lab-pabrik-data-3d', 'mode C: 3,8/240 (%)', 100 * 3.8 / 240, 1.583, 0.001));
    // --- minhash
    const SH = DOCS0.map((d) => shinglesOf(d, 3, 'word')), SC = DOCS0.map((d) => shinglesOf(d, 5, 'char'));
    out.push(eqRow('lab-minhash', 'fnv1a32("") / ("a") / ("budi membeli buku")', [fnv1a32(''), fnv1a32('a'), fnv1a32('budi membeli buku')].join(','), '2166136261,3826002220,3047079109'));
    out.push(row('lab-minhash', 'fmix32(fnv1a32("budi membeli buku"))', fmix32(fnv1a32('budi membeli buku')), 3271715134, 0));
    const pp = perms(8, 1948);
    out.push(eqRow('lab-minhash', 'A[0..3] dan B[0..3] (seed 1948)', Array.from(pp.A.slice(0, 4)).join(',') + '|' + Array.from(pp.B.slice(0, 4)).join(','), '1194717815,3943482323,172573997,1041179655|3377629906,3715504277,4061781834,387457984'));
    out.push(eqRow('lab-minhash', 'tanda tangan D1, K = 8', Array.from(sigOf(SH[0], 8, 1948)).join(','), '483570260,488794998,424763241,304545181,54867958,18830415,240640050,125195898'));
    const J = (a, b, S) => jac(S[a], S[b]);
    out.push(eqRow('lab-minhash', 'Jaccard kata-3: D1–D2, D1–D3, D2–D3, D1–D4', [J(0, 1, SH), J(0, 2, SH), J(1, 2, SH), J(0, 3, SH)].map((x) => `${x.inter}/${x.uni}`).join(','), '10/12,10/12,9/13,0/18'));
    out.push(eqRow('lab-minhash', 'Jaccard karakter-5: D1–D2, D1–D3, D2–D3, D1–D4, D2–D4', [J(0, 1, SC), J(0, 2, SC), J(1, 2, SC), J(0, 3, SC), J(1, 3, SC)].map((x) => `${x.inter}/${x.uni}`).join(','), '53/63,55/61,50/66,1/106,6/101'));
    const S256 = SH.map((s) => sigOf(s, 256, 1948)), est = (a, b, K) => estOf(S256[a], S256[b], K);
    [[16, [0.75, 0.6875, 0.5]], [64, [0.7969, 0.8125, 0.6562]], [128, [0.7969, 0.8281, 0.6641]], [256, [0.8008, 0.8281, 0.6641]]].forEach(([K, e]) => { const g = [est(0, 1, K), est(0, 2, K), est(1, 2, K)]; out.push(row('lab-minhash', `Ĵ K = ${K}: D1–D2 / D1–D3 / D2–D3 (maks selisih; acuan ${e.join(' / ')})`, Math.max(...g.map((x, i) => Math.abs(x - e[i]))), 0, 6e-5)); });
    out.push(eqRow('lab-minhash', 'pita cocok 16 × 8: D1–D2, D1–D3, D2–D3, D1–D4', [[0, 1], [0, 2], [1, 2], [0, 3]].map(([a, b]) => bandsEq(S256[a], S256[b], 16, 8)).join(','), '2,7,0,0'));
    out.push(eqRow('lab-minhash', 'pita cocok 32 × 4', [[0, 1], [0, 2], [1, 2], [0, 3]].map(([a, b]) => bandsEq(S256[a], S256[b], 32, 4)).join(','), '11,18,6,0'));
    out.push(row('lab-minhash', 'kurva S b = 20, r = 5: P(0,5)', sCurve(0.5, 20, 5), 0.470051, 1e-5), row('lab-minhash', 'kurva S b = 20, r = 5: P(0,8)', sCurve(0.8, 20, 5), 0.999644, 1e-5), row('lab-minhash', 'ambang (1/16)^(1/8)', Math.pow(1 / 16, 1 / 8), 0.7071, 1e-4), row('lab-minhash', 'RefinedWeb 450 × 20: P(0,75)', sCurve(0.75, 450, 20), 0.760527, 1e-5));
    // --- kalkulator
    const L3 = calc({ D: 15.6e12, V: 128256, braw: 3.94, T: 1e8, thr: 2, U: 15.6e12, tps: 3160494 });
    out.push(row('lab-kalkulator-korpus', 'Llama 3: byte token (×10¹²)', L3.tok / 1e12, 62.4, 1e-9), row('lab-kalkulator-korpus', 'Llama 3: teks mentah (×10¹²)', L3.raw / 1e12, 61.464, 1e-9), row('lab-kalkulator-korpus', 'Llama 3: shard 10⁸', L3.shards, 156000, 0), row('lab-kalkulator-korpus', 'Llama 3: sekali baca 2 GB/s (jam)', L3.tRead / 3600, 8.667, 0.001));
    const FE = calc({ D: 1e10, V: 50257, braw: 3.94, T: 1e8, thr: 0.5, U: 1e10, tps: 1 });
    out.push(row('lab-kalkulator-korpus', 'FineWeb-Edu 10BT: byte (×10¹⁰)', FE.tok / 1e10, 2, 1e-12), row('lab-kalkulator-korpus', 'FineWeb-Edu 10BT: shard', FE.shards, 100, 0), row('lab-kalkulator-korpus', 'FineWeb-Edu 10BT: baca 0,5 GB/s (s)', FE.tRead, 40, 1e-9));
    const BM = calc({ D: 142615, V: 88, braw: 4.46, T: 50000, thr: 2, U: 142615, tps: 1 });
    out.push(row('lab-kalkulator-korpus', 'Bahasa Mini: byte token', BM.tok, 285230, 0), row('lab-kalkulator-korpus', 'Bahasa Mini: shard 50.000', BM.shards, 3, 0));
    out.push(row('lab-kalkulator-korpus', 'DeepSeek-V3: token/s (juta)', 14.8e12 / (1300.8 * 3600) / 1e6, 3.160, 0.001), row('lab-kalkulator-korpus', 'DeepSeek-V3: MB/s uint32', calc({ D: 1, V: 129280, braw: 1, T: 1, thr: 1, U: 1, tps: 3160494 }).cons / 1e6, 12.64, 0.01));
    out.push(row('lab-kalkulator-korpus', 'nanoGPT epoch', 294.9e9 / 9035582198, 32.64, 0.005), eqRow('lab-kalkulator-korpus', 'lebar V 65.536 / 65.537', widthFor(65536) + '/' + widthFor(65537), '2/4'));
    // --- filter
    const f5 = filterAt(0.5), f6 = filterAt(0.6), f7 = filterAt(0.7), f8 = filterAt(0.8), f3 = filterAt(0.3), tk = topKThreshold(10), f10 = filterAt(tk);
    out.push(row('lab-filter-ambang', 't = 0,5: lolos buruk', f5.kb, 1767.4, 0.5), row('lab-filter-ambang', 't = 0,5: lolos baik', f5.KG, 2717.6, 0.5), row('lab-filter-ambang', 't = 0,5: presisi', f5.presisi, 0.6059, 0.001), row('lab-filter-ambang', 't = 0,5: recall', f5.recall, 0.9059, 0.001), row('lab-filter-ambang', 't = 0,5: entropi', f5.H, 0.803, 0.001), row('lab-filter-ambang', 't = 0,5: lolos total %', 100 * f5.total, 44.85, 0.01));
    out.push(row('lab-filter-ambang', 't = 0,6: presisi', f6.presisi, 0.7744, 0.001), row('lab-filter-ambang', 't = 0,6: porsi informal', f6.share[1], 0.1373, 0.001), row('lab-filter-ambang', 't = 0,7: baku/informal/teknis lolos (baku)', f7.kg[0], 1042.7, 0.5), row('lab-filter-ambang', 't = 0,7: presisi', f7.presisi, 0.8908, 0.001), row('lab-filter-ambang', 't = 0,7: recall', f7.recall, 0.4332, 0.001), row('lab-filter-ambang', 't = 0,7: entropi', f7.H, 0.574, 0.001));
    out.push(row('lab-filter-ambang', 't = 0,8: lolos total %', 100 * f8.total, 4.76, 0.01), row('lab-filter-ambang', 'top-10%: ambang', tk, 0.74, 0.005), row('lab-filter-ambang', 'top-10%: presisi', f10.presisi, 0.9181, 0.002), row('lab-filter-ambang', 'top-10%: porsi informal', f10.share[1], 0.064, 0.002), row('lab-filter-ambang', 't = 0,3: recall', f3.recall, 0.9967, 0.001), row('lab-filter-ambang', 'entropi awal', H0, 0.8535, 0.0001));
    // --- kontaminasi
    const ids = (st, n) => detectAll(st, n, 'any', 0.8).map((d, i) => (d.det ? i : -1)).filter((i) => i >= 0).join(',');
    const clean = Array(24).fill('bersih'), pre = PRESET_STATUS();
    out.push(eqRow('lab-kontaminasi', 'tanpa bocoran n = 3', ids(clean, 3), '2,5,8,11,14,17,18,19,20,21,22,23'), eqRow('lab-kontaminasi', 'tanpa bocoran n = 4 dan 5', ids(clean, 4) + '|' + ids(clean, 5), '18,19,20,21,22,23|18,19,20,21,22,23'), eqRow('lab-kontaminasi', 'tanpa bocoran n = 6, 8, 13', ids(clean, 6) + '|' + ids(clean, 8) + '|' + ids(clean, 13), '||'));
    out.push(eqRow('lab-kontaminasi', 'preset n = 8 dan 13', ids(pre, 8) + '|' + ids(pre, 13), '0,1,2,3,4,5|0,1,2,3,4,5'), eqRow('lab-kontaminasi', 'preset n = 6', ids(pre, 6), '0,1,2,3,4,5,17'), eqRow('lab-kontaminasi', 'preset n = 5', ids(pre, 5), '0,1,2,3,4,5,7,13,17,18,19,20,21,22,23'));
    out.push(row('lab-kontaminasi', 'preset n = 4: jumlah terdeteksi', ids(pre, 4).split(',').length, 20, 0), row('lab-kontaminasi', 'preset n = 3: jumlah terdeteksi', ids(pre, 3).split(',').length, 23, 0));
    const sk = skorKontam(pre, detectAll(pre, 8, 'any', 0.8), 0.4, 0.85);
    out.push(row('lab-kontaminasi', 'skor tampak', sk.tampak, 0.6625, 1e-9), row('lab-kontaminasi', 'skor sesudah buang terdeteksi', sk.bersih, 0.55, 1e-9));
    const cov = detectAll(pre, 4, 'cover', 0.8).map((d, i) => (d.det ? i : -1)).filter((i) => i >= 0).join(',');
    out.push(eqRow('lab-kontaminasi', 'cakupan ≥ 0,8, n = 4 (kontaminasi_mini.py)', cov, '0,1,2,3,4,5,17'));
    return out;
  };
})();
