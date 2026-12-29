/* Papan gambar untuk video yang garis waktunya mengikuti ucapan (<div id="root" data-duration="ucap">, satu <canvas id="cv">).
   Kalimat dinomori dari 0 sesuai urutan di naskah.json. Semua gerak adalah fungsi waktu: tanpa timer, tanpa acak yang tidak ber-seed.
   Area aman: judul y 110–200, gambar y 215–810, x 96–1824. Di bawah y 830 milik teks berjalan. Panduan: _swarm/VIDEO-DETAIL-GUIDE.md. */
window.Papan = (() => {
  const { seg, lerp, clamp, id, D } = Kit, Q = window.DIALOG.kalimat, BUNYI = window.DIALOG.putar, g = document.getElementById('cv').getContext('2d'), L = [];
  const C = { acc: '#f25fb4', cyan: '#3ec7e9', yel: '#f6c445', vio: '#a68cff', gre: '#3fd093', red: '#ff5e6e', ink: '#e9ecf3', ink2: '#c3cad7', mut: '#8b95a9', line: '#2a3142', panel: '#141821', bg: '#0b0d12' };
  let T = 0; // detik frame yang sedang digambar

  /* ---------- waktu ---------- */
  const S = (i) => Q[i].mulai, E = (i) => Q[i].akhir;
  /** 0→1 selama bagian a..b dari kalimat i (0 = awal kalimat, 1 = akhirnya; boleh di luar itu) */
  const p = (i, a = 0, b = 1) => seg(T, lerp(S(i), E(i), a), lerp(S(i), E(i), b));
  /** detik saat kata tertentu di kalimat i mulai diucapkan; ke = kemunculan ke-berapa */
  const saat = (i, kata, ke = 1) => { let n = 0; const k = Q[i].teks.split(' ').findIndex((v) => v.toLowerCase().includes(kata.toLowerCase()) && ++n === ke); if (k < 0) throw new Error(`kata "${kata}" tidak ada di kalimat ${i}: ${Q[i].teks}`); return Q[i].kata[k]; };
  /** 0→1 dalam 'lama' detik sejak kata itu diucapkan */
  const pada = (i, kata, lama = 0.5, ke = 1) => { const s = saat(i, kata, ke) - 0.08; return seg(T, s, s + lama); };
  /** 1 selama kalimat i..j diucapkan, dengan tepi halus: untuk menyorot */
  const saatini = (i, j = i) => Math.min(seg(T, S(i) - 0.15, S(i) + 0.2), 1 - seg(T, E(j) + 0.05, E(j) + 0.4));
  /** gambar f() dari awal kalimat i sampai kalimat sesudah j hampir mulai, termasuk selama jeda dan contoh suara; masuk dan keluarnya halus */
  const lapis = (i, j, f) => L.push([S(i) - 0.35, j >= Q.length - 1 ? D + 1 : Math.max(E(j) + 0.45, S(j + 1) - 0.4), f]);
  /** jalankan f dengan kejernihan dikali al */
  const redup = (al, f) => { if (al <= 0.003) return; g.save(); g.globalAlpha *= clamp(al); f(); g.restore(); };
  Kit.onFrame((t) => { T = t; g.clearRect(0, 0, 1920, 1080); for (const [a, b, f] of L) if (t >= a && t < b) redup(Math.min(seg(t, a, a + 0.5), 1 - seg(t, b - 0.35, b)), () => f(t)); });
  const akhir = (j) => (j >= Q.length - 1 ? D : Math.max(E(j) + 0.4, S(j + 1) - 0.45));
  const judul = (html, i, j) => Kit.title(html, Math.max(0.1, S(i) - 0.35), akhir(j));
  /** rumus KaTeX; bagian bertanda \htmlClass{h-nama}{…} menyala selama kalimat di sorot.nama = [i, j, warna] */
  const rumus = (tex, i, j, { x = 96, y = 212, sz = 44, sorot = {} } = {}) => {
    const e = Kit.eq(tex, S(i) - 0.2, akhir(j), { left: x + 'px', top: y + 'px', fontSize: sz + 'px' });
    Object.entries(sorot).forEach(([n, [a, b, warna = C.acc]]) => { const B = [...e.querySelectorAll('.h-' + n)]; Kit.onFrame((t) => B.forEach((v) => { v.style.color = t >= S(a) - 0.1 && t < E(b) + 0.15 ? warna : ''; })); });
    return e;
  };

  /* ---------- contoh suara ---------- */
  /** { mulai, akhir } contoh yang diputar; ke = pemutaran ke-berapa */
  const waktuPutar = (nama, ke = 1) => { const q = BUNYI.filter((v) => v.nama === nama)[ke - 1]; if (!q) throw new Error(`contoh "${nama}" tidak diputar ${ke} kali di naskah`); return q; };
  /** 0→1 lurus selama contoh itu diputar: 0 sebelumnya, 1 sesudahnya */
  const putar = (nama, ke) => { const q = waktuPutar(nama, ke); return clamp((T - q.mulai) / (q.akhir - q.mulai)); };
  /** detik di dalam contohnya (0 sebelum mulai, panjang penuh sesudah selesai), supaya jarum dan gelombang bergerak persis bersama suaranya */
  const detikPutar = (nama, ke) => { const q = waktuPutar(nama, ke); return clamp(T - q.mulai, 0, q.akhir - q.mulai); };
  /** 1 selama contoh itu terdengar, dengan tepi halus: untuk menyorot */
  const sedang = (nama, ke) => { const q = waktuPutar(nama, ke); return Math.min(seg(T, q.mulai - 0.15, q.mulai + 0.1), 1 - seg(T, q.akhir, q.akhir + 0.35)); };
  const SUARA = {};
  /** isi WAV-nya, sama persis dengan yang terdengar: { x: Float32Array −1..1, sr, lama } */
  const suara = (nama) => { if (!SUARA[nama]) { const c = (window.CONTOH || {})[nama]; if (!c) throw new Error(`contoh "${nama}" tidak ada di contoh.js; jalankan suara.py pratinjau`); const s = atob(c.pcm), x = new Float32Array(s.length / 2); for (let i = 0; i < x.length; i++) x[i] = (((s.charCodeAt(2 * i) | (s.charCodeAt(2 * i + 1) << 8)) << 16) >> 16) / 32768; SUARA[nama] = { x, sr: c.sr, lama: c.lama }; } return SUARA[nama]; };
  /** nilai gelombang di antara sampelnya (interpolasi sinc berjendela Hann, ±a sampel); t dalam detik */
  const nilai = (x, sr, t, a = 16) => { const n = t * sr, k = Math.floor(n), f = n - k; if (f < 1e-9) return x[k] || 0; const s = Math.sin(Math.PI * f) / Math.PI; let j = 0; for (let i = 1 - a; i <= a; i++) { const d = f - i; j += (x[k + i] || 0) * (i % 2 ? -s : s) / d * (0.5 + 0.5 * Math.cos((Math.PI * d) / a)); } return j; };

  /* ---------- bentuk dasar ---------- */
  /** teks; o = { sz, w: tebal, col, a: 'left'|'center'|'right', mono, al, maks: lebar terbesar } */
  const txt = (s, x, y, { sz = 30, w = 600, col = C.ink, a = 'left', mono = 0, al = 1, maks = 0 } = {}) => redup(al, () => {
    const f = (z) => `${w} ${z}px ${mono ? '"JetBrains Mono", Consolas, monospace' : 'Inter, "Segoe UI", sans-serif'}`; g.font = f(sz);
    if (maks) { const n = g.measureText(s).width; if (n > maks) g.font = f(Math.floor((sz * maks) / n)); }
    g.fillStyle = col; g.textAlign = a; g.fillText(s, x, y);
  });
  const lebar = (s, sz = 30, w = 600, mono = 0) => { g.save(); g.font = `${w} ${sz}px ${mono ? '"JetBrains Mono"' : 'Inter'}`; const n = g.measureText(s).width; g.restore(); return n; };
  /** beberapa potong teks berurutan dengan warna berbeda: [[teks, warna], …]; o sama dengan txt */
  const txt2 = (V, x, y, { sz = 30, w = 600, a = 'left', mono = 0, al = 1 } = {}) => { const n = V.map(([s]) => lebar(s, sz, w, mono)), t = n.reduce((i, v) => i + v, 0); let X = a === 'center' ? x - t / 2 : a === 'right' ? x - t : x; V.forEach(([s, col = C.ink], k) => { txt(s, X, y, { sz, w, mono, al, col }); X += n[k]; }); return t; };
  const kotak = (x, y, w, h, { isi, tepi, lw = 2.5, r = 14, al = 1, putus } = {}) => w > 0 && h > 0 && redup(al, () => { g.beginPath(); g.roundRect(x, y, w, h, Math.min(r, w / 2, h / 2)); if (isi) { g.fillStyle = isi; g.fill(); } if (tepi) { if (putus) g.setLineDash([10, 9]); g.strokeStyle = tepi; g.lineWidth = lw; g.stroke(); } });
  const garis = (x1, y1, x2, y2, { col = C.mut, lw = 3, al = 1, putus } = {}) => redup(al, () => { g.strokeStyle = col; g.lineWidth = lw; g.lineCap = 'round'; if (putus) g.setLineDash(putus === true ? [10, 10] : putus); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); });
  const bulat = (x, y, r, { isi = C.ink, tepi, lw = 3, al = 1 } = {}) => redup(al, () => { g.beginPath(); g.arc(x, y, Math.max(0, r), 0, 7); if (isi) { g.fillStyle = isi; g.fill(); } if (tepi) { g.strokeStyle = tepi; g.lineWidth = lw; g.stroke(); } });
  /** garis lewat titik-titik P = [[x, y], …] dalam piksel */
  const alur = (P, { col = C.acc, lw = 5, al = 1, putus } = {}) => P.length > 1 && redup(al, () => { g.strokeStyle = col; g.lineWidth = lw; g.lineJoin = g.lineCap = 'round'; if (putus) g.setLineDash(putus === true ? [12, 11] : putus); g.beginPath(); P.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke(); });
  /** panah yang tumbuh: u = 0..1; lengkung = simpangan tengahnya dalam piksel */
  const panah = (x1, y1, x2, y2, { col = C.mut, lw = 4, u = 1, lengkung = 0, al = 1, kepala = 16, putus } = {}) => { if (u <= 0.01) return; redup(al, () => {
    const n = Math.hypot(x2 - x1, y2 - y1) || 1, mx = (x1 + x2) / 2 - ((y2 - y1) / n) * lengkung * 2, my = (y1 + y2) / 2 + ((x2 - x1) / n) * lengkung * 2;
    const B = (v) => [(1 - v) ** 2 * x1 + 2 * v * (1 - v) * mx + v * v * x2, (1 - v) ** 2 * y1 + 2 * v * (1 - v) * my + v * v * y2];
    g.strokeStyle = g.fillStyle = col; g.lineWidth = lw; g.lineCap = 'round'; g.save(); if (putus) g.setLineDash([12, 10]); g.beginPath(); g.moveTo(x1, y1); for (let k = 1; k <= 24; k++) g.lineTo(...B((u * k) / 24)); g.stroke(); g.restore();
    const [ax, ay] = B(u), [bx, by] = B(Math.max(0, u - 0.04)), r = Math.atan2(ay - by, ax - bx); g.beginPath(); g.moveTo(ax + 3 * Math.cos(r), ay + 3 * Math.sin(r)); [2.6, -2.6].forEach((q) => g.lineTo(ax + kepala * Math.cos(r + q), ay + kepala * Math.sin(r + q))); g.closePath(); g.fill();
  }); };
  /** kurung datar dari x1 ke x2 di ketinggian y dengan tulisan; arah = 1 tulisan di bawah, −1 di atas */
  const kurung = (x1, x2, y, s, { col = C.yel, sz = 28, arah = 1, al = 1, lw = 3 } = {}) => redup(al, () => { garis(x1, y, x2, y, { col, lw }); [x1, x2].forEach((x) => garis(x, y - 11, x, y + 11, { col, lw })); txt(s, (x1 + x2) / 2, arah > 0 ? y + 18 + sz * 0.8 : y - 20, { sz, col, a: 'center' }); });
  /** label kecil berbingkai, berpusat di (x, y); mengembalikan lebarnya */
  const pil = (s, x, y, { sz = 26, col = C.ink, isi = C.panel, tepi = C.line, w = 650, mono = 0, al = 1, r = 99, pad = 20 } = {}) => { const n = lebar(s, sz, w, mono) + 2 * pad; kotak(x - n / 2, y - sz * 0.88, n, sz * 1.76, { isi, tepi, r, al }); txt(s, x, y + sz * 0.36, { sz, col, a: 'center', w, mono, al }); return n; };

  /* ---------- warna ---------- */
  const campur = (a, b, u) => { const h = (s) => [1, 3, 5].map((k) => parseInt(s.slice(k, k + 2), 16)), p1 = h(a), p2 = h(b); return `rgb(${p1.map((v, k) => Math.round(lerp(v, p2[k], clamp(u)))).join(',')})`; };
  const pudar = (warna, al) => warna + Math.round(clamp(al) * 255).toString(16).padStart(2, '0');
  const dua = (v, maks) => campur('#161b26', v >= 0 ? C.acc : C.cyan, Math.min(1, Math.abs(v) / (maks || 1)) * 0.82); // negatif biru, positif jingga
  const satu = (u, warna = C.acc) => campur('#161b26', warna, Math.pow(clamp(u), 0.75) * 0.9); // 0 gelap, 1 terang
  const HENTI = [[0, 11, 13, 18], [0.22, 42, 27, 94], [0.45, 139, 45, 140], [0.66, 255, 106, 61], [0.85, 246, 196, 69], [1, 255, 248, 220]];
  const LUT = Array.from({ length: 256 }, (_, i) => { const u = i / 255; let j = 1; while (HENTI[j][0] < u) j++; const a = HENTI[j - 1], b = HENTI[j], v = (u - a[0]) / (b[0] - a[0]); return [1, 2, 3].map((k) => Math.round(lerp(a[k], b[k], v))); });
  /** warna spektrogram kursus: 0 gelap, lalu ungu, jingga, kuning, 1 hampir putih */
  const panas = (u) => `rgb(${LUT[Math.round(clamp(u) * 255)].join(',')})`;

  /* ---------- benda ---------- */
  /** matriks angka; M = array baris. o: d desimal, warna(v,i,j), teks(v,i,j), buka(i,j) 0..1, sorot(i,j) warna bingkai, nama, baris[], kolom[], tinggi sel */
  const matriks = (M, x, y, sel, { d = 0, warna, teks, buka, sorot, nama, baris, kolom, sz, tinggi = sel, al = 1, namaCol = C.mut, rapat = 4, tinta } = {}) => redup(al, () => {
    const n = M.length, m = M[0].length, mk = Math.max(...M.flat().map(Math.abs), 1e-9), z = sz || Math.min(sel, tinggi) * 0.36;
    if (nama) txt(nama, x + (m * sel) / 2, y - (kolom ? 48 : 20), { sz: 27, col: namaCol, a: 'center' });
    (kolom || []).forEach((s, j) => txt(s, x + (j + 0.5) * sel, y - 14, { sz: 21, col: C.mut, a: 'center' })); (baris || []).forEach((s, i) => txt(s, x - 14, y + (i + 0.5) * tinggi + 7, { sz: 21, col: C.mut, a: 'right' }));
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const v = M[i][j], b = buka ? buka(i, j) : 1, X = x + j * sel, Y = y + i * tinggi, w = sel - rapat, h = tinggi - rapat;
      kotak(X, Y, w, h, { isi: '#11151e', tepi: C.line, lw: 1.5, r: 8 }); if (b > 0.003) { kotak(X, Y, w, h, { isi: warna ? warna(v, i, j) : dua(v, mk), r: 8, al: b }); txt(teks ? teks(v, i, j) : id(v, d), X + w / 2, Y + h / 2 + z * 0.36, { sz: z, mono: 1, a: 'center', al: b, col: tinta ? tinta(v, i, j) : C.ink }); }
      const s = sorot && sorot(i, j); if (s) kotak(X - 1, Y - 1, w + 2, h + 2, { tepi: s, lw: 4, r: 9 }); }
  });
  /** tumpukan kanal: tensor w×h dengan n lembar terlihat; bentuk = tulisan ukuran di bawahnya */
  const tensor = (x, y, w, h, n, { warna = C.cyan, nama, bentuk, al = 1, geser = 9 } = {}) => redup(al, () => { for (let k = n - 1; k >= 0; k--) kotak(x + k * geser, y - k * geser, w, h, { isi: campur('#141821', warna, 0.16 + (0.22 * (n - k)) / n), tepi: warna, lw: 2, r: 6 }); const cx = x + (w + (n - 1) * geser) / 2; if (nama) txt(nama, cx, y + h + 34, { sz: 26, a: 'center' }); if (bentuk) txt(bentuk, cx, y + h + (nama ? 66 : 34), { sz: 24, mono: 1, a: 'center', col: warna }); });
  /** sumbu dan kurva; xr, yr = rentang; xt, yt = [[nilai, tulisan], …] */
  const grafik = ({ x, y, w, h, xr, yr, xt = [], yt = [], xl, yl, al = 1, isi = '#10141d', sz = 22 }) => {
    const X = (v) => x + ((v - xr[0]) / (xr[1] - xr[0])) * w, Y = (v) => y + h - ((v - yr[0]) / (yr[1] - yr[0])) * h;
    redup(al, () => { kotak(x, y, w, h, { isi, tepi: C.line, lw: 2, r: 6 }); xt.forEach(([v, s]) => { garis(X(v), y, X(v), y + h, { col: C.line, lw: 1.5 }); txt(s, X(v), y + h + 12 + sz * 0.86, { sz, col: C.mut, a: 'center' }); }); yt.forEach(([v, s]) => { garis(x, Y(v), x + w, Y(v), { col: C.line, lw: 1.5 }); txt(s, x - 12, Y(v) + sz * 0.35, { sz, col: C.mut, a: 'right' }); }); if (xl) txt(xl, x + w / 2, y + h + 64, { sz: 25, col: C.mut, a: 'center' }); if (yl) txt(yl, x, y - 16, { sz: 25, col: C.mut }); });
    const P = (f) => (typeof f === 'function' ? Array.from({ length: 161 }, (_, k) => { const v = lerp(xr[0], xr[1], k / 160); return [v, f(v)]; }) : f), dalam = (f) => { g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip(); f(); g.restore(); };
    return { X, Y, dalam, titik: (a, b, o = {}) => bulat(X(a), Y(b), o.r || 9, o),
      /** f = fungsi atau daftar titik; u = bagian yang sudah tergambar */
      kurva: (f, { col = C.acc, lw = 5, u = 1, al: q = 1, putus } = {}) => redup(al * q, () => dalam(() => { const K = P(f), n = Math.max(1, Math.round((K.length - 1) * u)); if (u > 0.003) alur(K.slice(0, n + 1).map(([a, b]) => [X(a), Y(b)]), { col, lw, putus }); })),
      luas: (f, { col = C.acc, al: q = 0.25, dasar = 0, dari = xr[0], sampai = xr[1] } = {}) => redup(al * q, () => dalam(() => { const K = P(f).filter(([a]) => a >= dari && a <= sampai); if (!K.length) return; g.fillStyle = col; g.beginPath(); g.moveTo(X(K[0][0]), Y(dasar)); K.forEach(([a, b]) => g.lineTo(X(a), Y(b))); g.lineTo(X(K[K.length - 1][0]), Y(dasar)); g.fill(); })),
      tegak: (v, o = {}) => garis(X(v), y, X(v), y + h, { col: C.yel, putus: true, ...o }), datar: (v, o = {}) => garis(x, Y(v), x + w, Y(v), { col: C.yel, putus: true, ...o }) };
  };
  /** batang mendatar; V = [[nama, nilai, warna], …], maks = nilai saat penuh */
  const batang = (V, x, y, w, { maks = 1, tinggi = 46, jarak = 16, d = 2, satuan = '', lebarNama = 170, sz = 27, al = 1, buka } = {}) => redup(al, () => V.forEach(([n, v, warna = C.acc], k) => { const Y = y + k * (tinggi + jarak), b = buka ? buka(k) : 1, L0 = x + lebarNama, W = w - lebarNama - 130; txt(n, L0 - 18, Y + tinggi / 2 + sz * 0.36, { sz, a: 'right', al: b }); kotak(L0, Y, W, tinggi, { isi: '#161b26', r: 8, al: b }); kotak(L0, Y, Math.max(3, W * clamp(v / maks) * b), tinggi, { isi: warna, r: 8, al: b }); txt(id(v, d) + satuan, L0 + W + 16, Y + tinggi / 2 + sz * 0.36, { sz, mono: 1, al: b }); }));

  /* ---------- suara yang terlihat ---------- */
  /** bentuk gelombang x di x..x+w, berpusat di y, setinggi ±h. Jendela dari..sampai (detik). jarum = detik yang sedang diputar: sesudahnya berwarna mati.
      Diperbesar sampai sampelnya renggang, garisnya diinterpolasi sinc; titik = jari-jari tanda sampelnya. skala: dikalikan ke amplitudonya */
  const gelombang = (s, sr, { x, y, w, h, dari = 0, sampai = s.length / sr, col = C.cyan, lw = 3, titik = 0, tiang = 0, colTitik = C.yel, jarum = null, mati = '#33405a', skala = 1, al = 1 }) => redup(al, () => {
    const per = ((sampai - dari) * sr) / w, X = (t) => x + ((t - dari) / (sampai - dari)) * w, batas = jarum == null ? 1e9 : X(jarum); garis(x, y, x + w, y, { col: '#ffffff', lw: 1.5, al: 0.13 });
    const gambar = (a, b, warna) => { if (b - a < 1) return; g.strokeStyle = warna; g.lineWidth = per > 1.5 ? 2 : lw; g.lineJoin = 'round'; g.beginPath();
      if (per > 1.5) for (let q = Math.ceil((a - x) / 2) * 2; q < b - x; q += 2) { const i0 = Math.max(0, Math.floor(dari * sr + q * per)), i1 = Math.min(s.length, Math.ceil(dari * sr + (q + 2) * per)); let lo = 1, hi = -1; for (let i = i0; i < i1; i++) { if (s[i] < lo) lo = s[i]; if (s[i] > hi) hi = s[i]; } if (hi >= lo) { g.moveTo(x + q, y - hi * skala * h - 1); g.lineTo(x + q, y - lo * skala * h + 1); } }
      else for (let q = a; q <= b; q += 2) { const v = y - nilai(s, sr, dari + ((q - x) / w) * (sampai - dari)) * skala * h; q === a ? g.moveTo(q, v) : g.lineTo(q, v); }
      g.stroke(); };
    gambar(x, Math.min(x + w, batas), col); if (batas < x + w) gambar(Math.max(x, batas), x + w, mati);
    if (titik) for (let i = Math.max(0, Math.ceil(dari * sr - 1e-6)); i <= Math.min(s.length - 1, sampai * sr + 1e-6); i++) { const v = y - s[i] * skala * h; if (tiang) garis(X(i / sr), y, X(i / sr), v, { col: colTitik, lw: 2, al: tiang }); bulat(X(i / sr), v, titik, { isi: colTitik }); }
  });
  /** spektrogram x (hitung sekali saat dimuat). Warnanya dB terhadap 'acuan' (bawaan: bagian terkuat x sendiri); beri acuan yang sama untuk contoh yang dibandingkan */
  const spektrogram = (s, sr, { nFft = 1024, hop = 240, fmaks = 8000, rentang = 70, acuan } = {}) => {
    const M = DSP.stft(s, { nFft, hop }).mag, nb = Math.min(M[0].length, Math.floor((fmaks * nFft) / sr) + 1), maks = Math.max(...M.map((m) => m.reduce((a, b) => Math.max(a, b), 0))), k = acuan || maks;
    const cv = document.createElement('canvas'); cv.width = M.length; cv.height = nb; const c = cv.getContext('2d'), d = c.createImageData(M.length, nb);
    M.forEach((m, i) => { for (let b = 0; b < nb; b++) { const u = 1 + (20 * Math.log10(Math.max(m[b], 1e-9) / k)) / rentang, q = LUT[Math.round(clamp(u) * 255)], o = ((nb - 1 - b) * M.length + i) * 4; d.data[o] = q[0]; d.data[o + 1] = q[1]; d.data[o + 2] = q[2]; d.data[o + 3] = 255; } });
    c.putImageData(d, 0, 0); return { cv, M, nb, maks, lama: s.length / sr, df: sr / nFft, dt: hop / sr, fmaks: ((nb - 0.5) * sr) / nFft };
  };
  /** gambar spektrogram di kotak; u = bagian waktu yang sudah tampak; f0..f1 = frekuensi yang ditampilkan (Hz); latar = gambar kotak kosongnya */
  const peta = (P, { x, y, w, h, u = 1, f0 = 0, f1 = P.fmaks, al = 1, latar = 1 }) => redup(al, () => {
    if (latar) kotak(x, y, w, h, { isi: '#0b0d12', tepi: C.line, lw: 2, r: 4 }); const n = P.cv.width * clamp(u), a = P.cv.height * (1 - Math.min(f1, P.fmaks) / P.fmaks), b = P.cv.height * (1 - f0 / P.fmaks), atas = y + h * (1 - (Math.min(f1, P.fmaks) - f0) / (f1 - f0));
    if (n > 0.5) { g.save(); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(P.cv, 0, a, n, b - a, x, atas, w * clamp(u), y + h - atas); g.restore(); }
  });
  /** tulisan sumbu frekuensi di kiri kotak; F = [kHz, …], f0..f1 dalam Hz */
  const sumbuF = ({ x, y, h, f0 = 0, f1 }, F, { al = 1, sz = 23, satuan = 1 } = {}) => redup(al, () => F.forEach((v, k) => { const Y = y + h - ((v * 1000 - f0) / (f1 - f0)) * h; if (Y < y - 2 || Y > y + h + 2) return; garis(x - 10, Y, x - 2, Y, { col: C.mut, lw: 2 }); txt(String(v).replace('.', ',') + (satuan && k === F.length - 1 ? ' kHz' : ''), x - 18, Y + sz * 0.35, { sz, mono: 1, col: C.mut, a: 'right' }); }));
  /** jarum putar tegak */
  const jarum = (x, y1, y2, { col = C.ink, al = 1 } = {}) => redup(al, () => { garis(x, y1, x, y2, { col, lw: 10, al: 0.16 }); garis(x, y1, x, y2, { col, lw: 3.5 }); });

  /* ---------- pembuka dan penutup ---------- */
  /** judul besar di tengah selama kalimat pertama; baris kedua jingga. Gelombang di bawahnya hiasan */
  const pembuka = (atas, bawah, sampai) => L.push([-1, sampai, (t) => redup(seg(t, 0.05, 0.6), () => { txt(atas, 960, 408, { sz: 104, w: 800, a: 'center', maks: 1700 }); txt(bawah, 960, 528, { sz: 104, w: 800, a: 'center', col: C.acc, maks: 1700 }); const P = []; for (let x = 0; x <= 1920; x += 6) { const e = Math.exp(-(((x - 960) / 520) ** 2)); P.push([x, 690 + e * 84 * (Math.sin(x / 34 + t * 5) + 0.5 * Math.sin(x / 13 - t * 7))]); } alur(P, { lw: 4 }); })]);
  /** adegan terakhir: hal yang perlu diingat (muncul sesuai kalimatnya) dan lab untuk dicoba. P = [[nomor kalimat, teks, kata pemicunya bila ada], …] */
  const penutup = (i, P, lab) => { const j = Q.length - 1, st = P.length > 3 ? 122 : 146, t = st - 18, warna = [C.acc, C.cyan, C.yel, C.gre]; judul('Yang perlu diingat', i, j); lapis(i, j, () => { P.forEach(([k, s, kata], n) => { const y = 238 + n * st, v = kata ? pada(k, kata, 0.6) : p(k, 0, 0.35); redup(v, () => { kotak(96 + 30 * (1 - v), y, 1728, t, { isi: C.panel, tepi: warna[n % 4], r: 20 }); bulat(156 + 30 * (1 - v), y + t / 2, 28, { isi: warna[n % 4] }); txt(String(n + 1), 156 + 30 * (1 - v), y + t / 2 + 11, { sz: 30, w: 800, a: 'center', col: C.bg }); txt(s, 208 + 30 * (1 - v), y + t / 2 + 13, { sz: 37, maks: 1580 }); }); }); if (lab) pil(lab, 960, 238 + P.length * st + 44, { sz: 32, tepi: C.gre, col: C.gre, pad: 28, al: p(Math.min(i + 1, j), 0, 0.4) }); }); };

  return { g, C, Q, D, S, E, p, pada, saat, saatini, lapis, redup, judul, rumus, waktuPutar, putar, detikPutar, sedang, suara, nilai, txt, txt2, lebar, kotak, garis, bulat, alur, panah, kurung, pil, campur, pudar, dua, satu, panas, matriks, tensor, grafik, batang, gelombang, spektrogram, peta, sumbuF, jarum, pembuka, penutup, seg, lerp, clamp, id, detik: () => T };
})();
