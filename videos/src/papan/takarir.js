/* Bagian bawah layar (y 830–1073): teks berjalan narator, dan keterangan contoh suara selama contohnya diputar.
   Kata yang sudah diucapkan menjadi terang. Batang kecil di samping keterangan contoh naik turun mengikuti kerasnya suara itu. */
window.Takarir = (() => {
  const ATAS = 830, TINGGI = 243, HURUF = 42, BARIS = 60, TENGAH = 118, INK = '#e9ecf3', BELUM = '#6d778b', ACC = '#f25fb4', PANEL = '#141821', LINE = '#2a3142';
  const font = (w, z) => `${w} ${z}px Inter, "Segoe UI", sans-serif`, cl = (v) => Math.max(0, Math.min(1, v)), ez = (t, a, b) => { const u = cl((t - a) / (b - a)); return u * u * (3 - 2 * u); };
  /** kerasnya contoh suara per 1/30 detik, 0..1 terhadap bagiannya yang paling keras */
  function kerasnya(nama) {
    const s = atob(window.CONTOH[nama].pcm), n = window.CONTOH[nama].sr / 30, E = [];
    for (let a = 0; a < s.length / 2; a += n) { let j = 0, m = 0; for (let i = Math.round(a); i < Math.min(s.length / 2, Math.round(a + n)); i += 4) { const v = ((s.charCodeAt(2 * i) | (s.charCodeAt(2 * i + 1) << 8)) << 16) >> 16; j += v * v; m++; } E.push(Math.sqrt(j / Math.max(1, m))); }
    const k = Math.max(...E, 1); return E.map((v) => v / k);
  }
  /** G = window.DIALOG. Mengembalikan fungsi gambar(t), t = detik. */
  function pasang(akar, G) {
    const cv = document.createElement('canvas'); cv.width = 1920; cv.height = TINGGI; Object.assign(cv.style, { position: 'absolute', left: 0, top: ATAS + 'px' }); akar.appendChild(cv);
    const c = cv.getContext('2d'); c.font = font(600, HURUF); const spasi = c.measureText(' ').width, E = Object.fromEntries([...new Set(G.putar.map((q) => q.nama))].map((n) => [n, kerasnya(n)]));
    // pecah tiap kalimat menjadi baris sekali saja, sama panjang; tiap kata tahu kapan ia mulai diucapkan
    const penggal = (q, lebar) => { const B = [[]]; let x = 0; q.teks.split(' ').forEach((v, i) => { const w = c.measureText(v).width; if (x && x + w > lebar) { B.push([]); x = 0; } B[B.length - 1].push({ v, x, w, t: q.kata[i] }); x += w + spasi; }); return B; };
    const L = G.kalimat.map((q, i) => { let b = penggal(q, 1500); const n = b.length; if (n > 1) for (let w = 1480; w > 400; w -= 20) { const d = penggal(q, w); if (d.length > n) break; b = d; }
      const lanjut = G.kalimat[i + 1] ? G.kalimat[i + 1].mulai - 0.1 : 1e9, bunyi = G.putar.find((p) => p.kalimat === i); return { ...q, b, habis: Math.min(q.akhir + 0.9, lanjut, bunyi ? bunyi.mulai - 0.02 : 1e9) }; });
    const teks = (t) => { for (const q of L) { const o = Math.min(ez(t, q.mulai - 0.1, q.mulai + 0.08), 1 - ez(t, q.habis - 0.12, q.habis)); if (o <= 0.003) continue;
      c.save(); c.globalAlpha = o; c.font = font(600, HURUF); c.textBaseline = 'middle'; c.textAlign = 'left'; q.b.forEach((b, r) => { const a = b[b.length - 1], x = 960 - (a.x + a.w) / 2, y = TENGAH + (r - (q.b.length - 1) / 2) * BARIS; b.forEach((k) => { c.fillStyle = t >= k.t - 0.04 ? INK : BELUM; c.fillText(k.v, x + k.x, y); }); }); c.restore(); } };
    const bunyi = (t) => { for (const q of G.putar) { const o = Math.min(ez(t, q.mulai - 0.18, q.mulai), 1 - ez(t, q.akhir, q.akhir + 0.22)); if (o <= 0.003) continue; const e = E[q.nama], f = Math.floor((t - q.mulai) * 30), u = cl((t - q.mulai) / (q.akhir - q.mulai));
      c.save(); c.globalAlpha = o; c.font = font(650, 36); const w = c.measureText(q.label).width + 156, x = 960 - w / 2, y = TENGAH - 40; c.beginPath(); c.roundRect(x, y, w, 80, 40); c.fillStyle = PANEL; c.fill(); c.strokeStyle = LINE; c.lineWidth = 3; c.stroke();
      c.save(); c.beginPath(); c.roundRect(x, y, w, 80, 40); c.clip(); c.fillStyle = ACC; c.fillRect(x, y + 74, w * u, 6); c.restore(); // kemajuan pemutaran
      for (let k = 0; k < 6; k++) { const h = 7 + 37 * (e[f - 5 + k] || 0); c.fillStyle = ACC; c.beginPath(); c.roundRect(x + 38 + k * 11, TENGAH - 1 - h / 2, 6, h, 3); c.fill(); }
      c.fillStyle = INK; c.textBaseline = 'middle'; c.textAlign = 'left'; c.fillText(q.label, x + 118, TENGAH - 1); c.restore(); } };
    return (t) => { c.clearRect(0, 0, 1920, TINGGI); teks(t); bunyi(t); };
  }
  return { pasang };
})();
