/* Alat gambar canvas 2D bersama untuk video kursus (dipakai sejak v-backprop; v-fc-layer memuat salinan lamanya).
   Pakai: const K = Kanvas(document.getElementById('cv').getContext('2d')); const { T, seq, box, arrow, dot, nf } = K;
   Semua fungsi menggambar langsung ke konteks dan menghormati globalAlpha yang sedang berlaku. */
window.Kanvas = (g) => {
  const C = { acc: '#f25fb4', cyan: '#3ec7e9', yel: '#f6c445', vio: '#a68cff', gre: '#3fd093', ora: '#ff8a4c', red: '#ff6b6b', ink: '#e9ecf3', ink2: '#c3cad7', mut: '#8b95a9', line: '#2a3142', line2: '#3a4358', panel: '#141821', panel2: '#1b2130' };
  const MONO = '"JetBrains Mono", Consolas, monospace', SANS = 'Inter, "Segoe UI", system-ui, sans-serif';
  const seg = (t, a, b) => { const u = Math.max(0, Math.min(1, (t - a) / (b - a))); return u * u * (3 - 2 * u); };
  /** angka gaya Indonesia: koma desimal, tanda minus asli, nol di belakang dibuang (d = desimal maksimum) */
  const nf = (v, d = 2) => { let s = (Math.round(v * 10 ** d) / 10 ** d).toFixed(d); if (s.includes('.')) s = s.replace(/0+$/, '').replace(/\.$/, ''); if (s === '-0') s = '0'; return s.replace('.', ',').replace('-', '−'); };
  const nfp = (v, d = 2) => (v < 0 ? `(${nf(v, d)})` : nf(v, d));
  /** angka dengan desimal tetap */
  const fx = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('.', ',').replace('-', '−');
  const ribu = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  const T = (s, x, y, o = {}) => { g.save(); g.globalAlpha *= o.a ?? 1; g.font = `${o.w || 600} ${o.size || 30}px ${o.mono ? MONO : SANS}`; g.fillStyle = o.color || C.ink; g.textAlign = o.align || 'left'; g.textBaseline = 'middle'; g.fillText(s, x, y); g.restore(); };
  /** teks bersambung beraneka warna: parts = [[teks, warna, alpha?], …]; mengembalikan lebar total */
  const seq = (parts, x, y, o = {}) => { g.save(); g.font = `${o.w || 700} ${o.size || 40}px ${o.sans ? SANS : MONO}`; g.textBaseline = 'middle'; g.textAlign = 'left'; const ws = parts.map(([s]) => g.measureText(s).width), W = ws.reduce((a, b) => a + b, 0); let cx = o.align === 'center' ? x - W / 2 : o.align === 'right' ? x - W : x; const base = g.globalAlpha; parts.forEach(([s, col, a = 1], i) => { g.globalAlpha = base * (o.a ?? 1) * a; g.fillStyle = col || C.ink; g.fillText(s, cx, y); cx += ws[i]; }); g.restore(); return W; };
  const box = (x, y, w, h, r, fill, stroke, lw = 2) => { g.beginPath(); g.roundRect(x, y, w, h, r); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = lw; g.stroke(); } };
  const arrow = (x0, y0, x1, y1, col, lw = 3, head = 16) => { const a = Math.atan2(y1 - y0, x1 - x0); g.strokeStyle = col; g.fillStyle = col; g.lineWidth = lw; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1 - Math.cos(a) * head * 0.7, y1 - Math.sin(a) * head * 0.7); g.stroke(); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x1 - head * Math.cos(a - 0.42), y1 - head * Math.sin(a - 0.42)); g.lineTo(x1 - head * Math.cos(a + 0.42), y1 - head * Math.sin(a + 0.42)); g.closePath(); g.fill(); };
  const dot = (x, y, r, fill, stroke, lw = 2.5) => { g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = lw; g.stroke(); } };
  const line = (x0, y0, x1, y1, col, lw = 2, dash) => { g.save(); if (dash) g.setLineDash(dash); g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); g.restore(); };
  /** alpha masuk-keluar untuk jendela [a, b] detik */
  const fade = (t, a, b, fi = 0.5, fo = 0.4) => Math.min(seg(t, a, a + fi), 1 - seg(t, b - fo, b));
  /** jalankan f dengan globalAlpha dikali a */
  const alpha = (a, f) => { if (a <= 0) return; g.save(); g.globalAlpha *= a; f(); g.restore(); };
  return { g, C, MONO, SANS, seg, nf, nfp, fx, ribu, T, seq, box, arrow, dot, line, fade, alpha };
};
