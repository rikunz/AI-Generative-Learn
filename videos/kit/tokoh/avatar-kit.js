// Lingkungan kecil untuk menggambar avatar: koordinat -100..100, dipotong lingkaran r = 100. 'g' = konteks canvas aktif.
var g, AVATAR = {}, KATALOG = [];
const K = { bg: '#0b0d12', panel: '#141821', line: '#2a3142', ink: '#e9ecf3', ink2: '#c3cad7', mut: '#8b95a9', acc: '#ff6a3d', cy: '#3ec7e9', vi: '#a68cff', gr: '#3fd093', ye: '#f6c445', red: '#ff5e6e' };
const cl = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)), lerp = (a, b, u) => a + (b - a) * u, ez = (t, a, b) => { const u = cl((t - a) / (b - a)); return u * u * (3 - 2 * u); };
function rr(x, y, w, h, r, f, st, lw = 2) { g.beginPath(); g.roundRect(x, y, w, h, r); if (f) { g.fillStyle = f; g.fill(); } if (st) { g.strokeStyle = st; g.lineWidth = lw; g.stroke(); } }
function ln(x1, y1, x2, y2, c, w = 2) { g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.strokeStyle = c; g.lineWidth = w; g.stroke(); }
function bulat(x, y, r, c) { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = c; g.fill(); }
function gambarAvatar(ctx, x, y, r, nama, warna, mulut, kedip, t, aktif) { g = ctx; g.save(); g.translate(x, y); g.beginPath(); g.arc(0, 0, r + r * .06, 0, 7); g.fillStyle = warna; g.fill(); g.beginPath(); g.arc(0, 0, r, 0, 7); g.fillStyle = K.panel; g.fill(); g.clip(); g.scale(r / 100, r / 100); AVATAR[nama](mulut, kedip, t, aktif); g.restore(); }
