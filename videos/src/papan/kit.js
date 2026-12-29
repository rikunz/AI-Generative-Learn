/* Garis waktu satu video: satu timeline GSAP yang dijeda, dalam detik nyata. Panjangnya dari dialog.js, jadi selalu mengikuti ucapan.
   Semua gerak adalah fungsi waktu: tanpa timer, jam, jaringan, atau acak yang tidak ber-seed. */
window.Kit = (() => {
  const G = window.DIALOG, R = document.getElementById('root'), D = G.durasi, tl = gsap.timeline({ paused: true }), draws = []; // draws: fungsi gambar per frame, f(detik)
  [R, ...R.querySelectorAll('.clip')].forEach((e) => { e.dataset.duration = D; });
  const el = (cls, html, style) => { const e = document.createElement('div'); e.className = cls; e.innerHTML = html; if (style) Object.assign(e.style, style); R.appendChild(e); return e; };
  tl.to({}, { duration: D, onUpdate() { const t = tl.time(); draws.forEach((f) => f(t)); } }, 0);
  tl.fromTo(el('bar', ''), { scaleX: 0 }, { scaleX: 1, duration: D, ease: 'none' }, 0);
  /** tampilkan elemen pada [a, b] detik dengan masuk dan keluar halus */
  const show = (e, a, b, { y = 26, d = 0.55 } = {}) => { gsap.set(e, { opacity: 0 }); tl.fromTo(e, { opacity: 0, y }, { opacity: 1, y: 0, duration: d, ease: 'power2.out' }, a); if (b < D - 0.01) tl.to(e, { opacity: 0, y: -y * 0.5, duration: 0.35, ease: 'power1.in' }, b - 0.35); return e; };
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)), ease = (u) => { u = clamp(u); return u * u * (3 - 2 * u); };
  return {
    R, D, tl, el, show, clamp, ease,
    /** progres halus 0→1 antara detik a dan b */
    seg: (t, a, b) => ease((t - a) / (b - a)), lerp: (a, b, u) => a + (b - a) * u,
    /** judul adegan; hurufnya mengecil bila lebih lebar dari 1700 px */
    title: (html, a, b) => { const e = el('title', html, { whiteSpace: 'nowrap' }), w = e.scrollWidth; if (w > 1700) e.style.fontSize = Math.floor((66 * 1700) / w) + 'px'; return show(e, a, b); },
    /** rumus KaTeX */
    eq: (tex, a, b, style) => { const e = el('eq', '', style); katex.render(tex, e, { displayMode: true, throwOnError: true, trust: true, strict: 'ignore' }); return show(e, a, b); },
    onFrame: (f) => draws.push(f),
    /** angka dengan koma desimal dan tanda minus yang benar */
    id: (v, d = 2) => { const s = v.toFixed(d); return (+s === 0 ? s.replace('-', '') : s).replace('.', ',').replace('-', '−'); },
    /** panggil sekali di akhir komposisi */
    done: () => { R.querySelector('.kick').insertAdjacentHTML('beforeend', '<i>suara: AI (VoxCPM2)</i>'); draws.push(Takarir.pasang(R, G)); draws.forEach((f) => f(0)); (window.__timelines = window.__timelines || {})[R.dataset.compositionId] = tl; },
  };
})();
