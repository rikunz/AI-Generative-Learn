/* ==========================================================================
   IMG — toolkit citra & aljabar linear untuk lab (classic script → window.IMG)
   Citra = { c, h, w, data: Float32Array(c*h*w) } dengan urutan CHW (seperti PyTorch), nilai umumnya [0, 1].
   Diuji silang terhadap scipy / scikit-image / Pillow / torch: tools/lib-tests/.
   ========================================================================== */
(function () {
  'use strict';
  const IMG = (window.IMG = {});
  const TAU = 2 * Math.PI;
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const isArr = (x) => Array.isArray(x) || ArrayBuffer.isView(x);

  /* ---------- RNG deterministik (replika Python: project/llm_mini/rng.py) ---------- */
  IMG.rng = (seed) => {
    let s = (seed >>> 0) || 0x9e3779b9;
    const uniform = () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    let spare = null;
    const normal = () => { if (spare !== null) { const v = spare; spare = null; return v; } let u = 0, v = 0; while (u === 0) u = uniform(); v = uniform(); const r = Math.sqrt(-2 * Math.log(u)); spare = r * Math.sin(TAU * v); return r * Math.cos(TAU * v); };
    const int = (a, b) => a + Math.floor(uniform() * (b - a + 1));
    const perm = (n) => { const p = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = int(0, i); const t = p[i]; p[i] = p[j]; p[j] = t; } return p; };
    return { uniform, normal, int, perm, pick: (arr) => arr[Math.floor(uniform() * arr.length)], randn: (n) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = normal(); return o; } };
  };

  /* ---------- tensor citra ---------- */
  IMG.make = (c, h, w, fill) => { const data = new Float32Array(c * h * w); if (fill) data.fill(fill); return { c, h, w, data }; };
  IMG.wrap = (data, c, h, w) => ({ c, h, w, data: data instanceof Float32Array ? data : Float32Array.from(data) });
  IMG.clone = (im) => ({ c: im.c, h: im.h, w: im.w, data: im.data.slice() });
  /** fn(y, x, k) → nilai */
  IMG.fromFn = (c, h, w, fn) => { const o = IMG.make(c, h, w); let i = 0; for (let k = 0; k < c; k++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) o.data[i++] = fn(y, x, k); return o; };
  /** array 2D → 1×H×W */
  IMG.fromRows = (rows) => IMG.fromFn(1, rows.length, rows[0].length, (y, x) => rows[y][x]);
  IMG.toRows = (im, k = 0) => Array.from({ length: im.h }, (_, y) => Array.from(im.data.subarray((k * im.h + y) * im.w, (k * im.h + y + 1) * im.w)));
  /** satu kanal sebagai 1×H×W (berbagi memori) */
  IMG.channel = (im, k) => ({ c: 1, h: im.h, w: im.w, data: im.data.subarray(k * im.h * im.w, (k + 1) * im.h * im.w) });
  /** gabungkan citra di sumbu kanal */
  IMG.stack = (ims) => { const { h, w } = ims[0], c = ims.reduce((s, m) => s + m.c, 0), o = IMG.make(c, h, w); let k = 0; ims.forEach((m) => { o.data.set(m.data, k * h * w); k += m.c; }); return o; };
  IMG.at = (im, k, y, x) => im.data[(k * im.h + y) * im.w + x];
  IMG.map = (im, f) => { const o = IMG.make(im.c, im.h, im.w); for (let i = 0; i < o.data.length; i++) o.data[i] = f(im.data[i], i); return o; };
  /** ka·a + kb·b (b boleh skalar) */
  IMG.add = (a, b, ka = 1, kb = 1) => { const o = IMG.make(a.c, a.h, a.w), s = typeof b === 'number'; for (let i = 0; i < o.data.length; i++) o.data[i] = ka * a.data[i] + kb * (s ? b : b.data[i]); return o; };
  IMG.mul = (a, b) => { const o = IMG.make(a.c, a.h, a.w), s = typeof b === 'number'; for (let i = 0; i < o.data.length; i++) o.data[i] = a.data[i] * (s ? b : b.data[i]); return o; };
  IMG.clamp = (im, lo = 0, hi = 1) => IMG.map(im, (v) => clamp(v, lo, hi));
  IMG.stats = (im) => { const d = isArr(im) ? im : im.data; let mn = Infinity, mx = -Infinity, s = 0, s2 = 0; for (let i = 0; i < d.length; i++) { const v = d[i]; if (v < mn) mn = v; if (v > mx) mx = v; s += v; s2 += v * v; } const mean = s / d.length; return { min: mn, max: mx, mean, std: Math.sqrt(Math.max(0, s2 / d.length - mean * mean)) }; };
  /** skala min–max ke [0, 1] */
  IMG.norm01 = (im) => { const { min, max } = IMG.stats(im), r = max - min || 1; return IMG.map(im, (v) => (v - min) / r); };
  /** luma: 'bt601' (default; sama dengan PIL 'L' dan OpenCV) atau 'bt709' */
  IMG.gray = (im, std = 'bt601') => { if (im.c === 1) return IMG.clone(im); const [a, b, c] = std === 'bt709' ? [0.2126, 0.7152, 0.0722] : [0.299, 0.587, 0.114], n = im.h * im.w, d = im.data, o = IMG.make(1, im.h, im.w); for (let i = 0; i < n; i++) o.data[i] = a * d[i] + b * d[n + i] + c * d[2 * n + i]; return o; };
  IMG.toRGB = (im) => (im.c === 3 ? im : IMG.stack([IMG.channel(im, 0), IMG.channel(im, 0), IMG.channel(im, 0)]));
  IMG.crop = (im, y0, x0, h, w) => IMG.fromFn(im.c, h, w, (y, x, k) => IMG.at(im, k, y + y0, x + x0));
  IMG.flipX = (im) => IMG.fromFn(im.c, im.h, im.w, (y, x, k) => IMG.at(im, k, y, im.w - 1 - x));
  IMG.flipY = (im) => IMG.fromFn(im.c, im.h, im.w, (y, x, k) => IMG.at(im, k, im.h - 1 - y, x));
  IMG.rot90 = (im) => IMG.fromFn(im.c, im.w, im.h, (y, x, k) => IMG.at(im, k, x, im.w - 1 - y));
  const padIdx = { // indeks di luar batas → indeks sumber (−1 = nol)
    zero: (i, n) => (i < 0 || i >= n ? -1 : i),
    replicate: (i, n) => clamp(i, 0, n - 1),
    reflect: (i, n) => { if (n === 1) return 0; const p = 2 * (n - 1); i = ((i % p) + p) % p; return i < n ? i : p - i; }, // tanpa mengulang tepi (torch 'reflect')
    symmetric: (i, n) => { const p = 2 * n; i = ((i % p) + p) % p; return i < n ? i : p - 1 - i; }, // mengulang tepi (scipy 'reflect')
    circular: (i, n) => ((i % n) + n) % n,
  };
  IMG.pad = (im, p, mode = 'zero') => { const f = padIdx[mode]; return IMG.fromFn(im.c, im.h + 2 * p, im.w + 2 * p, (y, x, k) => { const a = f(y - p, im.h), b = f(x - p, im.w); return a < 0 || b < 0 ? 0 : IMG.at(im, k, a, b); }); };
  /** sampel bilinear di posisi pecahan (y, x) dalam indeks piksel; tepi di-clamp */
  IMG.sample = (im, k, y, x) => { const y0 = Math.floor(y), x0 = Math.floor(x), fy = y - y0, fx = x - x0, g = (a, b) => IMG.at(im, k, clamp(a, 0, im.h - 1), clamp(b, 0, im.w - 1)); return (1 - fy) * ((1 - fx) * g(y0, x0) + fx * g(y0, x0 + 1)) + fy * ((1 - fx) * g(y0 + 1, x0) + fx * g(y0 + 1, x0 + 1)); };
  /** warp: inv(y, x) → [ySumber, xSumber] atau null (→ fill) */
  IMG.warp = (im, inv, h = im.h, w = im.w, fill = 0) => IMG.fromFn(im.c, h, w, (y, x, k) => { const p = inv(y, x); return !p || p[0] < -0.5 || p[1] < -0.5 || p[0] > im.h - 0.5 || p[1] > im.w - 0.5 ? fill : IMG.sample(im, k, p[0], p[1]); });
  IMG.rotate = (im, deg, fill = 0) => { const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a), cy = (im.h - 1) / 2, cx = (im.w - 1) / 2; return IMG.warp(im, (y, x) => [cy + c * (y - cy) + s * (x - cx), cx - s * (y - cy) + c * (x - cx)], im.h, im.w, fill); };
  IMG.hist = (im, bins = 32, lo = 0, hi = 1) => { const d = isArr(im) ? im : im.data, h = new Array(bins).fill(0), w = (hi - lo) / bins; for (let i = 0; i < d.length; i++) { const v = d[i]; if (v >= lo && v <= hi) h[Math.min(bins - 1, Math.floor((v - lo) / w))]++; } return h; };

  /* ---------- kernel & konvolusi (cross-correlation, sama dengan torch) ---------- */
  const gk1 = (sigma, r) => { const k = []; let s = 0; for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k.push(v); s += v; } return k.map((v) => v / s); };
  IMG.kernels = {
    identity: () => [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    box: (n = 3) => Array.from({ length: n }, () => new Array(n).fill(1 / (n * n))),
    gaussian: (sigma = 1, r = Math.max(1, Math.ceil(3 * sigma))) => { const k = gk1(sigma, r); return k.map((a) => k.map((b) => a * b)); },
    sobelX: () => [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    sobelY: () => [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    laplacian: () => [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    sharpen: () => [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    emboss: () => [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
    /** theta radian, lambda = panjang gelombang (px) */
    /** zeroMean=true menghilangkan respons terhadap area rata */
    gabor: ({ size = 9, sigma = 2, theta = 0, lambda = 4, gamma = 0.5, psi = 0, zeroMean = false } = {}) => { const r = size >> 1, K = Array.from({ length: size }, (_, i) => Array.from({ length: size }, (_, j) => { const y = i - r, x = j - r, a = x * Math.cos(theta) + y * Math.sin(theta), b = -x * Math.sin(theta) + y * Math.cos(theta); return Math.exp(-(a * a + gamma * gamma * b * b) / (2 * sigma * sigma)) * Math.cos((TAU * a) / lambda + psi); })); if (!zeroMean) return K; const m = K.flat().reduce((s, v) => s + v, 0) / (size * size); return K.map((q) => q.map((v) => v - m)); },
  };
  /**
   * Terapkan satu kernel 2D ke setiap kanal. opt: { stride=1, pad='same'|angka=0, dilation=1, padMode='zero'|'reflect'|'replicate'|'symmetric'|'circular', flip=false }
   * flip=true → konvolusi matematis (kernel diputar 180°).
   */
  IMG.conv2d = (im, K, opt = {}) => {
    const kh = K.length, kw = K[0].length, s = opt.stride || 1, dl = opt.dilation || 1;
    const ph = opt.pad === 'same' ? (dl * (kh - 1)) >> 1 : opt.pad || 0, pw = opt.pad === 'same' ? (dl * (kw - 1)) >> 1 : opt.pad || 0;
    const H = Math.floor((im.h + 2 * ph - dl * (kh - 1) - 1) / s) + 1, W = Math.floor((im.w + 2 * pw - dl * (kw - 1) - 1) / s) + 1;
    if (H < 1 || W < 1) throw new Error('IMG.conv2d: kernel lebih besar daripada citra');
    const f = padIdx[opt.padMode || 'zero'], o = IMG.make(im.c, H, W);
    const kk = new Float64Array(kh * kw); for (let a = 0; a < kh; a++) for (let b = 0; b < kw; b++) kk[a * kw + b] = opt.flip ? K[kh - 1 - a][kw - 1 - b] : K[a][b];
    const ys = Array.from({ length: H }, (_, y) => Int32Array.from({ length: kh }, (_, a) => f(y * s - ph + a * dl, im.h)));
    const xs = Array.from({ length: W }, (_, x) => Int32Array.from({ length: kw }, (_, b) => f(x * s - pw + b * dl, im.w)));
    for (let k = 0; k < im.c; k++) { const off = k * im.h * im.w; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let v = 0; for (let a = 0; a < kh; a++) { const yy = ys[y][a]; if (yy < 0) continue; const row = off + yy * im.w; for (let b = 0; b < kw; b++) { const xx = xs[x][b]; if (xx >= 0) v += kk[a * kw + b] * im.data[row + xx]; } } o.data[(k * H + y) * W + x] = v; } }
    return o;
  };
  /** konvolusi separabel: ky (vertikal) lalu kx (horizontal); ukuran tetap */
  IMG.sepConv = (im, ky, kx, padMode = 'symmetric') => IMG.conv2d(IMG.conv2d(im, ky.map((v) => [v]), { pad: 'same', padMode }), [Array.from(kx)], { pad: 'same', padMode });
  /** Gaussian blur; default identik scipy.ndimage.gaussian_filter(mode='reflect', truncate=4) */
  IMG.blur = (im, sigma, { truncate = 4, padMode = 'symmetric' } = {}) => { if (!(sigma > 0)) return IMG.clone(im); const k = gk1(sigma, Math.floor(truncate * sigma + 0.5)); return IMG.sepConv(im, k, k, padMode); };
  /** magnitudo & arah gradien Sobel dari luma */
  IMG.gradient = (im) => { const g = IMG.gray(im), gx = IMG.conv2d(g, IMG.kernels.sobelX(), { pad: 'same', padMode: 'replicate' }), gy = IMG.conv2d(g, IMG.kernels.sobelY(), { pad: 'same', padMode: 'replicate' }); const mag = IMG.make(1, g.h, g.w), ang = IMG.make(1, g.h, g.w); for (let i = 0; i < mag.data.length; i++) { mag.data[i] = Math.hypot(gx.data[i], gy.data[i]); ang.data[i] = Math.atan2(gy.data[i], gx.data[i]); } return { gx, gy, mag, ang }; };

  /* ---------- resize ---------- */
  const cubic = (a) => (x) => { x = Math.abs(x); return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0; };
  const sinc = (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
  const FILT = { box: [(x) => (x > -0.5 && x <= 0.5 ? 1 : 0), 0.5], bilinear: [(x) => Math.max(0, 1 - Math.abs(x)), 1], bicubic: [cubic(-0.5), 2], bicubic75: [cubic(-0.75), 2], lanczos: [(x) => (Math.abs(x) < 3 ? sinc(x) * sinc(x / 3) : 0), 3] };
  function weights1d(nIn, nOut, mode, aa) {
    const sc = nIn / nOut, out = [];
    if (mode === 'nearest') { for (let i = 0; i < nOut; i++) out.push({ s: clamp(Math.floor((i + 0.5) * sc), 0, nIn - 1), w: [1] }); return out; }
    const [f, sup0] = FILT[mode === 'area' ? 'box' : mode] || FILT.bilinear;
    const fs = aa || mode === 'area' ? Math.max(1, sc) : 1, sup = sup0 * fs;
    for (let i = 0; i < nOut; i++) {
      const c = (i + 0.5) * sc;
      if (aa || mode === 'area') { // gaya Pillow: jendela dipotong di tepi lalu dinormalisasi
        const a = Math.max(0, Math.trunc(c - sup + 0.5)), b = Math.min(nIn, Math.trunc(c + sup + 0.5)); let w = []; for (let x = a; x < b; x++) w.push(f((x + 0.5 - c) / fs));
        const s = w.reduce((p, q) => p + q, 0) || 1; out.push({ s: a, w: w.map((v) => v / s) });
      } else { // gaya torch antialias=False: tetangga tetap, tepi di-clamp
        const a = Math.floor(c - 0.5) - Math.ceil(sup0) + 1, acc = {}; for (let x = a; x < a + 2 * Math.ceil(sup0); x++) { const xi = clamp(x, 0, nIn - 1); acc[xi] = (acc[xi] || 0) + f(x + 0.5 - c); }
        const ks = Object.keys(acc).map(Number).sort((p, q) => p - q); out.push({ s: ks[0], w: ks.map((k) => acc[k]) });
      }
    }
    return out;
  }
  /**
   * Resize. mode: 'nearest' | 'bilinear' | 'bicubic' (a=−0,5 Pillow) | 'bicubic75' (a=−0,75 OpenCV/torch tanpa antialias) | 'lanczos' | 'area'
   * antialias=true meniru Pillow (kernel dilebarkan saat mengecilkan); false meniru F.interpolate(align_corners=False).
   */
  IMG.resize = (im, h, w, mode = 'bilinear', antialias = true) => {
    const wx = weights1d(im.w, w, mode, antialias), wy = weights1d(im.h, h, mode, antialias);
    const t = IMG.make(im.c, im.h, w), o = IMG.make(im.c, h, w);
    for (let k = 0; k < im.c; k++) for (let y = 0; y < im.h; y++) { const r = (k * im.h + y) * im.w; for (let x = 0; x < w; x++) { const q = wx[x]; let v = 0; for (let j = 0; j < q.w.length; j++) v += q.w[j] * im.data[r + q.s + j]; t.data[(k * im.h + y) * w + x] = v; } }
    for (let k = 0; k < im.c; k++) for (let y = 0; y < h; y++) { const q = wy[y], r = (k * h + y) * w; for (let j = 0; j < q.w.length; j++) { const a = q.w[j], src = (k * im.h + q.s + j) * w; for (let x = 0; x < w; x++) o.data[r + x] += a * t.data[src + x]; } }
    return o;
  };

  /* ---------- FFT ---------- */
  const tw = {};
  function tables(n) { let t = tw[n]; if (!t) { const c = new Float64Array(n >> 1), s = new Float64Array(n >> 1); for (let k = 0; k < n >> 1; k++) { c[k] = Math.cos((TAU * k) / n); s[k] = Math.sin((TAU * k) / n); } t = tw[n] = { c, s }; } return t; }
  function fftPow2(re, im, inverse) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    const { c, s } = tables(n), sg = inverse ? 1 : -1;
    for (let len = 2; len <= n; len <<= 1) { const half = len >> 1, step = n / len; for (let i = 0; i < n; i += len) for (let k = 0; k < half; k++) { const wr = c[k * step], wi = sg * s[k * step], a = i + k, b = a + half, br = re[b] * wr - im[b] * wi, bi = re[b] * wi + im[b] * wr; re[b] = re[a] - br; im[b] = im[a] - bi; re[a] += br; im[a] += bi; } }
    if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
  }
  const blu = {};
  function fftBluestein(re, im, inverse) {
    const n = re.length; let B = blu[n];
    if (!B) {
      const m = 2 ** Math.ceil(Math.log2(2 * n - 1)), wr = new Float64Array(n), wi = new Float64Array(n);
      for (let k = 0; k < n; k++) { const a = (Math.PI * ((k * k) % (2 * n))) / n; wr[k] = Math.cos(a); wi[k] = -Math.sin(a); }
      const br = new Float64Array(m), bi = new Float64Array(m); br[0] = wr[0]; bi[0] = -wi[0];
      for (let k = 1; k < n; k++) { br[k] = br[m - k] = wr[k]; bi[k] = bi[m - k] = -wi[k]; }
      fftPow2(br, bi, false); B = blu[n] = { m, wr, wi, br, bi };
    }
    const { m, wr, wi, br, bi } = B, ar = new Float64Array(m), ai = new Float64Array(m);
    for (let k = 0; k < n; k++) { const xr = re[k], xi = inverse ? -im[k] : im[k]; ar[k] = xr * wr[k] - xi * wi[k]; ai[k] = xr * wi[k] + xi * wr[k]; }
    fftPow2(ar, ai, false);
    for (let k = 0; k < m; k++) { const r = ar[k] * br[k] - ai[k] * bi[k]; ai[k] = ar[k] * bi[k] + ai[k] * br[k]; ar[k] = r; }
    fftPow2(ar, ai, true);
    for (let k = 0; k < n; k++) { const r = ar[k] * wr[k] - ai[k] * wi[k], i = ar[k] * wi[k] + ai[k] * wr[k]; re[k] = inverse ? r / n : r; im[k] = inverse ? -i / n : i; }
  }
  /** FFT 1D in-place (Float64Array re, im), panjang bebas */
  IMG.fft1 = (re, im, inverse = false) => { const n = re.length; if (n < 2) return; if ((n & (n - 1)) === 0) fftPow2(re, im, inverse); else fftBluestein(re, im, inverse); };
  function fft2raw(re, im, h, w, inverse) {
    const r = new Float64Array(w), i = new Float64Array(w);
    for (let y = 0; y < h; y++) { r.set(re.subarray(y * w, (y + 1) * w)); i.set(im.subarray(y * w, (y + 1) * w)); IMG.fft1(r, i, inverse); re.set(r, y * w); im.set(i, y * w); }
    const r2 = new Float64Array(h), i2 = new Float64Array(h);
    for (let x = 0; x < w; x++) { for (let y = 0; y < h; y++) { r2[y] = re[y * w + x]; i2[y] = im[y * w + x]; } IMG.fft1(r2, i2, inverse); for (let y = 0; y < h; y++) { re[y * w + x] = r2[y]; im[y * w + x] = i2[y]; } }
  }
  /** FFT 2D satu kanal → { h, w, re, im } (Float64Array), tanpa shift, sama dengan np.fft.fft2 */
  IMG.fft2 = (im, k = 0) => { const { h, w } = im, re = Float64Array.from(im.data.subarray(k * h * w, (k + 1) * h * w)), ii = new Float64Array(h * w); fft2raw(re, ii, h, w, false); return { h, w, re, im: ii }; };
  /** invers; mengembalikan bagian real sebagai citra 1×H×W */
  IMG.ifft2 = (F) => { const re = F.re.slice(), ii = F.im.slice(); fft2raw(re, ii, F.h, F.w, true); return { c: 1, h: F.h, w: F.w, data: Float32Array.from(re) }; };
  /** indeks sumber untuk tampilan ter-shift: baris/kolom tampilan → baris/kolom FFT */
  IMG.shiftIdx = (i, n) => (i + Math.ceil(n / 2)) % n;
  /** frekuensi bertanda (siklus/piksel) untuk indeks FFT i, sama dengan np.fft.fftfreq */
  IMG.freq = (i, n) => (i < Math.ceil(n / 2) ? i : i - n) / n;
  /** log(1+|F|) ter-shift (DC di tengah) sebagai 1×H×W */
  IMG.logmag = (F) => IMG.fromFn(1, F.h, F.w, (y, x) => { const i = IMG.shiftIdx(y, F.h) * F.w + IMG.shiftIdx(x, F.w); return Math.log1p(Math.hypot(F.re[i], F.im[i])); });
  /** kalikan spektrum dengan fungsi gain g(r, fy, fx); r = frekuensi radial (siklus/piksel) */
  IMG.filterF = (F, g) => { const o = { h: F.h, w: F.w, re: new Float64Array(F.re.length), im: new Float64Array(F.re.length) }; for (let y = 0; y < F.h; y++) for (let x = 0; x < F.w; x++) { const fy = IMG.freq(y, F.h), fx = IMG.freq(x, F.w), a = g(Math.hypot(fy, fx), fy, fx), i = y * F.w + x; o.re[i] = F.re[i] * a; o.im[i] = F.im[i] * a; } return o; };
  /** rata-rata power per pita radial → { f:[], p:[] } (spektrum radial) */
  IMG.radialPower = (F, bins = 32) => { const p = new Float64Array(bins), n = new Float64Array(bins); for (let y = 0; y < F.h; y++) for (let x = 0; x < F.w; x++) { const r = Math.hypot(IMG.freq(y, F.h), IMG.freq(x, F.w)), b = Math.floor((r / 0.5) * bins); if (b >= bins || (x === 0 && y === 0)) continue; const i = y * F.w + x; p[b] += F.re[i] ** 2 + F.im[i] ** 2; n[b]++; } return { f: Array.from(p, (_, b) => ((b + 0.5) / bins) * 0.5), p: Array.from(p, (v, b) => (n[b] ? v / n[b] : 0)) }; };

  /* ---------- warna (triplet [0,1]) ---------- */
  const C = (IMG.color = {});
  C.srgb2lin = (v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  C.lin2srgb = (v) => (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.max(0, v) ** (1 / 2.4) - 0.055);
  C.rgb2hsv = ([r, g, b]) => { const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn; let h = 0; if (d) { if (mx === r) h = ((g - b) / d + 6) % 6; else if (mx === g) h = (b - r) / d + 2; else h = (r - g) / d + 4; } return [h / 6, mx ? d / mx : 0, mx]; };
  C.hsv2rgb = ([h, s, v]) => { const k = (n) => (n + h * 6) % 6, f = (n) => v - v * s * Math.max(0, Math.min(k(n), 4 - k(n), 1)); return [f(5), f(3), f(1)]; };
  /** YCbCr BT.601 full range (JPEG/JFIF); Cb dan Cr berpusat di 0,5 */
  C.rgb2ycc = ([r, g, b]) => [0.299 * r + 0.587 * g + 0.114 * b, -0.168735892 * r - 0.331264108 * g + 0.5 * b + 0.5, 0.5 * r - 0.418687589 * g - 0.081312411 * b + 0.5];
  C.ycc2rgb = ([y, cb, cr]) => { cb -= 0.5; cr -= 0.5; return [y + 1.402 * cr, y - 0.344136286 * cb - 0.714136286 * cr, y + 1.772 * cb]; };
  C.lin2xyz = ([r, g, b]) => [0.412453 * r + 0.35758 * g + 0.180423 * b, 0.212671 * r + 0.71516 * g + 0.072169 * b, 0.019334 * r + 0.119193 * g + 0.950227 * b];
  C.xyz2lin = ([x, y, z]) => [3.24048134 * x - 1.53715152 * y - 0.49853633 * z, -0.96925495 * x + 1.87599 * y + 0.04155593 * z, 0.05564664 * x - 0.20404134 * y + 1.05731107 * z];
  const WN = [0.95047, 1, 1.08883], fl = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116), fi = (t) => (t > 0.2068966 ? t ** 3 : (t - 16 / 116) / 7.787);
  /** CIELAB D65 (L 0..100, a/b kira-kira −128..127), sama dengan skimage.color.rgb2lab */
  C.rgb2lab = (c) => { const [x, y, z] = C.lin2xyz(c.map(C.srgb2lin)).map((v, i) => fl(v / WN[i])); return [116 * y - 16, 500 * (x - y), 200 * (y - z)]; };
  C.lab2rgb = ([L, a, b]) => { const y = (L + 16) / 116, x = a / 500 + y, z = Math.max(0, y - b / 200); return C.xyz2lin([x, y, z].map((v, i) => fi(v) * WN[i])).map((v) => clamp(C.lin2srgb(v), 0, 1)); };
  /** OKLab (Björn Ottosson, 2020): L 0..1, a/b kira-kira −0,4..0,4 */
  C.rgb2oklab = (c) => { const [r, g, b] = c.map(C.srgb2lin), l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b), m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b), s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b); return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s]; };
  C.oklab2rgb = ([L, a, b]) => { const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3; return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s].map(C.lin2srgb); };
  C.css = ([r, g, b], a) => `rgb${a == null ? '' : 'a'}(${[r, g, b].map((v) => Math.round(clamp(v, 0, 1) * 255)).join(',')}${a == null ? '' : ',' + a})`;
  C.hex = (rgb) => '#' + rgb.map((v) => Math.round(clamp(v, 0, 1) * 255).toString(16).padStart(2, '0')).join('');
  C.fromHex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
  /** terapkan fungsi triplet ke setiap piksel citra 3 kanal */
  IMG.convert = (im, fn) => { const n = im.h * im.w, o = IMG.make(3, im.h, im.w), d = im.data; for (let i = 0; i < n; i++) { const v = fn([d[i], d[n + i], d[2 * n + i]]); o.data[i] = v[0]; o.data[n + i] = v[1]; o.data[2 * n + i] = v[2]; } return o; };

  /* ---------- metrik ---------- */
  IMG.mse = (a, b) => { let s = 0; for (let i = 0; i < a.data.length; i++) s += (a.data[i] - b.data[i]) ** 2; return s / a.data.length; };
  IMG.psnr = (a, b, range = 1) => { const m = IMG.mse(a, b); return m === 0 ? Infinity : 10 * Math.log10((range * range) / m); };
  /** SSIM Gaussian σ=1,5; sama dengan skimage structural_similarity(gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1). map=true → peta juga */
  IMG.ssim = (a, b, { range = 1, map = false } = {}) => {
    const c1 = (0.01 * range) ** 2, c2 = (0.03 * range) ** 2, g = (m) => IMG.blur(m, 1.5, { truncate: 3.5 }), ma = g(a), mb = g(b), aa = g(IMG.mul(a, a)), bb = g(IMG.mul(b, b)), ab = g(IMG.mul(a, b)), S = IMG.make(a.c, a.h, a.w);
    for (let i = 0; i < S.data.length; i++) { const x = ma.data[i], y = mb.data[i], vx = aa.data[i] - x * x, vy = bb.data[i] - y * y, cv = ab.data[i] - x * y; S.data[i] = ((2 * x * y + c1) * (2 * cv + c2)) / ((x * x + y * y + c1) * (vx + vy + c2)); }
    let s = 0, n = 0; const p = Math.min(5, (Math.min(a.h, a.w) - 1) >> 1); for (let k = 0; k < a.c; k++) for (let y = p; y < a.h - p; y++) for (let x = p; x < a.w - p; x++) { s += IMG.at(S, k, y, x); n++; }
    return map ? { ssim: s / n, map: S } : s / n;
  };

  /* ---------- DCT & JPEG ---------- */
  const DCT = Array.from({ length: 8 }, (_, u) => Float64Array.from({ length: 8 }, (_, x) => (u ? 0.5 : Math.SQRT1_2 / 2) * Math.cos(((2 * x + 1) * u * Math.PI) / 16)));
  IMG.DCT8 = DCT; // DCT-II ortonormal: F = A f Aᵀ
  const mul8 = (A, B, tA, tB) => { const o = new Float64Array(64); for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) { let s = 0; for (let k = 0; k < 8; k++) s += (tA ? A[k * 8 + i] : A[i * 8 + k]) * (tB ? B[j * 8 + k] : B[k * 8 + j]); o[i * 8 + j] = s; } return o; };
  const DF = Float64Array.from(DCT.flatMap((r) => Array.from(r)));
  IMG.dct8 = (blk) => mul8(mul8(DF, blk), DF, false, true);
  IMG.idct8 = (F) => mul8(mul8(DF, F, true, false), DF);
  IMG.QY = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];
  IMG.QC = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99].concat(new Array(32).fill(99));
  IMG.ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63];
  /** tabel kuantisasi untuk quality 1..100 (rumus libjpeg) */
  IMG.qtable = (base, q) => { const s = q < 50 ? 5000 / q : 200 - 2 * q; return base.map((v) => clamp(Math.floor((v * s + 50) / 100), 1, 255)); };
  /**
   * Simulasi JPEG: YCbCr → (subsample 4:2:0) → DCT 8×8 → kuantisasi → invers.
   * Return { im, bytes (perkiraan entropi simbol RLE + bit amplitudo, tanpa header), nonzero, total, planes:[{coef, w8, h8, q}] }
   */
  IMG.jpeg = (im, quality = 75, { subsample = true } = {}) => {
    const src = IMG.convert(IMG.toRGB(im), C.rgb2ycc), planes = [], rec = []; let bits = 0, nz = 0, total = 0;
    for (let k = 0; k < 3; k++) {
      let p = IMG.channel(src, k); if (k && subsample) p = IMG.resize(p, Math.ceil(im.h / 2), Math.ceil(im.w / 2), 'area');
      const q = IMG.qtable(k ? IMG.QC : IMG.QY, quality), H = Math.ceil(p.h / 8), W = Math.ceil(p.w / 8), coef = new Int16Array(H * W * 64), out = IMG.make(1, p.h, p.w), sym = {}; let extra = 0, nsym = 0, dc = 0;
      const put = (s, b) => { sym[s] = (sym[s] || 0) + 1; nsym++; extra += b; }, cat = (v) => { v = Math.abs(v); let c = 0; while (v) { c++; v >>= 1; } return c; };
      for (let by = 0; by < H; by++) for (let bx = 0; bx < W; bx++) {
        const f = new Float64Array(64); for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) f[y * 8 + x] = IMG.at(p, 0, Math.min(p.h - 1, by * 8 + y), Math.min(p.w - 1, bx * 8 + x)) * 255 - 128;
        const F = IMG.dct8(f), o = (by * W + bx) * 64, R = new Float64Array(64); for (let i = 0; i < 64; i++) { const c = Math.round(F[i] / q[i]); coef[o + i] = c; R[i] = c * q[i]; if (c) nz++; } total += 64;
        const d = coef[o] - dc; dc = coef[o]; put('D' + cat(d), cat(d)); let run = 0, last = 0; for (let i = 63; i > 0; i--) if (coef[o + IMG.ZIGZAG[i]]) { last = i; break; }
        for (let i = 1; i <= last; i++) { const c = coef[o + IMG.ZIGZAG[i]]; if (!c) { run++; if (run === 16) { put('Z', 0); run = 0; } } else { put('A' + run + '/' + cat(c), cat(c)); run = 0; } } if (last < 63) put('E', 0);
        const g = IMG.idct8(R); for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { const yy = by * 8 + y, xx = bx * 8 + x; if (yy < p.h && xx < p.w) out.data[yy * p.w + xx] = (g[y * 8 + x] + 128) / 255; }
      }
      Object.values(sym).forEach((n) => { bits -= n * Math.log2(n / nsym); }); bits += extra;
      planes.push({ coef, w8: W, h8: H, q }); rec.push(k && subsample ? IMG.resize(out, im.h, im.w, 'bilinear', false) : out);
    }
    return { im: IMG.clamp(IMG.convert(IMG.stack(rec), C.ycc2rgb)), bytes: Math.ceil(bits / 8), nonzero: nz, total, planes };
  };

  /* ---------- aljabar linear (matriks = array of array) ---------- */
  const L = (IMG.la = {});
  L.eye = (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  /* Array.from, bukan A[0].map: baris Float64Array membuat .map mengembalikan typed array sehingga isinya NaN (laporan builder M17) */
  L.T = (A) => Array.from(A[0], (_, j) => A.map((r) => r[j]));
  L.mul = (A, B) => { const m = B[0].length, k = B.length; return A.map((r) => { const o = new Array(m).fill(0); for (let i = 0; i < k; i++) { const a = r[i], b = B[i]; if (a) for (let j = 0; j < m; j++) o[j] += a * b[j]; } return o; }); };
  L.mv = (A, v) => A.map((r) => { let s = 0; for (let i = 0; i < r.length; i++) s += r[i] * v[i]; return s; });
  L.add = (A, B, kb = 1) => A.map((r, i) => r.map((v, j) => v + kb * B[i][j]));
  L.scale = (A, k) => A.map((r) => r.map((v) => v * k));
  L.trace = (A) => A.reduce((s, r, i) => s + r[i], 0);
  L.dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  L.norm = (a) => Math.sqrt(L.dot(a, a));
  L.cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  /** selesaikan A X = B (B matriks) dengan eliminasi Gauss berpivot */
  L.solve = (A, B) => { const n = A.length, M = A.map((r, i) => [...r, ...B[i]]), m = M[0].length; for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r; if (Math.abs(M[p][c]) < 1e-14) throw new Error('matriks singular'); [M[c], M[p]] = [M[p], M[c]]; const d = M[c][c]; for (let j = c; j < m; j++) M[c][j] /= d; for (let r = 0; r < n; r++) if (r !== c && M[r][c]) { const f = M[r][c]; for (let j = c; j < m; j++) M[r][j] -= f * M[c][j]; } } return M.map((r) => r.slice(n)); };
  L.inv = (A) => L.solve(A, L.eye(A.length));
  L.det = (A) => { const n = A.length, M = A.map((r) => r.slice()); let d = 1; for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r; if (M[p][c] === 0) return 0; if (p !== c) { [M[c], M[p]] = [M[p], M[c]]; d = -d; } d *= M[c][c]; for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let j = c; j < n; j++) M[r][j] -= f * M[c][j]; } } return d; };
  /** eigen matriks simetris (Jacobi), n ≤ ±200 → { values (menurun), vectors (kolom = eigenvector) } */
  L.eigSym = (A) => {
    const n = A.length, a = A.map((r) => Float64Array.from(r)), V = L.eye(n).map((r) => Float64Array.from(r));
    for (let sw = 0; sw < 60; sw++) { let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] ** 2; if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { const apq = a[p][q]; if (Math.abs(apq) < 1e-300) continue; const th = (a[q][q] - a[p][p]) / (2 * apq), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; } const rp = a[p], rq = a[q]; for (let k = 0; k < n; k++) { const x = rp[k], y = rq[k]; rp[k] = c * x - s * y; rq[k] = s * x + c * y; } for (let k = 0; k < n; k++) { const x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; } } }
    const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j][j] - a[i][i]); return { values: idx.map((i) => a[i][i]), vectors: V.map((r) => idx.map((i) => r[i])) };
  };
  /** SVD m×n (one-sided Jacobi; efisien sampai ±192×192) → { U (m×r), S (menurun), V (n×r) }, A = U diag(S) Vᵀ, r = min(m, n) */
  L.svd = (A) => {
    if (A.length < A[0].length) { const r = L.svd(L.T(A)); return { U: r.V, S: r.S, V: r.U }; }
    const m = A.length, n = A[0].length, U = Array.from({ length: n }, (_, j) => Float64Array.from({ length: m }, (_, i) => A[i][j])), V = Array.from({ length: n }, (_, j) => { const v = new Float64Array(n); v[j] = 1; return v; });
    for (let sw = 0; sw < 60; sw++) { let rot = 0; for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) { const u = U[p], v = U[q]; let al = 0, be = 0, ga = 0; for (let i = 0; i < m; i++) { al += u[i] * u[i]; be += v[i] * v[i]; ga += u[i] * v[i]; } if (Math.abs(ga) <= 1e-13 * Math.sqrt(al * be) || ga === 0) continue; rot++; const z = (be - al) / (2 * ga), t = (z >= 0 ? 1 : -1) / (Math.abs(z) + Math.sqrt(1 + z * z)), c = 1 / Math.sqrt(1 + t * t), s = c * t; for (let i = 0; i < m; i++) { const x = u[i]; u[i] = c * x - s * v[i]; v[i] = s * x + c * v[i]; } const vp = V[p], vq = V[q]; for (let i = 0; i < n; i++) { const x = vp[i]; vp[i] = c * x - s * vq[i]; vq[i] = s * x + c * vq[i]; } } if (!rot) break; }
    const S = U.map((u) => Math.sqrt(L.dot(u, u))), ix = S.map((_, i) => i).sort((i, j) => S[j] - S[i]);
    return { U: Array.from({ length: m }, (_, i) => ix.map((j) => (S[j] > 1e-300 ? U[j][i] / S[j] : 0))), S: ix.map((j) => S[j]), V: Array.from({ length: n }, (_, i) => ix.map((j) => V[j][i])) };
  };
  /** aproksimasi rank-r dari hasil svd */
  L.lowRank = ({ U, S, V }, r) => U.map((u) => V.map((v) => { let s = 0; for (let k = 0; k < r; k++) s += u[k] * S[k] * v[k]; return s; }));
  /** akar matriks simetris PSD */
  L.sqrtm = (A) => { const { values, vectors: V } = L.eigSym(A); return L.mul(V.map((r) => r.map((v, j) => v * Math.sqrt(Math.max(0, values[j])))), L.T(V)); };
  L.chol = (A) => { const n = A.length, G = A.map((r) => r.map(() => 0)); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = A[i][j]; for (let k = 0; k < j; k++) s -= G[i][k] * G[j][k]; G[i][j] = i === j ? Math.sqrt(Math.max(0, s)) : s / G[j][j]; } return G; };
  /** X: n baris × d kolom → { mean, cov } (ddof 1) */
  L.cov = (X) => { const n = X.length, d = X[0].length, mean = new Array(d).fill(0); X.forEach((r) => { for (let j = 0; j < d; j++) mean[j] += r[j] / n; }); const c = Array.from({ length: d }, () => new Array(d).fill(0)); X.forEach((r) => { for (let i = 0; i < d; i++) { const a = r[i] - mean[i]; for (let j = i; j < d; j++) c[i][j] += (a * (r[j] - mean[j])) / (n - 1); } }); for (let i = 0; i < d; i++) for (let j = 0; j < i; j++) c[i][j] = c[j][i]; return { mean, cov: c }; };
  /** kuaternion [w,x,y,z] (dinormalisasi) → matriks rotasi 3×3 */
  L.quat = (q) => { const n = L.norm(q) || 1, [w, x, y, z] = q.map((v) => v / n); return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]; };
  /** jarak Fréchet kuadrat antara dua Gaussian (rumus FID) */
  IMG.frechet = (m1, C1, m2, C2) => { const s = L.sqrtm(C1), M = L.sqrtm(L.mul(L.mul(s, C2), s)); return m1.reduce((a, v, i) => a + (v - m2[i]) ** 2, 0) + L.trace(C1) + L.trace(C2) - 2 * L.trace(M); };

  /* ---------- Dunia Bentuk (identik dengan notebooks/common/dunia_bentuk.py) ---------- */
  const DB = (IMG.db = {
    BENTUK: ['lingkaran', 'persegi', 'segitiga', 'bintang'],
    WARNA: { merah: [0.9, 0.2, 0.2], hijau: [0.2, 0.72, 0.35], biru: [0.22, 0.42, 0.92], kuning: [0.96, 0.8, 0.2], ungu: [0.6, 0.32, 0.85], jingga: [0.96, 0.52, 0.16] },
    UKURAN: { kecil: 0.16, besar: 0.27 },
    POSISI: { tengah: [0.5, 0.5], kiri: [0.28, 0.5], kanan: [0.72, 0.5], atas: [0.5, 0.28], bawah: [0.5, 0.72] },
    LATAR: { gelap: [0.1, 0.11, 0.16], terang: [0.93, 0.93, 0.9] },
  });
  DB.KATA = ['<pad>', '<bos>', '<eos>', '<unk>', ...DB.BENTUK, ...Object.keys(DB.WARNA), ...Object.keys(DB.UKURAN), ...Object.keys(DB.POSISI), 'di', 'dan', 'latar', ...Object.keys(DB.LATAR)];
  DB.encode = (teks, maxLen = 16) => { const ids = [1, ...String(teks).toLowerCase().trim().split(/\s+/).filter(Boolean).map((w) => { const i = DB.KATA.indexOf(w); return i < 4 ? 3 : i; }).slice(0, maxLen - 2), 2]; while (ids.length < maxLen) ids.push(0); return ids; };
  DB.sdf = (b, x, y, r) => {
    if (b === 'lingkaran') return Math.hypot(x, y) - r;
    if (b === 'persegi') { const s = 0.86 * r, qx = Math.abs(x) - s, qy = Math.abs(y) - s; return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0); }
    if (b === 'segitiga') { const k = Math.sqrt(3), s = 1.08 * r; let px = Math.abs(x) - s, py = -y + s / k - 0.12 * r; if (px + k * py > 0) { const a = (px - k * py) / 2, c = (-k * px - py) / 2; px = a; py = c; } px -= clamp(px, -2 * s, 0); return -Math.hypot(px, py) * Math.sign(py); }
    const rr = 1.22 * r, rf = 0.45, kx = 0.809016994375, ky = -0.587785252292; let px = Math.abs(x), py = -y, d = Math.max(kx * px + ky * py, 0); px -= 2 * d * kx; py -= 2 * d * ky; d = Math.max(-kx * px + ky * py, 0); px += 2 * d * kx; py -= 2 * d * ky; px = Math.abs(px); py -= rr; const bx = -rf * ky, by = rf * kx - 1, h = clamp((px * bx + py * by) / (bx * bx + by * by), 0, rr); return Math.hypot(px - bx * h, py - by * h) * Math.sign(py * bx - px * by);
  };
  /** render({objek:[{bentuk, warna, ukuran, posisi, dx, dy, dr}], latar}, size) → { im: 3×S×S, mask: Uint8Array } */
  DB.render = (ad, size = 32) => {
    const bg = DB.LATAR[ad.latar || 'gelap'], im = IMG.fromFn(3, size, size, (y, x, k) => bg[k]), mask = new Uint8Array(size * size), n = size * size;
    (ad.objek || []).forEach((o) => { const [cx, cy] = DB.POSISI[o.posisi || 'tengah'], r = DB.UKURAN[o.ukuran || 'besar'] * (o.dr || 1), c = DB.WARNA[o.warna] || [1, 1, 1], id = DB.BENTUK.indexOf(o.bentuk) + 1; for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) { const d = DB.sdf(o.bentuk, (x + 0.5) / size - cx - (o.dx || 0), (y + 0.5) / size - cy - (o.dy || 0), r), a = clamp(0.5 - d * size, 0, 1), i = y * size + x; if (a > 0) for (let k = 0; k < 3; k++) im.data[k * n + i] = im.data[k * n + i] * (1 - a) + c[k] * a; if (a > 0.5) mask[i] = id; } });
    return { im, mask };
  };
  /* ---------- penilai berbasis aturan (port notebooks/common/penilai_bentuk.py, diuji silang) ---------- */
  const cakupan = (b, S, cx, cy, r) => { const c = new Float64Array(S * S); for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) c[y * S + x] = clamp(0.5 - DB.sdf(b, (x + 0.5) / S - cx, (y + 0.5) / S - cy, r) * S, 0, 1); return c; };
  const berat = (a, S) => { let n = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { n += a[i]; x += a[i] * ((i % S) + 0.5) / S; y += a[i] * (Math.floor(i / S) + 0.5) / S; } return [n, x / n, y / n]; };
  let ACUAN = null;
  const med = (v) => { const q = Float64Array.from(v).sort(), n = q.length; return n % 2 ? q[(n - 1) / 2] : (q[n / 2 - 1] + q[n / 2]) / 2; };
  const kuantil = (v, u) => { const q = Float64Array.from(v).sort(), h = (q.length - 1) * u, k = Math.floor(h); return q[k] + (h - k) * ((q[k + 1] ?? q[k]) - q[k]); };
  const solve3 = (M, v) => { const A = M.map((r, i) => [...r, v[i]]); for (let i = 0; i < 3; i++) { let p = i; for (let k = i + 1; k < 3; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; for (let k = 0; k < 3; k++) if (k !== i) { const f = A[k][i] / A[i][i]; for (let j = i; j < 4; j++) A[k][j] -= f * A[i][j]; } } return A.map((r, i) => r[3] / r[i]); };
  /**
   * Baca citra 3×S×S di [0, 1] tanpa neural network → { latar, objek: [{ bentuk, iou, kedua, jelas, warna, ukuran, posisi, cx, cy, r, piksel }] }.
   * Bentuk dicari dengan Gauss–Newton pada cakupan piksel; skor = soft IoU (jelas bila ≥ 0,80).
   */
  DB.nilai = (im, minPiksel = 8) => {
    const S = im.h, n = S * S, X = Float64Array.from(im.data, (v) => clamp(v, 0, 1)), idx = [...Array(n).keys()], tepi = idx.filter((i) => { const x = i % S, y = Math.floor(i / S); return x < 2 || y < 2 || x >= S - 2 || y >= S - 2; });
    if (!ACUAN) ACUAN = Object.fromEntries(DB.BENTUK.map((b) => { const [m, x, y] = berat(cakupan(b, 256, 0.5, 0.5, 0.25), 256); return [b, [m / 65536 / 0.0625, (x - 0.5) / 0.25, (y - 0.5) / 0.25]]; }));
    const bg = [0, 1, 2].map((k) => med(tepi.map((i) => X[k * n + i]))), jarak = (P, q) => { const L = Object.entries(P).map(([k, c]) => [k, Math.hypot(c[0] - q[0], c[1] - q[1], c[2] - q[2])]); return L.reduce((a, b) => (b[1] < a[1] ? b : a)); };
    const d = Float64Array.from({ length: n }, (_, i) => Math.hypot(X[i] - bg[0], X[n + i] - bg[1], X[2 * n + i] - bg[2])), th = Math.max(0.18, 0.4 * Float64Array.from(d).sort()[n - minPiksel]), lab = new Int32Array(n), objek = [], tetangga = (i) => { const x = i % S, r = []; if (i + S < n) r.push(i + S); if (i >= S) r.push(i - S); if (x + 1 < S) r.push(i + 1); if (x > 0) r.push(i - 1); return r; };
    let L = 0; for (let i = 0; i < n; i++) if (d[i] > th && !lab[i]) { lab[i] = ++L; const st = [i], P = []; while (st.length) { const q = st.pop(); P.push(q); for (const t of tetangga(q)) if (d[t] > th && !lab[t]) { lab[t] = L; st.push(t); } } if (P.length < minPiksel) continue;
      const q5 = kuantil(P.map((q) => d[q]), 0.5), inti = P.filter((q) => d[q] >= q5), rgb = [0, 1, 2].map((k) => med(inti.map((q) => X[k * n + q]))), v = rgb.map((c, k) => c - bg[k]), vv = Math.max(1e-9, v[0] ** 2 + v[1] ** 2 + v[2] ** 2), dekat = new Uint8Array(n), a = new Float64Array(n); P.forEach((q) => { dekat[q] = 1; tetangga(q).forEach((t) => { dekat[t] = 1; }); });
      for (let q = 0; q < n; q++) if (dekat[q]) a[q] = clamp(((X[q] - bg[0]) * v[0] + (X[n + q] - bg[1]) * v[1] + (X[2 * n + q] - bg[2]) * v[2]) / vv, 0, 1);
      const [luas, gx, gy] = berat(a, S), iou = (c) => { let u = 0, w = 0; for (let q = 0; q < n; q++) { u += Math.min(c[q], a[q]); w += Math.max(c[q], a[q]); } return u / w; };
      const H = DB.BENTUK.map((b) => { const [A, ox, oy] = ACUAN[b], r = Math.sqrt(luas / n / A); let p = [gx - ox * r, gy - oy * r, r], c = cakupan(b, S, ...p), best = iou(c), bp = p.slice(); const h = 0.25 / S;
        for (let it = 0; it < 5; it++) { const J = [0, 1, 2].map((e) => cakupan(b, S, ...p.map((z, k) => z + (k === e ? h : 0))).map((z, q) => (z - c[q]) / h)), dot = (u, w) => { let z = 0; for (let q = 0; q < n; q++) z += u[q] * w[q]; return z; }, M = J.map((u) => J.map((w) => dot(u, w))), tr = M[0][0] + M[1][1] + M[2][2], e = a.map((z, q) => z - c[q]); M.forEach((r2, k) => { r2[k] += 1e-3 * tr; }); const D = solve3(M, J.map((u) => dot(u, e))); p = p.map((z, k) => z + clamp(D[k], -2 / S, 2 / S)); p[2] = Math.max(p[2], 0.03); c = cakupan(b, S, ...p); const w = iou(c); if (w > best) { best = w; bp = p.slice(); } }
        return { b, iou: best, p: bp }; }).sort((x, y) => y.iou - x.iou), [cx, cy, r] = H[0].p, [warna, jw] = jarak(DB.WARNA, rgb), dekatke = (O, f) => Object.keys(O).reduce((x, y) => (f(O[y]) < f(O[x]) ? y : x));
      objek.push({ bentuk: H[0].b, iou: H[0].iou, kedua: H[1].b, iouKedua: H[1].iou, jelas: H[0].iou >= 0.8, warna, jarakWarna: jw, ukuran: dekatke(DB.UKURAN, (u) => Math.abs(u - r)), posisi: dekatke(DB.POSISI, (q) => (q[0] - cx) ** 2 + (q[1] - cy) ** 2), cx, cy, r, piksel: P.length }); }
    const [latar, jarakLatar] = jarak(DB.LATAR, bg); return { latar, jarakLatar, objek: objek.sort((x, y) => y.piksel - x.piksel) };
  };
  /** Bandingkan DB.nilai(im) dengan caption: { jumlah, latar, bentuk, warna, ukuran, posisi, semua } (null = tidak diminta caption). */
  DB.cocok = (hasil, teks) => {
    let w = String(teks).toLowerCase().split(/\s+/).filter(Boolean); const li = w.indexOf('latar'), latar = li < 0 ? null : w[li + 1]; if (li >= 0) w = w.slice(0, li);
    const cari = (k, D) => k.find((q) => (Array.isArray(D) ? D.includes(q) : q in D)) || null, minta = w.join(' ').split(' dan ').map((q) => q.split(' ')).map((k) => ({ bentuk: cari(k, DB.BENTUK), warna: cari(k, DB.WARNA), ukuran: cari(k, DB.UKURAN), posisi: cari(k, DB.POSISI) }));
    const ada = hasil.objek, out = { jumlah: ada.length === minta.length, latar: latar ? hasil.latar === latar : null }, sisa = ada.map((_, i) => i), K = ['bentuk', 'warna', 'ukuran', 'posisi'], sk = { bentuk: [], warna: [], ukuran: [], posisi: [] };
    minta.forEach((q) => { if (!sisa.length) { K.forEach((k) => q[k] && sk[k].push(false)); return; } const f = (i) => 2 * (q.posisi === ada[i].posisi) + (q.bentuk === ada[i].bentuk) + (q.warna === ada[i].warna), i = sisa.reduce((x, y) => (f(y) > f(x) ? y : x)); sisa.splice(sisa.indexOf(i), 1); K.forEach((k) => q[k] && sk[k].push(ada[i][k] === q[k] && (k !== 'bentuk' || ada[i].jelas))); });
    K.forEach((k) => { out[k] = sk[k].length ? sk[k].every(Boolean) : null; }); out.semua = Object.values(out).every((v) => v !== false); return out;
  };
  /** "lingkaran merah besar di kiri dan bintang biru kecil di kanan latar gelap" → adegan (bagian yang tidak disebut diisi default) */
  DB.parse = (teks) => { const w = String(teks).toLowerCase(), m = w.match(/latar\s+(gelap|terang)/), find = (s, ks) => ks.find((k) => new RegExp('\\b' + k + '\\b').test(s)); const objek = w.replace(/latar\s+\w+/, '').split(/\bdan\b/).map((s) => ({ bentuk: find(s, DB.BENTUK), warna: find(s, Object.keys(DB.WARNA)) || 'merah', ukuran: find(s, Object.keys(DB.UKURAN)) || 'besar', posisi: find(s, Object.keys(DB.POSISI)) || 'tengah' })).filter((o) => o.bentuk); return { objek, latar: m ? m[1] : 'gelap' }; };

  /* ---------- citra sintetis lain ---------- */
  const G = (IMG.gen = {});
  const hash2 = (x, y, s) => { let h = Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263) ^ Math.imul(s | 0, 1274126177); h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
  const vnoise = (x, y, s) => { const xi = Math.floor(x), yi = Math.floor(y), u = x - xi, v = y - yi, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v), p = (i, j) => hash2(xi + i, yi + j, s); return (1 - b) * ((1 - a) * p(0, 0) + a * p(1, 0)) + b * ((1 - a) * p(0, 1) + a * p(1, 1)); };
  /** fractal noise [0,1] */
  G.fbm = (x, y, oct = 5, s = 1) => { let v = 0, a = 0.5, n = 0; for (let i = 0; i < oct; i++) { v += a * vnoise(x, y, s + i); n += a; x *= 2.03; y *= 2.03; a *= 0.5; } return v / n; };
  G.checker = (h, w, cell = 8) => IMG.fromFn(1, h, w, (y, x) => (((y / cell) | 0) + ((x / cell) | 0)) & 1);
  /** pola gelombang: freq dalam siklus/piksel, sudut derajat */
  G.wave = (h, w, freq = 0.1, deg = 0, phase = 0) => { const a = (deg * Math.PI) / 180, fx = freq * Math.cos(a), fy = freq * Math.sin(a); return IMG.fromFn(1, h, w, (y, x) => 0.5 + 0.5 * Math.cos(TAU * (fx * x + fy * y) + phase)); };
  /** zone plate: frekuensi lokal naik linear sampai Nyquist di tepi (uji aliasing) */
  G.zoneplate = (h, w) => IMG.fromFn(1, h, w, (y, x) => { const u = x - w / 2, v = y - h / 2; return 0.5 + 0.5 * Math.cos((Math.PI * (u * u + v * v)) / Math.max(h, w)); });
  const over = (c, col, a) => { a = clamp(a, 0, 1); for (let k = 0; k < 3; k++) c[k] = c[k] * (1 - a) + col[k] * a; };
  const perPixel = (h, w, fn) => { const o = IMG.make(3, h, w), n = h * w; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const c = fn((x + 0.5) / w, (y + 0.5) / h); for (let k = 0; k < 3; k++) o.data[k * n + y * w + x] = clamp(c[k], 0, 1); } return o; };
  /** pemandangan prosedural "foto-like": langit senja, matahari, awan, tiga lapis gunung, danau, pohon */
  G.senja = (h = 128, w = 128, seed = 3) => perPixel(h, w, (u, v) => {
    const px = w, hz = 0.62, asp = w / h, water = v > hz, vv = water ? 2 * hz - v + 0.012 * Math.sin(v * 160 + 4 * G.fbm(u * 6, v * 30, 3, seed)) : v;
    const c = [0, 0, 0], t = clamp(vv / hz, 0, 1); for (let k = 0; k < 3; k++) c[k] = [0.16, 0.2, 0.42][k] * (1 - t) ** 1.4 + [0.98, 0.62, 0.42][k] * t ** 1.6 + [0.52, 0.26, 0.42][k] * 4 * t * (1 - t) * 0.42;
    const ds = Math.hypot((u - 0.66) * asp, vv - 0.4); over(c, [1, 0.86, 0.6], 0.55 * Math.exp(-(ds * ds) / 0.03)); over(c, [1, 0.95, 0.8], (0.062 - ds) * h + 0.5);
    const cl = G.fbm(u * 4 + 3, vv * 13, 5, seed + 9); over(c, [1, 0.8, 0.72], clamp((cl - 0.56) * 4, 0, 0.75) * (1 - t * 0.5));
    [[0.44, 0.13, 3.1, [0.5, 0.36, 0.5]], [0.51, 0.12, 5.2, [0.33, 0.25, 0.4]], [0.575, 0.075, 9, [0.17, 0.15, 0.27]]].forEach(([b, a, f, col], i) => { const y0 = b - a * (2 * G.fbm(u * f + 10 * i, 0.5, 5, seed + 20 + i) - 1) * 1.5; over(c, col.map((q) => q * (0.86 + 0.28 * G.fbm(u * 40, vv * 40, 3, seed + 30 + i))), (vv - y0) * h + 0.5); });
    if (water) { over(c, [0.1, 0.13, 0.26], 0.3 + 0.25 * (v - hz) / (1 - hz)); const g = G.fbm(u * 10, v * 90, 3, seed + 50); over(c, [1, 0.86, 0.7], clamp((g - 0.62) * 5, 0, 0.5) * Math.exp(-((u - 0.66) ** 2) / 0.012)); }
    const tr = [[0.13, 0.5], [0.24, 0.32], [0.05, 0.36]]; tr.forEach(([x0, ht], i) => { const y1 = 0.985, yy = (y1 - v) / ht; if (yy > 0 && yy < 1.02) { const wd = 0.105 * ht * 2 * (1 - yy) * (0.62 + 0.38 * Math.abs(Math.sin(yy * 17 + i))) + 0.0045; over(c, [0.045, 0.07, 0.085], (wd - Math.abs(u - x0) + 0.012 * (G.fbm(u * 60, v * 60, 2, seed + 70 + i) - 0.5)) * px + 0.5); } });
    over(c, [0.05, 0.065, 0.075], (v - 0.955 + 0.03 * G.fbm(u * 8, 1, 3, seed + 90)) * h + 0.5); return c;
  });
  /** wajah kucing bergaya, latar polos (contoh "buat gambar kucing") */
  G.kucing = (h = 128, w = 128) => perPixel(h, w, (u, v) => {
    const s = Math.min(h, w), x = Math.abs(u - 0.5), y = v - 0.54, c = [0.42 + 0.2 * v, 0.62 + 0.1 * v, 0.72], el = (a, b, rx, ry) => (1 - Math.hypot(a / rx, b / ry)) * Math.min(rx, ry) * s + 0.5, fur = [0.95, 0.6, 0.28], dk = [0.74, 0.38, 0.14];
    const ear = Math.min(0.055 + (y + 0.36) * 0.42 - Math.abs(x - 0.2 + (y + 0.36) * 0.1), 0.02 - y); over(c, fur, ear * s + 0.5); over(c, [0.98, 0.76, 0.72], (ear - 0.03) * s + 0.5);
    over(c, fur, el(u - 0.5, y, 0.31, 0.27)); const n = G.fbm(u * 18, v * 18, 3, 5); over(c, dk, Math.min(el(u - 0.5, y, 0.31, 0.27), 0.45) * clamp((Math.abs(Math.sin(x * 34 + y * 6)) - 0.8 + 0.2 * n) * 6, 0, 1) * (y < -0.06 ? 0.8 : 0) * 2);
    over(c, [1, 0.94, 0.86], el(x - 0.06, y - 0.1, 0.085, 0.07)); over(c, [0.98, 0.98, 0.94], el(x - 0.125, y + 0.03, 0.062, 0.058)); over(c, [0.24, 0.62, 0.4], el(x - 0.125, y + 0.028, 0.05, 0.05)); over(c, [0.04, 0.05, 0.07], el(x - 0.125, y + 0.028, 0.02, 0.043)); over(c, [1, 1, 1], el(u - 0.5 - (u > 0.5 ? 0.14 : -0.11), y + 0.05, 0.013, 0.013));
    over(c, [0.93, 0.45, 0.5], el(u - 0.5, y - 0.052, 0.032, 0.021)); over(c, [0.36, 0.17, 0.12], (0.0065 - Math.abs(Math.hypot(x - 0.036, y - 0.085) - 0.036)) * s + (y > 0.088 ? 0.5 : -9)); [0.075, 0.105, 0.135].forEach((yy, i) => over(c, [1, 0.97, 0.92], x > 0.15 && x < 0.38 ? (0.0035 - Math.abs(y - yy - (x - 0.15) * (i - 1) * 0.28)) * s + 0.4 : 0)); return c;
  });
  /** motif batik kawung sederhana (periodik; bagus untuk lab Fourier). period = jumlah petak per sisi */
  G.kawung = (h = 128, w = 128, period = 4) => perPixel(h, w, (u, v) => { const a = u * period, b = v * period * (h / w), fx = a - Math.floor(a) - 0.5, fy = b - Math.floor(b) - 0.5, c = [0.24, 0.13, 0.08], s = w / period, p = (fx + fy) * Math.SQRT1_2, q = (fx - fy) * Math.SQRT1_2; [[p, q], [q, p]].forEach(([m, n]) => { const r = Math.abs(m), e = 1 - Math.hypot((r - 0.29) / 0.235, n / 0.142); over(c, [0.93, 0.83, 0.62], e * 0.14 * s + 0.5); const e2 = 1 - Math.hypot((r - 0.29) / 0.16, n / 0.075); over(c, [0.62, 0.36, 0.16], e2 * 0.075 * s + 0.5); over(c, [0.98, 0.93, 0.8], (0.02 - Math.hypot(r - 0.24, n)) * s + 0.5); }); over(c, [0.98, 0.9, 0.7], (0.035 - Math.hypot(fx, fy)) * s + 0.5); return c; });
  /** angka/huruf dari font sistem → 1×S×S (putih di atas hitam). Butuh DOM. */
  G.glyph = (ch, size = 28, { font = 'Arial', weight = 600, scale = 0.86, dx = 0, dy = 0, rot = 0 } = {}) => { const cv = document.createElement('canvas'); cv.width = cv.height = size; const x = cv.getContext('2d', { willReadFrequently: true }); x.fillStyle = '#000'; x.fillRect(0, 0, size, size); x.fillStyle = '#fff'; x.translate(size / 2 + dx, size / 2 + dy); x.rotate(rot); x.font = `${weight} ${size * scale}px ${font}`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(ch, 0, size * 0.04); return IMG.channel(IMG.fromCanvas(cv), 0); };

  /* ---------- kanvas ---------- */
  /** citra → <canvas> berukuran w×h. 1 kanal: abu-abu atau colormap Plot; opt: { cmap, vmin=0, vmax=1, auto (min–max) } */
  IMG.toCanvas = (im, opt = {}) => {
    const cv = document.createElement('canvas'); cv.width = im.w; cv.height = im.h; const cx = cv.getContext('2d'), id = cx.createImageData(im.w, im.h), n = im.w * im.h, d = im.data; let lo = opt.vmin == null ? 0 : opt.vmin, hi = opt.vmax == null ? 1 : opt.vmax; if (opt.auto) { const s = IMG.stats(im); lo = s.min; hi = s.max; } const r = 255 / (hi - lo || 1), lut = im.c < 3 && opt.cmap && window.Plot ? window.Plot.lut(opt.cmap) : null;
    for (let i = 0; i < n; i++) { const p = i * 4; if (im.c >= 3) { id.data[p] = (d[i] - lo) * r + 0.5; id.data[p + 1] = (d[n + i] - lo) * r + 0.5; id.data[p + 2] = (d[2 * n + i] - lo) * r + 0.5; } else { const v = clamp(((d[i] - lo) * r + 0.5) | 0, 0, 255); if (lut) { id.data[p] = lut[v * 3]; id.data[p + 1] = lut[v * 3 + 1]; id.data[p + 2] = lut[v * 3 + 2]; } else id.data[p] = id.data[p + 1] = id.data[p + 2] = v; } id.data[p + 3] = 255; }
    cx.putImageData(id, 0, 0); return cv;
  };
  /** gambar citra ke konteks 2D di kotak (x, y, w, h); smooth=false → piksel tajam. opt sama dengan toCanvas + { smooth, border } */
  IMG.draw = (ctx, im, x, y, w, h, opt = {}) => { const cv = im.getContext ? im : IMG.toCanvas(im, opt); ctx.save(); ctx.imageSmoothingEnabled = !!opt.smooth; ctx.drawImage(cv, x, y, w, h == null ? (w * cv.height) / cv.width : h); if (opt.border) { ctx.strokeStyle = opt.border; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, w - 1, (h == null ? (w * cv.height) / cv.width : h) - 1); } ctx.restore(); };
  /** <canvas>/<img> → citra RGB 3×H×W */
  IMG.fromCanvas = (cv, w = cv.width, h = cv.height) => { let c = cv; if (!cv.getContext || cv.width !== w || cv.height !== h) { c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high'; g.drawImage(cv, 0, 0, w, h); } const d = c.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data, o = IMG.make(3, h, w), n = w * h; for (let i = 0; i < n; i++) { const a = d[i * 4 + 3] / 255; for (let k = 0; k < 3; k++) o.data[k * n + i] = (d[i * 4 + k] / 255) * a + (1 - a); } return o; };
  /** <input type=file> → callback({ im, name, w0, h0 }) atau callback(null, err). Diproses lokal. opt: { max=256, square=false }. dropEl opsional untuk drag & drop */
  IMG.fileInput = (input, cb, opt = {}, dropEl) => { const load = (file) => { if (!file) return; if (!/^image\//.test(file.type)) { cb(null, new Error('bukan berkas gambar')); return; } const fr = new FileReader(); fr.onerror = () => cb(null, fr.error); fr.onload = () => { const el = new Image(); el.onerror = () => cb(null, new Error('format gambar tidak didukung browser')); el.onload = () => { const m = opt.max || 256; let sw = el.naturalWidth, sh = el.naturalHeight; const w0 = sw, h0 = sh; const cv = document.createElement('canvas'); if (opt.square) { const s = Math.min(sw, sh), t = Math.min(m, s); cv.width = cv.height = t; const g = cv.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(el, (sw - s) / 2, (sh - s) / 2, s, s, 0, 0, t, t); } else { const k = Math.min(1, m / Math.max(sw, sh)); cv.width = Math.max(1, Math.round(sw * k)); cv.height = Math.max(1, Math.round(sh * k)); const g = cv.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(el, 0, 0, cv.width, cv.height); } cb({ im: IMG.fromCanvas(cv), name: file.name, w0, h0 }); }; el.src = fr.result; }; fr.readAsDataURL(file); }; input.addEventListener('change', () => { load(input.files && input.files[0]); input.value = ''; }); if (dropEl) { dropEl.addEventListener('dragover', (e) => { e.preventDefault(); dropEl.classList.add('dragging'); }); dropEl.addEventListener('dragleave', () => dropEl.classList.remove('dragging')); dropEl.addEventListener('drop', (e) => { e.preventDefault(); dropEl.classList.remove('dragging'); load(e.dataTransfer.files[0]); }); } };
  /**
   * Kanvas gambar tangan. opt: { size=280, brush=18, bg='#000', fg='#fff', onChange } → { canvas, clear(), image(s) → 1×s×s, setBrush(n), setColor(c) }
   */
  IMG.drawPad = (canvas, opt = {}) => { const S = opt.size || 280; canvas.width = canvas.height = S; canvas.style.touchAction = 'none'; canvas.style.cursor = 'crosshair'; const g = canvas.getContext('2d', { willReadFrequently: true }); let br = opt.brush || 18, fg = opt.fg || '#fff', on = false, lx = 0, ly = 0; const bg = opt.bg || '#000', clear = () => { g.fillStyle = bg; g.fillRect(0, 0, S, S); if (opt.onChange) opt.onChange('clear'); }, pos = (e) => { const r = canvas.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * S, ((e.clientY - r.top) / r.height) * S]; }, seg = (x, y) => { g.strokeStyle = fg; g.lineWidth = br; g.lineCap = g.lineJoin = 'round'; g.beginPath(); g.moveTo(lx, ly); g.lineTo(x + 0.01, y); g.stroke(); lx = x; ly = y; if (opt.onChange) opt.onChange('stroke'); }; canvas.addEventListener('pointerdown', (e) => { on = true; canvas.setPointerCapture(e.pointerId); [lx, ly] = pos(e); seg(lx, ly); e.preventDefault(); }); canvas.addEventListener('pointermove', (e) => { if (on) { const [x, y] = pos(e); seg(x, y); } }); ['pointerup', 'pointercancel'].forEach((t) => canvas.addEventListener(t, () => { if (on) { on = false; if (opt.onChange) opt.onChange('end'); } })); clear(); return { canvas, ctx: g, clear, setBrush: (n) => { br = n; }, setColor: (c) => { fg = c; }, image: (s) => IMG.gray(s ? IMG.resize(IMG.fromCanvas(canvas), s, s, 'area') : IMG.fromCanvas(canvas)), rgb: (s) => (s ? IMG.resize(IMG.fromCanvas(canvas), s, s, 'area') : IMG.fromCanvas(canvas)) }; };
})();
