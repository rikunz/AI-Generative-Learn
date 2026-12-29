/* =========================================================================
   M02 · Matematika Vektor — hero, 6 lab, selftest.
   Semua angka dihitung di browser. Vektor uji: research/R02-vektor-ruang.md §7 dan
   modules/m02-vektor-ruang/code/vektor_dasar.py (dijalankan 24 Des 2026).
   Library: VEC (vektor, RNG mulberry32 = project/llm_mini/rng.py), IMG.la (SVD, det), Plot (2D), V3 (3D).
   ========================================================================= */
(function () {
  'use strict';
  const M02 = (window.VAI.m02 = window.VAI.m02 || {});
  const D = typeof document !== 'undefined' ? document : null;

  /* ---------------- pembantu umum ---------------- */
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const minus = (s) => String(s).replace(/-/g, '−');
  const nf = (v, d = 3) => (Number.isFinite(+v) ? minus((Math.abs(v) < 0.5 * 10 ** -d ? 0 : +v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 })) : '—');
  const nfx = (v, d) => (Number.isFinite(+v) ? minus((Math.abs(v) < 0.5 * 10 ** -d ? 0 : +v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d })) : '—');
  const nint = (v) => minus(Math.round(v).toLocaleString('id-ID'));
  const isInt = (x) => Math.abs(x - Math.round(x)) < 1e-9;
  const vfmt = (v, d = 3) => '(' + v.map((x) => nf(x, d)).join(v.every(isInt) ? ', ' : '; ') + ')';
  const shp = (s) => '(' + s.join(', ') + (s.length === 1 ? ',' : '') + ')';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c="${n}"]`), r: (n) => el.querySelector(`[data-role="${n}"]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const norm = (a) => Math.sqrt(dot(a, a));
  const add = (a, b) => a.map((x, i) => x + b[i]);
  const sub = (a, b) => a.map((x, i) => x - b[i]);
  const mul = (a, k) => a.map((x) => x * k);
  const prod = (s) => s.reduce((p, x) => p * x, 1);
  const M3 = (p) => [p[0], p[2], -p[1]]; // koordinat matematika (z ke atas) → three.js (y ke atas)
  const showIf = (el, on) => { if (el) el.style.display = on ? '' : 'none'; };
  /** teks kanvas yang dibungkus per kata; kembalikan tinggi terpakai */
  const wrapText = (ctx, text, x, y, maxW, o = {}) => {
    const T = o.theme || Plot.theme(), size = o.size || 11, lh = o.lh || size + 4; ctx.save(); ctx.font = `${o.weight || 500} ${size}px ${o.mono ? T.mono : T.font}`;
    const words = String(text).split(' '), lines = []; let cur = '';
    words.forEach((wd) => { const t = cur ? cur + ' ' + wd : wd; if (ctx.measureText(t).width > maxW && cur) { lines.push(cur); cur = wd; } else cur = t; }); if (cur) lines.push(cur); ctx.restore();
    lines.forEach((ln, i) => Plot.text(ctx, ln, x, y + i * lh, Object.assign({}, o, { theme: T, size })));
    return lines.length * lh;
  };
  /** panah tebal (tabung + kerucut) di scene V3; from/to dalam koordinat three.js */
  const thickArrow = (v, from, to, color, o = {}) => {
    const T3 = v.THREE, a = new T3.Vector3(...from), b = new T3.Vector3(...to), dir = b.clone().sub(a), L = dir.length();
    if (L < 1e-6) return null;
    dir.normalize();
    const hl = Math.min(o.head || 0.32, L * 0.35), r = o.r || 0.035, g = v.group();
    const shaftEnd = b.clone().sub(dir.clone().multiplyScalar(hl));
    if (shaftEnd.distanceTo(a) > 1e-4) v.tube([a.toArray(), shaftEnd.toArray()], { radius: r, color, opacity: o.opacity, segments: 2, parent: g });
    const cone = new T3.Mesh(new T3.ConeGeometry(Math.max(r * 2.6, 0.075), hl, 18), v.material({ color, opacity: o.opacity }));
    cone.quaternion.setFromUnitVectors(new T3.Vector3(0, 1, 0), dir); cone.position.copy(b.clone().sub(dir.clone().multiplyScalar(hl / 2))); g.add(cone);
    return g;
  };
  const lgamma = (x) => { // Lanczos (g = 7, n = 9), galat relatif ±1e-15 untuk x > 0
    const g = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
    x -= 1; let a = g[0]; const t = x + 7.5; for (let i = 1; i < 9; i++) a += g[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  };
  M02.lgamma = lgamma;

  /* =====================================================================
     INTI KALKULATOR SHAPE (fungsi murni; diuji terhadap 1.275 kasus torch 2.16.0 di
     .work/scratch/build-M02/shape_cases.json). Meniru jalur dispatch torch.matmul
     (dot, mv, mm, fold, bmm), infer_size broadcasting, parser einsum, dan view/reshape/permute.
     ===================================================================== */
  const SH = {};
  SH.parse = (txt) => {
    const s = String(txt == null ? '' : txt).trim().replace(/^[([]\s*|\s*[)\]]$/g, '').trim();
    if (!s) return { ok: true, shape: [] };
    const parts = s.split(/[\s,×]+/).filter(Boolean);
    const out = [];
    for (const p of parts) { if (!/^\d+$/.test(p)) return { ok: false, err: `"${p}" bukan bilangan bulat ≥ 0` }; const v = +p; if (v > 1e9) return { ok: false, err: 'ukuran terlalu besar' }; out.push(v); }
    if (out.length > 6) return { ok: false, err: 'paling banyak 6 sumbu' };
    return { ok: true, shape: out };
  };
  /** infer_size: sejajarkan dari kanan; kegagalan yang dilaporkan = sumbu paling kanan (indeks di shape hasil). */
  SH.broadcast = (sa, sb) => {
    const n = Math.max(sa.length, sb.length), pa = Array(n - sa.length).fill(null).concat(sa), pb = Array(n - sb.length).fill(null).concat(sb), cols = [];
    let fail = -1;
    for (let i = n - 1; i >= 0; i--) {
      const a = pa[i] == null ? 1 : pa[i], b = pb[i] == null ? 1 : pb[i];
      let st, out;
      if (a === b) { st = pa[i] == null || pb[i] == null ? 'tiada' : 'sama'; out = a; }
      else if (a === 1) { st = pa[i] == null ? 'tiada' : 'satu'; out = b; }
      else if (b === 1) { st = pb[i] == null ? 'tiada' : 'satu'; out = a; }
      else { st = 'gagal'; out = null; if (fail < 0) fail = i; }
      cols[i] = { a: pa[i], b: pb[i], out, st };
    }
    if (fail >= 0) { const c = cols[fail]; return { ok: false, cols, n, failAt: fail, why: 'broadcast', err: `The size of tensor a (${c.a == null ? 1 : c.a}) must match the size of tensor b (${c.b == null ? 1 : c.b}) at non-singleton dimension ${fail}` }; }
    return { ok: true, shape: cols.map((c) => c.out), cols, n };
  };
  /** torch.matmul: dispatch persis seperti _matmul_impl (tensor contiguous, tanpa grad, tanpa out). */
  SH.matmul = (a, b) => {
    const da = a.length, db = b.length, bad = (err, why, extra) => Object.assign({ ok: false, err, why }, extra || {});
    if (!da || !db) return bad(`both arguments to matmul need to be at least 1D, but they are ${da}D and ${db}D`, 'skalar');
    if (da === 1 && db === 1) return a[0] !== b[0] ? bad(`inconsistent tensor size, expected tensor [${a[0]}] and src [${b[0]}] to have the same number of elements, but got ${a[0]} and ${b[0]} elements respectively`, 'dalam', { inner: [a[0], b[0]] }) : { ok: true, shape: [], ops: a[0], kind: 'dot', inner: a[0] };
    if (da === 2 && db === 1) return a[1] !== b[0] ? bad(`size mismatch, got input (${a[0]}), mat (${a[0]}x${a[1]}), vec (${b[0]})`, 'dalam', { inner: [a[1], b[0]] }) : { ok: true, shape: [a[0]], ops: a[0] * a[1], kind: 'mv', inner: a[1] };
    if (da === 1 && db === 2) return a[0] !== b[0] ? bad(`mm: mat1 and mat2 shapes cannot be multiplied (1x${a[0]} and ${b[0]}x${b[1]})`, 'dalam', { inner: [a[0], b[0]] }) : { ok: true, shape: [b[1]], ops: a[0] * b[1], kind: 'vm', inner: a[0] };
    if (da === 2 && db === 2) return a[1] !== b[0] ? bad(`mm: mat1 and mat2 shapes cannot be multiplied (${a[0]}x${a[1]} and ${b[0]}x${b[1]})`, 'dalam', { inner: [a[1], b[0]] }) : { ok: true, shape: [a[0], b[1]], ops: a[0] * a[1] * b[1], kind: 'mm', inner: a[1] };
    if (da >= 3 && db <= 2) { // fold: sumbu batch kiri dilipat menjadi satu sumbu P
      const P = prod(a.slice(0, -1)), n = a[da - 1];
      if (db === 1) return n !== b[0] ? bad(`size mismatch, got input (${P}), mat (${P}x${n}), vec (${b[0]})`, 'dalam', { inner: [n, b[0]], P }) : { ok: true, shape: a.slice(0, -1), ops: P * n, kind: 'fold', inner: n, P };
      return n !== b[0] ? bad(`mm: mat1 and mat2 shapes cannot be multiplied (${P}x${n} and ${b[0]}x${b[1]})`, 'dalam', { inner: [n, b[0]], P }) : { ok: true, shape: a.slice(0, -1).concat([b[1]]), ops: P * n * b[1], kind: 'fold', inner: n, P };
    }
    if (da === 1 && db >= 3) { // fold transpose: hanya bila b.mT bisa di-view menjadi (P, n) tanpa salinan
      const cs = contigStride(b), t1 = b.slice(0, -2).concat([b[db - 1], b[db - 2]]), ts = cs.slice(0, -2).concat([cs[db - 1], cs[db - 2]]), P = prod(t1.slice(0, -1)), n = t1[t1.length - 1];
      if (prod(b) === 0 || computeStride(t1, ts, [P, n]) !== null) return n !== a[0] ? bad(`size mismatch, got input (${P}), mat (${P}x${n}), vec (${a[0]})`, 'dalam', { inner: [a[0], n], P }) : { ok: true, shape: t1.slice(0, -1), ops: P * n, kind: 'fold', inner: n, P };
    }
    const n = da > 1 ? a[da - 2] : 1, m1 = a[da - 1], m2 = db > 1 ? b[db - 2] : b[0], p = db > 1 ? b[db - 1] : 1;
    const bc = SH.broadcast(a.slice(0, Math.max(da - 2, 0)), b.slice(0, Math.max(db - 2, 0)));
    if (!bc.ok) return bad(bc.err, 'batch', { bc });
    const B = prod(bc.shape);
    if (m1 !== m2) return bad(`Expected size for first two dimensions of batch2 tensor to be: [${B}, ${m1}] but got: [${B}, ${m2}].`, 'dalam', { inner: [m1, m2], bc });
    return { ok: true, shape: bc.shape.concat(da > 1 ? [n] : []).concat(db > 1 ? [p] : []), ops: B * n * m1 * p, kind: 'bmm', inner: m1, bc };
  };
  const labIdx = (c) => (c <= 'Z' ? c.charCodeAt(0) - 65 : c.charCodeAt(0) - 97 + 26); // A–Z sebelum a–z, seperti char_to_label
  /** torch.einsum: urutan pemeriksaan mengikuti aten/native/Linear.cpp (parse kiri, jumlah subscript, parse keluaran, ukuran). */
  SH.einsum = (eq, shapes) => {
    const bad = (err) => ({ ok: false, err, why: 'einsum' }), isL = (c) => /^[a-zA-Z]$/.test(c);
    const numOps = shapes.length;
    if (!numOps) return bad('einsum(): must provide at least one operand');
    const arrow = eq.indexOf('->'), lhs = arrow < 0 ? eq : eq.slice(0, arrow), opL = Array.from({ length: numOps }, () => []);
    let cur = 0, ellIn = false, anyEll = false;
    for (let i = 0; i < lhs.length; i++) {
      const ch = lhs[i];
      if (ch === ' ') continue;
      if (ch === '.') {
        if (ellIn) return bad(`einsum(): found '.' for operand ${cur} for which an ellipsis was already found`);
        if (!(i + 2 < lhs.length && lhs[++i] === '.' && lhs[++i] === '.')) return bad(`einsum(): found '.' for operand ${cur} that is not part of any ellipsis`);
        opL[cur].push('...'); ellIn = true; anyEll = true; continue;
      }
      if (ch === ',') { cur++; if (cur >= numOps) return bad('einsum(): fewer operands were provided than specified in the equation'); ellIn = false; continue; }
      if (!isL(ch)) return bad(`einsum(): invalid subscript given at index ${i} in the equation string, subscripts must be in [a-zA-Z]`);
      opL[cur].push(ch);
    }
    if (cur !== numOps - 1) return bad('einsum(): more operands were provided than specified in the equation');
    const count = {}; let ellNum = 0;
    for (let i = 0; i < numOps; i++) {
      const nd = shapes[i].length; let nl = opL[i].length, hasE = false;
      for (const l of opL[i]) { if (l === '...') { nl--; hasE = true; } else count[l] = (count[l] || 0) + 1; }
      if (hasE) ellNum = Math.max(ellNum, nd - nl);
      if (hasE ? nl > nd : nl !== nd) return bad(`einsum(): the number of subscripts in the equation (${nl}) ${hasE ? 'is more than' : 'does not match'} the number of dimensions (${nd}) for operand ${i}${hasE ? '' : ' and no ellipsis was given'}`);
    }
    const pidx = {}, outL = []; let perm = 0, ellOut = false;
    if (arrow < 0) {
      perm = ellNum; ellOut = true; if (anyEll) outL.push('...');
      Object.keys(count).filter((l) => count[l] === 1).sort((x, y) => labIdx(x) - labIdx(y)).forEach((l) => { pidx[l] = perm++; outL.push(l); });
    } else {
      const rhs = eq.slice(arrow + 2);
      for (let i = 0; i < rhs.length; i++) {
        const ch = rhs[i];
        if (ch === ' ') continue;
        if (ch === '.') {
          if (ellOut) return bad("einsum(): found '.' for output but an ellipsis (...) was already found");
          if (!(i + 2 < rhs.length && rhs[++i] === '.' && rhs[++i] === '.')) return bad("einsum(): found '.' for output that is not part of any ellipsis (...)");
          perm += ellNum; ellOut = true; outL.push('...'); continue;
        }
        if (!isL(ch)) return bad(`einsum(): invalid subscript given at index ${lhs.length + 2 + i} in the equation string, subscripts must be in [a-zA-Z]`);
        if (!(count[ch] > 0) || pidx[ch] !== undefined) return bad(`einsum(): output subscript ${ch}${pidx[ch] !== undefined ? ' appears more than once in the output' : ' does not appear in the equation for any input operand'}`);
        pidx[ch] = perm++; outL.push(ch);
      }
    }
    const summed = Object.keys(count).filter((l) => pidx[l] === undefined).sort((x, y) => labIdx(x) - labIdx(y));
    const size = {}, ellS = Array(ellNum).fill(1);
    for (let i = 0; i < numOps; i++) {
      const sh = shapes[i], seen = {}; let dim = 0;
      for (const l of opL[i]) {
        if (l === '...') {
          const nd = sh.length - (opL[i].length - 1);
          for (let j = ellNum - nd; j < ellNum; j++) {
            if (sh[dim] !== 1) {
              if (!(ellS[j] === 1 || ellS[j] === sh[dim])) return bad(`einsum(): dimension ${dim} covered by ellipsis in operand ${i}has size ${sh[dim]} which does not broadcast with previously seen ellipsis with size ${ellS[j]} for the respective dimension`);
              ellS[j] = sh[dim];
            }
            dim++;
          }
        } else if (seen[l] === undefined) {
          if (sh[dim] !== 1) {
            const prev = size[l] === undefined ? 1 : size[l];
            if (!(prev === 1 || prev === sh[dim])) return bad(`einsum(): subscript ${l} has size ${sh[dim]} for operand ${i} which does not broadcast with previously seen size ${prev}`);
            size[l] = sh[dim];
          }
          seen[l] = dim; dim++;
        } else {
          if (sh[dim] !== sh[seen[l]]) return bad(`einsum(): subscript ${l} is repeated for operand ${i} but the sizes don't match, ${sh[dim]} != ${sh[seen[l]]}`);
          dim++;
        }
      }
    }
    const sz = (l) => (size[l] === undefined ? 1 : size[l]);
    const shape = []; outL.forEach((l) => { if (l === '...') ellS.forEach((s) => shape.push(s)); else shape.push(sz(l)); });
    const ops = Object.keys(count).reduce((p, l) => p * sz(l), 1) * prod(ellS);
    return { ok: true, shape, outL, summed, size, ellS, ellOut, anyEll, opL, ops };
  };
  /* ---- view / reshape / transpose / permute pada tensor ber-stride (isi = indeks asal, seperti arange) ---- */
  const contigStride = (s) => { const st = new Array(s.length); let acc = 1; for (let i = s.length - 1; i >= 0; i--) { st[i] = acc; acc *= Math.max(s[i], 1); } return st; };
  const isContig = (s, st) => { let e = 1; for (let i = s.length - 1; i >= 0; i--) { if (s[i] !== 1) { if (st[i] !== e) return false; e *= s[i]; } } return true; };
  /** port computeStride_impl (aten/TensorUtils.cpp): stride baru untuk view tanpa salinan, atau null. */
  const computeStride = (os, ost, ns) => {
    if (!os.length) return new Array(ns.length).fill(1);
    const numel = prod(os);
    if (numel === 0 && os.join() === ns.join()) return ost.slice();
    const nst = new Array(ns.length);
    if (numel === 0) { for (let v = ns.length - 1; v >= 0; v--) nst[v] = v === ns.length - 1 ? 1 : Math.max(ns[v + 1], 1) * nst[v + 1]; return nst; }
    let vd = ns.length - 1, base = ost[ost.length - 1], tn = 1, vn = 1;
    for (let td = os.length - 1; td >= 0; td--) {
      tn *= os[td];
      if (td === 0 || (os[td - 1] !== 1 && ost[td - 1] !== tn * base)) {
        while (vd >= 0 && (vn < tn || ns[vd] === 1)) { nst[vd] = vn * base; vn *= ns[vd]; vd--; }
        if (vn !== tn) return null;
        if (td > 0) { base = ost[td - 1]; tn = 1; vn = 1; }
      }
    }
    return vd !== -1 ? null : nst;
  };
  const materialize = (t) => { // salin ke urutan logis (contiguous)
    const n = prod(t.shape), out = new Int32Array(n), idx = new Array(t.shape.length).fill(0);
    for (let k = 0; k < n; k++) { let off = 0; for (let d = 0; d < idx.length; d++) off += idx[d] * t.stride[d]; out[k] = t.data[off]; for (let d = idx.length - 1; d >= 0; d--) { if (++idx[d] < t.shape[d]) break; idx[d] = 0; } }
    return { shape: t.shape.slice(), stride: contigStride(t.shape), data: out, view: false };
  };
  SH.chain = (shape, str) => {
    const N0 = prod(shape);
    let t = { shape: shape.slice(), stride: contigStride(shape), data: null, view: false };
    const steps = [{ label: 'A', shape: t.shape.slice(), contig: true, view: false }];
    const getData = () => { if (!t.data) { t.data = new Int32Array(N0); for (let i = 0; i < N0; i++) t.data[i] = i; } return t.data; };
    const src = String(str || '').replace(/\s+/g, '');
    const re = /\.(view|reshape|transpose|permute|contiguous)\(([^()]*)\)/y;
    let i = 0;
    while (i < src.length) {
      re.lastIndex = i;
      const m = re.exec(src);
      if (!m) return { ok: false, steps, err: null, parseErr: `tidak bisa membaca rantai mulai "${src.slice(i, i + 16)}". Contoh: .view(2,5,8,8).transpose(1,2)` };
      i = re.lastIndex;
      const name = m[1], args = m[2] ? m[2].split(',').filter((x) => x !== '').map(Number) : [];
      if (args.some((x) => !Number.isInteger(x))) return { ok: false, steps, parseErr: `argumen .${name}(${m[2]}) harus bilangan bulat` };
      const nd = t.shape.length, wrap = (d) => (d < 0 ? d + nd : d), rangeErr = (d) => `Dimension out of range (expected to be in range of [${-Math.max(nd, 1)}, ${Math.max(nd, 1) - 1}], but got ${d})`;
      if (name === 'view' || name === 'reshape') {
        const neg = args.filter((x) => x === -1).length;
        if (neg > 1) return { ok: false, steps, err: 'only one dimension can be inferred', etype: 'RuntimeError', at: name };
        if (args.some((x) => x < -1)) return { ok: false, steps, err: `invalid shape dimension ${args.find((x) => x < -1)}`, etype: 'RuntimeError', at: name };
        let ns = args.slice(); const known = prod(ns.filter((x) => x !== -1));
        if (neg) { if (known === 0 || N0 % known !== 0) return { ok: false, steps, err: `shape '[${args.join(', ')}]' is invalid for input of size ${N0}`, etype: 'RuntimeError', at: name }; ns = ns.map((x) => (x === -1 ? N0 / known : x)); }
        if (prod(ns) !== N0) return { ok: false, steps, err: `shape '[${args.join(', ')}]' is invalid for input of size ${N0}`, etype: 'RuntimeError', at: name };
        const st = computeStride(t.shape, t.stride, ns);
        if (!st) {
          if (name === 'view') return { ok: false, steps, err: "view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.", etype: 'RuntimeError', at: name };
          getData(); const c = materialize(t); t = { shape: ns, stride: contigStride(ns), data: c.data, view: false, copied: true };
        } else { getData(); t = { shape: ns, stride: st, data: t.data, view: true }; }
      } else if (name === 'transpose') {
        if (args.length !== 2) return { ok: false, steps, parseErr: 'transpose butuh dua argumen: transpose(i, j)' };
        for (const d of args) if (wrap(d) < 0 || wrap(d) >= Math.max(nd, 1)) return { ok: false, steps, err: rangeErr(d), etype: 'IndexError', at: name };
        const [p, q] = args.map(wrap), s = t.shape.slice(), st = t.stride.slice();
        [s[p], s[q]] = [s[q], s[p]]; [st[p], st[q]] = [st[q], st[p]]; getData(); t = { shape: s, stride: st, data: t.data, view: true };
      } else if (name === 'permute') {
        if (args.length !== nd) return { ok: false, steps, err: `permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = ${nd} is not equal to len(dims) = ${args.length}`, etype: 'RuntimeError', at: name };
        for (const d of args) if (wrap(d) < 0 || wrap(d) >= nd) return { ok: false, steps, err: rangeErr(d), etype: 'IndexError', at: name };
        const w = args.map(wrap); if (new Set(w).size !== w.length) return { ok: false, steps, err: 'permute(): duplicate dims are not allowed.', etype: 'RuntimeError', at: name };
        getData(); t = { shape: w.map((d) => t.shape[d]), stride: w.map((d) => t.stride[d]), data: t.data, view: true };
      } else { // contiguous
        getData(); if (!isContig(t.shape, t.stride)) { const c = materialize(t); t = { shape: c.shape, stride: c.stride, data: c.data, view: false, copied: true }; }
      }
      steps.push({ label: `.${name}(${args.join(',')})`, shape: t.shape.slice(), contig: isContig(t.shape, t.stride), view: !!t.view, copied: !!t.copied });
    }
    getData();
    return { ok: true, steps, shape: t.shape.slice(), tensor: t, contig: isContig(t.shape, t.stride) };
  };
  SH.values = (t) => materialize(t).data; // isi dalam urutan logis
  /** (B, T, d) → (B, h, T, dh): apakah setiap baris (b, head, t) berisi fitur dari token t saja? null bila pola shape lain. */
  SH.headCheck = (A, res) => {
    if (!res.ok || A.length !== 3 || res.shape.length !== 4) return null;
    const [B, T, d] = A, [B2, h, T2, dh] = res.shape;
    if (B2 !== B || T2 !== T || h * dh !== d) return null;
    const v = SH.values(res.tensor);
    for (let b = 0; b < B; b++) for (let p = 0; p < h; p++) for (let t = 0; t < T; t++) for (let k = 0; k < dh; k++) { const src = v[((b * h + p) * T + t) * dh + k]; if (Math.floor(src / d) !== b * T + t) return { mixed: true }; }
    return { mixed: false };
  };
  M02.calc = SH;

  if (!D) return; // dimuat di Node untuk uji kalkulator: berhenti di sini

  /* =====================================================================
     HERO — a tetap (3, 1), b berputar dan berubah panjang; a·b = |a||b|cos θ dihitung tiap frame.
     ===================================================================== */
  VAI.lab('hero-dot', (el) => {
    const cv = D.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: vektor b berputar dan berubah panjang terhadap a = (3, 1); bayangan b pada a dan nilai a·b = |a| |b| cos θ dihitung setiap frame.');
    el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches, A = [3, 1];
    let w = 300, h = 300, t = 1.2, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const arrowTo = (x0, y0, x1, y1, color, lw) => Plot.arrow(ctx, x0, y0, x1, y1, color, Math.max(7, lw * 3.2), lw);
    const draw = () => {
      const T = Plot.theme(), phi = 0.55 + 0.38 * t, rr = 2.45 + 0.95 * Math.sin(0.57 * t + 0.4), B = [rr * Math.cos(phi), rr * Math.sin(phi)];
      const d = dot(A, B), na = norm(A), nb = norm(B), cs = d / (na * nb), ang = (Math.acos(clamp(cs, -1, 1)) * 180) / Math.PI;
      ctx.clearRect(0, 0, w, h);
      const topH = w < 380 ? 70 : 64, botH = 44, pad = 12, span = 7.4, sc = Math.min((w - 2 * pad) / span, (h - topH - botH - 8) / span), ox = w / 2, oy = topH + (h - topH - botH) / 2;
      const X = (x) => ox + x * sc, Y = (y) => oy - y * sc;
      ctx.save();
      ctx.strokeStyle = T.line; ctx.lineWidth = 1; ctx.beginPath();
      for (let k = -3; k <= 3; k++) { ctx.moveTo(X(k), Y(-3.5)); ctx.lineTo(X(k), Y(3.5)); ctx.moveTo(X(-3.5), Y(k)); ctx.lineTo(X(3.5), Y(k)); }
      ctx.stroke();
      ctx.strokeStyle = T.line2; ctx.beginPath(); ctx.moveTo(X(-3.6), Y(0)); ctx.lineTo(X(3.6), Y(0)); ctx.moveTo(X(0), Y(-3.6)); ctx.lineTo(X(0), Y(3.6)); ctx.stroke();
      // garis arah a (tempat bayangan jatuh)
      const ua = mul(A, 1 / na); ctx.setLineDash([4, 4]); ctx.strokeStyle = T.faint; ctx.beginPath(); ctx.moveTo(X(-3.6 * ua[0]), Y(-3.6 * ua[1])); ctx.lineTo(X(3.6 * ua[0]), Y(3.6 * ua[1])); ctx.stroke(); ctx.setLineDash([]);
      // bayangan b pada a
      const pr = mul(A, d / (na * na));
      ctx.globalAlpha = 0.85; ctx.strokeStyle = d >= 0 ? T.accent : T.red; ctx.lineWidth = 6; ctx.lineCap = 'round'; ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(pr[0]), Y(pr[1])); ctx.stroke(); ctx.globalAlpha = 1; ctx.lineCap = 'butt';
      ctx.setLineDash([3, 3]); ctx.strokeStyle = T.muted; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(X(B[0]), Y(B[1])); ctx.lineTo(X(pr[0]), Y(pr[1])); ctx.stroke(); ctx.setLineDash([]);
      // busur sudut
      const a0 = Math.atan2(A[1], A[0]), a1 = Math.atan2(B[1], B[0]); let dd = a1 - a0; while (dd > Math.PI) dd -= 2 * Math.PI; while (dd < -Math.PI) dd += 2 * Math.PI;
      ctx.strokeStyle = T.yellow; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(X(0), Y(0), Math.max(16, sc * 0.55), -a0, -(a0 + dd), dd > 0); ctx.stroke();
      arrowTo(X(0), Y(0), X(A[0]), Y(A[1]), T.cyan, 2.6);
      arrowTo(X(0), Y(0), X(B[0]), Y(B[1]), T.orange, 2.6);
      Plot.text(ctx, 'a', X(A[0]) + 7, Y(A[1]) - 6, { theme: T, size: 14, weight: 750, color: T.cyan });
      Plot.text(ctx, 'b', X(B[0]) + (B[0] >= 0 ? 7 : -15), Y(B[1]) - 6, { theme: T, size: 14, weight: 750, color: T.orange });
      // teks rumus
      Plot.text(ctx, 'a · b  =  |a| × |b| × cos θ', pad, 22, { theme: T, size: 13, weight: 650, color: T.ink2, mono: true });
      const line2 = `${nfx(d, 2)}  =  ${nfx(na, 2)} × ${nfx(nb, 2)} × ${nfx(cs, 3)}`;
      Plot.text(ctx, line2, pad, 44, { theme: T, size: w < 380 ? 14 : 16, weight: 750, color: T.ink, mono: true });
      Plot.text(ctx, `θ = ${nfx(ang, 1)}°`, pad, w < 380 ? 63 : 60, { theme: T, size: 12, color: T.yellow, mono: true });
      // batang a·b bertanda
      const by = h - botH + 16, bx0 = pad + 34, bx1 = w - pad - 8, bm = (bx0 + bx1) / 2, bs = (bx1 - bx0) / 2 / 11.5;
      ctx.fillStyle = T.panel2; ctx.fillRect(bx0, by - 7, bx1 - bx0, 14);
      ctx.fillStyle = d >= 0 ? T.accent : T.red; ctx.fillRect(Math.min(bm, bm + d * bs), by - 7, Math.abs(d * bs), 14);
      ctx.strokeStyle = T.ink2; ctx.beginPath(); ctx.moveTo(bm, by - 11); ctx.lineTo(bm, by + 11); ctx.stroke();
      Plot.text(ctx, 'a·b', pad, by + 4, { theme: T, size: 12, weight: 650, color: T.ink2, mono: true });
      Plot.text(ctx, '0', bm, by + 22, { theme: T, size: 10, align: 'center', mono: true });
      Plot.text(ctx, 'searah + panjang = besar', bx1, by - 12, { theme: T, size: 10.5, align: 'right' });
      ctx.restore();
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 33) return; t += Math.min(0.1, (now - last) / 1000 || 0.033); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Panah di Ruang 3D (V3): seret ujung panah; dot, cos, sudut, proyeksi.
     ===================================================================== */
  const V3D_PRESET = { default: [2, -1, 2], tegak: [2, 1, -2], pendek: [0.5, 1, 1], panjang: [6, -3, 6], lawan: [-1, -2, -2], sumbux: [1, 0, 0] };
  const vstats = (a, b) => {
    const d = dot(a, b), na = norm(a), nb = norm(b), ok = na > 1e-12 && nb > 1e-12, cs = ok ? clamp(d / (na * nb), -1, 1) : NaN;
    const proj = nb > 1e-12 ? mul(b, d / (nb * nb)) : [NaN, NaN, NaN];
    return { dot: d, na, nb, cos: cs, ang: ok ? (Math.acos(cs) * 180) / Math.PI : NaN, sum: add(a, b), dif: sub(a, b), proj, perp: nb > 1e-12 ? sub(a, proj) : [NaN, NaN, NaN], sproj: nb > 1e-12 ? d / nb : NaN };
  };
  M02.vstats = vstats;
  VAI.lab('lab-vektor-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const st = { a: [1, 2, 2], b: [2, -1, 2], c: [2, -2, 1], mode: 'proyeksi', showC: false, snap: true };
    const pre = c('preset');
    if (!pre.querySelector('option[value="custom"]')) pre.insertAdjacentHTML('beforeend', '<option value="custom">disunting manual</option>');
    const edit = r('edit');
    const renderEdit = () => {
      const rows = [['a', 'va', st.a], ['b', 'vb', st.b]].concat(st.showC ? [['c', 'vc', st.c]] : []);
      edit.innerHTML = '<b></b><b>x</b><b>y</b><b>z</b>' + rows.map(([k, cls, v]) => `<span class="${cls}">${k}</span>` + v.map((x, i) => `<input type="number" min="-6" max="6" step="0.5" value="${+x.toFixed(2)}" data-v="${k}${i}" aria-label="komponen ${'xyz'[i]} vektor ${k}">`).join('')).join('');
    };
    const syncEdit = () => edit.querySelectorAll('input[data-v]').forEach((inp) => { if (D.activeElement !== inp) inp.value = +st[inp.dataset.v[0]][+inp.dataset.v[1]].toFixed(2); });
    const v = V3.create(host, { height: 430, grid: { size: 12, div: 12 }, camera: [7, 6, 9], help: 'Seret bola di ujung panah · seret latar: putar · scroll: zoom' });
    let handles = [], fitted = false;
    const arc = (a, b, rad, color) => {
      const ua = mul(a, 1 / norm(a)), ub = mul(b, 1 / norm(b)), cth = clamp(dot(ua, ub), -1, 1), th = Math.acos(cth);
      if (th < 0.02) return null;
      let w2 = sub(ub, mul(ua, cth)); if (norm(w2) < 1e-6) { w2 = Math.abs(ua[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]; w2 = sub(w2, mul(ua, dot(w2, ua))); } w2 = mul(w2, 1 / norm(w2));
      const pts = []; for (let k = 0; k <= 24; k++) { const s = (th * k) / 24; pts.push(M3(add(mul(ua, rad * Math.cos(s)), mul(w2, rad * Math.sin(s))))); }
      v.line(pts, { color, opacity: 0.95 });
      const sm = th / 2; return add(mul(ua, (rad + 0.35) * Math.cos(sm)), mul(w2, (rad + 0.35) * Math.sin(sm)));
    };
    const build = () => {
      if (!v) return;
      v.clear(); handles = [];
      const narrow = host.clientWidth < 520;
      [[[5.5, 0, 0], 'x'], [[0, 5.5, 0], 'y'], [[0, 0, 5.5], 'z']].forEach(([p, n]) => { v.line([M3(mul(p, -1)), M3(p)], { color: '--faint', opacity: 0.8 }); v.label(n, M3(mul(p, 1.05)), { cls: 'plain small' }); });
      const s = vstats(st.a, st.b);
      const arrowV = (vec, from, color, label, key, o = {}) => {
        const to = add(from, vec), L = norm(vec);
        if (L > 0.05) thickArrow(v, M3(from), M3(to), color, { r: o.r || 0.04, opacity: o.opacity });
        if (key) { const hs = v.sphere({ r: 0.15, pos: M3(to), color, opacity: 0.55, tip: `<b>${label}</b> = ${vfmt(vec, 2)}<br>seret untuk memindahkan` }); hs.userData.key = key; handles.push(hs); }
        if (label) { const u = L > 1e-9 ? mul(vec, 0.32 / L) : [0, 0, 0]; v.label(label, add(M3(add(to, u)), [0, 0.3, 0]), { cls: 'small' }); }
      };
      if (st.mode === 'proyeksi' && s.nb > 1e-9) {
        const u = mul(st.b, 1 / s.nb);
        v.line([M3(mul(u, -6.5)), M3(mul(u, 6.5))], { color: '--muted', dashed: true, opacity: 0.45 });
        if (norm(s.proj) > 1e-3) v.tube([[0, 0, 0], M3(s.proj)], { radius: 0.055, color: s.dot >= 0 ? '--accent' : '--red', opacity: 0.9 });
        if (norm(s.perp) > 1e-3) v.line([M3(st.a), M3(s.proj)], { color: '--accent', dashed: true });
        v.sphere({ r: 0.075, pos: M3(s.proj), color: '--accent', tip: `<b>proj<sub>b</sub> a</b> = ${vfmt(s.proj, 3)}` });
        if (norm(s.perp) > 0.3 && norm(s.proj) > 0.3) { const d1 = mul(s.proj, -0.28 / norm(s.proj)), d2 = mul(s.perp, 0.28 / norm(s.perp)); v.line([M3(add(s.proj, d1)), M3(add(add(s.proj, d1), d2)), M3(add(s.proj, d2))], { color: '--accent', opacity: 0.9 }); }
        if (s.na > 1e-9) { const lp = arc(st.a, st.b, 1.1, '--yellow'); if (lp) v.label(`θ = ${nf(s.ang, 1)}°`, M3(mul(lp, 1.25)), { cls: 'plain small' }); }
      }
      if (st.mode === 'jumlah') {
        arrowV(st.b, st.a, '--orange', null, null, { r: 0.02, opacity: 0.45 }); arrowV(st.a, st.b, '--cyan', null, null, { r: 0.02, opacity: 0.45 });
        arrowV(s.sum, [0, 0, 0], '--green', narrow ? 'a+b' : 'a + b', null, { r: 0.045 });
      }
      if (st.mode === 'selisih') {
        arrowV(s.dif, st.b, '--red', narrow ? 'a−b' : 'a − b', null, { r: 0.04 });
        if (s.na > 1e-9 && norm(s.dif) > 0.05) v.line([[0, 0, 0], M3(s.dif)], { color: '--red', dashed: true, opacity: 0.5 });
      }
      arrowV(st.a, [0, 0, 0], '--cyan', 'a', 'a');
      arrowV(st.b, [0, 0, 0], '--orange', 'b', 'b');
      if (st.showC) arrowV(st.c, [0, 0, 0], '--violet', 'c', 'c');
      if (!fitted) { fitted = true; requestAnimationFrame(fitView); }
    };
    // arah pandang dekat normal bidang a–b default: a × b = (6, 2, −5); kotak pas untuk asal, a, b, a + b
    const fitView = () => { if (!v) return; const T3 = v.THREE, pts = [[0, 0, 0], st.a, st.b].concat(st.mode === 'jumlah' ? [add(st.a, st.b)] : []).concat(st.showC ? [st.c] : []).map(M3), lo = [0, 1, 2].map((k) => Math.min(...pts.map((p) => p[k]))), hi = [0, 1, 2].map((k) => Math.max(...pts.map((p) => p[k]))); v.fit(new T3.Box3(new T3.Vector3(...lo.map((x) => x - 0.9)), new T3.Vector3(...hi.map((x) => x + 0.9))), 1.0, [-0.43, 0.56, 0.71]); };
    const read = () => {
      const s = vstats(st.a, st.b);
      let html = stat(nf(s.dot, 3), 'a · b', 'acc') + stat(Number.isFinite(s.cos) ? nf(s.cos, 3) : '—', 'cos θ') + stat(Number.isFinite(s.ang) ? nf(s.ang, 2) + '°' : '—', 'sudut θ', 'cyan') + stat(nf(s.na, 3) + ' · ' + nf(s.nb, 3), '|a| · |b|');
      html += stat(vfmt(s.sum, 2), `a + b (panjang ${nf(norm(s.sum), 3)})`) + stat(vfmt(s.dif, 2), 'a − b') + stat(s.nb > 1e-12 ? vfmt(s.proj, 3) : '—', 'proj<sub>b</sub> a');
      if (st.showC) html += stat(nf(dot(st.a, st.c), 3), 'a · c') + stat(nf(dot(st.b, st.c), 3), 'b · c');
      r('out').innerHTML = html;
      const terms = st.a.map((x, i) => `${nf(x, 2)}·${st.b[i] < 0 ? '(' + nf(st.b[i], 2) + ')' : nf(st.b[i], 2)}`).join(' + ');
      r('band').innerHTML = s.nb > 1e-12 && s.na > 1e-12
        ? `<div class="eq"><span class="a">a</span> · <span class="b">b</span> = ${terms} = <b>${nf(s.dot, 3)}</b></div><div class="eq">= |<span class="a">a</span>| × |<span class="b">b</span>| × cos θ = ${nf(s.na, 3)} × ${nf(s.nb, 3)} × ${nf(s.cos, 3)}</div><div class="eq">= (bayangan <span class="a">a</span> pada <span class="b">b</span>) × |<span class="b">b</span>| = ${nf(s.sproj, 3)} × ${nf(s.nb, 3)}</div>`
        : `<div class="eq">a · b = ${terms} = <b>${nf(s.dot, 3)}</b></div><p class="small muted mb0">Vektor nol tidak punya arah: sudut, cosine, dan proyeksi tidak terdefinisi.</p>`;
    };
    const refresh = () => { read(); syncEdit(); build(); };
    const schedule = VAI.rafThrottle(refresh);
    const markCustom = () => { pre.value = 'custom'; };
    pre.addEventListener('change', () => { const p = V3D_PRESET[pre.value]; if (!p) return; st.a = [1, 2, 2]; st.b = p.slice(); refresh(); fitView(); });
    c('mode').addEventListener('change', (e) => { st.mode = e.detail ? e.detail.value : c('mode').dataset.value; refresh(); fitView(); });
    c('c').addEventListener('change', () => { st.showC = c('c').checked; renderEdit(); refresh(); });
    c('snap').addEventListener('change', () => { st.snap = c('snap').checked; });
    c('home').addEventListener('click', () => { if (v) v.reset(); });
    edit.addEventListener('input', (e) => { const inp = e.target.closest('input[data-v]'); if (!inp) return; const x = parseFloat(inp.value); if (!Number.isFinite(x)) return; st[inp.dataset.v[0]][+inp.dataset.v[1]] = clamp(x, -6, 6); markCustom(); read(); build(); });
    edit.addEventListener('change', (e) => { if (e.target.closest('input[data-v]')) syncEdit(); });
    if (v) {
      const T3 = v.THREE, ray = new T3.Raycaster(), mouse = new T3.Vector2(), plane = new T3.Plane(), hit = new T3.Vector3();
      let drag = null;
      const setRay = (e) => { const rc = v.renderer.domElement.getBoundingClientRect(); mouse.x = ((e.clientX - rc.left) / rc.width) * 2 - 1; mouse.y = -((e.clientY - rc.top) / rc.height) * 2 + 1; ray.setFromCamera(mouse, v.camera); };
      const onMove = (e) => {
        if (!drag) return;
        setRay(e);
        if (!ray.ray.intersectPlane(plane, hit)) return;
        st[drag] = [hit.x, -hit.z, hit.y].map((x) => clamp(st.snap ? Math.round(x * 2) / 2 : Math.round(x * 100) / 100, -6, 6));
        markCustom(); schedule();
      };
      const onUp = () => { drag = null; v.controls.enabled = true; window.removeEventListener('pointermove', onMove); };
      host.addEventListener('pointerdown', (e) => {
        if (e.target.closest('.v3-tools') || (e.pointerType === 'mouse' && e.button !== 0)) return;
        setRay(e);
        const hits = ray.intersectObjects(handles, false);
        if (!hits.length) return;
        drag = hits[0].object.userData.key;
        const n = new T3.Vector3(); v.camera.getWorldDirection(n); plane.setFromNormalAndCoplanarPoint(n, hits[0].object.position.clone());
        v.controls.enabled = false; e.preventDefault(); e.stopPropagation();
        window.addEventListener('pointermove', onMove);
        window.addEventListener('pointerup', onUp, { once: true });
        window.addEventListener('pointercancel', onUp, { once: true });
      }, true);
      window.addEventListener('vai:theme', () => build());
    }
    renderEdit(); refresh();
  });

  /* =====================================================================
     Lab 2 — Dot vs Cosine vs Euclidean (2D): tiga peringkat berdampingan.
     ===================================================================== */
  const DC_Q = [3, 1], DC_ID = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
  const DC_C = { A: [1.5, 0.5], B: [6, 2.5], C: [2.8, 1.4], D: [4, 4], E: [-1, 3], F: [0.5, -0.5], G: [-3, -1], H: [1, 2.5] };
  const ranks = (s, normAll) => {
    const q0 = normAll ? mul(DC_Q, 1 / norm(DC_Q)) : DC_Q.slice();
    const rows = DC_ID.map((id) => { let c0 = DC_C[id].slice(); if (id === 'A') c0 = mul(c0, s); if (normAll) c0 = mul(c0, 1 / norm(c0)); const d = dot(q0, c0); return { id, v: c0, dot: d, cos: d / (norm(q0) * norm(c0)), euc: norm(sub(q0, c0)) }; });
    const by = (k, sign) => rows.slice().sort((x, y) => { const df = x[k] - y[k]; return Math.abs(df) > 1e-9 ? sign * df : x.id < y.id ? -1 : 1; }).map((x) => x.id);
    return { q: q0, rows, dot: by('dot', -1), cos: by('cos', -1), euc: by('euc', 1) };
  };
  M02.ranks = ranks;
  VAI.lab('lab-dot-cosine', (el) => {
    const { c, r } = kit(el);
    let st = null, tips = [];
    const colOf = (T, id) => [T.cyan, T.violet, T.green, T.yellow, T.accent, T.red, T.muted, T.ink2][DC_ID.indexOf(id)];
    const plane = Plot.mount(r('plane'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const nm = st.norm, xr = nm ? [-1.3, 1.3] : [-4, 8.2], yr = nm ? [-1.3, 1.3] : [-2.2, 5.2], pad = 16;
      const sc = Math.min((w - 2 * pad) / (xr[1] - xr[0]), (h - 2 * pad) / (yr[1] - yr[0])), ox = w / 2 - ((xr[0] + xr[1]) / 2) * sc, oy = h / 2 + ((yr[0] + yr[1]) / 2) * sc;
      if (!(sc > 0)) return; // kanvas belum selebar padding (tata letak sementara di layar sempit): arc() menolak radius negatif
      const X = (x) => ox + x * sc, Y = (y) => oy - y * sc, step = nm ? 0.5 : 1;
      ctx.strokeStyle = T.line; ctx.lineWidth = 1; ctx.beginPath();
      for (let k = Math.ceil(xr[0] / step) * step; k <= xr[1]; k += step) { ctx.moveTo(X(k), Y(yr[0])); ctx.lineTo(X(k), Y(yr[1])); }
      for (let k = Math.ceil(yr[0] / step) * step; k <= yr[1]; k += step) { ctx.moveTo(X(xr[0]), Y(k)); ctx.lineTo(X(xr[1]), Y(k)); }
      ctx.stroke();
      ctx.strokeStyle = T.line2; ctx.beginPath(); ctx.moveTo(X(xr[0]), Y(0)); ctx.lineTo(X(xr[1]), Y(0)); ctx.moveTo(X(0), Y(yr[0])); ctx.lineTo(X(0), Y(yr[1])); ctx.stroke();
      ctx.save(); ctx.setLineDash([5, 5]); ctx.strokeStyle = T.muted; ctx.globalAlpha = nm ? 0.9 : 0.55; ctx.beginPath(); ctx.arc(X(0), Y(0), sc, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
      const sel = st.R.rows.find((x) => x.id === st.pick);
      ctx.save(); ctx.setLineDash([3, 4]); ctx.strokeStyle = T.ink2; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(X(st.R.q[0]), Y(st.R.q[1])); ctx.lineTo(X(sel.v[0]), Y(sel.v[1])); ctx.stroke(); ctx.restore();
      tips = [];
      st.R.rows.forEach((row) => {
        const on = row.id === st.pick, col = colOf(T, row.id);
        ctx.globalAlpha = on ? 1 : 0.8; Plot.arrow(ctx, X(0), Y(0), X(row.v[0]), Y(row.v[1]), col, on ? 10 : 8, on ? 2.6 : 1.6); ctx.globalAlpha = 1;
        const L = Math.hypot(row.v[0], row.v[1]) || 1, ux = row.v[0] / L, uy = row.v[1] / L, lx = X(row.v[0]) + ux * 9 - uy * 11, ly = Y(row.v[1]) - uy * 9 - ux * 11 + 4; // geser tegak lurus supaya A (segaris dengan q) tetap terbaca
        Plot.text(ctx, row.id, lx, ly, { theme: T, size: on ? 14 : 12.5, weight: 750, color: col, align: 'center' });
        if (on) { ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(row.v[0]), Y(row.v[1]), 7, 0, 2 * Math.PI); ctx.stroke(); }
        tips.push({ id: row.id, x: X(row.v[0]), y: Y(row.v[1]) });
      });
      Plot.arrow(ctx, X(0), Y(0), X(st.R.q[0]), Y(st.R.q[1]), T.orange, 12, 3.6);
      Plot.text(ctx, 'q', X(st.R.q[0]) + 8, Y(st.R.q[1]) + 16, { theme: T, size: 14, weight: 800, color: T.orange });
      Plot.text(ctx, nm ? 'semua vektor dinormalisasi (panjang 1)' : 'satuan: 1 kotak = 1', 8, h - 8, { theme: T, size: 11 });
    }, { height: 300 });
    const rankP = Plot.mount(r('rank'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const cols = [['dot ↓', st.R.dot, 'dot', 3], ['cosine ↓', st.R.cos, 'cos', 3], ['Euclid ↑', st.R.euc, 'euc', 3]];
      const top = 34, rowH = (h - top - 8) / 8, cw = w / 3, chipW = Math.min(cw - 22, 104), chipH = Math.min(24, rowH - 6), xs = [0, 1, 2].map((k) => k * cw + cw / 2);
      const val = (id, k) => st.R.rows.find((x) => x.id === id)[k], yOf = (list, id) => top + list.indexOf(id) * rowH + rowH / 2;
      cols.forEach(([t], k) => Plot.text(ctx, t, xs[k], 18, { theme: T, size: 12.5, weight: 700, color: T.ink2, align: 'center' }));
      for (let k = 0; k < 2; k++) DC_ID.forEach((id) => {
        const on = id === st.pick, y0 = yOf(cols[k][1], id), y1 = yOf(cols[k + 1][1], id), x0 = xs[k] + chipW / 2, x1 = xs[k + 1] - chipW / 2;
        ctx.strokeStyle = colOf(T, id); ctx.globalAlpha = on ? 1 : 0.35; ctx.lineWidth = on ? 2.6 : 1.4;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo((x0 + x1) / 2, y0, (x0 + x1) / 2, y1, x1, y1); ctx.stroke(); ctx.globalAlpha = 1;
      });
      cols.forEach(([, list, key, dg], k) => list.forEach((id, i) => {
        const y = top + i * rowH + rowH / 2, on = id === st.pick, col = colOf(T, id), x = xs[k] - chipW / 2;
        ctx.globalAlpha = on ? 0.4 : 0.18; ctx.fillStyle = col; Plot.rrect(ctx, x, y - chipH / 2, chipW, chipH, 6); ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = col; ctx.lineWidth = on ? 2 : 1; Plot.rrect(ctx, x + 0.5, y - chipH / 2 + 0.5, chipW - 1, chipH - 1, 6); ctx.stroke();
        Plot.text(ctx, id, x + 8, y + 4.5, { theme: T, size: 12.5, weight: 800, color: col });
        Plot.text(ctx, chipW > 74 ? nf(val(id, key), dg) : nf(val(id, key), 1), x + chipW - 6, y + 4.5, { theme: T, size: chipW > 74 ? 11.5 : 10.5, mono: true, align: 'right', color: T.ink });
      }));
    }, { height: 300 });
    const read = () => {
      const R = st.R, A = R.rows[0], same = R.dot.join() === R.cos.join() && R.cos.join() === R.euc.join(), sel = R.rows.find((x) => x.id === st.pick);
      r('out').innerHTML = stat(R.dot[0], 'juara dot', 'acc') + stat(R.cos[0], 'juara cosine', 'cyan') + stat(R.euc[0], 'juara Euclid') + stat(same ? 'ya' : 'tidak', 'ketiga peringkat sama?', same ? 'good' : 'bad') + stat(`${nf(A.dot, 3)} · ${nf(A.cos, 6)} · ${nf(A.euc, 6)}`, 'A: dot · cos · Euclid');
      const pos = (list) => list.indexOf(st.pick) + 1;
      r('info').innerHTML = `<h4>Kandidat ${sel.id} = ${vfmt(sel.v, 3)}</h4><dl class="m02-kv"><dt>dot</dt><dd>${nf(sel.dot, 6)} · posisi ${pos(R.dot)}</dd><dt>cos</dt><dd>${nf(sel.cos, 6)} · posisi ${pos(R.cos)}</dd><dt>Euclid</dt><dd>${nf(sel.euc, 6)} · posisi ${pos(R.euc)}</dd><dt>panjang</dt><dd>${nf(norm(sel.v), 4)}</dd></dl><p class="small muted mb0">${st.norm ? 'Mode normalisasi: Euclid = √(2 − 2·cos).' : `A = (1,5; 0,5) × ${nf(st.s, 1)} = ${vfmt(R.rows[0].v, 2)}`}</p>`;
    };
    const compute = () => { st = { s: +c('s').value, norm: c('norm').checked, pick: c('pick').value }; st.R = ranks(st.s, st.norm); plane.redraw(); rankP.redraw(); read(); };
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    r('plane').addEventListener('click', (e) => {
      const p = plane.pos(e); let best = null, bd = 18;
      tips.forEach((t) => { const d = Math.hypot(t.x - p.x, t.y - p.y); if (d < bd) { bd = d; best = t.id; } });
      if (best) { c('pick').value = best; compute(); }
    });
    compute();
  });

  /* =====================================================================
     Lab 3 — Matriks Mengubah Ruang (V3): grid z = 0, kubus, kolom = tujuan basis, AB ≠ BA, rank.
     ===================================================================== */
  const c45 = Math.SQRT1_2;
  const MT_PRESETS = [
    ['identitas', [[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
    ['rotasi z 45°', [[c45, -c45, 0], [c45, c45, 0], [0, 0, 1]]],
    ['rotasi z 90°', [[0, -1, 0], [1, 0, 0], [0, 0, 1]]],
    ['skala (2; 0,5; 1)', [[2, 0, 0], [0, 0.5, 0], [0, 0, 1]]],
    ['skala (2; 2; 2)', [[2, 0, 0], [0, 2, 0], [0, 0, 2]]],
    ['geser xy', [[1, 1, 0], [0, 1, 0], [0, 0, 1]]],
    ['proyeksi xy', [[1, 0, 0], [0, 1, 0], [0, 0, 0]]],
    ['proyeksi bidang x+y+z=0', [[2 / 3, -1 / 3, -1 / 3], [-1 / 3, 2 / 3, -1 / 3], [-1 / 3, -1 / 3, 2 / 3]]],
    ['refleksi z', [[1, 0, 0], [0, 1, 0], [0, 0, -1]]],
    ['rank-1 ke garis', [[1 / 3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]]],
  ];
  const P_TEST = [1, 2, 3];
  const mstats = (M) => {
    const sv = IMG.la.svd(M), s1 = sv.S[0], rank = s1 > 1e-12 ? sv.S.filter((s) => s > 1e-9 * s1).length : 0;
    let det = IMG.la.det(M); if (Math.abs(det) < 1e-12) det = 0;
    let nullv = rank < 3 ? sv.V.map((row) => row[2]) : null; // kolom V dengan σ terkecil
    if (nullv) { const k = nullv.findIndex((x) => Math.abs(x) > 1e-9); if (k >= 0 && nullv[k] < 0) nullv = nullv.map((x) => -x); } // tanda tetap: komponen pertama positif
    return { det, rank, S: sv.S, nullv, Mp: IMG.la.mv(M, P_TEST), vol: Math.abs(det) };
  };
  const mixI = (M, t) => M.map((row, i) => row.map((x, j) => (1 - t) * (i === j ? 1 : 0) + t * x));
  M02.mstats = mstats; M02.mixI = mixI; M02.MT_PRESETS = MT_PRESETS;
  VAI.lab('lab-matriks-transformasi', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const opts = MT_PRESETS.map(([n], i) => `<option value="${i}">${n}</option>`).join('');
    c('preset').innerHTML = opts; c('A').innerHTML = opts; c('B').innerHTML = opts;
    c('preset').value = '2'; c('A').value = '2'; c('B').value = '5';
    const st = { mode: 'satu', M: MT_PRESETS[2][1].map((row) => row.slice()), order: 'AB', t: 1, grid: true, cube: true, basis: true };
    const matEl = r('mat');
    matEl.innerHTML = '<b></b><b>k1</b><b>k2</b><b>k3</b>' + [0, 1, 2].map((i) => `<span>${'xyz'[i]}</span>` + [0, 1, 2].map((j) => `<input type="number" step="any" min="-3" max="3" data-m="${i}${j}" aria-label="baris ${i + 1} kolom ${j + 1}">`).join('')).join('');
    const syncMat = () => matEl.querySelectorAll('input[data-m]').forEach((inp) => { if (D.activeElement !== inp) inp.value = +st.M[+inp.dataset.m[0]][+inp.dataset.m[1]].toFixed(3); });
    const v = V3.create(host, { height: 430, grid: { size: 8, div: 8 }, camera: [6, 5, 8], help: 'Seret: putar · scroll: zoom · arahkan ke titik untuk nilainya' });
    const AXC = ['#ff6552', '#3fd093', '#5b8cff'];
    const prodAB = (X, Y) => IMG.la.mul(X, Y);
    const current = () => {
      if (st.mode === 'satu') return { P: st.M, other: null };
      const A = MT_PRESETS[+c('A').value][1], B = MT_PRESETS[+c('B').value][1], AB = prodAB(A, B), BA = prodAB(B, A);
      return st.order === 'AB' ? { P: AB, other: BA, AB, BA } : { P: BA, other: AB, AB, BA };
    };
    let fitted = false;
    const CUBE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]; // kubus satuan: rusuk dari asal = e1, e2, e3
    const EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    const FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
    const build = (cur, Mt, ms) => {
      if (!v) return;
      v.clear();
      const T3 = v.THREE, tr = (p) => M3(IMG.la.mv(Mt, p)), narrow = host.clientWidth < 520;
      [[[3, 0, 0], 'x'], [[0, 3, 0], 'y'], [[0, 0, 3], 'z']].forEach(([p, n]) => { v.line([[0, 0, 0], M3(p)], { color: '--faint', opacity: 0.7 }); v.label(n, M3(mul(p, 1.08)), { cls: 'plain small' }); });
      if (st.grid) for (let k = -2; k <= 2; k++) { v.line([tr([k, -2, 0]), tr([k, 2, 0])], { color: '--cyan', opacity: k === 0 ? 0.85 : 0.4 }); v.line([tr([-2, k, 0]), tr([2, k, 0])], { color: '--cyan', opacity: k === 0 ? 0.85 : 0.4 }); }
      if (st.cube) {
        const P = CUBE.map(tr);
        EDGES.forEach(([i, j]) => v.line([P[i], P[j]], { color: '--violet', opacity: 0.95 }));
        const pos = []; FACES.forEach(([a, b, cc, d]) => { [a, b, cc, a, cc, d].forEach((k) => pos.push(...P[k])); });
        const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.Float32BufferAttribute(pos, 3)); g.computeVertexNormals();
        v.root.add(new T3.Mesh(g, v.material({ color: '--violet', opacity: 0.16, side: T3.DoubleSide, depthWrite: false })));
        if (cur.other) { const O = mixI(cur.other, st.t), Q = CUBE.map((p) => M3(IMG.la.mv(O, p))); EDGES.forEach(([i, j]) => v.line([Q[i], Q[j]], { color: '--muted', dashed: true, opacity: 0.85 })); }
      }
      if (st.basis) [0, 1, 2].forEach((j) => {
        const colv = [Mt[0][j], Mt[1][j], Mt[2][j]], L = norm(colv);
        if (L > 0.03) thickArrow(v, [0, 0, 0], M3(colv), AXC[j], { r: 0.035, head: 0.26 });
        const off = L > 1e-6 ? mul(colv, 0.38 / L) : [[0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]][j];
        v.label(narrow ? `k${j + 1}` : `kolom ${j + 1}`, M3(add(colv, off)), { cls: 'small' });
      });
      v.sphere({ r: 0.08, pos: M3(P_TEST), color: '--muted', tip: '<b>p</b> = (1, 2, 3)' });
      v.sphere({ r: 0.11, pos: M3(ms.Mp), color: '--accent', tip: `<b>Mp</b> = ${vfmt(ms.Mp, 3)}` });
      v.line([M3(P_TEST), M3(ms.Mp)], { color: '--accent', dashed: true, opacity: 0.55 });
      v.label('p', add(M3(P_TEST), [0, 0.3, 0]), { cls: 'plain small' }); v.label('Mp', add(M3(ms.Mp), [0, 0.32, 0]), { cls: 'plain small' });
      if (ms.lost) { const { p2, img } = ms.lost; v.sphere({ r: 0.09, pos: M3(p2), color: '--yellow', tip: `<b>p₂</b> = ${vfmt(p2, 3)}` }); v.line([M3(p2), M3(img)], { color: '--yellow', dashed: true, opacity: 0.8 }); v.label('p₂', add(M3(p2), [0, 0.3, 0]), { cls: 'plain small' }); }
      if (!fitted) { fitted = true; requestAnimationFrame(() => v.fit(new T3.Box3(new T3.Vector3(-1.4, -0.2, -2.1), new T3.Vector3(1.7, 3.1, 1.3)), 0.95, [0.62, 0.5, 0.9])); }
    };
    const matHTML = (M) => '<span class="m02-mono">[' + M.map((row) => row.map((x) => nf(x, 3)).join('  ')).join(' ; ') + ']</span>';
    const refresh = () => {
      st.t = +c('t').value; st.grid = c('grid').checked; st.cube = c('cube').checked; st.basis = c('basis').checked;
      const cur = current(), Mt = mixI(cur.P, st.t), ms = mstats(Mt);
      if (ms.rank < 3 && ms.nullv) { let n = ms.nullv; const mx = Math.max(...n.map(Math.abs)); n = mul(n, 1 / mx); const p2 = sub(P_TEST, mul(n, 2)); ms.lost = { p2, img: IMG.la.mv(Mt, p2), n }; }
      build(cur, Mt, ms);
      let html = stat(nf(ms.det, 3), 'det M', ms.det === 0 ? 'bad' : 'acc') + stat(String(ms.rank), 'rank', ms.rank < 3 ? 'bad' : 'good') + stat(nf(ms.vol, 3), 'volume kubus satuan (asli 1)') + stat(vfmt(ms.Mp, 3), 'Mp, p = (1, 2, 3)', 'cyan');
      if (st.mode === 'komposisi') { const e2 = [0, 1, 0]; html += stat(vfmt(IMG.la.mv(cur.AB, e2), 3), 'AB e₂') + stat(vfmt(IMG.la.mv(cur.BA, e2), 3), 'BA e₂'); }
      r('out').innerHTML = html;
      const nA = MT_PRESETS[+c('A').value][0], nB = MT_PRESETS[+c('B').value][0];
      let info = st.mode === 'satu' ? `<h4>M ${st.t < 1 ? `(t = ${nf(st.t, 2)})` : ''}</h4><p class="mb0">${matHTML(Mt)}</p>` : `<h4>Sekarang: ${st.order === 'AB' ? 'AB (B dulu, lalu A)' : 'BA (A dulu, lalu B)'} · garis putus-putus = urutan lain</h4><p class="small mb0">A = ${esc(nA)}, B = ${esc(nB)}<br>AB = ${matHTML(cur.AB)}<br>BA = ${matHTML(cur.BA)}<br>${cur.AB.every((row, i) => row.every((x, j) => Math.abs(x - cur.BA[i][j]) < 1e-12)) ? '<b>AB = BA</b> untuk pasangan ini (kebetulan; umumnya tidak).' : '<b>AB ≠ BA</b>: kubus padat dan kubus putus-putus berbeda.'}</p>`;
      if (ms.lost) info += `<p class="small mb0" style="margin-top:6px"><b>Informasi hilang (rank ${ms.rank}):</b> p = (1, 2, 3) dan p₂ = ${vfmt(ms.lost.p2, 3)} berbeda, tetapi keduanya jatuh ke ${vfmt(ms.Mp, 3)}. Dari keluaran saja tidak ada cara mengetahui asalnya.</p>`;
      if (st.t > 0 && st.t < 1) info += `<p class="small muted mb0" style="margin-top:6px">Interpolasi M(t) = (1 − t)I + tM bukan gerakan sejati: untuk rotasi, det sempat turun di tengah jalan (rotasi 90° di t = 0,5: det 0,5).</p>`;
      r('info').innerHTML = info;
      syncMat();
    };
    const schedule = VAI.rafThrottle(refresh);
    const setMode = (m) => { st.mode = m; el.querySelectorAll('[data-show]').forEach((x) => showIf(x, x.dataset.show.split(' ').includes(m))); };
    c('mode').addEventListener('change', (e) => { setMode(e.detail ? e.detail.value : c('mode').dataset.value); refresh(); });
    c('preset').addEventListener('change', () => { st.M = MT_PRESETS[+c('preset').value][1].map((row) => row.slice()); refresh(); });
    ['A', 'B'].forEach((k) => c(k).addEventListener('change', refresh));
    c('swap').addEventListener('click', () => { st.order = st.order === 'AB' ? 'BA' : 'AB'; c('swap').textContent = st.order === 'AB' ? 'Tukar urutan: AB → BA' : 'Tukar urutan: BA → AB'; refresh(); });
    c('t').addEventListener('input', schedule);
    ['grid', 'cube', 'basis'].forEach((k) => c(k).addEventListener('change', refresh));
    matEl.addEventListener('input', (e) => { const inp = e.target.closest('input[data-m]'); if (!inp) return; const x = parseFloat(inp.value); if (!Number.isFinite(x)) return; st.M[+inp.dataset.m[0]][+inp.dataset.m[1]] = clamp(x, -3, 3); schedule(); });
    matEl.addEventListener('change', syncMat);
    if (v) window.addEventListener('vai:theme', refresh);
    c('swap').textContent = 'Tukar urutan: AB → BA';
    setMode('satu'); refresh();
  });

  /* =====================================================================
     Lab 4 — Shape & Einsum Calculator (2D, kalkulator).
     ===================================================================== */
  const SE_PRESETS = [
    { name: 'proyeksi logit (B,T,d) @ (d,V)', op: '@', a: '2,5,64', b: '64,512' },
    { name: 'logit GPT-2: (1,1024,768) @ (768,50257)', op: '@', a: '1,1024,768', b: '768,50257' },
    { name: 'skor attention bhtd,bhsd->bhts', op: 'einsum', eq: 'bhtd,bhsd->bhts', a: '2,4,5,8', b: '2,4,5,8' },
    { name: 'jumlah berbobot bhts,bhsd->bhtd', op: 'einsum', eq: 'bhts,bhsd->bhtd', a: '2,4,5,5', b: '2,4,5,8' },
    { name: 'gabung head + proyeksi bhtd,hde->bte', op: 'einsum', eq: 'bhtd,hde->bte', a: '2,4,5,8', b: '4,8,32' },
    { name: 'retrieval qd,nd->qn', op: 'einsum', eq: 'qd,nd->qn', a: '3,16', b: '10,16' },
    { name: 'bias per fitur (2,5,64) + (64,)', op: '+', a: '2,5,64', b: '64' },
    { name: 'contoh NumPy (8,1,6,1) + (7,1,5)', op: '+', a: '8,1,6,1', b: '7,1,5' },
    { name: 'jebakan keepdim: (2,5,64) + (2,5)', op: '+', a: '2,5,64', b: '2,5' },
    { name: 'gagal: (2,3) + (3,2)', op: '+', a: '2,3', b: '3,2' },
    { name: 'gagal: (2,3) @ (4,3)', op: '@', a: '2,3', b: '4,3' },
    { name: 'batch dibroadcast: (4,1,2,3) @ (5,3,6)', op: '@', a: '4,1,2,3', b: '5,3,6' },
    { name: 'pecah head benar: view lalu transpose', op: 'chain', a: '2,5,64', chain: '.view(2,5,8,8).transpose(1,2)' },
    { name: 'pecah head salah: view langsung', op: 'chain', a: '2,5,64', chain: '.view(2,8,5,8)' },
    { name: 'view sesudah transpose (gagal)', op: 'chain', a: '2,5,64', chain: '.view(2,5,8,8).transpose(1,2).view(2,5,64)' },
    { name: 'gabung head: transpose lalu reshape', op: 'chain', a: '2,8,5,8', chain: '.transpose(1,2).reshape(2,5,64)' },
    { name: 'jebakan implisit: einsum ba', op: 'einsum', eq: 'ba', a: '1,3', b: '' },
    { name: 'trace: einsum ii->', op: 'einsum', eq: 'ii->', a: '2,2', b: '' },
  ];
  const opName = { '@': '@', '+': '+', einsum: 'einsum', chain: 'view/permute' };
  /** satu evaluasi lengkap (dipakai lab dan selftest) */
  const evaluate = (op, aTxt, bTxt, eq, chain) => {
    const pa = SH.parse(aTxt); if (!pa.ok) return { ok: false, input: 'A: ' + pa.err };
    if (op === 'chain') { const res = SH.chain(pa.shape, chain); return Object.assign({ op, a: pa.shape }, res); }
    const bBlank = String(bTxt || '').trim() === '';
    const pb = SH.parse(bTxt); if (!pb.ok) return { ok: false, input: 'B: ' + pb.err };
    if (op === '@') return Object.assign({ op, a: pa.shape, b: pb.shape }, SH.matmul(pa.shape, pb.shape));
    if (op === '+') { const res = SH.broadcast(pa.shape, pb.shape); return Object.assign({ op, a: pa.shape, b: pb.shape, ops: res.ok ? prod(res.shape) : 0 }, res); }
    const shapes = op === 'einsum' && bBlank ? [pa.shape] : [pa.shape, pb.shape];
    return Object.assign({ op, a: pa.shape, b: bBlank ? null : pb.shape, eq }, SH.einsum(eq, shapes));
  };
  M02.evaluate = evaluate; M02.SE_PRESETS = SE_PRESETS;
  VAI.lab('lab-shape-einsum', (el) => {
    const { c, r } = kit(el);
    c('preset').innerHTML = '<option value="">— pilih preset —</option>' + SE_PRESETS.map((p, i) => `<option value="${i}">${esc(p.name)}</option>`).join('');
    c('preset').value = '0';
    let op = '@', hidden = false, res = null;
    const setOp = (o) => { op = o; c('op').querySelectorAll('button').forEach((b) => { const on = b.dataset.value === o; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); c('op').dataset.value = o; el.querySelectorAll('[data-show]').forEach((x) => showIf(x, x.dataset.show.split(' ').includes(o))); };
    const labelCol = (T, l) => { const pal = [T.cyan, T.violet, T.green, T.yellow, T.accent, T.orange, T.red]; return pal[labIdx(l) % pal.length]; };
    const box = (ctx, T, x, y, w, h, txt, o = {}) => {
      ctx.save();
      ctx.globalAlpha = o.ghost ? 0.5 : 1; ctx.fillStyle = o.fill || T.panel2; Plot.rrect(ctx, x, y, w, h, 6); ctx.fill();
      ctx.strokeStyle = o.stroke || T.line2; ctx.lineWidth = o.lw || 1.2; if (o.dash) ctx.setLineDash([4, 3]); Plot.rrect(ctx, x + 0.5, y + 0.5, w - 1, h - 1, 6); ctx.stroke(); ctx.setLineDash([]);
      Plot.text(ctx, txt, x + w / 2, y + h / 2 + 4.5, { theme: T, size: o.size || 13, weight: 700, mono: true, align: 'center', color: o.color || T.ink });
      if (o.strike) { ctx.globalAlpha = 0.7; ctx.strokeStyle = T.red; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(x + 4, y + h - 5); ctx.lineTo(x + w - 4, y + 5); ctx.stroke(); ctx.globalAlpha = 1; }
      if (o.top) Plot.text(ctx, o.top, x + w / 2, y - 6, { theme: T, size: 12, weight: 800, mono: true, align: 'center', color: o.topColor || T.ink2 });
      ctx.restore();
    };
    const stCol = (T, s) => ({ sama: T.green, satu: T.yellow, tiada: T.muted, gagal: T.red })[s] || T.line2;
    const viz = Plot.mount(r('viz'), ({ ctx, w, h, theme: T }) => {
      if (!res) return;
      const narrow = w < 520, bw = narrow ? 50 : 62, bh = 30, gap = 8, lab = narrow ? 58 : 84, need = { v: 0 };
      if (res.input) { Plot.text(ctx, 'Masukan tidak terbaca: ' + res.input, 12, 30, { theme: T, size: 13, color: T.red }); return; }
      const rowY = (k) => 26 + k * (bh + 40);
      const drawRow = (k, name, dims, opt) => {
        const n = dims.length, totalW = n * bw + (n - 1) * gap, x1 = opt.align === 'left' ? lab + totalW : w - 14, xs = dims.map((_, i) => x1 - (n - i) * bw - (n - 1 - i) * gap);
        Plot.text(ctx, name, 8, rowY(k) + bh / 2 + 4, { theme: T, size: 12.5, weight: 700, color: T.ink2 });
        dims.forEach((d, i) => box(ctx, T, xs[i], rowY(k), bw, bh, d.txt, d.o || {}));
        return xs;
      };
      if (res.op === '+' || res.op === '@') {
        const a = res.a, b = res.b;
        if (res.op === '+') {
          const cols = res.cols || SH.broadcast(a, b).cols, n = cols.length;
          const A = cols.map((cc) => ({ txt: cc.a == null ? '·' : String(cc.a), o: cc.a == null ? { ghost: true, dash: true } : {} })), B = cols.map((cc) => ({ txt: cc.b == null ? '·' : String(cc.b), o: cc.b == null ? { ghost: true, dash: true } : {} }));
          const xs = drawRow(0, 'A', A, {}); drawRow(1, 'B', B, {});
          cols.forEach((cc, i) => { ctx.strokeStyle = stCol(T, cc.st); ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(xs[i] + bw / 2, rowY(0) + bh + 2); ctx.lineTo(xs[i] + bw / 2, rowY(1) - 2); ctx.stroke(); Plot.text(ctx, `${i - n}`, xs[i] + bw / 2, rowY(0) - 7, { theme: T, size: 10.5, mono: true, align: 'center' }); });
          const R = cols.map((cc) => ({ txt: hidden ? '?' : cc.st === 'gagal' ? '✗' : String(cc.out), o: { stroke: hidden ? T.line2 : stCol(T, cc.st), lw: 2, color: !hidden && cc.st === 'gagal' ? T.red : T.ink } }));
          drawRow(2, 'hasil', R, {});
          ctx.strokeStyle = T.line2; ctx.beginPath(); ctx.moveTo(lab - 10, rowY(2) - 14); ctx.lineTo(w - 10, rowY(2) - 14); ctx.stroke();
          need.v = rowY(3) + 8;
          const leg = [{ label: 'sama', color: T.green }, { label: 'dibroadcast dari 1', color: T.yellow }, { label: 'tidak ada (dianggap 1)', color: T.muted }, { label: 'gagal', color: T.red }];
          need.v += 16 * (Plot.legendWrap(ctx, leg, 8, need.v + 4, w - 16, T) - 1) + 16;
        } else {
          const r1 = a.length === 1, r2 = b.length === 1, A = a.map((d, i) => ({ txt: String(d), o: i === a.length - 1 ? { stroke: T.accent, lw: 2, strike: res.ok && !hidden, top: 'm' } : i === a.length - 2 ? { top: 'n' } : {} }));
          const Bd = b.map((d, i) => ({ txt: String(d), o: (r2 ? i === 0 : i === b.length - 2) ? { stroke: T.accent, lw: 2, strike: res.ok && !hidden, top: 'm' } : !r2 && i === b.length - 1 ? { top: 'p' } : {} }));
          if (r1) A.unshift({ txt: '1', o: { ghost: true, dash: true, top: 'n' } });
          if (r2) Bd.push({ txt: '1', o: { ghost: true, dash: true, top: 'p' } });
          const xa = drawRow(0, 'A', A, {}), xb = drawRow(1, 'B', Bd, {});
          const ia = xa[xa.length - 1] + bw / 2, ib = xb[xb.length - 2] + bw / 2, okIn = res.ok || res.why === 'batch';
          ctx.strokeStyle = okIn ? T.green : T.red; ctx.lineWidth = 2.5; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(ia, rowY(0) + bh + 2); ctx.lineTo(ib, rowY(1) - 2); ctx.stroke(); ctx.setLineDash([]);
          Plot.text(ctx, okIn ? 'Σ sumbu dalam' : 'sumbu dalam ≠', Math.min(ia, ib) - 10, rowY(1) - 12, { theme: T, size: 11, color: okIn ? T.green : T.red, align: 'right' });
          let R;
          if (hidden) R = [{ txt: '?', o: {} }];
          else if (res.ok) R = res.shape.length ? res.shape.map((d) => ({ txt: String(d), o: { stroke: T.green, lw: 2 } })) : [{ txt: 'skalar ()', o: { stroke: T.green, lw: 2 } }];
          else R = [{ txt: '✗', o: { stroke: T.red, lw: 2, color: T.red } }];
          drawRow(2, 'hasil', R, {});
          ctx.strokeStyle = T.line2; ctx.beginPath(); ctx.moveTo(lab - 10, rowY(2) - 14); ctx.lineTo(w - 10, rowY(2) - 14); ctx.stroke();
          need.v = rowY(3) + 4;
          const note = r1 || r2 ? 'kotak putus-putus = sumbu 1 yang ditambahkan untuk operand 1D, lalu dibuang lagi' : a.length > 2 || b.length > 2 ? 'sumbu di kiri dua sumbu terakhir = batch (dibroadcast); dua sumbu terakhir = matriks' : 'baris A × kolom B';
          need.v += wrapText(ctx, note, 8, need.v + 6, w - 16, { theme: T, size: 11 }) + 4;
        }
      } else if (res.op === 'einsum') {
        const shapes = res.b ? [res.a, res.b] : [res.a], eqL = (res.eq || '').split('->')[0].split(','), outTxt = (res.eq || '').includes('->') ? res.eq.split('->')[1] : null;
        const summed = new Set(res.summed || []);
        shapes.forEach((s, k) => {
          const labels = (eqL[k] || '').replace(/\s/g, '').replace(/\.\.\./g, '…').split('');
          const dims = s.map((d, i) => { const l = labels[i] || '?'; return { txt: String(d), o: { top: l, topColor: /[a-zA-Z]/.test(l) ? labelCol(T, l) : T.muted, stroke: /[a-zA-Z]/.test(l) ? labelCol(T, l) : T.line2, lw: 1.8, strike: !hidden && res.ok && summed.has(l) } }; });
          drawRow(k, `op ${k}`, dims, { align: 'left' });
        });
        const ko = shapes.length;
        let R;
        if (hidden) R = [{ txt: '?', o: {} }];
        else if (res.ok) { const labs = []; (res.outL || []).forEach((l) => { if (l === '...') res.ellS.forEach(() => labs.push('…')); else labs.push(l); }); R = res.shape.length ? res.shape.map((d, i) => ({ txt: String(d), o: { top: labs[i], topColor: labs[i] === '…' ? T.muted : labelCol(T, labs[i]), stroke: labs[i] === '…' ? T.line2 : labelCol(T, labs[i]), lw: 2 } })) : [{ txt: 'skalar ()', o: { stroke: T.green, lw: 2 } }]; }
        else R = [{ txt: '✗', o: { stroke: T.red, lw: 2, color: T.red } }];
        drawRow(ko, 'hasil', R, { align: 'left' });
        need.v = rowY(ko + 1) + 4;
        const sumTxt = hidden ? 'Σ: ?' : res.ok ? (res.summed.length || (res.anyEll && !res.ellOut) ? `Σ dijumlahkan: ${res.summed.join(', ')}${res.anyEll && !res.ellOut ? ' + sumbu …' : ''} (dicoret)` : 'tidak ada label yang dijumlahkan') : '';
        need.v += wrapText(ctx, sumTxt + (outTxt === null && !hidden && res.ok ? ' · mode implisit: keluaran diurutkan alfabetis' : ''), 8, need.v + 6, w - 16, { theme: T, size: 11.5, color: T.ink2 }) + 6;
      } else if (res.op === 'chain') {
        const steps = res.steps || [];
        steps.forEach((s, k) => {
          const y = 22 + k * 26;
          Plot.text(ctx, s.label, 8, y, { theme: T, size: 12.5, mono: true, weight: 700, color: T.ink2 });
          const txt = hidden && k === steps.length - 1 && k > 0 ? '→ ?' : `→ ${shp(s.shape)}${k ? (s.copied ? '  · disalin' : s.contig ? '  · contiguous' : '  · non-contiguous (view)') : ''}`;
          Plot.text(ctx, txt, narrow ? 150 : 270, y, { theme: T, size: 12.5, mono: true, color: T.ink });
        });
        let y = 22 + steps.length * 26;
        if (!res.ok) { const msg = res.parseErr ? 'tidak terbaca' : (res.at ? `.${res.at}(…) gagal` : 'gagal'); Plot.text(ctx, '✗ ' + msg, 8, y, { theme: T, size: 12.5, weight: 700, color: T.red }); y += 24; }
        if (res.ok && !hidden && res.tensor) {
          const t = res.tensor, s = t.shape, A = res.a, src = SH.values(t), tok = (v) => (A.length >= 2 ? Math.floor(v / prod(A.slice(2))) % A[1] : v % 10);
          const ncol = A.length >= 2 ? A[1] : 10, cols = Array.from({ length: Math.max(1, ncol) }, (_, i) => `hsl(${Math.round((360 * i) / Math.max(1, ncol))} 70% ${T.dark ? 62 : 42}%)`);
          let panels = [];
          if (s.length === 4) { const per = s[2] * s[3]; for (let p = 0; p < s[1]; p++) panels.push({ title: `[0, ${p}]`, rows: s[2], cols: s[3], off: p * per }); }
          else if (s.length === 3) panels = [{ title: '[0]', rows: s[1], cols: s[2], off: 0 }];
          else if (s.length === 2) panels = [{ title: '', rows: s[0], cols: s[1], off: 0 }];
          const cells = panels.reduce((q, p) => q + p.rows * p.cols, 0);
          if (panels.length && cells <= 2400) {
            Plot.text(ctx, A.length >= 2 ? (narrow ? 'Isi batch 0; warna = token asal (sumbu 1 A).' : 'Isi batch 0. Warna = indeks sumbu 1 di A (untuk (B, T, d): token asal). Panel = head, baris = posisi.') : 'Isi tensor (warna = nilai mod 10).', 8, y + 4, { theme: T, size: 11.5, color: T.ink2 });
            y += 14;
            const avail = w - 16, pw0 = Math.min(avail, Math.max(110, panels.length > 1 ? (avail - 10 * (Math.min(panels.length, narrow ? 2 : 4) - 1)) / Math.min(panels.length, narrow ? 2 : 4) : avail));
            const perRow = Math.max(1, Math.floor((avail + 10) / (pw0 + 10))), cell = Math.max(2, Math.min(14, Math.floor(pw0 / Math.max(...panels.map((p) => p.cols)))));
            panels.forEach((p, i) => {
              const px = 8 + (i % perRow) * (pw0 + 10), py = y + 14 + Math.floor(i / perRow) * (p.rows * cell + 26);
              if (p.title) Plot.text(ctx, p.title, px, py - 2, { theme: T, size: 10.5, mono: true });
              for (let rr = 0; rr < p.rows; rr++) for (let cc = 0; cc < p.cols; cc++) { const v = src[p.off + rr * p.cols + cc]; ctx.fillStyle = cols[tok(v) % cols.length]; ctx.fillRect(px + cc * cell, py + 4 + rr * cell, cell - (cell > 4 ? 1 : 0), cell - (cell > 4 ? 1 : 0)); }
            });
            const rowsP = Math.ceil(panels.length / perRow), ph = panels[0].rows * cell + 26;
            y += 14 + rowsP * ph;
          }
        }
        need.v = y + 6;
      }
      if (Math.abs(need.v - h) > 2 && need.v > 60) requestAnimationFrame(() => viz.setHeight(Math.max(120, need.v)));
    }, { height: 240 });
    const msgOf = (x) => {
      if (x.input) return `<span class="bad">Masukan tidak terbaca.</span> ${esc(x.input)}`;
      if (hidden) return 'Tebak shape hasilnya, atau apakah operasinya gagal, lalu klik <b>Lihat jawaban</b>.';
      if (x.op === 'chain' && x.parseErr) return `<span class="bad">Rantai tidak terbaca:</span> ${esc(x.parseErr)}`;
      if (x.ok) {
        let s = `<span class="ok">Cocok.</span> Hasil <code>${shp(x.shape)}</code>. `;
        if (x.op === '@') {
          const kindTxt = { dot: () => '1D @ 1D = dot product (skalar).', mv: () => '2D @ 1D = perkalian matriks–vektor.', vm: () => '1D @ 2D: angka 1 ditambahkan di depan A lalu dibuang lagi.', mm: () => '2D @ 2D = perkalian matriks biasa.', fold: () => `Satu operand ≥ 3D dan yang lain ≤ 2D: PyTorch melipat sumbu batch menjadi satu (${nint(x.P)} baris) lalu memanggil mm/mv.`, bmm: () => `Batched: sumbu batch dibroadcast menjadi ${shp(x.bc.shape)}, lalu dua sumbu terakhir dikalikan sebagai matriks.` };
          s += (kindTxt[x.kind] ? kindTxt[x.kind]() : '') + ` Sumbu dalam (${x.inner}) dimakan.`;
        }
        if (x.op === '+') s += 'Setiap pasangan sumbu (dari kanan) sama, salah satunya 1, atau salah satunya tidak ada.';
        if (x.op === 'einsum') s += `Label keluaran: <code>${(x.outL || []).join('') || '(kosong = skalar)'}</code>. ${x.summed.length ? `Label <b>${x.summed.join(', ')}</b> tidak ada di keluaran, jadi dijumlahkan.` : 'Tidak ada label yang dijumlahkan.'}`;
        if (x.op === 'chain') { const hc = SH.headCheck(x.a, x); if (hc && hc.mixed) return `<span class="bad">Shape benar, isi salah.</span> Hasil <code>${shp(x.shape)}</code> berbentuk (B, h, T, dh), tetapi baris-baris satu head berasal dari token yang salah: fitur token tercampur antar posisi, <b>tanpa error</b>. Pecah dulu menjadi (B, T, h, dh), lalu <code>transpose(1, 2)</code>.`; s += (hc ? 'Setiap baris di tiap head berisi fitur dari satu token yang benar. ' : '') + (x.contig ? 'Tensor akhir contiguous.' : 'Tensor akhir berupa view non-contiguous: <code>view</code> berikutnya bisa gagal; pakai <code>reshape</code> atau <code>.contiguous()</code>.'); }
        return s;
      }
      let why = '';
      if (x.op === '@') why = x.why === 'skalar' ? 'Tensor 0 dimensi tidak bisa dipakai dengan <code>@</code>; untuk perkalian skalar pakai <code>*</code>.' : x.why === 'batch' ? 'Sumbu batch (semua kecuali dua terakhir) tidak bisa dibroadcast.' : `Sumbu dalam tidak sama (${x.inner ? x.inner.join(' vs ') : ''}): sumbu terakhir A harus sama dengan sumbu kedua dari belakang B (atau satu-satunya sumbu B bila B 1D).${x.a && x.b && x.b.length >= 2 && x.a[x.a.length - 1] === x.b[x.b.length - 1] ? ' Mungkin maksudnya <code>B.T</code>?' : ''}`;
      if (x.op === '+') why = `Di sumbu ${minus(x.failAt - x.n)} (dihitung dari kanan) ukurannya ${x.cols[x.failAt].a} vs ${x.cols[x.failAt].b}: tidak sama dan tidak ada yang 1.`;
      if (x.op === 'einsum') { const e = x.err || ''; why = /number of subscripts/.test(e) ? 'Banyak huruf untuk satu operand harus sama dengan banyak sumbunya.' : /has size .* which does not broadcast/.test(e) ? 'Label yang sama di dua operand harus berukuran sama (atau salah satunya 1).' : /does not appear/.test(e) ? 'Setiap huruf di keluaran harus muncul di salah satu masukan.' : /more than once/.test(e) ? 'Huruf di keluaran tidak boleh berulang.' : /repeated for operand/.test(e) ? 'Huruf berulang dalam satu operand berarti diagonal: ukurannya harus sama.' : /operands were provided/.test(e) ? 'Banyak operand di persamaan (dipisah koma) harus sama dengan banyak shape yang diisi. Kosongkan B untuk satu operand.' : /invalid subscript/.test(e) ? 'Hanya huruf a–z dan A–Z (plus ... dan ->) yang boleh.' : 'Persamaan tidak sah.'; }
      if (x.op === 'chain') why = /view size is not compatible/.test(x.err) ? 'Urutan memori tensor (sesudah transpose/permute) tidak cocok dengan shape baru, jadi view tanpa salinan mustahil.' : /invalid for input of size/.test(x.err) ? 'Jumlah elemen shape baru harus sama dengan jumlah elemen tensor.' : /Dimension out of range/.test(x.err) ? 'Indeks sumbu di luar jangkauan.' : 'Operasi tidak sah untuk tensor ini.';
      const etype = x.etype || 'RuntimeError';
      return `<span class="bad">Tidak cocok.</span> ${why}<code class="err">${etype}: ${esc(x.err || '')}</code><span class="small muted">Pesan ditiru dari aturan torch 2.16.0 (dicocokkan dengan 1.275 kasus nyata).</span>`;
    };
    const compute = () => {
      res = evaluate(op, c('a').value, c('b').value, c('eq').value.trim(), c('chain').value);
      viz.redraw();
      r('msg').innerHTML = msgOf(res);
      const okS = res.ok && !hidden;
      r('out').innerHTML = stat(hidden ? '?' : res.ok ? shp(res.shape) : '✗ gagal', 'shape hasil', hidden ? '' : res.ok ? 'good' : 'bad') + stat(okS && res.ops != null ? nint(res.ops) : '—', res.op === '+' ? 'elemen hasil' : res.op === 'chain' ? 'elemen' : 'kali-tambah', 'acc') + stat(okS ? (res.op === 'einsum' ? (res.summed.join(', ') || '—') : res.op === '@' ? `${res.inner}` : '—') : '—', res.op === '@' ? 'sumbu dalam dimakan' : 'dijumlahkan') + stat(opName[op], 'operasi');
      if (res.op === 'chain' && res.ok && !hidden) r('out').innerHTML = stat(shp(res.shape), 'shape akhir', 'good') + stat(nint(prod(res.shape)), 'elemen', 'acc') + stat(res.contig ? 'ya' : 'tidak', 'contiguous?') + stat(res.steps.some((s) => s.copied) ? 'disalin' : 'berbagi memori', 'data');
    };
    const load = (p) => { setOp(p.op); c('a').value = p.a; c('b').value = p.b || ''; if (p.eq) c('eq').value = p.eq; if (p.chain) c('chain').value = p.chain; hidden = false; compute(); };
    const rnd = (k) => Math.floor(Math.random() * k);
    const pick = (arr) => arr[rnd(arr.length)];
    const randomProblem = () => {
      const sizes = [1, 2, 3, 4, 5, 8], dims = (n) => Array.from({ length: n }, () => pick(sizes));
      if (op === '@') { const m = pick([3, 4, 8, 16]), ok = Math.random() < 0.65, nb = rnd(3), bat = dims(nb); const a = bat.concat([pick([2, 5]), m]), bb = (Math.random() < 0.5 ? bat.map((x) => (Math.random() < 0.3 ? 1 : x)) : []).concat([ok ? m : m + pick([1, 2]), pick([3, 6, 7])]); c('a').value = a.join(','); c('b').value = bb.join(','); }
      else if (op === '+') { const base = dims(1 + rnd(3)), a = base.map((x) => (Math.random() < 0.3 ? 1 : x)), bb = base.slice(rnd(base.length)).map((x) => (Math.random() < 0.3 ? 1 : Math.random() < 0.15 ? x + 1 : x)); c('a').value = a.join(','); c('b').value = bb.join(','); }
      else if (op === 'einsum') { const T = pick([['bij,bjk->bik', 'bij', 'bjk'], ['bhtd,bhsd->bhts', 'bhtd', 'bhsd'], ['btd,dv->btv', 'btd', 'dv'], ['i,j->ij', 'i', 'j'], ['ij,j->i', 'ij', 'j'], ['bhts,bhsd->bhtd', 'bhts', 'bhsd'], ['ij,ij->i', 'ij', 'ij']]); const sz = {}; 'bhijkdstv'.split('').forEach((l) => (sz[l] = pick([2, 3, 4, 5, 8]))); const bad = Math.random() < 0.3; c('eq').value = T[0]; c('a').value = T[1].split('').map((l) => sz[l]).join(','); c('b').value = T[2].split('').map((l, i) => (bad && i === T[2].length - 1 ? sz[l] + 1 : sz[l])).join(','); }
      else { const h = pick([2, 4, 8]), dh = pick([2, 4, 8]), B = pick([1, 2]), T = pick([3, 5]); c('a').value = [B, T, h * dh].join(','); c('chain').value = Math.random() < 0.5 ? `.view(${B},${T},${h},${dh}).transpose(1,2)` : `.view(${B},${h},${T},${dh})`; }
      c('preset').value = ''; hidden = true; compute();
    };
    c('preset').addEventListener('change', () => { const i = c('preset').value; if (i !== '') load(SE_PRESETS[+i]); });
    c('op').addEventListener('change', (e) => { setOp(e.detail ? e.detail.value : c('op').dataset.value); c('preset').value = ''; hidden = false; compute(); });
    ['a', 'b', 'eq', 'chain'].forEach((k) => c(k).addEventListener('input', VAI.debounce(() => { c('preset').value = ''; hidden = false; compute(); }, 120)));
    c('rand').addEventListener('click', randomProblem);
    c('reveal').addEventListener('click', () => { hidden = false; compute(); });
    load(SE_PRESETS[0]);
  });

  /* =====================================================================
     Lab 5 — SVD & aproksimasi rank-k (IMG.la.svd: one-sided Jacobi).
     ===================================================================== */
  const gambarRumah = (n = 64) => Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => {
    let v = 0.15;
    if (r >= 14 && r <= 29 && Math.abs(c - 26) <= r - 14) v = 0.55;
    if (r >= 30 && r <= 55 && c >= 12 && c <= 40) v = 0.75;
    if (r >= 42 && r <= 55 && c >= 22 && c <= 29) v = 0.35;
    if ((r - 14) ** 2 + (c - 48) ** 2 <= 81) v = 0.95;
    if (r >= 56) v = 0.4;
    return v;
  }));
  const SVD_MATS = {
    rumah: { name: 'gambar rumah 64×64', img: true, k: 2, make: () => gambarRumah(64), note: 'Atap bertangga, badan, pintu, matahari, tanah: bidang-bidang datar yang berulang antar baris.' },
    rating: { name: 'rating film 6×5', img: false, k: 2, make: () => [[5, 5, 0, 0, 1], [4, 5, 1, 0, 0], [5, 4, 0, 1, 0], [0, 1, 5, 4, 4], [1, 0, 4, 5, 5], [0, 0, 5, 5, 4]], note: 'Baris = penonton, kolom = film. Tiga penonton suka genre pertama, tiga suka genre kedua: dua "selera".' },
    m23: { name: 'matriks 2×3', img: false, k: 1, make: () => [[3, 2, 2], [2, 3, -2]], note: 'Contoh hitung tangan: σ = (5, 3). Matriks kecil hampir tidak bisa dihemat.' },
    derau: { name: 'derau Gaussian 64×64', img: true, k: 8, make: () => { const g = VEC.rng(2026); return Array.from({ length: 64 }, () => Array.from({ length: 64 }, () => g.normal())); }, note: 'Angka acak N(0, 1) dari RNG kursus (seed 2026). Tanpa struktur, energi tersebar ke semua arah.' },
    catur: { name: 'papan catur 64×64', img: true, k: 1, make: () => Array.from({ length: 64 }, (_, r) => Array.from({ length: 64 }, (_, c) => ((r + c) % 2 ? -1 : 1))), note: 'Terlihat rumit, tetapi setiap baris = baris pertama × ±1: rank 1.' },
    lingkaran: { name: 'lingkaran r = 9', img: true, k: 2, make: () => Array.from({ length: 64 }, (_, r) => Array.from({ length: 64 }, (_, c) => ((r - 14) ** 2 + (c - 48) ** 2 <= 81 ? 1 : 0))), note: 'Matahari dari gambar rumah di latar nol: baris-barisnya hanya punya 7 lebar berbeda.' },
    segitiga: { name: 'segitiga bertangga', img: true, k: 4, make: () => Array.from({ length: 64 }, (_, r) => Array.from({ length: 64 }, (_, c) => (r >= 14 && r <= 29 && Math.abs(c - 26) <= r - 14 ? 1 : 0))), note: 'Atap dari gambar rumah: setiap baris punya lebar berbeda, jadi rank 16.' },
  };
  const svdCache = {};
  const svdOf = (key) => {
    if (svdCache[key]) return svdCache[key];
    const A = SVD_MATS[key].make(), sv = IMG.la.svd(A), m = A.length, n = A[0].length, tot = sv.S.reduce((s, x) => s + x * x, 0);
    const rank = sv.S[0] > 0 ? sv.S.filter((s) => s > 1e-9 * sv.S[0]).length : 0;
    return (svdCache[key] = { A, U: sv.U, S: sv.S, V: sv.V, m, n, tot, normF: Math.sqrt(tot), rank });
  };
  const lowrank = (key, k) => {
    const s = svdOf(key), Ak = IMG.la.lowRank(s, k);
    let e2 = 0; for (let i = 0; i < s.m; i++) for (let j = 0; j < s.n; j++) { const d = s.A[i][j] - Ak[i][j]; e2 += d * d; }
    const tail = s.S.slice(k).reduce((q, x) => q + x * x, 0);
    return { Ak, errDirect: Math.sqrt(e2), errFormula: Math.sqrt(Math.max(0, tail)), energy: 1 - tail / s.tot, stored: k * (s.m + s.n), full: s.m * s.n };
  };
  M02.svdOf = svdOf; M02.lowrank = lowrank; M02.gambarRumah = gambarRumah;
  VAI.lab('lab-svd-lowrank', (el) => {
    const { c, r } = kit(el);
    let st = null;
    const sv = Plot.mount(r('sv'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const s = svdOf(st.key), nS = s.S.length, a = Plot.area(w, h, { l: 46, r: 44, t: 26, b: 36 }), lg = st.log;
      const pos = s.S.filter((x) => x > 1e-12), ymin = lg ? Math.max(1e-3, Math.min(...pos) * 0.6) : 0, ymax = s.S[0] * 1.08;
      const { sy } = Plot.axes(ctx, a, { x: [0.5, nS + 0.5], y: [lg ? ymin : 0, ymax], ylog: lg, xticks: nS <= 8 ? s.S.map((_, i) => i + 1) : undefined, theme: T, xlabel: 'indeks i', ylabel: 'σᵢ' });
      const bw = a.w / nS;
      s.S.forEach((x, i) => { const y = sy(Math.max(lg ? ymin : 0, x)), y0 = sy(lg ? ymin : 0); ctx.fillStyle = i < st.k ? T.accent : T.muted; ctx.globalAlpha = i < st.k ? 0.95 : 0.5; ctx.fillRect(a.x0 + i * bw + bw * 0.12, Math.min(y, y0), Math.max(1, bw * 0.76), Math.abs(y0 - y)); });
      ctx.globalAlpha = 1;
      let cum = 0; const ce = s.S.map((x) => (cum += x * x) / s.tot), ey = (e) => a.y1 - e * a.h;
      ctx.strokeStyle = T.cyan; ctx.lineWidth = 1.8; ctx.beginPath(); ce.forEach((e, i) => { const x = a.x0 + (i + 0.5) * bw; i ? ctx.lineTo(x, ey(e)) : ctx.moveTo(x, ey(e)); }); ctx.stroke();
      [0, 0.5, 1].forEach((e) => Plot.text(ctx, `${Math.round(e * 100)}%`, a.x1 + 6, ey(e) + 4, { theme: T, size: 10.5, mono: true, color: T.cyan }));
      const ek = st.k > 0 ? ce[st.k - 1] : 0; Plot.dot(ctx, a.x0 + (st.k - 0.5) * bw, ey(ek), 4, T.cyan);
      Plot.legend(ctx, [{ label: `σ₁…σₖ (k = ${st.k})`, color: T.accent, mark: 'box' }, { label: 'energi kumulatif', color: T.cyan }], a.x0 + 4, 16, T);
    }, { height: 210 });
    const drawImg = (ctx, M, x, y, wpx, hpx, vmin, vmax, cmap) => {
      const R = M.length, C = M[0].length, off = D.createElement('canvas'); off.width = C; off.height = R;
      const g = off.getContext('2d'), id = g.createImageData(C, R), lut = Plot.lut(cmap), span = vmax - vmin || 1;
      for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) { const u = clamp(Math.round(((M[i][j] - vmin) / span) * 255), 0, 255), q = (i * C + j) * 4; id.data[q] = lut[u * 3]; id.data[q + 1] = lut[u * 3 + 1]; id.data[q + 2] = lut[u * 3 + 2]; id.data[q + 3] = 255; }
      g.putImageData(id, 0, 0); ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(off, x, y, wpx, hpx); ctx.restore();
    };
    const maps = Plot.mount(r('maps'), ({ ctx, w, h, theme: T }) => {
      if (!st) return;
      const s = svdOf(st.key), L = st.L, info = SVD_MATS[st.key], np = st.res ? 3 : 2, gap = 12, pw = (w - 16 - gap * (np - 1)) / np;
      let lo = Infinity, hi = -Infinity; s.A.forEach((row) => row.forEach((v) => { if (v < lo) lo = v; if (v > hi) hi = v; }));
      const R = s.A.map((row, i) => row.map((v, j) => v - L.Ak[i][j])), rm = (hi - lo) / 2 || 1;
      const titles = ['asli A', `rank-${st.k} (Aₖ)`, 'residu A − Aₖ'];
      const ar = s.m / s.n, ph = Math.min(pw * ar, info.img ? pw : 200), top = 22;
      [s.A, L.Ak, R].slice(0, np).forEach((M, k) => {
        const x = 8 + k * (pw + gap);
        Plot.text(ctx, titles[k], x + pw / 2, 15, { theme: T, size: 12, weight: 650, color: T.ink2, align: 'center' });
        const isRes = k === 2;
        if (info.img) { const sz = Math.min(pw, ph); drawImg(ctx, M, x + (pw - sz) / 2, top, sz, sz, isRes ? -rm : lo, isRes ? rm : hi, isRes ? 'diverge' : 'gray'); }
        else Plot.matrix(ctx, { x0: x, y0: top, x1: x + pw, y1: top + ph }, M, { cmap: isRes ? 'diverge' : 'viridis', vmin: isRes ? -rm : lo, vmax: isRes ? rm : hi, values: true, digits: 1, theme: T });
      });
      const capY = top + (info.img ? Math.min(pw, ph) : ph) + 16;
      const need = capY + (st.res ? wrapText(ctx, 'residu A − Aₖ: merah = rekonstruksi terlalu kecil, biru = terlalu besar, terang = tepat', 8, capY, w - 16, { theme: T, size: 11 }) : 0) + 4;
      if (Math.abs(need - h) > 2) requestAnimationFrame(() => maps.setHeight(need));
    }, { height: 240 });
    const read = () => {
      const s = svdOf(st.key), L = st.L;
      r('out').innerHTML = stat(nfx(100 * L.energy, 2) + '%', `energi ditangkap (k = ${st.k})`, 'acc') + stat(nfx(L.errDirect, 6), 'error langsung ‖A − Aₖ‖ (Frobenius)') + stat(nfx(L.errFormula, 6), 'error rumus √(Σ σᵢ², i &gt; k)', 'cyan') + stat(nfx(100 * L.errDirect / s.normF, 2) + '%', 'error relatif') + stat(`${nint(L.stored)} / ${nint(L.full)}`, `angka disimpan k(m+n) / mn (${nf(100 * L.stored / L.full, 1)}%)`) + stat(String(s.rank), 'rank');
      r('info').innerHTML = `<h4>${esc(SVD_MATS[st.key].name)}</h4><p class="small mb0">${SVD_MATS[st.key].note}</p><p class="small mb0" style="margin-top:6px">σ₁…σ₅ = ${s.S.slice(0, 5).map((x) => nf(x, 3)).join('; ')}<br>norma Frobenius ‖A‖ = ${nf(s.normF, 4)}</p>`;
    };
    const compute = (resetK) => {
      const key = c('mat').value, s = svdOf(key), kEl = c('k'), kmax = Math.min(s.m, s.n);
      if (+kEl.max !== kmax) kEl.max = String(kmax);
      if (resetK) kEl.value = String(SVD_MATS[key].k);
      if (+kEl.value > kmax) kEl.value = String(kmax);
      VAI.refreshControls(el);
      st = { key, k: +kEl.value, log: c('log').checked, res: c('res').checked };
      st.L = lowrank(key, st.k);
      sv.redraw(); maps.redraw(); read();
    };
    c('mat').addEventListener('change', () => compute(true));
    c('k').addEventListener('input', VAI.debounce(() => compute(false), 16));
    c('log').addEventListener('change', () => compute(false));
    c('res').addEventListener('change', () => compute(false));
    compute(true);
  });

  /* =====================================================================
     Lab 6 — Hampir ortogonal di dimensi tinggi (simulasi bertahap per frame, bisa dibatalkan).
     ===================================================================== */
  const D_LIST = [2, 3, 5, 10, 20, 50, 100, 200, 500, 768, 1000, 2048, 4096], PMAX = 50000, BUDGET = 4e6;
  const logKd = (d) => lgamma(d / 2) - 0.5 * Math.log(Math.PI) - lgamma((d - 1) / 2);
  M02.Kd = (d) => Math.exp(logKd(d));
  /** generator bertahap: vektor i = 0..N−1, komponen j = 0..d−1, x[i][j] = rng.normal() (urutan paritas Python). */
  const simJob = (seed, N, d, thr) => {
    const g = VEC.rng(seed), X = new Float64Array(N * d), nrm = new Float64Array(N), all = (N * (N - 1)) / 2 <= PMAX, P = all ? (N * (N - 1)) / 2 : PMAX;
    const cosv = new Float64Array(P); let gi = 0, pi = 0, pa = 0, pb = 1; const pg = VEC.rng((seed * 9973 + 17) >>> 0);
    return {
      N, d, P, all, X, nrm, cosv,
      step(budget) { // budget = kira-kira kali-tambah per panggilan; true bila selesai
        let work = 0;
        while (gi < N && work < budget) { const o = gi * d; let s = 0; for (let j = 0; j < d; j++) { const v = g.normal(); X[o + j] = v; s += v * v; } nrm[gi] = Math.sqrt(s); const inv = nrm[gi] > 0 ? 1 / nrm[gi] : 0; for (let j = 0; j < d; j++) X[o + j] *= inv; gi++; work += 3 * d; }
        if (gi < N) return false;
        while (pi < P && work < budget) {
          let i, j;
          if (all) { i = pa; j = pb; pb++; if (pb >= N) { pa++; pb = pa + 1; } } else { i = Math.floor(pg.uniform() * N); j = Math.floor(pg.uniform() * (N - 1)); if (j >= i) j++; }
          const oi = i * d, oj = j * d; let s = 0; for (let k = 0; k < d; k++) s += X[oi + k] * X[oj + k]; cosv[pi++] = s; work += d;
        }
        return pi >= P;
      },
      progress() { return (gi * 3 * d + pi * d) / (N * 3 * d + P * d); },
    };
  };
  const summarize = (job, thr) => {
    const cs = job.cosv, P = cs.length; let m = 0, mx = 0, under = 0; for (let i = 0; i < P; i++) { m += cs[i]; const a = Math.abs(cs[i]); if (a > mx) mx = a; if (a < thr) under++; }
    m /= P || 1; let v = 0; for (let i = 0; i < P; i++) v += (cs[i] - m) ** 2; v /= P || 1;
    let nm = 0; for (let i = 0; i < job.N; i++) nm += job.nrm[i]; nm /= job.N; let ns = 0; for (let i = 0; i < job.N; i++) ns += (job.nrm[i] - nm) ** 2; ns = Math.sqrt(ns / job.N);
    return { mean: m, sd: Math.sqrt(v), maxAbs: mx, minAng: (Math.acos(Math.min(1, mx)) * 180) / Math.PI, under, frac: under / (P || 1), normMean: nm, normSd: ns };
  };
  M02.simulate = (seed, N, d) => { const job = simJob(seed, N, d, 0.1); while (!job.step(1e9)); const s = summarize(job, 0.1); const g = VEC.rng(seed), first = [g.normal(), g.normal(), g.normal()]; return Object.assign(s, { first, norm0: job.nrm[0], cos01: job.cosv[0], P: job.P }); };
  const PY_TABLE = [[2, '0,707285', '0,707107', '6,38 %', '1,000000', '0,00°', '1,2605', '0,6547', '158,53'], [3, '0,577158', '0,577350', '10,02 %', '0,999999', '0,06°', '1,5888', '0,6795', '23,43'], [10, '0,316230', '0,316228', '23,01 %', '0,974928', '12,86°', '3,0853', '0,6994', '5,14'], [100, '0,099988', '0,100000', '68,02 %', '0,494912', '60,34°', '9,9402', '0,7114', '1,54'], [768, '0,036102', '0,036084', '99,46 %', '0,180186', '79,62°', '27,6834', '0,7064', '1,16'], [4096, '0,015631', '0,015625', '100,00 %', '0,077872', '85,53°', '64,0032', '0,6912', '1,08']];
  VAI.lab('lab-dimensi-tinggi', (el) => {
    const { c, r } = kit(el);
    let job = null, sum = null, token = 0, cur = null;
    const tab = r('table');
    tab.innerHTML = `<h4>Hasil Python: N = 2.000, semua 1.999.000 pasangan (code/vektor_dasar.py)</h4><div class="table-wrap"><table><thead><tr><th>d</th><th>sd cos</th><th>1/√d</th><th>|cos| &lt; 0,1</th><th>maks |cos|</th><th>sudut min</th><th>norma rata</th><th>sd norma</th><th>jarak maks/min</th></tr></thead><tbody>${PY_TABLE.map((row) => `<tr>${row.map((x, i) => `<td>${i === 0 ? nint(x) : x}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p class="small muted mb0">NumPy default_rng(20261224 + d), berbeda dari RNG lab; angka lab untuk N dan seed lain akan sedikit berbeda.</p>`;
    const cosP = Plot.mount(r('cos'), ({ ctx, w, h, theme: T }) => {
      if (!cur) { Plot.text(ctx, 'menghitung…', 12, 24, { theme: T, size: 13 }); return; }
      const { d, zoom, thr } = cur, sdT = 1 / Math.sqrt(d), xr = zoom ? [-Math.min(1, 5 * sdT), Math.min(1, 5 * sdT)] : [-1, 1];
      const leg = [{ label: 'terukur', color: T.violet, mark: 'box' }, { label: 'teori f(c)', color: T.accent }, { label: '±1/√d', color: T.yellow, dash: [4, 4] }, { label: `|cos| < ${nf(thr, 2)}`, color: T.green, mark: 'box' }], lrows = Plot.legendRows(ctx, leg, w - 64, T).length;
      const a = Plot.area(w, h, { l: 44, r: 12, t: 14 + 16 * lrows + 6, b: 38 });
      if (!sum) { Plot.text(ctx, `menghitung… ${Math.round(100 * (job ? job.progress() : 0))}%`, a.x0, a.y0 + 20, { theme: T, size: 13, color: T.ink2 }); return; }
      const bins = 60, hist = Plot.histogram(job.cosv, { bins, range: xr }), fx = (cc) => Math.exp(logKd(d) + ((d - 3) / 2) * Math.log(Math.max(1e-300, 1 - cc * cc)));
      const curve = []; for (let i = 0; i <= 240; i++) { const x = xr[0] + ((xr[1] - xr[0]) * i) / 240; curve.push([x, Math.abs(x) >= 1 ? NaN : fx(x)]); }
      const cmax = Math.max(...curve.filter((p) => Number.isFinite(p[1])).map((p) => p[1]));
      const ymax = Math.max(hist.max, d <= 2 ? Math.min(cmax, hist.max * 1.6) : cmax) * 1.12;
      const { sx, sy } = Plot.axes(ctx, a, { x: xr, y: [0, ymax], theme: T, xlabel: 'cos antar pasangan', ylabel: 'densitas' });
      ctx.fillStyle = T.green; ctx.globalAlpha = 0.1; ctx.fillRect(sx(Math.max(xr[0], -thr)), a.y0, sx(Math.min(xr[1], thr)) - sx(Math.max(xr[0], -thr)), a.h); ctx.globalAlpha = 1;
      const bw = (sx(xr[1]) - sx(xr[0])) / bins; ctx.fillStyle = T.violet; ctx.globalAlpha = 0.75; hist.y.forEach((v, i) => { const x = sx(hist.x[i]) - bw / 2, y = sy(Math.min(v, ymax)); ctx.fillRect(x + 0.5, y, Math.max(1, bw - 1), a.y1 - y); }); ctx.globalAlpha = 1;
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip(); Plot.line(ctx, curve.map((p) => p[0]), curve.map((p) => (Number.isFinite(p[1]) ? Math.min(p[1], ymax * 1.5) : null)), sx, sy, { color: T.accent, width: 2 }); ctx.restore();
      [-sdT, sdT].forEach((x) => { if (x > xr[0] && x < xr[1]) Plot.vline(ctx, a, sx(x), T.yellow, [4, 4]); });
      Plot.legendWrap(ctx, leg, a.x0 + 4, 16, a.w - 8, T);
    }, { height: 250 });
    const normP = Plot.mount(r('norm'), ({ ctx, w, h, theme: T }) => {
      if (!cur || !sum) return;
      const d = cur.d, sq = Math.sqrt(d), xr = [0, sq + 4.5], leg = [{ label: 'norma terukur', color: T.cyan, mark: 'box' }, { label: '√d', color: T.accent, dash: [5, 4] }, { label: 'rata-rata ± 0,707', color: T.yellow, mark: 'box' }], lrows = Plot.legendRows(ctx, leg, w - 64, T).length, a = Plot.area(w, h, { l: 44, r: 12, t: 12 + 16 * lrows + 6, b: 38 });
      const hist = Plot.histogram(job.nrm, { bins: 60, range: xr });
      const { sx, sy } = Plot.axes(ctx, a, { x: xr, y: [0, hist.max * 1.15], theme: T, xlabel: 'norma ‖x‖', ylabel: 'densitas' });
      ctx.fillStyle = T.yellow; ctx.globalAlpha = 0.12; ctx.fillRect(sx(sum.normMean - 0.707), a.y0, sx(sum.normMean + 0.707) - sx(sum.normMean - 0.707), a.h); ctx.globalAlpha = 1;
      const bw = (sx(xr[1]) - sx(xr[0])) / 60; ctx.fillStyle = T.cyan; ctx.globalAlpha = 0.8; hist.y.forEach((v, i) => { const x = sx(hist.x[i]) - bw / 2, y = sy(v); ctx.fillRect(x + 0.5, y, Math.max(1, bw - 1), a.y1 - y); }); ctx.globalAlpha = 1;
      Plot.vline(ctx, a, sx(sq), T.accent, [5, 4]);
      Plot.legendWrap(ctx, leg, a.x0 + 4, 14, a.w - 8, T);
    }, { height: 200 });
    const read = () => {
      if (!sum) { r('out').innerHTML = stat('…', 'menghitung'); return; }
      const d = cur.d, sdT = 1 / Math.sqrt(d);
      r('out').innerHTML = stat(`${nint(job.N)} × ${nint(d)}`, 'N vektor × d dimensi', 'acc') + stat(`${nf(sum.maxAbs, 3)} (≥ ${nf(sum.minAng, 1)}°)`, `maks |cos| (sudut min) · ${job.all ? 'semua' : nint(job.P) + ' sampel'} pasangan`) + stat(`${nf(sum.sd, 4)} / ${nf(sdT, 4)}`, `sd cos terukur / 1/√d (rasio ${nf(sum.sd / sdT, 3)})`, 'cyan') + stat(`${nf(100 * sum.frac, 2)}%`, `pasangan |cos| < ${nf(cur.thr, 2)} (${nint(sum.under)})`) + stat(`${nf(sum.normMean, 2)} ± ${nf(sum.normSd, 3)}`, `norma (√d = ${nf(Math.sqrt(d), 2)})`);
    };
    const run = () => {
      const d = D_LIST[+c('di').value], Nel = c('N'), nmax = Math.min(2000, Math.floor(BUDGET / d / 10) * 10);
      if (+Nel.max !== nmax) { Nel.max = String(nmax); if (+Nel.value > nmax) Nel.value = String(nmax); VAI.refreshControls(el); }
      r('dout').textContent = nint(d);
      const N = +Nel.value, seed = +c('seed').value, thr = +c('thr').value, zoom = c('zoom').checked;
      if (cur && job && sum && cur.d === d && cur.N === N && cur.seed === seed) { cur.thr = thr; cur.zoom = zoom; sum = summarize(job, thr); cosP.redraw(); normP.redraw(); read(); return; }
      const my = ++token; cur = { d, N, seed, thr, zoom }; sum = null; job = simJob(seed, N, d, thr); read(); cosP.redraw();
      const tick = () => { if (my !== token) return; const done = job.step(6e6); if (done) { sum = summarize(job, cur.thr); cosP.redraw(); normP.redraw(); read(); } else { cosP.redraw(); requestAnimationFrame(tick); } };
      requestAnimationFrame(tick);
    };
    el.addEventListener('input', VAI.debounce(run, 60));
    c('zoom').addEventListener('change', run);
    c('tab').addEventListener('click', () => { const on = tab.style.display === 'none'; showIf(tab, on); c('tab').textContent = on ? 'Sembunyikan tabel Python' : 'Tabel Python (N = 2.000)'; });
    run();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari research/R02 §7 dan code/vektor_dasar.py (Python), bukan dari kode lab.
     ===================================================================== */
  M02.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    // lab-vektor-3d
    const a = [1, 2, 2], s0 = vstats(a, [2, -1, 2]);
    row('lab-vektor-3d', 'default: a·b', s0.dot, 4, 1e-12); row('lab-vektor-3d', 'default: cos', s0.cos, 0.444444, 1e-6); row('lab-vektor-3d', 'default: sudut (°)', s0.ang, 63.6122, 1e-4);
    row('lab-vektor-3d', 'default: proj x', s0.proj[0], 0.888889, 1e-6); row('lab-vektor-3d', 'default: |a+b|', norm(s0.sum), 5.09902, 1e-5);
    row('lab-vektor-3d', 'searah pendek: dot', vstats(a, [0.5, 1, 1]).dot, 4.5, 1e-12); row('lab-vektor-3d', 'miring panjang: dot', vstats(a, [6, -3, 6]).dot, 12, 1e-12);
    row('lab-vektor-3d', 'sumbu x: sudut (°)', vstats(a, [1, 0, 0]).ang, 70.528779, 1e-6); row('lab-vektor-3d', 'tegak lurus: |a+b|', norm(vstats(a, [2, 1, -2]).sum), 4.242641, 1e-6);
    // lab-dot-cosine
    const r1 = ranks(1, false), r2 = ranks(2, false), r5 = ranks(5, false), rn = ranks(1, true);
    row('lab-dot-cosine', 's = 1: peringkat dot', r1.dot.join(''), 'BDCHAFEG'); row('lab-dot-cosine', 's = 1: peringkat cosine', r1.cos.join(''), 'ABCDHFEG'); row('lab-dot-cosine', 's = 1: peringkat Euclid', r1.euc.join(''), 'CAHFDBEG');
    row('lab-dot-cosine', 's = 2: peringkat Euclid', r2.euc.join(''), 'ACHFDBEG'); row('lab-dot-cosine', 's = 5: peringkat dot', r5.dot.join(''), 'ABDCHFEG'); row('lab-dot-cosine', 's = 5: Euclid A', r5.rows[0].euc, 4.743416, 1e-6);
    row('lab-dot-cosine', 'normalisasi: Euclid sama dengan cosine', rn.euc.join('') + '|' + rn.dot.join(''), 'ABCDHFEG|ABCDHFEG'); row('lab-dot-cosine', 'normalisasi: Euclid B', rn.rows[1].euc, 0.073024, 1e-6);
    // lab-matriks-transformasi
    const pre = (name) => MT_PRESETS.find((p) => p[0] === name)[1];
    const r45 = mstats(pre('rotasi z 45°')), rp = mstats(pre('proyeksi bidang x+y+z=0')), r1m = mstats(pre('rank-1 ke garis'));
    row('lab-matriks-transformasi', 'rotasi z 45°: (Mp)x', r45.Mp[0], -0.707107, 1e-6); row('lab-matriks-transformasi', 'rotasi z 45°: (Mp)y', r45.Mp[1], 2.12132, 1e-5); row('lab-matriks-transformasi', 'refleksi z: det', mstats(pre('refleksi z')).det, -1, 1e-12);
    row('lab-matriks-transformasi', 'proyeksi bidang: rank', rp.rank, 2, 0); row('lab-matriks-transformasi', 'proyeksi bidang: Mp = (−1, 0, 1)', rp.Mp[0] + 10 * rp.Mp[2], 9, 1e-9); row('lab-matriks-transformasi', 'rank-1: rank', r1m.rank, 1, 0);
    const A90 = pre('rotasi z 90°'), Bg = pre('geser xy'), AB = IMG.la.mul(A90, Bg), BA = IMG.la.mul(Bg, A90);
    row('lab-matriks-transformasi', 'AB e2 = (−1, 1, 0)', IMG.la.mv(AB, [0, 1, 0]).join(), '-1,1,0'); row('lab-matriks-transformasi', 'BA e2 = (−1, 0, 0)', IMG.la.mv(BA, [0, 1, 0]).join(), '-1,0,0');
    row('lab-matriks-transformasi', 'interpolasi rotasi 90°, t = 0,5: det', mstats(mixI(A90, 0.5)).det, 0.5, 1e-12);
    // lab-shape-einsum
    const ev = (p) => evaluate(p.op, p.a, p.b, p.eq, p.chain), S = (x) => (x.ok ? x.shape.join(',') : 'ERR:' + x.err);
    row('lab-shape-einsum', '(2,5,64) @ (64,512)', S(ev({ op: '@', a: '2,5,64', b: '64,512' })), '2,5,512'); row('lab-shape-einsum', '(2,5,64) @ (64,512): kali-tambah', ev({ op: '@', a: '2,5,64', b: '64,512' }).ops, 327680, 0);
    row('lab-shape-einsum', '(4,1,2,3) @ (5,3,6)', S(ev({ op: '@', a: '4,1,2,3', b: '5,3,6' })), '4,5,2,6'); row('lab-shape-einsum', '(10,3,4) @ (4,)', S(ev({ op: '@', a: '10,3,4', b: '4' })), '10,3');
    row('lab-shape-einsum', '(2,3) @ (4,3) pesan torch', S(ev({ op: '@', a: '2,3', b: '4,3' })), 'ERR:mm: mat1 and mat2 shapes cannot be multiplied (2x3 and 4x3)');
    row('lab-shape-einsum', '(8,1,6,1) + (7,1,5)', S(ev({ op: '+', a: '8,1,6,1', b: '7,1,5' })), '8,7,6,5'); row('lab-shape-einsum', '(2,3) + (3,2) pesan torch', S(ev({ op: '+', a: '2,3', b: '3,2' })), 'ERR:The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 1');
    const e1 = ev({ op: 'einsum', eq: 'bhtd,bhsd->bhts', a: '2,4,5,8', b: '2,4,5,8' }), e2 = ev({ op: 'einsum', eq: 'bhtd,hde->bte', a: '2,4,5,8', b: '4,8,32' });
    row('lab-shape-einsum', 'bhtd,bhsd->bhts: shape', S(e1), '2,4,5,5'); row('lab-shape-einsum', 'bhtd,bhsd->bhts: kali-tambah', e1.ops, 1600, 0); row('lab-shape-einsum', 'bhtd,hde->bte: dijumlah h, d', e2.summed.join(','), 'd,h'); row('lab-shape-einsum', 'bhtd,hde->bte: kali-tambah', e2.ops, 10240, 0);
    row('lab-shape-einsum', "ij,jk->ik (2,3),(4,5) pesan torch", S(ev({ op: 'einsum', eq: 'ij,jk->ik', a: '2,3', b: '4,5' })), 'ERR:einsum(): subscript j has size 4 for operand 1 which does not broadcast with previously seen size 3');
    row('lab-shape-einsum', "einsum 'ba' (1,3) = transpose", S(ev({ op: 'einsum', eq: 'ba', a: '1,3', b: '' })), '3,1');
    const good = ev({ op: 'chain', a: '1,3,4', chain: '.view(1,3,2,2).transpose(1,2)' }), badc = ev({ op: 'chain', a: '1,3,4', chain: '.view(1,2,3,2)' });
    row('lab-shape-einsum', 'pecah head benar: head 0 = [0,1,4,5,8,9]', Array.from(SH.values(good.tensor)).slice(0, 6).join(','), '0,1,4,5,8,9'); row('lab-shape-einsum', 'pecah head salah: head 0 = [0..5]', Array.from(SH.values(badc.tensor)).slice(0, 6).join(','), '0,1,2,3,4,5');
    row('lab-shape-einsum', 'view sesudah transpose: pesan torch', S(ev({ op: 'chain', a: '1,3,4', chain: '.transpose(1,2).view(1,12)' })).slice(0, 42), 'ERR:view size is not compatible with input');
    // lab-svd-lowrank
    const m23 = svdOf('m23'), L23 = lowrank('m23', 1), rat = svdOf('rating'), rum = svdOf('rumah'), L8 = lowrank('rumah', 8);
    row('lab-svd-lowrank', '2×3: σ1', m23.S[0], 5, 1e-6); row('lab-svd-lowrank', '2×3: σ2', m23.S[1], 3, 1e-6); row('lab-svd-lowrank', '2×3: error k = 1', L23.errDirect, 3, 1e-6); row('lab-svd-lowrank', '2×3: energi k = 1', L23.energy, 0.735294, 1e-6);
    row('lab-svd-lowrank', 'rating: σ3', rat.S[2], 2.068133, 1e-4); row('lab-svd-lowrank', 'rating: error k = 2', lowrank('rating', 2).errDirect, 2.401394, 1e-4); row('lab-svd-lowrank', 'rating: rank', rat.rank, 4, 0);
    row('lab-svd-lowrank', 'rumah: piksel (14,48)', rum.A[14][48], 0.95, 1e-12); row('lab-svd-lowrank', 'rumah: jumlah piksel', rum.A.flat().reduce((p, x) => p + x, 0), 1454.8, 1e-6); row('lab-svd-lowrank', 'rumah: ‖A‖_F', rum.normF, 28.544001, 1e-5);
    row('lab-svd-lowrank', 'rumah: rank', rum.rank, 24, 0); row('lab-svd-lowrank', 'rumah: σ1', rum.S[0], 24.723485, 1e-4); row('lab-svd-lowrank', 'rumah: error k = 8 (langsung)', L8.errDirect, 2.236569, 1e-4); row('lab-svd-lowrank', 'rumah: energi k = 8', L8.energy, 0.99386, 1e-5);
    row('lab-svd-lowrank', 'derau Gauss: σ1 (Python Rng(2026))', svdOf('derau').S[0], 15.405774, 1e-4); row('lab-svd-lowrank', 'lingkaran: rank', svdOf('lingkaran').rank, 7, 0); row('lab-svd-lowrank', 'segitiga: rank', svdOf('segitiga').rank, 16, 0);
    // lab-dimensi-tinggi (paritas RNG JS ↔ Python vai_rng)
    const g = VEC.rng(42), n6 = [g.normal(), g.normal(), g.normal(), g.normal(), g.normal(), g.normal()];
    row('lab-dimensi-tinggi', 'seed 42: normal ke-1', n6[0], -0.956162229384149, 1e-12); row('lab-dimensi-tinggi', 'seed 42: normal ke-5', n6[4], -1.8416271847835968, 1e-12);
    const u3 = VEC.rng(42); row('lab-dimensi-tinggi', 'seed 42: uniform ke-3', (u3.uniform(), u3.uniform(), u3.uniform()), 0.8524657934904099, 1e-12);
    const s1 = M02.simulate(42, 50, 3), s2 = M02.simulate(42, 50, 768), s3 = M02.simulate(7, 100, 100), s4 = M02.simulate(2026, 20, 4096);
    row('lab-dimensi-tinggi', '42/50/3: norma x0', s1.norm0, 1.045236197, 1e-8); row('lab-dimensi-tinggi', '42/50/3: cos(x0, x1)', s1.cos01, -0.017501153, 1e-8); row('lab-dimensi-tinggi', '42/50/3: sd cos', s1.sd, 0.570494337, 1e-8); row('lab-dimensi-tinggi', '42/50/3: maks |cos|', s1.maxAbs, 0.999536903, 1e-8);
    row('lab-dimensi-tinggi', '42/50/768: sd cos', s2.sd, 0.035523406, 1e-8); row('lab-dimensi-tinggi', '42/50/768: maks |cos|', s2.maxAbs, 0.120496404, 1e-8); row('lab-dimensi-tinggi', '42/50/768: rata-rata norma', s2.normMean, 27.758315509, 1e-8);
    row('lab-dimensi-tinggi', '7/100/100: cos(x0, x1)', s3.cos01, -0.09939955, 1e-8); row('lab-dimensi-tinggi', '7/100/100: sd cos', s3.sd, 0.099724564, 1e-8); row('lab-dimensi-tinggi', '2026/20/4096: maks |cos|', s4.maxAbs, 0.046470221, 1e-8); row('lab-dimensi-tinggi', '2026/20/4096: norma x0', s4.norm0, 64.261872804, 1e-8);
    row('lab-dimensi-tinggi', 'K_3', M02.Kd(3), 0.5, 1e-9); row('lab-dimensi-tinggi', 'K_100', M02.Kd(100), 3.959415, 1e-6); row('lab-dimensi-tinggi', 'K_768', M02.Kd(768), 11.045012, 1e-6); row('lab-dimensi-tinggi', 'K_4096', M02.Kd(4096), 25.527631, 1e-6);
    return out;
  };
})();
