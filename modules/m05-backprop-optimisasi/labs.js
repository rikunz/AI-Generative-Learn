/* =========================================================================
   M05 · Backpropagation, Autograd & Optimisasi — lab interaktif
   Semua angka dihitung di browser dalam float64 (Number/Float64Array), kecuali lab-overfit yang memakai NN.mlp
   (Float32, training live). RNG: NN.rng (mulberry32 + Box–Muller dengan spare, identik IMG.rng dan llm_mini.rng).
   Vektor uji: research/R05-backprop-optimisasi.md §7 dan sidecar JSON.
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m05 = VAI.m05 || {});
  const core = (M.core = {});

  /* ---------------- format angka gaya Indonesia ---------------- */
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const minus = (s) => String(s).replace(/-/g, '−');
  /** angka tetap dengan maksimal d desimal: 0,643816 · 4.612 · −8 */
  const nf = (v, d = 4) => (Number.isFinite(v) ? minus(Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 })) : String(v));
  /** notasi ilmiah: 3,44·10³⁷ */
  const sci = (v, s = 3) => {
    if (!Number.isFinite(v)) return v > 0 ? '+∞' : v < 0 ? '−∞' : 'NaN';
    if (v === 0) return '0';
    const [m, e] = Number(v).toExponential(s - 1).split('e');
    return minus(m.replace('.', ',')) + '·10' + [...String(+e)].map((c) => SUP[c]).join('');
  };
  /** otomatis: ilmiah untuk |v| ≥ 1e5 atau < 1e-3 */
  const num = (v, d = 4) => (!Number.isFinite(v) ? sci(v) : v !== 0 && (Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3) ? sci(v, 3) : nf(v, d));
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c="${n}"]`), r: (n) => el.querySelector(`[data-role="${n}"]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const ctrlOf = (input) => input && (input.closest('.ctrl') || input.closest('label') || input);
  /** label sumbu log: 10ⁿ untuk |n| ≥ 3, selain itu angka biasa */
  const p10 = (v) => { const e = Math.round(Math.log10(v)); return Math.abs(e) >= 3 ? '10' + [...String(e)].map((c) => SUP[c]).join('') : Plot.fmt(v); };
  M.fmt = { nf, sci, num, p10 };

  /* =====================================================================
     CORE 1 — gradient descent 1D pada L(w) = (w − 3)²
     ===================================================================== */
  core.gd1d = (lr, w0, n) => {
    const w = [w0];
    for (let t = 0; t < n; t++) { const g = 2 * (w[t] - 3); w.push(w[t] - lr * g); }
    return { w, L: w.map((v) => (v - 3) ** 2), e: w.map((v) => v - 3), factor: 1 - 2 * lr };
  };

  /* =====================================================================
     CORE 2 — graf komputasi skalar untuk stepper (forward satu simpul, backward satu simpul)
     op: leaf | add (n-ary) | mul | tanh | lin (Σ w·x + b, ins = [w1, x1, w2, x2, …, b]) | sqhalf (½(u − t)²)
     ===================================================================== */
  const LOCAL = {
    add: (v, G) => v.ins.map(() => 1),
    mul: (v, G) => [G[v.ins[1]].val, G[v.ins[0]].val],
    tanh: (v, G) => [1 - v.val * v.val],
    sqhalf: (v, G) => [G[v.ins[0]].val - v.t],
    lin: (v, G) => v.ins.map((id, i) => (i === v.ins.length - 1 ? 1 : i % 2 === 0 ? G[v.ins[i + 1]].val : G[v.ins[i - 1]].val)),
  };
  const EVAL = {
    add: (v, G) => v.ins.reduce((s, id) => s + G[id].val, 0),
    mul: (v, G) => G[v.ins[0]].val * G[v.ins[1]].val,
    tanh: (v, G) => Math.tanh(G[v.ins[0]].val),
    sqhalf: (v, G) => 0.5 * (G[v.ins[0]].val - v.t) ** 2,
    lin: (v, G) => { let s = G[v.ins[v.ins.length - 1]].val; for (let i = 0; i < v.ins.length - 1; i += 2) s += G[v.ins[i]].val * G[v.ins[i + 1]].val; return s; },
  };
  /** definisi graf per mode: daun (nilai awal) dan simpul operasi berurutan topologis */
  const GRAPHS = {
    skalar: () => ({
      root: 'L',
      leaves: [['a', 2], ['b', -3], ['c', 10], ['f', -2]],
      ops: [['e', 'mul', ['a', 'b'], 'e = a·b', 'e'], ['d', 'add', ['e', 'c'], 'd = e + c', 'd'], ['L', 'mul', ['d', 'f'], 'L = d·f', 'L']],
      pos: { a: [0, 0], b: [0, 1.05], e: [1, 0.52], c: [1, 1.75], d: [2, 1.1], f: [2, 2.3], L: [3, 1.7] },
    }),
    neuron: () => ({
      root: 'o',
      leaves: [['x1', 2], ['w1', -3], ['x2', 0], ['w2', 1], ['b', 6.8813735870195432]],
      ops: [['p1', 'mul', ['x1', 'w1'], 'x₁·w₁', 'x₁w₁'], ['p2', 'mul', ['x2', 'w2'], 'x₂·w₂', 'x₂w₂'], ['s', 'add', ['p1', 'p2', 'b'], 's = Σ + b', 's'], ['o', 'tanh', ['s'], 'o = tanh(s)', 'o']],
      pos: { x1: [0, 0], w1: [0, 0.95], x2: [0, 1.9], w2: [0, 2.85], p1: [1, 0.48], p2: [1, 2.38], b: [1, 3.5], s: [2, 1.6], o: [3, 1.6] },
    }),
    ganda: () => ({
      root: 'L',
      leaves: [['a', 3]],
      ops: [['p', 'mul', ['a', 'a'], 'p = a·a', 'p'], ['L', 'add', ['p', 'a'], 'L = p + a', 'L']],
      pos: { a: [0, 1], p: [1, 0.2], L: [2, 1] },
    }),
    mlp: () => ({
      root: 'L', target: 1,
      leaves: [['x1', 1], ['x2', -2], ['V11', 0.5], ['V12', -0.3], ['c11', 0.1], ['V21', 0.8], ['V22', 0.2], ['c12', -0.1], ['W1', 1], ['W2', -1.5], ['c2', 0.2]],
      ops: [['u1', 'lin', ['V11', 'x1', 'V12', 'x2', 'c11'], 'u₁', 'u₁'], ['u2', 'lin', ['V21', 'x1', 'V22', 'x2', 'c12'], 'u₂', 'u₂'], ['h1', 'tanh', ['u1'], 'h₁ = tanh u₁', 'h₁'], ['h2', 'tanh', ['u2'], 'h₂ = tanh u₂', 'h₂'],
        ['o', 'lin', ['W1', 'h1', 'W2', 'h2', 'c2'], 'o', 'o'], ['L', 'sqhalf', ['o'], 'L = ½(o − t)²', 'L']],
      pos: { x1: [0, 0.35], x2: [0, 1.65], u1: [1, 0], u2: [1, 2], h1: [2, 0], h2: [2, 2], o: [3, 1], L: [4, 1] },
      hidden: ['V11', 'V12', 'c11', 'V21', 'V22', 'c12', 'W1', 'W2', 'c2'],
    }),
  };
  const LEAF_LABEL = { V11: 'V₁[1,1]', V12: 'V₁[1,2]', c11: 'c₁[1]', V21: 'V₁[2,1]', V22: 'V₁[2,2]', c12: 'c₁[2]', W1: 'V₂[1]', W2: 'V₂[2]', c2: 'c₂', x1: 'x₁', x2: 'x₂', w1: 'w₁', w2: 'w₂' };
  core.graph = (mode, override) => {
    const def = GRAPHS[mode](), G = {}, order = [];
    def.leaves.forEach(([id, v]) => { G[id] = { id, op: 'leaf', ins: [], val: override && override[id] != null ? override[id] : v, grad: 0, label: LEAF_LABEL[id] || id, done: true }; });
    def.ops.forEach(([id, op, ins, label, short]) => { G[id] = { id, op, ins, val: null, grad: 0, label, short: short || label, done: false, t: def.target }; order.push(id); });
    if (override && override.t != null) order.forEach((id) => { if (G[id].op === 'sqhalf') G[id].t = override.t; });
    return { mode, G, order, def, root: def.root, fi: 0, bi: null, log: null };
  };
  /** forward satu simpul; return id simpul yang dihitung atau null */
  core.fwdStep = (S) => { if (S.fi >= S.order.length) return null; const v = S.G[S.order[S.fi++]]; v.val = EVAL[v.op](v, S.G); v.done = true; return v.id; };
  /** backward satu simpul. Langkah pertama mengisi grad akar = 1; return {id, contrib:[{to, local, add}]} */
  core.bwdStep = (S) => {
    if (S.fi < S.order.length) return null;
    if (S.bi === null) { Object.values(S.G).forEach((v) => { v.grad = 0; }); S.G[S.root].grad = 1; S.bi = S.order.length - 1; return { id: S.root, seed: true, contrib: [] }; }
    if (S.bi < 0) return null;
    const v = S.G[S.order[S.bi--]], loc = LOCAL[v.op](v, S.G), contrib = [];
    v.ins.forEach((to, i) => { const add = v.grad * loc[i]; S.G[to].grad += add; contrib.push({ to, local: loc[i], add, idx: i }); });
    v.bwd = contrib; return { id: v.id, contrib };
  };
  core.runAll = (S) => { while (core.fwdStep(S)); while (core.bwdStep(S)); return S; };
  core.lossOf = (mode, vals) => { const S = core.graph(mode, vals); while (core.fwdStep(S)); return S.G[S.root].val; };
  /** gradien numerik beda-tengah untuk setiap daun; return selisih maksimum terhadap backprop */
  core.numCheck = (S, h = 1e-5) => {
    const vals = {}; Object.values(S.G).forEach((v) => { if (v.op === 'leaf') vals[v.id] = v.val; });
    const t = S.order.map((id) => S.G[id]).find((v) => v.op === 'sqhalf'); if (t) vals.t = t.t;
    let maxd = 0; const rows = [];
    Object.keys(vals).forEach((k) => { if (k === 't') return; const p = Object.assign({}, vals), m = Object.assign({}, vals); p[k] += h; m[k] -= h; const g = (core.lossOf(S.mode, p) - core.lossOf(S.mode, m)) / (2 * h); const d = Math.abs(g - S.G[k].grad); maxd = Math.max(maxd, d); rows.push([k, g, S.G[k].grad, d]); });
    return { maxd, rows };
  };

  /* =====================================================================
     CORE 3 — lanskap loss 2 parameter + optimizer persis torch.optim (R05 §4.2, §7.2)
     ===================================================================== */
  const R2 = Math.SQRT1_2;
  core.SURF = {
    mangkuk: { name: 'mangkuk', f: (x, y) => (x - 1) ** 2 + (y - 0.5) ** 2, g: (x, y) => [2 * (x - 1), 2 * (y - 0.5)], start: [-1.5, 2], mins: [[1, 0.5]], fmin: 0, dom: [[-2.4, 3.2], [-1.4, 2.8]], lam: 2 },
    lembah: { name: 'lembah', f: (x, y) => 0.05 * (x - 1) ** 2 + 5 * (y - 0.5) ** 2, g: (x, y) => [0.1 * (x - 1), 10 * (y - 0.5)], start: [-3, 1.5], mins: [[1, 0.5]], fmin: 0, dom: [[-3.6, 2.6], [-0.9, 2.1]], lam: 10 },
    'lembah-rotasi': {
      name: 'lembah-rotasi',
      f: (x, y) => { const u = R2 * ((x - 1) + (y - 0.5)), v = R2 * ((y - 0.5) - (x - 1)); return 0.05 * u * u + 5 * v * v; },
      g: (x, y) => { const u = R2 * ((x - 1) + (y - 0.5)), v = R2 * ((y - 0.5) - (x - 1)), gu = 0.1 * u, gv = 10 * v; return [R2 * (gu - gv), R2 * (gu + gv)]; },
      start: [-3, 1.5], mins: [[1, 0.5]], fmin: 0, dom: [[-3.6, 2.8], [-3.1, 2.1]], lam: 10,
    },
    pelana: { name: 'pelana', f: (x, y) => x * x - y * y + 0.25 * y ** 4, g: (x, y) => [2 * x, -2 * y + y ** 3], start: [-1.5, 0.01], mins: [[0, Math.SQRT2], [0, -Math.SQRT2]], fmin: -1, dom: [[-2, 2], [-2.1, 2.1]], lam: 2 },
  };
  core.runOpt = (sname, opt, lr, steps, wd = 0.1, start) => {
    const S = core.SURF[sname], [x0, y0] = start || S.start, mu = 0.9, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    let x = x0, y = y0, bx = 0, by = 0, has = false, mx = 0, my = 0, vx = 0, vy = 0;
    const traj = [[x, y, S.f(x, y)]]; let exploded = -1;
    for (let t = 1; t <= steps; t++) {
      const [gx, gy] = S.g(x, y);
      if (opt === 'sgd') { x -= lr * gx; y -= lr * gy; }
      else if (opt === 'momentum') { if (!has) { bx = gx; by = gy; has = true; } else { bx = mu * bx + gx; by = mu * by + gy; } x -= lr * bx; y -= lr * by; }
      else {
        if (opt === 'adamw') { x *= 1 - lr * wd; y *= 1 - lr * wd; }
        mx = b1 * mx + (1 - b1) * gx; my = b1 * my + (1 - b1) * gy; vx = b2 * vx + (1 - b2) * gx * gx; vy = b2 * vy + (1 - b2) * gy * gy;
        const c1 = 1 - b1 ** t, c2 = Math.sqrt(1 - b2 ** t);
        x -= (lr / c1) * mx / (Math.sqrt(vx) / c2 + eps); y -= (lr / c1) * my / (Math.sqrt(vy) / c2 + eps);
      }
      traj.push([x, y, S.f(x, y)]);
      if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > 1e6 || Math.abs(y) > 1e6) { exploded = t; break; }
    }
    return { traj, exploded };
  };

  /* =====================================================================
     CORE 4 — autograd mini (gaya micrograd) + parser ekspresi
     presedensi: ** > unary − > * / > + −; fungsi tanh, exp, log, relu
     ===================================================================== */
  const FUNCS = ['tanh', 'exp', 'log', 'relu'];
  core.tokenize = (src) => {
    const s = String(src).replace(/[−–]/g, '-').replace(/×/g, '*'), out = []; let i = 0;
    while (i < s.length) {
      const ch = s[i];
      if (/\s/.test(ch)) { i++; continue; }
      if (/[0-9.]/.test(ch)) { const m = /^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?/i.exec(s.slice(i)); if (!m) throw new Error('angka tidak sah di posisi ' + (i + 1)); out.push({ t: 'num', v: parseFloat(m[0]) }); i += m[0].length; continue; }
      if (/[A-Za-z_]/.test(ch)) { const m = /^[A-Za-z_][A-Za-z0-9_]*/.exec(s.slice(i)); out.push({ t: 'id', v: m[0] }); i += m[0].length; continue; }
      if (s.startsWith('**', i)) { out.push({ t: 'op', v: '**' }); i += 2; continue; }
      if ('+-*/()'.includes(ch)) { out.push({ t: 'op', v: ch }); i++; continue; }
      throw new Error(`karakter "${ch}" tidak dikenal`);
    }
    return out;
  };
  core.parse = (src) => {
    const T = core.tokenize(src); let p = 0;
    const peek = () => T[p], eat = (v) => { if (!T[p] || T[p].v !== v) throw new Error(`diharapkan "${v}"`); p++; };
    const expr = () => { let a = term(); while (peek() && (peek().v === '+' || peek().v === '-')) { const op = T[p++].v; a = { k: 'bin', op, a, b: term() }; } return a; };
    const term = () => { let a = unary(); while (peek() && (peek().v === '*' || peek().v === '/')) { const op = T[p++].v; a = { k: 'bin', op, a, b: unary() }; } return a; };
    const unary = () => { if (peek() && peek().v === '-' && peek().t === 'op') { p++; return { k: 'neg', a: unary() }; } return power(); };
    const power = () => { const a = atom(); if (peek() && peek().v === '**') { p++; return { k: 'pow', a, b: unary() }; } return a; };
    const atom = () => {
      const tk = T[p++]; if (!tk) throw new Error('ekspresi berakhir terlalu cepat');
      if (tk.t === 'num') return { k: 'num', v: tk.v };
      if (tk.t === 'id') { if (FUNCS.includes(tk.v)) { eat('('); const a = expr(); eat(')'); return { k: 'fn', f: tk.v, a }; } return { k: 'var', n: tk.v }; }
      if (tk.v === '(') { const a = expr(); eat(')'); return a; }
      throw new Error(`token "${tk.v}" tidak terduga`);
    };
    const ast = expr(); if (p < T.length) throw new Error(`sisa token "${T[p].v}"`);
    return ast;
  };
  core.varsOf = (ast, acc = []) => { if (!ast) return acc; if (ast.k === 'var' && !acc.includes(ast.n)) acc.push(ast.n); ['a', 'b'].forEach((k) => ast[k] && core.varsOf(ast[k], acc)); return acc; };
  const constVal = (ast) => { if (ast.k === 'num') return ast.v; if (ast.k === 'neg') return -constVal(ast.a); if (ast.k === 'bin') { const a = constVal(ast.a), b = constVal(ast.b); return ast.op === '+' ? a + b : ast.op === '-' ? a - b : ast.op === '*' ? a * b : a / b; } if (ast.k === 'pow') return constVal(ast.a) ** constVal(ast.b); throw new Error('pangkat harus konstanta (seperti micrograd)'); };
  /** bangun simpul Value dari AST; return {out, nodes, leaves} */
  core.buildValues = (ast, vals) => {
    const nodes = [], leaves = {};
    const V = (data, ins, op, label, local) => { const v = { data, grad: 0, ins, op, label, local, id: nodes.length }; nodes.push(v); if (nodes.length > 40) throw new Error('ekspresi terlalu besar (maksimal 40 simpul)'); return v; };
    const walk = (n) => {
      if (n.k === 'num') return V(n.v, [], 'const', nf(n.v, 4));
      if (n.k === 'var') { if (!leaves[n.n]) leaves[n.n] = V(vals[n.n] == null ? 1 : vals[n.n], [], 'var', n.n); return leaves[n.n]; }
      if (n.k === 'neg') { const a = walk(n.a); return V(-a.data, [a], 'neg', '−', () => [-1]); }
      if (n.k === 'fn') {
        const a = walk(n.a), x = a.data;
        if (n.f === 'tanh') { const t = Math.tanh(x); return V(t, [a], 'tanh', 'tanh', () => [1 - t * t]); }
        if (n.f === 'exp') { const e = Math.exp(x); return V(e, [a], 'exp', 'exp', () => [e]); }
        if (n.f === 'log') return V(Math.log(x), [a], 'log', 'log', () => [1 / x]);
        return V(Math.max(0, x), [a], 'relu', 'relu', () => [x > 0 ? 1 : 0]);
      }
      if (n.k === 'pow') { const a = walk(n.a), k = constVal(n.b), x = a.data; return V(x ** k, [a], 'pow', '**' + nf(k, 3), () => [k * x ** (k - 1)]); }
      const a = walk(n.a), b = walk(n.b), x = a.data, y = b.data;
      if (n.op === '+') return V(x + y, [a, b], '+', '+', () => [1, 1]);
      if (n.op === '-') return V(x - y, [a, b], '−', '−', () => [1, -1]);
      if (n.op === '*') return V(x * y, [a, b], '*', '×', () => [y, x]);
      return V(x / y, [a, b], '/', '÷', () => [1 / y, -x / (y * y)]);
    };
    const out = walk(ast);
    return { out, nodes, leaves };
  };
  /** backward: urutan topologis (DFS) lalu iterasi terbalik, grad dengan += */
  core.backwardValues = (out) => {
    const topo = [], seen = new Set();
    const build = (v) => { if (seen.has(v)) return; seen.add(v); v.ins.forEach(build); topo.push(v); };
    build(out); topo.forEach((v) => { v.grad = 0; }); out.grad = 1;
    for (let i = topo.length - 1; i >= 0; i--) { const v = topo[i]; if (!v.local) continue; const L = v.local(); v.ins.forEach((c, k) => { c.grad += L[k] * v.grad; }); }
    return topo;
  };
  core.evalExpr = (src, vals) => { const ast = core.parse(src), B = core.buildValues(ast, vals); core.backwardValues(B.out); const g = {}; Object.keys(B.leaves).forEach((k) => { g[k] = B.leaves[k].grad; }); return { out: B.out.data, grad: g, nodes: B.nodes, B }; };
  /** nilai PyTorch tersimpan (torch 2.16.0 float64, sidecar R05 micrograd_kasus) */
  core.MICRO = [
    { e: 'a*b + c', v: { a: 2, b: -3, c: 10 }, out: 4, g: { a: -3, b: 2, c: 1 } },
    { e: '(a*b + c) * f', v: { a: 2, b: -3, c: 10, f: -2 }, out: -8, g: { a: 6, b: -4, c: -2, f: 4 } },
    { e: 'tanh(x1*w1 + x2*w2 + b)', v: { x1: 2, x2: 0, w1: -3, w2: 1, b: 6.881373587019543 }, out: 0.707107, g: { x1: -1.5, x2: 0.5, w1: 1, w2: 0, b: 0.5 } },
    { e: 'a*a + a', v: { a: 3 }, out: 12, g: { a: 7 } },
    { e: 'exp(a) / (exp(a) + exp(b))', v: { a: 1, b: 2 }, out: 0.268941, g: { a: 0.196612, b: -0.196612 } },
    { e: 'relu(a*b) + a**2', v: { a: -2, b: 3 }, out: 4, g: { a: -4, b: 0 } },
    { e: 'log(a) * b - c / a', v: { a: 2, b: 0.5, c: 4 }, out: -1.653426, g: { a: 1.25, b: 0.693147, c: -0.5 } },
  ];

  /* =====================================================================
     CORE 5 — anatomi Adam (aturan torch.optim.Adam)
     ===================================================================== */
  core.adamSeries = (kind, n = 60, scale = 1) => {
    const g = new Float64Array(n), r = NN.rng(3);
    for (let t = 1; t <= n; t++) g[t - 1] = scale * (kind === 'konstan' ? 0.5 : kind === 'besar' ? 50 : kind === 'berderau' ? 0.1 + r.normal() : kind === 'jarang' ? (t % 10 === 1 ? 2 : 0) : 1e-9);
    return g;
  };
  core.adamTrace = (g, { lr = 0.01, b1 = 0.9, b2 = 0.999, eps = 1e-8, bc = true } = {}) => {
    const n = g.length, m = new Float64Array(n), v = new Float64Array(n), mh = new Float64Array(n), vh = new Float64Array(n), step = new Float64Array(n);
    let mm = 0, vv = 0;
    for (let i = 0; i < n; i++) {
      const t = i + 1; mm = b1 * mm + (1 - b1) * g[i]; vv = b2 * vv + (1 - b2) * g[i] * g[i];
      m[i] = mm; v[i] = vv; mh[i] = bc ? mm / (1 - b1 ** t) : mm; vh[i] = bc ? vv / (1 - b2 ** t) : vv;
      step[i] = (lr * mh[i]) / (Math.sqrt(vh[i]) + eps);
    }
    let sa = 0; for (let i = 0; i < n; i++) sa += Math.abs(step[i]);
    return { m, v, mh, vh, step, meanAbs: sa / n / lr };
  };

  /* =====================================================================
     CORE 6 — learning-rate schedule (rumus R05 §2.8; OneCycle persis OneCycleLR torch)
     ===================================================================== */
  core.lrAt = (t, c) => {
    const { shape, T, W, lrMax, lrMin } = c, warm = (k) => (c.conv === 't1' ? (k + 1) / W : k / W);
    if (shape === 'konstan') return lrMax;
    if (shape === 'onecycle') {
      const init = lrMax / 25, fin = init / 1e4, p1 = (c.pct == null ? 0.3 : c.pct) * T - 1, p2 = T - 1, ann = (a, b, q) => b + ((a - b) / 2) * (1 + Math.cos(Math.PI * q));
      return t <= p1 ? ann(init, lrMax, t / p1) : ann(lrMax, fin, (t - p1) / (p2 - p1));
    }
    if (W > 0 && t < W) return lrMax * Math.min(1, warm(t));
    if (shape === 'cosine') { const Tm = c.noclamp ? Math.max(1, Math.round((T - W) / 2)) : T - W; return lrMin + 0.5 * (lrMax - lrMin) * (1 + Math.cos((Math.PI * (t - W)) / Tm)); }
    if (shape === 'linear') return lrMax - ((lrMax - lrMin) * (t - W)) / (T - W);
    if (shape === 'wsd') { const D = Math.max(1, Math.round((c.wsd || 0.2) * T)), s = T - D; return t < s ? lrMax : lrMax - ((lrMax - lrMin) * (t - s)) / D; }
    return lrMax;
  };
  core.momAt = (t, c) => { const p1 = (c.pct == null ? 0.3 : c.pct) * c.T - 1, p2 = c.T - 1, ann = (a, b, q) => b + ((a - b) / 2) * (1 + Math.cos(Math.PI * q)); return t <= p1 ? ann(0.95, 0.85, t / p1) : ann(0.85, 0.95, (t - p1) / (p2 - p1)); };
  core.schedule = (c) => { const lr = new Float64Array(c.T); let area = 0; for (let t = 0; t < c.T; t++) { lr[t] = core.lrAt(t, c); area += lr[t]; } return { lr, area }; };

  /* =====================================================================
     CORE 7 — simulasi inisialisasi: tumpukan Linear(64→64) tanpa bias, batch 32, float64 (R05 §7.6)
     ===================================================================== */
  const INIT_STD = { normal1: 1, kecil: 0.01, xavier: Math.sqrt(2 / 128), he: Math.sqrt(2 / 64) };
  const rawCache = {};
  core.initRaw = (seed) => {
    if (rawCache[seed]) return rawCache[seed];
    const B = 32, n = 64, r = NN.rng(seed), fill = (len) => { const a = new Float64Array(len); for (let i = 0; i < len; i++) a[i] = r.normal(); return a; };
    const X = fill(B * n), G = fill(B * n), W = []; for (let l = 0; l < 50; l++) W.push(fill(n * n));
    return (rawCache[seed] = { X, G, W });
  };
  core.initSim = ({ init = 'he', act = 'relu', res = false, norm = false, L = 50, seed = 7 } = {}) => {
    const B = 32, n = 64, N = B * n, R = core.initRaw(seed), s = INIT_STD[init], eps = 1e-5;
    const phi = act === 'tanh' ? Math.tanh : act === 'relu' ? (z) => (z > 0 ? z : 0) : (z) => z;
    const dphi = act === 'tanh' ? (z, a) => 1 - a * a : act === 'relu' ? (z) => (z > 0 ? 1 : 0) : () => 1;
    const H = [R.X], XIN = [], Z = [], A = [], RR = [];
    for (let l = 0; l < L; l++) {
      const hp = H[l], W = R.W[l]; let xin = hp, rr = null;
      if (norm) { xin = new Float64Array(N); rr = new Float64Array(B); for (let b = 0; b < B; b++) { let q = 0; for (let i = 0; i < n; i++) q += hp[b * n + i] ** 2; const r = Math.sqrt(q / n + eps); rr[b] = r; for (let i = 0; i < n; i++) xin[b * n + i] = hp[b * n + i] / r; } }
      const z = new Float64Array(N), a = new Float64Array(N), h = new Float64Array(N);
      for (let b = 0; b < B; b++) for (let j = 0; j < n; j++) { let acc = 0; const wo = j * n, xo = b * n; for (let i = 0; i < n; i++) acc += W[wo + i] * xin[xo + i]; acc *= s; z[xo + j] = acc; a[xo + j] = phi(acc); h[xo + j] = res ? hp[xo + j] + a[xo + j] : a[xo + j]; }
      XIN.push(xin); Z.push(z); A.push(a); RR.push(rr); H.push(h);
    }
    const std = new Float64Array(L), gn = new Float64Array(L);
    for (let l = 0; l < L; l++) { const h = H[l + 1]; let m = 0; for (let i = 0; i < N; i++) m += h[i]; m /= N; let v = 0; for (let i = 0; i < N; i++) v += (h[i] - m) ** 2; std[l] = Math.sqrt(v / N); }
    let dH = new Float64Array(N); for (let i = 0; i < N; i++) dH[i] = R.G[i] / B;
    for (let l = L - 1; l >= 0; l--) {
      const W = R.W[l], z = Z[l], a = A[l], xin = XIN[l], dz = new Float64Array(N);
      for (let i = 0; i < N; i++) dz[i] = dH[i] * dphi(z[i], a[i]);
      let fro = 0;
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { let acc = 0; for (let b = 0; b < B; b++) acc += dz[b * n + j] * xin[b * n + i]; fro += acc * acc; }
      gn[l] = Math.sqrt(fro);
      const dx = new Float64Array(N);
      for (let b = 0; b < B; b++) for (let i = 0; i < n; i++) { let acc = 0; for (let j = 0; j < n; j++) acc += dz[b * n + j] * W[j * n + i]; dx[b * n + i] = acc * s; }
      let dprev = dx;
      if (norm) { const hp = H[l], rr = RR[l]; dprev = new Float64Array(N); for (let b = 0; b < B; b++) { const r = rr[b]; let q = 0; for (let i = 0; i < n; i++) q += dx[b * n + i] * (hp[b * n + i] / r); q /= n; for (let i = 0; i < n; i++) dprev[b * n + i] = (dx[b * n + i] - (hp[b * n + i] / r) * q) / r; } }
      if (res) for (let i = 0; i < N; i++) dprev[i] += dH[i];
      dH = dprev;
    }
    return { std, gn, H, L };
  };

  /* =====================================================================
     CORE 8 — data overfitting y = sin 3x + 0,3ε (R05 §7.7)
     ===================================================================== */
  core.overfitData = (n, seed) => { const r = NN.rng(seed), x = new Float32Array(n), y = new Float32Array(n); for (let i = 0; i < n; i++) x[i] = 2 * r.uniform() - 1; for (let i = 0; i < n; i++) y[i] = Math.sin(3 * x[i]) + 0.3 * r.normal(); return { x, y, n }; };
  core.overfitNet = (drop) => NN.mlp([1, 32, 32, 1], { act: 'tanh', init: 'torch', seed: 0, dropout: drop || 0 });
  core.mseOf = (net, D) => { net.eval(); const o = net.forward(D.x, D.n); let s = 0; for (let i = 0; i < D.n; i++) s += (o[i] - D.y[i]) ** 2; net.train(); return s / D.n; };
  core.trainStep = (net, D, lr, wd) => { net.train(); net.zero(); const o = net.forward(D.x, D.n), l = NN.mse(o, D.y); net.backward(l.grad); net.adam({ lr, wd }); return l.loss; };

  /* =====================================================================
     HERO — graf L = (a·b + c)·f: forward → backward → satu langkah optimizer (dihitung sungguhan)
     ===================================================================== */
  VAI.lab('hero-m05', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: forward mengisi nilai graf L = (a·b + c)·f, backward mengalirkan gradien dari L ke daun, lalu satu langkah gradient descent menurunkan L dari −8 ke −8,7263.');
    el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const S0 = core.runAll(core.graph('skalar')), G = S0.G, lr = 0.01;
    const after = {}; ['a', 'b', 'c', 'f'].forEach((k) => { after[k] = G[k].val - lr * G[k].grad; });
    const S1 = core.graph('skalar', after); while (core.fwdStep(S1));
    const L1 = S1.G.L.val;
    const POS = { a: [0.1, 0.17], b: [0.1, 0.47], e: [0.37, 0.32], c: [0.37, 0.7], d: [0.63, 0.5], f: [0.63, 0.86], L: [0.89, 0.68] };
    const EDGES = [['a', 'e'], ['b', 'e'], ['e', 'd'], ['c', 'd'], ['d', 'L'], ['f', 'L']];
    const TITLE = { a: 'a', b: 'b', c: 'c', f: 'f', e: 'e = a·b', d: 'd = e + c', L: 'L = d·f' };
    const CAP = ['Daun: a = 2, b = −3, c = 10, f = −2', 'Forward: hitung dan simpan setiap nilai', 'Mulai dari ujung: ∂L/∂L = 1', 'Backward: kali menukar, tambah membagikan', 'Backward hanya memakai angka yang disimpan forward', `Optimizer melangkah (lr 0,01): L = −8 → ${nf(L1, 4)}`, 'Backprop menghitung. Optimizer melangkah.'];
    let w = 300, h = 300, clock = 0, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const state = (t) => {
      // fw: simpul yang sudah dihitung; gr: simpul yang grad-nya sudah ada; step: sesudah update
      const fw = new Set(['a', 'b', 'c', 'f']), gr = new Set(); let cap = 0, step = false, act = null, back = [];
      if (t >= 1) { fw.add('e'); cap = 1; act = 'e'; }
      if (t >= 2) { fw.add('d'); act = 'd'; }
      if (t >= 3) { fw.add('L'); act = 'L'; }
      if (t >= 4) { gr.add('L'); cap = 2; act = 'L'; }
      if (t >= 5) { gr.add('d'); gr.add('f'); cap = 3; act = 'L'; back = [['d', 'L'], ['f', 'L']]; }
      if (t >= 6) { gr.add('e'); gr.add('c'); act = 'd'; back = back.concat([['e', 'd'], ['c', 'd']]); }
      if (t >= 7) { gr.add('a'); gr.add('b'); cap = 4; act = 'e'; back = back.concat([['a', 'e'], ['b', 'e']]); }
      if (t >= 8.4) { step = true; cap = 5; act = null; }
      if (t >= 10.4) cap = 6;
      return { fw, gr, cap, step, act, back };
    };
    const draw = () => {
      const css = VAI.css, ink = css('--ink'), ink2 = css('--ink-2'), mut = css('--muted'), line = css('--line-2'), acc = css('--accent'), cyan = css('--cyan'), red = css('--red'), panel = css('--panel-2'), mono = css('--font-mono') || 'monospace';
      const t = reduce ? 9.5 : clock % 12.4, st = state(t), capH = 40, top = 12, aw = w - 24, ah = h - capH - top - 8;
      ctx.clearRect(0, 0, w, h);
      const bw = Math.max(64, Math.min(118, aw * 0.2)), bh = Math.max(46, Math.min(62, ah * 0.2)), fs = bw < 84 ? 10.5 : 12;
      const P = (k) => [12 + POS[k][0] * aw, top + POS[k][1] * ah];
      // panah forward (abu) lalu backward (merah putus-putus)
      EDGES.forEach(([u, v]) => { const [x0, y0] = P(u), [x1, y1] = P(v); Plot.arrow(ctx, x0 + bw / 2, y0, x1 - bw / 2 - 2, y1, st.fw.has(v) ? ink2 : line, 6, 1.3); });
      ctx.save(); ctx.setLineDash([5, 4]);
      st.back.forEach(([u, v]) => { const [x0, y0] = P(u), [x1, y1] = P(v); Plot.arrow(ctx, x1 - bw / 2, y1 + 9, x0 + bw / 2 + 2, y0 + 9, red, 6, 1.4); });
      ctx.restore();
      Object.keys(POS).forEach((k) => {
        const [cx, cy] = P(k), x = cx - bw / 2, y = cy - bh / 2, leaf = 'abcf'.includes(k), isAct = st.act === k;
        ctx.fillStyle = panel; Plot.rrect(ctx, x, y, bw, bh, 8); ctx.fill();
        ctx.lineWidth = isAct ? 2 : 1; ctx.strokeStyle = isAct ? acc : leaf ? cyan : line; Plot.rrect(ctx, x + 0.5, y + 0.5, bw - 1, bh - 1, 8); ctx.stroke();
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.font = `600 ${fs}px ${mono}`; ctx.fillStyle = ink; ctx.fillText(TITLE[k], cx, y + bh * 0.24);
        const val = st.step ? (leaf ? after[k] : S1.G[k].val) : G[k].val;
        ctx.font = `600 ${fs}px ${mono}`; ctx.fillStyle = st.fw.has(k) ? cyan : mut; ctx.fillText(st.fw.has(k) ? nf(val, 4) : '·', cx, y + bh * 0.53);
        ctx.fillStyle = st.gr.has(k) && !st.step ? red : mut; ctx.fillText(st.gr.has(k) && !st.step ? 'grad ' + nf(G[k].grad, 3) : st.step && leaf ? 'diperbarui' : 'grad ·', cx, y + bh * 0.8);
      });
      // legenda kecil
      ctx.textAlign = 'left'; ctx.font = `600 11px ${mono}`; ctx.fillStyle = cyan; ctx.fillText('● nilai (forward)', 14, h - capH - 6); ctx.fillStyle = red; ctx.fillText('● gradien (backward)', Math.min(w - 150, 140), h - capH - 6);
      // keterangan fase
      ctx.fillStyle = css('--bg'); ctx.globalAlpha = 0.65; ctx.fillRect(0, h - capH, w, capH); ctx.globalAlpha = 1;
      ctx.font = `600 ${w < 380 ? 11.5 : 13}px ${css('--font-ui')}`; ctx.fillStyle = st.cap === 6 ? acc : ink; ctx.textAlign = 'center'; ctx.fillText(Plot.fitText(ctx, [CAP[st.cap]], w - 16, { size: w < 380 ? 11.5 : 13, weight: 600 }), w / 2, h - capH / 2 + 1);
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 33) return; clock += Math.min(0.1, (now - last) / 1000 || 0.033); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     LAB 0 — gradient descent 1D (lab tambahan untuk s-gradien)
     ===================================================================== */
  VAI.lab('lab-gd-1d', (el) => {
    const { c, r } = kit(el); let st = null;
    const kurva = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 44, r: 10, t: 24, b: 34 }), X = [-5, 11], Y = [0, 70], { sx, sy } = Plot.axes(ctx, a, { x: X, y: Y, xlabel: 'w', theme });
      const xs = [], ys = []; for (let i = 0; i <= 160; i++) { const v = X[0] + (i / 160) * (X[1] - X[0]); xs.push(v); ys.push((v - 3) ** 2); }
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.violet, width: 2, clip: a });
      Plot.text(ctx, 'L(w) = (w − 3)²', a.x0 + 6, a.y0 + 2 + 10, { theme, size: 12, color: theme.ink2, weight: 600 });
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      for (let k = 0; k < st.w.length - 1; k++) { const x0 = sx(st.w[k]), y0 = sy(st.L[k]), x1 = sx(st.w[k + 1]), y1 = sy(st.L[k + 1]); ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.4; ctx.globalAlpha = 0.85; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); }
      ctx.globalAlpha = 1; st.w.forEach((v, k) => Plot.dot(ctx, sx(v), sy(st.L[k]), k === 0 ? 5 : 3.5, k === 0 ? theme.cyan : theme.accent));
      ctx.restore();
      const out = st.w.findIndex((v) => v < X[0] || v > X[1] || (v - 3) ** 2 > Y[1]);
      if (out > -1) Plot.text(ctx, `keluar layar mulai langkah ${out}`, a.x1 - 4, a.y0 + 12, { theme, size: 11.5, align: 'right', color: theme.red, weight: 600 });
    }, { height: 290 });
    const galat = Plot.mount(r('galat'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const e = st.e.map((v) => Math.max(1e-16, Math.abs(v))), hi = Math.max(10, ...e.filter(Number.isFinite)) * 3, lo = Math.max(1e-16, Math.min(1e-3, Math.min(...e) / 3));
      const a = Plot.area(w, h, { l: 50, r: 10, t: 24, b: 34 }), dec = Math.ceil(Math.log10(hi) - Math.log10(lo)), stp = Math.max(1, Math.ceil(dec / 5)), yt = []; for (let k = Math.ceil(Math.log10(lo)); k <= Math.floor(Math.log10(hi)); k += stp) yt.push(10 ** k);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, st.w.length - 1], y: [lo, hi], ylog: true, yticks: yt, yfmt: p10, xlabel: 'langkah t', theme });
      const ref = e.map((_, t) => Math.max(1e-16, Math.abs(st.e[0]) * Math.abs(st.factor) ** t));
      Plot.line(ctx, null, ref, sx, sy, { color: theme.muted, dash: [5, 4], width: 1.4, clip: a });
      Plot.line(ctx, null, e, sx, sy, { color: theme.accent, width: 2, clip: a });
      e.forEach((v, t) => Plot.dot(ctx, sx(t), sy(v), 2.6, theme.accent));
      Plot.text(ctx, '|galat| = |w − 3|, sumbu log', a.x0 + 6, a.y0 + 10, { theme, size: 12, color: theme.ink2, weight: 600 });
    }, { height: 290 });
    const status = (f) => (Math.abs(f) < 1e-12 ? ['tepat satu langkah', 'good'] : Math.abs(f) < 1 ? (f > 0 ? ['konvergen monoton', 'good'] : ['berosilasi, konvergen', 'good']) : Math.abs(Math.abs(f) - 1) < 1e-12 ? ['berosilasi selamanya', 'acc'] : ['meledak', 'bad']);
    const compute = () => {
      const lr = +c('lr').value, w0 = +c('w0').value, n = +c('n').value;
      st = core.gd1d(lr, w0, n); kurva.redraw(); galat.redraw();
      const [s, cls] = status(st.factor), wN = st.w[n];
      r('info').innerHTML = `<h4>Satu langkah dengan angka</h4><p class="mb0">\\(e_{t+1} = (1 - 2\\eta)\\,e_t\\)<br>faktor = 1 − 2·${nf(lr, 2)} = <b>${nf(st.factor, 2)}</b><br>e₀ = ${nf(st.e[0], 2)} → e₁ = ${num(st.e[1], 4)}<br>w₁ = ${num(st.w[1], 4)}</p>`;
      VAI.renderMath(r('info'));
      r('out').innerHTML = stat(nf(st.factor, 2), 'faktor galat 1 − 2η', cls) + stat(num(wN, 4), `w sesudah ${n} langkah`, 'acc') + stat(num(st.L[n], 4), `loss sesudah ${n} langkah`, 'cyan') + stat(s, 'perilaku', cls);
    };
    const preset = (v) => { c('lr').value = v; c('w0').value = 0; VAI.refreshControls(el); compute(); };
    c('p05').addEventListener('click', () => preset(0.5));
    c('p09').addEventListener('click', () => preset(0.9));
    c('p10').addEventListener('click', () => preset(1));
    c('p11').addEventListener('click', () => preset(1.1));
    el.addEventListener('input', VAI.debounce(compute, 16));
    compute();
  });

  /* =====================================================================
     LAB 1 — Backprop langkah demi langkah
     ===================================================================== */
  VAI.lab('lab-backprop-stepper', (el) => {
    const { c, r } = kit(el); let S = null, last = null, num0 = null, overrides = {};
    const MODES = { skalar: 'L = (a·b + c)·f', neuron: 'o = tanh(x₁w₁ + x₂w₂ + b)', ganda: 'L = a·a + a', mlp: 'MLP 2-2-1, L = ½(o − t)²' };
    const plot = Plot.mount(r('graf'), ({ ctx, w, h, theme }) => {
      if (!S) return;
      const P = S.def.pos, cols = Math.max(...Object.values(P).map((p) => p[0])) + 1, rows = Math.max(...Object.values(P).map((p) => p[1])) + 1;
      const narrow = w < 560, bw = Math.min(150, (w - 20) / cols - (narrow ? 8 : 18)), bh = narrow ? 50 : 70, padX = 10 + bw / 2, padY = 10 + bh / 2;
      const X = (k) => padX + (cols > 1 ? (P[k][0] / (cols - 1)) * (w - 2 * padX) : 0), Y = (k) => padY + (rows > 1 ? (P[k][1] / (rows - 1)) * (h - 2 * padY - 18) : 0);
      const used = new Set(); if (last && last.contrib) last.contrib.forEach((q) => { const v = S.G[last.id]; if (v.op === 'mul') used.add(v.ins[1 - q.idx]); if (v.op === 'lin' && q.idx < v.ins.length - 1) used.add(v.ins[q.idx % 2 === 0 ? q.idx + 1 : q.idx - 1]); if (v.op === 'tanh') used.add(v.id); });
      const fs = narrow ? 10 : 11.5, drawn = Object.keys(P);
      // sisi
      const edges = [];
      S.order.forEach((id) => { const v = S.G[id]; v.ins.forEach((inp, i) => { if (P[inp]) edges.push({ from: inp, to: id, i, w: v.op === 'lin' && i % 2 === 1 ? v.ins[i - 1] : null }); }); });
      const dup = {}; edges.forEach((e) => { const k = e.from + '>' + e.to; dup[k] = (dup[k] || 0) + 1; e.k = dup[k]; });
      edges.forEach((e) => {
        const x0 = X(e.from) + bw / 2, y0 = Y(e.from), x1 = X(e.to) - bw / 2, y1 = Y(e.to), bend = e.k > 1 ? 22 : 0, v = S.G[e.to], done = v.done;
        const qx = (x0 + x1) / 2, qy = (y0 + y1) / 2 - bend, tl = Math.hypot(x1 - qx, y1 - qy) || 1;
        ctx.strokeStyle = done ? theme.ink2 : theme.line2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.quadraticCurveTo(qx, qy, x1, y1); ctx.stroke();
        Plot.arrow(ctx, x1 - (8 * (x1 - qx)) / tl, y1 - (8 * (y1 - qy)) / tl, x1, y1, done ? theme.ink2 : theme.line2, 6, 1.2);
        const bw2 = v.bwd && v.bwd.find((q) => q.idx === e.i);
        if (bw2) { ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = theme.red; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x1, y1 + 6); ctx.quadraticCurveTo((x0 + x1) / 2, (y0 + y1) / 2 - bend + 6, x0, y0 + 6); ctx.stroke(); ctx.restore(); }
        const cur = last && last.id === e.to;
        if (!narrow && (cur || (S.mode !== 'mlp' && bw2))) {
          const mx = (x0 + x1) / 2, my = (y0 + y1) / 2 - bend / 2 - 6;
          let lab = '';
          if (e.w) lab = `${S.G[e.w].label} = ${nf(S.G[e.w].val, 3)}`;
          if (bw2) lab = c('rumus').checked ? lab : '';
          if (bw2 && !c('rumus').checked) lab = '×' + nf(bw2.local, 3);
          if (bw2 && c('rumus').checked) lab = (e.w ? S.G[e.w].label + ' · ' : '') + 'lokal ' + nf(bw2.local, 3);
          if (lab) { ctx.font = `500 10.5px ${theme.mono}`; const tw = ctx.measureText(lab).width + 8; ctx.fillStyle = theme.bg; ctx.globalAlpha = 0.85; ctx.fillRect(mx - tw / 2, my - 8, tw, 15); ctx.globalAlpha = 1; Plot.text(ctx, lab, mx, my + 3, { theme, size: 10.5, align: 'center', mono: true, color: bw2 ? theme.red : theme.muted }); }
        }
      });
      // simpul
      drawn.forEach((k) => {
        const v = S.G[k], x = X(k) - bw / 2, y = Y(k) - bh / 2, isAct = last && last.id === k, isUsed = used.has(k);
        ctx.fillStyle = theme.panel2; Plot.rrect(ctx, x, y, bw, bh, 8); ctx.fill();
        ctx.lineWidth = isAct ? 2.2 : isUsed ? 2 : 1; ctx.strokeStyle = isAct ? theme.accent : isUsed ? theme.cyan : v.op === 'leaf' ? theme.line2 : theme.violet; Plot.rrect(ctx, x + 0.5, y + 0.5, bw - 1, bh - 1, 8); ctx.stroke();
        const title = Plot.fitText(ctx, [v.label + (v.op === 'lin' ? ` (${S.G[v.ins[v.ins.length - 1]].label} = ${nf(S.G[v.ins[v.ins.length - 1]].val, 2)})` : ''), v.label, v.short || v.label], bw - 8, { size: fs, weight: 650, mono: true, theme });
        Plot.text(ctx, title, x + bw / 2, y + 14, { theme, size: fs, align: 'center', mono: true, weight: 650, color: theme.ink });
        Plot.text(ctx, v.done ? (narrow ? '' : 'nilai ') + num(v.val, 4) : 'nilai ?', x + bw / 2, y + (narrow ? 29 : 31), { theme, size: fs, align: 'center', mono: true, color: v.done ? theme.cyan : theme.muted });
        if (!narrow && v.op === 'tanh' && v.done) Plot.text(ctx, 'lokal 1−t² = ' + nf(1 - v.val * v.val, 3), x + bw / 2, y + 47, { theme, size: 10, align: 'center', mono: true, color: theme.muted });
        const hasG = S.bi !== null && (v.grad !== 0 || (S.bwdTouched && S.bwdTouched.has(k)));
        Plot.text(ctx, hasG ? (narrow ? 'g ' : 'grad ') + num(v.grad, 4) : (narrow ? 'g ·' : 'grad ·'), x + bw / 2, y + bh - 8, { theme, size: fs, align: 'center', mono: true, color: hasG ? theme.red : theme.muted, weight: hasG ? 650 : 500 });
      });
    }, { height: 300 });
    const leafIds = () => Object.values(S.G).filter((v) => v.op === 'leaf').map((v) => v.id).concat(S.mode === 'mlp' ? ['t'] : []);
    const fillLeafSel = () => { const sel = c('leaf'), cur = sel.value; sel.innerHTML = leafIds().map((k) => `<option value="${k}">${k === 't' ? 'target t' : S.G[k].label}</option>`).join(''); if (leafIds().includes(cur)) sel.value = cur; syncVal(); };
    const curVal = (k) => (k === 't' ? S.order.map((id) => S.G[id]).find((v) => v.op === 'sqhalf').t : S.G[k].val);
    const syncVal = () => { const k = c('leaf').value; if (k) c('val').value = +curVal(k).toPrecision(12); };
    const fresh = (forwardDone) => { S = core.graph(c('mode').value, overrides); S.bwdTouched = new Set(); last = null; num0 = null; if (forwardDone) while (core.fwdStep(S)); };
    const explain = () => {
      if (!last) return S.fi < S.order.length ? '<h4>Siap</h4><p class="mb0">Daun sudah berisi angka. Klik <b>Forward ▸</b>: setiap klik menghitung satu simpul dan <b>menyimpan</b> nilainya.</p>' : '<h4>Forward selesai</h4><p class="mb0">Semua nilai tersimpan (biru). Klik <b>Backward ◂</b>: langkah pertama mengisi grad akar = 1, lalu tiap klik memproses satu simpul dari kanan ke kiri.</p>';
      const v = S.G[last.id];
      if (last.fwd) return `<h4>Forward: ${esc(v.label)}</h4><p class="mb0">nilai = <b>${num(v.val, 6)}</b> disimpan. Backward nanti memakai angka ini.</p>`;
      if (last.seed) return `<h4>Backward dimulai</h4><p class="mb0">∂${esc(v.label.split(' ')[0])}/∂${esc(v.label.split(' ')[0])} = 1. Gradien setiap simpul lain diisi dengan <b>+=</b> mulai dari nol.</p>`;
      const rows = last.contrib.map((q) => { const to = S.G[q.to]; return `<tr><td>∂L/∂${esc(to.label)}</td><td><code>+= ${num(v.grad, 4)} × ${num(q.local, 4)} = ${num(q.add, 4)}</code></td></tr>`; }).join('');
      const why = { mul: 'kali = penukar: gradien lokal adalah nilai input LAIN yang disimpan forward', add: 'tambah = distributor: gradien lokal 1 untuk setiap input', tanh: 'tanh = pengali: gradien lokal 1 − t², t = nilai tersimpan', lin: 'jumlah berbobot: ∂/∂w = x tersimpan, ∂/∂x = w, ∂/∂bias = 1', sqhalf: 'turunan ½(o − t)² terhadap o adalah o − t' }[v.op];
      return `<h4>Backward: ${esc(v.label)}</h4><p class="small" style="margin:0 0 6px">${why}. grad simpul = ${num(v.grad, 4)}.</p><table>${rows}</table>`;
    };
    const paramTable = () => S.mode !== 'mlp' ? '' : `<h4 style="margin-top:10px">Parameter (nilai · grad)</h4><table>${S.def.hidden.map((k) => `<tr><td>${S.G[k].label}</td><td><code>${nf(S.G[k].val, 3)}</code></td><td><code style="color:var(--red)">${S.bi !== null ? num(S.G[k].grad, 6) : '·'}</code></td></tr>`).join('')}</table>`;
    const paint = () => {
      const narrow = plot.w < 560, P = S.def.pos, rows = Math.max(...Object.values(P).map((p) => p[1])) + 1;
      plot.setHeight(Math.max(220, Math.min(420, rows * (narrow ? 70 : 88) + 30)));
      plot.redraw();
      const nF = S.order.length, fDone = Math.min(S.fi, nF), bDone = S.bi === null ? 0 : nF - 1 - S.bi;
      show(c('fwd'), S.fi < nF); show(c('bwd'), S.fi >= nF && (S.bi === null || S.bi >= 0)); show(c('num'), S.bi !== null && S.bi < 0);
      r('info').innerHTML = explain() + paramTable();
      const root = S.G[S.root];
      r('out').innerHTML = stat(root.done ? num(root.val, 6) : '?', MODES[S.mode].split(',')[0], 'acc') + stat(`${fDone}/${nF}`, 'forward', 'cyan') + stat(`${Math.max(0, bDone)}/${nF}`, 'backward') + stat(num0 == null ? 'belum' : (num0.maxd < 1e-8 ? 'lulus ' : 'gagal ') + sci(num0.maxd, 2), 'cek numerik (h = 10⁻⁵)', num0 == null ? '' : num0.maxd < 1e-8 ? 'good' : 'bad');
    };
    c('fwd').addEventListener('click', () => { const id = core.fwdStep(S); if (id) last = { id, fwd: true }; paint(); });
    c('bwd').addEventListener('click', () => { const res = core.bwdStep(S); if (res) { last = res; S.bwdTouched.add(res.id); res.contrib.forEach((q) => S.bwdTouched.add(q.to)); } paint(); });
    c('all').addEventListener('click', () => { while (core.fwdStep(S)); let res; while ((res = core.bwdStep(S))) { last = res; S.bwdTouched.add(res.id); res.contrib.forEach((q) => S.bwdTouched.add(q.to)); } paint(); });
    c('reset').addEventListener('click', () => { fresh(false); paint(); });
    c('num').addEventListener('click', () => { num0 = core.numCheck(S, 1e-5); VAI.toast(`Selisih maksimum backprop vs beda-tengah: ${sci(num0.maxd, 2)}`); paint(); });
    c('mode').addEventListener('change', () => { overrides = {}; fresh(true); fillLeafSel(); paint(); });
    c('leaf').addEventListener('change', syncVal);
    c('val').addEventListener('change', () => { const k = c('leaf').value, v = parseFloat(String(c('val').value).replace(',', '.')); if (!Number.isFinite(v)) { VAI.toast('Nilai daun harus angka'); syncVal(); return; } if (v === curVal(k)) return; overrides[k] = v; fresh(true); paint(); });
    c('rumus').addEventListener('change', () => plot.redraw());
    fresh(true); fillLeafSel(); paint();
  });

  /* =====================================================================
     LAB 2 — Lanskap loss 3D & lintasan optimizer
     ===================================================================== */
  const LRS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.19, 0.2, 0.21, 0.3, 0.5, 0.9, 0.99, 1, 1.01, 1.05, 1.5, 2];
  const OPTS = [['sgd', 'SGD', '--muted'], ['momentum', 'Momentum', '--cyan'], ['adam', 'Adam', '--orange'], ['adamw', 'AdamW', '--green']];
  VAI.lab('lab-lanskap-loss-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const lrIdx = { sgd: LRS.indexOf(0.05), momentum: LRS.indexOf(0.05), adam: LRS.indexOf(0.1), adamw: LRS.indexOf(0.1) };
    let surf = 'mangkuk', start = null, res = {}, grp = null, hover = null, meta = null;
    const v = V3.create(host, { height: 440, grid: false, camera: [5, 5.2, 7.5], help: 'Seret: putar · Scroll: zoom · Klik permukaan: titik awal baru' });
    const lossP = Plot.mount(r('loss'), ({ ctx, w, h, theme }) => {
      if (!meta) return;
      const S = core.SURF[surf], series = OPTS.filter(([k]) => res[k]).map(([k, nm, col]) => ({ k, nm, col: theme[col.slice(2)] || theme.ink2, y: res[k].traj.map((p) => Math.max(1e-12, p[2] - S.fmin)) }));
      const n = +c('steps').value, ys = series.flatMap((s) => s.y.filter(Number.isFinite)), hi = Math.min(1e8, Math.max(10, ...ys) * 2);
      const leg = series.map((s) => ({ label: s.nm, color: s.col, dash: s.k === 'adamw' ? [6, 3] : null })), rowsL = Plot.legendRows(ctx, leg, w - 60, theme).length;
      const a = Plot.area(w, h, { l: 50, r: 12, t: 14 + 16 * rowsL, b: 34 }), yt = []; for (let k = -12; k <= Math.log10(hi); k += 3) yt.push(10 ** k);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, n], y: [1e-12, hi], ylog: true, yticks: yt, yfmt: p10, xlabel: 'langkah', theme });
      series.forEach((s) => Plot.line(ctx, null, s.y, sx, sy, { color: s.col, width: 1.8, clip: a, dash: s.k === 'adamw' ? [6, 3] : null }));
      Plot.legendWrap(ctx, leg, 54, 14, w - 60, theme);
      Plot.text(ctx, 'loss − loss minimum (log)', a.x1 - 2, a.y0 + 12, { theme, size: 11, align: 'right', color: theme.muted });
    }, { height: 210 });
    const toWorld = (x, y, f) => { const { x0, x1, y0, y1, sizeX, sizeZ, hmax, H } = meta; return [-sizeX / 2 + ((x - x0) / (x1 - x0)) * sizeX, (H * Math.log10(1 + Math.max(0, f - meta.fmin))) / hmax + 0.05, sizeZ / 2 - ((y - y0) / (y1 - y0)) * sizeZ]; };
    const inDom = (x, y) => meta && x >= meta.x0 && x <= meta.x1 && y >= meta.y0 && y <= meta.y1;
    const buildSurface = () => {
      if (!v) return;
      v.clear(); grp = null;
      const S = core.SURF[surf], [[x0, x1], [y0, y1]] = S.dom, sizeX = 8, sizeZ = (8 * (y1 - y0)) / (x1 - x0), N = 64, Z = [];
      let hmax = 0;
      for (let i = 0; i < N; i++) { const row = [], y = y0 + (i / (N - 1)) * (y1 - y0); for (let j = 0; j < N; j++) { const x = x0 + (j / (N - 1)) * (x1 - x0), q = Math.log10(1 + Math.max(0, S.f(x, y) - S.fmin)); row.push(q); hmax = Math.max(hmax, q); } Z.push(row); }
      meta = { x0, x1, y0, y1, sizeX, sizeZ, hmax, H: 2.6, fmin: S.fmin, N };
      v.surface(Z, { sizeX, sizeZ, height: 2.6, vmin: 0, vmax: hmax, cmap: 'viridis', opacity: 0.88, wire: true, tip: (row, col) => { const y = y0 + (row / (N - 1)) * (y1 - y0), x = x0 + (col / (N - 1)) * (x1 - x0); hover = [x, y]; return `<b>x = ${nf(x, 2)}, y = ${nf(y, 2)}</b><br>loss = ${num(S.f(x, y), 4)}<br><small>klik untuk titik awal</small>`; }, onClick: () => { if (hover) { start = hover.slice(); runAll(); } } });
      S.mins.forEach((m) => { const p = toWorld(m[0], m[1], S.f(m[0], m[1])); v.sphere({ r: 0.09, pos: p, color: '--yellow' }); });
      v.label('minimum', toWorld(S.mins[0][0], S.mins[0][1], S.f(S.mins[0][0], S.mins[0][1])).map((q, i) => (i === 1 ? q - 0.35 : i === 2 ? q + 0.9 : q)), { cls: 'small' });
      v.fit(null, 0.92);
    };
    const runAll = () => {
      const S = core.SURF[surf], st = start || S.start, n = +c('steps').value, wd = +c('wd').value;
      res = {}; OPTS.forEach(([k]) => { if (c('o-' + k).checked) res[k] = core.runOpt(surf, k, LRS[lrIdx[k]], n, wd, st); });
      if (v) {
        if (grp) { grp.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }); grp.parent && grp.parent.remove(grp); }
        grp = v.group();
        v.sphere({ r: 0.1, pos: toWorld(st[0], st[1], S.f(st[0], st[1])), color: '--ink', parent: grp });
        OPTS.forEach(([k, , col]) => {
          if (!res[k]) return;
          const pts = []; for (const p of res[k].traj) { if (!inDom(p[0], p[1]) || !Number.isFinite(p[2])) break; pts.push(toWorld(p[0], p[1], p[2])); }
          if (pts.length >= 2) v.tube(pts, { radius: 0.035, color: col, parent: grp, segments: Math.min(1600, pts.length * 6) });
          const endp = pts[pts.length - 1]; if (endp) v.sphere({ r: 0.085, pos: endp, color: col, parent: grp });
        });
      }
      lossP.redraw();
      const items = OPTS.filter(([k]) => res[k]).map(([k, nm]) => { const R = res[k], p = R.traj[R.traj.length - 1]; return stat(R.exploded > 0 ? `meledak @${R.exploded}` : num(p[2], 6), `${nm} · loss akhir`, R.exploded > 0 ? 'bad' : k === 'adam' ? 'acc' : k === 'adamw' ? 'good' : k === 'momentum' ? 'cyan' : ''); });
      r('out').innerHTML = items.join('') || stat('–', 'tidak ada optimizer dipilih');
      const tgt = c('target').dataset.value || 'sgd', lam = S.lam;
      r('info').innerHTML = `<h4>Learning rate tiap optimizer</h4><table>${OPTS.map(([k, nm]) => { const R = res[k], p = R ? R.traj[R.traj.length - 1] : null; return `<tr><td>${k === tgt ? '▶ ' : ''}${nm}</td><td><code>${nf(LRS[lrIdx[k]], 3)}</code></td><td>${p && R.exploded < 0 ? `(${nf(p[0], 3)}; ${nf(p[1], 3)})` : R ? 'meledak' : '—'}</td></tr>`; }).join('')}</table><p class="small muted mb0">Batas stabil SGD di permukaan ini: lr &lt; 2/λ<sub>maks</sub> = ${nf(2 / lam, 2)}.${start ? ' Titik awal: klik permukaan (sekarang (' + nf(st[0], 2) + '; ' + nf(st[1], 2) + ')).' : ''}</p>`;
    };
    const syncLr = () => { const tgt = c('target').dataset.value || 'sgd'; c('lr').value = lrIdx[tgt]; VAI.refreshControls(el); paintLr(); };
    const paintLr = () => { const o = c('lr').parentElement.querySelector('output'); if (o) o.textContent = nf(LRS[+c('lr').value], 3); };
    c('surf').addEventListener('change', () => { surf = c('surf').value; start = null; buildSurface(); runAll(); });
    c('target').addEventListener('change', syncLr);
    c('lr').addEventListener('input', () => { paintLr(); lrIdx[c('target').dataset.value || 'sgd'] = +c('lr').value; });
    const deb = VAI.debounce(runAll, 60);
    ['lr', 'wd', 'steps'].forEach((k) => c(k).addEventListener('input', deb));
    OPTS.forEach(([k]) => c('o-' + k).addEventListener('change', runAll));
    c('reset').addEventListener('click', () => { start = null; lrIdx.sgd = LRS.indexOf(0.05); lrIdx.momentum = LRS.indexOf(0.05); lrIdx.adam = LRS.indexOf(0.1); lrIdx.adamw = LRS.indexOf(0.1); c('wd').value = 0.1; c('steps').value = 300; syncLr(); runAll(); });
    buildSurface(); syncLr(); runAll();
  });

  /* =====================================================================
     LAB 3 — Autograd mini
     ===================================================================== */
  VAI.lab('lab-micrograd', (el) => {
    const { c, r } = kit(el); let G = null, err = null, didBwd = false, vals = {};
    const plot = Plot.mount(r('graf'), ({ ctx, w, h, theme }) => {
      if (!G) return;
      if (err) { Plot.text(ctx, err, 12, 26, { theme, size: 13, color: theme.red, weight: 600 }); return; }
      const nodes = G.B.nodes, depth = new Map(); nodes.forEach((v) => depth.set(v, v.ins.length ? 1 + Math.max(...v.ins.map((q) => depth.get(q))) : 0));
      const D = Math.max(...depth.values()) + 1, colsN = Array.from({ length: D }, () => []); nodes.forEach((v) => colsN[depth.get(v)].push(v));
      const narrow = w < 560, bw = Math.min(118, (w - 16) / D - (narrow ? 6 : 14)), bh = narrow ? 44 : 50, rowsMax = Math.max(...colsN.map((q) => q.length));
      const pos = new Map(), H = h - 20 - bh, slot = rowsMax > 1 ? H / (rowsMax - 1) : 0, xOf = (d) => 8 + bw / 2 + (D > 1 ? (d / (D - 1)) * (w - 16 - bw) : (w - 16 - bw) / 2);
      const avgY = (v) => v.ins.reduce((t, q) => t + pos.get(q)[1], 0) / Math.max(1, v.ins.length);
      colsN.forEach((col, d) => { if (d > 0) col.sort((p, q) => avgY(p) - avgY(q)); const off = rowsMax > 1 ? ((rowsMax - col.length) * slot) / 2 : H / 2; col.forEach((v, i) => pos.set(v, [xOf(d), 10 + bh / 2 + off + i * slot])); });
      nodes.forEach((v) => v.ins.forEach((q, k) => { const [x0, y0] = pos.get(q), [x1, y1] = pos.get(v), off = v.ins[0] === v.ins[1] ? (k ? 10 : -10) : 0; ctx.strokeStyle = theme.line2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0 + bw / 2, y0); ctx.quadraticCurveTo((x0 + x1) / 2, (y0 + y1) / 2 + off * 2, x1 - bw / 2, y1); ctx.stroke(); }));
      const fs = narrow ? 10 : 11;
      nodes.forEach((v) => {
        const [cx, cy] = pos.get(v), x = cx - bw / 2, y = cy - bh / 2, isVar = v.op === 'var', isC = v.op === 'const', bad = !Number.isFinite(v.data);
        ctx.fillStyle = theme.panel2; Plot.rrect(ctx, x, y, bw, bh, isVar || isC ? 4 : 14); ctx.fill();
        ctx.lineWidth = v === G.B.out ? 2 : 1.2; ctx.strokeStyle = bad ? theme.red : isVar ? theme.cyan : isC ? theme.line2 : v === G.B.out ? theme.accent : theme.violet; Plot.rrect(ctx, x + 0.5, y + 0.5, bw - 1, bh - 1, isVar || isC ? 4 : 14); ctx.stroke();
        Plot.text(ctx, Plot.fitText(ctx, [v.label], bw - 6, { size: fs, weight: 700, mono: true, theme }), cx, y + 13, { theme, size: fs, align: 'center', mono: true, weight: 700, color: theme.ink });
        Plot.text(ctx, (narrow ? '' : 'data ') + num(v.data, 4), cx, y + (narrow ? 27 : 29), { theme, size: fs, align: 'center', mono: true, color: bad ? theme.red : theme.cyan });
        Plot.text(ctx, didBwd ? (narrow ? 'g ' : 'grad ') + num(v.grad, 4) : (narrow ? 'g ·' : 'grad ·'), cx, y + bh - 6, { theme, size: fs, align: 'center', mono: true, color: didBwd ? theme.red : theme.muted });
      });
    }, { height: 280 });
    const preset = () => core.MICRO[+c('ex').value];
    const varTable = (names) => {
      const box = r('vars'); box.innerHTML = names.map((n) => `<label class="ctrl"><span><code>${esc(n)}</code></span><input type="number" step="any" data-var="${esc(n)}" value="${vals[n] == null ? 1 : vals[n]}" aria-label="nilai ${esc(n)}"></label>`).join('') || '<p class="small muted mb0">Tidak ada variabel.</p>';
    };
    const build = (runBwd) => {
      err = null; didBwd = false;
      try {
        const ast = core.parse(c('expr').value), names = core.varsOf(ast);
        names.forEach((n) => { if (vals[n] == null) vals[n] = 1; });
        if (!r('vars').querySelector('[data-var]') || names.join() !== [...r('vars').querySelectorAll('[data-var]')].map((q) => q.dataset.var).join()) varTable(names);
        G = { B: core.buildValues(ast, vals), names, ast };
        if (runBwd) { core.backwardValues(G.B.out); didBwd = true; }
      } catch (e) { err = 'Galat: ' + e.message; G = G || { B: { nodes: [] } }; }
      const rows = err ? 1 : Math.max(...(() => { const d = new Map(); G.B.nodes.forEach((v) => d.set(v, v.ins.length ? 1 + Math.max(...v.ins.map((q) => d.get(q))) : 0)); const cnt = {}; d.forEach((x) => { cnt[x] = (cnt[x] || 0) + 1; }); return Object.values(cnt); })());
      const bhh = plot.w < 560 ? 44 : 50; plot.setHeight(err ? 80 : Math.max(180, Math.min(560, 30 + bhh + (rows - 1) * (bhh + 12))));
      plot.redraw(); report();
    };
    const report = () => {
      if (err) { r('info').innerHTML = `<h4>Ekspresi belum bisa dibangun</h4><p class="mb0">${esc(err)}</p>`; r('out').innerHTML = stat('–', 'keluaran'); return; }
      const out = G.B.out.data, warn = G.B.nodes.some((v) => !Number.isFinite(v.data)) ? '<p class="small" style="color:var(--red);margin:6px 0 0">Ada NaN/Inf: cek log bilangan ≤ 0 atau pembagian dengan 0.</p>' : '';
      if (!didBwd) { r('info').innerHTML = `<h4>Graf dibangun</h4><p class="mb0">${G.B.nodes.length} simpul. Klik <b>Backward</b> untuk mengisi semua gradien sekaligus.</p>${warn}`; r('out').innerHTML = stat(num(out, 6), 'keluaran (forward)', 'acc') + stat(String(G.B.nodes.length), 'simpul'); return; }
      const p = preset(), norm = (s) => s.replace(/\s+/g, ''), same = p && norm(p.e) === norm(c('expr').value) && Object.keys(p.v).every((k) => Math.abs((vals[k] == null ? NaN : vals[k]) - p.v[k]) < 1e-12) && G.names.length === Object.keys(p.v).length;
      let badge, rows;
      if (same) {
        const dOut = Math.abs(out - p.out), dG = Math.max(...Object.keys(p.g).map((k) => Math.abs(G.B.leaves[k].grad - p.g[k]))), ok = dOut < 5e-7 && dG < 5e-7;
        badge = `<span class="badge ${ok ? 'green' : 'red'}">${ok ? 'cocok PyTorch' : 'beda ' + sci(Math.max(dOut, dG), 2)}</span>`;
        rows = Object.keys(p.g).map((k) => `<tr><td><code>${esc(k)}</code></td><td><code>${num(G.B.leaves[k].grad, 6)}</code></td><td><code>${num(p.g[k], 6)}</code></td></tr>`).join('');
        r('info').innerHTML = `<h4>Gradien vs PyTorch ${badge}</h4><table><tr><td></td><td>JS</td><td>torch</td></tr>${rows}</table><p class="small muted mb0">Nilai torch tersimpan: torch 2.16.0 float64, dibulatkan 6 desimal (R05).</p>${warn}`;
      } else {
        let maxd = 0, nbad = 0; rows = G.names.map((k) => { const h = 1e-6 * Math.max(1, Math.abs(vals[k])), up = Object.assign({}, vals), dn = Object.assign({}, vals); up[k] += h; dn[k] -= h; let g; try { g = (core.buildValues(G.ast, up).out.data - core.buildValues(G.ast, dn).out.data) / (2 * h); } catch (e) { g = NaN; } const d = Math.abs(g - G.B.leaves[k].grad) / Math.max(1, Math.abs(g)); if (Number.isFinite(d)) maxd = Math.max(maxd, d); else nbad++; return `<tr><td><code>${esc(k)}</code></td><td><code>${num(G.B.leaves[k].grad, 6)}</code></td><td><code>${num(g, 6)}</code></td></tr>`; }).join('');
        badge = nbad ? '<span class="badge red">tak bisa dicek: NaN/Inf</span>' : `<span class="badge ${maxd < 1e-5 ? 'green' : 'red'}">${maxd < 1e-5 ? 'cocok beda-tengah' : 'beda ' + sci(maxd, 2)}</span>`;
        r('info').innerHTML = `<h4>Gradien vs beda-tengah ${badge}</h4><table><tr><td></td><td>backprop</td><td>numerik</td></tr>${rows}</table><p class="small muted mb0">Ekspresi kustom: tidak ada nilai PyTorch tersimpan, jadi dicek dengan (f(x+h) − f(x−h))/2h.</p>${warn}`;
      }
      r('out').innerHTML = stat(num(out, 6), 'keluaran', 'acc') + stat(String(G.B.nodes.length), 'simpul') + stat(same ? 'PyTorch' : 'beda-tengah', 'pembanding', 'cyan');
    };
    const loadPreset = () => { const p = preset(); c('expr').value = p.e; vals = Object.assign({}, p.v); r('vars').innerHTML = ''; build(true); };
    c('ex').addEventListener('change', loadPreset);
    c('build').addEventListener('click', () => build(false));
    c('bwd').addEventListener('click', () => build(true));
    c('expr').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); build(true); } });
    r('vars').addEventListener('change', (e) => { const n = e.target.dataset && e.target.dataset.var; if (!n) return; const v = parseFloat(String(e.target.value).replace(',', '.')); if (!Number.isFinite(v)) { VAI.toast('Nilai variabel harus angka'); e.target.value = vals[n]; return; } vals[n] = v; build(didBwd); });
    c('ex').value = '1'; loadPreset();
  });

  /* =====================================================================
     LAB 4 — Anatomi Adam
     ===================================================================== */
  VAI.lab('lab-adam-anatomi', (el) => {
    const { c, r } = kit(el); let st = null;
    const plot = Plot.mount(r('panel'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const n = st.g.length, BOT = 36, ph = (h - BOT - 6) / 4, xs = Array.from({ length: n }, (_, i) => i + 1);
      const panel = (k, title, series, opt = {}) => {
        const top = 6 + k * ph, a = { x0: 58, x1: w - 12, y0: top + 22, y1: top + ph - (k === 3 ? 2 : 8) }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
        const all = series.flatMap((s) => Array.from(s.y)).filter(Number.isFinite); let lo = Math.min(0, ...all), hi = Math.max(0, ...all, ...(opt.ref || []));
        if (opt.sym) { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1; lo = -m; hi = m; } if (hi - lo < 1e-30) hi = lo + 1; const pad = (hi - lo) * 0.08;
        const { sx, sy } = Plot.axes(ctx, a, { x: [0.5, n + 0.5], y: [lo - (lo < 0 ? pad : 0), hi + pad], theme, yticks: 3, xticks: k === 3 ? 6 : [] });
        (opt.ref || []).forEach((v, i) => { ctx.save(); ctx.strokeStyle = i ? theme.red : theme.ink2; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(a.x0, sy(v)); ctx.lineTo(a.x1, sy(v)); ctx.stroke(); ctx.restore(); });
        series.forEach((s) => { if (s.bars) { const bw = Math.max(1, a.w / n - 1.5); for (let i = 0; i < n; i++) { const y = sy(s.y[i]), y0 = sy(0); ctx.fillStyle = s.col; ctx.globalAlpha = 0.8; ctx.fillRect(sx(i + 1) - bw / 2, Math.min(y, y0), bw, Math.abs(y0 - y) || 0.5); ctx.globalAlpha = 1; } } else Plot.line(ctx, xs, Array.from(s.y), sx, sy, { color: s.col, width: s.w || 1.8, dash: s.dash, clip: a }); });
        Plot.text(ctx, title, a.x0 + 2, top + 13, { theme, size: 11.5, weight: 650, color: theme.ink2 });
        if (opt.legend) { let lx = a.x1 - 4; opt.legend.slice().reverse().forEach(([lab, col]) => { ctx.font = `500 11px ${theme.font}`; const tw = ctx.measureText(lab).width; Plot.text(ctx, lab, lx, top + 13, { theme, size: 11, align: 'right', color: col }); lx -= tw + 14; }); }
        if (k === 3) Plot.text(ctx, 'langkah t', a.x0 + a.w / 2, a.y1 + 31, { theme, size: 11.5, align: 'center', color: theme.ink2 });
      };
      const T = st.tr, bc = st.bc;
      panel(0, 'gradien gₜ', [{ y: st.g, col: theme.cyan, bars: true }], { sym: true });
      panel(1, bc ? 'momen pertama: m (abu) dan m̂ (aksen)' : 'momen pertama m (tanpa koreksi)', [{ y: T.m, col: theme.muted, dash: bc ? [4, 3] : null }].concat(bc ? [{ y: T.mh, col: theme.accent }] : []), { sym: true });
      panel(2, bc ? '√v (abu) dan √v̂ (aksen)' : '√v (tanpa koreksi)', [{ y: T.v.map(Math.sqrt), col: theme.muted, dash: bc ? [4, 3] : null }].concat(bc ? [{ y: T.vh.map(Math.sqrt), col: theme.accent }] : []));
      panel(3, 'langkah / lr', [{ y: T.step.map((s) => s / st.lr), col: theme.green, w: 2 }], { ref: [1, (1 - st.b1) / Math.sqrt(1 - st.b2)], sym: true, legend: [['acuan 1', theme.ink2], [`batas ${nf((1 - st.b1) / Math.sqrt(1 - st.b2), 3)}`, theme.red]] });
    }, { height: 500 });
    const compute = () => {
      const kind = c('ser').value, scale = 10 ** +c('skala').value, lr = 10 ** +c('lr').value, b1 = +c('b1').value, b2 = +c('b2').value, eps = 10 ** +c('eps').value, bc = c('bc').checked;
      const g = core.adamSeries(kind, 60, scale), tr = core.adamTrace(g, { lr, b1, b2, eps, bc });
      st = { g, tr, lr, b1, b2, bc }; plot.redraw();
      let mx = 0; tr.step.forEach((s) => { mx = Math.max(mx, Math.abs(s) / lr); });
      r('out').innerHTML = stat(nf(tr.step[0] / lr, 4), 'langkah₁ / lr', 'acc') + stat(nf(tr.step[1] / lr, 4), 'langkah₂ / lr') + stat(nf(tr.meanAbs, 4), 'rata-rata |langkah| / lr', 'cyan') + stat(nf(mx, 4), 'maks |langkah| / lr', mx > 1.01 ? 'bad' : 'good') + stat(num(g[0], 4), 'g₁');
    };
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 5 — Learning-rate schedule
     ===================================================================== */
  const TS = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000];
  VAI.lab('lab-lr-schedule', (el) => {
    const { c, r } = kit(el); let st = null;
    const plot = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const { cfg, lr } = st, two = cfg.shape === 'onecycle', a = Plot.area(w, two ? h * 0.66 : h, { l: 60, r: 14, t: 24, b: 36 }), T = cfg.T;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, T - 1], y: [0, cfg.lrMax * 1.08], xlabel: 'langkah t', theme, xthin: true });
      const step = Math.max(1, Math.floor(T / (a.w * 2))), xs = [], ys = []; for (let t = 0; t < T; t += step) { xs.push(t); ys.push(lr[t]); } xs.push(T - 1); ys.push(lr[T - 1]);
      ctx.save(); ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); xs.forEach((x, i) => ctx.lineTo(sx(x), sy(ys[i]))); ctx.lineTo(sx(T - 1), sy(0)); ctx.closePath(); ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.16; ctx.fill(); ctx.restore();
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.accent, width: 2, clip: a });
      if (cfg.W > 0 && cfg.shape !== 'konstan' && cfg.shape !== 'onecycle') { Plot.vline(ctx, a, sx(cfg.W), theme.cyan, [4, 4]); Plot.text(ctx, 'W', sx(cfg.W) + 4, a.y0 + 12, { theme, size: 11.5, color: theme.cyan, weight: 650 }); }
      if (cfg.noclamp && cfg.shape === 'cosine') { const tm = cfg.W + Math.max(1, Math.round((T - cfg.W) / 2)); Plot.vline(ctx, a, sx(tm), theme.red, [4, 4]); Plot.text(ctx, 'T_max', sx(tm) + 4, a.y0 + 26, { theme, size: 11.5, color: theme.red, weight: 650 }); }
      Plot.text(ctx, `luas Σ lr = ${num(st.area, 5)} (${nf(st.area / (cfg.lrMax * T), 4)} × konstan)`, a.x1 - 4, a.y0 + 12, { theme, size: 12, align: 'right', color: theme.ink2, weight: 600 });
      if (two) {
        const b = Plot.area(w, h * 0.34, { l: 60, r: 14, t: 18, b: 30 }); b.y0 += h * 0.66; b.y1 += h * 0.66;
        const ax = Plot.axes(ctx, b, { x: [0, T - 1], y: [0.83, 0.97], theme, yticks: [0.85, 0.9, 0.95], xthin: true }), ms = xs.map((t) => core.momAt(t, cfg));
        Plot.line(ctx, xs, ms, ax.sx, ax.sy, { color: theme.cyan, width: 2, clip: b });
        Plot.text(ctx, 'momentum (OneCycleLR)', b.x0 + 4, b.y0 + 10, { theme, size: 11.5, color: theme.cyan, weight: 650 });
      }
    }, { height: 280 });
    const cfgOf = () => {
      const shape = c('bentuk').value, T = TS[+c('T').value], W = shape === 'konstan' || shape === 'onecycle' ? 0 : Math.round((+c('W').value / 100) * T), lrMax = 10 ** +c('lrmax').value, lrMin = (lrMax * +c('lrmin').value) / 100;
      return { shape, T, W, lrMax, lrMin, wsd: +c('wsd').value, pct: +c('pct').value, noclamp: c('noclamp').checked, conv: c('konv').checked ? 't' : 't1' };
    };
    const compute = () => {
      const cfg = cfgOf();
      show(ctrlOf(c('W')), cfg.shape !== 'konstan' && cfg.shape !== 'onecycle'); show(ctrlOf(c('lrmin')), cfg.shape !== 'konstan' && cfg.shape !== 'onecycle');
      show(ctrlOf(c('wsd')), cfg.shape === 'wsd'); show(ctrlOf(c('pct')), cfg.shape === 'onecycle'); show(ctrlOf(c('noclamp')), cfg.shape === 'cosine'); show(ctrlOf(c('konv')), cfg.shape !== 'konstan' && cfg.shape !== 'onecycle');
      const o = c('T').parentElement.querySelector('output'); if (o) o.textContent = cfg.T.toLocaleString('id-ID');
      const wo = c('W').parentElement.querySelector('output'); if (wo) wo.textContent = `${c('W').value}% = ${cfg.W.toLocaleString('id-ID')} langkah`;
      const S = core.schedule(cfg); st = { cfg, lr: S.lr, area: S.area };
      plot.setHeight(cfg.shape === 'onecycle' ? 420 : 330); plot.redraw();
      const zero = Array.from(S.lr.slice(0, Math.max(1, cfg.W))).filter((v) => v === 0).length;
      r('out').innerHTML = stat(num(S.area, 5), 'luas Σ lr(t)', 'acc') + stat(nf(S.area / (cfg.lrMax * cfg.T), 4), 'relatif terhadap konstan', 'cyan') + stat(num(S.lr[0], 4), 'lr₀') + stat(num(S.lr[cfg.T - 1], 4), `lr di t = ${(cfg.T - 1).toLocaleString('id-ID')}`) + (zero ? stat(String(zero), 'langkah ber-lr 0', 'bad') : '');
    };
    el.addEventListener('input', VAI.debounce(compute, 16));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 6 — Inisialisasi & aliran gradien (simulasi float64)
     ===================================================================== */
  VAI.lab('lab-inisialisasi-gradien', (el) => {
    const { c, r } = kit(el); let st = null, sel = null; const cache = new Map();
    const logChart = (role, key, title) => Plot.mount(r(role), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const y = Array.from(st[key]).map((v) => Math.max(1e-300, v)), fin = y.filter((v) => Number.isFinite(v) && v > 1e-300);
      const lo = Math.min(1e-2, ...fin) / 10, hi = Math.max(100, ...fin) * 10, l0 = Math.floor(Math.log10(lo)), l1 = Math.ceil(Math.log10(hi)), stp = Math.max(1, Math.ceil((l1 - l0) / 6)), yt = []; for (let k = l0; k <= l1; k += stp) yt.push(10 ** k);
      const a = Plot.area(w, h, { l: 56, r: 10, t: 24, b: 34 }), { sx, sy } = Plot.axes(ctx, a, { x: [1, st.L], y: [10 ** l0, 10 ** l1], ylog: true, yticks: yt, yfmt: p10, xlabel: 'layer', theme });
      const yb0 = sy(Math.min(10, 10 ** l1)), yb1 = sy(Math.max(0.1, 10 ** l0)); ctx.fillStyle = theme.green; ctx.globalAlpha = 0.1; ctx.fillRect(a.x0, Math.max(a.y0, yb0), a.w, Math.min(a.y1, yb1) - Math.max(a.y0, yb0)); ctx.globalAlpha = 1;
      Plot.line(ctx, Array.from({ length: st.L }, (_, i) => i + 1), y, sx, sy, { color: key === 'std' ? theme.cyan : theme.red, width: 2, clip: a });
      if (sel) { Plot.vline(ctx, a, sx(sel), theme.accent, [3, 3]); }
      Plot.text(ctx, title, a.x0 + 4, a.y0 + 11, { theme, size: 12, weight: 650, color: theme.ink2 });
      Plot.text(ctx, 'pita sehat 0,1–10', a.x1 - 4, a.y0 + 11, { theme, size: 11, align: 'right', color: theme.green });
      const under = y.findIndex((v) => v <= 1e-300); if (under > -1) Plot.text(ctx, `underflow mulai layer ${under + 1}`, a.x1 - 4, a.y0 + 26, { theme, size: 11, align: 'right', color: theme.red, weight: 600 });
    }, { height: 240 });
    const pStd = logChart('std', 'std', 'std aktivasi per layer'), pG = logChart('grad', 'gn', 'norma gradien ‖∂L/∂Wₗ‖');
    const pH = Plot.mount(r('hist'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const l = sel || st.L, vals = st.H[l], hs = Plot.histogram(vals, { bins: 48, density: false }), a = Plot.area(w, h, { l: 56, r: 10, t: 22, b: 32 });
      const xr = [hs.x[0] - hs.w / 2, hs.x[hs.x.length - 1] + hs.w / 2], { sx, sy } = Plot.axes(ctx, a, { x: xr, y: [0, hs.max * 1.1], theme, yticks: 3, xticks: 4, xfmt: (v) => num(v, 2) });
      hs.y.forEach((cnt, i) => { const x0 = sx(hs.x[i] - hs.w / 2), x1 = sx(hs.x[i] + hs.w / 2); ctx.fillStyle = theme.cyan; ctx.globalAlpha = 0.75; ctx.fillRect(x0, sy(cnt), Math.max(1, x1 - x0 - 1), sy(0) - sy(cnt)); ctx.globalAlpha = 1; });
      const zeros = Array.from(vals).filter((v) => v === 0).length;
      Plot.text(ctx, `histogram aktivasi layer ${l} (2.048 nilai)${zeros ? ` · ${Math.round((100 * zeros) / vals.length)}% tepat nol` : ''}`, a.x0 + 4, a.y0 + 10, { theme, size: 12, weight: 650, color: theme.ink2 });
    }, { height: 170 });
    const pick = (p, e) => { const pt = p.pos(e), a = Plot.area(p.w, p.h, { l: 56, r: 10, t: 24, b: 34 }); if (pt.x < a.x0 || pt.x > a.x1) return; sel = Math.max(1, Math.min(st.L, Math.round(1 + ((pt.x - a.x0) / a.w) * (st.L - 1)))); pStd.redraw(); pG.redraw(); pH.redraw(); };
    [pStd, pG].forEach((p) => p.canvas.addEventListener('click', (e) => pick(p, e)));
    const compute = () => {
      const cfg = { init: c('init').value, act: c('act').dataset.value || 'relu', res: c('res').checked, norm: c('norm').checked, L: +c('L').value, seed: +c('seed').value }, key = JSON.stringify(cfg);
      st = cache.get(key) || core.initSim(cfg); cache.set(key, st); if (cache.size > 40) cache.delete(cache.keys().next().value);
      if (sel && sel > st.L) sel = null;
      pStd.redraw(); pG.redraw(); pH.redraw();
      const L = st.L, at = (arr, k) => arr[Math.min(L, k) - 1], ratio = Math.pow(st.std[L - 1] / st.std[0], 1 / Math.max(1, L - 1)), s = st.std[L - 1];
      let gmax = 0, gmin = Infinity; for (let l = 0; l < L; l++) { gmax = Math.max(gmax, st.gn[l]); gmin = Math.min(gmin, st.gn[l]); } const gr = gmax / Math.max(1e-300, gmin);
      const dx = !Number.isFinite(s) || s > 1e3 ? ['sinyal meledak', 'bad'] : s < 1e-3 ? ['sinyal mati', 'bad'] : gmax < 1e-3 ? ['gradien hilang', 'bad'] : gr > 100 ? [st.gn[0] > st.gn[L - 1] ? 'gradien meledak ke arah input' : 'gradien menghilang ke arah input', 'bad'] : gr > 10 ? [`waspada: gradien ×${num(gr, 1)} antar layer`, 'acc'] : ['sehat', 'good'];
      r('out').innerHTML = stat(`${num(at(st.std, 1), 3)} / ${num(at(st.std, 10), 3)} / ${num(s, 3)}`, `std layer 1 / 10 / ${L}`, 'cyan') + stat(`${num(at(st.gn, 1), 3)} / ${num(at(st.gn, 10), 3)} / ${num(st.gn[L - 1], 3)}`, `norma gradien 1 / 10 / ${L}`, 'acc') + stat('×' + num(ratio, 3), 'faktor std per layer (rata-rata geometrik)') + stat(dx[0], 'diagnosis', dx[1]);
    };
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 7 — Overfitting & regularisasi (training live, NN.mlp)
     ===================================================================== */
  VAI.lab('lab-overfit', (el) => {
    const { c, r } = kit(el), V = core.overfitData(200, 999), MAX = 3000;
    let net = null, D = null, step = 0, hist = [], running = false, visible = true, best = null, stopped = '';
    const fitP = Plot.mount(r('fit'), ({ ctx, w, h, theme }) => {
      if (!net) return;
      const items = [{ label: 'model', color: theme.accent }, { label: 'sin 3x', color: theme.ink2, dash: [5, 4] }, { label: 'latih', color: theme.cyan, mark: 'dot' }, { label: 'validasi', color: theme.muted, mark: 'dot' }], rowsL = Plot.legendRows(ctx, items, w - 46, theme).length;
      const a = Plot.area(w, h, { l: 40, r: 10, t: 14 + 16 * rowsL, b: 38 }), { sx, sy } = Plot.axes(ctx, a, { x: [-1, 1], y: [-2, 2], theme, xlabel: 'x' });
      const xs = [], yt = []; for (let i = 0; i <= 120; i++) { const x = -1 + i / 60; xs.push(x); yt.push(Math.sin(3 * x)); }
      Plot.line(ctx, xs, yt, sx, sy, { color: theme.ink2, dash: [5, 4], width: 1.4, clip: a });
      const P = new Float32Array(V.n * 2); for (let i = 0; i < V.n; i++) { P[2 * i] = V.x[i]; P[2 * i + 1] = V.y[i]; } Plot.scatter(ctx, P, sx, sy, { n: V.n, r: 1.6, color: theme.muted, alpha: 0.55, clip: a });
      net.eval(); const ym = Array.from(net.forward(Float32Array.from(xs), xs.length)); net.train();
      Plot.line(ctx, xs, ym, sx, sy, { color: theme.accent, width: 2.2, clip: a });
      const T = new Float32Array(D.n * 2); for (let i = 0; i < D.n; i++) { T[2 * i] = D.x[i]; T[2 * i + 1] = D.y[i]; } Plot.scatter(ctx, T, sx, sy, { n: D.n, r: 3.6, color: theme.cyan, alpha: 1, clip: a });
      Plot.legendWrap(ctx, items, 42, 14, w - 46, theme);
    }, { height: 300 });
    const curveP = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!net) return;
      const items = [{ label: 'train MSE', color: theme.cyan }, { label: 'val MSE', color: theme.accent }, { label: 'val minimum', color: theme.yellow, mark: 'box' }], rowsL = Plot.legendRows(ctx, items, w - 56, theme).length;
      const a = Plot.area(w, h, { l: 50, r: 10, t: 14 + 16 * rowsL, b: 38 }), { sx, sy } = Plot.axes(ctx, a, { x: [0, MAX], y: [1e-4, 2], ylog: true, yticks: [1e-4, 1e-3, 1e-2, 0.1, 1], xlabel: 'langkah', theme, xthin: true });
      ctx.save(); ctx.strokeStyle = theme.ink2; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(a.x0, sy(0.09)); ctx.lineTo(a.x1, sy(0.09)); ctx.stroke(); ctx.restore();
      Plot.text(ctx, 'lantai noise 0,09', a.x1 - 4, sy(0.09) - 4, { theme, size: 10.5, align: 'right', color: theme.ink2 });
      if (hist.length) { const xs = hist.map((q) => q[0]); Plot.line(ctx, xs, hist.map((q) => Math.max(1e-4, q[1])), sx, sy, { color: theme.cyan, width: 1.8, clip: a }); Plot.line(ctx, xs, hist.map((q) => q[2]), sx, sy, { color: theme.accent, width: 2, clip: a }); }
      if (best) { const x = sx(best[0]), y = sy(best[1]); ctx.fillStyle = theme.yellow; ctx.beginPath(); ctx.moveTo(x, y - 9); ctx.lineTo(x - 6, y - 19); ctx.lineTo(x + 6, y - 19); ctx.closePath(); ctx.fill(); }
      Plot.legendWrap(ctx, items, 52, 14, w - 56, theme);
    }, { height: 300 });
    const read = () => {
      const lastH = hist[hist.length - 1];
      r('out').innerHTML = stat(step.toLocaleString('id-ID'), 'langkah', 'acc') + stat(lastH ? nf(lastH[1], 4) : '–', 'train MSE', 'cyan') + stat(lastH ? nf(lastH[2], 4) : '–', 'val MSE') + stat(best ? `${nf(best[1], 4)} @ ${best[0].toLocaleString('id-ID')}` : '–', 'val minimum @ langkah', 'good') + stat(lastH ? nf(lastH[2] - lastH[1], 4) : '–', 'celah val − train', lastH && lastH[2] - lastH[1] > 0.1 ? 'bad' : '') + (stopped ? stat(stopped, 'early stopping', 'good') : '');
    };
    const evalNow = () => { const tr = core.mseOf(net, D), va = core.mseOf(net, V); hist.push([step, tr, va]); if (!best || va < best[1]) best = [step, va, net.clone()]; };
    const reset = () => {
      running = false; c('run').textContent = 'Mulai'; stopped = '';
      D = core.overfitData(+c('n').value, 5); net = core.overfitNet(+c('drop').value); step = 0; hist = []; best = null; evalNow();
      fitP.redraw(); curveP.redraw(); read();
    };
    const finish = (why) => { running = false; c('run').textContent = 'Lanjutkan'; if (why === 'early' && best) { net.copyFrom(best[2]); stopped = `langkah ${step.toLocaleString('id-ID')} → bobot langkah ${best[0].toLocaleString('id-ID')}`; } if (step >= MAX) c('run').textContent = 'Selesai'; fitP.redraw(); curveP.redraw(); read(); };
    const loop = () => {
      if (!running || !visible) return;
      const lr = +c('lr').value, wd = +c('wd').value, t0 = performance.now();
      while (step < MAX && performance.now() - t0 < 12) { for (let k = 0; k < 10; k++) { core.trainStep(net, D, lr, wd); step++; } evalNow(); if (c('stop').checked && best && step - best[0] >= 300) { finish('early'); return; } }
      fitP.redraw(); curveP.redraw(); read();
      if (step >= MAX) { finish('max'); return; }
      requestAnimationFrame(loop);
    };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) requestAnimationFrame(loop); }).observe(el);
    c('run').addEventListener('click', () => { if (step >= MAX) return; running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('reset').addEventListener('click', reset);
    ['n', 'drop'].forEach((k) => c(k).addEventListener('change', reset));
    ['wd', 'lr'].forEach((k) => c(k).addEventListener('change', () => { if (!running && step > 0) reset(); }));
    reset();
  });

  /* ---------------- selftest: nilai acuan dari riset R05 (§7, sidecar), bukan dari kode lab ---------------- */
  M.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Number.isFinite(got) && Math.abs(got - exp) <= tol });
    const out = [];
    // lab-gd-1d
    const g1 = core.gd1d(0.1, 0, 2), g5 = core.gd1d(0.5, 0, 1), g11 = core.gd1d(1.1, 0, 10);
    out.push(row('lab-gd-1d', 'η 0,1: w₁ = 0,6', g1.w[1], 0.6, 1e-12), row('lab-gd-1d', 'η 0,1: w₂ = 1,08', g1.w[2], 1.08, 1e-12), row('lab-gd-1d', 'η 0,5: w₁ = 3 (satu langkah)', g5.w[1], 3, 1e-12), row('lab-gd-1d', 'η 1,1: |e₁₀| = 3·1,2¹⁰', Math.abs(g11.e[10]), 3 * 1.2 ** 10, 1e-9));
    // lab-backprop-stepper
    const sk = core.runAll(core.graph('skalar')).G;
    out.push(row('lab-backprop-stepper', 'skalar: L = −8', sk.L.val, -8, 1e-12), row('lab-backprop-stepper', 'skalar: ∂L/∂a = 6', sk.a.grad, 6, 1e-12), row('lab-backprop-stepper', 'skalar: ∂L/∂b = −4', sk.b.grad, -4, 1e-12), row('lab-backprop-stepper', 'skalar: ∂L/∂c = −2, ∂L/∂f = 4', sk.c.grad + 10 * sk.f.grad, -2 + 40, 1e-12));
    const after = {}; ['a', 'b', 'c', 'f'].forEach((k) => { after[k] = sk[k].val - 0.01 * sk[k].grad; });
    out.push(row('lab-backprop-stepper', 'satu langkah lr 0,01: L = −8,726304', core.lossOf('skalar', after), -8.726304, 1e-6));
    const ne = core.runAll(core.graph('neuron')).G;
    out.push(row('lab-backprop-stepper', 'neuron: o = 0,707107', ne.o.val, 0.707107, 1e-6), row('lab-backprop-stepper', 'neuron: ∂o/∂x₁ = −1,5', ne.x1.grad, -1.5, 1e-6), row('lab-backprop-stepper', 'neuron: ∂o/∂w₁ = 1, ∂o/∂b = 0,5', ne.w1.grad + 10 * ne.b.grad, 1 + 5, 1e-5));
    const ml = core.runAll(core.graph('mlp')), mg = ml.G;
    out.push(row('lab-backprop-stepper', 'MLP 2-2-1: o = 0,596686', mg.o.val, 0.596686, 1e-6), row('lab-backprop-stepper', 'MLP 2-2-1: L = 0,081331', mg.L.val, 0.081331, 1e-6), row('lab-backprop-stepper', 'MLP: ∂L/∂u₁ = −0,123019', mg.u1.grad, -0.123019, 1e-6), row('lab-backprop-stepper', 'MLP: ∂L/∂V₁[2,2] = −1,107264', mg.V22.grad, -1.107264, 1e-6), row('lab-backprop-stepper', 'MLP: ∂L/∂V₂ = [−0,336225; −0,117491]', mg.W1.grad + mg.W2.grad, -0.336225 - 0.117491, 2e-6), row('lab-backprop-stepper', 'MLP: ∂L/∂c₂ = −0,403314', mg.c2.grad, -0.403314, 1e-6));
    out.push(row('lab-backprop-stepper', 'cek numerik MLP (h = 1e-5): selisih < 1e-8', core.numCheck(ml, 1e-5).maxd < 1e-8 ? 1 : 0, 1, 0), row('lab-backprop-stepper', 'simpul dipakai dua kali: a·a + a, grad 7', core.runAll(core.graph('ganda')).G.a.grad, 7, 1e-12));
    // lab-lanskap-loss-3d
    const at = (s, o, lr, n, k) => core.runOpt(s, o, lr, n).traj[k];
    let p = at('mangkuk', 'sgd', 0.05, 1, 1); out.push(row('lab-lanskap-loss-3d', 'mangkuk t=1 SGD (−1,25; 1,85)', Math.abs(p[0] + 1.25) + Math.abs(p[1] - 1.85), 0, 1e-9));
    p = at('mangkuk', 'adam', 0.1, 1, 1); out.push(row('lab-lanskap-loss-3d', 'mangkuk t=1 Adam (−1,4; 1,9)', Math.abs(p[0] + 1.4) + Math.abs(p[1] - 1.9), 0, 1e-6));
    p = at('mangkuk', 'adamw', 0.1, 1, 1); out.push(row('lab-lanskap-loss-3d', 'mangkuk t=1 AdamW (−1,385; 1,88)', Math.abs(p[0] + 1.385) + Math.abs(p[1] - 1.88), 0, 1e-6));
    p = at('mangkuk', 'momentum', 0.05, 3, 3); out.push(row('lab-lanskap-loss-3d', 'mangkuk t=3 momentum (−0,215; 1,229)', Math.abs(p[0] + 0.215) + Math.abs(p[1] - 1.229), 0, 1e-6));
    p = at('mangkuk', 'adamw', 0.1, 300, 300); out.push(row('lab-lanskap-loss-3d', 'mangkuk t=300 AdamW x = 0,962462 (bias decay)', p[0], 0.962462, 1e-6), row('lab-lanskap-loss-3d', 'mangkuk t=300 AdamW loss 0,001492', p[2], 0.001492, 1e-6));
    p = at('lembah', 'sgd', 0.05, 300, 300); out.push(row('lab-lanskap-loss-3d', 'lembah t=300 SGD loss 0,039531', p[2], 0.039531, 1e-6));
    p = at('lembah-rotasi', 'adam', 0.1, 300, 300); out.push(row('lab-lanskap-loss-3d', 'lembah-rotasi t=300 Adam loss 0,087777', p[2], 0.087777, 1e-6));
    p = at('lembah-rotasi', 'sgd', 0.05, 300, 300); out.push(row('lab-lanskap-loss-3d', 'lembah-rotasi t=300 SGD loss 0,011118', p[2], 0.011118, 1e-6));
    p = at('lembah-rotasi', 'adamw', 0.1, 300, 300); out.push(row('lab-lanskap-loss-3d', 'lembah-rotasi t=300 AdamW loss 0,041827', p[2], 0.041827, 1e-6));
    const esc1 = (o, lr) => core.runOpt('pelana', o, lr, 2000).traj.findIndex((q) => Math.abs(q[1]) > 1);
    out.push(row('lab-lanskap-loss-3d', 'pelana: langkah pertama |y| > 1 (SGD 52)', esc1('sgd', 0.05), 52, 0), row('lab-lanskap-loss-3d', 'pelana: momentum 19', esc1('momentum', 0.05), 19, 0), row('lab-lanskap-loss-3d', 'pelana: Adam 11', esc1('adam', 0.1), 11, 0));
    out.push(row('lab-lanskap-loss-3d', 'pelana: AdamW berakhir di y = 1,406589', core.runOpt('pelana', 'adamw', 0.1, 300).traj[300][1], 1.406589, 1e-6), row('lab-lanskap-loss-3d', 'mangkuk SGD lr 1,05: loss t=30 = 8,5·1,21³⁰', core.runOpt('mangkuk', 'sgd', 1.05, 30).traj[30][2], 8.5 * 1.21 ** 30, 1e-6));
    // lab-micrograd
    core.MICRO.forEach((q) => { const e = core.evalExpr(q.e, q.v), dg = Math.max(...Object.keys(q.g).map((k) => Math.abs(e.grad[k] - q.g[k]))); out.push(row('lab-micrograd', `${q.e}: keluaran & grad = PyTorch`, Math.abs(e.out - q.out) + dg, 0, 1e-6)); });
    out.push(row('lab-micrograd', 'presedensi: -a**2 dengan a = 2 → −4', core.evalExpr('-a**2', { a: 2 }).out, -4, 1e-12), row('lab-micrograd', 'relu di 0: gradien 0 (seperti PyTorch)', core.evalExpr('relu(a)', { a: 0 }).grad.a, 0, 0));
    // lab-adam-anatomi
    const tr = (k, o) => core.adamTrace(core.adamSeries(k, 60), Object.assign({ lr: 0.01 }, o || {}));
    const kc = tr('konstan'), kb = tr('besar'), nz = tr('berderau'), jr = tr('jarang');
    out.push(row('lab-adam-anatomi', 'konstan 0,5: maks |langkah − 0,01|', Math.max(...Array.from(kc.step, (s) => Math.abs(s - 0.01))), 0, 1e-9), row('lab-adam-anatomi', 'konstan 50: langkah₆₀ = 0,01', kb.step[59], 0.01, 1e-9));
    out.push(row('lab-adam-anatomi', 'berderau: g₁ = 0,886385', core.adamSeries('berderau', 60)[0], 0.886385, 1e-6), row('lab-adam-anatomi', 'berderau: langkah₂ = 0,00870771', nz.step[1], 0.00870771, 1e-8), row('lab-adam-anatomi', 'berderau: langkah₁₁ = 0,00372254', nz.step[10], 0.00372254, 1e-8), row('lab-adam-anatomi', 'berderau: rata-rata |langkah|/lr = 0,2661', nz.meanAbs, 0.2661, 5e-5));
    out.push(row('lab-adam-anatomi', 'jarang: langkah₂ = 0,00670058', jr.step[1], 0.00670058, 1e-8), row('lab-adam-anatomi', 'jarang: m̂₂ = 0,94736842', jr.mh[1], 0.94736842, 1e-8), row('lab-adam-anatomi', 'jarang: v̂₂ = 1,9989995', jr.vh[1], 1.9989995, 1e-6), row('lab-adam-anatomi', 'jarang: rata-rata 0,3202', jr.meanAbs, 0.3202, 5e-5));
    out.push(row('lab-adam-anatomi', 'tanpa koreksi bias t=1: langkah/lr = 3,162', tr('konstan', { bc: false }).step[0] / 0.01, 3.162, 5e-4), row('lab-adam-anatomi', 'g = 10⁻⁹: langkah₁/lr = 0,0909', tr('kecil').step[0] / 0.01, 0.090909, 1e-5));
    // lab-lr-schedule
    const cw = { shape: 'cosine', T: 1000, W: 100, lrMax: 1e-3, lrMin: 1e-4, conv: 't' }, Sw = core.schedule(cw).lr;
    out.push(row('lab-lr-schedule', 'warmup+cosine lr₀ = 0', Sw[0], 0, 0), row('lab-lr-schedule', 'lr₅₀ = 5·10⁻⁴', Sw[50], 5e-4, 1e-15), row('lab-lr-schedule', 'lr₁₀₁ = 9,999973·10⁻⁴', Sw[101], 9.999973e-4, 1e-10), row('lab-lr-schedule', 'lr₉₉₉ = 1,000027·10⁻⁴', Sw[999], 1.000027e-4, 1e-10), row('lab-lr-schedule', 'luas warmup+cosine 0,54495', core.schedule(cw).area, 0.54495, 1e-6));
    out.push(row('lab-lr-schedule', 'linear ke 0 tanpa warmup: luas 0,5005', core.schedule({ shape: 'linear', T: 1000, W: 0, lrMax: 1e-3, lrMin: 0 }).area, 0.5005, 1e-9), row('lab-lr-schedule', 'konstan: luas 1,0', core.schedule({ shape: 'konstan', T: 1000, W: 0, lrMax: 1e-3 }).area, 1, 1e-9));
    const oc = { shape: 'onecycle', T: 100, lrMax: 1e-2, pct: 0.3 }, So = core.schedule(oc);
    out.push(row('lab-lr-schedule', 'OneCycle lr₀ = 4·10⁻⁴', So.lr[0], 4e-4, 1e-12), row('lab-lr-schedule', 'OneCycle lr₃₀ = 9,994965·10⁻³', So.lr[30], 9.994965e-3, 1e-9), row('lab-lr-schedule', 'OneCycle lr₅₀ = 7,938935·10⁻³', So.lr[50], 7.938935e-3, 1e-9), row('lab-lr-schedule', 'OneCycle lr₉₉ = 4·10⁻⁸', So.lr[99], 4e-8, 1e-12), row('lab-lr-schedule', 'OneCycle momentum t=30 = 0,8501', core.momAt(30, oc), 0.8501, 5e-5), row('lab-lr-schedule', 'OneCycle luas 0,501001', So.area, 0.501001, 1e-6));
    const nc = core.schedule({ shape: 'cosine', T: 20, W: 0, lrMax: 1, lrMin: 0, noclamp: true }).lr;
    out.push(row('lab-lr-schedule', 'cosine tanpa clamp T_max = 10: t=11 → 0,0245', nc[11], 0.0245, 5e-5), row('lab-lr-schedule', 'cosine tanpa clamp: t=10 → 0', nc[10], 0, 1e-12));
    // lab-inisialisasi-gradien
    const raw = core.initRaw(7);
    out.push(row('lab-inisialisasi-gradien', 'RNG: X[0,0] = 2,759373', raw.X[0], 2.759373, 1e-6), row('lab-inisialisasi-gradien', 'RNG: G[0,2] = −1,377604', raw.G[2], -1.377604, 1e-6), row('lab-inisialisasi-gradien', 'RNG: W₁[0,1] = −1,196517', raw.W[0][1], -1.196517, 1e-6));
    const rel = (a, b) => Math.abs(a - b) / Math.abs(b), sim = (o) => core.initSim(Object.assign({ L: 50, seed: 7 }, o));
    const he = sim({ init: 'he', act: 'relu' }), xr = sim({ init: 'xavier', act: 'relu' }), nt = sim({ init: 'normal1', act: 'tanh' }), rn = sim({ init: 'he', act: 'relu', res: true }), rnn = sim({ init: 'he', act: 'relu', res: true, norm: true }), kn = sim({ init: 'kecil', act: 'relu', norm: true });
    out.push(row('lab-inisialisasi-gradien', 'He + ReLU: std layer 1/10/50 = 0,8355/0,7454/0,8077', rel(he.std[0], 0.8355) + rel(he.std[9], 0.7454) + rel(he.std[49], 0.8077), 0, 2e-3), row('lab-inisialisasi-gradien', 'He + ReLU: norma gradien 8,736/13,86/11,2', rel(he.gn[0], 8.736) + rel(he.gn[9], 13.86) + rel(he.gn[49], 11.2), 0, 5e-3));
    out.push(row('lab-inisialisasi-gradien', 'Xavier + ReLU: std layer 50 = 2,407·10⁻⁸', rel(xr.std[49], 2.407e-8), 0, 1e-3), row('lab-inisialisasi-gradien', 'N(0,1) + tanh: std layer 1 = 0,9505', rel(nt.std[0], 0.9505), 0, 1e-3), row('lab-inisialisasi-gradien', 'N(0,1) + tanh (rezim kacau): log10 norma gradien layer 1 ≈ 15,6 ± 0,5', Math.log10(nt.gn[0]), Math.log10(3.98e15), 0.5), row('lab-inisialisasi-gradien', 'N(0,1) + tanh: norma gradien layer 50 ≈ 2,906 ± 5%', rel(nt.gn[49], 2.906), 0, 0.05));
    out.push(row('lab-inisialisasi-gradien', 'residual tanpa norm: std layer 50 = 2,636·10¹¹', rel(rn.std[49], 2.636e11), 0, 1e-3), row('lab-inisialisasi-gradien', 'residual + RMSNorm: std 1,294/2,94/5,089', rel(rnn.std[0], 1.294) + rel(rnn.std[9], 2.94) + rel(rnn.std[49], 5.089), 0, 2e-3), row('lab-inisialisasi-gradien', 'std 0,01 + ReLU + RMSNorm: norma gradien 4,435/3,902/9,594', rel(kn.gn[0], 4.435) + rel(kn.gn[9], 3.902) + rel(kn.gn[49], 9.594), 0, 3e-3));
    // lab-overfit
    const d12 = core.overfitData(12, 5), d48 = core.overfitData(48, 5), dv = core.overfitData(200, 999);
    out.push(row('lab-overfit', 'latih n=12: x[0:3] = [0,37955; 0,545487; −0,560474]', Math.abs(d12.x[0] - 0.37955) + Math.abs(d12.x[1] - 0.545487) + Math.abs(d12.x[2] + 0.560474), 0, 3e-6), row('lab-overfit', 'latih n=12: y[0:3] = [1,180243; 1,021541; −1,109555]', Math.abs(d12.y[0] - 1.180243) + Math.abs(d12.y[1] - 1.021541) + Math.abs(d12.y[2] + 1.109555), 0, 3e-6));
    out.push(row('lab-overfit', 'latih n=48: y[0] = 1,206251 (noise sesudah semua x)', d48.y[0], 1.206251, 1e-6), row('lab-overfit', 'validasi: x[0] = 0,939812, y[0] = −0,278839', Math.abs(dv.x[0] - 0.939812) + Math.abs(dv.y[0] + 0.278839), 0, 3e-6));
    const net = core.overfitNet(0); let vmin = Infinity, vend = 0, tend = 0;
    for (let s = 1; s <= 3000; s++) { core.trainStep(net, d12, 0.01, 0); if (s % 10 === 0) { const va = core.mseOf(net, dv); vmin = Math.min(vmin, va); if (s === 3000) { vend = va; tend = core.mseOf(net, d12); } } }
    out.push(row('lab-overfit', 'pola n=12 tanpa regularisasi: val akhir > 1,3 × val minimum', vend > 1.3 * vmin ? 1 : 0, 1, 0), row('lab-overfit', 'pola: train MSE akhir < 0,01 (menghafal)', tend < 0.01 ? 1 : 0, 1, 0));
    return out;
  };
})();
