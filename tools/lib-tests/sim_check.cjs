// Uji SIM (assets/js/lib/sim.js) terhadap sidecar riset: R19 (router MoE), R24 (bandit, DPO, GRPO), R25/R40 (interval,
// Bradley–Terry, Elo), R30 (kalibrasi, risiko–cakupan), R32 (keandalan, graf agent), R33 (antrean jalur), R39 (batching).
// Jalankan dari akar proyek: node tools/lib-tests/sim_check.cjs
const fs = require('fs'), path = require('path');
const G = require('./load.cjs')('sim');
const { SIM } = G, ROOT = path.resolve(__dirname, '../..');
let fail = 0, nCheck = 0;
const ok = (cond, msg, extra) => { nCheck++; if (!cond) { fail++; console.log('  GAGAL:', msg, extra === undefined ? '' : JSON.stringify(extra).slice(0, 500)); } };
const near = (a, b, tol) => Math.abs(a - b) <= tol;
const eqArr = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const nearArr = (a, b, tol) => a.length === b.length && a.every((x, i) => near(x, b[i], tol));
const section = (name, fn) => { const t0 = Date.now(), f0 = fail; try { fn(); } catch (e) { fail++; console.log('  GAGAL (exception):', e.stack.split('\n').slice(0, 4).join(' | ')); } console.log(`${fail === f0 ? 'ok   ' : 'GAGAL'} ${name} (${Date.now() - t0} ms)`); };
const side = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, 'research/data', f), 'utf8'));
const r19 = side('R19-mixture-of-experts.json'), r24 = side('R24-preferensi-rl.json'), r30 = side('R30-halusinasi.json'), r32 = side('R32-agent.json'), r33 = side('R33-harness-agent.json'), r39 = side('R39-inference-serving.json'), r40 = side('R40-evaluasi.json');

section('distribusi: erf, Φ, Φ⁻¹, binomial', () => {
  ok(near(SIM.ci.z(0.95), 1.959963984540054, 1e-12) && near(SIM.ci.z(0.9), 1.6448536269514722, 1e-12) && near(SIM.ci.z(0.99), 2.5758293035489004, 1e-12) && near(SIM.normInv(0.8), 0.8416212335729143, 1e-12), 'kuantil normal', [SIM.ci.z(0.95), SIM.normInv(0.8)]);
  ok(near(SIM.normCdf(1.959963984540054), 0.975, 1e-14) && near(SIM.erfc(5), 1.5374597944280349e-12, 1e-24) && near(SIM.erf(0.5), 0.5204998778130465, 1e-15) && near(SIM.erf(-3), -0.9999779095030014, 1e-15), 'erf/erfc', [SIM.erfc(5), SIM.erf(0.5)]);
  ok(near(SIM.binomCdf(3, 10, 0.5), 176 / 1024, 1e-14) && SIM.binomCdf(10, 10, 0.3) === 1, 'binomCdf');
  ok(near(SIM.normInv(1e-10), -6.361340902404056, 1e-9), 'ekor kiri Φ⁻¹', SIM.normInv(1e-10));
});

section('interval kepercayaan (R25, R40 vektor_uji_statistik)', () => {
  [[29, [0.8333, 0.9941]], [10, [0.1923, 0.5122]], [3, [0.0346, 0.2562]], [0, [0, 0.1135]]].forEach(([k, w]) => { const c = SIM.ci.wilson(k, 30); ok(near(c.lo, w[0], 5e-5) && near(c.hi, w[1], 5e-5), `Wilson ${k}/30`, [c.lo, c.hi]); });
  const S = r40.vektor_uji_statistik;
  for (const c of S.ci_p070) { const wa = SIM.ci.wald(c.p * c.n, c.n), wi = SIM.ci.wilson(c.p * c.n, c.n); ok(near(wa.se, c.se, 5e-7) && near(wa.lo, c.wald[0], 5e-5) && near(wa.hi, c.wald[1], 5e-5) && near(wi.lo, c.wilson[0], 5e-5) && near(wi.hi, c.wilson[1], 5e-5), 'p 0,7 n ' + c.n, [wa, wi]); }
  for (const c of S.berpasangan) { const d = SIM.ci.diff({ n: c.n, mode: 'hitungan', b: c.a_only, c: c.b_only }); ok(near(d.d, c.diff, 1e-12) && near(d.se, c.se, 5e-7) && near(d.p, c.p_norm, 5e-5) && near(d.pMcNemar, c.p_mcnemar, 5e-5), `berpasangan n ${c.n} b ${c.a_only} c ${c.b_only}`, d); }
  const pts = (d) => [d.lo * 100, d.hi * 100];
  let d = SIM.ci.diff({ pA: 0.712, pB: 0.704, n: 500 }); ok(near(d.se, 0.02876, 5e-6) && near(d.z, 0.278, 5e-4) && near(d.p, 0.781, 5e-4) && nearArr(pts(d), [-4.84, 6.44], 5e-3) && d.containsZero, 'n 500 terpisah', d);
  d = SIM.ci.diff({ pA: 0.712, pB: 0.704, n: 2000 }); ok(near(d.se, 0.01438, 5e-6) && near(d.z, 0.556, 5e-4) && near(d.p, 0.578, 5e-4) && nearArr(pts(d), [-2.02, 3.62], 5e-3), 'n 2000 terpisah', d);
  d = SIM.ci.diff({ pA: 0.712, pB: 0.704, n: 500, mode: 'korelasi', rho: 0.5 }); ok(near(d.se, 0.020334, 5e-7) && near(d.z, 0.393, 5e-4) && near(d.p, 0.694, 5e-4) && nearArr(pts(d), [-3.19, 4.79], 5e-3), 'korelasi ρ 0,5', d);
  d = SIM.ci.diff({ n: 10000, mode: 'hitungan', b: 440, c: 360 }); ok(nearArr(pts(d), [0.25, 1.35], 5e-3) && near(d.p, 0.005, 5e-4) && near(d.pMcNemar, 0.005, 5e-4) && !d.containsZero, 'hitungan n 10.000', d);
  d = SIM.ci.diff({ n: 500, mode: 'hitungan', b: 22, c: 18 }); ok(near(d.se, 0.01266, 5e-6) && nearArr(pts(d), [-1.68, 3.28], 5e-3) && near(d.pMcNemar, 0.636, 5e-4), 'hitungan n 500', d);
  d = SIM.ci.diff({ pA: 0.9684, pB: 0.9678, n: 198 }); ok(near(d.se, 0.017662, 5e-7) && near(d.z, 0.034, 5e-4) && near(d.p, 0.973, 5e-4) && nearArr(pts(d), [-3.4, 3.52], 5e-3), 'GPQA Diamond', d);
  const wa = SIM.ci.wald(5, 20), wi = SIM.ci.wilson(5, 20); ok(nearArr([wa.lo, wa.hi], [0.06, 0.44], 5e-4) && nearArr([wi.lo, wi.hi], [0.112, 0.469], 5e-4), 'skor 25%, n 20', [wa, wi]);
  [[0.01, 0, 32644], [0.02, 0, 8077], [0.05, 0, 1248], [0.01, 0.5, 16323], [0.02, 0.5, 4040], [0.05, 0.5, 625], [0.01, 0.3, 22851], [0.01, 0.7, 9795]].forEach(([delta, rho, n]) => ok(SIM.ci.nNeeded({ p: 0.7, delta, rho }) === n, `nPerlu δ ${delta} ρ ${rho}`, SIM.ci.nNeeded({ p: 0.7, delta, rho })));
  ok(SIM.ci.mcnemar(0, 0) === 1, 'McNemar tanpa diskordan = 1');
});

section('Bradley–Terry, bootstrap, Elo (R40 vektor_uji_arena, bt_tiga_model)', () => {
  const r = SIM.rng(42); ok(nearArr([r.uniform(), r.uniform(), r.uniform()], [0.6011037519, 0.448290559, 0.8524657935], 5e-11), 'mulberry32(42)');
  const A = r40.vektor_uji_arena;
  for (const c of A.kasus) {
    const v = SIM.bt.simulate({ theta: A.theta_tersembunyi, N: c.N, bpos: c.bpos, seed: c.seed }), f = SIM.bt(v, 5, c.ci95_theta ? { B: 100, seed: c.seed + 1 } : {});
    const nm = `N ${c.N} b ${c.bpos}`;
    ok(eqArr(f.wins, c.n_menang), nm + ' menang', f.wins);
    ok(nearArr(f.theta, c.theta_mle, 2e-6), nm + ' θ MLE', f.theta);
    ok(nearArr(f.elo, c.elo_m5_1000, 0.051), nm + ' Elo', f.elo);
    if (c.ci95_theta) { ok(f.thetaCI.every((ci, i) => near(ci[0], c.ci95_theta[i][0], 5e-5) && near(ci[1], c.ci95_theta[i][1], 5e-5)), nm + ' CI θ', f.thetaCI); ok(f.rankCI.every((ci, i) => eqArr(ci, c.ci95_rank[i])), nm + ' CI peringkat', f.rankCI); }
    if (c.N === 2000 && c.bpos === 0) { ok(nearArr(SIM.bt.eloOnline(v, 5, { k: 4 }), A.elo_online_k4.fwd, 0.006), 'Elo online maju', SIM.bt.eloOnline(v, 5, { k: 4 })); ok(nearArr(SIM.bt.eloOnline(v.slice().reverse(), 5, { k: 4 }), A.elo_online_k4.rev, 0.006), 'Elo online mundur'); }
  }
  const T = r40.vektor_uji_statistik.bt_tiga_model, ix = { A: 0, B: 1, C: 2 }, votes = [];
  for (const [a, b, wa, wb] of T.pairs) { for (let i = 0; i < wa; i++) votes.push([ix[a], ix[b]]); for (let i = 0; i < wb; i++) votes.push([ix[b], ix[a]]); }
  const f3 = SIM.bt.fit(votes, 3, { iters: 2000 }); ok(nearArr(f3.thetaAnchored, T.theta_mle, 2e-6) && nearArr(f3.elo, T.elo_mle, 0.006), 'tiga model: θ (C = 0) dan Elo', [f3.thetaAnchored, f3.elo]);
});

section('kalibrasi dan risiko–cakupan (R30)', () => {
  const E = r30.ece_contoh, e = SIM.calib.ece(E.data.map((x) => x[0]), E.data.map((x) => x[1] === 1));
  ok(near(e.ece, E.ECE, 5e-5), 'ECE contoh 20 prediksi = 0,2195', e.ece);
  E.bins.forEach((b, i) => ok(e.bins[i].n === b[2] && (b[2] === 0 || (near(e.bins[i].acc, b[3], 5e-4) && near(e.bins[i].conf, b[4], 5e-4))), 'bin ' + i, e.bins[i]));
  const seri = r30.kalibrasi_data.seri, by = (s) => seri.find((x) => x.model.includes(s));
  const chk = (nm, ser, T, want) => { const v = SIM.calib.evaluate(ser.logits, ser.kunci, { T }); ok(near(v.acc, want.acc, 5e-5) && near(v.meanConf, want.conf, 5e-5) && near(v.ece, want.ece, 5e-5) && near(v.nll, want.nll, 5e-5) && (!want.pred || eqArr(v.predCounts, want.pred)), `${nm} T ${T}`, [v.acc, v.meanConf, v.ece, v.nll, v.predCounts]); return v; };
  const q = by('Qwen'), sb = by('SmolLM2-135M (base)'), si = by('Instruct');
  const v1 = chk('Qwen', q, 1, { acc: 0.46, conf: 0.5337, ece: 0.0926, nll: 1.2584, pred: [92, 81, 63, 64] });
  ok(near(v1.brier, 0.6739, 5e-5) && near(SIM.calib.riskCoverage(v1.conf, v1.correct).aurc, 0.3968, 5e-5), 'Qwen Brier dan AURC', [v1.brier, SIM.calib.riskCoverage(v1.conf, v1.correct).aurc]);
  chk('Qwen', q, 1.68, { acc: 0.46, conf: 0.4407, ece: 0.0419, nll: 1.2104 });
  chk('SmolLM2 base', sb, 1, { acc: 0.2433, conf: 0.2984, ece: 0.0551, nll: 1.4039, pred: [166, 5, 73, 56] });
  chk('SmolLM2 Instruct', si, 1, { acc: 0.2667, conf: 0.7329, ece: 0.4662, nll: 2.1455, pred: [299, 0, 0, 1] });
  chk('SmolLM2 Instruct', si, 10, { acc: 0.2667, conf: 0.2977, ece: 0.0311, nll: 1.3949 });
  const even = q.logits.map((_, i) => i).filter((i) => i % 2 === 0), odd = q.logits.map((_, i) => i).filter((i) => i % 2 === 1);
  for (const [nm, s, Tw, e1, e2] of [['Qwen', q, 1.64, 0.1124, 0.0808], ['SmolLM2 base', sb, 4.26, 0.0687, 0.0337], ['Instruct', si, 10, 0.4509, 0.0229]]) {
    const Ts = SIM.calib.fitT(s.logits, s.kunci, { idx: even }), a = SIM.calib.evaluate(s.logits, s.kunci, { idx: odd, T: 1 }).ece, b = SIM.calib.evaluate(s.logits, s.kunci, { idx: odd, T: Ts }).ece;
    ok(near(Ts, Tw, 1e-9) && near(a, e1, 5e-5) && near(b, e2, 5e-5), `split-half ${nm}: T* ${Tw}, ECE ganjil ${e1} → ${e2}`, [Ts, a, b]);
  }
  const P = r30.permukaan_risiko_cakupan;
  for (const [key, [risk, cov]] of Object.entries(P.titik_uji)) { const [, tau, kappa] = key.match(/tau=([\d.]+),kappa=([\d.]+)/).map(Number); const g = SIM.calib.grid({ G: P.G, tau, kappa }); ok(near(g.risk, risk, 5e-5) && near(g.coverage, cov, 5e-5), 'permukaan ' + key, g); }
  for (const [kappa, cov] of Object.entries(P['cakupan_maks_risiko_0.10'])) ok(near(SIM.calib.maxCoverage({ G: P.G, kappa: +kappa, eps: 0.1 }), cov, 5e-5), 'cakupan maks κ ' + kappa, SIM.calib.maxCoverage({ G: P.G, kappa: +kappa, eps: 0.1 }));
});

section('keandalan berantai dan graf agent (R32)', () => {
  for (const r of r32.vektor_uji_keandalan.rows) {
    const f = SIM.reliability.formula(r.p, r.n, r.d, r.r, r.v), nm = `p ${r.p} n ${r.n} d ${r.d} r ${r.r}`;
    ok(near(f.P_berhasil, r.P_berhasil, 5e-7) && near(f.P_salah_diam, r.P_salah_diam, 5e-7) && near(f.P_berhenti, r.P_berhenti, 5e-7) && near(f.E_panggilan, r.E_panggilan, 5e-6) && near(f.E_biaya, r.E_biaya, 5e-6), nm + ' rumus', f);
    const mc = SIM.reliability.monteCarlo(r.p, r.n, r.d, r.r, r.mc_trials, r.mc_seed);
    ok(near(mc.berhasil, r.mc_P_berhasil, 5e-5) && near(mc.salahDiam, r.mc_P_salah_diam, 5e-5) && near(mc.berhenti, r.mc_P_berhenti, 5e-5) && near(mc.calls, r.mc_E_panggilan, 5e-4), nm + ' Monte Carlo seed 32', mc);
  }
  ok(near(0.5 ** (1 / 10), 0.933033, 5e-7) && near(SIM.reliability.formula(0.99, 1, 0.9, 1).P_berhasil, 0.99891, 1e-12), 'vektor tambahan');
  for (const r of r32.vektor_uji_graf.rows) { const x = SIM.agent.exact(r.transisi, r.T); ok(near(x.pDone, r.P_selesai, 5e-7) && near(x.pLimit, r.P_batas, 5e-7) && (r.E_putaran_bila_selesai == null ? x.pDone === 0 : near(x.eTurns, r.E_putaran_bila_selesai, 5e-5)), r.label, x); }
  const g = SIM.agent.graph(), w = SIM.agent.walker(g, { T: 10, n: 4000, seed: 3 }); while (w.active()) w.step();
  ok(near(w.done / 4000, SIM.agent.exact(g, 10).pDone, 0.02), 'walker Monte Carlo ≈ DP', w.done / 4000);
});

section('antrean jalur (R33 vektor_uji_antrean)', () => {
  for (const k of r33.vektor_uji_antrean.kasus) {
    const rep = SIM.lanes({ N: k.N, lanes: k.L, stages: k.tahap.map(([name, minutes, failRate]) => ({ name, minutes, failRate })), stopAfterFails: k.tahap[0][0] === 'build' ? 2 : 3, limit: k.limit, seed: /seed 7/.test(k.kasus) ? 7 : 1 });
    ok(near(rep.makespan, k.makespan, 1e-9) && near(rep.busy, k.busy, 1e-9) && near(rep.idle, k.idle, 1e-9) && rep.finished.length === k.selesai && rep.halted === k.halted && nearArr(rep.limitHits, k.limit_hits, 1e-9), k.kasus, [rep.makespan, rep.busy, rep.idle, rep.finished.length, rep.halted, rep.limitHits]);
    if (k.log) ok(eqArr(rep.log, k.log), k.kasus + ': log persis', rep.log.find((l, i) => l !== k.log[i]));
  }
  for (const [n, L, ds] of [[8, 4, [30, 25]], [47, 2, [140, 40]], [5, 1, [10]]]) ok(near(SIM.lanes({ N: n, lanes: L, stages: ds.map((m, i) => ({ name: 'tahap' + i, minutes: m })) }).makespan, SIM.lanes.formula(n, L, ds), 1e-9), `rumus makespan N ${n} L ${L}`);
});

section('continuous batching (R39 vektor_uji_batching)', () => {
  const V = r39.vektor_uji_batching, req = SIM.batching.requests({ lambda: 20, seed: 7 });
  ok(near(SIM.rng(7).uniform(), V.rng_cek['Rng(7).uniform() pertama'], 5e-13), 'Rng(7) pertama');
  ok(V.permintaan_seed7_lam20_8_pertama.every((x, i) => req[i].arr === x.arr && req[i].p === x.p && req[i].o === x.o), '8 permintaan pertama', req.slice(0, 8));
  const cmp = (nm, got, want) => ok(near(got.throughput, want.throughput_tok_s, 5e-3) && near(got.ttftMean, want.ttft_mean_ms, 5e-3) && near(got.ttftP95, want.ttft_p95_ms, 5e-3) && near(got.latMean, want.lat_mean_ms, 5e-3) && near(got.latP95, want.lat_p95_ms, 5e-3) && near(got.tEnd, want.t_end_ms, 5e-3), nm, [got.throughput, got.ttftMean, got.ttftP95, got.latMean, got.latP95, got.tEnd]);
  for (const c of V.kasus) {
    const R = SIM.batching.requests({ n: c.in.n, lambda: c.in.lam, seed: c.in.seed });
    cmp(`statis λ ${c.in.lam} B ${c.in.bmax}`, SIM.batching.run(R, { policy: 'static', Bmax: c.in.bmax }), c.statis);
    cmp(`continuous λ ${c.in.lam} B ${c.in.bmax}`, SIM.batching.run(R, { policy: 'continuous', Bmax: c.in.bmax }), c.continuous);
  }
  const R1 = SIM.batching.requests({ lambda: 20, seed: 7 });
  cmp('Bmax 1 statis', SIM.batching.run(R1, { policy: 'static', Bmax: 1 }), V.tepi.bmax1_identik.statis);
  cmp('Bmax 1 continuous', SIM.batching.run(R1, { policy: 'continuous', Bmax: 1 }), V.tepi.bmax1_identik.continuous);
  const Rs = SIM.batching.requests({ lambda: 20, seed: 7, pShort: 1.0 });
  cmp('semua pendek statis', SIM.batching.run(Rs, { policy: 'static', Bmax: 32 }), V.tepi.semua_pendek_lam20_bmax32.statis);
  cmp('semua pendek continuous', SIM.batching.run(Rs, { policy: 'continuous', Bmax: 32 }), V.tepi.semua_pendek_lam20_bmax32.continuous);
});

section('router MoE mainan (R19 sim_load_balancing)', () => {
  const opt = (p, seed) => ({ mode: p.mode, score: p.score, k: p.k, normalize: p.normalize, initExpert: p.init_expert, lrR: p.lr_r, lrE: p.lr_e, steps: p.steps, alpha: p.alpha == null ? 0.1 : p.alpha, u: p.u == null ? 0.01 : p.u, seed });
  const t0 = Date.now(); let exactFinal = 0, total = 0;
  for (const [name, pr] of Object.entries(r19.sim_load_balancing.preset)) {
    for (const [sk, h] of Object.entries(pr.hasil)) {
      const seed = +sk.replace('seed', ''), R = SIM.router(opt(pr.param, seed)), s0 = R.step();
      if (h.riwayat) ok(near(s0.mse, h.riwayat[0].mse, 5e-5) && nearArr(s0.load.map((v) => SIM.npRound(v, 3)), h.riwayat[0].beban, 1e-12), `${name} ${sk} langkah 0`, [s0.mse, s0.load]);
      R.run(); const res = R.result(); total++;
      const same = nearArr(res.loadRounded, h.beban_akhir, 1e-12) && res.mati === h.mati && near(res.maxvio, h.maxvio, 1e-12) && near(res.mseFinal, h.mse_akhir, 5e-5); if (same) exactFinal++;
      if (name.startsWith('B_')) ok(res.mati === 0, `${name} ${sk}: 0 expert mati (wajib R19)`, res);
      if (!same) console.log(`  catatan: ${name} ${sk} akhir beda dari acuan Python (mati ${res.mati} vs ${h.mati}; beban ${res.load.map((v) => v.toFixed(3)).join(' ')})`);
    }
  }
  console.log(`  ${exactFinal}/${total} run akhir identik dengan acuan Python (${Date.now() - t0} ms)`);
  ok(exactFinal === total, 'semua run akhir identik dengan acuan Python (beban, expert mati, MaxVio, MSE)');
  ok(eqArr(SIM.router.biasStep([0, 0, 0, 0], [50, 30, 15, 5], 0.001), [-0.001, -0.001, 0.001, 0.001]), 'satu langkah bias');
  ok(near(SIM.router.switchAux([1, 0, 0, 0], [0.7, 0.1, 0.1, 0.1]), 2.8, 1e-12), 'aux Switch runtuh = 2,8');
});

section('RL mainan: bandit, DPO, GRPO (R24)', () => {
  const B = r24.lab_bandit_pg;
  for (const run of B.runs) {
    const b = SIM.bandit({ p: B.p_reward, theta0: B.theta0, lr: run.lr, baseline: run.baseline, seed: run.seed });
    run.first_steps.forEach((s) => { const e = b.step(); ok(near(e.u, s.u, 5e-7) && e.a === s.a && near(e.u2, s.u2, 5e-7) && e.r === s.r && near(e.b, s.b, 1e-12) && nearArr(e.piBefore, s.pi_before, 5e-7), `bandit baseline ${run.baseline} langkah ${s.step}`, e); });
    b.run(run.steps - run.first_steps.length);
    ok(nearArr(b.pi(), run.pi_final, 5e-7) && nearArr(b.theta, run.theta_final, 5e-6), `bandit baseline ${run.baseline}: π sesudah ${run.steps} langkah`, b.pi());
  }
  const pg = r24.pg_tiga_aksi, ex = SIM.bandit.exactGrad(pg.theta, pg.r);
  ok(nearArr(ex.pi, pg.pi, 5e-7) && nearArr(ex.grad, pg.grad_exact, 5e-7) && near(ex.J, pg.ER, 5e-7), 'gradien eksak tiga aksi');
  const det = { kind: 'deterministic' };
  ok(near(SIM.bandit.gradVariance(pg.theta, pg.r, 0, det), pg.var_trace_no_baseline, 5e-6) && near(SIM.bandit.gradVariance(pg.theta, pg.r, pg.ER, det), pg.var_trace_baseline_ER, 5e-6), 'trace varians tiga aksi (reward deterministik)', [SIM.bandit.gradVariance(pg.theta, pg.r, 0, det), SIM.bandit.gradVariance(pg.theta, pg.r, pg.ER, det)]);
  const th = pg.theta.slice(); for (let s = 1; s <= 50; s++) { const g = SIM.bandit.exactGrad(th, pg.r).grad; for (let k = 0; k < 3; k++) th[k] += g[k]; if (s === 5) ok(nearArr(SIM.softmax(th), [0.306964, 0.599427, 0.093609], 5e-7), 'ascent langkah 5'); }
  ok(nearArr(SIM.softmax(th), [0.012157, 0.976956, 0.010888], 5e-7), 'ascent langkah 50');
  const pi0 = SIM.softmax(B.theta0), ER = pi0.reduce((a, v, i) => a + v * B.p_reward[i], 0);
  ok(near(ER, 0.398802, 5e-7) && near(SIM.bandit.gradVariance(B.theta0, B.p_reward, 0), 0.303737, 5e-6) && near(SIM.bandit.gradVariance(B.theta0, B.p_reward, ER), 0.152943, 5e-6), 'varians bandit di θ₀');
  const P1 = r24.dpo_satu_pasangan, dp = SIM.dpo.pair({ logpRefW: P1.logp_ref_w, logpRefL: P1.logp_ref_l, logpW: P1.logp_pi_w, logpL: P1.logp_pi_l, beta: P1.beta });
  ok(near(dp.z, P1.z, 1e-12) && near(dp.loss, P1.loss, 5e-7) && near(dp.rewardW, P1.implicit_reward_w, 1e-12) && near(dp.weight, P1['grad_weight_sigma(-z)'], 5e-7), 'DPO satu pasangan', dp);
  for (const [b, L] of Object.entries(P1.beta_lain)) ok(near(SIM.dpo.pair({ logpRefW: -12, logpRefL: -11, logpW: -11.5, logpL: -11.8, beta: +b }).loss, L, 5e-7), 'DPO β ' + b);
  for (const [key, rows] of Object.entries(r24.lab_dpo.runs)) {
    const [lab, , beta] = key.split('_'), D = SIM.dpo({ beta: +beta, labels: lab });
    let done = 0;
    for (const row of rows) { if (row.step > done) { D.run(row.step - done); done = row.step; } ok(near(D.loss(), row.loss, 5e-6) && nearArr(D.pi(), row.pi, 5e-6) && near(D.kl(), row.KL_ke_ref, 5e-6), `DPO ${key} langkah ${row.step}`, [D.loss(), D.pi(), D.kl()]); }
  }
  for (const a of r24.grpo_advantage.data) { ok(nearArr(SIM.grpo.advantage(a.r, 'trl'), a['A_trl(ddof1,eps1e-4)'], 5e-7) && nearArr(SIM.grpo.advantage(a.r, 'pop'), a.A_pop_eps0, 5e-7), 'advantage ' + a.r.join(','), SIM.grpo.advantage(a.r, 'trl')); }
  const at = [1, 5, 10, 20, 40, 60];
  for (const run of r24.lab_grpo.runs) {
    const Q = SIM.grpo({ G: run.G, seed: run.seed, lr: run.lr }), acc = [];
    for (let s = 1; s <= run.steps; s++) { const e = Q.step(); if (s === 1) { const g = e.groups[1], f = run['first_group_soal_3+4']; ok(eqArr(g.outs, f.outs) && eqArr(g.r, f.r) && nearArr(g.A, f.A, 5e-7) && nearArr(g.grad, f.grad, 5e-7), `GRPO G ${run.G} kelompok pertama 3 + 4`, g); } if (at.includes(s)) acc.push(e.accuracy); }
    ok(nearArr(acc, run.acc_expected_step, 5e-6) && Q.noSignal === run.zero_var_groups && Q.groups === run.total_groups, `GRPO G ${run.G}: akurasi dan kelompok tanpa sinyal ${run.zero_var_groups}/360`, [acc, Q.noSignal]);
  }
});

console.log(fail ? `\n${fail} dari ${nCheck} pemeriksaan GAGAL` : `\nsemua ${nCheck} pemeriksaan lolos`);
process.exitCode = fail ? 1 : 0;
