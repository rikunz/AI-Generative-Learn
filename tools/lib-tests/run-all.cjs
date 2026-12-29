// Jalankan semua uji library (paritas Python/PyTorch dan vektor riset). Pakai: node tools/lib-tests/run-all.cjs
// Keluar 1 bila ada uji yang gagal. Tiap uji juga bisa dijalankan sendiri (node tools/lib-tests/<nama>_check.cjs).
const { spawnSync } = require('child_process'), fs = require('fs'), path = require('path');
const tests = fs.readdirSync(__dirname).filter((f) => f.endsWith('_check.cjs')).sort();
let bad = 0;
for (const t of tests) {
  const t0 = Date.now(), r = spawnSync(process.execPath, [path.join(__dirname, t)], { encoding: 'utf8', maxBuffer: 64 << 20 });
  const last = (r.stdout || '').trim().split('\n').pop();
  if (r.status !== 0) { bad++; console.log((r.stdout || '') + (r.stderr || '')); }
  console.log(`${r.status === 0 ? 'LOLOS' : 'GAGAL'}  ${t.padEnd(16)} ${String(Date.now() - t0).padStart(6)} ms  ${last}`);
}
console.log(bad ? `\n${bad} berkas uji gagal` : `\nsemua ${tests.length} berkas uji lolos`);
process.exitCode = bad ? 1 : 0;
