#!/usr/bin/env node
// collect-facts.mjs — mengumpulkan subbagian "### Fakta lintas modul" dari semua catatan riset
// menjadi _swarm/FACTS-RISET.md, supaya builder cukup `grep` satu berkas.
//
//   node tools/collect-facts.mjs            tulis _swarm/FACTS-RISET.md
//   node tools/collect-facts.mjs --check    hanya laporkan jumlah butir per modul
//
// Hanya catatan berstatus final yang diikutkan. Berkas keluaran adalah TURUNAN.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const P = (...a) => path.join(ROOT, ...a);
const read = (p) => fs.readFileSync(p, 'utf8').replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');
const manifest = JSON.parse(read(P('_swarm', 'modules.json')));

let out = '# Fakta lintas modul dari riset\n\n<!-- TURUNAN: dibuat oleh `node tools/collect-facts.mjs`. Jangan disunting manual; perbaiki di catatan risetnya. -->\n\nSetiap butir berasal dari subbagian "Fakta lintas modul" di §15 catatan riset berstatus final. Bila dua modul bertentangan, yang benar ditetapkan orchestrator di `_swarm/FACTS.md`.\n';
let total = 0;
const report = [];
for (const m of manifest.modules) {
  const file = P(m.research);
  if (!fs.existsSync(file)) continue;
  const raw = read(file);
  if (!/Status:\s*final/.test(raw.split('\n').slice(0, 6).join('\n'))) continue;
  const i = raw.search(/^### Fakta lintas modul/m);
  if (i < 0) { report.push(`${m.code}: tanpa subbagian fakta`); continue; }
  const rest = raw.slice(i).split('\n').slice(1);
  const stop = rest.findIndex((l) => /^#{1,3} /.test(l));
  const items = (stop < 0 ? rest : rest.slice(0, stop)).filter((l) => /^\s*[-*] /.test(l) && !/tidak ada/i.test(l));
  report.push(`${m.code}: ${items.length} butir`);
  if (!items.length) continue;
  total += items.length;
  out += `\n## ${m.code} — ${m.title}\n\nSumber: \`${m.research}\`\n\n${items.join('\n')}\n`;
}

console.log(report.join('\n') || 'belum ada catatan riset final');
console.log(`${total} butir fakta`);
if (!process.argv.includes('--check')) { fs.writeFileSync(P('_swarm', 'FACTS-RISET.md'), out, 'utf8'); console.log('tulis _swarm/FACTS-RISET.md'); }
