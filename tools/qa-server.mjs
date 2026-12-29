// Daemon Chrome QA bersama. Dijalankan otomatis oleh browser.mjs; berhenti sendiri setelah 12 menit tanpa pemakai.
// Alasan: di mesin 16 GB ini proses Chrome yang sudah diminta berhenti bisa menggantung beberapa menit,
// jadi meluncurkan Chrome baru untuk setiap pemeriksaan menghabiskan RAM.
import { chromium } from 'playwright-core';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

try { os.setPriority(os.constants.priority.PRIORITY_NORMAL); } catch { /* abaikan */ } // agent berjalan di bawah normal; QA jangan ikut kelaparan
const DIR = path.join(import.meta.dirname, '..', '.work', 'qa'), INFO = path.join(DIR, 'qa-browser.json'), BEAT = path.join(DIR, 'qa-browser.beat'), LOCK = path.join(DIR, 'qa-browser.lock');
fs.mkdirSync(DIR, { recursive: true });
try { fs.closeSync(fs.openSync(LOCK, 'wx')); } catch { if (Date.now() - fs.statSync(LOCK).mtimeMs < 90000) process.exit(0); fs.utimesSync(LOCK, new Date(), new Date()); } // hanya satu daemon yang memulai
const GL = { d3d11: ['--use-angle=d3d11', '--enable-gpu'], swiftshader: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] };
const gl = GL[process.env.QA_GL] ? process.env.QA_GL : 'd3d11';
const server = await chromium.launchServer({ channel: 'chrome', headless: true, timeout: 90000, args: ['--ignore-gpu-blocklist', '--autoplay-policy=no-user-gesture-required', '--allow-file-access-from-files', '--disable-features=MediaRouter', '--force-color-profile=srgb', ...GL[gl]] });
const pid = server.process().pid; let done = false;
const stop = () => { if (done) return; done = true; for (const f of [INFO, LOCK]) try { fs.unlinkSync(f); } catch { /* sudah hilang */ } spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore' }); process.exit(0); };
server.on('close', stop); process.on('SIGTERM', stop); process.on('SIGINT', stop);
fs.writeFileSync(BEAT, ''); fs.writeFileSync(INFO, JSON.stringify({ ws: server.wsEndpoint(), pid, gl, daemon: process.pid, mulai: new Date().toISOString() }));
const t0 = Date.now();
setInterval(() => { let idle = Infinity; try { idle = Date.now() - fs.statSync(BEAT).mtimeMs; } catch { /* berkas detak hilang */ } if (idle > 12 * 60000 || (Date.now() - t0 > 3 * 3600000 && idle > 60000)) stop(); }, 15000); // didaur ulang tiap 3 jam saat senggang
