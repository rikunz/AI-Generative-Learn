// Akses ke Chrome QA bersama (lihat qa-server.mjs). openBrowser() menyambung ke daemon, atau menyalakannya bila belum ada.
// QA_GL=swiftshader (sebelum daemon menyala) memaksa render WebGL perangkat lunak; default GPU lewat ANGLE D3D11.
import { chromium } from 'playwright-core';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const DIR = path.join(import.meta.dirname, '..', '.work', 'qa'), INFO = path.join(DIR, 'qa-browser.json'), BEAT = path.join(DIR, 'qa-browser.beat');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const info = () => { try { return JSON.parse(fs.readFileSync(INFO, 'utf8')); } catch { return null; } };
const beat = () => { try { fs.writeFileSync(BEAT, String(process.pid)); } catch { /* abaikan */ } };

export async function openBrowser() {
  let started = false;
  for (const t0 = Date.now(); Date.now() - t0 < 120000; await sleep(500)) {
    const q = info();
    if (q) {
      try {
        const browser = await chromium.connect(q.ws, { timeout: 15000 });
        beat(); const iv = setInterval(beat, 20000); iv.unref();
        // menutup koneksi menutup semua konteks milik klien ini; Chrome-nya tetap hidup untuk agent lain
        return { browser, pid: q.pid, gl: q.gl, close: async () => { clearInterval(iv); beat(); await Promise.race([browser.close().catch(() => {}), sleep(4000)]); } };
      } catch { try { process.kill(q.daemon, 0); } catch { try { fs.unlinkSync(INFO); fs.unlinkSync(path.join(DIR, 'qa-browser.lock')); } catch { /* daemon lain sudah membersihkan */ } } }
    } else if (!started) { started = true; spawn(process.execPath, [path.join(import.meta.dirname, 'qa-server.mjs')], { detached: true, stdio: 'ignore', windowsHide: true }).unref(); }
  }
  throw new Error('Chrome QA tidak bisa dinyalakan dalam 120 detik');
}

const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==', 'base64');
/** Halaman kursus harus utuh tanpa internet: permintaan http(s) (mis. thumbnail YouTube) dijawab lokal supaya QA tidak menunggu jaringan. */
export async function offline(ctx) {
  ctx.setDefaultTimeout(100000); // mesin bisa sangat sibuk (8 agent + pemakaian user)
  const urls = [];
  await ctx.route(/^https?:/, (r) => { urls.push(r.request().url()); return r.request().resourceType() === 'image' ? r.fulfill({ status: 200, contentType: 'image/png', body: PNG }) : r.fulfill({ status: 204, body: '' }); });
  return urls;
}
