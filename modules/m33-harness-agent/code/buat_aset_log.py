"""Bangun aset log-swarm-kursus (milik M33) dari log tiga kursus.  [dijalankan]

Jalankan dari folder ini:  python buat_aset_log.py
Masukan:
  * research/data/R33-harness-agent.json  (sidecar riset R33, 24 Des 2026): durasi riset/build AI Voice,
    build AI Image, gelombang riset 1-4 proyek ini, insiden.
  * _swarm/LOG.md proyek ini (dibaca 26 Des 2026): gelombang riset 5-7 dan build gelombang 1-5, ditranskripsi
    di bawah dengan nomor baris LOG sebagai rujukan. Durasi dihitung ulang dari jam mulai/selesai.
Keluaran: assets/models/log-swarm-kursus.js  ->  VAI.assets['log-swarm-kursus'].
Tanpa data pribadi: tidak ada nama orang, path mesin, atau aplikasi pribadi; hanya angka operasi swarm.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
side = json.loads((ROOT / "research/data/R33-harness-agent.json").read_text(encoding="utf-8"))


def menit(a, b):
    """Selisih jam 'HH:MM' -> menit (melewati tengah malam bila perlu)."""
    h1, m1 = map(int, a.split(":"))
    h2, m2 = map(int, b.split(":"))
    d = (h2 * 60 + m2) - (h1 * 60 + m1)
    return d + 1440 if d < 0 else d


# ---------------------------------------------------------------- riset proyek ini: gelombang 1-7 (4 jalur)
riset = []
for r in side["log_gelombang_aigen"]["baris"]:               # gelombang 1-4 dari sidecar
    riset.append({k: r[k] for k in ("gelombang", "run", "modul", "N", "mulai", "selesai", "menit", "agent", "tool_call", "token_juta", "verifikasi")})
# gelombang 5-7: _swarm/LOG.md baris 28, 30, 32 (24 Des 2026)
riset += [
    dict(gelombang=5, run="wf_5f27e7b4-7b9", modul="M26-M33", N=8, mulai="14:46", selesai="16:37", agent=16, tool_call=1364, token_juta=5.6,
         verifikasi="8x lolos-dengan-perbaikan; 1-5 dari 30-40 klaim salah"),
    dict(gelombang=6, run="wf_5f825e48-409", modul="M34-M39", N=6, mulai="16:39", selesai="18:16", agent=12, tool_call=888, token_juta=4.0,
         verifikasi="6x lolos-dengan-perbaikan; 1-7 dari 25-43 klaim salah"),
    dict(gelombang=7, run="wf_8e76c532-fd9", modul="M40-M46", N=7, mulai="18:17", selesai="20:13", agent=14, tool_call=1187, token_juta=5.0,
         verifikasi="7x lolos-dengan-perbaikan; 1-5 dari 31-45 klaim salah"),
]
for r in riset:
    m = menit(r["mulai"], r["selesai"])
    assert r.get("menit", m) == m, (r["gelombang"], r.get("menit"), m)
    r["menit"] = m
    r["rumus_55"] = -(-r["N"] // 4) * 55                      # ceil(N/4) * (30 + 25), perkiraan PLAN §5

# ---------------------------------------------------------------- build proyek ini (4 jalur sejak 24 Des 21:48)
build = [  # _swarm/LOG.md baris 35-36, 40, 54, 56, 71-73, 81, 86-87
    dict(gelombang=1, run="wf_d636d1cf-56a", modul="M00-M05", N=6, jalur=4, mulai="24 Des 21:55", selesai="25 Des 00:48", menit=menit("21:55", "00:48"),
         agent=12, token_juta=6.93, catatan="semua review lolos-dengan-perbaikan"),
    dict(gelombang=2, run="wf_b3f53830-0fb", modul="M06-M13", N=8, jalur=4, mulai="25 Des 00:48", selesai="25 Des 03:51", menit=menit("00:48", "03:51"),
         agent=16, token_juta=9.2, catatan="semua review lolos-dengan-perbaikan"),
    dict(gelombang=3, run="wf_adb74cc3-69a", modul="M14-M21", N=8, jalur=4, mulai="25 Des 03:51", selesai="25 Des 21:47", menit=None,
         agent=None, token_juta=None,
         catatan="terbagi tiga oleh limit: 5 jam (10 panggilan builder gagal, halted ±6 menit, 0 modul selesai; dilanjutkan 04:21) "
                 "dan mingguan 06:50 (build M19-M21 + review M18 gagal; dilanjutkan 20:40). Resume dengan args sama melayani 9 hasil "
                 "lama dari cache; bagian malam 7 agent baru, ±3,13 juta token, ±62 menit"),
    dict(gelombang=4, run="wf_158fe655-b3e", modul="M22-M25", N=4, jalur=4, mulai="25 Des ±21:54", selesai="25 Des 23:37", menit=103,
         agent=8, token_juta=4.73, tool_call=1169, catatan="±103 menit menurut LOG; semua review lolos-dengan-perbaikan"),
    dict(gelombang=5, run="wf_3e0723c2-eaf", modul="M26-M33", N=8, jalur=4, mulai="25 Des 23:37", selesai=None, menit=None,
         agent=None, token_juta=None, catatan="sedang berjalan saat aset ini dibuat; modul M33 dibangun di run ini"),
]

# ---------------------------------------------------------------- insiden (sidecar + LOG proyek ini)
jenis = {  # klasifikasi: komponen harness yang gagal
    "limit-20-agent": "anggaran", "ram-8-agent": "anggaran", "limit-ai-image": "anggaran", "scratch-timpa": "kepemilikan",
    "venv-turun-versi": "lingkungan bersama", "glosarium-ganda": "kepemilikan", "regresi-css": "verifikasi",
    "kerja-ganda": "kepemilikan", "proses-4-8gb": "anggaran", "angka-riset-vs-skrip": "verifikasi",
}
insiden = [dict(r, jenis=jenis[r["id"]]) for r in side["insiden_swarm"]["baris"]]
insiden += [  # _swarm/LOG.md baris 56, 62, 71-73
    dict(id="limit-5-jam-build", kursus="AI Generative", waktu="25 Des ±03:57 (reset 04:20)", jenis="anggaran",
         kejadian="build gelombang 3, 4 jalur: 10 panggilan builder (M14-M18, termasuk lanjutan) gagal 'hit your 5-hour limit'; "
                  "skrip berhenti sendiri setelah ±6 menit; 0 modul selesai, tidak ada berkas modul setengah jadi",
         perbaikan="tunggu reset, lalu resumeFromRunId dengan args yang sama"),
    dict(id="editan-library-paralel", kursus="AI Generative", waktu="25 Des 05:24-05:25", jenis="lingkungan bersama",
         kejadian="orchestrator menyunting viz3d.js saat 4 builder bekerja; komentar // di tengah baris tunggal merusak berkas ±1 menit; "
                  "probe builder M17 dan review M15 melihat pageerror sementara",
         perbaikan="komentar blok; sintaks dicek di berkas sementara sebelum menimpa library bersama"),
    dict(id="limit-mingguan-build", kursus="AI Generative", waktu="25 Des 06:50 -> 20:40", jenis="anggaran",
         kejadian="limit mingguan: build M19-M21 (+ lanjutan) dan review M18 gagal; run berhenti; berkas parsial M19-M21 dibiarkan",
         perbaikan="resume dengan args sama: 9 hasil lama dari cache, tanpa panggilan selesai yang diulang; M20 dilanjutkan CONTINUE MODE"),
]

aset = {
    "format": "log-swarm-kursus-v1",
    "meta": {
        "sumber": "log orchestrator tiga kursus: ../AI Voice/_swarm/PLAN.md §5, ../AI Image/_swarm/PLAN.md §6 dan FACTS-RISET.md "
                  "(lewat sidecar riset R33, dibaca 24 Des 2026), _swarm/LOG.md proyek ini (dibaca 26 Des 2026)",
        "tanggal": "2026-12-26",
        "lisensi": "data operasi proyek sendiri; tanpa data pribadi",
        "catatan_token": "angka token adalah angka yang dilaporkan tool per agent atau per run; definisinya tidak dirinci di log dan "
                         "bukan token tertagih. Jangan diubah menjadi dolar (R33 §15 butir 1).",
        "rencana_plan_5": {"riset": 30, "verifikasi": 25, "build": 140, "review": 40,
                           "catatan": "perkiraan PLAN.md §5 proyek ini; verifikasi dan review tidak tercatat terpisah di log tetangga"},
    },
    "riset_ai_voice": {k: side["log_riset_ai_voice"][k] for k in ("baris", "statistik_menit", "statistik_tool_call")},
    "build_ai_voice": {k: side["log_build_ai_voice"][k] for k in ("baris", "statistik_menit", "statistik_tool_call")},
    "build_ai_image": {k: side["log_build_ai_image"][k] for k in ("baris", "statistik_menit", "catatan")},
    "riset_aigen": riset,
    "build_aigen": build,
    "insiden": insiden,
}
js = ("/* log-swarm-kursus — durasi agent, jumlah tool call, gelombang, dan insiden dari log pembangunan kursus ini dan dua kursus\n"
      "   tetangga. Dikemas builder M33 (26 Des 2026) dengan modules/m33-harness-agent/code/buat_aset_log.py. Lihat log-swarm-kursus.NOTICE.md. */\n"
      "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
      "V.assets['log-swarm-kursus'] = " + json.dumps(aset, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
out = ROOT / "assets/models/log-swarm-kursus.js"
out.write_text(js, encoding="utf-8", newline="\n")
print(f"ditulis {out.relative_to(ROOT)}: {len(js.encode('utf-8')) / 1024:.1f} kB")
print("riset proyek ini (menit teramati vs rumus ceil(N/4)*55):")
for r in riset:
    print(f"  gel {r['gelombang']}: N={r['N']} {r['menit']} vs {r['rumus_55']}")
print("build proyek ini:", [(b["gelombang"], b["menit"]) for b in build])
print("insiden:", len(insiden), "| jenis:", {j: sum(1 for x in insiden if x["jenis"] == j) for j in sorted(set(x["jenis"] for x in insiden))})
