r"""Smoke test project/llm_mini/train_ddp.py: dua proses CPU (backend gloo) lewat torchrun di Windows.

Yang dibuktikan: (1) torchrun meluncurkan 2 proses dan keduanya bergabung ke satu process group; (2) gradien DDP
(rata-rata 2 rank) sama dengan gradien satu proses atas batch gabungan; (3) loss turun dalam 20 langkah;
(4) bobot kedua rank identik di akhir (checksum); (5) jalur main(config_path) dengan berkas JSON bekerja.
Yang TIDAK dibuktikan: kecepatan, jalur NCCL/GPU, atau kualitas model.

Tingkat verifikasi: [smoke] — model mainan 8.256 parameter (preset smoke), 20 langkah; ±30–60 detik termasuk antrean
slot torch mesin pembuat (3 proses torch: peluncur + 2 worker).
Jalankan dari folder modul:
    ..\..\.work\venv\Scripts\python.exe code\smoke_train_ddp.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "project"))

with tempfile.TemporaryDirectory() as tmp:
    conf = {"config": "smoke", "max_iters": 20, "check_equivalence": True, "data_dir": os.path.join(tmp, "data"),
            "out_dir": os.path.join(tmp, "out")}
    path = os.path.join(tmp, "ddp_smoke.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(conf, f)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
           "-m", "llm_mini.train_ddp", "--config_path", path]
    print("perintah:", " ".join(cmd[1:]).replace(tmp, "<tmp>"))
    t0 = time.time()
    # Mesin pembuat membatasi 2 proses torch bersamaan (antrean slot di sitecustomize venv); torchrun butuh 3
    # (peluncur + 2 worker) yang saling menunggu di rendezvous. AIGEN_SLOT_WAIT=15 membuat proses ketiga lanjut
    # sesudah 15 detik, bukan 150. Di mesin biasa variabel ini tidak berpengaruh apa pun.
    p = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=170,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", "AIGEN_SLOT_WAIT": "15"})
    dt = time.time() - t0
    ckpt_ok = os.path.exists(os.path.join(tmp, "out", "ckpt.pt"))
    if ckpt_ok:
        import torch
        ck = torch.load(os.path.join(tmp, "out", "ckpt.pt"), map_location="cpu", weights_only=True)
        print("kunci checkpoint:", sorted(ck), "| world_size:", ck["world_size"])

out = p.stdout
print(out.strip())
peringatan = [l for l in p.stderr.splitlines() if "signal handler" in l]
print(f"(stderr: {len(peringatan)} baris peringatan 'Failed to register signal handler' — modul signal Windows tidak "
      f"punya SIGHUP/SIGQUIT; aman diabaikan)")
sel = re.search(r"max\|selisih\| = ([0-9.e+-]+)", out)
losses = [float(x) for x in re.findall(r"iter \d+: train ([0-9.]+)", out)]
cek = {"exit 0": p.returncode == 0, "2 proses (world 2)": "world 2 | backend gloo" in out,
       "selisih gradien < 1e-6": bool(sel) and float(sel.group(1)) < 1e-6,
       "loss train turun": len(losses) >= 2 and losses[-1] < losses[0], "sinkron: True": "sinkron: True" in out,
       "ckpt.pt dari rank 0": ckpt_ok}
print("\n".join(f"  [{'LOLOS' if v else 'GAGAL'}] {k}" for k, v in cek.items()))
print(f"waktu dinding {dt:.1f} s (termasuk antrean slot torch)")
if not all(cek.values()):
    print(p.stderr[-3000:])
    sys.exit(1)
