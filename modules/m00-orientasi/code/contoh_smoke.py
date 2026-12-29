"""Contoh smoke test kursus: model bigram kecil pada Bahasa Mini — M00 §9 (s-cara-belajar).

Tingkat verifikasi: [smoke] — training mainan <= 60 detik di CPU, hanya untuk membuktikan kode benar:
  1. loss awal = ln V, karena tabel logit nol memberi distribusi seragam atas V = 88 token;
  2. loss turun;
  3. loss mendekati batas bawah model bigram di data yang sama, yaitu entropi bersyarat empiris
     H(token berikutnya | token sebelumnya), yang dihitung langsung dari tabel hitungan.
Ini BUKAN training sungguhan. Training model sungguhan di kursus ini ditulis dan dijelaskan, tidak
dijalankan (CURRICULUM §5); smoke test GPT milik M13 (project/tests/test_smoke_pretrain.py).

Jalankan dari folder ini:  python contoh_smoke.py
"""
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))  # agar `import llm_mini` jalan
from llm_mini.bahasa_mini import ENTROPY_RATE_NATS, VOCAB, corpus, stream  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(4)

ids = torch.tensor(stream(corpus(2000, seed=1)))  # "... </s> ... </s>" (format aliran FOUNDATION-SPEC §4)
x, y = ids[:-1], ids[1:]                          # pasangan (token sebelumnya, token berikutnya)
V = len(VOCAB)                                    # 88
W = torch.zeros(V, V, requires_grad=True)         # logit[sebelumnya, berikutnya]: 88 x 88 = 7.744 parameter
opt = torch.optim.Adam([W], lr=0.1)

t0, log = time.perf_counter(), []
for step in range(301):
    loss = F.cross_entropy(W[x], y)               # rata-rata -ln p(y | x) dalam nat
    if step % 50 == 0:
        log.append((step, loss.item()))
    opt.zero_grad()
    loss.backward()
    opt.step()
detik = time.perf_counter() - t0

# batas bawah bigram pada data latih: entropi bersyarat empiris dari tabel hitungan
hitung = torch.zeros(V, V)
hitung.index_put_((x, y), torch.ones(len(x)), accumulate=True)
p = hitung / hitung.sum(1, keepdim=True).clamp_min(1)
h_bigram = (-(hitung * torch.log(p.clamp_min(1e-30))).sum() / hitung.sum()).item()

print(f"token latih {len(x):,}, parameter {W.numel():,}")
for step, l in log:
    print(f"langkah {step:>3}  loss {l:.4f}")
print(f"ln V = ln {V} = {math.log(V):.4f}")
print(f"batas bawah bigram (data latih) {h_bigram:.4f} nat; entropy rate Bahasa Mini {ENTROPY_RATE_NATS} nat")
print(f"waktu training {detik:.2f} s (satu mesin, beban paralel)")

l0, l_akhir = log[0][1], log[-1][1]
assert abs(l0 - math.log(V)) < 1e-4, "loss awal harus ln V untuk tabel nol"
assert l_akhir < l0 - 2.0, "loss harus turun jauh"
assert l_akhir - h_bigram < 0.05, "loss harus mendekati batas bawah bigram"
assert detik < 60, "smoke test wajib <= 60 detik"
print("SMOKE LOLOS")
