"""uji_tahap_latih.py — smoke test resep dua tahap LLaVA pada VLM mainan. [smoke] (< 60 detik, CPU)

VLM mainan: gambar 16 x 16 (bentuk x warna) -> patch 4 x 4 -> encoder MLP beku -> gabung 2 x 2 -> projector MLP ->
4 soft token gambar disisipkan di depan teks -> decoder Transformer 1 layer (d = 32, V = 10).
Yang diperiksa (bukan mutu model):
  1. loss awal LLM mainan ~ ln V (prediksi seragam);
  2. tahap 1 hanya mengubah projector: bobot encoder dan LLM identik bit per bit, loss turun;
  3. tahap 2 mengubah projector + LLM, encoder tetap identik, loss turun lagi;
  4. shape soft token benar.
Ini bukan training sungguhan: data 9 kombinasi, ratusan langkah, beberapa detik.

Pemakaian: python code/uji_tahap_latih.py     (keluar dengan kode 1 bila ada cek yang gagal)
"""
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(0)
VOCAB = ["<pad>", "<bos>", "<img>", "lingkaran", "kotak", "segitiga", "merah", "biru", "hijau", "<eos>"]
V, D, N_IMG = len(VOCAB), 32, 4
WARNA = {"merah": (0.9, 0.1, 0.1), "biru": (0.1, 0.2, 0.9), "hijau": (0.1, 0.7, 0.2)}


def gambar(bentuk, warna):
    """Gambar 3 x 16 x 16 berlatar putih."""
    y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    if bentuk == "lingkaran":
        m = (x - 7.5) ** 2 + (y - 7.5) ** 2 <= 36
    elif bentuk == "kotak":
        m = (x >= 3) & (x <= 12) & (y >= 3) & (y <= 12)
    else:
        m = (y >= 3) & (y <= 13) & ((x - 7.5).abs() <= (y - 3) * 0.55)
    im = torch.ones(3, 16, 16)
    for c in range(3):
        im[c][m] = WARNA[warna][c]
    return im


DATA = [(gambar(b, w), [1, VOCAB.index(b), VOCAB.index(w), 9]) for b in ("lingkaran", "kotak", "segitiga") for w in WARNA]


def patchify(im, p=4):                                 # (3, 16, 16) -> (16 patch, 48)
    return im.unfold(1, p, p).unfold(2, p, p).permute(1, 2, 0, 3, 4).reshape(16, 3 * p * p)


class LLMMainan(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Parameter(torch.randn(16, D) * 0.02)
        self.blok = nn.TransformerEncoderLayer(D, 4, 4 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.head = nn.Linear(D, V)

    def forward(self, emb):                            # emb: (B, T, D)
        T = emb.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf")), 1)
        return self.head(self.blok(emb + self.pos[:T], src_mask=mask))


encoder = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 32))      # "praterlatih": selalu beku di sini
projector = nn.Sequential(nn.Linear(4 * 32, 64), nn.GELU(), nn.Linear(64, D))
llm = LLMMainan()


def soft_token(ims):
    f = encoder(torch.stack([patchify(i) for i in ims]))           # (B, 16, 32), kisi 4 x 4
    f = f.view(-1, 2, 2, 2, 2, 32).permute(0, 1, 3, 2, 4, 5).reshape(-1, N_IMG, 4 * 32)   # gabung 2 x 2 -> 4 token
    return projector(f)                                            # (B, 4, D)


def loss_batch(pakai_gambar=True):
    ims, ids = zip(*DATA)
    ids = torch.tensor(ids)                                        # (9, 4): <bos> bentuk warna <eos>
    emb = llm.emb(ids)
    if pakai_gambar:
        emb = torch.cat([soft_token(ims), emb], 1)                 # sisipkan 4 soft token di depan teks
    logits = llm(emb)[:, -ids.shape[1]:-1]                         # prediksi token ke-2..4
    return F.cross_entropy(logits.reshape(-1, V), ids[:, 1:].reshape(-1))


def latih(params, langkah, lr, pakai_gambar=True):
    opt = torch.optim.Adam(params, lr=lr)
    awal = None
    for s in range(langkah):
        loss = loss_batch(pakai_gambar)
        awal = loss.item() if awal is None else awal
        opt.zero_grad(); loss.backward(); opt.step()
    return awal, loss_batch(pakai_gambar).item()


def salin(m):
    return [p.detach().clone() for p in m.parameters()]


def sama(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


cek = []
t0 = time.time()
with torch.no_grad():
    l0 = loss_batch(False).item()
cek.append((f"loss awal LLM acak {l0:.3f} ~ ln V = {math.log(V):.3f}", abs(l0 - math.log(V)) < 0.35))
for p in encoder.parameters():
    p.requires_grad = False
a, b = latih(llm.parameters(), 150, 3e-3, pakai_gambar=False)   # pra-latih LLM pada teks saja
print(f"pra-latih LLM (teks saja): {a:.3f} -> {b:.3f} (batas tanpa gambar = (2 ln 3)/3 = {2 * math.log(3) / 3:.3f})")
with torch.no_grad():
    shape = tuple(soft_token([DATA[0][0]]).shape)
cek.append((f"shape soft token {shape} = (1, {N_IMG}, {D})", shape == (1, N_IMG, D)))

# ---- tahap 1: encoder + LLM beku, hanya projector dilatih
for p in llm.parameters():
    p.requires_grad = False
enc0, llm0, proj0 = salin(encoder), salin(llm), salin(projector)
a1, b1 = latih(projector.parameters(), 300, 3e-3)
print(f"tahap 1 (projector saja): loss {a1:.3f} -> {b1:.3f}")
cek.append(("tahap 1: encoder identik", sama(enc0, salin(encoder))))
cek.append(("tahap 1: LLM identik", sama(llm0, salin(llm))))
cek.append(("tahap 1: projector berubah", not sama(proj0, salin(projector))))
cek.append((f"tahap 1: loss turun {a1:.3f} -> {b1:.3f}", b1 < a1 - 0.1))

# ---- tahap 2: encoder tetap beku, projector + LLM dilatih
for p in llm.parameters():
    p.requires_grad = True
enc1, llm1 = salin(encoder), salin(llm)
a2, b2 = latih(list(projector.parameters()) + list(llm.parameters()), 200, 1e-3)
print(f"tahap 2 (projector + LLM): loss {a2:.3f} -> {b2:.3f}")
cek.append(("tahap 2: encoder identik", sama(enc1, salin(encoder))))
cek.append(("tahap 2: LLM berubah", not sama(llm1, salin(llm))))
cek.append((f"tahap 2: loss turun {a2:.3f} -> {b2:.3f}", b2 < a2))
n_param = lambda m: sum(p.numel() for p in m.parameters())
print(f"parameter: encoder {n_param(encoder):,} | projector {n_param(projector):,} | LLM {n_param(llm):,}")
for nama, ok in cek:
    print(("OK   " if ok else "GAGAL"), nama)
dt = time.time() - t0
print(f"{sum(ok for _, ok in cek)}/{len(cek)} cek lolos | waktu {dt:.1f} s")
sys.exit(0 if all(ok for _, ok in cek) and dt < 60 else 1)
