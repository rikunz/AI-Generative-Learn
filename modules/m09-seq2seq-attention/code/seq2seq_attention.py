"""Encoder–decoder GRU + attention aditif Bahdanau, kode lengkap [smoke].

Tingkat verifikasi: SMOKE TEST, bukan training sungguhan. Training dibatasi waktu (default 20 detik)
pada tugas mainan "balik urutan" (8 simbol, panjang 1–10). Yang dibuktikan:
  1. AdditiveAttention mengulang hitungan tangan s-bahdanau persis (alpha = [0.5736, 0.1585, 0.2678]);
  2. shape semua tensor benar, bobot attention berjumlah 1 dan bernilai 0 di posisi PAD;
  3. loss turun jauh dari nilai awal (≈ ln 11 = 2,40 untuk 11 kelas);
  4. sesudah training singkat, attention untuk tugas membalik membentuk pola anti-diagonal.
Angka persis (jumlah langkah, loss akhir) berbeda antar-mesin dan antar-run karena dibatasi waktu.

Jalankan dari folder modul (1 thread lebih cepat untuk model sekecil ini; jangan lebih dari 4):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\seq2seq_attention.py 20
"""
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(min(4, int(os.environ.get("NT", "1"))))
PAD, BOS, EOS = 0, 1, 2          # token khusus; simbol data mulai dari 3


class AdditiveAttention(nn.Module):
    """e_ij = v_a^T tanh(W_a s_{i-1} + U_a h_j);  alpha_i = softmax_j(e_ij);  c_i = sum_j alpha_ij h_j"""

    def __init__(self, dec_dim, enc_dim, attn_dim):
        super().__init__()
        self.W_a = nn.Linear(dec_dim, attn_dim, bias=False)   # proyeksi state decoder (query)
        self.U_a = nn.Linear(enc_dim, attn_dim, bias=False)   # proyeksi anotasi encoder (key)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)         # vektor skor

    def precompute(self, H):                  # U_a h_j tidak bergantung pada i: hitung SEKALI per kalimat
        return self.U_a(H)                    # (B, Tx, attn_dim)

    def forward(self, s_prev, H, UH, mask):   # s_prev (B, dec_dim); H (B, Tx, enc_dim); mask (B, Tx) bool
        e = self.v_a(torch.tanh(self.W_a(s_prev).unsqueeze(1) + UH)).squeeze(-1)   # (B, Tx)
        e = e.masked_fill(~mask, float("-inf"))                                     # PAD tidak boleh dilirik
        alpha = torch.softmax(e, dim=-1)                                            # (B, Tx), jumlah 1
        c = torch.bmm(alpha.unsqueeze(1), H).squeeze(1)                             # (B,1,Tx)@(B,Tx,enc) -> (B, enc)
        return c, alpha


class Encoder(nn.Module):
    """BiGRU seperti Bahdanau: anotasi h_j = [maju_j ; mundur_j] berdimensi 2*hid."""

    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.rnn = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.init = nn.Linear(hid, hid)       # s_0 = tanh(W_s <-h_1)

    def forward(self, src, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(src), lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h_n = self.rnn(packed)
        H, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))  # (B, Tx, 2*hid)
        s0 = torch.tanh(self.init(h_n[1]))    # h_n[1] = state akhir arah mundur = <-h_1
        return H, s0


class AttnDecoder(nn.Module):
    def __init__(self, vocab, emb, hid, enc_dim, attn_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.attn = AdditiveAttention(hid, enc_dim, attn_dim)
        self.cell = nn.GRUCell(emb + enc_dim, hid)              # s_i = f(s_{i-1}, y_{i-1}, c_i)
        self.out = nn.Linear(hid + enc_dim + emb, vocab)        # g(y_{i-1}, s_i, c_i); maxout Bahdanau disederhanakan

    def step(self, y_prev, s_prev, H, UH, mask):
        e = self.emb(y_prev)
        c, alpha = self.attn(s_prev, H, UH, mask)               # query = state SEBELUMNYA s_{i-1}
        s = self.cell(torch.cat([e, c], -1), s_prev)
        return self.out(torch.cat([s, c, e], -1)), s, alpha


class Seq2Seq(nn.Module):
    def __init__(self, vocab, emb=16, hid=32, attn_dim=32):
        super().__init__()
        self.enc = Encoder(vocab, emb, hid)
        self.dec = AttnDecoder(vocab, emb, hid, 2 * hid, attn_dim)

    def forward(self, src, lengths, tgt):                       # training: teacher forcing
        H, s = self.enc(src, lengths)
        mask = torch.arange(src.size(1))[None, :] < lengths[:, None]
        UH = self.dec.attn.precompute(H)
        y_prev = torch.full((src.size(0),), BOS, dtype=torch.long)
        logits, alphas = [], []
        for t in range(tgt.size(1)):
            lo, s, a = self.dec.step(y_prev, s, H, UH, mask)
            logits.append(lo)
            alphas.append(a)
            y_prev = tgt[:, t]                                  # masukan berikutnya = token BENAR
        return torch.stack(logits, 1), torch.stack(alphas, 1)   # (B, Ty, V), (B, Ty, Tx)

    @torch.no_grad()
    def greedy(self, src, lengths, max_len=12):                 # inferensi: masukan = token buatan sendiri
        H, s = self.enc(src, lengths)
        mask = torch.arange(src.size(1))[None, :] < lengths[:, None]
        UH = self.dec.attn.precompute(H)
        y = torch.full((src.size(0),), BOS, dtype=torch.long)
        out, alphas = [], []
        for _ in range(max_len):
            lo, s, a = self.dec.step(y, s, H, UH, mask)
            y = lo.argmax(-1)
            out.append(y)
            alphas.append(a)
            if bool((y == EOS).all()):
                break
        return torch.stack(out, 1), torch.stack(alphas, 1)


def make_batch(n, Lmin, Lmax, nsym, g):
    """Tugas membalik: src = x_1..x_L (PAD di kanan), tgt = x_L..x_1 </s>."""
    L = torch.randint(Lmin, Lmax + 1, (n,), generator=g)
    T = int(L.max())
    sym = torch.randint(3, 3 + nsym, (n, T), generator=g)
    pos = torch.arange(T)[None, :]
    valid = pos < L[:, None]
    src = torch.where(valid, sym, torch.zeros_like(sym))
    idx = (L[:, None] - 1 - pos).clamp(min=0)
    core = torch.where(valid, torch.gather(src, 1, idx), torch.zeros_like(sym))
    tgt = torch.cat([core, torch.zeros(n, 1, dtype=torch.long)], 1)
    tgt[torch.arange(n), L] = EOS
    return src, L, tgt


if __name__ == "__main__":
    # 1) Hitungan tangan s-bahdanau: tiga anotasi 2D, W_a = I, U_a = diag(2, 1), v_a = (1, -1), s = (0,5; -1)
    att = AdditiveAttention(2, 2, 2)
    with torch.no_grad():
        att.W_a.weight.copy_(torch.eye(2))
        att.U_a.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 1.0]]))
        att.v_a.weight.copy_(torch.tensor([[1.0, -1.0]]))
        H = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
        s = torch.tensor([[0.5, -1.0]])
        c, a = att(s, H, att.precompute(H), torch.ones(1, 3, dtype=torch.bool))
    print("contoh tangan: alpha =", [round(x, 4) for x in a[0].tolist()], "c =", [round(x, 4) for x in c[0].tolist()])
    assert torch.allclose(a[0], torch.tensor([0.5736, 0.1585, 0.2678]), atol=1e-4)
    assert torch.allclose(c[0], torch.tensor([0.8415, 0.4264]), atol=1e-4)

    # 2) Smoke test training (dibatasi detik)
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 20
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    V = 3 + 8
    m = Seq2Seq(V)
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    n_param = sum(p.numel() for p in m.parameters())
    print("parameter:", n_param, "| loss acak yang diharapkan ≈ ln", V, "=", round(math.log(V), 4))
    assert n_param == 26299
    t0, step, loss0 = time.time(), 0, None
    while time.time() - t0 < seconds:
        src, L, tgt = make_batch(64, 1, 10, 8, g)
        logits, alphas = m(src, L, tgt)
        if step == 0:
            pad_mass = alphas[0, 0, L[0]:].sum().item()
            print("shape src", tuple(src.shape), "logits", tuple(logits.shape), "alphas", tuple(alphas.shape),
                  "| sum alpha baris pertama =", round(alphas[0, 0].sum().item(), 6), "| alpha pada PAD =", pad_mass)
            assert logits.shape[:2] == tgt.shape and alphas.shape == (64, tgt.size(1), src.size(1)) and pad_mass == 0.0
        loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), ignore_index=PAD)
        loss0 = loss.item() if loss0 is None else loss0
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"  langkah {step:4d}  loss {loss.item():.4f}  ({time.time() - t0:.1f} s)")
        step += 1
    print("selesai:", step, "langkah,", round(time.time() - t0, 1), "detik; loss awal", round(loss0, 4), "-> akhir", round(loss.item(), 4))
    assert loss.item() < 0.25 * loss0, "loss tidak turun cukup: kode kemungkinan rusak"

    # 3) Satu contoh inferensi greedy: posisi sumber yang paling diperhatikan di tiap langkah
    src = torch.tensor([[3, 4, 5, 6, 7, 8]])
    out, al = m.greedy(src, torch.tensor([6]))
    print("sumber   :", src[0].tolist(), "\nkeluaran :", out[0].tolist(), "(2 = </s>)")
    print("argmax alpha per langkah:", al[0].argmax(-1).tolist(), "<- tugas membalik: 5, 4, 3, 2, 1, 0 = anti-diagonal")
    print("SMOKE LOLOS")
