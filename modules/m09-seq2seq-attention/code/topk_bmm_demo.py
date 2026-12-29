"""Satu langkah beam dengan torch.topk dan context vector dengan torch.bmm [dijalankan].

Mendemonstrasikan dua kartu fungsi M09 beserta jebakannya:
- torch.topk pada kandidat beam yang DIRATAKAN (B*V), lalu dipecah dengan // V dan % V;
- torch.bmm hanya menerima tensor 3D dan tidak broadcasting.

Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\topk_bmm_demo.py
"""
import math

import torch

torch.set_num_threads(1)

# --- Langkah 2 beam B = 2 pada model mainan: beam aktif "a" (P = 0,45) dan "b" (P = 0,30) ---
beam_logp = torch.tensor([math.log(0.45), math.log(0.30)])                     # (B,)
next_logp = torch.log(torch.tensor([[0.35, 0.25, 0.40],                         # P(. | a) untuk [a, b, </s>]
                                    [0.80, 0.10, 0.10]]))                       # P(. | b)
cand = (beam_logp[:, None] + next_logp).reshape(-1)                            # (B*V,) = (6,)
vals, idx = torch.topk(cand, k=2)
V = next_logp.size(1)
print("values ", [round(v, 4) for v in vals.tolist()], "-> P", [round(math.exp(v), 4) for v in vals.tolist()])
print("indices", idx.tolist(), "-> (beam, token) =", [(int(i) // V, int(i) % V) for i in idx])
print("tipe hasil:", type(torch.topk(cand, k=2)).__name__)

# --- Context vector Bahdanau dalam batch: alpha (B, Tx) dan H (B, Tx, enc) ---
B, Tx, enc = 4, 7, 16
alpha = torch.softmax(torch.randn(B, Tx), dim=-1)
H = torch.randn(B, Tx, enc)
c = torch.bmm(alpha.unsqueeze(1), H)                    # (B, 1, Tx) @ (B, Tx, enc) -> (B, 1, enc)
print("bmm:", tuple(alpha.unsqueeze(1).shape), "@", tuple(H.shape), "->", tuple(c.shape))
print("cocok dengan jumlah berbobot manual:", torch.allclose(c.squeeze(1), (alpha[..., None] * H).sum(1), atol=1e-6))
try:
    torch.bmm(alpha, H)                                  # lupa unsqueeze(1): alpha masih 2D
except RuntimeError as e:
    print("bmm tanpa unsqueeze ->", str(e).splitlines()[0][:90])
try:
    torch.bmm(alpha.unsqueeze(1), torch.randn(Tx, enc))  # matriks kanan 2D: tidak di-broadcast
except RuntimeError as e:
    print("bmm dengan 2D ->", str(e).splitlines()[0][:90])
print("matmul (broadcast):", tuple(torch.matmul(alpha.unsqueeze(1), torch.randn(Tx, enc)).shape))
