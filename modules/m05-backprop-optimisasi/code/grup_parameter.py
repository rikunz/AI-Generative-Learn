"""grup_parameter.py — memisahkan parameter ke grup Muon (matriks 2D tersembunyi) dan AdamW (sisanya).

Tingkat verifikasi: [dijalankan] (model mainan acak, satu langkah optimizer; bukan training).
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/grup_parameter.py
"""
import torch
import torch.nn as nn

torch.set_num_threads(4)
torch.manual_seed(0)


class Mini(nn.Module):
    """Bentuk mirip LM kecil: embedding -> 2 layer tersembunyi -> RMSNorm -> head."""
    def __init__(self, V=50, d=16):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)

    def forward(self, ids):
        h = self.emb(ids)
        h = h + self.fc2(torch.relu(self.fc1(h)))
        return self.head(self.norm(h))


model = Mini()
muon_p, adamw_decay, adamw_nodecay = [], [], []
for name, p in model.named_parameters():
    if p.ndim == 2 and not name.startswith(("emb", "head")):
        muon_p.append(p)                 # matriks tersembunyi -> Muon
    elif p.ndim == 2:
        adamw_decay.append(p)            # embedding dan head: matriks, tetapi tetap AdamW
    else:
        adamw_nodecay.append(p)          # bias dan bobot norm: tanpa weight decay
print("Muon:", [tuple(p.shape) for p in muon_p])
print("AdamW (decay 0.1):", [tuple(p.shape) for p in adamw_decay])
print("AdamW (decay 0):", [tuple(p.shape) for p in adamw_nodecay])

opt_muon = torch.optim.Muon(muon_p, lr=0.02, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
opt_adamw = torch.optim.AdamW([{"params": adamw_decay, "weight_decay": 0.1},
                               {"params": adamw_nodecay, "weight_decay": 0.0}], lr=3e-3, betas=(0.9, 0.95))
ids = torch.randint(0, 50, (4, 8))
loss = nn.functional.cross_entropy(model(ids).flatten(0, 1), ids.flatten())
for o in (opt_muon, opt_adamw):
    o.zero_grad(set_to_none=True)
loss.backward()
for o in (opt_muon, opt_adamw):
    o.step()
print(f"satu langkah dua optimizer: loss sebelum = {loss.item():.4f}")
try:
    torch.optim.Muon(model.parameters())     # semua parameter, termasuk bias 1D
except ValueError as e:
    print("Muon(model.parameters()) ->", str(e)[:60] + "...")
