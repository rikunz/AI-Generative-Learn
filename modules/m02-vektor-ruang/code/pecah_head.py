import torch
from einops import rearrange

x = torch.arange(12).reshape(1, 3, 4)         # B=1, T=3 token, d=4 = h(2) x dh(2)
print(x[0].tolist())                          # baris = token
good = x.view(1, 3, 2, 2).transpose(1, 2)     # (B, T, h, dh) -> (B, h, T, dh)
bad = x.view(1, 2, 3, 2)                      # shape sama persis: (1, 2, 3, 2)
print(good.shape, bad.shape)
print("head 0 benar:", good[0, 0].tolist())
print("head 0 salah:", bad[0, 0].tolist())    # token tercampur, tanpa error
print(torch.equal(good, rearrange(x, "b t (h d) -> b h t d", h=2)))

y = x.transpose(1, 2)                         # permute/transpose: tukar sumbu, data tidak disalin
print(y.stride(), y.is_contiguous())
try:
    y.view(1, 12)
except RuntimeError as e:
    print("view:", str(e)[:60], "...")
print(y.reshape(1, 12).tolist())              # reshape menyalin bila perlu
