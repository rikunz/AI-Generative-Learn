r"""Weight tying di GPT-2: satu tensor, dua modul, dan jebakan menghitung state_dict.

Modul M12 · bagian s-masuk-keluar. Tingkat verifikasi: [dijalankan] (bobot acak; < 10 detik CPU).
Pemakaian (dari folder modul):  python code/tying_gpt2.py
"""
import torch
import transformers

torch.set_num_threads(4)
m = transformers.GPT2LMHeadModel(transformers.GPT2Config())          # bobot acak cukup untuk menghitung
print(m.num_parameters(), m.num_parameters(exclude_embeddings=True))
print(m.lm_head.weight.data_ptr() == m.transformer.wte.weight.data_ptr())
print(sum(t.numel() for t in m.state_dict().values()))              # bobot tied terhitung dua kali
