"""[smoke] DPO dan GRPO dari project/llm_mini pada GPT kursus preset 'smoke' (8.256 parameter), tugas T6 Bahasa Mini.

Empat percobaan < 60 detik total di CPU (model mainan, bukan training sungguhan):
  A. GRPO dari bobot acak: P(benar) awal ≈ 1/88; sinyal jarang, jawaban menumpuk di jumlah yang sering muncul.
  B. SFT pemanasan 100 langkah → GRPO 150 langkah (G 8, beta 0, lr 3e-3): reward naik hanya dari pemeriksa.
  C. Resep B dengan lr 1e-2: langkah terlalu besar untuk RL, P(benar) justru turun.
  D. DPO dari bobot acak (beta 0,1, lr 1e-2): margin log-rasio naik; dari mana margin itu datang?
Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\rl_proyek.py
"""
import copy
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "project"))
import torch  # noqa: E402

from llm_mini.bahasa_mini import ANGKA, VOCAB_CHAT  # noqa: E402
from llm_mini.dpo import make_preference_pairs, train_dpo  # noqa: E402
from llm_mini.grpo import p_benar, sft_pemanasan_t6, t6_prompts, train_grpo  # noqa: E402
from llm_mini.model import CONFIGS, GPT  # noqa: E402
from llm_mini.rng import Rng  # noqa: E402

torch.set_num_threads(4)
T0 = time.time()


@torch.no_grad()
def jawaban_teratas(pol):
    """Kata dengan logit tertinggi untuk tiap 55 soal T6, dihitung frekuensinya."""
    logits, _ = pol(t6_prompts())
    return Counter(VOCAB_CHAT[int(t)] for t in logits[:, -1].argmax(-1)).most_common(3)


fmt = lambda log: [(r["step"], round(r["p_benar"], 4), r.get("frac_reward_zero_std")) for r in log]  # noqa: E731

print("A. GRPO dari bobot acak (G 8, beta 0, lr 3e-3, 150 langkah)")
torch.manual_seed(0)
pol = GPT(CONFIGS["smoke"])
print("   parameter", pol.num_params(), "| P(benar) awal", round(p_benar(pol), 4))
t = time.time()
log = train_grpo(pol, G=8, steps=150, lr=3e-3, seed=1)
print("   (langkah, P(benar), frac_reward_zero_std):", fmt(log), f"{time.time() - t:.1f} dtk")
print("   jawaban teratas di 55 soal:", jawaban_teratas(pol))

print("\nB. SFT pemanasan 100 langkah lalu GRPO (G 8, beta 0, lr 3e-3, 150 langkah)")
torch.manual_seed(0)
pol = GPT(CONFIGS["smoke"])
t = time.time()
p0 = sft_pemanasan_t6(pol, steps=100, lr=1e-2)
print(f"   P(benar) sesudah SFT {p0:.4f} | jawaban teratas {jawaban_teratas(pol)}")
log = train_grpo(pol, G=8, steps=150, lr=3e-3, seed=1)
print("   (langkah, P(benar), frac_reward_zero_std):", fmt(log), f"{time.time() - t:.1f} dtk")

print("\nC. Resep B dengan lr 1e-2 (lebih besar)")
torch.manual_seed(0)
pol = GPT(CONFIGS["smoke"])
t = time.time()
sft_pemanasan_t6(pol, steps=100, lr=1e-2)
log = train_grpo(pol, G=8, steps=150, lr=1e-2, seed=1)
print("   (langkah, P(benar), frac_reward_zero_std):", fmt(log), f"{time.time() - t:.1f} dtk")
print("   jawaban teratas di 55 soal:", jawaban_teratas(pol))

print("\nD. DPO dari bobot acak (256 pasangan benar vs salah, beta 0,1, lr 1e-2, 100 langkah, batch 64)")
torch.manual_seed(0)
pol = GPT(CONFIGS["smoke"])
ref = copy.deepcopy(pol)
t = time.time()
log = train_dpo(pol, ref, make_preference_pairs(256, Rng(2)), beta=0.1, steps=100, lr=1e-2)
print("   (langkah, margin, log-rasio disukai, log-rasio ditolak, akurasi pasangan, P(benar)):")
print("  ", [(r["step"], round(r["margin"], 3), round(r["logratio_w"], 3), round(r["logratio_l"], 3), round(r["acc"], 3),
              round(r["p_benar"], 4)) for r in log], f"{time.time() - t:.1f} dtk")
print(f"\nTOTAL {time.time() - T0:.1f} dtk (tanpa waktu impor)")
