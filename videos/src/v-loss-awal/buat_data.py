"""data.js untuk video v-loss-awal: loss langkah pertama diukur pada kelas GPT kursus (project/llm_mini/model.py), tanpa training.

  python videos/src/v-loss-awal/buat_data.py      -> data.js   (forward saja, ±20 detik di CPU, puncak RAM ±0,8 GB)

Bahan dan seed-nya sama dengan modules/m13-gpt-dari-nol/code/kewarasan.py, jadi loss terukurnya harus sama dengan tabel di bagian (a) modul M13:
4,4845 (V 88, d 16) dan 11,0154 (V 50.257, d 768). Dua percobaan tambahan memakai model yang sama persis:
  besar   bobot embedding (dipakai bersama lapisan keluaran) dikali 50, dari simpangan 0,02 menjadi 1, seperti nn.Embedding yang dibiarkan N(0, 1)
  bocor   kunci jawaban tidak digeser: targetnya token yang sedang dibaca
"""
import base64
import json
import math
import sys
from pathlib import Path

SINI = Path(__file__).resolve().parent
sys.path.insert(0, str(SINI.parents[2] / "project"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from llm_mini.bahasa_mini import VOCAB  # noqa: E402
from llm_mini.model import GPT, GPTConfig  # noqa: E402

torch.set_num_threads(2)
KALIMAT, KE = "budi membeli buku . dia membaca buku itu .".split(), 2  # yang ditebak: kata ke-KE, sesudah "budi membeli"


def rugi(lg, y):
    return round(float(F.cross_entropy(lg.view(-1, lg.size(-1)), y.reshape(-1))), 4)


def ukur(d, V):
    torch.manual_seed(0)  # urutan pemanggilan acaknya sama dengan kewarasan.py
    m = GPT(GPTConfig(vocab_size=V, block_size=64, n_layer=1, n_head=4 if d >= 32 else 2, n_embd=d))
    x, y = torch.randint(0, V, (8, 64)), torch.randint(0, V, (8, 64))
    lg, loss = m(x, y)
    s = float(lg.std())
    return m, x, y, lg, dict(d=d, V=V, lnV=round(math.log(V), 4), sigma=round(s, 4), rumus=round(math.log(V) + s * s / 2, 4), terukur=round(float(loss), 4))


@torch.inference_mode()
def main():
    m, x, y, lg, kecil = ukur(16, 88)
    assert kecil["terukur"] == 4.4845, kecil
    kecil["bocor"] = rugi(lg, x)
    ids = torch.tensor([[VOCAB.index(w) for w in KALIMAT]])
    normal = m(ids[:, :KE])[0][0, -1].softmax(-1)
    bobot = (m.lm_head.weight / 0.06 * 127).clamp(-127, 127).round().to(torch.int8)  # 88 × 16 bobot acak, untuk digambar
    m.lm_head.weight.mul_(50)  # weight tying: embedding masuk dan keluar ikut berubah
    lb, loss = m(x, y)
    kecil |= dict(besar=round(float(loss), 4), sigmaBesar=round(float(lb.std()), 4))
    besar = m(ids[:, :KE])[0][0, -1].softmax(-1)
    del m, lg, lb
    _, x, y, lg, gpt2 = ukur(768, 50257)
    assert gpt2["terukur"] == 11.0154, gpt2
    gpt2["bocor"] = rugi(lg, x)
    skor = lg[0, 0, :: 50257 // 60][:60]  # 60 dari 50.257 skor awal di satu posisi
    gpt2["rataPengali"] = round(sum(float(b.exp().mean()) for a in lg for b in a) / 512, 4)  # rata-rata e^skor di 512 posisi
    j = int(ids[0, KE])
    DATA = dict(vocab=list(VOCAB), kalimat=KALIMAT, ke=KE, jawaban=j, kecil=kecil, gpt2=gpt2,
                normal=[round(float(v), 6) for v in normal], besar=[float(f"{float(v):.4g}") for v in besar],
                lossNormal=round(-math.log(float(normal[j])), 4), lossBesar=round(-math.log(float(besar[j])), 4),
                skor=[round(float(v), 3) for v in skor], bobot=base64.b64encode(bobot.numpy().tobytes()).decode())
    (SINI / "data.js").write_text("// Dibuat buat_data.py dari kelas GPT kursus yang belum dilatih. Jangan diedit manual.\nwindow.DATA = " + json.dumps(DATA, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in DATA.items() if k not in ("vocab", "normal", "besar", "bobot")}, ensure_ascii=False, indent=1))
    print("normal: min %.4f maks %.4f | besar: teratas" % (float(normal.min()), float(normal.max())), [(VOCAB[int(i)], round(float(v), 4)) for v, i in zip(*besar.topk(4))])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
