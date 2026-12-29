"""data.js untuk video v-satu-pertanyaan: satu teks dilewatkan ke GPT-2 small yang sebenarnya (bobot openai-community/gpt2, MIT).

  python videos/src/v-satu-pertanyaan/buat_data.py      -> data.js   (inferensi CPU saja, ±1 menit, puncak RAM ±0,6 GB)

Forward-nya ditulis dengan numpy supaya hemat RAM: bobot tiap blok dibaca satu per satu dari safetensors di cache kursus. Dicocokkan dengan
modul M13 (code/muat_gpt2.py): peluang tiga teratas "The capital of Indonesia is" harus 0,0965; 0,0541; 0,0365.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

SINI = Path(__file__).resolve().parent
SNAP = next((SINI.parents[2] / ".work/cache/hf/hub/models--openai-community--gpt2/snapshots").glob("*"))
TOK = Tokenizer.from_file(str(SNAP / "tokenizer.json"))
F = safe_open(SNAP / "model.safetensors", framework="np")
W = F.get_tensor
WTE, WPE = W("wte.weight"), W("wpe.weight")
(V, D), L, H = WTE.shape, 12, 12


def norma(x, nama):
    m, v = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * W(nama + ".weight") + W(nama + ".bias")


def linear(x, nama):  # Conv1D milik GPT-2: bobotnya disimpan (masuk, keluar)
    return x @ W(nama + ".weight") + W(nama + ".bias")


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def maju(ids):
    """(keadaan [14][T][768]: tabel, + posisi, sesudah blok 1..12; perhatian baris terakhir [12][T]; logit baris terakhir [50257])"""
    T = len(ids)
    K, A = [WTE[ids]], []
    x = WTE[ids] + WPE[:T]
    K.append(x)
    for b in range(L):
        q, k, v = (t.reshape(T, H, D // H).transpose(1, 0, 2) for t in np.split(linear(norma(x, f"h.{b}.ln_1"), f"h.{b}.attn.c_attn"), 3, -1))
        s = q @ k.transpose(0, 2, 1) / np.sqrt(D // H)
        s[:, np.triu(np.ones((T, T), bool), 1)] = -1e10
        a = softmax(s)
        A.append(a[:, -1].mean(0))
        x = x + linear((a @ v).transpose(1, 0, 2).reshape(T, D), f"h.{b}.attn.c_proj")
        x = x + linear(gelu(linear(norma(x, f"h.{b}.ln_2"), f"h.{b}.mlp.c_fc")), f"h.{b}.mlp.c_proj")
        K.append(x)
    return np.stack(K), np.stack(A), (norma(x[-1:], "ln_f") @ WTE.T)[0].astype(np.float64)


def teks(i):
    return TOK.decode([int(i)])


def atas(p, n):
    return [[teks(i), int(i), round(float(p[i]), 5)] for i in np.argsort(-p)[:n]]


def b64(x):
    return base64.b64encode(x.tobytes()).decode()


def main():
    cek = softmax(maju(TOK.encode("The capital of Indonesia is").ids)[2])
    assert [round(q[2], 4) for q in atas(cek, 3)] == [0.0965, 0.0541, 0.0365], atas(cek, 3)
    awal = "I drink a cup of hot"
    ids = TOK.encode(awal).ids
    assert len(ids) == 6
    # lima putaran: tiap kali diambil token berpeluang terbesar
    putaran, i = [], list(ids)
    for n in range(5):
        K, A, z = maju(i)
        p = softmax(z)
        putaran.append(dict(masuk=len(i), atas=atas(p, 5)))
        if n == 0:
            K6, A6, z6, p6 = K, A, z, p
        if n == 1:
            K7 = K
        i.append(int(np.argmax(p)))
    assert np.abs(K7[:, :6] - K6).max() < 0.02 * np.abs(K6).max()  # enam baris pertama tidak berubah: token hanya menengok ke belakang
    # keadaan untuk digambar: skala tiap tahap = persentil 97 nilai mutlaknya, dipotong di ±1, disimpan int8
    skala = [float(np.percentile(np.abs(k[1:]), 97)) for k in K7]
    warna = np.stack([np.clip(k / s, -1, 1) * 127 for k, s in zip(K7, skala)]).round().astype(np.int8)
    ganti = TOK.encode("I drink a cup of cold").ids
    pd = softmax(maju(ganti)[2])
    hot, cold = ids[-1], ganti[-1]
    DATA = dict(
        teks=awal, token=[teks(t) for t in ids], id=ids, V=V, D=D, L=L, parameter=int(sum(np.prod(F.get_slice(n).get_shape()) for n in F.keys() if not n.endswith(".attn.bias"))),
        tetangga=[[j, teks(j)] for j in range(hot - 2, hot + 3)],
        barisHot=[round(float(v), 4) for v in WTE[hot, :8]],
        keadaan=b64(warna), bentukKeadaan=list(warna.shape),
        perhatian=[[round(float(v), 4) for v in a] for a in A6],
        logit=b64(np.round((z6 - z6.min()) / (z6.max() - z6.min()) * 255).astype(np.uint8)), logitMin=round(float(z6.min()), 3), logitMaks=round(float(z6.max()), 3),
        jumlahPeluang=round(float(p6.sum()), 6), putaran=putaran,
        cuplikan=b64(np.clip(WTE[hot - 48 : hot + 48, :96] / skala[0] * 127, -127, 127).round().astype(np.int8)),  # 96 × 96 bobot asli, hanya untuk tekstur kotak di kalimat 27
        ganti=dict(id=ganti, atas=atas(pd, 6)),
        banding=[[teks(j), round(float(p6[j]), 5), round(float(pd[j]), 5)] for j in (TOK.encode(w).ids[0] for w in (" water", " coffee", " chocolate", " tea", " cocoa", " beer"))],
    )
    (SINI / "data.js").write_text("// Dibuat buat_data.py dari GPT-2 small (openai-community/gpt2, MIT). Jangan diedit manual.\nwindow.DATA = " + json.dumps(DATA, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in DATA.items() if k not in ("keadaan", "logit", "cuplikan")}, ensure_ascii=False, indent=1))
    print("skala tiap tahap", [round(s, 3) for s in skala])
    print("data.js", (SINI / "data.js").stat().st_size, "byte")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
