"""Inferensi CPU opus-mt-id-en -> aset marian-align (cross-attention untuk lab-alignment) [dijalankan].

Model : Helsinki-NLP/opus-mt-id-en (MarianMT, Transformer encoder–decoder 6 + 6 layer, data OPUS 2019).
Revisi: refs/pr/2 = PR konversi SFconvertbot yang berisi model.safetensors. Cabang main hanya punya
        pytorch_model.bin format pickle lama, yang DITOLAK torch >= 2.6 (weights_only=True). Jangan
        mengakalinya dengan weights_only=False: memuat pickle berarti menjalankan kode dari berkas.
Tanpa training. Butuh ±1 GB RAM dan ±1 menit di CPU (unduhan pertama ±291 MB ke HF_HOME).

Resep (R09 §7.2):
  1. generate(num_beams=6, max_new_tokens=48) -> g (g[0] = <pad> = decoder_start_token_id)
  2. forward teacher-forced pada keluaran sendiri: model(**batch, decoder_input_ids=g, output_attentions=True)
  3. baris posisi decoder t (masukan g[t]) dipakai saat memproduksi g[t+1]
  4. subword -> kata: "▁" memulai kata; . , ? ! : ; " berdiri sendiri; lainnya (termasuk ') menempel.
     Kolom dijumlah per kata sumber, baris dirata-rata per kata target.
  5. simpan l6h0 = layer decoder ke-6 head 0 (head guided alignment Marian) dan rata-rata 8 head tiap layer.

Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\ekstrak_alignment.py
"""
import hashlib
import json
import os
import re
import time
import warnings

os.environ.setdefault("HF_HOME", "d:/Thoriq/Courses/AI Generative/.work/cache/hf")
import numpy as np
import torch

torch.set_num_threads(4)
import transformers
from huggingface_hub import snapshot_download
from transformers import MarianMTModel, MarianTokenizer

# keluaran bersih: peringatan "pip install sacremoses" (normalisasi Moses dilewati; tidak berpengaruh pada
# kalimat ASCII sederhana) dan "max_new_tokens dan max_length sama-sama diset" tidak berbahaya
warnings.filterwarnings("ignore", message="Recommended: pip install sacremoses")
transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()

NAME, REV = "Helsinki-NLP/opus-mt-id-en", "refs/pr/2"
HERE = os.path.dirname(os.path.abspath(__file__))
ASET = os.path.normpath(os.path.join(HERE, "..", "..", "..", "assets", "models"))

# 20 pasangan kalimat buatan sendiri (riset M09, 24 Des 2026): sumber Indonesia -> referensi Inggris.
KALIMAT = [
    ("Kucing hitam itu tidur di dapur.", "The black cat is sleeping in the kitchen."),
    ("Budi membeli buku baru di pasar.", "Budi bought a new book at the market."),
    ("Rumah saya dekat sekolah.", "My house is near the school."),
    ("Sari sedang membaca buku merah.", "Sari is reading a red book."),
    ("Anjing besar itu mengejar bola.", "The big dog chased the ball."),
    ("Saya tidak suka kopi panas.", "I do not like hot coffee."),
    ("Mereka pergi ke pantai kemarin.", "They went to the beach yesterday."),
    ("Buku itu dibaca oleh Dewi.", "The book was read by Dewi."),
    ("Ibu memasak nasi goreng untuk kami.", "Mother cooked fried rice for us."),
    ("Di mana stasiun kereta terdekat?", "Where is the nearest train station?"),
    ("Adik saya suka bermain sepak bola.", "My little brother likes playing football."),
    ("Pintu rumah itu berwarna merah.", "The door of the house is red."),
    ("Tiga ekor kambing makan rumput di sawah.", "Three goats are eating grass in the rice field."),
    ("Hujan turun sejak pagi.", "It has been raining since the morning."),
    ("Kami belajar bahasa Inggris setiap hari.", "We study English every day."),
    ("Apakah kamu sudah makan?", "Have you eaten yet?"),
    ("Mobil merah itu milik ayah saya.", "The red car belongs to my father."),
    ("Guru baru kami sangat ramah.", "Our new teacher is very friendly."),
    ("Dia menulis surat panjang kepada temannya.", "She wrote a long letter to her friend."),
    ("Burung kecil itu bernyanyi setiap pagi.", "The little bird sings every morning."),
]

# Tautan alignment emas buatan tangan riset M09 (9 kalimat, 63 tautan), di tingkat TOKEN:
# indeks kalimat -> {indeks token keluaran k di g (g[0] = <pad>): himpunan indeks token sumber}
EMAS = {
    0: {1: {2}, 2: {1}, 3: {0}, 4: {3}, 5: {3}, 6: {4}, 8: {5}, 9: {6}, 10: {7}},
    1: {1: {0, 1}, 2: {0, 1}, 3: {2}, 5: {4}, 6: {3}, 7: {5}, 9: {6}, 10: {7}, 11: {8}},
    4: {1: {2}, 2: {1}, 3: {0}, 6: {3}, 8: {4}, 9: {5}, 10: {6}},
    5: {1: {0}, 2: {1}, 3: {1}, 4: {1}, 5: {2}, 6: {4}, 7: {3}, 8: {5}, 9: {6}},
    6: {1: {0}, 2: {1}, 3: {2}, 5: {3}, 6: {4}, 7: {5}, 8: {6}},
    8: {1: {0}, 2: {1}, 3: {3}, 4: {2}, 5: {4}, 6: {5}, 7: {6}, 8: {7}},
    9: {1: {0, 1}, 5: {4}, 6: {4}, 7: {3}, 8: {2}, 9: {5}, 10: {6}},
    16: {1: {2}, 2: {1}, 3: {0}, 4: {3}, 5: {3}, 6: {5}, 7: {4}, 8: {6}, 9: {7}},
    17: {1: {2}, 2: {1}, 3: {0}, 5: {3}, 6: {4}, 7: {5}, 8: {6}},
}
TANDA_BACA = re.compile(r'^[\.\,\?\!\:\;\"]+$')


def kelompokkan(tokens):
    """Subword SentencePiece -> [(kata, [indeks token])]."""
    words = []
    for i, t in enumerate(tokens):
        if t == "</s>":
            words.append(["</s>", [i]])
        elif t.startswith("\u2581") or not words or TANDA_BACA.match(t) or words[-1][0] == "</s>":
            words.append([t.replace("\u2581", ""), [i]])
        elif TANDA_BACA.match(words[-1][0]):
            words.append([t, [i]])
        else:                                   # menempel: lanjutan kata, termasuk apostrof
            words[-1][0] += t
            words[-1][1].append(i)
    return words


def matriks_kata(M, tw, sw):
    """M: (T_dec, T_src) bobot token. Baris k memproduksi g[k+1] = token target ke-k (tanpa <pad>)."""
    W = np.zeros((len(tw), len(sw)))
    for i, (_, ks) in enumerate(tw):
        rows = M[ks, :]
        for j, (_, ss) in enumerate(sw):
            W[i, j] = rows[:, ss].sum(1).mean()
    return W


def muat_model():
    tok = MarianTokenizer.from_pretrained(NAME, revision=REV)
    model = MarianMTModel.from_pretrained(NAME, revision=REV, attn_implementation="eager").eval()
    return tok, model


def ekstrak(tok, model, src):
    b = tok([src], return_tensors="pt")
    with torch.no_grad():
        g = model.generate(**b, num_beams=6, max_new_tokens=48)
        g1 = model.generate(**b, num_beams=1, do_sample=False, max_new_tokens=48)
        fw = model(**b, decoder_input_ids=g, output_attentions=True)   # teacher forcing pada keluaran sendiri
    ca = torch.stack([a[0] for a in fw.cross_attentions]).numpy()     # (6 layer, 8 head, T_dec, T_src)
    return {
        "hyp": tok.decode(g[0], skip_special_tokens=True),
        "hyp_greedy": tok.decode(g1[0], skip_special_tokens=True),
        "src_tok": tok.convert_ids_to_tokens(b["input_ids"][0].tolist()),
        "tgt_tok": tok.convert_ids_to_tokens(g[0].tolist()),
        "ca": ca,
    }


def akurasi(raw, ambil_baris, geser=1):
    """Akurasi argmax terhadap tautan emas; baris </s> dan kolom </s> dikecualikan."""
    hit = tot = 0
    for si, emas in EMAS.items():
        ca, n_tgt = raw[si]["ca"], len(raw[si]["tgt_tok"])
        S = ca.shape[-1]
        for k, srcset in emas.items():
            if k == n_tgt - 1:
                continue
            srcset = {s for s in srcset if s < S - 1}
            if not srcset:
                continue
            row = ambil_baris(ca, k - geser)[: S - 1]
            hit += int(int(np.argmax(row)) in srcset)
            tot += 1
    return round(hit / tot, 3), tot


if __name__ == "__main__":
    t0 = time.time()
    tok, model = muat_model()
    n_param = sum(p.numel() for p in model.parameters())
    # commit yang benar-benar dipakai = nama folder snapshot di cache (berlaku juga dengan HF_HUB_OFFLINE=1)
    sha = os.path.basename(snapshot_download(NAME, revision=REV, local_files_only=True,
                                             allow_patterns=["config.json"]))
    t_load = time.time() - t0
    print(f"model dimuat {t_load:.1f} s | parameter {n_param:,} | commit {sha} | transformers {transformers.__version__} | torch {torch.__version__}")
    t1 = time.time()
    raw = [ekstrak(tok, model, src) for src, _ in KALIMAT]
    t_inf = time.time() - t1
    print(f"inferensi 20 kalimat (beam 6 + greedy + forward): {t_inf:.1f} s")

    pairs = []
    for (src, ref), r in zip(KALIMAT, raw):
        sw, tw = kelompokkan(r["src_tok"]), kelompokkan(r["tgt_tok"][1:])     # buang <pad> awal
        pairs.append({
            "src": src, "ref": ref, "hyp": r["hyp"], "hyp_greedy": r["hyp_greedy"],
            "src_words": [w for w, _ in sw], "tgt_words": [w for w, _ in tw],
            "l6h0": np.round(matriks_kata(r["ca"][5, 0], tw, sw), 3).tolist(),
            "layers_avg": [np.round(matriks_kata(r["ca"][l].mean(0), tw, sw), 3).tolist() for l in range(6)],
        })
        print(f"{src}  ->  {r['hyp']}   (greedy: {r['hyp_greedy']})")

    ev = {"keluaran": {}, "masukan": {}, "massa_eos": {}}
    for l in range(6):
        ev["keluaran"][f"L{l + 1}"], n = akurasi(raw, lambda ca, k, l=l: ca[l, :, k, :].mean(0))
        ev["masukan"][f"L{l + 1}"], _ = akurasi(raw, lambda ca, k, l=l: ca[l, :, k, :].mean(0), geser=0)
        ev["massa_eos"][f"L{l + 1}"] = round(float(np.mean([r["ca"][l].mean(0)[:-1, -1].mean() for r in raw])), 3)
    ev["keluaran"]["L6_head0"], _ = akurasi(raw, lambda ca, k: ca[5, 0, k, :])
    ev["keluaran"]["L5_head7"], _ = akurasi(raw, lambda ca, k: ca[4, 7, k, :])
    ev["n_tautan"] = n
    print("akurasi argmax vs tautan emas:", json.dumps(ev, ensure_ascii=False))

    meta = {
        "model": NAME, "revisi": REV, "commit": sha, "parameter": n_param,
        "arsitektur": "MarianMT: Transformer encoder-decoder 6 + 6 layer, d_model 512, 8 head, FFN 2048, vocab 54.796",
        "lisensi": "Apache-2.0 (kartu model Hugging Face) dan CC-BY 4.0 (README OPUS-MT-train); atribusi Tiedemann & Thottingal (2020)",
        "dibuat": "2026-12-25", "skrip": "modules/m09-seq2seq-attention/code/ekstrak_alignment.py",
        "pustaka": f"torch {torch.__version__}, transformers {transformers.__version__}, CPU",
        "konvensi": "baris = kata keluaran (posisi decoder t dipakai untuk token g[t+1]); kolom = kata sumber + </s>; "
                    "l6h0 = layer decoder 6 head 0; layers_avg[l] = rata-rata 8 head layer l+1; dibulatkan 3 desimal",
    }
    data = {"format": "marian-align-v1", "meta": meta, "eval": ev, "pairs": pairs}
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    js = ("/* marian-align — bobot cross-attention MarianMT opus-mt-id-en (Helsinki-NLP, data OPUS 2019) untuk 20 kalimat\n"
          "   Indonesia buatan sendiri. Hasil inferensi CPU, bukan training. Lisensi: Apache-2.0 (kartu model HF) dan CC-BY 4.0\n"
          "   (README OPUS-MT-train); atribusi Tiedemann & Thottingal (2020). Rincian: marian-align.NOTICE.md.\n"
          "   Dibuat oleh modules/m09-seq2seq-attention/code/ekstrak_alignment.py; dipakai lab-alignment (M09). */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          f"V.assets['marian-align'] = {body};\n}})();\n")
    out_js = os.path.join(ASET, "marian-align.js")
    with open(out_js, "w", encoding="utf-8", newline="\n") as f:
        f.write(js)
    size = os.path.getsize(out_js)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    print(f"ditulis {out_js}: {size:,} byte | sha256(JSON) {digest}")

    idn = lambda x: f"{x:,}".replace(",", ".")          # 72.718.336 (gaya Indonesia)
    dec = lambda x: f"{x:.1f}".replace(".", ",")        # 4,3
    notice = f"""# NOTICE — aset `marian-align`

- **Isi:** bobot cross-attention decoder→encoder model terjemahan Indonesia→Inggris untuk 20 pasangan kalimat buatan sendiri, dalam bentuk matriks kata (baris = kata keluaran, kolom = kata sumber + `</s>`): `l6h0` (layer decoder 6, head 0) dan `layers_avg` (rata-rata 8 head untuk tiap layer 1–6), plus terjemahan beam 6 (`hyp`), terjemahan greedy (`hyp_greedy`), referensi buatan sendiri (`ref`), dan akurasi argmax tiap layer terhadap 63 tautan alignment emas buatan tangan riset M09 (`eval`). Disimpan di `VAI.assets['marian-align']`. Dipakai `lab-alignment` dan Gambar 9.3 (M09).
- **Model sumber:** [`Helsinki-NLP/opus-mt-id-en`](https://huggingface.co/Helsinki-NLP/opus-mt-id-en), revisi `{REV}` (PR konversi SFconvertbot berisi `model.safetensors`, commit `{sha}`). MarianMT 6 + 6 layer, d_model 512, 8 head, vocab 54.796, {idn(n_param)} parameter (dihitung `sum(p.numel())`). Bobot asli OPUS-MT `opus-2019-12-18` ("transformer-align").
- **Lisensi:** kartu model Hugging Face menulis `apache-2.0`; README [OPUS-MT-train](https://github.com/Helsinki-NLP/OPUS-MT-train) menyatakan model pra-latih OPUS-MT didistribusikan dengan CC-BY 4.0. Keduanya permisif dan tidak share-alike, jadi aset disimpan di `assets/models/` dengan atribusi: Jörg Tiedemann dan Santhosh Thottingal (2020), *OPUS-MT – Building open translation services for the World*, EAMT 2020 (https://aclanthology.org/2020.eamt-1.61/). Kalimat dan referensi Inggris ditulis sendiri untuk kursus ini (riset M09, 24 Des 2026).
- **Tanggal dibuat:** 25 Desember 2026.
- **Pustaka:** Python 3.12, torch {torch.__version__}, transformers {transformers.__version__}, sentencepiece, CPU (4 thread). Model dimuat {dec(t_load)} s; inferensi 20 kalimat {dec(t_inf)} s (satu mesin, beban paralel).
- **Perintah pembuat** (dari `modules/m09-seq2seq-attention/`): `..\\..\\.work\\venv\\Scripts\\python.exe code\\ekstrak_alignment.py`
- **Resep:** `MarianMTModel.from_pretrained(name, revision="{REV}", attn_implementation="eager")` (tanpa `eager`, `cross_attentions` kosong); `generate(num_beams=6, max_new_tokens=48)`; forward teacher-forced pada keluaran sendiri dengan `output_attentions=True`; baris posisi decoder t (masukan g[t]) dipakai untuk token g[t+1]; subword digabung menjadi kata (kolom dijumlah, baris dirata-rata); dibulatkan 3 desimal.
- **Ukuran berkas:** {idn(size)} byte. SHA-256 isi JSON: `{digest}`.
- **Perubahan:** tidak ada penyuntingan tangan; isi persis keluaran skrip. Bobot model tidak ikut dikemas.
- **Catatan:** ini cross-attention Transformer (2019), bukan attention RNN 2014. Bobot menunjukkan dari mana informasi diambil, bukan alignment pasti atau alasan model.
"""
    with open(os.path.join(ASET, "marian-align.NOTICE.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(notice)

    # vektor uji R09 §7.2 (dibaca ulang dari hasil)
    p1, p10, p8 = pairs[0], pairs[9], pairs[7]
    cek = lambda p, a, b: p["l6h0"][p["tgt_words"].index(a)][p["src_words"].index(b)]
    print("uji: black-hitam", cek(p1, "black", "hitam"), "| cat-Kucing", cek(p1, "cat", "Kucing"),
          "| The-(Kucing, hitam, itu)", [cek(p1, "The", w) for w in ("Kucing", "hitam", "itu")])
    print("uji: nearest-terdekat", cek(p10, "nearest", "terdekat"), "| train-kereta", cek(p10, "train", "kereta"),
          "| station-stasiun", cek(p10, "station", "stasiun"))
    print("uji: goddess-Dewi", cek(p8, "goddess", "Dewi"), "| It-(Buku, itu)", [cek(p8, "It", w) for w in ("Buku", "itu")])
    row = p1["l6h0"][1]
    print("normalisasi ulang tanpa </s> (black-hitam):", round(row[1] / (1 - row[-1]), 3))
    print(f"total waktu {time.time() - t0:.1f} s")
