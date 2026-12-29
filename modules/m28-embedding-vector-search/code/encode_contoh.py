"""Encode tiga kalimat dengan granite-embedding-311m di CPU: cosine, truncate_dim, dan presisi biner. [dijalankan]

Baris 11–28 sama persis dengan blok kode di halaman modul (bagian 1); sisanya mencetak info tambahan.
Bobot bf16 dihitung dalam float32 (bobot ±1,25 GB; puncak memori proses terukur ±2 GB). Jalankan dari folder modul:  python code/encode_contoh.py
"""
import os, sys, time  # noqa: E401
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
t0 = time.time()

import numpy as np, torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(4)
m = SentenceTransformer("ibm-granite/granite-embedding-311m-multilingual-r2",
                        revision="44399559930365213510b1ee2eb15ded83374f0e", device="cpu",
                        local_files_only=True, model_kwargs={"dtype": torch.float32})
docs = ["Nasi goreng ini terlalu pedas untuk anak-anak.",           # asli
        "Anak kecil akan kepedasan kalau makan nasi goreng ini.",   # parafrasa
        "Nasi goreng ini tidak terlalu pedas untuk anak-anak."]     # negasi
E = m.encode_document(docs, batch_size=32, normalize_embeddings=True)
print(m.similarity(E, E).numpy().round(4))
q = m.encode_query("makanan yang tidak cocok untuk anak kecil")
print("query", q.shape, (E @ q).round(4))
e128 = m.encode(docs[0], truncate_dim=128)                         # potong tanpa normalisasi ulang
e128n = m.encode(docs[0], truncate_dim=128, normalize_embeddings=True)
print(np.linalg.norm(e128).round(4), np.linalg.norm(e128n).round(4))
b = m.encode(docs, precision="ubinary")
print(b.shape, b.dtype)

# --- info tambahan (tidak ditampilkan di blok halaman) ---
print("modul:", [type(mod).__name__ for mod in m], "| dimensi", m.get_embedding_dimension(), "| similarity", m.similarity_fn_name)
print("encode_query == encode_document (prompt kosong):", float(np.abs(m.encode_query(docs[0]) - m.encode_document(docs[0])).max()))
ids = m.tokenizer("Kartu identitas saya retak dan tidak terbaca.")["input_ids"]
print(len(ids), "token:", m.tokenizer.convert_ids_to_tokens(ids))
print(f"total {time.time() - t0:.1f} s")
