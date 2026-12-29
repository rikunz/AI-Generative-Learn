# -*- coding: utf-8 -*-
"""[dijalankan] Kemas aset browser assets/models/rag-praterhitung.js untuk lab M29 (tanpa model, < 1 detik).

Sumber:
  - research/data/R29-rag.json: korpus fiktif Arunika (10 dokumen), 50 pertanyaan uji, jawaban contoh
    (10 jawaban nyata Qwen/Qwen2.5-0.5B dari run riset 24 Des 2026 + 10 jawaban rancangan berlabel emas),
    grid chunking BM25 (validasi), snapshot harga 24 Des 2026;
  - code/out/rerank_cpu.json (hasil rerank_cpu.py di mesin ini): cosine dense 50 x 46, kandidat RRF, logit reranker,
    cosine kalimat jawaban vs chunk.
Chunk acuan dibangun ulang dengan project/llm_mini/rag.py (fungsi yang sama dengan lab) dan dicocokkan dengan sidecar.

Jalankan dari folder modul:  ../../.work/venv/Scripts/python.exe code/buat_aset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rag import chunks_korpus  # noqa: E402

OUT = ROOT / "assets" / "models" / "rag-praterhitung.js"


def main() -> None:
    S = json.loads((ROOT / "research" / "data" / "R29-rag.json").read_text(encoding="utf-8"))
    R = json.loads((HERE / "out" / "rerank_cpu.json").read_text(encoding="utf-8"))
    docs = S["korpus_arunika"]["dokumen"]
    ch = chunks_korpus(docs, c=64, judul=True)
    assert [c["id"] for c in ch] == R["chunks"] == [c["id"] for c in S["chunks_acuan"]["chunks"]]
    assert all(a["text"] == b["text"] for a, b in zip(ch, S["chunks_acuan"]["chunks"]))
    J = S["jawaban_contoh"]
    kc = R["kalimat_cos"]
    cos_of = {(x["sumber"], x["q"], x.get("nama"), x["kalimat"]): x["cos"] for x in kc}

    jm = {}
    for qid, g in J["jawaban_model"].items():
        jm[qid] = {"konteks": g["konteks"], "jawaban": g["jawaban_model"], "label_emas": J["label_emas_model"][qid],
                   "kalimat": [{"kalimat": r["kalimat"], "cos": cos_of[("model", qid, None, r["kalimat"])]} for r in g["cek"]]}
        if "prompt_token" in g:
            jm[qid]["prompt_token"] = g["prompt_token"]
    jr = [{"q": a["q"], "nama": a["nama"],
           "kalimat": [{"kalimat": r["kalimat"], "label_emas": r["label_emas"], "cos": cos_of[("rancang", a["q"], a["nama"], r["kalimat"])]}
                       for r in a["kalimat"]]} for a in J["jawaban_rancang"]]

    st = S["korpus_arunika"]["statistik"]
    aset = {
        "format": "rag-praterhitung-v1",
        "meta": {
            "tanggal": "2026-12-25",
            "sumber": "korpus, pertanyaan, jawaban contoh, harga: research/data/R29-rag.json (24 Des 2026); skor dense dan logit: "
                      "modules/m29-rag/code/rerank_cpu.py (25 Des 2026, CPU float32)",
            "lisensi_teks": "ditulis sendiri untuk kursus oleh agent riset M29 (usulan CC0); seluruh isi fiktif",
            "peringatan": "Perpustakaan Kota Arunika, aturan, tarif, dan alamat surel (.example) di dalamnya rekaan.",
            "statistik": {"dokumen": st["dokumen"], "kata": st["total_kata"], "token_o200k": st["token_o200k"],
                          "token_per_kata_o200k": st["token_per_kata_o200k"], "pertanyaan": st["pertanyaan"], "tak_terjawab": st["tak_terjawab"]},
            "embedder": {"repo": "ibm-granite/granite-embedding-97m-multilingual-r2", "revisi": "d0638e6c9b1f30388df3fd3187951b547c422883",
                         "lisensi": "Apache-2.0", "dimensi": 384, "pooling": "CLS + normalisasi L2", "dtype": R["dtype_embedder"]},
            "reranker": {"repo": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "revisi": "1427fd652930e4ba29e8149678df786c240d8825",
                         "lisensi": "Apache-2.0", "parameter": 117641603, "keluaran": "logit mentah (activation_fn=Identity), bukan peluang",
                         "dtype": R["dtype_reranker"]},
            "generator": {"repo": "Qwen/Qwen2.5-0.5B", "lisensi": "Apache-2.0", "decode": J["generator"]["decode"],
                          "dtype": "bf16 (CPU)", "catatan": J["generator"]["catatan"], "tanggal": "2026-12-24",
                          "skrip": "run riset R29 (.work/scratch/riset-M29/ukur3.py); reproduksi: modules/m29-rag/code/generasi_cpu.py"},
            "library": "sentence-transformers 6.3.0, transformers 5.27.1, torch 2.16.0+cpu",
            "rerank_cpu_detik": {"dense": R["detik_dense"], "rerank": R["detik_rerank"], "pasangan": R["pasangan_rerank"]},
        },
        "dokumen": [{"id": d["id"], "judul": d["judul"], "tanggal": d["tanggal"], "teks": d["teks"]} for d in docs],
        "pertanyaan": [{"id": q["id"], "q": q["q"], "jenis": q["jenis"], "bukti": q["bukti"], "jawaban": q["jawaban"]}
                       for q in S["pertanyaan_uji"]["pertanyaan"]],
        "chunks": [{"id": c["id"], "doc": c["doc"], "text": c["text"]} for c in ch],
        "dense": R["dense"],
        "kandidat": R["pertanyaan"],
        "metrik": R["metrik"],
        "grid": S["grid_chunking_bm25"]["grid"],
        "jawaban_model": jm,
        "jawaban_rancang": jr,
        "generator_prompt": J["generator"]["prompt_template"],
        "harga": S["harga_snapshot"],
    }
    js = ("/* rag-praterhitung — korpus FIKTIF \"Perpustakaan Kota Arunika\" (10 dokumen, 46 chunk acuan, 50 pertanyaan uji)\n"
          "   + skor dense granite-97m, logit reranker mmarco (CPU), 10 jawaban nyata Qwen2.5-0.5B, jawaban rancangan berlabel,\n"
          "   snapshot harga 24 Des 2026. Dibuat builder M29 dengan modules/m29-rag/code/buat_aset.py (25 Des 2026).\n"
          "   Rincian sumber dan lisensi: rag-praterhitung.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          "V.assets['rag-praterhitung'] = " + json.dumps(aset, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
    OUT.write_text(js, encoding="utf-8")
    print(f"tulis {OUT.relative_to(ROOT)} · {OUT.stat().st_size / 1024:.1f} KB · chunk {len(ch)} · pertanyaan {len(aset['pertanyaan'])} "
          f"· logit {sum(len(p['logit']) for p in R['pertanyaan'])} pasangan · kalimat ber-cosine {len(kc)}")


if __name__ == "__main__":
    main()
