"""gguf_baca.py — menulis dua berkas GGUF kecil dari stories260K (F32 dan Q8_0), lalu membacanya kembali.

Tingkat verifikasi: [dijalankan] (gguf 0.19.0 + numpy 2.5.5, CPU, < 5 detik). Modul: M38, bagian s-gguf.
Jalankan dari folder modules/m38-kuantisasi-distilasi/code/:
    python gguf_baca.py            # menulis out/stories260K-F32.gguf dan out/stories260K-Q8_0.gguf bila belum ada
Bobot: karpathy/tinyllamas stories260K.bin + tok512.bin (MIT) dari cache Hugging Face (.work/cache/hf), atau
diunduh bila belum ada (±1,06 MB + 6,2 KB).

PERINGATAN: berkas yang ditulis adalah contoh struktur GGUF, BUKAN model siap pakai. Berkas ini belum diuji dengan
runtime llama.cpp (llama-cli); kunci metadata yang dibutuhkan runtime bisa saja kurang. Dimensi tensor ditulis
dari yang terdalam (aturan GGUF), dan ffn_down (baris 172, bukan kelipatan 32) tidak bisa Q8_0 sehingga tetap F32.
"""
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if "HF_HOME" not in os.environ and (ROOT / ".work" / "cache" / "hf").exists():
    os.environ["HF_HOME"] = str(ROOT / ".work" / "cache" / "hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT  # noqa: E402

OUT = HERE / "out"


def ambil(nama):
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download("karpathy/tinyllamas", f"stories260K/{nama}", local_files_only=True)
    except Exception:
        return hf_hub_download("karpathy/tinyllamas", f"stories260K/{nama}")


def muat_260k():
    """stories260K.bin (format llama2.c lama) → (cfg, dict bobot numpy) dan tok512.bin → (vocab, scores)."""
    raw = open(ambil("stories260K.bin"), "rb").read()
    dim, hid, L, H, KV, V, T = struct.unpack("7i", raw[:28])
    V = abs(V)
    f = np.frombuffer(raw[28:], dtype=np.float32)
    o = 0

    def take(*shape):
        nonlocal o
        n = int(np.prod(shape))
        a = f[o:o + n].reshape(shape)
        o += n
        return a

    kvd = dim * KV // H
    W = dict(emb=take(V, dim), rms_att=take(L, dim), wq=take(L, dim, dim), wk=take(L, kvd, dim), wv=take(L, kvd, dim),
             wo=take(L, dim, dim), rms_ffn=take(L, dim), w1=take(L, hid, dim), w2=take(L, dim, hid), w3=take(L, hid, dim),
             rms_final=take(dim))
    vocab, scores = [], []
    with open(ambil("tok512.bin"), "rb") as fh:
        fh.read(4)
        for _ in range(V):
            s, n = struct.unpack("fi", fh.read(8))
            vocab.append(fh.read(n).decode("utf-8", "replace"))
            scores.append(s)
    cfg = dict(dim=dim, hidden=hid, L=L, H=H, KV=KV, V=V, T=T)
    return cfg, W, vocab, scores


def tulis(path, qtype, cfg, W, vocab, scores):
    """Tulis GGUF arsitektur 'llama' (nama tensor konvensi llama.cpp). Kembalikan daftar tensor yang jatuh ke F32."""
    w = GGUFWriter(str(path), "llama")
    w.add_name("stories260K"); w.add_context_length(cfg["T"]); w.add_embedding_length(cfg["dim"])
    w.add_block_count(cfg["L"]); w.add_feed_forward_length(cfg["hidden"]); w.add_head_count(cfg["H"])
    w.add_head_count_kv(cfg["KV"]); w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(cfg["dim"] // cfg["H"])
    w.add_rope_freq_base(10000.0); w.add_file_type(0 if qtype == QT.F32 else 7)      # 7 = MOSTLY_Q8_0
    w.add_tokenizer_model("llama"); w.add_token_list([v.encode("utf-8") for v in vocab])
    w.add_token_scores([float(s) for s in scores])
    w.add_token_types([3 if i < 3 else (6 if vocab[i].startswith("<0x") else 1) for i in range(len(vocab))])
    w.add_bos_token_id(1); w.add_eos_token_id(2)
    if qtype != QT.F32:
        w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    jatuh = []

    def put(nama, arr, bisa=True):
        arr = np.ascontiguousarray(arr.astype(np.float32))
        if qtype != QT.F32 and bisa and arr.ndim == 2:
            if arr.shape[-1] % 32 == 0:                                  # blok Q8_0 = 32 bobot sepanjang baris
                w.add_tensor(nama, gguf.quants.quantize(arr, qtype), raw_dtype=qtype)
                return
            jatuh.append(nama)
        w.add_tensor(nama, arr)

    put("token_embd.weight", W["emb"])
    for l in range(cfg["L"]):
        put(f"blk.{l}.attn_norm.weight", W["rms_att"][l], False)
        put(f"blk.{l}.attn_q.weight", W["wq"][l]); put(f"blk.{l}.attn_k.weight", W["wk"][l])
        put(f"blk.{l}.attn_v.weight", W["wv"][l]); put(f"blk.{l}.attn_output.weight", W["wo"][l])
        put(f"blk.{l}.ffn_norm.weight", W["rms_ffn"][l], False)
        put(f"blk.{l}.ffn_gate.weight", W["w1"][l]); put(f"blk.{l}.ffn_down.weight", W["w2"][l])
        put(f"blk.{l}.ffn_up.weight", W["w3"][l])
    put("output_norm.weight", W["rms_final"], False)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return jatuh


def baca(path):
    r = GGUFReader(str(path))
    magic, versi, n_tensor, n_kv = struct.unpack("<4sIQQ", open(path, "rb").read(24))
    print(f"{path.name}: {path.stat().st_size} byte, magic {magic.decode()}, versi {versi}, "
          f"tensor {n_tensor}, metadata {n_kv}, alignment {r.alignment}, data mulai {r.data_offset}")
    print("  arsitektur:", r.fields["general.architecture"].contents(),
          "| block_count:", r.fields["llama.block_count"].contents(),
          "| token:", len(r.fields["tokenizer.ggml.tokens"].data))
    for t in r.tensors[:4]:
        print(f"  {t.name:26s} {t.tensor_type.name:5s} {str([int(v) for v in t.shape]):10s} {t.n_bytes:6d} byte  offset {t.data_offset}")
    jumlah = {}
    for t in r.tensors:
        jumlah[t.tensor_type.name] = jumlah.get(t.tensor_type.name, 0) + int(t.n_elements)
    total_b = sum(int(t.n_bytes) for t in r.tensors)
    total_n = sum(int(t.n_elements) for t in r.tensors)
    print(f"  bobot per tipe: {jumlah}; data tensor {total_b} byte = {total_b * 8 / total_n:.3f} bit per bobot")
    return r


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cfg, W, vocab, scores = muat_260k()
    p32, p8 = OUT / "stories260K-F32.gguf", OUT / "stories260K-Q8_0.gguf"
    if not p32.exists():
        tulis(p32, QT.F32, cfg, W, vocab, scores)
    if not p8.exists():
        jatuh = tulis(p8, QT.Q8_0, cfg, W, vocab, scores)
        print("tensor yang tetap F32 di berkas Q8_0 (baris bukan kelipatan 32):", jatuh)
    baca(p32)
    r = baca(p8)
    # cek dekuantisasi satu tensor Q8_0: galat terhadap bobot asli
    t = next(t for t in r.tensors if t.name == "blk.0.attn_q.weight")
    deq = gguf.quants.dequantize(np.array(t.data), QT.Q8_0).reshape(64, 64)
    asli = W["wq"][0]
    d = np.abs(asli.reshape(64, 2, 32)).max(-1) / 127                     # skala per blok 32 (presisi penuh)
    galat = np.abs(deq - asli).reshape(64, 2, 32).max(-1)
    print(f"cek Q8_0 blk.0.attn_q: galat maks {np.abs(deq - asli).max():.5f}; galat / (d/2) maks {(galat / (d / 2)).max():.2f}")
    sys.exit(0)
