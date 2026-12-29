"""constrained_json.py — constrained decoding pada model stories260K dengan dua jalan:
(1) xgrammar 0.2.9 (library structured output yang terpasang) lewat model.generate transformers: JSON Schema dan regex tanggal;
(2) DFA tulis tangan di llm_mini.generate (DFAConstraint) pada GPT kursus: K1 pilihan tertutup, K2 tanggal, K3 struktur.

Tingkat verifikasi: [dijalankan] (inferensi CPU, ±5–15 detik). Modul M26, bagian s-structured.
Jalankan dari folder modules/m26-decoding-sampling/code/:
    python constrained_json.py
Bila xgrammar belum terpasang, bagian (1) dilewati dengan petunjuk pemasangan (uv pip install xgrammar==0.2.9; selalu
--dry-run dulu agar venv bersama tidak rusak).
"""
import json
import time

import m26_util as U


def bagian_xgrammar(vocab, scores):
    try:
        import xgrammar as xgr
    except ImportError:
        print("xgrammar tidak terpasang: uv pip install --dry-run xgrammar==0.2.9 (lalu tanpa --dry-run bila aman)")
        return
    import importlib.metadata as md

    import torch
    print(f"(1) xgrammar {md.version('xgrammar')} pada LlamaForCausalLM 260K")
    m = U.muat_hf()
    enc = ["<unk>", "<s>", "</s>"] + [s.replace(" ", "\u2581") for s in vocab[3:]]   # spasi gaya SentencePiece
    ti = xgr.TokenizerInfo(enc, vocab_type=xgr.VocabType.BYTE_FALLBACK, vocab_size=512, stop_token_ids=[1], add_prefix_space=True)
    comp = xgr.GrammarCompiler(ti)
    schema = {"type": "object", "properties": {"nama": {"type": "string", "maxLength": 8},
              "umur": {"type": "integer", "minimum": 1, "maximum": 99}},
              "required": ["nama", "umur"], "additionalProperties": False}
    t0 = time.time()
    cg = comp.compile_json_schema(json.dumps(schema), any_whitespace=False)
    tc = time.time() - t0
    cr = comp.compile_regex(r"(0[1-9]|[12][0-9]|3[01])-(0[1-9]|1[0-2])-20[0-9]{2}")
    for name, g, prompt in [("json", cg, "Lily was five years old. Her data:"), ("tanggal", cr, "The party was on")]:
        ids = U.encode(prompt, vocab, scores)
        out = m.generate(torch.tensor([ids]), max_new_tokens=40, do_sample=False, eos_token_id=1, pad_token_id=0,
                         logits_processor=[xgr.contrib.hf.LogitsProcessor(g)])          # objek baru tiap panggilan
        new = [t for t in out[0, len(ids):].tolist() if t != 1]
        print(f"   {name:<7}: {''.join(U.piece(vocab, 0, t) for t in new)}")
    mt = xgr.GrammarMatcher(cg)
    bm = xgr.allocate_token_bitmask(1, 512)
    mt.fill_next_token_bitmask(bm)
    sah = [i for i in range(512) if (int(bm[0, i // 32]) >> (i % 32)) & 1]
    print(f"   kompilasi skema {tc:.3f} s · bitmask {tuple(bm.shape)} {bm.dtype} · token sah di awal JSON: {[vocab[i] for i in sah]}")


def bagian_dfa(vocab, scores):
    import torch

    from llm_mini.generate import DFAConstraint, dfa_pilihan, dfa_struktur, dfa_tanggal, generate, token_strings_llama2c
    print("(2) DFA tulis tangan (llm_mini.generate.DFAConstraint) pada GPT kursus, greedy")
    m = U.muat_gpt()
    ts = token_strings_llama2c(vocab)
    for name, (tr, fin), prompt in [("K1", dfa_pilihan(), "Lily's favorite color was"), ("K2", dfa_tanggal(), "The party was on"),
                                    ("K3", dfa_struktur(), "Lily was five years old. Her data:")]:
        con = DFAConstraint(tr, fin, ts)
        ids = U.encode(prompt, vocab, scores)
        r = generate(m, torch.tensor([ids]), max_new_tokens=40, temperature=0, stop_ids=(1,), constraint=con)
        teks = "".join(ts[t] for t in r["new_ids"])
        massa = " ".join(f"{s['mass']:.1e}" for s in r["steps"][:6])
        print(f"   {name}: {teks!r:<32} token {r['new_ids'][:6]}{'…' if len(r['new_ids']) > 6 else ''}  final {con.is_final(r['state'])}")
        print(f"       sah di langkah 0: {int(con.allowed(0).sum())} token · massa sah 6 langkah pertama: {massa}")
        bebas = generate(m, torch.tensor([ids]), max_new_tokens=10, temperature=0, stop_ids=(1,))
        print(f"       tanpa kekangan: {U.decode(vocab, bebas['new_ids'], prev=ids[-1])!r}")


def main():
    t0 = time.time()
    vocab, scores = U.muat_tok()
    bagian_xgrammar(vocab, scores)
    bagian_dfa(vocab, scores)
    print(f"selesai dalam {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
