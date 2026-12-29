"""hf_generate.py — model.generate transformers pada stories260K (LlamaForCausalLM): jebakan default v5, greedy,
LogitsProcessor kustom, TextStreamer, output_scores vs output_logits, compute_transition_scores, prompt lookup, dan
assisted decoding.

Tingkat verifikasi: [dijalankan] (inferensi CPU, ±5–20 detik). Modul M26, bagian s-penalti, s-logprobs, s-kode.
Jalankan dari folder modules/m26-decoding-sampling/code/:
    python hf_generate.py
"""
import contextlib
import io
import warnings

import m26_util as U


class Tok:
    """Tokenizer minimal untuk TextStreamer: cukup decode(ids). put() juga memanggil decode dengan satu int."""
    def __init__(self, vocab):
        self.vocab = vocab

    def decode(self, ids, **kw):
        ids = [ids] if isinstance(ids, int) else [int(i) for i in ids]
        return U.decode(self.vocab, ids, prev=1)


def main():
    import torch
    import transformers
    from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList, TextStreamer

    vocab, scores = U.muat_tok()
    m = U.muat_hf()
    ids = U.encode("Once upon a time", vocab, scores)
    x = torch.tensor([ids])
    dec = lambda t: U.decode(vocab, t, prev=ids[-1])
    print(f"transformers {transformers.__version__} · parameter unik {sum(p.numel() for p in m.parameters()):,}")

    # 1. jebakan default v5
    g = GenerationConfig()
    d = GenerationConfig._get_default_generation_params()
    print(f"GenerationConfig(): temperature={g.temperature} top_k={g.top_k} top_p={g.top_p} do_sample={g.do_sample} max_length={g.max_length}")
    print("default efektif:", {k: d[k] for k in ("do_sample", "max_length", "temperature", "top_k", "top_p", "repetition_penalty")})
    torch.manual_seed(0)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        gd = m.generate(x, do_sample=True, return_dict_in_generate=True, output_scores=True, eos_token_id=1, pad_token_id=0)
    pesan = [str(w.message) for w in wl if "max_length" in str(w.message)]
    print(f"do_sample=True saja: entri hingga di scores[0] = {int(torch.isfinite(gd.scores[0]).sum())} (top-k 50 aktif); "
          f"panjang {gd.sequences.shape[1]} = prompt {len(ids)} + {gd.sequences.shape[1] - len(ids)}; UserWarning max_length: {bool(pesan)}")

    # 2. greedy lewat GenerationConfig
    out = m.generate(x, generation_config=GenerationConfig(max_new_tokens=40, do_sample=False, eos_token_id=1, pad_token_id=0))
    print("greedy 40 token:", repr(dec(out[0, len(ids):].tolist())))

    # 3. LogitsProcessor kustom: larang " there" (id 383)
    class Larang(LogitsProcessor):
        def __init__(self, ids):
            self.ids = ids

        def __call__(self, input_ids, scores):
            scores[:, self.ids] = -float("inf")
            return scores

    out = m.generate(x, max_new_tokens=20, do_sample=False, eos_token_id=1, pad_token_id=0,
                     logits_processor=LogitsProcessorList([Larang([383])]))
    print("larang ' there':", repr(dec(out[0, len(ids):].tolist())))

    # 4. TextStreamer (stdout ditangkap supaya bisa dicetak bersama keluaran lain)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.generate(x, max_new_tokens=20, do_sample=False, streamer=TextStreamer(Tok(vocab), skip_prompt=True), eos_token_id=1, pad_token_id=0)
    print("TextStreamer stdout:", repr(buf.getvalue()))

    # 5. skor sesudah prosesor vs logit mentah, logprob token sampel
    torch.manual_seed(0)
    gd = m.generate(x, max_new_tokens=6, do_sample=True, temperature=0.7, top_k=5, return_dict_in_generate=True,
                    output_scores=True, output_logits=True, eos_token_id=1, pad_token_id=0)
    ts = m.compute_transition_scores(gd.sequences, gd.scores, normalize_logits=True)[0]
    tl = m.compute_transition_scores(gd.sequences, gd.logits, normalize_logits=True)[0]
    print(f"output_scores[0] hingga: {int(torch.isfinite(gd.scores[0]).sum())} · output_logits[0] hingga: {int(torch.isfinite(gd.logits[0]).sum())}")
    print("token sampel      :", [U.piece(vocab, 0, t) for t in gd.sequences[0, len(ids):].tolist()])
    print("logprob (scores)  :", [round(float(v), 4) for v in ts], "← distribusi sesudah T 0,7 dan top-k 5")
    print("logprob (logits)  :", [round(float(v), 4) for v in tl], "← distribusi asli model")

    # 6. prompt lookup dan assisted decoding tidak mengubah keluaran greedy
    p2 = U.encode("Tom saw a big dog. The big dog was brown. Tom said, the big dog", vocab, scores)
    x2 = torch.tensor([p2])
    a = m.generate(x2, max_new_tokens=40, do_sample=False, eos_token_id=1, pad_token_id=0)
    b = m.generate(x2, max_new_tokens=40, do_sample=False, prompt_lookup_num_tokens=3, eos_token_id=1, pad_token_id=0)
    c = m.generate(x2, max_new_tokens=20, do_sample=False, assistant_model=m, eos_token_id=1, pad_token_id=0)
    print(f"prompt lookup identik dengan greedy: {torch.equal(a, b)} · assistant_model=m identik (20 token): "
          f"{torch.equal(c[0, :len(p2) + 20], a[0, :len(p2) + 20])}")


if __name__ == "__main__":
    main()
