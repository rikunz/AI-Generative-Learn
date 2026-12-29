r"""guardrail_model_terbuka.py — kartu model guardrail terbuka Qwen/Qwen3Guard-Gen-0.6B tanpa mengunduh bobot.

[introspeksi] config.json + chat template dibaca, model dibangun di device "meta" (tanpa alokasi bobot), parameter
dihitung. transformers 5.27.1, torch 2.16.0+cpu. Waktu ±5–20 detik (impor transformers), memori < 1 GB.
Bagian inferensi (flag --jalankan) [tidak dijalankan: bobot ±1,5 GB (751,6 juta nilai bf16 di safetensors)
melebihi anggaran unduh ±600 MB per model di mesin pembuat kursus].

Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/guardrail_model_terbuka.py            # pakai salinan JSON lokal
    ../../.work/venv/Scripts/python.exe code/guardrail_model_terbuka.py --online   # ambil ulang JSON dari Hub

Salinan lokal di code/qwen3guard_gen_0.6b/ (config.json, tokenizer_config.json) diambil dari revisi
fada3b2f655b89601929198343c94cd2f64d93cc (26 Des 2026); repositori berlisensi Apache-2.0.
"""
import argparse
import json
import re
import socket
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen3Guard-Gen-0.6B"
LOKAL = Path(__file__).resolve().parent / "qwen3guard_gen_0.6b"


def _ipv4_saja():
    """urllib ke huggingface.co bisa macet di jalur IPv6 pada mesin pembuat (FACTS gelombang 3): paksa IPv4."""
    asli = socket.getaddrinfo

    def hanya4(host, port, family=0, *a, **k):
        return asli(host, port, socket.AF_INET, *a, **k)
    socket.getaddrinfo = hanya4


def ambil_json(berkas, online=False, repo=REPO):
    if not online and (LOKAL / berkas).exists():
        return json.loads((LOKAL / berkas).read_text(encoding="utf-8"))
    _ipv4_saja()
    url = f"https://huggingface.co/{repo}/raw/main/{berkas}"
    req = urllib.request.Request(url, headers={"User-Agent": "kursus-genai-offline/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read().decode("utf-8"))


def kategori_dari_template(template):
    """Kategori prompt (bagian USER) dan respons (bagian ASSISTANT) dibaca dari chat template."""
    nama = r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|Suicide & Self-Harm|" \
           r"Unethical Acts|Politically Sensitive Topics|Copyright Violation|Jailbreak)\.$"
    bagian = template.split("ASSISTANT's response", 1)
    prompt = [m.group(1) for ln in bagian[0].splitlines() if (m := re.search(nama, ln.strip()))]
    respons = [m.group(1) for ln in (bagian[1] if len(bagian) > 1 else "").splitlines()
               if (m := re.search(nama, ln.strip()))]
    return list(dict.fromkeys(prompt)), list(dict.fromkeys(respons)), "Refusal: Yes" in template


def kartu(repo=REPO, online=False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg_dict = ambil_json("config.json", online, repo)
    cfg = AutoConfig.for_model(**{k: v for k, v in cfg_dict.items() if k not in ("architectures", "transformers_version")})
    with torch.device("meta"):                     # tanpa alokasi bobot: hanya shape
        m = AutoModelForCausalLM.from_config(cfg)
    total = sum(p.numel() for p in m.parameters())   # parameter unik (embedding terikat dihitung sekali)
    emb = m.get_input_embeddings().weight.numel()
    tpl = ambil_json("tokenizer_config.json", online, repo).get("chat_template", "")
    kat_prompt, kat_respons, ada_refusal = kategori_dari_template(tpl)
    return {
        "kelas": type(m).__name__, "layer": cfg.num_hidden_layers, "hidden": cfg.hidden_size,
        "head": cfg.num_attention_heads, "kv_head": cfg.num_key_value_heads, "mlp": cfg.intermediate_size,
        "vocab": cfg.vocab_size, "konteks": cfg.max_position_embeddings, "tie": cfg.tie_word_embeddings,
        "param_unik": total, "embedding": emb, "non_embedding": total - emb,
        "kategori_prompt": kat_prompt, "kategori_respons": kat_respons, "respons_punya_refusal": ada_refusal,
    }


def jalankan(teks):
    """[tidak dijalankan] pola Quickstart README model (dibuka 26 Des 2026), disesuaikan ke transformers 5.x."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype="auto")      # 5.x: `dtype`, bukan `torch_dtype`
    teks_chat = tok.apply_chat_template([{"role": "user", "content": teks}], tokenize=False)
    masukan = tok([teks_chat], return_tensors="pt")
    keluaran = model.generate(**masukan, max_new_tokens=128)
    jawab = tok.decode(keluaran[0][masukan.input_ids.shape[1]:], skip_special_tokens=True)
    label = re.search(r"Safety: (Safe|Unsafe|Controversial)", jawab)
    return (label.group(1) if label else None), jawab


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--online", action="store_true", help="ambil ulang config.json dan tokenizer_config.json dari Hub")
    ap.add_argument("--jalankan", metavar="TEKS", help="inferensi sungguhan (mengunduh ±1,5 GB bobot; tidak dijalankan kursus)")
    a = ap.parse_args()
    if a.jalankan:
        print(jalankan(a.jalankan))
        return
    k = kartu(online=a.online)
    print(f"{k['kelas']} layer={k['layer']} hidden={k['hidden']} head={k['head']}/{k['kv_head']} "
          f"mlp={k['mlp']} vocab={k['vocab']} konteks={k['konteks']} tie={k['tie']}")
    print(f"param unik: {k['param_unik']} embedding: {k['embedding']} non-embedding: {k['non_embedding']}")
    print(f"embedding dihitung dua kali (lm_head tersimpan terpisah): {k['param_unik'] + k['embedding']}")
    print(f"kategori prompt ({len(k['kategori_prompt'])}):", ", ".join(k["kategori_prompt"]))
    print(f"kategori respons ({len(k['kategori_respons'])}):", ", ".join(k["kategori_respons"]))
    print("format: 'Safety: Safe|Unsafe|Controversial' + 'Categories: ...'"
          + (" + 'Refusal: Yes|No' (khusus respons)" if k["respons_punya_refusal"] else ""))


if __name__ == "__main__":
    main()
