r"""Template percakapan dan label mask (format percakapan v1 Bahasa Mini + replika template ChatML SmolLM2).

Pemilik: M22 Instruction tuning & chat (modules/m22-instruction-tuning/) · rancangan: research/R22-instruction-tuning.md §7.3,
§11.2; format normatif FOUNDATION-SPEC §4 "Format percakapan v1". Antarmuka publik render(...) berasal dari stub orchestrator
(Fase 0B, 24 Des 2026); isi ditulis builder M22 (25 Des 2026). Nama dan signature publik tidak diubah karena dipakai: M22 (sft),
M24, M39. Fungsi tambahan (render_mini, labels_from, render_chatml, qa_messages) adalah bagian dari rancangan R22 §11.2.
Tingkat verifikasi: [dijalankan] (vektor uji R22 §7.3 di tests/test_smoke_sft.py; paritas render_chatml dengan
apply_chat_template SmolLM2 di modules/m22-instruction-tuning/code/render_template.py). Dependensi inti: hanya pustaka standar.

Format percakapan v1 Bahasa Mini:
    <|user|>=88  kata pertanyaan …  <|asisten|>=89  kata jawaban …  <|akhir|>=90
Mask latih = 1 pada kata jawaban DAN <|akhir|> (token akhir giliran wajib dilatih agar model belajar berhenti);
0 pada <|user|>, pertanyaan, dan <|asisten|> (pembuka giliran ditulis aplikasi lewat add_generation_prompt, bukan model).

Contoh:
    >>> from llm_mini.chat_template import qa_messages, render
    >>> conv = qa_messages(5, 22)[2]            # [{"role": "user", "content": "budi membeli bola . siapa yang membeli bola ?"}, …]
    >>> ids, labels = render(conv)
    >>> ids[-4:], labels[-4:]
    ([89, 4, 2, 90], [-100, 4, 2, 90])
"""
from __future__ import annotations

from . import bahasa_mini as bm

IGNORE_INDEX = -100                                   # ignore_index bawaan F.cross_entropy, konvensi HF/trl, dan GPT.forward (M13)
SPECIAL = list(bm.CHAT_TOKENS)                        # ["<|user|>", "<|asisten|>", "<|akhir|>"] → ID 88, 89, 90
VOCAB_CHAT = list(bm.VOCAB_CHAT)                      # 91 token = 88 token Bahasa Mini + 3 special token
STOI = dict(bm.STOI)
USER, ASISTEN, AKHIR = (STOI[s] for s in SPECIAL)
SMOL_DEFAULT_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


def qa_messages(n: int, seed: int) -> list[list[dict]]:
    """bahasa_mini.qa(n, seed) sebagai daftar pesan {'role', 'content'}; isi = kata dipisah spasi (kembar TXT.mini.qa)."""
    out = []
    for conv in bm.qa(n, seed):
        msgs = []
        for q, a in conv:
            msgs += [{"role": "user", "content": " ".join(q)}, {"role": "assistant", "content": " ".join(a)}]
        out.append(msgs)
    return out


def render_mini(messages: list[dict], add_generation_prompt: bool = False,
                train_end_token: bool = True) -> tuple[list[int], list[str], list[int]]:
    """Pesan Bahasa Mini → (ids, peran per token, mask latih). Penanda peran adalah token tunggal.

    peran ∈ {"penanda", "user", "asisten", "akhir"}. train_end_token=False sengaja mengeluarkan <|akhir|> dari mask
    (untuk memperlihatkan kesalahan "model tidak belajar berhenti"; latihan 3 di halaman M22).
    """
    ids, roles, mask = [], [], []

    def put(tok_id: int, role: str, m: int):
        ids.append(tok_id)
        roles.append(role)
        mask.append(m)

    for msg in messages:
        if msg["role"] == "user":
            put(USER, "penanda", 0)
            for w in msg["content"].split():
                put(STOI[w], "user", 0)
        elif msg["role"] == "assistant":
            put(ASISTEN, "penanda", 0)
            for w in msg["content"].split():
                put(STOI[w], "asisten", 1)
            put(AKHIR, "akhir", 1 if train_end_token else 0)
        else:
            raise ValueError(f"format percakapan v1 hanya mengenal user dan assistant, bukan {msg['role']!r}")
    if add_generation_prompt:
        put(ASISTEN, "penanda", 0)                    # pembuka giliran asisten; model melanjutkan dari sini
    return ids, roles, mask


def labels_from(ids: list[int], mask: list[int], ignore_index: int = IGNORE_INDEX) -> list[int]:
    """Label gaya Hugging Face: label[t] = ids[t] bila mask[t] = 1, selain itu ignore_index. Pergeseran dilakukan di loss/collate."""
    return [t if m else ignore_index for t, m in zip(ids, mask)]


def render_chatml(messages: list[dict], add_generation_prompt: bool = False) -> str:
    """Replika persis template SmolLM2-135M-Instruct (tokenizer_config.json rev 12fd25f): system bawaan disisipkan bila
    pesan pertama bukan system; tiap pesan '<|im_start|>peran\\nisi<|im_end|>\\n'; generation prompt '<|im_start|>assistant\\n'."""
    s = ""
    for i, m in enumerate(messages):
        if i == 0 and messages[0]["role"] != "system":
            s += "<|im_start|>system\n" + SMOL_DEFAULT_SYSTEM + "<|im_end|>\n"
        s += "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
    if add_generation_prompt:
        s += "<|im_start|>assistant\n"
    return s


def _chatml_trainable_spans(messages: list[dict]) -> list[tuple[int, int]]:
    """Rentang karakter yang dilatih di string render_chatml: isi asisten + '<|im_end|>\\n' (sama dengan {% generation %} trl)."""
    spans, pos = [], 0
    for i, m in enumerate(messages):
        if i == 0 and messages[0]["role"] != "system":
            pos += len("<|im_start|>system\n" + SMOL_DEFAULT_SYSTEM + "<|im_end|>\n")
        head = "<|im_start|>" + m["role"] + "\n"
        body = m["content"] + "<|im_end|>\n"
        if m["role"] == "assistant":
            spans.append((pos + len(head), pos + len(head) + len(body)))
        pos += len(head) + len(body)
    return spans


def render(conversation: list[dict], tokenizer=None, add_generation_prompt: bool = False) -> tuple[list[int], list[int]]:
    """(ids, labels) dengan label −100 di luar jawaban asisten (ignore_index GPT.forward).

    tokenizer=None → format percakapan v1 Bahasa Mini (render_mini; <|akhir|> ikut dilatih).
    tokenizer=<tokenizer Hugging Face ber-vocab ChatML, mis. SmolLM2> → string render_chatml, lalu token yang awal karakternya
    jatuh di isi asisten atau '<|im_end|>\\n' sesudahnya diberi label = ID-nya (butuh tokenizer "fast" dengan offset).
    """
    if tokenizer is None:
        ids, _, mask = render_mini(conversation, add_generation_prompt)
        return ids, labels_from(ids, mask)
    s = render_chatml(conversation, add_generation_prompt)
    enc = tokenizer(s, add_special_tokens=False, return_offsets_mapping=True)
    spans = _chatml_trainable_spans(conversation)
    ids = list(enc["input_ids"])
    mask = [1 if any(a <= st < b for a, b in spans) else 0 for st, _ in enc["offset_mapping"]]
    return ids, labels_from(ids, mask)


def portion(conversations: list[list[dict]], train_on_all: bool = False) -> dict:
    """Porsi target yang menyumbang loss: Σ|M_i| / Σ(T_i − 1). Posisi 0 tidak pernah menjadi target (R22 §2.5)."""
    targets = trained = 0
    for c in conversations:
        ids, _, mask = render_mini(c)
        targets += len(ids) - 1
        trained += (len(ids) - 1) if train_on_all else sum(mask[1:])
    return {"targets": targets, "trained": trained, "portion": trained / targets if targets else 0.0}


if __name__ == "__main__":
    for c in qa_messages(5, 22):
        ids, roles, mask = render_mini(c)
        print(" ".join(VOCAB_CHAT[i] for i in ids))
        print("   ids", ids, "| mask", mask, f"| dilatih {sum(mask[1:])}/{len(ids) - 1}")
    p = portion(qa_messages(1000, 7))
    print(f"qa(1000, 7): target {p['targets']}, dilatih {p['trained']}, porsi {p['portion']:.4f}")
