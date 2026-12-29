"""M11 · Embedding posisi terlatih punya batas keras: tidak ada baris untuk posisi ≥ n_positions.

Tingkat verifikasi: [dijalankan] — GPT-2 mini berbobot ACAK dari konfigurasi (bukan training), CPU, < 5 detik.
Bagian kedua hanya membaca config.json dari cache Hugging Face (tanpa bobot): HF_HOME=.work/cache/hf, local_files_only.
Jalankan dari folder modules/m11-posisi/:  python code/batas_wpe.py
"""
import torch
from transformers import AutoConfig, GPT2Config, GPT2LMHeadModel

torch.set_num_threads(4)


def main() -> None:
    torch.manual_seed(0)
    cfg = GPT2Config(n_positions=8, n_embd=32, n_layer=1, n_head=2, vocab_size=100, bos_token_id=0, eos_token_id=0)
    model = GPT2LMHeadModel(cfg).eval()                       # bobot acak; hanya untuk melihat bentuk dan batas
    print("wpe:", tuple(model.transformer.wpe.weight.shape), "| wte:", tuple(model.transformer.wte.weight.shape))
    with torch.no_grad():
        print("8 token → logits", tuple(model(torch.zeros(1, 8, dtype=torch.long)).logits.shape))
        try:
            model(torch.zeros(1, 9, dtype=torch.long))
        except Exception as e:  # noqa: BLE001
            print("9 token →", type(e).__name__ + ":", str(e).splitlines()[0])

    for repo in ("openai-community/gpt2", "google-bert/bert-base-uncased", "FacebookAI/roberta-base"):
        c = AutoConfig.from_pretrained(repo, local_files_only=True)
        n = c.max_position_embeddings                          # GPT-2: alias dari n_positions
        jumlah = f"{n * c.hidden_size:,}".replace(",", ".")
        print(f"{repo}: max_position_embeddings = {n}, hidden = {c.hidden_size} → tabel posisi {n} × {c.hidden_size}"
              f" = {jumlah} parameter")


if __name__ == "__main__":
    main()
