"""m41_umum.py — pembantu bersama skrip M41: memuat stories260K + tokenizer tok512, korpus uji, metrik.

Bukan skrip mandiri; diimpor oleh logit_lens_cpu.py, patching_cpu.py, induction_cpu.py, probe_kontrol.py, test_hooks.py.
Model: karpathy/tinyllamas stories260K (MIT) dari cache Hugging Face proyek (.work/cache/hf); bila belum ada, diunduh
(stories260K.bin 1.056.540 byte, tok512.bin 6.227 byte). Kelas GPT dari project/llm_mini (M13); hook dari
project/llm_mini/hooks.py (M41).
"""
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                            # root kursus
if "HF_HOME" not in os.environ and (ROOT / ".work" / "cache" / "hf").exists():
    os.environ["HF_HOME"] = str(ROOT / ".work" / "cache" / "hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(ROOT / "project"))
try:
    sys.stdout.reconfigure(encoding="utf-8")                      # vocab tok512 memuat karakter non-ASCII
except Exception:
    pass

import torch  # noqa: E402

from llm_mini.model import GPT  # noqa: E402

torch.set_num_threads(4)
REPO = "karpathy/tinyllamas"

# Korpus uji R41 (research/data/R41-interp-dasar.json → korpus_uji_260k): 8 cerita pendek bergaya TinyStories yang
# ditulis sendiri oleh agent riset (bukan cuplikan dataset), memuat dialog bertanda kutip untuk probe "di dalam kutipan".
KORPUS = [
    'Once upon a time, there was a little girl named Lily. She loved to play in the park with her red ball. One day, she saw a small dog under a tree. "Hello, dog," Lily said. "Do you want to play with me?" The dog wagged its tail and ran to her. They played all day. When the sun went down, Lily said, "I will come back tomorrow." The dog was very happy.',
    'Tim had a big blue car. He liked to drive it around his room. One day, his mom said, "Tim, it is time to clean up." Tim did not want to stop. "Can I play a little more?" he asked. Mom smiled and said, "Yes, but then you must help me." Tim played for a short time. Then he put his car away and helped his mom. She gave him a big hug.',
    'Sue and Ben went to the beach with their dad. The water was cold, but the sand was warm. Ben found a shiny shell. "Look, Sue!" he said. "This shell is so pretty." Sue wanted the shell too. "Can I have it?" she asked. Ben thought for a moment. "We can share it," he said. Sue was happy. They put the shell in a box and took it home.',
    'One day, a little bird could not fly. It sat on the ground and felt sad. A kind girl named Mia saw the bird. "Poor bird," she said. "I will help you." Mia gave the bird some water and a little bread. The bird ate and drank. After a while, it flapped its wings. "Thank you," the bird seemed to say. Then it flew up into the sky.',
    'Max wanted to bake a cake for his mom. He got eggs, milk, and flour. "This will be the best cake," Max said. But he made a big mess. Flour was everywhere! His mom came into the kitchen. "What happened here?" she asked. Max felt bad. "I wanted to make you a cake," he said. Mom laughed and said, "Let us make it together." They baked a yummy cake.',
    'There was a big tree in the garden. Every day, Lily and Tim sat under the tree and read books. One day, Tim said, "I want to climb the tree." Lily was scared. "Be careful, Tim," she said. Tim climbed up slowly. From the top, he could see the whole town. "It is so beautiful up here!" he said. Then he came down, and they read another book.',
    'Anna had a teddy bear named Bobo. She took Bobo everywhere. One day, she could not find him. "Where is Bobo?" Anna cried. Her dad helped her look. They looked under the bed and in the car. At last, Anna found Bobo in the garden. "There you are!" she said. She gave Bobo a big hug and never lost him again.',
    'The sun was shining, and the birds were singing. Tom and his friend Sam went to the lake. They wanted to catch a fish. Sam said, "I think we need a big net." Tom shook his head. "We just need to be patient," he said. They waited and waited. Then Tom felt a pull. "I got one!" he shouted. It was a small, happy fish. They let it go back into the water.',
]


def ambil(nama: str) -> str:
    from huggingface_hub import hf_hub_download
    try:                                                          # pakai cache bila sudah ada (tanpa jaringan)
        return hf_hub_download(REPO, f"stories260K/{nama}", local_files_only=True)
    except Exception:
        return hf_hub_download(REPO, f"stories260K/{nama}")


class Tok512:
    """Tokenizer llama2.c (tok512.bin), aturan encode persis run.c dan LM.tok.encode di JavaScript:
    BOS 1, spasi dummy, karakter atau fallback byte (ID = byte + 3), lalu merge berskor tertinggi."""

    def __init__(self, path: str, V: int = 512):
        self.vocab, self.scores = [], []
        with open(path, "rb") as f:
            f.read(4)                                             # max_token_length
            for _ in range(V):
                s, n = struct.unpack("fi", f.read(8))
                self.vocab.append(f.read(n).decode("utf-8", "replace"))
                self.scores.append(s)
        self.look = {}
        for i, s in enumerate(self.vocab):
            self.look.setdefault(s, i)

    def encode(self, text: str, bos: bool = True) -> list[int]:
        ids = [1] if bos else []
        if text:
            ids.append(self.look[" "])
        for ch in text:
            ids += [self.look[ch]] if ch in self.look else [b + 3 for b in ch.encode("utf-8")]
        while True:
            best, bid, bi = -1e10, -1, -1
            for i in range(1 if bos else 0, len(ids) - 1):
                j = self.look.get(self.vocab[ids[i]] + self.vocab[ids[i + 1]])
                if j is not None and self.scores[j] > best:
                    best, bid, bi = self.scores[j], j, i
            if bi < 0:
                return ids
            ids[bi:bi + 2] = [bid]

    def id(self, s: str) -> int:
        return self.look[s]

    def piece(self, i: int) -> str:
        """Potongan mentah vocab (BOS = '\\n<s>\\n'); dipakai untuk label kutipan seperti riset R41."""
        return self.vocab[i]


def muat():
    """→ (model GPT stories260K mode eval, tokenizer Tok512)."""
    model = GPT.from_llama2c(ambil("stories260K.bin"))
    return model.eval(), Tok512(ambil("tok512.bin"))


def LD(logits: torch.Tensor, a: int, b: int, pos: int = -1) -> float:
    """Logit difference di posisi pos: logit[a] − logit[b] (batch 0)."""
    return float(logits[0, pos, a] - logits[0, pos, b])


def nll(logits: torch.Tensor, ids: list[int]) -> torch.Tensor:
    """NLL token berikutnya per posisi: (T − 1,) untuk batch 0."""
    lp = torch.log_softmax(logits[0, :-1].float(), -1)
    return -lp.gather(1, torch.tensor(ids[1:])[:, None])[:, 0]


def fmt(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}"
