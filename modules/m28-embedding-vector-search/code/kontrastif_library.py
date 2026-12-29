# [tidak dijalankan: melatih model embedding sungguhan dilarang di kursus ini (tanpa GPU); signature loss dan trainer diintrospeksi di code/introspeksi_api.py]
"""Pola fine-tuning model embedding dengan InfoNCE (MultipleNegativesRankingLoss) + MatryoshkaLoss.

sentence-transformers 6.3.0. Dataset berkolom (anchor, positive[, negative]); kolom negative = hard negative opsional.
"""
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.losses import MatryoshkaLoss, MultipleNegativesRankingLoss

model = SentenceTransformer("ibm-granite/granite-embedding-97m-multilingual-r2")      # 384 dimensi, belum Matryoshka
train_ds = Dataset.from_dict({
    "anchor":   ["Kartu identitas saya retak dan tidak terbaca, apa yang harus dilakukan?"],
    "positive": ["KTP-el yang rusak atau patah dapat diganti dengan membawa kartu lama."],
    "negative": ["KTP-el yang hilang dilaporkan dulu ke kepolisian sebelum dicetak ulang."],   # mirip tapi salah
})
inner = MultipleNegativesRankingLoss(model, scale=20.0)               # scale = 1/tau -> tau = 0,05
loss = MatryoshkaLoss(model, inner, matryoshka_dims=[384, 256, 128, 64])
trainer = SentenceTransformerTrainer(model=model, train_dataset=train_ds, loss=loss)
# trainer.train()   # TIDAK dijalankan di kursus: butuh data ribuan pasangan dan GPU
