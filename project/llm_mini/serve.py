r"""Server inferensi mini untuk GPT kursus: antrean berbatas, penjadwal tingkat iterasi, streaming SSE gaya OpenAI.

Pemilik: M39 Inference Engine & Serving (modules/m39-inference-serving/) · rancangan: research/R39-inference-serving.md
§4.3 dan §11. Antarmuka publik `create_app(model, tokenizer=None, max_batch=8)` berasal dari stub orchestrator (Fase 0B,
24 Des 2026) dan tidak diubah karena dipakai M46. Tambahan publik M39: ServeConfig, ServeMetrics, stream_tokens,
BahasaMiniTokenizer, main.

Tingkat verifikasi: [smoke] — tests/test_smoke_serve.py (server lokal di thread menjawab permintaan streaming dengan
model `smoke` berbobot acak; token stream = generate() langsung; 429 saat antrean penuh; pembatalan; /metrics), < 60 dtk.

Dependensi: inti hanya torch (lewat model dan generate.py milik M26). FastAPI dan uvicorn (tercatat di riset R39,
terpasang di venv kursus: fastapi 0.168.4, uvicorn 0.58.0) diimpor di dalam create_app() dan main() saja, sehingga
`import llm_mini.serve` tetap jalan tanpa keduanya.

Desain (sama dengan mesin sungguhan, versi mainan):
  - Satu thread worker memegang model (forward PyTorch tidak aman dipanggil banyak thread dan memblokir event loop).
  - Antrean menunggu berbatas `ServeConfig.max_queue`; bila penuh → HTTP 429 + Retry-After (backpressure).
  - Penjadwal tingkat iterasi (continuous batching): setiap iterasi worker memasukkan permintaan antre selama slot
    berjalan < max_batch, lalu memajukan SETIAP urutan berjalan satu token. Urutan yang selesai langsung keluar dan
    slotnya diisi di iterasi berikutnya. Catatan jujur: forward tiap urutan masih dijalankan satu per satu (tanpa
    kernel batch), jadi yang ditiru adalah penjadwalannya, bukan keuntungan lebar pita memorinya.
  - Setiap urutan memakai KV cache GPT sendiri (prefill sekali, lalu decode satu token per langkah).
  - TTFT dihitung sejak permintaan diterima (termasuk waktu antre); TPOT = (t_terakhir − t_pertama)/(n − 1).
  - Klien putus → Starlette membatalkan generator SSE → blok `finally` memberi sinyal batal → worker membuang urutan.

Contoh (dari folder project/):
    >>> from llm_mini.model import GPT, CONFIGS
    >>> from llm_mini.serve import create_app, BahasaMiniTokenizer
    >>> app = create_app(GPT(CONFIGS["smoke"]), BahasaMiniTokenizer(), max_batch=4)
    $ python -m llm_mini.serve --config mini --port 8000        # lalu: curl http://127.0.0.1:8000/health
"""
import asyncio   # tanpa "from __future__ import annotations": FastAPI membaca anotasi Request saat runtime
import json
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator

import torch

from .generate import pick, process_logits

__all__ = ["ServeConfig", "ServeMetrics", "BahasaMiniTokenizer", "stream_tokens", "create_app", "main"]

_SAMPLING_KEYS = ("temperature", "top_k", "top_p", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty")


# ------------------------------------------------------------------------------------------------------------------
# Konfigurasi, tokenizer adaptor, dan metrik
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class ServeConfig:
    """Pengaturan server. Ubah lewat `app.state.engine.cfg` sebelum server berjalan (create_app tidak menerima argumen ini
    agar signature stub tetap)."""
    max_queue: int = 8                 # permintaan menunggu maksimum; lebih dari ini → 429
    max_tokens_cap: int = 256          # batas atas max_tokens per permintaan
    default_max_tokens: int = 32
    retry_after_s: int = 1             # nilai header Retry-After saat 429
    delay_ms: float = 0.0              # jeda buatan per iterasi (demo/uji streaming dan pembatalan); 0 = tanpa jeda
    model_name: str = "llm_mini"
    sampling: dict = field(default_factory=lambda: {"temperature": 0.0})   # default bila permintaan tidak menyebut


class BahasaMiniTokenizer:
    """Adaptor tokenizer kata Bahasa Mini (llm_mini.bahasa_mini, 88 token + 3 token chat) ke antarmuka server:
    encode(teks) → list[int], decode(ids) → str, piece(id, pertama) → potongan teks satu token.
    Kata di luar kosakata dibuang (dicatat di `last_unknown`)."""

    def __init__(self):
        from . import bahasa_mini as bm
        self.bm = bm
        self.stoi = bm.STOI
        self.itos = bm.VOCAB_CHAT
        self.eos_id = bm.STOI["</s>"]
        self.last_unknown: list[str] = []

    def encode(self, text: str) -> list[int]:
        words = re.findall(r"<\|[a-z]+\|>|</?s>|[a-z]+|[.?]", text.lower())
        self.last_unknown = [w for w in words if w not in self.stoi]
        return [self.stoi[w] for w in words if w in self.stoi]

    def piece(self, tok: int, first: bool = False) -> str:
        w = self.itos[tok] if 0 <= tok < len(self.itos) else f"<{tok}>"
        return w if (first or w in (".", "?")) else " " + w

    def decode(self, ids: list[int]) -> str:
        return "".join(self.piece(t, i == 0) for i, t in enumerate(ids))


class ServeMetrics:
    """Metrik minimum gaya Prometheus (ditulis tangan, tanpa dependensi). Nama berawalan llm_mini_."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ttft: list[float] = []
        self.tpot: list[float] = []
        self.requests_total = 0
        self.rejected_total = 0
        self.cancelled_total = 0
        self.prompt_tokens_total = 0
        self.generation_tokens_total = 0

    def observe_ttft(self, seconds: float) -> None:
        with self.lock:
            self.ttft.append(float(seconds))

    def observe_tpot(self, seconds: float) -> None:
        with self.lock:
            self.tpot.append(float(seconds))

    @staticmethod
    def _quantile(xs: list[float], q: float) -> float:
        """Persentil nearest-rank (sama dengan simulator Lab 39.2): urutkan, ambil indeks ceil(q·n) − 1."""
        if not xs:
            return float("nan")
        s = sorted(xs)
        import math
        return s[max(0, math.ceil(q * len(s)) - 1)]

    def prometheus_text(self, queue_depth: int = 0, running: int = 0) -> str:
        with self.lock:
            out: list[str] = []
            for name, xs, help_ in (("llm_mini_time_to_first_token_seconds", self.ttft, "TTFT per permintaan, termasuk antre"),
                                    ("llm_mini_time_per_output_token_seconds", self.tpot, "TPOT per permintaan")):
                out += [f"# HELP {name} {help_}", f"# TYPE {name} summary"]
                out += [f'{name}{{quantile="{q}"}} {self._quantile(xs, q):.6f}' for q in (0.5, 0.95, 0.99)]
                out += [f"{name}_sum {sum(xs):.6f}", f"{name}_count {len(xs)}"]
            for name, kind, val in (("llm_mini_requests_total", "counter", self.requests_total),
                                    ("llm_mini_requests_rejected_total", "counter", self.rejected_total),
                                    ("llm_mini_requests_cancelled_total", "counter", self.cancelled_total),
                                    ("llm_mini_prompt_tokens_total", "counter", self.prompt_tokens_total),
                                    ("llm_mini_generation_tokens_total", "counter", self.generation_tokens_total),
                                    ("llm_mini_requests_waiting", "gauge", queue_depth),
                                    ("llm_mini_requests_running", "gauge", running)):
                out += [f"# TYPE {name} {kind}", f"{name} {val}"]
        return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------------------------
# Loop token: prefill sekali, lalu decode satu token per langkah dengan KV cache
# ------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def stream_tokens(model, idx, cfg: dict | None = None, rng=None, cancel: threading.Event | None = None) -> Iterator[int]:
    """Hasilkan token satu per satu (generator), memakai sampler normatif M26 (process_logits + pick).

    model : GPT kursus (forward(idx, cache=…) → (logits, loss)); tanpa new_cache → hitung ulang penuh tiap langkah.
    idx   : list ID prompt atau LongTensor (1, T).
    cfg   : {"max_new_tokens", "stop_ids", "temperature", "top_k", "top_p", "min_p", "repetition_penalty", …}.
    rng   : llm_mini.rng.Rng (satu uniform per token, identik dengan generate()); None → u = 0,5 (cukup untuk T = 0).
    cancel: threading.Event; bila di-set, generator berhenti sebelum menghitung token berikutnya.
    Token stop tidak di-yield (sama dengan generate()). Berhenti juga saat konteks mencapai block_size model.
    Nilai kembali generator (StopIteration.value): "stop" (token stop), "length" (max_new_tokens atau block_size),
    atau "cancelled".
    """
    cfg = dict(cfg or {})
    max_new = int(cfg.pop("max_new_tokens", 32))
    stop_ids = tuple(cfg.pop("stop_ids", ()))
    opts = {k: cfg[k] for k in _SAMPLING_KEYS if k in cfg}
    ids = [int(t) for t in (idx[0].tolist() if isinstance(idx, torch.Tensor) else idx)]
    if not ids:
        raise ValueError("prompt kosong: minimal satu token")
    block = getattr(getattr(model, "config", None), "block_size", 10 ** 9)
    model.eval()
    cache = model.new_cache(1) if hasattr(model, "new_cache") else None

    def forward_last(new_ids: list[int]) -> torch.Tensor:
        if cache is not None:
            logits, _ = model(torch.tensor([new_ids], dtype=torch.long), cache=cache)
        else:
            logits, _ = model(torch.tensor([ids], dtype=torch.long))
        return logits[0, -1]

    logits = forward_last(ids)                                   # prefill → logit token pertama
    for step in range(max_new):
        if cancel is not None and cancel.is_set():
            return "cancelled"
        if len(ids) >= block:
            return "length"                                      # konteks model penuh
        probs = process_logits(logits, ids, **opts)
        nxt = pick(probs, rng.uniform() if rng is not None else 0.5)
        if nxt in stop_ids:
            return "stop"
        ids.append(nxt)
        yield nxt
        if cancel is not None and cancel.is_set():
            return "cancelled"
        if step + 1 < max_new and len(ids) < block:
            logits = forward_last([nxt])                         # decode: satu token, KV cache bertambah satu posisi
    return "length"


# ------------------------------------------------------------------------------------------------------------------
# Penjadwal: satu worker, antrean berbatas, slot berjalan ≤ max_batch
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class _Job:
    ids: list
    max_tokens: int
    sampling: dict
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue
    cancel: threading.Event = field(default_factory=threading.Event)
    t_arrive: float = field(default_factory=time.perf_counter)
    gen: Iterator[int] | None = None
    n: int = 0
    t_first: float | None = None
    t_last: float | None = None


class _Engine:
    def __init__(self, model, tokenizer, max_batch: int, cfg: ServeConfig):
        self.model, self.tok, self.max_batch, self.cfg = model, tokenizer, max(1, int(max_batch)), cfg
        self.metrics = ServeMetrics()
        self.waiting: deque[_Job] = deque()
        self.running: list[_Job] = []
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.stop_ids = (tokenizer.eos_id,) if getattr(tokenizer, "eos_id", None) is not None else ()

    # --- dipanggil dari event loop
    def submit(self, job: _Job) -> bool:
        with self.cv:
            self.metrics.requests_total += 1
            if len(self.waiting) >= self.cfg.max_queue:
                self.metrics.rejected_total += 1
                return False
            self.waiting.append(job)
            self.cv.notify()
        return True

    def depth(self) -> tuple[int, int]:
        with self.cv:
            return len(self.waiting), len(self.running)

    def start(self) -> None:
        if self.thread is None or not self.thread.is_alive():
            self.stop.clear()
            self.thread = threading.Thread(target=self._loop, name="llm_mini-worker", daemon=True)
            self.thread.start()

    def shutdown(self) -> None:
        self.stop.set()
        with self.cv:
            self.cv.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=5)

    # --- thread worker
    def _emit(self, job: _Job, item) -> None:
        job.loop.call_soon_threadsafe(job.out.put_nowait, item)

    def _finish(self, job: _Job, reason: str) -> None:
        if job.n > 1 and job.t_first is not None:
            self.metrics.observe_tpot((job.t_last - job.t_first) / (job.n - 1))
        with self.metrics.lock:
            self.metrics.generation_tokens_total += job.n
            if reason == "cancelled":
                self.metrics.cancelled_total += 1
        if reason != "cancelled":
            self._emit(job, ("end", reason))

    def _loop(self) -> None:
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        while not self.stop.is_set():
            with self.cv:
                while not self.waiting and not self.running and not self.stop.is_set():
                    self.cv.wait(timeout=0.5)
                while self.waiting and len(self.running) < self.max_batch:      # admisi tingkat iterasi
                    job = self.waiting.popleft()
                    if job.cancel.is_set():
                        self._finish(job, "cancelled")
                        continue
                    cfg = dict(self.cfg.sampling, **job.sampling, max_new_tokens=job.max_tokens, stop_ids=self.stop_ids)
                    job.gen = stream_tokens(self.model, job.ids, cfg, cancel=job.cancel)
                    self.running.append(job)
                batch = list(self.running)
            for job in batch:                                                   # satu token per urutan per iterasi
                if job.cancel.is_set():
                    self._finish(job, "cancelled")
                    self._drop(job)
                    continue
                try:
                    tok = next(job.gen)
                except StopIteration as e:
                    self._finish(job, e.value or ("length" if job.n >= job.max_tokens else "stop"))
                    self._drop(job)
                    continue
                now = time.perf_counter()
                if job.t_first is None:
                    job.t_first = now
                    self.metrics.observe_ttft(now - job.t_arrive)               # termasuk waktu antre
                job.t_last = now
                job.n += 1
                self._emit(job, ("tok", tok))
            if self.cfg.delay_ms > 0:
                time.sleep(self.cfg.delay_ms / 1000)

    def _drop(self, job: _Job) -> None:
        with self.cv:
            if job in self.running:
                self.running.remove(job)


# ------------------------------------------------------------------------------------------------------------------
# Aplikasi HTTP
# ------------------------------------------------------------------------------------------------------------------
def create_app(model, tokenizer=None, max_batch: int = 8):
    """Aplikasi FastAPI dengan POST /v1/chat/completions (stream SSE atau JSON), GET /health, GET /metrics.

    model     : GPT kursus (atau objek dengan antarmuka forward/new_cache yang sama).
    tokenizer : objek dengan encode(teks), decode(ids), piece(id, pertama) dan opsional eos_id; None → BahasaMiniTokenizer.
    max_batch : jumlah urutan yang berjalan bersamaan (slot penjadwal tingkat iterasi).
    Pengaturan lain ada di `app.state.engine.cfg` (ServeConfig); metrik di `app.state.engine.metrics`.
    """
    from contextlib import asynccontextmanager

    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

    tok = tokenizer if tokenizer is not None else BahasaMiniTokenizer()
    engine = _Engine(model, tok, max_batch, ServeConfig())

    @asynccontextmanager
    async def lifespan(app):
        engine.start()                    # model sudah di memori; worker dinyalakan saat server start
        yield
        engine.shutdown()

    app = FastAPI(title="llm_mini serve", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.engine = engine

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        w, r = engine.depth()
        return PlainTextResponse(engine.metrics.prometheus_text(w, r), media_type="text/plain; version=0.0.4")

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        text = "\n".join(str(m.get("content", "")) for m in body.get("messages", []))
        ids = tok.encode(text)
        if not ids:
            return JSONResponse({"error": {"type": "invalid_request_error", "message": "prompt tidak berisi token yang dikenal"}}, status_code=400)
        max_tokens = max(1, min(int(body.get("max_tokens", engine.cfg.default_max_tokens)), engine.cfg.max_tokens_cap))
        sampling = {k: body[k] for k in _SAMPLING_KEYS if k in body}
        job = _Job(ids, max_tokens, sampling, asyncio.get_running_loop(), asyncio.Queue())
        if not engine.submit(job):
            return JSONResponse({"error": {"type": "rate_limit_error", "message": "antrean penuh, coba lagi"}},
                                status_code=429, headers={"Retry-After": str(engine.cfg.retry_after_s)})
        with engine.metrics.lock:
            engine.metrics.prompt_tokens_total += len(ids)
        rid, created, name = "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time()), engine.cfg.model_name

        def chunk(delta: dict, finish=None) -> str:
            obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": name,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

        if body.get("stream", False):
            want_usage = bool((body.get("stream_options") or {}).get("include_usage"))

            async def sse():
                n = 0
                try:
                    yield chunk({"role": "assistant", "content": ""})
                    while True:
                        kind, val = await job.out.get()
                        if kind == "tok":
                            yield chunk({"content": tok.piece(val, n == 0)})
                            n += 1
                        else:
                            yield chunk({}, val)
                            if want_usage:       # chunk usage: choices kosong (klien jangan mengindeks choices[0])
                                yield "data: " + json.dumps({"id": rid, "object": "chat.completion.chunk", "created": created, "model": name, "choices": [],
                                                             "usage": {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}}) + "\n\n"
                            yield "data: [DONE]\n\n"
                            return
                finally:
                    job.cancel.set()             # klien putus atau stream selesai → worker berhenti memakai slot

            return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        out_ids, finish = [], "stop"
        while True:
            kind, val = await job.out.get()
            if kind == "tok":
                out_ids.append(val)
            else:
                finish = val
                break
        return {"id": rid, "object": "chat.completion", "created": created, "model": name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": tok.decode(out_ids)}, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out_ids), "total_tokens": len(ids) + len(out_ids)}}

    return app


def main(argv: list[str] | None = None) -> None:
    """`python -m llm_mini.serve --config mini --port 8000`: GPT kursus berbobot acak (atau state_dict dari --state)
    + tokenizer Bahasa Mini, dilayani di http://127.0.0.1:<port>."""
    import argparse

    import uvicorn

    from .model import CONFIGS, GPT

    ap = argparse.ArgumentParser(description="server streaming llm_mini (M39)")
    ap.add_argument("--config", default="mini", choices=["smoke", "mini"])
    ap.add_argument("--state", default=None, help="state_dict hasil training (opsional)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch", type=int, default=8)
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    model = GPT(CONFIGS[a.config])
    if a.state:
        model.load_state_dict(torch.load(a.state, map_location="cpu"))
    uvicorn.run(create_app(model, BahasaMiniTokenizer(), max_batch=a.max_batch), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
