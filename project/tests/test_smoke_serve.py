"""Smoke test server streaming llm_mini (satu permintaan streaming selesai; token sama dengan generasi langsung).

Pemilik: M39 Inference Engine & Serving (modules/m39-inference-serving/) · rancangan: research/R39-inference-serving.md §11.
Tingkat verifikasi: [smoke]. Batas: ≤ 60 detik di CPU, model mainan saja (CURRICULUM §5): GPT preset `smoke`
(d 16, T 16, 8.256 parameter) berbobot acak, tokenizer kata Bahasa Mini. Tidak ada training.

Dijalankan dari folder project/:  python -m pytest -q tests/test_smoke_serve.py   (atau: python tests/test_smoke_serve.py)

Yang dibuktikan: pipa HTTP → antrean → worker → SSE berjalan ujung ke ujung; format stream gaya OpenAI benar
(chunk role, chunk konten, chunk finish_reason, chunk usage dengan choices kosong, `data: [DONE]`); token yang di-stream
identik dengan generate() milik M26 (greedy); antrean penuh → 429 + Retry-After; klien putus → urutan dibatalkan;
/metrics memuat TTFT dan penghitung. Yang TIDAK dibuktikan: kecepatan, kualitas teks, atau perilaku di bawah beban nyata.
"""
import json
import os
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project/ (bila dijalankan langsung)

import pytest  # noqa: E402

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
uvicorn = pytest.importorskip("uvicorn")

import torch  # noqa: E402

from llm_mini.generate import generate  # noqa: E402
from llm_mini.model import CONFIGS, GPT  # noqa: E402
from llm_mini.serve import BahasaMiniTokenizer, create_app, stream_tokens  # noqa: E402

torch.set_num_threads(min(4, torch.get_num_threads()))
PROMPT = "budi makan"


def _model():
    torch.manual_seed(0)
    return GPT(CONFIGS["smoke"]).eval()


class _Server:
    """uvicorn di thread latar pada port bebas (pola prototipe riset R39 §4.3)."""

    def __init__(self, app):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        t0 = time.perf_counter()
        while not self.server.started:
            if time.perf_counter() - t0 > 20:
                raise RuntimeError("server tidak naik dalam 20 detik")
            time.sleep(0.02)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def _metric(text, name):
    for line in text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    raise KeyError(name)


def test_stream_tokens_sama_dengan_generate():
    """Loop token server (KV cache, sampler M26) = generate() M26 untuk prompt dan konfigurasi yang sama (greedy)."""
    model, tok = _model(), BahasaMiniTokenizer()
    ids = tok.encode(PROMPT)
    lewat_server = list(stream_tokens(model, ids, {"max_new_tokens": 10, "stop_ids": (tok.eos_id,), "temperature": 0.0}))
    langsung = generate(model, ids, max_new_tokens=10, stop_ids=(tok.eos_id,), temperature=0.0)["new_ids"]
    assert lewat_server == langsung and len(langsung) >= 1


def test_server_streaming_satu_permintaan():
    model, tok = _model(), BahasaMiniTokenizer()
    app = create_app(model, tok, max_batch=4)
    body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 10, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    with _Server(app) as base:
        assert httpx.get(base + "/health", timeout=10).json() == {"status": "ok"}
        lines, t0, t_first = [], time.perf_counter(), None
        with httpx.stream("POST", base + "/v1/chat/completions", json=body, timeout=30) as r:
            status, ctype = r.status_code, r.headers.get("content-type", "")
            for line in r.iter_lines():
                if line.startswith("data: "):
                    lines.append(line)
                    if t_first is None and '"content": "' in line and '"content": ""' not in line:
                        t_first = time.perf_counter() - t0
        metrics = httpx.get(base + "/metrics", timeout=10).text
    assert status == 200 and "text/event-stream" in ctype
    assert lines[-1] == "data: [DONE]"
    objs = [json.loads(x[6:]) for x in lines[:-1]]
    assert objs[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    teks = "".join(o["choices"][0]["delta"].get("content", "") for o in objs if o["choices"])
    n_konten = sum(1 for o in objs[1:] if o["choices"] and o["choices"][0]["delta"].get("content"))
    finish = [o["choices"][0]["finish_reason"] for o in objs if o["choices"] and o["choices"][0]["finish_reason"]]
    usage = [o["usage"] for o in objs if not o["choices"]]
    assert n_konten >= 1 and finish and finish[0] in ("length", "stop")
    assert usage and usage[0]["completion_tokens"] == n_konten and usage[0]["prompt_tokens"] == len(tok.encode(PROMPT))
    langsung = generate(_model(), tok.encode(PROMPT), max_new_tokens=10, stop_ids=(tok.eos_id,), temperature=0.0)["new_ids"]
    assert teks == tok.decode(langsung)                                       # token stream = generasi langsung
    assert _metric(metrics, "llm_mini_requests_total") == 1
    assert _metric(metrics, 'llm_mini_time_to_first_token_seconds') > 0
    assert _metric(metrics, "llm_mini_generation_tokens_total") == n_konten
    print(f"\nstatus {status} {ctype}; {len(lines)} baris data; teks: {teks!r}; finish {finish[0]}; usage {usage[0]}")
    print(f"TTFT klien {t_first * 1000:.1f} ms (termasuk koneksi pertama)")
    print("\n".join(x for x in metrics.splitlines() if x.startswith("llm_mini_") and ("quantile=\"0.5\"" in x or "{" not in x)))


def test_antrean_penuh_429():
    app = create_app(_model(), BahasaMiniTokenizer(), max_batch=1)
    app.state.engine.cfg.max_queue = 0                                        # setiap permintaan ditolak
    with _Server(app) as base:
        r = httpx.post(base + "/v1/chat/completions", json={"messages": [{"role": "user", "content": PROMPT}]}, timeout=10)
        m = httpx.get(base + "/metrics", timeout=10).text
    assert r.status_code == 429 and r.headers.get("retry-after") == "1"
    assert r.json()["error"]["type"] == "rate_limit_error"
    assert _metric(m, "llm_mini_requests_rejected_total") == 1


def test_klien_putus_dibatalkan():
    app = create_app(_model(), BahasaMiniTokenizer(), max_batch=2)
    app.state.engine.cfg.delay_ms = 40                                        # jeda buatan agar ada waktu memutus
    body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 12, "temperature": 0, "stream": True}
    with _Server(app) as base:
        with httpx.stream("POST", base + "/v1/chat/completions", json=body, timeout=30) as r:
            for i, line in enumerate(r.iter_lines()):
                if line.startswith("data: ") and i >= 2:
                    break                                                     # keluar dari blok with = koneksi ditutup
        batal, t0 = 0.0, time.perf_counter()
        while time.perf_counter() - t0 < 5:
            batal = _metric(httpx.get(base + "/metrics", timeout=10).text, "llm_mini_requests_cancelled_total")
            if batal >= 1:
                break
            time.sleep(0.1)
    assert batal == 1


if __name__ == "__main__":
    t0 = time.perf_counter()
    for fn in (test_stream_tokens_sama_dengan_generate, test_server_streaming_satu_permintaan, test_antrean_penuh_429, test_klien_putus_dibatalkan):
        t = time.perf_counter()
        fn()
        print(f"LOLOS {fn.__name__} ({time.perf_counter() - t:.2f} dtk)")
    print(f"total {time.perf_counter() - t0:.1f} dtk")
