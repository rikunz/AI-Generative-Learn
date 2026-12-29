r"""Satu mesin inferensi sungguhan di Windows CPU: llama-server (llama.cpp) sebagai proses anak, diukur lewat SSE. [dijalankan]

Inferensi saja, tanpa training. Yang diukur: cold start sampai GET /health = 200; TTFT dan TPOT di klien untuk tiga
panjang prompt, masing-masing dikirim dua kali (panggilan kedua memakai prefix cache); thinking mati vs hidup (Qwen3);
1/2/4 permintaan serentak dengan -np 4; cuplikan /metrics. Angka dari server (objek `timings`) ikut dicetak.

    cd modules/m39-inference-serving
    ..\..\.work\venv\Scripts\python.exe code\mesin_cpu_contoh.py --server <folder>\llama-server.exe --model <folder>\Qwen3-0.6B-Q4_0.gguf

Bila biner atau model tidak ada, skrip mencetak petunjuk unduh lalu keluar dengan kode 0.
Biner Windows CPU: https://github.com/ggml-org/llama.cpp/releases/download/b13683/llama-b13683-bin-win-cpu-x64.zip
Model kecil (Apache-2.0): https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

PARA = ("Kota Arunika terletak di tepi sungai yang lebar. Setiap pagi para pedagang membuka kios di pasar "
        "terapung, menjual sayur, ikan, dan kain tenun. Anak-anak berangkat ke sekolah dengan perahu kecil. ")
PETUNJUK = """Biner atau model tidak ditemukan. Langkah pemasangan (Windows, tanpa kompilasi):
  1. Unduh dan ekstrak https://github.com/ggml-org/llama.cpp/releases/download/b13683/llama-b13683-bin-win-cpu-x64.zip
  2. Unduh https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf (428.970.080 byte)
  3. Jalankan ulang: python code/mesin_cpu_contoh.py --server <folder>/llama-server.exe --model <file>.gguf"""


def port_bebas() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def nyalakan(exe: str, model: str, ctx: int, np_: int, threads: int):
    port = port_bebas()
    args = [exe, "-m", model, "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-t", str(threads),
            "-np", str(np_), "--metrics", "--no-webui", "--log-disable"]
    t0 = time.perf_counter()
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while True:                                                   # 503 "Loading model" → 200 {"status":"ok"}
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    break
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        if p.poll() is not None:
            raise RuntimeError("llama-server berhenti sebelum siap")
        if time.perf_counter() - t0 > 90:
            p.kill()
            raise RuntimeError("llama-server tidak siap dalam 90 detik")
        time.sleep(0.02)
    return p, port, time.perf_counter() - t0


def stream(port: int, body: dict, endpoint: str = "/v1/chat/completions") -> dict:
    """Kirim permintaan stream, catat waktu tiap event konten/reasoning (sisi klien) dan `timings` dari server."""
    body = dict(body, stream=True)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, ev, timings, usage = time.perf_counter(), [], None, None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:                                             # satu baris SSE per iterasi
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            timings, usage = obj.get("timings", timings), obj.get("usage", usage)
            for ch in obj.get("choices") or []:                   # chunk usage punya choices kosong
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    ev.append((time.perf_counter() - t0, "r" if d.get("reasoning_content") else "c"))
    t_all, t_ans = [t for t, _ in ev], [t for t, k in ev if k == "c"]
    return {"ttft": t_all[0] if t_all else None, "jawaban": t_ans[0] if t_ans else None, "n": len(ev),
            "n_think": sum(1 for _, k in ev if k == "r"), "total": t_all[-1] if t_all else None,
            "tpot": (t_all[-1] - t_all[0]) / (len(t_all) - 1) if len(t_all) > 1 else None, "server": timings or {}, "usage": usage or {}}


def ringkas(nama: str, r: dict) -> str:
    s = r["server"]
    srv = (f"server: prompt_n {s.get('prompt_n')}, cache_n {s.get('cache_n')}, prefill {s.get('prompt_per_second', 0):.1f} tok/s, "
           f"decode {s.get('predicted_per_second', 0):.1f} tok/s") if s else ""
    return f"{nama:24s} TTFT {r['ttft']:7.3f} s | TPOT {r['tpot'] * 1000:6.2f} ms | {r['n']:3d} event | {srv}"


def metrik(port: int) -> list[str]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
        return [x for x in r.read().decode().splitlines() if x.startswith("llamacpp:")]


def main() -> int:
    ap = argparse.ArgumentParser(description="llama-server di Windows CPU: TTFT, TPOT, prefix cache, konkurensi (M39)")
    ap.add_argument("--server", default="llama-server.exe")
    ap.add_argument("--model", default="Qwen3-0.6B-Q4_0.gguf")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--np", type=int, default=4, help="slot untuk uji konkurensi")
    a = ap.parse_args()
    if not (os.path.isfile(a.server) and os.path.isfile(a.model)):
        print(PETUNJUK)
        return 0
    ver = subprocess.run([a.server, "--version"], capture_output=True, text=True, timeout=30)
    print((ver.stdout + ver.stderr).strip().splitlines()[0] if (ver.stdout + ver.stderr).strip() else "versi tidak terbaca")
    print(f"model {os.path.basename(a.model)} ({os.path.getsize(a.model):,} byte), {a.threads} thread, konteks {a.ctx}, greedy")
    qwen = "qwen3" in os.path.basename(a.model).lower()
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if qwen else {}
    p, port, cold = nyalakan(a.server, a.model, a.ctx, 1, a.threads)
    print(f"cold start: {cold:.2f} s sampai /health 200")
    try:
        stream(port, dict({"messages": [{"role": "user", "content": "Halo"}], "max_tokens": 4, "temperature": 0, "cache_prompt": False}, **extra))
        for reps in (1, 12, 48):
            body = dict({"messages": [{"role": "user", "content": PARA * reps + "\nRingkas paragraf di atas dalam satu kalimat."}],
                         "max_tokens": 64, "temperature": 0, "cache_prompt": True, "stream_options": {"include_usage": True}}, **extra)
            r1, r2 = stream(port, body), stream(port, body)
            print(ringkas(f"prompt {r1['usage'].get('prompt_tokens', '?')} token", r1))
            print(ringkas("  diulang (prefix cache)", r2))
        if qwen:
            q = "Sebuah toko menjual 3 buku seharga 12 ribu. Berapa harga 7 buku? Jawab singkat."
            for think in (False, True):
                r = stream(port, {"messages": [{"role": "user", "content": q}], "max_tokens": 768, "temperature": 0,
                                  "chat_template_kwargs": {"enable_thinking": think}, "cache_prompt": False})
                print(f"thinking {'hidup' if think else 'mati '}: token pertama {r['ttft']:.3f} s, jawaban pertama {r['jawaban']:.3f} s, "
                      f"{r['n_think']} event thinking + {r['n'] - r['n_think']} jawaban, total {r['total']:.2f} s")
        print("/metrics:", ", ".join(x for x in metrik(port) if any(k in x for k in ("prompt_tokens_total", "prompt_tokens_cached", "tokens_predicted_total", "kv_preemptions_total"))))
    finally:
        p.kill(); p.wait()
    p, port, _ = nyalakan(a.server, a.model, a.ctx, a.np, a.threads)
    try:
        stream(port, dict({"messages": [{"role": "user", "content": "Halo"}], "max_tokens": 4, "temperature": 0}, **extra))
        for conc in (1, 2, 4):
            hasil = [None] * conc

            def kerja(i):
                hasil[i] = stream(port, dict({"messages": [{"role": "user", "content": f"Ceritakan dongeng pendek nomor {i} tentang kucing."}],
                                              "max_tokens": 96, "temperature": 0, "cache_prompt": False, "ignore_eos": True,
                                              "stream_options": {"include_usage": True}}, **extra))
            t0 = time.perf_counter()
            th = [threading.Thread(target=kerja, args=(i,)) for i in range(conc)]
            [t.start() for t in th]
            [t.join() for t in th]
            wall = time.perf_counter() - t0
            ntok = sum(h["usage"].get("completion_tokens", h["n"]) for h in hasil)
            print(f"-np {a.np}, {conc} serentak: agregat {ntok / wall:5.1f} tok/s | TPOT per pengguna "
                  f"{', '.join(f'{h['tpot'] * 1000:.1f}' for h in hasil)} ms | TTFT {', '.join(f'{h['ttft']:.2f}' for h in hasil)} s")
    finally:
        p.kill(); p.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
