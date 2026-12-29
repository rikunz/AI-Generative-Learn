# [tidak dijalankan: butuh kunci API OpenAI berbayar dan koneksi internet]
"""realtime_contoh.py — satu giliran suara lewat OpenAI Realtime API (WebSocket) (M35).

TIDAK DIJALANKAN saat pembuatan kursus: butuh kunci API berbayar. Event dan field disalin dari dokumentasi resmi
developers.openai.com yang dibuka riset R35 pada 24 Des 2026 (realtime-conversations, realtime-vad, voice-websockets,
voice-latency-cost, server-events). Yang sudah dicek: sintaks berkas (py_compile) dan signature
websockets.asyncio.client.connect pada websockets 17.4.
Butuh: pip install "websockets>=14" (API asyncio), variabel lingkungan OPENAI_API_KEY,
berkas WAV mono 16-bit 24 kHz. Cek nama model di dokumentasi pada hari dipakai: lineup berganti tiap bulan.
"""
import asyncio
import base64
import json
import os
import wave

from websockets.asyncio.client import connect

MODEL = "gpt-realtime-2.1"                       # nama per 24 Des 2026
URL = f"wss://api.openai.com/v1/realtime?model={MODEL}"


def baca_pcm16(path):
    """WAV mono 16-bit 24 kHz -> bytes PCM mentah (format 'audio/pcm', rate 24000)."""
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 24000 and w.getsampwidth() == 2 and w.getnchannels() == 1
        return w.readframes(w.getnframes())


async def satu_giliran(path_wav, path_out="jawaban.pcm"):
    headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    async with connect(URL, additional_headers=headers, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "model": MODEL, "instructions": "Jawab singkat dalam Bahasa Indonesia.",
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                                "turn_detection": None},          # VAD dimatikan: kita commit manual
                      "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "marin"}}}}))
        pcm = baca_pcm16(path_wav)
        for i in range(0, len(pcm), 48000):                         # potongan 1 s (24000 sampel x 2 byte)
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm[i:i + 48000]).decode()}))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await ws.send(json.dumps({"type": "response.create"}))
        with open(path_out, "wb") as f:
            async for pesan in ws:
                ev = json.loads(pesan)
                if ev["type"] == "response.output_audio.delta":
                    f.write(base64.b64decode(ev["delta"]))          # PCM16 little-endian 24 kHz
                elif ev["type"] == "response.output_audio_transcript.delta":
                    print(ev["delta"], end="", flush=True)
                elif ev["type"] == "response.done":
                    print("\nusage:", json.dumps(ev["response"].get("usage"), indent=1))
                    break
                elif ev["type"] == "error":
                    raise RuntimeError(ev)


if __name__ == "__main__":
    asyncio.run(satu_giliran("pertanyaan_24khz.wav"))
