# [tidak dijalankan: butuh kunci API berbayar tiga vendor; hanya dicek py_compile dan signature-nya diintrospeksi]
"""contoh_api_tiga_vendor.py — bentuk pemanggilan dasar tiga API frontier menurut dokumentasi dan SDK resmi.

Tingkat verifikasi: [tidak dijalankan] untuk pemanggilan (butuh kunci API berbayar); signature
[introspeksi] pada openai 3.76.1, anthropic 2.25.0, google-genai 3.12.0 (code/introspeksi_sdk.py,
venv sekali-pakai riset R44, 24 Des 2026; dicek ulang builder M44, 26 Des 2026).

ID model disalin dari halaman model resmi per 24 Des 2026. Lineup berganti dalam hitungan minggu:
cek ulang halaman model sebelum memakai berkas ini.
Tidak ada blok `if __name__ == "__main__"` yang memanggil API secara otomatis.
"""
PROMPT = "Jelaskan dalam tiga kalimat mengapa langit berwarna biru."


def panggil_openai():
    from openai import OpenAI                       # openai 3.76.1
    client = OpenAI()                               # membaca OPENAI_API_KEY
    resp = client.responses.create(
        model="gpt-6.2-sol",                        # ID persis dari halaman model OpenAI (24 Des 2026)
        input=PROMPT,
        reasoning={"effort": "medium"},             # none|minimal|low|medium|high|xhigh|max (subset per model)
        max_output_tokens=2000,                     # batas reasoning + jawaban sekaligus
    )
    # temperature/top_p masih ada di signature, tetapi GPT-6.x hanya menerimanya saat effort "none"
    return resp.output_text


def panggil_anthropic():
    import anthropic                                # anthropic 2.25.0
    client = anthropic.Anthropic()                  # membaca ANTHROPIC_API_KEY
    msg = client.messages.create(
        model="claude-opus-5-6",                    # titik awal yang disarankan Anthropic (24 Des 2026)
        max_tokens=2000,                            # wajib
        messages=[{"role": "user", "content": PROMPT}],
        output_config={"effort": "medium"},         # low|medium|high|xhigh|max; thinking adaptif selalu aktif
    )
    # temperature/top_p/top_k tidak ada di signature SDK 2.25.0
    return "".join(b.text for b in msg.content if b.type == "text")


def panggil_gemini():
    from google import genai                        # google-genai 3.12.0
    from google.genai import types
    client = genai.Client()                         # membaca GEMINI_API_KEY atau GOOGLE_API_KEY
    resp = client.models.generate_content(
        model="gemini-4-neon",                      # ID persis; Helium tanpa angka 4: "gemini-helium"
        contents=PROMPT,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="high")),  # level sah berbeda per model
    )
    return resp.text
