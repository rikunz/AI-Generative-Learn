# M31 — Tool Use, Function Calling & MCP

```json
{
  "code": "M31",
  "slug": "tool-use-mcp",
  "title": "Tool Use, Function Calling & MCP",
  "short": "Tool use & MCP",
  "part": "p6",
  "level": "Menengah",
  "minutes": 165,
  "prereq": ["M22", "M26", "M27"],
  "wave": 5,
  "scope": "Bagaimana model bertindak di luar teks: skema tool, loop pemanggilan, argumen terstruktur, tool bawaan (pencarian, eksekusi kode, computer use), protokol MCP versi stateless, A2A, Agent Skills, tool search, dan keamanan tool.",
  "anchors": ["s-kenapa-tool", "s-skema-tool", "s-loop-tool", "s-argumen-terstruktur", "s-tool-bawaan", "s-mcp", "s-a2a-skills", "s-tool-search", "s-keamanan-tool"],
  "labs": [
    { "id": "lab-loop-tool", "title": "Loop Pemanggilan Tool", "kind": ["2D", "simulasi"] },
    { "id": "lab-validasi-skema", "title": "Skema & Validasi Argumen", "kind": ["2D"] },
    { "id": "lab-aliran-mcp-3d", "title": "Aliran Pesan MCP", "kind": ["3D", "simulasi"] },
    { "id": "lab-penjelajah-skill", "title": "Penjelajah Skill", "kind": ["2D"] },
    { "id": "lab-biaya-tool", "title": "Biaya Definisi Tool", "kind": ["2D", "kalkulator"] }
  ],
  "terms": ["Tool use", "Function calling", "Skema tool", "Tool call", "Tool result", "Tool paralel", "MCP", "MCP server", "MCP client", "A2A", "Agent Card", "Agent Skills", "Tool search", "Computer use", "Host MCP", "MRTR", "Elicitation", "Mode ketat", "Tool poisoning", "Progressive disclosure"],
  "fns": ["jsonschema.validate", "jsonschema.Draft202012Validator", "transformers.utils.get_json_schema", "mcp.server.mcpserver.MCPServer", "mcp.server.mcpserver.MCPServer.tool", "mcp.server.mcpserver.MCPServer.run", "mcp.server.mcpserver.exceptions.ToolError", "pydantic.Field", "mcp.Client", "mcp.StdioServerParameters", "mcp.Client.list_tools", "mcp.Client.call_tool", "anthropic.messages.tools", "openai.responses.function_calling", "gemini.interactions.function_calling", "anthropic.tool_search"],
  "assets": [],
  "project": ["project/llm_mini/tools.py"],
  "videos": []
}
```

**Pertanyaan pemandu.** Model hanya menghasilkan token. Bagaimana token itu bisa menjadi pencarian web, kueri basis data, atau klik di layar?

## Tujuan belajar
1. Menjelaskan tool use sebagai kesepakatan format: model menulis permintaan terstruktur, aplikasi yang menjalankannya.
2. Menulis skema tool yang baik (nama, deskripsi, parameter JSON Schema) dan menjelaskan pengaruh deskripsi pada pemilihan tool.
3. Menelusuri loop pemanggilan: permintaan → eksekusi → hasil → jawaban, termasuk tool paralel dan penanganan error.
4. Menghubungkan argumen terstruktur dengan constrained decoding.
5. Menyebut tool bawaan yang umum dan batasnya.
6. Menjelaskan MCP: peran host, client, dan server; perubahan ke versi stateless; fitur yang sudah tidak dianjurkan.
7. Menjelaskan A2A dan Agent Skills serta kapan masing-masing dipakai.
8. Menjelaskan tool search dan pemuatan tertunda untuk menghemat konteks.
9. Menerapkan prinsip keamanan: hasil tool adalah data, bukan instruksi; izin; isolasi.

## Outline
1. `s-kenapa-tool` Yang tidak bisa dilakukan model sendirian: fakta terbaru, hitungan pasti, tindakan.
2. `s-skema-tool` Anatomi definisi tool; menulis deskripsi; contoh buruk dan baik.
3. `s-loop-tool` Loop pemanggilan pada tingkat pesan dan token; tool paralel; error dan percobaan ulang.
4. `s-argumen-terstruktur` Mode ketat dan jaminan skema; validasi di sisi aplikasi.
5. `s-tool-bawaan` Pencarian, eksekusi kode, berkas, computer use. Nama resmi per 24 Des 2026 (R31): tool computer use OpenAI bertipe `{"type": "computer"}` dengan item `computer_call`/`computer_call_output` (ada bagian migrasi dari `computer_use_preview`); Skills OpenAI dipakai bersama tool shell Responses API sebagai bundel berversi, bukan tipe tool terpisah.
6. `s-mcp` MCP: arsitektur, pesan utama, versi stateless, ekstensi tugas, fitur yang ditinggalkan; registry.
7. `s-a2a-skills` A2A untuk antar-agent; Agent Skills sebagai paket instruksi yang dimuat saat diperlukan.
8. `s-tool-search` Ratusan tool tanpa menghabiskan konteks.
9. `s-keamanan-tool` Injeksi lewat hasil tool, izin, sandbox, konfirmasi manusia.

## Penurunan & hitungan wajib
- Token yang dihabiskan N definisi tool rata-rata s token, dan penghematan dengan pemuatan tertunda.
- Jumlah putaran dan token untuk tugas yang butuh k pemanggilan berurutan dibanding paralel.
- Satu contoh validasi JSON Schema: tiga argumen, dua pelanggaran.

## Lab interaktif wajib
- **`lab-loop-tool` Loop Pemanggilan Tool** (2D, simulasi). Percakapan langkah demi langkah dengan model tiruan yang perilakunya ditulis: pengguna bertanya, model meminta tool, pembaca menjalankan (hasil bisa disunting), model menjawab. Mode tool paralel dan mode hasil error. *Yang harus disadari:* model tidak pernah menjalankan apa pun; ia hanya menulis permintaan, dan aplikasi memegang kendali.
- **`lab-validasi-skema` Skema & Validasi Argumen** (2D). Penyunting JSON Schema dan argumen kandidat; validasi langsung dengan pesan error. Tombol "mode ketat" memperlihatkan token yang ditutup oleh constrained decoding.
- **`lab-aliran-mcp-3d` Aliran Pesan MCP** (3D, simulasi). Host, client, dan beberapa server di ruang 3D; pesan mengalir untuk skenario: temukan kemampuan server, daftar tool, panggil tool, server meminta masukan tambahan. Tiap pesan bisa diklik untuk melihat isinya menurut spesifikasi pada tanggal riset. *Yang harus disadari:* pada versi stateless setiap permintaan berdiri sendiri dan membawa konteks protokolnya.
- **`lab-penjelajah-skill` Penjelajah Skill** (2D). Folder skill contoh: metadata, instruksi, skrip, rujukan. Simulasi memperlihatkan apa yang masuk konteks di awal (metadata saja) dan apa yang dimuat saat skill dipakai. *Yang harus disadari:* skill menghemat konteks dengan memuat rincian hanya ketika cocok.
- **`lab-biaya-tool` Biaya Definisi Tool** (2D, kalkulator). Jumlah tool × ukuran definisi → porsi konteks dan biaya per permintaan; efek caching dan tool search.

## Gambar & diagram wajib
- G1 Loop tool pada tingkat pesan.
- G2 Anatomi definisi tool.
- G3 Arsitektur MCP: host, client, server.
- G4 Versi lama (bersesi) vs versi stateless.
- G5 MCP, A2A, dan Skills: tiga lapis yang saling melengkapi.
- G6 Batas kepercayaan: instruksi vs data.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`, ditambah kartu `kind: 'api'` untuk definisi dan pemanggilan tool pada API vendor dan SDK MCP, dengan nama dari dokumentasi resmi pada tanggal riset.
- Proyek benang merah (pemilik): `project/llm_mini/tools.py` (registri tool, validasi skema, loop pemanggilan dengan model tiruan berskenario; dijalankan).
- Kode pendamping: `code/mcp_server_mini.py` dan `code/mcp_client_mini.py` (memakai SDK resmi `mcp` 2.4.1 yang terpasang bersih di venv; `[dijalankan]` menurut R31; SDK Python belum mengimplementasikan ekstensi Tasks, yang berstatus "Beta, to Core"), `code/skill_contoh/` (satu skill lengkap).

## Deliverable riset
1. Format definisi dan pemanggilan tool pada tiga API vendor besar dan satu model terbuka, dari dokumentasi resmi pada tanggal riset.
2. **Spesifikasi MCP terbaru**: versi, daftar pesan inti, perubahan besar, fitur yang ditandai usang, tata kelola; dari situs spesifikasi resmi (pramuka S1 §7.1 dan S3 §6 sebagai petunjuk). Versi SDK dan perbedaannya dengan tutorial lama.
3. A2A dan Agent Skills: status, versi, spesifikasi, adopsi; sumber primer.
4. Tool search dan pemuatan tertunda: dokumentasi resmi dan angka efeknya bila dipublikasikan.
5. Tool bawaan dan computer use per vendor pada tanggal riset.
6. Skenario dan isi pesan untuk `lab-aliran-mcp-3d`, disalin dari contoh spesifikasi.
7. Panduan keamanan tool dari sumber primer (vendor dan komunitas keamanan aplikasi).
8. Contoh skill yang sah menurut spesifikasi.

## Paper & sumber kunci
- Spesifikasi dan dokumentasi resmi MCP, A2A, dan Agent Skills.
- Dokumentasi tool use vendor.
- Schick dkk. (2023), Toolformer; Yao dkk. (2022), ReAct.
- Greshake dkk. (2023), injeksi prompt tidak langsung.
- Dokumentasi JSON Schema.

## Miskonsepsi wajib dibahas
- "Model menjalankan fungsi itu sendiri."
- "MCP adalah cara model berbicara ke server." Yang berbicara adalah aplikasi host.
- "Makin banyak tool makin mampu." Definisi tool memakan konteks dan membingungkan pemilihan.
- "Hasil tool bisa dipercaya seperti instruksi pengguna."
- "Tutorial MCP tahun lalu masih berlaku."

## Batas cakupan
- Template dan format token tool: M22. Constrained decoding: M26. Loop agent dan keandalan: M32. Harness dan multi-agent: M33. Keamanan dan red teaming: M43.
