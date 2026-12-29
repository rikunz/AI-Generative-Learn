# Kode pendamping M31 · Tool Use, Function Calling & MCP

Semua skrip dijalankan dari folder ini dengan Python venv kursus (3.12, CPU), 26 Des 2026:

```bash
cd "modules/m31-tool-use-mcp/code"
../../../.work/venv/Scripts/python.exe -I <skrip>.py      # Windows; PYTHONIOENCODING=utf-8 untuk keluaran non-ASCII
```

Versi terpasang: mcp 2.4.1 (+ mcp-types 2.4.1), jsonschema 4.26.0, xgrammar 0.2.9, tiktoken 0.14.0 (cache
`.work/cache/tiktoken`), transformers 5.27.1, pydantic 2.14.4. Tidak ada training, tidak ada akses jaringan, tidak ada
API berbayar. Waktu di bawah diukur di satu mesin dengan beban paralel (4 agent); anggap sebagai rentang kasar.

| Berkas | Isi | Tingkat | Waktu |
|---|---|---|---|
| `test_tools.py` | uji `project/llm_mini/tools.py` (8 uji; juga jalan lewat pytest) | [dijalankan] | ±0,2 dtk |
| `validasi_skema.py` | contoh wajib tiga argumen dua pelanggaran; `validate` vs `iter_errors`; kasus tepi | [dijalankan] jsonschema 4.26.0 | ±0,3 dtk |
| `mask_mode_ketat.py` | mask constrained decoding xgrammar pada vocabulary mainan 60 token (19 langkah) | [dijalankan] xgrammar 0.2.9 | ±3 dtk |
| `mcp_server_mini.py` | server MCP dunia Bahasa Mini (`MCPServer`, stdio); dijalankan oleh client | [dijalankan] mcp 2.4.1 | — |
| `mcp_client_mini.py` | client resmi: discover otomatis, `list_tools`, tiga `call_tool` | [dijalankan] mcp 2.4.1 | ±2–3 dtk |
| `mcp_wire_mentah.py` | pesan JSON-RPC mentah (spesifikasi 2026-07-28 dan handshake lama) → `rekaman_wire.json` (dipakai Lab 31.3) | [dijalankan] mcp 2.4.1 | ±3 dtk |
| `mcp_jebakan.py` | tiga jebakan tutorial 2025: impor `FastMCP`, `ValueError` vs `ToolError`, docstring vs `Annotated` | [dijalankan] mcp 2.4.1 | ±1–2 dtk |
| `host_terjemah.py` | peran host: tools/list → parameter `tools` API model; tool call → izin → `tools/call` | [dijalankan] mcp 2.4.1 | ±2–3 dtk |
| `skema_dari_fungsi.py` | `transformers.utils.get_json_schema` untuk model terbuka | [dijalankan] transformers 5.27.1 | ±3–4 dtk (impor) |
| `angka.py` | semua angka modul: token definisi, biaya tool search, berurutan vs paralel, token skill, token hero | [dijalankan] tiktoken 0.14.0 | ±0,5 dtk |
| `skill_contoh/jawab-dunia-mini/` | satu Agent Skill lengkap: `SKILL.md`, `references/dunia.md`, `scripts/cek_jawaban.py` | [dijalankan] | < 0,1 dtk |

Kode vendor (Anthropic, OpenAI, Gemini) hanya ada di halaman modul dengan label [tidak dijalankan: API berbayar].

## 1. Proyek: `project/llm_mini/tools.py`

Dari folder `project/`: `python -m llm_mini.tools` [dijalankan, < 1 dtk]

```text
== Skenario A: hewan dewi apa ?
[1] model meminta 1 tool: cari_fakta({"nama": "dewi", "atribut": "hewan"})
     toolu_01a: is_error=False isi=kucing
[2] model menjawab: Hewan dewi adalah kucing.
   status=selesai jawaban='Hewan dewi adalah kucing.' panggilan_model=2 eksekusi_tool=1
== Skenario B: budi dan sari tinggal di mana ?
[1] model meminta 2 tool: cari_fakta({"nama": "budi", "atribut": "tempat"}), cari_fakta({"nama": "sari", "atribut": "tempat"})
     toolu_01a: is_error=False isi=sawah
     toolu_01b: is_error=False isi=sawah
[2] model menjawab: budi tinggal di sawah, sari tinggal di sawah.
   status=selesai jawaban='budi tinggal di sawah, sari tinggal di sawah.' panggilan_model=2 eksekusi_tool=2
== Skenario C: 3 tambah 4 berapa, dan hewan rina apa ?
[1] model meminta 1 tool: tambah({"a": 3, "b": "empat"})
     toolu_01a: is_error=True isi=Argumen tidak sah: b: 'empat' bukan bertipe integer
[2] model meminta 1 tool: tambah({"a": 3, "b": 4})
     toolu_02a: is_error=False isi=7
[3] model meminta 1 tool: cari_fakta({"nama": "rina", "atribut": "hewan"})
     toolu_03a: is_error=True isi=nama 'rina' tidak ada di tabel dunia
[4] model menjawab: 3 tambah 4 sama dengan 7. Data hewan rina tidak ada di dunia, jadi saya tidak menebak.
   status=selesai jawaban='3 tambah 4 sama dengan 7. Data hewan rina tidak ada di dunia, jadi saya tidak menebak.' panggilan_model=4 eksekusi_tool=3
== Skenario D: hewan joko apa ?
[1] model meminta 1 tool: cari_fakta({"nama": "joko", "atribut": "hewan"})
     toolu_01a: is_error=True isi=nama 'joko' tidak ada di tabel dunia
[2] model meminta 1 tool: cari_fakta({"nama": "joko", "atribut": "hewan"})
     toolu_02a: is_error=True isi=nama 'joko' tidak ada di tabel dunia
[3] model meminta 1 tool: cari_fakta({"nama": "joko", "atribut": "hewan"})
     toolu_03a: is_error=True isi=nama 'joko' tidak ada di tabel dunia
berhenti: batas putaran (3)
   status=batas putaran jawaban=None panggilan_model=3 eksekusi_tool=3
== Eksekusi langsung (aplikasi memeriksa sebelum menjalankan)
   hapus_semua({}) -> {'ok': False, 'error': 'Tool tidak dikenal: hapus_semua'}
   tambah({"a": 3, "b": 4, "c": 1}) -> {'ok': False, 'error': "Argumen tidak sah: (akar): properti tambahan tidak diizinkan: ['c']"}
   tambah({"a": 3.0, "b": 4}) -> {'ok': True, 'result': 7}
== Format OpenAI untuk skenario A (arguments berupa string JSON)
   {"role": "user", "content": "hewan dewi apa ?"}
   {"type": "function_call", "call_id": "toolu_01a", "name": "cari_fakta", "arguments": "{\"nama\": \"dewi\", \"atribut\": \"hewan\"}"}
   {"type": "function_call_output", "call_id": "toolu_01a", "output": "kucing"}
   {"role": "assistant", "content": "Hewan dewi adalah kucing."}
== Paritas validator mini vs jsonschema: 9/9 kasus identik (path + kata kunci)
```

Uji (`python -I test_tools.py`, atau `python -m pytest -q test_tools.py` → `8 passed`):

```text
lolos: test_execute_tidak_pernah_melempar
lolos: test_hasil_disunting_aplikasi
lolos: test_integer_float_bulat
lolos: test_ke_openai
lolos: test_pesan_awal_tidak_diubah
lolos: test_run_loop_skenario
lolos: test_validate_args_pesan
lolos: test_validate_args_semua_error
8 uji lolos dalam 0.001 dtk
```

Catatan: validator mini mengikuti semantik jsonschema per kata kunci, termasuk perilaku yang tidak tertulis di
spesifikasi lab riset: `enum` tetap diperiksa walau `type` gagal (`"satuan": 5` → dua error). Kasus itu ditambahkan
sebagai kasus paritas ke-9.

## 2. Validasi JSON Schema — `validasi_skema.py`

```text
jumlah error: 2
  hari | type | '3' is not of type 'integer'
  satuan | enum | 'kelvin' is not one of ['celsius', 'fahrenheit']
validate() hanya melempar satu: 'kelvin' is not one of ['celsius', 'fahrenheit']
hari=3.0: 0 error
hari=True: 1 error
format tanpa checker: 0 error | dengan checker: 1 error
jsonschema 4.26.0
```

## 3. Mode ketat — `mask_mode_ketat.py`

```text
''                                                   ->  1/60 ['{']
'{'                                                  ->  2/60 ['"', '"kota"']
'{"kota"'                                            ->  1/60 [':']
'{"kota":'                                           ->  1/60 [' ']
'{"kota": '                                          ->  9/60 ['"', '"kota"', '"hari"', '"satuan"', '"celsius"', '"fahrenheit"', '"kelvin"', '"Bandung"', '": ']
'{"kota": "Bandung"'                                 ->  2/60 [',', ', "']
'{"kota": "Bandung",'                                ->  1/60 [' ']
'{"kota": "Bandung", '                               ->  2/60 ['"', '"hari"']
'{"kota": "Bandung", "hari"'                         ->  1/60 [':']
'{"kota": "Bandung", "hari":'                        ->  1/60 [' ']
'{"kota": "Bandung", "hari": '                       ->  7/60 ['1', '2', '3', '4', '5', '6', '7']
'{"kota": "Bandung", "hari": 3'                      ->  2/60 [',', ', "']
'{"kota": "Bandung", "hari": 3,'                     ->  1/60 [' ']
'{"kota": "Bandung", "hari": 3, '                    ->  2/60 ['"', '"satuan"']
'{"kota": "Bandung", "hari": 3, "satuan"'            ->  1/60 [':']
'{"kota": "Bandung", "hari": 3, "satuan":'           ->  1/60 [' ']
'{"kota": "Bandung", "hari": 3, "satuan": '          ->  3/60 ['"', '"celsius"', '"fahrenheit"']
'{"kota": "Bandung", "hari": 3, "satuan": "celsius"' ->  1/60 ['}']
'{"kota": "Bandung", "hari": 3, "satuan": "celsius"}' ->  1/60 ['</s>']
"kelvin" diizinkan sesudah "satuan": ? False | langkah: 19
```

Identik dengan sidecar `research/data/R31-tool-use-mcp.json` (`mask_mode_ketat`, 19 langkah) dan dengan pengenal
JavaScript di Lab 31.2 (selftest "mask mode ketat = xgrammar 0.2.9 di semua langkah").

## 4. MCP — server dan client — `mcp_client_mini.py`

```text
protocol_version: 2026-07-28
server_info: name='dunia-mini' title=None version='0.1.0' description=None website_url=None icons=None
tool: cari_fakta | input_schema: {"type": "object", "properties": {"nama": {"description": "Nama orang dalam huruf kecil, mis. budi", "type": "string"}, "atribut": {"description": "Fakta yang dicari", "enum": ["hewan", "warna", "tempat"], "type": "string"}}, "required": ["nama", "atribut"]}
tool: tambah | input_schema: {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}
call cari_fakta(dewi, hewan) -> is_error: False | content: kucing | structured: {'result': 'kucing'}
call cari_fakta(rina, hewan) -> is_error: True | content: Error executing tool cari_fakta: Nama 'rina' tidak ada di tabel dunia. Nama yang ada: budi, sari, made, ucok, dewi, agus.
call tambah(3, 'empat') -> is_error: True | content: Error executing tool tambah: 1 validation error for tambahArguments
```

## 5. MCP — pesan mentah — `mcp_wire_mentah.py`

Baris dipotong sampai 230 karakter; rekaman utuh di `rekaman_wire.json`.

```text
== koneksi nyata
>>> {"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"host-mini","version":"0.1.0"},"io.modelcontextprotocol/c...
<<< {"jsonrpc":"2.0","id":1,"result":{"cacheScope":"private","capabilities":{"prompts":{"listChanged":true},"resources":{"listChanged":true,"subscribe":true},"tools":{"listChanged":true}},"instructions":"Server fakta dunia Bahasa M...
>>> {"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"host-mini","version":"0.1.0"},"io.modelcontextprotocol/client...
<<< {"jsonrpc":"2.0","id":2,"result":{"cacheScope":"private","resultType":"complete","tools":[{"description":"Cari satu fakta dunia Bahasa Mini; nama di luar tabel menghasilkan error dan tidak boleh ditebak.","inputSchema":{"type":...
>>> {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"host-mini","version":"0.1.0"},"io.modelcontextprotocol/client...
<<< {"jsonrpc":"2.0","id":3,"result":{"content":[{"text":"kucing","type":"text"}],"isError":false,"resultType":"complete","structuredContent":{"result":"kucing"},"_meta":{"io.modelcontextprotocol/serverInfo":{"name":"dunia-mini","v...
>>> {"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"host-mini","version":"0.1.0"},"io.modelcontextprotocol/client...
<<< {"jsonrpc":"2.0","id":4,"result":{"content":[{"text":"Unknown tool: tidak_ada","type":"text"}],"isError":true,"resultType":"complete","_meta":{"io.modelcontextprotocol/serverInfo":{"name":"dunia-mini","version":"0.1.0"}}}}
>>> {"jsonrpc":"2.0","id":5,"method":"tools/list","params":{}}
<<< {"jsonrpc":"2.0","id":5,"error":{"code":-32602,"message":"params._meta must be an object carrying the required 'io.modelcontextprotocol/protocolVersion' and 'io.modelcontextprotocol/clientCapabilities' envelope keys"}}
>>> {"jsonrpc":"2.0","id":6,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"host-lama","version":"0.0.1"}}}
<<< {"jsonrpc":"2.0","id":6,"error":{"code":-32022,"message":"connection is serving the 2026-07-28 protocol; the initialize handshake is not accepted","data":{"supported":["2026-07-28"],"requested":"2025-11-25"}}}
== koneksi lama
>>> {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"host-lama","version":"0.0.1"}}}
<<< {"jsonrpc":"2.0","id":1,"result":{"capabilities":{"prompts":{"listChanged":false},"resources":{"listChanged":false,"subscribe":false},"tools":{"listChanged":false}},"instructions":"Server fakta dunia Bahasa Mini. Hanya enam nam...
>>> {"jsonrpc":"2.0","method":"notifications/initialized"}
>>> {"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
<<< {"jsonrpc":"2.0","id":2,"result":{"tools":[{"description":"Cari satu fakta dunia Bahasa Mini; nama di luar tabel menghasilkan error dan tidak boleh ditebak.","inputSchema":{"properties":{"nama":{"description":"Nama orang dalam ...
>>> {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"tambah","arguments":{"a":2,"b":3}}}
<<< {"jsonrpc":"2.0","id":3,"result":{"content":[{"text":"5","type":"text"}],"isError":false,"structuredContent":{"result":5}}}
request ber-_meta di koneksi nyata: 4 dari 6
```

## 6. MCP — jebakan tutorial lama — `mcp_jebakan.py`

```text
1) import mcp.server.fastmcp -> ModuleNotFoundError: No module named 'mcp.server.fastmcp'. This is mcp 2.x, where FastMCP was renamed to MCPServer (from mcp.server.mcpserver import MCPServer) and other APIs changed
2) versi_valueerror: is_error=True | Error executing tool versi_valueerror
2) versi_toolerror: is_error=True | Error executing tool versi_toolerror: Nama 'rina' tidak ada di tabel dunia.
3) versi_valueerror.input_schema.properties = {"nama": {"type": "string"}}
3) versi_toolerror.input_schema.properties = {"nama": {"description": "nama orang, huruf kecil", "type": "string"}}
```

## 7. MCP — peran host — `host_terjemah.py`

```text
1) parameter tools untuk API model:
{
 "name": "dunia__cari_fakta",
 "description": "Cari satu fakta dunia Bahasa Mini; nama di luar tabel menghasilkan error dan tidak boleh ditebak.",
 "input_schema": {
  "type": "object",
  "properties": {
   "nama": {
    "description": "Nama orang dalam huruf kecil, mis. budi",
    "type": "string"
   },
   "atribut": {
    "description": "Fakta yang dicari",
    "enum": [
     "hewan",
     "warna",
     "tempat"
    ],
    "type": "string"
   }
  },
  "required": [
   "nama",
   "atribut"
  ]
 }
}
2) dunia__cari_fakta{"nama": "dewi", "atribut": "hewan"} -> {"type": "tool_result", "tool_use_id": "toolu_01a", "is_error": false, "content": "kucing"}
2) dunia__tambah{"a": 3, "b": 4} -> {"type": "tool_result", "tool_use_id": "toolu_02a", "is_error": true, "content": "ditolak host: tool ini butuh persetujuan pengguna"}
```

## 8. Model terbuka — `skema_dari_fungsi.py`

```text
{
 "type": "function",
 "function": {
  "name": "cari_fakta",
  "description": "Cari satu fakta dunia Bahasa Mini untuk sebuah nama.",
  "parameters": {
   "type": "object",
   "properties": {
    "nama": {
     "type": "string",
     "description": "Nama orang dalam huruf kecil, misalnya budi."
    },
    "atribut": {
     "type": "string",
     "enum": [
      "hewan",
      "warna",
      "tempat"
     ],
     "description": "Atribut yang dicari"
    }
   },
   "required": [
    "nama",
    "atribut"
   ]
  },
  "return": {
   "type": "string"
  }
 }
}
```

## 9. Angka modul — `angka.py`

Token = `o200k_base` (perkiraan; tokenizer Claude dan Gemini berbeda). Perhatikan bahwa definisi tool `llm_mini`
(163 dan 114 token) lebih panjang dari prototipe riset (136 dan 81) karena deskripsinya ditulis lengkap 3–4 kalimat.

```text
1) token definisi tool, o200k, JSON ringkas:
   get_stock_price (buruk)        38 token
   get_stock_price (baik)        129 token
   cari_fakta (llm_mini)         163 token
   tambah (llm_mini)             114 token
2) biaya definisi tool per permintaan (input saja):
   58 tool MCP, Opus 5.6 $4               {'T_statis': 55269, 'T_cari': 4577, 'hemat_pct': 91.72, 'usd_statis': 0.221076, 'usd_cari': 0.018308, 'usd_cache_baca': 0.011054, 'usd_cache_tulis': 0.276345, 'impas': 4.53}
   toolset kecil 5×300, Opus 5.6          {'T_statis': 1785, 'T_cari': 1985, 'hemat_pct': -11.2, 'usd_statis': 0.00714, 'usd_cari': 0.00794, 'usd_cache_baca': 0.000357, 'usd_cache_tulis': 0.008925, 'impas': 5.67}
   katalog 200×400, GPT-6.3 Astra $8      {'T_statis': 80000, 'T_cari': 2100, 'hemat_pct': 97.38, 'usd_statis': 0.64, 'usd_cari': 0.0168, 'usd_cache_baca': 0.032, 'usd_cache_tulis': 0.8, 'impas': 5.25}
   50×500, GPT-6 Luna $0,10 (baca 0,1×)   {'T_statis': 25000, 'T_cari': 2500, 'hemat_pct': 90.0, 'usd_statis': 0.0025, 'usd_cari': 0.00025, 'usd_cache_baca': 0.00025, 'usd_cache_tulis': 0.003125, 'impas': 5.0}
   tanpa tool                             {'T_statis': 0, 'T_cari': 0, 'hemat_pct': 0.0, 'usd_statis': 0.0, 'usd_cari': 0.0, 'usd_cache_baca': 0.0, 'impas': None}
   porsi jendela W=1000000: 55.269 token = 5.53%, 54.984 token = 5.50%
   porsi jendela W=200000: 55.269 token = 27.63%, 54.984 token = 27.49%
   porsi jendela W=32768: 55.269 token = 168.67%, 54.984 token = 167.80%
   kuis: 40 tool × 500 + 285 = 20285 token = 10.14% dari 200.000
   kuis: N=7, s=250, s_cari=500, n_nd=2, k=3 → hemat 0 token
   kuis: N=8, s=250, s_cari=500, n_nd=2, k=3 → hemat 250 token
   kuis: 55.269 token × $4/1e6 × 0,05 = $0.0111
3) berurutan vs paralel:
   k= 3 P=2000 c=50 r=300 a=200 | berurutan {'model': 4, 'masuk': 10100, 'keluar': 350} | paralel {'model': 2, 'masuk': 5050, 'keluar': 350}
   k= 1 P=2000 c=50 r=300 a=200 | berurutan {'model': 2, 'masuk': 4350, 'keluar': 250} | paralel {'model': 2, 'masuk': 4350, 'keluar': 250}
   k= 5 P=1000 c=40 r=200 a=100 | berurutan {'model': 6, 'masuk': 9600, 'keluar': 300} | paralel {'model': 2, 'masuk': 3200, 'keluar': 300}
   k=10 P=3000 c=60 r=500 a=300 | berurutan {'model': 11, 'masuk': 63800, 'keluar': 900} | paralel {'model': 2, 'masuk': 11600, 'keluar': 900}
   k= 4 P=1000 c=50 r=250 a=100 | berurutan {'model': 5, 'masuk': 8000, 'keluar': 300} | paralel {'model': 2, 'masuk': 3200, 'keluar': 300}
   k= 2 P=300 c=40 r=20 a=30 | berurutan {'model': 3, 'masuk': 1080, 'keluar': 110} | paralel {'model': 2, 'masuk': 720, 'keluar': 110}
   k= 1 P=300 c=40 r=20 a=30 | berurutan {'model': 2, 'masuk': 660, 'keluar': 70} | paralel {'model': 2, 'masuk': 660, 'keluar': 70}
   latensi k=3, t_model=1,5 dtk, t_tool=0,4/1,2/0,8 dtk: berurutan 8.4 dtk, paralel 4.2 dtk
4) skill jawab-dunia-mini: metadata 80, badan SKILL.md 260, references/dunia.md 149, kode skrip 176, keluaran skrip 2 token; SKILL.md utuh 374; panjang description 287 karakter
   N= 1: tahap 0–3 = [80, 340, 489, 491] | naif 665 | hemat di tahap 3 26.2%
   N=10: tahap 0–3 = [800, 1060, 1209, 1211] | naif 6650 | hemat di tahap 3 81.8%
   N=50: tahap 0–3 = [4000, 4260, 4409, 4411] | naif 33250 | hemat di tahap 3 86.7%
5) 21 token: ['{"', 'name', '":"', 'c', 'ari', '_f', 'akta', '","', 'arguments', '":{"', 'nama', '":"', 'de', 'wi', '","', 'atrib', 'ut', '":"', 'he', 'wan', '"}}'] ids=[10848, 897, 7534, 66, 1683, 1337, 102122, 4294, 34317, 70649, 37451, 7534, 613, 7491, 4294, 166097, 339, 7534, 273, 10091, 57612]
5) 9 token: ['H', 'ew', 'an', ' de', 'wi', ' adalah', ' k', 'ucing', '.'] ids=[39, 937, 270, 334, 7491, 18014, 372, 90598, 13]
```

## 10. Skill contoh — `skill_contoh/jawab-dunia-mini/`

```text
$ python scripts/cek_jawaban.py "hewan dewi adalah kucing ."
sah
(exit 0)
$ python scripts/cek_jawaban.py "Dewi punya kucing"
tidak sah: Dewi punya kucing
(exit 1)
```

Frontmatter lolos aturan agentskills.io (`name` = nama folder, a-z0-9-, `description` 287 karakter). Token per tingkat
(o200k): metadata 80, badan `SKILL.md` 260, `references/dunia.md` 149, kode skrip 176, keluaran skrip 2.
