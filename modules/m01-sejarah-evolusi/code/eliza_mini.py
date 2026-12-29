"""eliza_mini.py — ELIZA mini berbahasa Indonesia, meniru mekanisme skrip DOCTOR Weizenbaum (CACM 9(1), 1966):
kata kunci berperingkat -> pola dekomposisi -> templat reassembly yang dipakai bergiliran,
refleksi kata ganti, memori, dan jawaban default. Deterministik (tanpa acak).

[dijalankan] Tanpa dependensi di luar pustaka standar Python.

Pemakaian:
  python eliza_mini.py          percakapan interaktif (ketik "keluar" untuk berhenti)
  python eliza_mini.py --uji    jalankan 15 vektor uji (sama dengan selftest lab di browser)
"""
import re
import sys

REFLECT = {'saya': 'kamu', 'aku': 'kamu', 'kamu': 'saya', 'anda': 'saya', 'ku': 'mu', 'mu': 'ku',
           'kami': 'kalian', 'kalian': 'kami'}
KU_STOP = {'aku', 'buku', 'kuku', 'laku', 'saku', 'suku', 'paku', 'siku', 'liku', 'tiku'}   # kata dasar berakhiran -ku
MU_STOP = {'kamu', 'ilmu', 'jamu', 'temu', 'tamu', 'ramu', 'jemu', 'semu', 'ketemu'}       # kata dasar berakhiran -mu


def norm(text):
    """Huruf kecil; selain a-z, 0-9, spasi, dan tanda hubung diganti spasi; spasi dirapatkan."""
    t = text.lower()
    t = re.sub(r"[^a-z0-9\- ]+", ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def is_poss(w):
    """Kata berakhiran -ku yang (menurut aturan buatan tangan ini) berarti 'milikku'."""
    return len(w) > 3 and w.endswith('ku') and w not in KU_STOP


def reflect(fragment):
    """Balik kata ganti: saya↔kamu, -ku↔-mu (dengan daftar pengecualian)."""
    out = []
    for w in fragment.split():
        if w in REFLECT: out.append(REFLECT[w])
        elif is_poss(w): out.append(w[:-2] + 'mu')
        elif len(w) > 3 and w.endswith('mu') and w not in MU_STOP: out.append(w[:-2] + 'ku')
        else: out.append(w)
    return ' '.join(out)


# (id, kata kunci (alternatif dipisah |), peringkat, [(pola, [templat]), ...], [templat memori]?)
# Pola: * = nol kata atau lebih, # = satu kata atau lebih, a|b = alternatif; {1}, {2} = isi wildcard sesudah refleksi.
# Urutan sama dengan sidecar riset (eliza_aturan.aturan); urutan dipakai sebagai pemecah seri.
RULES = [
    ('maaf', 'maaf', 0, [('*', ['Tidak perlu minta maaf.', 'Kamu tidak perlu meminta maaf kepadaku.'])]),
    ('ingat', 'ingat|teringat', 5, [('* saya|aku ingat #', ['Apakah kamu sering memikirkan {2}?', 'Mengapa kamu teringat {2} sekarang?', 'Apa lagi yang mengingatkanmu pada {2}?']),
                                    ('*', ['Apa yang membuatmu teringat hal itu?'])]),
    ('mimpi', 'mimpi|bermimpi', 3, [('*', ['Apa arti mimpi itu bagimu?', 'Apakah kamu sering bermimpi?', 'Siapa yang muncul dalam mimpimu?'])]),
    ('jika', 'jika|kalau|seandainya|andaikan', 3, [('* jika|kalau|seandainya|andaikan #', ['Menurutmu, mungkinkah {2}?', 'Apa yang kamu harapkan seandainya {2}?', 'Apa pendapatmu tentang {2}?']),
                                                  ('*', ['Itu baru andai-andai. Apa yang sebenarnya terjadi?'])]),
    ('komputer', 'komputer|mesin|robot|ai|program', 50, [('*', ['Apakah komputer membuatmu khawatir?', 'Mengapa kamu menyebut komputer?', 'Menurutmu, apa hubungan mesin dengan masalahmu?', 'Tidakkah kamu pikir komputer bisa membantu orang?'])]),
    ('nama', 'nama', 15, [('*', ['Aku tidak tertarik pada nama.', 'Nama tidak penting bagiku. Lanjutkan.'])]),
    ('halo', 'halo|hai|hello', 0, [('*', ['Halo. Ceritakan apa yang sedang kamu pikirkan.', 'Hai. Apa masalahmu?'])]),
    ('ingin', 'ingin|mau', 4, [('* saya|aku ingin|mau #', ['Apa artinya bagimu jika kamu bisa {2}?', 'Mengapa kamu ingin {2}?', 'Bagaimana jika sebentar lagi kamu bisa {2}?']),
                               ('*', ['Keinginan apa yang paling kuat saat ini?'])]),
    ('sedih', 'sedih|murung|depresi|kecewa', 4, [('*', ['Aku turut prihatin mendengar kamu merasa begitu.', 'Apakah berbicara di sini membantumu merasa lebih baik?', 'Sejak kapan perasaan itu muncul?'])]),
    ('senang', 'senang|gembira|bahagia', 4, [('* tidak senang|gembira|bahagia *', ['Menurutmu, apakah datang ke sini akan membantumu agar tidak lagi merasa begitu?', 'Apa yang membuatmu tidak bahagia?']),
                                            ('*', ['Apa yang membuatmu merasa begitu?', 'Bagaimana aku bisa membantumu tetap merasa begitu?'])]),
    ('merasa', 'merasa', 3, [('* saya|aku merasa #', ['Apakah kamu sering merasa {2}?', 'Sejak kapan kamu merasa {2}?', 'Apakah kamu menikmati perasaan {2}?']),
                             ('*', ['Ceritakan lebih banyak tentang perasaan itu.'])]),
    ('pikir', 'pikir|kira|percaya|yakin', 2, [('* saya|aku pikir|kira|percaya|yakin #', ['Apakah kamu benar-benar yakin {2}?', 'Tapi kamu tidak yakin {2}?', 'Mengapa kamu berpikir {2}?']),
                                              ('*', ['Apa yang membuatmu berpikir begitu?'])]),
    ('adalah', 'adalah', 1, [('* saya|aku adalah #', ['Sudah berapa lama kamu {2}?', 'Apakah kamu datang kepadaku karena kamu {2}?', 'Apakah wajar menjadi {2}?']),
                             ('* kamu|anda adalah #', ['Apa yang membuatmu berpikir aku {2}?', 'Apakah kamu senang membayangkan aku {2}?']),
                             ('*', ['Begitukah menurutmu?'])]),
    ('bisa', 'bisa|dapat|mampu', 2, [('* saya|aku tidak bisa|dapat|mampu #', ['Bagaimana kamu tahu kamu tidak bisa {2}?', 'Sudahkah kamu mencoba?', 'Mungkin sekarang kamu bisa {2}.']),
                                     ('*', ['Apa yang membuatmu ragu soal kemampuan itu?'])]),
    ('tidak', 'tidak|bukan|nggak|gak', 1, [('* saya|aku tidak #', ['Benarkah kamu tidak {2}?', 'Mengapa kamu tidak {2}?', 'Apakah kamu ingin bisa {2}?']),
                                           ('*', ['Kamu terdengar agak negatif.', 'Mengapa tidak?', 'Apakah kamu mengatakan tidak hanya untuk bersikap negatif?'])]),
    ('kamu', 'kamu|anda', 2, [('* kamu|anda * saya|aku *', ['Mengapa kamu pikir aku {2} kamu?', 'Apakah itu yang sebenarnya ingin kamu katakan tentang aku?']),
                              ('*', ['Kita sedang membicarakan dirimu, bukan aku.', 'Oh, aku?'])]),
    ('ya', 'ya|iya', 0, [('*', ['Kamu tampak cukup yakin.', 'Aku mengerti.', 'Oke, lanjutkan.'])]),
    ('keluarga', 'ibu|ayah|bapak|mama|papa|kakak|adik|keluarga|orangtua|ibuku|ayahku|bapakku|kakakku|adikku|keluargaku', 3,
     [('*', ['Ceritakan lebih banyak tentang keluargamu.', 'Siapa lagi di keluargamu yang terlibat?', 'Apakah keluargamu penting bagimu?'])]),
    ('teman', 'teman|sahabat|pacar', 2, [('*', ['Mengapa kamu menyebut temanmu?', 'Apakah teman-temanmu membuatmu khawatir?', 'Ceritakan lebih banyak tentang temanmu.'])]),
    ('selalu', 'semua|selalu|setiap', 2, [('*', ['Bisakah kamu memberi contoh yang spesifik?', 'Kapan tepatnya?', 'Benarkah selalu?'])]),
    ('sama', 'sama|seperti|mirip', 10, [('*', ['Kemiripan apa yang kamu lihat?', 'Menurutmu, apa hubungannya?', 'Bagaimana kemiripan itu menurutmu?'])]),
    ('mengapa', 'mengapa|kenapa', 2, [('* mengapa|kenapa kamu|anda tidak #', ['Apakah kamu yakin aku tidak {2}?', 'Apakah kamu ingin aku {2}?']),
                                      ('* mengapa|kenapa saya|aku tidak bisa #', ['Menurutmu, seharusnya kamu bisa {2}?', 'Apakah kamu ingin bisa {2}?']),
                                      ('*', ['Mengapa kamu bertanya?', 'Jawaban apa yang paling memuaskanmu?'])]),
    ('tanya', 'apa|bagaimana|siapa|kapan|dimana|mana', 1, [('*', ['Mengapa kamu bertanya?', 'Apa yang sebenarnya ingin kamu ketahui?', 'Apa yang terlintas di pikiranmu saat bertanya begitu?'])]),
    ('karena', 'karena|sebab', 1, [('*', ['Apakah itu alasan yang sebenarnya?', 'Alasan lain apa yang terpikir olehmu?', 'Apakah alasan itu menjelaskan hal lain juga?'])]),
    ('mungkin', 'mungkin|barangkali|entahlah', 0, [('*', ['Kamu tampak kurang yakin.', 'Mengapa nadamu ragu?', 'Tidak bisakah kamu lebih yakin?'])]),
    ('takut', 'takut|khawatir|cemas', 3, [('* takut|khawatir|cemas #', ['Sejak kapan kamu cemas tentang {2}?', 'Apa yang paling kamu khawatirkan dari {2}?']),
                                         ('*', ['Apa yang paling kamu khawatirkan?', 'Apakah rasa takut itu sering muncul?'])]),
    ('sekolah', 'sekolah|kuliah|kerja|kantor|pekerjaan|ujian|tugas', 2, [('*', ['Bagaimana sekolah atau pekerjaanmu memengaruhi perasaanmu?', 'Apa bagian yang paling berat dari semua itu?', 'Apakah hal itu sering kamu pikirkan?'])]),
    ('sendiri', 'sendiri|sendirian|kesepian', 3, [('*', ['Sejak kapan kamu merasa sendirian?', 'Siapa yang biasanya bisa kamu ajak bicara?'])]),
    ('punya', 'punya|memiliki', 2, [('* saya|aku punya|memiliki #', ['Mengapa kamu bilang kamu punya {2}?', 'Apa artinya {2} bagimu?'])], ['Tadi kamu bilang kamu punya {2}. Ceritakan lagi.']),
    ('terimakasih', 'terima kasih|makasih', 0, [('*', ['Sama-sama. Ada lagi yang ingin kamu ceritakan?'])]),
    ('pamit', 'selamat tinggal|dadah|sampai jumpa|bye', 0, [('*', ['Sampai jumpa. Terima kasih sudah bercerita.'])]),
    ('marah', 'marah|kesal|benci', 3, [('*', ['Apa yang membuatmu merasa begitu?', 'Kepada siapa perasaan itu tertuju?', 'Apakah kamu sering merasa begitu?'])]),
    ('milik', '@POSS', 2, [('#', ['{1}?', 'Mengapa kamu bilang {1}?', 'Ceritakan lebih banyak tentang itu.'])], ['Mari kita bahas lebih jauh mengapa {1}.']),
]
DEFAULT = ['Silakan lanjutkan.', 'Ceritakan lebih banyak.', 'Apa maksudmu?', 'Hmm, menarik. Lanjutkan.', 'Bagaimana perasaanmu tentang itu?']


def pat_regex(p):
    """Pola dekomposisi -> regex. Wildcard terakhir rakus, sisanya malas (lazy)."""
    parts = p.split()
    rx = []
    stars = [i for i, t in enumerate(parts) if t in ('*', '#')]
    for i, t in enumerate(parts):
        if t == '*': rx.append('(.*)' if i == stars[-1] else '(.*?)')
        elif t == '#': rx.append('(.+)' if i == stars[-1] else '(.+?)')
        else: rx.append(r'\b(?:' + '|'.join(re.escape(a) for a in t.split('|')) + r')\b')
    return re.compile('^' + r'\s*'.join(rx) + '$')


class Eliza:
    """Berstatus: giliran templat per (aturan, dekomposisi) dan antrean memori hidup di objek."""

    def __init__(self):
        self.turn = {}
        self.memory = []
        self.dturn = 0

    def kw_pos(self, s, kws):
        """Posisi (indeks kata) kemunculan kata kunci paling awal, atau None."""
        words = s.split()
        if kws == '@POSS':
            for i, w in enumerate(words):
                if is_poss(w): return i
            return None
        best = None
        for k in kws.split('|'):
            m = re.search(r'\b' + re.escape(k) + r'\b', s)
            if m:
                pos = len(s[:m.start()].split())
                best = pos if best is None else min(best, pos)
        return best

    def respond(self, text):
        s = norm(text)
        cands = []
        for idx, rule in enumerate(RULES):
            pos = self.kw_pos(s, rule[1])
            if pos is not None: cands.append((-rule[2], pos, idx))      # urut: peringkat turun, posisi, indeks aturan
        for _, _, idx in sorted(cands):
            rid, _, _, decomps = RULES[idx][:4]
            mem = RULES[idx][4] if len(RULES[idx]) > 4 else None
            for di, (p, tmpls) in enumerate(decomps):
                m = pat_regex(p).match(s)
                if not m: continue
                caps = [reflect(g.strip()) for g in m.groups()]
                key = (rid, di)
                k = self.turn.get(key, 0)
                self.turn[key] = k + 1
                out = tmpls[k % len(tmpls)]
                if mem: self.memory.append(mem[0].format(None, *caps))
                out = out.format(None, *caps) if '{' in out else out
                return out[0].upper() + out[1:], f'{rid}/{di}'
        if self.memory:
            return self.memory.pop(0), 'memori'
        out = DEFAULT[self.dturn % len(DEFAULT)]
        self.dturn += 1
        return out, 'default'


UJI = {   # 15 vektor uji = sidecar eliza_aturan.vektor_uji; objek Eliza baru per dialog
    'dialog_weizenbaum_id': [
        ('Semua laki-laki sama saja.', 'Kemiripan apa yang kamu lihat?', 'sama/0'),
        ('Mereka selalu mengganggu kami soal sesuatu.', 'Bisakah kamu memberi contoh yang spesifik?', 'selalu/0'),
        ('Pacarku yang menyuruhku datang ke sini.', 'Pacarmu yang menyuruhmu datang ke sini?', 'milik/0'),
        ('Dia bilang aku sering murung.', 'Aku turut prihatin mendengar kamu merasa begitu.', 'sedih/0'),
        ('Itu benar. Aku tidak bahagia.', 'Menurutmu, apakah datang ke sini akan membantumu agar tidak lagi merasa begitu?', 'senang/0'),
        ('Aku butuh bantuan, itu pasti.', 'Mari kita bahas lebih jauh mengapa pacarmu yang menyuruhmu datang ke sini.', 'memori'),
        ('Cuaca hari ini cerah.', 'Silakan lanjutkan.', 'default')],
    'refleksi_dan_peringkat': [
        ('Saya merasa kamu tidak mendengarkan saya.', 'Apakah kamu sering merasa saya tidak mendengarkan kamu?', 'merasa/0'),
        ('Aku ingin membeli sepeda baru.', 'Apa artinya bagimu jika kamu bisa membeli sepeda baru?', 'ingin/0'),
        ('Komputer itu mirip otak manusia.', 'Apakah komputer membuatmu khawatir?', 'komputer/0'),
        ('Saya punya kucing hitam.', 'Mengapa kamu bilang kamu punya kucing hitam?', 'punya/0'),
        ('Hari ini hujan.', 'Tadi kamu bilang kamu punya kucing hitam. Ceritakan lagi.', 'memori'),
        ('Halo!', 'Halo. Ceritakan apa yang sedang kamu pikirkan.', 'halo/0'),
        ('Aku tidak bisa tidur.', 'Bagaimana kamu tahu kamu tidak bisa tidur?', 'bisa/0'),
        ('Kalau besok libur, aku senang.', 'Apa yang membuatmu merasa begitu?', 'senang/1')],
}


def uji():
    cocok = total = 0
    for nama, dialog in UJI.items():
        e = Eliza()
        print(f'--- {nama}')
        for masuk, keluar, aturan in dialog:
            got, rid = e.respond(masuk)
            ok = got == keluar and rid == aturan
            cocok += ok; total += 1
            print(f'{"ok " if ok else "BEDA"} {masuk:44s} => {got} [{rid}]')
    print(f'{len(RULES)} aturan | {cocok}/{total} cocok')
    return cocok == total


if __name__ == '__main__':
    if '--uji' in sys.argv:
        sys.exit(0 if uji() else 1)
    e = Eliza()
    print('ELIZA mini (ketik "keluar" untuk berhenti)')
    while True:
        try:
            teks = input('> ')
        except EOFError:
            break
        if teks.strip().lower() == 'keluar':
            break
        jawab, aturan = e.respond(teks)
        print(f'{jawab}   [{aturan}]')
