# [dijalankan] cuplikan halaman M03 bagian n-gram: menghitung unigram dan bigram dengan Counter
from collections import Counter

korpus = ["budi makan nasi .", "sari makan roti .", "budi makan nasi di rumah ."]
token = []
for k in korpus:
    token += ["<s>"] + k.split() + ["</s>"]          # padding satu <s> untuk bigram

uni = Counter(token)
bi = Counter(zip(token, token[1:]))                # pasangan berurutan
print(uni.total(), len(uni), uni.most_common(3))

def p_mle(w, v):                                   # P(w | v) = C(v w) / Σ_u C(v u)
    tot = sum(c for (a, _), c in bi.items() if a == v)
    return bi[(v, w)] / tot

print(p_mle("makan", "budi"), p_mle("nasi", "makan"), p_mle("roti", "makan"))
print(bi[("makan", "ikan")], ("makan", "ikan") in bi)   # kunci tak ada: 0, tidak ditambahkan
