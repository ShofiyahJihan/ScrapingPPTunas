"""
cek_kamus.py - Cek apakah kamus normalisasi cocok dengan isi tweet

Jalankan SETELAH clean_data.py:
    python cek_kamus.py

Hasil:
  - di terminal: entri kamus mana yang benar-benar muncul di data
  - kandidat_kamus.csv: kata pendek yang sering muncul tapi belum ada di kamus
    (isi kolom 'baku' lalu salin barisnya ke kamus_normalisasi.csv)
"""
import os
import re
from collections import Counter

import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from clean_data import SLANG, STOPWORDS   # kamus dan stopword yang sama dengan clean_data.py

FILE_TWEET = os.path.join("hasil_analisis", "tweet_cleaned.csv")
FILE_KANDIDAT = os.path.join("hasil_analisis", "kandidat_kamus.csv")

# kata pendek yang sudah baku (tidak perlu dimasukkan ke kamus)
PENDEK_BAKU = set("""
yang dan di ke itu ini ada apa kan mau ya si ia oh ah eh ok iya saya kamu dia kita
ayo mana kok sih dong deh lah kah pun per bagi dua tiga satu buat pak bu lagi saja
ibu bapak mulai akan atau agar bila jika dapat bisa masa
""".split())

df = pd.read_csv(FILE_TWEET, sep=";", encoding="utf-8-sig")

import html

def bersihkan_ringan(t):
    t = html.unescape(str(t)).lower()
    t = re.sub(r"https?://\S+|\bt\.co/\S*", " ", t)   # URL
    t = re.sub(r"[@#]\w+", " ", t)                      # mention dan hashtag
    return t

token = Counter(
    w for w in re.findall(r"[a-z]+", " ".join(df["teks_asli"].map(bersihkan_ringan)))
    if len(w) > 1                                       # buang token 1 huruf
)

# 1. Entri kamus yang muncul di data
dipakai = {k: token[k] for k in SLANG if token[k] > 0}
print(f"Tweet diperiksa: {len(df)}")
print(f"Entri kamus yang muncul di data: {len(dipakai)} dari {len(SLANG)}")
print(f"Entri yang tidak pernah muncul : {len(SLANG) - len(dipakai)} (aman dibiarkan)\n")
print("15 entri kamus yang paling sering muncul:")
for k, n in sorted(dipakai.items(), key=lambda x: -x[1])[:15]:
    print(f"  {k:10s} -> {SLANG[k]:15s} {n}x")

# 2. Kandidat kata gaul yang BELUM ada di kamus (kata pendek dan sering muncul)
kandidat = [(k, n) for k, n in token.items()
            if len(k) <= 4 and n >= 3
            and k not in SLANG and k not in PENDEK_BAKU and k not in STOPWORDS]
kandidat.sort(key=lambda x: -x[1])
pd.DataFrame([(k, "", n) for k, n in kandidat], columns=["slang", "baku", "frekuensi"]) \
  .to_csv(FILE_KANDIDAT, index=False, encoding="utf-8-sig")

print(f"\nKata pendek yang sering muncul dan belum ada di kamus ({len(kandidat)} kata), 25 teratas:")
print("  " + ", ".join(f"{k}({n})" for k, n in kandidat[:25]))
print(f"\nDaftar lengkap: {FILE_KANDIDAT}")
print("Cek satu per satu: kalau itu singkatan atau kata gaul, isi kolom 'baku' lalu tambahkan ke kamus_normalisasi.csv.")