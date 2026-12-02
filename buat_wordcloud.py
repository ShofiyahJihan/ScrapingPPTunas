import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from wordcloud import WordCloud, STOPWORDS
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

os.chdir(os.path.dirname(os.path.abspath(__file__)))
F = "hasil_analisis/"
df = pd.read_csv(F + "tweet_sentimen_final_v3.csv", sep=";", encoding="utf-8-sig")

# Stopword: daftar Sastrawi, tetapi kata negasi dipertahankan (sama seperti praproses di Metode)
NEGASI = {"tidak", "tak", "bukan", "belum", "jangan", "tanpa", "nggak", "gak", "ga"}
stop = set(StopWordRemoverFactory().get_stop_words()) - NEGASI
# 'pp' dan 'tunas' ada di hampir semua tweet karena merupakan kata kunci pencarian
stop |= {"pp", "tunas", "nomor", "tahun", "yg", "dgn", "utk"}
# kata topik yang ada di hampir semua kelas dikeluarkan agar perbedaan antarkelas terlihat
stop |= {"anak", "digital"}
stop |= {w.lower() for w in STOPWORDS}  # stopword bahasa Inggris untuk sisa tweet berbahasa asing

def hitung(teks):
    kata = " ".join(teks.astype(str)).split()
    frek = {}
    for k in kata:
        if k not in stop and len(k) > 2:
            frek[k] = frek.get(k, 0) + 1
    return frek

def gelap(nama):
    # ambil sisi gelap colormap supaya kata berfrekuensi rendah tetap terbaca
    return ListedColormap(plt.get_cmap(nama)(np.linspace(0, 0.6, 256)))

def cloud(frek, cmap):
    return WordCloud(width=900, height=600, background_color="white", colormap=gelap(cmap),
                     max_words=60, random_state=42, prefer_horizontal=0.9).generate_from_frequencies(frek)

# Gambar 2: seluruh tweet bersih
f_all = hitung(df["teks_bersih"])
plt.figure(figsize=(8, 5.2))
plt.imshow(cloud(f_all, "Blues_r"), interpolation="bilinear"); plt.axis("off")
plt.tight_layout(pad=0); plt.savefig(F + "wordcloud_semua.png", dpi=200); plt.close()
print("15 kata terbanyak (seluruh tweet):", sorted(f_all.items(), key=lambda x: -x[1])[:15])

# Gambar 3: per kelas sentimen
kelas = [("positif", "Greens_r"), ("netral", "Blues_r"), ("negatif", "Reds_r")]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a, (k, cm) in zip(ax, kelas):
    sub = df[df["sentimen"] == k]
    f = hitung(sub["teks_bersih"])
    a.imshow(cloud(f, cm), interpolation="bilinear"); a.axis("off")
    a.set_title("%s (n = %d)" % (k.capitalize(), len(sub)), fontsize=14)
    print(k, sorted(f.items(), key=lambda x: -x[1])[:10])
plt.tight_layout(); plt.savefig(F + "wordcloud_sentimen.png", dpi=200); plt.close()
print("Tersimpan: wordcloud_semua.png dan wordcloud_sentimen.png di", F)