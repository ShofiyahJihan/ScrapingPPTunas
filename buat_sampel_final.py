import os
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv("hasil_analisis/tweet_sentimen_final.csv", sep=";", encoding="utf-8-sig")

opini = df[df["jenis_final"] == "opini"]                    # semua 33 opini
berita = df[df["jenis_final"] == "berita_humas"].sample(20, random_state=1)
s = pd.concat([opini, berita]).sample(frac=1, random_state=2).reset_index(drop=True)
s.insert(0, "no", range(1, len(s) + 1))

# File untuk dilabeli: tanpa petunjuk dari model
s[["no", "teks_asli"]].assign(label_manual="", jenis_manual="").to_csv(
    "hasil_analisis/sampel_validasi_final.csv", index=False, sep=";", encoding="utf-8-sig")

# Kunci jawaban model: JANGAN dibuka dulu saat melabeli
s[["no", "jenis_final", "sentimen", "skor_keyakinan"]].to_csv(
    "hasil_analisis/kunci_model.csv", index=False, sep=";", encoding="utf-8-sig")

print("Sampel:", len(s), "| opini:", len(opini), "| berita_humas:", len(berita))