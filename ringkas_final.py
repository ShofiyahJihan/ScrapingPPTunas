import os
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv("hasil_analisis/tweet_sentimen_final.csv", sep=";", encoding="utf-8-sig")
print("Kolom:", list(df.columns))

def ringkas(d, judul):
    print(f"\n{judul} (n = {len(d)}):")
    for s in ("positif", "netral", "negatif"):
        n = int((d["sentimen"] == s).sum())
        print(f"   {s:8s} {n:4d}  ({n / len(d) * 100:.1f}%)" if len(d) else f"   {s}: 0")

ringkas(df, "Semua tweet")
for j in ("opini", "berita_humas", "tidak_relevan"):
    bagian = df[df["jenis_final"] == j]
    if len(bagian):
        ringkas(bagian, f"jenis_final: {j}")

print()
print(pd.crosstab(df["jenis_final"], df["sentimen"], margins=True))