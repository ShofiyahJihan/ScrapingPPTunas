import os
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv("hasil_analisis/dibuang_berita.csv", sep=";", encoding="utf-8-sig")
print("Jumlah baris:", len(d))
print("Kolom:", list(d.columns))
print(d.head(8).to_string())