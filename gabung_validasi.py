import os
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
F = "hasil_analisis/"
rd = lambda n: pd.read_csv(F + n, sep=";", encoding="utf-8-sig")

a = rd("sampel_validasi_final_terisi.csv")   # teks + label manual
k = rd("kunci_model.csv")                    # tebakan model
m = a.merge(k, on="no")
m.to_csv(F + "validasi_gabungan.csv", index=False, sep=";", encoding="utf-8-sig")
print("Baris tergabung:", len(m))

L = ["positif", "netral", "negatif"]
print(f"\nAkurasi sentimen: {(m.label_manual == m.sentimen).mean() * 100:.1f}%")
print(f"Kesesuaian jenis (opini/berita): {(m.jenis_manual == m.jenis_final).mean() * 100:.1f}%\n")

f1s = []
for c in L:
    tp = ((m.sentimen == c) & (m.label_manual == c)).sum()
    pr, ac = (m.sentimen == c).sum(), (m.label_manual == c).sum()
    p = tp / pr if pr else 0
    r = tp / ac if ac else 0
    f = 2 * p * r / (p + r) if p + r else 0
    f1s.append(f)
    print(f"{c:8s} precision={p:.2f} recall={r:.2f} F1={f:.2f}")
print(f"Macro-F1: {sum(f1s) / 3:.2f}\n")

print("Confusion matrix (baris = label manual, kolom = tebakan model):")
print(pd.crosstab(m.label_manual, m.sentimen).reindex(index=L, columns=L, fill_value=0))