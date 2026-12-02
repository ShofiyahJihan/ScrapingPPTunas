"""
hitung_akurasi.py - Hitung akurasi model sentimen dari validasi manual

Jalankan SETELAH sampel_validasi.csv diisi (kolom label_manual, dan jenis_manual kalau ada):
    python hitung_akurasi.py

Menghitung: akurasi, precision/recall/F1 per kelas, macro-F1, matriks kebingungan,
akurasi per jenis, dan kesesuaian penilaian 'jenis' (opini/berita_humas) dengan penilaian manual.
"""
import os

import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

FILE = os.path.join("hasil_analisis", "sampel_validasi.csv")
KELAS = ["positif", "netral", "negatif"]



def baca(path):
    """Coba pemisah ';' (bawaan skrip) lalu ',' (kalau disimpan ulang dari Excel/Google Sheets)."""
    for pemisah in (";", ","):
        try:
            hasil = pd.read_csv(path, sep=pemisah, encoding="utf-8-sig")
        except Exception:
            continue
        if "label_manual" in hasil.columns:
            return hasil
    raise SystemExit("Kolom 'label_manual' tidak ditemukan. Pastikan file disimpan sebagai CSV dan kolomnya tidak diubah namanya.")


d = baca(FILE)
d["label_manual"] = d["label_manual"].astype(str).str.strip().str.lower().replace({"nan": ""})
terisi = d[d["label_manual"].isin(KELAS)].copy()
print(f"Baris di sampel: {len(d)} | label_manual terisi dan valid: {len(terisi)}")
if len(terisi) == 0:
    raise SystemExit("Belum ada label_manual yang terisi (isi dengan positif/netral/negatif).")
tdk_valid = d[(d["label_manual"] != "") & ~d["label_manual"].isin(KELAS)]
if len(tdk_valid):
    print(f"PERINGATAN: {len(tdk_valid)} baris berisi label tidak valid (harus positif/netral/negatif).")

benar = terisi["sentimen"] == terisi["label_manual"]
print(f"\nAKURASI keseluruhan: {benar.mean() * 100:.1f}%  ({int(benar.sum())} dari {len(terisi)})")

print("\nPer kelas (acuan = label manual):")
f1s = []
for k in KELAS:
    tp = int(((terisi["sentimen"] == k) & (terisi["label_manual"] == k)).sum())
    fp = int(((terisi["sentimen"] == k) & (terisi["label_manual"] != k)).sum())
    fn = int(((terisi["sentimen"] != k) & (terisi["label_manual"] == k)).sum())
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f = 2 * p * r / (p + r) if p + r else 0
    f1s.append(f)
    n_k = int((terisi["label_manual"] == k).sum())
    print(f"   {k:8s} precision {p:.2f} | recall {r:.2f} | F1 {f:.2f} | jumlah label manual: {n_k}")
print(f"   macro-F1: {sum(f1s) / len(f1s):.2f}")

print("\nMatriks kebingungan (baris = label manual, kolom = prediksi model):")
mat = pd.crosstab(terisi["label_manual"], terisi["sentimen"]).reindex(index=KELAS, columns=KELAS, fill_value=0)
print(mat.to_string())

if "jenis" in terisi.columns and terisi["jenis"].notna().any():
    print("\nAkurasi per jenis (menurut label 'jenis' dari clean_data.py):")
    for j, g in terisi.groupby("jenis"):
        print(f"   {j:14s} {(g['sentimen'] == g['label_manual']).mean() * 100:5.1f}%  (n = {len(g)})")

if "jenis_manual" in d.columns:
    d["jenis_manual"] = d["jenis_manual"].astype(str).str.strip().str.lower().replace({"nan": ""})
    j = d[d["jenis_manual"].isin(["opini", "berita_humas", "tidak_relevan"])]
    if len(j) and "jenis" in j.columns:
        print(f"\nKesesuaian 'jenis' otomatis dengan penilaian manual (n = {len(j)}): "
              f"{(j['jenis'] == j['jenis_manual']).mean() * 100:.1f}%")
        print(pd.crosstab(j["jenis_manual"], j["jenis"], rownames=["manual"], colnames=["otomatis"]).to_string())