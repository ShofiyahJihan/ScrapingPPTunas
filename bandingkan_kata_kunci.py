"""
bandingkan_kata_kunci.py - Bandingkan frekuensi kata kunci pada TIGA kelompok dengan penyebut yang sama:
  (1) artikel berita, (2) tweet berjenis berita/humas, (3) tweet berjenis opini

Menggantikan perbandingan lama yang memakai 538 tweet (analisis.py) vs 17 artikel, sehingga
semua angka tweet memakai 564 tweet yang sama dengan analisis sentimen.

Jalankan SETELAH clean_data.py:
    python bandingkan_kata_kunci.py

Hasil: hasil_analisis/perbandingan_tiga_kelompok.csv
"""
import os
import re
import warnings

import pandas as pd

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

FILE_TWEET = os.path.join("hasil_analisis", "tweet_cleaned.csv")
FILE_BERITA = os.path.join("hasil_analisis", "berita_cleaned.csv")
FILE_HASIL = os.path.join("hasil_analisis", "perbandingan_tiga_kelompok.csv")

# Pola yang sama dengan scrape_berita.py / analisis.py (dicocokkan pada teks bersih huruf kecil)
KATA_KUNCI = {
    "roblox": r"\brob[l]?o?x\b|\brablox\b",
    "game": r"\bgame\b|\bgim\b|\bgaming\b",
    "youtube": r"\byoutube\b",
    "tiktok": r"\btiktok\b",
    "instagram": r"\binstagram\b",
    "medsos": r"\bmedsos\b|\bsosmed\b|media sosial",
    "anak": r"\banak\b|\bbocil\b",
    "orang tua": r"orang ?tua|\bortu\b",
    "umur / usia": r"\bumur\b|\busia\b",
    "akun": r"\bakun\b",
    "blokir / banned": r"\bblokir\w*|\bdiblokir\b|\bban(ned)?\b",
    "komdigi": r"\bkomdigi\b|\bmenkomdigi\b|\bkemkomdigi\b|\bkominfo\b",
    "pemerintah": r"\bpemerintah\b|\bmenteri\b",
    "sanksi": r"\bsanksi\b|\bdenda\b",
    "platform": r"\bplatform\b",
    "privasi / data": r"\bprivasi\b|\bdata pribadi\b",
    "judol / judi": r"\bjudol\b|\bjudi\b|\bjudi online\b",
    "korupsi": r"\bkorupsi\b|\bkorup\b",
    "hoax / bohong": r"\bhoa?x+s?\b|\bhoaks\b|\bbohong\b",
    "tidak setuju": r"\b(tidak|tak)\s?setuju\b|\bgasetuju\b",
}


def persen(teks, pola):
    n = len(teks)
    return round(teks.str.contains(pola, case=False, regex=True).sum() / n * 100, 1) if n else float("nan")


tw = pd.read_csv(FILE_TWEET, sep=";", encoding="utf-8-sig")
bd = pd.read_csv(FILE_BERITA, sep=";", encoding="utf-8-sig")

kelompok = {
    "Berita (artikel)": bd["teks_bersih"].fillna("").astype(str),
    "Tweet berita/humas": tw.loc[tw["jenis"] == "berita_humas", "teks_bersih"].fillna("").astype(str),
    "Tweet opini": tw.loc[tw["jenis"] == "opini", "teks_bersih"].fillna("").astype(str),
}
print("Jumlah dokumen per kelompok:")
for nama, teks in kelompok.items():
    print(f"  {nama:20s} {len(teks)}")

baris = []
for kata, pola in KATA_KUNCI.items():
    baris.append({"kata_kunci": kata, **{f"{nama} (%)": persen(t, pola) for nama, t in kelompok.items()}})
hasil = pd.DataFrame(baris)
hasil["selisih berita - opini (poin)"] = (hasil["Berita (artikel) (%)"] - hasil["Tweet opini (%)"]).round(1)
hasil = hasil.sort_values("selisih berita - opini (poin)", ascending=False)
hasil.to_csv(FILE_HASIL, index=False, encoding="utf-8-sig")
print()
print(hasil.to_string(index=False))
print(f"\nTersimpan: {FILE_HASIL}")
print("Catatan: tweet opini hanya sedikit; persentase pada kelompok kecil mudah berubah (1 tweet = beberapa poin).")