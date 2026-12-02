"""
sentimen_indobert.py - Analisis sentimen tweet PP Tunas dengan model bahasa Indonesia
(w11wo/indonesian-roberta-base-sentiment-classifier). Tanpa translate, tanpa vektorisasi manual.

Jalankan SETELAH clean_data.py:
    python sentimen_indobert.py

Persiapan (sekali):
    pip install pandas transformers torch
    (pertama kali jalan, model ~500 MB diunduh otomatis; perlu internet)

Hasil (folder hasil_analisis/):
    tweet_sentimen.csv   : tweet + jenis + label sentimen + skor keyakinan model
    sampel_validasi.csv  : sampel berstrata (opini + berita/humas) untuk dicek manual
                           isi kolom 'label_manual' (positif/netral/negatif) dan
                           'jenis_manual' (opini/berita_humas/tidak_relevan)
"""

import os

import pandas as pd
from transformers import pipeline

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ====== PENGATURAN ======
FOLDER_HASIL = "hasil_analisis"
FILE_TWEET = os.path.join(FOLDER_HASIL, "tweet_cleaned.csv")
FILE_HASIL = os.path.join(FOLDER_HASIL, "tweet_sentimen.csv")
FILE_SAMPEL = os.path.join(FOLDER_HASIL, "sampel_validasi.csv")
NAMA_MODEL = "w11wo/indonesian-roberta-base-sentiment-classifier"
KOLOM_TEKS = "teks_bersih"        # kalimat utuh (bukan teks_stem) karena model dilatih pada kalimat biasa
UKURAN_BATCH = 16
SAMPEL_OPINI = 30                 # tweet berjenis opini yang dicek manual (opini hanya sedikit, jadi diambil lebih banyak)
SAMPEL_BERITA = 20                # tweet berjenis berita_humas yang dicek manual
# ========================

TERJEMAH_LABEL = {"positive": "positif", "neutral": "netral", "negative": "negatif"}


def ringkas(df, judul):
    print(f"\n{judul} (n = {len(df)}):")
    jumlah = df["sentimen"].value_counts()
    for s in ("positif", "netral", "negatif"):
        n = int(jumlah.get(s, 0))
        persen = n / len(df) * 100 if len(df) else 0
        print(f"   {s:8s} {n:4d}  ({persen:.1f}%)")


def main():
    df = pd.read_csv(FILE_TWEET, sep=";", encoding="utf-8-sig")
    print(f"Tweet dibaca: {len(df)} (kolom: {KOLOM_TEKS})")

    print(f"Memuat model {NAMA_MODEL} (pertama kali akan mengunduh ~500 MB)...")
    klasifikasi = pipeline("sentiment-analysis", model=NAMA_MODEL, tokenizer=NAMA_MODEL)

    teks = df[KOLOM_TEKS].fillna("").astype(str).tolist()
    print("Menghitung sentimen...")
    hasil = klasifikasi(teks, batch_size=UKURAN_BATCH, truncation=True, max_length=128)

    df["sentimen"] = [TERJEMAH_LABEL.get(h["label"].lower(), h["label"].lower()) for h in hasil]
    df["skor_keyakinan"] = [round(h["score"], 4) for h in hasil]

    keluar = ["tanggal", "favorite_count", "jenis", "teks_asli", KOLOM_TEKS, "sentimen", "skor_keyakinan"]
    keluar = [k for k in keluar if k in df.columns]
    os.makedirs(FOLDER_HASIL, exist_ok=True)
    df[keluar].to_csv(FILE_HASIL, index=False, sep=";", encoding="utf-8-sig")

    # Ringkasan: semua tweet, lalu dipisah per jenis (berita/humas cenderung netral, jangan dibaca sebagai opini warga)
    ringkas(df, "Semua tweet")
    if "jenis" in df.columns:
        for jenis in ("opini", "berita_humas"):
            bagian = df[df["jenis"] == jenis]
            if len(bagian):
                ringkas(bagian, f"Jenis: {jenis}")
    print(f"\nRata-rata keyakinan model: {df['skor_keyakinan'].mean():.3f} (BUKAN akurasi; akurasi dihitung dari validasi manual)")

    # Sampel validasi berstrata: opini diambil lebih banyak agar validasi tidak didominasi berita
    if "jenis" in df.columns:
        potongan = []
        for jenis, jumlah in (("opini", SAMPEL_OPINI), ("berita_humas", SAMPEL_BERITA)):
            bagian = df[df["jenis"] == jenis]
            potongan.append(bagian.sample(min(jumlah, len(bagian)), random_state=1))
        sampel = pd.concat(potongan)
    else:
        sampel = df.sample(min(SAMPEL_OPINI + SAMPEL_BERITA, len(df)), random_state=1)
    sampel = sampel.sample(frac=1, random_state=2)        # acak urutan supaya pelabel tidak tahu jenisnya
    kolom = [k for k in ("teks_asli", "jenis", "sentimen", "skor_keyakinan") if k in sampel.columns]
    sampel = sampel[kolom].copy()
    sampel["label_manual"] = ""
    sampel["jenis_manual"] = ""
    sampel.to_csv(FILE_SAMPEL, index=False, sep=";", encoding="utf-8-sig")

    print(f"\nHasil lengkap  : {FILE_HASIL}")
    print(f"Sampel validasi: {FILE_SAMPEL} ({len(sampel)} tweet)")
    print("  Isi 'label_manual'  : positif / netral / negatif")
    print("  Isi 'jenis_manual'  : opini / berita_humas / tidak_relevan")
    print("  Tips: sembunyikan kolom 'jenis', 'sentimen', 'skor_keyakinan' dulu supaya penilaianmu tidak terpengaruh.")
    print("\nSelesai.")


if __name__ == "__main__":
    main()