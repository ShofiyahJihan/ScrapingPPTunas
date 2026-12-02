import os, sys, glob, subprocess
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
F = "hasil_analisis/"

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for f in self.s: f.write(x)
    def flush(self):
        for f in self.s: f.flush()
os.makedirs(F, exist_ok=True)
_out = open(F + "rekap_hasil.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _out)

def judul(t): print("\n" + "=" * 70 + "\n" + t + "\n" + "=" * 70)
def jalankan(skrip):
    r = subprocess.run([sys.executable, skrip], capture_output=True, text=True, encoding="utf-8")
    print(r.stdout)
    if r.returncode != 0: print("[GAGAL]", skrip, "\n", r.stderr[-800:])

# ---------------------------------------------------------------- TABEL 1
judul("TABEL 1 - Ringkasan data (X)")
total = 0
for f in sorted(glob.glob("tweets-data/q*.csv")):
    n = len(pd.read_csv(f)); total += n
    print(f"{os.path.basename(f):22s} {n:5d}")
print("Total tweet mentah    ", total, "(artikel: 732)")

# ---------------------------------------------------------------- DATA FINAL
# terapkan_peninjauan.py menulis tweet_sentimen_final_v3.csv dan mencetak Tabel 3-5 lama
judul("PENINJAUAN JENIS TWEET + MATRIKS KONFUSI + METRIK (terapkan_peninjauan.py)")
print("Keterangan: 'Tabel 3/4/5' pada keluaran ini = Tabel 4/5/6 pada artikel.")
jalankan("terapkan_peninjauan.py")

df = pd.read_csv(F + "tweet_sentimen_final_v3.csv", sep=";", encoding="utf-8-sig")
df["tanggal"] = pd.to_datetime(df["tanggal"])

judul("DATA BERSIH: jumlah, rentang tanggal, per bulan (Tabel 1)")
print("Total tweet bersih:", len(df), "(artikel: 564)")
print("Rentang:", df["tanggal"].min(), "s.d.", df["tanggal"].max())
print(df.groupby(df["tanggal"].dt.to_period("M")).size().to_string())

# ---------------------------------------------------------------- TABEL 4
judul("TABEL 4 - Sentimen menurut jenis tweet (artikel)")
ct = pd.crosstab(df["jenis_final"], df["sentimen"], margins=True)
print(ct.to_string())
print("\nPersen per baris:")
print((pd.crosstab(df["jenis_final"], df["sentimen"], normalize="index") * 100).round(1).to_string())
print("\nSemua tweet (artikel: netral 476 = 84,4%; negatif 52 = 9,2%; positif 36 = 6,4%):")
print((df["sentimen"].value_counts()).to_string())
print((df["sentimen"].value_counts(normalize=True) * 100).round(1).to_string())
print("\nRata-rata skor keyakinan model:", round(df["skor_keyakinan"].mean(), 3), "(artikel: 0,948)")
print("Rata-rata suka per sentimen (artikel: positif 18,0; negatif 13,1; netral 8,4):")
print(df.groupby("sentimen")["favorite_count"].mean().round(1).to_string())
apr = df[df["tanggal"].dt.to_period("M") == "2026-04"]
print("April 2026:", len(apr), "tweet;", int((apr["sentimen"] == "negatif").sum()), "negatif",
      f"({(apr['sentimen']=='negatif').mean()*100:.1f}%)", "(artikel: 260 dan 27 = 10,4%)")

# ---------------------------------------------------------------- 
# Isi daftar ini dengan skrip yang mencetak penyusutan data dan perbandingan kata kunci.
SKRIP_LAIN = ["bandingkan_kata_kunci.py"]
for s in SKRIP_LAIN:
    if os.path.exists(s):
        judul("KELUARAN " + s + " (Tabel 3 kata kunci pada artikel)")
        jalankan(s)

# ---------------------------------------------------------------- GAMBAR 2 & 3
judul("GAMBAR 2 dan 3 - word cloud (buat_wordcloud.py)")
if os.path.exists("buat_wordcloud.py"):
    jalankan("buat_wordcloud.py")

print("\nSelesai. Salinan keluaran: hasil_analisis/rekap_hasil.txt")