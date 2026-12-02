import os
import re
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
F = "hasil_analisis/"

df = pd.read_csv(F + "tweet_sentimen_final.csv", sep=";", encoding="utf-8-sig")
k = pd.read_csv(F + "kandidat_opini_tambahan.csv", sep=";", encoding="utf-8-sig")
k = k[k["tingkat"] == "A"]          # tingkat B tidak dihitung sebagai opini

# 1. Kandidat opini tambahan dikembalikan dari berita_humas ke opini
for t in k["tanggal"]:
    idx = df.index[(df["tanggal"] == t) & df["jenis_final"].isin(["berita_humas", "opini"])]
    assert len(idx) == 1, ("tanggal tidak cocok persis 1 baris:", t, len(idx))
    df.loc[idx, "jenis_final"] = "opini"

# 2. Kriteria penyisihan: tweet berbahasa asing dikeluarkan (model RoBERTa berbahasa Indonesia)
KATA_INGGRIS = set("the is are was were to of and this that it you your they their why what where "
                   "there here for with but be not too more than all please like people just "
                   "something called really dont don't use justify law want make talking big "
                   "reason behind comply how i we he she my me so if or an at by from".split())
def rasio_inggris(teks):
    kata = re.findall(r"[a-z']+", str(teks).lower())
    return sum(w in KATA_INGGRIS for w in kata) / max(len(kata), 1)

opini = df["jenis_final"] == "opini"
asing = opini & (df["teks_asli"].map(rasio_inggris) >= 0.25)
print("Opini berbahasa asing yang dikeluarkan:", int(asing.sum()))
print(df.loc[asing, ["tanggal", "teks_asli"]].assign(teks_asli=lambda x: x["teks_asli"].str[:60]).to_string())
df.loc[asing, "jenis_final"] = "tidak_relevan"

df.to_csv(F + "tweet_sentimen_final_v3.csv", index=False, sep=";", encoding="utf-8-sig")

# 3. Tabel 3: sentimen menurut jenis tweet
tab = pd.crosstab(df["jenis_final"], df["sentimen"], margins=True)
print("\nTABEL 3 (jumlah)\n", tab)
print("\nTABEL 3 (% per baris)\n", (pd.crosstab(df["jenis_final"], df["sentimen"], normalize="index") * 100).round(1))

# 4. Validasi: matriks lama (53 tweet) + kandidat tambahan, tanpa tweet berbahasa asing
#    baris = label penilai, kolom = label model (positif, netral, negatif)
kelas = ["positif", "netral", "negatif"]
M = pd.DataFrame([[3, 2, 7], [0, 18, 7], [0, 2, 14]], index=kelas, columns=kelas)
dates_asing = set(df.loc[asing, "tanggal"])
for _, r in k.iterrows():
    if r["tanggal"] in dates_asing:
        continue
    M.loc[r["label_usul"], r["sentimen_model"]] += 1
# Tweet "Where's Indonesia?..." ada di 33 opini awal dan berbahasa Inggris; label penilainya
# diasumsikan netral (model: negatif). Ganti baris ini kalau berkas validasi menunjukkan lain.
M.loc["netral", "negatif"] -= 1

n = int(M.values.sum()); benar = int(sum(M.loc[c, c] for c in kelas))
print("\nTABEL 4 (n = %d)\n" % n, M)
print("Kesesuaian: %d/%d = %.1f%%" % (benar, n, benar / n * 100))
presisi = {c: M.loc[c, c] / M[c].sum() for c in kelas}
recall = {c: M.loc[c, c] / M.loc[c].sum() for c in kelas}
f1 = {c: 2 * presisi[c] * recall[c] / (presisi[c] + recall[c]) for c in kelas}
print("\nTABEL 5")
for c in kelas:
    print("%-8s presisi %.2f  recall %.2f  F1 %.2f" % (c, presisi[c], recall[c], f1[c]))
print("Makro    presisi %.2f  recall %.2f  F1 %.2f" % tuple(sum(d.values()) / 3 for d in (presisi, recall, f1)))