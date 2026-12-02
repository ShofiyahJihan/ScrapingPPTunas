import pandas as pd

d = pd.read_csv(r"hasil_analisis\tweet_sentimen.csv", sep=";", encoding="utf-8-sig", dtype=str)
j = pd.read_csv(r"hasil_analisis\jenis_final.csv", sep=";", encoding="utf-8-sig", dtype=str)

d["tanggal"] = d["tanggal"].str.strip()
peta = dict(zip(j["tanggal"].str.strip(), j["jenis_final"].str.strip()))

# berita_humas otomatis tetap, hanya baris opini yang diganti hasil pemeriksaan manual
d["jenis_final"] = d["jenis"]
opini = d["jenis"] == "opini"
d.loc[opini, "jenis_final"] = d.loc[opini, "tanggal"].map(peta)

tanpa_padanan = d.loc[opini, "jenis_final"].isna().sum()
print("Baris opini tanpa padanan tanggal:", tanpa_padanan, "(harus 0)")
d["jenis_final"] = d["jenis_final"].fillna("opini")

d.to_csv(r"hasil_analisis\tweet_sentimen_final.csv", sep=";", index=False, encoding="utf-8-sig")

print()
print(pd.crosstab(d["jenis"], d["jenis_final"], margins=True))
print()
print("Tersimpan: hasil_analisis\\tweet_sentimen_final.csv")