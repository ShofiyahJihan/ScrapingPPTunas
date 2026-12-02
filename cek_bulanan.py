import pandas as pd

for nama in ["hasil_analisis/tweet_sentimen_final_v3.csv",
             "hasil_analisis/tweet_sentimen_final.csv"]:
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(nama, sep=sep, encoding="utf-8-sig")
            if "tanggal" in df.columns:
                break
        except Exception:
            df = None
    if df is not None and "tanggal" in df.columns:
        print("File:", nama, "| pemisah:", repr(sep))
        break
else:
    raise SystemExit("Kolom 'tanggal' tidak ditemukan")

df["tanggal"] = pd.to_datetime(df["tanggal"])
print(df["tanggal"].min(), df["tanggal"].max())
print(df.groupby(df["tanggal"].dt.to_period("M")).size())
print("Total:", len(df))