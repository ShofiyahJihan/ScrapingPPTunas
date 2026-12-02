import pandas as pd, glob, os

total = 0
for f in sorted(glob.glob("tweets-data/q*.csv")):
    df = pd.read_csv(f)
    print(os.path.basename(f), len(df))
    total += len(df)
print("TOTAL mentah:", total)