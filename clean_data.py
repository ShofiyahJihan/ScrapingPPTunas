"""
clean_data.py - Pembersihan data (data cleaning) tweet dan berita PP Tunas

Tahapan: hapus duplikat -> buang berita/humas/noise (penilaian skor) -> buang duplikat template -> buang spam
         -> case folding -> hapus link, mention, emoji, angka
         -> normalisasi kata gaul (kamus) -> hapus stopword -> stemming -> tokenisasi

Persiapan (sekali saja):
    pip install pandas PySastrawi

Jalankan:
    python clean_data.py

Hasil (folder hasil_analisis/):
    tweet_cleaned.csv   : tweet opini yang sudah dibersihkan
    dibuang_berita.csv  : tweet yang dibuang + alasan dan skornya (cek isinya!)
    berita_cleaned.csv  : artikel berita yang sudah dibersihkan
"""

import glob
import os
import re
import warnings
from collections import Counter
from functools import lru_cache

import pandas as pd

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ====== PENGATURAN ======
FOLDER_TWEET = "tweets-data"
POLA_FILE = "q*.csv"
FILE_BERITA = os.path.join("berita-data", "berita_dari_tweet.csv")
FOLDER_HASIL = "hasil_analisis"
TANGGAL_MULAI = "2026-03-28"      # PP Tunas mulai berlaku
BUANG_BAHASA_INGGRIS = False      # False = tweet berbahasa Inggris dipertahankan (banyak yang opini asli); True = dibuang
AMBANG_BUANG = 2                  # skor berita - skor opini >= angka ini -> dibuang. Naikkan kalau opini ikut terbuang,
                                  # turunkan kalau berita masih lolos.
# ========================

# Kamus normalisasi: kata gaul/singkatan -> bentuk baku (bisa diedit di kamus_normalisasi.csv)
FILE_KAMUS = "kamus_normalisasi.csv"


def muat_kamus():
    k = pd.read_csv(FILE_KAMUS, encoding="utf-8-sig").dropna()
    return dict(zip(k["slang"].str.lower().str.strip(), k["baku"].str.lower().str.strip()))


SLANG = muat_kamus()
DIGANTI = Counter()     # mencatat kata gaul apa saja yang diganti dan berapa kali

# Kata negasi (tidak, bukan, belum, jangan) sengaja TIDAK dibuang: penting untuk sentimen
STOPWORDS = set("""
yang dan di ke dari ini itu untuk dengan pada adalah juga atau karena tapi
kalau jadi sudah masih aja saja sih dong deh kok lah ya nih tuh si para
dalam oleh saya kamu kita kami mereka dia anda harus lebih sangat banget
semua setiap apa siapa kenapa gimana sama ada akan bisa mau lagi nya
""".split())

# Stemmer bahasa Indonesia (Sastrawi). Kalau belum terpasang, kolom stemming dilewati.
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    STEMMER = StemmerFactory().create_stemmer()
except ImportError:
    STEMMER = None

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")


def bersihkan_teks(t):
    """Case folding, buang link/mention/hashtag/emoji/angka/tanda baca, rapikan kata."""
    t = str(t).replace("\u2028", " ").replace("\u2029", " ")
    t = t.replace("&amp;", " ")
    t = URL_RE.sub(" ", t)                 # link
    t = MENTION_RE.sub(" ", t)             # @mention (anonimisasi)
    t = t.replace("#", " ")                # simbol hashtag (katanya dipertahankan)
    t = t.lower()                          # case folding
    t = re.sub(r"[^a-z\s]", " ", t)        # buang emoji, angka, tanda baca
    t = re.sub(r"(.)\1{2,}", r"\1", t)     # hoaxxxx -> hoax, anjirrr -> anjir
    kata = []
    for k in t.split():
        if k in SLANG:                       # normalisasi kata gaul memakai kamus
            DIGANTI[k] += 1
            kata.extend(SLANG[k].split())
        else:
            kata.append(k)
    return " ".join(kata)


def tanpa_stopword(t):
    return " ".join(k for k in t.split() if k not in STOPWORDS and len(k) > 2)


# Kata yang TIDAK distem karena Sastrawi memotongnya terlalu jauh (setuju -> tuju,
# pemerintah -> perintah) dan itu merusak makna. Tambahkan kata lain di sini kalau perlu.
KECUALI_STEM = {"setuju", "pemerintah", "kebijakan", "pejabat", "berlaku", "komdigi", "menkomdigi", "roblox", "tiktok",
                "youtube", "instagram", "pptunas", "judi", "online", "medsos",
                "penegakan", "pengguna", "terhadap", "melalui", "sebagai", "ketentuan", "kementerian"}


@lru_cache(maxsize=None)
def stem_kata(kata):
    if kata in KECUALI_STEM:
        return kata
    return STEMMER.stem(kata)


def stemming(t):
    """Ubah tiap kata ke kata dasar (misal: pembatasan -> batas)."""
    if STEMMER is None:
        return ""
    return " ".join(stem_kata(k) for k in t.split())


def tokenisasi(t):
    """Pecah teks jadi token (kata per kata)."""
    return str(t.split())


# ---------------------------------------------------------------------------
# FILTER BERITA / HUMAS / NOISE  (penilaian skor)
# skor = poin ciri berita - poin ciri opini. Kalau skor >= AMBANG_BUANG -> dibuang.
# ---------------------------------------------------------------------------

# Bahasa asing yang jelas bukan Indonesia/Inggris (kode bahasa dari kolom lang di CSV tweet-harvest)
BAHASA_ASING = {"es", "pt", "fr", "de", "it", "nl", "ca", "gl", "eu", "ja", "ko", "zh", "ar", "ru", "tr", "th", "hi", "ms"}

# Cadangan kalau kode bahasa salah: Jepang/Cina, Melayu Malaysia, Spanyol/Galisia
JEPANG = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
MELAYU = re.compile(r"\b(kanak|akaun|kerajaan|baharu|kerana|siasat|rasmi|menyahaktifkan|dakwaan|ehwal|berkuat kuasa)\b", re.I)
KATA_SPANYOL = {"que", "del", "los", "las", "una", "por", "con", "sus", "gobierno", "alcaldesa", "non", "sexa"}

# Tweet harus menyebut istilah inti topik; kalau tidak, skor berita bertambah (bukan langsung dibuang,
# karena balasan opini warga kadang tidak menyebut kata kuncinya)
POLA_RELEVAN = re.compile(
    r"komdigi|kominfo|medsos|media sosial|sosmed|roblox|tunas|igrs|pp 17|batas usia|age verification|"
    r"tiktok|youtube|instagram|facebook|akun|gim|game|bocil|16 tahun|usia|umur", re.I)

# Promosi/penipuan yang menyelipkan kata kunci (contoh: kode referral ShopeePay)
SPAM_KATA = re.compile(r"referral|referal|shopeepay|dana kaget|kode promo|link daftar|zonauang")

# Tweet dari media/akun resmi biasanya diawali pola ini (dicek tanpa membedakan huruf besar/kecil)
POLA_RESMI = re.compile(
    r"^(menteri komunikasi|menteri komdigi|menkomdigi|kemkomdigi|kementerian komunikasi|"
    r"wamen|wakil menteri|breaking|jakarta\s*[-–]|\[berita\]|berita\s*:|update\s*:|baca juga|"
    r"antara\s*[-–]|kompas\.com|detik\w*\s*[-–:]|cnn indonesia|cnbc indonesia|liputan6|tempo\.co|kumparan|tribun\w*\s*[-–:])",
    re.I)

# (pola, poin, nama). Poin positif = ciri berita/humas.
CIRI_BERITA = [
    (POLA_RESMI, 4, "diawali pola resmi/berita"),
    (re.compile(r"baca selengkapnya|simak selengkapnya|baca di ?sini|ketahui selengkapnya|selengkapnya:|infografis", re.I),
     4, "tautan berita"),
    (re.compile(r"#(adadikompas|dikbud|diskusiinteraktif|komisianda|sobatdamai|sahabatpmk|infopublik|"
                r"bersamaberantaskejahatan|partaigolkar|golkarpedia|bahlillahadalia|kritistanpamembenci|awani\w*|"
                r"bhdunia|internasional|headline|newss|tandaglobalnews|arixxjelasin|komdigi|menkomdigi|meutyahafid)\b",
                re.I), 4, "tagar media/humas"),
    (re.compile(r"~[A-Z]{2}\b"), 4, "inisial penulis berita"),
    (re.compile(r"^(sobatkom|halo|hallo|selamat pagi|just in)\b|^\[|^#\w+ ", re.I), 3, "pembuka humas"),
    (re.compile(r"kalian harus tahu|menteri terbaik|kinerjanya paling", re.I), 4, "kampanye buzzer"),
    (re.compile(r"\b(menkomdigi|meutya|komdigi|kemkomdigi|kemenkomdigi|kpai|polri|bnpt|menteri\w*)\b.{0,80}"
                r"\b(menegaskan|mengatakan|mengungkapkan|mengapresiasi|menyatakan|mengumumkan|menilai|mencatat|"
                r"menyebut|menyambut|memanggil|menerima|melayangkan|menjatuhkan|"
                r"sebut|ungkap|tegaskan|apresiasi|imbau)\b", re.I),
     3, "kalimat pernyataan resmi"),
    (re.compile(r"peraturan pemerintah (\(pp\) )?nomor 17", re.I), 2, "kutipan nomor regulasi"),
    (re.compile(r"^(pemerintah|komdigi|kemkomdigi|kpai|polri|kementerian|menteri|dpr|gubernur|bnpt|meta|google|"
                r"tiktok|youtube|roblox)\b", re.I), 2, "diawali nama lembaga/platform"),
    (re.compile(r"\b\d{1,2} (januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember) 20\d\d"
                r"|\b\d[\d.,]* ?(juta|ribu|persen)\b|\d ?%", re.I), 2, "angka/tanggal resmi"),
]

# (pola, poin per kemunculan, batas kemunculan, nama). Mengurangi skor = ciri opini warga.
CIRI_OPINI = [
    (re.compile(r"\b(saya|aku|gue|gw|gua|lo|lu|kamu|anakku|aq)\b", re.I), 2, 1, "kata ganti orang"),
    (re.compile(r"\b(gak|ga|nggak|ngga|enggak|banget|bgt|sih|dong|deh|kok|lah|yg|tdk|udah|aja|emang|bocil|nih|doang|"
                r"mah|malah|ngapain|gimana|gmn|kek|kayak|bre|hadeh|nongol)\b", re.I), 1, 3, "gaya santai"),
    (re.compile(r"\b(setuju|menolak|tolak|ngawur|lucu|tolol|percuma|sia-sia|lebay|berlebihan|hapuskan|bubarkan|"
                r"batalkan|vpn|ktp|selfie|privasi|lacak|kecewa|khawatir|mending|harusnya|seharusnya|"
                r"menurut saya|menurutku|aneh|gila)\b", re.I), 2, 2, "kata opini"),
    (re.compile(r"[\U0001F600-\U0001F64F\U0001F923]"), 1, 1, "emoji wajah ekspresif"),
]


def gaya_judul(t):
    """Judul berita: awal tiap kata kapital (teks CAPS teriak bukan judul)."""
    kata = re.findall(r"[A-Za-z]+", t)
    if len(kata) < 6:
        return False
    huruf = [c for c in t if c.isalpha()]
    kapital_semua = sum(c.isupper() for c in huruf) / max(len(huruf), 1) > 0.6
    awal_kapital = sum(k[0].isupper() for k in kata) / len(kata)
    return awal_kapital >= 0.6 and not kapital_semua


def alasan_berita(teks_asli, lang):
    """Kembalikan alasan (berisi skor) kalau tweet kemungkinan berita/humas/noise, atau teks kosong kalau opini."""
    t = URL_RE.sub(" ", str(teks_asli)).strip()
    l = str(lang).lower()
    if l in BAHASA_ASING:
        return "bahasa asing (bukan Indonesia/Inggris)"
    if BUANG_BAHASA_INGGRIS and l == "en":
        return "bahasa Inggris"
    if (JEPANG.search(t) or MELAYU.search(t)
            or sum(k in KATA_SPANYOL for k in re.findall(r"[a-záéíóúñ]+", t.lower())) >= 3):
        return "bahasa asing (bukan Indonesia/Inggris)"

    skor, alasan = 0, []
    for pola, poin, nama in CIRI_BERITA:
        if pola.search(t):
            skor += poin
            alasan.append(f"+{poin} {nama}")
    if gaya_judul(t):
        skor += 4
        alasan.append("+4 gaya judul (awal tiap kata kapital)")
    if len(re.findall(r"#\w+", t)) >= 3:
        skor += 2
        alasan.append("+2 banyak tagar")
    if not POLA_RELEVAN.search(t):
        skor += 3
        alasan.append("+3 tidak menyebut topik")
    for pola, poin, batas, nama in CIRI_OPINI:
        m = min(len(pola.findall(t)), batas)
        if m:
            skor -= poin * m
            alasan.append(f"-{poin * m} {nama}")

    # Kalimat panjang yang formal dan tanpa satu pun ciri opini kemungkinan besar humas/berita
    if skor >= 0 and len(t.split()) >= 15:
        skor += 2
        alasan.append("+2 formal tanpa ciri opini")

    if skor >= AMBANG_BUANG:
        return f"skor {skor}: " + "; ".join(alasan)
    return ""


def apakah_spam(teks_mentah, teks_bersih):
    """Spam: terlalu banyak hashtag, atau kata yang sama diulang-ulang."""
    n_hashtag = len(re.findall(r"#\w+", str(teks_mentah)))
    kata = teks_bersih.split()
    rasio_unik = len(set(kata)) / len(kata) if kata else 1
    return n_hashtag >= 5 or (len(kata) >= 6 and rasio_unik < 0.4) or bool(SPAM_KATA.search(teks_bersih))


def langkah(nama, sebelum, sesudah):
    print(f"  {nama:40s} {sebelum:5d} -> {sesudah:5d}  (dibuang {sebelum - sesudah})")


def bersihkan_tweet():
    print("=" * 60)
    print("A. PEMBERSIHAN DATA TWEET")
    print("=" * 60)
    files = sorted(glob.glob(os.path.join(FOLDER_TWEET, POLA_FILE)))
    if not files:
        raise SystemExit(f"Tidak ada file {POLA_FILE} di folder '{FOLDER_TWEET}'.")
    df = pd.concat([pd.read_csv(f, encoding="utf-8") for f in files], ignore_index=True)
    print(f"  File digabung: {len(files)} | total baris awal: {len(df)}\n")

    # Hanya kolom yang dibutuhkan (username dan identitas lain tidak dibawa)
    kolom = [k for k in ("id_str", "created_at", "favorite_count", "full_text", "lang") if k in df.columns]
    df = df[kolom].copy()

    n = len(df)
    df = df.dropna(subset=["full_text"])
    langkah("1. Buang baris kosong", n, len(df)); n = len(df)

    kunci = "id_str" if "id_str" in df.columns else "full_text"
    df = df.drop_duplicates(subset=kunci)
    langkah("2. Buang duplikat (id tweet sama)", n, len(df)); n = len(df)

    df["tanggal"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["tanggal"])
    df = df[df["tanggal"] >= pd.to_datetime(TANGGAL_MULAI)]
    langkah(f"3. Filter tanggal >= {TANGGAL_MULAI}", n, len(df)); n = len(df)

    df["teks_asli"] = (df["full_text"].astype(str).str.replace(MENTION_RE, " ", regex=True)   # anonim: buang @mention
                          .str.replace(r"\s+", " ", regex=True).str.strip())

    # Tweet berita/humas/noise dipisahkan: yang dianalisis opini warga (berita hanya pembanding)
    lang = df["lang"] if "lang" in df.columns else pd.Series("", index=df.index)
    df["alasan_buang"] = [alasan_berita(t, l) for t, l in zip(df["teks_asli"], lang)]
    # Yang dibuang hanya bahasa asing dan tweet di luar topik. Berita/humas DIPERTAHANKAN dan diberi label.
    asing = df["alasan_buang"].str.startswith("bahasa")
    luar_topik = df["alasan_buang"].str.contains("tidak menyebut topik") & ~asing
    dibuang = df[asing | luar_topik]
    os.makedirs(FOLDER_HASIL, exist_ok=True)
    dibuang[["tanggal", "alasan_buang", "teks_asli"]].to_csv(
        os.path.join(FOLDER_HASIL, "dibuang_berita.csv"), index=False, sep=";", encoding="utf-8-sig")
    df = df[~(asing | luar_topik)].copy()
    df["jenis"] = ["berita_humas" if a else "opini" for a in df["alasan_buang"]]
    langkah("4. Buang bahasa asing/di luar topik", n, len(df)); n = len(df)
    print(f"       - dilabeli opini: {(df['jenis'] == 'opini').sum()} | berita/humas: {(df['jenis'] == 'berita_humas').sum()}"
          " (keduanya dipakai, dipisah lewat kolom jenis)")
    sinyal = (dibuang["alasan_buang"].str.replace(r"^skor -?\d+: ", "", regex=True)
              .str.replace(r"[+-]\d+ ", "", regex=True).str.split("; ").explode().value_counts())
    for alasan, jml in sinyal.head(8).items():
        print(f"       - {alasan}: {jml}")

    df["teks_bersih"] = df["full_text"].apply(bersihkan_teks)
    df = df[df["teks_bersih"].str.split().str.len() >= 3]
    langkah("5. Buang teks < 3 kata setelah dibersihkan", n, len(df)); n = len(df)

    df = df.drop_duplicates(subset="teks_bersih")
    langkah("6. Buang duplikat isi (retweet/copy-paste)", n, len(df)); n = len(df)

    # Template yang hanya beda beberapa kata di akhir: 8 kata pertama sama dianggap duplikat
    awal = df["teks_bersih"].str.split().str[:8].str.join(" ")
    df = df[~awal.duplicated()]
    langkah("7. Buang duplikat template (8 kata awal)", n, len(df)); n = len(df)

    spam = df.apply(lambda r: apakah_spam(r["full_text"], r["teks_bersih"]), axis=1)
    df = df[~spam]
    langkah("8. Buang tweet spam/promosi", n, len(df))

    df["teks_tanpa_stopword"] = df["teks_bersih"].apply(tanpa_stopword)
    df["teks_stem"] = df["teks_tanpa_stopword"].apply(stemming)
    df["token"] = (df["teks_stem"] if STEMMER else df["teks_tanpa_stopword"]).apply(tokenisasi)
    df["jumlah_token"] = (df["teks_stem"] if STEMMER else df["teks_tanpa_stopword"]).str.split().str.len()
    df = df.sort_values("tanggal").reset_index(drop=True)

    keluar = ["tanggal", "favorite_count", "jenis", "teks_asli", "teks_bersih",
              "teks_tanpa_stopword", "teks_stem", "token", "jumlah_token", "alasan_buang"]
    keluar = [k for k in keluar if k in df.columns]
    os.makedirs(FOLDER_HASIL, exist_ok=True)
    df[keluar].to_csv(os.path.join(FOLDER_HASIL, "tweet_cleaned.csv"),
                      index=False, sep=";", encoding="utf-8-sig")

    print(f"\n  Data tweet bersih: {len(df)} baris -> {FOLDER_HASIL}/tweet_cleaned.csv")
    print(f"  Tweet yang dibuang disimpan di {FOLDER_HASIL}/dibuang_berita.csv (cek isinya, ada kolom skor dan alasan!)")
    for _, r in dibuang.head(3).iterrows():
        print(f"   DIBUANG ({r['alasan_buang'][:60]}): {r['teks_asli'][:90]}")
    print(f"\n  Kamus normalisasi dipakai: {len(SLANG)} pasangan ({FILE_KAMUS})")
    print("  Kata gaul yang paling sering diganti:")
    for k, n in DIGANTI.most_common(10):
        print(f"   {k:10s} -> {SLANG[k]:15s} ({n}x)")
    print("\n  Contoh tiap tahap:")
    for _, r in df.sample(min(3, len(df)), random_state=1).iterrows():
        print(f"   ASLI      : {r['teks_asli'][:100]}")
        print(f"   BERSIH    : {r['teks_bersih'][:100]}")
        print(f"   STOPWORD  : {r['teks_tanpa_stopword'][:100]}")
        if STEMMER:
            print(f"   STEMMING  : {r['teks_stem'][:100]}")
        print(f"   TOKEN     : {r['token'][:100]}\n")
    if STEMMER is None:
        print("  PERINGATAN: PySastrawi belum terpasang, stemming dilewati.")
        print("  Jalankan: pip install PySastrawi\n")
    print(f"  Rata-rata token per tweet: {df['jumlah_token'].mean():.1f}")
    return df


def bersihkan_berita():
    print("=" * 60)
    print("B. PEMBERSIHAN DATA BERITA")
    print("=" * 60)
    if not os.path.exists(FILE_BERITA):
        print(f"  File {FILE_BERITA} belum ada. Jalankan scrape_berita.py dulu.")
        return None
    df = pd.read_csv(FILE_BERITA, sep=";", encoding="utf-8-sig")
    print(f"  Baris awal: {len(df)}\n")

    n = len(df)
    df = df.dropna(subset=["isi"])
    langkah("1. Buang artikel tanpa isi", n, len(df)); n = len(df)

    df = df.drop_duplicates(subset="url")
    langkah("2. Buang duplikat (url sama)", n, len(df)); n = len(df)

    df = df.drop_duplicates(subset="judul")
    langkah("3. Buang duplikat (judul sama)", n, len(df)); n = len(df)

    df["teks_bersih"] = (df["judul"].fillna("") + " " + df["isi"]).apply(bersihkan_teks)
    df = df[df["teks_bersih"].str.split().str.len() >= 50]
    langkah("4. Buang artikel < 50 kata", n, len(df))

    df["teks_tanpa_stopword"] = df["teks_bersih"].apply(tanpa_stopword)
    df["teks_stem"] = df["teks_tanpa_stopword"].apply(stemming)
    df = df.reset_index(drop=True)

    keluar = [k for k in ("sumber", "judul", "tanggal", "url", "teks_bersih", "teks_tanpa_stopword", "teks_stem")
              if k in df.columns]
    df[keluar].to_csv(os.path.join(FOLDER_HASIL, "berita_cleaned.csv"),
                      index=False, sep=";", encoding="utf-8-sig")
    print(f"\n  Data berita bersih: {len(df)} artikel -> {FOLDER_HASIL}/berita_cleaned.csv")
    return df


def main():
    bersihkan_tweet()
    print()
    bersihkan_berita()
    print("\nSelesai.")


if __name__ == "__main__":
    main()