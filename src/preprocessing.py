import re
import string
from functools import lru_cache
from pathlib import Path

import pandas as pd

try:
    import nltk
    from nltk.corpus import stopwords
except Exception:
    nltk = None
    stopwords = None

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
except Exception:
    StemmerFactory = None


CUSTOM_STOPWORDS = {
    "iya", "yaa", "gak", "nya", "na", "sih", "ku", "di", "ga",
    "ya", "gaa", "loh", "kah", "woi", "woii", "woy"
}


@lru_cache(maxsize=1)
def get_stemmer():
    """Membuat stemmer satu kali agar proses preprocessing lebih cepat."""
    if StemmerFactory is None:
        return None
    factory = StemmerFactory()
    return factory.create_stemmer()


@lru_cache(maxsize=1)
def get_stopwords():
    """Mengambil stopwords Indonesia + Inggris seperti notebook asli."""
    if stopwords is None:
        return CUSTOM_STOPWORDS

    try:
        id_stopwords = set(stopwords.words("indonesian"))
        en_stopwords = set(stopwords.words("english"))
    except LookupError:
        if nltk is not None:
            nltk.download("stopwords", quiet=True)
        id_stopwords = set(stopwords.words("indonesian"))
        en_stopwords = set(stopwords.words("english"))

    return id_stopwords.union(en_stopwords).union(CUSTOM_STOPWORDS)


def load_slangwords(path="data/kamuskatabaku.xlsx"):
    """
    Memuat kamus kata tidak baku -> kata baku.
    File ini opsional. Jika tidak ada, proses normalisasi tetap berjalan tanpa kamus.
    Format yang didukung:
    - Excel dengan kolom: tidak_baku, kata_baku
    - CSV dengan kolom: tidak_baku, kata_baku
    """
    path = Path(path)

    if not path.exists():
        return {}

    if path.suffix.lower() in [".xlsx", ".xls"]:
        df_kamus = pd.read_excel(path)
    else:
        df_kamus = pd.read_csv(path)

    df_kamus.columns = df_kamus.columns.str.lower().str.strip()

    required_columns = {"tidak_baku", "kata_baku"}
    if not required_columns.issubset(set(df_kamus.columns)):
        return {}

    df_kamus = df_kamus.dropna(subset=["tidak_baku", "kata_baku"])

    return dict(
        zip(
            df_kamus["tidak_baku"].astype(str).str.lower(),
            df_kamus["kata_baku"].astype(str).str.lower(),
        )
    )


def cleaning_text(text):
    """Membersihkan mention, hashtag, URL, angka, tanda baca, dan baris baru."""
    if text is None or not isinstance(text, str):
        return ""

    text = re.sub(r"@[A-Za-z0-9_]+", "", text)
    text = re.sub(r"#[A-Za-z0-9_]+", "", text)
    text = re.sub(r"RT[\s]", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[0-9]+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = text.replace("\n", " ")
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text


def casefolding_text(text):
    """Mengubah teks menjadi huruf kecil."""
    return text.lower() if isinstance(text, str) else ""


def fix_slangwords(text, slangwords=None):
    """Mengubah kata tidak baku menjadi kata baku jika kamus tersedia."""
    if not isinstance(text, str):
        return ""

    slangwords = slangwords or {}
    words = text.split()
    fixed_words = [
        slangwords[word.lower()] if word.lower() in slangwords else word
        for word in words
    ]

    return " ".join(fixed_words)


def tokenizing_text(text):
    """Memecah teks menjadi list kata."""
    return text.split() if isinstance(text, str) else []


def filtering_text(tokens):
    """Menghapus stopwords dari list token."""
    if not isinstance(tokens, list):
        return []

    stopword_set = get_stopwords()
    return [token for token in tokens if token not in stopword_set]


def to_sentence(tokens):
    """Mengubah list token menjadi kalimat kembali."""
    if not isinstance(tokens, list):
        return ""
    return " ".join(tokens)


def stemming_text(text):
    """Melakukan stemming bahasa Indonesia dengan Sastrawi."""
    if not isinstance(text, str):
        return ""

    stemmer = get_stemmer()
    if stemmer is None:
        return text

    words = text.split()
    stemmed_words = [stemmer.stem(word) for word in words]

    return " ".join(stemmed_words)


def preprocessing_steps(text, slangwords=None, use_stemming=True):
    """
    Menghasilkan output tiap tahap preprocessing.
    Cocok untuk ditampilkan pada dashboard agar alurnya mudah dipahami.
    """
    clean = cleaning_text(text)
    casefolded = casefolding_text(clean)
    normalized = fix_slangwords(casefolded, slangwords)
    tokenized = tokenizing_text(normalized)
    filtered = filtering_text(tokenized)
    final_text = to_sentence(filtered)
    stemmed = stemming_text(final_text) if use_stemming else final_text

    return {
        "Teks Asli": text,
        "Cleaning": clean,
        "Case Folding": casefolded,
        "Normalisasi Kata": normalized,
        "Tokenizing": tokenized,
        "Stopword Removal": filtered,
        "Teks Akhir": final_text,
        "Stemming": stemmed,
    }


def preprocess_text(text, slangwords=None, use_stemming=True):
    """Pipeline preprocessing untuk satu teks."""
    steps = preprocessing_steps(text, slangwords=slangwords, use_stemming=use_stemming)
    return steps["Stemming"] if use_stemming else steps["Teks Akhir"]


def apply_preprocessing_to_dataframe(
    df,
    text_column="Review",
    slangwords=None,
    use_stemming=True,
):
    """
    Menambahkan kolom hasil preprocessing ke dataframe.
    Struktur kolom mengikuti notebook asli.
    """
    df = df.copy()

    df["text_clean"] = df[text_column].apply(cleaning_text)
    df["text_casefoldingText"] = df["text_clean"].apply(casefolding_text)
    df["text_slangwords"] = df["text_casefoldingText"].apply(
        lambda text: fix_slangwords(text, slangwords)
    )
    df["text_tokenizingText"] = df["text_slangwords"].apply(tokenizing_text)
    df["text_stopword"] = df["text_tokenizingText"].apply(filtering_text)
    df["text_akhir"] = df["text_stopword"].apply(to_sentence)

    if use_stemming:
        df["text_stemming"] = df["text_akhir"].apply(stemming_text)
    else:
        df["text_stemming"] = df["text_akhir"]

    df = df.dropna(subset=["text_stemming"])
    df = df[df["text_stemming"].astype(str).str.strip() != ""]

    return df
