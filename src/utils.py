from pathlib import Path

import pandas as pd


LABEL_TO_TEXT = {
    0: "negatif",
    1: "netral",
    2: "positif",
}

TEXT_TO_LABEL = {
    "negatif": 0,
    "netral": 1,
    "positif": 2,
}


def ensure_directory(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_dataset(path="data/dataset.csv"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}. "
            "Letakkan file dataset hasil notebook ke folder data/ dengan nama dataset.csv."
        )

    return pd.read_csv(path)


def standardize_dataframe(df):
    """
    Merapikan nama kolom agar dashboard bisa membaca dataset dari beberapa versi.
    Versi yang paling direkomendasikan:
    Review, text_stemming, Label, Sentimen
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    rename_map = {}

    for column in df.columns:
        lower_column = column.lower()

        if lower_column in ["text", "comment", "komentar", "ulasan", "review"]:
            rename_map[column] = "Review"

        if lower_column in [
            "processed_text",
            "clean_text",
            "stemming",
            "text_stemming",
            "hasil_preprocessing",
        ]:
            rename_map[column] = "text_stemming"

        if lower_column in ["sentiment", "sentimen", "label_sentimen"]:
            rename_map[column] = "Sentimen"

        if lower_column in ["label", "label_angka", "target"]:
            rename_map[column] = "Label"

    df = df.rename(columns=rename_map)

    if "Sentimen" in df.columns:
        df["Sentimen"] = df["Sentimen"].astype(str).str.lower().str.strip()

    if "Label" not in df.columns and "Sentimen" in df.columns:
        df["Label"] = df["Sentimen"].map(TEXT_TO_LABEL)

    if "Sentimen" not in df.columns and "Label" in df.columns:
        df["Sentimen"] = df["Label"].map(LABEL_TO_TEXT)

    return df


def has_required_training_columns(df):
    return "text_stemming" in df.columns and "Label" in df.columns


def get_text_column_for_preview(df):
    for column in ["Review", "text", "comment", "komentar"]:
        if column in df.columns:
            return column
    return df.columns[0] if len(df.columns) > 0 else None


def get_dataset_summary(df):
    summary = {
        "total_data": len(df),
        "total_columns": len(df.columns),
        "positive": 0,
        "negative": 0,
        "neutral": 0,
    }

    if "Sentimen" in df.columns:
        counts = df["Sentimen"].value_counts()
        summary["positive"] = int(counts.get("positif", 0))
        summary["negative"] = int(counts.get("negatif", 0))
        summary["neutral"] = int(counts.get("netral", 0))

    return summary


def format_percentage(value):
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


def create_readable_report_df(report_dict):
    """
    Mengubah classification_report output_dict menjadi dataframe yang enak dibaca.
    """
    rows = []
    for label, metrics in report_dict.items():
        if isinstance(metrics, dict):
            rows.append(
                {
                    "Label": label,
                    "Precision": metrics.get("precision", 0),
                    "Recall": metrics.get("recall", 0),
                    "F1-Score": metrics.get("f1-score", 0),
                    "Support": metrics.get("support", 0),
                }
            )

    return pd.DataFrame(rows)
