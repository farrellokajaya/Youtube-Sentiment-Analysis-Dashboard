from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

from src.preprocessing import preprocess_text


LABEL_MAPPING = {
    0: "negatif",
    1: "netral",
    2: "positif",
}

REVERSE_LABEL_MAPPING = {
    "negatif": 0,
    "netral": 1,
    "positif": 2,
}


def get_text_column(df):
    """Menentukan kolom teks hasil preprocessing."""
    candidates = ["text_stemming", "text_akhir", "clean_text", "processed_text"]
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        "Kolom teks preprocessing tidak ditemukan. "
        "Pastikan dataset memiliki kolom text_stemming atau text_akhir."
    )


def get_label_column(df):
    """Menentukan kolom label numerik."""
    if "Label" in df.columns:
        return "Label"

    if "label" in df.columns:
        return "label"

    raise ValueError(
        "Kolom label tidak ditemukan. Pastikan dataset memiliki kolom Label."
    )


def prepare_dataset_for_training(df):
    """Menyiapkan X dan y untuk training model."""
    text_column = get_text_column(df)
    label_column = get_label_column(df)

    data = df[[text_column, label_column]].copy()
    data = data.dropna()
    data[text_column] = data[text_column].astype(str)
    data = data[data[text_column].str.strip() != ""]
    data[label_column] = data[label_column].astype(int)

    X = data[text_column]
    y = data[label_column]

    return X, y


def _build_model(model_type):
    if model_type == "svm":
        return SVC(kernel="linear", random_state=42)

    if model_type == "naive_bayes":
        return MultinomialNB()

    raise ValueError("model_type harus bernilai 'svm' atau 'naive_bayes'.")


def _scenario_name(model_type, use_smote):
    if model_type == "svm" and not use_smote:
        return "Linear SVM"
    if model_type == "svm" and use_smote:
        return "Linear SVM + SMOTE"
    if model_type == "naive_bayes" and not use_smote:
        return "Multinomial Naive Bayes"
    return "Multinomial Naive Bayes + SMOTE"


def train_single_scenario(df, model_type="svm", use_smote=False):
    """
    Training satu skenario model.
    Parameter split, TF-IDF, dan model mengikuti notebook asli:
    - test_size = 0.2
    - random_state = 42
    - TF-IDF ngram_range=(1,2)
    - max_features=20000
    """
    X, y = prepare_dataset_for_training(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    if use_smote:
        smote = SMOTE(random_state=42)
        X_train_tfidf, y_train = smote.fit_resample(X_train_tfidf, y_train)

    model = _build_model(model_type)
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    labels = [0, 1, 2]
    target_names = [LABEL_MAPPING[label] for label in labels]

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    report_text = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
    )

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    return {
        "scenario": _scenario_name(model_type, use_smote),
        "model_type": model_type,
        "use_smote": use_smote,
        "model": model,
        "vectorizer": vectorizer,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm,
        "labels": labels,
        "target_names": target_names,
    }


def train_all_scenarios(df):
    """Training seluruh skenario seperti notebook asli."""
    scenarios = [
        {"model_type": "svm", "use_smote": False},
        {"model_type": "svm", "use_smote": True},
        {"model_type": "naive_bayes", "use_smote": False},
        {"model_type": "naive_bayes", "use_smote": True},
    ]

    results = []
    for scenario in scenarios:
        results.append(train_single_scenario(df, **scenario))

    results_df = pd.DataFrame(
        [
            {
                "Model": result["scenario"],
                "Accuracy": result["accuracy"],
                "Precision": result["precision"],
                "Recall": result["recall"],
                "F1-Score": result["f1_score"],
            }
            for result in results
        ]
    )

    best_result = max(results, key=lambda item: item["accuracy"])

    return {
        "results": results,
        "results_df": results_df,
        "best_result": best_result,
    }


def save_model_package(model_package, path="models/sentiment_model.pkl"):
    """Menyimpan model terbaik beserta hasil evaluasi."""
    path = Path(path)

    # Safety: jika folder models pernah terbuat sebagai file, hapus lalu buat folder.
    if path.parent.exists() and not path.parent.is_dir():
        path.parent.unlink()

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_package, path)


def load_model_package(path="models/sentiment_model.pkl"):
    """Memuat model yang sudah disimpan."""
    path = Path(path)

    if path.parent.exists() and not path.parent.is_dir():
        path.parent.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        return None

    if not path.exists() or path.is_dir():
        return None

    return joblib.load(path)


def train_and_save_best_model(df, path="models/sentiment_model.pkl"):
    """Training semua skenario, memilih model terbaik, lalu menyimpannya."""
    model_package = train_all_scenarios(df)
    save_model_package(model_package, path)
    return model_package


def _softmax(values):
    values = np.array(values, dtype=float)
    values = values - np.max(values)
    exp_values = np.exp(values)
    total = np.sum(exp_values)
    if total == 0:
        return exp_values
    return exp_values / total


def predict_sentiment(text, model_package, slangwords=None):
    """
    Prediksi sentimen untuk teks baru.
    Confidence score:
    - Jika model mendukung predict_proba, gunakan probabilitas model.
    - Jika tidak, gunakan pendekatan dari decision_function.
    """
    if not text or not text.strip():
        raise ValueError("Teks tidak boleh kosong.")

    best_result = model_package["best_result"]
    model = best_result["model"]
    vectorizer = best_result["vectorizer"]

    processed_text = preprocess_text(text, slangwords=slangwords, use_stemming=True)
    text_vector = vectorizer.transform([processed_text])

    prediction_label = int(model.predict(text_vector)[0])
    prediction_text = LABEL_MAPPING.get(prediction_label, str(prediction_label))

    confidence = None
    confidence_note = "Confidence tidak tersedia untuk model ini."

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(text_vector)[0]
        confidence = float(np.max(probabilities))
        confidence_note = "Confidence berdasarkan probabilitas model."
    elif hasattr(model, "decision_function"):
        decision_scores = model.decision_function(text_vector)
        if decision_scores.ndim == 2:
            scores = decision_scores[0]
            probabilities = _softmax(scores)
            confidence = float(np.max(probabilities))
            confidence_note = (
                "Confidence berupa estimasi dari decision score SVM, "
                "bukan probabilitas asli."
            )

    return {
        "original_text": text,
        "processed_text": processed_text,
        "prediction_label": prediction_label,
        "prediction_text": prediction_text,
        "confidence": confidence,
        "confidence_note": confidence_note,
    }
