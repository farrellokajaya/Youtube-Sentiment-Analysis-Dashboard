# YouTube Comment Sentiment Analysis Dashboard

Dashboard interaktif untuk menganalisis sentimen komentar YouTube menggunakan Python dan Streamlit.

## Fitur

- Overview dataset dan ringkasan sentimen
- Preview dataset dengan filter sentimen
- Visualisasi distribusi sentimen
- Contoh alur text preprocessing
- WordCloud dan top words
- Evaluasi model machine learning
- Confusion matrix dan classification report
- Prediksi sentimen dari teks baru

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Plotly
- Matplotlib
- WordCloud
- Sastrawi
- Joblib
- Docker

## Struktur Project

```text
Youtube Sentiment Analysis Dashboard/
├── app.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── README.md
├── data/
│   └── dataset.csv
├── models/
│   └── sentiment_model.pkl
├── notebooks/
│   └── original_analysis.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── visualization.py
│   └── utils.py
└── assets/
    └── images/
```

## Dataset

Dataset utama berada di:

```text
data/dataset.csv
```

Kolom utama:

| Kolom | Keterangan |
|---|---|
| `Review` | Komentar asli |
| `text_stemming` | Teks setelah preprocessing |
| `Label` | Label numerik |
| `Sentimen` | Label sentimen |

Mapping label:

| Label | Sentimen |
|---|---|
| 0 | Negatif |
| 1 | Netral |
| 2 | Positif |

## Model

Skenario model yang digunakan:

- Linear SVM
- Linear SVM + SMOTE
- Multinomial Naive Bayes
- Multinomial Naive Bayes + SMOTE

Model terbaik dipilih berdasarkan akurasi tertinggi dari hasil evaluasi.

## Menjalankan dengan Docker

Pastikan Docker Desktop sudah berjalan.

```bash
docker compose up --build
```

Buka dashboard:

```text
http://localhost:8501
```

Menghentikan container:

```bash
docker compose down
```

## Menjalankan tanpa Docker

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Catatan

Jika file `models/sentiment_model.pkl` belum ada, dashboard akan membuat model dari dataset ketika aplikasi dijalankan.
