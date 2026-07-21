# YouTube Comment Sentiment Analysis Dashboard

An interactive machine-learning dashboard for exploring and classifying Indonesian YouTube comments into negative, neutral, and positive sentiment.

The project combines text preprocessing, lexicon-based labeling, TF-IDF feature extraction, class balancing, model evaluation, and interactive data visualization.

## Overview

This project analyzes public comments from the YouTube trailer **“Merah Putih One For All.”**

The analysis covers comments collected between 3 August and 12 September 2025. The Streamlit dashboard makes the research results easier to explore through dataset summaries, sentiment visualizations, model comparisons, and new-text predictions.

## Dataset Summary

The final dataset contains **24,514 comments**:

| Sentiment | Comments |
|---|---:|
| Negative | 15,963 |
| Neutral | 5,177 |
| Positive | 3,374 |
| **Total** | **24,514** |

The dataset contains the following primary columns:

| Column | Description |
|---|---|
| `Review` | Original YouTube comment |
| `text_stemming` | Preprocessed and stemmed text |
| `Label` | Numeric sentiment label |
| `Sentimen` | Readable sentiment category |

Label mapping:

| Label | Sentiment |
|---:|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

## Key Features

### Dataset Exploration

- Dataset overview and summary metrics
- Sentiment-based dataset filtering
- Dataset preview
- Sentiment distribution charts
- Interactive Plotly visualizations

### Text Analysis

- Text-cleaning workflow
- Case folding
- Tokenization
- Slang-word normalization
- Stop-word handling
- Indonesian stemming with Sastrawi
- Word clouds
- Most-frequent-word analysis

### Machine Learning

- TF-IDF feature extraction
- Multinomial Naive Bayes
- Linear Support Vector Machine
- SMOTE class balancing
- Model comparison
- Confusion matrices
- Classification reports
- Prediction for newly entered text

## Model Scenarios

The project evaluates four scenarios:

1. Multinomial Naive Bayes
2. Multinomial Naive Bayes with SMOTE
3. Linear SVM
4. Linear SVM with SMOTE

The strongest experiment achieved approximately **90.63% accuracy using Linear SVM**.

Accuracy is presented together with confusion matrices and classification reports so that class-level performance can also be reviewed.

## Analysis Workflow

```text
YouTube comments
       ↓
Text cleaning and normalization
       ↓
Lexicon-based sentiment labeling
       ↓
TF-IDF feature extraction
       ↓
Model training with optional SMOTE
       ↓
Evaluation and model comparison
       ↓
Interactive Streamlit dashboard
```

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- scikit-learn
- imbalanced-learn
- Plotly
- Matplotlib
- Seaborn
- WordCloud
- Sastrawi
- NLTK
- Joblib
- Docker

## Project Structure

```text
Youtube-Sentiment-Analysis-Dashboard/
├── app.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── assets/
│   └── style.css
├── data/
│   ├── dataset.csv
│   └── kamuskatabaku.xlsx
├── models/
│   └── sentiment_model.pkl
├── notebooks/
│   └── original_analysis.ipynb
└── src/
    ├── preprocessing.py
    ├── model.py
    ├── visualization.py
    └── utils.py
```

## Getting Started

### Option 1 — Docker

Make sure Docker Desktop is running:

```bash
docker compose up --build
```

Open:

```text
http://localhost:8501
```

Stop the application:

```bash
docker compose down
```

### Option 2 — Local Python Environment

Clone the repository:

```bash
git clone https://github.com/farrellokajaya/Youtube-Sentiment-Analysis-Dashboard.git
cd Youtube-Sentiment-Analysis-Dashboard
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start Streamlit:

```bash
streamlit run app.py
```

## Model Loading

The dashboard first attempts to load:

```text
models/sentiment_model.pkl
```

If the model package is unavailable but the required dataset columns exist, the application can retrain the available model scenarios and save the selected model.

Training time depends on the machine and dataset size.

## Research Limitations

- Sentiment labels are generated using a lexicon-based approach
- Informal language, sarcasm, irony, and context may be misclassified
- The dataset represents one YouTube discussion topic and time period
- Class distribution is imbalanced
- Model performance should not automatically be generalized to unrelated topics
- Predictions are intended for research and demonstration purposes

## Project Status

The dashboard, data exploration, model evaluation, and text-prediction workflows are complete. Future improvements may include transformer-based models, manual label validation, automated tests, and public cloud deployment.

## Author

**Farrel Lokajaya**

- [Portofolio](https://farrel-portofolio-liard.vercel.app/)
- [LinkedIn](https://www.linkedin.com/in/farrel-lokajaya-a25944203/)
- [GitHub](https://github.com/farrellokajaya)
