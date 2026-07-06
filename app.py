from pathlib import Path

import pandas as pd
import streamlit as st

from src.model import (
    load_model_package,
    predict_sentiment,
    train_and_save_best_model,
)
from src.preprocessing import (
    apply_preprocessing_to_dataframe,
    load_slangwords,
    preprocessing_steps,
)
from src.utils import (
    create_readable_report_df,
    format_percentage,
    get_dataset_summary,
    has_required_training_columns,
    load_dataset,
    standardize_dataframe,
)
from src.visualization import (
    confusion_matrix_chart,
    generate_wordcloud_figure,
    get_sentiment_counts,
    get_text_for_wordcloud,
    model_comparison_chart,
    sentiment_bar_chart,
    sentiment_pie_chart,
    top_words_chart,
    top_words_dataframe,
)


st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    layout="wide",
)


DATA_PATH = Path("data/dataset.csv")
MODEL_PATH = Path("models/sentiment_model.pkl")
SLANG_PATH = Path("data/kamuskatabaku.xlsx")
CSS_PATH = Path("assets/style.css")


def inject_custom_css():
    if CSS_PATH.exists():
        with open(CSS_PATH, "r", encoding="utf-8") as css_file:
            st.markdown(
                f"<style>{css_file.read()}</style>",
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
            <style>
            .main {
                background-color: #fafafa;
            }

            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
                max-width: 1200px;
            }

            section[data-testid="stSidebar"] {
                background-color: #ffffff;
                border-right: 1px solid #e5e7eb;
            }

            section[data-testid="stSidebar"] * {
                color: #111827 !important;
            }

            h1, h2, h3 {
                color: #111827;
                letter-spacing: -0.02em;
            }

            .small-muted {
                color: #6b7280 !important;
                font-size: 0.95rem;
            }

            .insight-box {
                background: #ffffff;
                border-left: 4px solid #2563eb;
                border-radius: 12px;
                padding: 18px 20px;
                border-top: 1px solid #e5e7eb;
                border-right: 1px solid #e5e7eb;
                border-bottom: 1px solid #e5e7eb;
            }

            div[data-baseweb="select"] > div {
                background-color: #ffffff !important;
                color: #111827 !important;
                border: 1px solid #d1d5db !important;
                border-radius: 10px !important;
            }

            div[data-baseweb="select"] span {
                color: #111827 !important;
            }

            div[data-baseweb="popover"],
            ul[role="listbox"],
            div[role="listbox"] {
                background-color: #ffffff !important;
                color: #111827 !important;
            }

            li[role="option"],
            div[role="option"] {
                background-color: #ffffff !important;
                color: #111827 !important;
            }

            li[role="option"]:hover,
            div[role="option"]:hover {
                background-color: #f3f4f6 !important;
                color: #111827 !important;
            }

            textarea, input {
                background-color: #ffffff !important;
                color: #111827 !important;
                border-color: #d1d5db !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


@st.cache_data(show_spinner=False)
def load_dashboard_data():
    df = load_dataset(DATA_PATH)
    df = standardize_dataframe(df)
    return df


@st.cache_data(show_spinner=False)
def load_cached_slangwords():
    return load_slangwords(SLANG_PATH)


@st.cache_resource(show_spinner=False)
def load_or_train_model(_df):
    try:
        saved_model = load_model_package(MODEL_PATH)
    except Exception:
        saved_model = None

    if saved_model is not None:
        return saved_model

    if not has_required_training_columns(_df):
        return None

    try:
        return train_and_save_best_model(_df, MODEL_PATH)
    except Exception:
        return None


def page_header(title, subtitle=None):
    st.title(title)

    if subtitle:
        st.markdown(f"<p class='small-muted'>{subtitle}</p>", unsafe_allow_html=True)


def show_dataset_missing_message():
    st.error("File `data/dataset.csv` belum ditemukan.")
    st.markdown(
        """
        Letakkan dataset hasil akhir dari notebook ke:

        ```bash
        data/dataset.csv
        ```

        Dataset yang direkomendasikan memiliki kolom:

        ```text
        Review, text_stemming, Label, Sentimen
        ```

        Setelah file ditambahkan, jalankan ulang dashboard.
        """
    )


def get_best_model_info(model_package):
    if not model_package:
        return "Belum tersedia", "Belum tersedia"

    best_result = model_package.get("best_result")

    if not best_result:
        return "Belum tersedia", "Belum tersedia"

    model_name = best_result.get("scenario", "Belum tersedia")
    accuracy = best_result.get("accuracy")

    if accuracy is None:
        accuracy_text = "Belum tersedia"
    else:
        accuracy_text = format_percentage(accuracy)

    return model_name, accuracy_text


def overview_page(df, model_package):
    page_header("Sentiment Analysis Dashboard")

    summary = get_dataset_summary(df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Data", f"{summary['total_data']:,}")
    col2.metric("Negatif", f"{summary['negative']:,}")
    col3.metric("Netral", f"{summary['neutral']:,}")
    col4.metric("Positif", f"{summary['positive']:,}")

    st.divider()

    best_model_name, best_accuracy = get_best_model_info(model_package)

    col_a, col_b = st.columns([1.2, 1])

    with col_a:
        st.subheader("Ringkasan Project")
        st.markdown(
            """
            Project ini bertujuan untuk menganalisis sentimen komentar YouTube
            ke dalam tiga kategori utama: **negatif**, **netral**, dan **positif**.

            Alur project mengikuti notebook asli, mulai dari preprocessing teks,
            labeling berbasis lexicon, TF-IDF, training model machine learning,
            evaluasi model, hingga prediksi teks baru.
            """
        )

    with col_b:
        st.subheader("Model Terbaik")
        st.markdown(
            f"""
            <div class="insight-box">
                <b>Model:</b> {best_model_name}<br>
                <b>Akurasi:</b> {best_accuracy}<br><br>
                Model terbaik dipilih berdasarkan nilai evaluasi tertinggi dari
                skenario model yang tersedia pada project.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if best_model_name == "Belum tersedia":
            st.caption(
                "Jika model belum muncul, buka halaman Model Evaluation terlebih dahulu agar proses training atau model loading berjalan."
            )

    st.divider()

    st.subheader("Distribusi Sentimen")

    if "Sentimen" in df.columns:
        st.plotly_chart(sentiment_bar_chart(df), use_container_width=True)
    else:
        st.info("Kolom `Sentimen` belum tersedia pada dataset.")


def dataset_page(df):
    page_header(
        "Dataset Preview",
        "Melihat struktur dataset, daftar kolom, dan preview data dengan filter sentimen.",
    )

    col1, col2 = st.columns(2)
    col1.metric("Jumlah Baris", f"{df.shape[0]:,}")
    col2.metric("Jumlah Kolom", f"{df.shape[1]:,}")

    st.subheader("Daftar Kolom Dataset")
    st.caption(
        "Bagian ini menampilkan nama kolom, tipe data, jumlah data kosong, dan contoh isi. "
        "Tujuannya agar struktur dataset lebih mudah dipahami sebelum digunakan untuk visualisasi dan training model."
    )

    column_rows = []

    for index, column in enumerate(df.columns, start=1):
        non_empty_values = df[column].dropna().astype(str)
        sample_value = non_empty_values.iloc[0] if not non_empty_values.empty else "-"

        if len(sample_value) > 90:
            sample_value = sample_value[:90] + "..."

        column_rows.append(
            {
                "No": index,
                "Nama Kolom": column,
                "Tipe Data": str(df[column].dtype),
                "Data Kosong": int(df[column].isna().sum()),
                "Contoh Isi": sample_value,
            }
        )

    column_info_df = pd.DataFrame(column_rows)
    st.dataframe(column_info_df, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("Preview Data")

    filtered_df = df.copy()

    if "Sentimen" in df.columns:
        sentiment_values = sorted(df["Sentimen"].dropna().astype(str).unique().tolist())
        sentiment_options = ["Semua"] + sentiment_values

        selected_sentiment = st.selectbox(
            "Filter berdasarkan sentimen",
            sentiment_options,
            index=0,
            key="dataset_sentiment_filter",
            help="Pilih kategori sentimen untuk menampilkan data tertentu saja.",
        )

        if selected_sentiment != "Semua":
            filtered_df = filtered_df[
                filtered_df["Sentimen"].astype(str) == selected_sentiment
            ]
    else:
        st.info("Kolom `Sentimen` belum ditemukan, sehingga filter sentimen tidak ditampilkan.")

    preferred_columns = [
        column
        for column in ["Review", "text_stemming", "Label", "Sentimen"]
        if column in filtered_df.columns
    ]

    st.caption(f"Menampilkan **{len(filtered_df):,}** data setelah filter.")

    if preferred_columns:
        st.dataframe(filtered_df[preferred_columns], use_container_width=True, height=520)
    else:
        st.dataframe(filtered_df, use_container_width=True, height=520)


def visualization_page(df):
    page_header(
        "Sentiment Visualization",
        "Visualisasi distribusi sentimen dalam bentuk bar chart dan pie chart.",
    )

    if "Sentimen" not in df.columns:
        st.warning("Kolom `Sentimen` tidak ditemukan.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(sentiment_bar_chart(df), use_container_width=True)

    with col2:
        st.plotly_chart(sentiment_pie_chart(df), use_container_width=True)

    st.subheader("Interpretasi Singkat")
    counts = get_sentiment_counts(df)

    if not counts.empty:
        dominant_row = counts.sort_values("Jumlah", ascending=False).iloc[0]
        st.markdown(
            f"""
            Sentimen yang paling dominan adalah **{dominant_row['Sentimen']}**
            dengan jumlah **{int(dominant_row['Jumlah']):,} data**.
            Informasi ini membantu memahami kecenderungan opini publik pada dataset.
            """
        )


def preprocessing_page(df, slangwords):
    page_header(
        "Text Preprocessing",
        "Contoh perubahan teks dari komentar asli sampai menjadi teks siap analisis.",
    )

    default_text = "Bikin Bangga Indonesia ✖ Bikin Malu Indonesia ✔"

    if "Review" in df.columns:
        review_values = df["Review"].dropna()
        if len(review_values) > 0:
            default_text = str(review_values.iloc[0])

    text_input = st.text_area(
        "Masukkan teks untuk melihat alur preprocessing",
        value=default_text,
        height=120,
    )

    steps = preprocessing_steps(
        text_input,
        slangwords=slangwords,
        use_stemming=True,
    )

    display_rows = []

    for step_name, result in steps.items():
        display_rows.append(
            {
                "Tahap": step_name,
                "Hasil": str(result),
            }
        )

    st.dataframe(pd.DataFrame(display_rows), use_container_width=True, height=420)

    st.info(
        "Tahap preprocessing mengikuti notebook asli: cleaning, case folding, normalisasi kata, tokenizing, stopword removal, dan stemming."
    )


def wordcloud_page(df):
    page_header(
        "WordCloud & Top Words",
        "Melihat kata yang paling sering muncul pada setiap kategori sentimen.",
    )

    if "text_stemming" not in df.columns:
        st.warning("Kolom `text_stemming` tidak ditemukan.")
        return

    if "Sentimen" not in df.columns:
        st.warning("Kolom `Sentimen` tidak ditemukan.")
        return

    available_sentiments = (
        df["Sentimen"].dropna().astype(str).str.lower().unique().tolist()
    )

    sentiment_options = [
        sentiment
        for sentiment in ["negatif", "netral", "positif"]
        if sentiment in available_sentiments
    ]

    if not sentiment_options:
        st.warning("Kategori sentimen tidak ditemukan pada dataset.")
        return

    selected_sentiment = st.selectbox(
        "Pilih sentimen",
        sentiment_options,
        key="wordcloud_sentiment_filter",
    )

    text = get_text_for_wordcloud(df, sentiment=selected_sentiment)

    if not text.strip():
        st.warning("Tidak ada teks untuk membuat WordCloud.")
        return

    fig = generate_wordcloud_figure(text)

    if fig is not None:
        st.pyplot(fig)

    st.subheader("Top Words")
    top_words = top_words_dataframe(text, top_n=20)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.dataframe(top_words, use_container_width=True, hide_index=True)

    with col2:
        chart = top_words_chart(top_words)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)


def model_evaluation_page(df, model_package):
    page_header(
        "Model Evaluation",
        "Evaluasi model machine learning berdasarkan skenario pada notebook.",
    )

    if not has_required_training_columns(df):
        st.warning(
            "Dataset belum memiliki kolom `text_stemming` dan `Label`, sehingga evaluasi model belum bisa dijalankan."
        )
        return

    if model_package is None:
        st.warning(
            "Model belum tersedia atau proses training gagal. Pastikan dataset valid dan coba jalankan ulang dashboard."
        )
        return

    results_df = model_package.get("results_df")

    if results_df is None or results_df.empty:
        st.warning("Hasil evaluasi model belum tersedia.")
        return

    display_results = results_df.copy()

    for column in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        if column in display_results.columns:
            display_results[column] = display_results[column].apply(
                lambda value: f"{value * 100:.2f}%"
            )

    st.subheader("Perbandingan Model")
    st.dataframe(display_results, use_container_width=True, hide_index=True)

    st.plotly_chart(model_comparison_chart(results_df), use_container_width=True)

    st.divider()

    best_result = model_package.get("best_result")

    if not best_result:
        st.warning("Informasi model terbaik belum tersedia.")
        return

    st.subheader(f"Model Terbaik: {best_result.get('scenario', '-')}")
    st.write(f"Akurasi: **{format_percentage(best_result.get('accuracy'))}**")

    col1, col2 = st.columns([1, 1])

    with col1:
        cm_fig = confusion_matrix_chart(
            best_result["confusion_matrix"],
            best_result["target_names"],
        )
        st.plotly_chart(cm_fig, use_container_width=True)

    with col2:
        report_df = create_readable_report_df(best_result["classification_report"])
        st.dataframe(report_df, use_container_width=True, height=420, hide_index=True)

    with st.expander("Lihat classification report dalam format teks"):
        st.code(best_result["classification_report_text"])


def prediction_page(model_package, slangwords):
    page_header(
        "Predict Sentiment",
        "Masukkan komentar baru untuk memprediksi apakah sentimennya negatif, netral, atau positif.",
    )

    if model_package is None:
        st.warning(
            "Model belum tersedia. Pastikan dataset memiliki kolom `text_stemming` dan `Label`, lalu buka halaman Model Evaluation terlebih dahulu."
        )
        return

    text = st.text_area(
        "Masukkan komentar",
        placeholder="Contoh: Film ini sangat bagus dan membanggakan Indonesia.",
        height=140,
    )

    if st.button("Prediksi Sentimen", type="primary"):
        if not text.strip():
            st.warning("Masukkan teks terlebih dahulu.")
            return

        try:
            result = predict_sentiment(text, model_package, slangwords=slangwords)
        except Exception as error:
            st.error(f"Prediksi gagal dijalankan: {error}")
            return

        sentiment = result["prediction_text"]
        confidence = result["confidence"]

        st.subheader("Hasil Prediksi")
        st.metric("Sentimen", sentiment.upper())

        if confidence is not None:
            st.metric("Confidence", format_percentage(confidence))
            st.caption(result["confidence_note"])
        else:
            st.caption(result["confidence_note"])

        st.subheader("Teks Setelah Preprocessing")
        st.code(result["processed_text"])

        st.markdown(
            f"""
            <div class="insight-box">
                Dashboard memprediksi komentar tersebut sebagai sentimen
                <b>{sentiment}</b>. Hasil ini diperoleh dari model terbaik
                yang sudah dilatih menggunakan data hasil preprocessing.
            </div>
            """,
            unsafe_allow_html=True,
        )


def conclusion_page(df, model_package):
    page_header(
        "Insight & Conclusion",
        "Ringkasan insight utama dari dataset dan performa model.",
    )

    if "Sentimen" in df.columns:
        counts = get_sentiment_counts(df)

        if not counts.empty:
            dominant_row = counts.sort_values("Jumlah", ascending=False).iloc[0]
            dominant_sentiment = dominant_row["Sentimen"]
            dominant_count = int(dominant_row["Jumlah"])

            st.subheader("Insight Dataset")
            st.markdown(
                f"""
                <div class="insight-box">
                    Sentimen dominan pada dataset adalah <b>{dominant_sentiment}</b>
                    dengan jumlah <b>{dominant_count:,} data</b>.
                    Hal ini menunjukkan kecenderungan opini dalam komentar YouTube
                    pada dataset yang dianalisis.
                </div>
                """,
                unsafe_allow_html=True,
            )

    if "text_stemming" in df.columns:
        text = get_text_for_wordcloud(df, sentiment="Semua")
        top_words = top_words_dataframe(text, top_n=10)

        st.subheader("Pola Kata Dominan")

        if not top_words.empty:
            words = ", ".join(top_words["Kata"].head(10).tolist())
            st.write(f"Kata yang sering muncul antara lain: **{words}**.")
        else:
            st.info("Top words belum tersedia karena teks kosong.")

    if model_package is not None and model_package.get("best_result"):
        best_result = model_package["best_result"]

        st.subheader("Kesimpulan Model")
        st.markdown(
            f"""
            Model dengan performa terbaik adalah **{best_result['scenario']}**
            dengan akurasi **{format_percentage(best_result['accuracy'])}**.
            Berdasarkan hasil ini, model tersebut paling layak digunakan untuk
            fitur prediksi sentimen pada dashboard.
            """
        )
    else:
        st.subheader("Kesimpulan Model")
        st.info("Model terbaik belum tersedia. Buka halaman Model Evaluation untuk memuat atau melatih model.")

    st.subheader("Kesimpulan Akhir")
    st.write(
        """
        Dashboard ini mengubah notebook analisis sentimen menjadi aplikasi interaktif
        yang lebih mudah dipahami. Pengunjung portofolio dapat melihat dataset,
        distribusi sentimen, WordCloud, evaluasi model, dan mencoba prediksi
        sentimen secara langsung.
        """
    )


def main():
    inject_custom_css()

    with st.sidebar:
        st.markdown("## Sentiment Dashboard")
        st.caption("Python + Streamlit")

        page = st.radio(
            "Navigasi",
            [
                "Overview",
                "Dataset",
                "Visualization",
                "Preprocessing",
                "WordCloud",
                "Model Evaluation",
                "Predict Sentiment",
                "Conclusion",
            ],
            key="sidebar_navigation",
        )

    try:
        df = load_dashboard_data()
    except FileNotFoundError:
        show_dataset_missing_message()
        return
    except Exception as error:
        st.error(f"Dataset gagal dibaca: {error}")
        return

    slangwords = load_cached_slangwords()

    if "text_stemming" not in df.columns and "Review" in df.columns:
        with st.spinner("Membuat kolom preprocessing karena belum tersedia di dataset..."):
            df = apply_preprocessing_to_dataframe(
                df,
                text_column="Review",
                slangwords=slangwords,
                use_stemming=True,
            )

    model_package = None

    if has_required_training_columns(df):
        with st.spinner("Memuat model atau menjalankan training jika model belum tersedia..."):
            model_package = load_or_train_model(df)

    if page == "Overview":
        overview_page(df, model_package)
    elif page == "Dataset":
        dataset_page(df)
    elif page == "Visualization":
        visualization_page(df)
    elif page == "Preprocessing":
        preprocessing_page(df, slangwords)
    elif page == "WordCloud":
        wordcloud_page(df)
    elif page == "Model Evaluation":
        model_evaluation_page(df, model_package)
    elif page == "Predict Sentiment":
        prediction_page(model_package, slangwords)
    elif page == "Conclusion":
        conclusion_page(df, model_package)


if __name__ == "__main__":
    main()