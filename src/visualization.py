from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
from wordcloud import WordCloud


SENTIMENT_ORDER = ["negatif", "netral", "positif"]


def get_sentiment_counts(df):
    if "Sentimen" not in df.columns:
        return pd.DataFrame(columns=["Sentimen", "Jumlah"])

    counts = (
        df["Sentimen"]
        .value_counts()
        .reindex(SENTIMENT_ORDER)
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    counts.columns = ["Sentimen", "Jumlah"]
    return counts


def sentiment_bar_chart(df):
    counts = get_sentiment_counts(df)

    fig = px.bar(
        counts,
        x="Sentimen",
        y="Jumlah",
        text="Jumlah",
        title="Distribusi Jumlah Sentimen",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Sentimen",
        yaxis_title="Jumlah Data",
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
    )

    return fig


def sentiment_pie_chart(df):
    counts = get_sentiment_counts(df)
    counts = counts[counts["Jumlah"] > 0]

    fig = px.pie(
        counts,
        names="Sentimen",
        values="Jumlah",
        title="Persentase Sentimen",
        hole=0.35,
    )
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20))

    return fig


def model_comparison_chart(results_df):
    plot_df = results_df.copy()
    plot_df["Accuracy (%)"] = plot_df["Accuracy"] * 100

    fig = px.bar(
        plot_df,
        x="Model",
        y="Accuracy (%)",
        text=plot_df["Accuracy (%)"].round(2),
        title="Perbandingan Akurasi Model",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Model",
        yaxis_title="Accuracy (%)",
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=80),
    )
    fig.update_xaxes(tickangle=-20)

    return fig


def confusion_matrix_chart(cm, labels):
    fig = ff.create_annotated_heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale="Blues",
        showscale=True,
    )
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    return fig


def generate_wordcloud_figure(text):
    if not isinstance(text, str) or not text.strip():
        return None

    wordcloud = WordCloud(
        width=900,
        height=450,
        background_color="white",
        max_words=200,
        collocations=False,
        colormap="viridis",
    ).generate(text)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")

    return fig


def get_text_for_wordcloud(df, sentiment="Semua"):
    if "text_stemming" not in df.columns:
        return ""

    working_df = df.copy()

    if sentiment != "Semua" and "Sentimen" in working_df.columns:
        working_df = working_df[working_df["Sentimen"] == sentiment]

    text = " ".join(working_df["text_stemming"].dropna().astype(str))
    return text


def top_words_dataframe(text, top_n=20):
    if not isinstance(text, str) or not text.strip():
        return pd.DataFrame(columns=["Kata", "Frekuensi"])

    words = text.split()
    counter = Counter(words)
    top_words = counter.most_common(top_n)

    return pd.DataFrame(top_words, columns=["Kata", "Frekuensi"])


def top_words_chart(top_words_df):
    if top_words_df.empty:
        return None

    fig = px.bar(
        top_words_df.sort_values("Frekuensi", ascending=True),
        x="Frekuensi",
        y="Kata",
        orientation="h",
        title="Top Words",
    )
    fig.update_layout(
        xaxis_title="Frekuensi",
        yaxis_title="Kata",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    return fig
