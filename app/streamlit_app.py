import streamlit as st

from common import (
    PROCESSED_FILE,
    get_model_info,
    load_csv,
    load_finding,
)

st.set_page_config(
    page_title="Credit Card Default Risk",
    page_icon="💳",
    layout="wide",
)

st.title("💳 Credit Card Default Risk")

st.caption(
    "Dataset: Yeh, I. (2009). Default of Credit Card Clients. "
    "UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C55S3H"
)

df = load_csv(str(PROCESSED_FILE))

perf = load_finding("model_performance.csv")
summary = load_finding("threshold_summary.csv")

info = get_model_info()

best = perf.sort_values(
    "roc_auc",
    ascending=False,
).iloc[0]

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Clientes",
    f"{len(df):,}",
)

c2.metric(
    "Tasa de impago",
    f"{df['default'].mean():.1%}",
)

c3.metric(
    "ROC-AUC (prueba)",
    f"{best['roc_auc']:.3f}",
)

c4.metric(
    "Umbral de decisión",
    f"{info['threshold']:.2f}",
)

st.subheader("Resultado de negocio")

st.dataframe(
    summary[
        [
            "escenario",
            "fn",
            "fp",
            "coste_total",
            "precision",
            "recall",
        ]
    ],
    hide_index=True,
    width="stretch",
)