import os
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent

RAW = ROOT / "data/raw"
RESULTS = ROOT / "results/comparative"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
DATASETS = RESULTS / "datasets"

st.set_page_config(
    page_title="DetoxSocMed-MD",
    layout="wide"
)

st.title("DetoxSocMed-MD")
st.subheader("LIAR2 Research Analysis Dashboard")

# Research platform links. An optional local environment variable can point
# to a private Colab notebook without publishing its URL in this repository.
colab_url = os.getenv(
    "DETOXSOCMED_COLAB_URL",
    "https://colab.research.google.com/github/damyd2/DetoxSocMed-MD/blob/research/experimental-evaluation/LIAR2_Colab_Analysis.ipynb",
)
github_col, colab_col, vscode_col = st.columns(3)
with github_col:
    st.link_button(
        "GitHub · Source code",
        "https://github.com/damyd2/DetoxSocMed-MD/tree/research/experimental-evaluation",
        use_container_width=True,
    )
with colab_col:
    st.link_button(
        "Google Colab · Experiments",
        colab_url,
        use_container_width=True,
    )
with vscode_col:
    st.link_button(
        "Visual Studio Code · Web editor",
        "https://github.dev/damyd2/DetoxSocMed-MD/tree/research/experimental-evaluation",
        use_container_width=True,
    )
st.divider()

st.sidebar.header("Research Navigation")

page = st.sidebar.radio(
    "Select analysis",
    [
        "Dataset Overview",
        "Six-Class Analysis",
        "Three-Class Analysis",
        "Class Imbalance Analysis",
        "Semantic and Contextual Analysis",
        "Comparative Performance",
        "Research Contribution",
        "Research Figures",
        "Execution Log"
    ]
)

def load_csv(path):
    if not path.is_file():
        st.warning(f"File not generated: {path.name}")
        return None

    try:
        return pd.read_csv(path)
    except Exception as error:
        st.error(str(error))
        return None

def display_table(path):
    df = load_csv(path)

    if df is not None:
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False),
            file_name=path.name,
            mime="text/csv",
            key=str(path)
        )

    return df

# 1. Dataset overview

if page == "Dataset Overview":

    st.header("LIAR2 Dataset Overview")

    records = []

    for split in ["train", "validation", "test"]:
        path = RAW / f"{split}.csv"

        if path.is_file():
            df = pd.read_csv(path)

            records.append({
                "Split": split,
                "Records": len(df)
            })

    if records:

        summary = pd.DataFrame(records)

        a, b, c = st.columns(3)

        a.metric("Available Records", int(summary["Records"].sum()))
        b.metric("Original Classes", 6)
        c.metric("Mapped Classes", 3)

        st.dataframe(summary)

        fig = px.bar(
            summary,
            x="Split",
            y="Records",
            color="Split",
            text_auto=True
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("LIAR2 raw datasets are missing.")

    st.subheader("Six-to-Three Class Mapping")

    mapping = pd.DataFrame({
        "Original Class": [
            "Pants-fire",
            "False",
            "Barely-true",
            "Half-true",
            "Mostly-true",
            "True"
        ],
        "Mapped Class": [
            "False",
            "False",
            "Suspicious",
            "Suspicious",
            "True",
            "True"
        ]
    })

    st.dataframe(mapping, use_container_width=True)

# 2. Six-class analysis

elif page == "Six-Class Analysis":

    st.header("Original Six-Class Distribution")

    df = display_table(
        TABLES / "class_distribution_6.csv"
    )

    if df is not None:
        st.bar_chart(df.set_index(df.columns[0]))

# 3. Three-class analysis

elif page == "Three-Class Analysis":

    st.header("Mapped Three-Class Distribution")

    df = display_table(
        TABLES / "class_distribution_3.csv"
    )

    if df is not None:
        st.bar_chart(df.set_index(df.columns[0]))

# 4. Class imbalance analysis

elif page == "Class Imbalance Analysis":

    st.header("Class Imbalance Mitigation")

    df = display_table(
        TABLES / "class_balance_comparison.csv"
    )

    if df is not None:

        for k in [6, 3]:

            subset = df[df["classes"] == k]

            effective = next(
                (
                    c for c in [
                        "effective_count",
                        "effective_weighted_count"
                    ]
                    if c in subset.columns
                ),
                None
            )

            label = (
                "class_id"
                if "class_id" in subset.columns
                else "class"
            )

            if effective:

                fig = px.bar(
                    subset,
                    x=label,
                    y=["original_count", effective],
                    barmode="group",
                    title=f"{k}-Class Balance Comparison"
                )

                st.plotly_chart(fig)

    st.caption(
        "Class weighting changes effective training "
        "contributions, not physical record counts."
    )

# 5. Semantic and contextual analysis

elif page == "Semantic and Contextual Analysis":

    st.header("Dual-View Information Extraction")

    a, b, c = st.columns(3)

    a.metric("Semantic Dimensions", 384)
    b.metric("Contextual Dimensions", 384)
    c.metric("Integrated Dimensions", 768)

    for name in [
        "dataset_view1.csv",
        "dataset_view2.csv",
        "dataset_combined.csv"
    ]:

        path = DATASETS / name

        if not path.is_file():
            path = ROOT / "data/processed" / name

        st.subheader(name)

        if path.is_file():

            preview = pd.read_csv(path, nrows=10)

            st.write("Feature columns:", len(preview.columns))
            st.dataframe(preview)

        else:
            st.warning("Dataset not generated.")

# 6. Comparative performance

elif page == "Comparative Performance":

    st.header("Six-Class versus Three-Class Performance")

    df = display_table(
        TABLES / "comparative_results.csv"
    )

    if df is not None:

        metric = st.selectbox(
            "Evaluation metric",
            [
                "Accuracy",
                "Macro_F1",
                "Precision",
                "Recall",
                "MCC",
                "ROC_AUC"
            ]
        )

        subset = df[df["Split"] == "test"]

        if metric in subset.columns:

            fig = px.bar(
                subset,
                x="Representation",
                y=metric,
                color="Balance",
                facet_col="Classes",
                barmode="group",
                text_auto=".3f"
            )

            st.plotly_chart(fig, use_container_width=True)

# 7. Research contribution

elif page == "Research Contribution":

    st.header("Semantic and Contextual Contribution")

    df = display_table(
        TABLES / "representation_contribution.csv"
    )

    if df is not None:

        fig = px.bar(
            df,
            x="Balance",
            y=[
                "Semantic_F1",
                "Contextual_F1",
                "Integrated_F1"
            ],
            facet_col="Classes",
            barmode="group"
        )

        st.plotly_chart(fig)

        if "Integration_gain_pp" in df.columns:

            fig = px.bar(
                df,
                x="Balance",
                y="Integration_gain_pp",
                color=df["Classes"].astype(str),
                barmode="group",
                title="Integration Gain in Percentage Points"
            )

            st.plotly_chart(fig)

    st.subheader("Class Balancing Contribution")

    display_table(
        TABLES / "balancing_contribution.csv"
    )

# 8. Research figures

elif page == "Research Figures":

    st.header("Research Figures")

    images = sorted(FIGURES.glob("*.png"))

    if images:

        for image in images:
            st.image(str(image), caption=image.stem)

    else:
        st.warning("Research figures are not generated.")

# 9. Execution log

elif page == "Execution Log":

    st.header("Analysis Execution Status")

    log = RESULTS / "analysis.log"

    if log.is_file():

        st.code(
            log.read_text(errors="replace")[-20000:]
        )

    else:
        st.warning("Analysis execution log not found.")

st.sidebar.divider()
st.sidebar.caption("DetoxSocMed-MD Research Project")
