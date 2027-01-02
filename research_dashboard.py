import os
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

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

# A configurable notebook URL lets private research links remain local.
DEFAULT_COLAB_URL = (
    "https://colab.research.google.com/github/damyd2/DetoxSocMed-MD/"
    "blob/research/experimental-evaluation/LIAR2_Colab_Analysis.ipynb"
)
colab_url = os.getenv("DETOXSOCMED_COLAB_URL") or DEFAULT_COLAB_URL
try:
    parsed_colab = urlsplit(colab_url)
    if parsed_colab.scheme != "https" or parsed_colab.netloc != "colab.research.google.com":
        colab_url = DEFAULT_COLAB_URL
except ValueError:
    colab_url = DEFAULT_COLAB_URL

st.markdown("""
<style>
.detox-hero {
    padding: clamp(1.5rem, 4vw, 2.75rem);
    background: linear-gradient(115deg, #11263d, #1b4562);
    color: #ffffff;
    border-radius: 18px;
    margin: 0 0 1rem;
    border: 1px solid #294e68;
}
.detox-hero h1 { color: #fff; font-size: clamp(2rem, 4vw, 3.2rem); font-weight: 760; line-height: 1.1; margin: 0 0 .65rem; letter-spacing: -.045em; padding: 0; }
.detox-hero p { color: #c7dbe6; font-size: 1.05rem; line-height: 1.55; margin: 0; max-width: 47rem; }
.detox-hero .detox-area { color: #77e7d2; font-size: .8rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; margin-bottom: .7rem; }
.detox-platforms { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .85rem; margin: 0 0 1.25rem; }
.detox-platform {
    --accent: #334155;
    background: #fff; color: #17263b; border: 1px solid #dfe6ed;
    border-radius: 14px; padding: 1.2rem; box-shadow: 0 5px 18px rgba(17,38,61,.06);
    display: flex; flex-direction: column; min-width: 0; border-top: 4px solid var(--accent);
}
.detox-platform.colab { --accent: #a45100; }
.detox-platform.code { --accent: #1766a6; }
.detox-platform h2 { font-size: 1.13rem; color: #17263b; line-height: 1.3; margin: 0 0 .4rem; padding: 0; }
.detox-platform p { font-size: .88rem; color: #536477; margin: 0 0 1rem; line-height: 1.5; flex: 1; }
.detox-platform a, .detox-platform a:visited {
    display: block; background: var(--accent); color: #fff !important; text-decoration: none;
    text-align: center; border-radius: 8px; padding: .7rem .85rem; font-size: .92rem; font-weight: 650;
}
.detox-platform a:hover { filter: brightness(.9); }
.detox-platform a:focus-visible { outline: 3px solid #159c9a; outline-offset: 3px; }
[data-testid="stMetric"] { border: 1px solid rgba(137,154,171,.24); border-radius: 12px; padding: 1rem; }
@media (max-width: 800px) { .detox-platforms { grid-template-columns: 1fr; } }
</style>
<div class="detox-hero">
<p class="detox-area">LIAR2 research analysis</p>
<h1>DetoxSocMed-MD</h1>
<p>Explore misinformation detection datasets, comparative model performance, research figures and reproducible experiments.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="detox-platforms" aria-label="Research platforms">
<article class="detox-platform">
<h2>GitHub</h2>
<p>Source code, experimental branch and repository files.</p>
<a href="https://github.com/damyd2/DetoxSocMed-MD/tree/research/experimental-evaluation" target="_blank" rel="noopener noreferrer">Open GitHub</a>
</article>
<article class="detox-platform colab">
<h2>Google Colab</h2>
<p>Notebook execution, model training and evaluation.</p>
<a href="{escape(colab_url, quote=True)}" target="_blank" rel="noopener noreferrer">Open Google Colab</a>
</article>
<article class="detox-platform code">
<h2>Visual Studio Code</h2>
<p>Review and edit research code in the web editor.</p>
<a href="https://github.dev/damyd2/DetoxSocMed-MD/tree/research/experimental-evaluation" target="_blank" rel="noopener noreferrer">Open VS Code</a>
</article>
</div>
""", unsafe_allow_html=True)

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
