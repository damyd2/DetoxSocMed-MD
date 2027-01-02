from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

GITHUB_URL = "https://github.com/damyd2/DetoxSocMed-MD"
COLAB_URL = (
    "https://colab.research.google.com/drive/"
    "1H_d510qqMe4XC0FpsUWj189nOX03b97B"
)

st.set_page_config(
    page_title="DetoxSocMed-MD",
    page_icon="📊",
    layout="wide"
)

st.title("DetoxSocMed-MD")
st.subheader("LIAR2 Research Analysis Dashboard")

st.markdown("""
### Research Objective I

To enhance the representation of English textual
content for fake news detection by extracting and
integrating semantic and contextual information
from secondary fact-checked datasets.
""")

st.sidebar.title("Research Platforms")
st.sidebar.link_button("GitHub Repository", GITHUB_URL)
st.sidebar.link_button("Google Colab Notebook", COLAB_URL)

st.sidebar.success("Visual Studio Code / Linux")

if st.sidebar.button("Refresh Research Results"):
    st.rerun()

def locate_file(filename):
    matches = sorted(RESULTS_DIR.rglob(filename))
    if len(matches) > 1:
        selected = st.selectbox(
            f"Select source for {filename}",
            matches,
            format_func=lambda p: str(p.relative_to(BASE_DIR)),
            key=filename
        )
        return selected
    return matches[0] if matches else None

def load_results(filename):
    path = locate_file(filename)

    if path is None:
        st.warning(f"Result not available: {filename}")
        return None

    try:
        df = pd.read_csv(path)
        st.caption(f"Source: {path.relative_to(BASE_DIR)}")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            label=f"Download {filename}",
            data=df.to_csv(index=False),
            file_name=filename,
            mime="text/csv",
            key=f"download_{filename}"
        )

        return df

    except Exception as error:
        st.error(str(error))
        return None

csv_files = sorted(RESULTS_DIR.rglob("*.csv"))
figures = sorted(RESULTS_DIR.rglob("*.png"))

c1, c2, c3 = st.columns(3)

c1.metric("Research CSV Files", len(csv_files))
c2.metric("Research Figures", len(figures))
c3.metric("Representation Views", 2)

tabs = st.tabs([
    "Dataset",
    "Semantic & Contextual",
    "Class Balancing",
    "Model Evaluation",
    "Ablation & Figures",
    "Research Files"
])

with tabs[0]:

    st.header("LIAR2 Dataset Structure")

    st.markdown("""
    - Dataset: LIAR2
    - Language: English
    - Semantic representation: SBERT
    - Contextual representation: Metadata
    - Embedding dimensions: 384 per view
    - Target classes: False, Suspicious, True
    """)

    for filename in [
        "dataset_view1.csv",
        "dataset_view2.csv",
        "dataset_labels.csv"
    ]:
        path = locate_file(filename)

        if path:
            try:
                df = pd.read_csv(path)
                st.write(filename)
                st.write("Shape:", df.shape)
                st.dataframe(df.head(10))
            except Exception as error:
                st.error(str(error))
        else:
            st.warning(f"Not available: {filename}")

with tabs[1]:

    st.header("Semantic and Contextual Contribution")

    df = load_results("representation_contribution.csv")

    if df is not None:

        columns = [
            c for c in [
                "Semantic_F1",
                "Contextual_F1",
                "Integrated_F1"
            ] if c in df.columns
        ]

        if columns:

            plot_df = df.copy()

            if {"Classes", "Balance"}.issubset(df.columns):
                plot_df["Experiment"] = (
                    df["Classes"].astype(str)
                    + "-class "
                    + df["Balance"].astype(str)
                )
            else:
                plot_df["Experiment"] = df.index.astype(str)

            fig = px.bar(
                plot_df,
                x="Experiment",
                y=columns,
                barmode="group",
                title="Semantic and Contextual Integration"
            )

            fig.update_yaxes(title="Macro-F1")
            st.plotly_chart(fig, use_container_width=True)

with tabs[2]:

    st.header("LIAR2 Class Balancing")

    df = load_results("balancing_contribution.csv")

    if df is not None:

        columns = [
            c for c in [
                "Original",
                "Oversampling",
                "Undersampling"
            ] if c in df.columns
        ]

        if "Class" in df.columns and columns:

            fig = px.bar(
                df,
                x="Class",
                y=columns,
                barmode="group",
                title="DetoxSocMed-MD: LIAR2 Class Balancing"
            )

            st.plotly_chart(fig, use_container_width=True)

with tabs[3]:

    st.header("Comparative Model Evaluation")

    df = load_results("comparative_results.csv")

    if df is not None:

        metrics = [
            c for c in [
                "Accuracy",
                "Macro-F1",
                "MCC",
                "ROC-AUC"
            ] if c in df.columns
        ]

        if "Model" in df.columns and metrics:

            fig = px.bar(
                df,
                x="Model",
                y=metrics,
                barmode="group",
                title="Comparative Model Performance"
            )

            st.plotly_chart(fig, use_container_width=True)

with tabs[4]:

    st.header("Ablation Experiments")

    load_results("ablation_results.csv")

    st.header("Experimental Figures")

    for path in figures:
        st.image(str(path), caption=path.stem)

with tabs[5]:

    st.header("Actual Research Result Files")

    if csv_files:

        for path in csv_files:

            with st.expander(str(path.relative_to(BASE_DIR))):

                try:
                    st.dataframe(
                        pd.read_csv(path, nrows=100)
                    )
                except Exception as error:
                    st.error(str(error))

    else:
        st.warning(
            "No experimental CSV files found. "
            "Synchronize Google Colab results through GitHub."
        )

st.divider()

st.caption(
    "DetoxSocMed-MD | PhD Research | "
    "Google Colab + GitHub + Visual Studio Code"
)
