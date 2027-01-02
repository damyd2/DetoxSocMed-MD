import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="DetoxSocMed Research Dashboard",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0B1220;
    color: #E2E8F0;
}
[data-testid="stMetric"] {
    background-color: #17243A;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("DetoxSocMed-MD")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Experiments", "Integrations"]
)

repo = "damyd2/DetoxSocMed-MD"

st.sidebar.link_button(
    "GitHub Repository",
    f"https://github.com/{repo}"
)

st.sidebar.link_button(
    "Google Colab",
    f"https://colab.research.google.com/github/{repo}"
)

st.sidebar.link_button(
    "Visual Studio Code",
    f"https://github.dev/{repo}"
)

st.sidebar.link_button(
    "Google Drive",
    "https://drive.google.com/"
)

st.title("DetoxSocMed-MD Research Dashboard")
st.caption("Multi-view Deep Learning for Fake News Detection")

data = pd.DataFrame({
    "Model": [
        "DetoxSocMed",
        "Logistic Regression",
        "TF-IDF + SVM"
    ],
    "Three-class": [55.84, 57.37, 57.56],
    "Six-class": [31.15, 33.89, 34.91]
})

if page == "Overview":
    a, b, c, d = st.columns(4)

    a.metric("LIAR2 Claims", "22,962")
    b.metric("3-Class Macro-F1", "55.84%")
    c.metric("6-Class Macro-F1", "31.15%")
    d.metric("Dataset Split", "80/10/10")

    st.subheader("Model Performance")

    fig = px.bar(
        data,
        x="Model",
        y=["Three-class", "Six-class"],
        barmode="group",
        template="plotly_dark",
        labels={"value": "Macro-F1 (%)"}
    )

    st.plotly_chart(fig, use_container_width=True)

elif page == "Experiments":
    st.subheader("Historical Experimental Results")
    st.dataframe(data, use_container_width=True)

    st.subheader("Research Tasks")
    st.write("• GAT and APPNP evaluation")
    st.write("• Transformer baseline evaluation")
    st.write("• PUBHEALTH cross-dataset evaluation")
    st.write("• Statistical significance testing")

elif page == "Integrations":
    st.subheader("Research Platform Integrations")

    st.link_button("GitHub", f"https://github.com/{repo}")
    st.link_button(
        "Google Colab",
        f"https://colab.research.google.com/github/{repo}"
    )
    st.link_button(
        "Visual Studio Code",
        f"https://github.dev/{repo}"
    )
    st.link_button("Google Drive", "https://drive.google.com/")

    st.info("Live synchronization requires separate configuration.")

st.divider()
st.caption(
    "Historical research results. "
    "Live experimental synchronization is not verified."
)
