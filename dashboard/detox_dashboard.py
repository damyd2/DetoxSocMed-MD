import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="DetoxSocMed-MD",
    page_icon="📊",
    layout="wide"
)

st.sidebar.title("Research Platform")

st.sidebar.link_button(
    "GitHub",
    "https://github.com/damyd2/DetoxSocMed-MD"
)

st.sidebar.link_button(
    "Google Colab",
    "https://colab.research.google.com/github/damyd2/DetoxSocMed-MD"
)

st.sidebar.link_button(
    "Visual Studio Code",
    "https://github.dev/damyd2/DetoxSocMed-MD"
)

st.sidebar.link_button(
    "Google Drive",
    "https://drive.google.com/"
)

st.title("DetoxSocMed-MD Research Dashboard")
st.caption("Multi-view Deep Learning for Fake News Detection")

a, b, c, d = st.columns(4)

a.metric("LIAR2 Claims", "22,962")
b.metric("3-Class Macro-F1", "55.84%")
c.metric("6-Class Macro-F1", "31.15%")
d.metric("Dataset Split", "80/10/10")

st.subheader("Experimental Performance")

data = pd.DataFrame({
    "Model": ["DetoxSocMed", "Logistic Regression", "SVM"],
    "3-Class": [55.84, 57.37, 57.56],
    "6-Class": [31.15, 33.89, 34.91]
})

st.bar_chart(data.set_index("Model"))
st.dataframe(data)

st.info("Historical research results. Live synchronization is not verified.")
