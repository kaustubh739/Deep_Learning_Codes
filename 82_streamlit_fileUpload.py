import streamlit as st

st.title("MWelcome to Kaustubh's Workspace")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:
    st.success("PDF Uploaded Successfully")