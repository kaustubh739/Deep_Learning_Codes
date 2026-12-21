import streamlit as st

st.title("Welcome to Kaustubh's WorkSpace")

name = st.text_input("Enter your name")

if name:
    st.success(f"Welcome {name}")