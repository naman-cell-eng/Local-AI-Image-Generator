import streamlit as st

st.title("Interactive Component Setup")

prompt = st.text_input("Describe your artwork")

if st.button("Generate Art"):
    st.write("Generating artwork...")
    st.write("Prompt: " + prompt)