import streamlit as st

st.title("Visual Window Drawer")

name = st.text_input("Enter your name")

if name != "":
    st.write("Hello, " + name + "!")