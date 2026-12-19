import time
import streamlit as st

@st.cache_resource
def slow_load():
    time.sleep(3)          # pretend this loads the big model
    return "loaded"

st.title("Hello Paper Galaxy")
st.write("Status:", slow_load())

name = st.text_input("Your name")
if st.button("Say hello"):
    st.write(f"Hello {name}!")