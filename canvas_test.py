
import streamlit as st
from streamlit_drawable_canvas import st_canvas

st.set_page_config(layout="wide")

st.title("Annotation Canvas Test")

st.write("Draw a bounding box around an object.")

canvas_result = st_canvas(
    fill_color="rgba(0, 150, 255, 0.15)",
    stroke_width=3,
    stroke_color="#0096FF",
    background_color="#FFFFFF",
    height=500,
    width=800,
    drawing_mode="rect",
    key="annotation_test",
)

if canvas_result.json_data:
    st.write("Canvas drawing data:")
    st.json(canvas_result.json_data)
