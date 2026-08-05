"""
demo.py — Streamlit web demo for the OCR pipeline.

Run from the project root:
    streamlit run app/demo.py

Upload a photo of spaced handwritten characters and see the recognized text,
plus a preview showing which characters were detected.
"""

from __future__ import annotations

import os
import sys
import tempfile

# Make the modules in ../src importable when Streamlit runs this file.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import cv2  # noqa: E402
import streamlit as st  # noqa: E402

from preprocess import preprocess_image  # noqa: E402
from segment import segment_characters, draw_boxes  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402
from pipeline import recognize_crops  # noqa: E402


st.set_page_config(page_title="Handwriting OCR", page_icon="✍️")
st.title("✍️ Handwritten Character Recognition")
st.caption("Upload a photo of separated handwritten characters (thesis demo).")

CKPT = st.sidebar.text_input("Model checkpoint", "models/cnn_emnist.pt")


@st.cache_resource
def _get_model(ckpt_path: str):
    """Load the model once and cache it across reruns."""
    return load_checkpoint(ckpt_path)


uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    if not os.path.exists(CKPT):
        st.error(f"Checkpoint not found: {CKPT}. Train a model first: "
                 f"`python src/train.py`")
        st.stop()

    # Save the upload to a temp file so OpenCV can read it.
    suffix = os.path.splitext(uploaded.name)[1] or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    model, classes, device = _get_model(CKPT)

    binary = preprocess_image(tmp_path)
    chars, space_after = segment_characters(binary)
    predicted = recognize_crops(model, classes, device, chars)

    text = ""
    for ch, space in zip(predicted, space_after):
        text += ch + (" " if space else "")
    text = text.strip()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Detected characters")
        vis = cv2.cvtColor(draw_boxes(binary, chars), cv2.COLOR_BGR2RGB)
        st.image(vis, use_column_width=True)
    with col2:
        st.subheader("Recognized text")
        st.code(text or "(nothing detected)")
        st.write(f"Characters detected: **{len(chars)}**")

    os.unlink(tmp_path)
else:
    st.info("Upload an image to begin. Tip: write characters spaced apart, "
            "dark ink on white paper.")
