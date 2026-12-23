import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from predict import classify, load_model

st.set_page_config(page_title="Handwriting Recognition", layout="wide")
get_model = st.cache_resource(load_model)
model = get_model()

st.title("✍️ Handwriting Recognition Dashboard")
st.caption("Pengenalan Digit & Huruf Tulisan Tangan menggunakan CNN")
st.session_state.setdefault("history", {})

menu = st.sidebar.radio("Menu", ["Upload Image", "Live Webcam", "Statistics"])

# =========================
# UPLOAD IMAGE
# =========================
if menu == "Upload Image":
    st.subheader("📤 Upload Image")
    files = st.file_uploader("Upload citra tulisan tangan", type=["png", "jpg", "jpeg"],
                             accept_multiple_files=True)
    for n, file in enumerate(files or []):
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        pred, conf, others, clean = classify(model, np.array(image.convert("L")))
        st.session_state.history[getattr(file, "file_id", n)] = pred

        col1, col2 = st.columns(2)
        col1.image(image, caption="Input Image", width=260)
        col2.image(clean, caption="Preprocessing", clamp=True, width=220)
        st.success(f"Prediction : {pred}")
        st.info(f"Confidence : {conf:.2f}%")
        st.caption(f"Kemungkinan lain: {', '.join(others)}")
        if conf < 60:
            st.warning("Model ragu, sebaiknya dicek manual.")
        st.divider()

# =========================
# LIVE WEBCAM
# =========================
elif menu == "Live Webcam":
    st.subheader("📷 Live Webcam (Demo)")
    st.caption("Mode ini hanya untuk demonstrasi. Evaluasi dilakukan pada citra statis.")
    start = st.checkbox("Start Webcam")
    frame_window = st.empty()
    if start:
        cap = cv2.VideoCapture(0)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    st.error("Webcam tidak terbaca.")
                    break
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = w // 2 - 110, h // 2 - 110, w // 2 + 110, h // 2 + 110
                gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                pred, conf, _, _ = classify(model, gray)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{pred} ({conf:.2f}%)", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                frame_window.image(frame, channels="BGR")
        finally:
            cap.release()

# =========================
# STATISTICS
# =========================
else:
    st.subheader("📊 Prediction Statistics")
    history = list(st.session_state.history.values())
    if not history:
        st.warning("Belum ada data prediksi")
    else:
        df = pd.DataFrame(history, columns=["Prediction"])
        st.dataframe(df)
        st.bar_chart(df["Prediction"].value_counts())
