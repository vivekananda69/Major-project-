import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
import pandas as pd
from transformers import AutoModelForImageClassification, ViTImageProcessor

MODEL_PATH = "./ecg_model"

st.set_page_config(page_title="AI ECG Analyzer", layout="wide")

# ---------------- LOAD MODEL ---------------- #

@st.cache_resource
def load_model():
    processor = ViTImageProcessor.from_pretrained(MODEL_PATH)
    model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return processor, model

processor, model = load_model()

LABELS = ["Normal","MI","STTC","HYP","CD"]

# ---------------- ECG VALIDATION ---------------- #

def is_ecg_image(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray,50,150)

    edge_ratio = np.sum(edges>0)/(img.shape[0]*img.shape[1])

    # ECG images contain many waveform edges
    if edge_ratio > 0.05:
        return True

    return False

# ---------------- PREPROCESS ---------------- #

def preprocess_ecg(image):

    img = np.array(image)

    h,w,_ = img.shape

    top = int(h*0.25)
    bottom = int(h*0.90)

    crop = img[top:bottom,:]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    enhanced = cv2.equalizeHist(gray)

    resized = cv2.resize(enhanced,(224,224))

    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)

    return Image.fromarray(rgb), crop

# ---------------- UI ---------------- #

st.title("❤️ AI ECG CAD Analyzer")

file = st.file_uploader("Upload ECG Image", type=["png","jpg","jpeg"])

if file:

    image = Image.open(file).convert("RGB")

    img_np = np.array(image)

    # ---------- CHECK IF ECG ---------- #

    if not is_ecg_image(img_np):

        st.error("❌ This does not appear to be an ECG image")

        st.stop()

    processed,crop = preprocess_ecg(image)

    col1,col2 = st.columns(2)

    with col1:
        st.subheader("Original ECG")
        st.image(image,use_container_width=True)

    with col2:
        st.subheader("Processed ECG")
        st.image(processed,use_container_width=True)

    if st.button("Analyze ECG"):

        inputs = processor(images=processed, return_tensors="pt")

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)[0].cpu().numpy()

        results = {}

        for i,p in enumerate(probs):
            results[LABELS[i]] = float(p)

        df = pd.DataFrame({
            "Condition":results.keys(),
            "Probability (%)":[round(v*100,2) for v in results.values()]
        })

        st.subheader("Prediction Probabilities")

        st.dataframe(df,use_container_width=True)

        st.bar_chart(df.set_index("Condition"))

        # ---------- FINAL RESULT ---------- #

        best_class = max(results,key=results.get)

        best_score = results[best_class]*100

        st.subheader("Final Diagnosis")

        st.success(f"{best_class} detected with {best_score:.2f}% confidence")