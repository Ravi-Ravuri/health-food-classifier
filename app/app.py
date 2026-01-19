import streamlit as st
from pathlib import Path
from PIL import Image
import numpy as np
import tensorflow as tf
import json
from io import BytesIO
import pandas as pd

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "efficientnet_food.h5"
CLASS_PATH = BASE_DIR / "models" / "classes.json"
CSV_PATH   = BASE_DIR / "data" / "nutrition.csv"

# -----------------------------
# Load nutrition data
# -----------------------------
@st.cache_data
def load_nutrition():
    df = pd.read_csv(CSV_PATH)
    df["name"] = df["name"].astype(str).str.strip()
    return df.set_index("name")

nutrition_df = load_nutrition()

def get_nutrition(food):
    if food not in nutrition_df.index:
        return None
    return nutrition_df.loc[food].to_dict()

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    classes = json.load(open(CLASS_PATH))
    return model, classes

model, class_names = load_model()

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Smart Food Recognition System",
    page_icon="🥗",
    layout="centered"
)

# -----------------------------
# Custom CSS (professional look)
# -----------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f4f7fb, #eef2ff);
    font-family: 'Segoe UI', sans-serif;
}
.card {
    background: white;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.08);
    margin-bottom: 18px;
}
.title {
    font-size: 30px;
    font-weight: 700;
    color: #0f172a;
}
.subtitle {
    font-size: 15px;
    color: #475569;
}
.metric {
    font-size: 22px;
    font-weight: 600;
    color: #0f766e;
}
.small {
    color:#64748b;
    font-size:13px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="title">🥗 Smart Food Recognition & Nutrition System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload or capture a food image to identify the item and view its nutritional information</div>', unsafe_allow_html=True)
st.markdown('<div class="small">Model: EfficientNet-B0 (Transfer Learning) | Input size: 224×224</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Input selection
# -----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("### 📥 Select Input Method")

mode = st.radio(
    "Choose how you want to provide the image:",
    ["Upload from device", "Use camera"],
    horizontal=True
)

image_file = None

if mode == "Upload from device":
    image_file = st.file_uploader("Upload a food image", type=["jpg", "jpeg", "png"])
else:
    image_file = st.camera_input("Capture food image")

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Helper function
# -----------------------------
def prepare_image(pil_img):
    img = pil_img.convert("RGB").resize((224,224))
    arr = np.array(img, dtype="float32")
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

# -----------------------------
# Prediction section
# -----------------------------
if image_file is not None:

    if mode == "Use camera":
        image = Image.open(BytesIO(image_file.getvalue()))
    else:
        image = Image.open(image_file)

    with st.spinner("Analyzing food image..."):
        arr = prepare_image(image)
        preds = model.predict(arr)[0]
        idx = int(np.argmax(preds))
        label = class_names[idx]
        confidence = float(preds[idx])

    nutrition = get_nutrition(label)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    col1, col2 = st.columns([1,1.2])

    with col1:
        st.image(image, use_column_width=True, caption="Input image")

    with col2:
        st.markdown(f"### 🍽 Predicted Food: **{label}**")
        st.markdown(f"<div class='metric'>Confidence: {confidence*100:.2f}%</div>", unsafe_allow_html=True)
        st.progress(confidence)

        if nutrition:
            st.markdown("#### 🧪 Nutritional Information (per 100g)")
            df = pd.DataFrame(nutrition.items(), columns=["Nutrient", "Value"])
            if "health_note" in df["Nutrient"].values:
                df = df[df["Nutrient"] != "health_note"]
            st.table(df)

            if "health_note" in nutrition and pd.notna(nutrition["health_note"]):
                st.markdown("#### 🩺 Health Note")
                st.info(nutrition["health_note"])
        else:
            st.warning("No nutrition data found for this food.")

    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# Footer
# -----------------------------
st.markdown("""
<div style="text-align:center; color:#64748b; font-size:13px; margin-top:20px;">
Developed as a Smart Food Recognition System using Deep Learning • EfficientNet-B0 • Custom Food Dataset
</div>
""", unsafe_allow_html=True)
