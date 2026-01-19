from fastapi import FastAPI, File, UploadFile
import uvicorn
import tensorflow as tf
import numpy as np
import json
import pandas as pd
from PIL import Image
from io import BytesIO
from pathlib import Path

# ---------------------------
# Paths (robust & portable)
# ---------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "efficientnet_food.h5"
CLASS_PATH = BASE_DIR / "models" / "classes.json"
CSV_PATH = BASE_DIR / "data" / "nutrition.csv"

# ---------------------------
# App initialization
# ---------------------------
app = FastAPI(
    title="Health Food Detection API",
    description="Food recognition + nutrition mapping using EfficientNet",
    version="1.0"
)

# ---------------------------
# Load model & data once
# ---------------------------
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading class labels...")
with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

print("Loading nutrition data...")
nutrition_df = pd.read_csv(CSV_PATH)
nutrition_df["name"] = nutrition_df["name"].astype(str).str.strip()
nutrition_df = nutrition_df.set_index("name")

# ---------------------------
# Helper: image preprocessing
# ---------------------------
def preprocess(img: Image.Image):
    img = img.convert("RGB").resize((224, 224))
    arr = np.array(img).astype("float32")
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

# ---------------------------
# Routes
# ---------------------------
@app.get("/")
def root():
    return {"message": "Health Food Detection API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(BytesIO(contents))

    arr = preprocess(image)
    preds = model.predict(arr)
    idx = int(np.argmax(preds[0]))

    food = class_names[idx]
    confidence = float(preds[0][idx]) * 100

    nutrition = None
    if food in nutrition_df.index:
        nutrition = nutrition_df.loc[food].to_dict()

    return {
        "food": food,
        "confidence": round(confidence, 2),
        "nutrition": nutrition
    }

# ---------------------------
# Run server
# ---------------------------
if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
