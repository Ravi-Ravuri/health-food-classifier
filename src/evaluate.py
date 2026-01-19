import tensorflow as tf
import numpy as np
import json
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_DIR = Path("data/processed/test")
MODEL_PATH = Path("models/efficientnet_food.h5")
CLASS_PATH = Path("models/classes.json")

model = tf.keras.models.load_model(MODEL_PATH)
class_names = json.load(open(CLASS_PATH))

ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    image_size=(224,224),
    batch_size=32,
    shuffle=False
)

y_true = np.concatenate([y.numpy() for x,y in ds])
y_pred = np.argmax(model.predict(ds), axis=1)

cm = confusion_matrix(y_true, y_pred)

# Plot confusion matrix
plt.figure(figsize=(22,18))
sns.heatmap(cm, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Food Classification Model")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

# Save image for PPT
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("✅ Confusion matrix saved as confusion_matrix.png")
