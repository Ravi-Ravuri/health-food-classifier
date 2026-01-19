import tensorflow as tf
from pathlib import Path
import json

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224,224)
BATCH = 32
EPOCHS = 10

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR/"train", image_size=IMG_SIZE, batch_size=BATCH)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR/"test", image_size=IMG_SIZE, batch_size=BATCH)

class_names = train_ds.class_names
json.dump(class_names, open(MODEL_DIR/"classes.json","w"))

base = tf.keras.applications.EfficientNetB0(
    include_top=False, weights="imagenet", input_shape=(224,224,3))

base.trainable = False

model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(train_ds, validation_data=test_ds, epochs=EPOCHS)

model.save(MODEL_DIR/"efficientnet_food.h5")
print("✅ Model trained and saved")
