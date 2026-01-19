import tensorflow as tf
import json
import numpy as np
from PIL import Image
from nutrition_lookup import get_nutrition

model = tf.keras.models.load_model("models/efficientnet_food.h5")
class_names = json.load(open("models/classes.json"))

def predict(path):
    img = Image.open(path).convert("RGB").resize((224,224))
    arr = np.expand_dims(np.array(img),0)
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    pred = model.predict(arr)[0]
    idx = pred.argmax()
    return class_names[idx], float(pred[idx])

if __name__=="__main__":
    import sys
    food,conf = predict(sys.argv[1])
    print(food, conf)
    print(get_nutrition(food))
