# Creating a reusable prediction module:
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

model = load_model(
    MODEL_DIR / "student_performance.keras",
    compile=False
)

scaler = joblib.load(
    MODEL_DIR / "scaler.pkl"
)

with open(MODEL_DIR / "metadata.json") as f:
    metadata = json.load(f)


def predict_performance(student):

    features = metadata["feature_names"]
    classes = metadata["class_names"]

    if set(student) != set(features):
        raise ValueError("Invalid input features")

    df = pd.DataFrame([student], columns=features)

    scaled_data = scaler.transform(df)

    probabilities = model.predict(
        scaled_data,
        verbose=0
    )[0]

    index = int(np.argmax(probabilities))

    return {
        "prediction": classes[index],
        "confidence": float(probabilities[index]),
        "probabilities": {
            label: float(prob)
            for label, prob in zip(classes, probabilities)
        }
    }