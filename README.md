# AI-Based Student Performance Risk Predictor

An end-to-end machine learning application that predicts
student performance using an Artificial Neural Network (ANN).

## Features

- Exploratory Data Analysis
- Feature scaling and target encoding
- Logistic Regression baseline
- ANN training using TensorFlow and Keras
- Early stopping and architecture optimization
- Model serialization
- Interactive Streamlit application
- FastAPI REST API
- Input validation using Pydantic

## Dataset

The dataset contains 15,000 student records with 10
numerical input features.

The target variable contains three categories:

- Low
- Medium
- High

## ANN Architecture

- Input layer: 10 features
- Hidden layer 1: 16 neurons with ReLU
- Hidden layer 2: 8 neurons with ReLU
- Output layer: 3 neurons with Softmax
- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Trainable parameters: 339

## Model Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 70.67% | 0.7075 |
| Compact ANN | 70.53% | 0.7058 |

## Technology Stack

Python, Pandas, NumPy, Scikit-learn, TensorFlow,
Keras, Matplotlib, Seaborn, Streamlit, FastAPI,
Pydantic and Joblib.

## Installation

```bash
uv sync
```

## Run Streamlit

```bash
uv run streamlit run app.py
```

## Run FastAPI

```bash
uv run uvicorn api:app --port 8000
```

## API Documentation

http://localhost:8000/docs

## API Endpoints

- GET / - API information
- GET /health - Health check
- POST /predict - Student performance prediction

## Limitations

This model is an educational prediction system.
Its predictions are not definitive assessments of
student abilities.

## Author

Raj Keshari
NIT Srinagar