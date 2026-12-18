# AI-Based Student Performance Risk Predictor

An end-to-end machine learning project that estimates whether a student belongs to a **Low, Medium, or High performance category** using academic and behavioral features. It combines exploratory data analysis, a Logistic Regression baseline, a custom Artificial Neural Network (ANN), model serialization, a Streamlit interface, and a FastAPI prediction service.

> Educational prototype: predictions indicate patterns learned from the supplied dataset, not a definitive assessment of a student's abilities or future results.

## Project at a glance

| Dataset | Final ANN | Held-out test accuracy | Macro F1-score |
|---|---|---|---|
| 15,000 records, 10 features | 339 trainable parameters | 70.53% | 0.7058 |

## How the system works

The project is divided into two independent workflows: **training** and **inference**. Training learns model parameters from historical data; inference loads the saved artifacts to predict new examples without retraining.

### 1. Training workflow

```mermaid
flowchart TD
    A[Student dataset - 15000 records] --> B[Data inspection and EDA]
    B --> C[Remove student ID and encode target]
    C --> D[Stratified train-validation-test split]
    D --> E[Training set - 10500 records]
    D --> F[Validation set - 2250 records]
    D --> G[Test set - 2250 records]
    E --> H[Fit StandardScaler on training features]
    H --> I[Scale training features]
    I --> J[Train ANN candidates]
    E --> K[Train Logistic Regression pipeline]
    F --> L[Transform with training scaler]
    L --> M[Evaluate ANN candidates on validation data]
    J --> M
    F --> N[Evaluate baseline on validation data]
    K --> N
    M --> O[Select ANN by validation macro F1]
    O --> P[Evaluate selected ANN on held-out test set]
    G --> P
    K --> Q[Evaluate baseline on held-out test set]
    G --> Q
    O --> R[Save Keras model, scaler and metadata]
    P --> S[Final evaluation reports]
    Q --> S
```

The split is stratified using `random_state=42`. The scaler is fitted only on the training set, preventing data leakage. Validation data guides architecture selection; the test set is reserved for the final evaluation.

### 2. ANN architecture

```mermaid
flowchart LR
    A[Input - 10 numerical features] --> B[Dense 16 - ReLU]
    B --> C[Dense 8 - ReLU]
    C --> D[Dense 3 - Softmax]
    D --> E[Low / Medium / High]
```

| Layer | Units | Activation | Trainable parameters |
|---|---:|---|---:|
| Input | 10 | — | 0 |
| Hidden layer 1 | 16 | ReLU | 176 |
| Hidden layer 2 | 8 | ReLU | 136 |
| Output | 3 | Softmax | 27 |
| **Total** | | | **339** |

- **Forward propagation:** each dense layer computes a weighted sum plus a bias, then applies its activation function.
- **ReLU:** introduces nonlinearity in the hidden layers.
- **Softmax:** converts three output logits into a probability distribution over the performance categories.
- **Loss:** sparse categorical cross-entropy measures how much probability the network assigns to the correct integer-encoded class.
- **Backpropagation:** computes gradients of the loss with respect to weights and biases; Adam uses those gradients to update the parameters.
- **Early stopping:** monitors validation loss and restores the best monitored weights after training stops improving.

The compact architecture reduces parameter count by approximately **63.6%** compared with the original 32 → 16 → 3 ANN (931 parameters). It was selected using validation macro F1 rather than the held-out test data.

### 3. Inference and application flow

```mermaid
flowchart TD
    U[Student information] --> UI[Streamlit app.py]
    C[API client] --> API[FastAPI POST /predict]
    API --> V[Pydantic input validation]
    V -->|Valid| INF[inference.py]
    V -->|Invalid| ERR[HTTP 422 response]
    UI --> INF
    INF --> DF[Create DataFrame in saved feature order]
    MD[metadata.json] --> DF
    DF --> SCALE[Transform with saved StandardScaler]
    SC[scaler.pkl] --> SCALE
    SCALE --> ANN[ANN forward pass]
    KM[student_performance.keras] --> ANN
    ANN --> SM[Three Softmax probabilities]
    SM --> ARG[Argmax and class mapping]
    MD --> ARG
    ARG --> OUT[Predicted category and probabilities]
    OUT --> DISPLAY[Streamlit result]
    OUT --> JSON[FastAPI JSON response]
```

The Streamlit interface and FastAPI backend both call the shared `predict_performance()` function directly. Streamlit does not need to send an HTTP request to FastAPI in the current design. The shared inference module keeps preprocessing, class mapping, and prediction logic consistent across both applications.

## Dataset and preprocessing

The supplied CSV contains 15,000 student records. Initial inspection found no null values, no duplicate rows, and an almost balanced target distribution.

| Performance class | Count | Share | Encoded label |
|---|---:|---:|---:|
| Low | 4,950 | 33% | 0 |
| Medium | 5,100 | 34% | 1 |
| High | 4,950 | 33% | 2 |

### Model inputs

| Feature | Description | Observed range / unit |
|---|---|---|
| `age` | Student age | 17–24 years |
| `attendance_pct` | Attendance percentage | 45–100% |
| `study_hours_per_week` | Weekly study hours | 2–40 hours |
| `previous_score` | Previous academic score | 25–100 |
| `assignment_completion_pct` | Assignment completion | 20–100% |
| `internal_assessment_score` | Internal assessment score | 20–100 |
| `participation_score` | Participation rating | 1–10 |
| `sleep_hours_per_day` | Daily sleep duration | 4–10 hours |
| `extracurricular_hours_per_week` | Extracurricular activity time | 0–18 hours |
| `failed_subjects` | Number of failed subjects | 0–5 |

`student_id` is excluded from training because it is an identifier. The target is `performance_category`. All ten numerical input features are initially retained and standardized using the training mean and standard deviation.

These ranges describe the supplied data and are used for prototype input validation; they are not universal bounds for students.

## Model evaluation

Experiments included a Logistic Regression baseline, an original two-hidden-layer ANN, early stopping, and a smaller ANN. The final compact network was chosen among the ANN candidates using validation macro F1.

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| Logistic Regression | **70.67%** | **0.7075** |
| Compact ANN (selected) | 70.53% | 0.7058 |

### Interpretation

- Logistic Regression slightly outperformed the selected ANN on the held-out test set. The difference in accuracy is about 0.13 percentage points (three predictions out of 2,250).
- The original ANN showed mild overfitting. Early stopping and a smaller architecture were explored to improve generalization.
- The ANN is retained to fulfill the neural-network learning objective, not because it is proven superior to the simpler baseline.
- Macro F1 gives equal weight to the three performance categories; class-specific recall and precision matter when considering academic-support use cases.

### Evaluation artifacts

- [Final baseline comparison](reports/final_results.csv)
- [Classification report](reports/classification_report.csv)
- [Confusion matrix](reports/confusion_matrix.png)

If generated in the notebook, the training curves are available as `reports/accuracy.png` and `reports/loss.png`.

## Tech stack

| Area | Technology |
|---|---|
| Language and environment | Python 3.11, uv |
| Data analysis and visualization | Pandas, NumPy, Matplotlib, Seaborn |
| Preprocessing and baseline | Scikit-learn |
| Neural network | TensorFlow and Keras |
| Model serialization | Keras native format and Joblib |
| User interface | Streamlit |
| Prediction API | FastAPI, Pydantic and Uvicorn |
| Development workflow | Jupyter Notebook, Git |

## Project structure

```text
student-performance-ann/
├── data/
│   └── student_data.csv              # Supplied dataset, if redistribution is authorized
├── notebooks/
│   └── ann_training.ipynb            # EDA, preprocessing, training and evaluation
├── models/
│   ├── student_performance.keras    # Final compact ANN
│   ├── scaler.pkl                   # Fitted numerical feature scaler
│   ├── baseline.pkl                 # Fitted Logistic Regression pipeline
│   └── metadata.json                # Feature order and class mapping
├── reports/
│   ├── final_results.csv
│   ├── classification_report.csv
│   ├── confusion_matrix.png
│   ├── accuracy.png                 # Training curves (if exported)
│   ├── loss.png
│   └── evaluation_report.md
├── inference.py                     # Shared prediction logic
├── test_inference.py                # Example inference smoke test
├── app.py                           # Streamlit user interface
├── api.py                           # FastAPI routes and request validation
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── README.md
```

## Getting started

### 1. Clone and install dependencies

```bash
git clone https://github.com/Raj-git07/student-performance-ann.git
cd student-performance-ann
uv sync
```

Python 3.11 is recommended to match the project environment. For runtime installation without uv, create a virtual environment and run `pip install -r requirements.txt`. Notebook execution additionally requires `ipykernel` if not already installed.

If the CSV is not distributed with the repository, obtain the authorized dataset and place it at `data/student_data.csv`. Only load saved Keras and Joblib artifacts from a trusted source.

### 2. Run the inference example

```bash
uv run python test_inference.py
```

Example returned by the trained compact ANN for the sample student:

```json
{
  "prediction": "High",
  "confidence": 0.948339,
  "probabilities": {
    "Low": 0.000360,
    "Medium": 0.051301,
    "High": 0.948339
  }
}
```

The values are rounded from the demonstrated local inference run. Minor numerical differences may occur across environments. The `confidence` field is the maximum softmax probability, not a calibrated guarantee.

### 3. Run the Streamlit application

```bash
uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), enter student details and click **Predict Performance**. The application displays the predicted category, maximum probability and all three class probabilities.

### 4. Run the FastAPI backend

In a separate terminal:

```bash
uv run uvicorn api:app --port 8000
```

Use `--reload` during local development if required.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Basic health check |
| POST | `/predict` | Validate input and return ANN predictions |

Interactive API documentation: [http://localhost:8000/docs](http://localhost:8000/docs)

Example request body for `POST /predict`:

```json
{
  "age": 20,
  "attendance_pct": 85,
  "study_hours_per_week": 20,
  "previous_score": 78,
  "assignment_completion_pct": 90,
  "internal_assessment_score": 75,
  "participation_score": 7,
  "sleep_hours_per_day": 7,
  "extracurricular_hours_per_week": 4,
  "failed_subjects": 0
}
```

A valid request returns the predicted class and class probabilities. Invalid input, such as attendance of 150%, is intended to return HTTP 422 according to the Pydantic schema. Test both cases through Swagger UI before deployment.

### 5. Reproduce training

Open `notebooks/ann_training.ipynb` in VS Code or Jupyter using the project virtual environment. Run the cells in order. Retraining can overwrite saved artifacts and may produce slightly different scores; preserve the final artifacts if reproducing experiments separately.

## Design decisions and limitations

- The baseline and neural network are evaluated on the same held-out test split for a fair comparison.
- Scaling is fitted on training data only, and the exact feature order is saved for inference.
- The model and scaler are loaded from disk rather than retrained for every prediction.
- Streamlit and FastAPI share a single inference implementation to reduce duplicated logic.
- The prototype uses a supplied structured dataset; real-world generalization, probability calibration, subgroup fairness and robustness have not been established.
- Performance categories should not be used alone to determine educational opportunities or deny support. Human review and appropriate data governance are essential in real applications.
- The services are designed for local demonstration. Cloud deployment, authentication, production monitoring and load testing are outside the current scope.

## Future improvements

- Compare additional tabular-data baselines and perform cross-validation.
- Analyze errors and class-specific recall, especially for the Low performance category.
- Evaluate probability calibration and subgroup performance before real-world use.
- Add automated API tests, batch inference, model versioning and structured logging.

## Author

**Raj Keshari** — B.Tech Electrical Engineering, NIT Srinagar  
[GitHub: Raj-git07](https://github.com/Raj-git07)
