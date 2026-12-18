from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict
from inference import predict_performance

app = FastAPI()


class StudentInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    age: int = Field(ge=17, le=24)

    attendance_pct: float = Field(ge=45, le=100)

    study_hours_per_week: float = Field(ge=2, le=40)

    previous_score: float = Field(ge=25, le=100)

    assignment_completion_pct: float = Field(ge=20, le=100)

    internal_assessment_score: float = Field(ge=20, le=100)

    participation_score: float = Field(ge=1, le=10)

    sleep_hours_per_day: float = Field(ge=4, le=10)

    extracurricular_hours_per_week: float = Field(ge=0, le=18)

    failed_subjects: int = Field(ge=0, le=5)


@app.get("/")
def home():
    return {
        "message": "Student Performance Prediction API"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

@app.post("/predict")
def predict(student: StudentInput):

    student_data = student.model_dump()

    result = predict_performance(student_data)

    return result