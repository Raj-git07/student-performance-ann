from inference import predict_performance

student = {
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

print(predict_performance(student))