import streamlit as st
from inference import predict_performance

st.set_page_config(
    page_title="Student Performance Predictor",
    layout="wide"
)

st.title("Student Performance Predictor")

st.write(
    "Enter student information to estimate "
    "their expected performance category."
)
# Create input fields:
with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age", 17, 24, 20
        )

        attendance = st.slider(
            "Attendance (%)", 45.0, 100.0, 85.0
        )

        study_hours = st.slider(
            "Study Hours per Week", 2.0, 40.0, 20.0
        )

        previous_score = st.slider(
            "Previous Score", 25.0, 100.0, 78.0
        )

        assignments = st.slider(
            "Assignment Completion (%)", 20.0, 100.0, 90.0
        )

    with col2:

        internal_score = st.slider(
            "Internal Assessment Score", 20.0, 100.0, 75.0
        )

        participation = st.slider(
            "Participation Score", 1.0, 10.0, 7.0
        )

        sleep = st.slider(
            "Sleep Hours per Day", 4.0, 10.0, 7.0
        )

        extracurricular = st.slider(
            "Extracurricular Hours per Week", 0.0, 18.0, 4.0
        )

        failed_subjects = st.number_input(
            "Failed Subjects", 0, 5, 0
        )

    submitted = st.form_submit_button(
        "Predict Performance",
        use_container_width=True
    )
# Connect the frontend to the ANN:
if submitted:

    student = {
        "age": age,
        "attendance_pct": attendance,
        "study_hours_per_week": study_hours,
        "previous_score": previous_score,
        "assignment_completion_pct": assignments,
        "internal_assessment_score": internal_score,
        "participation_score": participation,
        "sleep_hours_per_day": sleep,
        "extracurricular_hours_per_week": extracurricular,
        "failed_subjects": failed_subjects
    }

    result = predict_performance(student)

    prediction = result["prediction"]
    confidence = result["confidence"]
# Display the results:
    st.divider()

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Performance Category", prediction)

    with col2:
        st.metric(
            "Model Confidence",
            f"{confidence:.2%}"
        )

    st.subheader("Class Probabilities")

    for label, probability in result["probabilities"].items():

        st.write(f"{label}: {probability:.2%}")

        st.progress(probability)

    if prediction == "Low":
        st.warning("Additional academic support may be helpful.")

    elif prediction == "Medium":
        st.info("The model predicts medium performance.")

    else:
        st.success("The model predicts high performance.")

    st.caption(
        "This is an educational prediction model, "
        "not a definitive assessment of student abilities."
    )