import pandas as pd
import joblib


# Load trained model
model = joblib.load(
    "models/student_performance_model.pkl"
)


# Example student
student = pd.DataFrame([
    {
        "school": "GP",
        "sex": "F",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 4,
        "Fedu": 4,
        "Mjob": "teacher",
        "Fjob": "services",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "yes",
        "famsup": "yes",
        "paid": "no",
        "activities": "no",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 1,
        "health": 3,
        "absences": 4,
        "G1": 12,
        "G2": 13
    }
])


# Predict final grade
prediction = model.predict(student)


print("=" * 50)
print("STUDENT PERFORMANCE PREDICTION")
print("=" * 50)

print(
    "Predicted Final Grade (G3):",
    round(prediction[0], 2)
)