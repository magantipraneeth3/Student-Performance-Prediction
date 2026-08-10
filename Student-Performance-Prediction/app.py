cat > app.py <<'PY'
from flask import Flask, render_template, request
import pandas as pd
import joblib


# ==========================================
# CREATE FLASK APPLICATION
# ==========================================

app = Flask(__name__)


# ==========================================
# LOAD TRAINED MACHINE LEARNING MODEL
# ==========================================

MODEL_PATH = "models/student_performance_model.pkl"

model = joblib.load(MODEL_PATH)


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # --------------------------------------
        # GET DATA FROM HTML FORM
        # --------------------------------------

        student = {
            "school": request.form["school"],
            "sex": request.form["sex"],
            "age": int(request.form["age"]),
            "address": request.form["address"],
            "famsize": request.form["famsize"],
            "Pstatus": request.form["Pstatus"],

            "Medu": int(request.form["Medu"]),
            "Fedu": int(request.form["Fedu"]),

            "Mjob": request.form["Mjob"],
            "Fjob": request.form["Fjob"],
            "reason": request.form["reason"],
            "guardian": request.form["guardian"],

            "traveltime": int(request.form["traveltime"]),
            "studytime": int(request.form["studytime"]),
            "failures": int(request.form["failures"]),

            "schoolsup": request.form["schoolsup"],
            "famsup": request.form["famsup"],
            "paid": request.form["paid"],
            "activities": request.form["activities"],
            "nursery": request.form["nursery"],
            "higher": request.form["higher"],
            "internet": request.form["internet"],
            "romantic": request.form["romantic"],

            "famrel": int(request.form["famrel"]),
            "freetime": int(request.form["freetime"]),
            "goout": int(request.form["goout"]),
            "Dalc": int(request.form["Dalc"]),
            "Walc": int(request.form["Walc"]),
            "health": int(request.form["health"]),
            "absences": int(request.form["absences"]),

            "G1": int(request.form["G1"]),
            "G2": int(request.form["G2"])
        }


        # --------------------------------------
        # CONVERT INPUT TO DATAFRAME
        # --------------------------------------

        input_data = pd.DataFrame([student])


        # --------------------------------------
        # MAKE PREDICTION
        # --------------------------------------

        prediction = model.predict(input_data)[0]


        # --------------------------------------
        # KEEP GRADE BETWEEN 0 AND 20
        # --------------------------------------

        prediction = max(0, min(20, prediction))


        # --------------------------------------
        # PERFORMANCE CATEGORY
        # --------------------------------------

        if prediction >= 16:

            performance = "Excellent"

        elif prediction >= 12:

            performance = "Good"

        elif prediction >= 10:

            performance = "Average"

        else:

            performance = "Needs Improvement"


        # --------------------------------------
        # DISPLAY RESULT
        # --------------------------------------

        return render_template(
            "index.html",
            prediction=round(prediction, 2),
            performance=performance
        )


    except Exception as e:

        # --------------------------------------
        # DISPLAY ERROR
        # --------------------------------------

        return render_template(
            "index.html",
            error=str(e)
        )


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
PY