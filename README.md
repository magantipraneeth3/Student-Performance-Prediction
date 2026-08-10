# Student Performance Prediction

A machine learning web application that predicts a student's final academic performance using demographic, family, educational, and academic information.

## Project Overview

This project uses the Student Performance dataset to analyze factors that influence student grades and predict the final grade (G3) using machine learning.

The project includes:

* Data analysis
* Data visualization
* Data preprocessing
* Machine learning model training
* Model optimization using Grid Search
* Trained model serialization
* Flask web application
* Student performance prediction

## Dataset

The dataset contains **395 student records and 33 features**.

The features include:

* Student demographics
* Family information
* Study habits
* Previous academic grades
* Absences
* Social and educational factors

The target variable is **G3**, the student's final grade.

## Machine Learning

Multiple machine learning approaches were evaluated, with an optimized Gradient Boosting model selected for prediction.

### Model Performance

* Cross-validation R²: **0.8968**
* Test MAE: **1.1456**
* Test RMSE: **2.021**
* Test R²: **0.8008**

## Data Analysis

The project performs exploratory data analysis including:

* Final grade distribution
* Study time vs final grade
* Absences vs final grade
* G1 vs G3 relationship
* G2 vs G3 relationship
* Correlation analysis

The analysis is implemented in `analysis.py`.

## Web Application

The Flask application provides a web interface where users can enter student information and receive a predicted final grade.

Run the application:

```bash
python app.py
```

Then open:

http://127.0.0.1:5000

## Project Structure

```text
Student-Performance-Prediction/
├── app.py
├── analysis.py
├── prediction.py
├── preprocess.py
├── train_model.py
├── grid_search.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
├── models/
└── templates/
    └── index.html
```

## Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Flask
* Joblib

## Running the Project

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python analysis.py
```

Run the Flask application:

```bash
python app.py
```

## Author

**Maganti Praneeth Sri Satya Chowdary**
