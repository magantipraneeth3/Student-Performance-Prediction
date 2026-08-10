import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "data/studengtdata.csv",
    sep=";"
)

print("Dataset:", df.shape)


# ==========================================
# 2. REMOVE DUPLICATES
# ==========================================

df = df.drop_duplicates()


# ==========================================
# 3. FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["G3"])
y = df["G3"]


# ==========================================
# 4. IDENTIFY FEATURES
# ==========================================

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()


# ==========================================
# 5. PREPROCESSING
# ==========================================

numerical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ==========================================
# 6. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ==========================================
# 7. GRADIENT BOOSTING PIPELINE
# ==========================================

pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            GradientBoostingRegressor(
                random_state=42
            )
        )
    ]
)


# ==========================================
# 8. HYPERPARAMETER GRID
# ==========================================

param_grid = {

    "model__n_estimators": [
        100,
        200,
        300
    ],

    "model__learning_rate": [
        0.01,
        0.05,
        0.1
    ],

    "model__max_depth": [
        2,
        3,
        4
    ],

    "model__min_samples_split": [
        2,
        5
    ]
}


# ==========================================
# 9. GRID SEARCH
# ==========================================

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    verbose=1
)


print("\nStarting Grid Search...")

grid_search.fit(
    X_train,
    y_train
)


# ==========================================
# 10. BEST PARAMETERS
# ==========================================

print("\n" + "=" * 60)
print("BEST PARAMETERS")
print("=" * 60)

print(
    grid_search.best_params_
)


# ==========================================
# 11. BEST CROSS VALIDATION SCORE
# ==========================================

print("\nBest Cross-Validation R2:")

print(
    round(
        grid_search.best_score_,
        4
    )
)


# ==========================================
# 12. TEST SET EVALUATION
# ==========================================

best_model = grid_search.best_estimator_

y_pred = best_model.predict(
    X_test
)


mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)


print("\n" + "=" * 60)
print("OPTIMIZED MODEL PERFORMANCE")
print("=" * 60)

print("MAE :", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2  :", round(r2, 4))


# ==========================================
# 13. SAVE OPTIMIZED MODEL
# ==========================================

joblib.dump(
    best_model,
    "models/student_performance_model.pkl"
)

print("\nOptimized model saved successfully!")

print(
    "models/student_performance_model.pkl"
)