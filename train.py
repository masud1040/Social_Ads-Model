# ===============================
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle


# ===============================
# 2. Load Dataset
# ===============================
df = pd.read_csv("Social_Network_Ads.csv")

print("First 5 rows of the dataset:")
print(df.head())

print("Dataset Shape (Rows, Columns):")
print(df.shape)


# ===============================
# 3. Drop Irrelevant Column
# ===============================
df = df.drop(columns=["User ID"])

print("Missing values per column:")
print(df.isnull().sum())


# ===============================
# 4. Feature & Target Split
# ===============================
X = df.drop("Purchased", axis=1)
y = df["Purchased"]


# ===============================
# 5. Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ===============================
# 6. Preprocessing Pipeline
# ===============================
categorical_features = ["Gender"]
numerical_features = ["Age", "EstimatedSalary"]

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ===============================
# 7. Full Model Pipeline
# ===============================
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])


# ===============================
# 8. Cross-Validation
# ===============================
cv_scores = cross_val_score(
    model_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("Cross-Validation Accuracy Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())
print("Standard Deviation:", cv_scores.std())


# ===============================
# 9. Hyperparameter Tuning
# ===============================
param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 10],
    "classifier__min_samples_split": [2, 5]
}

grid = GridSearchCV(
    model_pipeline,
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("Best CV Score:", grid.best_score_)
print("Best Parameters:", grid.best_params_)


# ===============================
# 10. Best Model Selection
# ===============================
best_model = grid.best_estimator_


# ===============================
# 11. Model Evaluation
# ===============================
y_pred = best_model.predict(X_test)

print("Accuracy Score:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)


# ===============================
# 12. Save Final Model
# ===============================
with open("final_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("Model saved as final_model.pkl")
