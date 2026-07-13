import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("student_score_prediction_correct_cgpa_dataset_1000.csv")


# Display data
print(df.head())


# -----------------------------
# Convert Text Data into Numbers
# -----------------------------

encoder = LabelEncoder()

categorical_columns = [
    "Degree",
    "Weak_Subject",
    "Strong_Subject"
]

for col in categorical_columns:
    df[col] = encoder.fit_transform(df[col])


# -----------------------------
# Features and Target
# -----------------------------

X = df[
    [
        "Degree",
        "Study_Hours_Per_Day",
        "Past_Semester_Result_CGPA",
        "Number_of_Backlogs",
        "Lab_Practical_Marks",
        "Weak_Subject",
        "Strong_Subject"
    ]
]

y = df["Next_Sem_Predicted_Result_CGPA"]


# -----------------------------
# Split Dataset
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# Create Random Forest Model
# -----------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# Train Model

model.fit(X_train, y_train)


# -----------------------------
# Model Evaluation
# -----------------------------

prediction = model.predict(X_test)


mae = mean_absolute_error(y_test, prediction)

rmse = np.sqrt(
    mean_squared_error(y_test, prediction)
)

r2 = r2_score(y_test, prediction)


print("Model Performance")
print("-----------------")
print("MAE :", round(mae,2))
print("RMSE:", round(rmse,2))
print("R2 Score:", round(r2,2))


# -----------------------------
# Predict New Student Score
# -----------------------------

new_student = pd.DataFrame({

    "Degree":[1],
    "Study_Hours_Per_Day":[6],
    "Past_Semester_Result_CGPA":[7.8],
    "Number_of_Backlogs":[1],
    "Lab_Practical_Marks":[85],
    "Weak_Subject":[2],
    "Strong_Subject":[5]

})


result = model.predict(new_student)[0]


# -----------------------------
# Show CGPA Range
# -----------------------------

lower = round(result - 0.25,2)
upper = round(result + 0.25,2)


if lower < 0:
    lower = 0

if upper > 10:
    upper = 10


print("\nPrediction Result")
print("-----------------")

print(
    "Predicted Next Semester CGPA Range:",
    lower,
    "-",
    upper
)


print(
    "\nNote:"
    "\nThis prediction is generated using Machine Learning."
    "\nThe model can make mistakes because predictions depend on training data quality and student performance patterns."
)

