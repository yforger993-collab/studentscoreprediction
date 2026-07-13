import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor


# ----------------------------
# Load Dataset
# ----------------------------

df = pd.read_csv(
    "student_score_prediction_correct_cgpa_dataset_1000.csv"
)


# ----------------------------
# Encode Categorical Data
# ----------------------------

encoder_degree = LabelEncoder()
encoder_weak = LabelEncoder()
encoder_strong = LabelEncoder()


df["Degree"] = encoder_degree.fit_transform(df["Degree"])

df["Weak_Subject"] = encoder_weak.fit_transform(
    df["Weak_Subject"]
)

df["Strong_Subject"] = encoder_strong.fit_transform(
    df["Strong_Subject"]
)



# ----------------------------
# Features and Target
# ----------------------------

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



# ----------------------------
# Train Model
# ----------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


model.fit(X,y)



# ----------------------------
# Streamlit UI
# ----------------------------

st.title("🎓 Student Score Prediction System")

st.write(
    "Random Forest Regression Based CGPA Prediction"
)


degree = st.selectbox(
    "Select Degree",
    encoder_degree.classes_
)


study_hours = st.number_input(
    "Study Hours Per Day",
    0.0,
    15.0,
    5.0
)


past_cgpa = st.number_input(
    "Past Semester CGPA",
    0.0,
    10.0,
    7.0
)


backlogs = st.number_input(
    "Number of Backlogs",
    0,
    10,
    0
)


lab_marks = st.number_input(
    "Lab / Practical Marks",
    0.0,
    100.0,
    80.0
)


weak_subject = st.selectbox(
    "Weak Subject",
    encoder_weak.classes_
)


strong_subject = st.selectbox(
    "Strong Subject",
    encoder_strong.classes_
)



# ----------------------------
# Prediction
# ----------------------------

if st.button("Predict CGPA"):

    input_data = pd.DataFrame({

        "Degree":[
            encoder_degree.transform([degree])[0]
        ],

        "Study_Hours_Per_Day":[study_hours],

        "Past_Semester_Result_CGPA":[past_cgpa],

        "Number_of_Backlogs":[backlogs],

        "Lab_Practical_Marks":[lab_marks],

        "Weak_Subject":[
            encoder_weak.transform([weak_subject])[0]
        ],

        "Strong_Subject":[
            encoder_strong.transform([strong_subject])[0]
        ]

    })


    prediction = model.predict(input_data)[0]


    lower = round(prediction - 0.25,2)
    upper = round(prediction + 0.25,2)


    st.success(
        f"Predicted Next Semester CGPA Range: {lower} - {upper}"
    )


    # Graph

    graph_data = pd.DataFrame({

        "Semester":[
            "Current Semester",
            "Next Semester Prediction"
        ],

        "CGPA":[
            past_cgpa,
            prediction
        ]

    })


    fig, ax = plt.subplots()

    ax.bar(
        graph_data["Semester"],
        graph_data["CGPA"]
    )


    ax.set_ylim(0,10)

    ax.set_title(
        "Current CGPA vs Predicted CGPA"
    )

    ax.set_ylabel("CGPA")


    for i,value in enumerate(graph_data["CGPA"]):
        ax.text(
            i,
            value,
            str(round(value,2)),
            ha="center"
        )


    st.pyplot(fig)