import re
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="ASSCAT Student Workload & Stress Analytics", page_icon="📊", layout="wide")

st.title("ASSCAT Student Workload & Stress Analytics")
st.caption("Predicting Student Stress Levels Based on Academic Workload at ASSCAT")

DEFAULT_FILE = "asscat_student_stress_survey_anonymized.csv"

@st.cache_data
def load_data(file_bytes=None):
    if file_bytes is None:
        data = pd.read_csv(DEFAULT_FILE)
    else:
        data = pd.read_csv(io.BytesIO(file_bytes))
    return data

def find_col(df, starts):
    for c in df.columns:
        if any(c.lower().startswith(s.lower()) for s in starts):
            return c
    return None

def normalize_course(v):
    s = str(v).strip().upper()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("BSIS", "BSIS ")
    s = re.sub(r"\bBSIS\s*(\d+[A-Z])\b", r"BSIS \1", s)
    return s.strip()

def clean_category(v):
    s = str(v).strip()
    if ";" in s:
        s = " / ".join(x.strip() for x in s.split(";") if x.strip())
    return s

uploaded = st.sidebar.file_uploader("Upload updated survey CSV (optional)", type=["csv"])
try:
    raw = load_data(uploaded.getvalue() if uploaded else None)
except Exception as e:
    st.error(f"Could not load the CSV file: {e}")
    st.stop()

# Remove personal identifiers if an uploaded source still contains them.
data = raw.drop(columns=[c for c in raw.columns if c.strip().lower() in ["name", "timestamp", "email", "student number"]], errors="ignore").copy()

course_col = find_col(data, ["Course&Year", "Course & Year", "course"])
if course_col:
    data[course_col] = data[course_col].astype(str).map(normalize_course)

# Identify columns from the questionnaire.
study_col = find_col(data, ["How many hours"])
assignment_col = find_col(data, ["How often do you receive assignments"])
projects_col = find_col(data, ["How many projects"])
quiz_col = find_col(data, ["How often do you have quizzes"])
deadline_col = find_col(data, ["How often do you experience multiple academic deadlines"])
pressure_col = find_col(data, ["How often do you feel pressured"])
overwhelmed_col = find_col(data, ["How often do you feel overwhelmed"])
time_col = find_col(data, ["How often does your academic workload make it difficult"])
overlap_col = find_col(data, ["How often do you feel stressed when several"])
target_col = find_col(data, ["How would you describe your current stress level"])
stress_freq_col = find_col(data, ["How often do you experience stress because"])
affect_col = find_col(data, ["Do you think your academic workload"])
manage_col = find_col(data, ["How well can you manage"])

required = [study_col, assignment_col, projects_col, quiz_col, deadline_col, target_col]
if any(c is None for c in required):
    st.error("The uploaded CSV does not contain all required survey columns. Please use the survey CSV exported from your ASSCAT Google Form.")
    st.stop()

for c in data.select_dtypes(include="object").columns:
    data[c] = data[c].map(clean_category)

# Dashboard filters
st.sidebar.header("Dashboard Filters")
if course_col:
    course_options = sorted(data[course_col].dropna().unique().tolist())
    selected_courses = st.sidebar.multiselect("Course / Year", course_options, default=course_options)
    filtered = data[data[course_col].isin(selected_courses)].copy()
else:
    filtered = data.copy()

# KPI row
stress_counts = filtered[target_col].astype(str).str.strip().value_counts()
total = len(filtered)
avg_study = filtered[study_col].value_counts()
study_order = ["Less than 1 hour", "1–2 hours", "3–4 hours", "5–6 hours", "More than 6 hours"]
study_rank = {v:i for i,v in enumerate(study_order)}
study_mode = sorted(avg_study.index, key=lambda x: study_rank.get(x, 99))
most_common_study = avg_study.index[0] if len(avg_study) else "—"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Survey Responses", f"{total}")
c2.metric("High Stress", f"{int(stress_counts.get('High', 0))}")
c3.metric("Moderate Stress", f"{int(stress_counts.get('Moderate', 0))}")
c4.metric("Most Common Study Time", most_common_study)

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Stress Level Distribution")
    stress_df = stress_counts.rename_axis("Stress Level").reset_index(name="Students")
    if not stress_df.empty:
        fig = px.pie(stress_df, names="Stress Level", values="Students", hole=0.45)
        st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Academic Workload Overview")
    workload_cols = [("Assignments", assignment_col), ("Quizzes / Exams", quiz_col), ("Multiple Deadlines", deadline_col)]
    workload_rows = []
    for label, col in workload_cols:
        vc = filtered[col].value_counts()
        for response, count in vc.items():
            workload_rows.append({"Workload Factor": label, "Response": response, "Students": count})
    if workload_rows:
        fig = px.bar(pd.DataFrame(workload_rows), x="Workload Factor", y="Students", color="Response", barmode="group")
        st.plotly_chart(fig, use_container_width=True)

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Stress Level by Course / Year")
    if course_col:
        by_course = filtered.groupby([course_col, target_col]).size().reset_index(name="Students")
        fig = px.bar(by_course, x=course_col, y="Students", color=target_col, barmode="stack")
        fig.update_layout(xaxis_title="Course / Year", yaxis_title="Number of Students")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Course / Year column not found.")
with right:
    st.subheader("Study Hours by Stress Level")
    by_study = filtered.groupby([study_col, target_col]).size().reset_index(name="Students")
    fig = px.bar(by_study, x=study_col, y="Students", color=target_col, barmode="group")
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Data Mining: Stress-Level Classification")
st.write("The model uses academic-workload indicators only. Self-reported stress questions are excluded from model inputs to reduce target leakage.")

# Predictors focus on workload features, not stress-symptom questions.
feature_cols = [c for c in [study_col, assignment_col, projects_col, quiz_col, deadline_col, manage_col] if c]
model_data = data[feature_cols + [target_col]].dropna().copy()
model_data[target_col] = model_data[target_col].astype(str).str.strip()
valid_classes = model_data[target_col].value_counts()
model_data = model_data[model_data[target_col].isin(valid_classes[valid_classes >= 2].index)]

if model_data[target_col].nunique() < 2 or len(model_data) < 10:
    st.warning("There are not enough labeled responses in at least two stress categories to train and evaluate a classification model.")
else:
    X = model_data[feature_cols].astype(str)
    y = model_data[target_col]
    cat_features = feature_cols
    prep = ColumnTransformer([("categorical", OneHotEncoder(handle_unknown="ignore"), cat_features)])
    clf = Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"))])
    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=stratify)
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        acc = accuracy_score(y_test, pred)
        m1, m2 = st.columns(2)
        m1.metric("Holdout Accuracy", f"{acc:.1%}")
        m2.metric("Test Records", f"{len(y_test)}")
        labels = sorted(y.unique())
        cm = confusion_matrix(y_test, pred, labels=labels)
        cm_df = pd.DataFrame(cm, index=labels, columns=labels)
        st.caption("Confusion matrix: rows are actual categories; columns are predicted categories.")
        st.dataframe(cm_df, use_container_width=True)
        st.text("Classification report")
        st.code(classification_report(y_test, pred, labels=labels, zero_division=0))
        if counts.min() < 5:
            st.warning("One or more stress categories have very few examples. In particular, the model's performance for rare categories may be unreliable. Collect more responses across all stress levels before making strong conclusions.")
    except Exception as e:
        st.warning(f"Model could not be evaluated with the current data split: {e}")

    st.subheader("Try a Workload-Based Prediction")
    st.caption("Enter workload details to estimate a survey-based stress category. This is not a medical diagnosis.")
    with st.form("prediction_form"):
        pcols = st.columns(2)
        options = {
            study_col: ["Less than 1 hour", "1–2 hours", "3–4 hours", "5–6 hours", "More than 6 hours"],
            assignment_col: ["Rarely", "Sometimes", "Often", "Very Often", "Always"],
            projects_col: ["1 project", "2 projects", "3 projects", "4 or more projects"],
            quiz_col: ["Rarely", "Sometimes", "Often", "Very Often", "Always"],
            deadline_col: ["Never", "Rarely", "Sometimes", "Often", "Always"],
        }
        if manage_col:
            options[manage_col] = ["Very Well", "Well", "Fair", "Poor", "Very Poor"]
        values = {}
        for i, col in enumerate(feature_cols):
            with pcols[i % 2]:
                defaults = options.get(col, sorted(data[col].dropna().astype(str).unique().tolist()))
                values[col] = st.selectbox(col, defaults, key=f"pred_{i}")
        submitted = st.form_submit_button("Predict Stress Category")
    if submitted:
        try:
            clf.fit(X, y)
            result = clf.predict(pd.DataFrame([values]).astype(str))[0]
            st.success(f"Estimated self-reported stress category: {result}")
            st.caption("Prediction is based on patterns in this survey dataset and should be interpreted cautiously.")
        except Exception as e:
            st.error(f"Could not generate prediction: {e}")

st.divider()
with st.expander("View anonymized survey data"):
    st.dataframe(filtered, use_container_width=True)
    st.download_button("Download filtered data as CSV", filtered.to_csv(index=False).encode("utf-8-sig"), "asscat_filtered_anonymized.csv", "text/csv")

st.caption("Research note: results reflect voluntary, self-reported survey responses. This tool does not diagnose stress or any mental-health condition.")
