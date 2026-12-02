# ASSCAT Student Workload & Stress Analytics Dashboard

## Included files
- `app.py` — Streamlit dashboard source code
- `asscat_student_stress_survey_anonymized.csv` — survey data with names and timestamps removed
- `requirements.txt` — Python packages needed

## Run on a laptop/PC
1. Install Python 3.10 or newer from https://www.python.org/downloads/
2. Extract this ZIP folder.
3. Open Terminal / Command Prompt inside the extracted folder.
4. Install dependencies:

   `pip install -r requirements.txt`

5. Start the dashboard:

   `streamlit run app.py`

6. A browser tab should open with the dashboard. If it does not, copy the local URL shown in the terminal (usually http://localhost:8501).

## Notes
- The dashboard starts with the anonymized CSV included in this folder.
- You can upload a newer CSV from the sidebar.
- Names and timestamps were removed from the supplied survey export.
- The prediction model uses workload indicators (study hours, assignments, project count, quizzes/exams, deadline frequency, and workload management). It excludes the stress-symptom questions from model inputs to reduce target leakage.
- The supplied data has a small number of Low-stress responses compared with Moderate and High. Model performance for the Low category may be unreliable. Collect more balanced real responses and validate the model with your adviser.
- The prediction is a survey-based category estimate, not a medical diagnosis.
