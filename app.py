
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦")

data = joblib.load("loan_model.pkl")

models = data["models"]
metadata = data["metadata"]

st.title("🏦 Loan Approval Prediction System")
st.write("Enter applicant details to predict loan approval.")

model_name = st.selectbox(
    "Select Machine Learning Model",
    list(models.keys())
)

input_data = {}

st.subheader("Applicant Details")

with st.form("loan_form"):
    col1, col2 = st.columns(2)

    for i, name in enumerate(metadata["feature_names"]):
        with (col1 if i % 2 == 0 else col2):

            if name in metadata["numeric_cols"]:
                default = metadata["numeric_defaults"][name]
                minimum = metadata["numeric_min"][name]
                maximum = metadata["numeric_max"][name]

                input_data[name] = st.number_input(
                    name.replace("_", " "),
                    min_value=float(minimum),
                    max_value=float(maximum),
                    value=float(default)
                )

            else:
                options = metadata["categories"][name]

                input_data[name] = st.selectbox(
                    name.replace("_", " "),
                    options
                )

    submit = st.form_submit_button("Predict Loan Status")

if submit:
    input_df = pd.DataFrame(
        [input_data],
        columns=metadata["feature_names"]
    )

    prediction = models[model_name].predict(input_df)[0]

    st.subheader("Prediction Result")

    if str(prediction) == "1":
        st.success("Loan Approved!")
    elif str(prediction) == "0":
        st.error("Loan Rejected!")
    else:
        st.info("Predicted Status: " + str(prediction))
