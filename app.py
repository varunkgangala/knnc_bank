import streamlit as st
import pandas as pd
import joblib

from src.predict import predict_customer
from src.visualization import *

st.set_page_config(
    page_title="Bank Marketing KNN",
    layout="wide"
)

df = pd.read_csv("data/bank.csv")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "EDA",
        "Prediction"
    ]
)

if page == "Home":

    st.title(
        "Bank Marketing Deposit Prediction"
    )

    st.write(df.head())

    st.write(
        "Predict whether a customer subscribes to a term deposit."
    )

elif page == "EDA":

    st.title("Exploratory Data Analysis")

    st.pyplot(
        target_distribution(df)
    )

    st.pyplot(
        age_distribution(df)
    )

    st.pyplot(
        balance_distribution(df)
    )

    st.pyplot(
        job_analysis(df)
    )

    st.pyplot(
        correlation_heatmap(df)
    )

elif page == "Prediction":

    st.title("Prediction")

    age = st.number_input(
        "Age",
        18,
        100
    )

    balance = st.number_input(
        "Balance"
    )

    job = st.selectbox(
        "Job",
        sorted(df["job"].unique())
    )

    marital = st.selectbox(
        "Marital",
        sorted(df["marital"].unique())
    )

    education = st.selectbox(
        "Education",
        sorted(df["education"].unique())
    )

    default = st.selectbox(
        "Default",
        ["yes","no"]
    )

    housing = st.selectbox(
        "Housing",
        ["yes","no"]
    )

    loan = st.selectbox(
        "Loan",
        ["yes","no"]
    )

    contact = st.selectbox(
        "Contact",
        sorted(df["contact"].unique())
    )

    day = st.number_input(
        "Day",
        1,
        31
    )

    month = st.selectbox(
        "Month",
        sorted(df["month"].unique())
    )

    duration = st.number_input(
        "Duration"
    )

    campaign = st.number_input(
        "Campaign",
        1
    )

    pdays = st.number_input(
        "Pdays",
        -1
    )

    previous = st.number_input(
        "Previous",
        0
    )

    poutcome = st.selectbox(
        "Poutcome",
        sorted(df["poutcome"].unique())
    )

    if st.button("Predict"):

        sample = {
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": day,
            "month": month,
            "duration": duration,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome
        }

        pred, prob = predict_customer(
            sample
        )

        if pred == 1:
            st.success(
                "Likely to Subscribe"
            )
        else:
            st.error(
                "Not Likely to Subscribe"
            )

        st.write(
            f"Probability: {prob:.2%}"
        )