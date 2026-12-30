# User Churn Prediction & Autonomous Retention Agent

An end-to-end machine learning and agentic AI system built on the Kaggle Telco Customer Churn dataset (`7,043` customer records) to predict subscription churn and autonomously execute retention workflows using **LangChain** and **Gemini**.

## Architecture

```text
Telco Churn CSV -> Data Cleaning & Encoding -> Train/Test Split -> SMOTE (Train Only)
-> Random Forest Classifier (serialized with Pickle) -> Churn Probability Check (>= 50%)
-> Gemini Tool-Calling Agent (Plan Offer -> Draft Email -> Log Ticket) -> Streamlit UI

userchurn/
├── app/
│   ├── agent.py              # Gemini + LangChain autonomous tool-calling agent
│   └── app.py                # Interactive Streamlit demo dashboard
├── data/
│   └── raw/
│       └── telcouserchurn.csv
├── notebooks/
│   ├── churn_prediction.ipynb
│   ├── customer_churn_model.pkl
│   └── encoders.pkl
├── .gitignore
├── README.md
└── requirements.txt
