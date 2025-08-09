# app.py
import streamlit as st
import joblib
import numpy as np

# Load model
scaler = joblib.load("scaler.pkl")
model = joblib.load("iris_model.pkl")

st.title("🌸 Iris Flower Classifier")

st.write("Enter the flower measurements:")

sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 0.0)
sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 0.0)
petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 0.0)
petal_width = st.slider("Petal width (cm)", 0.1, 2.5, 0.0)

if st.button("Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    features = scaler.transform(features)
    prediction = model.predict(features)[0]
    labels = ['Setosa', 'Versicolor', 'Virginica']
    st.success(f"The model predicts: **{labels[prediction]}** 🌼")
