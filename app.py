import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

# Load dataset
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# UI Streamlit
st.title("🌸 Prediksi Bunga dengan Decision Tree (Iris Dataset)")

sepal_length = st.slider("Sepal Length", float(X["sepal length (cm)"].min()), float(X["sepal length (cm)"].max()))
sepal_width = st.slider("Sepal Width", float(X["sepal width (cm)"].min()), float(X["sepal width (cm)"].max()))
petal_length = st.slider("Petal Length", float(X["petal length (cm)"].min()), float(X["petal length (cm)"].max()))
petal_width = st.slider("Petal Width", float(X["petal width (cm)"].min()), float(X["petal width (cm)"].max()))

# Prediksi
input_data = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]], columns=X.columns)
prediction = model.predict(input_data)
pred_name = iris.target_names[prediction[0]]

if st.button("Prediksi"):
    st.success(f"Hasil Prediksi: **{pred_name}**")
