import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Salary Prediction",
    page_icon="💰",
    layout="wide"
)

st.title("💰 Salary Prediction using Linear Regression")
st.write(
    "Predict salary from years of experience using a Simple Linear Regression model."
)

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("Salary.csv")

uploaded_file = st.sidebar.file_uploader(
    "Upload Salary.csv (optional)",
    type=["csv"]
)

try:
    df = load_data(uploaded_file)
except FileNotFoundError:
    st.error("Salary.csv was not found. Upload the CSV file from the sidebar.")
    st.stop()

required_columns = {"YearsExperience", "Salary"}
if not required_columns.issubset(df.columns):
    st.error("CSV must contain these columns: YearsExperience and Salary")
    st.stop()

df = df[["YearsExperience", "Salary"]].dropna()

st.subheader("Dataset")
st.dataframe(df, use_container_width=True)

col1, col2, col3 = st.columns(3)
col1.metric("Rows", len(df))
col2.metric("Min Salary", f"{df['Salary'].min():,.0f}")
col3.metric("Max Salary", f"{df['Salary'].max():,.0f}")

X = df[["YearsExperience"]]
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")

m1, m2, m3, m4 = st.columns(4)
m1.metric("MAE", f"{mae:,.2f}")
m2.metric("MSE", f"{mse:,.2f}")
m3.metric("RMSE", f"{rmse:,.2f}")
m4.metric("R² Score", f"{r2:.4f}")

st.subheader("Regression Line")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X_train["YearsExperience"], y_train, label="Training Data")
ax.plot(
    X_train["YearsExperience"],
    model.predict(X_train),
    label="Regression Line"
)
ax.set_xlabel("Years of Experience")
ax.set_ylabel("Salary")
ax.set_title("Simple Linear Regression")
ax.legend()
st.pyplot(fig)

st.subheader("Salary Prediction")

experience = st.number_input(
    "Years of Experience",
    min_value=0.0,
    max_value=50.0,
    value=5.0,
    step=0.1
)

if st.button("Predict Salary"):
    prediction = model.predict(pd.DataFrame({"YearsExperience": [experience]}))[0]
    st.success(f"Predicted Salary: {prediction:,.2f}")

st.caption(
    "Model: Linear Regression | Train/Test Split: 80/20 | random_state=42"
)
