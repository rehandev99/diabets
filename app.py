import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

st.title("Aplikasi Klasifikasi Diabetes (KNN)")
st.write("Aplikasi ini memprediksi apakah seseorang berpotensi menderita diabetes menggunakan algoritma KNN.")

# Load dataset
df = pd.read_csv("diabetes.csv")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Preprocess
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model setiap run app
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Input user
st.subheader("Masukkan Data Pasien")

preg = st.number_input("Kehamilan (Pregnancies)", 0, 20)
glucose = st.number_input("Glukosa", 0, 200)
bp = st.number_input("Tekanan Darah", 0, 150)
skin = st.number_input("Ketebalan Kulit", 0, 100)
insulin = st.number_input("Insulin", 0, 900)
bmi = st.number_input("BMI", 0.0, 70.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 4.0)
age = st.number_input("Usia", 1, 100)

data = [[preg, glucose, bp, skin, insulin, bmi, dpf, age]]

if st.button("Prediksi"):
    scaled = scaler.transform(data)
    result = model.predict(scaled)[0]

    st.subheader("Hasil Prediksi:")
    if result == 1:
        st.error("Pasien berpotensi diabetes.")
    else:
        st.success("Pasien tidak diabetes.")
