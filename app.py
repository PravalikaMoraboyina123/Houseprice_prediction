import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="HouseVision AI", layout="wide")

# ---------------- LOAD MODEL ----------------
model = joblib.load("house_model.pkl")
scaler = joblib.load("scaler.pkl")

df = pd.read_csv("dataset.csv")

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------
st.sidebar.title("🏠 HouseVision AI")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Predict", "Analytics", "History"]
)

# ===================================================
# ===================================================
# HOME
# ===================================================
# ===================================================
# HOME (CyberShield Style Layout)
# ===================================================
if page == "Home":

    st.markdown("""
        <style>
        .hero-title {
            font-size: 48px;
            font-weight: 700;
            margin-bottom: 10px;
        }
        .hero-sub {
            font-size: 18px;
            color: #9aa4b2;
            margin-bottom: 30px;
        }
        .feature-box {
            text-align: center;
            padding: 20px;
        }
        .feature-title {
            font-size: 20px;
            font-weight: 600;
            margin-top: 10px;
        }
        .feature-desc {
            font-size: 14px;
            color: #9aa4b2;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown(
        "<div class='hero-title'>🏠 HouseVision AI</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='hero-sub'>AI-powered property valuation platform designed to analyze housing features and estimate accurate market prices.</div>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
            <div class='feature-box'>
                <div style='font-size:40px;'>📊</div>
                <div class='feature-title'>Smart Price Estimation</div>
                <div class='feature-desc'>
                Uses trained regression models to predict house prices accurately.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class='feature-box'>
                <div style='font-size:40px;'>🤖</div>
                <div class='feature-title'>Machine Learning Model</div>
                <div class='feature-desc'>
                Built using cleaned housing data with scaling and transformation.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div class='feature-box'>
                <div style='font-size:40px;'>📈</div>
                <div class='feature-title'>Interactive Analytics</div>
                <div class='feature-desc'>
                Visualize price distribution and property trends dynamically.
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.info("👉 Navigate to 'Predict' to estimate house prices instantly.")

# ===================================================
# PREDICT
# ===================================================
elif page == "Predict":

    st.title("🔮 Predict House Price")

    col1, col2 = st.columns(2)

    with col1:
        bedrooms = st.number_input("Number of Bedrooms", 1, 10, 3)
        bathrooms = st.number_input("Number of Bathrooms", 1, 10, 2)
        living_area = st.number_input("Living Area (sq ft)", 200, 10000, 1500)
        floors = st.number_input("Number of Floors", 1, 5, 2)

    with col2:
        grade = st.number_input("Grade of House", 1, 13, 7)
        basement = st.number_input("Basement Area", 0, 5000, 500)
        condition = st.number_input("Condition of House", 1, 5, 3)

    if st.button("Predict Price 🚀"):

        input_data = np.array([[
            bedrooms,
            bathrooms,
            living_area,
            floors,
            grade,
            basement,
            condition
        ]])

        input_scaled = scaler.transform(input_data)

        prediction_log = model.predict(input_scaled)[0]
        prediction = np.expm1(prediction_log)

        st.session_state.history.append(prediction)

        st.success(f"Estimated Price: ₹ {prediction:,.0f}")

# ===================================================
# ANALYTICS
# ===================================================
elif page == "Analytics":

    st.title("📊 Dataset Analytics")

    fig1 = px.histogram(df, x="Price", nbins=50,
                        title="Price Distribution")
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.scatter(df,
                      x="living area",
                      y="Price",
                      title="Living Area vs Price")
    st.plotly_chart(fig2, use_container_width=True)

# ===================================================
# HISTORY
# ===================================================
elif page == "History":

    st.title("📜 Prediction History")

    if len(st.session_state.history) == 0:
        st.info("No predictions yet.")
    else:
        history_df = pd.DataFrame({
            "Predicted Price ₹": st.session_state.history
        })
        st.dataframe(history_df)