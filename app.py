# Maharashtra Property Price Prediction App

import streamlit as st
import pickle
import numpy as np

st.set_page_config(
    page_title="Maharashtra Property Predictor",
    page_icon="🏠",
    layout="wide"
)

# Load model and encoder
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

# ---------- Custom CSS ----------
st.markdown("""
    <style>
        .main-title {
            font-size:40px;
            font-weight:700;
            color:#2E86C1;
        }
        .subtitle {
            font-size:18px;
            color:gray;
        }
        .prediction-box {
            background-color:#f0f2f6;
            padding:25px;
            border-radius:15px;
            text-align:center;
            font-size:24px;
            font-weight:600;
            color:#1B4F72;
        }
    </style>
""", unsafe_allow_html=True)

# ---------- Professional Hero Header ----------
st.markdown("""
    <style>
        .hero-container {
            text-align: center;
            padding-top: 30px;
            padding-bottom: 10px;
        }
        .hero-title {
            font-size: 52px;
            font-weight: 800;
            color: #1F4E79;
            margin-bottom: 10px;
        }
        .hero-subtitle {
            font-size: 20px;
            color: #6c757d;
            margin-bottom: 30px;
        }
    </style>

    <div class="hero-container">
        <div class="hero-title">🏠 Maharashtra Property Price Predictor</div>
        <div class="hero-subtitle">
            Smart Real Estate Valuation Powered by Machine Learning
        </div>
    </div>
""", unsafe_allow_html=True)


# ---------- Sidebar Inputs ----------
st.sidebar.header("Enter Property Details")

city = st.sidebar.selectbox("Select Region", encoder.classes_)

sqft = st.sidebar.number_input(
    "Area (Square Feet)",
    min_value=300,
    max_value=10000,
    value=800
)

bhk = st.sidebar.number_input(
    "Number of Bedrooms (BHK)",
    min_value=1,
    max_value=10,
    value=2
)

bathroom = st.sidebar.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

predict_btn = st.sidebar.button("Predict Price")

# ---------- Main Layout ----------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Property Summary")
    st.write(f"**Region:** {city}")
    st.write(f"**Area:** {sqft} sqft")
    st.write(f"**Bedrooms:** {bhk}")
    st.write(f"**Bathrooms:** {bathroom}")

with col2:
    st.subheader("Prediction Result")

    if predict_btn:
        city_encoded = encoder.transform([city])[0]
        input_data = np.array([[city_encoded, sqft, bhk, bathroom]])
        prediction = model.predict(input_data)

        st.markdown(
            f'<div class="prediction-box">Estimated Price: ₹ {int(prediction[0]):,}</div>',
            unsafe_allow_html=True
        )
    else:
        st.info("Enter property details in the sidebar and click Predict.")

st.divider()

st.caption("Model trained on Maharashtra real estate dataset | Made by : Jatin Sapkal")
