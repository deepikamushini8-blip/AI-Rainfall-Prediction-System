import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="AI Rainfall Prediction",
    page_icon="🌧️",
    layout="centered"
)

# -----------------------------
# Load trained model
# -----------------------------
try:
    model = joblib.load("rainfall_model.pkl")
except FileNotFoundError:
    st.error("❌ rainfall_model.pkl not found.")
    st.stop()

# -----------------------------
# Title
# -----------------------------
st.title("🌧️ AI-Based Rainfall Prediction System")
st.write("Enter today's weather information to predict whether it will rain tomorrow.")

st.divider()

# -----------------------------
# Weather inputs
# -----------------------------
st.subheader("🌤️ Enter Weather Information")

col1, col2 = st.columns(2)

with col1:
    min_temp = st.number_input(
        "Minimum Temperature (°C)",
        value=13.4,
        key="min_temp"
    )

    max_temp = st.number_input(
        "Maximum Temperature (°C)",
        value=25.0,
        key="max_temp"
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        value=0.0,
        min_value=0.0,
        key="rainfall"
    )

    wind_gust = st.number_input(
        "Wind Gust Speed (km/h)",
        value=39.0,
        min_value=0.0,
        key="wind_gust"
    )

    humidity_3pm = st.number_input(
        "Humidity at 3 PM (%)",
        value=50.0,
        min_value=0.0,
        max_value=100.0,
        key="humidity_3pm"
    )

with col2:
    pressure_3pm = st.number_input(
        "Pressure at 3 PM (hPa)",
        value=1010.0,
        key="pressure_3pm"
    )

    temp_3pm = st.number_input(
        "Temperature at 3 PM (°C)",
        value=24.0,
        key="temp_3pm"
    )

    sunshine = st.number_input(
        "Sunshine (hours)",
        value=7.0,
        min_value=0.0,
        max_value=24.0,
        key="sunshine"
    )

    wind_speed_3pm = st.number_input(
        "Wind Speed at 3 PM (km/h)",
        value=20.0,
        min_value=0.0,
        key="wind_speed_3pm"
    )

st.divider()

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Rainfall", use_container_width=True):

    # IMPORTANT:
    # These must be in the SAME ORDER as the
    # features used when training the model.

    weather = pd.DataFrame([[
        min_temp,
        max_temp,
        rainfall,
        wind_gust,
        sunshine,
        humidity_3pm,
        pressure_3pm,
        temp_3pm,
        wind_speed_3pm
    ]])

    # Prediction
    prediction = model.predict(weather)[0]

    # Probability
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(weather)[0]

        # Probability of class 1 (Rain)
        if len(probabilities) > 1:
            rain_probability = probabilities[1]
        else:
            rain_probability = probabilities[0]
    else:
        rain_probability = 1.0 if prediction == 1 else 0.0

    # -----------------------------
    # Display result
    # -----------------------------
    st.subheader("🔮 Prediction Result")

    if prediction == 1 or str(prediction).lower() == "yes":
        st.success("🌧️ Rain Tomorrow: YES")
    else:
        st.info("☀️ Rain Tomorrow: NO")

    st.write(
        f"🌧️ **Rain Probability: {rain_probability * 100:.2f}%**"
    )

    st.progress(float(rain_probability))

    # Explanation
    if rain_probability >= 0.70:
        st.warning("⚠️ High possibility of rainfall tomorrow.")
    elif rain_probability >= 0.40:
        st.info("🌦️ Moderate possibility of rainfall tomorrow.")
    else:
        st.success("☀️ Low possibility of rainfall tomorrow.")

st.divider()
st.subheader("📊 Model Performance")

performance = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall"],
    "Score": [84.09, 71.73, 47.26]
})

st.bar_chart(
    performance.set_index("Metric")
)
st.caption(
    "ai-based rainfall prediction system|machine learning project"
)
st.subheader("📈 Feature Importance")

feature_names = [
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "WindGustSpeed",
    "Sunshine",
    "Humidity3pm",
    "Pressure3pm",
    "Temp3pm",
    "WindSpeed3pm"
]

importance = model.feature_importances_

feature_data = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_data = feature_data.sort_values(
    by="Importance",
    ascending=True
)

st.bar_chart(
    feature_data.set_index("Feature")
)
st.subheader("📉 Confusion Matrix")

results = pd.read_csv("prediction_results.csv")

cm = pd.crosstab(
    results["Actual"],
    results["Predicted"]
)

st.dataframe(cm)
    
