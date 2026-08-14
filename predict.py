import joblib
import numpy as np

# Load the trained model
model = joblib.load("rainfall_model.pkl")

# Example weather data
# 9 features used by our model
data = np.array([[13.4, 22.9, 25.1, 0.0, 5.0, 44.0, 71.0, 10.0, 20.0]])

# Make prediction
prediction = model.predict(data)

if prediction[0] == 1:
    print("🌧️ Rain tomorrow: YES")
else:
    print("☀️ Rain tomorrow: NO")