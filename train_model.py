import pandas as pd

# Load dataset
data = pd.read_csv("dataset/weatherAUS.csv")

# Remove rows where RainTomorrow is missing
data = data.dropna(subset=["RainTomorrow"])

# Select important weather features
features = [
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Temp9am",
    "Temp3pm"
]

# Create X and y
X = data[features]
y = data["RainTomorrow"]

# Remove rows with missing feature values
X = X.fillna(X.mean())

print("Features selected successfully!")
print("X shape:", X.shape)
print("Target shape:", y.shape)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training the model...")

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training the model...")

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
from sklearn.metrics import precision_score, recall_score

precision = precision_score(y_test, y_pred, pos_label="Yes")
recall = recall_score(y_test, y_pred, pos_label="Yes")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

print("Model Accuracy:", accuracy)
import joblib

joblib.dump(model, "rainfall_model.pkl")

print("Model saved successfully!")
print(f"Accuracy: {accuracy * 100:.2f}%")
# Test prediction for new weather data

new_weather = [[
    15.0,   # MinTemp
    25.0,   # MaxTemp
    0.0,    # Rainfall
    70.0,   # Humidity9am
    50.0,   # Humidity3pm
    1015.0, # Pressure9am
    1010.0, # Pressure3pm
    18.0,   # Temp9am
    24.0    # Temp3pm
]]

prediction = model.predict(new_weather)

if prediction[0] == "Yes":
    print("🌧️ Rain tomorrow: YES")
else:
    print("☀️ Rain tomorrow: NO")
    import joblib

joblib.dump(model, "rainfall_model.pkl")

print("Model saved successfully!")
import joblib

joblib.dump(model, "rainfall_model.pkl")

print("Model saved successfully!")
# Save test results for Streamlit
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

results.to_csv("prediction_results.csv", index=False)

print("Prediction results saved successfully!")