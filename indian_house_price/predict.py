import pandas as pd
import pickle

# Load model
with open("house_price_model.pkl", "rb") as f:
    model = pickle.load(f)

# Define feature names (must match training time exactly)
feature_names = [
    "area_sqft", "bhk", "bathrooms",
    "location_Chennai", "location_Delhi", "location_Hyderabad",
    "location_Kolkata", "location_Mumbai", "location_Pune"
]

# Example new data → user inputs
new_data = pd.DataFrame([{
    "area_sqft": 1200,
    "bhk": 3,
    "bathrooms": 2,
    "location_Chennai": 0,
    "location_Delhi": 0,
    "location_Hyderabad": 0,
    "location_Kolkata": 0,
    "location_Mumbai": 1,   # 1 → property is in Mumbai
    "location_Pune": 0
}], columns=feature_names)

# Predict price
predicted_price = model.predict(new_data)
print("🏠 Predicted House Price:", predicted_price[0])
