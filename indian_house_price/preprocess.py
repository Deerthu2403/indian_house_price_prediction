import pandas as pd

# Load dataset
df = pd.read_csv("house_data.csv")

# Drop missing values
df = df.dropna()

# Encode categorical columns
df = pd.get_dummies(df, columns=['location'], drop_first=True)

# Normalize numerical features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df[['area_sqft', 'bhk', 'bathrooms', 'price']] = scaler.fit_transform(df[['area_sqft', 'bhk', 'bathrooms', 'price']])

print("✅ Preprocessing Done!")
print(df.head())
