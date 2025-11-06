import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# 1. Load dataset
df = pd.read_csv("house_data.csv")   # replace with your dataset name

# 2. Features (X) and Target (y)
X = df.drop("price", axis=1)
y = df["price"]

# 3. Handle categorical columns (like 'location')
X = pd.get_dummies(X)  # converts strings into 0/1 dummy columns

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Save trained model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

# 7. Save feature column names (important for prediction later)
with open("columns.pkl", "wb") as f:
    pickle.dump(X.columns.tolist(), f)

print("✅ Model and columns saved successfully!")
