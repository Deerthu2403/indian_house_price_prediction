import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load preprocessed dataset
df = pd.read_csv("house_data.csv")

# One-hot encode locations
df = pd.get_dummies(df, columns=['location'], drop_first=True)

# Features (X) and Target (y)
X = df.drop("price", axis=1)
y = df["price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("✅ Model Training Complete!")
print("Mean Squared Error:", mse)
print("R² Score:", r2)
