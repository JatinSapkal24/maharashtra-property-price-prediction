# Maharashtra Property Price Prediction Model
# Updated According to Your CSV

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("maharashtra_house_data.csv")

# Select required columns from YOUR dataset
df = df[["region_name", "area", "total_beds", "total_rooms", "price"]]

# Rename columns to match app expectations
df.columns = ["city", "sqft", "bhk", "bathroom", "price"]

# Remove missing values
df.dropna(inplace=True)

# Encode city column
city_encoder = LabelEncoder()
df["city"] = city_encoder.fit_transform(df["city"])

# Features and Target
X = df[["city", "sqft", "bhk", "bathroom"]]
y = df["price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest Model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    random_state=42
)

model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy (R² Score):", round(accuracy * 100, 2), "%")

# Save model and encoder
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(city_encoder, open("encoder.pkl", "wb"))

print("Model trained successfully.")
