# Import required libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ---------------------------------------------------------
# Step 1: Create and Load Dataset
# ---------------------------------------------------------
# Creating a synthetic dataset for Vegetable Price Prediction
np.random.seed(42)
data_size = 500

df = pd.DataFrame({
    'Temperature_C': np.random.normal(25, 5, data_size), # Average temp
    'Rainfall_mm': np.random.normal(100, 40, data_size), # Monthly rainfall
    'Transport_Distance_km': np.random.uniform(10, 300, data_size), # Distance to market
    'Market_Demand': np.random.randint(1, 10, data_size), # Demand scale 1-10
})

# Formulate the target variable: Price per Kg (Adding some random noise)
df['Price_Per_Kg'] = (
    (df['Market_Demand'] * 5) + 
    (df['Transport_Distance_km'] * 0.1) - 
    (df['Rainfall_mm'] * 0.05) + 
    np.random.normal(10, 5, data_size) # base price + noise
)

print("Dataset Created Successfully!")

# ---------------------------------------------------------
# Step 2: Basic Exploratory Data Analysis (EDA)
# ---------------------------------------------------------
print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
df.info()

print("\n--- Statistical Summary ---")
print(df.describe())

# ---------------------------------------------------------
# Step 3: Visualize Relationships (4 Plots)
# ---------------------------------------------------------
# Plot 1: Histogram (Distribution of Prices)
plt.figure(figsize=(8, 5))
sns.histplot(df['Price_Per_Kg'], bins=30, kde=True, color='forestgreen')
plt.title("1. Distribution of Vegetable Prices (per kg)")
plt.xlabel("Price")
plt.show()

# Plot 2: Scatter Plot (Demand vs Price)
plt.figure(figsize=(8, 5))
sns.scatterplot(x='Market_Demand', y='Price_Per_Kg', data=df, color='orange', alpha=0.6)
plt.title("2. Market Demand vs. Price")
plt.xlabel("Demand Level (1-10)")
plt.ylabel("Price Per Kg")
plt.show()

# Plot 3: Scatter Plot (Transport Distance vs Price)
plt.figure(figsize=(8, 5))
sns.scatterplot(x='Transport_Distance_km', y='Price_Per_Kg', data=df, color='purple', alpha=0.6)
plt.title("3. Transport Distance vs. Price")
plt.xlabel("Distance (km)")
plt.ylabel("Price Per Kg")
plt.show()

# Plot 4: Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='YlGnBu', fmt='.2f')
plt.title("4. Feature Correlation Heatmap")
plt.show()

# ---------------------------------------------------------
# Step 4: Train a Machine Learning Model
# ---------------------------------------------------------
# Separate features (X) and target (y)
X = df.drop('Price_Per_Kg', axis=1)
y = df['Price_Per_Kg']

# Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Using Random Forest as it often handles real-world non-linear data well
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---------------------------------------------------------
# Step 5: Report Metrics and Save Model
# ---------------------------------------------------------
predictions = model.predict(X_test)

print("\n--- Model Evaluation Metrics ---")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, predictions):.2f}")
print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, predictions):.2f}")
print(f"R-squared Score: {r2_score(y_test, predictions):.2f}")

# Save the model
joblib.dump(model, 'agri_price_model.pkl')
print("\nSuccess! Model saved as 'agri_price_model.pkl'.")