# Import the required libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# ---------------------------------------------------------
# Step 1: Load Dataset 
# ---------------------------------------------------------
# We will use scikit-learn's built-in California Housing dataset
print("Loading dataset...")
california = fetch_california_housing(as_frame=True)
df = california.frame

# ---------------------------------------------------------
# Step 2: Basic Exploratory Data Analysis (EDA)
# ---------------------------------------------------------
print("\n--- First 5 Rows (Head) ---")
print(df.head())

print("\n--- Dataset Info ---")
df.info()

print("\n--- Statistical Summary (Describe) ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# ---------------------------------------------------------
# Step 3: Visualize Relationships (4 Plots)
# ---------------------------------------------------------
# Plot 1: Histogram (Distribution of House Prices)
plt.figure(figsize=(8, 5))
sns.histplot(df['MedHouseVal'], bins=50, kde=True, color='green')
plt.title("1. Histogram of Median House Values (in $100,000s)")
plt.xlabel("Median House Value")
plt.show()

# Plot 2: Scatter Plot (Income vs House Value)
plt.figure(figsize=(8, 5))
sns.scatterplot(x='MedInc', y='MedHouseVal', data=df, alpha=0.5)
plt.title("2. Scatter Plot: Median Income vs. House Value")
plt.xlabel("Median Income (in $10k)")
plt.ylabel("Median House Value")
plt.show()

# Plot 3: Boxplot (Outliers in House Age)
plt.figure(figsize=(8, 5))
sns.boxplot(x=df['HouseAge'], color='orange')
plt.title("3. Boxplot of House Age")
plt.xlabel("House Age (Years)")
plt.show()

# Plot 4: Correlation Heatmap (Relationships between all numerical features)
plt.figure(figsize=(10, 8))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title("4. Correlation Heatmap of Housing Features")
plt.show()

# ---------------------------------------------------------
# Step 4: Train a Simple Baseline Model (Linear Regression)
# ---------------------------------------------------------
# Separate the features (X) and the target variable (y)
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

# Split the data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------------------------------------
# Step 5: Report Metrics and Save Model
# ---------------------------------------------------------
# Make predictions on the test set
predictions = model.predict(X_test)

# Report regression metrics
print("\n--- Model Metrics ---")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, predictions):.4f}")
print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, predictions):.4f}")
print(f"R-squared (R2) Score: {r2_score(y_test, predictions):.4f}")

# Save the model using joblib
joblib.dump(model, 'house_price_model.pkl')
print("\nSuccess! Model saved as 'house_price_model.pkl'. You can upload this file to Google Drive.")