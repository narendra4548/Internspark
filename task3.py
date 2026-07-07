# Import the required libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ---------------------------------------------------------
# Step 1: Load Dataset & Quick Preprocessing
# ---------------------------------------------------------
# We will use scikit-learn/seaborn's built-in Titanic dataset
print("Loading dataset...")
df = sns.load_dataset('titanic')

# For a beginner baseline model, we need to handle text columns and missing data
# We will select a few important features to keep the baseline simple
df = df[['survived', 'pclass', 'sex', 'age', 'fare']]

# Drop rows with missing 'age' values
df = df.dropna()

# Convert the categorical 'sex' column into numerical values (0 and 1)
df['sex'] = df['sex'].map({'male': 0, 'female': 1})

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
# Plot 1: Bar Chart (Count of Survivors vs Non-Survivors)
plt.figure(figsize=(6, 4))
sns.countplot(x='survived', data=df, palette='Set2')
plt.title("1. Bar Chart of Survival (0 = No, 1 = Yes)")
plt.show()

# Plot 2: Histogram (Distribution of Passengers' Ages)
plt.figure(figsize=(8, 5))
sns.histplot(df['age'], bins=30, kde=True, color='skyblue')
plt.title("2. Histogram of Passenger Ages")
plt.xlabel("Age")
plt.show()

# Plot 3: Boxplot (Fares paid by Survival Status)
plt.figure(figsize=(8, 5))
sns.boxplot(x='survived', y='fare', data=df, palette='Set1')
plt.title("3. Boxplot of Fare by Survival")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Fare")
plt.show()

# Plot 4: Scatter Plot (Age vs. Fare)
plt.figure(figsize=(8, 5))
sns.scatterplot(x='age', y='fare', hue='survived', data=df, alpha=0.7)
plt.title("4. Scatter Plot: Age vs. Fare")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.show()

# ---------------------------------------------------------
# Step 4: Train a Simple Baseline Model (Logistic Regression)
# ---------------------------------------------------------
# Separate the features (X) and the target variable (y)
X = df.drop('survived', axis=1)
y = df['survived']

# Split the data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# ---------------------------------------------------------
# Step 5: Report Metrics and Save Model
# ---------------------------------------------------------
# Make predictions on the test set
predictions = model.predict(X_test)

# Report classification metrics
print("\n--- Model Metrics ---")
print(f"Accuracy Score: {accuracy_score(y_test, predictions):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save the model using joblib
joblib.dump(model, 'titanic_model.pkl')
print("\nSuccess! Model saved as 'titanic_model.pkl'. You can upload this file to Google Drive.")