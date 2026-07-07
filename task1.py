# Import the required libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ---------------------------------------------------------
# Step 1: Load Dataset 
# ---------------------------------------------------------
# We will use Seaborn's built-in Iris dataset which loads as a Pandas DataFrame
df = sns.load_dataset('iris')

# ---------------------------------------------------------
# Step 2: Basic Exploratory Data Analysis (EDA)
# ---------------------------------------------------------
print("--- First 5 Rows (Head) ---")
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
# Plot 1: Pairplot (Shows relationships across all numerical features)
sns.pairplot(df, hue='species')
plt.suptitle("1. Pairplot of Iris Dataset", y=1.02)
plt.show()

# Plot 2: Boxplot (Shows distribution and outliers of sepal length)
plt.figure(figsize=(8, 5))
sns.boxplot(x='species', y='sepal_length', data=df)
plt.title("2. Boxplot of Sepal Length by Species")
plt.show()

# Plot 3: Histogram (Shows the frequency of petal lengths)
plt.figure(figsize=(8, 5))
sns.histplot(df['petal_length'], kde=True, color='purple')
plt.title("3. Histogram of Petal Length")
plt.show()

# Plot 4: Scatter Plot (Shows sepal length vs sepal width)
plt.figure(figsize=(8, 5))
sns.scatterplot(x='sepal_length', y='sepal_width', hue='species', data=df)
plt.title("4. Scatter Plot of Sepal Length vs Sepal Width")
plt.show()

# ---------------------------------------------------------
# Step 4: Train a Simple Baseline Model
# ---------------------------------------------------------
# Separate the features (X) and the target variable (y)
X = df.drop('species', axis=1)
y = df['species']

# Split the data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the Logistic Regression model
model = LogisticRegression(max_iter=200) # max_iter increased to ensure convergence
model.fit(X_train, y_train)

# ---------------------------------------------------------
# Step 5: Report Metrics and Save Model
# ---------------------------------------------------------
# Make predictions on the test set
predictions = model.predict(X_test)

# Report metrics
print("\n--- Model Metrics ---")
print(f"Accuracy Score: {accuracy_score(y_test, predictions):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save the model using joblib
joblib.dump(model, 'iris_model.pkl')
print("\nSuccess! Model saved as 'iris_model.pkl'. You can upload this file to Google Drive.")