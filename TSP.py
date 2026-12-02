
# TRAVEL INSURANCE PURCHASE PREDICTION SYSTEM

# Importing Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Load Dataset
df = pd.read_csv("TravelInsurancePrediction.csv")

print("DATASET INFORMATION")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# 2. Data Preprocessing
df = df.drop_duplicates()
df = df.dropna()

# Remove unnecessary ID column if present
if 'Customer Id' in df.columns:
    df = df.drop('Customer Id', axis=1)

# Convert categorical columns into numerical values
encoder = LabelEncoder()

for column in df.select_dtypes(include=['object']).columns:
    df[column] = encoder.fit_transform(df[column])

# 3. Data Visualization

plt.figure(figsize=(6, 4))
sns.countplot(x='TravelInsurance', data=df)
plt.title("Travel Insurance Purchase Distribution")
plt.xlabel("Travel Insurance (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# 4. Feature Selection
X = df.drop('TravelInsurance', axis=1)
y = df['TravelInsurance']

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train Machine Learning Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 7. Model Prediction
y_pred = model.predict(X_test)

# 8. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 9. Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(9, 5))
importance.plot(kind='bar')
plt.title("Feature Importance")
plt.xlabel("Customer Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 10. Predict for a New Customer

print("\nNEW CUSTOMER DETAILS")

new_customer = pd.DataFrame(
    [[35, 1, 2, 50000, 1, 1, 1, 0, 1, 1]],
    columns=X.columns
)

prediction = model.predict(new_customer)

print("\nTRAVEL INSURANCE PREDICTION")

if prediction[0] == 1:
    print("Customer is likely to purchase Travel Insurance.")
else:
    print("Customer is unlikely to purchase Travel Insurance.")
