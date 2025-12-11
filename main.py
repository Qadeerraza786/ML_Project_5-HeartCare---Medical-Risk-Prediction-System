# Importing Necessary Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc

# Column Names for the dataset
columns = [
    'age', 'gender', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach',
    'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Load the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
data = pd.read_csv(url, header=None, names=columns, na_values='?')

# Data Preprocessing: Dropping missing values
data.dropna(inplace=True)

# Converting target variable to binary Classification (0: No Heart Disease, 1: Heart Disease)
data['target'] = data['target'].apply(lambda x: 1 if x > 0 else 0)

# -------------------------
# FIXED: Define X and y
# -------------------------
X = data.drop('target', axis=1)
y = data['target']

# Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Creating and training the Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predicting on the test set
y_pred = model.predict(X_test)

# Evaluation
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy Score:", accuracy_score(y_test, y_pred))

# ROC Curve and AUC
y_pred_proba = model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()

# Visualization
plt.figure(figsize=(8, 6))
sns.scatterplot(x='age', y='chol', hue='target', data=data, palette='coolwarm')
plt.title('Heart Disease Classification (Age vs Cholesterol)')
plt.show()

# Predicting on new record
new_record = pd.DataFrame([[60, 1, 3, 130, 206, 0, 0, 132, 1, 2.4, 1, 0, 3]], columns=X.columns)
prediction = model.predict(new_record)
print(f"The Predicted class for the new record is: {'Heart Disease' if prediction[0] == 1 else 'No Heart Disease'}")

# Results table
results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print("\nSample Classification Results:\n", results.head())
