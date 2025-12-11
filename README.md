# ❤️ ML_Project_5 — Heart Disease Prediction Using Logistic Regression

### 🌟 Predicting Heart Disease Risk with Machine Learning

This project applies **Binary Logistic Regression** to classify whether a patient is at risk of heart disease based on multiple medical attributes.
It includes data preprocessing, model training, evaluation metrics, ROC visualization, and prediction for new patient records.

---

## 🚀 Project Purpose

This project demonstrates how machine learning can assist in medical risk assessment by:

* Identifying patterns in patient health data
* Predicting the likelihood of heart disease
* Understanding how clinical features influence risk
* Applying classification techniques to real-world healthcare problems

---

## 🛠️ Tech Stack

| Tool             | Role                                           |
| ---------------- | ---------------------------------------------- |
| **Python**       | Core programming language                      |
| **Pandas**       | Data loading & preprocessing                   |
| **NumPy**        | Numerical operations                           |
| **Scikit-learn** | Logistic Regression, metrics, train-test split |
| **Matplotlib**   | ROC curve visualization                        |
| **Seaborn**      | Scatter plot visualization                     |

---

## 📂 Project Structure

```
📁 Binary_Logistic_Regression
│── main.py
│── README.md
│── requirements.txt
│── venv/
```

---

## ⚙️ Setup Instructions

### 1️⃣ Create Virtual Environment

```bash
python -m venv venv
```

### 2️⃣ Activate Environment

```bash
venv\Scripts\activate
```

### 3️⃣ Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## ▶️ Run the Project

```bash
py main.py
```

The script will:

* Train a Logistic Regression model
* Show performance metrics
* Display ROC Curve
* Display scatter visualization
* Predict heart disease for a test patient

---

## 📊 Visualizations

### **ROC Curve**

Shows the model’s ability to distinguish between patients with and without heart disease.

### **Age vs Cholesterol Plot**

Displays the distribution of patients with respect to heart disease classification.

---

## 📘 Dataset Details

The dataset contains the following key columns:

| Column   | Meaning                     |
| -------- | --------------------------- |
| age      | Age of patient              |
| gender   | 0 = Female, 1 = Male        |
| cp       | Chest pain type             |
| trestbps | Resting blood pressure      |
| chol     | Serum cholesterol           |
| fbs      | Fasting blood sugar         |
| restecg  | Resting ECG results         |
| thalach  | Max heart rate              |
| exang    | Exercise induced angina     |
| oldpeak  | ST depression               |
| slope    | Slope of peak exercise      |
| ca       | Number of major vessels     |
| thal     | Thalassemia                 |
| target   | 0 = No disease, 1 = Disease |

---

## 🌟 Project Highlights

* Clean and simple ML pipeline
* Real-world medical dataset
* Clear performance evaluation
* ROC Curve for model interpretation
* New patient prediction
* Perfect for GitHub portfolios and ML learning

