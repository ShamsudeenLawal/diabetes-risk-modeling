# 🩺 Diabetes Prediction Using Machine Learning

A machine learning project for predicting diabetes based on diagnostic health measurements from the Pima Indian Diabetes Dataset.

---

## 📌 Project Overview

This project builds and evaluates machine learning models to predict whether a patient has diabetes using medical diagnostic features.

The dataset originates from the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) and contains records of female patients aged 21 years or older of Pima Indian heritage.

The objective is binary classification:

- **1 → Has diabetes**
- **0 → Does not have diabetes**

---

## 📂 Dataset Information

The dataset contains the following attributes:

| Feature                  | Description                                     |
| ------------------------ | ----------------------------------------------- |
| Pregnancies              | Number of pregnancies                           |
| Glucose                  | Blood glucose concentration                     |
| BloodPressure            | Blood pressure measurement                      |
| SkinThickness            | Triceps skin fold thickness                     |
| Insulin                  | 2-Hour serum insulin                            |
| BMI                      | Body Mass Index                                 |
| DiabetesPedigreeFunction | Diabetes probability based on family history    |
| Age                      | Patient age                                     |
| Outcome                  | Target variable (1 = Diabetes, 0 = No Diabetes) |

### ⚠️ Important Notes

- All patients are female.
- All patients are at least 21 years old.
- Dataset provided in `.csv` format.

---

## 🔧 Data Preprocessing

### 1️⃣ Handling Missing Values

- Certain numerical features cannot realistically be zero (e.g., Glucose, BMI, BloodPressure, Insulin, SkinThickness).
- Zero values in these features were treated as missing.
- Over 20% missing values were observed in **Insulin** and **SkinThickness**, which are highly correlated to the target.
- Rows containing missing values were dropped to preserve feature relationships.

### 2️⃣ Feature Engineering

Additional engineered features were created to improve model performance:

#### 📊 Binning

- Age categories
- BMI categories
- Glucose level categories

#### 🔁 Multiplicative Interaction Features

- Age × BMI
- Pregnancies × Age
- Glucose × Insulin

#### 📈 Ratio Features

- Insulin / Glucose
- BMI / Age
- BloodPressure / Age

### 3️⃣ Feature Scaling & Encoding

- Numerical features normalized using **StandardScaler**
- Categorical features encoded using **One-Hot Encoding**

---

## 🤖 Modeling

Three classification models were trained and evaluated using **5-fold cross-validation**:

| Model                        | CV Accuracy | Test Accuracy |
| ---------------------------- | ----------- | ------------- |
| Logistic Regression          | **79.2%**   | **77.2%**     |
| Support Vector Machine (SVM) | 75.0%       | 75.9%         |
| K-Nearest Neighbors (KNN)    | 74.4%       | 75.9%         |

### 🏆 Best Performing Model

**Logistic Regression** achieved the highest cross-validation and test performance.

---

## 🚀 Deployment

The final model was deployed using **Streamlit**.

The application allows users to:

- Input patient health metrics
- Receive real-time diabetes prediction
- View model output instantly

### ▶ Run Locally

```bash
streamlit run app.py
```

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib / Seaborn

---

## 📊 Project Structure

```
diabetes-risk-modeling/
│
├── data/
├── app/
├── models/
├── .gitignore
├── Dockerfile
├── notebook.ipynb
├── requirements.txt
├── requirements-dev.txt
├── streamlit-run-command.txt
└── README.md


```

---

## 🎯 Key Takeaways

- Proper handling of missing medical data.
- Feature engineering (ratios + interactions).
- Logistic Regression performed best due to the dataset’s structured, tabular nature.
- Simple models can outperform complex ones when features are well engineered.

---

## 📌 Future Improvements

- Try ensemble models (Random Forest, XGBoost)
- Hyperparameter tuning using GridSearchCV
- Write a pipeline
- Support for file upload for prediction


---

## 👤 Author

Samsudeen O. Lawal
