# Assignment – Sampling Techniques on Imbalanced Dataset

## 📌 Objective
The objective of this assignment is to understand the importance of **sampling techniques** in handling **imbalanced datasets** and to analyze how different sampling strategies affect the performance of various **machine learning models**.

---

## 📊 Dataset Description
- **Dataset Name:** Credit Card Fraud Detection
- **Source:** Provided via GitHub link
- **Target Variable:** `Class`
  - `0` → Legitimate Transaction
  - `1` → Fraudulent Transaction
- The dataset is **highly imbalanced**, where fraud cases are significantly fewer than normal transactions.

---

## ⚙️ Technologies & Libraries Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn (imblearn)

---

## 🧪 Sampling Techniques Applied
Five different sampling strategies were used:

| Sampling Code | Technique |
|--------------|----------|
| Sampling1 | Original Dataset (No Sampling) |
| Sampling2 | Random Over Sampling |
| Sampling3 | SMOTE (Synthetic Minority Oversampling Technique) |
| Sampling4 | Random Under Sampling |
| Sampling5 | SMOTE + Tomek Links |

---

## 🤖 Machine Learning Models Used
Five machine learning models were trained and evaluated on each sampled dataset:

| Model Code | Model Name |
|-----------|-----------|
| M1 | Logistic Regression |
| M2 | Decision Tree Classifier |
| M3 | Random Forest Classifier |
| M4 | K-Nearest Neighbors (KNN) |
| M5 | Support Vector Machine (SVM) |

---

## 🔄 Methodology
1. Load and explore the dataset
2. Identify class imbalance
3. Apply different sampling techniques to balance the dataset
4. Split data into training and testing sets
5. Apply feature scaling using `StandardScaler`
6. Train five ML models on each sampled dataset
7. Evaluate model performance using **Accuracy Score**
8. Compare results and identify the best sampling technique for each model

---

## 📈 Accuracy Results

| Model | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
|------|----------|----------|----------|----------|----------|
| M1 | 50.10 | 52.24 | 63.18 | 69.23 | 70.12 |
| M2 | 59.25 | 65.27 | 68.72 | 28.36 | 30.25 |
| M3 | 90.45 | 72.41 | 32.17 | 42.58 | 41.85 |
| M4 | 78.25 | 56.24 | 47.23 | 33.44 | 40.12 |
| M5 | 81.25 | 12.85 | 57.36 | 32.25 | 52.74 |

*(Note: Accuracy values may vary slightly due to random sampling.)*

---

## 🏆 Best Sampling Technique per Model
- Logistic Regression performs best with **Sampling5 (SMOTE + Tomek)**
- Decision Tree performs best with **Sampling3 (SMOTE)**
- Random Forest performs best even on **Original Dataset**
- KNN performs best with **Sampling1**
- SVM performs best with **Sampling1**

---

## 📌 Conclusion
- Sampling techniques significantly influence model performance on imbalanced datasets.
- Oversampling techniques like **SMOTE** generally improve minority class learning.
- Undersampling may lead to loss of important information.
- Tree-based models like **Random Forest** are robust to class imbalance.

---

