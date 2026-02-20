# 🏦 Bank Customer Churn Prediction

A machine learning project that predicts which bank customers are likely to leave (churn). The script trains and compares **3 models** - Logistic Regression, Random Forest, and XGBoost and uses GridSearchCV to find the best hyperparameters.

**Dataset:** [Bank Customer Churn Modelling](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) (10,000 customers × 14 features)

---

## 📊 Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | ~0.81 | ~0.56 | ~0.21 | ~0.30 | ~0.77 |
| Random Forest | ~0.86 | ~0.74 | ~0.47 | ~0.57 | ~0.86 |
| **XGBoost (tuned)** | **~0.87** | **~0.76** | **~0.50** | **~0.60** | **~0.87** |

> *Exact values may vary slightly depending on the environment. Run the script to see precise results.*

### Key Findings
- **Age** is the strongest predictor - older customers churn significantly more
- **Geography** matters: German customers churn at 2× the rate of French and Spanish customers
- **Inactive members** churn at nearly double the rate of active members
- Features like credit score, tenure, and salary have weak individual predictive power

---

## 📁 Project Structure

```
Bank Churn/
├── data/
│   └── Churn_Modelling.csv      # Dataset
├── churn_prediction.py           # Complete ML pipeline (all 3 models)
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 How to Run

### Prerequisites
- Python 3.10+

### Setup & Run
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/bank-churn-prediction.git
cd bank-churn-prediction

# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the prediction script
python churn_prediction.py
```

### Expected Output
```
==================================================
  🏦 Bank Customer Churn Prediction
==================================================

📂 Loading data...
   Loaded: 10,000 rows × 14 columns
   Churn rate: 20.4%

🔧 Preprocessing...
   Train: 8,000 samples, 11 features
   Test:  2,000 samples

🏋️ Training models...
  [1/3] Logistic Regression...
  [2/3] Random Forest...
  [3/3] XGBoost + GridSearchCV (this may take 1-2 minutes)...

📊 Evaluating...
═══════════════════════════════════════════════════
                        MODEL COMPARISON
═══════════════════════════════════════════════════
  ... results table ...

✅ Done!
```

---

## 🔧 What the Script Does

1. **Loads** the Kaggle bank churn dataset
2. **Preprocesses** - drops IDs, encodes categorical features, scales numericals, splits 80/20 (stratified)
3. **Trains 3 models:**
   - **Logistic Regression** - simple linear baseline
   - **Random Forest** - 200 trees, bagging ensemble
   - **XGBoost** - gradient boosting, tuned via GridSearchCV (54 combinations × 5 folds)
4. **Evaluates** - accuracy, precision, recall, F1-score, ROC-AUC
5. **Reports** - comparison table, best model details, feature importance ranking

---

## 🛠️ Technologies

- **Python 3** - Core language
- **pandas / NumPy** - Data manipulation
- **scikit-learn** - ML models, preprocessing, evaluation
- **XGBoost** - Gradient boosting classifier

---

## 📝 License

This project is for educational purposes. Dataset sourced from [Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling).
