import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, roc_auc_score)


def load_data(path='data/Churn_Modelling.csv'):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    df = df.drop(columns=['RowNumber', 'CustomerId', 'Surname'])
    df['Gender'] = df['Gender'].map({'Female': 0, 'Male': 1})

    df = pd.get_dummies(df, columns=['Geography'], drop_first=True, dtype=int)

    X = df.drop(columns=['Exited'])
    y = df['Exited']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cols_to_scale = ['CreditScore', 'Age', 'Tenure', 'Balance',
                     'NumOfProducts', 'EstimatedSalary']

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_scaled = X_test.copy()
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    return X_train_scaled, X_test_scaled, y_train, y_test

def train_models(X_train, y_train):
    models = {}

    # Model 1: Logistic Regression
    print("  [1/3] Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    models['Logistic Regression'] = lr

    # Model 2: Random Forest
    print("  [2/3] Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf

    # Model 3: XGBoost with GridSearchCV
    print("  [3/3] XGBoost + GridSearchCV (this may take 1-2 minutes)...")

    param_grid = {
        'n_estimators':    [100, 200, 300],
        'max_depth':       [4, 6, 8],
        'learning_rate':   [0.05, 0.1, 0.2],
        'min_child_weight': [1, 3],
    }

    xgb_base = XGBClassifier(
        eval_metric='logloss',
        random_state=42,
        verbosity=0
    )

    grid_search = GridSearchCV(
        estimator=xgb_base,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X_train, y_train)

    print(f"       Best params: {grid_search.best_params_}")
    print(f"       Best CV AUC: {grid_search.best_score_:.4f}")

    models['XGBoost (tuned)'] = grid_search.best_estimator_

    return models

def evaluate_models(models, X_test, y_test):
    results = []
    for name, model in models.items():
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        results.append({
            'Model':     name,
            'Accuracy':  accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall':    recall_score(y_test, y_pred),
            'F1-Score':  f1_score(y_test, y_pred),
            'ROC-AUC':   roc_auc_score(y_test, y_proba)
        })

    results_df = pd.DataFrame(results).set_index('Model')

    print("\n" + "═" * 75)
    print("                        MODEL COMPARISON")
    print("═" * 75)
    print(results_df.round(4).to_string())
    print("═" * 75)

    print("\n🏆 Best model per metric:")
    for col in results_df.columns:
        best = results_df[col].idxmax()
        print(f"   {col:12s}: {best} ({results_df.loc[best, col]:.4f})")

    best_model = models['XGBoost (tuned)']
    y_pred_best = best_model.predict(X_test)

    print("\n" + "═" * 55)
    print("     BEST MODEL: XGBoost (tuned) — Detailed Report")
    print("═" * 55)
    print(classification_report(y_test, y_pred_best,
                                target_names=['Stayed (0)', 'Churned (1)']))

    importance = pd.Series(best_model.feature_importances_,
                           index=X_test.columns)
    importance = importance.sort_values(ascending=False)

    print("🔑 Feature Importance (top to bottom):")
    for i, (feat, val) in enumerate(importance.items(), 1):
        bar = '█' * int(val * 50)
        print(f"   {i:2d}. {feat:25s} {val:.3f}  {bar}")

    return results_df

# ──────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 50)
    print("  🏦 Bank Customer Churn Prediction")
    print("=" * 50)

    print("\n📂 Loading data...")
    df = load_data()
    print(f"   Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   Churn rate: {df['Exited'].mean()*100:.1f}%")

    print("\n🔧 Preprocessing...")
    X_train, X_test, y_train, y_test = preprocess(df)
    print(f"   Train: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
    print(f"   Test:  {X_test.shape[0]:,} samples")

    print("\n🏋️ Training models...")
    models = train_models(X_train, y_train)
    print(f"   ✅ {len(models)} models trained")

    print("\n� Evaluating...")
    results = evaluate_models(models, X_test, y_test)

    print("\n✅ Done!")

