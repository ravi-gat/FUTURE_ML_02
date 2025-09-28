# churn_pipeline.py
"""
End-to-end churn prediction pipeline:
- Load dataset
- EDA (basic)
- Preprocessing & feature engineering
- Train LogisticRegression, RandomForest, XGBoost
- Evaluate (accuracy, precision, recall, f1, roc_auc), plot ROC & feature importance
- Save best model and scaler/encoders
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import joblib
import seaborn as sns

# --- Config ---
DATA_PATH = "data/telco_churn.csv"  # <- replace with your dataset path
RANDOM_STATE = 42
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# --- Load data ---
df = pd.read_csv(DATA_PATH)
print("Loaded dataframe shape:", df.shape)
print("Columns:", df.columns.tolist())

# --- Basic EDA ---
print("\n--- Basic info ---")
print(df.info())
print("\n--- Missing values ---")
print(df.isnull().sum().sort_values(ascending=False).head(20))
print("\n--- Target distribution ---")
if 'Churn' in df.columns:
    print(df['Churn'].value_counts(normalize=True))

# Example of common cleaning steps for Telco dataset:
# Convert total charges to numeric if present and remove rows with missing numeric conversion
if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # drop rows where TotalCharges is NaN (or fill depending on domain knowledge)
    df = df.dropna(subset=['TotalCharges'])
    df = df.reset_index(drop=True)

# If customerID present, drop it
if 'customerID' in df.columns:
    df = df.drop(columns=['customerID'])

# --- Define target and features ---
TARGET = 'Churn'  # ensure it exists; typically "Yes"/"No"
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found in dataset")

# Convert target to binary
df[TARGET] = df[TARGET].map({'Yes': 1, 'No': 0})
if df[TARGET].isnull().any():
    # maybe it's already 0/1
    df[TARGET] = df[TARGET].astype(int)

# Separate features by type
numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
# remove target from numeric_features if present
numeric_features = [c for c in numeric_features if c != TARGET]

# Treat binary categorical specially
categorical_features = df.select_dtypes(include=['object']).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)

# Example: treat "Yes"/"No" columns as binary
binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
binary_cols = []
for col in categorical_features:
    # identify boolean-like object columns (two unique values)
    if df[col].nunique() == 2:
        binary_cols.append(col)

print("Binary-like categorical columns (will be label-encoded):", binary_cols)

# curated categorical non-binary columns (for one-hot encoding)
ohe_cols = [c for c in categorical_features if c not in binary_cols]

# Create preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

# For binary columns: map to 0/1
def map_binary_cols(df, binary_cols, binary_map):
    df = df.copy()
    for c in binary_cols:
        # if values are 'Yes'/'No' or 'Male'/'Female' etc.
        unique_vals = df[c].dropna().unique()
        if set(['Yes', 'No']).issubset(set(unique_vals)):
            df[c] = df[c].map({'Yes': 1, 'No': 0})
        elif set(['Male','Female']).issubset(set(unique_vals)):
            df[c] = df[c].map({'Male': 1, 'Female': 0})
        else:
            # fallback: LabelEncoder
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    return df

# Apply mapping to create a working dataframe for transformations
working = df.copy()
working = map_binary_cols(working, binary_cols, binary_map)

# Update lists after mapping
numeric_features = [c for c in working.select_dtypes(include=['int64', 'float64']).columns.tolist() if c != TARGET]
ohe_cols = [c for c in working.select_dtypes(include=['object']).columns.tolist()]

print("Post-map numeric features:", numeric_features)
print("Post-map ohe columns:", ohe_cols)

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ohe_cols)
])

# --- Train/test split ---
X = working.drop(columns=[TARGET])
y = working[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# --- Handle class imbalance with SMOTE on training set ---
smote = SMOTE(random_state=RANDOM_STATE)
# But SMOTE requires numeric arrays; we will preprocess first, then apply SMOTE
X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)

print("Preprocessed X_train shape:", X_train_prep.shape, "X_test shape:", X_test_prep.shape)

# Run SMOTE
X_train_bal, y_train_bal = smote.fit_resample(X_train_prep, y_train)
print("After SMOTE, counts:", np.bincount(y_train_bal))

# --- Helper: evaluate model ---
def evaluate_model(model, X_test, y_test, label="Model"):
    y_pred = model.predict(X_test)
    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:,1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan

    print(f"\n=== {label} Evaluation ===")
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1-score:", f1)
    print("ROC AUC:", roc)
    print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification report:\n", classification_report(y_test, y_pred))

    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(figsize=(6,4))
        plt.plot(fpr, tpr, label=f'{label} (AUC = {roc:.3f})')
        plt.plot([0,1],[0,1],'k--')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve - {label}")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, roc_auc=roc)

# --- Train Logistic Regression ---
lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
lr.fit(X_train_bal, y_train_bal)
# Evaluate using preprocessor + lr: we already applied preprocessor to get X_test_prep
evaluate_model(lr, X_test_prep, y_test, label="Logistic Regression")

# --- Train Random Forest ---
rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train_bal, y_train_bal)
evaluate_model(rf, X_test_prep, y_test, label="Random Forest")

# Feature importance for Random Forest
# Need names for preprocessed columns: get from numeric_features and onehot encoder categories
ohe = preprocessor.named_transformers_['ohe']
ohe_feature_names = []
if hasattr(ohe, 'get_feature_names_out'):
    ohe_feature_names = list(ohe.get_feature_names_out(ohe_cols))
else:
    # older sklearn versions
    for i, feat in enumerate(ohe_cols):
        cats = ohe.categories_[i]
        ohe_feature_names += [f"{feat}_{c}" for c in cats]

feature_names = numeric_features + ohe_feature_names
importances = rf.feature_importances_
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(30)

plt.figure(figsize=(8,6))
sns.barplot(x=feat_imp.values, y=feat_imp.index)
plt.title("Top 30 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

# --- Train XGBoost ---
xgb_clf = xgb.XGBClassifier(n_estimators=300, use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE)
xgb_clf.fit(X_train_bal, y_train_bal)
evaluate_model(xgb_clf, X_test_prep, y_test, label="XGBoost")

# XGBoost feature importance (gain)
try:
    xgb_importances = xgb_clf.get_booster().get_score(importance_type='gain')
    # map to the feature names (xgboost indexes features as f0, f1, ...)
    xgb_imp_series = pd.Series({feature_names[int(k[1:])]: v for k, v in xgb_importances.items()}).sort_values(ascending=False)
    plt.figure(figsize=(8,6))
    sns.barplot(x=xgb_imp_series.values[:30], y=xgb_imp_series.index[:30])
    plt.title("XGBoost Feature Importance (gain)")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("Could not plot XGBoost importance:", e)

# --- Select and save the best model (based on ROC AUC here) ---
models = {'logistic': lr, 'random_forest': rf, 'xgboost': xgb_clf}
results = {}
for name, mdl in models.items():
    if hasattr(mdl, "predict_proba"):
        proba = mdl.predict_proba(X_test_prep)[:,1]
        results[name] = roc_auc_score(y_test, proba)
    else:
        results[name] = np.nan

print("\nModel ROC AUCs:", results)
best_name = max(results, key=results.get)
best_model = models[best_name]
print("Best model:", best_name)

# Save model and preprocessor
joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))
joblib.dump(best_model, os.path.join(MODEL_DIR, f"{best_name}_model.joblib"))
print("Saved preprocessor and model to", MODEL_DIR)

# Save feature importance CSV (top features)
feat_imp.head(50).to_csv(os.path.join(MODEL_DIR, "rf_feature_importance_top50.csv"), index=True)

# --- Predict churn probabilities for full dataset (example) ---
X_full_prep = preprocessor.transform(X)
probas = best_model.predict_proba(X_full_prep)[:,1]
df_out = df.copy()
df_out['churn_probability'] = probas
df_out[['churn_probability']].describe()

# Save output with probabilities
df_out.to_csv(os.path.join(MODEL_DIR, "dataset_with_churn_probabilities.csv"), index=False)
print("Saved dataset with churn probabilities.")

print("Done.")
