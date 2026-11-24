import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

data = pd.read_csv(os.path.join(BASE_DIR, "data", "BankChurners.csv"))

# SHAP önem sırasına göre dizilmiş özellikler (en etkiliden en aza)
siralamali_ozellikler = [
    "Total_Trans_Ct",
    "Total_Trans_Amt",
    "Total_Revolving_Bal",
    "Total_Ct_Chng_Q4_Q1",
    "Total_Relationship_Count",
    "Avg_Utilization_Ratio",
    "Total_Amt_Chng_Q4_Q1",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit"
]

X = data[siralamali_ozellikler]
y = data["Attrition_Flag"].map({"Existing Customer": 0, "Attrited Customer": 1})

# Daha önceki bölme ile birebir aynı (aynı random_state ve stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

sonuclar = {}

for k in range(3, 11):
    ozellikler = siralamali_ozellikler[:k]
    print(f"\n=== {k} özellikli model eğitiliyor ===")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    # 1) Eğitim verisi üzerinde 5 katlamalı çapraz doğrulama
    cv_sonuc = cross_validate(
        model, X_train[ozellikler], y_train,
        cv=cv, scoring=scoring, n_jobs=-1
    )

    # 2) Tüm eğitim verisiyle son model + dokunulmamış test seti
    model.fit(X_train[ozellikler], y_train)
    tahmin = model.predict(X_test[ozellikler])
    olasilik = model.predict_proba(X_test[ozellikler])[:, 1]

    sonuclar[str(k)] = {
        "ozellikler": ozellikler,
        "cv": {m: float(cv_sonuc[f"test_{m}"].mean()) for m in scoring},
        "test": {
            "accuracy": float(accuracy_score(y_test, tahmin)),
            "precision": float(precision_score(y_test, tahmin)),
            "recall": float(recall_score(y_test, tahmin)),
            "f1": float(f1_score(y_test, tahmin)),
            "roc_auc": float(roc_auc_score(y_test, olasilik)),
            "confusion_matrix": confusion_matrix(y_test, tahmin).tolist()
        }
    }

    joblib.dump(model, os.path.join(BASE_DIR, "models", f"churn_model_{k}.pkl"), compress=3)

    print(f"  CV  -> Recall: {sonuclar[str(k)]['cv']['recall']:.4f} | F1: {sonuclar[str(k)]['cv']['f1']:.4f} | ROC-AUC: {sonuclar[str(k)]['cv']['roc_auc']:.4f}")
    print(f"  Test-> Recall: {sonuclar[str(k)]['test']['recall']:.4f} | F1: {sonuclar[str(k)]['test']['f1']:.4f} | ROC-AUC: {sonuclar[str(k)]['test']['roc_auc']:.4f}")

with open(os.path.join(BASE_DIR, "feature_count_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(sonuclar, f, ensure_ascii=False, indent=2)

print("\nBitti: models/ klasörü ve feature_count_metrics.json oluşturuldu.")