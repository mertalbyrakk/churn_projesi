import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

data = pd.read_csv("data/BankChurners.csv")


X = data.drop(
    columns=[
        "CLIENTNUM",
        "Attrition_Flag",
        "Avg_Open_To_Buy" #Kredi limiti - bakiye
    ]
)

y = data["Attrition_Flag"]

print("Model girdisi boyutu:")
print(X.shape)

print("\nKullanılan özellikler:")
print(X.columns.tolist())

print("\nTarget dağılımı:")
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nEğitim verisi boyutu:")
print(X_train.shape)

print("\nTest verisi boyutu:")
print(X_test.shape)

print("\nEğitim target yüzdeleri:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTest target yüzdeleri:")
print(y_test.value_counts(normalize=True) * 100)

categorical_columns = X.select_dtypes(include="object").columns.tolist()
numerical_columns = X.select_dtypes(exclude="object").columns.tolist()

print("\nKategorik sütunlar:")
print(categorical_columns)

print("\nSayısal sütunlar:")
print(numerical_columns)

categorical_cols = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category"
]

numerical_cols = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
    ],
    remainder="passthrough"  # sayısal sütunları olduğu gibi bırakır
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

# Sütun isimlerini almak (SHAP ve yorumlama için ileride lazım olacak)
encoded_feature_names = preprocessor.get_feature_names_out()

print("X_train_encoded shape:", X_train_encoded.shape)
print("X_test_encoded shape:", X_test_encoded.shape)
print("\nToplam özellik sayısı (encoding sonrası):", len(encoded_feature_names))
print("\nÖzellik isimleri:")
print(encoded_feature_names)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"  # churn eden müşteri azınlıkta olduğu için sınıfları dengeliyoruz
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

y_train_binary = y_train.map({
    "Existing Customer": 0,
    "Attrited Customer": 1
})

cv_results = cross_validate(
    model,
    X_train_encoded,
    y_train_binary,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)
metrik_isimleri = {
    "accuracy": "Doğruluk (Accuracy)",
    "precision": "Kesinlik (Precision)",
    "recall": "Duyarlılık (Recall)",
    "f1": "F1 Skoru",
    "roc_auc": "ROC-AUC"
}

print("5 Katlamalı Çapraz Doğrulama Sonuçları (ortalama ± standart sapma):\n")
for metric in scoring:
    scores = cv_results[f"test_{metric}"]
    isim = metrik_isimleri[metric]
    print(f"{isim:25s}: {scores.mean():.4f} ± {scores.std():.4f}")

import shap

# Modeli TÜM eğitim verisiyle (CV değil, tek gerçek bir model olarak) eğitiyoruz
final_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

"""print("Model eğitiliyor...")
final_model.fit(X_train_encoded, y_train_binary)
print("Model eğitildi. Explainer kuruluyor...")

explainer = shap.TreeExplainer(final_model)
print("Explainer kuruldu. SHAP değerleri hesaplanıyor (bu kısım uzun sürebilir)...")

shap_values = explainer.shap_values(X_train_encoded)
print("SHAP değerleri hesaplandı.")

print("shap_values tipi:", type(shap_values))
print("shap_values boyutu:",
      shap_values.shape if hasattr(shap_values, "shape") else len(shap_values))

shap_values_churn = shap_values[:, :, 1]  # sadece "churn" sınıfının katkıları
print("shap_values_churn boyutu:", shap_values_churn.shape)

import numpy as np

mean_abs_shap = np.abs(shap_values_churn).mean(axis=0)  # her özellik için ortalama mutlak katkı

importance_df = pd.DataFrame({
    "Özellik": encoded_feature_names,
    "Ortalama_SHAP_Etkisi": mean_abs_shap
}).sort_values(by="Ortalama_SHAP_Etkisi", ascending=False)

print("Özellik önem sıralaması (en etkiliden en az etkiliye):\n")
print(importance_df.to_string(index=False))"""

top10_features = [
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

# Orijinal (encode edilmemiş) X_train'den bu 10 sütunu seçiyoruz
X_train_top10 = X_train[top10_features]
X_test_top10 = X_test[top10_features]

model_top10 = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

cv_results_top10 = cross_validate(
    model_top10,
    X_train_top10,
    y_train_binary,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

print("10 Özellikli Model — 5 Katlamalı Çapraz Doğrulama Sonuçları:\n")
for metric in scoring:
    scores = cv_results_top10[f"test_{metric}"]
    isim = metrik_isimleri[metric]
    print(f"{isim:25s}: {scores.mean():.4f} ± {scores.std():.4f}")

    from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

# Nihai modeli, TÜM eğitim verisiyle (10 özellikle) eğitiyoruz
final_model_10 = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)
final_model_10.fit(X_train_top10, y_train_binary)

y_test_binary = y_test.map({
    "Existing Customer": 0,
    "Attrited Customer": 1
})

y_pred = final_model_10.predict(X_test_top10)
y_pred_proba = final_model_10.predict_proba(X_test_top10)[:, 1]

print("=== NİHAİ TEST SETİ SONUÇLARI (2026 müşteri, daha önce hiç görülmedi) ===\n")
print(f"Doğruluk (Accuracy)  : {accuracy_score(y_test_binary, y_pred):.4f}")
print(f"Kesinlik (Precision) : {precision_score(y_test_binary, y_pred):.4f}")
print(f"Duyarlılık (Recall)  : {recall_score(y_test_binary, y_pred):.4f}")
print(f"F1 Skoru             : {f1_score(y_test_binary, y_pred):.4f}")
print(f"ROC-AUC              : {roc_auc_score(y_test_binary, y_pred_proba):.4f}")

print("\nKarışıklık Matrisi (satır: gerçek, sütun: tahmin):")
print(confusion_matrix(y_test_binary, y_pred))

import joblib

joblib.dump(final_model_10, "churn_model.pkl")
print("\nModel kaydedildi: churn_model.pkl")

import json

metrics_to_save = {
    "cv_18_ozellik": {
        metric: {
            "ortalama": float(cv_results[f"test_{metric}"].mean()),
            "std": float(cv_results[f"test_{metric}"].std())
        }
        for metric in scoring
    },
    "cv_10_ozellik": {
        metric: {
            "ortalama": float(cv_results_top10[f"test_{metric}"].mean()),
            "std": float(cv_results_top10[f"test_{metric}"].std())
        }
        for metric in scoring
    },
    "nihai_test": {
        "accuracy": float(accuracy_score(y_test_binary, y_pred)),
        "precision": float(precision_score(y_test_binary, y_pred)),
        "recall": float(recall_score(y_test_binary, y_pred)),
        "f1": float(f1_score(y_test_binary, y_pred)),
        "roc_auc": float(roc_auc_score(y_test_binary, y_pred_proba)),
        "confusion_matrix": confusion_matrix(y_test_binary, y_pred).tolist()
    },
    "kullanilan_ozellikler": top10_features
}

with open("model_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_to_save, f, ensure_ascii=False, indent=2)

print("\nMetrikler kaydedildi: model_metrics.json")