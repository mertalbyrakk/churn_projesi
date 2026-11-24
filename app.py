import os
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request
from functools import lru_cache
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open("model_metrics.json", "r", encoding="utf-8") as f:
    model_metrics = json.load(f)

with open(os.path.join(BASE_DIR, "feature_count_metrics.json"), "r", encoding="utf-8") as f:
    fc_metrics = json.load(f)

modeller = {
    k: joblib.load(os.path.join(BASE_DIR, "models", f"churn_model_{k}.pkl"))
    for k in range(3, 11)
}

app = Flask(__name__)

model = joblib.load("churn_model.pkl")

data = pd.read_csv("data/BankChurners.csv")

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

# Eğitimdekiyle birebir aynı bölme (aynı random_state ve stratify)
y_all = data["Attrition_Flag"].map({"Existing Customer": 0, "Attrited Customer": 1})
X_tr, X_te, y_tr, y_te = train_test_split(
    data[top10_features], y_all,
    test_size=0.20, random_state=42, stratify=y_all
)

@lru_cache(maxsize=64)
def model_egit(ozellikler):
    liste = list(ozellikler)
    m = RandomForestClassifier(
        n_estimators=300, random_state=42,
        class_weight="balanced", n_jobs=-1
    )
    m.fit(X_tr[liste], y_tr)
    tahmin = m.predict(X_te[liste])
    olasilik = m.predict_proba(X_te[liste])[:, 1]
    bilgi = {
        "recall": recall_score(y_te, tahmin),
        "precision": precision_score(y_te, tahmin),
        "f1": f1_score(y_te, tahmin),
        "roc_auc": roc_auc_score(y_te, olasilik),
    }
    return m, bilgi

# Her müşteri için churn olasılığını hesaplayıp veri setine yeni bir sütun olarak ekliyoruz
X_all = data[top10_features]
data["Churn_Risk_Skor"] = model.predict_proba(X_all)[:, 1]  # 0-1 arası olasılık

def risk_seviyesi(skor):
    if skor >= 0.7:
        return "high", "Yüksek"
    elif skor >= 0.3:
        return "medium", "Orta"
    else:
        return "low", "Düşük"

@app.route("/")
def dashboard():
    toplam_musteri = len(data)
    dusuk_risk = (data["Churn_Risk_Skor"] < 0.3).sum()
    orta_risk = ((data["Churn_Risk_Skor"] >= 0.3) & (data["Churn_Risk_Skor"] < 0.7)).sum()
    yuksek_risk = (data["Churn_Risk_Skor"] >= 0.7).sum()

    # En riskli 5 müşteriyi seçiyoruz
    en_riskli = data.sort_values("Churn_Risk_Skor", ascending=False).head(5)

    return render_template(
        "dashboard.html",
        toplam_musteri=toplam_musteri,
        dusuk_risk=dusuk_risk,
        orta_risk=orta_risk,
        yuksek_risk=yuksek_risk,
        en_riskli=en_riskli.to_dict(orient="records")
    )

@app.route("/customers")
def customers():
    musteriler = data.sort_values("Churn_Risk_Skor", ascending=False)
    return render_template(
        "customers.html",
        musteriler=musteriler.to_dict(orient="records")
    )

@app.route("/model-performance")
def model_performance():
    ks = sorted(fc_metrics, key=int)
    grafik = {
        "k": ks,
        "recall": [round(fc_metrics[k]["cv"]["recall"] * 100, 2) for k in ks],
        "f1": [round(fc_metrics[k]["cv"]["f1"] * 100, 2) for k in ks],
        "auc": [round(fc_metrics[k]["cv"]["roc_auc"] * 100, 2) for k in ks],
    }
    return render_template(
        "model_performance.html",
        metrics=model_metrics,
        fc=fc_metrics,
        grafik=grafik
    )

FORM_ALANLARI = [
    {"ad": "Total_Trans_Ct", "etiket": "Yıllık İşlem Sayısı"},
    {"ad": "Total_Trans_Amt", "etiket": "Yıllık İşlem Tutarı"},
    {"ad": "Total_Revolving_Bal", "etiket": "Devreden Bakiye"},
    {"ad": "Total_Ct_Chng_Q4_Q1", "etiket": "İşlem Sayısı Değişimi (Yıl Sonu / Yıl Başı)"},
    {"ad": "Total_Relationship_Count", "etiket": "İlişki/Ürün Sayısı"},
    {"ad": "Avg_Utilization_Ratio", "etiket": "Kredi Kullanım Oranı (0-1 arası)"},
    {"ad": "Total_Amt_Chng_Q4_Q1", "etiket": "İşlem Tutarı Değişimi (Yıl Sonu / Yıl Başı)"},
    {"ad": "Months_Inactive_12_mon", "etiket": "İnaktif Ay Sayısı (Son 12 Ay)"},
    {"ad": "Contacts_Count_12_mon", "etiket": "Banka Temas Sayısı (Son 12 Ay)"},
    {"ad": "Credit_Limit", "etiket": "Kredi Limiti"},
]

# Formda başlangıç değeri olarak gösterilecek medyan değerler
VARSAYILAN = data[top10_features].median().round(2).to_dict()

@app.route("/churn-prediction", methods=["GET", "POST"])
def churn_prediction():
    secili = [f for f in top10_features if f in request.values.getlist("f")]
    uyari = None
    if len(secili) < 2:
        if request.values.getlist("f"):
            uyari = "En az 2 özellik seçmelisiniz."
        secili = list(top10_features)

    model_k, model_bilgi = model_egit(tuple(secili))

    sonuc = None
    girdiler = {}
    if request.method == "POST":
        try:
            girdiler = {f: float(request.form[f]) for f in secili}
            skor = model_k.predict_proba(pd.DataFrame([girdiler])[secili])[0, 1]
            kod, ad = risk_seviyesi(skor)
            sonuc = {"skor": round(skor * 100), "kod": kod, "ad": ad}
        except (ValueError, KeyError):
            sonuc = {"hata": "Lütfen tüm alanları sayısal değerlerle doldurun."}

    hizli = {
        "En etkili 3": top10_features[:3],
        "En etkili 5": top10_features[:5],
        "Tümü (10)": top10_features,
        "En zayıf 3": top10_features[-3:],
    }

    return render_template(
        "churn_prediction.html",
        sonuc=sonuc,
        girdiler=girdiler,
        tum_alanlar=FORM_ALANLARI,
        secili=secili,
        varsayilan=VARSAYILAN,
        model_bilgi=model_bilgi,
        hizli=hizli,
        uyari=uyari
    )

@app.route("/customers/<int:customer_id>")
def customer_detail(customer_id):
    musteri = data[data["CLIENTNUM"] == customer_id]

    if musteri.empty:
        return "Müşteri bulunamadı", 404

    musteri = musteri.iloc[0]

    return render_template(
        "customer_detail.html",
        musteri=musteri
    )

def oneri_uret(m):
    oneriler = []
    if m["Months_Inactive_12_mon"] >= 3:
        oneriler.append("Kartı yeniden aktive edecek kişisel kampanya teklifi")
    if m["Contacts_Count_12_mon"] >= 4:
        oneriler.append("Öncelikli müşteri temsilcisi ile birebir görüşme")
    if m["Total_Relationship_Count"] <= 2:
        oneriler.append("Ek ürün/paket önerisi (çapraz satış)")
    if m["Total_Ct_Chng_Q4_Q1"] < 0.5:
        oneriler.append("Düşen işlem aktivitesi için harcama bazlı cashback kampanyası")
    if m["Avg_Utilization_Ratio"] < 0.1:
        oneriler.append("Kart kullanımını artıracak puan/indirim fırsatı")
    if not oneriler:
        oneriler.append("Genel sadakat programı daveti")
    return oneriler


@app.route("/retention")
def retention():
    riskli = data[data["Churn_Risk_Skor"] >= 0.7].sort_values(
        "Churn_Risk_Skor", ascending=False
    )
    kayitlar = riskli.head(20).to_dict(orient="records")
    for m in kayitlar:
        m["oneriler"] = oneri_uret(m)
    return render_template(
        "retention.html",
        musteriler=kayitlar,
        toplam_riskli=len(riskli)
    )

if __name__ == "__main__":
    app.run(debug=True)