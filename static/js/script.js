const riskChartElement = document.getElementById("riskChart");

if (riskChartElement) {
    const dusukRisk = Number(riskChartElement.dataset.dusuk);
    const ortaRisk = Number(riskChartElement.dataset.orta);
    const yuksekRisk = Number(riskChartElement.dataset.yuksek);

    new Chart(riskChartElement, {
        type: "doughnut",
        data: {
            labels: ["Düşük Risk", "Orta Risk", "Yüksek Risk"],
            datasets: [
                {
                    data: [dusukRisk, ortaRisk, yuksekRisk],
                    backgroundColor: ["#10b981", "#f59e0b", "#ef4444"]
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false
        }
    });
}

const ozellikChartElement = document.getElementById("ozellikChart");

if (ozellikChartElement) {
    const etiketler = ozellikChartElement.dataset.etiketler
        .split(",")
        .map(k => k + " özellik");
    const sayilar = (ad) => ozellikChartElement.dataset[ad].split(",").map(Number);

    new Chart(ozellikChartElement, {
        type: "line",
        data: {
            labels: etiketler,
            datasets: [
                { label: "Duyarlılık (Recall)", data: sayilar("recall"), borderColor: "#ef4444", tension: 0.3 },
                { label: "F1 Skoru", data: sayilar("f1"), borderColor: "#2563eb", tension: 0.3 },
                { label: "ROC-AUC", data: sayilar("auc"), borderColor: "#10b981", tension: 0.3 }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false }
    });
}