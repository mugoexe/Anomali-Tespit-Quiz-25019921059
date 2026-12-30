"""Bölüm 9-10 doğrulama testleri. Ayrı bir süreçte çalışır; model yalnızca diskten yüklenir."""
import numpy as np
import pandas as pd

from generate_data import ARCHIVE
from predict import AnomalyDetector, SensorInputError

NORMAL = {"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5, "Motor_RPM": 1400,
          "Current": 10, "Working_Hours": 12.5}
CASES = [
    ("Normal çalışma değerleri", NORMAL, "NORMAL"),
    ("Aşırı sıcaklık (120)", {**NORMAL, "Temperature": 120}, "ANOMALİ"),
    ("Yüksek titreşim (6)", {**NORMAL, "Vibration": 6}, "ANOMALİ"),
    ("Negatif motor devri (-1200)", {**NORMAL, "Motor_RPM": -1200}, "HATA"),
    ("Eksik sensör bilgisi (Pressure yok)", {k: v for k, v in NORMAL.items() if k != "Pressure"}, "HATA"),
    ("Sayısal alana metin (Current='yüksek')", {**NORMAL, "Current": "yüksek"}, "HATA"),
    ("Tüm sensörler sıfır", dict.fromkeys(NORMAL, 0), "ANOMALİ"),
]


def main():
    det, rows = AnomalyDetector(), []
    for name, record, expected in CASES:
        try:
            r = det.predict(record)
            got, err, msg = r["status"], r["error"], r["message"]
        except SensorInputError as e:
            got, err, msg = "HATA", None, str(e)
        rows.append({"Test": name, "Beklenen": expected, "Sonuc": got, "Hata_Degeri": err,
                     "Mesaj": msg, "Gecti": got == expected})

    # Aynı sensörler, tamamen farklı bakım ve arşiv metinleri
    m1 = {**NORMAL, "Machine_ID": "M001", "Maintenance_Note": ARCHIVE["A-103"], "Archived_Task": ARCHIVE["A-108"]}
    m2 = {**NORMAL, "Machine_ID": "M002", "Maintenance_Note": ARCHIVE["A-101"], "Archived_Task": ARCHIVE["A-105"]}
    r1, r2 = det.predict(m1), det.predict(m2)
    rows.append({"Test": "Aynı sensör, farklı not/arşiv (2 makine)", "Beklenen": "Fark yok",
                 "Sonuc": "Fark yok" if r1 == r2 else "Fark var", "Hata_Degeri": r1["error"],
                 "Mesaj": f"M001 = {r1['error']:.6f}, M002 = {r2['error']:.6f}", "Gecti": r1 == r2})

    # Kaydetme öncesi (train.py belleğindeki model) ile yeniden yükleme sonrası
    before = pd.read_csv("results/predictions_before_save.csv")
    data = pd.read_csv("factory_dataset.csv").set_index("Record_ID").loc[before.Record_ID]
    after = pd.DataFrame(det.predict_many(data.to_dict("records")))
    diff = float(np.abs(after.error - before.Error).max())
    same = bool((after.anomaly == before.Prediction).all())
    rows.append({"Test": f"Kaydet/yükle eşleşmesi ({len(before)} kayıt)", "Beklenen": "Eşleşti",
                 "Sonuc": "Eşleşti" if same and diff < 1e-4 else "Eşleşmedi", "Hata_Degeri": None,
                 "Mesaj": f"Sınıflar aynı: {same}, en büyük hata farkı: {diff:.2e}",
                 "Gecti": same and diff < 1e-4})

    out = pd.DataFrame(rows)
    out.to_csv("results/system_tests.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    assert out.Gecti.all(), "Başarısız test var"
    print(f"\n{len(out)}/{len(out)} test geçti")


if __name__ == "__main__":
    main()
