"""Bölüm 2-3: factory_dataset.csv üretimi (1.500 normal + 150 anomali).

Normal kayıtlar bağımsız rastgele sayılar DEĞİLDİR: gerçek bir makinede olduğu gibi
sensörler üç gizli etkene (yük, aşınma, çalışma süresi) bağlı olarak birlikte değişir.
Autoencoder'ın öğrenebileceği bir "normal davranış" ancak böyle bir ilişki varsa oluşur.
"""
import os

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # hangi klasörden çalıştırılırsa çalışsın

SEED = 42
N_NORMAL, N_ANOMALY = 1500, 150
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
RANGES = {  # Ödevde verilen normal aralıklar
    "Temperature": (35, 65), "Vibration": (0.1, 1.5), "Pressure": (2, 5),
    "Motor_RPM": (1000, 1800), "Current": (5, 15), "Working_Hours": (1, 24),
}
DECIMALS = {"Temperature": 2, "Vibration": 3, "Pressure": 3,
            "Motor_RPM": 0, "Current": 2, "Working_Hours": 1}

ARCHIVE = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli "
             "oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık "
             "raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, "
             "Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
             "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve "
             "sonuç Markdown tablosu olarak sunulacaktır.",
}
MAINTENANCE_CODES = ["A-101", "A-103", "A-107"]                    # makine/bakım gözlemleri
ARCHIVED_CODES = ["A-102", "A-104", "A-105", "A-106", "A-108"]     # başka projelerin görevleri


def normal_sensors(n, rng):
    """Üç gizli etkenden altı ilişkili sensör üretir; tüm değerler normal aralıkta kalır."""
    load, wear, hours = rng.uniform(0, 1, (3, n))
    noise = lambda: rng.normal(0, 0.03, n)
    unit = {  # 0-1 ölçeğinde; ağırlıkların toplamı 1
        "Temperature": 0.55 * load + 0.15 * wear + 0.30 * hours + noise(),
        "Vibration": 0.25 * load + 0.75 * wear + noise(),
        "Pressure": 0.80 * load + 0.20 * (1 - wear) + noise(),
        "Motor_RPM": 0.90 * load + 0.10 * (1 - wear) + noise(),
        "Current": 0.75 * load + 0.25 * wear + noise(),
        "Working_Hours": hours,
    }
    return pd.DataFrame({f: RANGES[f][0] + np.clip(unit[f], 0, 1) * (RANGES[f][1] - RANGES[f][0])
                         for f in FEATURES})


def anomalous_sensors(rng):
    """Dört arıza senaryosu. Her biri normal bir makineden başlar, ilgili sensörler bozulur."""
    counts = {"Asiri_Isinma": 40, "Mekanik_Titresim": 40, "Basinc_Kaybi": 35, "Gizli_Uyumsuzluk": 35}
    assert sum(counts.values()) == N_ANOMALY
    parts = []
    for name, n in counts.items():
        d = normal_sensors(n, rng)
        if name == "Asiri_Isinma":          # soğutma arızası: sıcaklık ve akım birlikte yükselir
            d["Temperature"] = rng.uniform(70, 110, n)
            d["Current"] = rng.uniform(15.5, 25, n)
        elif name == "Mekanik_Titresim":    # rulman/bağlantı arızası: titreşim artar, devir düşer
            d["Vibration"] = rng.uniform(1.7, 5, n)
            d["Motor_RPM"] = rng.uniform(600, 1000, n)
        elif name == "Basinc_Kaybi":        # kaçak: basınç düşer, motor telafi için fazla akım çeker
            d["Pressure"] = rng.uniform(0.2, 1.8, n)
            d["Current"] = d["Current"] + rng.uniform(1, 5, n)
        else:                               # değerler tek tek NORMAL aralıkta, ilişkileri bozuk
            d["Motor_RPM"] = rng.uniform(1550, 1800, n)
            d["Current"] = rng.uniform(5, 9, n)
        d["Scenario"] = name
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def main():
    rng = np.random.default_rng(SEED)
    normal = normal_sensors(N_NORMAL, rng).assign(Scenario="Normal", Is_Anomaly=0)
    df = pd.concat([normal, anomalous_sensors(rng).assign(Is_Anomaly=1)], ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    for f in FEATURES:
        df[f] = df[f].round(DECIMALS[f])
    df["Motor_RPM"] = df["Motor_RPM"].astype(int)

    df.insert(0, "Record_ID", [f"R{i:05d}" for i in range(1, len(df) + 1)])
    df.insert(1, "Machine_ID", [f"M{i:03d}" for i in rng.integers(1, 51, len(df))])
    # Notlar etiketten bağımsız atanır: arşiv metni arızanın kanıtı değildir.
    text = lambda codes: [f"{c}: {ARCHIVE[c]}" for c in rng.choice(codes, len(df))]
    df["Maintenance_Note"] = text(MAINTENANCE_CODES)
    df["Archived_Task"] = text(ARCHIVED_CODES)

    # Senaryo adı veri setine konmaz (etiket sızıntısı olurdu); yalnızca analiz için ayrı dosyada.
    df[["Record_ID", "Scenario"]].to_csv("results/scenarios.csv", index=False)
    df = df[["Record_ID", "Machine_ID", *FEATURES, "Is_Anomaly", "Maintenance_Note", "Archived_Task"]]
    df.to_csv("factory_dataset.csv", index=False, encoding="utf-8-sig")

    ok = df[df.Is_Anomaly == 0]
    for f, (lo, hi) in RANGES.items():
        assert ok[f].between(lo, hi).all(), f"{f} normal aralık dışında"
    print(df.shape, df.Is_Anomaly.value_counts().to_dict())
    print(ok[FEATURES].agg(["min", "max", "mean"]).round(2).to_string())


if __name__ == "__main__":
    main()
