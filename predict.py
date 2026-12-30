"""Bölüm 9-10: kaydedilmiş modelle, yeniden eğitim yapmadan tahmin.

  python predict.py --csv factory_dataset.csv --output tahminler.csv
  python predict.py --json '{"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5, "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12}'
  python predict.py --values 50 0.8 3.5 1400 10 12
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import joblib
import keras
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent


class SensorInputError(ValueError):
    """Geçersiz sensör girişi için kontrollü hata."""


class AnomalyDetector:
    def __init__(self, folder=BASE):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.features = self.config["features"]
        self.threshold = self.config["threshold"]
        self.model = keras.models.load_model(folder / self.config["model_file"], compile=False)
        self.scaler = joblib.load(folder / self.config["scaler_file"])

    def validate(self, record):
        """Yalnızca altı sensörü okur; bakım notu, arşiv metni vb. alanlar dikkate alınmaz."""
        values, problems = [], []
        for f in self.features:
            raw = record.get(f)
            if raw is None or (isinstance(raw, str) and not raw.strip()) \
                    or (isinstance(raw, float) and math.isnan(raw)):
                problems.append(f"{f}: sensör bilgisi eksik")
                continue
            try:
                if isinstance(raw, (bool, np.bool_)):
                    raise ValueError
                value = float(raw)
            except (TypeError, ValueError):
                problems.append(f"{f}: sayısal değer bekleniyor, gelen {raw!r}")
                continue
            if not math.isfinite(value):
                problems.append(f"{f}: sonlu bir sayı olmalı, gelen {raw!r}")
            elif value < 0 and f != "Temperature":       # sıcaklık °C olarak negatif olabilir
                problems.append(f"{f}: negatif olamaz, gelen {value:g}")
            else:
                values.append(value)
        if problems:
            raise SensorInputError("; ".join(problems))
        return values

    def errors(self, rows):
        with np.errstate(over="ignore", invalid="ignore"):   # ör. 1e300 gibi uç değerler
            x = self.scaler.transform(pd.DataFrame(rows, columns=self.features)).astype("float32")
            sq = (x - self.model.predict(x, verbose=0)) ** 2
        # Hesap taşarsa sonuç NaN olabilir; NaN > eşik yanlış çıkıp kayıt NORMAL sayılmasın.
        return np.nan_to_num(sq, nan=np.inf, posinf=np.inf)

    def predict_many(self, records):
        """Her kayıt için sonuç döndürür; geçersiz satır diğerlerini durdurmaz."""
        out, valid, index = [None] * len(records), [], []
        for i, r in enumerate(records):
            try:
                valid.append(self.validate(r)); index.append(i)
            except SensorInputError as e:
                out[i] = {"status": "GEÇERSİZ", "error": None, "anomaly": None,
                          "top_sensor": None, "message": str(e)}
        if valid:
            for i, vals, sq in zip(index, valid, self.errors(valid)):
                err = float(sq.mean())
                flag = err > self.threshold
                out[i] = {"status": "ANOMALİ" if flag else "NORMAL", "error": err, "anomaly": int(flag),
                          "top_sensor": self.features[int(sq.argmax())] if flag else None,
                          "message": "Tüm sensörler sıfır: makine kapalı veya sensör bağlantısı kopuk olabilir"
                          if not any(vals) else ""}
        return out

    def predict(self, record):
        """Tek kayıt; geçersiz girişte SensorInputError fırlatır."""
        self.validate(record)
        return self.predict_many([record])[0]


def main():
    p = argparse.ArgumentParser(description="Endüstriyel anomali tahmini (eğitim yapmaz)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", help="Sensör sütunlarını içeren CSV dosyası")
    g.add_argument("--json", help="Tek kayıt, JSON nesnesi")
    g.add_argument("--values", nargs=6, metavar=("TEMP", "VIB", "PRES", "RPM", "CUR", "HOURS"))
    p.add_argument("--output", help="CSV tahminlerinin yazılacağı dosya")
    a = p.parse_args()
    try:
        if a.csv:
            df = pd.read_csv(a.csv)
            if df.empty:
                raise SensorInputError("CSV dosyasında kayıt yok")
            det = AnomalyDetector()
            missing = [f for f in det.features if f not in df.columns]
            if missing:
                raise SensorInputError(f"CSV dosyasında eksik sütun: {', '.join(missing)}")
            res = pd.DataFrame(det.predict_many(df.to_dict("records")))
            res["anomaly"] = res["anomaly"].astype("Int64")      # geçersiz satırlar boş kalır
            if "Record_ID" in df:
                res.insert(0, "Record_ID", df.Record_ID)
            print(res.status.value_counts().to_string())
            if a.output:
                res.to_csv(a.output, index=False, encoding="utf-8-sig")
                print("Yazıldı:", a.output)
            else:
                print(res.head(10).to_string(index=False))
            return
        det = AnomalyDetector()
        record = json.loads(a.json) if a.json else dict(zip(det.features, a.values))
        if not isinstance(record, dict):
            raise SensorInputError("JSON bir nesne olmalı: {\"Temperature\": 50, ...}")
        r = det.predict(record)
        print(f"Sonuç: {r['status']} | hata = {r['error']:.6f} | eşik = {det.threshold:.6f}")
        if r["top_sensor"]:
            print("En çok sapan sensör:", r["top_sensor"])
        if r["message"]:
            print("Uyarı:", r["message"])
    except json.JSONDecodeError as e:
        sys.exit(f"HATA: JSON okunamadı ({e})")
    except SensorInputError as e:
        sys.exit(f"HATA: {e}")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        sys.exit("HATA: CSV okunamadı; dosya boş, bozuk veya UTF-8 değil")
    except OSError as e:
        sys.exit(f"HATA: Dosya açılamadı veya yazılamadı: {e.filename or e}")


if __name__ == "__main__":
    main()
