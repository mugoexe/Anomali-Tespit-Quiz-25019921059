"""Eğitim betiklerinin ortak parçaları: ön işleme, model ve hata ölçümü."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # hangi klasörden çalıştırılırsa çalışsın
import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
EPOCHS, BATCH_SIZE, LEARNING_RATE, HUBER_DELTA = 20, 32, 0.001, 1.0
PERCENTILE = 95


def make_losses():
    return {"Model A": ("MSE", keras.losses.MeanSquaredError()),
            "Model B": ("MAE", keras.losses.MeanAbsoluteError()),
            "Model C": ("Huber", keras.losses.Huber(delta=HUBER_DELTA))}


def load_splits(path="factory_dataset.csv"):
    """Normal kayıtları %70/%10/%20 böler; anomalilerin tamamı yalnızca test kümesine girer."""
    df = pd.read_csv(path)
    normal, anomaly = df[df.Is_Anomaly == 0], df[df.Is_Anomaly == 1]
    train, rest = train_test_split(normal, train_size=0.70, random_state=SEED)
    val, test_normal = train_test_split(rest, train_size=1 / 3, random_state=SEED)
    test = pd.concat([test_normal, anomaly])
    scaler = StandardScaler().fit(train[FEATURES])      # yalnızca eğitim verisi
    x = {k: scaler.transform(d[FEATURES]).astype("float32")
         for k, d in {"train": train, "val": val, "test": test}.items()}
    return x, test, scaler


def build_autoencoder():
    n = len(FEATURES)
    return keras.Sequential([
        keras.Input(shape=(n,), name="giris"),
        layers.Dense(64, activation="relu", name="encoder_64"),
        layers.Dense(32, activation="relu", name="encoder_32"),
        layers.Dense(16, activation="relu", name="encoder_16"),
        layers.Dense(3, activation="linear", name="bottleneck_3"),
        layers.Dense(16, activation="relu", name="decoder_16"),
        layers.Dense(32, activation="relu", name="decoder_32"),
        layers.Dense(64, activation="relu", name="decoder_64"),
        layers.Dense(n, activation="linear", name="cikis"),
    ], name="autoencoder")


def record_errors(model, x):
    """Bütün modeller için ortak hata: ölçeklenmiş uzayda kayıt başına MSE."""
    return np.mean((x - model.predict(x, verbose=0)) ** 2, axis=1)
