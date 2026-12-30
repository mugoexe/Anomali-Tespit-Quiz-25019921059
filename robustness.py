"""Ek deney: üç kayıp fonksiyonu 10 farklı başlangıç ağırlığıyla karşılaştırılır.

Tek bir eğitimdeki küçük farkın kayıp fonksiyonundan mı şanstan mı geldiğini gösterir.
Veri bölmesi sabittir. Bu betik model dosyasını veya config.json'ı değiştirmez.
"""
import keras
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import (BATCH_SIZE, EPOCHS, LEARNING_RATE, PERCENTILE, build_autoencoder,
                    load_splits, make_losses, record_errors)


def main():
    x, test, _ = load_splits()
    y, rows = test.Is_Anomaly.to_numpy(), []
    for seed in range(10):
        keras.utils.set_random_seed(seed)
        start = build_autoencoder().get_weights()
        for name, (loss_name, loss) in make_losses().items():
            m = build_autoencoder(); m.set_weights(start)
            keras.utils.set_random_seed(seed)
            m.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=loss)
            m.fit(x["train"], x["train"], epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
            val, err = record_errors(m, x["val"]), record_errors(m, x["test"])
            pred = err > np.percentile(val, PERCENTILE)
            rows.append({"Seed": seed, "Model": name, "Loss": loss_name, "Val_MSE": val.mean(),
                         "F1": f1_score(y, pred), "FP": int((pred & (y == 0)).sum()),
                         "FN": int((~pred & (y == 1)).sum())})
        print("seed", seed, "bitti", flush=True)
        keras.backend.clear_session()
    df = pd.DataFrame(rows)
    df.round(6).to_csv("results/robustness.csv", index=False)
    print(df.groupby(["Model", "Loss"])[["Val_MSE", "F1", "FP", "FN"]].agg(["mean", "std"]).round(4).to_string())
    print("En düşük Val_MSE sayısı:", df.loc[df.groupby("Seed").Val_MSE.idxmin()].Loss.value_counts().to_dict())


if __name__ == "__main__":
    main()
