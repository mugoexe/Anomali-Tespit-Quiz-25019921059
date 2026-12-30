"""Bölüm 4-8 ve 10: ön işleme, üç kayıp fonksiyonu deneyi, değerlendirme, kaydetme."""
import json
import time

import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from common import (BATCH_SIZE, EPOCHS, FEATURES, HUBER_DELTA, LEARNING_RATE, PERCENTILE,
                    SEED, build_autoencoder, load_splits, make_losses, record_errors)

COLORS = {"Model A": "#257de0", "Model B": "#f47230", "Model C": "#00b894"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True,
                     "font.size": 10, "axes.titlesize": 11, "figure.dpi": 140})


def manual_param_count():
    sizes = [len(FEATURES), 64, 32, 16, 3, 16, 32, 64, len(FEATURES)]
    total = 0
    print("\nElle parametre hesabı: girdi x nöron + bias")
    for a, b in zip(sizes, sizes[1:]):
        print(f"  {a:>2} x {b:>2} + {b:>2} = {a * b + b}")
        total += a * b + b
    return total


def metrics(y, pred):
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred), F1=f1_score(y, pred))


def main():
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    x, test_df, scaler = load_splits()
    y_test = test_df.Is_Anomaly.to_numpy()
    print(f"Eğitim {x['train'].shape} | Doğrulama {x['val'].shape} | Test {x['test'].shape} "
          f"({(y_test == 0).sum()} normal + {y_test.sum()} anomali)")
    print(f"Eğitimde GİRDİ dizisi: {x['train'].shape}  HEDEF dizisi: {x['train'].shape} (hedef = girdi)")

    reference = build_autoencoder()
    with open("results/model_summary.txt", "w", encoding="utf-8") as f:
        reference.summary(print_fn=lambda s, **_: f.write(s + "\n"))
    reference.summary()
    manual = manual_param_count()
    assert manual == reference.count_params()
    print(f"  Toplam = {manual}; model.count_params() = {reference.count_params()} -> eşleşti")
    start_weights = reference.get_weights()

    # Isınma: TensorFlow'un ilk çağrı maliyeti Model A'nın süresine yazılmasın.
    warm = build_autoencoder()
    warm.compile(optimizer="adam", loss="mse")
    warm.fit(x["train"], x["train"], epochs=1, batch_size=BATCH_SIZE, verbose=0)

    steps = int(np.ceil(len(x["train"]) / BATCH_SIZE))
    models, histories, errors, rows, preds = {}, [], {}, [], {}
    for name, (loss_name, loss) in make_losses().items():
        model = build_autoencoder()
        model.set_weights(start_weights)                       # aynı başlangıç ağırlıkları
        assert all(np.array_equal(a, b) for a, b in zip(model.get_weights(), start_weights))
        keras.utils.set_random_seed(SEED)                      # aynı karıştırma sırası
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=loss)
        t0 = time.perf_counter()
        h = model.fit(x["train"], x["train"], validation_data=(x["val"], x["val"]),
                      epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0).history
        seconds = time.perf_counter() - t0
        assert int(model.optimizer.iterations.numpy()) == steps * EPOCHS

        val_err, test_err = record_errors(model, x["val"]), record_errors(model, x["test"])
        threshold = float(np.percentile(val_err, PERCENTILE))  # yalnızca doğrulama verisi
        pred = (test_err > threshold).astype(int)
        rec = model.predict(x["test"], verbose=0)
        n = y_test == 0
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        rows.append({"Model": name, "Loss": loss_name,
                     "Huber_Delta": HUBER_DELTA if loss_name == "Huber" else "",
                     **metrics(y_test, pred), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "Val_MSE": val_err.mean(),
                     "Val_MAE": np.abs(x["val"] - model.predict(x["val"], verbose=0)).mean(),
                     "Test_Normal_MSE": test_err[n].mean(),
                     "Test_Normal_MAE": np.abs(x["test"][n] - rec[n]).mean(),
                     "Test_All_MSE": test_err.mean(), "Test_All_MAE": np.abs(x["test"] - rec).mean(),
                     "Train_Time_s": seconds, "Final_Train_Loss": h["loss"][-1],
                     "Final_Val_Loss": h["val_loss"][-1], "Threshold": threshold,
                     "Iterations": steps * EPOCHS})
        histories.append(pd.DataFrame({"Model": name, "Loss_Function": loss_name,
                                       "Epoch": range(1, EPOCHS + 1), "Train_Loss": h["loss"],
                                       "Val_Loss": h["val_loss"]}))
        models[name], errors[name], preds[name] = model, test_err, pred

    results = pd.DataFrame(rows)
    results.round(6).to_csv("results.csv", index=False)
    history = pd.concat(histories)
    history.round(6).to_csv("results/training_history.csv", index=False)
    print("\n" + results.drop(columns="Huber_Delta").round(4).T.to_string(header=False))

    # Senaryo bazında yakalama oranı
    scen = pd.read_csv("results/scenarios.csv").set_index("Record_ID").Scenario
    by = pd.DataFrame({m: pd.Series(p, index=test_df.Record_ID) for m, p in preds.items()})
    by["Scenario"] = scen.loc[by.index].to_numpy()
    table = by.groupby("Scenario").mean().round(4)
    table.insert(0, "Kayit", by.groupby("Scenario").size())
    table.to_csv("results/detection_by_scenario.csv")
    print("\nAnomali olarak işaretlenme oranı\n" + table.to_string())

    # En iyi model: DOĞRULAMA kümesindeki ortak hata (test sonucu seçimde kullanılmaz)
    best = results.loc[results.Val_MSE.idxmin()]
    bn = best.Model
    models[bn].save("anomaly_model.keras")
    joblib.dump(scaler, "scaler.joblib")
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump({"model_file": "anomaly_model.keras", "scaler_file": "scaler.joblib",
                   "model_name": bn, "training_loss": best.Loss, "features": FEATURES,
                   "threshold": best.Threshold, "threshold_percentile": PERCENTILE,
                   "error_method": "record_mse_scaled",
                   "selection_metric": "validation_record_mse"}, f, indent=2, ensure_ascii=False)
    # Kaydetme ÖNCESİ, bellekteki modelin tahminleri; test_system.py bunlarla karşılaştırır.
    before = test_df[["Record_ID", "Is_Anomaly"]].copy()
    before["Error"], before["Prediction"] = errors[bn], preds[bn]
    before.to_csv("results/predictions_before_save.csv", index=False)
    print(f"\nSeçilen: {bn} ({best.Loss}), eşik {best.Threshold:.6f}")

    # Eşik yükseldiğinde ne olur? (Yalnızca analiz; eşik seçiminde kullanılmaz.)
    sweep = pd.DataFrame([{"Threshold_x": k, "Threshold": k * best.Threshold,
                           **metrics(y_test, (errors[bn] > k * best.Threshold).astype(int)),
                           "FP": int(((errors[bn] > k * best.Threshold) & (y_test == 0)).sum()),
                           "FN": int(((errors[bn] <= k * best.Threshold) & (y_test == 1)).sum())}
                          for k in (0.5, 1, 2, 5, 10, 20, 50)])
    sweep.round(4).to_csv("results/threshold_sweep.csv", index=False)
    print("\n" + sweep.round(4).to_string(index=False))
    plots(history, results, errors, y_test, sweep)


def plots(history, results, errors, y, sweep):
    # 1) Kayıplar farklı ölçekte olduğu için her model kendi panelinde
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, (name, g) in zip(axes, history.groupby("Model")):
        ax.plot(g.Epoch, g.Train_Loss, color=COLORS[name], lw=2, label="Eğitim")
        ax.plot(g.Epoch, g.Val_Loss, color="#444444", lw=2, ls="--", label="Doğrulama")
        ax.set(title=f"{name} ({g.Loss_Function.iloc[0]})", xlabel="Epoch", ylabel="Kayıp", ylim=(0, None),
               xticks=[1, 5, 10, 15, 20])
        ax.legend(frameon=False)
    fig.savefig("plots/training_curves.png"); plt.close(fig)

    # 2) Hata dağılımı ve eşik
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, layout="constrained")
    lo = min(e.min() for e in errors.values()); hi = max(e.max() for e in errors.values())
    bins = np.geomspace(lo, hi, 45)
    for ax, (_, r) in zip(axes, results.iterrows()):
        e = errors[r.Model]
        ax.hist(e[y == 0], bins, color="#257de0", alpha=.75, label="Normal")
        ax.hist(e[y == 1], bins, color="#f47230", alpha=.75, label="Anomali")
        ax.axvline(r.Threshold, color="#191919", lw=1.5, ls="--", label=f"Eşik = {r.Threshold:.3f}")
        ax.set(xscale="log", title=f"{r.Model} ({r.Loss})", xlabel="Kayıt başına MSE (log ölçek)")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Test kaydı sayısı")
    fig.savefig("plots/error_distribution.png"); plt.close(fig)

    # 3) Confusion matrix
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, (_, r) in zip(axes, results.iterrows()):
        m = np.array([[r.TN, r.FP], [r.FN, r.TP]], dtype=int)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=300); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{[['TN', 'FP'], ['FN', 'TP']][i][j]}\n{m[i, j]}", ha="center", va="center",
                        fontsize=13, color="white" if m[i, j] > 160 else "#191919")
        ax.set(title=f"{r.Model} ({r.Loss})", xticks=[0, 1], yticks=[0, 1], xlabel="Tahmin",
               xticklabels=["Normal", "Anomali"], yticklabels=["Normal", "Anomali"], ylabel="Gerçek")
    fig.savefig("plots/confusion_matrices.png"); plt.close(fig)

    # 4) Eşik etkisi
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for col, c, ls in (("Precision", "#257de0", "-"), ("Recall", "#f47230", "-"), ("F1", "#00b894", "--")):
        ax.plot(sweep.Threshold_x, sweep[col], color=c, lw=2, ls=ls, marker="o", ms=6, label=col)
    ax.set(xscale="log", ylim=(0, 1.05), xlabel="Eşik (seçilen eşiğin katı, log ölçek)", ylabel="Skor",
           title="Eşik yükseltildiğinde sistemin davranışı")
    ax.set_xticks(sweep.Threshold_x, [f"{k:g}x" for k in sweep.Threshold_x]); ax.minorticks_off()
    ax.legend(frameon=False)
    fig.savefig("plots/threshold_effect.png"); plt.close(fig)


if __name__ == "__main__":
    main()
