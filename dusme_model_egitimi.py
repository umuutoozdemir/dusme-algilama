"""Dusme algilama: esik yontemi ve Random Forest (UniMiB SHAR).
Colab'da acc_data.mat ve acc_labels.mat dosyalarini yukleyip calistirin."""
import json
import time
import numpy as np
from scipy.io import loadmat
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix, f1_score

G = 9.80665
X = loadmat("acc_data.mat")["acc_data"]        # N x 453 (151 x, 151 y, 151 z)
L = loadmat("acc_labels.mat")["acc_labels"]    # sinif, kisi, deneme
y = (L[:, 0] >= 10).astype(int)                # 10-17: dusme, 1-9: gunluk aktivite
groups = L[:, 1]

# Yonden bagimsiz ivme buyuklugu
smv = np.sqrt(X[:, :151] ** 2 + X[:, 151:302] ** 2 + X[:, 302:] ** 2)
medyan = np.median(smv)
print("Ornek:", len(y), "| dusme:", y.sum(), "| ADL:", (y == 0).sum())
print("Medyan ivme (9.8 civari olmali):", round(float(medyan), 2))
assert 7 < medyan < 13, "Birim/yercekimi beklenenden farkli; sonucu bana gonderin."
smv = smv / G


def features(s):
    """Telefondaki JavaScript kodunda birebir ayni sirayla hesaplanacak."""
    d = np.diff(s)
    spec = np.abs(np.fft.rfft(s - s.mean()))
    return [s.max(), s.min(), s.mean(), s.std(), s.max() - s.min(),
            np.abs(d).max(), np.abs(d).mean(), np.mean(s ** 2),
            s[:50].std(), s[50:100].std(), s[100:].std(), s[100:].mean(),
            spec[1:8].sum(), spec[8:16].sum(), spec[16:].sum()]


F = np.array([features(s) for s in smv])


def metrics(true, pred):
    tn, fp, fn, tp = confusion_matrix(true, pred).ravel()
    return [tp / (tp + fn), tn / (tn + fp), f1_score(true, pred), fp / (fp + tn),
            (tp + tn) / (tp + tn + fp + fn)]


def new_model():
    return RandomForestClassifier(n_estimators=50, max_depth=10,
                                  class_weight="balanced", random_state=42)


res_th, res_rf = [], []
for train, test in GroupKFold(n_splits=5).split(F, y, groups):   # kisiden bagimsiz
    peak = F[:, 0]
    ths = np.arange(1.5, 6.0, 0.05)
    best = max(ths, key=lambda t: f1_score(y[train], peak[train] > t))
    res_th.append(metrics(y[test], (peak[test] > best).astype(int)))
    model = new_model().fit(F[train], y[train])
    res_rf.append(metrics(y[test], model.predict(F[test])))

for name, r in [("Esik", res_th), ("Random Forest", res_rf)]:
    m, s = np.mean(r, axis=0), np.std(r, axis=0)
    print(f"\n{name}")
    for i, k in enumerate(["Duyarlilik", "Ozgulluk", "F1", "Yanlis alarm", "Dogruluk"]):
        print(f"  {k}: %{100 * m[i]:.2f} (+/- {100 * s[i]:.2f})")

# Son model tum veriyle egitilir ve telefon icin disa aktarilir
model = new_model().fit(F, y)
trees = []
for est in model.estimators_:
    t = est.tree_
    v = t.value[:, 0, :]
    trees.append({"f": t.feature.tolist(), "t": t.threshold.tolist(),
                  "l": t.children_left.tolist(), "r": t.children_right.tolist(),
                  "p": (v[:, 1] / v.sum(axis=1)).tolist()})
with open("model.json", "w") as fh:
    json.dump(trees, fh)

model.n_jobs = 1
start = time.perf_counter()
for i in range(100):
    model.predict([features(smv[i])])
print(f"\nCikarim suresi (Colab): {(time.perf_counter() - start) * 10:.1f} ms")
print("model.json kaydedildi.")
