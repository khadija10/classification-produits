"""Métriques communes B1 / B2 : F1 pondéré, accuracy, F1 par classe, matrice de confusion."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def evaluate(y_true, y_pred, codes, out_dir, name, proba=None, extra=None):
    """Calcule et sauvegarde toutes les métriques exigées. Renvoie le dict des scores globaux.

    codes : liste des prdtypecode, l'indice = l'étiquette entière.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(codes)))
    res = {
        "model": name,
        "n_test": int(len(y_true)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if proba is not None:
        top3 = np.argsort(-proba, axis=1)[:, :3]
        res["top3_accuracy"] = float(np.mean([t in row for t, row in zip(y_true, top3)]))
    if extra:
        res.update(extra)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per = pd.DataFrame({"label": labels, "prdtypecode": codes, "precision": p, "recall": r, "f1": f, "support": s})
    per.to_csv(out_dir / "per_class.csv", index=False)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=codes, columns=codes).to_csv(out_dir / "confusion_matrix.csv")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    plot_confusion(cm, codes, out_dir / "confusion_matrix.png", f"{name} — matrice de confusion normalisée (test)")
    return res


def plot_confusion(cm, codes, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(codes)), [str(c) for c in codes], rotation=90, fontsize=7)
    ax.set_yticks(range(len(codes)), [str(c) for c in codes], fontsize=7)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    for i in range(len(codes)):
        for j in range(len(codes)):
            if cmn[i, j] >= 0.05:
                ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if cmn[i, j] > 0.5 else "#222")
    ax.set_title(title, fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="part des exemples de la classe réelle")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def class_weights(labels, n_classes, power=0.5):
    """Poids de classe pour la perte : (fréquence)^-power, normalisés à une moyenne de 1.

    power=0.5 (racine de l'inverse de la fréquence) atténue le déséquilibre sans sur-pondérer
    les classes rares au point de dégrader le F1 pondéré.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    w = np.power(np.maximum(counts, 1) / counts.sum(), -power)
    return w / w.mean()
