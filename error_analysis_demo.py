"""
Error Analysis
- Was: Confusion-Matrix, Fehlklassifizierungen mit Indizes.
- Wo anwenden: Zielgerichtete Datenbereinigung, Klassen-spezifische Verbesserungen.
"""

import numpy as np
from sklearn.metrics import confusion_matrix


def run() -> None:
    y_true = np.array([0, 1, 2, 1, 0, 2, 2, 1, 0])
    y_pred = np.array([0, 2, 2, 1, 0, 1, 2, 0, 0])

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix:\n", cm)

    mis_idx = np.where(y_true != y_pred)[0]
    print("Misclassified indices and pairs (true -> pred):")
    for i in mis_idx:
        print(f"  idx={i}: {y_true[i]} -> {y_pred[i]}")
