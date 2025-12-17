"""
Metrics
- Was: Accuracy, Confusion-Matrix, Classification-Report.
- Wo anwenden: Modellbewertung, Fehlerschwerpunkte erkennen.
"""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def run() -> None:
    y_true = np.array([0, 1, 1, 0, 2, 2, 1, 0])
    y_pred = np.array([0, 1, 0, 0, 2, 1, 1, 0])

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print("Accuracy:", round(acc, 3))
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", classification_report(y_true, y_pred))
