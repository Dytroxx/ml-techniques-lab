"""
Cross-Validation
- Was: 5-fold CV Accuracy mit LogisticRegression.
- Wo anwenden: Stabilere Schätzung der Generalisierung, Hyperparameter-Vorauswahl.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


def run() -> None:
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        class_sep=1.5,
        random_state=42,
    )
    clf = LogisticRegression(max_iter=1000)
    scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    print("CV accuracy mean/std:", round(scores.mean(), 3), round(scores.std(), 3))
    print("Fold scores:", np.round(scores, 3))
