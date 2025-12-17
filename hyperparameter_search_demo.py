"""
Hyperparameter Search
- Was: RandomizedSearchCV über C bei LogisticRegression.
- Wo anwenden: Schnelle Hyperparameter-Tuning-Schleifen.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform


def run() -> None:
    X, y = make_classification(
        n_samples=400,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        class_sep=1.2,
        random_state=0,
    )
    clf = LogisticRegression(max_iter=2000)
    param_dist = {"C": loguniform(1e-2, 1e2)}

    search = RandomizedSearchCV(
        clf,
        param_distributions=param_dist,
        n_iter=12,
        cv=4,
        scoring="accuracy",
        random_state=0,
    )
    search.fit(X, y)

    print("Best C:", round(search.best_params_["C"], 4))
    print("Best CV accuracy:", round(search.best_score_, 3))
