"""
Train/Test Split
- Was: train_test_split mit Stratifizierung.
- Wo anwenden: Faire Auswertung, Vermeidung von Label-Shift zwischen Train/Test.
"""

import numpy as np
from sklearn.model_selection import train_test_split


def run() -> None:
    X = np.random.randn(120, 4)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("X_train shape:", X_train.shape, "y_train mean:", y_train.mean())
    print("X_test shape:", X_test.shape, "y_test mean:", y_test.mean())
