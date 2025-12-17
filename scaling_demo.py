"""
Scaling/Standardization
- Was: StandardScaler, Mittelwerte/Std prüfen.
- Wo anwenden: Lineare Modelle, kNN, PCA; stabilere und schnellere Optimierung.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler


def run() -> None:
    X = np.random.randn(50, 3) * np.array([3.0, 10.0, 0.5]) + np.array([5.0, -2.0, 1.0])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Original means:", np.round(X.mean(axis=0), 3))
    print("Scaled means:", np.round(X_scaled.mean(axis=0), 3))
    print("Scaled stds:", np.round(X_scaled.std(axis=0), 3))
