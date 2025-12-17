"""
Persistence & Serving
- Was: Sklearn-Modell per Joblib speichern/laden; TorchScript für PyTorch.
- Wo anwenden: Deployment, Modellversionierung, Laden ohne Python-Quellmodell.
"""

import io
import joblib
import numpy as np
import torch
from torch import nn

from sklearn.linear_model import LogisticRegression


def run() -> None:
    # Sklearn model save/load
    X = np.random.randn(50, 3)
    y = (X[:, 0] > 0).astype(int)
    clf = LogisticRegression(max_iter=500).fit(X, y)

    buf = io.BytesIO()
    joblib.dump(clf, buf)
    buf.seek(0)
    clf_loaded = joblib.load(buf)

    sample = X[:3]
    print("Sklearn predictions original:", clf.predict(sample))
    print("Sklearn predictions loaded:", clf_loaded.predict(sample))

    # TorchScript example
    model = nn.Linear(3, 1)
    scripted = torch.jit.script(model)
    scripted_buf = io.BytesIO()
    scripted.save(scripted_buf)
    scripted_buf.seek(0)
    reloaded = torch.jit.load(scripted_buf)

    x = torch.randn(2, 3)
    out_orig = model(x)
    out_reload = reloaded(x)
    print("TorchScript outputs close:", torch.allclose(out_orig, out_reload))
