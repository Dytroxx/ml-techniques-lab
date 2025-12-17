"""
Shapes & Tensors
- Was: Grundlegende Tensor-Formate, dtype, einfache Reduktionen.
- Wo anwenden: Vorverarbeitung, Debugging von Batch-/Feature-Dimensionen, Kontrolle vor/nach Layern.
"""

import numpy as np
import torch


def describe_tensor(name: str, arr) -> None:
    if isinstance(arr, torch.Tensor):
        print(f"{name}: shape={tuple(arr.shape)}, dtype={arr.dtype}")
    else:
        print(f"{name}: shape={np.shape(arr)}, dtype={arr.dtype}")


def run() -> None:
    x = np.random.rand(3, 4)
    t = torch.tensor(x)
    describe_tensor("t", t)
    print("mean over dim=1 ->", t.mean(dim=1))
