"""
Serialization (state_dict)
- Was: state_dict speichern/laden (in-memory Beispiel).
- Wo anwenden: Checkpoints, Weitertrainieren, Reproduzierbarkeit.
"""

import io
import torch
from torch import nn


def run() -> None:
    model = nn.Linear(4, 2)
    with torch.no_grad():
        model.weight.fill_(0.5)
        model.bias.fill_(0.1)

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)

    reloaded = nn.Linear(4, 2)
    reloaded.load_state_dict(torch.load(buffer))

    same = all(
        torch.equal(a, b) for a, b in zip(model.parameters(), reloaded.parameters())
    )
    print("State dict saved+loaded in-memory; params equal:", same)
