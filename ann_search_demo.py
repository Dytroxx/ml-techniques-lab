"""
ANN / Nearest Neighbors
- Was: Cosine-kNN auf Embeddings (sklearn NearestNeighbors).
- Wo anwenden: Kleine/mittlere semantische Suchen, Kandidatengenerierung.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from embeddings_demo import embed_texts


def run() -> None:
    corpus = [
        "Pizza mit viel Käse",
        "Sonniger Tag am Strand",
        "Neuronale Netze und Backprop",
        "Starker Regen und Wind",
        "Transformer Modelle lernen Semantik",
    ]
    emb = embed_texts(corpus)

    nn = NearestNeighbors(metric="cosine", n_neighbors=2)
    nn.fit(emb)

    queries = [
        "Heißer Sommertag und Sonne",
        "Gute Margherita mit Mozzarella",
    ]
    q_emb = embed_texts(queries)
    dists, idxs = nn.kneighbors(q_emb)

    for q, dist_row, idx_row in zip(queries, dists, idxs):
        print(f"\nQuery: {q}")
        for dist, idx in zip(dist_row, idx_row):
            print(f"  match={corpus[idx]} | cosine dist={dist:.3f}")
