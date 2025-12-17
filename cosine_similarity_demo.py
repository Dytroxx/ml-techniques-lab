"""
Cosine Similarity
- Was: Cosine-Similarity-Matrix zwischen Embeddings berechnen.
- Wo anwenden: Ranking ähnlicher Texte, Near-Duplicate-Erkennung, Reranking vor Retrieval.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from embeddings_demo import embed_texts


def run() -> None:
    corpus = [
        "Ich liebe frische Pizza mit Tomaten.",
        "Gestern habe ich einen spannenden Roman gelesen.",
        "Das neuronale Netz lernt semantische Repräsentationen.",
        "Wir suchen nach ähnlichen Sätzen im Vektorraum.",
        "Das Wetter ist heute sonnig und warm.",
    ]
    emb = embed_texts(corpus)
    sim = cosine_similarity(emb, emb)
    print("Cosine similarity matrix (rounded):\n", np.round(sim, 3))
