"""
Embeddings
- Was: Sentence-Transformer-Embeddings erzeugen (all-MiniLM-L6-v2), Shape checken.
- Wo anwenden: Semantische Suche, Clustering, Klassifikation als Feature-Ersatz für Bag-of-Words.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


def embed_texts(texts, normalize: bool = True):
    model = SentenceTransformer(MODEL_NAME)
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=normalize)


def run() -> None:
    corpus = [
        "Ich liebe frische Pizza mit Tomaten.",
        "Gestern habe ich einen spannenden Roman gelesen.",
        "Das neuronale Netz lernt semantische Repräsentationen.",
        "Wir suchen nach ähnlichen Sätzen im Vektorraum.",
        "Das Wetter ist heute sonnig und warm.",
    ]
    emb = embed_texts(corpus)
    print(f"Embeddings shape: {emb.shape}")
    print("First embedding (first 5 dims, rounded):", np.round(emb[0][:5], 3))
