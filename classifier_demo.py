"""
Klassifikator & Prediction
- Was: Labels definieren, Embeddings -> LogisticRegression trainieren, Vorhersage + Confidence.
- Wo anwenden: Schnellstart-Textklassifikation, Baseline-Modelle, Few-shot via Embeddings.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from embeddings_demo import embed_texts


def run() -> None:
    texts = [
        "Pizza mit viel Käse schmeckt großartig.",
        "Heute ist es sehr sonnig und warm draußen.",
        "Das neuronale Netz hat eine hohe Genauigkeit erreicht.",
        "Ich koche gern Pasta mit frischen Tomaten.",
        "Der Himmel ist wolkenlos und es wird heiß.",
        "Transformer-Modelle erfassen semantische Bedeutung gut.",
    ]
    labels = ["food", "weather", "ml", "food", "weather", "ml"]

    emb = embed_texts(texts)
    clf = LogisticRegression(max_iter=1000, multi_class="auto")
    clf.fit(emb, labels)

    test_texts = [
        "Morgen soll es 30 Grad werden und sonnig sein.",
        "Ich bestelle eine Margherita mit extra Mozzarella.",
        "Das Modell konvergiert nach wenigen Epochen.",
    ]
    test_emb = embed_texts(test_texts)
    preds = clf.predict(test_emb)
    probs = clf.predict_proba(test_emb)

    for text, pred, prob in zip(test_texts, preds, probs):
        print(f"\nTest: {text}")
        print(f"Pred: {pred}, confidence={prob.max():.3f}")
