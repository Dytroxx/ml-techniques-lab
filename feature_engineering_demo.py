"""
Feature Engineering (TF-IDF)
- Was: TF-IDF + LogisticRegression Pipeline.
- Wo anwenden: Klassische Textklassifikation, leichte Baselines ohne große Modelle.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def run() -> None:
    texts = [
        "Pizza mit Käse und Tomaten",
        "Heute regnet es stark",
        "Neuronale Netze lernen Repräsentationen",
        "Ich backe eine frische Margherita",
        "Starker Wind und Gewitter",
        "Transformer Modelle sind leistungsfähig",
    ]
    labels = ["food", "weather", "ml", "food", "weather", "ml"]

    pipe = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    pipe.fit(texts, labels)

    test = [
        "Gewitter und Regen am Abend",
        "Mozzarella auf knusprigem Teig",
        "Das Modell generalisiert gut",
    ]
    preds = pipe.predict(test)
    print("TF-IDF + LogReg Predictions:")
    for t, p in zip(test, preds):
        print("  ", p, "<-", t)
