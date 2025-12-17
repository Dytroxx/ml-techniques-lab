"""
Pipeline
- Was: sklearn Pipeline (TF-IDF -> LogisticRegression).
- Wo anwenden: Saubere Preprocessing+Model-Kapselung, Grid/CV auf vollständiger Pipeline.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def run() -> None:
    texts = [
        "Sonnig und heiß heute",
        "Pizza mit Basilikum",
        "Transformer Modelle für NLP",
        "Gewitter mit starkem Regen",
        "Frische Pasta mit Tomaten",
        "Neuronale Netze lernen Muster",
    ]
    labels = ["weather", "food", "ml", "weather", "food", "ml"]

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipe.fit(texts, labels)

    test = ["Starker Wind und Regen", "Mozzarella auf Pizza", "BERT Modell"]
    preds = pipe.predict(test)
    print("Pipeline predictions:")
    for t, p in zip(test, preds):
        print("  ", p, "<-", t)
