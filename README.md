# AI Python Demo Lexikon

Kompakte Sammlung von kleinen, fokussierten Beispielen zu Kerntechniken in Python/ML. Jede Datei zeigt eine Technik, [DEMO_GUIDE.md](DEMO_GUIDE.md) fasst Zweck und Einsatzfelder zusammen. [main.py](main.py) führt alle Demos der Reihe nach aus.

## Inhalt
- Shapes & Tensors: [shapes_tensors.py](shapes_tensors.py)
- Embeddings: [embeddings_demo.py](embeddings_demo.py)
- Cosine Similarity: [cosine_similarity_demo.py](cosine_similarity_demo.py)
- Klassifikation (Labels, Prediction): [classifier_demo.py](classifier_demo.py)
- Tokenizer (HF): [tokenizer_demo.py](tokenizer_demo.py)
- Train/Test Split: [data_split_demo.py](data_split_demo.py)
- Scaling/Standardization: [scaling_demo.py](scaling_demo.py)
- Torch Training Loop: [torch_training_demo.py](torch_training_demo.py)
- Metrics: [metrics_demo.py](metrics_demo.py)
- Serialization (state_dict): [serialization_demo.py](serialization_demo.py)
- Cross-Validation: [cross_validation_demo.py](cross_validation_demo.py)
- Feature Engineering (TF-IDF): [feature_engineering_demo.py](feature_engineering_demo.py)
- Hyperparameter Search: [hyperparameter_search_demo.py](hyperparameter_search_demo.py)
- Error Analysis: [error_analysis_demo.py](error_analysis_demo.py)
- Persistence/Serving (Joblib, TorchScript): [persistence_serving_demo.py](persistence_serving_demo.py)
- ANN / Nearest Neighbors: [ann_search_demo.py](ann_search_demo.py)
- Pipeline (TF-IDF -> LogReg): [pipeline_demo.py](pipeline_demo.py)
- Monitoring / Drift: [monitoring_demo.py](monitoring_demo.py)

## Voraussetzungen
- Python 3.10+ empfohlen
- Siehe [requirements.txt](requirements.txt) für Abhängigkeiten

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ausführung
Alle Demos hintereinander laufen lassen:
```bash
python3 main.py
```

Einzelne Demos direkt ausführen:
```bash
python3 embeddings_demo.py
```

## Hinweise
- Die Embedding-Demos laden SentenceTransformer-Modelle beim ersten Start aus dem Internet (Cache wird genutzt).
- Viele Demos erzeugen Zufallsdaten; Ausgaben variieren pro Lauf.
