import torch

from shapes_tensors import run as run_shapes
from embeddings_demo import run as run_embeddings
from cosine_similarity_demo import run as run_cosine
from classifier_demo import run as run_classifier
from tokenizer_demo import run as run_tokenizer
from data_split_demo import run as run_split
from scaling_demo import run as run_scaling
from torch_training_demo import run as run_training
from metrics_demo import run as run_metrics
from serialization_demo import run as run_serialization
from cross_validation_demo import run as run_cv
from feature_engineering_demo import run as run_feat_eng
from hyperparameter_search_demo import run as run_hparam
from error_analysis_demo import run as run_error_analysis
from persistence_serving_demo import run as run_persistence
from ann_search_demo import run as run_ann
from pipeline_demo import run as run_pipeline
from monitoring_demo import run as run_monitoring


def main() -> None:
    print("Hello, PyTorch version:", torch.__version__)

    print("\n--- Shapes & Tensors ---")
    run_shapes()

    print("\n--- Embeddings ---")
    run_embeddings()

    print("\n--- Cosine Similarity ---")
    run_cosine()

    print("\n--- Classifier & Prediction ---")
    run_classifier()

    print("\n--- Tokenizer ---")
    run_tokenizer()

    print("\n--- Train/Test Split ---")
    run_split()

    print("\n--- Scaling/Standardization ---")
    run_scaling()

    print("\n--- Torch Training Loop ---")
    run_training()

    print("\n--- Metrics ---")
    run_metrics()

    print("\n--- Serialization ---")
    run_serialization()

    print("\n--- Cross-Validation ---")
    run_cv()

    print("\n--- Feature Engineering ---")
    run_feat_eng()

    print("\n--- Hyperparameter Search ---")
    run_hparam()

    print("\n--- Error Analysis ---")
    run_error_analysis()

    print("\n--- Persistence & Serving ---")
    run_persistence()

    print("\n--- ANN / Nearest Neighbors ---")
    run_ann()

    print("\n--- Pipeline ---")
    run_pipeline()

    print("\n--- Monitoring / Drift ---")
    run_monitoring()


if __name__ == "__main__":
    main()
