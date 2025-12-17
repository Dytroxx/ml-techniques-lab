"""
Tokenizer
- Was: HF-Tokenizer laden, Text tokenisieren, input_ids/attention_mask Shapes anzeigen.
- Wo anwenden: Vorbereitung für Transformer-Modelle, Token-Inspektion, Preprocessing-Checks.
"""

from transformers import AutoTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def run() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    text = "Ich teste eine kleine Tokenisierung."
    encoded = tokenizer(text, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])

    print("Tokens (truncated):", tokens[:12])
    print("input_ids shape:", tuple(encoded["input_ids"].shape))
    print("attention_mask shape:", tuple(encoded["attention_mask"].shape))
