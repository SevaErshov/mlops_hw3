from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "sergeyzh/rubert-mini-frida"

class RubertEmbedder:

    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

    def encode(self, texts: list[str]) -> np.ndarray:

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embeddings

