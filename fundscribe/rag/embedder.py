"""
Embedder
--------
Wraps sentence-transformers to produce embeddings for RAG retrieval.
Model is loaded once and cached for the lifetime of the process.
"""

from __future__ import annotations

from typing import List

_model_cache: dict = {}


class Embedder:
    """
    Produces text embeddings using a sentence-transformers model.

    Args:
        model_name: HuggingFace model name. Defaults to a compact, fast model
                    that runs well on CPU without a GPU.
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"  # 22M params, 384-dim, very fast on CPU

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self.model_name not in _model_cache:
            from sentence_transformers import SentenceTransformer  # type: ignore
            print(f"  [embedder] Loading model '{self.model_name}' (first run only)...")
            _model_cache[self.model_name] = SentenceTransformer(self.model_name)
        self._model = _model_cache[self.model_name]

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of strings. Returns a list of float vectors."""
        if self._model is None:
            self._load()
        embeddings = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_one(self, text: str) -> List[float]:
        """Convenience method for a single string."""
        return self.embed([text])[0]

    @property
    def dimension(self) -> int:
        """Embedding dimension for the chosen model."""
        dims = {
            "all-MiniLM-L6-v2": 384,
            "all-mpnet-base-v2": 768,
            "multi-qa-MiniLM-L6-cos-v1": 384,
        }
        return dims.get(self.model_name, 384)
