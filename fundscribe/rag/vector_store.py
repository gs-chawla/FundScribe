"""
ChromaDB Vector Store
---------------------
Manages the FundScribe ChromaDB collection.
Handles upsert, similarity search, and persistence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .chunker import Chunk
from .embedder import Embedder


class FundVectorStore:
    """
    Persistent ChromaDB vector store for fund document chunks.

    Args:
        persist_dir: Directory where ChromaDB stores its data.
        collection_name: Name of the ChromaDB collection.
        embedder: Embedder instance to use for vectorising text.
    """

    def __init__(
        self,
        persist_dir: str = ".chroma",
        collection_name: str = "fundscribe",
        embedder: Optional[Embedder] = None,
    ):
        self.persist_dir = str(Path(persist_dir).resolve())
        self.collection_name = collection_name
        self.embedder = embedder or Embedder()
        self._client = None
        self._collection = None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init(self):
        if self._collection is not None:
            return
        import chromadb  # type: ignore

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: List[Chunk], verbose: bool = True) -> int:
        """
        Embed and upsert chunks into the collection.
        Returns the number of chunks added.
        Skips chunks whose IDs are already present.
        """
        self._init()

        if not chunks:
            return 0

        # Filter out chunks already in the store (idempotent ingestion)
        existing_ids = set(self._collection.get(ids=[c.chunk_id for c in chunks])["ids"])
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]

        if not new_chunks:
            if verbose:
                print(f"  [vector_store] All {len(chunks)} chunks already indexed — skipping.")
            return 0

        if verbose:
            print(f"  [vector_store] Embedding {len(new_chunks)} new chunk(s)...")

        texts = [c.text for c in new_chunks]
        embeddings = self.embedder.embed(texts)

        self._collection.upsert(
            ids=[c.chunk_id for c in new_chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {
                    "source_document": c.source_document,
                    "source_type": c.source_type,
                    "chunk_index": c.chunk_index,
                    **c.metadata,
                }
                for c in new_chunks
            ],
        )

        if verbose:
            print(f"  [vector_store] ✓ {len(new_chunks)} chunk(s) indexed.")

        return len(new_chunks)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def query(
        self,
        query_text: str,
        n_results: int = 6,
        source_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Args:
            query_text:    Natural language query string.
            n_results:     Number of chunks to return.
            source_filter: Optional — restrict results to a specific source document name.

        Returns:
            List of dicts with keys: text, source_document, chunk_index, distance, metadata.
        """
        self._init()

        query_embedding = self.embedder.embed_one(query_text)

        where = {"source_document": source_filter} if source_filter else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        if results["ids"] and results["ids"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                hits.append(
                    {
                        "text": doc,
                        "source_document": meta.get("source_document", "unknown"),
                        "chunk_index": meta.get("chunk_index", -1),
                        "distance": dist,
                        "score": round(1 - dist, 4),   # cosine similarity
                        "metadata": meta,
                    }
                )
        return hits

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return total number of chunks in the collection."""
        self._init()
        return self._collection.count()

    def list_sources(self) -> List[str]:
        """Return unique source document names in the store."""
        self._init()
        if self.count() == 0:
            return []
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted({m.get("source_document", "") for m in all_meta if m})

    def clear(self) -> None:
        """Delete all documents from the collection."""
        self._init()
        self._client.delete_collection(self.collection_name)
        self._collection = None
        self._init()
        print(f"  [vector_store] Collection '{self.collection_name}' cleared.")

    def stats(self) -> Dict[str, Any]:
        """Return a summary of what's indexed."""
        return {
            "total_chunks": self.count(),
            "sources": self.list_sources(),
            "persist_dir": self.persist_dir,
            "collection": self.collection_name,
        }
