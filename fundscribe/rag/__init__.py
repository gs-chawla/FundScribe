"""
FundScribe RAG Layer
---------------------
Chunking → Embedding → ChromaDB → Retrieval
"""

from .chunker import DocumentChunker, Chunk
from .embedder import Embedder
from .vector_store import FundVectorStore


class RAGIndex:
    """
    High-level facade: ingest documents into the vector store in one call.

    Usage:
        index = RAGIndex()
        index.ingest(documents)                   # embed and store
        chunks = index.retrieve("what is the IRR?")  # query
    """

    def __init__(
        self,
        persist_dir: str = ".chroma",
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        embedding_model: str = Embedder.DEFAULT_MODEL,
    ):
        self.embedder = Embedder(model_name=embedding_model)
        self.chunker = DocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.vector_store = FundVectorStore(
            persist_dir=persist_dir,
            embedder=self.embedder,
        )

    def ingest(self, documents, verbose: bool = True) -> int:
        """Chunk and index a list of Document objects. Returns chunks added."""
        chunks = self.chunker.chunk_documents(documents)
        if verbose:
            print(f"  [rag] {len(documents)} doc(s) → {len(chunks)} chunk(s)")
        return self.vector_store.add_chunks(chunks, verbose=verbose)

    def retrieve(self, query: str, n_results: int = 6, source_filter=None):
        """Query the vector store and return ranked chunks."""
        return self.vector_store.query(query, n_results=n_results, source_filter=source_filter)

    def stats(self):
        return self.vector_store.stats()


__all__ = ["RAGIndex", "DocumentChunker", "Chunk", "Embedder", "FundVectorStore"]
