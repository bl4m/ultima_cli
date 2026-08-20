import os
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from ultima.config import config
from ultima.ui import console


class SemanticChunker:
    """Semantic document chunker for code and text files with line range tracking."""

    @staticmethod
    def chunk_file(filepath: str, chunk_size: int = 800, overlap: int = 150) -> List[Dict[str, Any]]:
        path = Path(filepath)
        if not path.is_file():
            return []

        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:
            return []

        lines = content.splitlines(keepends=True)
        if not lines:
            return []

        chunks = []
        current_chunk_lines = []
        current_char_count = 0
        start_line = 1

        for line_idx, line in enumerate(lines, 1):
            current_chunk_lines.append(line)
            current_char_count += len(line)

            if current_char_count >= chunk_size:
                chunk_text = "".join(current_chunk_lines)
                end_line = line_idx
                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "source": str(path.resolve()),
                        "filename": path.name,
                        "extension": path.suffix,
                        "start_line": start_line,
                        "end_line": end_line,
                    }
                })

                # Compute overlap in lines
                overlap_chars = 0
                overlap_lines = []
                for prev_line in reversed(current_chunk_lines):
                    overlap_chars += len(prev_line)
                    overlap_lines.insert(0, prev_line)
                    if overlap_chars >= overlap:
                        break

                current_chunk_lines = overlap_lines
                current_char_count = sum(len(l) for l in current_chunk_lines)
                start_line = max(1, end_line - len(current_chunk_lines) + 1)

        if current_chunk_lines:
            chunk_text = "".join(current_chunk_lines)
            end_line = len(lines)
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": str(path.resolve()),
                    "filename": path.name,
                    "extension": path.suffix,
                    "start_line": start_line,
                    "end_line": end_line,
                }
            })

        return chunks


class RAGEngine:
    """Local Vector Database Engine wrapping ChromaDB for document storage & semantic search."""

    def __init__(self, db_dir: Optional[str] = None):
        self.db_dir = db_dir or config.chroma_db_dir
        os.makedirs(self.db_dir, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=self.db_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name="ultima_knowledge",
            metadata={"description": "UltimaCLI project semantic knowledge index"}
        )

    def ingest_file(self, filepath: str) -> int:
        """Chunk and index a single text/code file into ChromaDB."""
        chunks = SemanticChunker.chunk_file(filepath)
        if not chunks:
            return 0

        documents = []
        metadatas = []
        ids = []

        for idx, chunk in enumerate(chunks):
            doc_id = f"{chunk['metadata']['source']}#chunk_{idx}_{uuid.uuid4().hex[:6]}"
            documents.append(chunk["text"])
            metadatas.append(chunk["metadata"])
            ids.append(doc_id)

        if documents:
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )

        return len(documents)

    def ingest_directory(self, dirpath: str, allowed_extensions: Optional[List[str]] = None) -> int:
        """Recursively chunk and index supported files in a directory."""
        path = Path(dirpath)
        if not path.is_dir():
            if path.is_file():
                return self.ingest_file(str(path))
            return 0

        if allowed_extensions is None:
            allowed_extensions = [".py", ".md", ".txt", ".json", ".yaml", ".yml", ".html", ".css", ".js", ".ts", ".toml", ".sh"]

        ignored_dirs = {".git", "venv", ".venv", "__pycache__", ".pytest_cache", "node_modules", ".chroma", "build", "dist"}
        total_chunks = 0

        for file_path in path.rglob("*"):
            if any(part in ignored_dirs for part in file_path.parts):
                continue
            if file_path.is_file() and file_path.suffix.lower() in allowed_extensions:
                chunks_count = self.ingest_file(str(file_path))
                total_chunks += chunks_count

        return total_chunks

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Query top-k semantic matches from ChromaDB."""
        count = self.collection.count()
        if count == 0:
            return []

        actual_k = min(top_k, count)
        results = self.collection.query(
            query_texts=[query],
            n_results=actual_k
        )

        items = []
        if results and "documents" in results and results["documents"]:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if "metadatas" in results else [{}] * len(docs)
            distances = results["distances"][0] if "distances" in results and results["distances"] else [0.0] * len(docs)

            for doc, meta, dist in zip(docs, metas, distances):
                # Convert L2 distance / cosine distance into normalized similarity score
                similarity = max(0.0, 1.0 - (dist / 2.0))
                items.append({
                    "document": doc,
                    "metadata": meta,
                    "score": round(similarity, 4),
                    "distance": dist
                })

        return items

    def clear(self):
        """Reset and delete all indexed embeddings in the collection."""
        self.client.delete_collection("ultima_knowledge")
        self.collection = self.client.get_or_create_collection(
            name="ultima_knowledge",
            metadata={"description": "UltimaCLI project semantic knowledge index"}
        )

    def count(self) -> int:
        return self.collection.count()


# Singleton RAG engine instance
_rag_engine: Optional[RAGEngine] = None


def get_rag_engine() -> RAGEngine:
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGEngine()
    return _rag_engine
