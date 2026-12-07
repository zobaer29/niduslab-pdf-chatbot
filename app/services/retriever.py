import json
import re
from pathlib import Path
from typing import Any

import numpy as np

try:
    from app.services.embeddings import compute_embeddings
except ImportError:
    from embeddings import compute_embeddings  # type: ignore[no-redef]


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who", "why",
    "will", "with", "would",
}


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower()))
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


class ChunkRetriever:
    def __init__(self, store_dir: str | Path = "data/vector_store") -> None:
        self.store_dir = Path(store_dir)
        meta_file = self.store_dir / "metadata.json"
        emb_file = self.store_dir / "embeddings.npy"
        faiss_file = self.store_dir / "index.faiss"
        config_file = self.store_dir / "index_config.json"

        if not meta_file.exists() or not emb_file.exists():
            raise FileNotFoundError(
                f"Vector store not found in {self.store_dir}. Run embeddings builder first."
            )

        self.chunks: list[dict[str, Any]] = json.loads(meta_file.read_text(encoding="utf-8"))
        self.embeddings: np.ndarray = np.load(emb_file).astype(np.float32)
        if self.embeddings.shape[0] != len(self.chunks):
            raise ValueError(
                f"Corrupt vector store: {self.embeddings.shape[0]} embeddings vs "
                f"{len(self.chunks)} chunks. Rebuild with embeddings.py."
            )
        self.index_config: dict[str, Any] = (
            json.loads(config_file.read_text(encoding="utf-8"))
            if config_file.exists()
            else {}
        )
        self.faiss_index = None

        if faiss_file.exists():
            try:
                import faiss

                self.faiss_index = faiss.read_index(str(faiss_file))
            except Exception:
                self.faiss_index = None

        self._chunk_tokens = [
            _tokenize(
                f"{c.get('text', '')} {c.get('label', '')} {c.get('section', '')}"
            )
            for c in self.chunks
        ]

    def _embed_query(self, clean_query: str) -> np.ndarray:
        provider = self.index_config.get("provider")
        model_name = self.index_config.get("model_name")
        q_vec = compute_embeddings(
            [clean_query],
            provider=provider,
            model_name=model_name,
            task_type="RETRIEVAL_QUERY",
        )
        if q_vec.ndim == 2:
            q_vec = q_vec[0]
        return q_vec

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        chunk_type: str | None = None,
    ) -> list[dict[str, Any]]:
        clean_query = (query or "").strip()
        if not clean_query or not self.chunks:
            return []

        q_vec = self._embed_query(clean_query)
        total_chunks = len(self.chunks)

        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(
                np.asarray([q_vec], dtype=np.float32), total_chunks
            )
            vec_scores = {
                int(idx): float(score)
                for idx, score in zip(indices[0], scores[0])
                if int(idx) >= 0
            }
        else:
            sims = self.embeddings @ q_vec
            vec_scores = {idx: float(sims[idx]) for idx in range(total_chunks)}

        query_tokens = _tokenize(clean_query)
        query_lower = clean_query.lower()
        ranked: list[dict[str, Any]] = []

        for idx, chunk in enumerate(self.chunks):
            if chunk_type and chunk.get("type") != chunk_type:
                continue

            vec_score = vec_scores.get(idx, 0.0)
            c_tokens = self._chunk_tokens[idx]

            lexical_bonus = 0.0
            if query_tokens:
                overlap_count = len(query_tokens & c_tokens)
                overlap_ratio = overlap_count / len(query_tokens)
                lexical_bonus += min(overlap_ratio * 0.22, 0.22)

            label_lower = str(chunk.get("label", "")).strip().lower()
            if label_lower and label_lower in query_lower:
                lexical_bonus += 0.30

            final_score = vec_score + lexical_bonus
            ranked.append(
                {
                    **chunk,
                    "vector_score": round(vec_score, 4),
                    "score": round(final_score, 4),
                }
            )

        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[:top_k]


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    retriever = ChunkRetriever()
    test_queries = [
        "Which algorithms are slow to scale to big data?",
        "Loan tree: income above 40k, debt ratio 0.5. Approve?",
        "House-price model: 70 m², 5 years old. Price?",
        "Does ridge regression set weights to exactly zero?",
    ]
    for sample_q in test_queries:
        print(f"\nQ: {sample_q}")
        hits = retriever.retrieve(sample_q, top_k=3)
        for h in hits:
            print(
                f"  score={h['score']} (vec={h['vector_score']}) | "
                f"page={h['page']:2d} | type={h['type']:7s} | "
                f"label={h['label'] or '-':12s} | {h['section']}"
            )
