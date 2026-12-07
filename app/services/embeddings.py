import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_GEMINI_EMBEDDING_MODELS = (
    "gemini-embedding-001",
    "gemini-embedding-2",
)


def _extract_retry_delay_seconds(exc: Exception, attempt: int) -> float:
    msg = str(exc)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
        if m:
            return min(70.0, float(m.group(1)) + 2.0)
        m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s", msg)
        if m2:
            return min(70.0, float(m2.group(1)) + 2.0)
        return 62.0
    return 2.0 * (attempt + 1)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (vectors / norms).astype(np.float32)


def _embed_with_gemini(
    texts: list[str],
    model_name: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> tuple[np.ndarray, str]:
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=30_000),
    )
    candidate_models = list(
        dict.fromkeys([model_name] + list(DEFAULT_GEMINI_EMBEDDING_MODELS))
    )

    last_exc: Exception | None = None
    for candidate in candidate_models:
        try:
            vectors: list[list[float]] = []
            batch_size = 25
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                for attempt in range(5):
                    try:
                        res = client.models.embed_content(
                            model=candidate,
                            contents=batch,
                            config=types.EmbedContentConfig(task_type=task_type),
                        )
                        embs = res.embeddings or []
                        if len(embs) != len(batch):
                            embs = []
                            for item in batch:
                                single_res = client.models.embed_content(
                                    model=candidate,
                                    contents=[item],
                                    config=types.EmbedContentConfig(task_type=task_type),
                                )
                                embs.extend(single_res.embeddings or [])
                        if len(embs) != len(batch):
                            raise RuntimeError(
                                f"Expected {len(batch)} embeddings from {candidate}, got {len(embs)}"
                            )
                        for emb in embs:
                            values = list(getattr(emb, "values", []) or [])
                            vectors.append(values)
                        break
                    except Exception as exc:
                        last_exc = exc
                        delay = _extract_retry_delay_seconds(exc, attempt)
                        print(
                            f"Embedding wait/retry ({candidate}, batch {i}, attempt {attempt + 1}/5, "
                            f"sleep={delay:.1f}s): {type(exc).__name__}",
                            flush=True,
                        )
                        if attempt < 4:
                            time.sleep(delay)
                        else:
                            raise
            if len(vectors) != len(texts):
                raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
            arr = _l2_normalize(np.asarray(vectors, dtype=np.float32))
            return arr, candidate
        except Exception as exc:
            last_exc = exc
            continue

    raise RuntimeError(f"Gemini embedding failed across models {candidate_models}: {last_exc}")


def resolve_embedding_settings(
    provider: str | None = None,
    model_name: str | None = None,
) -> tuple[str, str]:
    chosen_provider = (
        provider or os.getenv("EMBEDDING_PROVIDER", "gemini")
    ).strip().lower()
    if chosen_provider != "gemini":
        raise ValueError(
            f"Unsupported EMBEDDING_PROVIDER '{chosen_provider}'. "
            "Only 'gemini' is configured in this environment."
        )
    chosen_model = (
        model_name
        or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODELS[0])
    ).strip()
    return chosen_provider, chosen_model


def compute_embeddings(
    texts: list[str],
    provider: str | None = None,
    model_name: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    _chosen_provider, chosen_model = resolve_embedding_settings(provider, model_name)
    vectors, _used_model = _embed_with_gemini(
        texts, chosen_model, task_type=task_type
    )
    return vectors


def _format_chunk_for_embedding(chunk: dict[str, Any]) -> str:
    text = str(chunk.get("text", "")).strip()
    ctype = str(chunk.get("type", "text")).strip()
    section = str(chunk.get("section", "")).strip()
    label = str(chunk.get("label", "")).strip()
    if ctype in ("table", "figure"):
        return text
    prefix_parts = [p for p in (section, label) if p]
    if prefix_parts:
        return f"[{' | '.join(prefix_parts)}] {text}"
    return text


def build_vector_index(
    chunks_path: str | Path = "data/extracted/chunks.json",
    store_dir: str | Path = "data/vector_store",
    provider: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    c_path = Path(chunks_path)
    out_dir = Path(store_dir)

    if not c_path.exists():
        raise FileNotFoundError(f"Chunks file not found at: {c_path}")

    chunks: list[dict[str, Any]] = json.loads(c_path.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError("Chunks list is empty.")

    chosen_provider, chosen_model = resolve_embedding_settings(provider, model_name)
    texts = [_format_chunk_for_embedding(c) for c in chunks]
    embeddings, used_model = _embed_with_gemini(
        texts, chosen_model, task_type="RETRIEVAL_DOCUMENT"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", embeddings)
    (out_dir / "metadata.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    backend = "numpy"
    try:
        import faiss

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        faiss.write_index(index, str(out_dir / "index.faiss"))
        backend = "faiss"
    except Exception:
        backend = "numpy"

    index_config = {
        "provider": chosen_provider,
        "model_name": used_model,
        "dimension": int(embeddings.shape[1]),
        "total_chunks": len(chunks),
        "backend": backend,
    }
    (out_dir / "index_config.json").write_text(
        json.dumps(index_config, indent=2),
        encoding="utf-8",
    )

    return {
        **index_config,
        "store_dir": str(out_dir),
    }


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    info = build_vector_index()
    print(f"Vector index built: {info}")
