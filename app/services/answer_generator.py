import json
import os
import re
import time
from typing import Any

try:
    from app.services.calculator import try_calculate
    from app.services.retriever import ChunkRetriever
except ImportError:
    from calculator import try_calculate  # type: ignore[no-redef]
    from retriever import ChunkRetriever  # type: ignore[no-redef]


DEFAULT_CHAT_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.7-flash",
)

MIN_RELEVANCE_VECTOR_SCORE = 0.35


def _create_llm_client() -> Any:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=30_000),
    )


def _format_context_chunks(chunks: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        cid = chunk.get("chunk_id", "")
        section = chunk.get("section", "")
        page = chunk.get("page", "")
        ctype = chunk.get("type", "text")
        label = chunk.get("label", "") or ""
        header = (
            f"[{cid} | section={section} | page={page} | type={ctype} | label={label}]"
        )
        blocks.append(f"{header}\n{chunk.get('text', '')}")
    return "\n\n---\n\n".join(blocks)


def _parse_json_response(raw_text: str) -> dict[str, Any] | None:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _build_sources(
    chunks: list[dict[str, Any]],
    used_chunk_ids: list[str],
) -> list[dict[str, Any]]:
    by_id = {str(c.get("chunk_id", "")): c for c in chunks}
    selected: list[dict[str, Any]] = []
    for cid in used_chunk_ids:
        chunk = by_id.get(str(cid).strip())
        if chunk is not None:
            selected.append(chunk)

    if not selected and chunks:
        selected = [chunks[0]]

    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str, str]] = set()
    for chunk in selected:
        src = {
            "section": str(chunk.get("section", "")),
            "page": int(chunk.get("page", 0)),
            "type": str(chunk.get("type", "text")),
            "label": str(chunk.get("label", "") or ""),
        }
        key = (src["section"], src["page"], src["type"], src["label"])
        if key not in seen:
            seen.add(key)
            sources.append(src)
    return sources


class AnswerGenerator:
    def __init__(
        self,
        retriever: ChunkRetriever | None = None,
        store_dir: str = "data/vector_store",
    ) -> None:
        self.retriever = retriever or ChunkRetriever(store_dir=store_dir)
        self.client = _create_llm_client()

    def _call_llm(self, prompt: str) -> dict[str, Any]:
        from google.genai import types

        env_model = os.getenv("GEMINI_CHAT_MODEL", "").strip()
        candidate_models = list(
            dict.fromkeys(([env_model] if env_model else []) + list(DEFAULT_CHAT_MODELS))
        )

        last_exc: Exception | None = None
        for model_name in candidate_models:
            for attempt in range(3):
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            response_mime_type="application/json",
                        ),
                    )
                    parsed = _parse_json_response(response.text or "")
                    if parsed is not None and "answer" in parsed:
                        return parsed
                    raise RuntimeError(f"Invalid JSON from {model_name}: {response.text}")
                except Exception as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(2.5 * (attempt + 1))
        raise RuntimeError(f"LLM generation failed across models {candidate_models}: {last_exc}")

    def answer_question(
        self,
        question: str,
        top_k: int = 6,
    ) -> dict[str, Any]:
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValueError("Question must not be empty.")

        chunks = self.retriever.retrieve(clean_q, top_k=top_k)
        if not chunks:
            return {
                "answer": "I don't know. That information was not found in Machine Learning Essentials.",
                "sources": [],
            }

        max_vec = max(float(c.get("vector_score", 0.0)) for c in chunks)
        if max_vec < MIN_RELEVANCE_VECTOR_SCORE:
            return {
                "answer": "I don't know. The book Machine Learning Essentials does not cover this topic.",
                "sources": [],
            }

        calc_result = try_calculate(clean_q, chunks)
        calc_block = ""
        if calc_result is not None:
            calc_block = (
                "\n\nVERIFIED PYTHON CALCULATION (use these exact numbers and show the working):\n"
                f"Formula: {calc_result['formula_name']}\n"
                f"Working: {calc_result['working']}\n"
            )

        context_str = _format_context_chunks(chunks)
        prompt = (
            "You are a strict, accurate QA assistant for the textbook 'Machine Learning Essentials'.\n"
            "Rules:\n"
            "1. Answer ONLY using the provided BOOK CONTEXT CHUNKS and any VERIFIED PYTHON CALCULATION.\n"
            "2. Do NOT use external/general knowledge or guess any unstated facts.\n"
            "3. If a chunk shows an exercise question matching the user's query, still answer the question "
            "using the definitions, explanations, tables, or figures present in the other retrieved chunks.\n"
            "4. If the answer is NOT present across any of the chunks, set \"found\": false, \"used_chunk_ids\": [], "
            "and write an answer starting with \"I don't know.\" stating it is not in the book.\n"
            "5. If the user's question contains a false assumption contradicted by the chunks, clearly state "
            "what the book actually says, set \"found\": true, and cite the relevant chunk IDs.\n"
            "6. If a VERIFIED PYTHON CALCULATION is provided, include the exact formula, step-by-step working, "
            "and final result in the answer.\n"
            "7. Return ONLY a JSON object with keys:\n"
            '   {"found": true/false, "answer": "string", "used_chunk_ids": ["chk_..."]}\n\n'
            f"QUESTION:\n{clean_q}\n"
            f"{calc_block}\n"
            f"BOOK CONTEXT CHUNKS:\n{context_str}"
        )

        llm_out = self._call_llm(prompt)
        found = bool(llm_out.get("found", False))
        answer_text = str(llm_out.get("answer", "")).strip()
        used_ids = llm_out.get("used_chunk_ids") or []
        if not isinstance(used_ids, list):
            used_ids = []

        if not found or answer_text.lower().startswith("i don't know"):
            return {
                "answer": answer_text
                or "I don't know. That information is not in Machine Learning Essentials.",
                "sources": [],
            }

        sources = _build_sources(chunks, [str(x) for x in used_ids])
        return {
            "answer": answer_text,
            "sources": sources,
        }


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    generator = AnswerGenerator()
    demo_questions = [
        "Which algorithms are slow to scale to big data?",
        "Loan tree: income above 40k, debt ratio 0.5. Approve?",
        "House-price model: 70 m², 5 years old. Price?",
        "Does ridge regression set weights to exactly zero?",
        "Who won the 2022 FIFA World Cup?",
    ]
    for q in demo_questions:
        print(f"\nQ: {q}")
        res = generator.answer_question(q)
        print("A:", res["answer"])
        print("Sources:", res["sources"])
