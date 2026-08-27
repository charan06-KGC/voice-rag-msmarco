import json
import os
import time
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from guardrails import (
    looks_unsafe,
    retrieval_is_confident,
    answer_is_grounded,
)
from sarvam_service import SarvamService

class RAGEngine:
    def __init__(self):
        index_path = Path("index/rag.faiss")
        metadata_path = Path("index/metadata.json")

        if not index_path.exists() or not metadata_path.exists():
            raise RuntimeError(
                "RAG index is missing. Run: python build_index.py"
            )

        self.index = faiss.read_index(str(index_path))
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        model_name = os.getenv(
            "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
        )
        self.embedder = SentenceTransformer(model_name)
        self.top_k = int(os.getenv("TOP_K", "8"))
        self.final_contexts = int(os.getenv("FINAL_CONTEXTS", "4"))
        self.min_score = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.30"))
        self.sarvam = SarvamService()

    def retrieve(self, query):
        qvec = self.embedder.encode(
            ["query: " + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        scores, ids = self.index.search(qvec, self.top_k)

        candidates = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            item = dict(self.metadata[int(idx)])
            item["score"] = float(score)
            candidates.append(item)

        # Strategy diversity: prefer strong results from multiple chunkers.
        selected = []
        strategies = set()

        for item in sorted(candidates, key=lambda x: x["score"], reverse=True):
            if item["strategy"] not in strategies and len(selected) < self.final_contexts:
                selected.append(item)
                strategies.add(item["strategy"])

        for item in sorted(candidates, key=lambda x: x["score"], reverse=True):
            if len(selected) >= self.final_contexts:
                break
            if item not in selected:
                selected.append(item)

        return selected

    def answer_text(self, query):
        timings = {}
        start = time.perf_counter()

        query = (query or "").strip()
        if not query:
            return {
                "status": "error",
                "answer": "I couldn't understand the question.",
                "transcript": "",
                "sources": [],
                "timings": {},
            }

        if looks_unsafe(query):
            return {
                "status": "blocked",
                "answer": "I can't help with that request.",
                "transcript": query,
                "sources": [],
                "timings": {"total_ms": round((time.perf_counter() - start) * 1000, 2)},
            }

        t = time.perf_counter()
        retrieved = self.retrieve(query)
        timings["retrieval_ms"] = round((time.perf_counter() - t) * 1000, 2)

        scores = [x["score"] for x in retrieved]
        if not retrieval_is_confident(scores, self.min_score):
            timings["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
            return {
                "status": "guardrail",
                "answer": "I don't have enough information in the provided dataset to answer that reliably.",
                "transcript": query,
                "sources": [],
                "timings": timings,
            }

        contexts = [x["text"] for x in retrieved]

        t = time.perf_counter()
        answer = self.sarvam.answer(query, contexts)
        timings["generation_ms"] = round((time.perf_counter() - t) * 1000, 2)

        t = time.perf_counter()
        grounded = answer_is_grounded(answer, contexts, self.embedder)
        timings["grounding_ms"] = round((time.perf_counter() - t) * 1000, 2)

        if not grounded:
            answer = "I don't have enough information in the provided dataset to answer that reliably."
            status = "guardrail"
        else:
            status = "ok"

        timings["total_ms"] = round((time.perf_counter() - start) * 1000, 2)

        sources = [
            {
                "source_id": x["source_id"],
                "strategy": x["strategy"],
                "score": round(x["score"], 4),
                "preview": x["text"][:180] + ("..." if len(x["text"]) > 180 else ""),
            }
            for x in retrieved
        ]

        return {
            "status": status,
            "answer": answer,
            "transcript": query,
            "sources": sources,
            "timings": timings,
        }

    def run_audio(self, audio_path):
        if not audio_path:
            return {
                "status": "error",
                "answer": "Please record or upload an audio question.",
                "transcript": "",
                "sources": [],
                "timings": {},
            }

        start = time.perf_counter()
        try:
            t = time.perf_counter()
            transcript = self.sarvam.transcribe(audio_path)
            stt_ms = (time.perf_counter() - t) * 1000

            result = self.answer_text(transcript)
            result["timings"]["stt_ms"] = round(stt_ms, 2)
            result["timings"]["voice_to_answer_ms"] = round(
                (time.perf_counter() - start) * 1000, 2
            )
            return result

        except Exception as e:
            return {
                "status": "error",
                "answer": f"Pipeline error: {str(e)}",
                "transcript": "",
                "sources": [],
                "timings": {
                    "voice_to_answer_ms": round(
                        (time.perf_counter() - start) * 1000, 2
                    )
                },
            }
