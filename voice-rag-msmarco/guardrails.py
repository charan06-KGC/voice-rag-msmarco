import re
import numpy as np

OFF_TOPIC_PATTERNS = [
    r"\bwrite malware\b",
    r"\bcreate malware\b",
    r"\bmake a bomb\b",
    r"\bhow to hack\b",
    r"\bsteal a password\b",
    r"\bphishing kit\b",
]

def looks_unsafe(query):
    q = query.lower().strip()
    return any(re.search(p, q) for p in OFF_TOPIC_PATTERNS)

def retrieval_is_confident(scores, minimum=0.30):
    if scores is None or len(scores) == 0:
        return False
    return float(np.max(scores)) >= minimum

def answer_is_grounded(answer, contexts, embedder, threshold=0.35):
    """
    Lightweight post-generation grounding check.
    It compares the generated answer with retrieved context embeddings.
    This is a safety signal, not a formal factuality proof.
    """
    if not answer or not contexts:
        return False

    answer_vec = embedder.encode(
        ["passage: " + answer],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    context_vecs = embedder.encode(
        ["passage: " + c for c in contexts],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    scores = context_vecs @ answer_vec
    return float(np.max(scores)) >= threshold
