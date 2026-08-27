import re

def clean_text(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text

def sentence_split(text):
    text = clean_text(text)
    # Handles common Indic punctuation and English punctuation.
    parts = re.split(r"(?<=[.!?।！？])\s+", text)
    return [p.strip() for p in parts if p.strip()]

def fixed_chunks(text, size=500, overlap=100):
    text = clean_text(text)
    if len(text) <= size:
        return [text] if text else []

    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks

def sentence_chunks(text, sentences_per_chunk=4, overlap_sentences=1):
    sentences = sentence_split(text)
    if not sentences:
        return []

    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)
    for i in range(0, len(sentences), step):
        chunk = " ".join(sentences[i:i + sentences_per_chunk]).strip()
        if chunk:
            chunks.append(chunk)
        if i + sentences_per_chunk >= len(sentences):
            break
    return chunks

def semanticish_chunks(text, max_chars=650):
    """
    Lightweight semantic-ish splitter:
    preserve sentence boundaries and start a new chunk when adding the next
    sentence would make the chunk too large. This avoids cutting sentences.
    """
    sentences = sentence_split(text)
    if not sentences:
        return []

    chunks, current = [], []
    current_len = 0
    for sentence in sentences:
        if current and current_len + len(sentence) + 1 > max_chars:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += len(sentence) + 1

    if current:
        chunks.append(" ".join(current))
    return chunks

def make_chunks(text):
    """
    Multi-strategy chunking required by the challenge:
    fixed + overlapping sentence + boundary-aware semantic-ish chunks.
    """
    strategies = [
        ("fixed_overlap", fixed_chunks(text)),
        ("sentence_overlap", sentence_chunks(text)),
        ("semantic_boundary", semanticish_chunks(text)),
    ]

    out = []
    seen = set()
    for strategy, chunks in strategies:
        for i, chunk in enumerate(chunks):
            chunk = clean_text(chunk)
            key = chunk.lower()
            if len(chunk) < 30 or key in seen:
                continue
            seen.add(key)
            out.append({
                "text": chunk,
                "strategy": strategy,
                "chunk_id": i,
            })
    return out
