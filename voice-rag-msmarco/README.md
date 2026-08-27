# 🎙️ Voice RAG — MSMARCO-XI

A voice-enabled Retrieval-Augmented Generation system for the HH Goa 2026 shortlisting task.

## Pipeline

Voice → Sarvam Saaras v3 STT → Query validation → Multi-strategy chunk retrieval → FAISS → Sarvam-30B → Grounding guardrail → Answer

## Requirements addressed

### 1. Speech-to-text
Uses Sarvam Saaras v3.

### 2. Chunking
The index contains three chunking strategies:
- fixed-size with character overlap
- sentence chunks with sentence overlap
- sentence-boundary-aware chunks

The retriever also tries to preserve strategy diversity in the final context.

### 3. Latency
FAISS and embeddings are pre-built offline. Runtime does not download or re-chunk the dataset.

### 4. Latency analytics
`benchmark.py` reports P50/P70/P100 for the RAG core. The UI also reports STT, retrieval, generation, grounding, and voice-to-answer timings.

### 5. Harness
The pipeline has structured stages, validation, exception handling, and a structured result object.

### 6. Guardrails
- unsafe request blocking
- low retrieval-confidence rejection
- context-only generation prompt
- post-generation grounding similarity check
- explicit fallback when evidence is insufficient

## Setup

### Windows

Install Python 3.10 or newer.

Create a folder and open Command Prompt/PowerShell in it.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Sarvam API key.

Example:

```text
SARVAM_API_KEY=your_real_key_here
LANGUAGE=te
MAX_SAMPLES=3000
```

### Build the vector index

```bash
python build_index.py
```

This downloads a bounded streaming subset of the selected MSMARCO-XI configuration and creates:

```text
index/rag.faiss
index/metadata.json
```

For a faster first run, use:

```text
MAX_SAMPLES=1000
```

For a stronger demo index, use:

```text
MAX_SAMPLES=3000
```

The full dataset should not be blindly downloaded on a laptop for a same-day prototype.

## Run

```bash
python app.py
```

Open:

```text
http://localhost:7860
```

Record a question and press **Ask**.

## Benchmark

```bash
python benchmark.py
```

The benchmark prints:

```text
P50
P70
P100
Mean
```

Use the real values from your machine in the submission. Never fabricate a latency number.

## GitHub

Before uploading:

1. Make sure `.env` is ignored.
2. Never put your Sarvam API key in GitHub.
3. Commit source files and README.
4. Do not commit the generated FAISS index if it is too large; regenerate it with `python build_index.py`.

## Suggested demo

1. Ask a dataset-related question by voice.
2. Show transcription.
3. Show retrieved sources and chunking strategies.
4. Show grounded answer.
5. Show latency analytics.
6. Ask an unrelated question and demonstrate the guardrail refusal.

## Important

The 200 ms requirement must be demonstrated with real measurements. Network STT and LLM calls can be slower than 200 ms depending on network, API load, model, and hardware. Report the actual benchmark and clearly explain what is included in each latency measurement.
