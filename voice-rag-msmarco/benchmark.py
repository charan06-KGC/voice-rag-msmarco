import os
import statistics
import time
from dotenv import load_dotenv

load_dotenv()

from rag_engine import RAGEngine

TEST_QUERIES = [
    "What is the main idea of the passage?",
    "What information is given about this topic?",
    "What are the important details mentioned?",
    "Why is this topic important?",
    "What does the passage explain?",
    "What is the answer according to the provided information?",
    "What is described in the relevant passage?",
    "What is the key fact?",
    "How is the topic explained?",
    "What conclusion can be drawn from the passage?",
]

def percentile(values, p):
    if not values:
        return 0
    values = sorted(values)
    k = (len(values) - 1) * (p / 100)
    f = int(k)
    c = min(f + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)

def main():
    engine = RAGEngine()

    # Warm-up model/index.
    engine.retrieve(TEST_QUERIES[0])

    latencies = []
    for q in TEST_QUERIES:
        t = time.perf_counter()
        result = engine.answer_text(q)
        ms = (time.perf_counter() - t) * 1000
        latencies.append(ms)
        print(f"{ms:8.2f} ms | {q}")

    print("\nRAG CORE BENCHMARK")
    print("Queries:", len(latencies))
    print(f"P50 : {percentile(latencies, 50):.2f} ms")
    print(f"P70 : {percentile(latencies, 70):.2f} ms")
    print(f"P100: {percentile(latencies, 100):.2f} ms")
    print(f"Mean: {statistics.mean(latencies):.2f} ms")
    print("\nDo not invent or edit these values in your submission.")

if __name__ == "__main__":
    main()
