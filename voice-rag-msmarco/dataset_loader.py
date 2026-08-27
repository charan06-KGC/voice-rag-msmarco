import os
import pandas as pd
from huggingface_hub import hf_hub_download

MAX_SAMPLES = int(os.getenv("MAX_SAMPLES", "1000"))

REPO_ID = "ai4bharat/MSMARCO-XI"
FILENAME = "validation/telval.parquet"


def load_rows():
    print("Downloading Telugu validation dataset...")
    print(f"Target samples: {MAX_SAMPLES}")
    print("File:", FILENAME)

    parquet_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset"
    )

    print("Dataset downloaded.")
    print("Reading first rows...")

    df = pd.read_parquet(parquet_path)

    print("Columns found:")
    print(list(df.columns))

    df = df.head(MAX_SAMPLES)

    rows = []

    for idx, row in df.iterrows():

        query = str(row.get("query", ""))

        answer = str(row.get("Answer", ""))

        text = ""

        passages = row.get("passages")

        if isinstance(passages, dict):

            translated = passages.get(
                "Translated_passages",
                []
            )

            if isinstance(translated, list):
                text = " ".join(
                    str(x)
                    for x in translated
                    if x
                )

        if len(text.strip()) < 40:
            text = answer.strip()

        if len(text.strip()) < 40:
            continue

        rows.append({
            "id": str(row.get("query_id", idx)),
            "query": query,
            "text": text.strip(),
            "language": "te"
        })

    print(f"Collected {len(rows)} usable rows.")

    if not rows:
        raise RuntimeError(
            "No usable rows found in telval.parquet."
        )

    return rows