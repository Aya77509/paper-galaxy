import numpy as np

def count_lines(path):
    n = 0
    with open(path, encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n

print("PAPER GALAXY: PIPELINE SUMMARY")
print("-" * 40)

import os

RAW_FILE = "data/arxiv-metadata-oai-snapshot.json"
if os.path.exists(RAW_FILE):
    raw = count_lines(RAW_FILE)
else:
    raw = 3294281   # counted earlier, before the raw file was deleted
print(f"1. Raw arXiv dataset:       {raw:>10,} papers")

ai = count_lines("data/ai_papers.jsonl")
print(f"2. After AI filter:         {ai:>10,} papers")

clean = count_lines("data/clean_papers.jsonl")
print(f"3. After cleaning (2025+):  {clean:>10,} papers")

emb = sum(np.load(f"embeddings/emb_{i}.npy").shape[0] for i in range(10))
print(f"4. Embedded (384 numbers):  {emb:>10,} papers")