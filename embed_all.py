import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MAX_CHUNKS = 10        # 10 x 5,000 = 50,000 papers
os.makedirs("embeddings", exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")
model.max_seq_length = 256

reader = pd.read_json("data/clean_papers.jsonl", lines=True,
                      chunksize=5000, dtype=False)

for i, chunk in enumerate(reader):
    if i >= MAX_CHUNKS:
        break
    out = f"embeddings/emb_{i}.npy"
    if os.path.exists(out):
        print("piece", i, "already done, skipping")
        continue

    texts = (chunk["title"] + ". " + chunk["abstract"]).tolist()
    emb = model.encode(texts, batch_size=64,
                       show_progress_bar=True,
                       normalize_embeddings=True)

    with open(f"embeddings/ids_{i}.txt", "w") as f:
        f.write("\n".join(chunk["id"].tolist()))
    np.save(out, emb.astype("float32"))
    print("piece", i, "saved")

print("Done")