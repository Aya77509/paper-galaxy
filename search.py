import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util

N_PIECES = 10

# 1. load the embeddings and their ids
embs, ids = [], []
for i in range(N_PIECES):
    embs.append(np.load(f"embeddings/emb_{i}.npy"))
    with open(f"embeddings/ids_{i}.txt") as f:
        ids += f.read().split("\n")
emb = np.vstack(embs)
print("Embeddings:", emb.shape)

# 2. load the matching titles
df = pd.read_json("data/clean_papers.jsonl", lines=True,
                  nrows=len(ids), dtype=False)
assert df["id"].tolist() == ids, "ids do not match!"

# 3. search loop
model = SentenceTransformer("all-MiniLM-L6-v2")
while True:
    query = input("\nAsk something (or type q to quit): ")
    if query.strip().lower() == "q":
        break
    q = model.encode(query, normalize_embeddings=True)
    scores = util.cos_sim(q, emb)[0]
    top = scores.argsort(descending=True)[:5]
    for idx in top:
        print(round(float(scores[idx]), 3), "|", df.iloc[int(idx)]["title"])