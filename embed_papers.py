import pandas as pd
from sentence_transformers import SentenceTransformer, util

df = pd.read_json("data/clean_papers.jsonl", lines=True,
                  nrows=5000, dtype=False)
texts = (df["title"] + ". " + df["abstract"]).tolist()

model = SentenceTransformer("all-MiniLM-L6-v2")
model.max_seq_length = 256

emb = model.encode(texts, batch_size=64,
                   show_progress_bar=True,
                   normalize_embeddings=True)
print("Shape:", emb.shape)

scores = util.cos_sim(emb[0], emb)[0]
top = scores.argsort(descending=True)[:6]

print("\nPAPER:", df.iloc[0]["title"])
print("\nMost similar papers:")
for idx in top[1:]:
    print(round(float(scores[idx]), 3), "|", df.iloc[int(idx)]["title"])