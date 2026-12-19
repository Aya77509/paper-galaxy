import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

N_PIECES = 10
K = 20

embs, ids = [], []
for i in range(N_PIECES):
    embs.append(np.load(f"embeddings/emb_{i}.npy"))
    with open(f"embeddings/ids_{i}.txt") as f:
        ids += f.read().split("\n")
emb = np.vstack(embs)

df = pd.read_json("data/clean_papers.jsonl", lines=True,
                  nrows=len(ids), dtype=False)
assert df["id"].tolist() == ids, "ids do not match!"

km = KMeans(n_clusters=K, n_init=3, random_state=42)
labels = km.fit_predict(emb)
dist = km.transform(emb)      # distance of every paper to every center

np.save("embeddings/cluster_labels.npy", labels)

for c in range(K):
    members = np.where(labels == c)[0]
    closest = members[np.argsort(dist[members, c])[:5]]
    print(f"\nCLUSTER {c}  ({len(members)} papers)")
    for idx in closest:
        print("  -", df.iloc[int(idx)]["title"])