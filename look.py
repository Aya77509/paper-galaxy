import numpy as np

emb = np.load("embeddings/emb_0.npy")
print("Shape:", emb.shape)
print("First row, first 5 numbers:", emb[0][:5])

with open("embeddings/ids_0.txt") as f:
    ids = f.read().split("\n")
print("Number of ids:", len(ids))
print("First 3 ids:", ids[:3])