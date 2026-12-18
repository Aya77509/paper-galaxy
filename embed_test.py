from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The cat sits on the sofa.",
    "A kitten is resting on the couch.",
    "Stock markets fell sharply today.",
]

emb = model.encode(sentences)
print("Shape:", emb.shape)
print("Cat vs kitten:", util.cos_sim(emb[0], emb[1]))
print("Cat vs stocks:", util.cos_sim(emb[0], emb[2]))