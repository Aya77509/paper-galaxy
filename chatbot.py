import numpy as np
import pandas as pd
import ollama
from sentence_transformers import SentenceTransformer, util

N_PIECES = 10

# 1. load embeddings and ids
embs, ids = [], []
for i in range(N_PIECES):
    embs.append(np.load(f"embeddings/emb_{i}.npy"))
    with open(f"embeddings/ids_{i}.txt") as f:
        ids += f.read().split("\n")
emb = np.vstack(embs)

df = pd.read_json("data/clean_papers.jsonl", lines=True,
                  nrows=len(ids), dtype=False)
assert df["id"].tolist() == ids, "ids do not match!"

model = SentenceTransformer("all-MiniLM-L6-v2")

SYSTEM = (
    "You are a research assistant. Answer the question using ONLY the "
    "papers provided. Write 3 to 5 simple sentences. Cite papers like [1], [2]. "
    "If the papers do not contain the answer, say you could not find it."
)

while True:
    question = input("\nAsk about AI research (q to quit): ")
    if question.strip().lower() == "q":
        break

    # 2. retrieval: find the 5 closest papers
    q = model.encode(question, normalize_embeddings=True)
    scores = util.cos_sim(q, emb)[0]
    top = scores.argsort(descending=True)[:5]

    # 3. build the context
    context = ""
    for n, idx in enumerate(top, start=1):
        p = df.iloc[int(idx)]
        context += f"[{n}] {p['title']}\n{p['abstract'][:600]}\n\n"

    # 4. generation: ask the LLM
    reply = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user",
             "content": f"Papers:\n{context}\nQuestion: {question}"},
        ],
    )
    print("\nANSWER:\n" + reply["message"]["content"])

    # 5. show the sources
    print("\nSOURCES:")
    for n, idx in enumerate(top, start=1):
        p = df.iloc[int(idx)]
        print(f"[{n}] {p['title']}  (arxiv.org/abs/{p['id']})")