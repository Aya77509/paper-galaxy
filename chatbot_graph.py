import os
import numpy as np
import pandas as pd
import ollama
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer, util

N_PIECES = 10
PASSWORD = os.environ["NEO4J_PASSWORD"]

# load embeddings and ids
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
driver = GraphDatabase.driver("neo4j://localhost:7687",
                              auth=("neo4j", PASSWORD))

GRAPH_QUERY = """
MATCH (p:Paper) WHERE p.id IN $ids
OPTIONAL MATCH (a:Author)-[:WROTE]->(p)
OPTIONAL MATCH (p)-[:IN_TOPIC]->(t:Topic)
OPTIONAL MATCH (p)-[:IN_CATEGORY]->(c:Category)
RETURN p.id AS id, collect(DISTINCT a.name)[..3] AS authors,
       collect(DISTINCT c.code) AS cats, t.name AS topic
"""

def graph_facts(paper_ids):
    with driver.session() as session:
        result = session.run(GRAPH_QUERY, ids=paper_ids)
        return {r["id"]: r for r in result}

SYSTEM = (
    "You are a research assistant. Answer the question using ONLY the "
    "papers provided. Write 3 to 5 simple sentences. Cite papers like [1], [2]. "
    "If the papers do not contain the answer, say you could not find it."
)

while True:
    question = input("\nAsk about AI research (q to quit): ")
    if question.strip().lower() == "q":
        break

    # 1. search by meaning
    q = model.encode(question, normalize_embeddings=True)
    scores = util.cos_sim(q, emb)[0]
    top = scores.argsort(descending=True)[:5]
    papers = [df.iloc[int(i)] for i in top]

    # 2. ask the graph about these 5 papers
    facts = graph_facts([p["id"] for p in papers])

    # 3. ask the LLM
    context = ""
    for n, p in enumerate(papers, start=1):
        context += f"[{n}] {p['title']}\n{p['abstract'][:600]}\n\n"
    reply = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user",
             "content": f"Papers:\n{context}\nQuestion: {question}"},
        ],
    )
    print("\nANSWER:\n" + reply["message"]["content"])

    # 4. sources with facts from the graph
    print("\nSOURCES (with facts from the graph):")
    for n, p in enumerate(papers, start=1):
        g = facts.get(p["id"])
        print(f"[{n}] {p['title']}")
        print(f"     arxiv.org/abs/{p['id']}")
        if g:
            print(f"     Topic: {g['topic']}")
            print(f"     Authors: {', '.join(g['authors'])}")
            print(f"     Categories: {', '.join(g['cats'])}")

driver.close()