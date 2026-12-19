import os
import numpy as np
import pandas as pd
import ollama
import streamlit as st
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer, util

N_PIECES = 10
MODEL = "llama3.2"     
CONTEXT_CHARS = 350       # characters of each abstract the model reads

GRAPH_QUERY = """
MATCH (p:Paper) WHERE p.id IN $ids
OPTIONAL MATCH (a:Author)-[:WROTE]->(p)
OPTIONAL MATCH (p)-[:IN_TOPIC]->(t:Topic)
OPTIONAL MATCH (p)-[:IN_CATEGORY]->(c:Category)
RETURN p.id AS id, collect(DISTINCT a.name)[..3] AS authors,
       collect(DISTINCT c.code) AS cats, t.name AS topic
"""

SYSTEM = (
    "You are a research assistant. Answer the question using ONLY the "
    "papers provided. Write 3 to 5 simple sentences. Cite papers like [1], [2]. "
    "If the papers do not contain the answer, say you could not find it."
)


@st.cache_resource
def load_all():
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
    driver = GraphDatabase.driver(
        "neo4j://localhost:7687",
        auth=("neo4j", os.environ["NEO4J_PASSWORD"]))
    return emb, df, model, driver


def graph_facts(driver, paper_ids):
    with driver.session() as session:
        result = session.run(GRAPH_QUERY, ids=paper_ids)
        return {r["id"]: r for r in result}


st.set_page_config(page_title="Paper Galaxy", page_icon="🌌")
st.title("🌌 Paper Galaxy")
st.caption("Ask about recent AI research. Search by meaning, "
           "graph facts from Neo4j, answers from a local LLM.")

with st.spinner("Loading data (only the first time)..."):
    emb, df, model, driver = load_all()
st.caption(f"{len(df):,} papers loaded")

question = st.text_input("Your question",
                         placeholder="How do robots learn to manipulate objects?")

if question:
    # 1. search by meaning
    q = model.encode(question, normalize_embeddings=True)
    scores = util.cos_sim(q, emb)[0]
    top = scores.argsort(descending=True)[:5]
    papers = [df.iloc[int(i)] for i in top]

    # 2. facts from the graph
    facts = graph_facts(driver, [p["id"] for p in papers])

    # 3. answer from the local LLM (streamed)
    context = ""
    for n, p in enumerate(papers, start=1):
        context += f"[{n}] {p['title']}\n{p['abstract'][:CONTEXT_CHARS]}\n\n"

    def token_stream():
        stream = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user",
                 "content": f"Papers:\n{context}\nQuestion: {question}"},
            ],
            stream=True,
        )
        for chunk in stream:
            yield chunk["message"]["content"]

    st.subheader("Answer")
    st.write_stream(token_stream())

    # 4. sources as cards
    st.subheader("Sources")
    for n, (i, p) in enumerate(zip(top, papers), start=1):
        g = facts.get(p["id"])
        with st.container(border=True):
            st.markdown(f"**[{n}] {p['title']}**")
            st.caption(f"Similarity: {float(scores[i]):.2f}")
            if g:
                st.write("🏷️ Topic:", g["topic"])
                st.write("✍️ Authors:", ", ".join(g["authors"]))
                st.write("📂 Categories:", ", ".join(g["cats"]))
            st.markdown(f"[Open on arXiv](https://arxiv.org/abs/{p['id']})")