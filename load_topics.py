import os
import numpy as np
from neo4j import GraphDatabase

N_PIECES = 10
PASSWORD = os.environ["NEO4J_PASSWORD"]

TOPIC_NAMES = {
    0: "Speech and audio AI",
    1: "Time series",
    2: "Medical image analysis",
    3: "3D vision and reconstruction",
    4: "LLM reasoning",
    5: "Federated learning and privacy",
    6: "Image recognition and remote sensing",
    7: "Reinforcement learning",
    8: "Graph neural networks",
    9: "Learning theory and optimization",
    10: "AI agents",
    11: "LLM safety and attacks",
    12: "Physics-informed and scientific ML",
    13: "Efficient inference and edge AI",
    14: "Language model training and NLP benchmarks",
    15: "LLM evaluation and bias",
    16: "Image generation (diffusion)",
    17: "Retrieval-augmented generation (RAG)",
    18: "Multimodal vision-language models",
    19: "Robotics and embodied AI",
}

# paper ids (same order as the embeddings) and their cluster numbers
ids = []
for i in range(N_PIECES):
    with open(f"embeddings/ids_{i}.txt") as f:
        ids += f.read().split("\n")
labels = np.load("embeddings/cluster_labels.npy")
assert len(ids) == len(labels), "ids and labels do not match!"

rows = [{"id": pid,
         "topic": int(lab),
         "name": TOPIC_NAMES.get(int(lab), f"Topic {int(lab)}")}
        for pid, lab in zip(ids, labels)]

query = """
UNWIND $rows AS row
MATCH (p:Paper {id: row.id})
MERGE (t:Topic {id: row.topic})
SET t.name = row.name
MERGE (p)-[:IN_TOPIC]->(t)
"""

driver = GraphDatabase.driver("neo4j://localhost:7687",
                              auth=("neo4j", PASSWORD))
with driver.session() as session:
    for start in range(0, len(rows), 5000):
        session.run(query, rows=rows[start:start + 5000])
        print("loaded", min(start + 5000, len(rows)), "papers")
driver.close()
print("Done")