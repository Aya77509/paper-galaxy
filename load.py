import pandas as pd
from neo4j import GraphDatabase

import os
PASSWORD = os.environ["NEO4J_PASSWORD"]
MAX_CHUNKS = None  

driver = GraphDatabase.driver("neo4j://localhost:7687",
                              auth=("neo4j", PASSWORD))

papers_query = """
UNWIND $rows AS row
MERGE (p:Paper {id: row.id})
SET p.title = row.title, p.abstract = row.abstract
WITH p, row
UNWIND row.categories AS cat
MERGE (c:Category {code: cat})
MERGE (p)-[:IN_CATEGORY]->(c)
"""

authors_query = """
UNWIND $rows AS row
MATCH (p:Paper {id: row.id})
UNWIND row.authors AS name
MERGE (a:Author {name: name})
MERGE (a)-[:WROTE]->(p)
"""

reader = pd.read_json("data/clean_papers.jsonl", lines=True,
                      chunksize=5000, dtype=False)

with driver.session() as session:
    for i, chunk in enumerate(reader):
        rows = chunk[["id", "title", "abstract",
                      "categories", "authors"]].to_dict("records")
        session.run(papers_query, rows=rows)
        session.run(authors_query, rows=rows)
        print("batch", i + 1, "loaded")
        if MAX_CHUNKS and i + 1 >= MAX_CHUNKS:
            break

driver.close()
print("Done")