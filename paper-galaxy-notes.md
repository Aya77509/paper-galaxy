# Paper Galaxy: Project Notes (Steps 0 to 5)

A knowledge-graph project on recent AI research papers, built for my DEAI application.
Everything is **free and runs offline** on my laptop (Windows, 16 GB RAM).

---

## 1. The big picture

**Goal:** put thousands of AI papers into a *map of connections* so I can explore them, find similar papers, and (later) ask questions in plain English.

**4 building blocks**

| Block | What it is |
|---|---|
| Data | A free file of arXiv papers (Kaggle) |
| Pipeline | Steps that filter and clean the raw data |
| Graph database | Neo4j: stores dots (nodes) and lines (relationships) |
| AI | Embeddings (meaning as numbers), clustering, local chatbot |

**Tools (all free):** Python, pandas, Neo4j, sentence-transformers, Ollama (later), Streamlit (later).

**The chain so far**

```
big arXiv file -> filter -> clean -> clean_papers.jsonl -> Neo4j graph -> embeddings
```

---

## 2. Project plan and progress

| Step | What | Status |
|---|---|---|
| 1 | Setup (Python, VS Code, venv) | Done |
| 2 | Get and explore the data | Done |
| 3 | Filter and clean (pipeline) | Done |
| 4 | Build the graph in Neo4j | Done |
| 5 | Embeddings and recommendations | In progress |
| 6 | Topic groups (clustering) | Not started |
| 7 | Chatbot and screen | Not started |

---

## 3. Step 1: Setup

- **Python 3.12** is the language. During install, tick *"Add python.exe to PATH"*.
- **VS Code** is the editor (with the Python extension).
- **Virtual environment (venv):** a private box for this project's libraries, so projects don't break each other.
- **Library:** code someone else wrote that we reuse (like `pandas`).
- **pip:** the tool that downloads libraries.

```
mkdir paper-galaxy
cd paper-galaxy
python -m venv venv
venv\Scripts\activate
pip install pandas
code .
```

If PowerShell blocks the script, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

---

## 4. Step 2: The data

- Dataset: **arXiv Dataset** (Cornell University) on Kaggle. Total: **3,294,281 papers**.
- File: `data/arxiv-metadata-oai-snapshot.json` (a few GB).
- **Never double-click it.** It's too big for memory.

**JSON Lines:** each line of the file is one paper (a JSON object of `name: value` pairs).

**Two ways to explore safely**

| Way | Good for |
|---|---|
| Read line by line, turn each line into a Python dict | Seeing exactly what ONE paper looks like |
| `pd.read_json(..., lines=True, nrows=5)` | Seeing a table of a few papers |

For the real pipeline we use **pandas in chunks**, because it shows I can process data that is too big for memory (a real data-engineering skill).

Counting papers (one line = one paper):

```python
count = 0
with open("data/arxiv-metadata-oai-snapshot.json", encoding="utf-8") as f:
    for line in f:
        count += 1
print("Total papers:", count)
```

---

## 5. Graph thinking

- **Node (dot):** a thing. Types (labels) here: `Paper`, `Author`, `Category`.
- **Relationship (line):** how two nodes connect.
- **Property:** a detail on a node (Paper: title, abstract, id. Author: name. Category: code).

```
(Author) --WROTE--> (Paper) --IN_CATEGORY--> (Category)
```

**Counting example:** 1 paper with 3 authors and 2 categories = **6 nodes** and **5 lines**.
A node *type* is a label ("Author"). A node is one real thing ("Yann LeCun").

**One author = one node, many lines.** A second paper by the same author adds **0 new Author nodes** and just one new `WROTE` line. This is why we use `MERGE`.

---

## 5b. Step 3: The pipeline

### Part 1: Filter (`filter.py`)

Keep only AI papers: categories `cs.AI`, `cs.LG`, `cs.CL`, `cs.CV`, `stat.ML`.
Read in **chunks of 50,000 papers** (about 66 chunks for 3.3M papers). Only the needed columns are kept.

```python
import pandas as pd

path = "data/arxiv-metadata-oai-snapshot.json"
ai_cats = {"cs.AI", "cs.LG", "cs.CL", "cs.CV", "stat.ML"}
keep_cols = ["id", "title", "abstract", "categories",
             "authors_parsed", "update_date"]

def is_ai(cats):
    return any(c in ai_cats for c in cats.split())

reader = pd.read_json(path, lines=True, chunksize=50000,
                      dtype=False, convert_dates=False)

parts = []
for i, chunk in enumerate(reader):
    chunk = chunk[keep_cols]
    chunk = chunk[chunk["categories"].apply(is_ai)]
    chunk = chunk[chunk["update_date"] >= "2023-01-01"]
    parts.append(chunk)
    print("chunk", i + 1, "kept", len(chunk))

df = pd.concat(parts)
print("Total papers kept:", len(df))
df.to_json("data/ai_papers.jsonl", orient="records", lines=True)
```

**Result: 423,008 papers.**

Key ideas:
- `dtype=False` stops pandas from turning the id `"0704.0001"` into the number `704.0001`.
- `chunksize` makes `read_json` return a reader that gives one chunk at a time (low memory).
- The filter used `update_date` (last update, not publication date), so some old papers got in. We fix this in the cleaning step.

### Part 2: Clean (`clean.py`)

The 6 cleaning jobs:
1. Keep only 2025 and 2026 papers (arXiv ids start with the year: `2501.xxxxx` = January 2025).
2. Remove duplicate ids.
3. Clean text (extra spaces and line breaks).
4. Remove empty abstracts.
5. Turn authors into clean names (`["Yann LeCun", ...]`).
6. Turn categories into a list (`"cs.AI cs.LG"` becomes `["cs.AI", "cs.LG"]`).

```python
import pandas as pd

df = pd.read_json("data/ai_papers.jsonl", lines=True, dtype=False)
print("Start:", len(df))

df = df[df["id"].str.startswith(("25", "26"))]
print("After date filter:", len(df))

df = df.drop_duplicates(subset="id")
print("After duplicates:", len(df))

for col in ["title", "abstract"]:
    df[col] = df[col].str.replace(r"\s+", " ", regex=True).str.strip()

df = df[df["abstract"].str.len() > 0]
print("After empty abstracts:", len(df))

def make_names(parsed):
    names = []
    for a in parsed:
        name = (a[1] + " " + a[0]).strip()
        if name:
            names.append(name)
    return names

df["authors"] = df["authors_parsed"].apply(make_names)
df["categories"] = df["categories"].str.split()

df = df.drop(columns=["authors_parsed"])
df.to_json("data/clean_papers.jsonl", orient="records", lines=True)
print("Saved", len(df), "clean papers")
```

**My results**

| Step | Papers |
|---|---|
| Start | 423,008 |
| After date filter | 247,012 |
| After duplicates | 247,012 |
| After empty abstracts | 247,012 |

Zero removed in the last two checks is normal (arXiv is already quite clean), but a real pipeline always checks.

A paper kept for having `cs.LG` can also carry other categories like `physics.comp-ph`. Those become extra Category nodes, which links AI to other fields.

---

## 6. Step 4: The Neo4j graph

### Install and run
- **Neo4j Desktop** (free). The database is a program on my laptop (the "engine"). **Neo4j Browser** (`http://localhost:7474`) is only the screen to talk to it.
- Don't use Aura Free: it's limited to about 200,000 nodes and it's in the cloud.
- Connection address used by Python: `neo4j://localhost:7687`.

### Cypher basics
`( )` is a node, `-[ ]->` is a line.

```
CREATE (a:Author {name: "Tina"})-[:WROTE]->(p:Paper {title: "My first paper"})
MATCH (a:Author)-[r:WROTE]->(p:Paper) RETURN a, r, p
MATCH (n) DETACH DELETE n
```

- `MATCH` = find this pattern. `RETURN` = show me.
- To **see a line** in the picture, return it too (`RETURN a, r, p`).
- `DETACH DELETE` removes the lines first, then the node.
- **`MERGE`** = create only if it doesn't exist yet. **`CREATE`** always creates (so it makes duplicates).

### Constraints (do this BEFORE loading)
A constraint is a rule ("this id must be unique") and it also builds an **index** (a fast lookup list, like the index of a book). Without them, every `MERGE` searches all nodes one by one and loading becomes very slow.

```
CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE
CREATE CONSTRAINT author_name IF NOT EXISTS FOR (a:Author) REQUIRE a.name IS UNIQUE
CREATE CONSTRAINT category_code IF NOT EXISTS FOR (c:Category) REQUIRE c.code IS UNIQUE
```

Check with `SHOW CONSTRAINTS`.

### Loading (`load.py`)

Ideas: **batches** of 5,000 papers, `UNWIND $rows AS row` (handle each item of a list), `$rows` is a **parameter** passed from Python.

```python
import pandas as pd
from neo4j import GraphDatabase

PASSWORD = "YOUR_PASSWORD"
MAX_CHUNKS = None   # use 2 for a quick test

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
```

Good habit: test with `MAX_CHUNKS = 2` first (10,000 papers). Test results were 10,000 papers, 39,873 authors, 139 categories. Then the full load ran **50 batches**. Re-running is safe because of `MERGE`.

### Useful questions to ask the graph

```
-- Top authors
MATCH (a:Author)-[:WROTE]->(p:Paper)
RETURN a.name, count(p) AS papers ORDER BY papers DESC LIMIT 10

-- Biggest categories
MATCH (p:Paper)-[:IN_CATEGORY]->(c:Category)
RETURN c.code, count(p) AS papers ORDER BY papers DESC LIMIT 10

-- Co-authors of one author
MATCH (a:Author {name: "Yang Liu"})-[:WROTE]->(p:Paper)<-[:WROTE]-(co:Author)
RETURN co.name, count(p) AS shared_papers ORDER BY shared_papers DESC LIMIT 10

-- Only the AI categories
MATCH (a:Author)-[w:WROTE]->(p:Paper)-[c:IN_CATEGORY]->(cat:Category)
WHERE cat.code IN ["cs.AI", "cs.LG", "cs.CL", "cs.CV", "stat.ML"]
RETURN a, w, p, c, cat LIMIT 25
```

**Always keep `LIMIT`** when you draw a graph, or the screen can freeze.

My results: top author = **Yang Liu**, top category = **cs.AI**.

### Limitation to mention in the project description
Authors are identified **by name only**. "Yang Liu" is a very common name, so many different researchers became **one node** (this is *entity ambiguity*). A better version would use author ids or affiliations.

---

## 7. Step 5: Embeddings (in progress)

- **Embedding:** a text turned into a list of numbers (a vector) that represents its **meaning**. Similar meaning = similar numbers.
- **Cosine similarity:** a score from -1 to 1 for how close two embeddings are. Near 1 = very similar. Related papers usually score about 0.5 to 0.7. The ranking matters more than the exact number.
- **Model:** `all-MiniLM-L6-v2` from **Hugging Face** (open source, free, about 90 MB). It's downloaded once, then it works offline (cached in `C:\Users\<name>\.cache\huggingface`).
- **384:** every text becomes exactly 384 numbers. This size was fixed by the model's designers. The numbers are learned by the model and are not human-readable. Only the whole list is meaningful.
- **Truncation:** the model reads only about the first 256 tokens, so long abstracts are cut. We write this as a limit.
- **Normalizing:** scale each vector to the same length, which makes comparison simpler.

```
pip install sentence-transformers
```

### Test 1: `embed_test.py`

```python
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
```

Result: cat vs kitten scored higher than cat vs stocks. The model compares **meaning**, not words.

### Test 2: `embed_papers.py` (5,000 papers)

```python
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
```

(`top[1:]` skips the paper itself, which always scores 1.0.)

**Result:** shape `(5000, 384)`. The paper about machine learning for Si nanoparticle growth returned 5 papers about machine learning in physics, chemistry and materials, with scores of about 0.59 to 0.61. The embeddings work.

**Speed:** 5,000 papers took **5 min 30 s** on the CPU.

| Papers | Estimated time |
|---|---|
| 5,000 | 5.5 min (measured) |
| 50,000 | about 55 min |
| 247,012 | about 4.5 hours |

**Plan:** embed 50,000 papers, saving results to a file in pieces (so we can stop and continue), then store them so we can search by meaning.

---

## 8. Problems I hit and how they were fixed

| Problem | Cause | Fix |
|---|---|---|
| `TransactionLogError` while loading | Disk (C:) was full | Free space, restart the instance, run `load.py` again (safe thanks to `MERGE`) |
| `ConnectionRefusedError` / "database unavailable" | Neo4j was stopped | Start the instance, check `SHOW DATABASES` says online |
| "Port 7687 already in use" | Old Neo4j process still running | Restart Windows (or `netstat -ano | findstr 7687`, then `taskkill`), or use a new instance |
| Two dots but no line | The query returned only the nodes | `RETURN a, r, p` (return the relationship too) |
| `load.py` seemed stuck | New instance had no constraints | Run the 3 constraint commands first |
| Question 3 (co-authors) returned nothing | Name didn't match exactly | Copy the exact name from the results |

Lesson: check free disk space before big loads, and always stop Neo4j from Desktop before closing the laptop.

---

## 9. Concepts I now know

chunks, JSON Lines, data cleaning, nodes, relationships and properties, Cypher, `MERGE` vs `CREATE`, constraints and indexes, batches, `UNWIND` and parameters, entity ambiguity, embeddings, cosine similarity, truncation, CPU speed limits.

## 10. Next steps

1. Embed 50,000 papers, saving progress in pieces to a file.
2. Search and recommend papers by meaning.
3. Topic groups (clustering).
4. Local chatbot (Ollama) that turns questions into searches.
5. Simple screen (Streamlit).

## 11. How to describe it (CV and motivation letter)

- Built an end-to-end data pipeline that processes a 3+ GB, 3.3M-paper dataset in chunks, then filters and cleans it down to 247,012 recent AI papers.
- Modeled the data as a knowledge graph in Neo4j (Paper, Author, Category) and loaded it in batches with constraints and `MERGE`.
- Used an open-source embedding model (`all-MiniLM-L6-v2`, Hugging Face), run fully locally, to find semantically similar papers.
- Known limits: authors identified by name only (entity ambiguity), abstracts truncated to 256 tokens, CPU-only embedding.
