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