import pandas as pd

df = pd.read_json("data/ai_papers.jsonl", lines=True,
                  dtype=False)
print("Start:", len(df))

# 1. keep only 2025 and 2026 papers
df = df[df["id"].str.startswith(("25", "26"))]
print("After date filter:", len(df))

# 2. remove duplicates
df = df.drop_duplicates(subset="id")
print("After duplicates:", len(df))

# 3. clean the text
for col in ["title", "abstract"]:
    df[col] = df[col].str.replace(r"\s+", " ", regex=True).str.strip()

# 4. remove empty abstracts
df = df[df["abstract"].str.len() > 0]
print("After empty abstracts:", len(df))

# 5. clean the authors
def make_names(parsed):
    names = []
    for a in parsed:
        name = (a[1] + " " + a[0]).strip()
        if name:
            names.append(name)
    return names

df["authors"] = df["authors_parsed"].apply(make_names)

# 6. categories as a list
df["categories"] = df["categories"].str.split()

df = df.drop(columns=["authors_parsed"])
df.to_json("data/clean_papers.jsonl", orient="records", lines=True)
print("Saved", len(df), "clean papers")
print(df.iloc[0][["id", "title", "authors", "categories"]])