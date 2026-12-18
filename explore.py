import json

path = "data/arxiv-metadata-oai-snapshot.json"
count = 0
with open("data/arxiv-metadata-oai-snapshot.json", encoding="utf-8") as f:
    for line in f:
        count += 1
print("Total papers:", count)

with open(path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        paper = json.loads(line)
        print("Paper number", i + 1)
        print("Fields:", list(paper.keys()))
        print("Title:", paper["title"])
        print("Authors:", paper["authors"])
        print("Topic code:", paper["categories"])
        print("Abstract:", paper["abstract"][:200])
        print("-----")
        if i == 2:
            break