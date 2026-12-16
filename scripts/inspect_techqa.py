import json

with open("data/raw/techqa/train.json", encoding="utf-8") as file:
    records = json.load(file)

impossible = 0
documents = set()

for record in records:
    if record["is_impossible"]:
        impossible = impossible + 1
    for document in record["contexts"]:
        documents.add(document["filename"])

print("Total questions:", len(records))
print("Impossible questions:", impossible)
print("Answerable questions:", len(records) - impossible)
print("Different documents:", len(documents))
