import json

with open("data/raw/techqa/train.json", encoding="utf-8") as file:
    records = json.load(file)

print("Type:", type(records))
print("Number of records:", len(records))

first = records[0]
print("Fields:", list(first.keys()))
print("Question:", first["question"])
print("Answer:", first["answer"])