import json

with open("data/chunks.json", encoding="utf-8") as file:
    chunks = json.load(file)

lines = []
for chunk in chunks:
    lines.append(f"=== {chunk['id']} | page {chunk['page']} | {chunk['type']}")
    lines.append(chunk["text"])
    lines.append("")

with open("evaluation/all-chunks.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(lines))

print("Chunks written:", len(chunks))