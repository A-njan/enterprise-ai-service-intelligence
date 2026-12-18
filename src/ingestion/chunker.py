import json

from src.ingestion.cleaner import clean_pages
from src.ingestion.pdf_reader import read_pdf


# Part 1: cut normal text into pieces that overlap
def split_text(text, size=200, overlap=40):
    words = text.split()
    pieces = []
    start = 0
    while start < len(words):
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start = start + size - overlap
    return pieces


# Part 2: turn one table row into text, with the column names
def row_to_text(header, row):
    lines = [f"{name}: {cell}" for name, cell in zip(header, row) if cell]
    return "\n".join(lines)


# Part 3: make chunks with labels from all pages
def make_chunks(pages, file_name):
    chunks = []
    for page in pages:
        pieces = [("text", piece) for piece in split_text(page["text"])]
        for table in page["tables"]:
            for row in table["rows"]:
                pieces.append(("table", row_to_text(table["header"], row)))

        for number, (kind, text) in enumerate(pieces, start=1):
            chunks.append({
                "id": f"{file_name}-p{page['page']}-c{number}",
                "file": file_name,
                "page": page["page"],
                "printed_page": page["printed_page"],
                "type": kind,
                "text": text,
            })
    return chunks


# Part 4: run it, save the chunks and a report
if __name__ == "__main__":
    pages, _ = clean_pages(read_pdf("data/guide.pdf"))
    chunks = make_chunks(pages, "guide.pdf")

    with open("data/chunks.json", "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)

    sizes = [len(chunk["text"].split()) for chunk in chunks]
    tables = [chunk for chunk in chunks if chunk["type"] == "table"]
    report = [
        f"Chunks: {len(chunks)}",
        f"Text chunks: {len(chunks) - len(tables)}",
        f"Table chunks: {len(tables)}",
        f"Shortest: {min(sizes)} words, longest: {max(sizes)} words",
    ]
    for chunk in chunks:
        if chunk["page"] in (10, 14, 20):
            report.append(f"\n[{chunk['id']}] {chunk['type']}, printed page {chunk['printed_page']}")
            report.append(chunk["text"])

    result = "\n".join(report)
    print(result)
    with open("docs/experiments/03-chunks-output.txt", "w", encoding="utf-8") as file:
        file.write(result)