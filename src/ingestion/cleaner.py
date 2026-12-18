import re
from collections import Counter

from src.ingestion.pdf_reader import read_pdf


# Part 1: find lines that are on almost every page (headers and footers)
def find_headers(pages):
    count = Counter()
    for page in pages:
        count.update(set(page["text"].splitlines()))
    return {line for line, number in count.items() if number > len(pages) * 0.75}


# Part 2: remove the headers and take out the printed page number
def clean_text(text, headers):
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line and line not in headers]
    printed_page = ""
    if lines and re.fullmatch(r"\d+|[ivxl]+", lines[-1]):
        printed_page = lines.pop()
    return "\n".join(lines), printed_page


# Part 3: turn a messy table into simple rows
def clean_table(table):
    rows = []
    first_cell = ""
    for row in table:
        cells = [" ".join((cell or "").split()) for cell in row]
        others = [cell for cell in cells[1:] if cell]
        if cells[0]:
            first_cell = cells[0]
        if others:
            rows.append([first_cell] + others if first_cell else others)
    return rows


# Part 4: clean every page
def clean_pages(pages):
    headers = find_headers(pages)
    cleaned = []
    for page in pages:
        text, printed_page = clean_text(page["text"], headers)
        tables = [clean_table(table) for table in page["tables"]]
        cleaned.append({
            "page": page["page"],
            "printed_page": printed_page,
            "text": text,
            "tables": [table for table in tables if table],
        })
    return cleaned, headers


# Part 5: run it and save a report
if __name__ == "__main__":
    pages, headers = clean_pages(read_pdf("data/guide.pdf"))

    report = [f"Removed lines: {sorted(headers)}"]
    for number in (10, 14, 20):
        page = pages[number - 1]
        report.append(f"\n--- PDF page {number}, printed page {page['printed_page']} ---")
        report.append(page["text"][:300])
        report.append(f"Tables: {len(page['tables'])}")
        for table in page["tables"]:
            report.extend(" | ".join(row) for row in table)

    result = "\n".join(report)
    print(result)
    with open("docs/experiments/02-cleaning-output.txt", "w", encoding="utf-8") as file:
        file.write(result)