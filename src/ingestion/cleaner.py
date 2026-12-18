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


# Part 3: split one raw row into real columns
def split_row(row, columns):
    width = len(row) // columns
    cells = []
    for i in range(columns):
        group = row[i * width:(i + 1) * width]
        is_new = group[0] is not None
        text = next((" ".join(cell.split()) for cell in group if cell), "")
        cells.append((is_new, text))
    return cells


# Part 4: add a piece of text to a cell, but never twice
def add_text(row, column, text):
    if text and text not in row[column]:
        row[column] = f"{row[column]} {text}".strip()


# Part 5: rebuild one table. last_row is the last row of the page before.
def clean_table(table, last_header, last_row):
    raw = [row for row in table if any(row)]
    columns = sum(1 for cell in raw[0] if cell) if raw else 0
    if columns < 2 or len(raw[0]) % columns:
        return None, []

    header = [text for _, text in split_row(raw[0], columns)]
    rows = []
    for raw_row in raw[1:]:
        cells = split_row(raw_row, columns)
        new = [text if is_new else "" for is_new, text in cells]
        more = ["" if is_new else text for is_new, text in cells]

        current = rows[-1] if rows else (last_row if header == last_header else None)
        if current:
            for column, text in enumerate(more):
                add_text(current, column, text)

        if not any(new):
            continue
        if not new[0] and not rows and current:
            for column, text in enumerate(new):
                add_text(current, column, text)
            continue
        if not new[0] and current:
            new[0] = current[0]
        rows.append(new)
    return header, rows


# Part 6: clean every page
def clean_pages(pages):
    headers = find_headers(pages)
    cleaned = []
    last_header, last_row = None, None
    for page in pages:
        text, printed_page = clean_text(page["text"], headers)
        tables = []
        for table in page["tables"]:
            header, rows = clean_table(table, last_header, last_row)
            if rows:
                tables.append({"header": header, "rows": rows})
                last_header, last_row = header, rows[-1]
        cleaned.append({
            "page": page["page"],
            "printed_page": printed_page,
            "text": text,
            "tables": tables,
        })
    return cleaned, headers


# Part 7: run it and save a report
if __name__ == "__main__":
    pages, headers = clean_pages(read_pdf("data/guide.pdf"))

    report = [f"Removed lines: {sorted(headers)}"]
    for number in (10, 14, 19, 20, 21):
        page = pages[number - 1]
        report.append(f"\n--- PDF page {number}, printed page {page['printed_page']} ---")
        report.append(f"Tables: {len(page['tables'])}")
        for table in page["tables"]:
            report.append("HEADER: " + " | ".join(table["header"]))
            report.extend(" | ".join(row) for row in table["rows"])

    result = "\n".join(report)
    print(result)
    with open("docs/experiments/02-cleaning-output.txt", "w", encoding="utf-8") as file:
        file.write(result)