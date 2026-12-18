from collections import Counter

import pdfplumber


# Part 1: a real table has at least two filled cells in one row
def is_real_table(rows):
    return any(sum(1 for cell in row if cell) >= 2 for row in rows)


# Part 2: read the PDF. Table text is taken out of the normal text.
def read_pdf(path):
    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text_area = page
            tables = []
            for table in page.find_tables():
                rows = table.extract()
                if is_real_table(rows):
                    tables.append(rows)
                    text_area = text_area.outside_bbox(table.bbox, strict=False)
            pages.append({
                "page": page.page_number,
                "text": text_area.extract_text() or "",
                "tables": tables,
            })
    return pages


# Part 3: check how well it was read
def make_report(pages):
    table_pages = [page["page"] for page in pages if page["tables"]]
    empty_pages = [page["page"] for page in pages if not page["text"].strip()]

    line_count = Counter()
    for page in pages:
        line_count.update(set(page["text"].splitlines()))
    repeated = [line for line, count in line_count.items() if count > len(pages) / 2]

    report = [
        f"Pages: {len(pages)}",
        f"Pages with tables: {table_pages}",
        f"Pages without text: {empty_pages}",
        f"Lines on more than half of the pages: {repeated}",
    ]
    for number in table_pages[:2]:
        page = pages[number - 1]
        report.append(f"\n--- Page {number}: text ---\n{page['text']}")
        report.append(f"\n--- Page {number}: first table ---")
        report.extend(str(row) for row in page["tables"][0])
    return "\n".join(report)


# Part 4: run both
if __name__ == "__main__":
    report = make_report(read_pdf("data/guide.pdf"))
    print(report)
    with open("docs/experiments/01-pdfplumber-output.txt", "w", encoding="utf-8") as file:
        file.write(report)