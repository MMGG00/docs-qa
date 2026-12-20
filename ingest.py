import os
from pathlib import Path

import psycopg
from sentence_transformers import SentenceTransformer

DOCS = Path("fastapi/docs/en")


def clean(text):
    # docs pages have website-only markup; turn it into plain text
    lines = []
    for line in text.split("\n"):
        # the site pulls code examples from docs_src, so put the real code here
        if line.startswith("{* ") and line.endswith(" *}"):
            path = DOCS / line.split(" ")[1]
            if path.exists():
                lines.append("```python")
                lines.append(path.read_text(encoding="utf-8"))
                lines.append("```")
        elif line == "///":
            continue
        # boxes like /// tip: keep the word, drop the slashes
        elif line.startswith("/// "):
            lines.append(line[4:])
        else:
            lines.append(line)
    return "\n".join(lines)


def split_by_size(text, size=1000, overlap=200):
    pieces = []
    start = 0
    while True:
        pieces.append(text[start:start + size])
        if start + size >= len(text):
            break
        # each piece repeats the end of the one before
        start += size - overlap
    return pieces


chunks = []
for path in sorted((DOCS / "docs").rglob("*.md")):
    text = clean(path.read_text(encoding="utf-8"))
    file = path.relative_to(DOCS / "docs").as_posix()
    for part in text.split("\n## "):
        heading, _, body = part.partition("\n")
        heading = heading.lstrip("# ").split(" { #")[0]
        body = body.strip()
        if not body:
            continue
        for piece in split_by_size(body):
            chunks.append((file, heading, piece))

print(len(chunks), "chunks")

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode([c[2] for c in chunks], show_progress_bar=True)
print(vectors.shape)

rows = []
for chunk, vec in zip(chunks, vectors):
    file, heading, text = chunk
    rows.append((file, heading, text, str(vec.tolist())))

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    # rebuild from scratch so nothing doubles
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute("""CREATE TABLE chunks (
        id SERIAL PRIMARY KEY,
        file TEXT,
        heading TEXT,
        text TEXT,
        embedding vector(384)
    )""")
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (file, heading, text, embedding) VALUES (%s, %s, %s, %s::vector)",
            rows,
        )
    print("saved", len(rows), "chunks")

    # quick check: should find tutorial/query-params.md
    question = "How do I make a query parameter optional?"
    q = str(model.encode(question).tolist())
    results = conn.execute(
        "SELECT file, heading, embedding <=> %s::vector AS distance FROM chunks ORDER BY distance LIMIT 3",
        (q,),
    ).fetchall()
    print(question)
    for file, heading, distance in results:
        print(round(distance, 3), file, ">", heading)
