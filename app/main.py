import os

import anthropic
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

client = anthropic.Anthropic()
model = SentenceTransformer("all-MiniLM-L6-v2")
DATABASE_URL = os.environ["DATABASE_URL"]
DAILY_LIMIT = 30

system_prompt = """You answer questions about FastAPI using only the sources you're given.
After the answer, list the source numbers you used, like [1] or [2][4].
If the sources don't answer the question, say you don't know instead of guessing."""

with psycopg.connect(DATABASE_URL) as conn:
    conn.execute("CREATE TABLE IF NOT EXISTS questions (id SERIAL PRIMARY KEY, question TEXT, answer TEXT, created_at TIMESTAMPTZ DEFAULT now())")
    conn.execute("CREATE TABLE IF NOT EXISTS question_sources (id SERIAL PRIMARY KEY, question_id INTEGER REFERENCES questions (id), file TEXT)")

app = FastAPI()


class Question(BaseModel):
    text: str


def search(question, limit=5):
    q = str(model.encode(question).tolist())
    with psycopg.connect(DATABASE_URL) as conn:
        return conn.execute(
            "SELECT file, heading, text FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
            (q, limit),
        ).fetchall()


@app.get("/")
def page():
    return FileResponse("app/chat.html")


def write_answer(prompt, question_id, source_list):
    answer = ""
    with client.messages.stream(
        model="claude-haiku-5-5",
        max_tokens=16000,
        system=system_prompt,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for piece in stream.text_stream:
            answer += piece
            yield piece

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("UPDATE questions SET answer = %s WHERE id = %s", (answer, question_id))

    yield "\n\nSources:\n" + source_list


@app.post("/ask")
def ask(question: Question):
    if len(question.text) > 500:
        raise HTTPException(400, "Question is too long")
    with psycopg.connect(DATABASE_URL) as conn:
        today = conn.execute("SELECT COUNT(*) FROM questions WHERE created_at > now() - interval '1 day'").fetchone()[0]
    if today >= DAILY_LIMIT:
        raise HTTPException(429, "The demo has hit its daily limit. Please try again tomorrow.")

    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute("INSERT INTO questions (question) VALUES (%s) RETURNING id", (question.text,)).fetchone()
    question_id = row[0]

    found = search(question.text)
    with psycopg.connect(DATABASE_URL) as conn:
        for file, heading, text in found:
            conn.execute("INSERT INTO question_sources (question_id, file) VALUES (%s, %s)", (question_id, file))

    sources = ""
    source_list = ""
    for i, (file, heading, text) in enumerate(found, start=1):
        sources += f"[{i}] {file} > {heading}\n{text}\n\n"
        source_list += f"[{i}] {file} > {heading}\n"

    prompt = f"{sources}Question: {question.text}"
    return StreamingResponse(write_answer(prompt, question_id, source_list), media_type="text/event-stream")
