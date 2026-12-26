import json
import os
import time

import anthropic
import numpy as np
import psycopg
from better_profanity import profanity
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

client = anthropic.Anthropic()
model = SentenceTransformer("all-MiniLM-L6-v2")
DATABASE_URL = os.environ["DATABASE_URL"]
DAILY_LIMIT = 30
# questions closer than this count as the same question
SAME_QUESTION = 0.15
# questions farther than this from every file are off topic
ON_TOPIC = 0.6

system_prompt = """You answer questions about FastAPI using only the sources you're given.
After the answer, list the source numbers you used, like [1] or [2][4].
If the sources don't answer the question, say you don't know instead of guessing."""

with psycopg.connect(DATABASE_URL) as conn:
    conn.execute("CREATE TABLE IF NOT EXISTS questions (id SERIAL PRIMARY KEY, question TEXT, answer TEXT, embedding vector(384), created_at TIMESTAMPTZ DEFAULT now(), first_words REAL, full_answer REAL)")
    conn.execute("CREATE TABLE IF NOT EXISTS question_sources (id SERIAL PRIMARY KEY, question_id INTEGER REFERENCES questions (id), file TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS popular (id SERIAL PRIMARY KEY, question TEXT, embedding vector(384), times INTEGER)")

app = FastAPI()


class Question(BaseModel):
    text: str
    typed: bool = True


def search(q, limit=5):
    with psycopg.connect(DATABASE_URL) as conn:
        return conn.execute(
            "SELECT file, heading, text, embedding <=> %s::vector AS distance FROM chunks ORDER BY distance LIMIT %s",
            (q, limit),
        ).fetchall()


def count_question(text, q):
    with psycopg.connect(DATABASE_URL) as conn:
        closest = conn.execute(
            "SELECT id, embedding <=> %s::vector AS distance FROM popular ORDER BY distance LIMIT 1",
            (q,),
        ).fetchone()

        if closest and closest[1] < SAME_QUESTION:
            conn.execute("UPDATE popular SET times = times + 1 WHERE id = %s", (closest[0],))
        else:
            conn.execute("INSERT INTO popular (question, embedding, times) VALUES (%s, %s::vector, 1)", (text, q))


def distance(a, b):
    match = np.dot(a, b)
    lengths = np.linalg.norm(a) * np.linalg.norm(b)
    return 1 - match / lengths


def regroup():
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute("SELECT question, embedding FROM questions WHERE embedding IS NOT NULL ORDER BY id DESC LIMIT 1000").fetchall()
        if len(rows) < 2:
            return

        questions = []
        vectors = []
        for question, embedding in rows:
            questions.append(question)
            vectors.append(json.loads(embedding))

        grouper = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=SAME_QUESTION,
            metric="cosine",
            linkage="average",
        )
        grouper.fit(vectors)

        groups = {}
        for question, vector, label in zip(questions, vectors, grouper.labels_):
            if label not in groups:
                groups[label] = []
            groups[label].append((question, vector))

        conn.execute("TRUNCATE popular")
        for group in groups.values():
            middle = np.mean([vector for question, vector in group], axis=0)

            closest_distance = None
            for question, vector in group:
                d = distance(vector, middle)
                if closest_distance is None or d < closest_distance:
                    closest_distance = d
                    shown = question
                    shown_vector = vector

            conn.execute(
                "INSERT INTO popular (question, embedding, times) VALUES (%s, %s::vector, %s)",
                (shown, str(shown_vector), len(group)),
            )


@app.get("/")
def page():
    return FileResponse("app/chat.html")


@app.get("/popular")
def popular():
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute("SELECT question, times FROM popular WHERE times >= 2 ORDER BY times DESC LIMIT 3").fetchall()
    return [{"question": question, "times": times} for question, times in rows]


@app.get("/stats")
def stats():
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute("""
            SELECT COUNT(*),
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY first_words),
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY full_answer)
            FROM questions
        """).fetchone()
    return {"answers": row[0], "first_words": row[1], "full_answer": row[2]}


def write_answer(prompt, question_id, source_list, start):
    answer = ""
    first_words = None
    with client.messages.stream(
        model="claude-haiku-5-5",
        max_tokens=16000,
        system=system_prompt,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for piece in stream.text_stream:
            if first_words is None:
                first_words = time.time() - start
            answer += piece
            yield piece
    full_answer = time.time() - start

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "UPDATE questions SET answer = %s, first_words = %s, full_answer = %s WHERE id = %s",
            (answer, first_words, full_answer, question_id),
        )

    yield "\n\nSources:\n" + source_list

    # the counts depend on the order questions came in, so redo the groups now and then
    if question_id % 10 == 0:
        regroup()


@app.post("/ask")
def ask(question: Question):
    start = time.time()
    if len(question.text) > 500:
        raise HTTPException(400, "Question is too long")
    with psycopg.connect(DATABASE_URL) as conn:
        today = conn.execute("SELECT COUNT(*) FROM questions WHERE created_at > now() - interval '1 day'").fetchone()[0]
    if today >= DAILY_LIMIT:
        raise HTTPException(429, "The demo has hit its daily limit. Please try again tomorrow.")

    q = str(model.encode(question.text).tolist())
    found = search(q)

    # only typed, clean, on topic questions can show up on the site
    embedding = None
    if question.typed and found[0][3] < ON_TOPIC and not profanity.contains_profanity(question.text):
        embedding = q
        count_question(question.text, q)

    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "INSERT INTO questions (question, embedding) VALUES (%s, %s::vector) RETURNING id",
            (question.text, embedding),
        ).fetchone()
    question_id = row[0]

    with psycopg.connect(DATABASE_URL) as conn:
        for file, heading, text, d in found:
            conn.execute("INSERT INTO question_sources (question_id, file) VALUES (%s, %s)", (question_id, file))

    sources = ""
    source_list = ""
    for i, (file, heading, text, d) in enumerate(found, start=1):
        sources += f"[{i}] {file} > {heading}\n{text}\n\n"
        source_list += f"[{i}] {file} > {heading}\n"

    prompt = f"{sources}Question: {question.text}"
    return StreamingResponse(write_answer(prompt, question_id, source_list, start), media_type="text/event-stream")
