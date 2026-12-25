# docs-qa

Ask a question about FastAPI and get an answer written from the FastAPI docs, with the sources it used.

**Live demo:** https://doc-qa.cloud.run

It's a RAG app (retrieval-augmented generation). The 159 pages of FastAPI's docs are split into 2,715 chunks, and each chunk is turned into a vector with the `all-MiniLM-L6-v2` embedding model. The vectors are stored in Postgres with pgvector. For each question, the app finds the 5 closest chunks by cosine distance and sends them to Claude, which answers from those chunks only and cites them. If the chunks don't answer the question, it says it doesn't know.

The site also shows the most popular questions. Different wordings of the same question count together: a new question is compared to the ones already counted, and if the cosine distance is under 0.15, it's the same question. The order they come in can change the groups, so every 10 questions the app groups them again from scratch with agglomerative clustering (scikit-learn) and shows the wording closest to the middle of each group. Off-topic questions and swear words stay off the list.

Built while learning RAG, with Claude as a tutor. Claude wrote the chat page :)

## Files

- `ingest.py`: cleans the docs pages, splits them into chunks, embeds them and saves them to Postgres
- `app/main.py`: FastAPI server with `POST /ask`, which searches the chunks and asks Claude, and `GET /popular`, which returns the top 3 questions
- `app/chat.html`: the chat page
- `Dockerfile`: the container that runs on Google Cloud Run
- `requirements.txt`: the Python packages it needs

## How to run

It needs a Postgres database with the pgvector extension and an Anthropic API key. From the repo folder, in PowerShell:

```
pip install -r requirements.txt
git clone https://github.com/fastapi/fastapi.git
$env:DATABASE_URL = "your database URL"
$env:ANTHROPIC_API_KEY = "your API key"
python ingest.py
uvicorn app.main:app
```

Open http://127.0.0.1:8000 and ask a question.

The demo allows 30 questions a day, up to 500 characters each.

The FastAPI docs are MIT licensed.
