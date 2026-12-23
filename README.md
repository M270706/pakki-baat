# Agentic RAG Assistant

Ask questions about your own documents and get answers with sources. It handles follow-ups, summaries, quizzes and whole question papers. A LangGraph agent grades what it finds, rewrites weak searches and checks each answer before showing it. When the documents don't contain the answer, it says so.

![The app answering a question with sources](docs/screenshot.png)

## How it works

```mermaid
flowchart LR
    Q[Question] --> U{What kind of request?}
    U -- topic or follow-up --> R[Retrieve and rerank]
    U -- summary, page or quiz --> O[Read those sections]
    U -- "make it shorter" --> P[Reuse last sources]
    O --> A
    P --> A
    R --> G{Relevant chunks?}
    G -- no, first try --> W[Rewrite query]
    W --> R
    G -- no, second try --> N[Say not found]
    G -- yes --> A[Generate with citations]
    A --> C{Supported by sources?}
    C -- yes --> E[Answer]
    C -- no, first try --> A
    C -- no, second try --> N
```

Both loops are capped at two attempts, which limits response time and API use.

## Features

- **Files:** PDF, DOCX, CSV, Markdown and text. Scanned PDFs are read with Tesseract OCR.
- **Reranking:** a cross-encoder reorders the search results by reading each one with the question.
- **Hybrid search:** BM25 finds exact terms, MiniLM embeddings with FAISS find similar meaning, and Reciprocal Rank Fusion merges the two rankings.
- **Follow-ups:** "How does it work?", "make it shorter" or "in Hindi" use the chat so far.
- **Summaries:** "Summarise Chapter 3" or "Explain page 5". Long files are sampled (up to 10 sections).
- **Quizzes:** "Give me 5 MCQs on neural networks", with answers and page references.
- **Exam papers:** upload a question paper and notes. It finds the questions, answers them from the notes and exports the result.
- **Citations:** file name, plus the page number for PDFs and row range for CSVs.
- **Three modes:** Groq (cloud), Ollama (local) or offline. If an LLM call fails, the app switches to offline mode, which quotes matching sentences.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your Groq key (optional)
streamlit run app.py
```

The first run downloads the embedding and reranking models. Scanned PDFs also need Tesseract (`brew install tesseract` on a Mac).

Command line: `python main.py "What is overfitting?"`

## Evaluation

`python eval/run_eval.py` runs 35 questions over the sample notes: 21 direct, 7 paraphrased and 7 that the notes can't answer. It compares keyword, vector, hybrid and reranked search, and writes [eval/results.md](eval/results.md).

The sample set is small (6 files, 16 chunks), so treat the scores as a check that the system works, not as a benchmark.

## Project structure

```
agentic_rag/
  loaders.py     read each file type, OCR for scanned pages
  retriever.py   chunking, BM25, FAISS, rank fusion
  llm.py         grading, rewriting, answering and checking (LLM and offline versions)
  intents.py     small talk, quizzes, follow-ups, page requests
  overview.py    whole-file requests such as "summarise the docx"
  graph.py       the LangGraph workflow
  assistant.py   connects everything
app.py           Streamlit interface
main.py          command line
eval/            questions and evaluation script
tests/           offline tests: python -m pytest
```

## Limits

- The index is kept in memory and rebuilt on each start.
- Offline mode matches words only, so it often misses paraphrased questions. Quizzes and rewritten answers need an LLM.
- Quizzes are written from the sources but don't go through the answer check.
- Each question makes at least three LLM calls (grade, answer, check), so it is slower than basic RAG.
