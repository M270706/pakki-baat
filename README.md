# Pakki Baat (पक्की बात)

*Pakki baat* is Hindi for "that's certain". It is an agentic AI assistant for small online stores. It decides for itself whether a question needs **live store data**, the **help documents** or **both**, then checks its answer before showing it.

> "Order 1042 is late. Can the customer get a refund?"

To answer that, it looks up the order, finds the refund policy and applies one to the other, with the policy cited.

![The assistant answering from an order and a policy](docs/screenshot.png)

The store, products, customers and orders are made-up demo data. Inspired by assistants such as Shopify Sidekick, and not connected to Shopify.

## How it works

```mermaid
flowchart LR
    Q[Question] --> T{Think: tool or answer?}
    T -- tool --> A[Run tool]
    A --> T
    T -- answer --> C{Matches the tool results?}
    C -- yes --> E[Show answer]
    C -- no, first time --> T
    C -- no, second time --> N[Say not found]
```

| Tool | What it does |
|---|---|
| `check_inventory` | Stock, prices, reorder levels, recent sales |
| `find_order` | One order with items, payment and days late |
| `list_orders` | Orders by status, customer or lateness |
| `sales_summary` | Revenue and orders, compared with the period before |
| `top_products` | Best and worst sellers |
| `search_help_docs` | RAG over the policies and guides, with citations |
| `propose_stock_change` | Prepares an update for the merchant to confirm |

## Safety

- The agent's queries run on a **read-only** database connection.
- Stock changes need a **Confirm** click, and are rejected if the stock changed in the meantime.
- The model never writes SQL. It can only call fixed tools with checked arguments.
- Tool use is capped at four rounds for each question.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add a free key from console.groq.com
streamlit run app.py
```

The first run creates the demo database and downloads the search models. Without a key the app uses offline mode, which follows fixed rules.

**See the live data work:** open *Store data*, click *Simulate a customer order*, then ask about that order in the chat.

## Search

Help documents are split by section. BM25 keyword search and MiniLM vector search (FAISS) are merged with Reciprocal Rank Fusion, then a cross-encoder reranks the results. You can also upload your own PDF, DOCX, CSV, Markdown or text files.

## Evaluation

`python eval/run_eval.py` checks 22 store questions (right tools, true value from the database, off-topic questions refused) and 18 help searches (keyword, vector, hybrid and reranked). Results go to [eval/results.md](eval/results.md). The set is small, so treat it as a check and not a benchmark.

## Project structure

```
store_assistant/
  store.py       demo database and every query
  tools.py       tools the agent can call, with argument checks
  agent.py       the LangGraph workflow
  llm.py         prompts and the Groq / Ollama client
  offline.py     rules used when there is no model
  retriever.py   hybrid search and reranking
  loaders.py     file reading
  assistant.py   connects everything
data/help_docs/  store policies and guides
eval/  tests/  app.py  main.py
```

## Limits

- One store, one user and no login.
- The answer check is done by a language model, so it can miss mistakes.
- Offline mode understands common wordings only.
