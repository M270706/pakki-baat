# Pakki Baat (पक्की बात)

In Hindi, *pakki baat* is what you say when you're sure about something. That's the idea here: an assistant for small online shops that looks things up and checks itself before it answers.

**Try it:** [pakki-baat.streamlit.app](https://pakki-baat.streamlit.app)

Say a shop owner asks:

> "Order 1042 is late. Can the customer get a refund?"

You can't answer that from the orders alone, or from the refund policy alone. You need both. Pakki Baat finds the order, reads the policy, puts the two together and shows you which rule it used.

![Pakki Baat answering the refund question](docs/screenshot.png)

The shop isn't real. We made up the products, customers and orders so there'd be something to ask about. The idea came from Shopify's Sidekick, but this project has no connection to Shopify.

## How it works

The model gets a question and a set of tools. It picks one, looks at what comes back, and decides if it needs another. Once it has an answer, a second check compares that answer with what the tools returned. If they don't match, it gets one more try. If that fails too, it says it couldn't find the answer.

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

These are the tools it can pick from:

| Tool | What it's for |
|---|---|
| `check_inventory` | What's in stock, what it costs and what's running low |
| `find_order` | Everything about one order, including how late it is |
| `list_orders` | Orders by status or customer, or just the late ones |
| `sales_summary` | How much was sold, and how that compares with the period before |
| `top_products` | What sells best and what doesn't |
| `search_help_docs` | Looks through the shop's policies and guides |
| `propose_stock_change` | Gets a stock update ready for the owner to confirm |

## What it can't do

We didn't want an AI changing a shop's data on its own, so:

- It reads the database through a **read-only** connection.
- Stock only changes when the owner clicks **Confirm**. If the stock moved in the meantime, the update is refused.
- It never writes its own SQL. It can only use the tools above, and their inputs are checked.
- It gets four rounds of tool use per question, so it can't go round in circles.

## Run it yourself

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add a free key from console.groq.com
streamlit run app.py
```

The first start takes a while because it downloads the search models. You can skip the Groq key, but then you get offline mode, which follows simple rules and doesn't really reason.

To see that the data is live, open **Store data**, click **Simulate a customer order**, then go back to the chat and ask about that order.

## Finding the right policy

Each guide is split into sections, so an answer can point to the exact one. We search in two ways: BM25 matches the actual words, and MiniLM embeddings (in FAISS) match the meaning. Reciprocal Rank Fusion combines the two lists, and a cross-encoder puts the best matches on top.

You can also upload your own PDF, Word, CSV, Markdown or text files and ask about those.

## Does it work?

Run `python eval/run_eval.py` to find out. It asks 22 shop questions and checks three things: did it use the right tools, does the answer contain the real number from the database, and does it turn down questions that have nothing to do with the shop? It also runs 18 searches to compare the search methods.

The results are saved in [eval/results.md](eval/results.md). It's a small test, so it tells you if something is broken, not how the assistant would do in a real shop.

## Where things are

```
store_assistant/
  store.py       the demo shop and all its database queries
  tools.py       the tools the model can use
  agent.py       the LangGraph loop
  llm.py         prompts, and the connection to Groq or Ollama
  offline.py     simple rules for when there's no model
  retriever.py   search and reranking
  loaders.py     reads PDFs, Word files and so on
  assistant.py   ties it all together
data/help_docs/  the shop's policies and guides
eval/  tests/  app.py  main.py
```

## What's missing

- It's one shop with one user, and there's no login.
- The final check is also done by an AI model, so a mistake can still get through.
- Offline mode only understands common ways of asking.
