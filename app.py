"""Streamlit interface: streamlit run app.py"""
import streamlit as st

from store_assistant import Assistant
from store_assistant.config import Settings
from store_assistant.loaders import SUPPORTED
from store_assistant.retriever import load_embedder, load_reranker
from store_assistant.store import create_demo_store

st.set_page_config(page_title="Pakki Baat", page_icon="🛍️", layout="wide")
EXAMPLES = ["Which products are running low?", "Order 1042 is late. Can the customer get a refund?",
            "How much did I sell this week?", "How do I turn on COD?"]


@st.cache_resource(show_spinner="Loading the search models...")
def get_models():
    settings = Settings()
    embedder = load_embedder(settings.embedding_model)
    return embedder, load_reranker(settings.reranker_model) if embedder else None


state = st.session_state
if "assistant" not in state:
    embedder, reranker = get_models()
    state.assistant = Assistant(embedder=embedder, reranker=reranker)
    state.chat, state.seen, state.decided = [], set(), {}
assistant, store = state.assistant, state.assistant.store


def show_proposal(position: int, proposal: dict) -> None:
    """The only place a stock change from the chat is applied, and only after a click."""
    if position in state.decided:
        st.caption(state.decided[position])
        return
    st.info(f"**{proposal['name']}** ({proposal['sku']}): stock {proposal['old']} → {proposal['new']}")
    confirm, cancel, _ = st.columns([1, 1, 4])
    if confirm.button("Confirm", key=f"yes{position}", type="primary"):
        done = store.set_stock(proposal["sku"], proposal["old"], proposal["new"])
        state.decided[position] = ("Stock updated." if done else
                                   "Not updated: the stock changed in the meantime. Please ask again.")
        st.rerun()
    if cancel.button("Cancel", key=f"no{position}"):
        state.decided[position] = "Cancelled. Nothing was changed."
        st.rerun()


def show_result(position: int, result) -> None:
    st.markdown(result.answer)
    if result.proposal:
        show_proposal(position, result.proposal)
    if result.sources:
        with st.expander(f"Help pages used ({len(result.sources)})"):
            for number, chunk in result.sources:
                st.markdown(f"**[{number}] {chunk.citation}**")
                st.text(chunk.text)
    with st.expander(f"How the agent worked ({result.seconds:.1f}s, {result.mode})"):
        for step in result.trace:
            st.text(f"• {step}")


def chat_view() -> None:
    for position, (question, result) in enumerate(state.chat):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            show_result(position, result)
    question = st.chat_input("Ask about stock, orders, sales or store policies")
    if not state.chat and not question:
        columns = st.columns(2)
        for number, example in enumerate(EXAMPLES):
            if columns[number % 2].button(example, width="stretch"):
                question = example
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Checking your store..."):
            result = assistant.ask(question, [r for _, r in state.chat])
        state.chat.append((question, result))
        st.rerun()


def store_view() -> None:
    st.caption("This is the live database the assistant reads. Change something here, then ask about it in the chat.")
    if st.button("Simulate a customer order"):
        order_id = store.place_demo_order()
        st.success(f"Order {order_id} was placed. Try asking: Where is order {order_id}?")
    st.subheader("Products")
    st.dataframe(store.products(), hide_index=True, width="stretch")
    st.subheader("Latest orders")
    st.dataframe(store.orders()[:30], hide_index=True, width="stretch")


with st.sidebar:
    view = st.radio("View", ["Assistant", "Store data"])
    week = store.sales(7)
    st.metric("Sales, last 7 days", f"₹{week['current']['revenue_inr']:,}",
              None if week["revenue_change_percent"] is None else f"{week['revenue_change_percent']}%")
    st.metric("Products running low", len(store.products(only_low=True)))
    st.metric("Late orders", len(store.orders(late_only=True)))
    st.divider()
    for upload in st.file_uploader("Add your own help documents", type=[s[1:] for s in SUPPORTED],
                                   accept_multiple_files=True) or []:
        if upload.file_id not in state.seen:
            state.seen.add(upload.file_id)
            try:
                assistant.add_help_file(upload.getvalue(), upload.name)
            except ValueError as exc:
                st.error(str(exc))
    if st.button("Clear chat"):
        state.chat, state.decided = [], {}
    if st.button("Reset demo store"):
        create_demo_store(store.path)
        state.chat, state.decided = [], {}
        st.rerun()
    st.caption("Demo store with made-up products, customers and orders.")
    st.caption(f"Model: {assistant.brain.name}")
    st.caption(f"Search: {assistant.retriever.mode}")
    if assistant.brain.name == "offline":
        st.warning("Offline mode follows fixed rules. For real reasoning, add GROQ_API_KEY to the .env file "
                   "and restart the app.")

st.title("Pakki Baat")
st.caption("The store assistant that checks before it answers")
if view == "Assistant":
    chat_view()
else:
    store_view()
