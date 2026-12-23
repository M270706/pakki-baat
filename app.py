"""Streamlit interface: streamlit run app.py"""
import streamlit as st

from agentic_rag import Assistant
from agentic_rag.config import Settings
from agentic_rag.loaders import SUPPORTED
from agentic_rag.retriever import load_embedder

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="🔎", layout="centered")


@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embedder():
    return load_embedder(Settings().embedding_model)


def new_assistant() -> Assistant:
    return Assistant(embedder=get_embedder())


def show_details(result) -> None:
    if result.sources:
        with st.expander(f"Sources ({len(result.sources)})"):
            for number, chunk in result.sources:
                st.markdown(f"**[{number}] {chunk.citation}**")
                st.text(chunk.text)
    with st.expander(f"How the agent worked ({result.seconds:.1f}s, {result.mode})"):
        for step in result.trace:
            st.text(f"• {step}")


state = st.session_state
if "assistant" not in state:
    state.assistant, state.messages, state.files = new_assistant(), [], set()

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload files", type=[s[1:] for s in SUPPORTED], accept_multiple_files=True)
    for upload in uploads or []:
        if upload.file_id not in state.files:
            state.files.add(upload.file_id)
            try:
                with st.spinner(f"Reading {upload.name}..."):
                    state.assistant.add_file(upload.getvalue(), upload.name)
            except ValueError as exc:
                st.error(str(exc))
    if st.button("Load sample ML notes"):
        state.assistant.add_folder("data/sample")
    if st.button("Clear everything"):
        # Keep state.files so files still shown in the uploader aren't indexed again.
        state.assistant, state.messages = new_assistant(), []
    names = sorted({c.source for c in state.assistant.retriever.chunks})
    st.caption(f"{len(names)} files, {len(state.assistant.retriever.chunks)} chunks indexed")
    for name in names:
        st.text(name)
    st.divider()
    st.caption(f"Model: {state.assistant.brain.name}")
    st.caption(f"Search: {state.assistant.retriever.mode}")

st.title("Agentic RAG Assistant")
st.caption("Ask questions about your documents. Every answer is checked against its sources.")

for role, content in state.messages:
    with st.chat_message(role):
        st.markdown(content if role == "user" else content.answer)
        if role == "assistant":
            show_details(content)

if question := st.chat_input("Ask a question", disabled=not names):
    state.messages.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching and checking..."):
            result = state.assistant.ask(question)
        st.markdown(result.answer)
        show_details(result)
    state.messages.append(("assistant", result))
elif not names:
    st.info("Upload a document or load the sample notes from the sidebar to begin.")
