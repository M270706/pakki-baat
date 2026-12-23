"""Streamlit interface: streamlit run app.py"""
import streamlit as st

from agentic_rag import Assistant
from agentic_rag.config import Settings
from agentic_rag.llm import NO_ANSWER
from agentic_rag.loaders import SUPPORTED
from agentic_rag.retriever import load_embedder, load_reranker

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="🔎", layout="centered")
EXAMPLES = ["Give me a summary", "Key points", "Quiz me with 5 MCQs", "What can you do?"]


@st.cache_resource(show_spinner="Loading the search models...")
def get_models():
    settings = Settings()
    embedder = load_embedder(settings.embedding_model)
    return embedder, load_reranker(settings.reranker_model) if embedder else None


def new_assistant() -> Assistant:
    embedder, reranker = get_models()
    return Assistant(embedder=embedder, reranker=reranker)


def show_result(result) -> None:
    st.markdown(result.answer)
    if result.answer == NO_ANSWER:
        st.caption("Try naming a topic from your files, or ask for a summary to see what they cover.")
    if result.sources:
        with st.expander(f"Sources ({len(result.sources)})"):
            for number, chunk in result.sources:
                st.markdown(f"**[{number}] {chunk.citation}**")
                st.text(chunk.text)
    with st.expander(f"How the agent worked ({result.seconds:.1f}s, {result.mode})"):
        for step in result.trace:
            st.text(f"• {step}")


def as_markdown(title: str, pairs: list) -> str:
    """Questions, answers and sources as a file the user can download."""
    parts = [f"# {title}"]
    for question, result in pairs:
        parts.append(f"## {question}\n\n{result.answer}")
        if result.sources:
            parts.append("Sources: " + "; ".join(f"[{n}] {c.citation}" for n, c in result.sources))
    return "\n\n".join(parts) + "\n"


def reset() -> None:
    st.session_state.update(assistant=new_assistant(), chat=[], questions=[], solved=[])


def sidebar() -> str:
    state = st.session_state
    with st.sidebar:
        view = st.radio("View", ["Chat", "Exam paper"], horizontal=True)
        st.header("Documents")
        uploads = st.file_uploader("Upload files", type=[s[1:] for s in SUPPORTED], accept_multiple_files=True)
        for upload in uploads or []:
            if upload.file_id not in state.seen:
                state.seen.add(upload.file_id)
                try:
                    with st.spinner(f"Reading {upload.name}..."):
                        state.assistant.add_file(upload.getvalue(), upload.name)
                except ValueError as exc:
                    st.error(str(exc))
        if st.button("Load sample ML notes"):
            state.assistant.add_folder("data/sample")
        if st.button("Clear everything"):
            reset()  # state.seen is kept, so files still in the uploader aren't indexed again
        if state.chat:
            st.download_button("Download chat", as_markdown("Chat", state.chat), "chat.md")
        files = state.assistant.files
        st.caption(f"{len(files)} files, {len(state.assistant.retriever.chunks)} chunks indexed")
        for name in files:
            st.text(name)
        st.divider()
        st.caption(f"Model: {state.assistant.brain.name}")
        st.caption(f"Search: {state.assistant.retriever.mode}")
        if state.assistant.brain.name == "offline":
            st.warning("Offline mode only quotes matching sentences. For written explanations, "
                       "add GROQ_API_KEY to the .env file and restart the app.")
    return view


def chat_view() -> None:
    state = st.session_state
    st.caption("Ask questions about your documents. Answers are checked against their sources.")
    for question, result in state.chat:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            show_result(result)

    question = st.chat_input("Ask a question", disabled=not state.assistant.files)
    if not state.assistant.files:
        st.info("Upload a document or load the sample notes from the sidebar to begin.")
    elif not state.chat and not question:
        for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
            if column.button(example, width="stretch"):
                question = example
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Searching and checking..."):
            result = state.assistant.ask(question, history=[r for _, r in state.chat])
        state.chat.append((question, result))
        st.rerun()


def exam_view() -> None:
    state = st.session_state
    st.caption("Answers a question paper using only your notes. Upload both, then pick them here.")
    files = state.assistant.files
    if len(files) < 2:
        st.info("Upload a question paper and at least one file of notes.")
        return
    paper = st.selectbox("Question paper", files)
    notes = st.multiselect("Notes to answer from", [f for f in files if f != paper],
                           default=[f for f in files if f != paper])
    if st.button("Find questions"):
        with st.spinner("Reading the paper..."):
            state.questions, state.solved = state.assistant.find_questions(paper), []
        if not state.questions:
            st.warning("No questions were found in that file.")
    if state.questions:
        chosen = st.multiselect("Questions to answer", state.questions, default=state.questions[:3])
        st.caption("Each question takes several model calls, so a long list can hit Groq's free limit.")
        if st.button("Answer them", type="primary", disabled=not (chosen and notes)):
            state.solved = []
            bar = st.progress(0.0)
            for done, question in enumerate(chosen):
                bar.progress(done / len(chosen), f"Answering {done + 1} of {len(chosen)}")
                state.solved.append((question, state.assistant.ask(question, sources=notes)))
            bar.empty()
    for question, result in state.solved:
        st.subheader(question)
        show_result(result)
    if state.solved:
        st.download_button("Download answers", as_markdown("Exam answers", state.solved), "exam_answers.md")


if "assistant" not in st.session_state:
    st.session_state.seen = set()
    reset()
selected = sidebar()
st.title("Agentic RAG Assistant")
if selected == "Chat":
    chat_view()
else:
    exam_view()
