"""Tests run offline: no API key and no model download needed."""
import io

import numpy as np
import pymupdf
import pytest
from docx import Document

from agentic_rag import Assistant, intents
from agentic_rag.assistant import cited_sources
from agentic_rag.config import Settings
from agentic_rag.llm import NEEDS_LLM, NO_ANSWER, LLMBrain, OfflineBrain, load_brain, parse_json
from agentic_rag.loaders import load_bytes
from agentic_rag.overview import files_for_overview, named_files
from agentic_rag.retriever import Chunk, HybridRetriever, tokenize

NOTES = b"Overfitting means the model has memorised noise in the training data."


def fake_embedder(texts):
    """Two meanings only: animals and vehicles."""
    groups = [("dog", "puppy"), ("car", "automobile")]
    rows = [[sum(w in t.lower() for w in g) + 1e-3 for g in groups] for t in texts]
    v = np.array(rows, dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class ScriptedBrain(OfflineBrain):
    """Returns prepared decisions so each path through the graph can be tested."""
    name = "scripted"

    def __init__(self, grades=(True,), grounded=(True,)):
        self.grades, self.verdicts, self.strict = list(grades), list(grounded), []

    def grade(self, question, chunks):
        return chunks if self.grades.pop(0) else []

    def rewrite(self, question, tried):
        return "memorised noise"

    def generate(self, question, chunks, strict=False):
        self.strict.append(strict)
        return "It memorised noise [1]."

    def is_grounded(self, answer, chunks):
        return self.verdicts.pop(0)


def make(brain=None):
    assistant = Assistant(Settings(), embedder=None, brain=brain or OfflineBrain())
    assistant.add_file(NOTES, "notes.txt")
    return assistant


# --- loaders ---

def test_pdf_keeps_page_numbers():
    pdf = pymupdf.open()
    for text in ("first page", "second page"):
        pdf.new_page().insert_text((50, 50), text)
    pages = load_bytes(pdf.tobytes(), "a.pdf")
    assert [(p.text, p.location) for p in pages] == [("first page", "page 1"), ("second page", "page 2")]


def test_docx_reads_paragraphs_and_tables():
    doc, buffer = Document(), io.BytesIO()
    doc.add_paragraph("hello")
    doc.add_table(1, 2).rows[0].cells[1].text = "cell"
    doc.save(buffer)
    text = load_bytes(buffer.getvalue(), "a.docx")[0].text
    assert "hello" in text and "cell" in text


def test_csv_rows_keep_column_names():
    page = load_bytes(b"name,age\nAsha,20\n", "a.csv")[0]
    assert page.text == "name: Asha; age: 20" and page.location == "rows 1-1"


@pytest.mark.parametrize("name,data", [("a.exe", b"x"), ("a.txt", b"  "), ("a.pdf", b"not a pdf")])
def test_bad_files_give_a_clear_error(name, data):
    with pytest.raises(ValueError, match=name):
        load_bytes(data, name)


# --- retrieval ---

def test_indexing_twice_adds_nothing():
    assistant = make()
    assert assistant.add_file(NOTES, "notes.txt") == 0


def test_vectors_find_synonyms_that_keywords_miss():
    chunks = [Chunk("1", "the dog slept", "a", ""), Chunk("2", "the car stopped", "b", "")]
    retriever = HybridRetriever(fake_embedder)
    retriever.add(chunks)
    assert retriever.search("puppy", mode="keyword") == []
    assert retriever.search("puppy", k=1)[0].id == "1"


def test_empty_index_returns_nothing():
    assert HybridRetriever().search("anything") == []


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("What are the trees?") == ["tree"]


# --- agent ---

def test_answer_has_citation():
    result = make().ask("What is overfitting?")
    assert "memorised noise" in result.answer and "[1]" in result.answer
    assert result.sources[0][1].citation == "notes.txt"


def test_weak_results_trigger_one_rewrite():
    result = make(ScriptedBrain(grades=(False, True))).ask("overfitting")
    assert sum(s.startswith("Searched") for s in result.trace) == 2
    assert "memorised" in result.answer


def test_search_stops_after_two_attempts():
    result = make(ScriptedBrain(grades=(False, False))).ask("overfitting")
    assert sum(s.startswith("Searched") for s in result.trace) == 2
    assert result.answer == NO_ANSWER and result.sources == []


def test_unsupported_answer_is_regenerated_strictly():
    brain = ScriptedBrain(grounded=(False, True))
    assert "memorised" in make(brain).ask("overfitting").answer
    assert brain.strict == [False, True]


def test_refuses_when_answer_stays_unsupported():
    assert make(ScriptedBrain(grounded=(False, False))).ask("overfitting").answer == NO_ANSWER


def test_greeting_skips_search():
    result = make().ask("Hello!")
    assert result.answer.startswith("Hi!") and not any("Searched" in s for s in result.trace)


def test_failed_llm_falls_back_to_offline():
    def broken(prompt):
        raise ConnectionError("no internet")

    result = make(LLMBrain(broken, "groq")).ask("What is overfitting?")
    assert result.mode == "offline" and "memorised noise" in result.answer
    assert "switched to offline" in result.trace[0]


DW, R, CH3 = "A216_DW_ASSIGNMENT.pdf", "A216_R_Queries.docx", "Chapter 3.pdf"


@pytest.mark.parametrize("question,expected", [
    ("Summarise A216 pdf", [DW]), ("Summarise the docx", [R]), ("Summarise the A216_R_Queries.docx", [R]),
    ("Explain Chapter 3", [CH3]), ("Explain the things present in pdf", [DW, CH3]),
    ("What is this about?", [DW, R, CH3]), ("Summarise chapter 5", []),
    ("What does chapter 3 say about corpus?", []), ("What is a data warehouse?", []), ("How are you?", []),
])
def test_overview_picks_the_right_files(question, expected):
    assert files_for_overview(question, [DW, R, CH3]) == expected


def test_question_about_a_topic_is_not_an_overview():
    assert files_for_overview("What is PCA?", ["PCA.pdf"]) == []


def test_overview_covers_the_named_file_only():
    assistant = make()
    assistant.add_file(b"\n\n".join(b"Section %d talks about something quite different. " % i * 12 for i in range(30)),
                       "Chapter 3.txt")
    result = assistant.ask("Explain Chapter 3")
    assert {c.source for _, c in result.sources} == {"Chapter 3.txt"} and len(result.sources) == 10
    assert "Section 0" in result.answer and any("read 10 of" in s for s in result.trace)


# --- everyday requests ---

@pytest.mark.parametrize("question", ["hi", "Hello!", "thank you so much", "ok thanks", "what can you do?", "How are you?", "bye"])
def test_small_talk(question):
    assert intents.small_talk(question)


@pytest.mark.parametrize("question", ["high bias", "What is a good learning rate?", "help me understand PCA", "ok what is PCA"])
def test_real_questions_are_not_small_talk(question):
    assert intents.small_talk(question) is None


@pytest.mark.parametrize("question,expected", [
    ("Which files are uploaded?", True), ("How many documents do you have?", True), ("list all files", True),
    ("What do the documents say about PCA?", False), ("What is a file system?", False),
])
def test_asking_for_the_file_list(question, expected):
    assert intents.asks_for_files(question) is expected


@pytest.mark.parametrize("question,topic", [
    ("Quiz me", ""), ("give me 5 MCQs", ""), ("Give me 5 MCQs on neural networks", "neural networks"),
    ("make flashcards from Chapter 3", "Chapter"), ("important questions on PCA", "PCA"),
    ("What is a quiz?", None), ("What is overfitting?", None),
])
def test_quiz_requests(question, topic):
    found = intents.quiz_topic(question)
    assert found == topic or (topic == "Chapter" and "Chapter" in found)


@pytest.mark.parametrize("question,expected", [
    ("make it shorter", True), ("explain it in simple words", True), ("in Hindi", True), ("give an example", True),
    ("I didn't understand", True), ("explain again in detail", True), ("write it for 10 marks", True),
    ("explain dropout in simple words", False), ("give me a short summary", False), ("Summarise Chapter 3", False),
])
def test_restyle_requests(question, expected):
    assert intents.is_restyle(question) is expected


def test_page_requests():
    assert intents.page_request("Explain page 5", [CH3]) == 5
    assert intents.page_request("What is on page 12 of Chapter 3?", [CH3]) == 12
    assert intents.page_request("What does page 5 say about dropout?", [CH3]) is None
    assert intents.page_request("explain page 2 of A216 DW assignment", [DW, CH3]) == 2


@pytest.mark.parametrize("question", [
    "difference between overfitting and noise", "Q1. What is overfitting? [5]", "give me notes on overfitting",
    "Explain overfitting in simple words", "OVERFITTING", "tell me about overfitting please",
])
def test_common_phrasings_work_offline(question):
    assert "memorised noise" in make().ask(question).answer


def test_quiz_on_this_uses_the_last_answer():
    brain = ChatBrain()
    assistant = make(brain)
    first = assistant.ask("What is overfitting?")
    assert "previous answer" in assistant.ask("quiz me on this", [first]).trace[0]


def test_file_name_limits_the_search():
    assert named_files("What does chapter 3 say about corpus?", [DW, CH3]) == [CH3]
    assistant = make()
    assistant.add_file(b"Overfitting is explained differently in this chapter.", "Chapter 3.txt")
    result = assistant.ask("What does Chapter 3 say about overfitting?")
    assert {c.source for _, c in result.sources} == {"Chapter 3.txt"}


class ChatBrain(ScriptedBrain):
    def __init__(self):
        super().__init__(grades=(True,) * 9, grounded=(True,) * 9)
        self.calls = []

    def contextualise(self, question, history):
        return "How do I reduce overfitting noise?"

    def restyle(self, question, request, previous, chunks, strict=False):
        self.calls.append((question, request, previous))
        return "Short version [1]."

    def quiz(self, request, count, chunks):
        self.calls.append(count)
        return "Q1 [1]"


def test_follow_ups_use_the_chat_history():
    brain = ChatBrain()
    assistant = make(brain)
    first = assistant.ask("What is overfitting?")
    short = assistant.ask("make it shorter", [first])
    assert short.answer == "Short version [1]." and short.question == "What is overfitting?"
    assert brain.calls[0] == ("What is overfitting?", "make it shorter", first.answer)
    assistant.ask("in Hindi", [first, short])
    assert brain.calls[1][2] == "Short version [1]."
    assert assistant.ask("How do I reduce it?", [first, short]).question == "How do I reduce overfitting noise?"


def test_restyle_after_small_talk_uses_the_last_real_answer():
    brain = ChatBrain()
    assistant = make(brain)
    first = assistant.ask("What is overfitting?")
    thanks = assistant.ask("thanks", [first])
    assistant.ask("make it shorter", [first, thanks])
    assert brain.calls[0][2] == first.answer


def test_quiz_uses_requested_size():
    brain = ChatBrain()
    make(brain).ask("Give me 3 MCQs")
    assert brain.calls == [3] and intents.quiz_size("50 mcqs") == 10


def test_quiz_on_missing_topic_is_refused():
    assert make().ask("Give me 5 MCQs on volcanoes").answer == NO_ANSWER


def test_offline_mode_explains_what_needs_a_model():
    assert make().ask("Quiz me").answer == NEEDS_LLM


def test_reranker_changes_the_order():
    chunks = [Chunk("1", "noise noise", "a", ""), Chunk("2", "noise best", "b", "")]
    retriever = HybridRetriever(reranker=lambda query, texts: [float("best" in t) for t in texts])
    retriever.add(chunks)
    assert retriever.search("noise", k=1)[0].id == "2"


def test_exam_paper_is_answered_from_notes_only():
    assistant = make()
    assistant.add_file(b"Q1. What is overfitting in training data? [5]\nQ2) Explain the noise problem in a model.", "paper.txt")
    questions = assistant.find_questions("paper.txt")
    assert len(questions) == 2 and questions[0].startswith("Q1")
    result = assistant.ask("What is overfitting?", sources=["notes.txt"])
    assert {c.source for _, c in result.sources} == {"notes.txt"}


# --- LLM replies ---

def test_llm_path_end_to_end():
    def complete(prompt):
        if '"relevant"' in prompt:
            return 'Sure: {"relevant": [1]}'
        return '{"grounded": true}' if '"grounded"' in prompt else "Memorising noise [1]."

    result = make(LLMBrain(complete, "fake")).ask("What is overfitting?")
    assert result.answer == "Memorising noise [1]." and result.mode == "fake"


def test_bad_json_is_handled():
    assert parse_json("no json") == {} and parse_json("{broken}") == {}


def test_citations_ignore_numbers_that_do_not_exist():
    chunks = [Chunk(str(i), "t", f"{i}.txt", "") for i in (1, 2)]
    assert [n for n, _ in cited_sources("a [2] b [9]", chunks)] == [2]
    assert [n for n, _ in cited_sources("a [1, 2]", chunks)] == [1, 2]


def test_missing_groq_key_is_reported():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        load_brain(Settings(llm_provider="groq", groq_api_key=""))
