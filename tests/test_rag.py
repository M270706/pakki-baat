"""Tests run offline: no API key and no model download needed."""
import io

import numpy as np
import pymupdf
import pytest
from docx import Document

from agentic_rag import Assistant
from agentic_rag.assistant import cited_sources
from agentic_rag.config import Settings
from agentic_rag.llm import GREETING, NO_ANSWER, LLMBrain, OfflineBrain, load_brain, parse_json
from agentic_rag.loaders import load_bytes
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
    assert result.answer == GREETING and not any("Searched" in s for s in result.trace)


def test_failed_llm_falls_back_to_offline():
    def broken(prompt):
        raise ConnectionError("no internet")

    result = make(LLMBrain(broken, "groq")).ask("What is overfitting?")
    assert result.mode == "offline" and "memorised noise" in result.answer
    assert "switched to offline" in result.trace[0]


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
