"""Work out whether a question is about whole files, and which files it means."""
import re

from .retriever import tokenize

GENERIC = set(tokenize(
    "summary summarize summarise summarising summarizing overview pdf docx word csv document doc file "
    "chapter unit note paper slide text txt md page content topic thing point main key important present "
    "inside cover contain discuss uploaded all both everything whole full entire complete brief short "
    "detail simple"
))
TYPES = {"pdf": (".pdf",), "docx": (".docx",), "doc": (".docx",), "word": (".docx",),
         "csv": (".csv",), "txt": (".txt",), "md": (".md",)}
ABOUT_A_FILE = re.compile(r"summar|overview|\babout\b|\b(pdf|docx?|csv|txt|md|file|document)s?\b", re.I)


def words(text: str) -> list[str]:
    return tokenize(text.replace("_", " "))


def named_files(question: str, sources: list[str]) -> list[str]:
    """Files whose full name appears in the question, like "Chapter 3"."""
    asked = set(words(question))
    names = {s: set(words(s.rsplit(".", 1)[0])) for s in sources}
    # One-word names such as PCA.pdf are too easily confused with a topic.
    return [s for s, name in names.items() if len(name) > 1 and name <= asked]


def files_for_overview(question: str, sources: list[str]) -> list[str]:
    """Files to summarise, or [] when the question should go to normal search."""
    asked = words(question)
    names = {s: set(words(s.rsplit(".", 1)[0])) for s in sources}

    # Files whose full name is mentioned win. Otherwise use the best partial match, like "A216".
    matched = [s for s, name in names.items() if name and name <= set(asked)]
    full_name = bool(matched)
    if not matched:
        hits = {s: len((name - GENERIC) & set(asked)) for s, name in names.items()}
        best = max(hits.values(), default=0)
        matched = [s for s in sources if best and hits[s] == best]

    known = GENERIC.union(*(names[s] for s in matched))
    if any(w not in known for w in asked):
        return []  # a real topic is named, so search for it
    if any(w not in GENERIC for w in asked):
        if not (ABOUT_A_FILE.search(question) or (full_name and len(asked) > 1)):
            return []  # "What is PCA?" is a question, even if a file is called PCA.pdf
    elif not asked and not re.search(r"\b(explain|describe) (this|it)\b|\bthis about\b", question, re.I):
        return []

    pool = matched or sources
    wanted = tuple(ext for w in asked for ext in TYPES.get(w, ()))
    return [s for s in pool if s.lower().endswith(wanted)] or pool if wanted else pool


def sample(chunks: list, limit: int) -> list:
    """Evenly spaced chunks, so an overview covers the start, middle and end."""
    if len(chunks) <= limit:
        return list(chunks)
    return [chunks[i * len(chunks) // limit] for i in range(limit)]
