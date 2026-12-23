"""Recognise everyday requests with simple rules, before any LLM call is spent on them."""
import re

from .overview import ABOUT_A_FILE, GENERIC, named_files, words
from .retriever import tokenize

HELP = """I answer questions from the documents you upload. You can ask me to:

- **Explain a topic:** "What is overfitting?"
- **Summarise a file:** "Summarise Chapter 3" or "Give me the key points"
- **Explain one page:** "Explain page 5"
- **Compare things:** "Difference between Ridge and Lasso"
- **Follow up:** "Explain it more simply", "Make it shorter", "In Hindi"
- **Test you:** "Give me 5 MCQs on neural networks"
- **Answer a question paper:** use the *Exam paper* view

I only use your documents, so I'll say so when the answer isn't in them."""

_SMALL_TALK = [
    (r"(hi+|hello|hey+|namaste|good (morning|afternoon|evening))( there)?",
     "Hi! Ask me anything about your documents. Type \"help\" to see what I can do."),
    (r"(ok(ay)? )?(thanks?|thank you|thx|ty)( (a lot|so much|very much))?", "You're welcome!"),
    (r"(bye|goodbye|good night|see you)", "Bye! Good luck with your studies."),
    (r"(ok(ay)?|cool|great|nice|got it|good)", "Great. What would you like to know next?"),
    (r"how are you( doing)?", "I'm ready to help. What would you like to know from your documents?"),
    (r"(help|help me|what can you do|what can i ask( you)?|how do i use (this|you)|how does this app work|"
     r"who are you|what are you)", HELP),
]


def small_talk(question: str) -> str | None:
    text = re.sub(r"[^a-z ]", "", question.lower()).strip()
    return next((reply for pattern, reply in _SMALL_TALK if re.fullmatch(pattern, text)), None)


def asks_for_files(question: str) -> bool:
    """ "Which files are uploaded?", "How many documents do you have?" """
    return bool(re.search(r"\b(which|what|how many|list|show|name)\b.{0,20}\b(files|documents|docs|pdfs)\b"
                          r"(?=.{0,25}$)", question, re.I)
                and re.search(r"upload|have|load|there|list|show|index|add|available", question, re.I)
                and not re.search(r"\b(about|say|says|mention|contain|explain)\b", question, re.I))


_QUIZ_RE = re.compile(r"\b(quiz(zes)?|mcqs?|flash ?cards?|multiple[- ]choice( questions?)?|"
                      r"(practice|test|viva|important|sample) questions?|test me)\b", re.I)
_QUIZ_FILLER = re.compile(r"\b(give|make|create|generate|prepare|take|ask|want|need|please|can|you|i|a|me|some|few|\d+|questions?|with|answers?|"
                          r"and|on|from|of|for|the|topic|based)\b", re.I)


def quiz_topic(question: str) -> str | None:
    """None if this isn't a quiz request, "" for a quiz on everything, else the topic."""
    if not _QUIZ_RE.search(question) or re.match(r"\s*(what|why|how|when|who)\b", question, re.I):
        return None
    rest = _QUIZ_FILLER.sub(" ", _QUIZ_RE.sub(" ", question))
    return " ".join(rest.split()) if tokenize(rest) else ""


def quiz_size(question: str) -> int:
    number = re.search(r"\b\d+\b", question)
    return max(1, min(int(number.group()), 10)) if number else 5


_RESTYLE = set(tokenize(
    "simple simpler simply simplify easy easier word short shorter shorten brief briefly detail detailed more "
    "again elaborate expand example point bullet hindi hinglish marathi english language step table long longer "
    "rephrase rewrite clear clearly better understand understood didn don t get layman beginner line sentence "
    "mark answer above previous last same translate convert format exam make give write like way little bit too much"
))


def is_restyle(question: str) -> bool:
    """A request to redo the previous answer, such as "shorter" or "explain it in Hindi"."""
    if ABOUT_A_FILE.search(question):
        return False
    asked = [w for w in tokenize(question) if not w.isdigit()]
    if not asked:
        return bool(re.search(r"\b(explain|describe)\b", question, re.I))
    return all(w in _RESTYLE for w in asked)


def needs_context(question: str) -> bool:
    """True if the question only makes sense after reading the previous one."""
    return not tokenize(question) or bool(
        re.search(r"\b(it|its|this|that|these|those|they|them|their|former|latter|above|previous)\b", question, re.I)
        or re.match(r"\s*(and|but|also|why|what about|how about|what if)\b", question, re.I)
    )


def page_request(question: str, files: list[str]) -> int | None:
    """The page number in "Explain page 5", if the question names no other topic."""
    match = re.search(r"\bpage\s*(?:no\.?|number)?\s*(\d+)\b", question, re.I)
    if not match:
        return None
    rest = question[: match.start()] + question[match.end():]
    allowed = GENERIC.union(*(words(name) for name in named_files(rest, files)))
    return int(match.group(1)) if all(w in allowed for w in words(rest)) else None
